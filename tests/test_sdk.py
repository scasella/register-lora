"""Portable Contract, Causality, State Serialization, Checkpoint & Bitter-Lesson Purity Suite (`tests/test_sdk.py`)."""
from __future__ import annotations

import ast
import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from safetensors import safe_open

import register_lora
from register_lora import Cartridge, RegisterLoRAConfig, RegisterLoRATorch, ShieldCompiler, SymState
from register_lora.config import (
    BackboneSpec as SDKBackboneSpec,
    _resolve_readback_scales,
    _resolve_tap_and_readback,
)
from register_lora.torch_engine import RegisterLoRAAdapterTorch as SDKAdapterTorch
from register_lora.torch_128k import (
    BackboneSpec,
    RegisterLoRAAdapterTorch,
    RegisterLoRAConfig as Config128K,
    RegisterLoRATorch as RegisterLoRA128K,
    SymState as SymState128K,
)


class TestRegisterLoRAPortableSuite(unittest.TestCase):
    def test_01_public_api_and_version(self) -> None:
        self.assertEqual(register_lora.__version__, "0.4.1")
        self.assertIsNotNone(ShieldCompiler)
        self.assertIsNotNone(Cartridge)
        self.assertTrue(hasattr(RegisterLoRATorch, "generate_from_chunk"))
        self.assertTrue(hasattr(RegisterLoRATorch, "query_chunk_logits_causal"))
        self.assertTrue(hasattr(RegisterLoRA128K, "generate_from_chunk"))
        self.assertTrue(hasattr(RegisterLoRA128K, "query_chunk_logits_causal"))
        sig_pt = inspect.signature(RegisterLoRATorch.generate_from_chunk)
        self.assertIn("sym_state", sig_pt.parameters)
        self.assertIn("max_tokens", sig_pt.parameters)

    def test_02_symstate_16kib_and_32kib_roundtrip(self) -> None:
        cfg16 = RegisterLoRAConfig(d_v=4)
        self.assertEqual(cfg16.state_nbytes, 16_428)
        cfg32 = Config128K(d_v=8, learned_value_slots=True)
        self.assertEqual(cfg32.state_nbytes, 32_812)

        rng = np.random.default_rng(42)
        for d_v, expected_bytes in [(4, 16_428), (8, 32_812)]:
            st = SymState(
                M=rng.standard_normal((1, 4, d_v, 256), dtype=np.float32),
                h_alu=rng.standard_normal((1, 1, 10), dtype=np.float32),
                n_chunks=np.array([[17.0]], dtype=np.float32),
            )
            self.assertEqual(st.nbytes(), expected_bytes)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "state.safetensors"
                st.save(p)
                loaded = SymState.load(p)
                self.assertEqual(float(np.max(np.abs(loaded.M - st.M))), 0.0)
                self.assertEqual(float(np.max(np.abs(loaded.h_alu - st.h_alu))), 0.0)
                self.assertEqual(int(loaded.n_chunks[0, 0]), 17)

    def test_03_step0_exact_zero_readback_and_nowrite_invariance(self) -> None:
        spec = BackboneSpec(
            family="qwen2",
            num_layers=28,
            d_model=256,
            tap_layer=21,
            readback_layers=(21, 25),
            is_hybrid=False,
            embedding_multiplier=1.0,
            residual_multiplier=1.0,
            logits_scaling=1.0,
            tie_word_embeddings=False,
            rb_mid_out_scale=6.0,
            rb_final_out_scale=6.0,
            stop_token_ids=(151645,),
            pad_token_id=151643,
        )
        cfg = Config128K(d_v=8, learned_value_slots=True)
        adapter = RegisterLoRAAdapterTorch(spec=spec, config=cfg)
        adapter.eval()

        z_mem = torch.randn(1, 12, cfg.d_mem)
        x_q = torch.randn(1, 12, 256)
        for rb in list(adapter.readbacks.values()) + [adapter.final_readback]:
            delta = rb(z_mem, x_q, torch.float32)
            self.assertEqual(float(delta.abs().max().item()), 0.0)

    def test_04_causal_live_readout_zero_lookahead(self) -> None:
        torch.manual_seed(2026)
        T, t_cut = 16, 7

        # (a) Test 128K engine (d_v=4 and d_v=8 learned_value_slots)
        for d_v, lvs in ((4, False), (8, True)):
            spec = BackboneSpec("qwen2", 28, 128, 21, (21, 25), False, 1.0, 1.0, 1.0, False, 6.0, 6.0, (0,), 0)
            cfg = Config128K(d_v=d_v, learned_value_slots=lvs)
            mod = RegisterLoRAAdapterTorch(spec, cfg).eval()
            with torch.no_grad():
                for rb in list(mod.readbacks.values()) + [mod.final_readback]:
                    rb.w_down.weight.normal_(0.0, 0.2)
                x0_a = torch.nn.functional.normalize(torch.randn(1, T, 128), dim=-1)
                xt_a = torch.nn.functional.normalize(torch.randn(1, T, 128), dim=-1)
                h_a = torch.randn(1, T, 128)
                x0_b, xt_b, h_b = x0_a.clone(), xt_a.clone(), h_a.clone()
                x0_b[:, t_cut + 1 :, :] = torch.nn.functional.normalize(torch.randn(1, T - t_cut - 1, 128), dim=-1)
                xt_b[:, t_cut + 1 :, :] = torch.nn.functional.normalize(torch.randn(1, T - t_cut - 1, 128), dim=-1)
                h_b[:, t_cut + 1 :, :] = torch.randn(1, T - t_cut - 1, 128)
                sym = SymState128K(
                    M=torch.randn(1, 4, d_v, 256),
                    h_alu=torch.randn(1, 1, 10),
                    n_chunks=torch.tensor([[12.0]], dtype=torch.float32),
                )
                z_a, _ = mod.compute_query_readout_causal(sym, x0_a, xt_a)
                z_b, _ = mod.compute_query_readout_causal(sym, x0_b, xt_b)
                self.assertLessEqual(float((z_a[:, : t_cut + 1, :] - z_b[:, : t_cut + 1, :]).abs().max().item()), 1e-6)
                d_a = mod.readbacks["L21"](mod.compute_slots["L21"](z_a), h_a, torch.float32)
                d_b = mod.readbacks["L21"](mod.compute_slots["L21"](z_b), h_b, torch.float32)
                self.assertLessEqual(float((d_a[:, : t_cut + 1, :] - d_b[:, : t_cut + 1, :]).abs().max().item()), 1e-6)
                self.assertGreater(float((d_a[:, t_cut + 1 :, :] - d_b[:, t_cut + 1 :, :]).abs().max().item()), 1e-3)

        # (b) Test portable SDK torch_engine (d_v=4)
        sdk_spec = SDKBackboneSpec("qwen2", 28, 128, 21, (21, 25), False, 1.0, 1.0, 1.0, False, 6.0, 6.0, (0,), 0)
        sdk_mod = SDKAdapterTorch(sdk_spec, RegisterLoRAConfig(d_v=4)).eval()
        with torch.no_grad():
            for rb in list(sdk_mod.readbacks.values()) + [sdk_mod.final_readback]:
                rb.w_down.weight.normal_(0.0, 0.2)
            x0_a = torch.nn.functional.normalize(torch.randn(1, T, 128), dim=-1)
            xt_a = torch.nn.functional.normalize(torch.randn(1, T, 128), dim=-1)
            x0_b, xt_b = x0_a.clone(), xt_a.clone()
            x0_b[:, t_cut + 1 :, :] = torch.nn.functional.normalize(torch.randn(1, T - t_cut - 1, 128), dim=-1)
            xt_b[:, t_cut + 1 :, :] = torch.nn.functional.normalize(torch.randn(1, T - t_cut - 1, 128), dim=-1)
            sym_sdk = SymState(
                M=np.random.default_rng(7).standard_normal((1, 4, 4, 256)).astype(np.float32),
                h_alu=np.random.default_rng(8).standard_normal((1, 1, 10)).astype(np.float32),
                n_chunks=np.array([[12.0]], dtype=np.float32),
            )
            z_a, _ = sdk_mod.compute_query_readout_causal(sym_sdk, x0_a, xt_a)
            z_b, _ = sdk_mod.compute_query_readout_causal(sym_sdk, x0_b, xt_b)
            self.assertLessEqual(float((z_a[:, : t_cut + 1, :] - z_b[:, : t_cut + 1, :]).abs().max().item()), 1e-6)

    def test_05_shipped_checkpoints_and_shield_integrity(self) -> None:
        ckpt_dir = REPO_ROOT / "checkpoints"

        # Verify default public SDK config resolver + strict checkpoint load on ALL 4 d_v=4 checkpoints
        # (including Qwen2.5-7B-Instruct, verifying tap=21, readbacks=(21, 25), scales=(6.0, 6.0))
        sdk_cases = [
            ("register_lora_qwen35_08b_coding_s101.safetensors", "qwen3_5", 24, 1024, 1.0, 1.0, (19, 22), (0.25, 3.0)),
            ("register_lora_v41_qwen_prose128k.safetensors", "qwen3_5", 24, 1024, 1.0, 1.0, (19, 22), (0.25, 3.0)),
            ("register_lora_v41_granite_coding.safetensors", "granite", 40, 2048, 12.0, 8.0, (30, 36), (4.0, 24.0)),
            ("register_lora_qwen25_7b_coding_s101.safetensors", "qwen2", 28, 3584, 1.0, 1.0, (21, 25), (6.0, 6.0)),
        ]
        for name, fam, nl, dm, em, ls, exp_rbs, exp_scales in sdk_cases:
            p = ckpt_dir / name
            self.assertTrue(p.exists(), f"Missing checkpoint {name}")
            tl, rbs = _resolve_tap_and_readback(fam, nl, None, None)
            rb_mid, rb_fin = _resolve_readback_scales(fam, em, ls, d_model=dm)
            self.assertEqual(rbs, exp_rbs, f"Wrong readback layers for {name}: {rbs} != {exp_rbs}")
            self.assertEqual((rb_mid, rb_fin), exp_scales, f"Wrong readback scales for {name}")
            spec = SDKBackboneSpec(fam, nl, dm, tl, rbs, fam == "qwen3_5", em, 1.0, ls, True, rb_mid, rb_fin, (0,), 0)
            mod = SDKAdapterTorch(spec=spec, config=RegisterLoRAConfig(d_v=4))
            sd = {}
            with safe_open(str(p), framework="numpy") as f:
                for k in f.keys():
                    sd[k] = torch.from_numpy(np.ascontiguousarray(f.get_tensor(k), dtype=np.float32))
            missing, unexpected = mod.load_state_dict(sd, strict=False)
            self.assertEqual(missing, [], f"Missing keys loading {name}: {missing}")
            self.assertEqual(unexpected, [], f"Unexpected keys loading {name}: {unexpected}")

        # Verify 128K KV-overwrite engine strict checkpoint load on ALL 3 d_v=8 checkpoints
        spec_7b_128k = BackboneSpec("qwen2", 28, 3584, 21, (21, 25), False, 1.0, 1.0, 1.0, False, 6.0, 6.0, (151645,), 151643)
        for name in (
            "register_lora_qwen25_7b_babilong_qa1.safetensors",
            "register_lora_qwen25_7b_babilong_qa7.safetensors",
            "register_lora_qwen25_7b_ruler_vt.safetensors",
        ):
            p = ckpt_dir / name
            self.assertTrue(p.exists(), f"Missing checkpoint {name}")
            mod = RegisterLoRAAdapterTorch(spec=spec_7b_128k, config=Config128K(d_v=8, learned_value_slots=True))
            sd = {}
            with safe_open(str(p), framework="numpy") as f:
                for k in f.keys():
                    sd[k] = torch.from_numpy(np.ascontiguousarray(f.get_tensor(k), dtype=np.float32))
            missing, unexpected = mod.load_state_dict(sd, strict=False)
            self.assertEqual(missing, [], f"Missing keys loading {name}: {missing}")
            self.assertEqual(unexpected, [], f"Unexpected keys loading {name}: {unexpected}")

        shield = Cartridge.load(ckpt_dir / "shields" / "production_agent_shield.safetensors")
        self.assertGreater(shield.d_sym_used, 0)

    def test_06_engines_quickstarts_and_benchmarks_ast_contract(self) -> None:
        # Verify mlx_engine.py has no self-referential UnboundLocalError (`model_id = model_id`)
        mlx_src = (REPO_ROOT / "register_lora" / "mlx_engine.py").read_text()
        self.assertNotIn("model_id = model_id", mlx_src)
        self.assertIn("model_id = str(model_path)", mlx_src)
        ast.parse(mlx_src)

        # Verify quickstarts exist, parse cleanly, and never call non-existent `generate_with_state`
        for ex_name in ("quickstart_handoff.py", "quickstart_torch.py"):
            ex_p = REPO_ROOT / "examples" / ex_name
            self.assertTrue(ex_p.exists(), f"Missing example {ex_name}")
            ex_src = ex_p.read_text()
            self.assertNotIn("generate_with_state", ex_src)
            self.assertIn("generate_from_chunk", ex_src)
            ast.parse(ex_src)

        # Verify README.md does not reference `generate_with_state`
        readme_src = (REPO_ROOT / "README.md").read_text()
        self.assertNotIn("generate_with_state", readme_src)

        # Verify benchmarks/real_prose_128k_env.py does not import unshipped `register_lora_v4`
        prose_src = (REPO_ROOT / "benchmarks" / "real_prose_128k_env.py").read_text()
        self.assertNotIn("register_lora_v4", prose_src)
        ast.parse(prose_src)

        # Verify public benchmark drivers use matched multi-query supervision and include remediation driver
        colab_src = (REPO_ROOT / "benchmarks" / "run_colab_experiments.py").read_text()
        self.assertIn("babilong_episode_to_full_training_multi", colab_src)
        self.assertIn("ruler_episode_to_full_training_multi", colab_src)
        self.assertIn('load_dataset("openai/gsm8k", "main", split="test")', colab_src)
        ast.parse(colab_src)

        rem_p = REPO_ROOT / "benchmarks" / "run_remediation_gpu.py"
        self.assertTrue(rem_p.exists(), "Missing benchmarks/run_remediation_gpu.py")
        rem_src = rem_p.read_text()
        self.assertNotIn("conference_main_track", rem_src)
        self.assertNotIn("register_lora_v3", rem_src)
        ast.parse(rem_src)

        # Verify pinned general_preserve.jsonl ships cleanly with exact 1,000 rows (500 wiki, 400 gsm8k, 100 ifeval)
        import json
        gp_p = REPO_ROOT / "benchmarks" / "general_preserve.jsonl"
        self.assertTrue(gp_p.exists(), "Missing pinned benchmarks/general_preserve.jsonl")
        gp_rows = [json.loads(l) for l in gp_p.read_text().splitlines() if l.strip()]
        self.assertEqual(len(gp_rows), 1000)
        self.assertEqual(sum(1 for r in gp_rows if r.get("source") == "wiki"), 500)
        gsm_rows = [r for r in gp_rows if r.get("source") == "gsm8k"]
        self.assertEqual(len(gsm_rows), 400)
        self.assertEqual([m["role"] for m in gsm_rows[0]["messages"]], ["user"])

        # Runtime check of --enable-yarn rotary initialization under installed Transformers
        from examples.quickstart_torch import apply_qwen2_yarn_128k
        from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

        q2_cfg = apply_qwen2_yarn_128k(
            Qwen2Config(
                hidden_size=3584,
                num_attention_heads=28,
                num_key_value_heads=4,
                num_hidden_layers=28,
                max_position_embeddings=32768,
                rope_theta=1000000.0,
            )
        )
        self.assertEqual(q2_cfg.max_position_embeddings, 131072)
        self.assertEqual(float(q2_cfg.rope_theta), 1000000.0)
        rot = Qwen2RotaryEmbedding(config=q2_cfg)
        cos, sin = rot(torch.zeros((1, 8, 128), dtype=torch.float32), torch.arange(8)[None, :])
        self.assertEqual(tuple(cos.shape), (1, 8, 128))
        self.assertEqual(tuple(sin.shape), (1, 8, 128))

        # Verify complete verbatim Apache-2.0 LICENSE includes patent-litigation termination clause
        lic_src = (REPO_ROOT / "LICENSE").read_text()
        self.assertIn("institute patent litigation", lic_src)
        self.assertIn("APPENDIX: How to apply the Apache License", lic_src)
        self.assertIn("Stephen Casella", lic_src)

    def test_07_benchmark_figure_generator_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "benchmarks" / "stats_and_figures.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stats_and_figures.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    def test_08_full_bitter_lesson_ast_purity_and_zero_local_paths(self) -> None:
        banned_imports = {"re"}
        forbidden_literals = [
            "svc-",
            "pkg/",
            ".go",
            ".cpp",
            "SECURITY.md",
            "open_issue_count",
            "modified_src_count",
            "kitchen",
            "bathroom",
            "bedroom",
            "garden",
            "hallway",
            "office",
            "Mary",
            "John",
            "Sandra",
            "Daniel",
            "VAR ",
            "ASSIGN:",
            "COPY:",
        ]
        neural_modules = [
            REPO_ROOT / "register_lora" / "torch_engine.py",
            REPO_ROOT / "register_lora" / "torch_128k.py",
            REPO_ROOT / "register_lora" / "torch_trainer.py",
            REPO_ROOT / "register_lora" / "mlx_engine.py",
            REPO_ROOT / "register_lora" / "trainer.py",
            REPO_ROOT / "benchmarks" / "register_lora_torch.py",
            REPO_ROOT / "benchmarks" / "torch_trainer.py",
            REPO_ROOT / "benchmarks" / "baselines.py",
        ]
        for py in neural_modules:
            src = py.read_text()
            for pat in forbidden_literals:
                self.assertNotIn(pat, src, f"Bitter-Lesson literal '{pat}' found in {py.relative_to(REPO_ROOT)}")
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, banned_imports, f"Banned import {alias.name} in {py.name}")
                elif isinstance(node, ast.ImportFrom) and node.module in banned_imports:
                    self.fail(f"Banned from-import {node.module} in {py.name}")

        # Zero hardcoded local macOS user paths anywhere in the repository text files
        local_user_prefix = "/" + "Users" + "/"
        for ext in ("*.py", "*.md", "*.tex", "*.toml", "*.cff"):
            for f in sorted(REPO_ROOT.rglob(ext)):
                if ".git" in f.parts:
                    continue
                self.assertNotIn(local_user_prefix, f.read_text(), f"Hardcoded user path in {f.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    unittest.main()
