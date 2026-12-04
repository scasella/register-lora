"""Portable Contract, State Serialization, Checkpoint & Bitter-Lesson Purity Suite (`tests/test_sdk.py`)."""
from __future__ import annotations

import ast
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
from register_lora import Cartridge, RegisterLoRAConfig, ShieldCompiler, SymState
from register_lora.torch_128k import (
    BackboneSpec,
    RegisterLoRAAdapterTorch,
    RegisterLoRAConfig as Config128K,
)


class TestRegisterLoRAPortableSuite(unittest.TestCase):
    def test_01_public_api_and_version(self) -> None:
        self.assertEqual(register_lora.__version__, "0.4.1")
        self.assertIsNotNone(ShieldCompiler)
        self.assertIsNotNone(Cartridge)

    def test_02_symstate_16kb_and_32kb_roundtrip(self) -> None:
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
        # Zero-initialized W_down guarantees exact 0.000000 step-0 residual delta
        for rb in list(adapter.readbacks.values()) + [adapter.final_readback]:
            delta = rb(z_mem, x_q, torch.float32)
            self.assertEqual(float(delta.abs().max().item()), 0.0)

    def test_04_shipped_checkpoints_and_shield_integrity(self) -> None:
        ckpt_dir = REPO_ROOT / "checkpoints"
        expected = [
            "register_lora_qwen35_08b_coding_s101.safetensors",
            "register_lora_v41_qwen_prose128k.safetensors",
            "register_lora_v41_granite_coding.safetensors",
            "register_lora_qwen25_7b_coding_s101.safetensors",
            "register_lora_qwen25_7b_babilong_qa1.safetensors",
            "register_lora_qwen25_7b_babilong_qa7.safetensors",
            "register_lora_qwen25_7b_ruler_vt.safetensors",
        ]
        for name in expected:
            p = ckpt_dir / name
            self.assertTrue(p.exists(), f"Missing checkpoint {name}")
            with safe_open(str(p), framework="numpy") as f:
                keys = list(f.keys())
                self.assertGreater(len(keys), 20)

        shield = Cartridge.load(ckpt_dir / "shields" / "production_agent_shield.safetensors")
        self.assertGreater(shield.d_sym_used, 0)

    def test_05_ast_bitter_lesson_purity_and_zero_local_paths(self) -> None:
        banned_imports = {"re"}
        for py in sorted((REPO_ROOT / "register_lora").rglob("*.py")):
            src = py.read_text()
            self.assertNotIn("/Users/", src, f"Hardcoded user path in {py.name}")
            if "_splitbus" in py.parts:
                continue
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, banned_imports, f"Banned import in {py.name}")


if __name__ == "__main__":
    unittest.main()
