#!/usr/bin/env python3
"""Master GPU Experimental Runner for Main-Track Conference Submission (`run_colab_experiments.py`).

Executes all three reviewer-proof pillars cleanly on NVIDIA H100 / A100 GPUs via Colab CLI,
saving incremental JSON telemetry to `/content/work/results_conference.json` after EVERY sub-stage:
  - `pillar1`: `Qwen/Qwen3.5-0.8B` 3-seed (`101, 202, 303`) Coding Compaction (`RegisterLoRA` 16.04 KB,
               `RMT-LoRA` 32.0 KB, `MatchedLoRA` Full-KV / Zero-KV / `Native-SSM Carry`, Stock) +
               3-seed `mean ± std`, paired 95% bootstrap CIs, exact paired McNemar p-values.
  - `pillar2`: `Qwen/Qwen2.5-7B-Instruct` (`7.6B`, 28L GQA, D=3584) step-0 parity, 3-seed Coding
               Compaction (`RegisterLoRA`, `RMT-LoRA`, `MatchedLoRA` Full-KV/Zero-KV, Stock Zero-KV &
               Rolling `/compact`) + Held-out 200-text `WikiText-2` live-cache collateral audit.
  - `pillar3_babilong`: Official `BABILong` (`RMT-team/babilong`, `qa1` & `qa7`) `4K -> 128K` on
               `Qwen/Qwen2.5-7B-Instruct` (`RegisterLoRA` 32.04 KB KV-overwrite vs `RMT-LoRA` 112 KB,
               `Sliding-4K`, `Full-KV`, and Stock) + 128K gate/drift traces.
  - `pillar3_ruler`: `RULER` Variable Tracking (`VT`) multi-hop chains `4K -> 128K` on
               `Qwen/Qwen2.5-7B-Instruct` (`RegisterLoRA` 32.04 KB vs `RMT-LoRA` 112 KB, `Sliding-4K`,
               `Full-KV`, and Stock) + 128K gate/drift traces.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

WORK_ROOT = Path(os.environ.get("CONFERENCE_WORK_ROOT", "/content/work"))
if str(WORK_ROOT) not in sys.path:
    sys.path.insert(0, str(WORK_ROOT))

from benchmarks.baselines import (
    MatchedLoRATorch,
    RMTLoRATorch,
    eval_teacher_forced_nll_torch,
    train_matched_lora_torch,
    train_rmt_lora_torch,
)
from benchmarks.benchmarks_128k import (
    babilong_episode_to_full_training_multi,
    babilong_episode_to_zero_kv,
    build_babilong_train_episodes,
    build_ruler_vt_datasets,
    coding_to_full_training_tokens,
    coding_to_zero_kv_chunks,
    eval_babilong_horizon_torch,
    eval_coding_suite_torch,
    eval_ruler_horizon_torch,
    load_disjoint_training_prose,
    load_general_mix_and_wikitext_eval,
    load_official_babilong_splits,
    paired_mcnemar_and_bootstrap,
    ruler_episode_to_full_training_multi,
    ruler_episode_to_zero_kv,
    summarize_multiseed,
)
from benchmarks.register_lora_torch import (
    RegisterLoRAConfig,
    RegisterLoRATorch,
    detect_torch_backbone,
)
from benchmarks.torch_trainer import (
    FrozenChunkPoolCacheTorch,
    FrozenPrefixCacheTorch,
    RegisterLoRATrainerTorch,
    cleanup_torch,
)
from benchmarks.coding_compaction_env import (
    SYSTEM_PROMPT as CODING_SYSTEM_PROMPT,
    build_coding_compaction_datasets,
    grade_coding_json,
)

RESULTS_PATH = WORK_ROOT / "results_conference.json"
CKPT_DIR = WORK_ROOT / "checkpoints"
GEN_PRESERVE_PATH = Path(os.environ.get("GENERAL_PRESERVE_JSONL", str(WORK_ROOT / "general_preserve.jsonl")))


def ensure_general_preserve_jsonl(path: Path) -> Path:
    """Build a fallback `general_preserve.jsonl` from HuggingFace `wikitext-2-raw-v1` (test) + `gsm8k` (test) if missing.

    Note: Pass the pre-built corpus via `--general-preserve` to match original row order exactly;
    otherwise this fallback builds a clean self-contained corpus from the same upstream splits
    (`Salesforce/wikitext` test + `openai/gsm8k` test).
    """
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset

    rows: List[Dict[str, Any]] = []
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    for r in wt:
        t = str(r["text"]).strip()
        if len(t) >= 120 and not t.startswith("="):
            rows.append({"source": "wiki", "text": t})
            if len(rows) >= 500:
                break
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    n_gsm = 0
    for r in gsm:
        rows.append(
            {
                "source": "gsm8k",
                "messages": [
                    {"role": "system", "content": "Solve the math problem step by step."},
                    {"role": "user", "content": str(r["question"]).strip()},
                ],
                "reference": str(r["answer"]).strip(),
            }
        )
        n_gsm += 1
        if n_gsm >= 400:
            break
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    print(f"  [DataBuilder] Generated fallback {path} ({len(rows)} rows from HF wikitext/test + gsm8k/test)", flush=True)
    return path

SEEDS = [101, 202, 303]
CODING_SUMMARY_KEYS = (
    "json_valid_pct",
    "action_acc_pct",
    "count_acc_pct",
    "dirty_acc_pct",
    "exact_all_pct",
    "dup_subset_count_pct",
    "tok_per_sec",
    "peak_vram_gib",
)


def load_results() -> Dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {}


def save_results(data: Dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(data, indent=2))
    print(f"  [Saved] {RESULTS_PATH} ({RESULTS_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


def get_gpu_env_info() -> Dict[str, Any]:
    import transformers

    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_vram_gib"] = round(props.total_memory / (1024**3), 2)
    return info


def load_hf_backbone(model_id: str, enable_yarn_128k: bool = False) -> Tuple[torch.nn.Module, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    print(f"\n[ModelLoader] Loading frozen {model_id} in torch.bfloat16...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    mtype = str(getattr(cfg, "model_type", "")).lower()

    if enable_yarn_128k and "qwen2" in mtype:
        # Official Qwen2.5-7B-Instruct 128K YaRN RoPE scaling for Full-KV baseline fairness
        rope_theta = float(
            getattr(cfg, "rope_theta", None)
            or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 1000000.0)
        )
        yarn_cfg = {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
            "rope_theta": rope_theta,
        }
        if hasattr(cfg, "rope_parameters"):
            cfg.rope_parameters = yarn_cfg
        else:
            cfg.rope_scaling = {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
        cfg.rope_theta = rope_theta
        cfg.max_position_embeddings = 131072

    attn_impl = "sdpa"
    if "qwen3_5" in mtype:
        from transformers import Qwen3_5ForConditionalGeneration

        hf_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, config=cfg, dtype=torch.bfloat16, attn_implementation=attn_impl
        )
    else:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id, config=cfg, dtype=torch.bfloat16, attn_implementation=attn_impl
        )
    hf_model.to("cuda")
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    print(
        f"[ModelLoader] Loaded {model_id} on {torch.cuda.get_device_name(0)} in {time.perf_counter()-t0:.1f}s "
        f"(VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB)",
        flush=True,
    )
    return hf_model, tok


@torch.inference_mode()
def inspect_register_gates(model: RegisterLoRATorch, parsed_eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    op_names = ("NOOP", "INC", "DEC", "RESET", "FLIP")
    alu_ops, assoc_g, assoc_b, assoc_er = [], [], [], []
    for ep in parsed_eps:
        sym = model.make_sym_state(1)
        for ch in ep["event_chunks"]:
            sym, dbg = model.ingest_chunk(ch, sym, return_debug=True)
            alu_ops.append(dbg["alu"]["op_idx"].cpu().numpy().ravel())
            assoc_g.append(dbg["assoc"]["g_m"].cpu().numpy().ravel())
            assoc_b.append(dbg["assoc"]["beta_m"].cpu().numpy().ravel())
            assoc_er.append(dbg["assoc"]["m_erase"].cpu().numpy().ravel())
    ops = np.concatenate(alu_ops)
    gg = np.concatenate(assoc_g)
    bb = np.concatenate(assoc_b)
    er = np.concatenate(assoc_er)
    return {
        "n_chunk_ticks": int(len(gg) // model.n_heads),
        "alu_op_fracs": {op_names[i]: round(float((ops == i).mean()), 4) for i in range(5)},
        "assoc_hold_frac": round(float((np.abs(gg - 1.0) < 1e-4).mean()), 4),
        "assoc_reset_frac": round(float((np.abs(gg) < 1e-4).mean()), 4),
        "assoc_nowrite_frac": round(float((np.abs(bb) < 1e-4).mean()), 4),
        "assoc_write1_frac": round(float((np.abs(bb - 1.0) < 1e-4).mean()), 4),
        "assoc_erase_zero_frac": round(float((er < 0.05).mean()), 4),
    }


def verify_step0_and_suffix_parity(hf_model: torch.nn.Module, tok: Any, config: Optional[RegisterLoRAConfig] = None) -> Dict[str, Any]:
    ids = torch.tensor([tok.encode("System status check: verify zero-diff parity at initialization.", add_special_tokens=False)], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        stock_logits = hf_model(input_ids=ids, use_cache=False).logits.float()
    eng = RegisterLoRATorch(hf_model, tokenizer=tok, config=config, device="cuda")
    with torch.inference_mode():
        hook_logits = eng.query_chunk_logits(ids).float()
        diff_hook = float((hook_logits - stock_logits).abs().max().item())
        x0, xtap, h_pre = eng.extract_prefix_features(ids)
        z, _ = eng.adapter_module.build_query_readout(eng.make_sym_state(1), x0, xtap)
        suf_logits = eng.project_logits(eng.forward_suffix_hidden(h_pre, z)).float()
        diff_suf = float((suf_logits - stock_logits).abs().max().item())
    n_params = eng.trainable_param_count()
    eng.detach()
    del eng
    cleanup_torch()
    assert diff_hook == 0.0, f"Step-0 hook logit diff must be 0.000000, got {diff_hook}"
    assert diff_suf < 1e-2, f"Suffix parity mismatch: {diff_suf}"
    return {
        "step0_hook_max_abs_diff": diff_hook,
        "step0_suffix_max_abs_diff": round(diff_suf, 6),
        "register_lora_params": n_params,
    }


# ==============================================================================
# PILLAR 1: Qwen3.5-0.8B 3-Seed Multi-Baseline Coding Compaction + Native-SSM
# ==============================================================================


def run_pillar1_qwen35_multiseed(results: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("PILLAR 1: QWEN3.5-0.8B 3-SEED CODING COMPACTION (RegisterLoRA vs RMT-LoRA vs Native-SSM vs Full-KV)")
    print("=" * 88, flush=True)

    hf_model, tok = load_hf_backbone("Qwen/Qwen3.5-0.8B")
    spec, _ = detect_torch_backbone(hf_model, tokenizer=tok)
    ds = build_coding_compaction_datasets(n_train=1400, n_eval_id=100, n_eval_ood_med=100, n_eval_ood_long=100, seed=20261202)
    gen_pool, _, _ = load_general_mix_and_wikitext_eval(spec, tok, GEN_PRESERVE_PATH)

    parity = verify_step0_and_suffix_parity(hf_model, tok)
    n_reg_params = parity["register_lora_params"]
    print(f"  [Pillar 1 Parity] {parity}", flush=True)

    p1: Dict[str, Any] = results.get("pillar1_qwen35_08b_3seed", {})
    p1.update(
        {
            "backbone": "Qwen/Qwen3.5-0.8B",
            "seeds": SEEDS,
            "step0_parity": parity,
            "num_layers": spec.num_layers,
            "d_model": spec.d_model,
            "tap_layer": spec.tap_layer,
            "readback_layers": list(spec.readback_layers),
        }
    )

    # 1. Stock Qwen3.5-0.8B Zero-KV
    if "stock_zero_kv" not in p1:
        p1["stock_zero_kv"] = {}
        for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
            r = eval_coding_suite_torch(hf_model, spec, tok, ds[sp], "stock_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
            p1["stock_zero_kv"][sp] = r
            print(f"  [P1 Stock Zero-KV] {sp:14s}: all={r['exact_all_pct']:5.1f}% cnt={r['count_acc_pct']:5.1f}% dirty={r['dirty_acc_pct']:5.1f}%", flush=True)
        results["pillar1_qwen35_08b_3seed"] = p1
        save_results(results)

    # 2. RegisterLoRA (16.04 KB Zero-KV) — 3 independent seeds sharing ONE FrozenPrefixCacheTorch
    train_zkv = [coding_to_zero_kv_chunks(spec, tok, ep, CODING_SYSTEM_PROMPT) for ep in ds["train"]]
    if "register_lora_seeds" not in p1 or len(p1["register_lora_seeds"]) < len(SEEDS):
        eng = RegisterLoRATorch(hf_model, tokenizer=tok, device="cuda")
        base_sha = eng.base_weight_checksum()
        prefix_cache = FrozenPrefixCacheTorch(eng, train_zkv, pad_id=spec.pad_token_id, extract_bs=32, store_on_gpu=True)
        gen_cache = FrozenChunkPoolCacheTorch(eng, gen_pool, pad_id=spec.pad_token_id, extract_bs=32, drop_last=True, store_on_gpu=True)

        reg_runs: List[Dict[str, Any]] = p1.get("register_lora_seeds", [])
        done_seeds = {r["seed"] for r in reg_runs}
        for sd in SEEDS:
            if sd in done_seeds:
                continue
            ckpt_p = CKPT_DIR / f"register_lora_qwen35_08b_coding_s{sd}.safetensors" if sd == SEEDS[0] else None
            tr = RegisterLoRATrainerTorch(eng).train(
                train_items=train_zkv,
                gen_pool=gen_pool,
                save_path=ckpt_p,
                ckpt_name=f"qwen35_coding_s{sd}",
                steps=900,
                batch_size=8,
                lr=2.5e-3,
                seed=sd,
                lambda_alu=0.038,
                lambda_assoc=0.006,
                b2_first_frac=0.12,
                hard_ce_max=0.60,
                saddle_check_step=260,
                saddle_loss_thresh=0.030,
                max_restarts=2,
                prefix_cache=prefix_cache,
                gen_cache=gen_cache,
                log_every=150,
            )
            run_rec: Dict[str, Any] = {"seed": sd, "train": tr}
            for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
                r = eval_coding_suite_torch(eng, spec, tok, ds[sp], "register_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                run_rec[sp] = r
                print(
                    f"  [P1 RegisterLoRA s={sd}] {sp:14s}: act={r['action_acc_pct']:5.1f}% cnt={r['count_acc_pct']:5.1f}% "
                    f"dirty={r['dirty_acc_pct']:5.1f}% all={r['exact_all_pct']:5.1f}% dup={r['dup_subset_count_pct']:5.1f}% "
                    f"| {r['tok_per_sec']:.0f} tok/s",
                    flush=True,
                )
            if sd == SEEDS[0]:
                run_rec["gates_ood_long"] = inspect_register_gates(
                    eng, [coding_to_zero_kv_chunks(spec, tok, ep, CODING_SYSTEM_PROMPT) for ep in ds["eval_ood_long"][:10]]
                )
            reg_runs.append(run_rec)
            p1["register_lora_seeds"] = reg_runs
            results["pillar1_qwen35_08b_3seed"] = p1
            save_results(results)

        assert eng.base_weight_checksum() == base_sha
        del prefix_cache, gen_cache
        eng.detach()
        del eng
        cleanup_torch()

    # 3. RMT-LoRA (32.0 KB Zero-KV, M=16 soft-prompt memory vectors) — 3 seeds
    if "rmt_lora_seeds" not in p1 or len(p1["rmt_lora_seeds"]) < len(SEEDS):
        rmt = RMTLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_params, n_mem_tokens=16, mem_bottleneck=32)
        p1["rmt_lora_params"] = rmt.trainable_param_count()
        p1["rmt_lora_param_delta_pct"] = round(100.0 * (p1["rmt_lora_params"] - n_reg_params) / n_reg_params, 2)
        print(
            f"  [P1 RMT-LoRA Parity] params={p1['rmt_lora_params']:,} vs RegisterLoRA={n_reg_params:,} "
            f"({p1['rmt_lora_param_delta_pct']:+.2f}%), state={rmt.state_nbytes/1024:.1f} KB",
            flush=True,
        )
        rmt_runs: List[Dict[str, Any]] = p1.get("rmt_lora_seeds", [])
        done_seeds = {r["seed"] for r in rmt_runs}
        for sd in SEEDS:
            if sd in done_seeds:
                continue
            ckpt_p = CKPT_DIR / f"rmt_lora_qwen35_08b_coding_s{sd}.safetensors" if sd == SEEDS[0] else None
            tr = train_rmt_lora_torch(
                rmt,
                train_items=train_zkv,
                gen_pool=gen_pool,
                steps=260,
                batch_size=4,
                micro_batch_size=4,
                lr=8e-4,
                seed=sd,
                ckpt_name=f"qwen35_rmt_s{sd}",
                save_path=ckpt_p,
                use_grad_checkpointing=True,
                log_every=65,
            )
            run_rec = {"seed": sd, "train": tr}
            for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
                r = eval_coding_suite_torch(rmt, spec, tok, ds[sp], "rmt_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                run_rec[sp] = r
                print(
                    f"  [P1 RMT-LoRA     s={sd}] {sp:14s}: act={r['action_acc_pct']:5.1f}% cnt={r['count_acc_pct']:5.1f}% "
                    f"dirty={r['dirty_acc_pct']:5.1f}% all={r['exact_all_pct']:5.1f}% dup={r['dup_subset_count_pct']:5.1f}% "
                    f"| {r['tok_per_sec']:.0f} tok/s",
                    flush=True,
                )
            rmt_runs.append(run_rec)
            p1["rmt_lora_seeds"] = rmt_runs
            results["pillar1_qwen35_08b_3seed"] = p1
            save_results(results)

        rmt.detach_from_base()
        del rmt
        cleanup_torch()

    # 4. MatchedLoRA (Full-KV, Zero-KV, AND Native-SSM Carry!) — 3 seeds
    train_full = [coding_to_full_training_tokens(spec, tok, ep, CODING_SYSTEM_PROMPT) for ep in ds["train"]]
    if "matched_lora_seeds" not in p1 or len(p1["matched_lora_seeds"]) < len(SEEDS):
        ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_params)
        p1["matched_lora_params"] = ml.trainable_param_count()
        p1["matched_lora_param_delta_pct"] = round(100.0 * (p1["matched_lora_params"] - n_reg_params) / n_reg_params, 2)
        print(
            f"  [P1 MatchedLoRA Parity] params={p1['matched_lora_params']:,} vs RegisterLoRA={n_reg_params:,} "
            f"({p1['matched_lora_param_delta_pct']:+.2f}%)",
            flush=True,
        )
        ml_runs: List[Dict[str, Any]] = p1.get("matched_lora_seeds", [])
        done_seeds = {r["seed"] for r in ml_runs}
        for sd in SEEDS:
            if sd in done_seeds:
                continue
            tr = train_matched_lora_torch(
                ml,
                train_items=train_full,
                gen_pool=gen_pool,
                steps=240,
                batch_size=4,
                micro_batch_size=4,
                lr=8e-4,
                seed=sd,
                ckpt_name=f"qwen35_matched_s{sd}",
                use_grad_checkpointing=True,
                log_every=60,
            )
            run_rec: Dict[str, Any] = {"seed": sd, "train": tr, "full_kv": {}, "zero_kv": {}, "native_ssm": {}}
            for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
                rf = eval_coding_suite_torch(ml, spec, tok, ds[sp], "matched_full_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                rz = eval_coding_suite_torch(ml, spec, tok, ds[sp], "matched_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                rs = eval_coding_suite_torch(ml, spec, tok, ds[sp], "matched_native_ssm", CODING_SYSTEM_PROMPT, grade_coding_json)
                run_rec["full_kv"][sp] = rf
                run_rec["zero_kv"][sp] = rz
                run_rec["native_ssm"][sp] = rs
                print(
                    f"  [P1 Matched      s={sd}] {sp:14s}: FullKV={rf['exact_all_pct']:5.1f}% (cnt={rf['count_acc_pct']:5.1f}%) | "
                    f"NativeSSM={rs['exact_all_pct']:5.1f}% (cnt={rs['count_acc_pct']:5.1f}%, {rs['state_bytes']/(1024**2):.2f}MB) | "
                    f"ZeroKV={rz['exact_all_pct']:5.1f}%",
                    flush=True,
                )
            ml_runs.append(run_rec)
            p1["matched_lora_seeds"] = ml_runs
            results["pillar1_qwen35_08b_3seed"] = p1
            save_results(results)

        ml.detach_from_base()
        del ml
        cleanup_torch()

    # 5. Aggregate 3-seed mean ± std & Paired Significance Tests on OOD-Long
    p1["summary_3seed"] = {}
    for split in ("eval_id", "eval_ood_med", "eval_ood_long"):
        p1["summary_3seed"][split] = {
            "register_lora": summarize_multiseed([r[split] for r in p1["register_lora_seeds"]], CODING_SUMMARY_KEYS),
            "rmt_lora": summarize_multiseed([r[split] for r in p1["rmt_lora_seeds"]], CODING_SUMMARY_KEYS),
            "matched_full_kv": summarize_multiseed([r["full_kv"][split] for r in p1["matched_lora_seeds"]], CODING_SUMMARY_KEYS),
            "matched_native_ssm": summarize_multiseed([r["native_ssm"][split] for r in p1["matched_lora_seeds"]], CODING_SUMMARY_KEYS),
            "matched_zero_kv": summarize_multiseed([r["zero_kv"][split] for r in p1["matched_lora_seeds"]], CODING_SUMMARY_KEYS),
        }

    # Pooled paired McNemar & 95% bootstrap CI across all 300 (3 seeds x 100 episodes) on OOD-Long
    reg_ood_vec = [x for r in p1["register_lora_seeds"] for x in r["eval_ood_long"]["exact_all_vec"]]
    rmt_ood_vec = [x for r in p1["rmt_lora_seeds"] for x in r["eval_ood_long"]["exact_all_vec"]]
    fkv_ood_vec = [x for r in p1["matched_lora_seeds"] for x in r["full_kv"]["eval_ood_long"]["exact_all_vec"]]
    ssm_ood_vec = [x for r in p1["matched_lora_seeds"] for x in r["native_ssm"]["eval_ood_long"]["exact_all_vec"]]

    p1["paired_stats_ood_long"] = {
        "register_vs_full_kv_pooled300": paired_mcnemar_and_bootstrap(reg_ood_vec, fkv_ood_vec),
        "register_vs_rmt_pooled300": paired_mcnemar_and_bootstrap(reg_ood_vec, rmt_ood_vec),
        "register_vs_native_ssm_pooled300": paired_mcnemar_and_bootstrap(reg_ood_vec, ssm_ood_vec),
        "register_vs_full_kv_per_seed": [
            paired_mcnemar_and_bootstrap(
                p1["register_lora_seeds"][i]["eval_ood_long"]["exact_all_vec"],
                p1["matched_lora_seeds"][i]["full_kv"]["eval_ood_long"]["exact_all_vec"],
            )
            for i in range(len(SEEDS))
        ],
    }
    print("\n  [Pillar 1 OOD-Long 3-Seed Summary]", flush=True)
    for name, summ in p1["summary_3seed"]["eval_ood_long"].items():
        ea = summ["exact_all_pct"]
        ct = summ["count_acc_pct"]
        dt_a = summ["dirty_acc_pct"]
        print(f"    {name:20s}: ExactAll={ea['mean']:5.2f}±{ea['std']:4.2f}% | Count={ct['mean']:5.2f}±{ct['std']:4.2f}% | Dirty={dt_a['mean']:5.2f}±{dt_a['std']:4.2f}%", flush=True)
    print(f"  [Pillar 1 Paired Stats] {json.dumps(p1['paired_stats_ood_long'], indent=2)}", flush=True)

    results["pillar1_qwen35_08b_3seed"] = p1
    save_results(results)
    del hf_model, tok
    cleanup_torch()
    return p1


# ==============================================================================
# PILLAR 2: Qwen2.5-7B-Instruct (7.6B, 28L GQA, D=3584) 3-Seed + WikiText Audit
# ==============================================================================


def run_pillar2_qwen25_7b_scale(results: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("PILLAR 2: QWEN2.5-7B-INSTRUCT (7.6B, 28L GQA, D=3584) 3-SEED CODING COMPACTION + WIKITEXT AUDIT")
    print("=" * 88, flush=True)

    hf_model, tok = load_hf_backbone("Qwen/Qwen2.5-7B-Instruct")
    spec, _ = detect_torch_backbone(hf_model, tokenizer=tok)
    ds = build_coding_compaction_datasets(n_train=1400, n_eval_id=100, n_eval_ood_med=100, n_eval_ood_long=100, seed=20261202)
    gen_pool, wiki_eval_seqs, _ = load_general_mix_and_wikitext_eval(spec, tok, GEN_PRESERVE_PATH)

    parity = verify_step0_and_suffix_parity(hf_model, tok)
    n_reg_params = parity["register_lora_params"]
    print(f"  [Pillar 2 Parity] {parity}", flush=True)

    p2: Dict[str, Any] = results.get("pillar2_qwen25_7b_scale", {})
    p2.update(
        {
            "backbone": "Qwen/Qwen2.5-7B-Instruct",
            "seeds": SEEDS,
            "step0_parity": parity,
            "num_layers": spec.num_layers,
            "d_model": spec.d_model,
            "tap_layer": spec.tap_layer,
            "readback_layers": list(spec.readback_layers),
        }
    )

    # 1. Stock Qwen2.5-7B-Instruct (Zero-KV & Rolling /compact) + Stock WikiText-2 NLL
    if "stock_zero_kv" not in p2:
        p2["stock_zero_kv"] = {}
        for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
            r = eval_coding_suite_torch(hf_model, spec, tok, ds[sp], "stock_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
            p2["stock_zero_kv"][sp] = r
            print(f"  [P2 Stock Zero-KV] {sp:14s}: all={r['exact_all_pct']:5.1f}% cnt={r['count_acc_pct']:5.1f}% dirty={r['dirty_acc_pct']:5.1f}%", flush=True)
        p2["stock_rolling_compact"] = {}
        for sp, sub_n in (("eval_id", 50), ("eval_ood_med", 40), ("eval_ood_long", 40)):
            rc = eval_coding_suite_torch(hf_model, spec, tok, ds[sp][:sub_n], "stock_rolling_compact", CODING_SYSTEM_PROMPT, grade_coding_json)
            p2["stock_rolling_compact"][sp] = rc
            print(
                f"  [P2 Stock /compact] {sp:14s} (n={sub_n}): all={rc['exact_all_pct']:5.1f}% cnt={rc['count_acc_pct']:5.1f}% "
                f"dirty={rc['dirty_acc_pct']:5.1f}% | {rc['tok_per_sec']:.0f} tok/s",
                flush=True,
            )
        stock_wiki_nll, n_wiki_tok = eval_teacher_forced_nll_torch(hf_model, wiki_eval_seqs)
        p2["wikitext_200_audit"] = {
            "n_texts": len(wiki_eval_seqs),
            "n_tokens": n_wiki_tok,
            "stock_wiki_nll": round(stock_wiki_nll, 6),
        }
        print(f"  [P2 Stock WikiText-2 200-text NLL] {stock_wiki_nll:.6f} ({n_wiki_tok} tok)", flush=True)
        results["pillar2_qwen25_7b_scale"] = p2
        save_results(results)

    # 2. RegisterLoRA (16.04 KB Zero-KV) — 3 independent seeds on 7.6B!
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ext_bs_7b = 32 if vram_gib >= 36.0 else 12
    mb_7b = 2 if vram_gib >= 36.0 else 1
    train_zkv = [coding_to_zero_kv_chunks(spec, tok, ep, CODING_SYSTEM_PROMPT) for ep in ds["train"]]
    if "register_lora_seeds" not in p2 or len(p2["register_lora_seeds"]) < len(SEEDS):
        eng = RegisterLoRATorch(hf_model, tokenizer=tok, device="cuda")
        base_sha = eng.base_weight_checksum()
        prefix_cache = FrozenPrefixCacheTorch(eng, train_zkv, pad_id=spec.pad_token_id, extract_bs=ext_bs_7b, store_on_gpu=False)
        gen_cache = FrozenChunkPoolCacheTorch(eng, gen_pool, pad_id=spec.pad_token_id, extract_bs=ext_bs_7b, drop_last=True, store_on_gpu=False)

        reg_runs: List[Dict[str, Any]] = p2.get("register_lora_seeds", [])
        done_seeds = {r["seed"] for r in reg_runs}
        for sd in SEEDS:
            if sd in done_seeds:
                continue
            ckpt_p = CKPT_DIR / f"register_lora_qwen25_7b_coding_s{sd}.safetensors" if sd == SEEDS[0] else None
            tr = RegisterLoRATrainerTorch(eng).train(
                train_items=train_zkv,
                gen_pool=gen_pool,
                save_path=ckpt_p,
                ckpt_name=f"qwen25_7b_coding_s{sd}",
                steps=950,
                batch_size=8,
                lr=1.5e-3,
                seed=sd,
                lambda_alu=0.040,
                lambda_assoc=0.006,
                b2_first_frac=0.0,
                hard_ce_max=0.0,
                saddle_check_step=260,
                saddle_loss_thresh=0.035,
                max_restarts=2,
                gen_every=6,
                gen_consistency_weight=0.40,
                prefix_cache=prefix_cache,
                gen_cache=gen_cache,
                log_every=150,
            )

            # Check WikiText-2 live collateral on seed 101; run surgical calibration if live ΔNLL > 0.02
            if sd == SEEDS[0]:
                stock_w = p2["wikitext_200_audit"]["stock_wiki_nll"]
                fresh_w, _ = eval_teacher_forced_nll_torch(eng, wiki_eval_seqs, sym_state=None)
                live_sym = eng.make_sym_state(1)
                for ch in coding_to_zero_kv_chunks(spec, tok, ds["eval_ood_long"][0], CODING_SYSTEM_PROMPT)["event_chunks"]:
                    live_sym = eng.ingest_chunk(ch, live_sym)
                live_w, _ = eval_teacher_forced_nll_torch(eng, wiki_eval_seqs, sym_state=live_sym)
                print(
                    f"  [P2 WikiText Audit pre-cal] fresh_dNLL={fresh_w-stock_w:+.6f}, live_ood_long_dNLL={live_w-stock_w:+.6f}",
                    flush=True,
                )
                if (live_w - stock_w) > 0.02:
                    print("  [P2] Live ΔNLL > +0.02 -> running surgical readback calibration...", flush=True)
                    RegisterLoRATrainerTorch(eng).calibrate_readback_collateral(
                        train_items=train_zkv,
                        gen_pool=gen_pool,
                        save_path=ckpt_p,
                        steps=160,
                        batch_size=8,
                        lr=5e-4,
                        seed=sd + 500,
                        ckpt_name=f"qwen25_7b_coding_s{sd}_cal",
                    )
                    fresh_w, _ = eval_teacher_forced_nll_torch(eng, wiki_eval_seqs, sym_state=None)
                    live_sym = eng.make_sym_state(1)
                    for ch in coding_to_zero_kv_chunks(spec, tok, ds["eval_ood_long"][0], CODING_SYSTEM_PROMPT)["event_chunks"]:
                        live_sym = eng.ingest_chunk(ch, live_sym)
                    live_w, _ = eval_teacher_forced_nll_torch(eng, wiki_eval_seqs, sym_state=live_sym)
                    print(
                        f"  [P2 WikiText Audit post-cal] fresh_dNLL={fresh_w-stock_w:+.6f}, live_ood_long_dNLL={live_w-stock_w:+.6f}",
                        flush=True,
                    )
                p2["wikitext_200_audit"]["register_lora_fresh_nll"] = round(fresh_w, 6)
                p2["wikitext_200_audit"]["register_lora_fresh_delta"] = round(fresh_w - stock_w, 6)
                p2["wikitext_200_audit"]["register_lora_live_ood_long_nll"] = round(live_w, 6)
                p2["wikitext_200_audit"]["register_lora_live_ood_long_delta"] = round(live_w - stock_w, 6)

            run_rec: Dict[str, Any] = {"seed": sd, "train": tr}
            for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
                r = eval_coding_suite_torch(eng, spec, tok, ds[sp], "register_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                run_rec[sp] = r
                print(
                    f"  [P2 7.6B RegisterLoRA s={sd}] {sp:14s}: act={r['action_acc_pct']:5.1f}% cnt={r['count_acc_pct']:5.1f}% "
                    f"dirty={r['dirty_acc_pct']:5.1f}% all={r['exact_all_pct']:5.1f}% dup={r['dup_subset_count_pct']:5.1f}% "
                    f"| {r['tok_per_sec']:.0f} tok/s | {r['peak_vram_gib']:.2f} GiB",
                    flush=True,
                )
            if sd == SEEDS[0]:
                run_rec["gates_ood_long"] = inspect_register_gates(
                    eng, [coding_to_zero_kv_chunks(spec, tok, ep, CODING_SYSTEM_PROMPT) for ep in ds["eval_ood_long"][:10]]
                )
            reg_runs.append(run_rec)
            p2["register_lora_seeds"] = reg_runs
            results["pillar2_qwen25_7b_scale"] = p2
            save_results(results)

        assert eng.base_weight_checksum() == base_sha
        del prefix_cache, gen_cache
        eng.detach()
        del eng
        cleanup_torch()

    # 3. RMT-LoRA (112.0 KB Zero-KV) — 3 independent seeds on 7.6B!
    if "rmt_lora_seeds" not in p2 or len(p2["rmt_lora_seeds"]) < len(SEEDS):
        rmt = RMTLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_params, n_mem_tokens=16, mem_bottleneck=32)
        p2["rmt_lora_params"] = rmt.trainable_param_count()
        p2["rmt_lora_param_delta_pct"] = round(100.0 * (p2["rmt_lora_params"] - n_reg_params) / n_reg_params, 2)
        print(
            f"  [P2 7.6B RMT-LoRA Parity] params={p2['rmt_lora_params']:,} vs RegisterLoRA={n_reg_params:,} "
            f"({p2['rmt_lora_param_delta_pct']:+.2f}%), state={rmt.state_nbytes/1024:.1f} KB",
            flush=True,
        )
        rmt_runs: List[Dict[str, Any]] = p2.get("rmt_lora_seeds", [])
        done_seeds = {r["seed"] for r in rmt_runs}
        for sd in SEEDS:
            if sd in done_seeds:
                continue
            tr = train_rmt_lora_torch(
                rmt,
                train_items=train_zkv,
                gen_pool=gen_pool,
                steps=240,
                batch_size=4,
                micro_batch_size=mb_7b,
                lr=5e-4,
                seed=sd,
                ckpt_name=f"qwen25_7b_rmt_s{sd}",
                use_grad_checkpointing=True,
                log_every=60,
            )
            run_rec = {"seed": sd, "train": tr}
            for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
                r = eval_coding_suite_torch(rmt, spec, tok, ds[sp], "rmt_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                run_rec[sp] = r
                print(
                    f"  [P2 7.6B RMT-LoRA     s={sd}] {sp:14s}: act={r['action_acc_pct']:5.1f}% cnt={r['count_acc_pct']:5.1f}% "
                    f"dirty={r['dirty_acc_pct']:5.1f}% all={r['exact_all_pct']:5.1f}% | {r['tok_per_sec']:.0f} tok/s",
                    flush=True,
                )
            rmt_runs.append(run_rec)
            p2["rmt_lora_seeds"] = rmt_runs
            results["pillar2_qwen25_7b_scale"] = p2
            save_results(results)

        rmt.detach_from_base()
        del rmt
        cleanup_torch()

    # 4. MatchedLoRA (Full-KV & Zero-KV) — 3 independent seeds on 7.6B + WikiText-2 ΔNLL
    train_full = [coding_to_full_training_tokens(spec, tok, ep, CODING_SYSTEM_PROMPT) for ep in ds["train"]]
    if "matched_lora_seeds" not in p2 or len(p2["matched_lora_seeds"]) < len(SEEDS):
        ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_params)
        p2["matched_lora_params"] = ml.trainable_param_count()
        p2["matched_lora_param_delta_pct"] = round(100.0 * (p2["matched_lora_params"] - n_reg_params) / n_reg_params, 2)
        print(
            f"  [P2 7.6B MatchedLoRA Parity] params={p2['matched_lora_params']:,} vs RegisterLoRA={n_reg_params:,} "
            f"({p2['matched_lora_param_delta_pct']:+.2f}%)",
            flush=True,
        )
        ml_runs: List[Dict[str, Any]] = p2.get("matched_lora_seeds", [])
        done_seeds = {r["seed"] for r in ml_runs}
        for sd in SEEDS:
            if sd in done_seeds:
                continue
            tr = train_matched_lora_torch(
                ml,
                train_items=train_full,
                gen_pool=gen_pool,
                steps=240,
                batch_size=4,
                micro_batch_size=mb_7b,
                lr=4e-4,
                seed=sd,
                ckpt_name=f"qwen25_7b_matched_s{sd}",
                use_grad_checkpointing=True,
                log_every=60,
            )
            if sd == SEEDS[0]:
                stock_w = p2["wikitext_200_audit"]["stock_wiki_nll"]
                ml_w, _ = eval_teacher_forced_nll_torch(ml, wiki_eval_seqs)
                p2["wikitext_200_audit"]["matched_lora_nll"] = round(ml_w, 6)
                p2["wikitext_200_audit"]["matched_lora_delta"] = round(ml_w - stock_w, 6)
                print(f"  [P2 MatchedLoRA WikiText-2 ΔNLL] {ml_w - stock_w:+.6f}", flush=True)

            run_rec = {"seed": sd, "train": tr, "full_kv": {}, "zero_kv": {}}
            for sp in ("eval_id", "eval_ood_med", "eval_ood_long"):
                rf = eval_coding_suite_torch(ml, spec, tok, ds[sp], "matched_full_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                rz = eval_coding_suite_torch(ml, spec, tok, ds[sp], "matched_zero_kv", CODING_SYSTEM_PROMPT, grade_coding_json)
                run_rec["full_kv"][sp] = rf
                run_rec["zero_kv"][sp] = rz
                print(
                    f"  [P2 7.6B Matched      s={sd}] {sp:14s}: FullKV={rf['exact_all_pct']:5.1f}% (cnt={rf['count_acc_pct']:5.1f}%, "
                    f"kv={rf['state_bytes']/(1024**2):.1f}MB, {rf['tok_per_sec']:.0f} tok/s) | ZeroKV={rz['exact_all_pct']:5.1f}%",
                    flush=True,
                )
            ml_runs.append(run_rec)
            p2["matched_lora_seeds"] = ml_runs
            results["pillar2_qwen25_7b_scale"] = p2
            save_results(results)

        ml.detach_from_base()
        del ml
        cleanup_torch()

    # 5. Aggregate 3-seed summary + paired significance tests on 7.6B OOD-Long
    p2["summary_3seed"] = {}
    for split in ("eval_id", "eval_ood_med", "eval_ood_long"):
        p2["summary_3seed"][split] = {
            "register_lora": summarize_multiseed([r[split] for r in p2["register_lora_seeds"]], CODING_SUMMARY_KEYS),
            "rmt_lora": summarize_multiseed([r[split] for r in p2["rmt_lora_seeds"]], CODING_SUMMARY_KEYS),
            "matched_full_kv": summarize_multiseed([r["full_kv"][split] for r in p2["matched_lora_seeds"]], CODING_SUMMARY_KEYS),
            "matched_zero_kv": summarize_multiseed([r["zero_kv"][split] for r in p2["matched_lora_seeds"]], CODING_SUMMARY_KEYS),
        }

    reg_v = [x for r in p2["register_lora_seeds"] for x in r["eval_ood_long"]["exact_all_vec"]]
    rmt_v = [x for r in p2["rmt_lora_seeds"] for x in r["eval_ood_long"]["exact_all_vec"]]
    fkv_v = [x for r in p2["matched_lora_seeds"] for x in r["full_kv"]["eval_ood_long"]["exact_all_vec"]]
    p2["paired_stats_ood_long"] = {
        "register_vs_full_kv_pooled300": paired_mcnemar_and_bootstrap(reg_v, fkv_v),
        "register_vs_rmt_pooled300": paired_mcnemar_and_bootstrap(reg_v, rmt_v),
    }
    print("\n  [Pillar 2 7.6B OOD-Long 3-Seed Summary]", flush=True)
    for name, summ in p2["summary_3seed"]["eval_ood_long"].items():
        ea = summ["exact_all_pct"]
        ct = summ["count_acc_pct"]
        dt_a = summ["dirty_acc_pct"]
        print(f"    {name:20s}: ExactAll={ea['mean']:5.2f}±{ea['std']:4.2f}% | Count={ct['mean']:5.2f}±{ct['std']:4.2f}% | Dirty={dt_a['mean']:5.2f}±{dt_a['std']:4.2f}%", flush=True)

    results["pillar2_qwen25_7b_scale"] = p2
    save_results(results)
    del hf_model, tok
    cleanup_torch()
    return p2


# ==============================================================================
# PILLAR 3A: Official `BABILong` (`4K -> 128K`, `qa1` & `qa7`) on Qwen2.5-7B
# ==============================================================================


def run_pillar3_babilong(results: Dict[str, Any], tasks: Tuple[str, ...] = ("qa1", "qa7"), n_eval: int = 50) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("PILLAR 3A: OFFICIAL BABILONG (4K -> 128K) ON QWEN2.5-7B-INSTRUCT (32.04 KB KV-OVERWRITE)")
    print("=" * 88, flush=True)

    hf_model, tok = load_hf_backbone("Qwen/Qwen2.5-7B-Instruct", enable_yarn_128k=True)
    spec, _ = detect_torch_backbone(hf_model, tokenizer=tok)
    gen_pool, _, _ = load_general_mix_and_wikitext_eval(spec, tok, GEN_PRESERVE_PATH)

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ext_bs_7b = 32 if vram_gib >= 36.0 else 12
    mb_7b = 2 if vram_gib >= 36.0 else 1
    horizons = ("4k", "16k", "32k", "64k", "128k")
    p3b: Dict[str, Any] = results.get("pillar3_babilong_128k", {"backbone": "Qwen/Qwen2.5-7B-Instruct", "tasks": {}})
    cfg_kv = RegisterLoRAConfig(d_v=8, learned_value_slots=True)

    for task in tasks:
        print(f"\n--- [Pillar 3A | BABILong Task `{task}`] ---", flush=True)
        official_splits = load_official_babilong_splits(task=task, horizons=horizons, max_per_horizon=n_eval)
        sample_eval_texts = [r["input"] for r in official_splits["4k"][:15]] + [r["input"] for r in official_splits["16k"][:10]]
        train_prose = load_disjoint_training_prose(tok, GEN_PRESERVE_PATH, babilong_eval_samples=sample_eval_texts, min_chunks=1600)
        bg_prose_ids = [tok.encode(t, add_special_tokens=False) for t in train_prose[:1200]]

        train_eps = build_babilong_train_episodes(task=task, prose_chunks=train_prose, n_train=1200, seed=20261220 + (1 if task == "qa1" else 7))
        train_zkv = [babilong_episode_to_zero_kv(spec, tok, ep) for ep in train_eps]
        train_full = [seq for ep in train_eps for seq in babilong_episode_to_full_training_multi(spec, tok, ep)]

        task_res: Dict[str, Any] = p3b["tasks"].get(task, {})

        # 1. RegisterLoRA (32.04 KB Zero-KV, learned_value_slots=True, d_v=8)
        if "register_lora" not in task_res:
            eng = RegisterLoRATorch(hf_model, tokenizer=tok, config=cfg_kv, device="cuda")
            n_reg_kv = eng.trainable_param_count()
            ckpt_p = CKPT_DIR / f"register_lora_qwen25_7b_babilong_{task}.safetensors"
            tr = RegisterLoRATrainerTorch(eng).train(
                train_items=train_zkv,
                gen_pool=gen_pool,
                bg_prose_pool=bg_prose_ids,
                save_path=ckpt_p,
                ckpt_name=f"qwen25_7b_babilong_{task}",
                steps=1100,
                batch_size=12,
                bg_batch_size=8,
                lr=2.0e-3,
                seed=2026301 if task == "qa1" else 2026307,
                lambda_alu=0.025,
                lambda_assoc=0.012,
                lambda_bg=0.16,
                bg_start_frac=0.30,
                b2_first_frac=0.18,
                hard_ce_max=0.60,
                saddle_check_step=300,
                saddle_loss_thresh=0.65,
                max_restarts=1,
                extract_bs=ext_bs_7b,
                log_every=150,
            )
            reg_eval: Dict[str, Any] = {"train": tr, "trainable_params": n_reg_kv, "state_bytes": cfg_kv.state_nbytes}
            for hz in horizons:
                r = eval_babilong_horizon_torch(
                    eng, spec, tok, official_splits[hz], mode="register_zero_kv",
                    capture_gate_trace=(hz == "128k" and task == "qa1"),
                )
                reg_eval[hz] = r
                print(
                    f"  [BABILong {task} | RegisterLoRA 32KB | {hz:4s}] acc={r['acc_pct']:5.1f}% "
                    f"(n={r['n_completed']}/{r['n_target']}, avg_tok={r['avg_stream_tokens']:.0f}) | "
                    f"{r['tok_per_sec']:.0f} tok/s | {r['peak_vram_gib']:.2f} GiB",
                    flush=True,
                )
            task_res["register_lora"] = reg_eval
            p3b["tasks"][task] = task_res
            results["pillar3_babilong_128k"] = p3b
            save_results(results)
            eng.detach()
            del eng
            cleanup_torch()

        n_reg_kv = task_res["register_lora"]["trainable_params"]

        # 2. RMT-LoRA (112.0 KB Zero-KV, M=16 soft-prompt vectors)
        if "rmt_lora" not in task_res:
            rmt = RMTLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv, n_mem_tokens=16, mem_bottleneck=32)
            tr = train_rmt_lora_torch(
                rmt,
                train_items=train_zkv,
                gen_pool=gen_pool,
                steps=220,
                batch_size=4,
                micro_batch_size=mb_7b,
                lr=5e-4,
                seed=2026311 if task == "qa1" else 2026317,
                ckpt_name=f"qwen25_7b_babilong_{task}_rmt",
                use_grad_checkpointing=True,
                log_every=55,
            )
            rmt_eval: Dict[str, Any] = {"train": tr, "trainable_params": rmt.trainable_param_count(), "state_bytes": rmt.state_nbytes}
            for hz in horizons:
                sub_rows = official_splits[hz] if hz in ("4k", "16k", "32k") else official_splits[hz][:25]
                r = eval_babilong_horizon_torch(
                    rmt, spec, tok, sub_rows, mode="rmt_zero_kv",
                    max_wall_seconds=200.0 if hz in ("64k", "128k") else None,
                    capture_gate_trace=(hz == "128k" and task == "qa1"),
                )
                rmt_eval[hz] = r
                print(
                    f"  [BABILong {task} | RMT-LoRA 112KB   | {hz:4s}] acc={r['acc_pct']:5.1f}% "
                    f"(n={r['n_completed']}/{r['n_target']}) | {r['tok_per_sec']:.0f} tok/s",
                    flush=True,
                )
            task_res["rmt_lora"] = rmt_eval
            p3b["tasks"][task] = task_res
            results["pillar3_babilong_128k"] = p3b
            save_results(results)
            rmt.detach_from_base()
            del rmt
            cleanup_torch()

        # 3. MatchedLoRA (Sliding-4K & Full-KV, matched multi-query supervision) + Stock Qwen2.5-7B
        if "matched_lora_full_kv" not in task_res:
            ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv)
            tr = train_matched_lora_torch(
                ml,
                train_items=train_full,
                gen_pool=gen_pool,
                steps=280,
                batch_size=4,
                micro_batch_size=mb_7b,
                lr=4e-4,
                seed=2026321 if task == "qa1" else 2026327,
                ckpt_name=f"qwen25_7b_babilong_{task}_matched_multiq",
                use_grad_checkpointing=True,
                log_every=70,
            )
            sl_eval: Dict[str, Any] = {"train": tr, "trainable_params": ml.trainable_param_count()}
            fk_eval: Dict[str, Any] = {"train": tr, "trainable_params": ml.trainable_param_count()}
            for hz in horizons:
                rs = eval_babilong_horizon_torch(ml, spec, tok, official_splits[hz], mode="matched_sliding_4k")
                sl_eval[hz] = rs
                fk_rows = official_splits[hz] if hz in ("4k", "16k", "32k") else official_splits[hz][: (20 if hz == "64k" else 10)]
                rf = eval_babilong_horizon_torch(
                    ml, spec, tok, fk_rows, mode="matched_full_kv",
                    max_wall_seconds=180.0 if hz in ("64k", "128k") else None,
                )
                fk_eval[hz] = rf
                print(
                    f"  [BABILong {task} | MatchedLoRA      | {hz:4s}] Slide4K={rs['acc_pct']:5.1f}% | "
                    f"FullKV={rf['acc_pct']:5.1f}% (n={rf['n_completed']}/{rf['n_target']}, kv={rf['state_mb']:.1f}MB, "
                    f"vram={rf['peak_vram_gib']:.1f}GiB, status={rf['status']})",
                    flush=True,
                )
            task_res["matched_lora_sliding_4k"] = sl_eval
            task_res["matched_lora_full_kv"] = fk_eval
            ml.detach_from_base()
            del ml
            cleanup_torch()

            # Stock Qwen2.5-7B Full-KV (official YaRN 128K!) & Zero-KV reference
            st_fk: Dict[str, Any] = {}
            st_zk: Dict[str, Any] = {}
            for hz in horizons:
                st_rows = official_splits[hz][:25] if hz in ("4k", "16k", "32k") else official_splits[hz][: (15 if hz == "64k" else 8)]
                st_fk[hz] = eval_babilong_horizon_torch(
                    hf_model, spec, tok, st_rows, mode="stock_full_kv",
                    max_wall_seconds=150.0 if hz in ("64k", "128k") else None,
                )
                if hz == "4k":
                    st_zk[hz] = eval_babilong_horizon_torch(hf_model, spec, tok, official_splits[hz], mode="stock_zero_kv")
                print(
                    f"  [BABILong {task} | Stock 7B Full-KV | {hz:4s}] acc={st_fk[hz]['acc_pct']:5.1f}% "
                    f"(n={st_fk[hz]['n_completed']}/{st_fk[hz]['n_target']}, kv={st_fk[hz]['state_mb']:.1f}MB)",
                    flush=True,
                )
            task_res["stock_full_kv"] = st_fk
            task_res["stock_zero_kv"] = st_zk

            p3b["tasks"][task] = task_res
            results["pillar3_babilong_128k"] = p3b
            save_results(results)

    del hf_model, tok
    cleanup_torch()
    return p3b


# ==============================================================================
# PILLAR 3B: `RULER` Variable Tracking (`VT`, `4K -> 128K`) on Qwen2.5-7B
# ==============================================================================


def run_pillar3_ruler_vt(results: Dict[str, Any], n_eval: int = 50) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("PILLAR 3B: RULER VARIABLE TRACKING (VT, 4K -> 128K) ON QWEN2.5-7B-INSTRUCT (32.04 KB)")
    print("=" * 88, flush=True)

    hf_model, tok = load_hf_backbone("Qwen/Qwen2.5-7B-Instruct", enable_yarn_128k=True)
    spec, _ = detect_torch_backbone(hf_model, tokenizer=tok)
    gen_pool, _, extra_wiki = load_general_mix_and_wikitext_eval(spec, tok, GEN_PRESERVE_PATH)

    all_prose = load_disjoint_training_prose(tok, GEN_PRESERVE_PATH, min_chunks=2400, seed=20261240)
    # Strictly split prose 65% train / 35% eval!
    split_idx = int(0.65 * len(all_prose))
    train_prose = all_prose[:split_idx]
    eval_prose = all_prose[split_idx:]
    bg_prose_ids = [tok.encode(t, add_special_tokens=False) for t in train_prose[:1200]]

    ds = build_ruler_vt_datasets(train_prose, eval_prose, n_train=1400, n_eval_per_horizon=n_eval, seed=20261231)
    train_zkv = [ruler_episode_to_zero_kv(spec, tok, ep) for ep in ds["train"]]
    train_full = [seq for ep in ds["train"] for seq in ruler_episode_to_full_training_multi(spec, tok, ep)]

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ext_bs_7b = 32 if vram_gib >= 36.0 else 12
    mb_7b = 2 if vram_gib >= 36.0 else 1
    horizons = ("4k", "16k", "32k", "64k", "128k", "128k_true")
    cfg_kv = RegisterLoRAConfig(d_v=8, learned_value_slots=True)
    p3r: Dict[str, Any] = results.get("pillar3_ruler_vt_128k", {"backbone": "Qwen/Qwen2.5-7B-Instruct"})

    # 1. RegisterLoRA (32.04 KB Zero-KV, dual read/write key + gated copy!)
    if "register_lora" not in p3r:
        eng = RegisterLoRATorch(hf_model, tokenizer=tok, config=cfg_kv, device="cuda")
        n_reg_kv = eng.trainable_param_count()
        ckpt_p = CKPT_DIR / "register_lora_qwen25_7b_ruler_vt.safetensors"
        tr = RegisterLoRATrainerTorch(eng).train(
            train_items=train_zkv,
            gen_pool=gen_pool,
            bg_prose_pool=bg_prose_ids,
            save_path=ckpt_p,
            ckpt_name="qwen25_7b_ruler_vt",
            steps=2200,
            batch_size=12 if vram_gib >= 36.0 else 8,
            bg_batch_size=8 if vram_gib >= 36.0 else 6,
            lr=2.6e-3,
            seed=2026351,
            lambda_alu=0.015,
            lambda_assoc=0.010,
            lambda_bg=0.14,
            bg_start_frac=0.35,
            b2_first_frac=0.22,
            hard_ce_max=0.60,
            saddle_check_step=700,
            saddle_loss_thresh=1.25,
            max_restarts=1,
            extract_bs=ext_bs_7b,
            log_every=150,
        )
        reg_eval: Dict[str, Any] = {"train": tr, "trainable_params": n_reg_kv, "state_bytes": cfg_kv.state_nbytes}
        for hz in horizons:
            r = eval_ruler_horizon_torch(
                eng, spec, tok, ds[hz], mode="register_zero_kv", capture_gate_trace=(hz == "128k")
            )
            reg_eval[hz] = r
            print(
                f"  [RULER-VT | RegisterLoRA 32KB | {hz:4s}] acc={r['acc_pct']:5.1f}% "
                f"(n={r['n_completed']}/{r['n_target']}, avg_tok={r['avg_stream_tokens']:.0f}) | "
                f"{r['tok_per_sec']:.0f} tok/s | {r['peak_vram_gib']:.2f} GiB",
                flush=True,
            )
        p3r["register_lora"] = reg_eval
        results["pillar3_ruler_vt_128k"] = p3r
        save_results(results)
        eng.detach()
        del eng
        cleanup_torch()

    n_reg_kv = p3r["register_lora"]["trainable_params"]

    # 2. RMT-LoRA (112.0 KB Zero-KV)
    if "rmt_lora" not in p3r:
        rmt = RMTLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv, n_mem_tokens=16, mem_bottleneck=32)
        tr = train_rmt_lora_torch(
            rmt,
            train_items=train_zkv,
            gen_pool=gen_pool,
            steps=240,
            batch_size=4,
            micro_batch_size=mb_7b,
            lr=5e-4,
            seed=2026361,
            ckpt_name="qwen25_7b_ruler_vt_rmt_multiq",
            use_grad_checkpointing=True,
            bptt_window=4,
            log_every=60,
        )
        rmt_eval: Dict[str, Any] = {"train": tr, "trainable_params": rmt.trainable_param_count(), "state_bytes": rmt.state_nbytes}
        for hz in horizons:
            sub_eps = ds[hz] if hz in ("4k", "16k", "32k") else ds[hz][:25]
            r = eval_ruler_horizon_torch(
                rmt, spec, tok, sub_eps, mode="rmt_zero_kv",
                max_wall_seconds=180.0 if hz in ("64k", "128k", "128k_true") else None,
                capture_gate_trace=(hz == "128k"),
            )
            rmt_eval[hz] = r
            print(
                f"  [RULER-VT | RMT-LoRA 112KB   | {hz:4s}] acc={r['acc_pct']:5.1f}% (n={r['n_completed']}/{r['n_target']}) | "
                f"{r['tok_per_sec']:.0f} tok/s",
                flush=True,
            )
        p3r["rmt_lora"] = rmt_eval
        results["pillar3_ruler_vt_128k"] = p3r
        save_results(results)
        rmt.detach_from_base()
        del rmt
        cleanup_torch()

    # 3. MatchedLoRA (Sliding-4K & Full-KV, matched multi-query supervision) + Stock Qwen2.5-7B
    if "matched_lora_full_kv" not in p3r:
        ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv)
        tr = train_matched_lora_torch(
            ml,
            train_items=train_full,
            gen_pool=gen_pool,
            steps=360,
            batch_size=4,
            micro_batch_size=mb_7b,
            lr=4e-4,
            seed=2026371,
            ckpt_name="qwen25_7b_ruler_vt_matched_multiq",
            use_grad_checkpointing=True,
            log_every=90,
        )
        sl_eval: Dict[str, Any] = {"train": tr, "trainable_params": ml.trainable_param_count()}
        fk_eval: Dict[str, Any] = {"train": tr, "trainable_params": ml.trainable_param_count()}
        for hz in horizons:
            rs = eval_ruler_horizon_torch(ml, spec, tok, ds[hz], mode="matched_sliding_4k")
            sl_eval[hz] = rs
            fk_eps = ds[hz] if hz in ("4k", "16k", "32k") else ds[hz][: (20 if hz == "64k" else 10)]
            rf = eval_ruler_horizon_torch(
                ml, spec, tok, fk_eps, mode="matched_full_kv",
                max_wall_seconds=180.0 if hz in ("64k", "128k", "128k_true") else None,
            )
            fk_eval[hz] = rf
            print(
                f"  [RULER-VT | MatchedLoRA      | {hz:4s}] Slide4K={rs['acc_pct']:5.1f}% | "
                f"FullKV={rf['acc_pct']:5.1f}% (n={rf['n_completed']}/{rf['n_target']}, kv={rf['state_mb']:.1f}MB, "
                f"vram={rf['peak_vram_gib']:.1f}GiB, status={rf['status']})",
                flush=True,
            )
        p3r["matched_lora_sliding_4k"] = sl_eval
        p3r["matched_lora_full_kv"] = fk_eval
        ml.detach_from_base()
        del ml
        cleanup_torch()

        st_fk: Dict[str, Any] = {}
        st_zk: Dict[str, Any] = {}
        for hz in horizons:
            st_eps = ds[hz][:25] if hz in ("4k", "16k", "32k") else ds[hz][: (15 if hz == "64k" else 8)]
            st_fk[hz] = eval_ruler_horizon_torch(
                hf_model, spec, tok, st_eps, mode="stock_full_kv",
                max_wall_seconds=150.0 if hz in ("64k", "128k", "128k_true") else None,
            )
            if hz == "4k":
                st_zk[hz] = eval_ruler_horizon_torch(hf_model, spec, tok, ds[hz], mode="stock_zero_kv")
            print(
                f"  [RULER-VT | Stock 7B Full-KV | {hz:4s}] acc={st_fk[hz]['acc_pct']:5.1f}% "
                f"(n={st_fk[hz]['n_completed']}/{st_fk[hz]['n_target']}, kv={st_fk[hz]['state_mb']:.1f}MB)",
                flush=True,
            )
        p3r["stock_full_kv"] = st_fk
        p3r["stock_zero_kv"] = st_zk
        results["pillar3_ruler_vt_128k"] = p3r
        save_results(results)

    del hf_model, tok
    cleanup_torch()
    return p3r


def main() -> None:
    parser = argparse.ArgumentParser(description="Main-Track Conference GPU Experiment Suite")
    parser.add_argument(
        "--stages",
        type=str,
        default="pillar1,pillar2,pillar3_babilong,pillar3_ruler",
        help="Comma-separated stages: pillar1,pillar2,pillar3_babilong,pillar3_ruler",
    )
    parser.add_argument("--n-eval-128k", type=int, default=50)
    parser.add_argument(
        "--general-preserve",
        type=str,
        default=None,
        help="Path to general_preserve.jsonl (auto-built from HF wikitext + gsm8k if omitted/missing).",
    )
    args = parser.parse_args()

    global GEN_PRESERVE_PATH
    if args.general_preserve:
        GEN_PRESERVE_PATH = Path(args.general_preserve)
    ensure_general_preserve_jsonl(GEN_PRESERVE_PATH)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    results = load_results()
    results["gpu_env"] = get_gpu_env_info()
    save_results(results)

    t_all = time.perf_counter()
    for st in stages:
        if st == "pillar1":
            run_pillar1_qwen35_multiseed(results)
        elif st == "pillar2":
            run_pillar2_qwen25_7b_scale(results)
        elif st == "pillar3_babilong":
            run_pillar3_babilong(results, n_eval=args.n_eval_128k)
        elif st == "pillar3_ruler":
            run_pillar3_ruler_vt(results, n_eval=args.n_eval_128k)
        else:
            raise ValueError(f"Unknown stage: {st}")

    print(f"\nALL REQUESTED STAGES ({stages}) COMPLETED in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
