#!/usr/bin/env python3
"""Pre-arXiv Audit Empirical Remediation GPU Suite (`run_remediation_gpu.py`).

Resolves every empirical/evaluation finding in `CODEX_ASTRA_REVIEW.md`:
  - Stage R1 (P0-1, P0-7, P1-6):
      * Strictly prefix-causal live-state & fresh-state WikiText NLL across ALL 3 backbones
        (`Qwen2.5-7B-Instruct`, `Qwen3.5-0.8B`, `Granite-3.1-2B`) on a strictly disjoint
        200-passage held-out WikiText validation split (zero overlap with `general_preserve.jsonl`)
        AND on legacy `wiki[200:400]` for comparison, over 5 independently sampled held-out
        OOD-Long coding states (`ep_idx in [0, 20, 40, 60, 80]`), plus real-LLM suffix-mutation
        causality verification and `MatchedLoRA` 7.6B s=101 causal NLL.
      * Exact PyTorch `memory_allocated()` for frozen weights alone (before any forward pass).
      * Raw auditable probe outputs for 3-backbone tap residual norms (`mean ||h_tap||_2`) and
        `src/router.py` vs `src/parser.py` zero-shot key-cosine probe.
  - Stage R2 (P0-4):
      * Custom RULER-Style VT true `~128K`-token split (`1,370` chunks, `n=50/50`) evaluated on
        shipped `register_lora_qwen25_7b_ruler_vt.safetensors` and `Stock 7B Full-KV`.
      * Matched multi-query supervision (`ruler_episode_to_full_training_multi`, supervising EVERY
        query including `chain_a[-1]`) re-train & eval for `MatchedLoRA` (`Sliding-4K` & `Full-KV`)
        and `RMT-LoRA` across all 6 splits (`4k`, `16k`, `32k`, `64k`, `128k` [105K], `128k_true` [128K]).
  - Stage R3 (P0-4, P1-1):
      * `BABILong qa1` matched multi-query supervision (`babilong_episode_to_full_training_multi`)
        re-train & eval for `MatchedLoRA` (`Sliding-4K` & `Full-KV`) across `4k..128k`.
      * `BABILong qa7` exact per-horizon gold-label histograms + per-method prediction histograms
        (`RegisterLoRA`, matched multi-query `MatchedLoRA Sliding-4K` & `Full-KV`, `Stock 7B Full-KV`,
        and `RMT-LoRA`) across `4k..128k`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
WORK_ROOT = Path(os.environ.get("REGISTER_LORA_WORK_ROOT", str(REPO_ROOT / "benchmarks")))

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
    eval_ruler_horizon_torch,
    load_disjoint_training_prose,
    load_general_mix_and_wikitext_eval,
    load_official_babilong_splits,
    paired_mcnemar_and_bootstrap,
    ruler_episode_to_full_training_multi,
    ruler_episode_to_zero_kv,
)
from benchmarks.register_lora_torch import (
    RegisterLoRAConfig,
    RegisterLoRATorch,
    detect_torch_backbone,
)
from benchmarks.run_colab_experiments import (
    ensure_general_preserve_jsonl,
    get_gpu_env_info,
    load_hf_backbone,
)
from benchmarks.torch_trainer import cleanup_torch
from benchmarks.coding_compaction_env import (
    SYSTEM_PROMPT as CODING_SYSTEM_PROMPT,
    build_coding_compaction_datasets,
)

GIB = 1024**3
OUT_PATH = WORK_ROOT / "remediation_results.json"
CKPT_DIR = Path(os.environ.get("REGISTER_LORA_CKPT_DIR", str(REPO_ROOT / "checkpoints")))
GEN_PRESERVE_PATH = Path(
    os.environ.get("GENERAL_PRESERVE_JSONL", str(Path(__file__).resolve().parent / "general_preserve.jsonl"))
)
OOD_LIVE_STATE_INDICES = [0, 20, 40, 60, 80]


def load_out() -> Dict[str, Any]:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


def save_out(data: Dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, indent=2))
    print(f"  [Saved] {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


def build_strictly_disjoint_wikitext_200(general_preserve_jsonl: Path) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Build 200 held-out WikiText passages strictly disjoint from ALL 500 `general_preserve.jsonl` wiki rows."""
    gp_rows = [json.loads(l) for l in general_preserve_jsonl.read_text().splitlines() if l.strip()]
    gp_wiki = [r["text"].strip() for r in gp_rows if r["source"] == "wiki"]
    legacy_200 = gp_wiki[200:400]

    gp_exact = set(gp_wiki)
    gp_prefixes = {t[:60] for t in gp_wiki if len(t) >= 60}

    from datasets import load_dataset

    val_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    disjoint_200: List[str] = []
    seen_val = set()
    for row in val_ds:
        t = str(row["text"]).strip()
        if len(t) < 120 or t.startswith("="):
            continue
        if t in gp_exact or t in seen_val or t[:60] in gp_prefixes:
            continue
        seen_val.add(t)
        disjoint_200.append(t)
        if len(disjoint_200) >= 200:
            break

    assert len(disjoint_200) == 200, f"Expected 200 disjoint passages, got {len(disjoint_200)}"
    overlap = sum(1 for t in disjoint_200 if (t in gp_exact or t[:60] in gp_prefixes))
    assert overlap == 0, f"Overlap detected: {overlap}"
    meta = {
        "primary_source": "Salesforce/wikitext:wikitext-2-raw-v1/validation",
        "primary_n_passages": len(disjoint_200),
        "overlap_with_general_preserve_500": overlap,
        "legacy_source": "general_preserve.jsonl wiki[200:400] (pinned wikitext-103-raw-v1 test subset)",
        "legacy_n_passages": len(legacy_200),
        "max_tokens_per_passage": 256,
    }
    print(f"  [WikiText Disjoint] Built 200 strictly disjoint validation passages (overlap={overlap})", flush=True)
    return disjoint_200, legacy_200, meta


@torch.inference_mode()
def probe_tap_norm_and_key_cosine(
    hf_model: torch.nn.Module,
    tok: Any,
    coding_eps: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure exact raw `||h_pre_tap||_2` and zero-shot `src/router.py` vs `src/parser.py` key cosine."""
    torch.manual_seed(2026)
    eng_span = RegisterLoRATorch(
        hf_model, tokenizer=tok, config=RegisterLoRAConfig(d_v=4, enable_span_binding=True), device="cuda"
    )
    spec = eng_span.spec

    # 1. Raw tap residual norm across 16 coding chunks
    norms_all: List[np.ndarray] = []
    n_chunks_used = 0
    for ep in coding_eps[:4]:
        parsed = coding_to_zero_kv_chunks(spec, tok, ep, CODING_SYSTEM_PROMPT)
        for ch in parsed["event_chunks"][:4]:
            ids = torch.tensor([ch], dtype=torch.long, device="cuda")
            _, _, h_pre_tap = eng_span.extract_prefix_features(ids)
            tok_norms = torch.norm(h_pre_tap.float(), dim=-1).cpu().numpy().ravel()
            norms_all.append(tok_norms)
            n_chunks_used += 1
    cat_norms = np.concatenate(norms_all)

    # 2. Zero-shot key-cosine probe on `src/router.py` vs `src/parser.py`
    prompt_a = spec.format_user("Edited `src/router.py` (+12/-3).")
    prompt_b = spec.format_user("Edited `src/parser.py` (+12/-3).")
    ids_a = torch.tensor([tok.encode(prompt_a, add_special_tokens=False)], dtype=torch.long, device="cuda")
    ids_b = torch.tensor([tok.encode(prompt_b, add_special_tokens=False)], dtype=torch.long, device="cuda")
    x0_a, xt_a, _ = eng_span.extract_prefix_features(ids_a)
    x0_b, xt_b, _ = eng_span.extract_prefix_features(ids_b)

    ka, _ = eng_span.adapter_module.assoc_mem.extract_key(x0_a, xt_a)
    kb, _ = eng_span.adapter_module.assoc_mem.extract_key(x0_b, xt_b)
    cos_span = F.cosine_similarity(ka[0], kb[0], dim=-1).cpu().numpy()

    eng_span.detach()
    del eng_span

    # Compare with enable_span_binding=False (identical seed for key_attn weights)
    torch.manual_seed(2026)
    eng_uni = RegisterLoRATorch(
        hf_model, tokenizer=tok, config=RegisterLoRAConfig(d_v=4, enable_span_binding=False), device="cuda"
    )
    ka_u, _ = eng_uni.adapter_module.assoc_mem.extract_key(x0_a, xt_a)
    kb_u, _ = eng_uni.adapter_module.assoc_mem.extract_key(x0_b, xt_b)
    cos_uni = F.cosine_similarity(ka_u[0], kb_u[0], dim=-1).cpu().numpy()
    eng_uni.detach()
    del eng_uni

    res = {
        "backbone_family": spec.family,
        "num_layers": spec.num_layers,
        "d_model": spec.d_model,
        "tap_layer": spec.tap_layer,
        "n_chunks_probed": n_chunks_used,
        "n_tokens_probed": int(len(cat_norms)),
        "tap_residual_l2_norm_mean": round(float(np.mean(cat_norms)), 4),
        "tap_residual_l2_norm_std": round(float(np.std(cat_norms)), 4),
        "tap_residual_l2_norm_min": round(float(np.min(cat_norms)), 4),
        "tap_residual_l2_norm_max": round(float(np.max(cat_norms)), 4),
        "key_cosine_probe": {
            "text_a": "Edited `src/router.py` (+12/-3).",
            "text_b": "Edited `src/parser.py` (+12/-3).",
            "with_span_per_head": [round(float(x), 4) for x in cos_span],
            "with_span_mean_all_heads": round(float(np.mean(cos_span)), 4),
            "with_span_mean_span_heads_2_3": round(float(np.mean(cos_span[2:])), 4),
            "without_span_per_head": [round(float(x), 4) for x in cos_uni],
            "without_span_mean_all_heads": round(float(np.mean(cos_uni)), 4),
        },
    }
    print(
        f"  [Probe {spec.family}] L_tap={spec.tap_layer}: ||h_tap||_2={res['tap_residual_l2_norm_mean']:.2f} "
        f"(±{res['tap_residual_l2_norm_std']:.2f}) | key_cos(span h2..3)={res['key_cosine_probe']['with_span_mean_span_heads_2_3']:.4f} "
        f"vs no_span={res['key_cosine_probe']['without_span_mean_all_heads']:.4f}",
        flush=True,
    )
    return res


@torch.inference_mode()
def verify_real_llm_causality(eng: RegisterLoRATorch, live_sym: Any, sample_ids: List[int]) -> Dict[str, float]:
    """Verify real-LLM `query_chunk_logits_causal` produces 0 prefix change when suffix > t_cut is mutated."""
    ids_a = torch.tensor([sample_ids[:32]], dtype=torch.long, device="cuda")
    ids_b = ids_a.clone()
    t_cut = 15
    # Replace suffix positions 16..31 with completely different tokens
    vocab_lim = min(int(getattr(eng.text_model.config, "vocab_size", 32000)) - 10, 50000)
    ids_b[:, t_cut + 1 :] = (ids_a[:, t_cut + 1 :] + 137) % vocab_lim

    logits_ca = eng.query_chunk_logits_causal(ids_a, sym_state=live_sym).float()
    logits_cb = eng.query_chunk_logits_causal(ids_b, sym_state=live_sym).float()
    prefix_max_diff = float((logits_ca[:, : t_cut + 1, :] - logits_cb[:, : t_cut + 1, :]).abs().max().item())
    suffix_max_diff = float((logits_ca[:, t_cut + 1 :, :] - logits_cb[:, t_cut + 1 :, :]).abs().max().item())

    # Compare with non-causal to confirm non-causal DOES leak under live state
    logits_na = eng.query_chunk_logits(ids_a, sym_state=live_sym).float()
    logits_nb = eng.query_chunk_logits(ids_b, sym_state=live_sym).float()
    noncausal_prefix_diff = float((logits_na[:, : t_cut + 1, :] - logits_nb[:, : t_cut + 1, :]).abs().max().item())
    return {
        "t_cut": t_cut,
        "seq_len": int(ids_a.shape[1]),
        "causal_prefix_max_abs_logit_diff": round(prefix_max_diff, 6),
        "causal_suffix_max_abs_logit_diff": round(suffix_max_diff, 6),
        "noncausal_prefix_max_abs_logit_diff": round(noncausal_prefix_diff, 6),
    }


def run_stage_r1() -> None:
    print("\n" + "=" * 88)
    print("STAGE R1: CAUSAL WIKITEXT NLL (3 BACKBONES) + WEIGHTS-ONLY VRAM + NORM & KEY PROBES")
    print("=" * 88, flush=True)

    out = load_out()
    out["gpu_env"] = get_gpu_env_info()
    disjoint_texts, legacy_texts, split_meta = build_strictly_disjoint_wikitext_200(GEN_PRESERVE_PATH)
    ds = build_coding_compaction_datasets(seed=20261202)

    r1: Dict[str, Any] = out.get("stage_r1_causal_nll_and_probes", {})
    r1["wikitext_split_meta"] = split_meta
    r1["live_state_episode_indices"] = OOD_LIVE_STATE_INDICES
    r1.setdefault("backbones", {})

    specs_to_run = [
        (
            "qwen25_7b",
            "Qwen/Qwen2.5-7B-Instruct",
            CKPT_DIR / "register_lora_qwen25_7b_coding_s101.safetensors",
            True,
        ),
        (
            "qwen35_08b",
            "Qwen/Qwen3.5-0.8B",
            CKPT_DIR / "register_lora_qwen35_08b_coding_s101.safetensors",
            False,
        ),
        (
            "granite_31_2b",
            "ibm-granite/granite-3.1-2b-instruct",
            CKPT_DIR / "register_lora_v41_granite_coding.safetensors",
            False,
        ),
    ]

    for key, model_id, ckpt_path, do_matched_7b in specs_to_run:
        if key in r1["backbones"] and r1["backbones"][key].get("completed"):
            print(f"  [R1] Skipping already completed {key}", flush=True)
            continue

        cleanup_torch()
        torch.cuda.reset_peak_memory_stats()
        hf_model, tok = load_hf_backbone(model_id, enable_yarn_128k=False)
        weights_alloc_bytes = int(torch.cuda.memory_allocated())
        weights_resv_bytes = int(torch.cuda.memory_reserved())
        print(
            f"  [R1 {key}] Exact weights-only memory_allocated = {weights_alloc_bytes / GIB:.4f} GiB "
            f"(reserved = {weights_resv_bytes / GIB:.4f} GiB)",
            flush=True,
        )

        probe_res = probe_tap_norm_and_key_cosine(hf_model, tok, ds["eval_id"])
        disjoint_seqs = [tok.encode(t, add_special_tokens=False)[:256] for t in disjoint_texts]
        legacy_seqs = [tok.encode(t, add_special_tokens=False)[:256] for t in legacy_texts]

        # Stock strictly causal NLL
        st_disj_nll, st_disj_tok = eval_teacher_forced_nll_torch(hf_model, disjoint_seqs, causal=True)
        st_leg_nll, st_leg_tok = eval_teacher_forced_nll_torch(hf_model, legacy_seqs, causal=True)
        print(
            f"  [R1 {key}] Stock causal NLL: disjoint_200={st_disj_nll:.6f} ({st_disj_tok} tok) | "
            f"legacy_200={st_leg_nll:.6f} ({st_leg_tok} tok)",
            flush=True,
        )

        # Load shipped RegisterLoRA checkpoint
        eng = RegisterLoRATorch(
            hf_model, tokenizer=tok, config=RegisterLoRAConfig(d_v=4, learned_value_slots=False), device="cuda"
        )
        eng.load_adapter(ckpt_path)
        spec = eng.spec

        # Fresh (S_0 = 0) causal NLL
        fr_disj_nll, _ = eval_teacher_forced_nll_torch(eng, disjoint_seqs, sym_state=None, causal=True)
        fr_leg_nll, _ = eval_teacher_forced_nll_torch(eng, legacy_seqs, sym_state=None, causal=True)

        # Build 5 independently sampled held-out OOD-Long live states
        live_disj_list: List[Dict[str, Any]] = []
        live_leg_list: List[Dict[str, Any]] = []
        causality_check = None
        for ep_idx in OOD_LIVE_STATE_INDICES:
            parsed = coding_to_zero_kv_chunks(spec, tok, ds["eval_ood_long"][ep_idx], CODING_SYSTEM_PROMPT)
            live_sym, _ = eng.ingest_chunks_fast(parsed["event_chunks"], prefix_batch_size=16)
            if causality_check is None:
                causality_check = verify_real_llm_causality(eng, live_sym, disjoint_seqs[0])
                print(f"  [R1 {key}] Real-LLM Causality Check: {causality_check}", flush=True)
            ld_nll, _ = eval_teacher_forced_nll_torch(eng, disjoint_seqs, sym_state=live_sym, causal=True)
            ll_nll, _ = eval_teacher_forced_nll_torch(eng, legacy_seqs, sym_state=live_sym, causal=True)
            live_disj_list.append(
                {
                    "ep_idx": ep_idx,
                    "ep_id": ds["eval_ood_long"][ep_idx]["id"],
                    "n_chunks": len(parsed["event_chunks"]),
                    "occ_mean": round(float(live_sym.occupancy().mean()), 4),
                    "nll": round(ld_nll, 6),
                    "delta_nll": round(ld_nll - st_disj_nll, 6),
                }
            )
            live_leg_list.append(
                {
                    "ep_idx": ep_idx,
                    "nll": round(ll_nll, 6),
                    "delta_nll": round(ll_nll - st_leg_nll, 6),
                }
            )
            print(
                f"  [R1 {key}] Live ep[{ep_idx:2d}] causal dNLL: disjoint={ld_nll - st_disj_nll:+.6f} | "
                f"legacy={ll_nll - st_leg_nll:+.6f}",
                flush=True,
            )

        # Also record non-causal ep[0] on legacy for exact before/after transparency
        parsed0 = coding_to_zero_kv_chunks(spec, tok, ds["eval_ood_long"][0], CODING_SYSTEM_PROMPT)
        live_sym0, _ = eng.ingest_chunks_fast(parsed0["event_chunks"], prefix_batch_size=16)
        noncausal_leg0, _ = eval_teacher_forced_nll_torch(eng, legacy_seqs, sym_state=live_sym0, causal=False)

        disj_deltas = [x["delta_nll"] for x in live_disj_list]
        disj_nlls = [x["nll"] for x in live_disj_list]
        leg_deltas = [x["delta_nll"] for x in live_leg_list]
        leg_nlls = [x["nll"] for x in live_leg_list]

        n_reg_params = eng.trainable_param_count()
        eng.detach()
        del eng
        cleanup_torch()

        matched_res = None
        if do_matched_7b:
            print(f"  [R1 {key}] Training MatchedLoRA s=101 (240 steps) for causal disjoint WikiText NLL...", flush=True)
            gen_pool, _, _ = load_general_mix_and_wikitext_eval(spec, tok, GEN_PRESERVE_PATH)
            train_full = [coding_to_full_training_tokens(spec, tok, ep, CODING_SYSTEM_PROMPT) for ep in ds["train"]]
            ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_params)
            tr_ml = train_matched_lora_torch(
                ml,
                train_items=train_full,
                gen_pool=gen_pool,
                steps=240,
                batch_size=4,
                micro_batch_size=1,
                lr=4e-4,
                seed=101,
                ckpt_name="qwen25_7b_matched_s101_causal_audit",
                use_grad_checkpointing=True,
                log_every=80,
            )
            ml_disj_nll, _ = eval_teacher_forced_nll_torch(ml, disjoint_seqs, causal=True)
            ml_leg_nll, _ = eval_teacher_forced_nll_torch(ml, legacy_seqs, causal=True)
            matched_res = {
                "seed": 101,
                "trainable_params": ml.trainable_param_count(),
                "train": tr_ml,
                "disjoint_200_nll": round(ml_disj_nll, 6),
                "disjoint_200_delta_nll": round(ml_disj_nll - st_disj_nll, 6),
                "legacy_200_nll": round(ml_leg_nll, 6),
                "legacy_200_delta_nll": round(ml_leg_nll - st_leg_nll, 6),
            }
            print(
                f"  [R1 {key}] MatchedLoRA s=101 causal dNLL: disjoint={ml_disj_nll - st_disj_nll:+.6f} | "
                f"legacy={ml_leg_nll - st_leg_nll:+.6f}",
                flush=True,
            )
            ml.detach_from_base()
            del ml
            cleanup_torch()

        r1["backbones"][key] = {
            "completed": True,
            "model_id": model_id,
            "checkpoint": ckpt_path.name,
            "n_seeds_evaluated": 1,
            "n_live_states_evaluated": len(OOD_LIVE_STATE_INDICES),
            "weights_only_allocated_bytes": weights_alloc_bytes,
            "weights_only_allocated_gib": round(weights_alloc_bytes / GIB, 4),
            "weights_only_reserved_gib": round(weights_resv_bytes / GIB, 4),
            "probe": probe_res,
            "real_llm_causality_check": causality_check,
            "disjoint_200_causal": {
                "n_tokens": st_disj_tok,
                "stock_nll": round(st_disj_nll, 6),
                "register_fresh_nll": round(fr_disj_nll, 6),
                "register_fresh_delta_nll": round(fr_disj_nll - st_disj_nll, 6),
                "register_live_mean_nll": round(float(np.mean(disj_nlls)), 6),
                "register_live_std_nll": round(float(np.std(disj_nlls, ddof=1)), 6),
                "register_live_mean_delta_nll": round(float(np.mean(disj_deltas)), 6),
                "register_live_std_delta_nll": round(float(np.std(disj_deltas, ddof=1)), 6),
                "register_live_per_state": live_disj_list,
            },
            "legacy_200_causal": {
                "n_tokens": st_leg_tok,
                "stock_nll": round(st_leg_nll, 6),
                "register_fresh_nll": round(fr_leg_nll, 6),
                "register_fresh_delta_nll": round(fr_leg_nll - st_leg_nll, 6),
                "register_live_mean_nll": round(float(np.mean(leg_nlls)), 6),
                "register_live_std_nll": round(float(np.std(leg_nlls, ddof=1)), 6),
                "register_live_mean_delta_nll": round(float(np.mean(leg_deltas)), 6),
                "register_live_std_delta_nll": round(float(np.std(leg_deltas, ddof=1)), 6),
                "register_live_per_state": live_leg_list,
                "noncausal_ep0_nll_reference": round(noncausal_leg0, 6),
                "noncausal_ep0_delta_reference": round(noncausal_leg0 - st_leg_nll, 6),
            },
            "matched_lora_causal": matched_res,
        }
        out["stage_r1_causal_nll_and_probes"] = r1
        save_out(out)

        del hf_model, tok
        cleanup_torch()

    print("\n[Stage R1] COMPLETE!", flush=True)


def run_stage_r2() -> None:
    print("\n" + "=" * 88)
    print("STAGE R2: CUSTOM RULER-STYLE VT MATCHED MULTI-QUERY SUPERVISION + TRUE 128K SPLIT")
    print("=" * 88, flush=True)

    out = load_out()
    r2: Dict[str, Any] = out.get("stage_r2_vt_matched_and_true128k", {"backbone": "Qwen/Qwen2.5-7B-Instruct"})

    hf_model, tok = load_hf_backbone("Qwen/Qwen2.5-7B-Instruct", enable_yarn_128k=True)
    spec, _ = detect_torch_backbone(hf_model, tokenizer=tok)
    gen_pool, _, _ = load_general_mix_and_wikitext_eval(spec, tok, GEN_PRESERVE_PATH)

    all_prose = load_disjoint_training_prose(tok, GEN_PRESERVE_PATH, min_chunks=2400, seed=20261240)
    split_idx = int(0.65 * len(all_prose))
    train_prose = all_prose[:split_idx]
    eval_prose = all_prose[split_idx:]
    ds = build_ruler_vt_datasets(train_prose, eval_prose, n_train=1400, n_eval_per_horizon=50, seed=20261231)

    # Verify exact token length of `128k_true` split
    tok_lens_128k = [sum(len(tok.encode(ch, add_special_tokens=False)) for ch in ep["chunks_text"]) for ep in ds["128k_true"]]
    print(
        f"  [R2] Calibrated 128k_true split (1,370 chunks): mean={np.mean(tok_lens_128k):.1f} tok, "
        f"min={min(tok_lens_128k)}, max={max(tok_lens_128k)}",
        flush=True,
    )
    r2["true_128k_n_chunks"] = 1370
    r2["true_128k_mean_tokens"] = round(float(np.mean(tok_lens_128k)), 1)

    horizons_all = ("4k", "16k", "32k", "64k", "128k", "128k_true")
    cfg_kv = RegisterLoRAConfig(d_v=8, learned_value_slots=True)

    # 1. Shipped RegisterLoRA on `128k_true` (n=50/50) + spot-check `4k`
    if "register_lora_true128k" not in r2:
        eng = RegisterLoRATorch(hf_model, tokenizer=tok, config=cfg_kv, device="cuda")
        eng.load_adapter(CKPT_DIR / "register_lora_qwen25_7b_ruler_vt.safetensors")
        n_reg_kv = eng.trainable_param_count()
        r_4k_check = eval_ruler_horizon_torch(eng, spec, tok, ds["4k"], mode="register_zero_kv")
        r_128k_true = eval_ruler_horizon_torch(eng, spec, tok, ds["128k_true"], mode="register_zero_kv", capture_gate_trace=True)
        print(
            f"  [R2 RegisterLoRA 32KiB] 4k_check={r_4k_check['acc_pct']:.1f}% (avg_tok={r_4k_check['avg_stream_tokens']:.0f}) | "
            f"128k_true={r_128k_true['acc_pct']:.1f}% ({r_128k_true['n_completed']}/{r_128k_true['n_target']}, "
            f"avg_tok={r_128k_true['avg_stream_tokens']:.0f}, vram={r_128k_true['peak_vram_gib']:.2f}GiB, "
            f"{r_128k_true['tok_per_sec']:.0f} tok/s)",
            flush=True,
        )
        r2["trainable_params_register"] = n_reg_kv
        r2["register_lora_4k_repro"] = r_4k_check
        r2["register_lora_true128k"] = r_128k_true
        out["stage_r2_vt_matched_and_true128k"] = r2
        save_out(out)
        eng.detach()
        del eng
        cleanup_torch()

    n_reg_kv = r2["trainable_params_register"]

    # 2. Stock 7B Full-KV on `128k_true`
    if "stock_full_kv_true128k" not in r2:
        st_128k = eval_ruler_horizon_torch(hf_model, spec, tok, ds["128k_true"][:8], mode="stock_full_kv", max_wall_seconds=150.0)
        print(
            f"  [R2 Stock 7B Full-KV] 128k_true: status={st_128k['status']} ({st_128k['n_completed']}/{st_128k['n_target']}, "
            f"vram={st_128k['peak_vram_gib']:.3f}GiB)",
            flush=True,
        )
        r2["stock_full_kv_true128k"] = st_128k
        out["stage_r2_vt_matched_and_true128k"] = r2
        save_out(out)

    # 3. MatchedLoRA (`Full-KV` & `Sliding-4K`) under MATCHED MULTI-QUERY SUPERVISION!
    if "matched_lora_multi_query" not in r2:
        train_full_multi = [item for ep in ds["train"] for item in ruler_episode_to_full_training_multi(spec, tok, ep)]
        print(
            f"  [R2 MatchedLoRA Multi-Query] {len(ds['train'])} episodes -> {len(train_full_multi)} supervised query sequences "
            f"(includes ALL chain_a[-1] tail queries!)",
            flush=True,
        )
        ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv)
        tr_ml = train_matched_lora_torch(
            ml,
            train_items=train_full_multi,
            gen_pool=gen_pool,
            steps=360,
            batch_size=4,
            micro_batch_size=1,
            lr=4e-4,
            seed=2026371,
            ckpt_name="qwen25_7b_ruler_vt_matched_multiq",
            use_grad_checkpointing=True,
            log_every=60,
        )
        sl_eval: Dict[str, Any] = {
            "train": tr_ml,
            "trainable_params": ml.trainable_param_count(),
            "n_supervised_query_items": len(train_full_multi),
        }
        fk_eval: Dict[str, Any] = {
            "train": tr_ml,
            "trainable_params": ml.trainable_param_count(),
            "n_supervised_query_items": len(train_full_multi),
        }
        for hz in horizons_all:
            rs = eval_ruler_horizon_torch(ml, spec, tok, ds[hz], mode="matched_sliding_4k")
            sl_eval[hz] = rs
            fk_eps = ds[hz] if hz in ("4k", "16k", "32k") else ds[hz][: (20 if hz == "64k" else 10)]
            rf = eval_ruler_horizon_torch(
                ml, spec, tok, fk_eps, mode="matched_full_kv",
                max_wall_seconds=180.0 if hz in ("64k", "128k", "128k_true") else None,
            )
            fk_eval[hz] = rf
            print(
                f"  [R2 VT MatchedLoRA MultiQ | {hz:9s}] Slide4K={rs['acc_pct']:5.1f}% (model_tps={rs['model_tok_per_sec']:.0f}) | "
                f"FullKV={rf['acc_pct']:5.1f}% ({rf['n_completed']}/{rf['n_target']}, vram={rf['peak_vram_gib']:.2f}GiB, status={rf['status']})",
                flush=True,
            )
        r2["matched_lora_multi_query"] = {"sliding_4k": sl_eval, "full_kv": fk_eval}
        out["stage_r2_vt_matched_and_true128k"] = r2
        save_out(out)
        ml.detach_from_base()
        del ml
        cleanup_torch()

    # 4. RMT-LoRA (verified multi-query `train_zkv`, truncated BPTT=4 for clean budget) across ALL 6 splits
    if "rmt_lora_multi_query" not in r2:
        train_zkv = [ruler_episode_to_zero_kv(spec, tok, ep) for ep in ds["train"]]
        n_q_rmt = sum(len(x["queries"]) for x in train_zkv)
        print(f"  [R2 RMT-LoRA Multi-Query] {len(train_zkv)} episodes, {n_q_rmt} total queries (all supervised!)", flush=True)
        rmt = RMTLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv, n_mem_tokens=16, mem_bottleneck=32)
        tr_rmt = train_rmt_lora_torch(
            rmt,
            train_items=train_zkv,
            gen_pool=gen_pool,
            steps=240,
            batch_size=4,
            micro_batch_size=1,
            lr=5e-4,
            seed=2026361,
            ckpt_name="qwen25_7b_ruler_vt_rmt_multiq",
            use_grad_checkpointing=True,
            bptt_truncate=4,
            log_every=60,
        )
        rmt_eval: Dict[str, Any] = {
            "train": tr_rmt,
            "trainable_params": rmt.trainable_param_count(),
            "state_bytes": rmt.state_nbytes,
            "n_supervised_query_items": n_q_rmt,
        }
        for hz in horizons_all:
            sub_eps = ds[hz] if hz in ("4k", "16k", "32k") else ds[hz][:25]
            rr = eval_ruler_horizon_torch(
                rmt, spec, tok, sub_eps, mode="rmt_zero_kv",
                max_wall_seconds=180.0 if hz in ("64k", "128k", "128k_true") else None,
            )
            rmt_eval[hz] = rr
            print(
                f"  [R2 VT RMT-LoRA MultiQ    | {hz:9s}] acc={rr['acc_pct']:5.1f}% ({rr['n_completed']}/{rr['n_target']}) | "
                f"{rr['tok_per_sec']:.0f} tok/s",
                flush=True,
            )
        r2["rmt_lora_multi_query"] = rmt_eval
        out["stage_r2_vt_matched_and_true128k"] = r2
        save_out(out)
        rmt.detach_from_base()
        del rmt
        cleanup_torch()

    del hf_model, tok
    cleanup_torch()
    print("\n[Stage R2] COMPLETE!", flush=True)


def run_stage_r3() -> None:
    print("\n" + "=" * 88)
    print("STAGE R3: BABILONG QA1 MATCHED MULTI-QUERY + QA7 GOLD & PER-METHOD PREDICTION HISTOGRAMS")
    print("=" * 88, flush=True)

    out = load_out()
    r3: Dict[str, Any] = out.get("stage_r3_babilong_matched_and_qa7_hist", {"backbone": "Qwen/Qwen2.5-7B-Instruct"})

    hf_model, tok = load_hf_backbone("Qwen/Qwen2.5-7B-Instruct", enable_yarn_128k=True)
    spec, _ = detect_torch_backbone(hf_model, tokenizer=tok)
    gen_pool, _, _ = load_general_mix_and_wikitext_eval(spec, tok, GEN_PRESERVE_PATH)

    horizons = ("4k", "16k", "32k", "64k", "128k")
    cfg_kv = RegisterLoRAConfig(d_v=8, learned_value_slots=True)
    n_reg_kv = 913586

    # --- Part A: BABILong qa1 MatchedLoRA under Matched Multi-Query Supervision ---
    if "qa1_matched_lora_multi_query" not in r3:
        print("\n--- [R3A] BABILong qa1 MatchedLoRA Multi-Query Supervision ---", flush=True)
        qa1_splits = load_official_babilong_splits(task="qa1", horizons=horizons, max_per_horizon=50)
        sample_eval = [r["input"] for r in qa1_splits["4k"][:15]] + [r["input"] for r in qa1_splits["16k"][:10]]
        train_prose = load_disjoint_training_prose(tok, GEN_PRESERVE_PATH, babilong_eval_samples=sample_eval, min_chunks=1600)
        train_eps = build_babilong_train_episodes(task="qa1", prose_chunks=train_prose, n_train=1200, seed=20261221)
        train_full_multi = [item for ep in train_eps for item in babilong_episode_to_full_training_multi(spec, tok, ep)]
        print(
            f"  [R3A qa1] {len(train_eps)} episodes -> {len(train_full_multi)} supervised multi-query sequences",
            flush=True,
        )
        ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv)
        tr_ml = train_matched_lora_torch(
            ml,
            train_items=train_full_multi,
            gen_pool=gen_pool,
            steps=280,
            batch_size=4,
            micro_batch_size=1,
            lr=4e-4,
            seed=2026321,
            ckpt_name="qwen25_7b_babilong_qa1_matched_multiq",
            use_grad_checkpointing=True,
            log_every=70,
        )
        sl_eval: Dict[str, Any] = {"train": tr_ml, "trainable_params": ml.trainable_param_count(), "n_supervised_query_items": len(train_full_multi)}
        fk_eval: Dict[str, Any] = {"train": tr_ml, "trainable_params": ml.trainable_param_count(), "n_supervised_query_items": len(train_full_multi)}
        for hz in horizons:
            rs = eval_babilong_horizon_torch(ml, spec, tok, qa1_splits[hz], mode="matched_sliding_4k")
            sl_eval[hz] = rs
            fk_rows = qa1_splits[hz] if hz in ("4k", "16k", "32k") else qa1_splits[hz][: (20 if hz == "64k" else 10)]
            rf = eval_babilong_horizon_torch(
                ml, spec, tok, fk_rows, mode="matched_full_kv",
                max_wall_seconds=180.0 if hz in ("64k", "128k") else None,
            )
            fk_eval[hz] = rf
            print(
                f"  [R3A qa1 MatchedLoRA MultiQ | {hz:4s}] Slide4K={rs['acc_pct']:5.1f}% (model_tps={rs['model_tok_per_sec']:.0f}) | "
                f"FullKV={rf['acc_pct']:5.1f}% ({rf['n_completed']}/{rf['n_target']}, vram={rf['peak_vram_gib']:.2f}GiB, status={rf['status']})",
                flush=True,
            )
        r3["qa1_matched_lora_multi_query"] = {"sliding_4k": sl_eval, "full_kv": fk_eval}
        out["stage_r3_babilong_matched_and_qa7_hist"] = r3
        save_out(out)
        ml.detach_from_base()
        del ml
        cleanup_torch()

    # --- Part B: BABILong qa7 Gold Histograms & Per-Method Prediction Histograms ---
    print("\n--- [R3B] BABILong qa7 Gold & Per-Method Prediction Histograms (4K..128K) ---", flush=True)
    qa7_splits = load_official_babilong_splits(task="qa7", horizons=horizons, max_per_horizon=50)
    qa7_hist: Dict[str, Any] = r3.get("qa7_histograms", {})

    if "gold_by_horizon" not in qa7_hist:
        gold_by_hz: Dict[str, Any] = {}
        for hz in horizons:
            cnt = Counter(str(row["target"]).strip().lower() for row in qa7_splits[hz])
            top_lbl, top_n = cnt.most_common(1)[0]
            gold_by_hz[hz] = {
                "n": len(qa7_splits[hz]),
                "histogram": dict(sorted(cnt.items())),
                "majority_label": top_lbl,
                "majority_count": top_n,
                "majority_baseline_pct": round(100.0 * top_n / len(qa7_splits[hz]), 2),
                "none_plus_one_pct": round(100.0 * (cnt.get("none", 0) + cnt.get("one", 0)) / len(qa7_splits[hz]), 2),
            }
            print(
                f"  [R3B qa7 Gold | {hz:4s}] hist={gold_by_hz[hz]['histogram']} | "
                f"majority={top_lbl} ({gold_by_hz[hz]['majority_baseline_pct']:.1f}%)",
                flush=True,
            )
        qa7_hist["gold_by_horizon"] = gold_by_hz
        r3["qa7_histograms"] = qa7_hist
        out["stage_r3_babilong_matched_and_qa7_hist"] = r3
        save_out(out)

    # 1. Shipped RegisterLoRA qa7 prediction histograms
    if "register_lora" not in qa7_hist:
        eng = RegisterLoRATorch(hf_model, tokenizer=tok, config=cfg_kv, device="cuda")
        eng.load_adapter(CKPT_DIR / "register_lora_qwen25_7b_babilong_qa7.safetensors")
        reg_h: Dict[str, Any] = {}
        for hz in horizons:
            r = eval_babilong_horizon_torch(eng, spec, tok, qa7_splits[hz], mode="register_zero_kv", record_predictions=True)
            reg_h[hz] = r
            print(f"  [R3B qa7 RegisterLoRA | {hz:4s}] acc={r['acc_pct']:5.1f}% | preds={r['pred_histogram']}", flush=True)
        qa7_hist["register_lora"] = reg_h
        r3["qa7_histograms"] = qa7_hist
        out["stage_r3_babilong_matched_and_qa7_hist"] = r3
        save_out(out)
        eng.detach()
        del eng
        cleanup_torch()

    # 2. Stock 7B Full-KV qa7 prediction histograms
    if "stock_full_kv" not in qa7_hist:
        st_h: Dict[str, Any] = {}
        for hz in horizons:
            st_rows = qa7_splits[hz][:25] if hz in ("4k", "16k", "32k") else qa7_splits[hz][: (15 if hz == "64k" else 8)]
            r = eval_babilong_horizon_torch(
                hf_model, spec, tok, st_rows, mode="stock_full_kv",
                max_wall_seconds=150.0 if hz in ("64k", "128k") else None,
                record_predictions=True,
            )
            st_h[hz] = r
            print(
                f"  [R3B qa7 Stock FullKV | {hz:4s}] acc={r['acc_pct']:5.1f}% ({r['n_completed']}/{r['n_target']}) | "
                f"preds={r['pred_histogram']}",
                flush=True,
            )
        qa7_hist["stock_full_kv"] = st_h
        r3["qa7_histograms"] = qa7_hist
        out["stage_r3_babilong_matched_and_qa7_hist"] = r3
        save_out(out)

    # 3. MatchedLoRA qa7 (Multi-Query Supervision) Sliding-4K & Full-KV prediction histograms
    if "matched_lora_sliding_4k" not in qa7_hist:
        sample_eval7 = [r["input"] for r in qa7_splits["4k"][:15]] + [r["input"] for r in qa7_splits["16k"][:10]]
        train_prose7 = load_disjoint_training_prose(tok, GEN_PRESERVE_PATH, babilong_eval_samples=sample_eval7, min_chunks=1600)
        train_eps7 = build_babilong_train_episodes(task="qa7", prose_chunks=train_prose7, n_train=1200, seed=20261227)
        train_full7_multi = [item for ep in train_eps7 for item in babilong_episode_to_full_training_multi(spec, tok, ep)]
        ml = MatchedLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv)
        tr_ml7 = train_matched_lora_torch(
            ml,
            train_items=train_full7_multi,
            gen_pool=gen_pool,
            steps=280,
            batch_size=4,
            micro_batch_size=1,
            lr=4e-4,
            seed=2026327,
            ckpt_name="qwen25_7b_babilong_qa7_matched_multiq",
            use_grad_checkpointing=True,
            log_every=70,
        )
        sl_h: Dict[str, Any] = {"train": tr_ml7, "trainable_params": ml.trainable_param_count(), "n_supervised_query_items": len(train_full7_multi)}
        fk_h: Dict[str, Any] = {"train": tr_ml7, "trainable_params": ml.trainable_param_count(), "n_supervised_query_items": len(train_full7_multi)}
        for hz in horizons:
            rs = eval_babilong_horizon_torch(ml, spec, tok, qa7_splits[hz], mode="matched_sliding_4k", record_predictions=True)
            sl_h[hz] = rs
            fk_rows = qa7_splits[hz] if hz in ("4k", "16k", "32k") else qa7_splits[hz][: (20 if hz == "64k" else 10)]
            rf = eval_babilong_horizon_torch(
                ml, spec, tok, fk_rows, mode="matched_full_kv",
                max_wall_seconds=180.0 if hz in ("64k", "128k") else None,
                record_predictions=True,
            )
            fk_h[hz] = rf
            print(
                f"  [R3B qa7 Matched MultiQ | {hz:4s}] Slide4K={rs['acc_pct']:5.1f}% preds={rs['pred_histogram']} | "
                f"FullKV={rf['acc_pct']:5.1f}% ({rf['n_completed']}/{rf['n_target']}) preds={rf['pred_histogram']}",
                flush=True,
            )
        qa7_hist["matched_lora_sliding_4k"] = sl_h
        qa7_hist["matched_lora_full_kv"] = fk_h
        r3["qa7_histograms"] = qa7_hist
        out["stage_r3_babilong_matched_and_qa7_hist"] = r3
        save_out(out)
        ml.detach_from_base()
        del ml
        cleanup_torch()

    # 4. RMT-LoRA qa7 prediction histograms
    if "rmt_lora" not in qa7_hist:
        sample_eval7 = [r["input"] for r in qa7_splits["4k"][:15]] + [r["input"] for r in qa7_splits["16k"][:10]]
        train_prose7 = load_disjoint_training_prose(tok, GEN_PRESERVE_PATH, babilong_eval_samples=sample_eval7, min_chunks=1600)
        train_eps7 = build_babilong_train_episodes(task="qa7", prose_chunks=train_prose7, n_train=1200, seed=20261227)
        train_zkv7 = [babilong_episode_to_zero_kv(spec, tok, ep) for ep in train_eps7]
        rmt = RMTLoRATorch(hf_model, tokenizer=tok, target_params=n_reg_kv, n_mem_tokens=16, mem_bottleneck=32)
        tr_rmt7 = train_rmt_lora_torch(
            rmt,
            train_items=train_zkv7,
            gen_pool=gen_pool,
            steps=220,
            batch_size=4,
            micro_batch_size=1,
            lr=5e-4,
            seed=2026317,
            ckpt_name="qwen25_7b_babilong_qa7_rmt_hist",
            use_grad_checkpointing=True,
            bptt_truncate=4,
            log_every=55,
        )
        rmt_h: Dict[str, Any] = {"train": tr_rmt7, "trainable_params": rmt.trainable_param_count(), "state_bytes": rmt.state_nbytes}
        for hz in horizons:
            sub_rows = qa7_splits[hz] if hz in ("4k", "16k", "32k") else qa7_splits[hz][:25]
            rr = eval_babilong_horizon_torch(
                rmt, spec, tok, sub_rows, mode="rmt_zero_kv",
                max_wall_seconds=180.0 if hz in ("64k", "128k") else None,
                record_predictions=True,
            )
            rmt_h[hz] = rr
            print(
                f"  [R3B qa7 RMT-LoRA     | {hz:4s}] acc={rr['acc_pct']:5.1f}% ({rr['n_completed']}/{rr['n_target']}) | "
                f"preds={rr['pred_histogram']}",
                flush=True,
            )
        qa7_hist["rmt_lora"] = rmt_h
        r3["qa7_histograms"] = qa7_hist
        out["stage_r3_babilong_matched_and_qa7_hist"] = r3
        save_out(out)
        rmt.detach_from_base()
        del rmt
        cleanup_torch()

    del hf_model, tok
    cleanup_torch()
    print("\n[Stage R3] COMPLETE!", flush=True)


def main() -> None:
    global WORK_ROOT, OUT_PATH, CKPT_DIR, GEN_PRESERVE_PATH
    parser = argparse.ArgumentParser(description="RegisterLoRA Causal NLL, Matched Multi-Query 128K & qa7 Histogram GPU Suite")
    parser.add_argument("--stage", type=str, required=True, choices=["R1", "R2", "R3", "all"])
    parser.add_argument("--work-root", type=str, default=None, help="Output working directory")
    parser.add_argument("--ckpt-dir", type=str, default=None, help="Checkpoints directory (defaults to repo checkpoints/)")
    parser.add_argument("--general-preserve", type=str, default=None, help="Path to general_preserve.jsonl (auto-built if missing)")
    args = parser.parse_args()
    if args.work_root:
        WORK_ROOT = Path(args.work_root)
        OUT_PATH = WORK_ROOT / "remediation_results.json"
    if args.ckpt_dir:
        CKPT_DIR = Path(args.ckpt_dir)
    if args.general_preserve:
        GEN_PRESERVE_PATH = Path(args.general_preserve)
    ensure_general_preserve_jsonl(GEN_PRESERVE_PATH)
    t0 = time.perf_counter()
    if args.stage == "R1":
        run_stage_r1()
    elif args.stage == "R2":
        run_stage_r2()
    elif args.stage == "R3":
        run_stage_r3()
    elif args.stage == "all":
        run_stage_r1()
        run_stage_r2()
        run_stage_r3()
    print(f"\n[DONE] Stage {args.stage} finished in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
