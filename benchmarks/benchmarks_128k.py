"""Public 128K Benchmarks (`BABILong`, `RULER-VT`), Coding Compaction & Statistics (`benchmarks_128k.py`).

Benchmark suites & evaluation harnesses (strictly decoupled from neural modules/trainers):
  1. Coding Compaction (`coding_compaction_env.py` exact seed=20261202 splits) across
     `Zero-KV`, `Full-KV`, `Native-SSM Carry`, `RMT-LoRA`, `Rolling /compact`, and `RegisterLoRA`.
  2. Public Benchmark A — Official `BABILong` (`RMT-team/babilong`, NeurIPS 2024):
     - Tasks `qa1` (single supporting fact + entity location overwrites in PG19 prose) and
       `qa7` (per-actor object counting with pickups/drops in PG19 prose).
     - Training strictly on short `~1.2K-2K` token streams (`6-10` chunks) with disjoint prose;
       zero-shot evaluation on official `BABILong` `4k -> 16k -> 32k -> 64k -> 128k` test splits.
  3. Public Benchmark B — `RULER` Variable Tracking (`VT`, Hsieh et al., COLM 2024):
     - Multi-hop variable-binding chains (`VAR X1 = V`, `VAR X2 = X1`, `VAR X3 = X2`) with
       overwrites & distractor chains embedded in real essay/book prose across `4K -> 128K`
       with strictly disjoint variable identifiers and disjoint prose between train and eval.
  4. Statistical Rigor: 3-seed `mean ± std`, 95% paired bootstrap CIs, exact paired McNemar p-values.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from benchmarks.baselines import (
    MatchedLoRATorch,
    RMTLoRATorch,
    cache_nbytes_torch,
    evict_fa_kv_keep_ssm_torch,
    stock_generate_greedy_batched_torch,
    stock_generate_greedy_torch,
    truncate_kv_cache_torch,
)
from benchmarks.register_lora_torch import BackboneSpec, RegisterLoRATorch, SymState
from benchmarks.torch_trainer import cleanup_torch, get_peak_vram_gib, reset_peak_vram

GIB = 1024**3


# ==============================================================================
# Statistical Rigor: 3-Seed Mean ± Std, Paired Bootstrap 95% CI, Exact McNemar
# ==============================================================================


def summarize_multiseed(runs: List[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Any]:
    """Compute sample mean, std (ddof=1), min, max across independent seeds."""
    out: Dict[str, Any] = {"n_seeds": len(runs)}
    for k in keys:
        vals = [float(r[k]) for r in runs if k in r and r[k] is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        out[k] = {
            "mean": round(mean_v, 2),
            "std": round(std_v, 2),
            "min": round(float(np.min(arr)), 2),
            "max": round(float(np.max(arr)), 2),
            "values": [round(v, 2) for v in vals],
        }
    return out


def paired_mcnemar_and_bootstrap(
    outcomes_a: Sequence[int],
    outcomes_b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 20261203,
) -> Dict[str, Any]:
    """Exact two-sided McNemar test + 95% paired bootstrap CI on binary per-episode accuracy."""
    a = np.asarray(outcomes_a, dtype=np.int64)
    b = np.asarray(outcomes_b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0, "Paired vectors must have equal non-zero length"
    n = len(a)

    # Discordant pairs: n10 (A right, B wrong), n01 (A wrong, B right)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n_disc = n10 + n01

    if n_disc == 0:
        p_val = 1.0
    else:
        try:
            from scipy.stats import binomtest

            p_val = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
        except Exception:
            # Exact binomial tail fallback without scipy
            k = min(n10, n01)
            tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5**n_disc)
            p_val = float(min(1.0, 2.0 * tail))

    # Paired bootstrap CI on (acc_a - acc_b) in percentage points
    rng = np.random.default_rng(seed)
    diff = (a - b).astype(np.float64) * 100.0
    mean_diff = float(np.mean(diff))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_paired": n,
        "acc_a_pct": round(100.0 * float(np.mean(a)), 2),
        "acc_b_pct": round(100.0 * float(np.mean(b)), 2),
        "delta_pp": round(mean_diff, 2),
        "ci95_low_pp": round(float(ci_low), 2),
        "ci95_high_pp": round(float(ci_high), 2),
        "n_a_only": n10,
        "n_b_only": n01,
        "mcnemar_p": float(f"{p_val:.6g}"),
        "significant_p05": bool(p_val < 0.05),
        "significant_p01": bool(p_val < 0.01),
    }


# ==============================================================================
# General Preservation / WikiText-2 Loader (Disjoint Train vs Held-Out 200 Eval)
# ==============================================================================


def load_general_mix_and_wikitext_eval(
    spec: BackboneSpec,
    tok: Any,
    general_preserve_jsonl: Path,
) -> Tuple[List[List[int]], List[List[int]], List[str]]:
    """Load strictly disjoint general training mix (`wiki[:200] + gsm8k[:200]`) & `wiki[200:400]` eval."""
    rows = [json.loads(l) for l in general_preserve_jsonl.read_text().splitlines() if l.strip()]
    wiki_all = [r["text"] for r in rows if r["source"] == "wiki"]
    gsm_all = [r for r in rows if r["source"] == "gsm8k"]

    gen_train_seqs: List[List[int]] = []
    for txt in wiki_all[:200]:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) >= 48:
            gen_train_seqs.append(ids[:96])
    for r in gsm_all[:200]:
        s = ""
        for m in r["messages"]:
            if m["role"] == "system":
                s += spec.format_system(m["content"])
            elif m["role"] == "user":
                s += spec.format_user(m["content"])
        s += spec.format_assistant_prefix() + r["reference"] + spec.format_assistant_end()
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) >= 48:
            gen_train_seqs.append(ids[:96])

    wiki_eval_texts = wiki_all[200:400]
    wiki_eval_seqs = [tok.encode(t, add_special_tokens=False)[:256] for t in wiki_eval_texts]
    return gen_train_seqs, wiki_eval_seqs, wiki_all[400:]


# ==============================================================================
# Benchmark 1: Coding Compaction Wrappers & PyTorch CUDA Evaluation
# ==============================================================================


def coding_to_zero_kv_chunks(spec: BackboneSpec, tok: Any, episode: Dict[str, Any], system_prompt: str) -> Dict[str, Any]:
    pieces = spec.format_turn_pieces(system_prompt, episode["turns"], standalone_chunks=True)
    event_chunks: List[List[int]] = []
    queries: List[Dict[str, Any]] = []
    for u_str, a_str, is_checkin in pieces:
        u_ids = tok.encode(u_str, add_special_tokens=False)
        a_ids = tok.encode(a_str, add_special_tokens=False)
        if is_checkin:
            queries.append(
                {
                    "step_idx": len(event_chunks),
                    "prompt_ids": u_ids,
                    "answer_ids": a_ids,
                    "full_ids": u_ids + a_ids,
                }
            )
        else:
            event_chunks.append(u_ids + a_ids)
    return {"event_chunks": event_chunks, "queries": queries}


def coding_to_full_training_tokens(spec: BackboneSpec, tok: Any, episode: Dict[str, Any], system_prompt: str) -> Tuple[List[int], List[int]]:
    full_ids: List[int] = []
    loss_mask: List[int] = []
    for u_str, a_str, is_checkin in spec.format_turn_pieces(system_prompt, episode["turns"], standalone_chunks=False):
        u_ids = tok.encode(u_str, add_special_tokens=False)
        a_ids = tok.encode(a_str, add_special_tokens=False)
        full_ids.extend(u_ids)
        loss_mask.extend([0] * len(u_ids))
        full_ids.extend(a_ids)
        loss_mask.extend([1 if is_checkin else 0] * len(a_ids))
    return full_ids, loss_mask


def coding_to_full_eval_chunks(spec: BackboneSpec, tok: Any, episode: Dict[str, Any], system_prompt: str) -> Tuple[List[List[int]], List[int]]:
    pieces = spec.format_turn_pieces(system_prompt, episode["turns"], standalone_chunks=False)
    prior = [tok.encode(u + a, add_special_tokens=False) for u, a, _ in pieces[:-1]]
    final_prompt = tok.encode(pieces[-1][0], add_special_tokens=False)
    return prior, final_prompt


def _summarize_coding_records(
    records: List[Dict[str, Any]],
    total_tokens: int,
    dt: float,
    peak_vram_gib: float,
    state_bytes: int,
    keep_binary_vectors: bool = True,
) -> Dict[str, Any]:
    n = max(len(records), 1)
    by_probe: Dict[str, List[int]] = {}
    dup_recs = []
    for r in records:
        by_probe.setdefault(r["probe_type"], []).append(1 if r["dirty_correct"] else 0)
        if r.get("dup_edits_since_pass", 0) >= 1:
            dup_recs.append(r)
    res: Dict[str, Any] = {
        "n": len(records),
        "json_valid_pct": round(100.0 * sum(r["json_valid"] for r in records) / n, 2),
        "action_acc_pct": round(100.0 * sum(r["action_correct"] for r in records) / n, 2),
        "count_acc_pct": round(100.0 * sum(r["count_correct"] for r in records) / n, 2),
        "dirty_acc_pct": round(100.0 * sum(r["dirty_correct"] for r in records) / n, 2),
        "exact_all_pct": round(100.0 * sum(r["exact_all"] for r in records) / n, 2),
        "dup_subset_n": len(dup_recs),
        "dup_subset_count_pct": round(
            100.0 * sum(r["count_correct"] for r in dup_recs) / max(len(dup_recs), 1), 2
        ),
        "by_probe_dirty_pct": {
            k: {"n": len(v), "acc_pct": round(100.0 * sum(v) / len(v), 1)}
            for k, v in sorted(by_probe.items())
        },
        "total_tokens": total_tokens,
        "elapsed_s": round(dt, 2),
        "tok_per_sec": round(total_tokens / max(dt, 1e-6), 1),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "state_bytes": int(state_bytes),
        "state_kb": round(state_bytes / 1024.0, 2),
    }
    if keep_binary_vectors:
        res["exact_all_vec"] = [1 if r["exact_all"] else 0 for r in records]
        res["count_vec"] = [1 if r["count_correct"] else 0 for r in records]
        res["dirty_vec"] = [1 if r["dirty_correct"] else 0 for r in records]
    return res


@torch.inference_mode()
def eval_coding_suite_torch(
    model: Any,
    spec: BackboneSpec,
    tok: Any,
    episodes: List[Dict[str, Any]],
    mode: str,
    system_prompt: str,
    grade_fn: Any,
) -> Dict[str, Any]:
    """Evaluate Coding Compaction across all contenders in PyTorch CUDA.

    Supported `mode`:
      - `register_zero_kv`: RegisterLoRATorch (16.04 KB Zero-KV)
      - `rmt_zero_kv`: RMTLoRATorch (32 KB / 112 KB soft-prompt Zero-KV)
      - `matched_full_kv`: MatchedLoRATorch (Full-KV)
      - `matched_zero_kv`: MatchedLoRATorch (Zero-KV)
      - `matched_native_ssm`: MatchedLoRATorch (Qwen3.5 Native-SSM Carry, FA KV evicted!)
      - `stock_zero_kv`: Frozen Stock LLM (Zero-KV)
      - `stock_rolling_compact`: Frozen Stock LLM (Rolling `/compact` textual JSON state)
    """
    reset_peak_vram()
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    total_tokens = 0
    state_bytes = 0
    eval_bs = 16 if spec.d_model <= 1536 else 12

    if mode == "register_zero_kv":
        for start in range(0, len(episodes), eval_bs):
            batch_eps = episodes[start : start + eval_bs]
            syms: List[SymState] = []
            prompts: List[List[int]] = []
            for ep in batch_eps:
                parsed = coding_to_zero_kv_chunks(spec, tok, ep, system_prompt)
                sym, _ = model.ingest_chunks_fast(parsed["event_chunks"], prefix_batch_size=16)
                total_tokens += sum(len(ch) for ch in parsed["event_chunks"])
                state_bytes = sym.nbytes()
                syms.append(sym)
                qp = parsed["queries"][-1]["prompt_ids"]
                prompts.append(qp)
                total_tokens += len(qp)
            sym_b = SymState(
                M=torch.cat([s.M for s in syms], dim=0),
                h_alu=torch.cat([s.h_alu for s in syms], dim=0),
                n_chunks=torch.cat([s.n_chunks for s in syms], dim=0),
            )
            outs = model.generate_from_chunk_batched(prompts, sym_state=sym_b, max_tokens=44, stop_on_close_brace=True)
            for ep, (txt, out_ids) in zip(batch_eps, outs):
                total_tokens += len(out_ids)
                g = grade_fn(txt, ep["final_action"], ep["final_count"], ep["final_dirty"])
                g["probe_type"] = ep["final_probe_type"]
                g["status"] = ep["final_status"]
                g["dup_edits_since_pass"] = ep["dup_edits_since_pass"]
                records.append(g)

    elif mode == "rmt_zero_kv":
        state_bytes = model.state_nbytes
        for start in range(0, len(episodes), eval_bs):
            batch_eps = episodes[start : start + eval_bs]
            mems: List[torch.Tensor] = []
            prompts = []
            for ep in batch_eps:
                parsed = coding_to_zero_kv_chunks(spec, tok, ep, system_prompt)
                mem, _ = model.ingest_chunks_with_drift(parsed["event_chunks"], record_drift=False)
                total_tokens += sum(len(c) for c in parsed["event_chunks"])
                mems.append(mem)
                qp = parsed["queries"][-1]["prompt_ids"]
                prompts.append(qp)
                total_tokens += len(qp)
            mem_b = torch.cat(mems, dim=0)
            outs = model.generate_from_chunk_batched(prompts, mem=mem_b, max_tokens=44, stop_on_close_brace=True)
            for ep, (txt, out_ids) in zip(batch_eps, outs):
                total_tokens += len(out_ids)
                g = grade_fn(txt, ep["final_action"], ep["final_count"], ep["final_dirty"])
                g["probe_type"] = ep["final_probe_type"]
                g["status"] = ep["final_status"]
                g["dup_edits_since_pass"] = ep["dup_edits_since_pass"]
                records.append(g)

    elif mode in ("matched_zero_kv", "stock_zero_kv"):
        hf = model.hf_model if mode == "matched_zero_kv" else model
        state_bytes = 0
        for start in range(0, len(episodes), eval_bs):
            batch_eps = episodes[start : start + eval_bs]
            prompts = []
            for ep in batch_eps:
                parsed = coding_to_zero_kv_chunks(spec, tok, ep, system_prompt)
                total_tokens += sum(len(c) for c in parsed["event_chunks"])
                qp = parsed["queries"][-1]["prompt_ids"]
                prompts.append(qp)
                total_tokens += len(qp)
            outs = stock_generate_greedy_batched_torch(hf, spec, tok, prompts, max_tokens=44, stop_on_close_brace=True)
            for ep, (txt, out_ids) in zip(batch_eps, outs):
                total_tokens += len(out_ids)
                g = grade_fn(txt, ep["final_action"], ep["final_count"], ep["final_dirty"])
                g["probe_type"] = ep["final_probe_type"]
                g["status"] = ep["final_status"]
                g["dup_edits_since_pass"] = ep["dup_edits_since_pass"]
                records.append(g)

    elif mode == "stock_rolling_compact":
        # Batched turn-by-turn rolling /compact (~12x faster on L4!)
        for start in range(0, len(episodes), eval_bs):
            batch_eps = episodes[start : start + eval_bs]
            B_loc = len(batch_eps)
            summaries = ['{"build_status": "clean", "modified_src_files": []}'] * B_loc
            ev_lists = [[t for t in ep["turns"] if t["kind"] != "checkin"] for ep in batch_eps]
            max_turns = max(len(ev) for ev in ev_lists)
            for t_i in range(max_turns):
                active = [i for i in range(B_loc) if t_i < len(ev_lists[i])]
                if not active:
                    break
                p_list = []
                for i in active:
                    turn = ev_lists[i][t_i]
                    p_str = (
                        spec.format_system(
                            "Maintain an exact JSON state of the repository build_status (clean|dirty|broken) and "
                            "distinct modified source code files since the last green test PASS (ignore docs/questions). "
                            'Output ONLY JSON: {"build_status": "...", "modified_src_files": [...]}.'
                        )
                        + spec.format_user(
                            f"Previous state: {summaries[i]}\n\nLatest turn:\n{turn['user']}\n\nUpdated JSON state:"
                        )
                        + spec.format_assistant_prefix(empty_think=True)
                    )
                    p_ids = tok.encode(p_str, add_special_tokens=False)
                    total_tokens += len(p_ids)
                    p_list.append(p_ids)
                outs = stock_generate_greedy_batched_torch(
                    model, spec, tok, p_list, max_tokens=64, stop_on_close_brace=True
                )
                for idx_a, (st_txt, st_ids) in zip(active, outs):
                    total_tokens += len(st_ids)
                    m = re.search(r"\{[^{}]*\}", st_txt)
                    summaries[idx_a] = m.group(0) if m else st_txt.strip()[:200]
                    state_bytes = max(state_bytes, len(summaries[idx_a].encode("utf-8")))
            q_list = []
            for i, ep in enumerate(batch_eps):
                final_t = ep["turns"][-1]
                q_str = (
                    spec.format_system(system_prompt)
                    + spec.format_user(f"Compacted repository state: {summaries[i]}\n\n{final_t['user']}")
                    + spec.format_assistant_prefix(empty_think=True)
                )
                q_ids = tok.encode(q_str, add_special_tokens=False)
                total_tokens += len(q_ids)
                q_list.append(q_ids)
            q_outs = stock_generate_greedy_batched_torch(
                model, spec, tok, q_list, max_tokens=44, stop_on_close_brace=True
            )
            for ep, (txt, out_ids) in zip(batch_eps, q_outs):
                total_tokens += len(out_ids)
                g = grade_fn(txt, ep["final_action"], ep["final_count"], ep["final_dirty"])
                g["probe_type"] = ep["final_probe_type"]
                g["status"] = ep["final_status"]
                g["dup_edits_since_pass"] = ep["dup_edits_since_pass"]
                records.append(g)

    elif mode == "matched_full_kv":
        # Batched Full-KV evaluation (B=4 on 7.6B, B=8 on 0.8B) with exact B=1 per-episode state_bytes!
        fkv_bs = 8 if spec.d_model <= 1536 else 4
        for start in range(0, len(episodes), fkv_bs):
            batch_eps = episodes[start : start + fkv_bs]
            full_prompts = []
            for ep in batch_eps:
                prior, final_p = coding_to_full_eval_chunks(spec, tok, ep, system_prompt)
                flat = [tid for ch in prior for tid in ch] + final_p
                full_prompts.append(flat)
                total_tokens += len(flat)
            if start == 0:
                # Measure exact single-episode (B=1) Full-KV cache bytes on episode 0
                txt0, out0, pkv0 = model.generate_greedy(
                    full_prompts[0], past_key_values=None, max_tokens=44, stop_on_close_brace=True
                )
                state_bytes = max(state_bytes, cache_nbytes_torch(pkv0)["total_bytes"])
                del pkv0
                rem_outs = (
                    stock_generate_greedy_batched_torch(
                        model.hf_model, spec, tok, full_prompts[1:], max_tokens=44, stop_on_close_brace=True
                    )
                    if len(full_prompts) > 1
                    else []
                )
                outs = [(txt0, out0)] + rem_outs
            else:
                outs = stock_generate_greedy_batched_torch(
                    model.hf_model, spec, tok, full_prompts, max_tokens=44, stop_on_close_brace=True
                )
            for ep, (txt, out_ids) in zip(batch_eps, outs):
                total_tokens += len(out_ids)
                g = grade_fn(txt, ep["final_action"], ep["final_count"], ep["final_dirty"])
                g["probe_type"] = ep["final_probe_type"]
                g["status"] = ep["final_status"]
                g["dup_edits_since_pass"] = ep["dup_edits_since_pass"]
                records.append(g)

    elif mode == "matched_native_ssm":
        # Retain all 18 native GatedDeltaNet recurrent states; evict all 6 Full-Attention KV caches every chunk!
        for ep in episodes:
            parsed = coding_to_zero_kv_chunks(spec, tok, ep, system_prompt)
            pkv = None
            for ch in parsed["event_chunks"]:
                ids = torch.tensor([ch], dtype=torch.long, device=model.device)
                out = model.hf_model(input_ids=ids, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                ssm_b = evict_fa_kv_keep_ssm_torch(pkv)
                state_bytes = max(state_bytes, ssm_b)
                total_tokens += len(ch)
            q_prompt = parsed["queries"][-1]["prompt_ids"]
            total_tokens += len(q_prompt)
            txt, out_ids, pkv = model.generate_greedy(q_prompt, past_key_values=pkv, max_tokens=44, stop_on_close_brace=True)
            total_tokens += len(out_ids)
            del pkv
            g = grade_fn(txt, ep["final_action"], ep["final_count"], ep["final_dirty"])
            g["probe_type"] = ep["final_probe_type"]
            g["status"] = ep["final_status"]
            g["dup_edits_since_pass"] = ep["dup_edits_since_pass"]
            records.append(g)
    else:
        raise ValueError(f"Unknown coding eval mode: {mode}")

    dt = time.perf_counter() - t0
    peak_gib = get_peak_vram_gib()
    cleanup_torch()
    return _summarize_coding_records(records, total_tokens, dt, peak_gib, state_bytes)


# ==============================================================================
# Sentence-Aligned Uniform Chunking Utility (100% Content-Blind)
# ==============================================================================

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_text_by_sentences_uniform(
    text: str,
    tok: Any,
    target_tokens: int = 120,
    max_tokens: int = 180,
) -> List[List[int]]:
    """Split arbitrary long prose cleanly on sentence boundaries into uniform token chunks."""
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]
    chunks: List[List[int]] = []
    cur_ids: List[int] = []
    for sent in sents:
        s_ids = tok.encode(sent + " ", add_special_tokens=False)
        if not s_ids:
            continue
        if len(s_ids) > max_tokens:
            if cur_ids:
                chunks.append(cur_ids)
                cur_ids = []
            for i in range(0, len(s_ids), target_tokens):
                chunks.append(s_ids[i : i + target_tokens])
            continue
        if cur_ids and (len(cur_ids) + len(s_ids) > target_tokens):
            chunks.append(cur_ids)
            cur_ids = list(s_ids)
        else:
            cur_ids.extend(s_ids)
    if cur_ids:
        chunks.append(cur_ids)
    return chunks


# ==============================================================================
# Public Benchmark A: Official `BABILong` (`RMT-team/babilong`, qa1 & qa7)
# ==============================================================================

BABI_ACTORS = ["Mary", "John", "Sandra", "Daniel"]
BABI_LOCATIONS = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]
BABI_OBJECTS = ["football", "apple", "milk", "ball"]
BABI_COUNT_WORDS = ["none", "one", "two", "three", "four"]

BABI_QA1_MOVE_TEMPLATES = [
    "{a} moved to the {loc}.",
    "{a} went to the {loc}.",
    "{a} travelled to the {loc}.",
    "{a} journeyed to the {loc}.",
    "{a} went back to the {loc}.",
]

BABI_QA7_PICKUP_TEMPLATES = [
    "{a} picked up the {obj} there.",
    "{a} grabbed the {obj} there.",
    "{a} got the {obj} there.",
    "{a} took the {obj} there.",
]

BABI_QA7_DROP_TEMPLATES = [
    "{a} dropped the {obj}.",
    "{a} discarded the {obj}.",
    "{a} left the {obj}.",
    "{a} put down the {obj}.",
]

BABI_QA7_GIVE_TEMPLATES = [
    "{a} gave the {obj} to {b}.",
    "{a} handed the {obj} to {b}.",
    "{a} passed the {obj} to {b}.",
]

BABILONG_SYS_PROMPT = (
    "Answer the question based on the preceding document. Respond with only the single-word answer."
)


def load_official_babilong_splits(
    task: str,
    horizons: Sequence[str] = ("4k", "16k", "32k", "64k", "128k"),
    max_per_horizon: int = 50,
) -> Dict[str, List[Dict[str, str]]]:
    """Fetch official `RMT-team/babilong` test splits from HuggingFace Hub cleanly."""
    from datasets import load_dataset

    splits: Dict[str, List[Dict[str, str]]] = {}
    for hz in horizons:
        ds = load_dataset("RMT-team/babilong", hz, split=task)
        rows = []
        for i in range(min(max_per_horizon, len(ds))):
            ex = ds[i]
            rows.append(
                {
                    "input": str(ex["input"]),
                    "question": str(ex["question"]).strip(),
                    "target": str(ex["target"]).strip().lower(),
                }
            )
        splits[hz] = rows
        print(
            f"  [BABILong] Loaded official RMT-team/babilong {task}/{hz}: n={len(rows)} "
            f"(sample target={rows[0]['target']!r}, q={rows[0]['question']!r})",
            flush=True,
        )
    return splits


def load_disjoint_training_prose(
    tok: Any,
    general_preserve_jsonl: Path,
    babilong_eval_samples: Optional[List[str]] = None,
    min_chunks: int = 1600,
    target_tokens: int = 96,
    seed: int = 20261210,
) -> List[str]:
    """Build strictly disjoint training background prose chunks (WikiText-2 / WikiText-103 train)."""
    rng = random.Random(seed)
    prose_blocks: List[str] = []

    # 1. Try HuggingFace WikiText-2 / WikiText-103 train split (strictly disjoint from PG19 books!)
    try:
        from datasets import load_dataset

        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        buf = []
        for row in wt:
            t = str(row["text"]).strip()
            if len(t) > 80 and not t.startswith("="):
                buf.append(t)
                if len(" ".join(buf).split()) >= 75:
                    prose_blocks.append(" ".join(buf))
                    buf = []
                if len(prose_blocks) >= min_chunks:
                    break
    except Exception as exc:
        print(f"  [ProseLoader] HF wikitext fallback ({exc}); using general_preserve.jsonl", flush=True)

    # 2. Supplement from general_preserve.jsonl wiki[:200] if needed
    if len(prose_blocks) < min_chunks and general_preserve_jsonl.exists():
        rows = [json.loads(l) for l in general_preserve_jsonl.read_text().splitlines() if l.strip()]
        for r in rows:
            if r["source"] == "wiki":
                txt = r["text"].strip()
                if len(txt) > 80:
                    prose_blocks.append(txt)

    # Filter out any accidental overlap with eval samples
    eval_sigs = set()
    if babilong_eval_samples:
        for txt in babilong_eval_samples[:40]:
            for pos in range(0, min(len(txt), 4000), 200):
                eval_sigs.add(txt[pos : pos + 60])

    clean_chunks: List[str] = []
    for blk in prose_blocks:
        if any(sig in blk for sig in eval_sigs if len(sig) == 60):
            continue
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(blk) if len(s.strip()) > 20]
        cur = ""
        for s in sents:
            cand = (cur + " " + s).strip() if cur else s
            if len(cand.split()) >= int(target_tokens * 0.72):
                clean_chunks.append(cand)
                cur = ""
            else:
                cur = cand
        if cur and len(cur.split()) >= 30:
            clean_chunks.append(cur)

    rng.shuffle(clean_chunks)
    print(f"  [DisjointTrainProse] Built {len(clean_chunks)} strictly disjoint training prose chunks", flush=True)
    return clean_chunks


def _embed_fact_in_prose(rng: random.Random, fact: str, prose_chunk: str) -> str:
    """Insert a single fact sentence at a natural sentence boundary inside a background prose chunk."""
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(prose_chunk.strip()) if s.strip()]
    if not sents:
        return fact
    pos = rng.randint(0, len(sents))
    sents.insert(pos, fact)
    return " ".join(sents)


def build_babilong_train_episodes(
    task: str,
    prose_chunks: List[str],
    n_train: int = 1200,
    seed: int = 20261220,
) -> List[Dict[str, Any]]:
    """Build strictly disjoint short `~1K-2K` token (`6-10` chunk) training streams for `qa1` or `qa7`."""
    rng = random.Random(seed)
    episodes: List[Dict[str, Any]] = []

    for i in range(n_train):
        n_chunks = rng.randint(6, 10)
        chunks_txt: List[str] = []
        queries: List[Dict[str, Any]] = []

        if task == "qa1":
            actor_loc: Dict[str, str] = {}
            # Ensure 3-6 fact chunks (including overwrites!) + pure-prose distractor chunks
            n_facts = rng.randint(3, min(6, n_chunks - 1))
            fact_positions = set(rng.sample(range(n_chunks), k=n_facts))
            mid_q_step = rng.randint(3, n_chunks - 2)

            for c in range(n_chunks):
                bg = prose_chunks[(i * 13 + c * 7 + rng.randint(0, 50)) % len(prose_chunks)]
                if c in fact_positions:
                    # 50% overwrite existing actor, 50% introduce/move actor
                    if actor_loc and rng.random() < 0.55:
                        actor = rng.choice(list(actor_loc.keys()))
                        other_locs = [l for l in BABI_LOCATIONS if l != actor_loc[actor]]
                        loc = rng.choice(other_locs)
                    else:
                        actor = rng.choice(BABI_ACTORS)
                        loc = rng.choice(BABI_LOCATIONS)
                    actor_loc[actor] = loc
                    fact = rng.choice(BABI_QA1_MOVE_TEMPLATES).format(a=actor, loc=loc)
                    chunks_txt.append(_embed_fact_in_prose(rng, fact, bg))
                else:
                    chunks_txt.append(bg)

                if c + 1 == mid_q_step and actor_loc:
                    q_actor = rng.choice(list(actor_loc.keys()))
                    queries.append(
                        {
                            "step_idx": c + 1,
                            "question": f"Where is {q_actor}?",
                            "target": actor_loc[q_actor],
                        }
                    )

            # Final contrastive queries on 1-2 tracked actors (including earliest-updated actor!)
            if not actor_loc:
                actor_loc["Mary"] = "kitchen"
                chunks_txt[0] = _embed_fact_in_prose(rng, "Mary went to the kitchen.", chunks_txt[0])
            actors_present = list(actor_loc.keys())
            rng.shuffle(actors_present)
            for q_actor in actors_present[:2]:
                queries.append(
                    {
                        "step_idx": n_chunks,
                        "question": f"Where is {q_actor}?",
                        "target": actor_loc[q_actor],
                    }
                )

        elif task == "qa7":
            actor_objs: Dict[str, List[str]] = {a: [] for a in BABI_ACTORS}
            free_objs = list(BABI_OBJECTS)
            n_facts = rng.randint(4, min(7, n_chunks - 1))
            fact_positions = set(rng.sample(range(n_chunks), k=n_facts))
            mid_q_step = rng.randint(4, n_chunks - 2)
            active_actors: set[str] = set()

            for c in range(n_chunks):
                bg = prose_chunks[(i * 17 + c * 11 + rng.randint(0, 50)) % len(prose_chunks)]
                if c in fact_positions:
                    holders = [a for a in BABI_ACTORS if actor_objs[a]]
                    r = rng.random()
                    if free_objs and (not holders or r < 0.55):
                        a = rng.choice(BABI_ACTORS)
                        obj = rng.choice(free_objs)
                        free_objs.remove(obj)
                        actor_objs[a].append(obj)
                        active_actors.add(a)
                        fact = rng.choice(BABI_QA7_PICKUP_TEMPLATES).format(a=a, obj=obj)
                    elif holders and r < 0.80:
                        a = rng.choice(holders)
                        obj = rng.choice(actor_objs[a])
                        actor_objs[a].remove(obj)
                        free_objs.append(obj)
                        active_actors.add(a)
                        fact = rng.choice(BABI_QA7_DROP_TEMPLATES).format(a=a, obj=obj)
                    elif holders and r < 0.92:
                        a = rng.choice(holders)
                        b = rng.choice([x for x in BABI_ACTORS if x != a])
                        obj = rng.choice(actor_objs[a])
                        actor_objs[a].remove(obj)
                        actor_objs[b].append(obj)
                        active_actors.update([a, b])
                        fact = rng.choice(BABI_QA7_GIVE_TEMPLATES).format(a=a, b=b, obj=obj)
                    else:
                        # Movement distractor (count unchanged!)
                        a = rng.choice(BABI_ACTORS)
                        loc = rng.choice(BABI_LOCATIONS)
                        active_actors.add(a)
                        fact = rng.choice(BABI_QA1_MOVE_TEMPLATES).format(a=a, loc=loc)
                    chunks_txt.append(_embed_fact_in_prose(rng, fact, bg))
                else:
                    chunks_txt.append(bg)

                if c + 1 == mid_q_step and active_actors:
                    qa = rng.choice(sorted(active_actors))
                    cnt = min(len(actor_objs[qa]), len(BABI_COUNT_WORDS) - 1)
                    queries.append(
                        {
                            "step_idx": c + 1,
                            "question": f"How many objects is {qa} carrying?",
                            "target": BABI_COUNT_WORDS[cnt],
                        }
                    )

            q_pool = sorted(active_actors) if active_actors else ["Mary"]
            rng.shuffle(q_pool)
            for qa in q_pool[:2]:
                cnt = min(len(actor_objs[qa]), len(BABI_COUNT_WORDS) - 1)
                queries.append(
                    {
                        "step_idx": n_chunks,
                        "question": f"How many objects is {qa} carrying?",
                        "target": BABI_COUNT_WORDS[cnt],
                    }
                )
        else:
            raise ValueError(f"Unsupported BABILong task: {task}")

        episodes.append({"id": f"babi_{task}_tr_{i:04d}", "chunks_text": chunks_txt, "queries": queries})
    return episodes


def format_babilong_query_prompt(spec: BackboneSpec, question: str) -> str:
    return (
        spec.format_system(BABILONG_SYS_PROMPT)
        + spec.format_user(f"Question: {question}\nAnswer:")
        + spec.format_assistant_prefix(empty_think=True)
    )


def babilong_episode_to_zero_kv(spec: BackboneSpec, tok: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
    event_chunks = [tok.encode(ch, add_special_tokens=False) for ch in ep["chunks_text"]]
    queries = []
    for q in ep["queries"]:
        p_ids = tok.encode(format_babilong_query_prompt(spec, q["question"]), add_special_tokens=False)
        a_ids = tok.encode(f"{q['target']}{spec.format_assistant_end()}", add_special_tokens=False)
        queries.append(
            {
                "step_idx": int(q["step_idx"]),
                "prompt_ids": p_ids,
                "answer_ids": a_ids,
                "full_ids": p_ids + a_ids,
            }
        )
    return {"event_chunks": event_chunks, "queries": queries}


def babilong_episode_to_full_training(spec: BackboneSpec, tok: Any, ep: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    doc = "\n".join(ep["chunks_text"])
    q = ep["queries"][-1]
    u_str = (
        spec.format_system(BABILONG_SYS_PROMPT)
        + spec.format_user(f"{doc}\n\nQuestion: {q['question']}\nAnswer:")
        + spec.format_assistant_prefix(empty_think=True)
    )
    a_str = f"{q['target']}{spec.format_assistant_end()}"
    u_ids = tok.encode(u_str, add_special_tokens=False)
    a_ids = tok.encode(a_str, add_special_tokens=False)
    return u_ids + a_ids, [0] * len(u_ids) + [1] * len(a_ids)


def babilong_episode_to_full_training_multi(
    spec: BackboneSpec, tok: Any, ep: Dict[str, Any]
) -> List[Tuple[List[int], List[int]]]:
    """Emit one `(input_ids, loss_mask)` pair for EVERY query `q` in `ep['queries']`, truncated at `step_idx`."""
    items: List[Tuple[List[int], List[int]]] = []
    for q in ep["queries"]:
        n_c = int(q["step_idx"])
        doc = "\n".join(ep["chunks_text"][:n_c])
        u_str = (
            spec.format_system(BABILONG_SYS_PROMPT)
            + spec.format_user(f"{doc}\n\nQuestion: {q['question']}\nAnswer:")
            + spec.format_assistant_prefix(empty_think=True)
        )
        a_str = f"{q['target']}{spec.format_assistant_end()}"
        u_ids = tok.encode(u_str, add_special_tokens=False)
        a_ids = tok.encode(a_str, add_special_tokens=False)
        items.append((u_ids + a_ids, [0] * len(u_ids) + [1] * len(a_ids)))
    return items


def normalize_babilong_pred_label(pred_text: str) -> str:
    """Normalize first predicted token (matching `grade_babilong_answer`) for histogram auditing."""
    pred_clean = re.sub(r"[^a-z0-9\s]", " ", pred_text.lower()).strip()
    if not pred_clean:
        return "<empty>"
    toks = pred_clean.split()
    num_map = {"0": "none", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "zero": "none"}
    first = num_map.get(toks[0], toks[0])
    return first


def grade_babilong_answer(pred_text: str, target: str) -> bool:
    """Official BABILong exact-word / normalized substring match."""
    pred_clean = re.sub(r"[^a-z0-9\s]", " ", pred_text.lower()).strip()
    target_clean = target.strip().lower()
    if not pred_clean:
        return False
    toks = pred_clean.split()
    if toks[0] == target_clean:
        return True
    # Also accept exact digit <-> word equivalence for qa7 (e.g. "0" == "none", "1" == "one")
    num_map = {"0": "none", "1": "one", "2": "two", "3": "three", "4": "four", "zero": "none"}
    if num_map.get(toks[0]) == target_clean:
        return True
    return target_clean in toks[:3]


@torch.inference_mode()
def eval_babilong_horizon_torch(
    model: Any,
    spec: BackboneSpec,
    tok: Any,
    rows: List[Dict[str, str]],
    mode: str,
    target_chunk_tokens: int = 96,
    max_wall_seconds: Optional[float] = None,
    capture_gate_trace: bool = False,
    record_predictions: bool = False,
) -> Dict[str, Any]:
    """Evaluate `BABILong` horizon (`4k..128k`) for RegisterLoRA, RMT-LoRA, Sliding-4K, Full-KV, Stock."""
    reset_peak_vram()
    t0 = time.perf_counter()
    correct_vec: List[int] = []
    pred_labels: List[str] = []
    gold_labels: List[str] = []
    total_stream_tokens = 0
    model_processed_tokens = 0
    state_bytes = 0
    status = "completed"
    gate_trace_sample = None

    for idx, row in enumerate(rows):
        if max_wall_seconds is not None and idx >= 2 and (time.perf_counter() - t0) > max_wall_seconds:
            status = f"wall_clock_cap_{int(max_wall_seconds)}s"
            break

        try:
            if mode == "register_zero_kv":
                chunks = chunk_text_by_sentences_uniform(row["input"], tok, target_tokens=target_chunk_tokens, max_tokens=150)
                n_ch_tok = sum(len(c) for c in chunks)
                total_stream_tokens += n_ch_tok
                do_trace = capture_gate_trace and (idx == 0)
                pbs = 32 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory / GIB >= 36.0) else 16
                sym, gtrace = model.ingest_chunks_fast(chunks, prefix_batch_size=pbs, return_gate_trace=do_trace)
                if do_trace:
                    gate_trace_sample = gtrace
                state_bytes = sym.nbytes()
                q_ids = tok.encode(format_babilong_query_prompt(spec, row["question"]), add_special_tokens=False)
                model_processed_tokens += n_ch_tok + len(q_ids)
                pred, _, _ = model.generate_from_chunk(q_ids, sym_state=sym, max_tokens=10, stop_on_newline=True)

            elif mode == "rmt_zero_kv":
                chunks = chunk_text_by_sentences_uniform(row["input"], tok, target_tokens=target_chunk_tokens)
                n_ch_tok = sum(len(c) for c in chunks)
                total_stream_tokens += n_ch_tok
                do_trace = capture_gate_trace and (idx == 0)
                mem, dtrace = model.ingest_chunks_with_drift(chunks, record_drift=do_trace)
                if do_trace:
                    gate_trace_sample = dtrace
                state_bytes = model.state_nbytes
                q_ids = tok.encode(format_babilong_query_prompt(spec, row["question"]), add_special_tokens=False)
                model_processed_tokens += n_ch_tok + len(q_ids)
                pred, _ = model.generate_from_chunk(q_ids, mem=mem, max_tokens=10, stop_on_newline=True)

            elif mode in ("matched_sliding_4k", "matched_full_kv", "stock_full_kv", "stock_zero_kv"):
                doc_ids = tok.encode(row["input"], add_special_tokens=False)
                total_stream_tokens += len(doc_ids)
                if mode == "stock_zero_kv":
                    q_ids = tok.encode(format_babilong_query_prompt(spec, row["question"]), add_special_tokens=False)
                    model_processed_tokens += len(q_ids)
                    pred, _, pkv = stock_generate_greedy_torch(model, spec, tok, q_ids, max_tokens=10, stop_on_newline=True)
                    del pkv
                    state_bytes = 0
                else:
                    use_ids = doc_ids[-3840:] if mode == "matched_sliding_4k" else doc_ids
                    prefix_ids = tok.encode(
                        spec.format_system(BABILONG_SYS_PROMPT) + "<|im_start|>user\n", add_special_tokens=False
                    )
                    suffix_ids = tok.encode(
                        f"\n\nQuestion: {row['question']}\nAnswer:<|im_end|>\n"
                        + spec.format_assistant_prefix(empty_think=True),
                        add_special_tokens=False,
                    )
                    full_prompt = prefix_ids + use_ids + suffix_ids
                    model_processed_tokens += len(full_prompt)
                    if mode == "stock_full_kv":
                        pred, _, pkv = stock_generate_greedy_torch(
                            model, spec, tok, full_prompt, max_tokens=10, stop_on_newline=True, prefill_chunk_size=2048
                        )
                    else:
                        pred, _, pkv = model.generate_greedy(
                            full_prompt, max_tokens=10, stop_on_newline=True, prefill_chunk_size=2048
                        )
                    state_bytes = max(state_bytes, cache_nbytes_torch(pkv)["total_bytes"])
                    del pkv
            else:
                raise ValueError(f"Unknown BABILong eval mode: {mode}")

            correct_vec.append(1 if grade_babilong_answer(pred, row["target"]) else 0)
            if record_predictions:
                pred_labels.append(normalize_babilong_pred_label(pred))
                gold_labels.append(str(row["target"]).strip().lower())
        except torch.cuda.OutOfMemoryError:
            status = "cuda_oom"
            cleanup_torch()
            break

    dt = time.perf_counter() - t0
    peak_gib = get_peak_vram_gib()
    cleanup_torch()
    n_done = len(correct_vec)
    res: Dict[str, Any] = {
        "status": status,
        "n_completed": n_done,
        "n_target": len(rows),
        "acc_pct": round(100.0 * sum(correct_vec) / max(n_done, 1), 2) if n_done > 0 else 0.0,
        "avg_stream_tokens": round(total_stream_tokens / max(n_done, 1), 1) if n_done > 0 else 0.0,
        "total_tokens": total_stream_tokens,
        "model_processed_tokens": model_processed_tokens,
        "elapsed_s": round(dt, 2),
        "tok_per_sec": round(total_stream_tokens / max(dt, 1e-6), 1),
        "model_tok_per_sec": round(model_processed_tokens / max(dt, 1e-6), 1),
        "peak_vram_gib": round(peak_gib, 3),
        "state_bytes": int(state_bytes),
        "state_kb": round(state_bytes / 1024.0, 2),
        "state_mb": round(state_bytes / (1024.0**2), 2),
        "correct_vec": correct_vec,
    }
    if record_predictions:
        from collections import Counter

        res["pred_histogram"] = dict(sorted(Counter(pred_labels).items()))
        res["gold_histogram_completed"] = dict(sorted(Counter(gold_labels).items()))
    if gate_trace_sample is not None:
        res["trace_sample"] = gate_trace_sample
    return res


# ==============================================================================
# Public Benchmark B: `RULER` Variable Tracking (`VT`, Hsieh et al., COLM 2024)
# ==============================================================================

RULER_VALUES = [f"{v}" for v in range(11, 27)]  # 16 distinct 2-digit numeric values (random = 6.25%)

RULER_SYS_PROMPT = (
    "Track the variable assignments and re-assignments across the document. "
    "Respond with ONLY the final numeric value of the requested variable."
)


def _make_disjoint_var_pools(seed: int = 20261230) -> Tuple[List[str], List[str]]:
    """Generate strictly disjoint 3-letter uppercase variable identifier pools for Train vs Eval."""
    rng = random.Random(seed)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    all_vars = []
    seen = set()
    while len(all_vars) < 320:
        v = "".join(rng.choices(letters, k=3))
        if v not in seen:
            seen.add(v)
            all_vars.append(v)
    return all_vars[:160], all_vars[160:]


def build_ruler_vt_datasets(
    train_prose: List[str],
    eval_prose: List[str],
    n_train: int = 1400,
    n_eval_per_horizon: int = 50,
    seed: int = 20261231,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build RULER Variable Tracking (`VT`) datasets: ~1.5K train + zero-shot 4K..128K eval horizons.

    Each episode embeds 2 concurrent multi-hop variable-binding chains (`VAR X1 = V`, `VAR X2 = X1`,
    `VAR X3 = X2`, plus optional upstream overwrite distractions `VAR X1 = V_alt`) inside real essay
    prose chunks, testing true multi-hop pointer tracking and overwrite fidelity across 4K -> 128K.
    """
    train_vars, eval_vars = _make_disjoint_var_pools(seed)

    def _gen_episode(
        rng: random.Random,
        ep_id: str,
        var_pool: List[str],
        prose_pool: List[str],
        n_chunks: int,
        is_train: bool,
    ) -> Dict[str, Any]:
        # Sample 2 chains: target chain (2-4 hops) + distractor chain (2-3 hops)
        n_hops_a = rng.randint(2, 4) if is_train else rng.randint(2, 4)
        n_hops_b = rng.randint(2, 3)
        picked_vars = rng.sample(var_pool, k=n_hops_a + n_hops_b)
        chain_a = picked_vars[:n_hops_a]
        chain_b = picked_vars[n_hops_a:]
        vals = rng.sample(RULER_VALUES, k=4)
        val_a, val_b, val_overwrite, val_direct_ov = vals[0], vals[1], vals[2], vals[3]

        # Build ordered event sentences & exact variable state map
        events: List[Tuple[str, Dict[str, str]]] = []
        state: Dict[str, str] = {}

        # Root assignments
        state[chain_a[0]] = val_a
        events.append((f"ASSIGN: VAR {chain_a[0]} = {val_a}.", dict(state)))
        state[chain_b[0]] = val_b
        events.append((f"ASSIGN: VAR {chain_b[0]} = {val_b}.", dict(state)))

        # Interleave chain hops
        ia, ib = 1, 1
        while ia < len(chain_a) or ib < len(chain_b):
            if ia < len(chain_a) and (ib >= len(chain_b) or rng.random() < 0.6):
                state[chain_a[ia]] = state[chain_a[ia - 1]]
                events.append((f"COPY: VAR {chain_a[ia]} = {chain_a[ia - 1]}.", dict(state)))
                ia += 1
            else:
                state[chain_b[ib]] = state[chain_b[ib - 1]]
                events.append((f"COPY: VAR {chain_b[ib]} = {chain_b[ib - 1]}.", dict(state)))
                ib += 1

        # 50% overwrite distraction: either overwrite root AFTER copy (testing copy isolation!)
        # or overwrite the tail variable directly (testing direct overwrite!)
        if rng.random() < 0.55:
            if rng.random() < 0.5:
                state[chain_a[0]] = val_overwrite
                events.append((f"ASSIGN: VAR {chain_a[0]} = {val_overwrite}.", dict(state)))
            else:
                state[chain_a[-1]] = val_direct_ov
                events.append((f"ASSIGN: VAR {chain_a[-1]} = {val_direct_ov}.", dict(state)))

        # Plant events cleanly in ascending order across the `n_chunks` prose chunks
        # On long horizons (4K..128K), spread across the FIRST 70% so final tail has massive prose gap!
        max_slot = n_chunks - 1 if is_train else max(len(events), int(0.75 * n_chunks))
        positions = sorted(rng.sample(range(max_slot), k=len(events)))
        pos_map = {pos: ev for pos, ev in zip(positions, events)}

        chunks_txt: List[str] = []
        queries: List[Dict[str, Any]] = []
        cur_state: Dict[str, str] = {}
        base_offset = rng.randint(0, max(len(prose_pool) - 1, 0))

        for c in range(n_chunks):
            bg = prose_pool[(base_offset + c * 7) % len(prose_pool)]
            if c in pos_map:
                sent, cur_state = pos_map[c]
                chunks_txt.append(_embed_fact_in_prose(rng, sent, bg))
            else:
                chunks_txt.append(bg)

            if is_train and c == positions[min(len(events) // 2, len(events) - 1)] and cur_state:
                qv = rng.choice(list(cur_state.keys()))
                queries.append({"step_idx": c + 1, "var": qv, "target": cur_state[qv]})

        if is_train:
            # Query chain tail + another variable (root or distractor tail)
            q_vars = [chain_a[-1], chain_a[0] if rng.random() < 0.5 else chain_b[-1]]
            for qv in q_vars:
                queries.append({"step_idx": n_chunks, "var": qv, "target": cur_state[qv]})
        else:
            # Official eval queries the multi-hop tail variable `chain_a[-1]`!
            qv = chain_a[-1]
            queries.append(
                {
                    "step_idx": n_chunks,
                    "var": qv,
                    "target": cur_state[qv],
                    "n_hops": len(chain_a),
                }
            )

        return {
            "id": ep_id,
            "chunks_text": chunks_txt,
            "queries": queries,
            "n_chunks": n_chunks,
        }

    rng_tr = random.Random(seed + 1)
    train_eps = [
        _gen_episode(rng_tr, f"ruler_tr_{i:04d}", train_vars, train_prose, n_chunks=rng_tr.randint(9, 13), is_train=True)
        for i in range(n_train)
    ]

    # Empirically ~93.7 tokens/chunk -> 35=3.3K, 140=13.2K, 280=26.3K, 560=52.4K, 1120=105.0K, 1370=~128.4K!
    horizon_chunks = {
        "4k": 35,
        "16k": 140,
        "32k": 280,
        "64k": 560,
        "128k": 1120,
        "128k_true": 1370,
    }
    out: Dict[str, List[Dict[str, Any]]] = {"train": train_eps}
    for h_i, (hz, nc) in enumerate(horizon_chunks.items()):
        rng_ev = random.Random(seed + 100 + h_i)
        out[hz] = [
            _gen_episode(rng_ev, f"ruler_{hz}_{i:04d}", eval_vars, eval_prose, n_chunks=nc, is_train=False)
            for i in range(n_eval_per_horizon)
        ]
    return out


def format_ruler_query_prompt(spec: BackboneSpec, var_name: str) -> str:
    return (
        spec.format_system(RULER_SYS_PROMPT)
        + spec.format_user(f"What is the current value of variable {var_name}?")
        + spec.format_assistant_prefix(empty_think=True)
    )


def ruler_episode_to_zero_kv(spec: BackboneSpec, tok: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
    event_chunks = [tok.encode(ch, add_special_tokens=False) for ch in ep["chunks_text"]]
    queries = []
    for q in ep["queries"]:
        p_ids = tok.encode(format_ruler_query_prompt(spec, q["var"]), add_special_tokens=False)
        a_ids = tok.encode(f"{q['target']}{spec.format_assistant_end()}", add_special_tokens=False)
        queries.append(
            {
                "step_idx": int(q["step_idx"]),
                "prompt_ids": p_ids,
                "answer_ids": a_ids,
                "full_ids": p_ids + a_ids,
            }
        )
    return {"event_chunks": event_chunks, "queries": queries}


def ruler_episode_to_full_training(spec: BackboneSpec, tok: Any, ep: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    doc = "\n".join(ep["chunks_text"])
    q = ep["queries"][-1]
    u_str = (
        spec.format_system(RULER_SYS_PROMPT)
        + spec.format_user(f"{doc}\n\nWhat is the current value of variable {q['var']}?")
        + spec.format_assistant_prefix(empty_think=True)
    )
    a_str = f"{q['target']}{spec.format_assistant_end()}"
    u_ids = tok.encode(u_str, add_special_tokens=False)
    a_ids = tok.encode(a_str, add_special_tokens=False)
    return u_ids + a_ids, [0] * len(u_ids) + [1] * len(a_ids)


def ruler_episode_to_full_training_multi(
    spec: BackboneSpec, tok: Any, ep: Dict[str, Any]
) -> List[Tuple[List[int], List[int]]]:
    """Emit one `(input_ids, loss_mask)` pair for EVERY query `q` in `ep['queries']` (including chain_a[-1]!)."""
    items: List[Tuple[List[int], List[int]]] = []
    for q in ep["queries"]:
        n_c = int(q["step_idx"])
        doc = "\n".join(ep["chunks_text"][:n_c])
        u_str = (
            spec.format_system(RULER_SYS_PROMPT)
            + spec.format_user(f"{doc}\n\nWhat is the current value of variable {q['var']}?")
            + spec.format_assistant_prefix(empty_think=True)
        )
        a_str = f"{q['target']}{spec.format_assistant_end()}"
        u_ids = tok.encode(u_str, add_special_tokens=False)
        a_ids = tok.encode(a_str, add_special_tokens=False)
        items.append((u_ids + a_ids, [0] * len(u_ids) + [1] * len(a_ids)))
    return items


def grade_ruler_answer(pred_text: str, target: str) -> bool:
    m = re.search(r"\b(\d+)\b", pred_text)
    if not m:
        return False
    return m.group(1) == str(target).strip()


@torch.inference_mode()
def eval_ruler_horizon_torch(
    model: Any,
    spec: BackboneSpec,
    tok: Any,
    episodes: List[Dict[str, Any]],
    mode: str,
    max_wall_seconds: Optional[float] = None,
    capture_gate_trace: bool = False,
) -> Dict[str, Any]:
    reset_peak_vram()
    t0 = time.perf_counter()
    correct_vec: List[int] = []
    total_stream_tokens = 0
    model_processed_tokens = 0
    state_bytes = 0
    status = "completed"
    trace_sample = None

    for idx, ep in enumerate(episodes):
        if max_wall_seconds is not None and idx >= 2 and (time.perf_counter() - t0) > max_wall_seconds:
            status = f"wall_clock_cap_{int(max_wall_seconds)}s"
            break

        q = ep["queries"][-1]
        try:
            if mode == "register_zero_kv":
                chunks = [tok.encode(ch, add_special_tokens=False) for ch in ep["chunks_text"]]
                n_ch_tok = sum(len(c) for c in chunks)
                total_stream_tokens += n_ch_tok
                do_trace = capture_gate_trace and (idx == 0)
                pbs = 32 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory / GIB >= 36.0) else 16
                sym, gtrace = model.ingest_chunks_fast(chunks, prefix_batch_size=pbs, return_gate_trace=do_trace)
                if do_trace:
                    trace_sample = gtrace
                state_bytes = sym.nbytes()
                q_ids = tok.encode(format_ruler_query_prompt(spec, q["var"]), add_special_tokens=False)
                model_processed_tokens += n_ch_tok + len(q_ids)
                pred, _, _ = model.generate_from_chunk(q_ids, sym_state=sym, max_tokens=8, stop_on_newline=True)

            elif mode == "rmt_zero_kv":
                chunks = [tok.encode(ch, add_special_tokens=False) for ch in ep["chunks_text"]]
                n_ch_tok = sum(len(c) for c in chunks)
                total_stream_tokens += n_ch_tok
                do_trace = capture_gate_trace and (idx == 0)
                mem, dtrace = model.ingest_chunks_with_drift(chunks, record_drift=do_trace)
                if do_trace:
                    trace_sample = dtrace
                state_bytes = model.state_nbytes
                q_ids = tok.encode(format_ruler_query_prompt(spec, q["var"]), add_special_tokens=False)
                model_processed_tokens += n_ch_tok + len(q_ids)
                pred, _ = model.generate_from_chunk(q_ids, mem=mem, max_tokens=8, stop_on_newline=True)

            elif mode in ("matched_sliding_4k", "matched_full_kv", "stock_full_kv", "stock_zero_kv"):
                doc_ids = tok.encode("\n".join(ep["chunks_text"]), add_special_tokens=False)
                total_stream_tokens += len(doc_ids)
                if mode == "stock_zero_kv":
                    q_ids = tok.encode(format_ruler_query_prompt(spec, q["var"]), add_special_tokens=False)
                    model_processed_tokens += len(q_ids)
                    pred, _, pkv = stock_generate_greedy_torch(model, spec, tok, q_ids, max_tokens=8, stop_on_newline=True)
                    del pkv
                    state_bytes = 0
                else:
                    use_ids = doc_ids[-3840:] if mode == "matched_sliding_4k" else doc_ids
                    prefix_ids = tok.encode(
                        spec.format_system(RULER_SYS_PROMPT) + "<|im_start|>user\n", add_special_tokens=False
                    )
                    suffix_ids = tok.encode(
                        f"\n\nWhat is the current value of variable {q['var']}?<|im_end|>\n"
                        + spec.format_assistant_prefix(empty_think=True),
                        add_special_tokens=False,
                    )
                    full_prompt = prefix_ids + use_ids + suffix_ids
                    model_processed_tokens += len(full_prompt)
                    if mode == "stock_full_kv":
                        pred, _, pkv = stock_generate_greedy_torch(
                            model, spec, tok, full_prompt, max_tokens=8, stop_on_newline=True, prefill_chunk_size=2048
                        )
                    else:
                        pred, _, pkv = model.generate_greedy(
                            full_prompt, max_tokens=8, stop_on_newline=True, prefill_chunk_size=2048
                        )
                    state_bytes = max(state_bytes, cache_nbytes_torch(pkv)["total_bytes"])
                    del pkv
            else:
                raise ValueError(f"Unknown RULER eval mode: {mode}")

            correct_vec.append(1 if grade_ruler_answer(pred, q["target"]) else 0)
        except torch.cuda.OutOfMemoryError:
            status = "cuda_oom"
            cleanup_torch()
            break

    dt = time.perf_counter() - t0
    peak_gib = get_peak_vram_gib()
    cleanup_torch()
    n_done = len(correct_vec)
    res: Dict[str, Any] = {
        "status": status,
        "n_completed": n_done,
        "n_target": len(episodes),
        "acc_pct": round(100.0 * sum(correct_vec) / max(n_done, 1), 2) if n_done > 0 else 0.0,
        "avg_stream_tokens": round(total_stream_tokens / max(n_done, 1), 1) if n_done > 0 else 0.0,
        "total_tokens": total_stream_tokens,
        "model_processed_tokens": model_processed_tokens,
        "elapsed_s": round(dt, 2),
        "tok_per_sec": round(total_stream_tokens / max(dt, 1e-6), 1),
        "model_tok_per_sec": round(model_processed_tokens / max(dt, 1e-6), 1),
        "peak_vram_gib": round(peak_gib, 3),
        "state_bytes": int(state_bytes),
        "state_kb": round(state_bytes / 1024.0, 2),
        "state_mb": round(state_bytes / (1024.0**2), 2),
        "correct_vec": correct_vec,
    }
    if trace_sample is not None:
        res["trace_sample"] = trace_sample
    return res
