"""PyTorch CUDA/MPS/CPU Training & Surgical Calibration Engine (`torch_trainer.py`).

100% Bitter-Lesson pure training primitives mirroring `register_lora/trainer.py`:
  1. `sample_synthetic_live_sym_state`: Realistic rank-K orthonormal Delta-Rule outer-product
     state sampler spanning `m_occ in [0, 14]`, supporting both canonical slots (`d_v=4`) and
     unit-norm learned value slots (`d_v=8`).
  2. `FrozenPrefixCacheTorch` & `FrozenChunkPoolCacheTorch`: Strictly ephemeral RAM `bfloat16`
     caches of frozen prefix hidden states (`0 MB` written to disk, freed immediately).
  3. `RegisterLoRATrainerTorch`:
     - Exact 5-stage discrete STE homotopy (`s1..s4`), cosine LR, AdamW, gradient clipping,
       fast saddle re-init reusing `FrozenPrefixCacheTorch`, Stage-0 entity lock (`b2_first_frac`),
       surprise-weighted CE (`hard_ce_max`), unlabeled background-prose invariance (`loss_bg_invariance`),
       and rank-K live-state general-text preservation with live-vs-fresh hidden-state consistency.
     - `calibrate_readback_collateral`: Optional surgical readback-only calibration freezing
       `sem_pooler`, `assoc_mem`, and `scalar_alu`.
"""
from __future__ import annotations

import gc
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.register_lora_torch import (
    RegisterLoRATorch,
    SymState,
    canonical_value_slots_np,
)

GIB = 1024**3


def cleanup_torch() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_gib() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated()) / GIB
    return 0.0


def sample_synthetic_live_sym_state(
    batch_size: int,
    n_heads: int = 4,
    d_v: int = 4,
    d_k: int = 256,
    n_ch: int = 10,
    n_lin: int = 8,
    k_low: int = 1,
    k_high: int = 8,
    k_tail_high: int = 14,
    zero_prob: float = 0.18,
    tail_prob: float = 0.15,
    learned_value_slots: bool = False,
    rng: Optional[np.random.Generator] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> SymState:
    """Sample realistic rank-K Delta-Rule associative states spanning `m_occ in [0, 14]`."""
    if rng is None:
        rng = np.random.default_rng()

    v_canon = canonical_value_slots_np(n_heads, d_v)
    M_np = np.zeros((batch_size, n_heads, d_v, d_k), dtype=np.float32)
    h_np = np.zeros((batch_size, 1, n_ch), dtype=np.float32)
    n_np = np.zeros((batch_size, 1), dtype=np.float32)

    for b in range(batch_size):
        u_draw = float(rng.random())
        if u_draw < zero_prob:
            continue
        if u_draw < zero_prob + tail_prob:
            k_base = int(rng.integers(k_high + 1, k_tail_high + 1))
        else:
            k_base = int(rng.integers(k_low, k_high + 1))

        n_np[b, 0] = float(max(1, k_base + int(rng.integers(0, 6))))
        for h in range(n_heads):
            k_h = max(0, min(d_k, k_base + int(rng.integers(-1, 2))))
            if k_h == 0:
                continue
            g = rng.standard_normal((d_k, k_h)).astype(np.float64)
            q, _ = np.linalg.qr(g)
            q_f = q.astype(np.float32)  # [d_k, k_h]
            amps = rng.uniform(0.92, 1.08, size=(k_h,)).astype(np.float32)
            if learned_value_slots:
                vs = rng.standard_normal((d_v, k_h)).astype(np.float32)
                vs /= np.maximum(np.linalg.norm(vs, axis=0, keepdims=True), 1e-6)
                M_np[b, h] = (vs * amps[None, :]) @ q_f.T
            else:
                key_sum = q_f @ amps
                M_np[b, h] = np.outer(v_canon[h], key_sum)
            M_np[b, h] += rng.standard_normal((d_v, d_k)).astype(np.float32) * (0.015 / math.sqrt(d_k))

        if n_lin > 0:
            h_np[b, 0, :n_lin] = rng.integers(-2, max(4, k_base + 3), size=(n_lin,)).astype(np.float32)
        if n_ch > n_lin:
            h_np[b, 0, n_lin:] = rng.uniform(-math.pi, math.pi, size=(n_ch - n_lin,)).astype(np.float32)

    dev = torch.device(device) if device is not None else torch.device("cpu")
    return SymState(
        M=torch.from_numpy(M_np).to(dev),
        h_alu=torch.from_numpy(h_np).to(dev),
        n_chunks=torch.from_numpy(n_np).to(dev),
    )


def collate_general_batch_torch(
    seqs: List[List[int]],
    pad_id: int,
    rng: random.Random,
    device: torch.device,
    n_picks: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(seqs)
    max_len = max(len(s) for s in seqs)
    arr = np.full((B, max_len), pad_id, dtype=np.int64)
    bi, ti, tg = [], [], []
    for b, s in enumerate(seqs):
        arr[b, : len(s)] = s
        n_pos = len(s) - 1
        picks = sorted(rng.sample(range(n_pos), k=min(n_picks, n_pos)))
        for p in picks:
            bi.append(b)
            ti.append(p)
            tg.append(s[p + 1])
    return (
        torch.from_numpy(arr).to(device),
        torch.tensor(bi, dtype=torch.long, device=device),
        torch.tensor(ti, dtype=torch.long, device=device),
        torch.tensor(tg, dtype=torch.long, device=device),
    )


class FrozenPrefixCacheTorch:
    """Ephemeral RAM `bfloat16` packed cache of frozen prefix hidden states (`0 MB` disk)."""

    def __init__(
        self,
        model: RegisterLoRATorch,
        items: List[Dict[str, Any]],
        pad_id: int,
        extract_bs: int = 32,
        store_on_gpu: bool = False,
    ):
        self.pad_id = pad_id
        self.d_model = model.d_model
        t0 = time.perf_counter()

        ev_seqs: List[List[int]] = []
        self.ep_ev_idx: List[List[int]] = []
        for it in items:
            idxs = []
            for ch in it["event_chunks"]:
                idxs.append(len(ev_seqs))
                ev_seqs.append(ch)
            self.ep_ev_idx.append(idxs)

        q_seqs: List[List[int]] = []
        self.ep_q_meta: List[List[Tuple[int, int, int]]] = []
        for it in items:
            qms = []
            for q in it["queries"]:
                qms.append((len(q_seqs), int(q["step_idx"]), len(q["prompt_ids"])))
                q_seqs.append(q["full_ids"])
            self.ep_q_meta.append(qms)

        self.ev_seqs = ev_seqs
        self.q_seqs = q_seqs
        self.ev_h, self.ev_offsets = self._extract_packed(
            model, ev_seqs, pad_id, extract_bs, drop_last=False, store_on_gpu=store_on_gpu
        )
        self.q_h, self.q_offsets = self._extract_packed(
            model, q_seqs, pad_id, extract_bs, drop_last=True, store_on_gpu=store_on_gpu
        )
        total_mb = (
            self.ev_h.numel() * self.ev_h.element_size() + self.q_h.numel() * self.q_h.element_size()
        ) / (1024**2)
        loc = str(self.ev_h.device)
        print(
            f"  [FrozenPrefixCacheTorch] Extracted {len(ev_seqs)} event + {len(q_seqs)} query chunks "
            f"in {time.perf_counter()-t0:.1f}s ({total_mb:.0f} MB ephemeral {loc}, 0 MB disk)",
            flush=True,
        )

    @staticmethod
    @torch.inference_mode()
    def _extract_packed(
        model: RegisterLoRATorch,
        seqs: List[List[int]],
        pad_id: int,
        batch_size: int,
        drop_last: bool,
        store_on_gpu: bool = False,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        lengths = [len(s) - (1 if drop_last else 0) for s in seqs]
        order = np.argsort(lengths)
        total_tok = int(sum(lengths))
        storage_dev = model.device if store_on_gpu else torch.device("cpu")
        packed = torch.empty((total_tok, model.d_model), dtype=torch.bfloat16, device=storage_dev)
        offsets = np.zeros((len(seqs) + 1,), dtype=np.int64)
        cur = 0
        for i, L in enumerate(lengths):
            offsets[i] = cur
            cur += L
        offsets[len(seqs)] = cur

        was_training = model.adapter_module.training
        model.set_train_mode(False)
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            max_l = max(lengths[i] for i in b_idx)
            arr = np.full((len(b_idx), max_l), pad_id, dtype=np.int64)
            for row, i in enumerate(b_idx):
                s = seqs[i][:-1] if drop_last else seqs[i]
                arr[row, : len(s)] = s
            _, _, h_pre = model.extract_prefix_features(torch.from_numpy(arr))
            h_bf = h_pre.to(device=storage_dev, dtype=torch.bfloat16)
            for row, i in enumerate(b_idx):
                L = lengths[i]
                packed[offsets[i] : offsets[i] + L] = h_bf[row, :L]
        if was_training:
            model.set_train_mode(True)
        cleanup_torch()
        return packed, offsets

    def sample_batch(self, model: RegisterLoRATorch, ep_indices: Sequence[int]) -> Tuple[Any, ...]:
        dev = model.device
        B = len(ep_indices)
        C_max = max(len(self.ep_ev_idx[e]) for e in ep_indices)
        max_ev_t = max(len(self.ev_seqs[idx]) for e in ep_indices for idx in self.ep_ev_idx[e])

        ev_ids_np = np.full((B, C_max, max_ev_t), self.pad_id, dtype=np.int64)
        ev_mask_np = np.zeros((B, C_max, max_ev_t), dtype=np.float32)
        ev_valid_np = np.zeros((B, C_max), dtype=np.float32)
        ev_h = torch.zeros((B, C_max, max_ev_t, self.d_model), dtype=torch.bfloat16, device=self.ev_h.device)

        n_tok = 0
        for b, e in enumerate(ep_indices):
            for c, flat_i in enumerate(self.ep_ev_idx[e]):
                s = self.ev_seqs[flat_i]
                L = len(s)
                ev_ids_np[b, c, :L] = s
                ev_mask_np[b, c, :L] = 1.0
                ev_valid_np[b, c] = 1.0
                ev_h[b, c, :L] = self.ev_h[self.ev_offsets[flat_i] : self.ev_offsets[flat_i + 1]]
                n_tok += L

        ev_ids_t = torch.from_numpy(ev_ids_np.reshape(B * C_max, max_ev_t)).to(dev)
        ev_x0 = model.compute_l0_scaled(ev_ids_t).reshape(B, C_max, max_ev_t, self.d_model)
        ev_h_dev = ev_h.to(device=dev, dtype=model.base_dtype, non_blocking=True)
        ev_xtap = model.compute_tap_scaled(ev_h_dev)

        q_step_idx: List[int] = []
        q_batch_idx: List[int] = []
        q_flat_list: List[Tuple[int, int]] = []
        for b, e in enumerate(ep_indices):
            for flat_q, st_idx, plen in self.ep_q_meta[e]:
                q_step_idx.append(st_idx)
                q_batch_idx.append(b)
                q_flat_list.append((flat_q, plen))

        Q = len(q_flat_list)
        max_q_t = max(len(self.q_seqs[fq]) - 1 for fq, _ in q_flat_list)
        q_ids_np = np.full((Q, max_q_t), self.pad_id, dtype=np.int64)
        q_pmask_np = np.zeros((Q, max_q_t), dtype=np.float32)
        q_h = torch.zeros((Q, max_q_t, self.d_model), dtype=torch.bfloat16, device=self.q_h.device)
        sup_qi, sup_ti, sup_tg = [], [], []

        for qi, (fq, plen) in enumerate(q_flat_list):
            seq = self.q_seqs[fq]
            in_len = len(seq) - 1
            q_ids_np[qi, :in_len] = seq[:-1]
            q_pmask_np[qi, :plen] = 1.0
            q_h[qi, :in_len] = self.q_h[self.q_offsets[fq] : self.q_offsets[fq + 1]]
            n_tok += len(seq)
            for pos in range(plen - 1, in_len):
                sup_qi.append(qi)
                sup_ti.append(pos)
                sup_tg.append(seq[pos + 1])

        q_ids_t = torch.from_numpy(q_ids_np).to(dev)
        q_x0 = model.compute_l0_scaled(q_ids_t)
        q_h_pre = q_h.to(device=dev, dtype=model.base_dtype, non_blocking=True)
        q_xtap = model.compute_tap_scaled(q_h_pre)

        return (
            ev_x0.detach(),
            ev_xtap.detach(),
            torch.from_numpy(ev_mask_np).to(dev),
            torch.from_numpy(ev_valid_np).to(dev),
            q_step_idx,
            q_batch_idx,
            q_x0.detach(),
            q_xtap.detach(),
            torch.from_numpy(q_pmask_np).to(dev),
            q_h_pre.detach(),
            torch.tensor(sup_qi, dtype=torch.long, device=dev),
            torch.tensor(sup_ti, dtype=torch.long, device=dev),
            torch.tensor(sup_tg, dtype=torch.long, device=dev),
            n_tok,
        )


class FrozenChunkPoolCacheTorch:
    """Ephemeral RAM prefix cache for unlabeled background-prose or general-mix sequences."""

    def __init__(
        self,
        model: RegisterLoRATorch,
        seqs: List[List[int]],
        pad_id: int,
        extract_bs: int = 32,
        drop_last: bool = False,
        label: str = "FrozenChunkPoolCacheTorch",
        store_on_gpu: bool = False,
    ):
        self.pad_id = pad_id
        self.d_model = model.d_model
        self.seqs = seqs
        self.drop_last = bool(drop_last)
        t0 = time.perf_counter()
        self.h, self.offsets = FrozenPrefixCacheTorch._extract_packed(
            model, seqs, pad_id, extract_bs, drop_last=drop_last, store_on_gpu=store_on_gpu
        )
        mb = self.h.numel() * self.h.element_size() / (1024**2)
        print(
            f"  [{label}] Extracted {len(seqs)} chunks in {time.perf_counter()-t0:.1f}s "
            f"({mb:.0f} MB ephemeral {self.h.device}, 0 MB disk)",
            flush=True,
        )

    def sample_bg_batch(
        self, model: RegisterLoRATorch, indices: Sequence[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        dev = model.device
        B = len(indices)
        lens = [len(self.seqs[i]) - (1 if self.drop_last else 0) for i in indices]
        max_t = max(lens)
        ids_np = np.full((B, max_t), self.pad_id, dtype=np.int64)
        mask_np = np.zeros((B, max_t), dtype=np.float32)
        h_buf = torch.zeros((B, max_t, self.d_model), dtype=torch.bfloat16, device=self.h.device)
        n_tok = 0
        for row, i in enumerate(indices):
            s = self.seqs[i][:-1] if self.drop_last else self.seqs[i]
            L = len(s)
            ids_np[row, :L] = s
            mask_np[row, :L] = 1.0
            h_buf[row, :L] = self.h[self.offsets[i] : self.offsets[i] + L]
            n_tok += L
        x0 = model.compute_l0_scaled(torch.from_numpy(ids_np).to(dev))
        h_pre = h_buf.to(device=dev, dtype=model.base_dtype, non_blocking=True)
        xtap = model.compute_tap_scaled(h_pre)
        return x0.detach(), xtap.detach(), torch.from_numpy(mask_np).to(dev), n_tok

    def sample_general_lm_batch(
        self, model: RegisterLoRATorch, indices: Sequence[int], rng: random.Random, n_picks: int = 16
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        assert self.drop_last, "sample_general_lm_batch requires drop_last=True"
        dev = model.device
        B = len(indices)
        lens = [len(self.seqs[i]) - 1 for i in indices]
        max_t = max(lens)
        ids_np = np.full((B, max_t), self.pad_id, dtype=np.int64)
        h_buf = torch.zeros((B, max_t, self.d_model), dtype=torch.bfloat16, device=self.h.device)
        bi, ti, tg = [], [], []
        n_tok = 0
        for row, i in enumerate(indices):
            s = self.seqs[i]
            in_len = len(s) - 1
            ids_np[row, :in_len] = s[:-1]
            h_buf[row, :in_len] = self.h[self.offsets[i] : self.offsets[i] + in_len]
            n_tok += len(s)
            picks = sorted(rng.sample(range(in_len), k=min(n_picks, in_len)))
            for p in picks:
                bi.append(row)
                ti.append(p)
                tg.append(s[p + 1])
        x0 = model.compute_l0_scaled(torch.from_numpy(ids_np).to(dev))
        h_pre = h_buf.to(device=dev, dtype=model.base_dtype, non_blocking=True)
        xtap = model.compute_tap_scaled(h_pre)
        return (
            h_pre.detach(),
            x0.detach(),
            xtap.detach(),
            torch.tensor(bi, dtype=torch.long, device=dev),
            torch.tensor(ti, dtype=torch.long, device=dev),
            torch.tensor(tg, dtype=torch.long, device=dev),
            n_tok,
        )


class RegisterLoRATrainerTorch:
    """Fast PyTorch CUDA/MPS/CPU trainer for RegisterLoRA with 5-stage STE homotopy."""

    def __init__(self, model: RegisterLoRATorch):
        self.model = model

    def train(
        self,
        train_items: List[Dict[str, Any]],
        gen_pool: List[List[int]],
        bg_prose_pool: Optional[List[List[int]]] = None,
        save_path: Optional[Union[str, Path]] = None,
        ckpt_name: str = "register_lora_torch",
        steps: int = 900,
        batch_size: int = 8,
        bg_batch_size: int = 8,
        lr: float = 2.5e-3,
        seed: int = 101,
        lambda_alu: float = 0.040,
        lambda_assoc: float = 0.006,
        lambda_bg: float = 0.0,
        bg_start_frac: float = 0.28,
        weight_decay: float = 1e-2,
        extract_bs: int = 32,
        saddle_check_step: int = 240,
        saddle_loss_thresh: float = 0.06,
        max_restarts: int = 2,
        b2_first_frac: float = 0.0,
        hard_ce_max: float = 0.0,
        gen_every: int = 8,
        gen_consistency_weight: float = 0.30,
        prefix_cache: Optional[FrozenPrefixCacheTorch] = None,
        gen_cache: Optional[FrozenChunkPoolCacheTorch] = None,
        bg_cache: Optional[FrozenChunkPoolCacheTorch] = None,
        store_cache_on_gpu: bool = False,
        log_every: int = 50,
    ) -> Dict[str, Any]:
        model = self.model
        reset_peak_vram()
        t0 = time.perf_counter()
        pad_id = model.spec.pad_token_id

        owns_prefix = prefix_cache is None
        if owns_prefix:
            prefix_cache = FrozenPrefixCacheTorch(
                model, train_items, pad_id=pad_id, extract_bs=extract_bs, store_on_gpu=store_cache_on_gpu
            )
        owns_gen = gen_cache is None and len(gen_pool) >= batch_size
        if owns_gen:
            gen_cache = FrozenChunkPoolCacheTorch(
                model,
                gen_pool,
                pad_id=pad_id,
                extract_bs=extract_bs,
                drop_last=True,
                label="GenMixCacheTorch",
                store_on_gpu=store_cache_on_gpu,
            )
        owns_bg = bg_cache is None and bool(bg_prose_pool)
        if owns_bg and bg_prose_pool:
            bg_cache = FrozenChunkPoolCacheTorch(
                model,
                bg_prose_pool,
                pad_id=pad_id,
                extract_bs=extract_bs,
                drop_last=False,
                label="BgProseCacheTorch",
                store_on_gpu=store_cache_on_gpu,
            )

        n_eps = len(train_items)
        warmup = min(25, max(12, steps // 30))
        n_tokens_total = 0
        restarts_used = 0
        attempts = max_restarts + 1
        task_losses: List[float] = []

        for attempt in range(attempts):
            cur_seed = seed + attempt * 1009
            torch.manual_seed(cur_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cur_seed)
            model.adapter_module.reset_parameters_v4()
            model.adapter_module.to(device=model.device, dtype=torch.float32)

            if attempt > 0:
                restarts_used = attempt
                print(
                    f"  [{ckpt_name} | RegisterLoRA-PT] Saddle detected -> fast re-init "
                    f"(attempt {attempt+1}/{attempts}, seed={cur_seed})",
                    flush=True,
                )

            model.set_train_mode(True)
            opt = torch.optim.AdamW(model.adapter_module.parameters(), lr=lr, weight_decay=weight_decay)

            brng = random.Random(cur_seed)
            grng = random.Random(cur_seed + 999)
            bg_rng = random.Random(cur_seed + 1999)
            np_rng = np.random.default_rng(cur_seed + 2999)
            task_losses = []
            hit_saddle = False

            for st in range(steps):
                prog = st / max(steps - 1, 1)
                if st < warmup:
                    lr_now = lr * (st + 1) / warmup
                else:
                    p2 = (st - warmup) / max(steps - warmup, 1)
                    lr_now = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * p2)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                in_stage0 = bool(b2_first_frac > 0.0 and prog < b2_first_frac)
                model.adapter_module.ablate_zero_scalar_alu = in_stage0
                model.adapter_module.stage0_entity_lock = in_stage0
                if hard_ce_max > 0.0:
                    if prog < 0.50:
                        hard_ce_now = hard_ce_max
                    elif prog < 0.88:
                        hard_ce_now = 0.65 * hard_ce_max
                    else:
                        hard_ce_now = 0.65 * hard_ce_max * max(0.0, 1.0 - (prog - 0.88) / 0.12)
                else:
                    hard_ce_now = 0.0

                s1_end = 0.54 if (b2_first_frac > 0.0 and steps >= 1100) else (0.48 if b2_first_frac > 0.0 else 0.42)
                s2_end = 0.68 if (b2_first_frac > 0.0 and steps >= 1100) else (0.64 if b2_first_frac > 0.0 else 0.60)
                s3_end = 0.78 if (b2_first_frac > 0.0 and steps >= 1100) else (0.76 if b2_first_frac > 0.0 else 0.72)
                s4_end = 0.89 if (b2_first_frac > 0.0 and steps >= 1100) else (0.88 if b2_first_frac > 0.0 else 0.86)

                if prog < s1_end:
                    hard_alpha, inv_tau, lam_alu_now, lam_assoc_now = 0.0, 1.0, 0.0, 0.0
                elif prog < s2_end:
                    frac = (prog - s1_end) / max(s2_end - s1_end, 1e-6)
                    hard_alpha, inv_tau = 0.0, 1.0 + 1.0 * frac
                    lam_alu_now, lam_assoc_now = lambda_alu * frac, 0.0
                elif prog < s3_end:
                    frac = (prog - s2_end) / max(s3_end - s2_end, 1e-6)
                    hard_alpha, inv_tau = 0.0, 2.0 + 1.5 * frac
                    lam_alu_now, lam_assoc_now = lambda_alu, lambda_assoc * frac
                elif prog <= s4_end:
                    frac = (prog - s3_end) / max(s4_end - s3_end, 1e-6)
                    hard_alpha, inv_tau = frac, 3.5 + 0.5 * frac
                    lam_alu_now, lam_assoc_now = lambda_alu, lambda_assoc
                else:
                    hard_alpha, inv_tau = 1.0, 4.0
                    lam_alu_now, lam_assoc_now = lambda_alu, lambda_assoc

                if bg_cache is None or lambda_bg <= 0.0 or prog < bg_start_frac:
                    lam_bg_now = 0.0
                elif prog < min(s3_end, bg_start_frac + 0.35):
                    frac_bg = (prog - bg_start_frac) / max(min(s3_end, bg_start_frac + 0.35) - bg_start_frac, 1e-6)
                    lam_bg_now = lambda_bg * frac_bg
                else:
                    lam_bg_now = lambda_bg

                model.set_schedule(inv_tau_scale=inv_tau, hard_alpha=hard_alpha)
                opt.zero_grad(set_to_none=True)

                is_gen = (
                    (prog >= max(0.24, b2_first_frac + 0.04))
                    and (gen_every > 0 and (st % gen_every == gen_every - 1))
                    and (gen_cache is not None)
                    and (len(gen_cache.seqs) >= batch_size)
                )
                if is_gen:
                    assert gen_cache is not None
                    g_picks = grng.sample(range(len(gen_cache.seqs)), batch_size)
                    gh_pre, gx0, gxtap, bi, ti, tg, g_ntok = gen_cache.sample_general_lm_batch(
                        model, g_picks, grng, n_picks=20
                    )
                    n_tokens_total += g_ntok
                    g_sym = sample_synthetic_live_sym_state(
                        batch_size,
                        n_heads=model.n_heads,
                        d_v=model.d_v,
                        d_k=model.d_k,
                        n_ch=model.n_ch,
                        n_lin=model.config.n_lin,
                        zero_prob=0.25,
                        tail_prob=0.20,
                        learned_value_slots=model.config.learned_value_slots,
                        rng=np_rng,
                        device=model.device,
                    )
                    loss = model.forward_general_mix_loss(
                        gh_pre, gx0, gxtap, bi, ti, tg, sym_state=g_sym, consistency_weight=gen_consistency_weight
                    )
                else:
                    ep_idx = brng.sample(range(n_eps), min(batch_size, n_eps))
                    *feat_args, ntok = prefix_cache.sample_batch(model, ep_idx)
                    n_tokens_total += ntok
                    loss = model.forward_chunked_batch_loss(
                        *feat_args,
                        lambda_alu=lam_alu_now,
                        lambda_assoc=lam_assoc_now,
                        hard_ce_weight=hard_ce_now,
                    )
                    if bg_cache is not None and lam_bg_now > 0.0:
                        bg_picks = bg_rng.sample(range(len(bg_cache.seqs)), k=min(bg_batch_size, len(bg_cache.seqs)))
                        bg_x0, bg_xtap, bg_mask, bg_ntok = bg_cache.sample_bg_batch(model, bg_picks)
                        n_tokens_total += bg_ntok
                        bg_sym0 = sample_synthetic_live_sym_state(
                            len(bg_picks),
                            n_heads=model.n_heads,
                            d_v=model.d_v,
                            d_k=model.d_k,
                            n_ch=model.n_ch,
                            n_lin=model.config.n_lin,
                            zero_prob=0.15,
                            tail_prob=0.15,
                            learned_value_slots=model.config.learned_value_slots,
                            rng=np_rng,
                            device=model.device,
                        )
                        l_bg = model.forward_bg_invariance_loss(bg_sym0, bg_x0, bg_xtap, bg_tok_mask=bg_mask)
                        loss = loss + lam_bg_now * l_bg

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.adapter_module.parameters(), 1.0)
                opt.step()

                lv = float(loss.detach().item())
                if not is_gen:
                    task_losses.append(lv)

                if (st + 1) % max(1, log_every) == 0 or st + 1 == steps:
                    recent = sum(task_losses[-25:]) / max(len(task_losses[-25:]), 1)
                    print(
                        f"  [{ckpt_name} | RegisterLoRA-PT] step {st+1:4d}/{steps} | loss={recent:.4f} | "
                        f"alpha={hard_alpha:.2f} tau={inv_tau:.2f} bg={lam_bg_now:.2f} | "
                        f"lr={lr_now:.2e} | {time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

                if (
                    saddle_check_step > 0
                    and (st + 1) == saddle_check_step
                    and attempt < (attempts - 1)
                ):
                    if hard_ce_max > 0.0:
                        with torch.no_grad():
                            raw_vals = []
                            for _ in range(3):
                                chk_idx = brng.sample(range(n_eps), min(batch_size, n_eps))
                                *chk_args, _ = prefix_cache.sample_batch(model, chk_idx)
                                raw_vals.append(
                                    float(model.forward_chunked_batch_loss(*chk_args, 0.0, 0.0, 0.0).item())
                                )
                            chk_val = sum(raw_vals) / len(raw_vals)
                    else:
                        chk_val = sum(task_losses[-25:]) / max(len(task_losses[-25:]), 1)
                    if chk_val > saddle_loss_thresh:
                        print(
                            f"  [{ckpt_name} | RegisterLoRA-PT] Saddle check triggered at step {st+1}: "
                            f"raw_ce={chk_val:.4f} > {saddle_loss_thresh:.4f}",
                            flush=True,
                        )
                        hit_saddle = True
                        model.adapter_module.ablate_zero_scalar_alu = False
                        model.adapter_module.stage0_entity_lock = False
                        del opt, loss
                        if "feat_args" in locals():
                            del feat_args
                        cleanup_torch()
                        break

            if not hit_saddle:
                break

        model.adapter_module.ablate_zero_scalar_alu = False
        model.adapter_module.stage0_entity_lock = False
        model.finalize_temperature()
        model.set_train_mode(False)

        if owns_prefix:
            del prefix_cache
        if owns_gen and gen_cache is not None:
            del gen_cache
        if owns_bg and bg_cache is not None:
            del bg_cache

        dt = time.perf_counter() - t0
        peak_gib = get_peak_vram_gib()
        ckpt_kb = None
        if save_path is not None:
            nb = model.save_adapter(
                save_path,
                metadata={
                    "ckpt_name": ckpt_name,
                    "steps": steps,
                    "batch_size": batch_size,
                    "lr": lr,
                    "seed": seed,
                    "lambda_bg": lambda_bg,
                    "restarts_used": restarts_used,
                },
            )
            ckpt_kb = round(nb / 1024.0, 2)
        cleanup_torch()

        return {
            "ckpt_name": ckpt_name,
            "backbone": model.spec.family,
            "trainable_params": model.trainable_param_count(),
            "state_bytes": model.config.state_nbytes,
            "ckpt_path": str(save_path) if save_path is not None else None,
            "ckpt_kb": ckpt_kb,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "restarts_used": restarts_used,
            "train_seconds": round(dt, 2),
            "tokens_processed": n_tokens_total,
            "peak_vram_gib": round(peak_gib, 3),
            "init_task_loss": round(task_losses[0], 4) if task_losses else None,
            "final_task_loss": round(sum(task_losses[-25:]) / max(len(task_losses[-25:]), 1), 4)
            if task_losses
            else None,
        }

    def calibrate_readback_collateral(
        self,
        train_items: List[Dict[str, Any]],
        gen_pool: List[List[int]],
        save_path: Optional[Union[str, Path]] = None,
        steps: int = 160,
        batch_size: int = 8,
        lr: float = 5e-4,
        seed: int = 2026410,
        extract_bs: int = 32,
        task_loss_weight: float = 4.0,
        gen_loss_weight: float = 0.30,
        consistency_weight: float = 0.60,
        anchor_weight: float = 0.08,
        max_train_episodes: int = 500,
        ckpt_name: str = "calibrated_readback",
    ) -> Dict[str, Any]:
        """Surgical readback-only collateral calibration freezing `sem_pooler`, `assoc_mem`, `scalar_alu`."""
        model = self.model
        reset_peak_vram()
        t0 = time.perf_counter()
        pad_id = model.spec.pad_token_id
        cal_items = random.Random(seed + 13).sample(train_items, min(max_train_episodes, len(train_items)))

        prefix_cache = FrozenPrefixCacheTorch(model, cal_items, pad_id=pad_id, extract_bs=extract_bs)
        gen_cache = FrozenChunkPoolCacheTorch(
            model, gen_pool, pad_id=pad_id, extract_bs=extract_bs, drop_last=True, label="GenCalCache"
        )

        # Precompute frozen controller query readouts + harvest real detached live states
        model.set_train_mode(False)
        q_z_list: List[np.ndarray] = []
        q_flat_meta: List[Tuple[int, int]] = []
        real_live_M: List[np.ndarray] = []
        real_live_h: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(cal_items), 16):
                ep_idx = list(range(start, min(start + 16, len(cal_items))))
                (
                    ev_x0, ev_xtap, ev_mask, ev_valid,
                    q_step_idx, q_batch_idx, q_x0, q_xtap, q_pmask, _q_h_pre,
                    _sq, _st, _sg, _ntok,
                ) = prefix_cache.sample_batch(model, ep_idx)
                B_loc, C_max, _, _ = ev_x0.shape
                sym = model.make_sym_state(batch_size=B_loc)
                M_hist = [sym.M]
                h_hist = [sym.h_alu]
                for c in range(C_max):
                    sym, _, _ = model.adapter_module.update_sym_cache_from_features(
                        sym, ev_x0[:, c], ev_xtap[:, c], tok_mask=ev_mask[:, c], valid_mask=ev_valid[:, c]
                    )
                    M_hist.append(sym.M)
                    h_hist.append(sym.h_alu)
                M_q = torch.cat([M_hist[st][b : b + 1] for st, b in zip(q_step_idx, q_batch_idx)], dim=0)
                h_q = torch.cat([h_hist[st][b : b + 1] for st, b in zip(q_step_idx, q_batch_idx)], dim=0)
                q_sym = SymState(M=M_q, h_alu=h_q, n_chunks=torch.ones((len(q_step_idx), 1), device=model.device))
                z_mem_q, _ = model.adapter_module.build_query_readout(q_sym, q_x0, q_xtap, prompt_mask=q_pmask)
                z_np = z_mem_q.float().cpu().numpy()
                M_np = M_q.float().cpu().numpy()
                h_np = h_q.float().cpu().numpy()
                qi_cur = 0
                for e in ep_idx:
                    for fq, _st, plen in prefix_cache.ep_q_meta[e]:
                        q_z_list.append(z_np[qi_cur])
                        q_flat_meta.append((fq, plen))
                        if len(real_live_M) < 400 and float(np.sum(M_np[qi_cur] ** 2)) > 0.5:
                            real_live_M.append(M_np[qi_cur])
                            real_live_h.append(h_np[qi_cur])
                        qi_cur += 1

        q_z_all = np.stack(q_z_list, axis=0)

        # Freeze controller completely; optimize ONLY compute_slots, readbacks, final_readback
        for mod in (model.adapter_module.sem_pooler, model.adapter_module.assoc_mem, model.adapter_module.scalar_alu):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

        cal_named = [
            (n, p)
            for n, p in model.adapter_module.named_parameters()
            if p.requires_grad
        ]
        anchor_refs = {n: p.detach().clone() for n, p in cal_named if ".w_ctx." not in n}
        opt = torch.optim.AdamW([p for _, p in cal_named], lr=lr, weight_decay=1e-2)

        prng = random.Random(seed)
        np_rng = np.random.default_rng(seed + 77)
        n_q_all = len(q_flat_meta)
        n_gen_all = len(gen_pool)
        warmup = min(15, max(5, steps // 15))
        losses: List[float] = []

        for st in range(steps):
            if st < warmup:
                lr_now = lr * (st + 1) / warmup
            else:
                p2 = (st - warmup) / max(steps - warmup, 1)
                lr_now = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * p2)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            q_picks = prng.sample(range(n_q_all), k=min(batch_size, n_q_all))
            max_qt = max(len(prefix_cache.q_seqs[q_flat_meta[i][0]]) - 1 for i in q_picks)
            qh = torch.zeros((len(q_picks), max_qt, model.d_model), dtype=torch.bfloat16)
            sup_qi, sup_ti, sup_tg = [], [], []
            for row, qi_all in enumerate(q_picks):
                fq, plen = q_flat_meta[qi_all]
                seq = prefix_cache.q_seqs[fq]
                in_len = len(seq) - 1
                qh[row, :in_len] = prefix_cache.q_h[prefix_cache.q_offsets[fq] : prefix_cache.q_offsets[fq + 1]].cpu()
                for pos in range(plen - 1, in_len):
                    sup_qi.append(row)
                    sup_ti.append(pos)
                    sup_tg.append(seq[pos + 1])

            q_h_pre = qh.to(device=model.device, dtype=model.base_dtype)
            q_z_mem = torch.from_numpy(q_z_all[q_picks]).to(device=model.device, dtype=torch.float32)

            g_picks = prng.sample(range(n_gen_all), k=min(batch_size, n_gen_all))
            g_h_pre, g_x0, g_xtap, g_bi, g_ti, g_tg, _ = gen_cache.sample_general_lm_batch(
                model, g_picks, prng, n_picks=20
            )
            Bg = len(g_picks)
            sym_fresh = model.make_sym_state(batch_size=Bg)
            sym_live = sample_synthetic_live_sym_state(
                Bg,
                n_heads=model.n_heads,
                d_v=model.d_v,
                d_k=model.d_k,
                n_ch=model.n_ch,
                n_lin=model.config.n_lin,
                zero_prob=0.0,
                tail_prob=0.20,
                learned_value_slots=model.config.learned_value_slots,
                rng=np_rng,
                device=model.device,
            )
            if real_live_M:
                n_real = max(1, Bg // 3)
                for r_i in range(n_real):
                    pick_r = int(np_rng.integers(0, len(real_live_M)))
                    sym_live.M[r_i] = torch.from_numpy(real_live_M[pick_r]).to(model.device)
                    sym_live.h_alu[r_i] = torch.from_numpy(real_live_h[pick_r]).to(model.device)

            with torch.no_grad():
                g_z_fresh, _ = model.adapter_module.build_query_readout(sym_fresh, g_x0, g_xtap)
                g_z_live, _ = model.adapter_module.build_query_readout(sym_live, g_x0, g_xtap)

            opt.zero_grad(set_to_none=True)
            x_norm_q = model.forward_suffix_hidden(q_h_pre, q_z_mem)
            logits_q = model.project_logits(
                x_norm_q[
                    torch.tensor(sup_qi, dtype=torch.long, device=model.device),
                    torch.tensor(sup_ti, dtype=torch.long, device=model.device),
                    :,
                ]
            ).float()
            loss_task = F.cross_entropy(logits_q, torch.tensor(sup_tg, dtype=torch.long, device=model.device))

            x_norm_gf = model.forward_suffix_hidden(g_h_pre, g_z_fresh)
            loss_gf = F.cross_entropy(model.project_logits(x_norm_gf[g_bi, g_ti, :]).float(), g_tg)
            x_norm_gl = model.forward_suffix_hidden(g_h_pre, g_z_live)
            loss_gl = F.cross_entropy(model.project_logits(x_norm_gl[g_bi, g_ti, :]).float(), g_tg)

            diff = x_norm_gl.float() - x_norm_gf.detach().float()
            norm_ref = torch.clamp(torch.sqrt(torch.mean(x_norm_gf.detach().float() ** 2, dim=-1, keepdim=True) + 1e-6), min=1.0)
            loss_cons = torch.mean((diff / norm_ref) ** 2)

            loss_anchor = torch.tensor(0.0, device=model.device)
            if anchor_refs:
                loss_anchor = sum(torch.mean((p - anchor_refs[n]) ** 2) for n, p in cal_named if n in anchor_refs) / len(anchor_refs)

            loss = (
                task_loss_weight * loss_task
                + gen_loss_weight * (0.35 * loss_gf + 0.65 * loss_gl)
                + consistency_weight * loss_cons
                + anchor_weight * loss_anchor
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in cal_named], 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
            if (st + 1) % 40 == 0 or st + 1 == steps:
                print(
                    f"  [{ckpt_name} | ReadbackCal] step {st+1:3d}/{steps} | loss={sum(losses[-20:])/max(len(losses[-20:]),1):.4f}",
                    flush=True,
                )

        for p in model.adapter_module.parameters():
            p.requires_grad_(True)
        model.set_train_mode(False)
        del prefix_cache, gen_cache, q_z_all, opt
        if save_path is not None:
            model.save_adapter(save_path, metadata={"ckpt_name": ckpt_name, "calibration": "readback_collateral"})
        cleanup_torch()
        return {
            "ckpt_name": ckpt_name,
            "steps": steps,
            "train_seconds": round(time.perf_counter() - t0, 2),
            "final_loss": round(sum(losses[-20:]) / max(len(losses[-20:]), 1), 4),
        }
