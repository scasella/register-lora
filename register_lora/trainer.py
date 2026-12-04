"""MLX Training & `v4.1` Surgical Calibration Engine (`register_lora/trainer.py`).

100% Bitter-Lesson pure training & calibration algorithms on Apple Silicon MLX:
  1. `sample_synthetic_live_sym_state`: realistic rank-K Delta-Rule outer-product state sampler
     `M[b, h] = sum_{j=1}^K v_h u_j^T` with orthonormal unit keys `u_j in S^{d_k-1}` spanning
     the full realistic occupancy spectrum `m_occ in [0, 14]`, paired with integer-valued `h_alu`.
  2. `FrozenPrefixCache` & `FrozenBackgroundProseCache`: strictly ephemeral CPU-RAM `uint16`-viewed
     `bfloat16` prefix caches (`0 MB` written to disk, deleted immediately after training).
  3. `RegisterLoRATrainer`:
     - `train(...)`: full `v4` / `v4.1` 5-stage homotopy with optional staged unlabeled background-prose
       state-invariance loss (`loss_bg_invariance`) and realistic rank-K live-state general mix.
     - `calibrate_readback_collateral(...)`: `v4.1` surgical Granite/general live-cache calibration
       freezing `sem_pooler`, `assoc_mem`, and `scalar_alu` completely while calibrating only
       `compute_slots`, `readbacks`, and `final_readback` with rank-K synthetic + detached real states.
     - `calibrate_bg_selectivity(...)`: `v4.1` warm-start controller+readback calibration on raw
       unlabeled training prose (`loss_bg_invariance`) with temperature relaxation & re-sharpening.
"""
from __future__ import annotations

import gc
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

try:
    import psutil as _psutil
except ImportError:  # pragma: no cover
    _psutil = None

from register_lora.config import canonical_value_slots_np
from register_lora.mlx_engine import GIB, RegisterLoRAMLX
from register_lora.state import SymState


def _get_rss_gib() -> float:
    if _psutil is not None:
        return float(_psutil.Process().memory_info().rss) / GIB
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / GIB


def _cleanup_mlx() -> None:
    try:
        mx.clear_cache()
    except Exception:
        pass
    gc.collect()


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
    rng: Optional[np.random.Generator] = None,
    backend: str = "mlx",
) -> SymState:
    """Sample realistic rank-K Delta-Rule associative states spanning `m_occ in [0, 14]`.

    Constructs `M[b, h] = sum_{j=1}^{K_{b,h}} alpha_j * v_h * u_{b,h,j}^T` with orthonormal
    unit keys `u_{b,h,j} in S^{d_k-1}` and canonical value slots `v_h = e_h`, paired with
    integer-valued linear ALU counts and bounded phase channels.
    """
    if rng is None:
        rng = np.random.default_rng()

    v_canon = canonical_value_slots_np(n_heads, d_v)
    M_np = np.zeros((batch_size, n_heads, d_v, d_k), dtype=np.float32)
    h_np = np.zeros((batch_size, 1, n_ch), dtype=np.float32)
    n_np = np.zeros((batch_size, 1), dtype=np.float32)

    for b in range(batch_size):
        u_draw = float(rng.random())
        if u_draw < zero_prob:
            # Fresh zero state (ensures fresh-cache general preservation stays <= 0.0)
            continue
        if u_draw < zero_prob + tail_prob:
            k_base = int(rng.integers(k_high + 1, k_tail_high + 1))
        else:
            k_base = int(rng.integers(k_low, k_high + 1))

        n_np[b, 0] = float(max(1, k_base + int(rng.integers(0, 6))))
        for h in range(n_heads):
            # Mild per-head occupancy variation around k_base (mirrors partial head selectivity)
            k_h = max(0, min(d_k, k_base + int(rng.integers(-1, 2))))
            if k_h == 0:
                continue
            g = rng.standard_normal((d_k, k_h)).astype(np.float64)
            q, _ = np.linalg.qr(g)  # [d_k, k_h] orthonormal unit columns
            amps = rng.uniform(0.92, 1.08, size=(k_h,)).astype(np.float32)
            # sum_j amps[j] * v_h[:, None] * q[:, j][None, :]
            key_sum = (q.astype(np.float32) @ amps)  # [d_k], ||key_sum||_2^2 = sum(amps^2) ~ k_h
            M_np[b, h] = np.outer(v_canon[h], key_sum)
            # Tiny realistic superposition residual
            M_np[b, h] += (rng.standard_normal((d_v, d_k)).astype(np.float32) * (0.015 / math.sqrt(d_k)))

        # Integer-valued ALU channels + bounded phase channels
        if n_lin > 0:
            h_np[b, 0, :n_lin] = rng.integers(-2, max(4, k_base + 3), size=(n_lin,)).astype(np.float32)
        if n_ch > n_lin:
            h_np[b, 0, n_lin:] = rng.uniform(-math.pi, math.pi, size=(n_ch - n_lin,)).astype(np.float32)

    st = SymState(M=M_np, h_alu=h_np, n_chunks=n_np)
    if backend == "mlx":
        return st.to_mlx()
    if backend == "torch":
        return st.to_torch()
    return st


def collate_general_batch(
    seqs: List[List[int]], pad_id: int, rng: random.Random, n_picks: int = 16
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    B = len(seqs)
    max_len = max(len(s) for s in seqs)
    arr = np.full((B, max_len), pad_id, dtype=np.uint32)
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
        mx.array(arr, dtype=mx.uint32),
        mx.array(bi, dtype=mx.int32),
        mx.array(ti, dtype=mx.int32),
        mx.array(tg, dtype=mx.int32),
    )


class FrozenPrefixCache:
    """Ephemeral CPU-RAM `uint16`-viewed `bfloat16` cache of frozen prefix hidden states `h_pre_tap`.

    NEVER written to disk! Immediately delete after training (`del cache; _cleanup_mlx()`).
    """

    def __init__(
        self,
        model: RegisterLoRAMLX,
        items: List[Dict[str, Any]],
        pad_id: int,
        extract_bs: int = 24,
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
        self.ev_h_u16, self.ev_offsets = self._extract_packed(
            model, ev_seqs, pad_id, extract_bs, drop_last=False
        )
        self.q_h_u16, self.q_offsets = self._extract_packed(
            model, q_seqs, pad_id, extract_bs, drop_last=True
        )
        total_mb = (self.ev_h_u16.nbytes + self.q_h_u16.nbytes) / (1024**2)
        print(
            f"  [FrozenPrefixCache] Extracted {len(ev_seqs)} event + {len(q_seqs)} query chunks "
            f"in {time.perf_counter()-t0:.1f}s ({total_mb:.0f} MB ephemeral CPU RAM, 0 MB disk)",
            flush=True,
        )

    @staticmethod
    def _extract_packed(
        model: RegisterLoRAMLX,
        seqs: List[List[int]],
        pad_id: int,
        batch_size: int,
        drop_last: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        lengths = [len(s) - (1 if drop_last else 0) for s in seqs]
        order = np.argsort(lengths)
        total_tok = int(sum(lengths))
        packed = np.empty((total_tok, model.d_model), dtype=np.uint16)
        offsets = np.zeros((len(seqs) + 1,), dtype=np.int64)
        cur = 0
        for i, L in enumerate(lengths):
            offsets[i] = cur
            cur += L
        offsets[len(seqs)] = cur

        was_training = model.training
        model.set_train_mode(False)
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            max_l = max(lengths[i] for i in b_idx)
            arr = np.full((len(b_idx), max_l), pad_id, dtype=np.uint32)
            for row, i in enumerate(b_idx):
                s = seqs[i][:-1] if drop_last else seqs[i]
                arr[row, : len(s)] = s
            _, _, h_pre = model.extract_prefix_features(mx.array(arr, dtype=mx.uint32))
            h_u16 = np.asarray(h_pre.astype(mx.bfloat16).view(mx.uint16))
            for row, i in enumerate(b_idx):
                L = lengths[i]
                packed[offsets[i] : offsets[i] + L] = h_u16[row, :L]
        if was_training:
            model.set_train_mode(True)
        _cleanup_mlx()
        return packed, offsets

    def sample_batch(self, model: RegisterLoRAMLX, ep_indices: Sequence[int]) -> Tuple[Any, ...]:
        B = len(ep_indices)
        C_max = max(len(self.ep_ev_idx[e]) for e in ep_indices)
        max_ev_t = max(len(self.ev_seqs[idx]) for e in ep_indices for idx in self.ep_ev_idx[e])

        ev_ids_np = np.full((B, C_max, max_ev_t), self.pad_id, dtype=np.uint32)
        ev_mask_np = np.zeros((B, C_max, max_ev_t), dtype=np.float32)
        ev_valid_np = np.zeros((B, C_max), dtype=np.float32)
        ev_h_np = np.zeros((B, C_max, max_ev_t, self.d_model), dtype=np.uint16)

        n_tok = 0
        for b, e in enumerate(ep_indices):
            for c, flat_i in enumerate(self.ep_ev_idx[e]):
                s = self.ev_seqs[flat_i]
                L = len(s)
                ev_ids_np[b, c, :L] = s
                ev_mask_np[b, c, :L] = 1.0
                ev_valid_np[b, c] = 1.0
                ev_h_np[b, c, :L] = self.ev_h_u16[self.ev_offsets[flat_i] : self.ev_offsets[flat_i + 1]]
                n_tok += L

        ev_ids_mx = mx.array(ev_ids_np.reshape(B * C_max, max_ev_t), dtype=mx.uint32)
        ev_x0 = model.compute_l0_scaled(ev_ids_mx).reshape(B, C_max, max_ev_t, self.d_model)
        ev_h_mx = mx.array(ev_h_np).view(mx.bfloat16)
        ev_xtap = model.compute_tap_scaled(ev_h_mx)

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
        q_ids_np = np.full((Q, max_q_t), self.pad_id, dtype=np.uint32)
        q_pmask_np = np.zeros((Q, max_q_t), dtype=np.float32)
        q_h_np = np.zeros((Q, max_q_t, self.d_model), dtype=np.uint16)
        sup_qi, sup_ti, sup_tg = [], [], []

        for qi, (fq, plen) in enumerate(q_flat_list):
            seq = self.q_seqs[fq]
            in_len = len(seq) - 1
            q_ids_np[qi, :in_len] = seq[:-1]
            q_pmask_np[qi, :plen] = 1.0
            q_h_np[qi, :in_len] = self.q_h_u16[self.q_offsets[fq] : self.q_offsets[fq + 1]]
            n_tok += len(seq)
            for pos in range(plen - 1, in_len):
                sup_qi.append(qi)
                sup_ti.append(pos)
                sup_tg.append(seq[pos + 1])

        q_ids_mx = mx.array(q_ids_np, dtype=mx.uint32)
        q_x0 = model.compute_l0_scaled(q_ids_mx)
        q_h_pre = mx.array(q_h_np).view(mx.bfloat16)
        q_xtap = model.compute_tap_scaled(q_h_pre)

        return (
            mx.stop_gradient(ev_x0),
            mx.stop_gradient(ev_xtap),
            mx.array(ev_mask_np, dtype=mx.float32),
            mx.array(ev_valid_np, dtype=mx.float32),
            q_step_idx,
            q_batch_idx,
            mx.stop_gradient(q_x0),
            mx.stop_gradient(q_xtap),
            mx.array(q_pmask_np, dtype=mx.float32),
            mx.stop_gradient(q_h_pre),
            mx.array(sup_qi, dtype=mx.int32),
            mx.array(sup_ti, dtype=mx.int32),
            mx.array(sup_tg, dtype=mx.int32),
            n_tok,
        )


class FrozenChunkPoolCache:
    """Ephemeral CPU-RAM prefix cache for unlabeled background-prose or general-mix sequences."""

    def __init__(
        self,
        model: RegisterLoRAMLX,
        seqs: List[List[int]],
        pad_id: int,
        extract_bs: int = 24,
        drop_last: bool = False,
        label: str = "FrozenChunkPoolCache",
    ):
        self.pad_id = pad_id
        self.d_model = model.d_model
        self.seqs = seqs
        self.drop_last = bool(drop_last)
        t0 = time.perf_counter()
        self.h_u16, self.offsets = FrozenPrefixCache._extract_packed(
            model, seqs, pad_id, extract_bs, drop_last=drop_last
        )
        mb = self.h_u16.nbytes / (1024**2)
        print(
            f"  [{label}] Extracted {len(seqs)} chunks in {time.perf_counter()-t0:.1f}s "
            f"({mb:.0f} MB ephemeral CPU RAM, 0 MB disk)",
            flush=True,
        )

    def sample_bg_batch(
        self, model: RegisterLoRAMLX, indices: Sequence[int]
    ) -> Tuple[mx.array, mx.array, mx.array, int]:
        B = len(indices)
        lens = [len(self.seqs[i]) - (1 if self.drop_last else 0) for i in indices]
        max_t = max(lens)
        ids_np = np.full((B, max_t), self.pad_id, dtype=np.uint32)
        mask_np = np.zeros((B, max_t), dtype=np.float32)
        h_np = np.zeros((B, max_t, self.d_model), dtype=np.uint16)
        n_tok = 0
        for row, i in enumerate(indices):
            s = self.seqs[i][:-1] if self.drop_last else self.seqs[i]
            L = len(s)
            ids_np[row, :L] = s
            mask_np[row, :L] = 1.0
            h_np[row, :L] = self.h_u16[self.offsets[i] : self.offsets[i] + L]
            n_tok += L
        x0 = model.compute_l0_scaled(mx.array(ids_np, dtype=mx.uint32))
        h_pre = mx.array(h_np).view(mx.bfloat16)
        xtap = model.compute_tap_scaled(h_pre)
        return mx.stop_gradient(x0), mx.stop_gradient(xtap), mx.array(mask_np, dtype=mx.float32), n_tok

    def sample_general_lm_batch(
        self, model: RegisterLoRAMLX, indices: Sequence[int], rng: random.Random, n_picks: int = 16
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, int]:
        assert self.drop_last, "sample_general_lm_batch requires drop_last=True"
        B = len(indices)
        lens = [len(self.seqs[i]) - 1 for i in indices]
        max_t = max(lens)
        ids_np = np.full((B, max_t), self.pad_id, dtype=np.uint32)
        h_np = np.zeros((B, max_t, self.d_model), dtype=np.uint16)
        bi, ti, tg = [], [], []
        n_tok = 0
        for row, i in enumerate(indices):
            s = self.seqs[i]
            in_len = len(s) - 1
            ids_np[row, :in_len] = s[:-1]
            h_np[row, :in_len] = self.h_u16[self.offsets[i] : self.offsets[i] + in_len]
            n_tok += len(s)
            picks = sorted(rng.sample(range(in_len), k=min(n_picks, in_len)))
            for p in picks:
                bi.append(row)
                ti.append(p)
                tg.append(s[p + 1])
        x0 = model.compute_l0_scaled(mx.array(ids_np, dtype=mx.uint32))
        h_pre = mx.array(h_np).view(mx.bfloat16)
        xtap = model.compute_tap_scaled(h_pre)
        return (
            mx.stop_gradient(h_pre),
            mx.stop_gradient(x0),
            mx.stop_gradient(xtap),
            mx.array(bi, dtype=mx.int32),
            mx.array(ti, dtype=mx.int32),
            mx.array(tg, dtype=mx.int32),
            n_tok,
        )


class RegisterLoRATrainer:
    """Unified MLX Trainer for RegisterLoRA v4 homotopy & v4.1 surgical calibration."""

    def __init__(self, model: RegisterLoRAMLX):
        self.model = model

    # ------------------------------------------------------------------
    # v4.1 Surgical Calibration 1: ReadBack Live-Cache Collateral Fix
    # ------------------------------------------------------------------

    def calibrate_readback_collateral(
        self,
        train_items: List[Dict[str, Any]],
        gen_pool: List[List[int]],
        save_path: Optional[Union[str, Path]] = None,
        steps: int = 240,
        batch_size: int = 8,
        lr: float = 6e-4,
        weight_decay: float = 1e-2,
        seed: int = 2026410,
        extract_bs: int = 16,
        task_loss_weight: float = 4.0,
        gen_loss_weight: float = 0.25,
        consistency_weight: float = 0.50,
        anchor_weight: float = 0.08,
        max_train_episodes: Optional[int] = None,
        ckpt_name: str = "calibrated_readback",
    ) -> Dict[str, Any]:
        """Freeze `sem_pooler`, `assoc_mem`, & `scalar_alu` completely; calibrate ONLY
        `compute_slots`, `readbacks`, and `final_readback` on 50% task + 50% general-mix
        paired with realistic rank-K `sample_synthetic_live_sym_state` + real detached states.

        Applies a gentle L2 anchor on `(compute_slots, w_up, w_down)` while keeping `w_ctx`
        unanchored so OOD count extrapolation stays intact while context gating eliminates
        live-cache general-text collateral.
        """
        from mlx.utils import tree_flatten

        model = self.model
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        pad_id = model.spec.pad_token_id

        if max_train_episodes is not None and len(train_items) > max_train_episodes:
            srng = random.Random(seed + 13)
            cal_items = srng.sample(train_items, max_train_episodes)
        else:
            cal_items = train_items

        # 1. Extract ephemeral prefix features (0 MB disk!)
        prefix_cache = FrozenPrefixCache(model, cal_items, pad_id=pad_id, extract_bs=extract_bs)
        gen_cache = FrozenChunkPoolCache(
            model, gen_pool, pad_id=pad_id, extract_bs=extract_bs, drop_last=True, label="GenMixCache"
        )

        # 2. Precompute exact frozen `z_mem_q` for all task queries AND harvest real live SymStates
        #    (strictly from training episodes!) since `sem_pooler`, `assoc_mem`, `scalar_alu` are 100% FROZEN!
        model.set_train_mode(False)
        model.assoc_mem.hard_alpha = 1.0
        model.scalar_alu.hard_alpha = 1.0

        t_pre = time.perf_counter()
        q_z_mem_list: List[np.ndarray] = []
        q_flat_meta: List[Tuple[int, int]] = []  # (flat_q_idx, prompt_len)
        real_live_M: List[np.ndarray] = []
        real_live_h: List[np.ndarray] = []
        n_eps = len(cal_items)

        for start in range(0, n_eps, 16):
            ep_idx = list(range(start, min(start + 16, n_eps)))
            (
                ev_x0, ev_xtap, ev_mask, ev_valid,
                q_step_idx, q_batch_idx, q_x0, q_xtap, q_pmask, _q_h_pre,
                _sup_qi, _sup_ti, _sup_tg, _ntok,
            ) = prefix_cache.sample_batch(model, ep_idx)
            B_loc, C_max, _, _ = ev_x0.shape
            sym = model.make_sym_state(batch_size=B_loc)
            M_hist = [sym.M]
            h_hist = [sym.h_alu]
            for c in range(C_max):
                sym, _, _ = model.update_sym_cache_from_features(
                    sym,
                    ev_x0[:, c],
                    ev_xtap[:, c],
                    tok_mask=ev_mask[:, c],
                    valid_mask=ev_valid[:, c],
                    return_debug=False,
                )
                M_hist.append(sym.M)
                h_hist.append(sym.h_alu)
            M_q = mx.concatenate([M_hist[st][b : b + 1] for st, b in zip(q_step_idx, q_batch_idx)], axis=0)
            h_q = mx.concatenate([h_hist[st][b : b + 1] for st, b in zip(q_step_idx, q_batch_idx)], axis=0)
            q_sym = SymState(M=M_q, h_alu=h_q, n_chunks=mx.ones((len(q_step_idx), 1), dtype=mx.float32))
            z_mem_q, _ = model.build_query_readout(q_sym, q_x0, q_xtap, prompt_mask=q_pmask)
            mx.eval(z_mem_q, M_q, h_q)
            z_np = np.asarray(z_mem_q, dtype=np.float32)  # [Q, 1, d_mem]
            M_np = np.asarray(M_q, dtype=np.float32)
            h_np = np.asarray(h_q, dtype=np.float32)

            qi_cur = 0
            for e in ep_idx:
                for fq, _st, plen in prefix_cache.ep_q_meta[e]:
                    q_z_mem_list.append(z_np[qi_cur])
                    q_flat_meta.append((fq, plen))
                    if len(real_live_M) < 400 and float(np.sum(M_np[qi_cur] ** 2)) > 0.5:
                        real_live_M.append(M_np[qi_cur])
                        real_live_h.append(h_np[qi_cur])
                    qi_cur += 1

        q_z_mem_all = np.stack(q_z_mem_list, axis=0)  # [N_Q, 1, d_mem]
        print(
            f"  [v4.1 Calibrate] Frozen controller pass complete: {len(q_flat_meta)} queries & "
            f"{len(real_live_M)} real train live states in {time.perf_counter()-t_pre:.1f}s",
            flush=True,
        )

        # 3. Freeze base_model + sem_pooler + assoc_mem + scalar_alu completely!
        model.set_train_mode(True)
        model.sem_pooler.freeze()
        model.sem_pooler.train(False)
        model.assoc_mem.freeze()
        model.assoc_mem.train(False)
        model.scalar_alu.freeze()
        model.scalar_alu.train(False)

        cal_params = model.trainable_param_count()
        # Snapshot initial non-w_ctx readback/slot weights for gentle OOD-preservation anchoring
        anchor_refs: Dict[str, mx.array] = {}
        if anchor_weight > 0.0:
            for k, v in tree_flatten(model.trainable_parameters()):
                if ".w_ctx." not in k:
                    anchor_refs[k] = mx.stop_gradient(mx.array(v))
            mx.eval(*anchor_refs.values())

        print(
            f"  [v4.1 Calibrate] Frozen controller/pooler; calibrating ONLY compute_slots + readbacks "
            f"({cal_params:,} params, steps={steps}, lr={lr:.1e}, task_w={task_loss_weight}, gen_w={gen_loss_weight}, anchor_w={anchor_weight})",
            flush=True,
        )

        def _cal_loss_fn(
            m: RegisterLoRAMLX,
            q_h_pre: mx.array,
            q_z_mem: mx.array,
            sup_qi: mx.array,
            sup_ti: mx.array,
            sup_tg: mx.array,
            g_h_pre: mx.array,
            g_z_fresh: mx.array,
            g_z_live: mx.array,
            g_bi: mx.array,
            g_ti: mx.array,
            g_tg: mx.array,
        ) -> mx.array:
            # A. Task query CE (strongly weighted to preserve OOD-Long count extrapolation!)
            x_norm_q = m.forward_suffix_hidden(q_h_pre, q_z_mem, base_cache=None)
            logits_q = m.project_logits(x_norm_q[sup_qi, sup_ti, :]).astype(mx.float32)
            loss_task = nn.losses.cross_entropy(logits_q, sup_tg, reduction="mean")

            # B. General-text preservation under BOTH fresh (K=0) and realistic rank-K live SymStates!
            x_norm_gf = m.forward_suffix_hidden(g_h_pre, g_z_fresh, base_cache=None)
            logits_gf = m.project_logits(x_norm_gf[g_bi, g_ti, :]).astype(mx.float32)
            loss_gf = nn.losses.cross_entropy(logits_gf, g_tg, reduction="mean")

            x_norm_gl = m.forward_suffix_hidden(g_h_pre, g_z_live, base_cache=None)
            logits_gl = m.project_logits(x_norm_gl[g_bi, g_ti, :]).astype(mx.float32)
            loss_gl = nn.losses.cross_entropy(logits_gl, g_tg, reduction="mean")

            # C. Direct hidden-state live-vs-fresh invariance on general prose!
            diff = (x_norm_gl.astype(mx.float32) - mx.stop_gradient(x_norm_gf.astype(mx.float32)))
            norm_ref = mx.maximum(
                mx.sqrt(mx.mean(x_norm_gf.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6),
                1.0,
            )
            loss_cons = mx.mean((diff / mx.stop_gradient(norm_ref)) ** 2)

            # D. Gentle L2 anchor on compute_slots / w_up / w_down (w_ctx stays 100% free!)
            loss_anchor = mx.array(0.0, dtype=mx.float32)
            if anchor_refs:
                acc = mx.array(0.0, dtype=mx.float32)
                for k, v in tree_flatten(m.trainable_parameters()):
                    if k in anchor_refs:
                        acc = acc + mx.mean((v - anchor_refs[k]) ** 2)
                loss_anchor = acc / float(len(anchor_refs))

            return (
                task_loss_weight * loss_task
                + gen_loss_weight * (0.35 * loss_gf + 0.65 * loss_gl)
                + consistency_weight * loss_cons
                + anchor_weight * loss_anchor
            )

        vg = nn.value_and_grad(model, _cal_loss_fn)
        opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

        prng = random.Random(seed)
        np_rng = np.random.default_rng(seed + 77)
        n_q_all = len(q_flat_meta)
        n_gen_all = len(gen_pool)
        warmup = min(20, max(8, steps // 15))
        losses: List[float] = []
        n_tokens = 0

        for st in range(steps):
            if st < warmup:
                lr_now = lr * (st + 1) / warmup
            else:
                p2 = (st - warmup) / max(steps - warmup, 1)
                lr_now = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * p2)))
            opt.learning_rate = lr_now

            # Sample task query batch
            q_picks = prng.sample(range(n_q_all), k=min(batch_size, n_q_all))
            max_qt = max(len(prefix_cache.q_seqs[q_flat_meta[i][0]]) - 1 for i in q_picks)
            qh_np = np.zeros((len(q_picks), max_qt, model.d_model), dtype=np.uint16)
            sup_qi, sup_ti, sup_tg = [], [], []
            for row, qi_all in enumerate(q_picks):
                fq, plen = q_flat_meta[qi_all]
                seq = prefix_cache.q_seqs[fq]
                in_len = len(seq) - 1
                qh_np[row, :in_len] = prefix_cache.q_h_u16[
                    prefix_cache.q_offsets[fq] : prefix_cache.q_offsets[fq + 1]
                ]
                n_tokens += len(seq)
                for pos in range(plen - 1, in_len):
                    sup_qi.append(row)
                    sup_ti.append(pos)
                    sup_tg.append(seq[pos + 1])

            q_h_pre = mx.stop_gradient(mx.array(qh_np).view(mx.bfloat16))
            q_z_mem = mx.stop_gradient(mx.array(q_z_mem_all[q_picks], dtype=mx.float32))

            # Sample general-mix batch + build fresh (K=0) & realistic live (rank-K + real train) z_mem!
            g_picks = prng.sample(range(n_gen_all), k=min(batch_size, n_gen_all))
            g_h_pre, g_x0, g_xtap, g_bi, g_ti, g_tg, g_ntok = gen_cache.sample_general_lm_batch(
                model, g_picks, prng, n_picks=20
            )
            n_tokens += g_ntok
            Bg = len(g_picks)

            sym_fresh = model.make_sym_state(batch_size=Bg)
            # Mix 65% synthetic rank-K states (spanning K=1..14) + 35% real detached train live states!
            sym_syn = sample_synthetic_live_sym_state(
                Bg,
                n_heads=model.n_heads,
                d_v=model.d_v,
                d_k=model.d_k,
                n_ch=model.n_ch,
                n_lin=model.config.n_lin,
                zero_prob=0.0,
                tail_prob=0.20,
                rng=np_rng,
                backend="numpy",
            )
            if real_live_M:
                n_real = max(1, Bg // 3)
                for r_i in range(n_real):
                    pick_r = int(np_rng.integers(0, len(real_live_M)))
                    sym_syn.M[r_i] = real_live_M[pick_r]
                    sym_syn.h_alu[r_i] = real_live_h[pick_r]
            sym_live = sym_syn.to_mlx()

            g_z_fresh, _ = model.build_query_readout(sym_fresh, g_x0, g_xtap, prompt_mask=None)
            g_z_live, _ = model.build_query_readout(sym_live, g_x0, g_xtap, prompt_mask=None)
            g_z_fresh = mx.stop_gradient(g_z_fresh)
            g_z_live = mx.stop_gradient(g_z_live)

            loss, grads = vg(
                model,
                q_h_pre,
                q_z_mem,
                mx.array(sup_qi, dtype=mx.int32),
                mx.array(sup_ti, dtype=mx.int32),
                mx.array(sup_tg, dtype=mx.int32),
                g_h_pre,
                g_z_fresh,
                g_z_live,
                g_bi,
                g_ti,
                g_tg,
            )
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            mx.eval(model.trainable_parameters(), opt.state, loss)
            losses.append(float(loss.item()))

            if (st + 1) % max(50, steps // 5) == 0 or st + 1 == steps:
                rec = sum(losses[-25:]) / max(len(losses[-25:]), 1)
                print(
                    f"  [v4.1 Calibrate | {ckpt_name}] step {st+1:3d}/{steps} | "
                    f"loss={rec:.4f} | lr={lr_now:.2e} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        # Unfreeze controller modules cleanly & switch back to eval mode
        model.sem_pooler.unfreeze()
        model.assoc_mem.unfreeze()
        model.scalar_alu.unfreeze()
        model.base_model.freeze()
        model.set_train_mode(False)

        del prefix_cache, gen_cache, q_z_mem_all, opt
        dt = time.perf_counter() - t0
        peak_gib = mx.get_peak_memory() / GIB
        rss_gib = _get_rss_gib()

        ckpt_kb = None
        if save_path is not None:
            nb = model.save_adapter(
                save_path,
                metadata={
                    "ckpt_name": ckpt_name,
                    "calibration": "v4.1_rankK_live_collateral",
                    "steps": steps,
                    "lr": lr,
                },
            )
            ckpt_kb = round(nb / 1024.0, 2)
        _cleanup_mlx()

        return {
            "ckpt_name": ckpt_name,
            "backbone": model.spec.family,
            "calibrated_params": cal_params,
            "total_adapter_params": model.trainable_param_count(),
            "ckpt_path": str(save_path) if save_path is not None else None,
            "ckpt_kb": ckpt_kb,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "train_seconds": round(dt, 2),
            "tokens_processed": n_tokens,
            "peak_metal_gib": round(peak_gib, 3),
            "rss_gib": round(rss_gib, 3),
            "init_loss": round(losses[0], 4) if losses else None,
            "final_loss": round(sum(losses[-25:]) / max(len(losses[-25:]), 1), 4) if losses else None,
        }

    # ------------------------------------------------------------------
    # v4.1 Training & Calibration 2: Unlabeled Background-Prose NOWRITE Invariance
    # ------------------------------------------------------------------

    def train(
        self,
        train_items: List[Dict[str, Any]],
        gen_pool: List[List[int]],
        bg_prose_pool: Optional[List[List[int]]] = None,
        save_path: Optional[Union[str, Path]] = None,
        ckpt_name: str = "register_lora_v41",
        steps: int = 1400,
        batch_size: int = 12,
        bg_batch_size: int = 8,
        lr: float = 3.0e-3,
        seed: int = 2028439,
        lambda_alu: float = 0.025,
        lambda_assoc: float = 0.014,
        lambda_bg: float = 0.25,
        bg_start_frac: float = 0.22,
        weight_decay: float = 1e-2,
        extract_bs: int = 16,
        saddle_check_step: int = 480,
        saddle_loss_thresh: float = 0.85,
        max_restarts: int = 1,
        b2_first_frac: float = 0.16,
        hard_ce_max: float = 0.85,
        warm_start: bool = False,
        relax_inv_tau_to: Optional[float] = None,
        prefix_cache: Optional[FrozenPrefixCache] = None,
        bg_cache: Optional[FrozenChunkPoolCache] = None,
    ) -> Dict[str, Any]:
        """Train (from scratch or warm-start) RegisterLoRA v4.1 with:
          - Realistic rank-K `sample_synthetic_live_sym_state` general preservation mix, AND
          - Optional 100% domain-agnostic unlabeled background-prose `loss_bg_invariance`!
        """
        model = self.model
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        pad_id = model.spec.pad_token_id

        owns_prefix = prefix_cache is None
        if owns_prefix:
            prefix_cache = FrozenPrefixCache(model, train_items, pad_id=pad_id, extract_bs=extract_bs)
        owns_bg = bg_cache is None
        if owns_bg and bg_prose_pool:
            bg_cache = FrozenChunkPoolCache(
                model,
                bg_prose_pool,
                pad_id=pad_id,
                extract_bs=extract_bs,
                drop_last=False,
                label="UnlabeledBgProseCache",
            )

        def _task_and_bg_loss_fn(
            m: RegisterLoRAMLX,
            ev_x0, ev_xtap, ev_mask, ev_valid,
            q_step_idx, q_batch_idx, q_x0, q_xtap, q_pmask, q_h_pre,
            sup_qi, sup_ti, sup_tg,
            lam_alu_v, lam_assoc_v, hard_ce_v,
            bg_sym0_M, bg_sym0_h, bg_sym0_n, bg_x0, bg_xtap, bg_mask, lam_bg_v,
        ) -> mx.array:
            l_task = m.forward_chunked_batch_loss(
                ev_x0, ev_xtap, ev_mask, ev_valid,
                q_step_idx, q_batch_idx, q_x0, q_xtap, q_pmask, q_h_pre,
                sup_qi, sup_ti, sup_tg,
                lambda_alu=lam_alu_v,
                lambda_assoc=lam_assoc_v,
                hard_ce_weight=hard_ce_v,
            )
            if lam_bg_v > 0.0 and bg_x0 is not None:
                bg_sym0 = SymState(M=bg_sym0_M, h_alu=bg_sym0_h, n_chunks=bg_sym0_n)
                l_bg = m.forward_bg_invariance_loss(bg_sym0, bg_x0, bg_xtap, bg_tok_mask=bg_mask)
                return l_task + lam_bg_v * l_bg
            return l_task

        def _gen_loss_fn(m: RegisterLoRAMLX, h_pre, x0, xtap, bi, ti, tg, sym_M, sym_h, sym_n):
            sym = SymState(M=sym_M, h_alu=sym_h, n_chunks=sym_n)
            return m.forward_general_mix_loss(h_pre, x0, xtap, bi, ti, tg, sym_state=sym)

        n_eps = len(train_items)
        warmup = min(25, max(12, steps // 30))
        n_tokens_total = 0

        attempts = 1 if warm_start else (max_restarts + 1)
        for attempt in range(attempts):
            cur_seed = seed + attempt * 1009
            if attempt > 0:
                print(
                    f"  [{ckpt_name} | RegisterLoRAv4.1] Saddle detected -> fast re-init "
                    f"(attempt {attempt+1}/{attempts}, seed={cur_seed})",
                    flush=True,
                )
                mx.random.seed(cur_seed)
                model.sem_pooler._init_float32()
                model.assoc_mem._init_float32()
                model.scalar_alu._init_float32()
                for cs in model.compute_slots.values():
                    cs._init_float32()
                for rb in model.readbacks.values():
                    rb._init_float32()
                model.final_readback._init_float32()
                mx.eval(model.trainable_parameters())
            elif warm_start and relax_inv_tau_to is not None:
                # Gently cap saturated post-finalized log_inv_tau so STE/softmax controller gradients stay live
                # without collapsing already-converged discrete ALU trajectories!
                val_log = math.log(float(relax_inv_tau_to))
                model.assoc_mem.log_inv_tau_m = mx.minimum(
                    model.assoc_mem.log_inv_tau_m, mx.full((model.n_heads,), val_log, dtype=mx.float32)
                )
                model.scalar_alu.log_inv_tau = mx.minimum(
                    model.scalar_alu.log_inv_tau, mx.full((model.n_ch,), math.log(max(float(relax_inv_tau_to), 2.5)), dtype=mx.float32)
                )
                mx.eval(model.assoc_mem.log_inv_tau_m, model.scalar_alu.log_inv_tau)

            model.set_train_mode(True)
            opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)
            vg_task = nn.value_and_grad(model, _task_and_bg_loss_fn)
            vg_gen = nn.value_and_grad(model, _gen_loss_fn)

            brng = random.Random(cur_seed)
            grng = random.Random(cur_seed + 999)
            bg_rng = random.Random(cur_seed + 1999)
            np_rng = np.random.default_rng(cur_seed + 2999)
            task_losses: List[float] = []
            hit_saddle = False

            for st in range(steps):
                prog = st / max(steps - 1, 1)
                if st < warmup:
                    lr_now = lr * (st + 1) / warmup
                else:
                    p2 = (st - warmup) / max(steps - warmup, 1)
                    lr_now = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * p2)))
                opt.learning_rate = lr_now

                if warm_start:
                    # Gentle warm-start STE schedule: keep discrete physics mostly active (hard_alpha 0.5 -> 1.0)
                    model.ablate_zero_scalar_alu = False
                    model.stage0_entity_lock = False
                    hard_ce_now = (
                        hard_ce_max * (1.0 if prog < 0.80 else max(0.0, 1.0 - (prog - 0.80) / 0.20))
                        if hard_ce_max > 0.0
                        else 0.0
                    )
                    if prog < 0.65:
                        frac = prog / 0.65
                        hard_alpha, inv_tau = 0.5 + 0.5 * frac, 1.2 + 2.8 * frac
                        lam_alu_now, lam_assoc_now = lambda_alu, lambda_assoc
                        lam_bg_now = lambda_bg * (0.25 + 0.75 * frac)
                    else:
                        hard_alpha, inv_tau = 1.0, 4.0
                        lam_alu_now, lam_assoc_now, lam_bg_now = lambda_alu, lambda_assoc, lambda_bg
                else:
                    in_stage0 = bool(b2_first_frac > 0.0 and prog < b2_first_frac)
                    model.ablate_zero_scalar_alu = in_stage0
                    model.stage0_entity_lock = in_stage0
                    if hard_ce_max > 0.0:
                        if prog < 0.50:
                            hard_ce_now = hard_ce_max
                        elif prog < 0.88:
                            hard_ce_now = 0.65 * hard_ce_max
                        else:
                            hard_ce_now = 0.65 * hard_ce_max * max(0.0, 1.0 - (prog - 0.88) / 0.12)
                    else:
                        hard_ce_now = 0.0

                    s1_end = 0.56 if (b2_first_frac > 0.0 and steps >= 1300) else (0.48 if b2_first_frac > 0.0 else 0.42)
                    s2_end = 0.68 if (b2_first_frac > 0.0 and steps >= 1300) else (0.64 if b2_first_frac > 0.0 else 0.60)
                    s3_end = 0.78 if (b2_first_frac > 0.0 and steps >= 1300) else (0.76 if b2_first_frac > 0.0 else 0.72)
                    s4_end = 0.89 if (b2_first_frac > 0.0 and steps >= 1300) else (0.88 if b2_first_frac > 0.0 else 0.86)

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

                    # Staged unlabeled background-prose invariance ramp (after Stage-0 entity lock!)
                    if bg_cache is None or lambda_bg <= 0.0 or prog < bg_start_frac:
                        lam_bg_now = 0.0
                    elif prog < min(s3_end, bg_start_frac + 0.38):
                        frac_bg = (prog - bg_start_frac) / max(min(s3_end, bg_start_frac + 0.38) - bg_start_frac, 1e-6)
                        lam_bg_now = lambda_bg * frac_bg
                    else:
                        lam_bg_now = lambda_bg

                model.set_schedule(inv_tau_scale=inv_tau, hard_alpha=hard_alpha, drop_key_p=0.0)

                is_gen = (
                    (prog >= max(0.28, b2_first_frac + 0.04) or warm_start)
                    and (st % 8 == 7)
                    and (len(gen_pool) >= batch_size)
                )
                if is_gen:
                    b_seqs = grng.sample(gen_pool, batch_size)
                    ids, bi, ti, tg = collate_general_batch(b_seqs, pad_id, grng)
                    gx0, gxtap, gh_pre = model.extract_prefix_features(ids[:, :-1])
                    mx.eval(gx0, gxtap, gh_pre)
                    g_sym = sample_synthetic_live_sym_state(
                        batch_size,
                        n_heads=model.n_heads,
                        d_v=model.d_v,
                        d_k=model.d_k,
                        n_ch=model.n_ch,
                        n_lin=model.config.n_lin,
                        zero_prob=0.30,
                        tail_prob=0.15,
                        rng=np_rng,
                        backend="mlx",
                    )
                    loss, grads = vg_gen(model, gh_pre, gx0, gxtap, bi, ti, tg, g_sym.M, g_sym.h_alu, g_sym.n_chunks)
                    n_tokens_total += int(ids.shape[0] * ids.shape[1])
                else:
                    ep_idx = brng.sample(range(n_eps), batch_size)
                    *feat_args, ntok = prefix_cache.sample_batch(model, ep_idx)
                    n_tokens_total += ntok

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
                            rng=np_rng,
                            backend="mlx",
                        )
                        bg_args = (bg_sym0.M, bg_sym0.h_alu, bg_sym0.n_chunks, bg_x0, bg_xtap, bg_mask, lam_bg_now)
                    else:
                        bg_args = (None, None, None, None, None, None, 0.0)

                    loss, grads = vg_task(
                        model, *feat_args, lam_alu_now, lam_assoc_now, hard_ce_now, *bg_args
                    )

                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt.update(model, grads)
                mx.eval(model.trainable_parameters(), opt.state, loss)

                lv = float(loss.item())
                if not is_gen:
                    task_losses.append(lv)

                if (st + 1) % max(100, steps // 10) == 0 or st + 1 == steps:
                    recent = sum(task_losses[-30:]) / max(len(task_losses[-30:]), 1)
                    raw_tag = ""
                    if hard_ce_now > 0.0 and not is_gen:
                        raw_val = float(model.forward_chunked_batch_loss(*feat_args, 0.0, 0.0, 0.0).item())
                        raw_tag = f" raw_ce={raw_val:.4f}"
                    bg_tag = ""
                    if bg_cache is not None and lam_bg_now > 0.0 and not is_gen:
                        bg_val = float(
                            model.forward_bg_invariance_loss(
                                SymState(M=bg_args[0], h_alu=bg_args[1], n_chunks=bg_args[2]),
                                bg_args[3],
                                bg_args[4],
                                bg_tok_mask=bg_args[5],
                            ).item()
                        )
                        bg_tag = f" bg_inv={bg_val:.4f}"
                    print(
                        f"  [{ckpt_name} | RegisterLoRAv4.1] step {st+1:4d}/{steps} | loss={recent:.4f}"
                        f"{raw_tag}{bg_tag} | alpha={hard_alpha:.2f} tau={inv_tau:.2f} | "
                        f"lr={lr_now:.2e} | {time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

                if (not warm_start) and (st + 1) == saddle_check_step and attempt < (attempts - 1):
                    chk_val = sum(task_losses[-30:]) / max(len(task_losses[-30:]), 1)
                    if chk_val > saddle_loss_thresh:
                        print(
                            f"  [{ckpt_name} | RegisterLoRAv4.1] Saddle check triggered at step {st+1}: "
                            f"loss={chk_val:.4f} > {saddle_loss_thresh:.4f}",
                            flush=True,
                        )
                        hit_saddle = True
                        model.ablate_zero_scalar_alu = False
                        model.stage0_entity_lock = False
                        del opt
                        _cleanup_mlx()
                        break

            if not hit_saddle:
                break

        model.ablate_zero_scalar_alu = False
        model.stage0_entity_lock = False

        if owns_prefix:
            del prefix_cache
        if owns_bg and bg_cache is not None:
            del bg_cache
        model.finalize_temperature()
        dt = time.perf_counter() - t0
        peak_gib = mx.get_peak_memory() / GIB
        rss_gib = _get_rss_gib()
        model.set_train_mode(False)

        ckpt_kb = None
        if save_path is not None:
            nb = model.save_adapter(
                save_path,
                metadata={
                    "ckpt_name": ckpt_name,
                    "training_mode": "v4.1_warm_bg_invariance" if warm_start else "v4.1_full_bg_invariance",
                    "steps": steps,
                    "lr": lr,
                    "lambda_bg": lambda_bg,
                },
            )
            ckpt_kb = round(nb / 1024.0, 2)
        del opt
        _cleanup_mlx()

        return {
            "ckpt_name": ckpt_name,
            "backbone": model.spec.family,
            "trainable_params": model.trainable_param_count(),
            "ckpt_path": str(save_path) if save_path is not None else None,
            "ckpt_kb": ckpt_kb,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "lambda_bg": lambda_bg,
            "warm_start": warm_start,
            "train_seconds": round(dt, 2),
            "tokens_processed": n_tokens_total,
            "peak_metal_gib": round(peak_gib, 3),
            "rss_gib": round(rss_gib, 3),
            "init_task_loss": round(task_losses[0], 4) if task_losses else None,
            "final_task_loss": round(sum(task_losses[-30:]) / max(len(task_losses[-30:]), 1), 4)
            if task_losses
            else None,
        }
