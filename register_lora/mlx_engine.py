"""Apple Silicon MLX Engine (`RegisterLoRAMLX`) for `register-lora` v0.4.1.

100% Bitter-Lesson pure, 100% checkpoint-compatible with `register_lora_v4` `.safetensors`
parameter layouts (`sem_pooler.*`, `assoc_mem.*`, `scalar_alu.*`, `compute_slots.L{l}.*`,
`readbacks.L{l}.*`, `final_readback.*`):
  - Exact `0.000000` step-0 logit parity vs stock `mlx_lm` on Qwen3.5-0.8B and Granite-3.1-2B.
  - Zero-KV streaming with persistent `16.04 KB` (`16,428 B`) `SymState`.
  - Composable deterministic Ring-0 `Cartridge` shields via `flash_shield()` / `clear_shield()`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from safetensors import safe_open
from safetensors.numpy import save_file

from register_lora.config import (
    BackboneSpec,
    RegisterLoRAConfig,
    canonical_value_slots_np,
    default_span_spectrum_np,
    detect_mlx_backbone,
    install_transformers_mlx_compat_shim,
    make_isometric_qr_projection_np,
)

install_transformers_mlx_compat_shim()

from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from register_lora.shields import Cartridge, Ring0ShieldMLX  # noqa: E402
from register_lora.state import SymState  # noqa: E402

GIB = 1024**3
MIB = 1024**2


def setup_mlx_device(
    memory_limit_bytes: int = 12 * GIB,
    cache_limit_bytes: int = 512 * MIB,
) -> None:
    if not mx.metal.is_available():
        raise RuntimeError("Apple Silicon Metal GPU is required for RegisterLoRAMLX.")
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(memory_limit_bytes)
    mx.set_cache_limit(cache_limit_bytes)


def unit_rms_l2_scale_mlx(x_norm: mx.array) -> mx.array:
    """Dynamic per-token unit-L2 normalization (`||x_scaled||_2 == 1.0` across backbones)."""
    xf = x_norm.astype(mx.float32)
    norm = mx.maximum(mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + 1e-6), 1e-4)
    return xf / norm


def _stretched_sigmoid_ste_mlx(z: mx.array, stretch: float = 1.15) -> mx.array:
    margin = 0.5 * (stretch - 1.0)
    s = mx.sigmoid(z)
    y_clip = mx.clip(stretch * s - margin, 0.0, 1.0)
    return s + mx.stop_gradient(y_clip - s)


# ==============================================================================
# Core Float32 Dual-Bank Working Memory Modules (Exact v4/v4.1 Key Layout)
# ==============================================================================


class ChunkSemanticPoolerMLX(nn.Module):
    """5-view deep-semantic chunk summarizer from unit-L2 scaled `x_tap_scaled`."""

    def __init__(
        self,
        d_model: int = 1024,
        d_bot: int = 24,
        n_salient: int = 2,
        attn_hidden: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_bot = d_bot
        self.n_salient = n_salient
        self.attn_hidden = attn_hidden
        self.out_dim = (3 + n_salient) * d_bot

        self.tap = nn.Linear(d_model, d_bot, bias=False)
        self.sem_attn_in = nn.Linear(d_model, attn_hidden, bias=True)
        self.sem_attn_ln = nn.LayerNorm(attn_hidden)
        self.sem_attn_out = nn.Linear(attn_hidden, n_salient, bias=True)
        self.ln_mean = nn.LayerNorm(d_bot)
        self.ln_max = nn.LayerNorm(d_bot)
        self.ln_min = nn.LayerNorm(d_bot)
        self.ln_sal0 = nn.LayerNorm(d_bot)
        self.ln_sal1 = nn.LayerNorm(d_bot)
        self.drop_key_p: float = 0.0
        self._init_float32()

    def _init_float32(self) -> None:
        self.tap.weight = (
            mx.random.normal(shape=(self.d_bot, self.d_model), dtype=mx.float32)
            / math.sqrt(self.d_model)
        )
        self.sem_attn_in.weight = (
            mx.random.normal(shape=(self.attn_hidden, self.d_model), dtype=mx.float32)
            * (1.0 / math.sqrt(self.d_model))
        )
        self.sem_attn_in.bias = mx.zeros((self.attn_hidden,), dtype=mx.float32)
        self.sem_attn_ln.weight = mx.ones((self.attn_hidden,), dtype=mx.float32)
        self.sem_attn_ln.bias = mx.zeros((self.attn_hidden,), dtype=mx.float32)
        self.sem_attn_out.weight = (
            mx.random.normal(shape=(self.n_salient, self.attn_hidden), dtype=mx.float32)
            * (0.02 / math.sqrt(self.attn_hidden))
        )
        self.sem_attn_out.bias = mx.zeros((self.n_salient,), dtype=mx.float32)
        for ln in (self.ln_mean, self.ln_max, self.ln_min, self.ln_sal0, self.ln_sal1):
            ln.weight = mx.ones((self.d_bot,), dtype=mx.float32)
            ln.bias = mx.zeros((self.d_bot,), dtype=mx.float32)

    def __call__(
        self,
        x_tap_scaled: mx.array,
        tok_mask: Optional[mx.array] = None,
    ) -> mx.array:
        B, T, _ = x_tap_scaled.shape
        if tok_mask is None:
            tok_mask = mx.ones((B, T), dtype=mx.float32)
        else:
            tok_mask = tok_mask.astype(mx.float32)

        u_tok = self.tap(x_tap_scaled)
        tok_sum = mx.sum(tok_mask, axis=1, keepdims=True)
        has_tok = (tok_sum > 0.5).astype(mx.float32)
        lengths = mx.maximum(tok_sum, 1.0)
        pad_inv = 1.0 - tok_mask[:, :, None]

        u_mean = (mx.sum(u_tok * tok_mask[:, :, None], axis=1) / lengths) * has_tok
        u_max = mx.max(u_tok + pad_inv * (-1e4), axis=1) * has_tok
        u_min = mx.min(u_tok + pad_inv * (1e4), axis=1) * has_tok

        sal_h = self.sem_attn_ln(nn.silu(self.sem_attn_in(x_tap_scaled)))
        sal_logits = 8.0 * mx.tanh((4.0 * self.sem_attn_out(sal_h)) / 8.0)
        if self.training and self.drop_key_p > 0.0 and T > 4:
            drop_m = (mx.random.uniform(shape=(B, T, 1)) < self.drop_key_p).astype(mx.float32)
            sal_logits = sal_logits + drop_m * (-1e4)
        sal_w = mx.softmax(sal_logits + pad_inv * (-1e9), axis=1) * has_tok[:, :, None]
        u_sal0 = mx.sum(u_tok * sal_w[:, :, 0:1], axis=1)
        u_sal1 = mx.sum(u_tok * sal_w[:, :, 1:2], axis=1)

        return mx.concatenate(
            [
                self.ln_mean(u_mean),
                self.ln_max(u_max),
                self.ln_min(u_min),
                self.ln_sal0(u_sal0),
                self.ln_sal1(u_sal1),
            ],
            axis=-1,
        )


class AssocDeltaMemoryMLX(nn.Module):
    """Bank 2: `16.0 KB` `d_k=256` Span-Bound Associative Delta-Matrix Register."""

    def __init__(
        self,
        d_model: int = 1024,
        d_sem: int = 120,
        n_heads: int = 4,
        d_k: int = 256,
        d_v: int = 4,
        key_attn_hidden: int = 24,
        key_delta_rank: int = 8,
        ctrl_hidden: int = 64,
        orth_seed: int = 20260401,
        key_attn_cap: float = 8.0,
        enable_span_binding: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_sem = d_sem
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_k_lin = d_k // 2
        self.d_k_rff = d_k // 4
        self.d_v = d_v
        self.key_attn_hidden = key_attn_hidden
        self.key_delta_rank = key_delta_rank
        self.ctrl_hidden = ctrl_hidden
        self.key_attn_cap = float(key_attn_cap)
        self.enable_span_binding = bool(enable_span_binding)
        self._sqrt_d_model = math.sqrt(float(d_model))

        # Fixed frozen isometric QR projections (0 trainable params; identical across MLX & PyTorch)
        self._p_orth_lin = mx.array(
            make_isometric_qr_projection_np(n_heads, self.d_k_lin, d_model, seed=orth_seed),
            dtype=mx.float32,
        )
        self._p_orth_rff = mx.array(
            make_isometric_qr_projection_np(n_heads, self.d_k_rff, d_model, seed=orth_seed + 101),
            dtype=mx.float32,
        )
        self._v_canon = mx.array(canonical_value_slots_np(n_heads, d_v), dtype=mx.float32)

        use_span_np, bind_w_np, init_gammas, init_rff_logits = default_span_spectrum_np(n_heads)
        self._use_span = mx.array(use_span_np, dtype=mx.float32)
        self._bind_w = mx.array(bind_w_np, dtype=mx.float32)
        self._init_gammas = init_gammas
        self._init_rff_logits = init_rff_logits

        self.key_attn_in = nn.Linear(d_model, key_attn_hidden, bias=True)
        self.key_attn_ln = nn.LayerNorm(key_attn_hidden)
        self.key_attn_out = nn.Linear(key_attn_hidden, n_heads, bias=True)

        self.k_delta_down = nn.Linear(d_model, key_delta_rank, bias=False)
        self.k_delta_head = mx.ones((n_heads, key_delta_rank), dtype=mx.float32)
        self.k_delta_up = nn.Linear(key_delta_rank, self.d_k_lin, bias=False)

        self.log_gamma = mx.array(np.log(init_gammas), dtype=mx.float32)
        self.rff_logit = mx.array(init_rff_logits, dtype=mx.float32)

        ctrl_in_dim = d_sem + n_heads * d_v + 2 * n_heads
        self.ctrl_in = nn.Linear(ctrl_in_dim, ctrl_hidden, bias=True)
        self.ctrl_ln = nn.LayerNorm(ctrl_hidden)
        self.g_proj = nn.Linear(ctrl_hidden, n_heads * 2, bias=True)
        self.beta_proj = nn.Linear(ctrl_hidden, n_heads * 3, bias=True)
        self.erase_proj = nn.Linear(ctrl_hidden, n_heads, bias=True)

        self.v_probe = mx.zeros((n_heads, d_v), dtype=mx.float32)
        self.log_inv_tau_m = mx.zeros((n_heads,), dtype=mx.float32)

        self.inv_tau_scale: float = 1.0
        self.hard_alpha: float = 0.0
        self.drop_key_p: float = 0.0
        self.rff_gamma_scale: float = 1.0
        self.rff_weight_scale: float = 1.0
        self.span_scale: float = 1.0
        self._init_float32()

    def _init_float32(self) -> None:
        self.key_attn_in.weight = (
            mx.random.normal(shape=(self.key_attn_hidden, self.d_model), dtype=mx.float32)
            * (1.0 / math.sqrt(self.d_model))
        )
        self.key_attn_in.bias = mx.zeros((self.key_attn_hidden,), dtype=mx.float32)
        self.key_attn_ln.weight = mx.ones((self.key_attn_hidden,), dtype=mx.float32)
        self.key_attn_ln.bias = mx.zeros((self.key_attn_hidden,), dtype=mx.float32)
        self.key_attn_out.weight = (
            mx.random.normal(shape=(self.n_heads, self.key_attn_hidden), dtype=mx.float32)
            * (0.06 / math.sqrt(self.key_attn_hidden))
        )
        self.key_attn_out.bias = mx.zeros((self.n_heads,), dtype=mx.float32)

        self.k_delta_down.weight = (
            mx.random.normal(shape=(self.key_delta_rank, self.d_model), dtype=mx.float32)
            * (0.5 / math.sqrt(self.d_model))
        )
        self.k_delta_head = mx.ones((self.n_heads, self.key_delta_rank), dtype=mx.float32)
        self.k_delta_up.weight = mx.zeros((self.d_k_lin, self.key_delta_rank), dtype=mx.float32)
        self.log_gamma = mx.array(np.log(self._init_gammas), dtype=mx.float32)
        self.rff_logit = mx.array(self._init_rff_logits, dtype=mx.float32)
        self.log_inv_tau_m = mx.zeros((self.n_heads,), dtype=mx.float32)

        ctrl_in_dim = self.d_sem + self.n_heads * self.d_v + 2 * self.n_heads
        self.ctrl_in.weight = (
            mx.random.normal(shape=(self.ctrl_hidden, ctrl_in_dim), dtype=mx.float32)
            * (1.0 / math.sqrt(ctrl_in_dim))
        )
        self.ctrl_in.bias = mx.zeros((self.ctrl_hidden,), dtype=mx.float32)
        self.ctrl_ln.weight = mx.ones((self.ctrl_hidden,), dtype=mx.float32)
        self.ctrl_ln.bias = mx.zeros((self.ctrl_hidden,), dtype=mx.float32)

        s2 = 0.5 / math.sqrt(self.ctrl_hidden)
        self.g_proj.weight = mx.random.normal(shape=(self.n_heads * 2, self.ctrl_hidden), dtype=mx.float32) * s2
        self.g_proj.bias = mx.array([[2.4, -2.4] for _ in range(self.n_heads)], dtype=mx.float32).reshape(-1)
        self.beta_proj.weight = mx.random.normal(shape=(self.n_heads * 3, self.ctrl_hidden), dtype=mx.float32) * s2
        self.beta_proj.bias = mx.array(
            [[0.5, 0.5, -4.0] for _ in range(self.n_heads)], dtype=mx.float32
        ).reshape(-1)
        self.v_probe = mx.array(self._v_canon)
        self.erase_proj.weight = mx.random.normal(shape=(self.n_heads, self.ctrl_hidden), dtype=mx.float32) * s2
        self.erase_proj.bias = mx.full((self.n_heads,), 1.5, dtype=mx.float32)

    def pool_entity_keys_from_alpha(
        self,
        x_l0_scaled: mx.array,
        alpha: mx.array,
        tok_mask: Optional[mx.array] = None,
    ) -> mx.array:
        B, T, _ = x_l0_scaled.shape
        x0 = x_l0_scaled if tok_mask is None else (x_l0_scaled * tok_mask[:, :, None])
        e_uni = mx.matmul(mx.transpose(alpha, (0, 2, 1)), x0)

        if self.enable_span_binding and self.span_scale > 0.0:
            w_gate = alpha / (mx.max(alpha, axis=1, keepdims=True) + 1e-6)
            if tok_mask is not None:
                w_gate = w_gate * tok_mask[:, :, None]
            w_flat = mx.tanh(3.0 * w_gate)
            w_norm = w_flat / mx.maximum(mx.sum(w_flat, axis=1, keepdims=True), 1e-6)
            w_mix = 0.25 * alpha + 0.75 * w_norm
            e_flat_uni = mx.matmul(mx.transpose(w_mix, (0, 2, 1)), x0)

            e_bind = mx.zeros_like(e_uni)
            if T > 1:
                b1 = (x0[:, :-1, :] * mx.roll(x0[:, 1:, :], shift=37, axis=-1)) * self._sqrt_d_model
                m1 = w_mix[:, :-1, :] * w_flat[:, 1:, :]
                e_bind = e_bind + 0.90 * mx.matmul(mx.transpose(m1, (0, 2, 1)), b1)
            if T > 2:
                b2 = (x0[:, :-2, :] * mx.roll(x0[:, 2:, :], shift=113, axis=-1)) * self._sqrt_d_model
                m2 = w_mix[:, :-2, :] * w_flat[:, 2:, :]
                e_bind = e_bind + 0.70 * mx.matmul(mx.transpose(m2, (0, 2, 1)), b2)
            if T > 3:
                b3 = (x0[:, :-3, :] * mx.roll(x0[:, 3:, :], shift=251, axis=-1)) * self._sqrt_d_model
                m3 = w_mix[:, :-3, :] * w_flat[:, 3:, :]
                e_bind = e_bind + 0.55 * mx.matmul(mx.transpose(m3, (0, 2, 1)), b3)

            use_span_eff = self._use_span * float(self.span_scale)
            e_comb = (1.0 - use_span_eff) * e_uni + use_span_eff * (e_flat_uni + self._bind_w * e_bind)
        else:
            e_comb = e_uni

        e_unit = e_comb / mx.maximum(mx.sqrt(mx.sum(e_comb * e_comb, axis=-1, keepdims=True) + 1e-8), 1e-6)

        z_lin_orth = mx.sum(e_unit[:, :, None, :] * self._p_orth_lin[None, :, :, :], axis=-1)
        z_lin_orth = z_lin_orth * math.sqrt(float(self.d_model) / float(self.d_k_lin))
        z_delta = self.k_delta_up(self.k_delta_down(e_unit) * self.k_delta_head[None, :, :])
        k_lin = z_lin_orth + z_delta
        k_lin = k_lin / mx.maximum(mx.sqrt(mx.sum(k_lin * k_lin, axis=-1, keepdims=True) + 1e-8), 1e-6)

        gamma = mx.clip(mx.exp(self.log_gamma), 0.5, 8.0)[None, :, None] * float(self.rff_gamma_scale)
        z_rff = (
            mx.sum(e_unit[:, :, None, :] * self._p_orth_rff[None, :, :, :], axis=-1)
            * (self._sqrt_d_model * gamma)
        )
        k_rff = mx.concatenate([mx.cos(z_rff), mx.sin(z_rff)], axis=-1)
        k_rff = k_rff / mx.maximum(mx.sqrt(mx.sum(k_rff * k_rff, axis=-1, keepdims=True) + 1e-8), 1e-6)

        w_rff = mx.sigmoid(self.rff_logit)[None, :, None] * float(self.rff_weight_scale)
        w_lin = mx.sqrt(mx.maximum(1.0 - w_rff, 1e-4))
        w_rff_s = mx.sqrt(mx.maximum(w_rff, 1e-4))
        k = mx.concatenate([w_lin * k_lin, w_rff_s * k_rff], axis=-1)
        k = k / mx.maximum(mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-8), 1e-6)
        return k

    def extract_key(
        self,
        x_l0_scaled: mx.array,
        x_tap_scaled: mx.array,
        tok_mask: Optional[mx.array] = None,
        return_attn: bool = False,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        B, T, _ = x_l0_scaled.shape
        if tok_mask is None:
            tok_mask = mx.ones((B, T), dtype=mx.float32)
        else:
            tok_mask = tok_mask.astype(mx.float32)

        att_h = self.key_attn_ln(nn.silu(self.key_attn_in(x_tap_scaled)))
        cap = self.key_attn_cap
        att_logits = cap * mx.tanh((4.0 * self.key_attn_out(att_h)) / cap)
        if self.training and self.drop_key_p > 0.0 and T > 4:
            drop_k = (mx.random.uniform(shape=(B, T, self.n_heads)) < self.drop_key_p).astype(mx.float32)
            att_logits = att_logits + drop_k * (-1e4)
        pad_bias = (1.0 - tok_mask[:, :, None]) * (-1e9)
        alpha = mx.softmax(att_logits + pad_bias, axis=1)

        k = self.pool_entity_keys_from_alpha(x_l0_scaled, alpha, tok_mask=tok_mask)
        return (k, alpha) if return_attn else (k, None)

    def read(self, M: mx.array, k: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        r = mx.matmul(M, k[:, :, :, None])[..., 0]
        r_norm = mx.maximum(mx.sqrt(mx.sum(r * r, axis=-1) + 1e-4) - 1e-2, 0.0)
        r_probe = mx.sum(r * self.v_probe[None, :, :], axis=-1)
        return r, r_norm, r_probe

    def write_step(
        self,
        M_prev: mx.array,
        u_sem: mx.array,
        k: mx.array,
        valid_mask: Optional[mx.array] = None,
        return_gates: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array, Optional[Dict[str, mx.array]]]:
        B = M_prev.shape[0]
        H = self.n_heads

        r_pre, r_norm, r_probe = self.read(M_prev, k)
        ctrl_in = mx.concatenate([u_sem, r_pre.reshape(B, H * self.d_v), r_norm, r_probe], axis=-1)
        hc = self.ctrl_ln(nn.silu(self.ctrl_in(ctrl_in)))

        inv_tau = (mx.exp(mx.clip(self.log_inv_tau_m, -1.0, 3.0)) * self.inv_tau_scale)[None, :, None]
        alpha_h = 1.0 if (not self.training) else float(self.hard_alpha)

        z_g = 6.0 * mx.tanh(self.g_proj(hc).reshape(B, H, 2) / 6.0)
        p_g = mx.softmax(z_g * inv_tau, axis=-1)
        g_soft = p_g[..., 0]
        g_stretch = mx.clip(1.04 * g_soft - 0.02, 0.0, 1.0)
        g_disc = (mx.argmax(p_g, axis=-1) == 0).astype(mx.float32)
        g_fwd = (1.0 - alpha_h) * g_stretch + alpha_h * g_disc
        g_m = g_soft + mx.stop_gradient(g_fwd - g_soft)

        z_b = 6.0 * mx.tanh(self.beta_proj(hc).reshape(B, H, 3) / 6.0)
        p_b = mx.softmax(z_b * inv_tau, axis=-1)
        b_soft = p_b[..., 1] + 2.0 * p_b[..., 2]
        b_idx = mx.argmax(p_b, axis=-1)
        b_disc = mx.where(b_idx == 1, 1.0, mx.where(b_idx == 2, 2.0, 0.0))
        b_fwd = (1.0 - alpha_h) * b_soft + alpha_h * b_disc
        beta_m = b_soft + mx.stop_gradient(b_fwd - b_soft)

        v_active = mx.broadcast_to(self._v_canon[None, :, :], (B, H, self.d_v))
        m_erase = _stretched_sigmoid_ste_mlx(self.erase_proj(hc), stretch=1.15)
        v_write = m_erase[:, :, None] * v_active
        dot_active = mx.sum(r_pre * v_active, axis=-1)

        sp_term = (1.0 - p_b[..., 0]) + 0.5 * p_b[..., 2] + 0.15 * p_g[..., 1]
        if valid_mask is not None:
            vm = valid_mask.astype(mx.float32)[:, None]
            g_m = 1.0 + vm * (g_m - 1.0)
            beta_m = vm * beta_m
            denom = mx.maximum(mx.sum(vm) * float(H), 1.0)
            write_pen = mx.sum(vm * sp_term) / denom
        else:
            write_pen = mx.mean(sp_term)

        M_dec = g_m[:, :, None, None] * M_prev
        r_dec = mx.matmul(M_dec, k[:, :, :, None])[..., 0]
        delta_v = beta_m[:, :, None] * (v_write - r_dec)
        M_next = M_dec + delta_v[:, :, :, None] * k[:, :, None, :]

        novelty_feats = mx.concatenate(
            [3.0 * r_pre.reshape(B, H * self.d_v), 4.0 * r_norm, 4.0 * r_probe, 4.0 * dot_active],
            axis=-1,
        )
        ginfo = None
        if return_gates:
            ginfo = {
                "g_m": g_m,
                "beta_m": beta_m,
                "m_erase": m_erase,
                "r_norm": r_norm,
                "r_probe": r_probe,
                "dot_active": dot_active,
                "b_idx": b_idx,
                "p_hold": p_g[..., 0],
                "p_nowrite": p_b[..., 0],
                "p_write": p_b[..., 1],
                "p_reflect": p_b[..., 2],
            }
        return M_next, novelty_feats, write_pen, ginfo


class DiscreteSymALUMLX(nn.Module):
    """Bank 1: Novelty-Coupled 5-Op Discrete Unit-Step Scalar ALU (`40 B` state)."""

    def __init__(
        self,
        d_sem: int = 120,
        d_nov: int = 28,
        n_lin: int = 8,
        n_phase: int = 2,
        mlp_hidden: int = 48,
        d_out: int = 20,
        noop_init_bias: Tuple[float, float, float, float, float] = (1.2, 0.0, 0.0, -2.2, -3.5),
    ):
        super().__init__()
        self.d_sem = d_sem
        self.d_nov = d_nov
        self.n_lin = n_lin
        self.n_phase = n_phase
        self.n_ch = n_lin + n_phase
        self.mlp_hidden = mlp_hidden
        self.d_out = d_out
        self._noop_init_bias = noop_init_bias

        self.in_sem = nn.Linear(d_sem, mlp_hidden, bias=True)
        self.ln_sem = nn.LayerNorm(mlp_hidden)
        self.gate_nov = nn.Linear(d_nov, mlp_hidden, bias=True)
        self.in_nov = nn.Linear(d_nov, mlp_hidden, bias=True)
        self.op_proj = nn.Linear(mlp_hidden, 5 * self.n_ch, bias=True)
        self.log_inv_tau = mx.zeros((self.n_ch,), dtype=mx.float32)
        self.phase_step = (
            mx.linspace(0.5, 1.3, n_phase).astype(mx.float32)
            if n_phase > 0
            else mx.zeros((0,), dtype=mx.float32)
        )

        self.out_in_dim = 3 * n_lin + 2 * n_phase
        self.out_proj = nn.Linear(self.out_in_dim, d_out, bias=False)
        self.inv_tau_scale: float = 1.0
        self.hard_alpha: float = 0.0
        self._init_float32()

    def _init_float32(self) -> None:
        self.in_sem.weight = (
            mx.random.normal(shape=(self.mlp_hidden, self.d_sem), dtype=mx.float32)
            * (1.1 / math.sqrt(self.d_sem))
        )
        self.in_sem.bias = mx.zeros((self.mlp_hidden,), dtype=mx.float32)
        self.ln_sem.weight = mx.ones((self.mlp_hidden,), dtype=mx.float32)
        self.ln_sem.bias = mx.zeros((self.mlp_hidden,), dtype=mx.float32)
        self.gate_nov.weight = (
            mx.random.normal(shape=(self.mlp_hidden, self.d_nov), dtype=mx.float32)
            * (0.6 / math.sqrt(self.d_nov))
        )
        self.gate_nov.bias = mx.zeros((self.mlp_hidden,), dtype=mx.float32)
        self.in_nov.weight = (
            mx.random.normal(shape=(self.mlp_hidden, self.d_nov), dtype=mx.float32)
            * (0.6 / math.sqrt(self.d_nov))
        )
        self.in_nov.bias = mx.zeros((self.mlp_hidden,), dtype=mx.float32)
        self.op_proj.weight = (
            mx.random.normal(shape=(5 * self.n_ch, self.mlp_hidden), dtype=mx.float32)
            * (0.65 / math.sqrt(self.mlp_hidden))
        )
        self.op_proj.bias = mx.array(
            [list(self._noop_init_bias) for _ in range(self.n_ch)], dtype=mx.float32
        ).reshape(-1)
        self.log_inv_tau = mx.zeros((self.n_ch,), dtype=mx.float32)
        self.phase_step = (
            mx.linspace(0.5, 1.3, self.n_phase).astype(mx.float32)
            if self.n_phase > 0
            else mx.zeros((0,), dtype=mx.float32)
        )
        self.out_proj.weight = (
            mx.random.normal(shape=(self.d_out, self.out_in_dim), dtype=mx.float32)
            * (0.75 / math.sqrt(self.out_in_dim))
        )

    def readout(self, h_state: mx.array) -> mx.array:
        h = h_state[:, 0, :]
        feats = []
        if self.n_lin > 0:
            h_lin = h[:, : self.n_lin]
            feats.append(24.0 * mx.tanh(h_lin / 24.0))
            feats.append(6.0 * mx.tanh(h_lin / 6.0))
            feats.append(mx.tanh(h_lin / 1.5))
        if self.n_phase > 0:
            h_ph = h[:, self.n_lin :]
            feats.append(mx.cos(h_ph) - 1.0)
            feats.append(mx.sin(h_ph))
        return self.out_proj(mx.concatenate(feats, axis=-1))

    def step(
        self,
        h_prev: mx.array,
        u_sem: mx.array,
        novelty_feats: mx.array,
        valid_mask: Optional[mx.array] = None,
        return_gates: bool = False,
    ) -> Tuple[mx.array, mx.array, Optional[Dict[str, mx.array]]]:
        B = u_sem.shape[0]
        H = self.n_ch
        h_sem = self.ln_sem(nn.silu(self.in_sem(u_sem)))
        h_gate = 2.0 * mx.sigmoid(self.gate_nov(novelty_feats))
        h_comb = h_sem * h_gate + nn.silu(self.in_nov(novelty_feats))
        z_op = 6.0 * mx.tanh(self.op_proj(h_comb).reshape(B, H, 5) / 6.0)
        inv_tau = (mx.exp(mx.clip(self.log_inv_tau, -1.0, 3.0)) * self.inv_tau_scale)[None, :, None]
        probs = mx.softmax(z_op * inv_tau, axis=-1)

        p_noop = probs[..., 0]
        p_inc = probs[..., 1]
        p_dec = probs[..., 2]
        p_reset = probs[..., 3]
        p_flip = probs[..., 4]

        a_soft = p_noop + p_inc + p_dec - p_flip
        c_soft = p_inc - p_dec
        a_stretch = mx.clip(1.04 * a_soft, -1.0, 1.0)
        c_stretch = mx.clip(1.04 * c_soft, -1.0, 1.0)

        op_idx = mx.argmax(probs, axis=-1)
        a_disc = mx.where(op_idx == 3, 0.0, mx.where(op_idx == 4, -1.0, 1.0))
        c_disc = mx.where(op_idx == 1, 1.0, mx.where(op_idx == 2, -1.0, 0.0))

        alpha = 1.0 if (not self.training) else float(self.hard_alpha)
        a_fwd = (1.0 - alpha) * a_stretch + alpha * a_disc
        c_fwd = (1.0 - alpha) * c_stretch + alpha * c_disc
        a = a_soft + mx.stop_gradient(a_fwd - a_soft)
        c = c_soft + mx.stop_gradient(c_fwd - c_soft)

        if self.n_phase > 0:
            ones_lin = mx.ones((self.n_lin,), dtype=mx.float32)
            scales = mx.concatenate([ones_lin, mx.tanh(self.phase_step)], axis=0)[None, :]
            c = c * scales

        alu_sp = (1.0 - p_noop) + 1.0 * p_flip
        if valid_mask is not None:
            vm = valid_mask.astype(mx.float32)[:, None]
            a = 1.0 + vm * (a - 1.0)
            c = vm * c
            denom = mx.maximum(mx.sum(vm) * float(H), 1.0)
            noop_pen = mx.sum(vm * alu_sp) / denom
        else:
            noop_pen = mx.mean(alu_sp)

        h_next = a[:, None, :] * h_prev + c[:, None, :]
        ginfo = None
        if return_gates:
            ginfo = {
                "op_idx": op_idx,
                "a": a,
                "c": c,
                "p_noop": p_noop,
                "p_inc": p_inc,
                "p_dec": p_dec,
                "p_reset": p_reset,
                "p_flip": p_flip,
            }
        return h_next, noop_pen, ginfo


class SymComputeSlotMLX(nn.Module):
    def __init__(self, d_sym: int = 52, hidden: int = 56):
        super().__init__()
        self.d_sym = d_sym
        self.hidden = hidden
        self.w_gate = nn.Linear(d_sym, hidden, bias=True)
        self.w_up = nn.Linear(d_sym, hidden, bias=True)
        self.w_down = nn.Linear(hidden, d_sym, bias=True)
        self._init_float32()

    def _init_float32(self) -> None:
        s1 = 0.7 / math.sqrt(self.d_sym)
        s2 = 0.15 / math.sqrt(self.hidden)
        for lin in (self.w_gate, self.w_up):
            lin.weight = mx.random.normal(shape=(self.hidden, self.d_sym), dtype=mx.float32) * s1
            lin.bias = mx.zeros((self.hidden,), dtype=mx.float32)
        self.w_down.weight = mx.random.normal(shape=(self.d_sym, self.hidden), dtype=mx.float32) * s2
        self.w_down.bias = mx.zeros((self.d_sym,), dtype=mx.float32)

    def __call__(self, z: mx.array) -> mx.array:
        return z + self.w_down(mx.sigmoid(self.w_gate(z)) * mx.tanh(self.w_up(z)))


class ContextGatedReadBackMLX(nn.Module):
    def __init__(
        self,
        d_sym: int = 52,
        hidden: int = 20,
        d_model: int = 1024,
        out_scale: float = 0.25,
    ):
        super().__init__()
        self.d_sym = d_sym
        self.hidden = hidden
        self.d_model = d_model
        self.out_scale = float(out_scale)
        self.w_up = nn.Linear(d_sym, hidden, bias=True)
        self.w_ctx = nn.Linear(d_model, hidden, bias=True)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self._init_float32()

    def _init_float32(self) -> None:
        self.w_up.weight = (
            mx.random.normal(shape=(self.hidden, self.d_sym), dtype=mx.float32)
            / math.sqrt(self.d_sym)
        )
        self.w_up.bias = mx.random.uniform(-0.35, 0.35, shape=(self.hidden,), dtype=mx.float32)
        self.w_ctx.weight = mx.random.normal(shape=(self.hidden, self.d_model), dtype=mx.float32) * 0.15
        self.w_ctx.bias = mx.zeros((self.hidden,), dtype=mx.float32)
        self.w_down.weight = mx.zeros((self.d_model, self.hidden), dtype=mx.float32)

    def __call__(self, z_mem: mx.array, x_sem: mx.array, target_dtype) -> mx.array:
        xs = (mx.stop_gradient(x_sem) if self.training else x_sem).astype(mx.float32)
        x_ctx = xs / mx.maximum(mx.sqrt(mx.sum(xs * xs, axis=-1, keepdims=True) + 1e-6), 1e-4)
        g_ctx = mx.sigmoid(self.w_ctx(x_ctx))
        act = mx.tanh(0.5 * self.w_up(z_mem))
        return (self.out_scale * self.w_down(g_ctx * act)).astype(target_dtype)


# ==============================================================================
# RegisterLoRAMLX — Unified Production Engine (Zero-KV + Optional Ring-0 Shield)
# ==============================================================================


class RegisterLoRAMLX(nn.Module):
    """Apple Silicon MLX Zero-KV `16.04 KB` Working-Memory + Ring-0 Shield Engine."""

    backend = "mlx"

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer: Any = None,
        config: Optional[RegisterLoRAConfig] = None,
    ):
        super().__init__()
        self.config = config or RegisterLoRAConfig()
        self.base_model = base_model
        self.base_model.freeze()
        self.tok = tokenizer

        spec, lm_root, backbone = detect_mlx_backbone(base_model, tokenizer=tokenizer, config=self.config)
        self.spec: BackboneSpec = spec
        self._lm_root = lm_root
        self._backbone = backbone
        self._layers = backbone.layers
        self.num_layers = spec.num_layers
        self.d_model = spec.d_model
        self.tap_layer = spec.tap_layer
        self.readback_layers = spec.readback_layers
        self.is_hybrid = spec.is_hybrid

        self._fa_idx = int(getattr(backbone, "fa_idx", 0))
        self._ssm_idx = int(getattr(backbone, "ssm_idx", 0)) if self.is_hybrid else -1
        self._suffix_fa_idx = next(
            (l for l in range(self.tap_layer, self.num_layers) if not getattr(self._layers[l], "is_linear", False)),
            self._fa_idx,
        )
        self._suffix_ssm_idx = (
            next(
                (l for l in range(self.tap_layer, self.num_layers) if getattr(self._layers[l], "is_linear", False)),
                self._ssm_idx,
            )
            if self.is_hybrid
            else -1
        )

        self.n_heads = self.config.n_heads
        self.d_k = self.config.d_k
        self.d_v = self.config.d_v
        self.n_ch = self.config.n_ch
        self.d_mem = self.config.d_mem
        # Attributes consumed by `ShieldCompiler` / `LagrangeCompiler.from_model`
        self.d_sym = self.config.d_sym_shield
        self.k_lut = self.config.k_lut_shield

        # Exact v4/v4.1 module tree names for 100% checkpoint compatibility!
        self.sem_pooler = ChunkSemanticPoolerMLX(
            d_model=self.d_model,
            d_bot=self.config.d_bot,
            n_salient=self.config.n_salient,
            attn_hidden=self.config.sem_attn_hidden,
        )
        self.assoc_mem = AssocDeltaMemoryMLX(
            d_model=self.d_model,
            d_sem=self.sem_pooler.out_dim,
            n_heads=self.config.n_heads,
            d_k=self.config.d_k,
            d_v=self.config.d_v,
            key_attn_hidden=self.config.key_attn_hidden,
            key_delta_rank=self.config.key_delta_rank,
            ctrl_hidden=self.config.ctrl_hidden,
            orth_seed=self.config.orth_seed,
            key_attn_cap=self.config.key_attn_cap,
            enable_span_binding=self.config.enable_span_binding,
        )
        self.scalar_alu = DiscreteSymALUMLX(
            d_sem=self.sem_pooler.out_dim,
            d_nov=self.config.novelty_dim,
            n_lin=self.config.n_lin,
            n_phase=self.config.n_phase,
            mlp_hidden=self.config.alu_mlp_hidden,
            d_out=self.config.alu_out_dim,
        )
        self.compute_slots = {
            f"L{l}": SymComputeSlotMLX(d_sym=self.d_mem, hidden=self.config.slot_hidden)
            for l in self.readback_layers
        }
        self.readbacks = {
            f"L{l}": ContextGatedReadBackMLX(
                d_sym=self.d_mem,
                hidden=self.config.rb_hidden_mid,
                d_model=self.d_model,
                out_scale=self.spec.rb_mid_out_scale,
            )
            for l in self.readback_layers
        }
        self.final_readback = ContextGatedReadBackMLX(
            d_sym=self.d_mem,
            hidden=self.config.rb_hidden_final,
            d_model=self.d_model,
            out_scale=self.spec.rb_final_out_scale,
        )

        # Optional deterministic Ring-0 hardware shield executor
        self._shield = Ring0ShieldMLX(
            num_layers=self.num_layers,
            d_model=self.d_model,
            d_sym=self.config.d_sym_shield,
            k_lut=self.config.k_lut_shield,
            sym_head_layers=self.config.sym_head_layers_shield,
        )

        # Causal ablation & training homotopy switches
        self.ablate_zero_assoc_matrix: bool = False
        self.ablate_zero_scalar_alu: bool = False
        self.ablate_evict_sym_cache: bool = False
        self.ablate_zero_readback: bool = False
        self.stage0_entity_lock: bool = False

        self.base_model.freeze()
        self.set_train_mode(False)

    @classmethod
    def from_pretrained(
        cls,
        model_path: Union[str, Path],
        adapter_path: Optional[Union[str, Path]] = None,
        shield_path: Optional[Union[str, Path]] = None,
        config: Optional[RegisterLoRAConfig] = None,
        enable_fast_qwen_vjp: bool = True,
        memory_limit_bytes: int = 12 * GIB,
        cache_limit_bytes: int = 512 * MIB,
    ) -> "RegisterLoRAMLX":
        """Load frozen MLX backbone offline, wrap with RegisterLoRA, and optionally load adapter & shield."""
        install_transformers_mlx_compat_shim()
        setup_mlx_device(memory_limit_bytes=memory_limit_bytes, cache_limit_bytes=cache_limit_bytes)

        from mlx_lm import load as mlx_load
        from transformers import AutoTokenizer

        model_id = str(model_path)
        if enable_fast_qwen_vjp and ("qwen3.5" in model_id.lower() or "qwen3_5" in model_id.lower()):
            try:
                from register_lora.shields import _ensure_splitbus_importable

                _ensure_splitbus_importable()
                from register_lora._splitbus.fast_gated_delta import enable_fast_gated_delta_vjp

                enable_fast_gated_delta_vjp()
            except Exception:
                pass

        base_model, _ = mlx_load(model_id, lazy=False)
        base_model.freeze()
        base_model.eval()
        mx.eval(base_model.parameters())
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=(os.environ.get("HF_HUB_OFFLINE") == "1"))

        engine = cls(base_model=base_model, tokenizer=tok, config=config)
        if adapter_path is not None:
            engine.load_adapter(adapter_path)
        if shield_path is not None:
            engine.flash_shield(shield_path)
        return engine

    @property
    def backbone(self):
        return self._backbone

    @property
    def adapter(self) -> BackboneSpec:
        return self.spec

    @property
    def shield_enabled(self) -> bool:
        return self._shield.enabled

    @property
    def active_shield_name(self) -> Optional[str]:
        return self._shield.active_name

    # ------------------------------------------------------------------
    # Adapter & Ring-0 Shield Management
    # ------------------------------------------------------------------

    def trainable_param_count(self) -> int:
        return sum(int(v.size) for _, v in tree_flatten(self.trainable_parameters()))

    def base_weight_checksum(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(tree_flatten(self.base_model.parameters()), key=lambda x: x[0]):
            arr = np.asarray(v.astype(mx.float32))
            h.update(k.encode("utf-8"))
            h.update(str(arr.shape).encode("utf-8"))
            flat = arr.ravel()
            h.update(flat[:64].tobytes())
            h.update(flat[-64:].tobytes())
            h.update(np.array([float(flat.sum(dtype=np.float64))], dtype=np.float64).tobytes())
        return h.hexdigest()

    def save_adapter(
        self, path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Always export all adapter weights (even if some submodules were temporarily frozen during calibration)
        adapter_prefixes = (
            "sem_pooler.",
            "assoc_mem.",
            "scalar_alu.",
            "compute_slots.",
            "readbacks.",
            "final_readback.",
        )
        tensors: Dict[str, np.ndarray] = {}
        for k, v in tree_flatten(self.parameters()):
            if k.startswith(adapter_prefixes):
                tensors[k] = np.ascontiguousarray(np.asarray(v.astype(mx.float32)), dtype=np.float32)
        meta = {
            "sdk_version": "0.4.1",
            "backbone": self.spec.family,
            "d_model": str(self.d_model),
            "d_k": str(self.d_k),
            "tap_layer": str(self.tap_layer),
            "readback_layers": json.dumps(list(self.readback_layers)),
            "trainable_params": str(sum(int(v.size) for v in tensors.values())),
        }
        if metadata:
            for k, v in metadata.items():
                meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        save_file(tensors, str(path), metadata=meta)
        return path.stat().st_size

    def load_adapter(self, path: Union[str, Path]) -> Dict[str, str]:
        path = Path(path)
        loaded = []
        with safe_open(str(path), framework="numpy") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                loaded.append((k, mx.array(f.get_tensor(k), dtype=mx.float32)))
        self.update(tree_unflatten(loaded))
        mx.eval(self.parameters())
        self.set_train_mode(False)
        return meta

    def flash_shield(self, cartridge: Union[Cartridge, str, Path]) -> float:
        """Hot-swap a compiled Ring-0 Cartridge (`.safetensors` or object) onto the engine."""
        return self._shield.flash(cartridge)

    def clear_shield(self) -> float:
        """Remove the active Ring-0 Cartridge (restoring exact 0.000000 shield delta)."""
        return self._shield.clear()

    def make_shield_state(self) -> List[Any]:
        return self._shield.make_state()

    def extract_layer0_normed_embeddings(self) -> np.ndarray:
        """Layer-0 normed embedding table `[V, D]` (`float32`) for `ShieldCompiler` / `LagrangeCompiler`."""
        w = self._backbone.embed_tokens.weight
        if self.spec.embedding_multiplier != 1.0:
            w = w * self.spec.embedding_multiplier
        H_mx = self._layers[0].input_layernorm(w).astype(mx.float32)
        mx.eval(H_mx)
        return np.ascontiguousarray(np.asarray(H_mx), dtype=np.float32)

    # ------------------------------------------------------------------
    # State, Schedule & Train-Mode Controls
    # ------------------------------------------------------------------

    def make_sym_state(self, batch_size: int = 1) -> SymState:
        return SymState.zeros(
            batch_size=batch_size,
            n_heads=self.n_heads,
            d_v=self.d_v,
            d_k=self.d_k,
            n_ch=self.n_ch,
            backend="mlx",
        )

    def make_sym_cache(self, batch_size: int = 1) -> SymState:
        """Alias for `make_sym_state` maintaining full v4 ergonomics."""
        return self.make_sym_state(batch_size=batch_size)

    def set_schedule(
        self,
        inv_tau_scale: float,
        hard_alpha: float,
        drop_key_p: float = 0.0,
        rff_gamma_scale: float = 1.0,
        rff_weight_scale: float = 1.0,
        span_scale: float = 1.0,
    ) -> None:
        self.sem_pooler.drop_key_p = float(drop_key_p)
        self.assoc_mem.drop_key_p = float(drop_key_p)
        self.assoc_mem.inv_tau_scale = float(inv_tau_scale)
        self.assoc_mem.hard_alpha = float(hard_alpha)
        self.assoc_mem.rff_gamma_scale = float(rff_gamma_scale)
        self.assoc_mem.rff_weight_scale = float(rff_weight_scale)
        self.assoc_mem.span_scale = float(span_scale)
        self.scalar_alu.inv_tau_scale = float(inv_tau_scale)
        self.scalar_alu.hard_alpha = float(hard_alpha)

    def finalize_temperature(self) -> None:
        self.assoc_mem.rff_gamma_scale = 1.0
        self.assoc_mem.rff_weight_scale = 1.0
        self.assoc_mem.span_scale = 1.0
        for mod, attr in ((self.assoc_mem, "log_inv_tau_m"), (self.scalar_alu, "log_inv_tau")):
            sc = float(mod.inv_tau_scale)
            if abs(sc - 1.0) > 1e-6:
                cur = getattr(mod, attr)
                new_val = mx.clip(mx.clip(cur, -1.0, 3.0) + math.log(sc), -1.0, 3.0)
                setattr(mod, attr, new_val)
                mod.inv_tau_scale = 1.0
                mx.eval(new_val)
            mod.hard_alpha = 1.0

    def set_train_mode(self, mode: bool = True) -> None:
        self.train(mode)
        self.base_model.freeze()
        for l, layer in enumerate(self._layers):
            if mode and l >= self.tap_layer:
                layer.train(True)
            else:
                layer.train(False)

    # ------------------------------------------------------------------
    # Frozen Backbone Prefix / Suffix Helpers
    # ------------------------------------------------------------------

    def _embed_inputs(self, inputs: mx.array) -> mx.array:
        x = self._backbone.embed_tokens(inputs)
        if self.spec.embedding_multiplier != 1.0:
            x = x * self.spec.embedding_multiplier
        return x

    def compute_l0_scaled(self, inputs: mx.array) -> mx.array:
        x_emb = self._embed_inputs(inputs)
        return unit_rms_l2_scale_mlx(self._layers[0].input_layernorm(x_emb))

    def compute_tap_scaled(self, h_pre_tap: mx.array) -> mx.array:
        return unit_rms_l2_scale_mlx(self._layers[self.tap_layer].input_layernorm(h_pre_tap))

    def project_logits(self, x_norm: mx.array) -> mx.array:
        if self.spec.tie_word_embeddings:
            out = self._backbone.embed_tokens.as_linear(x_norm)
        else:
            out = self._lm_root.lm_head(x_norm)
        if self.spec.logits_scaling != 1.0:
            out = out / self.spec.logits_scaling
        return out

    def _make_layer_masks(self, x: mx.array, cache: Optional[List[Any]], suffix: bool = False):
        if cache is None:
            fa_mask = create_attention_mask(x, None)
            ssm_mask = create_ssm_mask(x, None) if self.is_hybrid else None
        else:
            fa_i = self._suffix_fa_idx if suffix else self._fa_idx
            fa_mask = create_attention_mask(x, cache[fa_i])
            if self.is_hybrid:
                ssm_i = self._suffix_ssm_idx if suffix else self._ssm_idx
                ssm_mask = create_ssm_mask(x, cache[ssm_i])
            else:
                ssm_mask = None
        return fa_mask, ssm_mask

    def _run_layer(self, layer_idx: int, x: mx.array, fa_mask: Any, ssm_mask: Any, cache_entry: Any) -> mx.array:
        layer = self._layers[layer_idx]
        mask = (ssm_mask if getattr(layer, "is_linear", False) else fa_mask) if self.is_hybrid else fa_mask
        return layer(x, mask=mask, cache=cache_entry)

    def extract_prefix_features(
        self,
        inputs: mx.array,
        base_cache: Optional[List[Any]] = None,
        return_x0_norm: bool = False,
    ):
        x = self._embed_inputs(inputs)
        layer_caches = [None] * self.tap_layer if base_cache is None else base_cache[: self.tap_layer]
        fa_mask, ssm_mask = self._make_layer_masks(x, base_cache, suffix=False)

        x0_norm = self._layers[0].input_layernorm(x)
        x_l0_scaled = unit_rms_l2_scale_mlx(x0_norm)

        for l in range(self.tap_layer):
            x = self._run_layer(l, x, fa_mask, ssm_mask, layer_caches[l])

        x_tap_scaled = unit_rms_l2_scale_mlx(self._layers[self.tap_layer].input_layernorm(x))
        if self.training:
            x_l0_scaled = mx.stop_gradient(x_l0_scaled)
            x_tap_scaled = mx.stop_gradient(x_tap_scaled)
            x = mx.stop_gradient(x)
        if return_x0_norm:
            return x_l0_scaled, x_tap_scaled, x, x0_norm
        return x_l0_scaled, x_tap_scaled, x

    def forward_suffix_hidden(
        self,
        h_pre_tap: mx.array,
        z_mem: mx.array,
        base_cache: Optional[List[Any]] = None,
    ) -> mx.array:
        x = h_pre_tap
        layer_caches = [None] * self.num_layers if base_cache is None else base_cache
        fa_mask, ssm_mask = self._make_layer_masks(x, base_cache, suffix=True)

        z = z_mem
        for l in range(self.tap_layer, self.num_layers):
            l_str = f"L{l}"
            if l_str in self.compute_slots:
                z = self.compute_slots[l_str](z)
            if (l_str in self.readbacks) and (not self.ablate_zero_readback):
                x = x + self.readbacks[l_str](z, x, x.dtype)
            x = self._run_layer(l, x, fa_mask, ssm_mask, layer_caches[l])

        x_norm = self._backbone.norm(x)
        if not self.ablate_zero_readback:
            x_norm = x_norm + self.final_readback(z, x_norm, x_norm.dtype)
        return x_norm

    # ------------------------------------------------------------------
    # Dual-Bank Working Memory Step & Query Readout
    # ------------------------------------------------------------------

    def update_sym_cache_from_features(
        self,
        sym_state: SymState,
        x_l0_scaled: mx.array,
        x_tap_scaled: mx.array,
        tok_mask: Optional[mx.array] = None,
        valid_mask: Optional[mx.array] = None,
        return_debug: bool = False,
    ) -> Tuple[SymState, Tuple[mx.array, mx.array], Optional[Dict[str, Any]]]:
        sym_state = sym_state.to_mlx()
        if self.ablate_evict_sym_cache:
            sym_state = self.make_sym_state(batch_size=int(x_l0_scaled.shape[0]))

        u_sem = self.sem_pooler(x_tap_scaled, tok_mask=tok_mask)
        k_c, alpha_k = self.assoc_mem.extract_key(
            x_l0_scaled, x_tap_scaled, tok_mask=tok_mask, return_attn=return_debug
        )

        M_in = mx.zeros_like(sym_state.M) if self.ablate_zero_assoc_matrix else sym_state.M
        M_next, novelty_feats, write_pen, g_mem = self.assoc_mem.write_step(
            M_in, u_sem, k_c, valid_mask=valid_mask, return_gates=return_debug
        )
        if self.ablate_zero_assoc_matrix:
            M_next = mx.zeros_like(M_next)
            novelty_feats = mx.zeros_like(novelty_feats)

        h_in = mx.zeros_like(sym_state.h_alu) if self.ablate_zero_scalar_alu else sym_state.h_alu
        nov_for_alu = mx.stop_gradient(novelty_feats) if self.training else novelty_feats
        h_next, noop_pen, g_alu = self.scalar_alu.step(
            h_in, u_sem, nov_for_alu, valid_mask=valid_mask, return_gates=return_debug
        )
        if self.ablate_zero_scalar_alu:
            h_next = mx.zeros_like(h_next)
            noop_pen = mx.array(0.0, dtype=mx.float32)

        if valid_mask is not None:
            n_next = sym_state.n_chunks + valid_mask.astype(mx.float32)[:, None]
        else:
            n_next = sym_state.n_chunks + 1.0

        next_state = SymState(M=M_next, h_alu=h_next, n_chunks=n_next)
        dbg = (
            {"assoc": g_mem, "alu": g_alu, "alpha_k": alpha_k, "k_c": k_c}
            if return_debug
            else None
        )
        return next_state, (noop_pen, write_pen), dbg

    def build_query_readout(
        self,
        sym_state: SymState,
        x_l0_scaled: mx.array,
        x_tap_scaled: mx.array,
        prompt_mask: Optional[mx.array] = None,
        return_debug: bool = False,
    ) -> Tuple[mx.array, Optional[Dict[str, Any]]]:
        B = int(x_l0_scaled.shape[0])
        sym_state = sym_state.to_mlx()
        if self.ablate_evict_sym_cache:
            sym_state = self.make_sym_state(batch_size=B)

        q_c, alpha_q = self.assoc_mem.extract_key(
            x_l0_scaled, x_tap_scaled, tok_mask=prompt_mask, return_attn=return_debug
        )
        M_use = mx.zeros_like(sym_state.M) if self.ablate_zero_assoc_matrix else sym_state.M
        r_q, norm_q, probe_q = self.assoc_mem.read(M_use, q_c)
        if self.ablate_zero_assoc_matrix:
            r_q = mx.zeros_like(r_q)
            norm_q = mx.zeros_like(norm_q)
            probe_q = mx.zeros_like(probe_q)
            m_occ = mx.zeros((B, self.n_heads), dtype=mx.float32)
        elif self.stage0_entity_lock:
            m_occ = mx.zeros((B, self.n_heads), dtype=mx.float32)
        else:
            m_occ = mx.sum(M_use * M_use, axis=(-2, -1))

        if self.ablate_zero_scalar_alu:
            s_alu = mx.zeros((B, self.scalar_alu.d_out), dtype=mx.float32)
        else:
            s_alu = self.scalar_alu.readout(sym_state.h_alu)

        z_mem = mx.concatenate(
            [
                s_alu,
                3.0 * r_q.reshape(B, self.n_heads * self.d_v),
                4.0 * norm_q,
                4.0 * probe_q,
                24.0 * mx.tanh(m_occ / 24.0),
                3.0 * mx.tanh(m_occ / 2.0),
            ],
            axis=-1,
        )[:, None, :]

        dbg = (
            {
                "q_c": q_c,
                "alpha_q": alpha_q,
                "r_q": r_q,
                "norm_q": norm_q,
                "probe_q": probe_q,
                "m_occ": m_occ,
                "s_alu": s_alu,
            }
            if return_debug
            else None
        )
        return z_mem, dbg

    # ------------------------------------------------------------------
    # Zero-KV Streaming Inference API
    # ------------------------------------------------------------------

    def ingest_chunk(
        self,
        chunk_ids: Union[Sequence[int], mx.array],
        sym_state: Optional[SymState] = None,
        shield_state: Optional[List[Any]] = None,
        return_debug: bool = False,
    ):
        ids = (
            mx.array([list(chunk_ids)], dtype=mx.uint32)
            if not isinstance(chunk_ids, mx.array)
            else (chunk_ids[None] if chunk_ids.ndim == 1 else chunk_ids)
        )
        B = int(ids.shape[0])
        if sym_state is None:
            sym_state = self.make_sym_state(batch_size=B)

        need_x0 = self._shield.enabled and (shield_state is not None)
        if need_x0:
            x_l0, x_tap, _, x0_norm = self.extract_prefix_features(ids, base_cache=None, return_x0_norm=True)
            s_r0 = self._shield.step_from_x0_norm(x0_norm, shield_state=shield_state)
            mx.eval(s_r0)
        else:
            x_l0, x_tap, _ = self.extract_prefix_features(ids, base_cache=None, return_x0_norm=False)
            s_r0 = None

        next_state, _, dbg = self.update_sym_cache_from_features(
            sym_state, x_l0, x_tap, tok_mask=None, valid_mask=None, return_debug=return_debug
        )
        next_state.eval()
        if return_debug:
            if s_r0 is not None and dbg is not None:
                dbg["shield_regs"] = self._shield.read_registers(s_r0)
            return next_state, dbg
        return next_state

    def query_chunk_logits(
        self,
        chunk_ids: Union[Sequence[int], mx.array],
        sym_state: Optional[SymState] = None,
        prompt_len: Optional[int] = None,
        shield_state: Optional[List[Any]] = None,
        return_shield_debug: bool = False,
    ):
        ids = (
            mx.array([list(chunk_ids)], dtype=mx.uint32)
            if not isinstance(chunk_ids, mx.array)
            else (chunk_ids[None] if chunk_ids.ndim == 1 else chunk_ids)
        )
        B, T = ids.shape
        if sym_state is None:
            sym_state = self.make_sym_state(batch_size=B)

        need_x0 = self._shield.enabled
        if need_x0:
            x_l0, x_tap, h_pre, x0_norm = self.extract_prefix_features(ids, base_cache=None, return_x0_norm=True)
        else:
            x_l0, x_tap, h_pre = self.extract_prefix_features(ids, base_cache=None, return_x0_norm=False)
            x0_norm = None

        prompt_mask = None
        if prompt_len is not None and prompt_len < T:
            prompt_mask = (mx.arange(T)[None, :] < int(prompt_len)).astype(mx.float32)
            prompt_mask = mx.broadcast_to(prompt_mask, (B, T))
        z_mem, _ = self.build_query_readout(sym_state, x_l0, x_tap, prompt_mask=prompt_mask)
        x_norm = self.forward_suffix_hidden(h_pre, z_mem, base_cache=None)
        logits = self.project_logits(x_norm)

        s_r0 = None
        delta_sparse = None
        if self._shield.enabled:
            sc = shield_state if shield_state is not None else self._shield.make_state()
            s_r0 = self._shield.step_from_x0_norm(x0_norm, shield_state=sc)
            logits, delta_sparse = self._shield.apply_readout(logits, s_r0, x_norm)

        if return_shield_debug:
            return logits, {
                "s_r0": s_r0,
                "delta_sparse": delta_sparse,
                "shield_regs": self._shield.read_registers(s_r0) if s_r0 is not None else {},
            }
        return logits

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array:
        sym_state = cache if isinstance(cache, SymState) else None
        return self.query_chunk_logits(inputs, sym_state=sym_state)

    def generate_from_chunk(
        self,
        prompt_ids: Sequence[int],
        sym_state: Optional[SymState] = None,
        max_tokens: int = 48,
        stop_token_ids: Optional[set[int]] = None,
        stop_on_close_brace: bool = False,
        shield_state: Optional[List[Any]] = None,
    ) -> Tuple[str, List[int], bool]:
        if stop_token_ids is None:
            stop_token_ids = set(self.spec.stop_token_ids)
        if sym_state is None:
            sym_state = self.make_sym_state(batch_size=1)

        local_cache = make_prompt_cache(self.base_model)
        sc = (
            shield_state
            if shield_state is not None
            else (self._shield.make_state() if self._shield.enabled else None)
        )
        ids = mx.array([list(prompt_ids)], dtype=mx.uint32)

        if self._shield.enabled:
            x_l0, x_tap, h_pre, x0_norm = self.extract_prefix_features(
                ids, base_cache=local_cache, return_x0_norm=True
            )
            s_r0 = self._shield.step_from_x0_norm(x0_norm, shield_state=sc)
        else:
            x_l0, x_tap, h_pre = self.extract_prefix_features(
                ids, base_cache=local_cache, return_x0_norm=False
            )
            s_r0 = None

        z_mem, _ = self.build_query_readout(sym_state, x_l0, x_tap, prompt_mask=None)
        x_norm = self.forward_suffix_hidden(h_pre, z_mem, base_cache=local_cache)
        logits = self.project_logits(x_norm[:, -1:, :])
        if self._shield.enabled:
            logits, _ = self._shield.apply_readout(logits, s_r0[:, -1:, :], x_norm[:, -1:, :])
        next_tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(next_tok, z_mem)

        out_ids: List[int] = []
        truncated = False
        for step in range(max_tokens):
            tid = int(next_tok.item())
            if tid in stop_token_ids:
                break
            out_ids.append(tid)
            if stop_on_close_brace and self.tok is not None:
                if "}" in self.tok.decode([tid], skip_special_tokens=False):
                    break
            if step + 1 == max_tokens:
                truncated = True
                break
            if self._shield.enabled:
                _, _, h_step, x0_step = self.extract_prefix_features(
                    next_tok[None], base_cache=local_cache, return_x0_norm=True
                )
                s_step = self._shield.step_from_x0_norm(x0_step, shield_state=sc)
            else:
                _, _, h_step = self.extract_prefix_features(
                    next_tok[None], base_cache=local_cache, return_x0_norm=False
                )
                s_step = None
            x_step_norm = self.forward_suffix_hidden(h_step, z_mem, base_cache=local_cache)
            logits = self.project_logits(x_step_norm)
            if self._shield.enabled:
                logits, _ = self._shield.apply_readout(logits, s_step, x_step_norm)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(next_tok)

        del local_cache
        text = self.tok.decode(out_ids, skip_special_tokens=False) if self.tok else ""
        return text, out_ids, truncated

    # ------------------------------------------------------------------
    # Batched Training Losses (Used by RegisterLoRATrainer)
    # ------------------------------------------------------------------

    def forward_chunked_batch_loss(
        self,
        event_x_l0: mx.array,
        event_x_tap: mx.array,
        event_tok_mask: mx.array,
        event_valid_mask: mx.array,
        query_step_idx: List[int],
        query_batch_idx: List[int],
        query_x_l0: mx.array,
        query_x_tap: mx.array,
        query_prompt_mask: mx.array,
        query_h_pre: mx.array,
        sup_qi: mx.array,
        sup_ti: mx.array,
        sup_tg: mx.array,
        lambda_alu: float = 0.04,
        lambda_assoc: float = 0.006,
        hard_ce_weight: float = 0.0,
    ) -> mx.array:
        B, C_max, _, _ = event_x_l0.shape
        sym = self.make_sym_state(batch_size=B)

        M_hist: List[mx.array] = [sym.M]
        h_hist: List[mx.array] = [sym.h_alu]
        alu_pen_acc = mx.array(0.0, dtype=mx.float32)
        assoc_pen_acc = mx.array(0.0, dtype=mx.float32)

        for c in range(C_max):
            sym, (p_alu, p_assoc), _ = self.update_sym_cache_from_features(
                sym,
                event_x_l0[:, c, :, :],
                event_x_tap[:, c, :, :],
                tok_mask=event_tok_mask[:, c, :],
                valid_mask=event_valid_mask[:, c],
                return_debug=False,
            )
            M_hist.append(sym.M)
            h_hist.append(sym.h_alu)
            alu_pen_acc = alu_pen_acc + p_alu
            assoc_pen_acc = assoc_pen_acc + p_assoc

        alu_pen = alu_pen_acc / max(float(C_max), 1.0)
        assoc_pen = assoc_pen_acc / max(float(C_max), 1.0)

        M_q_list = [M_hist[st][b : b + 1] for st, b in zip(query_step_idx, query_batch_idx)]
        h_q_list = [h_hist[st][b : b + 1] for st, b in zip(query_step_idx, query_batch_idx)]
        q_sym = SymState(
            M=mx.concatenate(M_q_list, axis=0),
            h_alu=mx.concatenate(h_q_list, axis=0),
            n_chunks=mx.ones((len(query_step_idx), 1), dtype=mx.float32),
        )

        z_mem_q, _ = self.build_query_readout(
            q_sym, query_x_l0, query_x_tap, prompt_mask=query_prompt_mask
        )
        x_norm_q = self.forward_suffix_hidden(query_h_pre, z_mem_q, base_cache=None)
        h_sup = x_norm_q[sup_qi, sup_ti, :]
        logits = self.project_logits(h_sup).astype(mx.float32)
        ce_tok = nn.losses.cross_entropy(logits, sup_tg, reduction="none")
        ce_std = mx.mean(ce_tok)
        if hard_ce_weight > 0.0:
            p_t = mx.exp(-mx.stop_gradient(ce_tok))
            w = 0.015 + (1.0 - p_t) ** 2
            ce_hard = mx.sum(w * ce_tok) / (mx.sum(w) + 1e-6)
            ce = (1.0 - hard_ce_weight) * ce_std + hard_ce_weight * ce_hard
        else:
            ce = ce_std
        return ce + lambda_alu * alu_pen + lambda_assoc * assoc_pen

    def forward_general_mix_loss(
        self,
        h_pre: mx.array,
        x_l0: mx.array,
        x_tap: mx.array,
        sup_bi: mx.array,
        sup_ti: mx.array,
        sup_tg: mx.array,
        sym_state: Optional[SymState] = None,
    ) -> mx.array:
        B = int(h_pre.shape[0])
        if sym_state is None:
            sym_state = self.make_sym_state(batch_size=B)
        z_mem, _ = self.build_query_readout(sym_state, x_l0, x_tap, prompt_mask=None)
        z_mem = mx.stop_gradient(z_mem)
        x_norm = self.forward_suffix_hidden(h_pre, z_mem, base_cache=None)
        h_sup = x_norm[sup_bi, sup_ti, :]
        logits = self.project_logits(h_sup).astype(mx.float32)
        return nn.losses.cross_entropy(logits, sup_tg, reduction="mean")

    def forward_bg_invariance_loss(
        self,
        sym_state_0: SymState,
        bg_x_l0: mx.array,
        bg_x_tap: mx.array,
        bg_tok_mask: Optional[mx.array] = None,
    ) -> mx.array:
        """100% Bitter-Lesson pure unlabeled background-prose state-invariance loss (`v4.1`).

        Penalizes gate activation away from `(HOLD, NOWRITE, NOOP)` and Frobenius state drift
        `||M_next - M_0||_F^2 / H` on unlabeled background prose chunks, using zero regexes or labels.
        """
        sym0 = sym_state_0.to_mlx()
        sym_next, _, dbg = self.update_sym_cache_from_features(
            sym0, bg_x_l0, bg_x_tap, tok_mask=bg_tok_mask, valid_mask=None, return_debug=True
        )
        p_nowrite = dbg["assoc"]["p_nowrite"]  # [B, H]
        p_hold = dbg["assoc"]["p_hold"]  # [B, H]
        p_noop = dbg["alu"]["p_noop"]  # [B, n_ch]

        gate_drift = (
            mx.mean(1.0 - p_nowrite)
            + mx.mean(1.0 - p_hold)
            + mx.mean(mx.sum(1.0 - p_noop, axis=-1))
        )
        # ||M_next - M_0||_F^2 averaged over batch & heads + un-diluted channel sum on h_alu
        m_diff_sq = mx.mean(mx.sum((sym_next.M - sym0.M) ** 2, axis=(-2, -1)))
        alu_diff_sq = mx.mean(mx.sum((sym_next.h_alu - sym0.h_alu) ** 2, axis=-1))
        return gate_drift + m_diff_sq + alu_diff_sq

    def unload(self) -> None:
        """Explicitly clear references and Metal GPU cache."""
        self.clear_shield()
        mx.clear_cache()
        gc.collect()
