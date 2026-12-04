"""HuggingFace PyTorch Hook-Based Engine (`RegisterLoRATorch`) for `register-lora` v0.4.1.

Wraps ANY frozen HuggingFace causal LM (`Qwen3_5ForConditionalGeneration`, `GraniteForCausalLM`,
`LlamaForCausalLM`, `Qwen2ForCausalLM`, `MistralForCausalLM`) via clean, removable PyTorch hooks:
  - Zero base weight mutation (`0` trainable base params, exact `0.000000` step-0 logit diff).
  - 100% checkpoint-compatible with `register_lora_v4` & `v4.1` `.safetensors` adapters.
  - Pure `float32` adapter parity `< 1e-5` max abs diff against `RegisterLoRAMLX`.
  - Prefix early-exit (`_StopAfterPrefix`) during `ingest_chunk` skipping suffix layers `tap_layer..L-1`.
  - Native handling of Granite MuP multipliers (`embedding_multiplier=12.0`, `residual_multiplier=0.22`,
    `logits_scaling=8.0`), Qwen3.5 GatedDeltaNet + MRoPE, and standard GQA models.
  - Composable Ring-0 deterministic `Cartridge` shields via `flash_shield()` / `clear_shield()`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file

from register_lora.config import (
    BackboneSpec,
    RegisterLoRAConfig,
    canonical_value_slots_np,
    default_span_spectrum_np,
    detect_torch_backbone,
    make_isometric_qr_projection_np,
)
from register_lora.shields import Cartridge, Ring0ShieldTorch
from register_lora.state import SymState


class _StopAfterPrefix(Exception):
    """Lightweight control-flow signal terminating frozen suffix layers during `ingest_chunk`."""


def unit_rms_l2_scale_torch(x_norm: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token unit-L2 normalization (`||x_scaled||_2 == 1.0`, float32 mirror of MLX)."""
    xf = x_norm.float()
    norm = torch.clamp(torch.sqrt(torch.sum(xf * xf, dim=-1, keepdim=True) + 1e-6), min=1e-4)
    return xf / norm


def _stretched_sigmoid_ste_torch(z: torch.Tensor, stretch: float = 1.15) -> torch.Tensor:
    margin = 0.5 * (stretch - 1.0)
    s = torch.sigmoid(z)
    y_clip = torch.clamp(stretch * s - margin, 0.0, 1.0)
    return s + (y_clip - s).detach()


# ==============================================================================
# Core Float32 Dual-Bank Working Memory Modules (Exact Mirror of RegisterLoRAMLX)
# ==============================================================================


class ChunkSemanticPoolerTorch(nn.Module):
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

    def forward(
        self,
        x_tap_scaled: torch.Tensor,
        tok_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x_tap_scaled.shape
        if tok_mask is None:
            tok_mask = torch.ones((B, T), dtype=torch.float32, device=x_tap_scaled.device)
        else:
            tok_mask = tok_mask.float()

        u_tok = self.tap(x_tap_scaled)
        tok_sum = torch.sum(tok_mask, dim=1, keepdim=True)
        has_tok = (tok_sum > 0.5).float()
        lengths = torch.clamp(tok_sum, min=1.0)
        pad_inv = 1.0 - tok_mask[:, :, None]

        u_mean = (torch.sum(u_tok * tok_mask[:, :, None], dim=1) / lengths) * has_tok
        u_max = torch.max(u_tok + pad_inv * (-1e4), dim=1).values * has_tok
        u_min = torch.min(u_tok + pad_inv * (1e4), dim=1).values * has_tok

        sal_h = self.sem_attn_ln(F.silu(self.sem_attn_in(x_tap_scaled)))
        sal_logits = 8.0 * torch.tanh((4.0 * self.sem_attn_out(sal_h)) / 8.0)
        sal_w = torch.softmax(sal_logits + pad_inv * (-1e9), dim=1) * has_tok[:, :, None]
        u_sal0 = torch.sum(u_tok * sal_w[:, :, 0:1], dim=1)
        u_sal1 = torch.sum(u_tok * sal_w[:, :, 1:2], dim=1)

        return torch.cat(
            [
                self.ln_mean(u_mean),
                self.ln_max(u_max),
                self.ln_min(u_min),
                self.ln_sal0(u_sal0),
                self.ln_sal1(u_sal1),
            ],
            dim=-1,
        )


class AssocDeltaMemoryTorch(nn.Module):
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

        # Fixed frozen isometric QR projections (bit-identical with MLX!)
        self.register_buffer(
            "_p_orth_lin",
            torch.from_numpy(make_isometric_qr_projection_np(n_heads, self.d_k_lin, d_model, seed=orth_seed)),
            persistent=False,
        )
        self.register_buffer(
            "_p_orth_rff",
            torch.from_numpy(make_isometric_qr_projection_np(n_heads, self.d_k_rff, d_model, seed=orth_seed + 101)),
            persistent=False,
        )
        self.register_buffer(
            "_v_canon",
            torch.from_numpy(canonical_value_slots_np(n_heads, d_v)),
            persistent=False,
        )
        use_span_np, bind_w_np, init_gammas, init_rff_logits = default_span_spectrum_np(n_heads)
        self.register_buffer("_use_span", torch.from_numpy(use_span_np), persistent=False)
        self.register_buffer("_bind_w", torch.from_numpy(bind_w_np), persistent=False)

        self.key_attn_in = nn.Linear(d_model, key_attn_hidden, bias=True)
        self.key_attn_ln = nn.LayerNorm(key_attn_hidden)
        self.key_attn_out = nn.Linear(key_attn_hidden, n_heads, bias=True)

        self.k_delta_down = nn.Linear(d_model, key_delta_rank, bias=False)
        self.k_delta_head = nn.Parameter(torch.ones((n_heads, key_delta_rank), dtype=torch.float32))
        self.k_delta_up = nn.Linear(key_delta_rank, self.d_k_lin, bias=False)
        nn.init.zeros_(self.k_delta_up.weight)

        self.log_gamma = nn.Parameter(torch.from_numpy(np.log(init_gammas).astype(np.float32)))
        self.rff_logit = nn.Parameter(torch.from_numpy(init_rff_logits.astype(np.float32)))

        ctrl_in_dim = d_sem + n_heads * d_v + 2 * n_heads
        self.ctrl_in = nn.Linear(ctrl_in_dim, ctrl_hidden, bias=True)
        self.ctrl_ln = nn.LayerNorm(ctrl_hidden)
        self.g_proj = nn.Linear(ctrl_hidden, n_heads * 2, bias=True)
        self.beta_proj = nn.Linear(ctrl_hidden, n_heads * 3, bias=True)
        self.erase_proj = nn.Linear(ctrl_hidden, n_heads, bias=True)

        self.v_probe = nn.Parameter(torch.from_numpy(canonical_value_slots_np(n_heads, d_v)))
        self.log_inv_tau_m = nn.Parameter(torch.zeros((n_heads,), dtype=torch.float32))

        self.inv_tau_scale: float = 1.0
        self.hard_alpha: float = 1.0
        self.rff_gamma_scale: float = 1.0
        self.rff_weight_scale: float = 1.0
        self.span_scale: float = 1.0

    def pool_entity_keys_from_alpha(
        self,
        x_l0_scaled: torch.Tensor,
        alpha: torch.Tensor,
        tok_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x_l0_scaled.shape
        x0 = x_l0_scaled if tok_mask is None else (x_l0_scaled * tok_mask[:, :, None])
        e_uni = torch.matmul(alpha.transpose(1, 2), x0)

        if self.enable_span_binding and self.span_scale > 0.0:
            w_gate = alpha / (torch.max(alpha, dim=1, keepdim=True).values + 1e-6)
            if tok_mask is not None:
                w_gate = w_gate * tok_mask[:, :, None]
            w_flat = torch.tanh(3.0 * w_gate)
            w_norm = w_flat / torch.clamp(torch.sum(w_flat, dim=1, keepdim=True), min=1e-6)
            w_mix = 0.25 * alpha + 0.75 * w_norm
            e_flat_uni = torch.matmul(w_mix.transpose(1, 2), x0)

            e_bind = torch.zeros_like(e_uni)
            if T > 1:
                b1 = (x0[:, :-1, :] * torch.roll(x0[:, 1:, :], shifts=37, dims=-1)) * self._sqrt_d_model
                m1 = w_mix[:, :-1, :] * w_flat[:, 1:, :]
                e_bind = e_bind + 0.90 * torch.matmul(m1.transpose(1, 2), b1)
            if T > 2:
                b2 = (x0[:, :-2, :] * torch.roll(x0[:, 2:, :], shifts=113, dims=-1)) * self._sqrt_d_model
                m2 = w_mix[:, :-2, :] * w_flat[:, 2:, :]
                e_bind = e_bind + 0.70 * torch.matmul(m2.transpose(1, 2), b2)
            if T > 3:
                b3 = (x0[:, :-3, :] * torch.roll(x0[:, 3:, :], shifts=251, dims=-1)) * self._sqrt_d_model
                m3 = w_mix[:, :-3, :] * w_flat[:, 3:, :]
                e_bind = e_bind + 0.55 * torch.matmul(m3.transpose(1, 2), b3)

            use_span_eff = self._use_span * float(self.span_scale)
            e_comb = (1.0 - use_span_eff) * e_uni + use_span_eff * (e_flat_uni + self._bind_w * e_bind)
        else:
            e_comb = e_uni

        e_unit = e_comb / torch.clamp(
            torch.sqrt(torch.sum(e_comb * e_comb, dim=-1, keepdim=True) + 1e-8), min=1e-6
        )

        z_lin_orth = torch.sum(e_unit[:, :, None, :] * self._p_orth_lin[None, :, :, :], dim=-1)
        z_lin_orth = z_lin_orth * math.sqrt(float(self.d_model) / float(self.d_k_lin))
        z_delta = self.k_delta_up(self.k_delta_down(e_unit) * self.k_delta_head[None, :, :])
        k_lin = z_lin_orth + z_delta
        k_lin = k_lin / torch.clamp(torch.sqrt(torch.sum(k_lin * k_lin, dim=-1, keepdim=True) + 1e-8), min=1e-6)

        gamma = torch.clamp(torch.exp(self.log_gamma), 0.5, 8.0)[None, :, None] * float(self.rff_gamma_scale)
        z_rff = (
            torch.sum(e_unit[:, :, None, :] * self._p_orth_rff[None, :, :, :], dim=-1)
            * (self._sqrt_d_model * gamma)
        )
        k_rff = torch.cat([torch.cos(z_rff), torch.sin(z_rff)], dim=-1)
        k_rff = k_rff / torch.clamp(torch.sqrt(torch.sum(k_rff * k_rff, dim=-1, keepdim=True) + 1e-8), min=1e-6)

        w_rff = torch.sigmoid(self.rff_logit)[None, :, None] * float(self.rff_weight_scale)
        w_lin = torch.sqrt(torch.clamp(1.0 - w_rff, min=1e-4))
        w_rff_s = torch.sqrt(torch.clamp(w_rff, min=1e-4))
        k = torch.cat([w_lin * k_lin, w_rff_s * k_rff], dim=-1)
        k = k / torch.clamp(torch.sqrt(torch.sum(k * k, dim=-1, keepdim=True) + 1e-8), min=1e-6)
        return k

    def extract_key(
        self,
        x_l0_scaled: torch.Tensor,
        x_tap_scaled: torch.Tensor,
        tok_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x_l0_scaled.shape
        if tok_mask is None:
            tok_mask = torch.ones((B, T), dtype=torch.float32, device=x_l0_scaled.device)
        else:
            tok_mask = tok_mask.float()

        att_h = self.key_attn_ln(F.silu(self.key_attn_in(x_tap_scaled)))
        cap = self.key_attn_cap
        att_logits = cap * torch.tanh((4.0 * self.key_attn_out(att_h)) / cap)
        pad_bias = (1.0 - tok_mask[:, :, None]) * (-1e9)
        alpha = torch.softmax(att_logits + pad_bias, dim=1)

        k = self.pool_entity_keys_from_alpha(x_l0_scaled, alpha, tok_mask=tok_mask)
        return (k, alpha) if return_attn else (k, None)

    def pool_entity_keys_from_alpha_causal(
        self,
        x_l0_scaled: torch.Tensor,
        alpha_causal: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly prefix-causal entity key pooling for every position t in 0..T-1."""
        B, T, _ = x_l0_scaled.shape
        dev = x_l0_scaled.device
        causal_f = torch.tril(torch.ones((T, T), dtype=torch.float32, device=dev))[None, None, :, :]
        alpha_c = alpha_causal * causal_f
        e_uni = torch.einsum("bhts,bsd->bhtd", alpha_c, x_l0_scaled)

        if self.enable_span_binding and self.span_scale > 0.0:
            a_max = torch.max(alpha_c, dim=-1, keepdim=True).values
            w_gate = (alpha_c / (a_max + 1e-6)) * causal_f
            w_flat = torch.tanh(3.0 * w_gate) * causal_f
            w_norm = w_flat / torch.clamp(torch.sum(w_flat, dim=-1, keepdim=True), min=1e-6)
            w_mix = 0.25 * alpha_c + 0.75 * w_norm
            e_flat_uni = torch.einsum("bhts,bsd->bhtd", w_mix, x_l0_scaled)

            e_bind = torch.zeros_like(e_uni)
            if T > 1:
                b1 = (x_l0_scaled[:, :-1, :] * torch.roll(x_l0_scaled[:, 1:, :], shifts=37, dims=-1)) * self._sqrt_d_model
                m1 = w_mix[:, :, :, :-1] * w_flat[:, :, :, 1:]
                e_bind = e_bind + 0.90 * torch.einsum("bhts,bsd->bhtd", m1, b1)
            if T > 2:
                b2 = (x_l0_scaled[:, :-2, :] * torch.roll(x_l0_scaled[:, 2:, :], shifts=113, dims=-1)) * self._sqrt_d_model
                m2 = w_mix[:, :, :, :-2] * w_flat[:, :, :, 2:]
                e_bind = e_bind + 0.70 * torch.einsum("bhts,bsd->bhtd", m2, b2)
            if T > 3:
                b3 = (x_l0_scaled[:, :-3, :] * torch.roll(x_l0_scaled[:, 3:, :], shifts=251, dims=-1)) * self._sqrt_d_model
                m3 = w_mix[:, :, :, :-3] * w_flat[:, :, :, 3:]
                e_bind = e_bind + 0.55 * torch.einsum("bhts,bsd->bhtd", m3, b3)

            use_span_eff = self._use_span[:, :, None, :] * float(self.span_scale)
            bind_w_eff = self._bind_w[:, :, None, :]
            e_comb = (1.0 - use_span_eff) * e_uni + use_span_eff * (e_flat_uni + bind_w_eff * e_bind)
        else:
            e_comb = e_uni

        e_unit = e_comb / torch.clamp(
            torch.sqrt(torch.sum(e_comb * e_comb, dim=-1, keepdim=True) + 1e-8), min=1e-6
        )

        z_lin_orth = torch.einsum("bhtd,hkd->bhtk", e_unit, self._p_orth_lin)
        z_lin_orth = z_lin_orth * math.sqrt(float(self.d_model) / float(self.d_k_lin))
        z_delta = self.k_delta_up(self.k_delta_down(e_unit) * self.k_delta_head[None, :, None, :])
        k_lin = z_lin_orth + z_delta
        k_lin = k_lin / torch.clamp(torch.sqrt(torch.sum(k_lin * k_lin, dim=-1, keepdim=True) + 1e-8), min=1e-6)

        gamma = torch.clamp(torch.exp(self.log_gamma), 0.5, 8.0)[None, :, None, None] * float(self.rff_gamma_scale)
        z_rff = torch.einsum("bhtd,hkd->bhtk", e_unit, self._p_orth_rff) * (self._sqrt_d_model * gamma)
        k_rff = torch.cat([torch.cos(z_rff), torch.sin(z_rff)], dim=-1)
        k_rff = k_rff / torch.clamp(torch.sqrt(torch.sum(k_rff * k_rff, dim=-1, keepdim=True) + 1e-8), min=1e-6)

        w_rff = torch.sigmoid(self.rff_logit)[None, :, None, None] * float(self.rff_weight_scale)
        w_lin = torch.sqrt(torch.clamp(1.0 - w_rff, min=1e-4))
        w_rff_s = torch.sqrt(torch.clamp(w_rff, min=1e-4))
        k = torch.cat([w_lin * k_lin, w_rff_s * k_rff], dim=-1)
        k = k / torch.clamp(torch.sqrt(torch.sum(k * k, dim=-1, keepdim=True) + 1e-8), min=1e-6)
        return k

    def extract_key_causal(
        self,
        x_l0_scaled: torch.Tensor,
        x_tap_scaled: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x_l0_scaled.shape
        dev = x_l0_scaled.device
        att_h = self.key_attn_ln(F.silu(self.key_attn_in(x_tap_scaled)))
        cap = self.key_attn_cap
        att_logits = cap * torch.tanh((4.0 * self.key_attn_out(att_h)) / cap)
        scores = att_logits.permute(0, 2, 1)[:, :, None, :].expand(B, self.n_heads, T, T)
        triu_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=dev), diagonal=1)
        scores_masked = scores.masked_fill(triu_mask[None, None, :, :], -1e9)
        alpha_causal = torch.softmax(scores_masked, dim=-1)
        k_causal = self.pool_entity_keys_from_alpha_causal(x_l0_scaled, alpha_causal)
        return (k_causal, alpha_causal) if return_attn else (k_causal, None)

    def read_causal(
        self, M: torch.Tensor, k_causal: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = torch.einsum("bhvk,bhtk->bthv", M, k_causal)
        r_norm = torch.clamp(torch.sqrt(torch.sum(r * r, dim=-1) + 1e-4) - 1e-2, min=0.0)
        r_probe = torch.sum(r * self.v_probe[None, None, :, :], dim=-1)
        return r, r_norm, r_probe

    def read(self, M: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = torch.matmul(M, k[:, :, :, None])[..., 0]
        r_norm = torch.clamp(torch.sqrt(torch.sum(r * r, dim=-1) + 1e-4) - 1e-2, min=0.0)
        r_probe = torch.sum(r * self.v_probe[None, :, :], dim=-1)
        return r, r_norm, r_probe

    def write_step(
        self,
        M_prev: torch.Tensor,
        u_sem: torch.Tensor,
        k: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_gates: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B = M_prev.shape[0]
        H = self.n_heads

        r_pre, r_norm, r_probe = self.read(M_prev, k)
        ctrl_in = torch.cat([u_sem, r_pre.reshape(B, H * self.d_v), r_norm, r_probe], dim=-1)
        hc = self.ctrl_ln(F.silu(self.ctrl_in(ctrl_in)))

        inv_tau = (torch.exp(torch.clamp(self.log_inv_tau_m, -1.0, 3.0)) * self.inv_tau_scale)[None, :, None]
        alpha_h = 1.0 if (not self.training) else float(self.hard_alpha)

        z_g = 6.0 * torch.tanh(self.g_proj(hc).reshape(B, H, 2) / 6.0)
        p_g = torch.softmax(z_g * inv_tau, dim=-1)
        g_soft = p_g[..., 0]
        g_stretch = torch.clamp(1.04 * g_soft - 0.02, 0.0, 1.0)
        g_disc = (torch.argmax(p_g, dim=-1) == 0).float()
        g_fwd = (1.0 - alpha_h) * g_stretch + alpha_h * g_disc
        g_m = g_soft + (g_fwd - g_soft).detach()

        z_b = 6.0 * torch.tanh(self.beta_proj(hc).reshape(B, H, 3) / 6.0)
        p_b = torch.softmax(z_b * inv_tau, dim=-1)
        b_soft = p_b[..., 1] + 2.0 * p_b[..., 2]
        b_idx = torch.argmax(p_b, dim=-1)
        zeros_b = torch.zeros_like(b_soft)
        ones_b = torch.ones_like(b_soft)
        twos_b = torch.full_like(b_soft, 2.0)
        b_disc = torch.where(b_idx == 1, ones_b, torch.where(b_idx == 2, twos_b, zeros_b))
        b_fwd = (1.0 - alpha_h) * b_soft + alpha_h * b_disc
        beta_m = b_soft + (b_fwd - b_soft).detach()

        v_active = self._v_canon[None, :, :].expand(B, H, self.d_v)
        m_erase = _stretched_sigmoid_ste_torch(self.erase_proj(hc), stretch=1.15)
        v_write = m_erase[:, :, None] * v_active
        dot_active = torch.sum(r_pre * v_active, dim=-1)

        sp_term = (1.0 - p_b[..., 0]) + 0.5 * p_b[..., 2] + 0.15 * p_g[..., 1]
        if valid_mask is not None:
            vm = valid_mask.float()[:, None]
            g_m = 1.0 + vm * (g_m - 1.0)
            beta_m = vm * beta_m
            denom = torch.clamp(torch.sum(vm) * float(H), min=1.0)
            write_pen = torch.sum(vm * sp_term) / denom
        else:
            write_pen = torch.mean(sp_term)

        M_dec = g_m[:, :, None, None] * M_prev
        r_dec = torch.matmul(M_dec, k[:, :, :, None])[..., 0]
        delta_v = beta_m[:, :, None] * (v_write - r_dec)
        M_next = M_dec + delta_v[:, :, :, None] * k[:, :, None, :]

        novelty_feats = torch.cat(
            [3.0 * r_pre.reshape(B, H * self.d_v), 4.0 * r_norm, 4.0 * r_probe, 4.0 * dot_active],
            dim=-1,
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


class DiscreteSymALUTorch(nn.Module):
    def __init__(
        self,
        d_sem: int = 120,
        d_nov: int = 28,
        n_lin: int = 8,
        n_phase: int = 2,
        mlp_hidden: int = 48,
        d_out: int = 20,
    ):
        super().__init__()
        self.d_sem = d_sem
        self.d_nov = d_nov
        self.n_lin = n_lin
        self.n_phase = n_phase
        self.n_ch = n_lin + n_phase
        self.mlp_hidden = mlp_hidden
        self.d_out = d_out

        self.in_sem = nn.Linear(d_sem, mlp_hidden, bias=True)
        self.ln_sem = nn.LayerNorm(mlp_hidden)
        self.gate_nov = nn.Linear(d_nov, mlp_hidden, bias=True)
        self.in_nov = nn.Linear(d_nov, mlp_hidden, bias=True)
        self.op_proj = nn.Linear(mlp_hidden, 5 * self.n_ch, bias=True)
        self.log_inv_tau = nn.Parameter(torch.zeros((self.n_ch,), dtype=torch.float32))
        self.phase_step = nn.Parameter(
            torch.linspace(0.5, 1.3, n_phase, dtype=torch.float32)
            if n_phase > 0
            else torch.zeros((0,), dtype=torch.float32)
        )
        self.out_in_dim = 3 * n_lin + 2 * n_phase
        self.out_proj = nn.Linear(self.out_in_dim, d_out, bias=False)
        self.inv_tau_scale: float = 1.0
        self.hard_alpha: float = 1.0

    def readout(self, h_state: torch.Tensor) -> torch.Tensor:
        h = h_state[:, 0, :]
        feats = []
        if self.n_lin > 0:
            h_lin = h[:, : self.n_lin]
            feats.append(24.0 * torch.tanh(h_lin / 24.0))
            feats.append(6.0 * torch.tanh(h_lin / 6.0))
            feats.append(torch.tanh(h_lin / 1.5))
        if self.n_phase > 0:
            h_ph = h[:, self.n_lin :]
            feats.append(torch.cos(h_ph) - 1.0)
            feats.append(torch.sin(h_ph))
        return self.out_proj(torch.cat(feats, dim=-1))

    def step(
        self,
        h_prev: torch.Tensor,
        u_sem: torch.Tensor,
        novelty_feats: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_gates: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B = u_sem.shape[0]
        H = self.n_ch
        h_sem = self.ln_sem(F.silu(self.in_sem(u_sem)))
        h_gate = 2.0 * torch.sigmoid(self.gate_nov(novelty_feats))
        h_comb = h_sem * h_gate + F.silu(self.in_nov(novelty_feats))
        z_op = 6.0 * torch.tanh(self.op_proj(h_comb).reshape(B, H, 5) / 6.0)
        inv_tau = (torch.exp(torch.clamp(self.log_inv_tau, -1.0, 3.0)) * self.inv_tau_scale)[None, :, None]
        probs = torch.softmax(z_op * inv_tau, dim=-1)

        p_noop = probs[..., 0]
        p_inc = probs[..., 1]
        p_dec = probs[..., 2]
        p_reset = probs[..., 3]
        p_flip = probs[..., 4]

        a_soft = p_noop + p_inc + p_dec - p_flip
        c_soft = p_inc - p_dec
        a_stretch = torch.clamp(1.04 * a_soft, -1.0, 1.0)
        c_stretch = torch.clamp(1.04 * c_soft, -1.0, 1.0)

        op_idx = torch.argmax(probs, dim=-1)
        zeros_o = torch.zeros_like(a_soft)
        ones_o = torch.ones_like(a_soft)
        neg1_o = torch.full_like(a_soft, -1.0)
        a_disc = torch.where(op_idx == 3, zeros_o, torch.where(op_idx == 4, neg1_o, ones_o))
        c_disc = torch.where(op_idx == 1, ones_o, torch.where(op_idx == 2, neg1_o, zeros_o))

        alpha = 1.0 if (not self.training) else float(self.hard_alpha)
        a_fwd = (1.0 - alpha) * a_stretch + alpha * a_disc
        c_fwd = (1.0 - alpha) * c_stretch + alpha * c_disc
        a = a_soft + (a_fwd - a_soft).detach()
        c = c_soft + (c_fwd - c_soft).detach()

        if self.n_phase > 0:
            ones_lin = torch.ones((self.n_lin,), dtype=torch.float32, device=c.device)
            scales = torch.cat([ones_lin, torch.tanh(self.phase_step)], dim=0)[None, :]
            c = c * scales

        alu_sp = (1.0 - p_noop) + 1.0 * p_flip
        if valid_mask is not None:
            vm = valid_mask.float()[:, None]
            a = 1.0 + vm * (a - 1.0)
            c = vm * c
            denom = torch.clamp(torch.sum(vm) * float(H), min=1.0)
            noop_pen = torch.sum(vm * alu_sp) / denom
        else:
            noop_pen = torch.mean(alu_sp)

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


class SymComputeSlotTorch(nn.Module):
    def __init__(self, d_sym: int = 52, hidden: int = 56):
        super().__init__()
        self.d_sym = d_sym
        self.hidden = hidden
        self.w_gate = nn.Linear(d_sym, hidden, bias=True)
        self.w_up = nn.Linear(d_sym, hidden, bias=True)
        self.w_down = nn.Linear(hidden, d_sym, bias=True)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.w_down(torch.sigmoid(self.w_gate(z)) * torch.tanh(self.w_up(z)))


class ContextGatedReadBackTorch(nn.Module):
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
        # Exact 0.000000 step-0 output parity!
        nn.init.zeros_(self.w_down.weight)

    def forward(self, z_mem: torch.Tensor, x_sem: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        xs = x_sem.detach().float() if self.training else x_sem.float()
        x_ctx = xs / torch.clamp(torch.sqrt(torch.sum(xs * xs, dim=-1, keepdim=True) + 1e-6), min=1e-4)
        g_ctx = torch.sigmoid(self.w_ctx(x_ctx))
        act = torch.tanh(0.5 * self.w_up(z_mem))
        return (self.out_scale * self.w_down(g_ctx * act)).to(dtype=target_dtype)


class RegisterLoRAAdapterTorch(nn.Module):
    """Pure float32 PyTorch adapter module with 1:1 `.safetensors` key layout to `RegisterLoRAMLX`."""

    def __init__(self, spec: BackboneSpec, config: RegisterLoRAConfig):
        super().__init__()
        self.spec = spec
        self.config = config
        self.d_model = spec.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_k
        self.d_v = config.d_v
        self.n_ch = config.n_ch
        self.d_mem = config.d_mem
        self.readback_layers = spec.readback_layers

        self.sem_pooler = ChunkSemanticPoolerTorch(
            d_model=spec.d_model,
            d_bot=config.d_bot,
            n_salient=config.n_salient,
            attn_hidden=config.sem_attn_hidden,
        )
        self.assoc_mem = AssocDeltaMemoryTorch(
            d_model=spec.d_model,
            d_sem=self.sem_pooler.out_dim,
            n_heads=config.n_heads,
            d_k=config.d_k,
            d_v=config.d_v,
            key_attn_hidden=config.key_attn_hidden,
            key_delta_rank=config.key_delta_rank,
            ctrl_hidden=config.ctrl_hidden,
            orth_seed=config.orth_seed,
            key_attn_cap=config.key_attn_cap,
            enable_span_binding=config.enable_span_binding,
        )
        self.scalar_alu = DiscreteSymALUTorch(
            d_sem=self.sem_pooler.out_dim,
            d_nov=config.novelty_dim,
            n_lin=config.n_lin,
            n_phase=config.n_phase,
            mlp_hidden=config.alu_mlp_hidden,
            d_out=config.alu_out_dim,
        )
        self.compute_slots = nn.ModuleDict(
            {f"L{l}": SymComputeSlotTorch(d_sym=self.d_mem, hidden=config.slot_hidden) for l in self.readback_layers}
        )
        self.readbacks = nn.ModuleDict(
            {
                f"L{l}": ContextGatedReadBackTorch(
                    d_sym=self.d_mem,
                    hidden=config.rb_hidden_mid,
                    d_model=spec.d_model,
                    out_scale=spec.rb_mid_out_scale,
                )
                for l in self.readback_layers
            }
        )
        self.final_readback = ContextGatedReadBackTorch(
            d_sym=self.d_mem,
            hidden=config.rb_hidden_final,
            d_model=spec.d_model,
            out_scale=spec.rb_final_out_scale,
        )

        self.ablate_zero_assoc_matrix: bool = False
        self.ablate_zero_scalar_alu: bool = False
        self.ablate_evict_sym_cache: bool = False
        self.ablate_zero_readback: bool = False
        self.stage0_entity_lock: bool = False
        self.eval()

    def update_sym_cache_from_features(
        self,
        sym_state: SymState,
        x_l0_scaled: torch.Tensor,
        x_tap_scaled: torch.Tensor,
        tok_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        return_debug: bool = False,
    ) -> Tuple[SymState, Tuple[torch.Tensor, torch.Tensor], Optional[Dict[str, Any]]]:
        dev = x_l0_scaled.device
        sym_state = sym_state.to_torch(device=dev)
        if self.ablate_evict_sym_cache:
            sym_state = SymState.zeros(
                batch_size=int(x_l0_scaled.shape[0]),
                n_heads=self.n_heads,
                d_v=self.d_v,
                d_k=self.d_k,
                n_ch=self.n_ch,
                backend="torch",
                device=dev,
            )

        u_sem = self.sem_pooler(x_tap_scaled, tok_mask=tok_mask)
        k_c, alpha_k = self.assoc_mem.extract_key(
            x_l0_scaled, x_tap_scaled, tok_mask=tok_mask, return_attn=return_debug
        )

        M_in = torch.zeros_like(sym_state.M) if self.ablate_zero_assoc_matrix else sym_state.M
        M_next, novelty_feats, write_pen, g_mem = self.assoc_mem.write_step(
            M_in, u_sem, k_c, valid_mask=valid_mask, return_gates=return_debug
        )
        if self.ablate_zero_assoc_matrix:
            M_next = torch.zeros_like(M_next)
            novelty_feats = torch.zeros_like(novelty_feats)

        h_in = torch.zeros_like(sym_state.h_alu) if self.ablate_zero_scalar_alu else sym_state.h_alu
        h_next, noop_pen, g_alu = self.scalar_alu.step(
            h_in, u_sem, novelty_feats, valid_mask=valid_mask, return_gates=return_debug
        )
        if self.ablate_zero_scalar_alu:
            h_next = torch.zeros_like(h_next)
            noop_pen = torch.tensor(0.0, dtype=torch.float32, device=dev)

        if valid_mask is not None:
            n_next = sym_state.n_chunks + valid_mask.float()[:, None]
        else:
            n_next = sym_state.n_chunks + 1.0

        next_state = SymState(M=M_next, h_alu=h_next, n_chunks=n_next)
        dbg = {"assoc": g_mem, "alu": g_alu, "alpha_k": alpha_k, "k_c": k_c} if return_debug else None
        return next_state, (noop_pen, write_pen), dbg

    def build_query_readout(
        self,
        sym_state: SymState,
        x_l0_scaled: torch.Tensor,
        x_tap_scaled: torch.Tensor,
        prompt_mask: Optional[torch.Tensor] = None,
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        B = int(x_l0_scaled.shape[0])
        dev = x_l0_scaled.device
        sym_state = sym_state.to_torch(device=dev)
        if self.ablate_evict_sym_cache:
            sym_state = SymState.zeros(
                batch_size=B,
                n_heads=self.n_heads,
                d_v=self.d_v,
                d_k=self.d_k,
                n_ch=self.n_ch,
                backend="torch",
                device=dev,
            )

        q_c, alpha_q = self.assoc_mem.extract_key(
            x_l0_scaled, x_tap_scaled, tok_mask=prompt_mask, return_attn=return_debug
        )
        M_use = torch.zeros_like(sym_state.M) if self.ablate_zero_assoc_matrix else sym_state.M
        r_q, norm_q, probe_q = self.assoc_mem.read(M_use, q_c)
        if self.ablate_zero_assoc_matrix:
            r_q = torch.zeros_like(r_q)
            norm_q = torch.zeros_like(norm_q)
            probe_q = torch.zeros_like(probe_q)
            m_occ = torch.zeros((B, self.n_heads), dtype=torch.float32, device=dev)
        elif self.stage0_entity_lock:
            m_occ = torch.zeros((B, self.n_heads), dtype=torch.float32, device=dev)
        else:
            m_occ = torch.sum(M_use * M_use, dim=(-2, -1))

        if self.ablate_zero_scalar_alu:
            s_alu = torch.zeros((B, self.scalar_alu.d_out), dtype=torch.float32, device=dev)
        else:
            s_alu = self.scalar_alu.readout(sym_state.h_alu)

        z_mem = torch.cat(
            [
                s_alu,
                3.0 * r_q.reshape(B, self.n_heads * self.d_v),
                4.0 * norm_q,
                4.0 * probe_q,
                24.0 * torch.tanh(m_occ / 24.0),
                3.0 * torch.tanh(m_occ / 2.0),
            ],
            dim=-1,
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

    def compute_query_readout_causal(
        self,
        sym_state: SymState,
        x_l0_scaled: torch.Tensor,
        x_tap_scaled: torch.Tensor,
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        """Strictly prefix-causal query readout producing `[B, T, d_mem]` with zero look-ahead."""
        B, T, _ = x_l0_scaled.shape
        dev = x_l0_scaled.device
        sym_state = sym_state.to_torch(device=dev)
        if self.ablate_evict_sym_cache:
            sym_state = SymState.zeros(
                batch_size=B,
                n_heads=self.n_heads,
                d_v=self.d_v,
                d_k=self.d_k,
                n_ch=self.n_ch,
                backend="torch",
                device=dev,
            )

        q_c, alpha_q = self.assoc_mem.extract_key_causal(
            x_l0_scaled, x_tap_scaled, return_attn=return_debug
        )
        M_use = torch.zeros_like(sym_state.M) if self.ablate_zero_assoc_matrix else sym_state.M
        r_q, norm_q, probe_q = self.assoc_mem.read_causal(M_use, q_c)
        if self.ablate_zero_assoc_matrix:
            r_q = torch.zeros_like(r_q)
            norm_q = torch.zeros_like(norm_q)
            probe_q = torch.zeros_like(probe_q)
            m_occ = torch.zeros((B, self.n_heads), dtype=torch.float32, device=dev)
        elif self.stage0_entity_lock:
            m_occ = torch.zeros((B, self.n_heads), dtype=torch.float32, device=dev)
        else:
            m_occ = torch.sum(M_use * M_use, dim=(-2, -1))

        if self.ablate_zero_scalar_alu:
            s_alu = torch.zeros((B, self.scalar_alu.d_out), dtype=torch.float32, device=dev)
        else:
            s_alu = self.scalar_alu.readout(sym_state.h_alu)

        s_alu_t = s_alu[:, None, :].expand(B, T, self.scalar_alu.d_out)
        occ_t = m_occ[:, None, :].expand(B, T, self.n_heads)
        z_mem = torch.cat(
            [
                s_alu_t,
                3.0 * r_q.reshape(B, T, self.n_heads * self.d_v),
                4.0 * norm_q,
                4.0 * probe_q,
                24.0 * torch.tanh(occ_t / 24.0),
                3.0 * torch.tanh(occ_t / 2.0),
            ],
            dim=-1,
        )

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


# ==============================================================================
# RegisterLoRATorch — Clean Hook-Based HuggingFace Runtime
# ==============================================================================


class RegisterLoRATorch:
    """HuggingFace PyTorch Zero-KV `16.04 KB` Working-Memory + Ring-0 Shield Engine."""

    backend = "torch"

    def __init__(
        self,
        hf_model: nn.Module,
        tokenizer: Any = None,
        config: Optional[RegisterLoRAConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.config = config or RegisterLoRAConfig()
        self.hf_model = hf_model
        self.hf_model.eval()
        for p in self.hf_model.parameters():
            p.requires_grad_(False)
        self.tok = tokenizer

        spec, text_model = detect_torch_backbone(hf_model, tokenizer=tokenizer, config=self.config)
        self.spec: BackboneSpec = spec
        self.text_model = text_model
        self._layers = text_model.layers
        self.num_layers = spec.num_layers
        self.d_model = spec.d_model
        self.tap_layer = spec.tap_layer
        self.readback_layers = spec.readback_layers

        if device is None:
            try:
                self.device = next(hf_model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            self.hf_model.to(self.device)

        self.n_heads = self.config.n_heads
        self.d_k = self.config.d_k
        self.d_v = self.config.d_v
        self.n_ch = self.config.n_ch
        self.d_mem = self.config.d_mem
        # Attributes consumed by `ShieldCompiler` / `LagrangeCompiler.from_model`
        self.d_sym = self.config.d_sym_shield
        self.k_lut = self.config.k_lut_shield

        # Pure float32 RegisterLoRA adapter (100% checkpoint-compatible with MLX!)
        self.adapter_module = RegisterLoRAAdapterTorch(self.spec, self.config).to(
            device=self.device, dtype=torch.float32
        )
        self.adapter_module.eval()

        # Optional deterministic Ring-0 hardware shield executor
        self._shield = Ring0ShieldTorch(
            num_layers=self.num_layers,
            d_model=self.d_model,
            device=self.device,
            d_sym=self.config.d_sym_shield,
            k_lut=self.config.k_lut_shield,
            sym_head_layers=self.config.sym_head_layers_shield,
        )

        # Hook state & handles (removed cleanly by `detach()`)
        self._ctx: Optional[Dict[str, Any]] = None
        self._hook_handles: List[Any] = []
        self._attach_hooks()

    @classmethod
    def from_pretrained(
        cls,
        model_path: Union[str, Path],
        adapter_path: Optional[Union[str, Path]] = None,
        shield_path: Optional[Union[str, Path]] = None,
        config: Optional[RegisterLoRAConfig] = None,
        device: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "RegisterLoRATorch":
        """Load frozen HuggingFace causal LM offline, attach hooks, and optionally load adapter & shield."""
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        import os
        model_id = str(model_path)
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
        hf_cfg = AutoConfig.from_pretrained(model_id, local_files_only=offline)
        mtype = str(getattr(hf_cfg, "model_type", "")).lower()
        if "qwen3_5" in mtype:
            from transformers import Qwen3_5ForConditionalGeneration

            hf_model = Qwen3_5ForConditionalGeneration.from_pretrained(
                model_id, dtype=dtype, local_files_only=offline
            )
        else:
            hf_model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype, local_files_only=offline
            )
        hf_model.to(device)
        hf_model.eval()

        engine = cls(hf_model=hf_model, tokenizer=tok, config=config, device=device)
        if adapter_path is not None:
            engine.load_adapter(adapter_path)
        if shield_path is not None:
            engine.flash_shield(shield_path)
        return engine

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
    # Clean Removable PyTorch Hooks
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_hidden_arg(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[torch.Tensor, bool]:
        if len(args) > 0:
            return args[0], True
        return kwargs["hidden_states"], False

    @staticmethod
    def _replace_hidden_arg(
        args: Tuple[Any, ...], kwargs: Dict[str, Any], is_pos: bool, new_h: torch.Tensor
    ) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        if is_pos:
            return (new_h,) + args[1:], kwargs
        new_kw = dict(kwargs)
        new_kw["hidden_states"] = new_h
        return args, new_kw

    def _attach_hooks(self) -> None:
        self.detach()

        # 1. Pre-hook on layers[0]: capture x0_norm (already scaled by embedding_multiplier!) & x_l0_scaled
        def _pre_layer0(mod, args, kwargs):
            ctx = self._ctx
            if ctx is None:
                return None
            mode = ctx["mode"]
            if mode == "query_decode" and (not self._shield.enabled):
                return None
            x_emb, _ = self._extract_hidden_arg(args, kwargs)
            x0_norm = mod.input_layernorm(x_emb)
            ctx["x0_norm"] = x0_norm
            if mode in ("ingest", "query_prefill", "query_prefill_causal"):
                ctx["x_l0_scaled"] = unit_rms_l2_scale_torch(x0_norm)
            return None

        self._hook_handles.append(
            self._layers[0].register_forward_pre_hook(_pre_layer0, with_kwargs=True)
        )

        # 2. Pre-hook on layers[tap_layer]: capture x_tap_scaled; early-exit on ingest; inject readback on query!
        tap_l = self.tap_layer
        tap_key = f"L{tap_l}"

        def _pre_tap(mod, args, kwargs):
            ctx = self._ctx
            if ctx is None:
                return None
            mode = ctx["mode"]
            h_pre, is_pos = self._extract_hidden_arg(args, kwargs)

            if mode == "ingest":
                ctx["x_tap_scaled"] = unit_rms_l2_scale_torch(mod.input_layernorm(h_pre))
                raise _StopAfterPrefix()

            if mode == "query_prefill":
                x_tap_scaled = unit_rms_l2_scale_torch(mod.input_layernorm(h_pre))
                z_mem, dbg = self.adapter_module.build_query_readout(
                    ctx["sym_state"],
                    ctx["x_l0_scaled"],
                    x_tap_scaled,
                    prompt_mask=ctx.get("prompt_mask"),
                    return_debug=ctx.get("return_debug", False),
                )
                ctx["z_mem"] = z_mem
                ctx["query_debug"] = dbg
                z = z_mem
            elif mode == "query_prefill_causal":
                x_tap_scaled = unit_rms_l2_scale_torch(mod.input_layernorm(h_pre))
                z_mem, dbg = self.adapter_module.compute_query_readout_causal(
                    ctx["sym_state"],
                    ctx["x_l0_scaled"],
                    x_tap_scaled,
                    return_debug=ctx.get("return_debug", False),
                )
                ctx["z_mem"] = z_mem
                ctx["query_debug"] = dbg
                z = z_mem
            elif mode == "query_decode":
                z = ctx["z_mem"]
            else:
                return None

            if tap_key in self.adapter_module.compute_slots:
                z = self.adapter_module.compute_slots[tap_key](z)
            ctx["z_cur"] = z

            if (tap_key in self.adapter_module.readbacks) and (not self.adapter_module.ablate_zero_readback):
                delta = self.adapter_module.readbacks[tap_key](z, h_pre, h_pre.dtype)
                h_new = h_pre + delta
                return self._replace_hidden_arg(args, kwargs, is_pos, h_new)
            return None

        self._hook_handles.append(
            self._layers[tap_l].register_forward_pre_hook(_pre_tap, with_kwargs=True)
        )

        # 3. Pre-hooks on remaining readback layers l > tap_layer
        for l in self.readback_layers:
            if l == tap_l:
                continue
            l_key = f"L{l}"

            def _make_mid_hook(_l_key: str):
                def _pre_mid(mod, args, kwargs):
                    ctx = self._ctx
                    if ctx is None or ctx["mode"] not in ("query_prefill", "query_prefill_causal", "query_decode"):
                        return None
                    h_l, is_pos = self._extract_hidden_arg(args, kwargs)
                    z = ctx["z_cur"]
                    if _l_key in self.adapter_module.compute_slots:
                        z = self.adapter_module.compute_slots[_l_key](z)
                    ctx["z_cur"] = z
                    if (_l_key in self.adapter_module.readbacks) and (
                        not self.adapter_module.ablate_zero_readback
                    ):
                        delta = self.adapter_module.readbacks[_l_key](z, h_l, h_l.dtype)
                        return self._replace_hidden_arg(args, kwargs, is_pos, h_l + delta)
                    return None

                return _pre_mid

            self._hook_handles.append(
                self._layers[l].register_forward_pre_hook(_make_mid_hook(l_key), with_kwargs=True)
            )

        # 4. Forward-hook on text_model.norm: apply final_readback right before hf_model.lm_head (+ /logits_scaling)
        def _post_norm(mod, args, output):
            ctx = self._ctx
            if ctx is None or ctx["mode"] not in ("query_prefill", "query_prefill_causal", "query_decode"):
                return output
            x_norm = output
            if not self.adapter_module.ablate_zero_readback:
                x_norm = x_norm + self.adapter_module.final_readback(ctx["z_cur"], x_norm, x_norm.dtype)
            ctx["x_norm_out"] = x_norm
            return x_norm

        self._hook_handles.append(self.text_model.norm.register_forward_hook(_post_norm))

    def detach(self) -> None:
        """Remove all PyTorch hooks cleanly from the wrapped HuggingFace model."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        self._ctx = None

    # ------------------------------------------------------------------
    # Adapter, Checksum & Ring-0 Shield Management
    # ------------------------------------------------------------------

    def trainable_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.adapter_module.parameters())

    def base_weight_checksum(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(self.hf_model.named_parameters(), key=lambda x: x[0]):
            arr = v.detach().float().cpu().numpy()
            h.update(k.encode("utf-8"))
            h.update(str(arr.shape).encode("utf-8"))
            flat = arr.ravel()
            h.update(flat[:64].tobytes())
            h.update(flat[-64:].tobytes())
            h.update(np.array([float(flat.sum(dtype=np.float64))], dtype=np.float64).tobytes())
        return h.hexdigest()

    def load_adapter(self, path: Union[str, Path]) -> Dict[str, str]:
        """Load any `register_lora_v4` / `v4.1` `.safetensors` checkpoint with exact key parity."""
        path = Path(path)
        state_dict: Dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="numpy") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                arr = np.ascontiguousarray(f.get_tensor(k), dtype=np.float32)
                state_dict[k] = torch.from_numpy(arr)
        missing, unexpected = self.adapter_module.load_state_dict(state_dict, strict=False)
        # Filter out non-persistent buffers (there should be zero missing trainable params!)
        if missing or unexpected:
            raise RuntimeError(
                f"Adapter checkpoint key mismatch for {path}: missing={missing}, unexpected={unexpected}"
            )
        self.adapter_module.to(device=self.device, dtype=torch.float32)
        self.adapter_module.eval()
        return meta

    def save_adapter(
        self, path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, np.ndarray] = {}
        for k, v in self.adapter_module.state_dict().items():
            tensors[k] = np.ascontiguousarray(v.detach().float().cpu().numpy(), dtype=np.float32)
        meta = {
            "sdk_version": "0.4.1",
            "backbone": self.spec.family,
            "d_model": str(self.d_model),
            "d_k": str(self.d_k),
            "tap_layer": str(self.tap_layer),
            "readback_layers": json.dumps(list(self.readback_layers)),
            "trainable_params": str(self.trainable_param_count()),
        }
        if metadata:
            for k, v in metadata.items():
                meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        save_file(tensors, str(path), metadata=meta)
        return path.stat().st_size

    def flash_shield(self, cartridge: Union[Cartridge, str, Path]) -> float:
        return self._shield.flash(cartridge)

    def clear_shield(self) -> float:
        return self._shield.clear()

    def make_shield_state(self) -> List[Any]:
        return self._shield.make_state()

    @torch.no_grad()
    def extract_layer0_normed_embeddings(self) -> np.ndarray:
        w = self.text_model.embed_tokens.weight
        if self.spec.embedding_multiplier != 1.0:
            w = w * self.spec.embedding_multiplier
        H = self._layers[0].input_layernorm(w).float().cpu().numpy()
        return np.ascontiguousarray(H, dtype=np.float32)

    def make_sym_state(self, batch_size: int = 1) -> SymState:
        return SymState.zeros(
            batch_size=batch_size,
            n_heads=self.n_heads,
            d_v=self.d_v,
            d_k=self.d_k,
            n_ch=self.n_ch,
            backend="torch",
            device=self.device,
        )

    def make_sym_cache(self, batch_size: int = 1) -> SymState:
        return self.make_sym_state(batch_size=batch_size)

    # ------------------------------------------------------------------
    # Zero-KV Streaming Inference API
    # ------------------------------------------------------------------

    def _as_ids_tensor(self, chunk_ids: Union[Sequence[int], torch.Tensor]) -> torch.Tensor:
        if isinstance(chunk_ids, torch.Tensor):
            t = chunk_ids.to(device=self.device, dtype=torch.long)
            return t.unsqueeze(0) if t.ndim == 1 else t
        return torch.tensor([list(chunk_ids)], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def ingest_chunk(
        self,
        chunk_ids: Union[Sequence[int], torch.Tensor],
        sym_state: Optional[SymState] = None,
        shield_state: Optional[List[Any]] = None,
        return_debug: bool = False,
    ):
        ids = self._as_ids_tensor(chunk_ids)
        B = int(ids.shape[0])
        if sym_state is None:
            sym_state = self.make_sym_state(batch_size=B)

        ctx: Dict[str, Any] = {
            "mode": "ingest",
            "x_l0_scaled": None,
            "x_tap_scaled": None,
            "x0_norm": None,
        }
        self._ctx = ctx
        try:
            try:
                _ = self.hf_model(input_ids=ids, use_cache=False)
            except _StopAfterPrefix:
                pass
        finally:
            self._ctx = None

        x_l0 = ctx["x_l0_scaled"]
        x_tap = ctx["x_tap_scaled"]
        if x_l0 is None or x_tap is None:
            raise RuntimeError("Hook capture failed during RegisterLoRATorch.ingest_chunk.")

        s_r0 = None
        if self._shield.enabled and (shield_state is not None) and (ctx["x0_norm"] is not None):
            s_r0 = self._shield.step_from_x0_norm(ctx["x0_norm"], shield_state=shield_state)

        next_state, _, dbg = self.adapter_module.update_sym_cache_from_features(
            sym_state, x_l0, x_tap, tok_mask=None, valid_mask=None, return_debug=return_debug
        )
        if return_debug:
            if s_r0 is not None and dbg is not None:
                dbg["shield_regs"] = self._shield.read_registers(s_r0)
            return next_state, dbg
        return next_state

    @torch.no_grad()
    def query_chunk_logits(
        self,
        chunk_ids: Union[Sequence[int], torch.Tensor],
        sym_state: Optional[SymState] = None,
        prompt_len: Optional[int] = None,
        shield_state: Optional[List[Any]] = None,
        return_shield_debug: bool = False,
    ):
        ids = self._as_ids_tensor(chunk_ids)
        B, T = ids.shape
        if sym_state is None:
            sym_state = self.make_sym_state(batch_size=B)

        prompt_mask = None
        if prompt_len is not None and prompt_len < T:
            prompt_mask = (torch.arange(T, device=self.device)[None, :] < int(prompt_len)).float()
            prompt_mask = prompt_mask.expand(B, T)

        ctx: Dict[str, Any] = {
            "mode": "query_prefill",
            "sym_state": sym_state,
            "prompt_mask": prompt_mask,
            "x_l0_scaled": None,
            "x0_norm": None,
            "z_mem": None,
            "z_cur": None,
            "x_norm_out": None,
        }
        self._ctx = ctx
        try:
            out = self.hf_model(input_ids=ids, use_cache=False)
        finally:
            self._ctx = None

        logits = out.logits
        s_r0 = None
        delta_sparse = None
        if self._shield.enabled:
            sc = shield_state if shield_state is not None else self._shield.make_state()
            s_r0 = self._shield.step_from_x0_norm(ctx["x0_norm"], shield_state=sc)
            logits, delta_sparse = self._shield.apply_readout(logits, s_r0, ctx["x_norm_out"])

        if return_shield_debug:
            return logits, {
                "s_r0": s_r0,
                "delta_sparse": delta_sparse,
                "shield_regs": self._shield.read_registers(s_r0) if s_r0 is not None else {},
            }
        return logits

    @torch.no_grad()
    def query_chunk_logits_causal(
        self,
        chunk_ids: Union[Sequence[int], torch.Tensor],
        sym_state: Optional[SymState] = None,
    ) -> torch.Tensor:
        """Strictly prefix-causal next-token logits with zero within-passage look-ahead."""
        ids = self._as_ids_tensor(chunk_ids)
        B = int(ids.shape[0])
        if sym_state is None:
            sym_state = self.make_sym_state(batch_size=B)

        ctx: Dict[str, Any] = {
            "mode": "query_prefill_causal",
            "sym_state": sym_state,
            "x_l0_scaled": None,
            "x0_norm": None,
            "z_mem": None,
            "z_cur": None,
            "x_norm_out": None,
        }
        self._ctx = ctx
        try:
            out = self.hf_model(input_ids=ids, use_cache=False)
        finally:
            self._ctx = None
        return out.logits

    def __call__(self, input_ids: torch.Tensor, sym_state: Optional[SymState] = None) -> torch.Tensor:
        return self.query_chunk_logits(input_ids, sym_state=sym_state)

    @torch.no_grad()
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

        sc = (
            shield_state
            if shield_state is not None
            else (self._shield.make_state() if self._shield.enabled else None)
        )
        ids = self._as_ids_tensor(prompt_ids)

        # Prefill step (step == 0): computes and caches z_mem once!
        ctx: Dict[str, Any] = {
            "mode": "query_prefill",
            "sym_state": sym_state,
            "prompt_mask": None,
            "x_l0_scaled": None,
            "x0_norm": None,
            "z_mem": None,
            "z_cur": None,
            "x_norm_out": None,
        }
        self._ctx = ctx
        try:
            out = self.hf_model(input_ids=ids, use_cache=True)
        finally:
            self._ctx = None

        z_mem = ctx["z_mem"]
        pkv = out.past_key_values
        logits = out.logits[:, -1:, :]
        if self._shield.enabled:
            s_r0 = self._shield.step_from_x0_norm(ctx["x0_norm"], shield_state=sc)
            logits, _ = self._shield.apply_readout(logits, s_r0[:, -1:, :], ctx["x_norm_out"][:, -1:, :])
        next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)  # [1, 1]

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

            dctx: Dict[str, Any] = {
                "mode": "query_decode",
                "z_mem": z_mem,
                "z_cur": None,
                "x0_norm": None,
                "x_norm_out": None,
            }
            self._ctx = dctx
            try:
                out_step = self.hf_model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
            finally:
                self._ctx = None

            pkv = out_step.past_key_values
            logits = out_step.logits[:, -1:, :]
            if self._shield.enabled:
                s_step = self._shield.step_from_x0_norm(dctx["x0_norm"], shield_state=sc)
                logits, _ = self._shield.apply_readout(logits, s_step, dctx["x_norm_out"])
            next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

        del pkv
        text = self.tok.decode(out_ids, skip_special_tokens=False) if self.tok else ""
        return text, out_ids, truncated

    def unload(self) -> None:
        """Detach hooks and release MPS/CPU caches."""
        self.detach()
        self.clear_shield()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()
