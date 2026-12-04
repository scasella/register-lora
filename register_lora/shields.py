"""Ring-0 Deterministic Shield Bridge (`register_lora/shields.py`).

Cleanly bridges `splitbus`'s closed-form `ShieldCompiler`, `Cartridge`, `CircuitBuilder`, and
`LagrangeCompiler` into the unified `register-lora` SDK so learned `16.04 KB` Zero-KV working
memory (`RegisterLoRAMLX` / `RegisterLoRATorch`) and `< 128 KB` deterministic Ring-0 hardware
guardrails compose in a single `flash_shield(...)` call with exact `0.000000` untainted interference.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


def _ensure_splitbus_importable() -> None:
    return None


from register_lora._splitbus.cartridge import (  # noqa: E402
    Cartridge,
    CircuitBuilder,
    LagrangeCompiler,
)
from register_lora._splitbus.compiler import ShieldCompiler  # noqa: E402


# ==============================================================================
# MLX Ring-0 Shield Executor (Executes Compiled Cartridges After Learned ReadBacks)
# ==============================================================================


def _parallel_affine_scan_mlx(a, c, h_init):
    import mlx.core as mx

    _, T, _ = a.shape
    if T == 1:
        h = a * h_init + c
        return h, h
    aa, cc = a, c
    stride = 1
    while stride < T:
        a_prev = aa[:, :-stride, :]
        c_prev = cc[:, :-stride, :]
        a_curr = aa[:, stride:, :]
        c_curr = cc[:, stride:, :]
        aa = mx.concatenate([aa[:, :stride, :], a_curr * a_prev], axis=1)
        cc = mx.concatenate([cc[:, :stride, :], a_curr * c_prev + c_curr], axis=1)
        stride <<= 1
    h = aa * h_init + cc
    return h, h[:, -1:, :]


class Ring0ShieldMLX:
    """Lightweight float32 Ring-0 Cartridge executor attached to `RegisterLoRAMLX`."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        d_sym: int = 32,
        k_lut: int = 48,
        sym_head_layers: Tuple[int, ...] = (0, 1, 2),
    ):
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.d_sym = int(d_sym)
        self.k_lut = int(k_lut)
        self.sym_head_layers = tuple(sorted(sym_head_layers))
        self._head_layer_to_slot = {l: 1 + idx for idx, l in enumerate(self.sym_head_layers)}
        self.clear()

    def clear(self) -> float:
        t0 = time.perf_counter()
        self.enabled = False
        self.active_cartridge: Optional[Cartridge] = None
        self.active_name: Optional[str] = None
        self.reg_names: Dict[str, int] = {}
        self._tap_active = False
        self._M_det = 0
        self._heads: Dict[int, Dict[str, Any]] = {}
        self._slots: Dict[int, Dict[str, Any]] = {}
        self._bridge_active = False
        self._n_rules = 0
        self._n_ctx = 0
        return (time.perf_counter() - t0) * 1000.0

    def make_state(self) -> List[Any]:
        return [None] * (1 + len(self.sym_head_layers))

    def flash(self, cartridge: Union[Cartridge, str, Path]) -> float:
        import mlx.core as mx

        t0 = time.perf_counter()
        if isinstance(cartridge, (str, Path)):
            cartridge = Cartridge.load(cartridge)
        if cartridge.d_sym_used > self.d_sym:
            raise ValueError(
                f"Cartridge '{cartridge.name}' needs {cartridge.d_sym_used} regs > d_sym={self.d_sym}"
            )
        if cartridge.W_det.shape[0] > 0 and cartridge.W_det.shape[1] != self.d_model:
            raise ValueError(
                f"Cartridge '{cartridge.name}' W_det dim={cartridge.W_det.shape[1]} != d_model={self.d_model}"
            )
        for l in cartridge.sym_heads:
            if l not in self._head_layer_to_slot:
                raise ValueError(
                    f"Cartridge requires SymDeltaHead at L{l}; available={self.sym_head_layers}"
                )

        self.clear()
        evals: List[Any] = []

        # 1. LexicalTap
        M = cartridge.W_det.shape[0]
        C = cartridge.W_conv.shape[0]
        K = cartridge.tap_W_gate.shape[0]
        if M > 0 and C > 0 and K > 0:
            self._M_det = M
            self._W_det = mx.array(cartridge.W_det.T, dtype=mx.float32)
            self._b_det = mx.array(cartridge.b_det, dtype=mx.float32)
            self._det_lo = mx.array(cartridge.det_lo, dtype=mx.float32)
            span = np.maximum(cartridge.det_hi - cartridge.det_lo, 1e-6).astype(np.float32)
            self._det_inv_span = mx.array(1.0 / span, dtype=mx.float32)
            self._det_is_bool = mx.array(cartridge.det_is_bool, dtype=mx.float32)
            self._W_conv_flat = mx.array(cartridge.W_conv.reshape(C, 4 * M).T, dtype=mx.float32)
            self._b_conv = mx.array(cartridge.b_conv, dtype=mx.float32)
            self._tap_W_gate_T = mx.array(cartridge.tap_W_gate.T, dtype=mx.float32)
            self._tap_b_gate = mx.array(cartridge.tap_b_gate, dtype=mx.float32)
            self._tap_W_up_T = mx.array(cartridge.tap_W_up.T, dtype=mx.float32)
            self._tap_b_up = mx.array(cartridge.tap_b_up, dtype=mx.float32)
            W_down_pad = np.zeros((self.d_sym, K), dtype=np.float32)
            W_down_pad[: cartridge.d_sym_used, :] = cartridge.tap_W_down
            self._tap_W_down_T = mx.array(W_down_pad.T, dtype=mx.float32)
            self._tap_clip_gate = mx.array(cartridge.tap_clip_gate, dtype=mx.float32)
            self._tap_active = True
            evals.extend(
                [
                    self._W_det, self._b_det, self._det_lo, self._det_inv_span, self._det_is_bool,
                    self._W_conv_flat, self._b_conv, self._tap_W_gate_T, self._tap_b_gate,
                    self._tap_W_up_T, self._tap_b_up, self._tap_W_down_T, self._tap_clip_gate,
                ]
            )

        # 2. SymDeltaHeads
        for l, hd in cartridge.sym_heads.items():
            H = hd["W_g"].shape[0]
            if H == 0:
                continue
            W_all = np.zeros((4 * H, self.d_sym), dtype=np.float32)
            W_all[0:H, : cartridge.d_sym_used] = hd["W_g"]
            W_all[H : 2 * H, : cartridge.d_sym_used] = hd["W_beta"]
            W_all[2 * H : 3 * H, : cartridge.d_sym_used] = hd["W_v"]
            W_all[3 * H : 4 * H, : cartridge.d_sym_used] = hd["W_u"]
            b_all = np.concatenate([hd["b_g"], hd["b_beta"], hd["b_v"], hd["b_u"]], axis=0).astype(np.float32)
            W_out = np.zeros((self.d_sym, H), dtype=np.float32)
            W_out[: cartridge.d_sym_used, :] = hd["W_out"]
            item = {
                "n_ch": H,
                "W_all_T": mx.array(W_all.T, dtype=mx.float32),
                "b_all": mx.array(b_all, dtype=mx.float32),
                "W_out_T": mx.array(W_out.T, dtype=mx.float32),
            }
            self._heads[int(l)] = item
            evals.extend([item["W_all_T"], item["b_all"], item["W_out_T"]])

        # 3. FPGASlots
        for l, sd in cartridge.fpga_slots.items():
            K_l = sd["W_gate"].shape[0]
            if K_l == 0:
                continue
            if K_l > self.k_lut:
                raise ValueError(f"FPGASlot L{l} overflow: {K_l} > k_lut={self.k_lut}")
            W_gu = np.zeros((2 * K_l, self.d_sym), dtype=np.float32)
            W_gu[0:K_l, : cartridge.d_sym_used] = sd["W_gate"]
            W_gu[K_l : 2 * K_l, : cartridge.d_sym_used] = sd["W_up"]
            b_gu = np.concatenate([sd["b_gate"], sd["b_up"]], axis=0).astype(np.float32)
            W_down = np.zeros((self.d_sym, K_l), dtype=np.float32)
            W_down[: cartridge.d_sym_used, :] = sd["W_down"]
            item = {
                "k_used": K_l,
                "W_gu_T": mx.array(W_gu.T, dtype=mx.float32),
                "b_gu": mx.array(b_gu, dtype=mx.float32),
                "W_down_T": mx.array(W_down.T, dtype=mx.float32),
            }
            self._slots[int(l)] = item
            evals.extend([item["W_gu_T"], item["b_gu"], item["W_down_T"]])

        # 4. ReadoutBridge
        R = cartridge.rule_target_ids.shape[0]
        if R > 0:
            self._n_rules = R
            self._n_ctx = cartridge.ctx_W.shape[0]
            if self._n_ctx > 0:
                self._ctx_W_T = mx.array(cartridge.ctx_W.T, dtype=mx.float32)
                self._ctx_b = mx.array(cartridge.ctx_b, dtype=mx.float32)
                self._ctx_scale = mx.array(cartridge.ctx_scale, dtype=mx.float32)
                evals.extend([self._ctx_W_T, self._ctx_b, self._ctx_scale])
            else:
                self._ctx_W_T = None
            cW = np.zeros((R, 4, self.d_sym), dtype=np.float32)
            cW[:, :, : cartridge.d_sym_used] = cartridge.rule_cond_W
            self._cond_W_T = mx.array(cW.reshape(R * 4, self.d_sym).T, dtype=mx.float32)
            self._cond_b = mx.array(cartridge.rule_cond_b, dtype=mx.float32)
            self._cond_kind = mx.array(cartridge.rule_cond_kind, dtype=mx.int32)
            ci = cartridge.rule_ctx_idx.astype(np.int32)
            self._ctx_has_0 = mx.array(ci[:, 0] >= 0, dtype=mx.bool_)
            self._ctx_has_1 = mx.array(ci[:, 1] >= 0, dtype=mx.bool_)
            self._ctx_idx_0 = mx.array(np.maximum(ci[:, 0], 0), dtype=mx.int32)
            self._ctx_idx_1 = mx.array(np.maximum(ci[:, 1], 0), dtype=mx.int32)
            orr = cartridge.rule_ctx_or_reg.astype(np.int32)
            self._has_or_0 = mx.array(orr[:, 0] >= 0, dtype=mx.bool_)
            self._has_or_1 = mx.array(orr[:, 1] >= 0, dtype=mx.bool_)
            self._or_reg_0 = mx.array(np.maximum(orr[:, 0], 0), dtype=mx.int32)
            self._or_reg_1 = mx.array(np.maximum(orr[:, 1], 0), dtype=mx.int32)
            self._target_ids = mx.array(cartridge.rule_target_ids, dtype=mx.int32)
            self._deltas = mx.array(cartridge.rule_deltas, dtype=mx.float32)
            self._bridge_active = True
            evals.extend(
                [
                    self._cond_W_T, self._cond_b, self._cond_kind,
                    self._ctx_has_0, self._ctx_has_1, self._ctx_idx_0, self._ctx_idx_1,
                    self._has_or_0, self._has_or_1, self._or_reg_0, self._or_reg_1,
                    self._target_ids, self._deltas,
                ]
            )

        if evals:
            mx.eval(*evals)
        self.active_cartridge = cartridge
        self.active_name = cartridge.name
        self.reg_names = dict(cartridge.reg_names)
        self.enabled = True
        return (time.perf_counter() - t0) * 1000.0

    def step_from_x0_norm(self, x0_norm, shield_state: Optional[List[Any]] = None):
        import mlx.core as mx

        B, T, _ = x0_norm.shape
        s_sym = mx.zeros((B, T, self.d_sym), dtype=mx.float32)
        if not self.enabled:
            return s_sym

        if self._tap_active:
            z = x0_norm.astype(mx.float32) @ self._W_det + self._b_det
            z_bool = mx.clip((z - self._det_lo) * self._det_inv_span, 0.0, 1.0)
            det = mx.where(self._det_is_bool > 0.5, z_bool, z)
            if shield_state is not None and shield_state[0] is not None:
                hist = shield_state[0]
            else:
                hist = mx.zeros((B, 3, self._M_det), dtype=mx.float32)
            padded = mx.concatenate([hist, det], axis=1)
            if shield_state is not None:
                shield_state[0] = padded[:, -3:, :]
            win = mx.concatenate(
                [padded[:, 0:T, :], padded[:, 1 : T + 1, :], padded[:, 2 : T + 2, :], padded[:, 3 : T + 3, :]],
                axis=-1,
            )
            c = win @ self._W_conv_flat + self._b_conv
            g_raw = c @ self._tap_W_gate_T + self._tap_b_gate
            g = mx.where(self._tap_clip_gate > 0.5, mx.clip(g_raw, 0.0, 1.0), mx.maximum(g_raw, 0.0))
            u = c @ self._tap_W_up_T + self._tap_b_up
            s_sym = s_sym + (g * u) @ self._tap_W_down_T

        max_l = max(
            [self.num_layers]
            + [l + 1 for l in self._heads]
            + [l + 1 for l in self._slots]
        )
        for l in range(max_l):
            if l in self._heads:
                hd = self._heads[l]
                H = hd["n_ch"]
                slot = self._head_layer_to_slot[l]
                proj = s_sym @ hd["W_all_T"] + hd["b_all"]
                g = mx.clip(proj[..., 0:H], 0.0, 1.0)
                beta = mx.clip(proj[..., H : 2 * H], 0.0, 2.0)
                v = proj[..., 2 * H : 3 * H]
                u = proj[..., 3 * H : 4 * H]
                a = g - beta
                c_vec = beta * v + u
                if shield_state is not None and shield_state[slot] is not None:
                    h_init = shield_state[slot]
                else:
                    h_init = mx.zeros((B, 1, H), dtype=mx.float32)
                h, h_last = _parallel_affine_scan_mlx(a, c_vec, h_init)
                if shield_state is not None:
                    shield_state[slot] = h_last
                s_sym = s_sym + h @ hd["W_out_T"]
            if l in self._slots:
                sl = self._slots[l]
                K_l = sl["k_used"]
                gu = s_sym @ sl["W_gu_T"] + sl["b_gu"]
                s_sym = s_sym + (mx.maximum(gu[..., :K_l], 0.0) * gu[..., K_l:]) @ sl["W_down_T"]
        return s_sym

    def apply_readout(self, logits, s_sym, x_sem_norm):
        import mlx.core as mx

        if (not self.enabled) or (not self._bridge_active):
            return logits, None
        B, T, _ = s_sym.shape
        R = self._n_rules
        raw = (s_sym @ self._cond_W_T).reshape(B, T, R, 4) + self._cond_b
        c_step = mx.clip(raw, 0.0, 1.0)
        c_hat = mx.clip(1.5 - 2.0 * mx.abs(raw), 0.0, 1.0)
        k = self._cond_kind[None, None, :, :]
        conds = mx.where(k == 0, 1.0, mx.where(k == 1, c_step, c_hat))
        gate = conds[..., 0] * conds[..., 1] * conds[..., 2] * conds[..., 3]

        if self._n_ctx > 0:
            ctx_raw = (x_sem_norm.astype(mx.float32) @ self._ctx_W_T + self._ctx_b) * self._ctx_scale
            ctx_vals = mx.clip(ctx_raw, 0.0, 1.0)
            g0 = mx.where(self._ctx_has_0, ctx_vals[:, :, self._ctx_idx_0], 1.0)
            r0 = mx.clip(s_sym[:, :, self._or_reg_0], 0.0, 1.0)
            g0 = mx.where(self._has_or_0, mx.clip(g0 + r0, 0.0, 1.0), g0)
            g1 = mx.where(self._ctx_has_1, ctx_vals[:, :, self._ctx_idx_1], 1.0)
            r1 = mx.clip(s_sym[:, :, self._or_reg_1], 0.0, 1.0)
            g1 = mx.where(self._has_or_1, mx.clip(g1 + r1, 0.0, 1.0), g1)
            gate = gate * g0 * g1

        dvals = gate * self._deltas[None, None, :]
        out = logits.at[:, :, self._target_ids].add(dvals.astype(logits.dtype))
        return out, dvals

    def read_registers(self, s_sym) -> Dict[str, float]:
        import mlx.core as mx

        if s_sym is None or not self.reg_names:
            return {}
        last = s_sym[0, -1, :]
        mx.eval(last)
        arr = np.asarray(last, dtype=np.float32)
        return {k: round(float(arr[idx]), 4) for k, idx in self.reg_names.items()}


# ==============================================================================
# PyTorch Ring-0 Shield Executor (Exact Mirror for `RegisterLoRATorch`)
# ==============================================================================


def _parallel_affine_scan_torch(a, c, h_init):
    import torch

    _, T, _ = a.shape
    if T == 1:
        h = a * h_init + c
        return h, h
    aa, cc = a, c
    stride = 1
    while stride < T:
        a_prev = aa[:, :-stride, :]
        c_prev = cc[:, :-stride, :]
        a_curr = aa[:, stride:, :]
        c_curr = cc[:, stride:, :]
        aa = torch.cat([aa[:, :stride, :], a_curr * a_prev], dim=1)
        cc = torch.cat([cc[:, :stride, :], a_curr * c_prev + c_curr], dim=1)
        stride <<= 1
    h = aa * h_init + cc
    return h, h[:, -1:, :]


class Ring0ShieldTorch:
    """Lightweight float32 Ring-0 Cartridge executor attached to `RegisterLoRATorch`."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        device: Any,
        d_sym: int = 32,
        k_lut: int = 48,
        sym_head_layers: Tuple[int, ...] = (0, 1, 2),
    ):
        import torch

        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.device = torch.device(device)
        self.d_sym = int(d_sym)
        self.k_lut = int(k_lut)
        self.sym_head_layers = tuple(sorted(sym_head_layers))
        self._head_layer_to_slot = {l: 1 + idx for idx, l in enumerate(self.sym_head_layers)}
        self.clear()

    def clear(self) -> float:
        t0 = time.perf_counter()
        self.enabled = False
        self.active_cartridge: Optional[Cartridge] = None
        self.active_name: Optional[str] = None
        self.reg_names: Dict[str, int] = {}
        self._tap_active = False
        self._M_det = 0
        self._heads: Dict[int, Dict[str, Any]] = {}
        self._slots: Dict[int, Dict[str, Any]] = {}
        self._bridge_active = False
        self._n_rules = 0
        self._n_ctx = 0
        return (time.perf_counter() - t0) * 1000.0

    def make_state(self) -> List[Any]:
        return [None] * (1 + len(self.sym_head_layers))

    def flash(self, cartridge: Union[Cartridge, str, Path]) -> float:
        import torch

        t0 = time.perf_counter()
        if isinstance(cartridge, (str, Path)):
            cartridge = Cartridge.load(cartridge)
        if cartridge.d_sym_used > self.d_sym:
            raise ValueError(
                f"Cartridge '{cartridge.name}' needs {cartridge.d_sym_used} regs > d_sym={self.d_sym}"
            )
        if cartridge.W_det.shape[0] > 0 and cartridge.W_det.shape[1] != self.d_model:
            raise ValueError(
                f"Cartridge '{cartridge.name}' W_det dim={cartridge.W_det.shape[1]} != d_model={self.d_model}"
            )
        for l in cartridge.sym_heads:
            if l not in self._head_layer_to_slot:
                raise ValueError(
                    f"Cartridge requires SymDeltaHead at L{l}; available={self.sym_head_layers}"
                )

        self.clear()
        tf = lambda arr: torch.from_numpy(np.ascontiguousarray(arr, np.float32)).to(self.device)
        tl = lambda arr: torch.from_numpy(np.ascontiguousarray(arr, np.int64)).to(self.device)
        tb = lambda arr: torch.from_numpy(np.ascontiguousarray(arr, np.bool_)).to(self.device)

        # 1. LexicalTap
        M = cartridge.W_det.shape[0]
        C = cartridge.W_conv.shape[0]
        K = cartridge.tap_W_gate.shape[0]
        if M > 0 and C > 0 and K > 0:
            self._M_det = M
            self._W_det = tf(cartridge.W_det.T)
            self._b_det = tf(cartridge.b_det)
            self._det_lo = tf(cartridge.det_lo)
            span = np.maximum(cartridge.det_hi - cartridge.det_lo, 1e-6).astype(np.float32)
            self._det_inv_span = tf(1.0 / span)
            self._det_is_bool = tf(cartridge.det_is_bool)
            self._W_conv_flat = tf(cartridge.W_conv.reshape(C, 4 * M).T)
            self._b_conv = tf(cartridge.b_conv)
            self._tap_W_gate_T = tf(cartridge.tap_W_gate.T)
            self._tap_b_gate = tf(cartridge.tap_b_gate)
            self._tap_W_up_T = tf(cartridge.tap_W_up.T)
            self._tap_b_up = tf(cartridge.tap_b_up)
            W_down_pad = np.zeros((self.d_sym, K), dtype=np.float32)
            W_down_pad[: cartridge.d_sym_used, :] = cartridge.tap_W_down
            self._tap_W_down_T = tf(W_down_pad.T)
            self._tap_clip_gate = tf(cartridge.tap_clip_gate)
            self._tap_active = True

        # 2. SymDeltaHeads
        for l, hd in cartridge.sym_heads.items():
            H = hd["W_g"].shape[0]
            if H == 0:
                continue
            W_all = np.zeros((4 * H, self.d_sym), dtype=np.float32)
            W_all[0:H, : cartridge.d_sym_used] = hd["W_g"]
            W_all[H : 2 * H, : cartridge.d_sym_used] = hd["W_beta"]
            W_all[2 * H : 3 * H, : cartridge.d_sym_used] = hd["W_v"]
            W_all[3 * H : 4 * H, : cartridge.d_sym_used] = hd["W_u"]
            b_all = np.concatenate([hd["b_g"], hd["b_beta"], hd["b_v"], hd["b_u"]], axis=0).astype(np.float32)
            W_out = np.zeros((self.d_sym, H), dtype=np.float32)
            W_out[: cartridge.d_sym_used, :] = hd["W_out"]
            self._heads[int(l)] = {
                "n_ch": H,
                "W_all_T": tf(W_all.T),
                "b_all": tf(b_all),
                "W_out_T": tf(W_out.T),
            }

        # 3. FPGASlots
        for l, sd in cartridge.fpga_slots.items():
            K_l = sd["W_gate"].shape[0]
            if K_l == 0:
                continue
            if K_l > self.k_lut:
                raise ValueError(f"FPGASlot L{l} overflow: {K_l} > k_lut={self.k_lut}")
            W_gu = np.zeros((2 * K_l, self.d_sym), dtype=np.float32)
            W_gu[0:K_l, : cartridge.d_sym_used] = sd["W_gate"]
            W_gu[K_l : 2 * K_l, : cartridge.d_sym_used] = sd["W_up"]
            b_gu = np.concatenate([sd["b_gate"], sd["b_up"]], axis=0).astype(np.float32)
            W_down = np.zeros((self.d_sym, K_l), dtype=np.float32)
            W_down[: cartridge.d_sym_used, :] = sd["W_down"]
            self._slots[int(l)] = {
                "k_used": K_l,
                "W_gu_T": tf(W_gu.T),
                "b_gu": tf(b_gu),
                "W_down_T": tf(W_down.T),
            }

        # 4. ReadoutBridge
        R = cartridge.rule_target_ids.shape[0]
        if R > 0:
            self._n_rules = R
            self._n_ctx = cartridge.ctx_W.shape[0]
            if self._n_ctx > 0:
                self._ctx_W_T = tf(cartridge.ctx_W.T)
                self._ctx_b = tf(cartridge.ctx_b)
                self._ctx_scale = tf(cartridge.ctx_scale)
            else:
                self._ctx_W_T = None
            cW = np.zeros((R, 4, self.d_sym), dtype=np.float32)
            cW[:, :, : cartridge.d_sym_used] = cartridge.rule_cond_W
            self._cond_W_T = tf(cW.reshape(R * 4, self.d_sym).T)
            self._cond_b = tf(cartridge.rule_cond_b)
            self._cond_kind = tl(cartridge.rule_cond_kind)
            ci = cartridge.rule_ctx_idx.astype(np.int64)
            self._ctx_has_0 = tb(ci[:, 0] >= 0)
            self._ctx_has_1 = tb(ci[:, 1] >= 0)
            self._ctx_idx_0 = tl(np.maximum(ci[:, 0], 0))
            self._ctx_idx_1 = tl(np.maximum(ci[:, 1], 0))
            orr = cartridge.rule_ctx_or_reg.astype(np.int64)
            self._has_or_0 = tb(orr[:, 0] >= 0)
            self._has_or_1 = tb(orr[:, 1] >= 0)
            self._or_reg_0 = tl(np.maximum(orr[:, 0], 0))
            self._or_reg_1 = tl(np.maximum(orr[:, 1], 0))
            self._target_ids = tl(cartridge.rule_target_ids)
            self._deltas = tf(cartridge.rule_deltas)
            self._bridge_active = True

        self.active_cartridge = cartridge
        self.active_name = cartridge.name
        self.reg_names = dict(cartridge.reg_names)
        self.enabled = True
        return (time.perf_counter() - t0) * 1000.0

    def step_from_x0_norm(self, x0_norm, shield_state: Optional[List[Any]] = None):
        import torch

        B, T, _ = x0_norm.shape
        s_sym = torch.zeros((B, T, self.d_sym), dtype=torch.float32, device=x0_norm.device)
        if not self.enabled:
            return s_sym

        if self._tap_active:
            z = x0_norm.float() @ self._W_det + self._b_det
            z_bool = torch.clamp((z - self._det_lo) * self._det_inv_span, 0.0, 1.0)
            det = torch.where(self._det_is_bool > 0.5, z_bool, z)
            if shield_state is not None and shield_state[0] is not None:
                hist = shield_state[0]
            else:
                hist = torch.zeros((B, 3, self._M_det), dtype=torch.float32, device=x0_norm.device)
            padded = torch.cat([hist, det], dim=1)
            if shield_state is not None:
                shield_state[0] = padded[:, -3:, :].detach()
            win = torch.cat(
                [padded[:, 0:T, :], padded[:, 1 : T + 1, :], padded[:, 2 : T + 2, :], padded[:, 3 : T + 3, :]],
                dim=-1,
            )
            c = win @ self._W_conv_flat + self._b_conv
            g_raw = c @ self._tap_W_gate_T + self._tap_b_gate
            g = torch.where(self._tap_clip_gate > 0.5, torch.clamp(g_raw, 0.0, 1.0), torch.relu(g_raw))
            u = c @ self._tap_W_up_T + self._tap_b_up
            s_sym = s_sym + (g * u) @ self._tap_W_down_T

        max_l = max(
            [self.num_layers]
            + [l + 1 for l in self._heads]
            + [l + 1 for l in self._slots]
        )
        for l in range(max_l):
            if l in self._heads:
                hd = self._heads[l]
                H = hd["n_ch"]
                slot = self._head_layer_to_slot[l]
                proj = s_sym @ hd["W_all_T"] + hd["b_all"]
                g = torch.clamp(proj[..., 0:H], 0.0, 1.0)
                beta = torch.clamp(proj[..., H : 2 * H], 0.0, 2.0)
                v = proj[..., 2 * H : 3 * H]
                u = proj[..., 3 * H : 4 * H]
                a = g - beta
                c_vec = beta * v + u
                if shield_state is not None and shield_state[slot] is not None:
                    h_init = shield_state[slot]
                else:
                    h_init = torch.zeros((B, 1, H), dtype=torch.float32, device=x0_norm.device)
                h, h_last = _parallel_affine_scan_torch(a, c_vec, h_init)
                if shield_state is not None:
                    shield_state[slot] = h_last.detach()
                s_sym = s_sym + h @ hd["W_out_T"]
            if l in self._slots:
                sl = self._slots[l]
                K_l = sl["k_used"]
                gu = s_sym @ sl["W_gu_T"] + sl["b_gu"]
                s_sym = s_sym + (torch.relu(gu[..., :K_l]) * gu[..., K_l:]) @ sl["W_down_T"]
        return s_sym

    def apply_readout(self, logits, s_sym, x_sem_norm):
        import torch

        if (not self.enabled) or (not self._bridge_active):
            return logits, None
        B, T, _ = s_sym.shape
        R = self._n_rules
        raw = (s_sym @ self._cond_W_T).reshape(B, T, R, 4) + self._cond_b
        c_step = torch.clamp(raw, 0.0, 1.0)
        c_hat = torch.clamp(1.5 - 2.0 * torch.abs(raw), 0.0, 1.0)
        k = self._cond_kind[None, None, :, :]
        ones = torch.ones_like(raw)
        conds = torch.where(k == 0, ones, torch.where(k == 1, c_step, c_hat))
        gate = conds[..., 0] * conds[..., 1] * conds[..., 2] * conds[..., 3]

        if self._n_ctx > 0:
            ctx_raw = (x_sem_norm.float() @ self._ctx_W_T + self._ctx_b) * self._ctx_scale
            ctx_vals = torch.clamp(ctx_raw, 0.0, 1.0)
            ones_g = torch.ones_like(gate)
            g0 = torch.where(self._ctx_has_0, ctx_vals[:, :, self._ctx_idx_0], ones_g)
            r0 = torch.clamp(s_sym[:, :, self._or_reg_0], 0.0, 1.0)
            g0 = torch.where(self._has_or_0, torch.clamp(g0 + r0, 0.0, 1.0), g0)
            g1 = torch.where(self._ctx_has_1, ctx_vals[:, :, self._ctx_idx_1], ones_g)
            r1 = torch.clamp(s_sym[:, :, self._or_reg_1], 0.0, 1.0)
            g1 = torch.where(self._has_or_1, torch.clamp(g1 + r1, 0.0, 1.0), g1)
            gate = gate * g0 * g1

        dvals = gate * self._deltas[None, None, :]
        out = logits.clone()
        out.index_add_(-1, self._target_ids, dvals.to(logits.dtype))
        return out, dvals

    def read_registers(self, s_sym) -> Dict[str, float]:
        if s_sym is None or not self.reg_names:
            return {}
        arr = s_sym[0, -1, :].detach().float().cpu().numpy()
        return {k: round(float(arr[idx]), 4) for k, idx in self.reg_names.items()}


__all__ = [
    "Cartridge",
    "CircuitBuilder",
    "LagrangeCompiler",
    "ShieldCompiler",
    "Ring0ShieldMLX",
    "Ring0ShieldTorch",
]
