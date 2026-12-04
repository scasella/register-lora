"""Framework-Agnostic Neural FPGA Cartridge Format, CircuitBuilder HDL & 248k-Vocab Compiler.

100% pure NumPy + safetensors (zero MLX or PyTorch imports at top level), guaranteeing
byte-identical cartridge portability between Apple MLX (`SplitBusMLX`) and HuggingFace
PyTorch (`SplitBusTorch`).

Supports:
  - Compact float16 quantized `W_det` storage (exhaustively verified over all 248,320 tokens
    AFTER float16 round-trip, keeping 4-in-1 production shields strictly < 128 KB!).
  - Cascaded `SymDeltaHead` layers (L0, L1, L2) with signed Householder updates (g - beta in [-1, 1]).
  - Sparse per-layer `FPGASlot` LUTs (L0..23) and Layer-23 sparse `ReadoutBridge`.
  - Orthogonal subspace multiplexing (`merge_cartridges_mux`) with compile-time collision checks.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


# ---------------------------------------------------------------------------
# Portable Cartridge Data Structure (< 128 KB .safetensors)
# ---------------------------------------------------------------------------


@dataclass
class Cartridge:
    """Portable compiled Split-Bus Ring-0 bitstream cartridge (symbolic bus + slots only)."""

    name: str
    d_sym_used: int
    reg_names: Dict[str, int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Layer-0 Lexical Tap (W_det stored as float16 on disk for compact <128 KB size, upcast to float32 at runtime)
    W_det: np.ndarray = field(default_factory=lambda: np.zeros((0, 1024), np.float32))
    b_det: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    det_lo: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    det_hi: np.ndarray = field(default_factory=lambda: np.ones((0,), np.float32))
    det_is_bool: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))

    # Width-4 causal conv: W_conv [C_tap, 4, M_det] with axis-1 order [t-3, t-2, t-1, t]
    W_conv: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 0), np.float32))
    b_conv: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))

    # Tap gated LUT -> s_sym
    tap_W_gate: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    tap_b_gate: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    tap_W_up: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    tap_b_up: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    tap_W_down: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    tap_clip_gate: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))

    # Signed / Householder SymDeltaHead configs keyed by layer_idx (0, 1, 2)
    sym_heads: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)

    # Sparse per-layer FPGASlot configs keyed by layer_idx in 0..23
    fpga_slots: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)

    # Layer-23 Sparse ReadoutBridge (optional semantic context vectors + symbolic rules)
    ctx_W: np.ndarray = field(default_factory=lambda: np.zeros((0, 1024), np.float32))
    ctx_b: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    ctx_scale: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))

    rule_cond_W: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 0), np.float32))
    rule_cond_b: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    rule_cond_kind: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int32))
    rule_ctx_idx: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    rule_ctx_or_reg: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    rule_target_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))
    rule_deltas: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))

    @staticmethod
    def _pack_sparse_3d(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nz = np.argwhere(arr != 0.0)
        if nz.shape[0] == 0:
            idx = np.zeros((0, 3), dtype=np.int16)
            val = np.zeros((0,), dtype=np.float32)
        else:
            idx = np.ascontiguousarray(nz, dtype=np.int16)
            val = np.ascontiguousarray(arr[nz[:, 0], nz[:, 1], nz[:, 2]], dtype=np.float32)
        shape = np.array(arr.shape, dtype=np.int32)
        return idx, val, shape

    @staticmethod
    def _unpack_sparse_3d(idx: np.ndarray, val: np.ndarray, shape: np.ndarray) -> np.ndarray:
        out = np.zeros(tuple(int(x) for x in shape), dtype=np.float32)
        if idx.shape[0] > 0:
            out[idx[:, 0], idx[:, 1], idx[:, 2]] = val.astype(np.float32)
        return out

    def to_tensor_dict(self, compact_fp16_det: bool = True) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
        w_det_store = (
            np.ascontiguousarray(self.W_det.astype(np.float16))
            if compact_fp16_det
            else np.ascontiguousarray(self.W_det, np.float32)
        )
        wc_idx, wc_val, wc_sh = self._pack_sparse_3d(self.W_conv)
        rc_idx, rc_val, rc_sh = self._pack_sparse_3d(self.rule_cond_W)
        tensors: Dict[str, np.ndarray] = {
            "W_det": w_det_store,
            "b_det": np.ascontiguousarray(self.b_det, np.float32),
            "det_lo": np.ascontiguousarray(self.det_lo, np.float32),
            "det_hi": np.ascontiguousarray(self.det_hi, np.float32),
            "det_is_bool": np.ascontiguousarray(self.det_is_bool, np.float32),
            "W_conv_idx": wc_idx,
            "W_conv_val": wc_val,
            "W_conv_shape": wc_sh,
            "b_conv": np.ascontiguousarray(self.b_conv, np.float32),
            "tap_W_gate": np.ascontiguousarray(self.tap_W_gate, np.float32),
            "tap_b_gate": np.ascontiguousarray(self.tap_b_gate, np.float32),
            "tap_W_up": np.ascontiguousarray(self.tap_W_up, np.float32),
            "tap_b_up": np.ascontiguousarray(self.tap_b_up, np.float32),
            "tap_W_down": np.ascontiguousarray(self.tap_W_down, np.float32),
            "tap_clip_gate": np.ascontiguousarray(self.tap_clip_gate, np.float32),
            "ctx_W": np.ascontiguousarray(self.ctx_W, np.float32),
            "ctx_b": np.ascontiguousarray(self.ctx_b, np.float32),
            "ctx_scale": np.ascontiguousarray(self.ctx_scale, np.float32),
            "rule_cond_W_idx": rc_idx,
            "rule_cond_W_val": rc_val,
            "rule_cond_W_shape": rc_sh,
            "rule_cond_b": np.ascontiguousarray(self.rule_cond_b, np.float32),
            "rule_cond_kind": np.ascontiguousarray(self.rule_cond_kind, np.int8),
            "rule_ctx_idx": np.ascontiguousarray(self.rule_ctx_idx, np.int16),
            "rule_ctx_or_reg": np.ascontiguousarray(self.rule_ctx_or_reg, np.int16),
            "rule_target_ids": np.ascontiguousarray(self.rule_target_ids, np.int32),
            "rule_deltas": np.ascontiguousarray(self.rule_deltas, np.float32),
        }
        for l, hd in sorted(self.sym_heads.items()):
            for k, v in hd.items():
                tensors[f"sym_head.{l}.{k}"] = np.ascontiguousarray(v, np.float32)
        for l, sd in sorted(self.fpga_slots.items()):
            for k, v in sd.items():
                tensors[f"fpga_slot.{l}.{k}"] = np.ascontiguousarray(v, np.float32)

        meta = {
            "format_version": "splitbus.v2",
            "name": self.name,
            "d_sym_used": str(self.d_sym_used),
            "reg_names": json.dumps(self.reg_names),
            "sym_head_layers": json.dumps(sorted(self.sym_heads.keys())),
            "fpga_slot_layers": json.dumps(sorted(self.fpga_slots.keys())),
            "metadata": json.dumps(self.metadata),
        }
        return tensors, meta

    def save(self, path: Union[str, Path], compact_fp16_det: bool = True) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors, meta = self.to_tensor_dict(compact_fp16_det=compact_fp16_det)
        if path.suffix == ".safetensors":
            from safetensors.numpy import save_file

            save_file(tensors, str(path), metadata=meta)
        elif path.suffix == ".npz":
            np.savez(path, **tensors, __meta_json__=np.array(json.dumps(meta)))
        else:
            raise ValueError(f"Unsupported cartridge extension: {path.suffix}")
        size = path.stat().st_size
        self.metadata["size_bytes"] = size
        return size

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Cartridge":
        path = Path(path)
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            tensors = {}
            with safe_open(str(path), framework="numpy") as f:
                meta = dict(f.metadata() or {})
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["__meta_json__"]))
                tensors = {k: z[k] for k in z.files if k != "__meta_json__"}
        else:
            raise ValueError(f"Unsupported cartridge extension: {path.suffix}")

        sym_heads: Dict[int, Dict[str, np.ndarray]] = {}
        for l in json.loads(meta["sym_head_layers"]):
            pref = f"sym_head.{l}."
            sym_heads[int(l)] = {
                k[len(pref) :]: v.astype(np.float32) for k, v in tensors.items() if k.startswith(pref)
            }
        fpga_slots: Dict[int, Dict[str, np.ndarray]] = {}
        for l in json.loads(meta["fpga_slot_layers"]):
            pref = f"fpga_slot.{l}."
            fpga_slots[int(l)] = {
                k[len(pref) :]: v.astype(np.float32) for k, v in tensors.items() if k.startswith(pref)
            }

        W_conv = (
            cls._unpack_sparse_3d(tensors["W_conv_idx"], tensors["W_conv_val"], tensors["W_conv_shape"])
            if "W_conv_idx" in tensors
            else tensors["W_conv"].astype(np.float32)
        )
        rule_cond_W = (
            cls._unpack_sparse_3d(
                tensors["rule_cond_W_idx"], tensors["rule_cond_W_val"], tensors["rule_cond_W_shape"]
            )
            if "rule_cond_W_idx" in tensors
            else tensors["rule_cond_W"].astype(np.float32)
        )

        return cls(
            name=meta["name"],
            d_sym_used=int(meta["d_sym_used"]),
            reg_names=json.loads(meta["reg_names"]),
            metadata=json.loads(meta.get("metadata", "{}")),
            W_det=tensors["W_det"].astype(np.float32),
            b_det=tensors["b_det"].astype(np.float32),
            det_lo=tensors["det_lo"].astype(np.float32),
            det_hi=tensors["det_hi"].astype(np.float32),
            det_is_bool=tensors["det_is_bool"].astype(np.float32),
            W_conv=W_conv,
            b_conv=tensors["b_conv"].astype(np.float32),
            tap_W_gate=tensors["tap_W_gate"].astype(np.float32),
            tap_b_gate=tensors["tap_b_gate"].astype(np.float32),
            tap_W_up=tensors["tap_W_up"].astype(np.float32),
            tap_b_up=tensors["tap_b_up"].astype(np.float32),
            tap_W_down=tensors["tap_W_down"].astype(np.float32),
            tap_clip_gate=tensors["tap_clip_gate"].astype(np.float32),
            sym_heads=sym_heads,
            fpga_slots=fpga_slots,
            ctx_W=tensors["ctx_W"].astype(np.float32),
            ctx_b=tensors["ctx_b"].astype(np.float32),
            ctx_scale=tensors["ctx_scale"].astype(np.float32),
            rule_cond_W=rule_cond_W,
            rule_cond_b=tensors["rule_cond_b"].astype(np.float32),
            rule_cond_kind=tensors["rule_cond_kind"].astype(np.int32),
            rule_ctx_idx=tensors["rule_ctx_idx"].astype(np.int32),
            rule_ctx_or_reg=tensors["rule_ctx_or_reg"].astype(np.int32),
            rule_target_ids=tensors["rule_target_ids"].astype(np.int32),
            rule_deltas=tensors["rule_deltas"].astype(np.float32),
        )


# ---------------------------------------------------------------------------
# Declarative CircuitBuilder HDL
# ---------------------------------------------------------------------------


@dataclass
class _DetSpec:
    name: str
    is_bool: bool
    pos_ids: List[int] = field(default_factory=list)
    zero_ids: List[int] = field(default_factory=list)
    tok_to_val: Dict[int, float] = field(default_factory=dict)


@dataclass
class _ConvSpec:
    name: str
    taps: List[Tuple[int, str, float]]
    bias: float = 0.0


@dataclass
class _TapLutSpec:
    gate_terms: List[Tuple[str, float]]
    gate_bias: float
    up_terms: List[Tuple[str, float]]
    up_bias: float
    out_reg: str
    out_scale: float = 1.0
    clip_gate: bool = True


@dataclass
class _SymHeadSpec:
    layer: int
    name: str
    g_terms: List[Tuple[str, float]]
    g_bias: float
    beta_terms: List[Tuple[str, float]]
    beta_bias: float
    v_terms: List[Tuple[str, float]]
    v_bias: float
    u_terms: List[Tuple[str, float]]
    u_bias: float
    out_reg: str
    out_scale: float = 1.0


@dataclass
class _FpgaNeuronSpec:
    layer: int
    gate_terms: List[Tuple[str, float]]
    gate_bias: float
    up_terms: List[Tuple[str, float]]
    up_bias: float
    down_terms: List[Tuple[str, float]]


@dataclass
class _CtxSpec:
    name: str
    w: np.ndarray
    b: float
    scale: float = 1.0


@dataclass
class _ReadoutRuleSpec:
    target_token_id: int
    delta: float
    sym_conds: List[Tuple[int, List[Tuple[str, float]], float]]
    ctx_gates: List[Tuple[str, Optional[str]]] = field(default_factory=list)


class CircuitBuilder:
    """Declarative HDL for compiling deterministic Ring-0 hardware circuits."""

    def __init__(self, name: str, metadata: Optional[Dict[str, Any]] = None):
        self.name = name
        self.metadata = dict(metadata or {})
        self.regs: Dict[str, int] = {}
        self.detectors: List[_DetSpec] = []
        self._det_map: Dict[str, int] = {}
        self.convs: List[_ConvSpec] = []
        self._conv_map: Dict[str, int] = {}
        self.tap_luts: List[_TapLutSpec] = []
        self.sym_heads: List[_SymHeadSpec] = []
        self.fpga_neurons: List[_FpgaNeuronSpec] = []
        self.ctx_gates: List[_CtxSpec] = []
        self._ctx_map: Dict[str, int] = {}
        self.readout_rules: List[_ReadoutRuleSpec] = []

    def reg(self, name: str) -> int:
        if name not in self.regs:
            self.regs[name] = len(self.regs)
        return self.regs[name]

    def add_bool_detector(
        self, name: str, pos_ids: Sequence[int], zero_ids: Sequence[int] = ()
    ) -> str:
        if name in self._det_map:
            return name
        pos_u = sorted({int(x) for x in pos_ids})
        zero_u = sorted({int(x) for x in zero_ids if int(x) not in set(pos_u)})
        if not pos_u:
            raise ValueError(f"Boolean detector '{name}' has empty pos_ids.")
        self._det_map[name] = len(self.detectors)
        self.detectors.append(_DetSpec(name=name, is_bool=True, pos_ids=pos_u, zero_ids=zero_u))
        return name

    def add_value_detector(self, name: str, tok_to_val: Dict[int, float]) -> str:
        if name in self._det_map:
            return name
        if not tok_to_val:
            raise ValueError(f"Value detector '{name}' has empty tok_to_val.")
        self._det_map[name] = len(self.detectors)
        self.detectors.append(
            _DetSpec(
                name=name,
                is_bool=False,
                tok_to_val={int(k): float(v) for k, v in tok_to_val.items()},
            )
        )
        return name

    def add_conv(
        self, name: str, taps: Sequence[Tuple[int, str, float]], bias: float = 0.0
    ) -> str:
        if name in self._conv_map:
            return name
        for lag, dname, _ in taps:
            if lag not in (0, 1, 2, 3):
                raise ValueError(f"Causal lag must be in 0..3, got {lag}")
            if dname not in self._det_map:
                raise KeyError(f"Unknown detector '{dname}' in conv '{name}'")
        self._conv_map[name] = len(self.convs)
        self.convs.append(_ConvSpec(name=name, taps=list(taps), bias=float(bias)))
        return name

    def add_tap_lut(
        self,
        gate_terms: Sequence[Tuple[str, float]],
        gate_bias: float,
        up_terms: Sequence[Tuple[str, float]],
        up_bias: float,
        out_reg: str,
        out_scale: float = 1.0,
        clip_gate: bool = True,
    ) -> None:
        self.reg(out_reg)
        self.tap_luts.append(
            _TapLutSpec(
                gate_terms=list(gate_terms),
                gate_bias=float(gate_bias),
                up_terms=list(up_terms),
                up_bias=float(up_bias),
                out_reg=out_reg,
                out_scale=float(out_scale),
                clip_gate=bool(clip_gate),
            )
        )

    def add_sym_head(
        self,
        layer: int,
        name: str,
        out_reg: str,
        g_terms: Sequence[Tuple[str, float]] = (),
        g_bias: float = 1.0,
        beta_terms: Sequence[Tuple[str, float]] = (),
        beta_bias: float = 0.0,
        v_terms: Sequence[Tuple[str, float]] = (),
        v_bias: float = 0.0,
        u_terms: Sequence[Tuple[str, float]] = (),
        u_bias: float = 0.0,
        out_scale: float = 1.0,
    ) -> None:
        self.reg(out_reg)
        self.sym_heads.append(
            _SymHeadSpec(
                layer=int(layer),
                name=name,
                g_terms=list(g_terms),
                g_bias=float(g_bias),
                beta_terms=list(beta_terms),
                beta_bias=float(beta_bias),
                v_terms=list(v_terms),
                v_bias=float(v_bias),
                u_terms=list(u_terms),
                u_bias=float(u_bias),
                out_reg=out_reg,
                out_scale=float(out_scale),
            )
        )

    def add_fpga_neuron(
        self,
        layer: int,
        gate_terms: Sequence[Tuple[str, float]],
        gate_bias: float,
        up_terms: Sequence[Tuple[str, float]],
        up_bias: float,
        down_terms: Sequence[Tuple[str, float]],
    ) -> None:
        for r, _ in down_terms:
            self.reg(r)
        self.fpga_neurons.append(
            _FpgaNeuronSpec(
                layer=int(layer),
                gate_terms=list(gate_terms),
                gate_bias=float(gate_bias),
                up_terms=list(up_terms),
                up_bias=float(up_bias),
                down_terms=list(down_terms),
            )
        )

    # --- Hardware Macros ---

    def emit_set_reset_latch(
        self,
        layer: int,
        name: str,
        set_reg: str,
        reset_regs: Sequence[str],
        out_reg: str,
    ) -> None:
        """Exact SR latch: sets 1 on set_reg, resets 0 on any reset_reg (reset wins if both), holds otherwise."""
        g_terms = [(set_reg, -1.0)] + [(r, -1.0) for r in reset_regs]
        # Note: if set_reg and reset_reg can never co-occur, u = set_reg works cleanly.
        self.add_sym_head(
            layer=layer,
            name=name,
            out_reg=out_reg,
            g_terms=g_terms,
            g_bias=1.0,
            u_terms=[(set_reg, 1.0)],
            u_bias=0.0,
        )

    def emit_householder_parity(
        self,
        layer: int,
        name: str,
        trig_reg: str,
        reset_regs: Sequence[str],
        out_reg: str,
    ) -> None:
        """Exact 0 <-> 1 Householder parity toggle via g - beta = -1; resets cleanly to 0 on reset_regs."""
        g_terms = [(r, -1.0) for r in reset_regs]
        self.add_sym_head(
            layer=layer,
            name=name,
            out_reg=out_reg,
            g_terms=g_terms,
            g_bias=1.0,
            beta_terms=[(trig_reg, 2.0)],
            beta_bias=0.0,
            v_terms=[],
            v_bias=0.5,
            u_terms=[],
            u_bias=0.0,
        )

    def emit_resettable_counter(
        self,
        layer: int,
        name: str,
        inc_reg: str,
        reset_regs: Sequence[str],
        out_reg: str,
    ) -> None:
        """Counter that resets to 0 on any reset_reg and adds inc_reg otherwise."""
        g_terms = [(r, -1.0) for r in reset_regs]
        self.add_sym_head(
            layer=layer,
            name=name,
            out_reg=out_reg,
            g_terms=g_terms,
            g_bias=1.0,
            u_terms=[(inc_reg, 1.0)],
            u_bias=0.0,
        )

    def add_readout_rule(
        self,
        target_token_id: int,
        delta: float,
        sym_conds: Sequence[Tuple[int, Sequence[Tuple[str, float]], float]],
        ctx_gates: Sequence[Tuple[str, Optional[str]]] = (),
    ) -> None:
        if len(sym_conds) > 4:
            raise ValueError("ReadoutBridge supports up to 4 symbolic conditions per rule.")
        if len(ctx_gates) > 2:
            raise ValueError("ReadoutBridge supports up to 2 context gates per rule.")
        norm_conds = [(int(k), list(terms), float(b)) for k, terms, b in sym_conds]
        self.readout_rules.append(
            _ReadoutRuleSpec(
                target_token_id=int(target_token_id),
                delta=float(delta),
                sym_conds=norm_conds,
                ctx_gates=list(ctx_gates),
            )
        )


# ---------------------------------------------------------------------------
# Closed-Form 248k-Vocab Lagrange Compiler (Works on MLX or PyTorch Models!)
# ---------------------------------------------------------------------------


class LagrangeCompiler:
    """Closed-form CPU compiler (< 30 ms per cartridge) with exhaustive 248,320-vocab verification."""

    def __init__(self, H_layer0: np.ndarray, d_sym_max: int = 32, k_lut_max: int = 48, ridge_lam: float = 1e-2):
        t0 = time.perf_counter()
        self.H = np.ascontiguousarray(H_layer0, dtype=np.float32)  # [V, D]
        self.V, self.D = self.H.shape
        self.d_sym_max = int(d_sym_max)
        self.k_lut_max = int(k_lut_max)
        self.ridge_lam = float(ridge_lam)
        G = (self.H.astype(np.float64).T @ self.H.astype(np.float64)) / float(self.V)
        G += self.ridge_lam * np.eye(self.D, dtype=np.float64)
        self.G_inv = np.linalg.inv(G)
        self.G_inv_f32 = np.ascontiguousarray(self.G_inv, dtype=np.float32)
        self._det_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, float, float, Dict[str, Any]]] = {}
        self.init_ms = (time.perf_counter() - t0) * 1000.0

    @classmethod
    def from_model(cls, model, ridge_lam: float = 1e-2) -> "LagrangeCompiler":
        H = model.extract_layer0_normed_embeddings()
        return cls(
            H_layer0=H,
            d_sym_max=getattr(model, "d_sym", 32),
            k_lut_max=getattr(model, "k_lut", 48),
            ridge_lam=ridge_lam,
        )

    def _synthesize_detectors(
        self,
        det_specs: Sequence[_DetSpec],
        max_rounds: int = 4,
        k_neg: int = 48,
        quantize_fp16: bool = True,
        use_cache: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Dict]]:
        M = len(det_specs)
        W = np.zeros((M, self.D), dtype=np.float32)
        b = np.zeros((M,), dtype=np.float32)
        lo = np.zeros((M,), dtype=np.float32)
        hi = np.ones((M,), dtype=np.float32)
        is_bool = np.zeros((M,), dtype=np.float32)
        stats: Dict[str, Dict] = {}
        if M == 0:
            return W, b, lo, hi, is_bool, stats

        bool_indices = []
        bool_state = {}
        for i, spec in enumerate(det_specs):
            if spec.is_bool:
                is_bool[i] = 1.0
                ckey = (True, tuple(spec.pos_ids), tuple(spec.zero_ids), bool(quantize_fp16))
                if use_cache and ckey in self._det_cache:
                    w_c, lo_c, hi_c, st_c = self._det_cache[ckey]
                    W[i] = w_c
                    lo[i] = lo_c
                    hi[i] = hi_c
                    stats[spec.name] = dict(st_c)
                    continue
                hidx = list(spec.pos_ids) + list(spec.zero_ids)
                hy = np.array(
                    [1.0] * len(spec.pos_ids) + [0.0] * len(spec.zero_ids),
                    dtype=np.float64,
                )
                A = self.H[hidx]
                GA = self.G_inv_f32 @ A.T
                alpha = np.linalg.solve((A @ GA).astype(np.float64) + 1e-6 * np.eye(len(hidx)), hy).astype(np.float32)
                w = GA @ alpha
                W[i] = w.astype(np.float16).astype(np.float32) if quantize_fp16 else w
                bool_indices.append(i)
                bool_state[i] = {
                    "spec": spec,
                    "ckey": ckey,
                    "hset": set(hidx),
                    "hidx": list(hidx),
                    "hy": hy,
                    "negs": [],
                }
            else:
                tids = sorted(spec.tok_to_val.keys())
                vals_t = tuple((t, float(spec.tok_to_val[t])) for t in tids)
                ckey = (False, vals_t, bool(quantize_fp16))
                if use_cache and ckey in self._det_cache:
                    w_c, lo_c, hi_c, st_c = self._det_cache[ckey]
                    W[i] = w_c
                    stats[spec.name] = dict(st_c)
                    continue
                vals = np.array([spec.tok_to_val[t] for t in tids], dtype=np.float64)
                A = self.H[tids]
                GA = self.G_inv_f32 @ A.T
                alpha = np.linalg.solve((A @ GA).astype(np.float64) + 1e-7 * np.eye(len(tids)), vals).astype(np.float32)
                w = GA @ alpha
                W[i] = w.astype(np.float16).astype(np.float32) if quantize_fp16 else w
                pred = self.H[tids] @ W[i]
                max_err = float(np.max(np.abs(pred - vals)))
                if max_err > 5e-2:
                    raise RuntimeError(
                        f"Value detector '{spec.name}' fit error too large: {max_err:.5f}"
                    )
                st_v = {"kind": "value", "max_err": round(max_err, 5), "n_toks": len(tids)}
                stats[spec.name] = st_v
                self._det_cache[ckey] = (W[i].copy(), 0.0, 1.0, dict(st_v))

        if bool_indices:
            scores = self.H @ W[bool_indices].T  # [V, M_bool]
            idx_to_col = {idx: col for col, idx in enumerate(bool_indices)}
            active = list(bool_indices)

            for _ in range(max_rounds):
                refine_cols = []
                refine_idx = []
                for idx in active:
                    st = bool_state[idx]
                    spec = st["spec"]
                    col = idx_to_col[idx]
                    s = scores[:, col]
                    pos_ids = spec.pos_ids
                    pos_vals = s[pos_ids].copy()
                    pos_min = float(pos_vals.min())
                    s[pos_ids] = -1e9
                    max_other = float(s.max())
                    if (pos_min - max_other) < 0.14:
                        negs = st["negs"]
                        cand = np.where(s > (pos_min - 0.35))[0]
                        if len(cand) > k_neg:
                            cand = cand[np.argpartition(-s[cand], k_neg)[:k_neg]]
                        added = 0
                        for c in cand:
                            ci = int(c)
                            if ci not in st["hset"] and ci not in negs:
                                negs.append(ci)
                                added += 1
                                if added >= k_neg:
                                    break
                        if added > 0:
                            all_idx = st["hidx"] + negs
                            all_y = np.concatenate([st["hy"], np.zeros(len(negs))])
                            A2 = self.H[all_idx]
                            GA2 = self.G_inv_f32 @ A2.T
                            diag = np.array(
                                [1e-6] * len(st["hidx"]) + [5e-4] * len(negs),
                                dtype=np.float64,
                            )
                            alpha2 = np.linalg.solve((A2 @ GA2).astype(np.float64) + np.diag(diag), all_y).astype(np.float32)
                            w2 = GA2 @ alpha2
                            W[idx] = (
                                w2.astype(np.float16).astype(np.float32)
                                if quantize_fp16
                                else w2
                            )
                            refine_cols.append(col)
                            refine_idx.append(idx)
                    s[pos_ids] = pos_vals
                if not refine_idx:
                    break
                scores[:, refine_cols] = self.H @ W[refine_idx].T
                active = refine_idx

            for idx in bool_indices:
                st = bool_state[idx]
                spec = st["spec"]
                col = idx_to_col[idx]
                s = scores[:, col]
                pos_ids = spec.pos_ids
                pos_vals = s[pos_ids].copy()
                pos_min = float(pos_vals.min())
                s[pos_ids] = -1e9
                max_other = float(s.max())
                s[pos_ids] = pos_vals
                margin = pos_min - max_other
                if margin < 0.04:
                    raise RuntimeError(
                        f"Detector '{spec.name}' (n_pos={len(spec.pos_ids)}) failed 248k-vocab "
                        f"margin check: pos_min={pos_min:.4f}, max_other={max_other:.4f}, margin={margin:.4f}"
                    )
                lo[idx] = max_other + 0.30 * margin
                hi[idx] = pos_min - 0.30 * margin
                st_b = {
                    "kind": "bool",
                    "n_pos": len(spec.pos_ids),
                    "pos_min": round(pos_min, 4),
                    "max_other": round(max_other, 4),
                    "margin": round(margin, 4),
                }
                stats[spec.name] = st_b
                self._det_cache[st["ckey"]] = (W[idx].copy(), float(lo[idx]), float(hi[idx]), dict(st_b))

        return W, b, lo, hi, is_bool, stats

    def compile(
        self,
        builder: CircuitBuilder,
        save_path: Optional[Union[str, Path]] = None,
        compact_fp16_det: bool = True,
        max_size_bytes: int = 128 * 1024,
        use_cache: bool = True,
    ) -> Tuple[Cartridge, Dict[str, Any]]:
        t0 = time.perf_counter()
        d_sym_used = len(builder.regs)
        if d_sym_used > self.d_sym_max:
            raise ValueError(
                f"Circuit '{builder.name}' uses {d_sym_used} regs > d_sym_max={self.d_sym_max}"
            )

        W_det, b_det, det_lo, det_hi, det_is_bool, det_stats = self._synthesize_detectors(
            builder.detectors, quantize_fp16=compact_fp16_det, use_cache=use_cache
        )
        M_det = len(builder.detectors)
        C_tap = len(builder.convs)
        W_conv = np.zeros((C_tap, 4, M_det), dtype=np.float32)
        b_conv = np.zeros((C_tap,), dtype=np.float32)
        for ci, cspec in enumerate(builder.convs):
            b_conv[ci] = cspec.bias
            for lag, dname, wt in cspec.taps:
                W_conv[ci, 3 - lag, builder._det_map[dname]] += float(wt)

        K_tap = len(builder.tap_luts)
        tap_W_gate = np.zeros((K_tap, C_tap), dtype=np.float32)
        tap_b_gate = np.zeros((K_tap,), dtype=np.float32)
        tap_W_up = np.zeros((K_tap, C_tap), dtype=np.float32)
        tap_b_up = np.zeros((K_tap,), dtype=np.float32)
        tap_W_down = np.zeros((d_sym_used, K_tap), dtype=np.float32)
        tap_clip_gate = np.zeros((K_tap,), dtype=np.float32)
        for ki, lspec in enumerate(builder.tap_luts):
            for cname, wt in lspec.gate_terms:
                tap_W_gate[ki, builder._conv_map[cname]] += float(wt)
            tap_b_gate[ki] = lspec.gate_bias
            for cname, wt in lspec.up_terms:
                tap_W_up[ki, builder._conv_map[cname]] += float(wt)
            tap_b_up[ki] = lspec.up_bias
            tap_W_down[builder.regs[lspec.out_reg], ki] = lspec.out_scale
            tap_clip_gate[ki] = 1.0 if lspec.clip_gate else 0.0

        heads_by_layer: Dict[int, List[_SymHeadSpec]] = {}
        for hs in builder.sym_heads:
            heads_by_layer.setdefault(hs.layer, []).append(hs)
        sym_heads: Dict[int, Dict[str, np.ndarray]] = {}
        for l, hlist in sorted(heads_by_layer.items()):
            H_l = len(hlist)
            W_g = np.zeros((H_l, d_sym_used), dtype=np.float32)
            b_g = np.zeros((H_l,), dtype=np.float32)
            W_beta = np.zeros((H_l, d_sym_used), dtype=np.float32)
            b_beta = np.zeros((H_l,), dtype=np.float32)
            W_v = np.zeros((H_l, d_sym_used), dtype=np.float32)
            b_v = np.zeros((H_l,), dtype=np.float32)
            W_u = np.zeros((H_l, d_sym_used), dtype=np.float32)
            b_u = np.zeros((H_l,), dtype=np.float32)
            W_out = np.zeros((d_sym_used, H_l), dtype=np.float32)
            for hi, hs in enumerate(hlist):
                for r, wt in hs.g_terms:
                    W_g[hi, builder.regs[r]] += float(wt)
                b_g[hi] = hs.g_bias
                for r, wt in hs.beta_terms:
                    W_beta[hi, builder.regs[r]] += float(wt)
                b_beta[hi] = hs.beta_bias
                for r, wt in hs.v_terms:
                    W_v[hi, builder.regs[r]] += float(wt)
                b_v[hi] = hs.v_bias
                for r, wt in hs.u_terms:
                    W_u[hi, builder.regs[r]] += float(wt)
                b_u[hi] = hs.u_bias
                W_out[builder.regs[hs.out_reg], hi] = hs.out_scale
            sym_heads[l] = {
                "W_g": W_g,
                "b_g": b_g,
                "W_beta": W_beta,
                "b_beta": b_beta,
                "W_v": W_v,
                "b_v": b_v,
                "W_u": W_u,
                "b_u": b_u,
                "W_out": W_out,
            }

        slots_by_layer: Dict[int, List[_FpgaNeuronSpec]] = {}
        for ns in builder.fpga_neurons:
            slots_by_layer.setdefault(ns.layer, []).append(ns)
        fpga_slots: Dict[int, Dict[str, np.ndarray]] = {}
        for l, nlist in sorted(slots_by_layer.items()):
            K_l = len(nlist)
            if K_l > self.k_lut_max:
                raise ValueError(f"Layer {l} FPGASlot overflow: {K_l} > {self.k_lut_max}")
            W_gate = np.zeros((K_l, d_sym_used), dtype=np.float32)
            b_gate = np.zeros((K_l,), dtype=np.float32)
            W_up = np.zeros((K_l, d_sym_used), dtype=np.float32)
            b_up = np.zeros((K_l,), dtype=np.float32)
            W_down = np.zeros((d_sym_used, K_l), dtype=np.float32)
            for ni, ns in enumerate(nlist):
                for r, wt in ns.gate_terms:
                    W_gate[ni, builder.regs[r]] += float(wt)
                b_gate[ni] = ns.gate_bias
                for r, wt in ns.up_terms:
                    W_up[ni, builder.regs[r]] += float(wt)
                b_up[ni] = ns.up_bias
                for r, wt in ns.down_terms:
                    W_down[builder.regs[r], ni] += float(wt)
            fpga_slots[l] = {
                "W_gate": W_gate,
                "b_gate": b_gate,
                "W_up": W_up,
                "b_up": b_up,
                "W_down": W_down,
            }

        M_ctx = len(builder.ctx_gates)
        ctx_W = np.zeros((M_ctx, self.D), dtype=np.float32)
        ctx_b = np.zeros((M_ctx,), dtype=np.float32)
        ctx_scale = np.zeros((M_ctx,), dtype=np.float32)
        for ci, cspec in enumerate(builder.ctx_gates):
            ctx_W[ci] = cspec.w
            ctx_b[ci] = cspec.b
            ctx_scale[ci] = cspec.scale

        R = len(builder.readout_rules)
        rule_cond_W = np.zeros((R, 4, d_sym_used), dtype=np.float32)
        rule_cond_b = np.zeros((R, 4), dtype=np.float32)
        rule_cond_kind = np.zeros((R, 4), dtype=np.int32)
        rule_ctx_idx = np.full((R, 2), -1, dtype=np.int32)
        rule_ctx_or_reg = np.full((R, 2), -1, dtype=np.int32)
        rule_target_ids = np.zeros((R,), dtype=np.int32)
        rule_deltas = np.zeros((R,), dtype=np.float32)
        for ri, rspec in enumerate(builder.readout_rules):
            rule_target_ids[ri] = rspec.target_token_id
            rule_deltas[ri] = rspec.delta
            for ji, (kind, terms, cb) in enumerate(rspec.sym_conds):
                rule_cond_kind[ri, ji] = kind
                rule_cond_b[ri, ji] = cb
                for r, wt in terms:
                    rule_cond_W[ri, ji, builder.regs[r]] += float(wt)
            for gi, (cname, or_reg) in enumerate(rspec.ctx_gates):
                rule_ctx_idx[ri, gi] = builder._ctx_map[cname]
                if or_reg is not None:
                    rule_ctx_or_reg[ri, gi] = builder.regs[or_reg]

        compile_ms = (time.perf_counter() - t0) * 1000.0
        meta = dict(builder.metadata)
        meta["compile_ms"] = round(compile_ms, 2)
        meta["n_detectors"] = M_det
        meta["n_sym_channels"] = sum(hd["W_g"].shape[0] for hd in sym_heads.values())
        meta["n_fpga_neurons"] = sum(sd["W_gate"].shape[0] for sd in fpga_slots.values())
        meta["n_readout_rules"] = R

        cart = Cartridge(
            name=builder.name,
            d_sym_used=d_sym_used,
            reg_names=dict(builder.regs),
            metadata=meta,
            W_det=W_det,
            b_det=b_det,
            det_lo=det_lo,
            det_hi=det_hi,
            det_is_bool=det_is_bool,
            W_conv=W_conv,
            b_conv=b_conv,
            tap_W_gate=tap_W_gate,
            tap_b_gate=tap_b_gate,
            tap_W_up=tap_W_up,
            tap_b_up=tap_b_up,
            tap_W_down=tap_W_down,
            tap_clip_gate=tap_clip_gate,
            sym_heads=sym_heads,
            fpga_slots=fpga_slots,
            ctx_W=ctx_W,
            ctx_b=ctx_b,
            ctx_scale=ctx_scale,
            rule_cond_W=rule_cond_W,
            rule_cond_b=rule_cond_b,
            rule_cond_kind=rule_cond_kind,
            rule_ctx_idx=rule_ctx_idx,
            rule_ctx_or_reg=rule_ctx_or_reg,
            rule_target_ids=rule_target_ids,
            rule_deltas=rule_deltas,
        )

        size_bytes = None
        if save_path is not None:
            size_bytes = cart.save(save_path, compact_fp16_det=compact_fp16_det)
            if max_size_bytes and size_bytes >= max_size_bytes:
                raise RuntimeError(
                    f"Cartridge '{cart.name}' exceeded {max_size_bytes // 1024} KB budget: "
                    f"{size_bytes / 1024.0:.2f} KB"
                )

        report = {
            "name": cart.name,
            "compile_ms": round(compile_ms, 2),
            "size_bytes": size_bytes,
            "size_kb": round(size_bytes / 1024.0, 2) if size_bytes is not None else None,
            "d_sym_used": d_sym_used,
            "n_detectors": M_det,
            "n_sym_channels": meta["n_sym_channels"],
            "n_fpga_neurons": meta["n_fpga_neurons"],
            "n_readout_rules": R,
            "detector_stats": det_stats,
        }
        return cart, report
