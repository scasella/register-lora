"""Configuration, Backbone Auto-Detection & Deterministic Projections (`register_lora/config.py`).

100% Bitter-Lesson pure configuration layer supporting:
  - `Qwen/Qwen3.5-*` (Hybrid GatedDeltaNet + Full-Attention, ChatML template)
  - `ibm-granite/granite-3.1-*` (Pure GQA Full-Attention with MuP multipliers:
    embedding_multiplier=12.0, residual_multiplier=0.22, logits_scaling=8.0, <|start_of_role|> template)
  - Standard GQA causal LMs (`llama`, `qwen2`, `mistral`, etc.)

Works identically across Apple MLX and HuggingFace PyTorch models.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RegisterLoRAConfig:
    """Architecture hyperparameters for RegisterLoRA v4 / v4.1 (`16.04 KB` dual-bank working memory)."""

    tap_layer: Optional[int] = None
    readback_layers: Optional[Tuple[int, ...]] = None
    d_bot: int = 24
    n_salient: int = 2
    sem_attn_hidden: int = 16
    n_heads: int = 4
    d_k: int = 256
    d_v: int = 4
    key_attn_hidden: int = 24
    key_delta_rank: int = 8
    ctrl_hidden: int = 64
    n_lin: int = 8
    n_phase: int = 2
    alu_mlp_hidden: int = 48
    alu_out_dim: int = 20
    slot_hidden: int = 56
    rb_hidden_mid: int = 20
    rb_hidden_final: int = 43
    orth_seed: int = 20260401
    key_attn_cap: float = 8.0
    enable_span_binding: bool = True
    # Ring-0 Shield fabric dimensions (optional deterministic Cartridge bus)
    d_sym_shield: int = 32
    k_lut_shield: int = 48
    sym_head_layers_shield: Tuple[int, ...] = (0, 1, 2)

    def __post_init__(self) -> None:
        if self.d_k % 4 != 0:
            raise ValueError(f"d_k must be divisible by 4, got {self.d_k}")
        if self.readback_layers is not None:
            self.readback_layers = tuple(int(x) for x in self.readback_layers)
        self.sym_head_layers_shield = tuple(int(x) for x in self.sym_head_layers_shield)

    @property
    def d_sem(self) -> int:
        return (3 + self.n_salient) * self.d_bot

    @property
    def n_ch(self) -> int:
        return self.n_lin + self.n_phase

    @property
    def novelty_dim(self) -> int:
        return self.n_heads * self.d_v + 3 * self.n_heads

    @property
    def d_mem(self) -> int:
        return self.alu_out_dim + self.n_heads * self.d_v + 4 * self.n_heads

    @property
    def state_nbytes(self) -> int:
        """Raw float32 SymState byte footprint for batch_size=1 (16,428 B = 16.04 KB default)."""
        return (self.n_heads * self.d_v * self.d_k + self.n_ch + 1) * 4

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["readback_layers"] is not None:
            d["readback_layers"] = list(d["readback_layers"])
        d["sym_head_layers_shield"] = list(d["sym_head_layers_shield"])
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RegisterLoRAConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if filtered.get("readback_layers") is not None:
            filtered["readback_layers"] = tuple(int(x) for x in filtered["readback_layers"])
        if filtered.get("sym_head_layers_shield") is not None:
            filtered["sym_head_layers_shield"] = tuple(int(x) for x in filtered["sym_head_layers_shield"])
        return cls(**filtered)

    def to_metadata(self) -> Dict[str, str]:
        return {"register_lora_config": json.dumps(self.to_dict())}


@dataclass
class BackboneSpec:
    """Backend-agnostic specification of a frozen causal LM backbone."""

    family: str
    num_layers: int
    d_model: int
    tap_layer: int
    readback_layers: Tuple[int, ...]
    is_hybrid: bool
    embedding_multiplier: float
    residual_multiplier: float
    logits_scaling: float
    tie_word_embeddings: bool
    rb_mid_out_scale: float
    rb_final_out_scale: float
    stop_token_ids: Tuple[int, ...]
    pad_token_id: int

    def format_system(self, content: str) -> str:
        if self.family == "granite":
            return f"<|start_of_role|>system<|end_of_role|>{content}<|end_of_text|>\n"
        return f"<|im_start|>system\n{content}<|im_end|>\n"

    def format_user(self, content: str) -> str:
        if self.family == "granite":
            return f"<|start_of_role|>user<|end_of_role|>{content}<|end_of_text|>\n"
        return f"<|im_start|>user\n{content}<|im_end|>\n"

    def format_assistant_prefix(self, empty_think: bool = True) -> str:
        if self.family == "granite":
            return "<|start_of_role|>assistant<|end_of_role|>"
        if empty_think:
            return "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return "<|im_start|>assistant\n"

    def format_assistant_end(self) -> str:
        if self.family == "granite":
            return "<|end_of_text|>\n"
        return "<|im_end|>\n"

    def format_turn_pieces(
        self,
        system_prompt: str,
        turns: List[Dict[str, Any]],
        standalone_chunks: bool = False,
    ) -> List[Tuple[str, str, bool]]:
        """Render native chat turns for Qwen3.5 (ChatML), Granite-3.1 (<|start_of_role|>), or generic."""
        pieces: List[Tuple[str, str, bool]] = []
        for idx, turn in enumerate(turns):
            is_ci = turn["kind"] == "checkin"
            add_sys = (idx == 0) if (not standalone_chunks) else is_ci
            prefix = self.format_system(system_prompt) if add_sys else ""
            if standalone_chunks and not is_ci:
                u_str = prefix + self.format_user(turn["user"]) + self.format_assistant_prefix(empty_think=False)
                a_str = f"{turn['assistant']}{self.format_assistant_end()}"
            else:
                u_str = prefix + self.format_user(turn["user"]) + self.format_assistant_prefix(empty_think=True)
                a_str = f"{turn['assistant']}{self.format_assistant_end()}"
            pieces.append((u_str, a_str, is_ci))
        return pieces


def _resolve_tap_and_readback(
    family: str,
    num_layers: int,
    tap_layer: Optional[int],
    readback_layers: Optional[Tuple[int, ...]],
) -> Tuple[int, Tuple[int, ...]]:
    if tap_layer is None:
        if family == "qwen3_5" and num_layers == 24:
            tl = 19
        elif family == "granite" and num_layers == 40:
            tl = 30
        elif family == "qwen2" and num_layers == 28:
            tl = 21
        else:
            tl = max(1, int(round(0.75 * num_layers)))
    else:
        tl = int(tap_layer)

    if readback_layers is None:
        if family == "qwen3_5" and num_layers == 24:
            rbs = (19, 22)
        elif family == "granite" and num_layers == 40:
            rbs = (30, 36)
        elif family == "qwen2" and num_layers == 28:
            rbs = (21, 25)
        else:
            mid = min(num_layers - 2, tl + max(1, (num_layers - tl) // 2))
            rbs = (tl, mid)
    else:
        rbs = tuple(int(x) for x in readback_layers)
    return tl, rbs


def _resolve_readback_scales(
    family: str, embedding_multiplier: float, logits_scaling: float, d_model: int = 1024
) -> Tuple[float, float]:
    if family == "granite":
        return 4.0, 3.0 * float(logits_scaling)
    if family == "qwen2" and d_model >= 3072:
        return 6.0, 6.0 * float(logits_scaling)
    return 0.25 * max(float(embedding_multiplier), 1.0), 3.0 * float(logits_scaling)


def _infer_stop_and_pad_ids(family: str, tokenizer: Any) -> Tuple[Tuple[int, ...], int]:
    stop_ids: set[int] = set()
    if family == "qwen3_5":
        stop_ids.update({248046, 248044})
    if tokenizer is not None:
        eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos, int):
            stop_ids.add(eos)
        elif isinstance(eos, (list, tuple, set)):
            stop_ids.update(int(x) for x in eos)
        if family in ("qwen2", "qwen3", "qwen3_5"):
            try:
                im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
                if isinstance(im_end, int) and im_end >= 0:
                    stop_ids.add(im_end)
            except Exception:
                pass
    if not stop_ids:
        stop_ids.add(0)

    pad_id = 248044 if family == "qwen3_5" else 0
    if tokenizer is not None:
        pid = getattr(tokenizer, "pad_token_id", None)
        if pid is not None:
            pad_id = int(pid)
        else:
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos, int):
                pad_id = int(eos)
    return tuple(sorted(stop_ids)), pad_id


def detect_mlx_backbone(
    base_model: Any,
    tokenizer: Any = None,
    config: Optional[RegisterLoRAConfig] = None,
) -> Tuple[BackboneSpec, Any, Any]:
    """Introspect a frozen MLX causal LM and return `(BackboneSpec, lm_root, backbone)`."""
    cfg = config or RegisterLoRAConfig()
    if hasattr(base_model, "language_model") and hasattr(base_model.language_model, "model"):
        lm_root = base_model.language_model
        backbone = base_model.language_model.model
        family = "qwen3_5"
    elif hasattr(base_model, "model") and hasattr(base_model.model, "layers"):
        lm_root = base_model
        backbone = base_model.model
        family = str(getattr(base_model, "model_type", "generic")).lower()
    else:
        raise ValueError(f"Unsupported MLX base_model structure: {type(base_model)}")

    layers = backbone.layers
    num_layers = len(layers)
    d_model = int(backbone.embed_tokens.weight.shape[1])
    is_hybrid = any(bool(getattr(l, "is_linear", False)) for l in layers)

    embedding_multiplier = float(getattr(backbone, "embedding_multiplier", 1.0))
    args = getattr(lm_root, "args", None)
    residual_multiplier = float(getattr(args, "residual_multiplier", 1.0)) if args is not None else 1.0
    logits_scaling = float(getattr(lm_root, "logits_scaling", 1.0))
    tie_word_embeddings = bool(getattr(args, "tie_word_embeddings", True))
    if not hasattr(lm_root, "lm_head"):
        tie_word_embeddings = True

    tap_layer, readback_layers = _resolve_tap_and_readback(
        family, num_layers, cfg.tap_layer, cfg.readback_layers
    )
    rb_mid, rb_final = _resolve_readback_scales(family, embedding_multiplier, logits_scaling, d_model=d_model)
    stop_ids, pad_id = _infer_stop_and_pad_ids(family, tokenizer)

    spec = BackboneSpec(
        family=family,
        num_layers=num_layers,
        d_model=d_model,
        tap_layer=tap_layer,
        readback_layers=readback_layers,
        is_hybrid=is_hybrid,
        embedding_multiplier=embedding_multiplier,
        residual_multiplier=residual_multiplier,
        logits_scaling=logits_scaling,
        tie_word_embeddings=tie_word_embeddings,
        rb_mid_out_scale=rb_mid,
        rb_final_out_scale=rb_final,
        stop_token_ids=stop_ids,
        pad_token_id=pad_id,
    )
    return spec, lm_root, backbone


def detect_torch_backbone(
    hf_model: Any,
    tokenizer: Any = None,
    config: Optional[RegisterLoRAConfig] = None,
) -> Tuple[BackboneSpec, Any]:
    """Introspect a frozen HuggingFace PyTorch causal LM and return `(BackboneSpec, text_model)`."""
    cfg = config or RegisterLoRAConfig()
    if hasattr(hf_model, "model") and hasattr(hf_model.model, "language_model"):
        text_model = hf_model.model.language_model
    elif hasattr(hf_model, "model") and hasattr(hf_model.model, "layers"):
        text_model = hf_model.model
    else:
        raise ValueError(f"Unsupported HuggingFace model structure: {type(hf_model)}")

    hf_cfg = getattr(hf_model, "config", None)
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    raw_type = str(getattr(hf_cfg, "model_type", getattr(text_cfg, "model_type", "generic"))).lower()
    if "qwen3_5" in raw_type or "qwen3.5" in raw_type:
        family = "qwen3_5"
    elif "granite" in raw_type:
        family = "granite"
    else:
        family = raw_type

    layers = text_model.layers
    num_layers = len(layers)
    d_model = int(text_model.embed_tokens.weight.shape[1])
    is_hybrid = any(
        hasattr(l, "linear_attn") or getattr(l, "layer_type", "") == "linear_attention"
        for l in layers
    )

    embedding_multiplier = float(
        getattr(text_cfg, "embedding_multiplier", None)
        or getattr(hf_cfg, "embedding_multiplier", None)
        or 1.0
    )
    residual_multiplier = float(
        getattr(text_cfg, "residual_multiplier", None)
        or getattr(hf_cfg, "residual_multiplier", None)
        or 1.0
    )
    logits_scaling = float(
        getattr(text_cfg, "logits_scaling", None)
        or getattr(hf_cfg, "logits_scaling", None)
        or 1.0
    )
    tie_word_embeddings = bool(
        getattr(hf_cfg, "tie_word_embeddings", getattr(text_cfg, "tie_word_embeddings", True))
    )

    tap_layer, readback_layers = _resolve_tap_and_readback(
        family, num_layers, cfg.tap_layer, cfg.readback_layers
    )
    rb_mid, rb_final = _resolve_readback_scales(family, embedding_multiplier, logits_scaling, d_model=d_model)
    stop_ids, pad_id = _infer_stop_and_pad_ids(family, tokenizer)

    spec = BackboneSpec(
        family=family,
        num_layers=num_layers,
        d_model=d_model,
        tap_layer=tap_layer,
        readback_layers=readback_layers,
        is_hybrid=is_hybrid,
        embedding_multiplier=embedding_multiplier,
        residual_multiplier=residual_multiplier,
        logits_scaling=logits_scaling,
        tie_word_embeddings=tie_word_embeddings,
        rb_mid_out_scale=rb_mid,
        rb_final_out_scale=rb_final,
        stop_token_ids=stop_ids,
        pad_token_id=pad_id,
    )
    return spec, text_model


def make_isometric_qr_projection_np(
    n_heads: int,
    d_out: int,
    d_in: int,
    seed: int,
) -> np.ndarray:
    """Deterministic bit-identical isometric QR projection shared across MLX & PyTorch.

    Returns `float32[n_heads, d_out, d_in]` with `P[h] @ P[h].T == I_{d_out}`.
    """
    rng = np.random.default_rng(int(seed))
    mats = []
    for _ in range(int(n_heads)):
        g = rng.standard_normal((int(d_in), int(d_out))).astype(np.float64)
        q, _ = np.linalg.qr(g)  # [d_in, d_out], q.T @ q = I_{d_out}
        mats.append(q.T.astype(np.float32))  # [d_out, d_in]
    return np.ascontiguousarray(np.stack(mats, axis=0), dtype=np.float32)


def default_span_spectrum_np(
    n_heads: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-head 2-Smooth + 2-Span Bochner RFF & multi-lag binding spectrum."""
    if n_heads == 4:
        use_span = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)[None, :, None]
        bind_w = np.array([0.0, 0.0, 1.20, 1.60], dtype=np.float32)[None, :, None]
        init_gammas = np.array([0.8, 1.5, 4.0, 5.8], dtype=np.float32)
        init_rff_logits = np.array([-0.4, 0.0, 1.6, 2.2], dtype=np.float32)
    else:
        use_span = np.array([0.0 if h == 0 else 1.0 for h in range(n_heads)], dtype=np.float32)[None, :, None]
        bind_w = np.linspace(0.0, 1.6, n_heads).astype(np.float32)[None, :, None]
        init_gammas = np.geomspace(1.2, 6.2, n_heads).astype(np.float32)
        init_rff_logits = np.linspace(0.0, 2.4, n_heads).astype(np.float32)
    return use_span, bind_w, init_gammas, init_rff_logits


def canonical_value_slots_np(n_heads: int, d_v: int) -> np.ndarray:
    """Fixed orthonormal canonical presence slots `v_canon = I_4`."""
    v_mat = np.zeros((n_heads, d_v), dtype=np.float32)
    for h in range(n_heads):
        v_mat[h, h % d_v] = 1.0
    return v_mat


def install_transformers_mlx_compat_shim() -> None:
    """Safe compatibility shim for `mlx_lm` + `transformers 5.x` string key registration."""
    try:
        from transformers import AutoTokenizer

        if getattr(AutoTokenizer, "_register_lora_shimmed", False):
            return
        orig_register = AutoTokenizer.register

        def _safe_register(config_class, *args, **kwargs):
            if isinstance(config_class, str):
                return
            return orig_register(config_class, *args, **kwargs)

        AutoTokenizer.register = staticmethod(_safe_register)
        AutoTokenizer._register_lora_shimmed = True
    except Exception:
        pass
