"""`register-lora` (`v0.4.1`) — Unified Dual-Backend (`MLX` + `PyTorch`) Zero-KV Working-Memory SDK.

Public API exports:
  - `RegisterLoRAConfig`, `BackboneSpec`
  - `SymState`, `save_sym_state`, `load_sym_state`
  - `RegisterLoRAMLX` (Apple Silicon MLX backend)
  - `RegisterLoRATorch` (HuggingFace PyTorch hook-based backend)
  - `RegisterLoRATrainer`, `sample_synthetic_live_sym_state` (MLX v4/v4.1 training & calibration)
  - `ShieldCompiler`, `Cartridge`, `CircuitBuilder`, `LagrangeCompiler` (Ring-0 deterministic shields)
"""
from __future__ import annotations

import os


from register_lora.config import (
    BackboneSpec,
    RegisterLoRAConfig,
    detect_mlx_backbone,
    detect_torch_backbone,
    install_transformers_mlx_compat_shim,
)
from register_lora.state import SymState, load_sym_state, save_sym_state

__version__ = "0.4.1"


def __getattr__(name: str):
    """Lazy backend imports so `import register_lora` stays lightweight and backend-independent."""
    if name in ("RegisterLoRAMLX", "setup_mlx_device"):
        install_transformers_mlx_compat_shim()
        from register_lora import mlx_engine

        return getattr(mlx_engine, name)
    if name in ("RegisterLoRATorch", "RegisterLoRAAdapterTorch"):
        from register_lora import torch_engine

        return getattr(torch_engine, name)
    if name in (
        "RegisterLoRATrainer",
        "FrozenPrefixCache",
        "FrozenChunkPoolCache",
        "sample_synthetic_live_sym_state",
    ):
        install_transformers_mlx_compat_shim()
        from register_lora import trainer

        return getattr(trainer, name)
    if name in ("ShieldCompiler", "Cartridge", "CircuitBuilder", "LagrangeCompiler"):
        from register_lora import shields

        return getattr(shields, name)
    raise AttributeError(f"module 'register_lora' has no attribute {name!r}")


__all__ = [
    "__version__",
    "RegisterLoRAConfig",
    "BackboneSpec",
    "SymState",
    "save_sym_state",
    "load_sym_state",
    "RegisterLoRAMLX",
    "RegisterLoRATorch",
    "RegisterLoRATrainer",
    "sample_synthetic_live_sym_state",
    "ShieldCompiler",
    "Cartridge",
    "CircuitBuilder",
    "LagrangeCompiler",
    "detect_mlx_backbone",
    "detect_torch_backbone",
]
