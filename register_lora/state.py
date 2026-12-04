"""Backend-Agnostic `16.04 KB` (`16,428 B`) Dual-Bank Working Memory State (`register_lora/state.py`).

`SymState` holds the complete persistent Zero-KV working memory carried across arbitrarily
many KV-evicted chunks (`2K -> 128K+` tokens) and seamlessly crosses `MLX <-> NumPy <-> PyTorch`
boundaries via sub-millisecond `.safetensors` serialization (`16.36 KB` on disk):
  - `M`:        `float32[B, H_m=4, d_v=4, d_k=256]`  (16,384 B) — Associative Delta-Matrix Bank
  - `h_alu`:    `float32[B, 1, n_ch=10]`            (40 B)     — Discrete Scalar/Phase ALU Bank
  - `n_chunks`: `float32[B, 1]`                     (4 B)      — Ingested Chunk Counter
  - Total raw bytes (`B = 1`): **16,428 bytes (16.04 KB)** exact.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def _is_mlx_array(x: Any) -> bool:
    return type(x).__module__.startswith("mlx.")


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _to_numpy_f32(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.float32)
    if _is_mlx_array(x):
        import mlx.core as mx

        mx.eval(x)
        return np.ascontiguousarray(np.asarray(x.astype(mx.float32)), dtype=np.float32)
    if _is_torch_tensor(x):
        return np.ascontiguousarray(x.detach().to(dtype=_torch_f32()).cpu().numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32), dtype=np.float32)


def _torch_f32():
    import torch

    return torch.float32


@dataclass
class SymState:
    """Backend-agnostic `16.04 KB` (`16,428 B`) float32 dual-bank working memory."""

    M: Any  # float32[B, H_m=4, d_v=4, d_k=256]
    h_alu: Any  # float32[B, 1, n_ch=10]
    n_chunks: Any  # float32[B, 1]

    @classmethod
    def zeros(
        cls,
        batch_size: int = 1,
        n_heads: int = 4,
        d_v: int = 4,
        d_k: int = 256,
        n_ch: int = 10,
        backend: str = "numpy",
        device: Optional[Any] = None,
    ) -> "SymState":
        b = backend.lower()
        if b == "mlx":
            import mlx.core as mx

            return cls(
                M=mx.zeros((batch_size, n_heads, d_v, d_k), dtype=mx.float32),
                h_alu=mx.zeros((batch_size, 1, n_ch), dtype=mx.float32),
                n_chunks=mx.zeros((batch_size, 1), dtype=mx.float32),
            )
        if b == "torch":
            import torch

            dev = torch.device(device) if device is not None else torch.device("cpu")
            return cls(
                M=torch.zeros((batch_size, n_heads, d_v, d_k), dtype=torch.float32, device=dev),
                h_alu=torch.zeros((batch_size, 1, n_ch), dtype=torch.float32, device=dev),
                n_chunks=torch.zeros((batch_size, 1), dtype=torch.float32, device=dev),
            )
        return cls(
            M=np.zeros((batch_size, n_heads, d_v, d_k), dtype=np.float32),
            h_alu=np.zeros((batch_size, 1, n_ch), dtype=np.float32),
            n_chunks=np.zeros((batch_size, 1), dtype=np.float32),
        )

    @property
    def backend(self) -> str:
        if _is_mlx_array(self.M):
            return "mlx"
        if _is_torch_tensor(self.M):
            return "torch"
        return "numpy"

    @property
    def batch_size(self) -> int:
        return int(self.M.shape[0])

    def nbytes(self) -> int:
        if _is_torch_tensor(self.M):
            return int(
                self.M.numel() * self.M.element_size()
                + self.h_alu.numel() * self.h_alu.element_size()
                + self.n_chunks.numel() * self.n_chunks.element_size()
            )
        return int(self.M.nbytes + self.h_alu.nbytes + self.n_chunks.nbytes)

    def eval(self) -> None:
        if _is_mlx_array(self.M):
            import mlx.core as mx

            mx.eval(self.M, self.h_alu, self.n_chunks)

    def clone(self) -> "SymState":
        b = self.backend
        if b == "mlx":
            import mlx.core as mx

            return SymState(M=mx.array(self.M), h_alu=mx.array(self.h_alu), n_chunks=mx.array(self.n_chunks))
        if b == "torch":
            return SymState(M=self.M.clone(), h_alu=self.h_alu.clone(), n_chunks=self.n_chunks.clone())
        return SymState(M=self.M.copy(), h_alu=self.h_alu.copy(), n_chunks=self.n_chunks.copy())

    def to_numpy(self) -> "SymState":
        return SymState(
            M=_to_numpy_f32(self.M),
            h_alu=_to_numpy_f32(self.h_alu),
            n_chunks=_to_numpy_f32(self.n_chunks),
        )

    def to_mlx(self) -> "SymState":
        if _is_mlx_array(self.M):
            return self
        import mlx.core as mx

        np_s = self.to_numpy()
        return SymState(
            M=mx.array(np_s.M, dtype=mx.float32),
            h_alu=mx.array(np_s.h_alu, dtype=mx.float32),
            n_chunks=mx.array(np_s.n_chunks, dtype=mx.float32),
        )

    def to_torch(self, device: Optional[Any] = None) -> "SymState":
        import torch

        dev = torch.device(device) if device is not None else None
        if _is_torch_tensor(self.M):
            if dev is None or self.M.device == dev:
                return SymState(
                    M=self.M.float(),
                    h_alu=self.h_alu.float(),
                    n_chunks=self.n_chunks.float(),
                )
            return SymState(
                M=self.M.to(device=dev, dtype=torch.float32),
                h_alu=self.h_alu.to(device=dev, dtype=torch.float32),
                n_chunks=self.n_chunks.to(device=dev, dtype=torch.float32),
            )
        np_s = self.to_numpy()
        M_t = torch.from_numpy(np_s.M)
        h_t = torch.from_numpy(np_s.h_alu)
        n_t = torch.from_numpy(np_s.n_chunks)
        if dev is not None:
            M_t = M_t.to(dev)
            h_t = h_t.to(dev)
            n_t = n_t.to(dev)
        return SymState(M=M_t, h_alu=h_t, n_chunks=n_t)

    def occupancy(self) -> np.ndarray:
        """Per-head Frobenius set occupancy `||M[b, h]||_F^2` as `float32[B, H]`."""
        M_np = _to_numpy_f32(self.M)
        return np.sum(M_np * M_np, axis=(-2, -1)).astype(np.float32)

    def cosine_similarity(self, other: "SymState") -> Dict[str, float]:
        """Compute cosine similarity & max abs diff of `(M, h_alu)` against another `SymState`."""
        a = self.to_numpy()
        b = other.to_numpy()
        ma, mb = a.M.ravel(), b.M.ravel()
        na, nb = float(np.linalg.norm(ma)), float(np.linalg.norm(mb))
        cos_m = 1.0 if (na < 1e-12 and nb < 1e-12) else float(np.dot(ma, mb) / max(na * nb, 1e-12))

        ha, hb = a.h_alu.ravel(), b.h_alu.ravel()
        nha, nhb = float(np.linalg.norm(ha)), float(np.linalg.norm(hb))
        cos_h = 1.0 if (nha < 1e-12 and nhb < 1e-12) else float(np.dot(ha, hb) / max(nha * nhb, 1e-12))
        return {
            "cos_M": cos_m,
            "max_abs_M": float(np.max(np.abs(a.M - b.M))),
            "cos_h_alu": cos_h,
            "max_abs_h_alu": float(np.max(np.abs(a.h_alu - b.h_alu))),
        }

    def save(self, path: Union[str, Path], metadata: Optional[Dict[str, str]] = None) -> int:
        """Serialize `16.04 KB` float32 `SymState` to disk as a portable `.safetensors` file."""
        return save_sym_state(self, path, metadata=metadata)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        backend: str = "numpy",
        device: Optional[Any] = None,
    ) -> "SymState":
        """Load `16.04 KB` float32 `SymState` from `.safetensors` into numpy, MLX, or PyTorch."""
        return load_sym_state(path, backend=backend, device=device)


def save_sym_state(
    state: SymState,
    path: Union[str, Path],
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Serialize `16.04 KB` float32 `SymState` to `.safetensors` (exact v4-compatible schema)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np_s = state.to_numpy()
    tensors = {
        "M": np_s.M,
        "h_alu": np_s.h_alu,
        "n_chunks": np_s.n_chunks,
    }
    meta: Dict[str, str] = {
        "format": "register_lora_v4_sym_cache",
        "sdk_version": "0.4.1",
        "M_shape": json.dumps(list(tensors["M"].shape)),
        "h_alu_shape": json.dumps(list(tensors["h_alu"].shape)),
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
    save_file(tensors, str(path), metadata=meta)
    return path.stat().st_size


def load_sym_state(
    path: Union[str, Path],
    backend: str = "numpy",
    device: Optional[Any] = None,
) -> SymState:
    """Load `16.04 KB` float32 `SymState` from `.safetensors` into requested backend."""
    path = Path(path)
    with safe_open(str(path), framework="numpy") as f:
        M = np.ascontiguousarray(f.get_tensor("M"), dtype=np.float32)
        h_alu = np.ascontiguousarray(f.get_tensor("h_alu"), dtype=np.float32)
        n_chunks = np.ascontiguousarray(f.get_tensor("n_chunks"), dtype=np.float32)
    st = SymState(M=M, h_alu=h_alu, n_chunks=n_chunks)
    b = backend.lower()
    if b == "mlx":
        out = st.to_mlx()
        out.eval()
        return out
    if b == "torch":
        return st.to_torch(device=device)
    return st
