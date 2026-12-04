"""Apples-to-Apples PyTorch CUDA Recurrent & State-Space Baselines (`baselines.py`).

100% Bitter-Lesson pure baseline implementations:
  1. `MatchedLoRATorch`: Parameter-matched float32 LoRA (`±3%` of `RegisterLoRA` on every backbone:
     `Qwen3.5-0.8B`, `Granite-3.1-2B`, `Qwen2.5-7B-Instruct`) supporting four inference modes:
       - `Zero-KV` (evict cache after every chunk)
       - `Sliding-4K` (retain trailing 4,096-token window)
       - `Full-KV` (retain full KV cache across all chunks)
       - `Native-SSM Carry` (on `Qwen3.5`: retain all 18 native GatedDeltaNet recurrent states
         across chunks while evicting all 6 Full-Attention KV caches at chunk boundaries!)
  2. `RMTLoRATorch` (Recurrent Memory Transformer — Bulatov et al., NeurIPS 2022 / BABILong 2024):
       - Carries `M_mem = 16` continuous soft-prompt memory vectors (`bfloat16[B, 16, D]`,
         `32.0 KB` on `0.8B` and `112.0 KB` on `7.6B`) chunk-to-chunk while evicting all token KV caches.
       - Residual gated memory update `mem_next = LayerNorm(mem_prev + gate * proj(h_write))`
         calibrated to embedding RMS norm so gradients flow cleanly through chunk-to-chunk BPTT.
       - Low-rank LoRA adapters calibrated so total trainable parameters (`init_mem + write_queries +
         mem_update + LoRA`) match `RegisterLoRA` within `±3%` on every backbone.
  3. `stock_generate_greedy_torch` & cache byte accounting helpers.
"""
from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.numpy import save_file

from benchmarks.register_lora_torch import BackboneSpec, detect_torch_backbone
from benchmarks.torch_trainer import (
    cleanup_torch,
    collate_general_batch_torch,
    get_peak_vram_gib,
    reset_peak_vram,
)


# ==============================================================================
# Shared Cache Introspection & Selective Full-Attention KV Eviction (Native-SSM)
# ==============================================================================


def _tensor_container_nbytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_tensor_container_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_container_nbytes(v) for v in obj)
    return 0


def cache_nbytes_torch(pkv: Any) -> Dict[str, int]:
    """Return exact total, FA-KV, and SSM-state bytes in a HuggingFace `past_key_values` cache."""
    if pkv is None:
        return {"total_bytes": 0, "fa_kv_bytes": 0, "ssm_bytes": 0}

    fa_bytes = 0
    ssm_bytes = 0

    if hasattr(pkv, "layers"):
        for ly in pkv.layers:
            if hasattr(ly, "recurrent_states") or hasattr(ly, "conv_states"):
                for attr in ("conv_states", "recurrent_states"):
                    ssm_bytes += _tensor_container_nbytes(getattr(ly, attr, None))
            else:
                for attr in ("keys", "values"):
                    fa_bytes += _tensor_container_nbytes(getattr(ly, attr, None))
    else:
        # transformers 4.x DynamicCache / HybridCache layout
        for attr in ("key_cache", "value_cache"):
            fa_bytes += _tensor_container_nbytes(getattr(pkv, attr, None))
        for attr in ("conv_states", "recurrent_states"):
            ssm_bytes += _tensor_container_nbytes(getattr(pkv, attr, None))

    return {
        "total_bytes": fa_bytes + ssm_bytes,
        "fa_kv_bytes": fa_bytes,
        "ssm_bytes": ssm_bytes,
    }


def evict_fa_kv_keep_ssm_torch(pkv: Any) -> int:
    """Evict ALL Full-Attention KV cache entries while preserving ALL native SSM recurrent states.

    Returns exact preserved native SSM bytes. Works across both transformers 4.57+ and 5.x caches.
    """
    if pkv is None:
        return 0
    if hasattr(pkv, "layers"):
        for ly in pkv.layers:
            if hasattr(ly, "keys") and not hasattr(ly, "recurrent_states"):
                if hasattr(ly, "crop"):
                    try:
                        ly.crop(0)
                    except Exception:
                        pass
                ly.keys = None
                ly.values = None
                if hasattr(ly, "is_initialized"):
                    ly.is_initialized = False
    else:
        if hasattr(pkv, "key_cache") and isinstance(pkv.key_cache, list):
            for i in range(len(pkv.key_cache)):
                if isinstance(pkv.key_cache[i], torch.Tensor):
                    pkv.key_cache[i] = pkv.key_cache[i][:, :, :0, :]
        if hasattr(pkv, "value_cache") and isinstance(pkv.value_cache, list):
            for i in range(len(pkv.value_cache)):
                if isinstance(pkv.value_cache[i], torch.Tensor):
                    pkv.value_cache[i] = pkv.value_cache[i][:, :, :0, :]
    info = cache_nbytes_torch(pkv)
    return info["ssm_bytes"]


def truncate_kv_cache_torch(pkv: Any, max_tokens: int) -> None:
    """Keep only the most recent `max_tokens` KV entries in a DynamicCache (for Sliding-4K)."""
    if pkv is None:
        return
    if hasattr(pkv, "layers"):
        for ly in pkv.layers:
            if hasattr(ly, "keys") and isinstance(ly.keys, torch.Tensor) and ly.keys.shape[-2] > max_tokens:
                ly.keys = ly.keys[:, :, -max_tokens:, :].contiguous()
                ly.values = ly.values[:, :, -max_tokens:, :].contiguous()
    elif hasattr(pkv, "key_cache"):
        for i in range(len(pkv.key_cache)):
            if isinstance(pkv.key_cache[i], torch.Tensor) and pkv.key_cache[i].shape[-2] > max_tokens:
                pkv.key_cache[i] = pkv.key_cache[i][:, :, -max_tokens:, :].contiguous()
                pkv.value_cache[i] = pkv.value_cache[i][:, :, -max_tokens:, :].contiguous()


# ==============================================================================
# Float32 LoRA Linear & Parameter-Budget Calibrator
# ==============================================================================


class Float32LoRALinearTorch(nn.Module):
    """Standard float32 LoRA wrapper (uniform A, exact zero-init B) around a frozen nn.Linear."""

    def __init__(self, base_linear: nn.Linear, r: int = 1, alpha: float = 2.0):
        super().__init__()
        out_features, in_features = base_linear.weight.shape
        dev = base_linear.weight.device
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.in_features = int(in_features)
        self.out_features = int(out_features)

        init_scale = 1.0 / math.sqrt(float(in_features))
        self.lora_a = nn.Parameter(
            torch.empty((in_features, self.r), dtype=torch.float32, device=dev).uniform_(-init_scale, init_scale)
        )
        self.lora_b = nn.Parameter(torch.zeros((self.r, out_features), dtype=torch.float32, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_linear(x)
        delta = (x.float() @ self.lora_a) @ self.lora_b
        return y + (self.scale * delta).to(dtype=y.dtype)


def _enumerate_lora_targets(text_model: nn.Module) -> List[Tuple[int, nn.Module, str, nn.Linear]]:
    """Collect candidate attention linear projections across all transformer layers."""
    targets: List[Tuple[int, nn.Module, str, nn.Linear]] = []
    for l_idx, layer in enumerate(text_model.layers):
        if hasattr(layer, "linear_attn"):
            attn = layer.linear_attn
            for attr in ("in_proj_qkv", "out_proj", "in_proj_a", "in_proj_b"):
                mod = getattr(attn, attr, None)
                if isinstance(mod, nn.Linear):
                    targets.append((l_idx, attn, attr, mod))
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, attr, None)
                if isinstance(mod, nn.Linear):
                    targets.append((l_idx, attn, attr, mod))
    return targets


def _calibrate_lora_plan(
    targets: List[Tuple[int, nn.Module, str, nn.Linear]],
    target_params: int,
) -> List[Tuple[nn.Module, str, nn.Linear, int]]:
    """Deterministically pick integer ranks `r >= 0` per projection matching `target_params` within <= 1.5%."""
    if target_params <= 0 or not targets:
        return []

    unit_costs = [int(mod.in_features + mod.out_features) for _, _, _, mod in targets]
    sum_r1 = sum(unit_costs)

    if sum_r1 <= target_params:
        # Start with uniform base rank across all attention projections, then add +1 rank greedily
        base_r = max(1, target_params // sum_r1)
        ranks = [base_r] * len(targets)
        cur = base_r * sum_r1
        # Prioritize upper layers & q/v projections for residual rank slots
        priority = sorted(
            range(len(targets)),
            key=lambda i: (
                0 if targets[i][2] in ("q_proj", "v_proj", "in_proj_qkv", "out_proj") else 1,
                -targets[i][0],
            ),
        )
        for i in priority:
            if cur + unit_costs[i] <= int(target_params * 1.015):
                ranks[i] += 1
                cur += unit_costs[i]
            if abs(cur - target_params) <= max(2048, int(0.008 * target_params)):
                break
        return [
            (parent, attr, mod, r)
            for (_, parent, attr, mod), r in zip(targets, ranks)
            if r > 0
        ]

    # When target_params < sum_r1 (e.g., RMT-LoRA residual budget after soft-prompt memory params):
    # First select q/v/in_proj_qkv/out_proj across evenly spaced layers, then fill remaining budget cleanly.
    selected = [0] * len(targets)
    cur = 0
    # Pass 1: priority projections (q_proj, v_proj, out_proj, in_proj_qkv) from top layers down
    order = sorted(
        range(len(targets)),
        key=lambda i: (
            0 if targets[i][2] in ("q_proj", "v_proj", "out_proj") else (1 if targets[i][2] in ("k_proj", "o_proj", "in_proj_qkv") else 2),
            (targets[i][0] * 7) % max(len(targets), 1),
        ),
    )
    for i in order:
        if cur + unit_costs[i] <= int(target_params * 1.015):
            selected[i] = 1
            cur += unit_costs[i]
    # Pass 2: if still short, bump rank on selected q/v projections
    for i in order:
        if cur >= int(target_params * 0.985):
            break
        if selected[i] > 0 and cur + unit_costs[i] <= int(target_params * 1.015):
            selected[i] += 1
            cur += unit_costs[i]
    return [
        (parent, attr, mod, r)
        for (_, parent, attr, mod), r in zip(targets, selected)
        if r > 0
    ]


# ==============================================================================
# Baseline 1: MatchedLoRATorch (Zero-KV, Sliding-4K, Full-KV, Native-SSM Carry)
# ==============================================================================


class MatchedLoRATorch(nn.Module):
    """Parameter-matched float32 LoRA baseline cleanly wrapping any frozen HF causal LM."""

    def __init__(
        self,
        hf_model: nn.Module,
        tokenizer: Any = None,
        target_params: Optional[int] = None,
        r: int = 1,
        alpha: float = 2.0,
    ):
        super().__init__()
        self.hf_model = hf_model
        self.tok = tokenizer
        self.spec, self.text_model = detect_torch_backbone(hf_model, tokenizer=tokenizer)
        self.device = next(hf_model.parameters()).device

        for p in self.hf_model.parameters():
            p.requires_grad_(False)

        self._orig_linears: List[Tuple[nn.Module, str, nn.Linear]] = []
        self.lora_modules = nn.ModuleList()

        targets = _enumerate_lora_targets(self.text_model)
        if target_params is None:
            plan = [(parent, attr, mod, int(r)) for _, parent, attr, mod in targets]
        else:
            plan = _calibrate_lora_plan(targets, int(target_params))

        for parent, attr, orig, rank in plan:
            wrapped = Float32LoRALinearTorch(orig, r=rank, alpha=max(alpha, 2.0 * rank))
            self._orig_linears.append((parent, attr, orig))
            setattr(parent, attr, wrapped)
            self.lora_modules.append(wrapped)

    def trainable_parameters_list(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for m in self.lora_modules:
            params.append(m.lora_a)
            params.append(m.lora_b)
        return params

    def trainable_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.trainable_parameters_list())

    def reset_lora_parameters(self, seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            for m in self.lora_modules:
                init_scale = 1.0 / math.sqrt(float(m.in_features))
                m.lora_a.uniform_(-init_scale, init_scale)
                m.lora_b.zero_()

    def detach_from_base(self) -> None:
        for parent, attr, orig in self._orig_linears:
            setattr(parent, attr, orig)
        self._orig_linears.clear()
        self.lora_modules = nn.ModuleList()
        for p in self.hf_model.parameters():
            p.requires_grad_(False)
        self.hf_model.eval()

    def save_lora(self, path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, np.ndarray] = {}
        for i, m in enumerate(self.lora_modules):
            tensors[f"lora.{i}.a"] = np.ascontiguousarray(m.lora_a.detach().float().cpu().numpy(), dtype=np.float32)
            tensors[f"lora.{i}.b"] = np.ascontiguousarray(m.lora_b.detach().float().cpu().numpy(), dtype=np.float32)
        meta = {
            "kind": "matched_lora_torch",
            "backbone": self.spec.family,
            "trainable_params": str(self.trainable_param_count()),
        }
        if metadata:
            for k, v in metadata.items():
                meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        save_file(tensors, str(path), metadata=meta)
        return path.stat().st_size

    @torch.inference_mode()
    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        past_key_values: Any = None,
        max_tokens: int = 44,
        stop_token_ids: Optional[set[int]] = None,
        stop_on_close_brace: bool = False,
        stop_on_newline: bool = False,
        prefill_chunk_size: int = 2048,
    ) -> Tuple[str, List[int], Any]:
        if stop_token_ids is None:
            stop_token_ids = set(self.spec.stop_token_ids)

        ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        pkv = past_key_values
        n = int(ids.shape[1])
        pos = 0
        while n - pos > prefill_chunk_size:
            out = self.hf_model(input_ids=ids[:, pos : pos + prefill_chunk_size], past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            pos += prefill_chunk_size

        out = self.hf_model(input_ids=ids[:, pos:], past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

        out_ids: List[int] = []
        for step in range(max_tokens):
            tid = int(next_tok.item())
            if tid in stop_token_ids:
                break
            out_ids.append(tid)
            if self.tok is not None:
                tok_str = self.tok.decode([tid], skip_special_tokens=False)
                if stop_on_close_brace and "}" in tok_str:
                    break
                if stop_on_newline and "\n" in tok_str and len(out_ids) >= 1:
                    break
            if step + 1 == max_tokens:
                break
            out_step = self.hf_model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
            pkv = out_step.past_key_values
            next_tok = torch.argmax(out_step.logits[:, -1, :], dim=-1, keepdim=True)

        text = self.tok.decode(out_ids, skip_special_tokens=False) if self.tok else ""
        return text, out_ids, pkv


def _collate_full_kv_torch(
    batch: List[Tuple[List[int], List[int]]], pad_id: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(batch)
    max_len = max(len(ids) for ids, _ in batch)
    arr = np.full((B, max_len), pad_id, dtype=np.int64)
    bi, ti, tg = [], [], []
    for b, (ids, lmask) in enumerate(batch):
        arr[b, : len(ids)] = ids
        for pos in range(len(ids) - 1):
            if lmask[pos + 1] == 1:
                bi.append(b)
                ti.append(pos)
                tg.append(ids[pos + 1])
    return (
        torch.from_numpy(arr).to(device),
        torch.tensor(bi, dtype=torch.long, device=device),
        torch.tensor(ti, dtype=torch.long, device=device),
        torch.tensor(tg, dtype=torch.long, device=device),
    )


def train_matched_lora_torch(
    model: MatchedLoRATorch,
    train_items: List[Tuple[List[int], List[int]]],
    gen_pool: List[List[int]],
    steps: int = 240,
    batch_size: int = 4,
    micro_batch_size: int = 2,
    lr: float = 6e-4,
    seed: int = 101,
    ckpt_name: str = "matched_lora",
    save_path: Optional[Union[str, Path]] = None,
    use_grad_checkpointing: bool = True,
    log_every: int = 40,
) -> Dict[str, Any]:
    reset_peak_vram()
    model.reset_lora_parameters(seed)
    pad_id = model.spec.pad_token_id
    dev = model.device

    if use_grad_checkpointing and hasattr(model.hf_model, "gradient_checkpointing_enable"):
        model.hf_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.hf_model.enable_input_require_grads()
        model.hf_model.train()

    params = model.trainable_parameters_list()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    brng = random.Random(seed)
    grng = random.Random(seed + 999)
    accum = max(1, batch_size // micro_batch_size)
    warmup = min(20, max(5, steps // 15))

    t0 = time.perf_counter()
    task_losses: List[float] = []
    n_tokens_total = 0

    for st in range(steps):
        if st < warmup:
            lr_now = lr * (st + 1) / warmup
        else:
            p2 = (st - warmup) / max(steps - warmup, 1)
            lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p2)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        is_gen = (st % 10 == 9) and (len(gen_pool) >= batch_size)
        if is_gen:
            b_seqs = grng.sample(gen_pool, batch_size)
            lv_acc = 0.0
            for mb in range(accum):
                sub_seqs = b_seqs[mb * micro_batch_size : (mb + 1) * micro_batch_size]
                if not sub_seqs:
                    continue
                ids, bi, ti, tg = collate_general_batch_torch(sub_seqs, pad_id, grng, dev)
                out = model.text_model(input_ids=ids[:, :-1], use_cache=False)
                h_sup = out.last_hidden_state[bi, ti, :]
                logits = model.hf_model.lm_head(h_sup).float()
                if model.spec.logits_scaling != 1.0:
                    logits = logits / model.spec.logits_scaling
                loss = F.cross_entropy(logits, tg) / float(accum)
                loss.backward()
                n_tokens_total += int(ids.numel())
                lv_acc += float(loss.detach().item())
            lv = lv_acc
        else:
            batch = brng.sample(train_items, min(batch_size, len(train_items)))
            lv_acc = 0.0
            for mb in range(accum):
                sub = batch[mb * micro_batch_size : (mb + 1) * micro_batch_size]
                if not sub:
                    continue
                ids, bi, ti, tg = _collate_full_kv_torch(sub, pad_id, dev)
                if len(tg) == 0:
                    continue
                out = model.text_model(input_ids=ids[:, :-1], use_cache=False)
                h_sup = out.last_hidden_state[bi, ti, :]
                logits = model.hf_model.lm_head(h_sup).float()
                if model.spec.logits_scaling != 1.0:
                    logits = logits / model.spec.logits_scaling
                l_sub = F.cross_entropy(logits, tg) / float(accum)
                l_sub.backward()
                lv_acc += float(l_sub.detach().item())
                n_tokens_total += int(ids.numel())
            lv = lv_acc

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if not is_gen:
            task_losses.append(lv)

        if (st + 1) % max(1, log_every) == 0 or st + 1 == steps:
            rec = sum(task_losses[-20:]) / max(len(task_losses[-20:]), 1)
            print(
                f"  [{ckpt_name} | MatchedLoRA-PT] step {st+1:3d}/{steps} | loss={rec:.4f} | "
                f"lr={lr_now:.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if use_grad_checkpointing and hasattr(model.hf_model, "gradient_checkpointing_disable"):
        model.hf_model.gradient_checkpointing_disable()
    model.hf_model.eval()
    dt = time.perf_counter() - t0
    peak_gib = get_peak_vram_gib()
    ckpt_kb = None
    if save_path is not None:
        nb = model.save_lora(save_path, metadata={"ckpt_name": ckpt_name, "seed": seed, "steps": steps})
        ckpt_kb = round(nb / 1024.0, 2)
    del opt
    cleanup_torch()

    return {
        "ckpt_name": ckpt_name,
        "backbone": model.spec.family,
        "trainable_params": model.trainable_param_count(),
        "ckpt_path": str(save_path) if save_path is not None else None,
        "ckpt_kb": ckpt_kb,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "train_seconds": round(dt, 2),
        "tokens_processed": n_tokens_total,
        "peak_vram_gib": round(peak_gib, 3),
        "init_task_loss": round(task_losses[0], 4) if task_losses else None,
        "final_task_loss": round(sum(task_losses[-20:]) / max(len(task_losses[-20:]), 1), 4) if task_losses else None,
    }


# ==============================================================================
# Baseline 2: RMTLoRATorch (Recurrent Memory Transformer, M_mem=16, Zero-KV)
# ==============================================================================


class RMTLoRATorch(nn.Module):
    """Recurrent Memory Transformer (`M_mem=16` soft-prompt memory vectors) + Parameter-Matched LoRA.

    State footprint (`bfloat16[1, 16, D]`):
      - `Qwen3.5-0.8B` (`D=1024`): `32,768 B` (`32.0 KB`)
      - `Qwen2.5-7B` (`D=3584`): `114,688 B` (`112.0 KB`)
    All regular token KV caches are evicted after every chunk!
    """

    def __init__(
        self,
        hf_model: nn.Module,
        tokenizer: Any = None,
        target_params: Optional[int] = None,
        n_mem_tokens: int = 16,
        mem_bottleneck: int = 32,
        lora_alpha: float = 2.0,
    ):
        super().__init__()
        self.hf_model = hf_model
        self.tok = tokenizer
        self.spec, self.text_model = detect_torch_backbone(hf_model, tokenizer=tokenizer)
        self.device = next(hf_model.parameters()).device
        self.base_dtype = next(hf_model.parameters()).dtype
        self.d_model = self.spec.d_model
        self.n_mem_tokens = int(n_mem_tokens)
        self.mem_bottleneck = int(mem_bottleneck)

        for p in self.hf_model.parameters():
            p.requires_grad_(False)

        # Calibrate embedding RMS scale so soft-prompt memory vectors match token embedding magnitude
        with torch.no_grad():
            emb_w = self.text_model.embed_tokens.weight.float()
            rms = float(torch.sqrt(torch.mean(emb_w * emb_w)).item())
            self._emb_rms = max(rms * self.spec.embedding_multiplier, 1e-3)

        self.init_mem = nn.Parameter(
            torch.empty((1, self.n_mem_tokens, self.d_model), dtype=torch.float32, device=self.device)
        )
        self.write_queries = nn.Parameter(
            torch.empty((1, self.n_mem_tokens, self.d_model), dtype=torch.float32, device=self.device)
        )
        self.mem_down = nn.Linear(self.d_model, self.mem_bottleneck, bias=False, device=self.device, dtype=torch.float32)
        self.mem_up = nn.Linear(self.mem_bottleneck, self.d_model, bias=False, device=self.device, dtype=torch.float32)
        self.mem_gate = nn.Linear(self.mem_bottleneck, 1, bias=True, device=self.device, dtype=torch.float32)
        self.mem_ln = nn.LayerNorm(self.d_model, device=self.device, dtype=torch.float32)

        mem_params = (
            self.init_mem.numel()
            + self.write_queries.numel()
            + sum(p.numel() for p in self.mem_down.parameters())
            + sum(p.numel() for p in self.mem_up.parameters())
            + sum(p.numel() for p in self.mem_gate.parameters())
            + sum(p.numel() for p in self.mem_ln.parameters())
        )

        self._orig_linears: List[Tuple[nn.Module, str, nn.Linear]] = []
        self.lora_modules = nn.ModuleList()

        targets = _enumerate_lora_targets(self.text_model)
        rem_budget = max(0, int(target_params) - int(mem_params)) if target_params is not None else int(mem_params)
        plan = _calibrate_lora_plan(targets, rem_budget)
        for parent, attr, orig, rank in plan:
            wrapped = Float32LoRALinearTorch(orig, r=rank, alpha=max(lora_alpha, 2.0 * rank))
            self._orig_linears.append((parent, attr, orig))
            setattr(parent, attr, wrapped)
            self.lora_modules.append(wrapped)

        self.reset_rmt_parameters(seed=101)

    @property
    def state_nbytes(self) -> int:
        """Carried `bfloat16[1, M_mem, D]` memory state bytes (`32 KB` on 0.8B, `112 KB` on 7.6B)."""
        return int(self.n_mem_tokens * self.d_model * 2)

    def trainable_parameters_list(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.init_mem, self.write_queries]
        for mod in (self.mem_down, self.mem_up, self.mem_gate, self.mem_ln):
            params.extend(list(mod.parameters()))
        for m in self.lora_modules:
            params.append(m.lora_a)
            params.append(m.lora_b)
        return params

    def trainable_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.trainable_parameters_list())

    def reset_rmt_parameters(self, seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            self.init_mem.normal_(0.0, self._emb_rms)
            self.write_queries.normal_(0.0, self._emb_rms)
            nn.init.normal_(self.mem_down.weight, std=1.0 / math.sqrt(self.d_model))
            nn.init.normal_(self.mem_up.weight, std=0.05 / math.sqrt(self.mem_bottleneck))
            nn.init.zeros_(self.mem_gate.weight)
            nn.init.constant_(self.mem_gate.bias, -1.0)
            nn.init.ones_(self.mem_ln.weight)
            nn.init.zeros_(self.mem_ln.bias)
            for m in self.lora_modules:
                init_scale = 1.0 / math.sqrt(float(m.in_features))
                m.lora_a.uniform_(-init_scale, init_scale)
                m.lora_b.zero_()

    def detach_from_base(self) -> None:
        for parent, attr, orig in self._orig_linears:
            setattr(parent, attr, orig)
        self._orig_linears.clear()
        self.lora_modules = nn.ModuleList()
        for p in self.hf_model.parameters():
            p.requires_grad_(False)
        self.hf_model.eval()

    def save_rmt(self, path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, np.ndarray] = {
            "init_mem": np.ascontiguousarray(self.init_mem.detach().float().cpu().numpy(), dtype=np.float32),
            "write_queries": np.ascontiguousarray(self.write_queries.detach().float().cpu().numpy(), dtype=np.float32),
            "mem_down.weight": np.ascontiguousarray(self.mem_down.weight.detach().float().cpu().numpy(), dtype=np.float32),
            "mem_up.weight": np.ascontiguousarray(self.mem_up.weight.detach().float().cpu().numpy(), dtype=np.float32),
            "mem_gate.weight": np.ascontiguousarray(self.mem_gate.weight.detach().float().cpu().numpy(), dtype=np.float32),
            "mem_gate.bias": np.ascontiguousarray(self.mem_gate.bias.detach().float().cpu().numpy(), dtype=np.float32),
            "mem_ln.weight": np.ascontiguousarray(self.mem_ln.weight.detach().float().cpu().numpy(), dtype=np.float32),
            "mem_ln.bias": np.ascontiguousarray(self.mem_ln.bias.detach().float().cpu().numpy(), dtype=np.float32),
        }
        for i, m in enumerate(self.lora_modules):
            tensors[f"lora.{i}.a"] = np.ascontiguousarray(m.lora_a.detach().float().cpu().numpy(), dtype=np.float32)
            tensors[f"lora.{i}.b"] = np.ascontiguousarray(m.lora_b.detach().float().cpu().numpy(), dtype=np.float32)
        meta = {
            "kind": "rmt_lora_torch",
            "backbone": self.spec.family,
            "n_mem_tokens": str(self.n_mem_tokens),
            "state_bytes": str(self.state_nbytes),
            "trainable_params": str(self.trainable_param_count()),
        }
        if metadata:
            for k, v in metadata.items():
                meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        save_file(tensors, str(path), metadata=meta)
        return path.stat().st_size

    def make_init_memory(self, batch_size: int = 1) -> torch.Tensor:
        return self.init_mem.expand(batch_size, -1, -1).contiguous()

    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.text_model.embed_tokens(input_ids)
        if self.spec.embedding_multiplier != 1.0:
            x = x * self.spec.embedding_multiplier
        return x

    def _update_mem(self, mem_prev: torch.Tensor, h_write: torch.Tensor) -> torch.Tensor:
        h_mid = F.silu(self.mem_down(h_write.float()))
        g = torch.sigmoid(self.mem_gate(h_mid))  # [B, M, 1]
        delta = self.mem_up(h_mid) * g
        # Residual LayerNorm scaled to backbone embedding RMS so prepended memory stays in-distribution
        return self.mem_ln(mem_prev.float() + delta) * self._emb_rms

    def step_chunk(
        self,
        mem_prev: torch.Tensor,
        chunk_ids: torch.Tensor,
        tok_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process one chunk with `[mem_prev, chunk_embeds, write_queries]`, evict all KV, return `mem_next`."""
        B, T = chunk_ids.shape
        M = self.n_mem_tokens
        ch_emb = self._embed_ids(chunk_ids)
        mem_in = mem_prev.to(dtype=ch_emb.dtype)
        wq = self.write_queries.expand(B, -1, -1).to(dtype=ch_emb.dtype)
        inp = torch.cat([mem_in, ch_emb, wq], dim=1)

        if tok_mask is not None:
            ones_m = torch.ones((B, M), dtype=torch.long, device=self.device)
            attn_mask = torch.cat([ones_m, tok_mask.long(), ones_m], dim=1)
        else:
            attn_mask = None

        out = self.text_model(inputs_embeds=inp, attention_mask=attn_mask, use_cache=False)
        h_write = out.last_hidden_state[:, -M:, :]
        mem_next = self._update_mem(mem_prev, h_write)
        if valid_mask is not None:
            vm = (valid_mask > 0.5)[:, None, None]
            mem_next = torch.where(vm, mem_next, mem_prev)
        return mem_next

    def forward_query_logits_at(
        self,
        mem: torch.Tensor,
        query_ids: torch.Tensor,
        sup_qi: torch.Tensor,
        sup_ti: torch.Tensor,
    ) -> torch.Tensor:
        M = self.n_mem_tokens
        q_emb = self._embed_ids(query_ids)
        inp = torch.cat([mem.to(dtype=q_emb.dtype), q_emb], dim=1)
        out = self.text_model(inputs_embeds=inp, use_cache=False)
        h_q = out.last_hidden_state[:, M:, :]
        logits = self.hf_model.lm_head(h_q[sup_qi, sup_ti, :]).float()
        if self.spec.logits_scaling != 1.0:
            logits = logits / self.spec.logits_scaling
        return logits

    @torch.inference_mode()
    def ingest_chunks_with_drift(
        self, chunks: Sequence[Sequence[int]], record_drift: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, float]]]]:
        mem = self.make_init_memory(batch_size=1)
        mem0 = mem.clone()
        trace: Optional[List[Dict[str, float]]] = [] if record_drift else None
        for c_idx, ch in enumerate(chunks):
            ids = torch.tensor([list(ch)], dtype=torch.long, device=self.device)
            mem_next = self.step_chunk(mem, ids)
            # Quantize carried boundary to bf16 to honor exact 32 KB / 112 KB boundary state
            mem_next_q = mem_next.to(torch.bfloat16).float()
            if record_drift and trace is not None:
                prev_flat = mem.reshape(-1)
                next_flat = mem_next_q.reshape(-1)
                init_flat = mem0.reshape(-1)
                rel_delta = float(
                    torch.norm(next_flat - prev_flat).item() / max(torch.norm(prev_flat).item(), 1e-6)
                )
                cos_prev = float(F.cosine_similarity(prev_flat.unsqueeze(0), next_flat.unsqueeze(0)).item())
                cos_init = float(F.cosine_similarity(init_flat.unsqueeze(0), next_flat.unsqueeze(0)).item())
                trace.append(
                    {
                        "chunk_idx": c_idx,
                        "rel_step_drift": rel_delta,
                        "cos_prev": cos_prev,
                        "cos_init": cos_init,
                    }
                )
            mem = mem_next_q
        return mem, trace

    @torch.inference_mode()
    def generate_from_chunk(
        self,
        prompt_ids: Sequence[int],
        mem: torch.Tensor,
        max_tokens: int = 44,
        stop_token_ids: Optional[set[int]] = None,
        stop_on_close_brace: bool = False,
        stop_on_newline: bool = False,
    ) -> Tuple[str, List[int]]:
        if stop_token_ids is None:
            stop_token_ids = set(self.spec.stop_token_ids)
        ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        q_emb = self._embed_ids(ids)
        inp = torch.cat([mem.to(dtype=q_emb.dtype), q_emb], dim=1)
        out = self.hf_model(inputs_embeds=inp, use_cache=True)
        pkv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

        out_ids: List[int] = []
        for step in range(max_tokens):
            tid = int(next_tok.item())
            if tid in stop_token_ids:
                break
            out_ids.append(tid)
            if self.tok is not None:
                tok_str = self.tok.decode([tid], skip_special_tokens=False)
                if stop_on_close_brace and "}" in tok_str:
                    break
                if stop_on_newline and "\n" in tok_str and len(out_ids) >= 1:
                    break
            if step + 1 == max_tokens:
                break
            out_step = self.hf_model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
            pkv = out_step.past_key_values
            next_tok = torch.argmax(out_step.logits[:, -1, :], dim=-1, keepdim=True)

        del pkv
        text = self.tok.decode(out_ids, skip_special_tokens=False) if self.tok else ""
        return text, out_ids

    @torch.inference_mode()
    def generate_from_chunk_batched(
        self,
        prompts: Sequence[Sequence[int]],
        mem: torch.Tensor,
        max_tokens: int = 44,
        stop_token_ids: Optional[set[int]] = None,
        stop_on_close_brace: bool = False,
        stop_on_newline: bool = False,
    ) -> List[Tuple[str, List[int]]]:
        """Exact left-padded batched greedy decoding with prepended recurrent memory tokens."""
        if stop_token_ids is None:
            stop_token_ids = set(self.spec.stop_token_ids)
        B = len(prompts)
        if B == 1:
            return [
                self.generate_from_chunk(
                    prompts[0],
                    mem=mem,
                    max_tokens=max_tokens,
                    stop_token_ids=stop_token_ids,
                    stop_on_close_brace=stop_on_close_brace,
                    stop_on_newline=stop_on_newline,
                )
            ]

        pad_id = self.spec.pad_token_id
        M = self.n_mem_tokens
        max_l = max(len(p) for p in prompts)
        ids = torch.full((B, max_l), pad_id, dtype=torch.long, device=self.device)
        p_mask = torch.zeros((B, max_l), dtype=torch.long, device=self.device)
        for i, p in enumerate(prompts):
            L = len(p)
            ids[i, max_l - L :] = torch.tensor(p, dtype=torch.long, device=self.device)
            p_mask[i, max_l - L :] = 1
        q_emb = self._embed_ids(ids)
        inp = torch.cat([mem.to(dtype=q_emb.dtype), q_emb], dim=1)
        attn_mask = torch.cat([torch.ones((B, M), dtype=torch.long, device=self.device), p_mask], dim=1)
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)

        out = self.hf_model(inputs_embeds=inp, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
        pkv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        cur_pos = pos_ids[:, -1:] + 1

        out_lists: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        for step in range(max_tokens):
            tids = next_tok[:, 0].tolist()
            for i, tid in enumerate(tids):
                if done[i]:
                    continue
                if tid in stop_token_ids:
                    done[i] = True
                    continue
                out_lists[i].append(tid)
                if self.tok is not None:
                    tok_str = self.tok.decode([tid], skip_special_tokens=False)
                    if stop_on_close_brace and "}" in tok_str:
                        done[i] = True
                    elif stop_on_newline and "\n" in tok_str and len(out_lists[i]) >= 1:
                        done[i] = True
            if all(done) or (step + 1 == max_tokens):
                break
            attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=torch.long, device=self.device)], dim=1)
            out_step = self.hf_model(
                input_ids=next_tok,
                attention_mask=attn_mask,
                position_ids=cur_pos,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = out_step.past_key_values
            next_tok = torch.argmax(out_step.logits[:, -1, :], dim=-1, keepdim=True)
            cur_pos = cur_pos + 1

        del pkv
        return [
            (self.tok.decode(oids, skip_special_tokens=False) if self.tok else "", oids)
            for oids in out_lists
        ]


def train_rmt_lora_torch(
    model: RMTLoRATorch,
    train_items: List[Dict[str, Any]],
    gen_pool: List[List[int]],
    steps: int = 260,
    batch_size: int = 4,
    micro_batch_size: int = 2,
    lr: float = 8e-4,
    seed: int = 101,
    ckpt_name: str = "rmt_lora",
    save_path: Optional[Union[str, Path]] = None,
    use_grad_checkpointing: bool = True,
    bptt_truncate: Optional[int] = None,
    log_every: int = 40,
) -> Dict[str, Any]:
    """Train `RMTLoRATorch` via chunk-to-chunk BPTT on the exact same chunked episodes as RegisterLoRA."""
    reset_peak_vram()
    model.reset_rmt_parameters(seed)
    pad_id = model.spec.pad_token_id
    dev = model.device

    if use_grad_checkpointing and hasattr(model.hf_model, "gradient_checkpointing_enable"):
        model.hf_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.hf_model.enable_input_require_grads()
        model.hf_model.train()

    eff_bptt = bptt_truncate
    if model.d_model >= 2048 and eff_bptt is not None:
        eff_bptt = min(eff_bptt, 4)

    params = model.trainable_parameters_list()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    brng = random.Random(seed)
    grng = random.Random(seed + 999)
    accum = max(1, batch_size // micro_batch_size)
    warmup = min(20, max(5, steps // 15))

    t0 = time.perf_counter()
    task_losses: List[float] = []
    n_tokens_total = 0

    for st in range(steps):
        if st < warmup:
            lr_now = lr * (st + 1) / warmup
        else:
            p2 = (st - warmup) / max(steps - warmup, 1)
            lr_now = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * p2)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        is_gen = (st % 10 == 9) and (len(gen_pool) >= batch_size)
        if is_gen:
            b_seqs = grng.sample(gen_pool, batch_size)
            lv_acc = 0.0
            for mb in range(accum):
                sub_seqs = b_seqs[mb * micro_batch_size : (mb + 1) * micro_batch_size]
                if not sub_seqs:
                    continue
                ids, bi, ti, tg = collate_general_batch_torch(sub_seqs, pad_id, grng, dev)
                out = model.text_model(input_ids=ids[:, :-1], use_cache=False)
                logits = model.hf_model.lm_head(out.last_hidden_state[bi, ti, :]).float()
                if model.spec.logits_scaling != 1.0:
                    logits = logits / model.spec.logits_scaling
                loss = F.cross_entropy(logits, tg) / float(accum)
                loss.backward()
                n_tokens_total += int(ids.numel())
                lv_acc += float(loss.detach().item())
            lv = lv_acc
        else:
            batch = brng.sample(train_items, min(batch_size, len(train_items)))
            lv_acc = 0.0
            for mb in range(accum):
                sub = batch[mb * micro_batch_size : (mb + 1) * micro_batch_size]
                if not sub:
                    continue
                B = len(sub)
                C_max = max(len(it["event_chunks"]) for it in sub)
                mem = model.make_init_memory(batch_size=B)
                mem_hist: List[torch.Tensor] = [mem]

                for c in range(C_max):
                    if eff_bptt is not None and c > 0 and (C_max - c) > eff_bptt:
                        mem = mem.detach()
                    ch_list = [it["event_chunks"][c] if c < len(it["event_chunks"]) else [pad_id] for it in sub]
                    valid_np = np.array([1.0 if c < len(it["event_chunks"]) else 0.0 for it in sub], dtype=np.float32)
                    max_t = max(len(x) for x in ch_list)
                    arr = np.full((B, max_t), pad_id, dtype=np.int64)
                    tmask = np.zeros((B, max_t), dtype=np.float32)
                    for b, ch in enumerate(ch_list):
                        if valid_np[b] > 0.5:
                            arr[b, : len(ch)] = ch
                            tmask[b, : len(ch)] = 1.0
                            n_tokens_total += len(ch)
                        else:
                            tmask[b, 0] = 1.0
                    mem = model.step_chunk(
                        mem,
                        torch.from_numpy(arr).to(dev),
                        tok_mask=torch.from_numpy(tmask).to(dev),
                        valid_mask=torch.from_numpy(valid_np).to(dev),
                    )
                    mem_hist.append(mem)

                # Gather all supervised queries in micro-batch
                q_mems: List[torch.Tensor] = []
                q_seqs: List[List[int]] = []
                q_plens: List[int] = []
                for b, it in enumerate(sub):
                    for q in it["queries"]:
                        q_mems.append(mem_hist[int(q["step_idx"])][b : b + 1])
                        q_seqs.append(q["full_ids"])
                        q_plens.append(len(q["prompt_ids"]))

                Q = len(q_seqs)
                if Q == 0:
                    continue
                max_qt = max(len(s) - 1 for s in q_seqs)
                q_arr = np.full((Q, max_qt), pad_id, dtype=np.int64)
                sup_qi, sup_ti, sup_tg = [], [], []
                for qi, (seq, plen) in enumerate(zip(q_seqs, q_plens)):
                    in_len = len(seq) - 1
                    q_arr[qi, :in_len] = seq[:-1]
                    n_tokens_total += len(seq)
                    for pos in range(plen - 1, in_len):
                        sup_qi.append(qi)
                        sup_ti.append(pos)
                        sup_tg.append(seq[pos + 1])

                logits = model.forward_query_logits_at(
                    torch.cat(q_mems, dim=0),
                    torch.from_numpy(q_arr).to(dev),
                    torch.tensor(sup_qi, dtype=torch.long, device=dev),
                    torch.tensor(sup_ti, dtype=torch.long, device=dev),
                )
                l_sub = F.cross_entropy(logits, torch.tensor(sup_tg, dtype=torch.long, device=dev)) / float(accum)
                l_sub.backward()
                lv_acc += float(l_sub.detach().item())
            lv = lv_acc

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if not is_gen:
            task_losses.append(lv)

        if (st + 1) % max(1, log_every) == 0 or st + 1 == steps:
            rec = sum(task_losses[-20:]) / max(len(task_losses[-20:]), 1)
            print(
                f"  [{ckpt_name} | RMT-LoRA-PT] step {st+1:3d}/{steps} | loss={rec:.4f} | "
                f"lr={lr_now:.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if use_grad_checkpointing and hasattr(model.hf_model, "gradient_checkpointing_disable"):
        model.hf_model.gradient_checkpointing_disable()
    model.hf_model.eval()
    dt = time.perf_counter() - t0
    peak_gib = get_peak_vram_gib()
    ckpt_kb = None
    if save_path is not None:
        nb = model.save_rmt(save_path, metadata={"ckpt_name": ckpt_name, "seed": seed, "steps": steps})
        ckpt_kb = round(nb / 1024.0, 2)
    del opt
    cleanup_torch()

    return {
        "ckpt_name": ckpt_name,
        "backbone": model.spec.family,
        "trainable_params": model.trainable_param_count(),
        "state_bytes": model.state_nbytes,
        "ckpt_path": str(save_path) if save_path is not None else None,
        "ckpt_kb": ckpt_kb,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "train_seconds": round(dt, 2),
        "tokens_processed": n_tokens_total,
        "peak_vram_gib": round(peak_gib, 3),
        "init_task_loss": round(task_losses[0], 4) if task_losses else None,
        "final_task_loss": round(sum(task_losses[-20:]) / max(len(task_losses[-20:]), 1), 4) if task_losses else None,
    }


# ==============================================================================
# Stock Frozen Model Greedy Generation & Teacher-Forced NLL
# ==============================================================================


@torch.inference_mode()
def stock_generate_greedy_torch(
    hf_model: nn.Module,
    spec: BackboneSpec,
    tok: Any,
    prompt_ids: Sequence[int],
    past_key_values: Any = None,
    max_tokens: int = 44,
    stop_on_close_brace: bool = False,
    stop_on_newline: bool = False,
    prefill_chunk_size: int = 2048,
) -> Tuple[str, List[int], Any]:
    dev = next(hf_model.parameters()).device
    stop_ids = set(spec.stop_token_ids)
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    pkv = past_key_values
    n = int(ids.shape[1])
    pos = 0
    while n - pos > prefill_chunk_size:
        out = hf_model(input_ids=ids[:, pos : pos + prefill_chunk_size], past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        pos += prefill_chunk_size

    out = hf_model(input_ids=ids[:, pos:], past_key_values=pkv, use_cache=True)
    pkv = out.past_key_values
    next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

    out_ids: List[int] = []
    for step in range(max_tokens):
        tid = int(next_tok.item())
        if tid in stop_ids:
            break
        out_ids.append(tid)
        if tok is not None:
            tok_str = tok.decode([tid], skip_special_tokens=False)
            if stop_on_close_brace and "}" in tok_str:
                break
            if stop_on_newline and "\n" in tok_str and len(out_ids) >= 1:
                break
        if step + 1 == max_tokens:
            break
        out_step = hf_model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
        pkv = out_step.past_key_values
        next_tok = torch.argmax(out_step.logits[:, -1, :], dim=-1, keepdim=True)

    text = tok.decode(out_ids, skip_special_tokens=False) if tok else ""
    return text, out_ids, pkv


@torch.inference_mode()
def stock_generate_greedy_batched_torch(
    hf_model: nn.Module,
    spec: BackboneSpec,
    tok: Any,
    prompts: Sequence[Sequence[int]],
    max_tokens: int = 44,
    stop_on_close_brace: bool = False,
    stop_on_newline: bool = False,
) -> List[Tuple[str, List[int]]]:
    """Exact left-padded batched greedy decoding for frozen stock or MatchedLoRA Zero-KV / Rolling /compact."""
    B = len(prompts)
    if B == 1:
        txt, oids, pkv = stock_generate_greedy_torch(
            hf_model, spec, tok, prompts[0], max_tokens=max_tokens,
            stop_on_close_brace=stop_on_close_brace, stop_on_newline=stop_on_newline,
        )
        del pkv
        return [(txt, oids)]

    dev = next(hf_model.parameters()).device
    stop_ids = set(spec.stop_token_ids)
    pad_id = spec.pad_token_id
    max_l = max(len(p) for p in prompts)
    ids = torch.full((B, max_l), pad_id, dtype=torch.long, device=dev)
    attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        L = len(p)
        ids[i, max_l - L :] = torch.tensor(p, dtype=torch.long, device=dev)
        attn_mask[i, max_l - L :] = 1
    pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)

    out = hf_model(input_ids=ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
    pkv = out.past_key_values
    next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    cur_pos = pos_ids[:, -1:] + 1

    out_lists: List[List[int]] = [[] for _ in range(B)]
    done = [False] * B
    for step in range(max_tokens):
        tids = next_tok[:, 0].tolist()
        for i, tid in enumerate(tids):
            if done[i]:
                continue
            if tid in stop_ids:
                done[i] = True
                continue
            out_lists[i].append(tid)
            if tok is not None:
                tok_str = tok.decode([tid], skip_special_tokens=False)
                if stop_on_close_brace and "}" in tok_str:
                    done[i] = True
                elif stop_on_newline and "\n" in tok_str and len(out_lists[i]) >= 1:
                    done[i] = True
        if all(done) or (step + 1 == max_tokens):
            break
        attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
        out_step = hf_model(
            input_ids=next_tok,
            attention_mask=attn_mask,
            position_ids=cur_pos,
            past_key_values=pkv,
            use_cache=True,
        )
        pkv = out_step.past_key_values
        next_tok = torch.argmax(out_step.logits[:, -1, :], dim=-1, keepdim=True)
        cur_pos = cur_pos + 1

    del pkv
    return [(tok.decode(oids, skip_special_tokens=False) if tok else "", oids) for oids in out_lists]


@torch.inference_mode()
def eval_teacher_forced_nll_torch(
    model_or_engine: Any,
    seqs: List[List[int]],
    sym_state: Any = None,
    causal: bool = True,
) -> Tuple[float, int]:
    """Compute exact token-averaged strictly prefix-causal NLL on held-out prose sequences."""
    total_nll = 0.0
    total_tok = 0
    for s in seqs:
        if len(s) < 2:
            continue
        if causal and hasattr(model_or_engine, "query_chunk_logits_causal"):
            dev = model_or_engine.device
            ids = torch.tensor([s], dtype=torch.long, device=dev)
            logits = model_or_engine.query_chunk_logits_causal(ids[:, :-1], sym_state=sym_state).float()
        elif hasattr(model_or_engine, "query_chunk_logits"):
            dev = model_or_engine.device
            ids = torch.tensor([s], dtype=torch.long, device=dev)
            logits = model_or_engine.query_chunk_logits(ids[:, :-1], sym_state=sym_state).float()
        else:
            hf = model_or_engine.hf_model if hasattr(model_or_engine, "hf_model") else model_or_engine
            dev = next(hf.parameters()).device
            ids = torch.tensor([s], dtype=torch.long, device=dev)
            logits = hf(input_ids=ids[:, :-1], use_cache=False).logits.float()
        tg = ids[:, 1:]
        loss_sum = F.cross_entropy(logits[0], tg[0], reduction="sum")
        total_nll += float(loss_sum.item())
        total_tok += len(s) - 1
    return total_nll / max(total_tok, 1), total_tok
