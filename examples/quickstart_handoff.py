#!/usr/bin/env python3
"""Minimal Runnable Example: Apple MLX Ingest -> 16.04 KB Disk Save -> PyTorch Resume + Ring-0 Shield.

Override `QWEN_MODEL` if using a local HuggingFace snapshot directory instead of `"Qwen/Qwen3.5-0.8B"`.
"""
from __future__ import annotations

import gc
import os
import tempfile
import time
from pathlib import Path

from register_lora import RegisterLoRAMLX, RegisterLoRATorch, SymState

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN_MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-0.8B")
ADAPTER_CKPT = REPO_ROOT / "checkpoints/register_lora_qwen35_08b_coding_s101.safetensors"
SHIELD_PATH = REPO_ROOT / "checkpoints/shields/production_agent_shield.safetensors"


def main() -> None:
    system_prompt = (
        "You are a stateful software engineering assistant tracking edited source files "
        "and test status. Output strictly valid JSON on check-in queries."
    )
    chunks_text = [
        "Turn 1: Edited `pkg/cache.go` (+14/-3) to add LRU eviction. Tests not yet run.",
        "Turn 2: Edited `README.md` (+8/-1) with setup instructions.",
        "Turn 3: Edited `pkg/router.go` (+22/-5) to fix timeout handling.",
        "Turn 4: Edited `pkg/cache.go` (+3/-1) to resolve edge-case lock contention (duplicate file edit).",
    ]
    query_text = (
        "Check-in for `pkg/cache.go`: output strictly valid JSON "
        '{"action": "...", "modified_src_count": N, "target_file_dirty": true/false}.'
    )

    with tempfile.TemporaryDirectory() as td:
        session_path = Path(td) / "live_session_16kb.safetensors"

        print(f"[1/2] Loading RegisterLoRAMLX ({QWEN_MODEL}) and ingesting first half...")
        mlx_eng = RegisterLoRAMLX.from_pretrained(QWEN_MODEL, adapter_path=ADAPTER_CKPT)
        tok, spec = mlx_eng.tok, mlx_eng.spec

        chunk_ids = [
            tok.encode(spec.format_user(c) + spec.format_assistant_prefix(False) + "Noted." + spec.format_assistant_end(), add_special_tokens=False)
            for c in chunks_text
        ]
        query_ids = tok.encode(
            spec.format_system(system_prompt) + spec.format_user(query_text) + spec.format_assistant_prefix(True),
            add_special_tokens=False,
        )

        state = mlx_eng.make_sym_state()
        for ch in chunk_ids[:2]:
            state = mlx_eng.ingest_chunk(ch, state)
        t0 = time.perf_counter()
        n_bytes = state.save(session_path)
        save_ms = (time.perf_counter() - t0) * 1000.0
        print(f"      Saved SymState: raw={state.nbytes():,} B, disk={n_bytes:,} B ({n_bytes/1024:.2f} KB) in {save_ms:.3f} ms")

        mlx_eng.unload()
        del mlx_eng, state
        gc.collect()

        print(f"[2/2] Resuming in RegisterLoRATorch ({QWEN_MODEL}) + Ring-0 Shield...")
        pt_eng = RegisterLoRATorch.from_pretrained(QWEN_MODEL, adapter_path=ADAPTER_CKPT)
        flash_ms = pt_eng.flash_shield(SHIELD_PATH)
        print(f"      Flashed Ring-0 Shield '{pt_eng.active_shield_name}' in {flash_ms:.2f} ms on {pt_eng.device}")

        resumed = SymState.load(session_path)
        for ch in chunk_ids[2:]:
            resumed = pt_eng.ingest_chunk(ch, resumed)
        gen_ids = pt_eng.generate_with_state(query_ids, resumed, max_new_tokens=64)
        print("      Output:", pt_eng.tok.decode(gen_ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()
