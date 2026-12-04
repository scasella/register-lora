#!/usr/bin/env python3
"""Minimal Runnable Example: Apple MLX Ingest -> 16.04 KiB Disk Save -> PyTorch Resume + Ring-0 Shield.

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
        "You are an autonomous software engineering agent tracking repository build state "
        "and modified source files across multi-turn tool outputs. Follow instructions concisely."
    )
    chunks_text = [
        "[tool:edit_file] Modified source module `pkg/cache.go` (+14/-3 LOC) around `evict_lru`.",
        "[tool:edit_file] Revised non-code document `SECURITY.md` (+8/-1 lines): refreshed examples and headings.",
        "[tool:edit_file] Modified source module `pkg/worker.go` (+22/-5 LOC) around `handle_timeout`.",
        "[tool:edit_file] Patched code unit `pkg/cache.go` (+3/-1 diff) adjusting `evict_lru` logic.",
    ]
    query_text = (
        "Workspace audit for `pkg/cache.go`: emit strictly one JSON object with \"action\" "
        "(run_tests, fix_code, or git_commit), \"modified_src_count\" for how many distinct code files "
        "remain untested since the most recent green suite, and \"target_file_dirty\" indicating if `pkg/cache.go` is currently dirty."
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
        print(f"      Saved SymState: raw={state.nbytes():,} B, disk={n_bytes:,} B ({n_bytes/1024:.2f} KiB) in {save_ms:.3f} ms")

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
        text, _, _ = pt_eng.generate_from_chunk(query_ids, sym_state=resumed, max_tokens=64, stop_on_close_brace=True)
        print("      Output:", text)


if __name__ == "__main__":
    main()
