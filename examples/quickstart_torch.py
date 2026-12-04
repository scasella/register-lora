#!/usr/bin/env python3
"""PyTorch-Only Quickstart: Both 16.04 KiB Set/Count (`torch_engine`) and 32.04 KiB KV-Overwrite (`torch_128k`).

Works on CUDA, Apple MPS, or CPU without requiring Apple MLX.
Select mode via `--mode 16kib` (default, Qwen3.5-0.8B coding checkpoint) or `--mode 32kib`
(Qwen2.5-7B-Instruct BABILong qa1 KV-overwrite checkpoint).
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from register_lora import RegisterLoRATorch, SymState
from register_lora.torch_128k import (
    RegisterLoRAConfig as Config128K,
    RegisterLoRATorch as RegisterLoRA128K,
    SymState as SymState128K,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_16kib_coding(model_id: str, adapter_path: Path) -> None:
    print(f"[16.04 KiB Mode] Loading {model_id} with {adapter_path.name}...")
    eng = RegisterLoRATorch.from_pretrained(model_id, adapter_path=adapter_path)
    tok, spec = eng.tok, eng.spec

    system_prompt = (
        "You are an autonomous software engineering agent tracking repository build state "
        "and modified source files across multi-turn tool outputs. Follow instructions concisely."
    )
    chunks_text = [
        "[tool:edit_file] Modified source module `pkg/cache.go` (+14/-3 LOC) around `evict_lru`.",
        "[tool:edit_file] Modified source module `pkg/worker.go` (+22/-5 LOC) around `handle_timeout`.",
        "[tool:edit_file] Patched code unit `pkg/cache.go` (+3/-1 diff) adjusting `evict_lru` logic.",
    ]
    state = eng.make_sym_state()  # 16,428 B = 16.04 KiB
    for chunk in chunks_text:
        ids = tok.encode(
            spec.format_user(chunk) + spec.format_assistant_prefix(False) + "Noted." + spec.format_assistant_end(),
            add_special_tokens=False,
        )
        state = eng.ingest_chunk(ids, state)

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "session_16kib.safetensors"
        disk_b = state.save(sp)
        resumed = SymState.load(sp)
        print(f"  SymState raw={resumed.nbytes():,} B ({resumed.nbytes()/1024:.2f} KiB), disk={disk_b:,} B")

    q_ids = tok.encode(
        spec.format_system(system_prompt)
        + spec.format_user(
            "Workspace audit for `pkg/cache.go`: emit strictly one JSON object with \"action\" "
            "(run_tests, fix_code, or git_commit), \"modified_src_count\" for how many distinct code files "
            "remain untested since the most recent green suite, and \"target_file_dirty\" indicating if `pkg/cache.go` is currently dirty."
        )
        + spec.format_assistant_prefix(True),
        add_special_tokens=False,
    )
    text, _, _ = eng.generate_from_chunk(q_ids, sym_state=resumed, max_tokens=48, stop_on_close_brace=True)
    print("  Output:", text)


def apply_qwen2_yarn_128k(cfg_hf):
    """Apply official Qwen2.5-7B-Instruct 128K YaRN RoPE scaling preserving rope_theta across Transformers v4/v5."""
    rope_theta = float(
        getattr(cfg_hf, "rope_theta", None)
        or (getattr(cfg_hf, "rope_parameters", None) or {}).get("rope_theta", 1000000.0)
    )
    yarn_cfg = {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 32768,
        "rope_theta": rope_theta,
    }
    if hasattr(cfg_hf, "rope_parameters"):
        cfg_hf.rope_parameters = yarn_cfg
    else:
        cfg_hf.rope_scaling = {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
    cfg_hf.rope_theta = rope_theta
    cfg_hf.max_position_embeddings = 131072
    return cfg_hf


def run_32kib_babilong(model_id: str, adapter_path: Path, enable_yarn: bool = False) -> None:
    """Run the 32.04 KiB KV-overwrite demo on Qwen2.5-7B-Instruct.

    This short 3-chunk demo uses default RoPE unless `--enable-yarn` is passed
    (the scored 128K benchmarks enable YaRN rope_scaling factor=4.0 up to 131,072 positions).
    """
    print(f"[32.04 KiB KV-Overwrite Mode] Loading {model_id} with {adapter_path.name} (yarn={enable_yarn})...")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    tok = AutoTokenizer.from_pretrained(model_id)
    load_kwargs = {"dtype": dtype}
    if enable_yarn:
        from transformers import AutoConfig
        cfg_hf = apply_qwen2_yarn_128k(AutoConfig.from_pretrained(model_id))
        load_kwargs["config"] = cfg_hf
    hf_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).to(device)
    cfg = Config128K(d_v=8, learned_value_slots=True)
    eng = RegisterLoRA128K(hf_model, tokenizer=tok, config=cfg, device=device)
    eng.load_adapter(adapter_path)

    chunks = [
        "Mary moved to the kitchen. Meanwhile, the wind blew across the valley.",
        "John travelled to the hallway. Several chapters of unrelated background prose followed.",
        "Mary went back to the garden. Later, Daniel walked to the office.",
    ]
    chunk_ids = [tok.encode(c, add_special_tokens=False) for c in chunks]
    state, _ = eng.ingest_chunks_fast(chunk_ids, prefix_batch_size=4)  # 32,812 B = 32.04 KiB

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "session_32kib.safetensors"
        disk_b = state.save(sp)
        resumed = SymState128K.load(sp, device=device)
        print(f"  SymState raw={resumed.nbytes():,} B ({resumed.nbytes()/1024:.2f} KiB), disk={disk_b:,} B")

    sys_p = (
        "Answer the question concisely based on the facts observed across the preceding document chunks. "
        "Respond with ONLY the short answer word (e.g., a room name or count word)."
    )
    q_ids = tok.encode(
        eng.spec.format_system(sys_p)
        + eng.spec.format_user("Question: Where is Mary?\nAnswer:")
        + eng.spec.format_assistant_prefix(empty_think=True),
        add_special_tokens=False,
    )
    text, _, _ = eng.generate_from_chunk(q_ids, sym_state=resumed, max_tokens=10, stop_on_newline=True)
    print("  Output:", text.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="RegisterLoRA PyTorch-Only Quickstart (16.04 KiB & 32.04 KiB)")
    parser.add_argument("--mode", choices=["16kib", "32kib"], default="16kib")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--enable-yarn", action="store_true", help="Enable YaRN 128K RoPE scaling for 32 KiB 7B mode")
    args = parser.parse_args()

    if args.mode == "16kib":
        model_id = args.model or os.environ.get("REGISTER_LORA_MODEL", "Qwen/Qwen3.5-0.8B")
        adapter = Path(args.adapter) if args.adapter else (REPO_ROOT / "checkpoints/register_lora_qwen35_08b_coding_s101.safetensors")
        run_16kib_coding(model_id, adapter)
    else:
        model_id = args.model or os.environ.get("REGISTER_LORA_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        adapter = Path(args.adapter) if args.adapter else (REPO_ROOT / "checkpoints/register_lora_qwen25_7b_babilong_qa1.safetensors")
        run_32kib_babilong(model_id, adapter, enable_yarn=args.enable_yarn)


if __name__ == "__main__":
    main()
