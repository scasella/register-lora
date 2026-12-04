# RegisterLoRA: Compaction-Proof `O(1)` Associative-Scalar Working Memory for Frozen LLMs

**Author:** Stephen Casella · **[Read the Paper (PDF)](paper/RegisterLoRA_Casella_arXiv.pdf)** · **[ELI5 Architecture Guide](paper/ELI5_REGISTER_LORA.md)** · **[Interactive 128K Explorer](demo/showcase_128k.html)**

![Breaking the 128K Context Wall](paper/figures/fig1_horizon_wall_128k.svg)

**RegisterLoRA** attaches a lightweight (`0.29M–0.91M` trainable parameters), strictly **zero-base-mutation** working-memory sidecar to frozen Transformers and hybrid SSM-Attention LLMs (`Qwen3.5`, `Granite-3.1`, `Qwen2.5-7B-Instruct`, `Llama`, `Mistral`) across **Apple Silicon MLX** and **PyTorch (CUDA / MPS / CPU)**.

When base key-value (KV) caches are evicted at chunk or session boundaries (`Zero-KV`), standard `LoRA`, sliding-window caches (`Sliding-4K`), rolling text summaries (`/compact`), continuous soft-prompt recurrences (`RMT`), and even native hybrid linear-attention states (`GatedDeltaNet`) rapidly forget or drift over exact symbolic state. **RegisterLoRA** carries forward a portable `float32` **`SymState` of `16.04 KiB` (`16,428 B`, set/count mode) or `32.04 KiB` (`32,812 B`, unit-norm key-value overwrite & copy mode)**—independent of stream length—with exact **`0.000000` step-0 logit parity** against the unmodified stock model.

---

## Architecture Overview

![RegisterLoRA Dual-Bank Architecture](paper/figures/fig2_architecture.svg)

1. **Dynamic Unit-L2 `BackboneAdapter`:** Bridges a **58.4× internal residual norm gap** (`6.34` on `Qwen3.5-0.8B` → `276.2` on MuP `Granite-3.1-2B` → `370.34` on `Qwen2.5-7B-Instruct`) without manual tuning.
2. **Bank 2 — `AssocDeltaMemory` (`16 KiB` / `32 KiB`):** Multi-head associative Delta-Rule fast-weight matrices (`M_t in fp32[4, d_v, 256]`) driven by a **2-Smooth + 2-Span Multi-Lag Key Pooler**, frozen QR + Bochner Random Fourier Features, and exact discrete STE **`NOWRITE` (`beta = 0`) / `HOLD` (`g = 1`)** gates (`99.07%` zero-drift distractor rejection over `1,691` book chunks at `128K` tokens).
3. **Bank 1 — `DiscreteSymALU` (`40 B`):** 8 bounded linear scalar registers + 2 periodic phase channels governed by 5 discrete opcodes (`NOOP`, `INC`, `DEC`, `RESET`, `FLIP`) with Lyapunov-bounded stability (`|a_t| <= 1`).
4. **Zero-Initialized `ContextGatedReadBack`:** Injects memory readouts via `SymComputeSlot` through strictly zero-initialized `W_down = 0`, guaranteeing `0.000000` step-0 logit difference and non-degrading live `WikiText-2` perplexity (`live Delta NLL = -0.0389` on `Qwen2.5-7B-Instruct`).
5. **Cross-Runtime Teleportation (`MLX <-> PyTorch`):** Portable `.safetensors` `SymState` migrates live sessions between Apple Silicon `MLX` and `PyTorch` (`CUDA` / `MPS`) in `< 1.8 ms` (`<= 2.03e-6` fp32 round-trip diff, `25/25` exact handoff).

---

## Headline Benchmarks

### 1. Multi-Backbone Scaling (`0.8B -> 2.5B -> 7.6B`) on `OOD-Long` Coding Compaction
*24–36 turns (`~3K–4K` tokens), unseen filenames & extensions (`.go`/`.cpp`), base KV evicted after every turn (`Zero-KV` for RegisterLoRA).*

| Frozen Backbone | Method | Trainable Params | Carried State | `OOD-Long` Exact All | Dirty File Acc | Live `WikiText-2` `Delta NLL` |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3.5-0.8B** *(24L Hybrid)* | **RegisterLoRA (Ours)** | `290K` | **`16.04 KiB`** | **`62.00 ± 21.66%`** | **`95.00 ± 5.29%`** | `-0.123` |
| | MatchedLoRA Full-KV | `294K` | `33.73 MiB` | `52.67 ± 10.41%` | `89.67 ± 5.86%` | --- |
| | RMT-LoRA (`M=16`) | `293K` | `32.00 KiB` | `13.67 ± 1.53%` | `48.33 ± 5.51%` | --- |
| | Native-SSM Carry (`18 GatedDeltaNet`) | `294K` | `18.84 MiB` | `12.33 ± 0.58%` | `51.67 ± 0.58%` | --- |
| **Granite-3.1-2B** *(40L MuP GQA)* | **RegisterLoRA v4.1 (Ours)** | `534K` | **`16.04 KiB`** | **`73.0%`** | **`100.0%`** | **`-0.135`** |
| | MatchedLoRA Full-KV | `532K` | `340.1 MiB` | `61.0%` | `89.0%` | `-0.143` |
| **Qwen2.5-7B-Instruct** *(7.6B GQA)* | **RegisterLoRA (Ours)** | `900K` | **`16.04 KiB`** | **`72.00 ± 3.61%`** | **`99.00 ± 1.00%`** | **`-0.039`** |
| | MatchedLoRA Full-KV (`9,472x` larger) | `897K` | `148.4 MiB` | `51.00 ± 4.36%` | `89.33 ± 2.52%` | `-0.111` |
| | Stock Rolling `/compact` | `0` | `~200 B` | `12.5%` | `72.5%` | `0.000` |
| | RMT-LoRA (`M=16`) | `907K` | `112.0 KiB` | `8.33 ± 0.58%` | `48.67 ± 1.15%` | --- |

### 2. Zero-Shot `4K -> 128K` Horizon Scaling (`Qwen2.5-7B-Instruct`, Single 24 GB NVIDIA L4)
*Trained strictly on short `~1.2K–2K` token streams and evaluated zero-shot out to `128K` tokens.*

| Benchmark (`Qwen2.5-7B-Instruct`) | Method | State @ 128K | `4K` | `16K` | `32K` | `64K` | `128K` | Peak VRAM @ 128K | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official BABILong `qa1`** *(PG19 Books)* | **RegisterLoRA (Ours)** | **`32.04 KiB`** | `82.0%` | **`90.0%`** | **`82.0%`** | **`68.0%`** | **`56.0%`** | **`14.63 GiB`** | **`2,695 tok/s`** |
| | MatchedLoRA Full-KV (`YaRN`) | `7.00 GiB` | `96.0%` | `80.0%` | `82.0%` | `75.0%*` | **`CUDA OOM`** | `> 21.5 GiB` | `OOM` |
| | MatchedLoRA Sliding-4K | `212 MiB` | `96.0%` | `40.0%` | `20.0%` | `18.0%` | `8.0%` | `15.53 GiB` | `1,840 tok/s` |
| | RMT-LoRA (`M=16`) | `112.0 KiB` | `10.0%` | `14.0%` | `14.0%` | `0.0%*` | `0.0%*` | `14.24 GiB` | `1,023 tok/s` |
| **Multi-Hop `RULER-VT`** *(2–4 Hop Chains)* | **RegisterLoRA (Ours)** | **`32.04 KiB`** | `48.0%` | `30.0%` | `34.0%` | `36.0%` | **`14.0%`** | **`14.87 GiB`** | **`2,604 tok/s`** |
| | MatchedLoRA Full-KV (`YaRN`) | `7.00 GiB` | `52.0%` | `40.0%` | `48.0%` | `40.0%*` | **`CUDA OOM`** | `> 21.5 GiB` | `OOM` |
| | MatchedLoRA Sliding-4K | `213 MiB` | `52.0%` | `6.0%` | `0.0%` | `0.0%` | `0.0%` | `15.53 GiB` | `1,835 tok/s` |
| | RMT-LoRA (`M=16`) | `112.0 KiB` | `2.0%` | `4.0%` | `6.0%` | `0.0%*` | `0.0%*` | `14.25 GiB` | `1,148 tok/s` |

---

## Installation

```bash
git clone https://github.com/scasella/register-lora.git
cd register-lora

# Install with PyTorch support (CUDA / MPS / CPU):
pip install -e ".[torch]"

# Or on Apple Silicon with both MLX + PyTorch support:
pip install -e ".[all]"
```

---

## 10-Line Quickstart (`MLX` <-> `PyTorch` Live `16.04 KB` Session Handoff)

```python
from register_lora import RegisterLoRAMLX, RegisterLoRATorch, SymState

# 1. Ingest chunks on Apple Silicon MLX (evicting KV cache after every chunk)
mlx_eng = RegisterLoRAMLX.from_pretrained(
    "ibm-granite/granite-3.1-2b-instruct",
    adapter_path="checkpoints/register_lora_v41_granite_coding.safetensors",
)
state = mlx_eng.make_sym_state()  # 16,428 bytes (16.04 KiB)
for chunk in ["Edited src/router.go (+18/-4).", "Edited src/cache.go (+9/-2)."]:
    ids = mlx_eng.tok.encode(mlx_eng.spec.format_user(chunk), add_special_tokens=False)
    state = mlx_eng.ingest_chunk(ids, state)
state.save("session_16kb.safetensors")
mlx_eng.unload()

# 2. Resume the exact 16.04 KB working memory in PyTorch (CUDA / MPS / CPU)
pt_eng = RegisterLoRATorch.from_pretrained(
    "ibm-granite/granite-3.1-2b-instruct",
    adapter_path="checkpoints/register_lora_v41_granite_coding.safetensors",
)
resumed = SymState.load("session_16kb.safetensors")
q_ids = pt_eng.tok.encode(
    pt_eng.spec.format_user('Output JSON {"modified_src_count": N, "target_file_dirty": true/false} for src/router.go:')
    + pt_eng.spec.format_assistant_prefix(False),
    add_special_tokens=False,
)
print(pt_eng.tok.decode(pt_eng.generate_with_state(q_ids, resumed, max_new_tokens=48)))
```

For `Qwen/Qwen2.5-7B-Instruct` `32.04 KiB` key-value overwrite & chaining checkpoints (`BABILong qa1/qa7`, `RULER-VT`), use `register_lora.torch_128k.RegisterLoRATorch`.

---

## Included Checkpoints (`checkpoints/`)

| Checkpoint File | Frozen Backbone | Mode / State Size | Benchmark Suite | Size |
|---|---|---|---|---:|
| `register_lora_qwen35_08b_coding_s101.safetensors` | `Qwen/Qwen3.5-0.8B` | `d_v=4` (`16.04 KiB`) | Coding Compaction (`OOD-Long`) | `1.17 MB` |
| `register_lora_v41_qwen_prose128k.safetensors` | `Qwen/Qwen3.5-0.8B` | `d_v=4` (`16.04 KiB`) | `2K -> 128K` `SWE-bench + WikiText` | `1.17 MB` |
| `register_lora_v41_granite_coding.safetensors` | `ibm-granite/granite-3.1-2b-instruct` | `d_v=4` (`16.04 KiB`) | Coding Compaction + Live Calibration | `2.14 MB` |
| `register_lora_qwen25_7b_coding_s101.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=4` (`16.04 KiB`) | Coding Compaction (`72.0 ± 3.6%` OOD-Long) | `3.61 MB` |
| `register_lora_qwen25_7b_babilong_qa1.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=8` (`32.04 KiB`) | Official `BABILong qa1` (`4K -> 128K`) | `3.66 MB` |
| `register_lora_qwen25_7b_babilong_qa7.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=8` (`32.04 KiB`) | Official `BABILong qa7` (`4K -> 128K`) | `3.66 MB` |
| `register_lora_qwen25_7b_ruler_vt.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=8` (`32.04 KiB`) | Multi-Hop `RULER-VT` (`4K -> 128K`) | `3.66 MB` |
| `shields/production_agent_shield.safetensors` | `Qwen/Qwen3.5-0.8B` | Ring-0 (`d_sym=32`) | 4-in-1 Deterministic Agent Guardrail | `124.6 KB` |

---

## Repository Structure

- `register_lora/` — Unified dual-backend SDK (`MLX` + `PyTorch`), `SymState` serializer, `128K` KV-overwrite engine (`torch_128k.py`), 5-stage STE homotopy trainers, and Ring-0 `ShieldCompiler`.
- `checkpoints/` — Pre-trained `.safetensors` RegisterLoRA adapters (`1.17 MB – 3.66 MB`) across `0.8B`, `2.5B`, and `7.6B` backbones.
- `benchmarks/` — Reproducible multi-seed `OOD-Long` Coding Compaction, `Native-SSM Carry`, `RMT-LoRA`, `BABILong` (`qa1`, `qa7`), `RULER-VT`, and `SWE-bench` `128K` evaluation harnesses + `results_conference.json`.
- `paper/` — Camera-ready preprint ([`RegisterLoRA_Casella_arXiv.pdf`](paper/RegisterLoRA_Casella_arXiv.pdf)), LaTeX source (`main.tex`), Markdown manuscript, vector figures, and [`ELI5_REGISTER_LORA.md`](paper/ELI5_REGISTER_LORA.md).
- `demo/showcase_128k.html` — Zero-dependency offline interactive `128K` chunk-by-chunk register & gate telemetry explorer.
- `tests/test_sdk.py` — Contract, `SymState` round-trip, checkpoint integrity, and AST Bitter-Lesson purity tests (`python3 -m unittest discover -s tests`).

---

## Citation

```bibtex
@article{casella2026registerlora,
  title   = {RegisterLoRA: Compaction-Proof O(1) Associative-Scalar Working Memory for Frozen LLMs},
  author  = {Casella, Stephen},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/scasella/register-lora}
}
```

## License

Apache License 2.0 — Copyright 2026 Stephen Casella. See [`LICENSE`](LICENSE).
