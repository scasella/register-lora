# RegisterLoRA: Fixed-Size Associative and Scalar Working Memory for Frozen LLMs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24848746.svg)](https://doi.org/10.5281/zenodo.24848746)

**Author:** Stephen Casella · **[Zenodo Preprint (DOI)](https://doi.org/10.5281/zenodo.24848746)** · **[Read the Paper (PDF)](paper/RegisterLoRA_Casella_arXiv.pdf)** · **[ELI5 Architecture Guide](paper/ELI5_REGISTER_LORA.md)** · **[Interactive 128K Explorer](https://scasella.github.io/register-lora/)**

![Horizon Extrapolation and O(1) Working-Memory Footprint](paper/figures/fig1_horizon_wall_128k.svg)

**RegisterLoRA** attaches a lightweight (`0.29M–0.91M` trainable parameters), strictly **zero-base-mutation** working-memory sidecar to frozen Transformers and hybrid SSM-Attention LLMs (`Qwen3.5`, `Granite-3.1`, `Qwen2.5-7B-Instruct`, `Llama`, `Mistral`) across **Apple Silicon MLX** and **PyTorch (CUDA / MPS / CPU)**.

When base key-value (KV) caches are evicted at chunk or session boundaries (`Zero-KV`), standard `LoRA`, sliding-window caches (`Sliding-4K`), rolling text summaries (`/compact`), continuous soft-prompt recurrences (`RMT`), and native hybrid linear-attention states (`GatedDeltaNet`) rapidly forget or drift over exact symbolic state. **RegisterLoRA** carries forward a portable `float32` **`SymState` of `16.04 KiB` (`16,428 B`, canonical set/count mode) or `32.04 KiB` (`32,812 B`, PyTorch unit-norm key-value overwrite & copy mode)**—independent of stream length—with exact **`0.000000` step-0 logit parity** against the unmodified stock model.

---

## Architecture Overview

![RegisterLoRA Dual-Bank Architecture](paper/figures/fig2_architecture.svg)

1. **Input-Normed Unit-L2 `BackboneAdapter`:** Bridges a **50.2× audited tap residual norm span** (`5.93 ± 0.63` on `Qwen3.5-0.8B` → `178.11 ± 993.44` on MuP `Granite-3.1-2B` → `297.70 ± 1586.08` on `Qwen2.5-7B-Instruct`) using each backbone's own `input_layernorm` followed by per-token unit-$\ell_2$ scaling in `float32`.
2. **Bank 2 — `AssocDeltaMemory` (`16.00 KiB` / `32.00 KiB`):** Multi-head associative Delta-Rule fast-weight matrices (`M_t in fp32[4, d_v, 256]`) driven by a **2-Smooth + 2-Span Multi-Lag Key Pooler**, frozen QR + Bochner Random Fourier Features, and exact discrete STE **`NOWRITE` (`beta = 0`) / `HOLD` (`g = 1`)** gates (`99.07%` head-level / `97.34%` all-4-head quiescence on the first traced `128K` `BABILong qa1` stream of `1,691` chunks; time-mean occupancy `4.24`, peak/final `7.05`).
3. **Bank 1 — `DiscreteSymALU` (`40 B`):** 8 unclamped unit-step linear scalar registers + 2 periodic-readout phase channels governed by 5 discrete opcodes (`NOOP`, `INC`, `DEC`, `RESET`, `FLIP`) with non-expansive homogeneous multiplier `|a_t| <= 1` and bounded multi-scale `tanh` / `sin` / `cos` readout features.
4. **Zero-Initialized `ContextGatedReadBack` & Strictly Prefix-Causal Readout:** Injects memory readouts via `SymComputeSlot` through strictly zero-initialized `W_down = 0`, guaranteeing `0.000000` step-0 logit difference. Under strictly prefix-causal token-by-token evaluation (`causal_prefix_max_abs_logit_diff = 0.0` on all 3 backbones, strictly disjoint 200-passage `wikitext-2-raw-v1/validation` split over 5 `OOD-Long` live states), calibrated backbones improve live `WikiText-2` NLL (`-0.0672 ± 0.0301` across 5 states and `-0.0767 ± 0.0247` across the 4 strictly post-decision held-out states on `Qwen2.5-7B-Instruct`; `-0.1580 ± 0.0067` on `Granite-3.1-2B`; uncalibrated `Qwen3.5-0.8B`: `+0.0162 ± 0.0519`).
5. **Cross-Runtime Portability (`MLX <-> PyTorch MPS`):** Portable `16,780 B` `.safetensors` `SymState` files produce **`25/25` identical output strings** across all four execution paths (`MLX->MLX`, `MLX->PyTorch MPS`, `PyTorch->MLX`, `PyTorch->PyTorch`) on both `Qwen3.5-0.8B` (14/25 gold) and `Granite-3.1-2B` (15/25 gold), with `1.12–1.75 ms` state load latency (`0.49–0.55 ms` MLX save; `~40 ms` PyTorch MPS save), `<= 2.03e-6` isolated pure-module fp32 parity, and `0.9353` minimum end-to-end final-memory cosine on Qwen MPS.

---

## Headline Benchmarks

### 1. Multi-Backbone Scaling (`0.8B -> 2.5B -> 7.6B`) on `OOD-Long` Coding Compaction
*24–36 turns (`~3K–4K` tokens), unseen filenames & extensions (`.go`/`.cpp`), base KV evicted after every turn (`Zero-KV` for RegisterLoRA). Live `WikiText-2` `Delta NLL` uses strictly prefix-causal evaluation across 5 `OOD-Long` live states (`ep in {0, 20, 40, 60, 80}`) on 200 disjoint validation passages.*

| Frozen Backbone | Method | Trainable Params | Carried State | `OOD-Long` Exact All | Dirty File Acc | Causal Live `WikiText-2` `Delta NLL` |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3.5-0.8B** *(24L Hybrid)* | **RegisterLoRA (Ours)** | `290K` | **`16.04 KiB`** | **`62.00 ± 21.66%`** | **`95.00 ± 5.29%`** | `+0.0162 ± 0.0519` *(uncal.)* |
| | MatchedLoRA Full-KV | `294K` | `33.73 MiB` | `52.67 ± 10.41%` | `89.67 ± 5.86%` | --- |
| | RMT-LoRA (`M=16`) | `293K` | `32.00 KiB` | `13.67 ± 1.53%` | `48.33 ± 5.51%` | --- |
| | Native-SSM Carry (`18 GatedDeltaNet`) | `294K` | `18.84 MiB` | `12.33 ± 0.58%` | `51.67 ± 0.58%` | --- |
| **Granite-3.1-2B** *(40L MuP GQA)* | **RegisterLoRA v4.1 (Ours)** | `534K` | **`16.04 KiB`** | **`73.0%`** *(1 seed)* | **`100.0%`** | **`-0.1580 ± 0.0067`** *(cal.)* |
| | MatchedLoRA Full-KV (`21,707×` larger) | `532K` | `340.1 MiB` | `61.0%` *(1 seed)* | `89.0%` | --- |
| **Qwen2.5-7B-Instruct** *(7.6B GQA)* | **RegisterLoRA (Ours)** | `900K` | **`16.04 KiB`** | **`72.00 ± 3.61%`** | **`99.00 ± 1.00%`** | **`-0.0672 ± 0.0301`** *(4 post-dec: `-0.0767`)* |
| | MatchedLoRA Full-KV (`9,474×` larger) | `897K` | `148.4 MiB` | `51.00 ± 4.36%` | `89.33 ± 2.52%` | `-0.1161` *(s101)* |
| | Stock Rolling `/compact` | `0` | `~200 B` | `12.5%` *(n=40)* | `72.5%` | `0.000` |
| | RMT-LoRA (`M=16`) | `907K` | `112.0 KiB` | `8.33 ± 0.58%` | `48.67 ± 1.15%` | --- |

### 2. Zero-Shot `4K -> 128K` Horizon Scaling (`Qwen2.5-7B-Instruct`, Single 24 GB NVIDIA L4)
*Trained strictly on short `~1.2K–2K` token streams under matched multi-query supervision (`MatchedLoRA` & `RMT-LoRA`) and evaluated zero-shot out to `128K` tokens. Frozen 7.6B weights alone occupy `14.23 GiB`. Capped cells list `correct/completed; completed/planned`. `Sliding-4K` processes only its truncated `3,840`-document-token tail (`2,114–2,812` model-processed tok/s across `qa1`, `qa7`, and VT).*

| Benchmark (`Qwen2.5-7B-Instruct`) | Method | State @ 128K | H1 | H2 | H3 | H4 | H5 (`128K`) | Peak VRAM (H5) | H5 Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official BABILong `qa1`** *(3.7K–127.6K; PG19)* | **RegisterLoRA (Ours)** | **`32.04 KiB`** | `82.0%` | **`90.0%`** | `82.0%` | `68.0%` | **`56.0%`** *(28/50)* | `14.63 GiB` | **`2,695 tok/s`** |
| | MatchedLoRA Full-KV (MQ, YaRN) | `7.00 GiB` *(theor.)* | **`96.0%`** | `84.0%` | **`86.0%`** | **`75.0%`** *(3/4; 4/20)*\* | `CUDA OOM` *(0/10)* | `OOM (20.64 GiB)` | `OOM` |
| | MatchedLoRA Slide-4K (MQ) | `212 MiB` | **`96.0%`** | `40.0%` | `20.0%` | `16.0%` | `8.0%` *(4/50)* | `15.57 GiB` | `2,141 model tok/s` |
| | RMT-LoRA (`M=16`) | `112.0 KiB` | `10.0%` | `14.0%` | `14.0%` | `0.0%` *(0/4; 4/25)*\* | `0.0%` *(0/2; 2/25)*\* | **`14.24 GiB`** | `1,023 tok/s` |
| **Official BABILong `qa7`** *(4K–128K; Maj. `"one"`=56%)* | RegisterLoRA (Ours) | **`32.04 KiB`** | `54.0%` | `52.0%` | `46.0%` | `50.0%` | `48.0%` *(24/50)* | `14.67 GiB` | **`2,739 tok/s`** |
| | MatchedLoRA Full-KV (MQ, YaRN) | `7.00 GiB` *(theor.)* | **`86.0%`** | **`78.0%`** | **`74.0%`** | **`75.0%`** *(3/4; 4/20)*\* | `CUDA OOM` *(0/10)* | `OOM (20.63 GiB)` | `OOM` |
| | MatchedLoRA Slide-4K (MQ) | `212 MiB` | **`86.0%`** | `68.0%` | `66.0%` | `56.0%` | **`52.0%`** *(26/50)* | `15.57 GiB` | `2,158 model tok/s` |
| | RMT-LoRA (`M=16`)† | `112.0 KiB` | `56.0%` | `56.0%` | `56.0%` | `66.7%` *(2/3; 3/25)*\* | `50.0%` *(1/2; 2/25)*\* | **`14.28 GiB`** | `1,061 tok/s` |
| **Custom `RULER`-Style VT** *(3.3K–128.4K; 2–4 vars, 1–3 hops)* | **RegisterLoRA (Ours)** | **`32.04 KiB`** | `48.0%` | `30.0%` | `34.0%` | `36.0%` | **`20.0%`** *(10/50)* | `14.90 GiB` | **`2,563 tok/s`** |
| | MatchedLoRA Full-KV (MQ, YaRN) | `7.00 GiB` *(theor.)* | **`96.0%`** | **`90.0%`** | **`90.0%`** | **`60.0%`** *(3/5; 5/20)*\* | `CUDA OOM` *(0/10)* | `OOM (20.60 GiB)` | `OOM` |
| | MatchedLoRA Slide-4K (MQ) | `213 MiB` | **`96.0%`** | `6.0%` | `0.0%` | `0.0%` | `0.0%` *(0/50)* | `15.58 GiB` | `2,114 model tok/s` |
| | RMT-LoRA (`M=16`, MQ) | `112.0 KiB` | `8.0%` | `8.0%` | `10.0%` | `0.0%` *(0/5; 5/25)*\* | `0.0%` *(0/2; 2/25)*\* | **`14.29 GiB`** | `1,176 tok/s` |

*\*Wall-clock cap (`150–200 s`) reached. †On `qa7`, all 5 splits share gold distribution `{none: 20, one: 28, two: 2}` (`56.0%` always-`"one"` baseline); `RMT-LoRA` predicted `"one"` on `155/155` evaluated examples. An intermediate `105.0K` VT split scored `14.0%` (`7/50`) for `RegisterLoRA`, `0.0%` (`0/50`) for `Slide-4K`, `0.0%` (`0/3; 3/25` cap) for `RMT`, and `CUDA OOM` (`0/10`) for `Full-KV`.*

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

## Quickstarts

### Option A: Pure PyTorch (`CUDA` / `MPS` / `CPU`) — `16.04 KiB` & `32.04 KiB` Modes
See [`examples/quickstart_torch.py`](examples/quickstart_torch.py):

```bash
# 16.04 KiB set/count coding mode on Qwen3.5-0.8B (or pass --mode 32kib [--enable-yarn] for Qwen2.5-7B BABILong qa1):
python3 examples/quickstart_torch.py --mode 16kib
```

```python
from register_lora import RegisterLoRATorch, SymState

eng = RegisterLoRATorch.from_pretrained(
    "Qwen/Qwen3.5-0.8B",
    adapter_path="checkpoints/register_lora_qwen35_08b_coding_s101.safetensors",
)
state = eng.make_sym_state()  # 16,428 B (16.04 KiB)
for chunk in ["Edited `src/router.go` (+18/-4).", "Edited `src/cache.go` (+9/-2)."]:
    ids = eng.tok.encode(eng.spec.format_user(chunk), add_special_tokens=False)
    state = eng.ingest_chunk(ids, state)

state.save("session_16kib.safetensors")
resumed = SymState.load("session_16kib.safetensors")
q_ids = eng.tok.encode(
    eng.spec.format_user('Output JSON {"action": ..., "modified_src_count": N, "target_file_dirty": true/false} for `src/router.go`:')
    + eng.spec.format_assistant_prefix(False),
    add_special_tokens=False,
)
text, _, _ = eng.generate_from_chunk(q_ids, sym_state=resumed, max_tokens=48)
print(text)
```

For `Qwen/Qwen2.5-7B-Instruct` `32.04 KiB` (`d_v = 8`) key-value overwrite & chaining checkpoints (`BABILong qa1/qa7`, custom `RULER`-style VT), use `register_lora.torch_128k.RegisterLoRATorch` (demonstrated in `examples/quickstart_torch.py --mode 32kib`; pass `--enable-yarn` for long-horizon 128K RoPE scaling).

### Option B: Apple Silicon `MLX` <-> `PyTorch` Live `16.04 KiB` Session Handoff
See [`examples/quickstart_handoff.py`](examples/quickstart_handoff.py):

```python
from register_lora import RegisterLoRAMLX, RegisterLoRATorch, SymState

# 1. Ingest chunks on Apple Silicon MLX (evicting KV cache after every chunk)
mlx_eng = RegisterLoRAMLX.from_pretrained(
    "Qwen/Qwen3.5-0.8B",
    adapter_path="checkpoints/register_lora_qwen35_08b_coding_s101.safetensors",
)
state = mlx_eng.make_sym_state()  # 16,428 B (16.04 KiB)
for chunk in ["Edited `src/router.go` (+18/-4).", "Edited `src/cache.go` (+9/-2)."]:
    ids = mlx_eng.tok.encode(mlx_eng.spec.format_user(chunk), add_special_tokens=False)
    state = mlx_eng.ingest_chunk(ids, state)
state.save("session_16kib.safetensors")
mlx_eng.unload()

# 2. Resume the exact 16.04 KiB working memory in PyTorch (CUDA / MPS / CPU)
pt_eng = RegisterLoRATorch.from_pretrained(
    "Qwen/Qwen3.5-0.8B",
    adapter_path="checkpoints/register_lora_qwen35_08b_coding_s101.safetensors",
)
resumed = SymState.load("session_16kib.safetensors")
q_ids = pt_eng.tok.encode(
    pt_eng.spec.format_user('Output JSON {"action": ..., "modified_src_count": N, "target_file_dirty": true/false} for `src/router.go`:')
    + pt_eng.spec.format_assistant_prefix(False),
    add_special_tokens=False,
)
text, _, _ = pt_eng.generate_from_chunk(q_ids, sym_state=resumed, max_tokens=48)
print(text)
```

---

## Included Checkpoints (`checkpoints/`)

| Checkpoint File | Frozen Backbone | Mode / State Size | Benchmark Suite (Checkpoint Score) | File Size |
|---|---|---|---|---:|
| `register_lora_qwen35_08b_coding_s101.safetensors` | `Qwen/Qwen3.5-0.8B` | `d_v=4` (`16.04 KiB`) | Coding Compaction (`75%` s101; 3-seed `62.0 ± 21.7%`) | `1.11 MiB` |
| `register_lora_v41_qwen_prose128k.safetensors` | `Qwen/Qwen3.5-0.8B` | `d_v=4` (`16.04 KiB`) | `2K -> 128K` `SWE-bench`-Derived Prose (`30%` @ 128K) | `1.11 MiB` |
| `register_lora_v41_granite_coding.safetensors` | `ibm-granite/granite-3.1-2b-instruct` | `d_v=4` (`16.04 KiB`) | Coding Compaction + Live Calibration (`73%` OOD-Long) | `2.04 MiB` |
| `register_lora_qwen25_7b_coding_s101.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=4` (`16.04 KiB`) | Coding Compaction + Cal. (`73%` s101; 3-seed `72.0 ± 3.6%`) | `3.44 MiB` |
| `register_lora_qwen25_7b_babilong_qa1.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=8` (`32.04 KiB`) | Official `BABILong qa1` (`56%` @ 128K) | `3.49 MiB` |
| `register_lora_qwen25_7b_babilong_qa7.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=8` (`32.04 KiB`) | Official `BABILong qa7` (`48%` @ 128K; candid failure) | `3.49 MiB` |
| `register_lora_qwen25_7b_ruler_vt.safetensors` | `Qwen/Qwen2.5-7B-Instruct` | `d_v=8` (`32.04 KiB`) | Custom `RULER`-Style VT (`20%` @ 128.4K) | `3.49 MiB` |
| `shields/production_agent_shield.safetensors` | `Qwen/Qwen3.5-0.8B` | Ring-0 (`d_sym=32`) | 4-in-1 Deterministic Agent Guardrail | `121.7 KiB` |

---

## Repository Structure

- `register_lora/` — Unified dual-backend SDK (`MLX` + `PyTorch`), `SymState` serializer, strictly prefix-causal readout (`query_chunk_logits_causal`), `128K` KV-overwrite engine (`torch_128k.py`), 5-stage STE homotopy trainers, and Ring-0 `ShieldCompiler`.
- `checkpoints/` — Pre-trained `.safetensors` RegisterLoRA adapters (`1.11 MiB – 3.49 MiB`) across `0.8B`, `2.5B`, and `7.6B` backbones.
- `benchmarks/` — Reproducible multi-seed `OOD-Long` Coding Compaction, `Native-SSM Carry`, `RMT-LoRA`, matched multi-query `BABILong` (`qa1`, `qa7`) & custom `RULER`-style VT (`run_colab_experiments.py` and `run_remediation_gpu.py`), `SWE-bench`-derived prose `128K` harness, figure generator (`stats_and_figures.py`), and `results_conference.json`.
- `paper/` — Camera-ready preprint ([`RegisterLoRA_Casella_arXiv.pdf`](paper/RegisterLoRA_Casella_arXiv.pdf)), LaTeX source (`main.tex`), Markdown manuscript, vector figures, and [`ELI5_REGISTER_LORA.md`](paper/ELI5_REGISTER_LORA.md).
- `demo/showcase_128k.html` — Zero-dependency offline interactive `128K` chunk-by-chunk register & gate telemetry explorer.
- `tests/test_sdk.py` — Contract, `SymState` round-trip, strictly prefix-causal readout, strict 7-checkpoint load integrity, figure-script, and AST Bitter-Lesson purity tests (`python3 -m unittest discover -s tests`).

---

## Citation

```bibtex
@misc{casella2026registerlora,
  title     = {RegisterLoRA: Fixed-Size Associative and Scalar Working Memory for Frozen LLMs},
  author    = {Casella, Stephen},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24848746},
  url       = {https://doi.org/10.5281/zenodo.24848746}
}
```

## License

Apache License 2.0 — Copyright 2026 Stephen Casella. See [`LICENSE`](LICENSE).
