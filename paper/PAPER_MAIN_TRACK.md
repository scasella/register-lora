# RegisterLoRA: Fixed-Size Associative and Scalar Working Memory for Frozen LLMs

**Author:** Stephen Casella  
**Code, Checkpoints & Telemetry:** [https://github.com/scasella/register-lora](https://github.com/scasella/register-lora)

---

## Abstract

Long-horizon LLM agents hit a **context-compaction wall**: once base key-value (KV) caches are evicted at chunk or session boundaries (`Zero-KV`), parameter-matched `LoRA`, sliding-window caches (`Sliding-4K`), rolling text summaries (`/compact`), continuous soft-prompt recurrences (`RMT`), and even native hybrid linear-attention states (`GatedDeltaNet`) rapidly forget or drift over exact symbolic state. We introduce **RegisterLoRA**, a lightweight (`0.29M–0.91M` trainable parameters), zero-base-mutation sidecar that attaches a fixed-size dual-bank working memory—a discrete-gated associative Delta-Rule matrix bank (`AssocDeltaMemory`) paired with a bounded discrete scalar register bank (`DiscreteSymALU`)—to frozen Transformers and hybrid SSM-Attention backbones via a parameter-free unit-$\ell_2$ `BackboneAdapter` and zero-initialized `ContextGatedReadBack`. Persistent `float32` state occupies strictly **`16.04 KiB` (`16,428 B`, set/count mode)** or **`32.04 KiB` (`32,812 B`, unit-norm key-value overwrite & copy mode)** independent of stream length, with exact **`0.000000` step-0 logit parity** against the unmodified base model.

Across **`Qwen3.5-0.8B`** (24L hybrid SSM+Attention), **`Granite-3.1-2B`** (40L MuP GQA), and **`Qwen2.5-7B-Instruct`** (`7.6B`, 28L GQA):
1. On **OOD-Long Coding Compaction** (`24–36` turns, unseen `.go`/`.cpp` files), 3-seed `7.6B` RegisterLoRA achieves **`72.00 ± 3.61%` Exact All** (`99.00 ± 1.00%` Dirty), beating `Full-KV LoRA` (`51.00 ± 4.36%`, `+21.00 pp`, episode-clustered 95% CI `[+12.67, +29.33] pp`, pooled McNemar $p = 1.08 \times 10^{-8}$, **`9,474×` less carried state**), `RMT-LoRA` (`8.33 ± 0.58%`), and `Native-SSM Carry` on `Qwen3.5-0.8B` (`12.33 ± 0.58%`), while improving strictly prefix-causal live-state `WikiText-2` NLL on calibrated backbones (`-0.0672 ± 0.0301` on `7.6B`; `-0.1580 ± 0.0067` on `Granite`).
2. Trained only at `~1.2K–2K` tokens under matched multi-query baseline supervision, `7.6B` RegisterLoRA extrapolates zero-shot to `128K` on official **`BABILong qa1`** (`82% → 90% → 82% → 68% → 56%`, `+53.00 pp` vs `Sliding-4K`, `+72.00 pp` vs `RMT-LoRA`) and custom multi-hop **`RULER`-style variable tracking** (`20.0%` at `128.4K`, `+25.60 pp` vs `Sliding-4K`) at flat `14.63–14.90 GiB` VRAM and `2,563–2,695 tok/s` on one `24 GB` L4 GPU where `Full-KV` hits `CUDA OOM`, while candidly trailing `Sliding-4K` on two-actor counting (`BABILong qa7`).
3. Serialized `16,780 B` `.safetensors` states yield **`25/25` identical output strings** across all four `Apple MLX` $\leftrightarrow$ `PyTorch MPS` execution paths (`1.12–1.75 ms` state load, `≤ 2.03 × 10^-6` isolated pure-module fp32 parity).

---

## 1. Problem Formulation & Motivation

Autonomous LLM agents must track exact symbolic facts—dirty files, entity locations, variable bindings, and running counts—across tens to hundreds of thousands of tokens while periodically compacting or evicting base KV caches. Under strict `Zero-KV` compaction, `S_t = Update(S_{t-1}, C_t)` carries only a fixed-size state `S_t` across chunk boundaries while the base model's KV cache is cleared after every chunk.

Four core failure modes motivate RegisterLoRA:
1. **Prompt-level & sliding-window decay:** Rolling `/compact` summaries lose exact facts (`12.5%` on `7.6B` coding compaction); `Sliding-4K` retains only the tail `3,840` tokens (`~212–213 MiB`) and collapses once facts age out of the window (`8.0%` on `128K` `BABILong qa1`, `0.0%` on `26.3K–128.4K` VT).
2. **Continuous soft-prompt drift:** `RMT-LoRA` (`M=16`, `112 KiB` bf16 boundary representation) modifies its continuous memory prompt on every observed chunk (`||Δm_t|| / ||m_t|| = 0.167` on `qa1`, `0.151` on VT), driving `cos(m_t, m_0) → 0.0070` (`qa1`) / `0.0029` (VT).
3. **Native hybrid SSM leakage:** Retaining `Qwen3.5-0.8B`'s `18.84 MiB` native `GatedDeltaNet` recurrent states across chunks while evicting its 6 full-attention layers' KV caches still collapses to `12.33%` Exact All.
4. **Full-KV VRAM wall:** On `Qwen2.5-7B-Instruct` (`56 KiB/tok` bf16 KV cache), a theoretical `128K` KV cache requires `7.00 GiB` on top of `14.23 GiB` frozen weights and hits `CUDA OOM` (`0/10`) on a `24 GB` L4 GPU.

![Figure 1: Horizon Extrapolation and O(1) Working-Memory Footprint](figures/fig1_horizon_wall_128k.svg)

---

## 2. Method: RegisterLoRA

![Figure 2: RegisterLoRA Dual-Bank Architecture](figures/fig2_architecture.svg)

### 2.1 Dynamic Unit-L2 `BackboneAdapter`
Pre-LayerNorm tap residual norms span **`50.2×`** across audited frozen backbones (`14` coding chunks): `5.93 ± 0.63` on `Qwen3.5-0.8B` (`L_19`, `D=1024`), `178.11 ± 993.44` on MuP `Granite-3.1-2B` (`L_30`, `D=2048`), and `297.70 ± 1586.08` on `Qwen2.5-7B-Instruct` (`L_21`, `D=3584`). Tap and readback layers follow explicit family defaults: `L_tap = 19, L_rb = (19, 22)` on 24L Qwen3.5; `30, (30, 36)` on 40L Granite; `21, (21, 25)` on 28L Qwen2.5 (fallback `round(0.75 N_L)`). At both `L_0` and `L_tap`, `BackboneAdapter` applies the backbone's own `input_layernorm` to obtain `x`, then applies parameter-free per-token unit-$\ell_2$ scaling in `float32`:

$$\tilde{x}_i = \frac{x_i}{\max\!\left(\sqrt{\sum_j x_{i,j}^2 + 10^{-6}},\, 10^{-4}\right)}, \qquad x \in \{\mathrm{LN}_0(h_{L_0}),\, \mathrm{LN}_{\text{tap}}(h_{L_{\text{tap}}})\}.$$

Readback injection scales `(rb_mid, rb_final)` follow explicit per-family branches: `(0.25, 3.0)` on `Qwen3.5-0.8B`, `(4.0, 24.0)` honoring `logits_scaling = 8.0` on MuP `Granite-3.1-2B`, and `(6.0, 6.0)` on `Qwen2.5-7B-Instruct`.

### 2.2 Dual-Bank Working Memory (`16.04 KiB` / `32.04 KiB`)
A 5-view `ChunkSemanticPooler` projects $\tilde{x}_{\text{tap}}$ through a `d_bot = 24` bottleneck and extracts layer-normed mean, max, min, and two learned salient-token attention summaries into $u_{\text{sem}} \in \mathbb{R}^{120}$. Persistent `float32` state $S_t = (M_t, h_{\text{alu}, t}, n_t)$ holds:

- **Bank 2 (`AssocDeltaMemory`, $M_t \in \mathbb{R}^{4 \times d_v \times 256}$):** Token attention $\alpha_h(\tilde{x}_{\text{tap}})$ pools lexical vectors $\tilde{x}_{L_0}$ via a **2-Smooth + 2-Span Multi-Lag Key Pooler** (heads `0, 1` pool unigrams; heads `2, 3` add circular-shifted pairwise elementwise products at lags $\delta \in \{1, 2, 3\}$, shifts `37, 113, 251`). On an audited zero-shot probe comparing `"Edited 'src/router.py' (+12/-3)."` vs `"Edited 'src/parser.py' (+12/-3)."`, span heads reduce key cosine from `0.661 → 0.182` (`0.8B`), `0.657 → 0.418` (`7.6B`), and `0.935 → 0.761` (`Granite`). Frozen QR + Bochner Random Fourier Features map normalized $e_h \in S^{D-1}$ into $k_h \in S^{255}$ (`cos(k_a, k_b) ≈ exp(-||e_a - e_b||^2 / 2)`). Each head emits a discrete STE write gate $\beta_h \in \{0, 1\}$ (`NOWRITE` / `WRITE`) and retention gate $g_h \in \{1, 0.90, 0.50, 0\}$ (`HOLD` / decay / `CLEAR`):

$$M_{t,h} = g_h M_{t-1,h} + \beta_h \left(v_h - \left(g_h M_{t-1,h}\right) k_h\right) k_h^\top.$$

  - **Set/Count Mode (`d_v = 4`, `16,384 B`):** $v_h \in \mathbb{R}^4$ is a constant per-head channel vector, so each head stores membership/count signatures (`M_t` + `h_alu` + `n_t` = `16,428 B` = `16.04 KiB`).
  - **KV Overwrite & Copy Mode (`d_v = 8`, `32,768 B`):** A separate value pooler extracts unit-norm target value $v_{\text{new}, h} \in S^7$ and source query $q_{\text{src}, h} \in S^{255}$; a discrete STE copy gate $c_h \in \{0, 1\}$ selects direct write (`c_h = 0`) or associative copy (`c_h = 1`) from $M_{t-1,h} q_{\text{src},h}$ (normalizing nonzero readouts to $S^7$):

$$v_h = (1 - c_h)\, v_{\text{new}, h} + c_h\, \operatorname{norm}\!\left(M_{t-1,h}\, q_{\text{src},h}\right), \qquad \operatorname{norm}(u) = \frac{u}{\max(\|u\|_2, 10^{-4})}.$$

  Total state: `32,768 + 40 + 4 = 32,812 B = 32.04 KiB` (`457,523×` smaller at `16.04 KiB` and `229,068×` smaller at `32.04 KiB` than a `7.00 GiB` theoretical `128K` `Qwen2.5-7B` KV cache).

- **Bank 1 (`DiscreteSymALU`, `40 B`):** Maintains `h_alu = (a_t, p_t)` with `8` linear scalar registers $a_t \in [-1, 1]^8$ (step size `1/32`) and `2` phase channels $p_t \in [-1, 1]^2$, updated via 5 discrete STE opcodes (`NOOP`, `INC`, `DEC`, `RESET`, `FLIP`):

$$a_{t+1} = \mathrm{clip}\!\Big(\big(p_{\mathrm{NOOP}} + p_{\mathrm{INC}} + p_{\mathrm{DEC}}\big) a_t + \tfrac{1}{32}(p_{\mathrm{INC}} - p_{\mathrm{DEC}}) - p_{\mathrm{FLIP}} a_t,\; -1,\; 1\Big).$$

### 2.3 Zero-Initialized `ContextGatedReadBack` & Strictly Prefix-Causal Query Readout
At query time, `AssocDeltaMemory` reads $r_h = M_{t,h} q_h$, concatenates all head readouts with Bank 1 `(a_t, p_t)` and normalized counter `n_t`, and passes them through `SymComputeSlot` and two zero-initialized residual readbacks (`W_down = 0`, exact `0.000000` step-0 logit difference).

For **strictly prefix-causal autoregressive language modeling** (`WikiText-2` NLL), pooling a single query key $q_c$ across the entire passage leaks future tokens into earlier positions. Our causal query path (`compute_query_readout_causal` / `query_chunk_logits_causal`) replaces global softmax attention over positions $1 \dots T$ with prefix-normalized cumulative weights $\tilde{\alpha}_{h,i,j} = w_{h,j} / \sum_{u \le i} w_{h,u}$ ($j \le i$), computing an exact prefix-causal key $q_{h,i}$ and readout $M_{t,h} q_{h,i}$ at every position $i$. On live suffix-mutation tests across all 3 backbones, modifying suffix tokens yields **`0.00e+00`** max absolute logit diff on prefix positions (vs `0.44–1.79` non-causal).

### 2.4 5-Stage STE Homotopy & Live-State Calibration
Training progresses through 5 stages (`S0–S4`) annealing straight-through Gumbel/STE temperatures (`tau: 2.0 → 0.25`) to exact discrete execution (`argmax` / threshold gates) with background quiescence regularization ($\lambda_{\text{bg}}$) and optional post-snap live-state `WikiText-2` / `GSM8K` calibration (`+160` steps on `7.6B s101`, `+240` steps on `Granite v4.1`).

---

## 3. Experimental Results

### 3.1 Multi-Backbone Scaling & Strictly Prefix-Causal `WikiText-2` NLL
Evaluated on `OOD-Long` Coding Compaction (`n=100` episodes, 3 fixed seeds `101/202/303` on `0.8B` & `7.6B`, 1 seed on `Granite`). Live `WikiText-2` NLL is measured strictly prefix-causally on `200` disjoint passages from `Salesforce/wikitext:wikitext-2-raw-v1/validation` (`0` overlap with all `500` `general_preserve.jsonl` training rows) across `5` held-out `OOD-Long` live states (`ep=[0, 20, 40, 60, 80]`).

![Figure 3: Multi-Backbone OOD-Long Coding Compaction](figures/fig3_scale_and_baselines.svg)

| Backbone | Method | Params | State | OOD-Long Exact All | Dirty Acc | Causal Fresh ΔNLL | Causal Live ΔNLL (5 states) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-0.8B** *(24L Hybrid)* | **RegisterLoRA (Ours)** | 290K | **16.04 KiB** | **62.00 ± 21.66%** | **95.00 ± 5.29%** | `-0.1051` | `+0.0162 ± 0.0519` *(uncal.)* |
| | MatchedLoRA Full-KV | 294K | 33.73 MiB | 52.67 ± 10.41% | 89.67 ± 5.86% | — | — |
| | RMT-LoRA (`M=16`) | 293K | 32.00 KiB | 13.67 ± 1.53% | 48.33 ± 5.51% | — | — |
| | Native-SSM Carry (`18 GDN`) | 294K | 18.84 MiB | 12.33 ± 0.58% | 51.67 ± 0.58% | — | — |
| | MatchedLoRA Zero-KV | 294K | 0 B | 12.00 ± 0.00% | 50.00 ± 0.00% | — | — |
| **Granite-3.1-2B** *(40L MuP)* | **RegisterLoRA v4.1 (Ours)** | 534K | **16.04 KiB** | **73.0%** *(1s)* | **100.0%** | `-0.1682` | **`-0.1580 ± 0.0067`** *(cal.)* |
| | MatchedLoRA Full-KV | 532K | 340.1 MiB | 61.0% *(1s)* | 89.0% | — | — |
| | MatchedLoRA Zero-KV / Stock | 532K / 0 | 0 B | 12.0% / 7.0% | 50.0% / 51.0% | — | `0.0000` |
| **Qwen2.5-7B-Instruct** *(7.6B)* | **RegisterLoRA (Ours)** | 900K | **16.04 KiB** | **72.00 ± 3.61%** | **99.00 ± 1.00%** | `-0.1262` | **`-0.0672 ± 0.0301`** *(cal.)* |
| | MatchedLoRA Full-KV | 897K | 148.4 MiB | 51.00 ± 4.36% | 89.33 ± 2.52% | — | `-0.1161` *(s101)* |
| | Stock Rolling `/compact` | 0 | ~200 B | 12.5% *(n=40)* | 72.5% | `0.0000` | `0.0000` |
| | MatchedLoRA Zero-KV | 897K | 0 B | 10.00 ± 3.61% | 48.33 ± 2.08% | — | — |
| | RMT-LoRA (`M=16`) | 907K | 112.0 KiB | 8.33 ± 0.58% | 48.67 ± 1.15% | — | — |

- **Statistical Rigor (Episode-Clustered CIs):** On `7.6B`, RegisterLoRA beats `Full-KV LoRA` on all 3 seeds (`73/75/68%` vs `48/56/49%`, `+21.00 pp`, episode-clustered 95% CI **`[+12.67, +29.33] pp`**, pooled $N=300$ McNemar $p = 1.08 \times 10^{-8}$) with **`9,474×`** less carried state. On `0.8B`, RegisterLoRA (`75/74/37%`) vs `Full-KV` (`56/41/61%`, per-seed margins `+19, +33, -24 pp`) gives `+9.33 pp` (episode-clustered 95% CI `[+2.33, +16.33] pp`, pooled $p = 0.014$), and beats `Native-SSM Carry` (`12.33%`) by `+49.67 pp` (ep-clustered CI `[+43.00, +56.33] pp`).

### 3.2 Zero-Shot `128K` Benchmarks (Matched Multi-Query Baselines)
All baselines (`MatchedLoRA Full-KV`, `MatchedLoRA Slide-4K`, `RMT-LoRA`) are trained under matched multi-query supervision (`3,267` sequences on `qa1`/`qa7`; `4,200` sequences on custom VT).

| Benchmark (Measured Mean Tok) | Method | State | H1 | H2 | H3 | H4 | H5 (128K) | Peak VRAM (H5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BABILong `qa1`** *(3.7K, 15.7K, 31.8K, 63.8K, 127.6K; PG19)* | **RegisterLoRA (Ours)** | **32.04 KiB** | 82.0% | **90.0%** | 82.0% | 68.0% | **56.0%** (28/50) | 14.63 GiB |
| | MatchedLoRA Full-KV (MQ) | 215M→OOM | **96.0%** | 84.0% | **86.0%** | **75.0%** (3/4; 4/20)\* | CUDA OOM (0/10) | OOM (20.64 GiB) |
| | Stock 7B Full-KV† | 215M→OOM | 92.0% | 84.0% | 76.0% | 66.7% (2/3; 3/15)\* | CUDA OOM (0/8) | OOM (21.48 GiB) |
| | MatchedLoRA Slide-4K (MQ) | 212 MiB | **96.0%** | 40.0% | 20.0% | 16.0% | 8.0% (4/50) | 15.57 GiB |
| | RMT-LoRA (`M=16`) | 112.0 KiB | 10.0% | 14.0% | 14.0% | 0.0% (0/4; 4/25)\* | 0.0% (0/2; 2/25)\* | **14.24 GiB** |
| **BABILong `qa7`**§ *(4K–128K; Majority `"one"` = 56.0%)* | RegisterLoRA (Ours) | **32.04 KiB** | 54.0% | 52.0% | 46.0% | 50.0% | 48.0% (24/50) | 14.67 GiB |
| | MatchedLoRA Full-KV (MQ) | 211M→OOM | **86.0%** | **78.0%** | **74.0%** | **75.0%** (3/4; 4/20)\* | CUDA OOM (0/10) | OOM (20.63 GiB) |
| | Stock 7B Full-KV† | 208M→OOM | 24.0% | 20.0% | 8.0% | 0.0% (0/3; 3/15)\* | CUDA OOM (0/8) | OOM (20.63 GiB) |
| | MatchedLoRA Slide-4K (MQ) | 212 MiB | **86.0%** | 68.0% | 66.0% | 56.0% | **52.0%** (26/50) | 15.57 GiB |
| | RMT-LoRA (`M=16`)§ | 112.0 KiB | 56.0% | 56.0% | 56.0% | 66.7% (2/3; 3/25)\* | 50.0% (1/2; 2/25)\* | **14.28 GiB** |
| **Custom `RULER`-Style VT** *(3.3K, 13.2K, 26.3K, 52.4K, 128.4K;‖ 16-way)* | **RegisterLoRA (Ours)** | **32.04 KiB** | 48.0% | 30.0% | 34.0% | 36.0% | **20.0%** (10/50) | 14.90 GiB |
| | MatchedLoRA Full-KV (MQ) | 203M→OOM | **96.0%** | **90.0%** | **90.0%** | **60.0%** (3/5; 5/20)\* | CUDA OOM (0/10) | OOM (20.60 GiB) |
| | Stock 7B Full-KV† | 203M→OOM | 60.0% | 24.0% | 48.0% | 50.0% (2/4; 4/15)\* | CUDA OOM (0/8) | OOM (20.52 GiB) |
| | MatchedLoRA Slide-4K (MQ) | 213 MiB | **96.0%** | 6.0% | 0.0% | 0.0% | 0.0% (0/50) | 15.58 GiB |
| | RMT-LoRA (`M=16`, MQ) | 112.0 KiB | 8.0% | 8.0% | 10.0% | 0.0% (0/5; 5/25)\* | 0.0% (0/2; 2/25)\* | **14.29 GiB** |
| **`SWE-bench`-Derived Prose** *(0.8B; 2K, 8K, 32K, 64K, 128K; M4)* | RegisterLoRA v4.1 | **16.04 KiB** | 35.0%◊ | 15.0%◊ | **15.0%**◊ | **12.5%** (5/40) | **30.0%** (6/20) | **2.10 GiB** |
| | Full-KV LoRA | 1.60 GiB | **72.5%** | **20.0%** | 14.3% (4/28; 28/40)\* | 0.0% (0/6; 6/10)\* | 0.0% (0/2; 2/3)\* | 4.85 GiB |
| | Sliding-4K LoRA | 75.9 MiB | **72.5%** | 12.5% | 2.5% (1/40) | 10.0% (4/40) | 5.0% (1/20) | 2.18 GiB |
| | Rolling `/compact` | ~128 B | 20.0% | 0.0% | 0.0% (0/7; 7/8)\* | — | — | 2.48 GiB (32K) |

*\*Wall-clock cap (`150–240 s`; `420 s` at 32K prose) reached. †`Stock 7B Full-KV` uses `n=25` at H1–H3. §All 5 `qa7` splits (`n=50`) share gold histogram `{none: 20, one: 28, two: 2}` (`56.0%` majority `"one"`); `RMT-LoRA` predicted `"one"` on `155/155` trials; `RegisterLoRA` scored `54/52/46/50/48%` under the YaRN-shared histogram audit (`60/48/44/48/46%` under standard RoPE in the initial run) and trailed `Sliding-4K (MQ)` (`-11.50 pp`, `p = 0.0220`). ‖An intermediate `105.0K` VT split (`1,120` chunks) scored `14.0%` (`7/50`) for `RegisterLoRA`, `0.0%` for `Slide-4K`/`RMT`, and `CUDA OOM` for `Full-KV`. ◊`2K–32K` prose splits selected the `v4.1` checkpoint; `64K–128K` are strictly held-out.*

### 3.3 Systems Efficiency, Mechanistic Traces & Cross-Runtime Portability

![Figure 4: Discrete Gate Selectivity vs. Continuous Soft-Prompt Drift](figures/fig4_gate_dynamics.svg)

- **Hardware Efficiency (`24 GB` NVIDIA L4, `Qwen2.5-7B-Instruct`):** Frozen weights occupy an exact measured **`14.23 GiB`**. Parallel chunk prefix batching yields **`2,695 tok/s` at `128K` on `qa1`** (`2.6×` faster than `RMT-LoRA` `1,023 tok/s`) and **`2,705 tok/s` at `64K`** (`2.4×` faster than matched `Full-KV` `1,113 tok/s`), and **`2,563 tok/s` at `128.4K` on VT** (`2.2×` faster than `RMT-LoRA` `1,176 tok/s`), at `+0.40 GiB` active overhead (`14.63 GiB` on `qa1`, `14.90 GiB` on VT). `Sliding-4K` processes `2,114–2,728 model tok/s` over its truncated `3,840`-token tail.
- **Discrete Selectivity vs. Continuous Drift (`qa1` 128K, `1,691` chunks):** Head-level `NOWRITE = 99.07%`, `HOLD = 99.85%`; all-4-head simultaneous `NOWRITE = 97.34%` (`1,646/1,691`), `HOLD = 99.59%` (`1,684/1,691`), mean occupancy `7.05`. `RMT-LoRA` modifies its soft prompt on every chunk (`||Δm_t|| / ||m_t|| = 0.167` on `qa1`, `0.151` on VT; final `cos(m_t, m_0) = 0.0070` / `0.0029`).
- **Cross-Runtime Portability (Apple M4 Pro):** All four paths (`MLX→MLX`, `MLX→PyTorch MPS`, `PyTorch→MLX`, `PyTorch→PyTorch`) produce **`25/25` identical output strings** on both `Qwen3.5-0.8B` (`14/25` gold Exact All) and `Granite-3.1-2B` (`15/25` gold) from a `16,780 B` `.safetensors` file; median state-load latencies are `1.12–1.75 ms` (`MLX` save `0.55 ms`, `PyTorch MPS` save `39.95–40.30 ms`), isolated pure-module fp32 diff is `≤ 2.03 × 10^-6`, and minimum end-to-end Qwen MPS final-memory cosine is `0.9353`.

---

## 4. Limitations & Future Work

1. **Multi-entity transfer updates (`BABILong qa7`):** Rank-1 per-chunk Bank 2 writes bottleneck two-actor transfers (`"A gave X to B"`), leaving RegisterLoRA at `46–54%` and trailing `Sliding-4K`; extending Bank 2 to `K = 2` parallel write slots per chunk is a direct next step.
2. **Multi-hop value attenuation (`Custom VT`):** Retrieval cross-talk in `d_v = 8` caps accuracy at `36%` (`52.4K`) and `14–20%` (`105K–128.4K`), trailing `Full-KV` where `Full-KV` fits; larger `d_v ∈ {16, 32}` (`128.04 KiB` at `d_v = 32`) or discrete value codebooks should tighten multi-hop fidelity.
3. **Small-model STE snap variance:** One of three seeds on `Qwen3.5-0.8B` drifted during discrete sharpening (`±21.66%` std), whereas all three seeds at `7.6B` converged tightly (`±3.61%` std).
4. **Finite associative capacity & training budget asymmetry:** Fixed `d_k = 256` bounds near-orthogonal key bindings, and per-method comparisons reflect distinct training recipes (exact steps, batch sizes, LRs, and processed tokens are documented in Appendix Table 4 of the LaTeX manuscript).

---

## References
See [main.tex](main.tex) for the full 14-entry bibliography (`Behrouz et al. 2025`, `Bulatov et al. 2022`, `Dao & Gu 2024`, `Hsieh et al. 2024`, `Hu et al. 2022`, `Jimenez et al. 2024`, `Kuratov et al. 2024`, `Li et al. 2024`, `Merity et al. 2017`, `Peng et al. 2024`, `Sun et al. 2025`, `Xiao et al. 2024`, `Yang et al. 2025`, `Zhang et al. 2023`).
