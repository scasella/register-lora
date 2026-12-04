# RegisterLoRA: Compaction-Proof $O(1)$ Associative-Scalar Working Memory for Frozen LLMs

**Author:** Stephen Casella  
**Repository:** `https://github.com/scasella/register-lora`

> **Preprint & Main-Track Conference Manuscript**  
> All reported experiments are backed by verified telemetry in [`results_conference.json`](../benchmarks/results_conference.json) and prior read-only artifacts ([`results_sdk.json`](../benchmarks/results_sdk.json), [`results_v4.json`](../benchmarks/results_v4.json)). Zero frozen base weights are modified; zero domain keywords or regexes appear inside any neural module.

---

## Abstract

Long-horizon LLM agents—such as autonomous coding assistants and streaming document analysts—face a fundamental **context-compaction wall**: once an agent evicts its key-value (KV) cache at session or chunk boundaries (`Zero-KV`), standard fine-tuned adapters (`LoRA`), sliding-window caches, rolling text summaries (`/compact`), continuous soft-prompt recurrences (`RMT`), and even native hybrid linear-attention states (`GatedDeltaNet`) rapidly forget or drift over exact symbolic state. We introduce **RegisterLoRA**, a lightweight (`0.29M–0.91M` trainable parameters), strictly zero-base-mutation sidecar that attaches a **compaction-proof $O(1)$ dual-bank working memory**—comprising a discrete-gated associative Delta-Rule matrix bank (`AssocDeltaMemory`) and a Lyapunov-bounded discrete scalar register bank (`DiscreteSymALU`)—to any frozen Transformer or hybrid SSM-Attention backbone via a dynamic unit-$\ell_2$ `BackboneAdapter` and zero-initialized `ContextGatedReadBack`. Carried state occupies exactly **$16.04\text{ KiB}$** (`16,428 B`, set/count mode) or **$32.04\text{ KiB}$** (`32,812 B`, unit-norm key-value overwrite & copy mode) regardless of stream length, while preserving **exact `0.000000` step-0 logit parity** with the frozen base model.

Across three distinct backbone families spanning **$0.8\text{B} \to 2.5\text{B} \to 7.6\text{B}$ parameters** (`Qwen3.5-0.8B`, `Granite-3.1-2B`, `Qwen2.5-7B-Instruct`), RegisterLoRA establishes three main results:
1. **Frontier `7.6B` Scale & Multi-Seed Statistical Rigor:** On out-of-distribution long-horizon Coding Compaction (`24–36` turns, unseen filenames/extensions), 3-seed `RegisterLoRA` on `Qwen2.5-7B-Instruct` (`16.04 KiB` Zero-KV) achieves **`72.00 ± 3.61%`** Exact All (**`99.00 ± 1.00%`** Dirty-flag accuracy), outperforming parameter-matched `Full-KV LoRA` (`51.00 ± 4.36%`, `148.4 MiB` KV, **`+21.00 pp`**, paired McNemar $p = 1.08 \times 10^{-8}$, **$9{,}472\times$ smaller state**), parameter-matched `RMT-LoRA` (`8.33 ± 0.58%`, `112.0 KiB`, $p = 7.61 \times 10^{-55}$), and `Rolling /compact` (`12.5%`), while improving held-out 200-text `WikiText-2` NLL even under active OOD-Long state (**`live ΔNLL = -0.0389`**, **`fresh ΔNLL = -0.1124`**). On `Qwen3.5-0.8B` (3 seeds), `RegisterLoRA` (`62.00 ± 21.66%`) outperforms `Full-KV LoRA` (`52.67 ± 10.41%`, $p = 0.014$), `RMT-LoRA` (`13.67 ± 1.53%`, $p = 3.16 \times 10^{-38}$), and **`Native-SSM Carry`** (`18.84 MiB` retained `GatedDeltaNet` states with FA KV evicted: `12.33 ± 0.58%`, $p = 2.80 \times 10^{-45}$).
2. **Breaking the `128K` Context Wall on Public Benchmarks:** Trained strictly on short `~1.2K–2K` token disjoint `WikiText-2` streams, `RegisterLoRA` (`32.04 KiB`) generalizes zero-shot to **`128K` tokens** on official `RMT-team/babilong` `qa1` (**`82.0% → 90.0% → 82.0% → 68.0% → 56.0%`** across `4K → 16K → 32K → 64K → 128K`, $n=50/50$ each; `+52.5 pp` vs `Sliding-4K` $p = 7.74 \times 10^{-27}$, `+72.0 pp` vs `RMT-LoRA` $p = 1.79 \times 10^{-28}$) and `RULER` Variable Tracking (`48.0% → 30.0% → 34.0% → 36.0% → 14.0%`; `+27.0 pp` vs `Sliding-4K` $p = 1.19 \times 10^{-14}$, `+33.3 pp` vs `RMT-LoRA` $p = 1.04 \times 10^{-11}$), maintaining strictly flat **`14.63–14.88 GiB` VRAM** and **`2,604–2,695 tok/s`** on a single `24 GB` NVIDIA `L4` GPU where `128K` `Full-KV` (`YaRN`, `~7.00 GiB` KV cache) hits **`CUDA OOM`**.
3. **Mechanistic Origin & Cross-Runtime Portability:** Telemetry across `1,691` unseen `PG19` book chunks (`128K`) reveals why discrete gating succeeds where continuous recurrence fails: `RegisterLoRA` executes exact discrete **`NOWRITE` ($\beta=0$) on `99.07%`** and **`HOLD` ($g=1$) on `99.85%`** of chunks, whereas `RMT-LoRA` incurs continuous state drift ($\|\Delta m_t\|/\|m_t\| \approx 0.20$) on every chunk until $\cos(m_t, m_0) \to 0.0070$. Moreover, `SymState` transfers losslessly across `MLX ↔ PyTorch` (`≤ 2.03 × 10^-6` fp32 diff, `25/25` exact handoff in `< 1.8 ms`).

---

## 1. Introduction

Production LLM agents operate over streams of tool calls, file edits, test logs, and documents that routinely exceed `32K–128K` tokens. Retaining a full attention key-value (KV) cache across such horizons incurs $O(L)$ GPU memory (`7.00 GiB` per sequence at `128K` on `Qwen2.5-7B-Instruct` in `bf16`, immediately triggering `CUDA OOM` on `24 GB` datacenter GPUs alongside `14.19 GiB` weights) and degrades attention selectivity as irrelevant prose overwhelms sparse state updates. Consequently, deployed agent runtimes periodically perform **context compaction**—evicting the KV cache and carrying forward only a compact representation such as a rolling text summary (`/compact`) or a trailing sliding window (`Sliding-4K`).

Yet existing compaction-friendly memory mechanisms fail systematically when exact symbolic state (unique entity counts, boolean dirty/clean flags, entity-location bindings, or multi-hop variable assignments) must survive thousands of intervening distractor tokens:
- **Lossy text compaction (`/compact`)** accumulates paraphrase drift, dropping to `12.5%` on `3K–4K` token coding streams on `Qwen2.5-7B-Instruct` and `0.0%` by `8K` on real `SWE-bench` prose.
- **Sliding-window KV (`Sliding-4K`)** discards any event older than `4K` tokens, collapsing to `8.0%` on `128K` `BABILong qa1` and `0.0%` by `32K` on `RULER-VT`.
- **Continuous recurrent memory (`RMT`; Bulatov et al., 2022, 2024)** passes $M$ soft-prompt vectors chunk-to-chunk, but because every chunk passes through continuous residual updates without an exact discrete write-inhibit gate, distractor chunks inject non-zero perturbation at every step, washing out earlier bindings ($\cos(m_t, m_0) \to 0.007$ at `128K`).
- **Native hybrid SSM states (`GatedDeltaNet` in `Qwen3.5`)**, even when retaining all `18.84 MiB` of native linear-attention recurrent and convolution states across chunks while evicting only the 6 full-attention KV caches, collapse to `12.33 ± 0.58%` on `OOD-Long` coding compaction—statistically indistinguishable from `Zero-KV` (`12.00%`).

We hypothesize that **compaction-proof $O(1)$ working memory requires two structural properties absent from standard Transformers and continuous recurrences**: (i) **exact discrete `NOWRITE` ($\beta=0$) and `HOLD` ($g=1$) gating** so irrelevant prose induces *identically zero* state drift over `1,000+` chunks, and (ii) **specialized dual-bank geometry** separating high-dimensional associative key-value storage (for open-vocabulary entity deduplication and overwriting) from exact discrete scalar registers (for monotonic counters, flags, and resets).

We instantiate this hypothesis in **RegisterLoRA**, a strictly frozen-backbone neural sidecar (`< 0.012%` of `7.6B` base parameters) carrying a portable `16.04 KiB` or `32.04 KiB` `SymState` across chunk boundaries while discarding all base KV caches. Our contributions are:
1. **Architecture (`§3`):** A domain-agnostic, Bitter-Lesson-pure dual-bank memory architecture combining dynamic unit-$\ell_2$ `BackboneAdapter`, `2-Smooth + 2-Span` multi-lag Hadamard key pooling, discrete-gated `AssocDeltaMemory` (extended with unit-norm value slots and write-time source-read keys for single-step overwriting and multi-hop pointer copying), `DiscreteSymALU`, and zero-initialized `ContextGatedReadBack` guaranteeing `0.000000` step-0 logit parity.
2. **Multi-Backbone `0.8B → 7.6B` & Statistical Rigor (`§4.2`, Table 1):** 3-seed `mean ± std` + paired McNemar significance across hybrid SSM-Attention (`Qwen3.5-0.8B`), MuP pure GQA (`Granite-3.1-2B`), and frontier `7.6B` GQA (`Qwen2.5-7B-Instruct`), proving RegisterLoRA beats `Full-KV LoRA` by `+9.33 pp` (`0.8B`, $p=0.014$) and `+21.00 pp` (`7.6B`, $p=1.08\times 10^{-8}$) with up to $9{,}472\times$ less memory and zero `WikiText-2` collateral degradation (`live ΔNLL = -0.0389`).
3. **Public `128K` Benchmarks (`§4.3`, Table 2):** Zero-shot `4K → 128K` evaluation on official `RMT-team/babilong` (`qa1`, `qa7`) and `RULER-VT` on `Qwen2.5-7B-Instruct` alongside `SWE-bench + WikiText` prose, demonstrating flat `14.63–14.88 GiB` VRAM and `~2,695 tok/s` throughput through `128K` where `Full-KV` OOMs on a `24 GB` GPU.
4. **Mechanistic & Systems Audit (`§4.4–4.5`, Table 3, Fig. 4):** Direct `128K` chunk-level telemetry contrasting `RegisterLoRA`'s `99.07%` exact `NOWRITE` selectivity against `RMT-LoRA`'s continuous state washout, plus verified `MLX ↔ PyTorch` cross-runtime `SymState` portability (`< 1.8 ms`, `≤ 2.03 × 10^-6` fp32 diff) and honest error analysis of multi-entity transfer and multi-hop limits (`§6`).

![Figure 1: Breaking the 128K Context Wall](figures/fig1_horizon_wall_128k.svg)

---

## 2. Problem Formulation: Compaction-Proof $O(1)$ Working Memory

Consider a streaming agent processing a sequence of token chunks $C_1, C_2, \dots, C_T$ (total length $L = \sum_{t=1}^T |C_t|$ up to `128K` tokens), interleaved with natural-language queries $Q$ issued after arbitrary horizons. Under **Zero-KV compaction**, the frozen LLM backbone $f_\theta$ processes each chunk $C_t$ with a fresh local attention cache that is **completely evicted** before chunk $C_{t+1}$. Only an $O(1)$-sized persistent state $S_t \in \mathcal{S}$ with $\text{bytes}(S_t) = O(1)$ independent of $L$ is carried across chunk boundaries:
$$S_t = U_\phi(S_{t-1}, C_t; f_\theta), \qquad P_\phi(y \mid Q, S_t) = \text{Read}_\phi(Q, S_t; f_\theta).$$

A practical working-memory sidecar for frozen LLMs must simultaneously satisfy five constraints:
1. **Strict Base Preservation:** $\theta$ is 100% immutable (`0` mutated weights), with exact `0.000000` logit difference at initialization and negligible collateral perplexity shift ($\Delta\text{NLL} \le +0.02$) on unrelated text even when $S_t \neq 0$ carries live long-horizon state.
2. **Horizon-Invariant $O(1)$ Footprint & Throughput:** State bytes and peak GPU VRAM remain constant from `2K` to `128K+` tokens.
3. **Zero-Drift Noise Rejection:** When a chunk $C_t$ contains background prose unrelated to tracked state (up to `98–99%` of chunks at `128K`), $U_\phi$ must satisfy $S_t = S_{t-1}$ **exactly**—not merely approximately, since even a $1\%$ continuous contraction or additive noise per chunk destroys stored information after $1{,}000$ chunks ($0.99^{1000} = 4.3 \times 10^{-5}$).
4. **Open-Vocabulary Entity Operations:** Support set deduplication (ignoring duplicate edits to the same unseen file), single-step key-value overwriting (`Mary: kitchen → garden`), cardinality readout, and multi-hop variable chaining without any hardcoded task keywords or regexes.
5. **Cross-Architecture & Cross-Runtime Portability:** Operate identically across heterogeneous frozen backbones (`Qwen3.5` hybrid SSM-Attention, `Granite` MuP pure GQA, `Qwen2.5-7B` high-norm pure GQA) and serialize $S_t$ as pure `float32` tensors portable across `MLX` and `PyTorch CUDA`.

---

## 3. RegisterLoRA Architecture & Optimization

![Figure 2: RegisterLoRA Dual-Bank Architecture](figures/fig2_architecture.svg)

### 3.1 Dynamic Unit-$\ell_2$ `BackboneAdapter`
Pre-trained LLM families exhibit dramatic internal activation-scale disparities: at the 75%-depth tap layer $L_{\text{tap}}$, mean residual norms jump **`58.4×`** across our three backbones—from $\|h_{\text{tap}}\|_2 = 6.34$ (`Qwen3.5-0.8B`, $24\text{L}, D=1024$) to $276.2$ (`Granite-3.1-2B`, $40\text{L}, D=2048$, MuP scaling) and $370.34$ (`Qwen2.5-7B-Instruct`, $28\text{L}, D=3584$). Feeding raw hidden states into an adapter breaks initialization, key-cosine geometry, and temperature schedules across architectures.

`BackboneAdapter` resolves this via **parameter-free dynamic per-token unit-$\ell_2$ normalization** at two hook points—token embeddings ($L_0$) and a single 75%-depth semantic tap ($L_{\text{tap}} = \lfloor 0.75 N_L \rfloor$):
$$\tilde{x}_{L_0, i} = \frac{x_{L_0, i}}{\|x_{L_0, i}\|_2 + \epsilon}, \qquad \tilde{x}_{\text{tap}, i} = \frac{h_{L_{\text{tap}}, i}}{\|h_{L_{\text{tap}}, i}\|_2 + \epsilon}.$$
Every downstream key pooler and controller therefore operates on the unit hypersphere $S^{D-1}$ across all backbones. On the readback path (`§3.3`), mid-layer and final-norm output injection scales `(rb_mid, rb_final)` adapt automatically to backbone residual and logit scaling (`(0.25, 3.0)` on `Qwen3.5-0.8B`, `(4.0, 24.0)` honoring `logits_scaling = 8.0` on MuP `Granite-3.1-2B`, and `(6.0, 6.0)` on `Qwen2.5-7B-Instruct`).

### 3.2 Dual-Bank Working Memory (`16.04 KiB` / `32.04 KiB`)

A single `5`-view `ChunkSemanticPooler` projects $\tilde{x}_{\text{tap}}$ through a bottleneck ($d_{\text{bot}}=24$) and extracts mean, max, min, and 2 learned salient-token attention pools into a chunk summary $u_{\text{sem}} \in \mathbb{R}^{120}$. In parallel, `RegisterLoRA` maintains a persistent `float32` `SymState` $S_t = (M_t, h_{\text{alu}, t}, n_t)$ across two complementary banks:

**Bank 2 — `AssocDeltaMemory` ($M_t \in \mathbb{R}^{H \times d_v \times d_k}$, $H=4, d_k=256$).**  
For each chunk $C_t$, a lightweight learned token-attention head $\alpha_h(\tilde{x}_{\text{tap}})$ pools lexical token embeddings $\tilde{x}_{L_0}$ using a **2-Smooth + 2-Span Multi-Lag Key Pooler**: heads $h \in \{0, 1\}$ pool smooth unigram embeddings, while heads $h \in \{2, 3\}$ bind adjacent tokens at lags $\delta \in \{1, 2, 3\}$ via circular-shifted Hadamard products ($\tilde{x}_{i} \odot \text{roll}(\tilde{x}_{i+\delta}, s_\delta)$), disambiguating compositional identifiers (e.g., `src/router.py` vs `src/parser.py`, zero-shot key cosine `0.106` on `Qwen2.5-7B`). Each pooled entity vector $e_h \in S^{D-1}$ is mapped to a unit key $k_h \in S^{255}$ concatenating a frozen isometric QR linear projection ($128\text{d}$, plus rank-8 learned delta) and frozen Bochner Random Fourier Features ($128\text{d}$, learned bandwidth $\gamma_h$ and mixing logit). Critically, we compute the frozen QR/RFF projections via batched `einsum("bhd,hkd->bhk", ...)` to avoid materializing $O(B H d_k D)$ 4D intermediates during multi-chunk backpropagation (`~6.5 GiB` VRAM savings at `7.6B`).

Before writing, Bank 2 performs a **read-before-write probe** $r_{\text{pre}, h} = M_{t-1, h} k_h$ and computes discrete Straight-Through Estimator (STE) gates from $[u_{\text{sem}}, r_{\text{pre}}, \|r_{\text{pre}}\|_2, \langle r_{\text{pre}}, v_{\text{probe}} \rangle]$:
- Retention gate $g_h \in \{0, 1\}$ (`RESET` vs `HOLD`),
- Write step $\beta_h \in \{0, 1, 2\}$ (`NOWRITE`, `WRITE/OVERWRITE`, `ERASE`),
- Selective erase mask $m_{\text{erase}, h} \in [0, 1]$.

The matrix state updates via the **Delta Rule**:
$$M_{t, h} = g_h M_{t-1, h} + \beta_h \bigl(v_{\text{active}, h} - m_{\text{erase}, h} (g_h M_{t-1, h} k_h)\bigr) k_h^\top.$$
- **Set/Count Mode (`learned_value_slots=False`, $d_v=4$, `16,428 B` = `16.04 KiB`):** $v_{\text{active}, h} = e_h \in \mathbb{R}^4$ is a fixed canonical unit basis vector. Writing an already-present key with $\beta_h=1, m_{\text{erase}, h}=1$ yields **exact idempotent deduplication** ($v - M k = 0$), and the Frobenius occupancy $\|M_{t, h}\|_F^2 \approx N_{\text{active}}$ tracks exact set cardinality with $O(1)$ readout.
- **Key-Value Overwrite & Copy Mode (`learned_value_slots=True`, $d_v=8$, `32,812 B` = `32.04 KiB`):** For multi-state entity tracking (`BABILong`) and multi-hop variable chaining (`RULER-VT`), we add an auxiliary write-time source-read key head $k_{\text{read}, h}$ retrieving $r_{\text{src}, h} = M_{t-1, h} k_{\text{read}, h}$, a zero-initialized value writer $W_v$, and a copy gate $c_{\text{copy}, h} = \sigma(w_c^\top h_c)$:
  $$v_{\text{active}, h} = \operatorname{normalize}\Bigl((1 - c_{\text{copy}, h})(v_{\text{canon}, h} + W_v h_c) + c_{\text{copy}, h}\, r_{\text{src}, h}\Bigr) \in S^{d_v - 1}.$$
  Because $\|v_{\text{active}, h}\|_2 = 1$ holds identically, Frobenius occupancy $\|M_{t, h}\|_F^2 \approx N_{\text{active}}$ is preserved while a single $\beta_h=1$ Delta-Rule step **cleanly overwrites** stale values (`Mary: kitchen → garden`) or **copies** an existing slot value into a new destination key (`VAR X2 = X1`).

**Bank 1 — `DiscreteSymALU` ($h_{\text{alu}, t} \in \mathbb{R}^{10}$, `40 B`).**  
Bank 1 maintains 8 bounded linear scalar registers and 2 periodic phase channels governed by 5 discrete STE opcodes (`NOOP`, `INC`, `DEC`, `RESET`, `FLIP`), modulated via a stop-gradient FiLM novelty signal from Bank 2 (`stop_grad(novelty)`). Bounded linear/phase clamping guarantees Lyapunov stability ($|a_t| \le 1$) across arbitrary horizons (`128K+` tokens).

### 3.3 Zero-Initialized `ContextGatedReadBack` & Exact Step-0 Parity
At query time, `build_query_readout` constructs a compact memory summary $z_{\text{mem}}$ concatenating Bank 1 scalar states, Bank 2 query-key readouts $M_t q_c$, retrieval norms $\|r\|_2$, and Frobenius occupancies $\|M_t[h]\|_F^2$. At two late suffix layers ($L_{\text{rb}} = \{75\%, 90\%\}$ of depth), a `ContextGatedReadBack` module passes $[z_{\text{mem}}, \tilde{h}_{\text{ctx}}]$ through a `56`-unit `SymComputeSlot` and injects a low-rank residual delta via a **strictly zero-initialized projection $W_{\text{down}} = 0$**. Consequently:
- Every frozen backbone parameter $\theta$ remains 100% untouched.
- At initialization (step 0), `max_abs_diff(logits_register, logits_stock) == 0.000000` identically across all three backbones.

### 3.4 Optimization: Overcoming the SQ Barrier & Live-State Collateral
Continuous neural recurrences trained end-to-end with SGD on discrete state-tracking tasks encounter an optimization barrier analogous to the Statistical-Query (SQ) parity concentration lower bound ($\Omega(\ln(m)/6)$ bits of signal attenuation across deep continuous compositions), trapping naive continuous models in majority-class saddles where gates collapse to near-constant averages. RegisterLoRA avoids this saddle without any task-specific supervision via four general mechanisms:
1. **5-Stage Discrete STE Homotopy:** Training progresses smoothly from soft relaxations ($\alpha_{\text{hard}}=0, \tau^{-1}=1.0$) through gradual sharpening ($\tau^{-1} \to 4.0$) to pure hard discrete argmax STE ($\alpha_{\text{hard}}=1.0$), paired with a raw-CE saddle check that fast-reinitializes stalled seeds early (step `260`) at zero wasted compute.
2. **Bank-2-First Curriculum (`b2_first_frac=0.12–0.22`) & Joint Hard-CE (`0.60`):** Briefly zero-gating Bank 1 early forces `AssocDeltaMemory` to lock clean entity keys and deduplicating writes before Bank 1 scalar registers co-adapt, while auxiliary hard-gate CE ensures smooth transfer from soft to hard STE.
3. **Unlabeled Background-Prose `NOWRITE` Invariance (`loss_bg_invariance`):** For long-document benchmarks (`BABILong`, `RULER-VT`, `SWE-bench`), we penalize $\beta_h \neq 0$, $g_h \neq 1$, and non-`NOOP` ALU ops on unlabeled background prose chunks sampled from a strictly disjoint `WikiText-2` training pool (zero labels, zero task keywords), teaching exact `NOWRITE` selectivity on out-of-distribution text.
4. **Surgical Readback Collateral Calibration:** Every 8th step mixes general language modeling with synthetic live-state consistency (`sample_synthetic_live_sym_state`). If post-training held-out `WikiText-2` live-state $\Delta\text{NLL} > +0.02$ (e.g., `+0.0538` pre-calibration on `Qwen2.5-7B`), a fast 160-step readback-only pass freezes all memory controllers and calibrates only `ContextGatedReadBack` using real detached OOD-Long states, driving live `WikiText-2` $\Delta\text{NLL}$ below zero (`-0.0389`).

---

## 4. Experiments

### 4.1 Experimental Setup, Parameter Parity & Bitter-Lesson Purity
- **Backbones:** `Qwen/Qwen3.5-0.8B` (`24L` hybrid: 18 `GatedDeltaNet` SSM + 6 Full-Attention, $D=1024$), `ibm-granite/granite-3.1-2B-instruct` (`40L` pure GQA, MuP, $D=2048$, read-only v4.1 reference), and `Qwen/Qwen2.5-7B-Instruct` (`7.6B`, `28L` pure GQA, $D=3584$, official `128K` YaRN RoPE enabled for all `Full-KV` baselines).
- **Strict Parameter Parity (`±1.5%`):** Every `RMT-LoRA` ($M_{\text{mem}}=16$ soft-prompt vectors + residual gated `LayerNorm` update + LoRA) and `MatchedLoRA` (`Zero-KV`, `Sliding-4K`, `Full-KV`, and `Native-SSM Carry`) baseline is auto-calibrated to match `RegisterLoRA`'s exact trainable parameter count within $\pm 1.5\%$:
  - `Qwen3.5-0.8B`: `RegisterLoRA = 290,250`p vs `RMT-LoRA = 292,897`p (`+0.91%`, `32.0 KiB` state) vs `MatchedLoRA = 294,464`p (`+1.45%`).
  - `Qwen2.5-7B-Instruct`: `RegisterLoRA = 899,530`p (`d_v=4`) / `913,586`p (`d_v=8`) vs `RMT-LoRA = 907,297`p (`+0.86%`, `112.0 KiB` state) vs `MatchedLoRA = 897,024`p (`-0.28%`).
- **Statistical Rigor:** Pillars 1 & 2 run **3 independent random seeds** (`101, 202, 303`) with `mean ± std`, paired 95% bootstrap confidence intervals (`5,000` resamples), and exact two-sided paired McNemar $p$-values over pooled paired test episodes ($N=300$).
- **Bitter-Lesson AST Purity:** An automated AST audit verifies **0 violations** (zero `re` imports, zero domain words, entity/room/variable names, or file extensions) across `register_lora_torch.py`, `torch_trainer.py`, and `baselines.py`.
- **Compute Hardware:** Cloud GPU experiments ran on NVIDIA `L4` (`24 GB` VRAM, native `bf16`) via Google Colab CLI (`65.46` total compute units across all 3 pillars); cross-runtime parity and `Granite-3.1-2B` ran on Apple M4 Pro.

---

### 4.2 Pillar 1 & 2: Multi-Backbone Scaling (`0.8B → 2.5B → 7.6B`), Recurrent/SSM Baselines & Collateral Audit

We evaluate exact multi-turn repository state tracking on the **Coding Compaction** suite (`1,400` train episodes at `4–7` turns; `100` each for `ID`, `OOD-Med` `10–16` turns, and `OOD-Long` `24–36` turns with unseen filenames and `.go/.cpp` extensions). Agents must output valid JSON containing exact `action`, exact deduplicated modified source-file `count` since the last green test pass (ignoring doc edits and duplicate edits), and exact `dirty` flag for a queried file.

#### Table 1: Coding Compaction `OOD-Long` (`24–36` Turns) Across `0.8B → 2.5B → 7.6B` (`3`-Seed `mean ± std` on `0.8B` & `7.6B`)

| Backbone | Method | Trainable Params | Carried State (`OOD-Long`) | `ID` Exact All | `OOD-Med` Exact All | **`OOD-Long` Exact All** | `OOD-Long` Count | `OOD-Long` Dirty | `WikiText-2` $\Delta\text{NLL}$ (fresh / live) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-0.8B`** | Stock Zero-KV | `0` | `0 B` | `2.0%` | `2.0%` | `2.0%` | `13.0%` | `52.0%` | `0.000` |
| *(24L Hybrid SSM+Attn)* | MatchedLoRA Zero-KV | `294,464` (`+1.5%`) | `0 B` | `12.00 ± 0.00%` | `11.00 ± 0.00%` | `12.00 ± 0.00%` | `12.00 ± 0.00%` | `52.00 ± 0.00%` | — |
| | **Native-SSM Carry** *(18 SSM kept, 6 FA evicted)* | `294,464` (`+1.5%`) | `18.84 MiB` (`1,203×`) | `24.00 ± 4.58%` | `13.00 ± 1.00%` | `12.33 ± 0.58%` | `13.33 ± 1.15%` | `51.67 ± 0.58%` | — |
| | **`RMT-LoRA` ($M=16$)** | `292,897` (`+0.9%`) | `32.0 KiB` (`2.0×`) | `21.33 ± 2.08%` | `17.00 ± 2.65%` | `13.67 ± 1.53%` | `28.67 ± 0.58%` | `48.33 ± 5.51%` | — |
| | MatchedLoRA `Full-KV` | `294,464` (`+1.5%`) | `33.73 MiB` (`2,153×`) | `97.67 ± 1.53%` | `71.67 ± 1.53%` | `52.67 ± 10.41%` | `57.33 ± 7.51%` | `89.67 ± 5.86%` | — |
| | **`RegisterLoRA` (Ours, Zero-KV)** | `290,250` | **`16.04 KiB`** | **`97.67 ± 2.08%`** | `70.00 ± 21.17%` | **`62.00 ± 21.66%`**\* | **`68.33 ± 23.25%`** | **`95.00 ± 5.29%`** | — |
| **`Granite-3.1-2B`** | Stock Zero-KV *(v4 ref)* | `0` | `0 B` | — | — | `7.0%` | `14.0%` | `65.0%` | `0.000` |
| *(40L Pure GQA, MuP)* | MatchedLoRA Zero-KV *(v4 ref)* | `~534K` | `0 B` | — | — | `12.0%` | `12.0%` | `52.0%` | — |
| | MatchedLoRA `Full-KV` *(v4 ref)* | `~534K` | `340.1 MiB` (`21,711×`) | — | — | `61.0%` | `69.0%` | `89.0%` | — |
| | **`RegisterLoRA v4.1` (Ours, Zero-KV)** | `533,962` | **`16.04 KiB`** | **`100.0%`** | **`82.0%`** | **`73.0%`** | **`73.0%`** | **`100.0%`** | **`-0.1517` / `-0.1354`** |
| **`Qwen2.5-7B-Instruct`** | Stock Zero-KV | `0` | `0 B` | `7.0%` | `8.0%` | `4.0%` | — | — | `0.000` (`2.4918`) |
| *(7.6B, 28L Pure GQA)* | Stock Rolling `/compact` | `0` | `~200 B` txt | `24.0%` | `10.0%` | `12.5%` | `42.5%` | `72.5%` | `0.000` |
| | MatchedLoRA Zero-KV | `897,024` (`-0.3%`) | `0 B` | `14.00 ± 6.24%` | `13.67 ± 2.52%` | `10.00 ± 3.61%` | `22.33 ± 1.53%` | `49.33 ± 1.53%` | `-0.1113` |
| | **`RMT-LoRA` ($M=16$)** | `907,297` (`+0.9%`) | `112.0 KiB` (`7.0×`) | `19.67 ± 2.89%` | `13.00 ± 0.00%` | `8.33 ± 0.58%` | `27.00 ± 0.00%` | `48.67 ± 1.15%` | — |
| | MatchedLoRA `Full-KV` | `897,024` (`-0.3%`) | `148.4 MiB` (`9,472×`) | `97.33 ± 1.15%` | `65.67 ± 4.04%` | `51.00 ± 4.36%` | `61.67 ± 4.51%` | `89.33 ± 2.52%` | `-0.1113` |
| | **`RegisterLoRA` (Ours, Zero-KV)** | `899,530` | **`16.04 KiB`** | **`98.67 ± 2.31%`** | **`84.00 ± 8.72%`** | **`72.00 ± 3.61%`**\*\* | **`72.33 ± 4.04%`** | **`99.00 ± 1.00%`** | **`-0.1124` / `-0.0389`** |

*\*`Qwen3.5-0.8B` pooled $N=300$ paired McNemar vs `Full-KV`: `+9.33 pp` (`95% CI [+2.00, +16.67]`, $p = 0.0142$); vs `RMT-LoRA`: `+48.33 pp` ($p = 3.16 \times 10^{-38}$); vs `Native-SSM Carry`: `+49.67 pp` ($149$ wins vs $0$ losses, $p = 2.80 \times 10^{-45}$).*  
*\*\*`Qwen2.5-7B-Instruct` pooled $N=300$ paired McNemar vs `Full-KV`: **`+21.00 pp`** (`95% CI [+14.00, +28.00]`, $93$ wins vs $30$ losses, **$p = 1.08 \times 10^{-8}$**); vs `RMT-LoRA`: **`+63.67 pp`** (`95% CI [+58.00, +69.00]`, **$p = 7.61 \times 10^{-55}$**).*

![Figure 3: Multi-Backbone Scaling and 3-Seed Baselines](figures/fig3_scale_and_baselines.svg)

**Key Takeaways from Table 1 & Figure 3:**
1. **Scaling Strengthens Both Accuracy and Stability:** Moving from `0.8B` to `7.6B` improves `RegisterLoRA` `OOD-Long` Exact All from `62.00 ± 21.66%` to **`72.00 ± 3.61%`**—slashing cross-seed standard deviation by **`6×`** (`±21.66% → ±3.61%`, individual seeds `73.0% / 75.0% / 68.0%`) and lifting Dirty accuracy to **`99.00 ± 1.00%`** (`100.0%` on `ID` and `OOD-Med`). Conversely, `Full-KV LoRA` fails to scale its OOD-Long extrapolation (`52.67%` at `0.8B` vs `51.00%` at `7.6B`), widening RegisterLoRA's advantage over `Full-KV` from `+9.33 pp` to **`+21.00 pp` ($p = 1.08 \times 10^{-8}$)**.
2. **Native SSM Recurrence Alone Cannot Survive FA KV Eviction:** On `Qwen3.5-0.8B`, auditing `DynamicCache` confirms `Native-SSM Carry` retains all `19,759,104 B` (`18.84 MiB`) across 18 `GatedDeltaNet` layers while zeroing all 6 Full-Attention KV layers (`fa_kv_bytes = 0`). Although native SSM carry doubles `ID` accuracy over `Zero-KV` (`24.0%` vs `12.0%`), it decays completely by `OOD-Long` (`12.33 ± 0.58%`), demonstrating that continuous decay in native linear attention cannot replace discrete gated registers (`1,203×` smaller, `+49.67 pp`, $p = 2.80 \times 10^{-45}$).
3. **Zero Collateral Language Degradation at `7.6B`:** On 200 held-out `WikiText-2` passages (`26,469` tokens, Stock NLL `2.4918`), `RegisterLoRA` achieves **`2.3794`** fresh (`ΔNLL = -0.1124`, matching `MatchedLoRA`'s `-0.1113`) and **`2.4529`** while carrying active live `OOD-Long` symbolic state (**`live ΔNLL = -0.0389`**), comfortably beating the `+0.02` safety bar.

---

### 4.3 Pillar 3: Breaking the `128K` Context Wall (Official `BABILong`, `RULER-VT` & Real `SWE-bench` Prose)

We next evaluate zero-shot horizon extrapolation from short training streams (`~1.2K–2K` tokens on strictly disjoint `WikiText-2` prose) out to **`128K` tokens** on three long-context suites:
- **Official `BABILong` (`RMT-team/babilong`, Kuratov et al., NeurIPS 2024):** Unseen `PG19` 19th-century book haystacks across `4K, 16K, 32K, 64K, 128K` ($n=50$ per horizon) on `Qwen2.5-7B-Instruct` (`qa1`: balanced 6-location entity overwriting; `qa7`: object counting with pickups, drops, and transfers).
- **`RULER` Variable Tracking (`VT`, Hsieh et al., COLM 2024):** 2–4 hop variable pointer chains (`ASSIGN: VAR X1 = V`, `COPY: VAR X2 = X1`, `COPY: VAR X3 = X2`) with concurrent distractor chains and upstream/tail overwrites embedded in disjoint essay prose across `4K → 128K` ($n=50$ per horizon, 160 unseen 3-letter identifiers, 16 2-digit values; random chance `6.25%`).
- **Real `SWE-bench + WikiText` Prose (`2K → 128K`, `Qwen3.5-0.8B`, v4.1 reference):** Real coding issue streams diluted with up to `98.1%` untouched human prose.

#### Table 2: Public `128K` Long-Context Benchmarks (`Qwen2.5-7B-Instruct`, `24 GB` NVIDIA `L4` GPU) & `SWE-bench` Prose

| Benchmark & Task | Method | Persistent State | `4K` (`2K`) | `16K` (`8K`) | `32K` | `64K` | **`128K`** | Peak VRAM (`128K`) | Throughput (`128K`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official `BABILong qa1`** | **`RegisterLoRA` (Ours)** | **`32.04 KiB`** | `82.0%` | **`90.0%`** | **`82.0%`** | **`68.0%`** | **`56.0%`** `(50/50)` | **`14.63 GiB`** | **`2,695 tok/s`** |
| *(Entity Overwrite, PG19)* | `MatchedLoRA Full-KV` *(YaRN)* | `215 MiB → OOM` | `96.0%` | `80.0%` | `82.0%` | `75.0%` `(4/20)`\* | **`CUDA OOM`** `(0/10)` | `> 21.5 GiB` | `OOM` |
| | `Stock 7B Full-KV` *(YaRN)* | `215 MiB → OOM` | `92.0%` | `84.0%` | `76.0%` | `66.7%` `(3/15)`\* | **`CUDA OOM`** `(0/8)` | `> 21.5 GiB` | `OOM` |
| | `MatchedLoRA Sliding-4K` | `212 MiB` | `96.0%` | `40.0%` | `20.0%` | `18.0%` | `8.0%` `(50/50)` | `15.53 GiB` | `65,059 tok/s`† |
| | `RMT-LoRA` ($M=16$) | `112.0 KiB` | `10.0%` | `14.0%` | `14.0%` | `0.0%` `(4/25)`\* | `0.0%` `(2/25)`\* | `14.24 GiB` | `1,023 tok/s` |
| | `Stock Zero-KV` | `0 B` | `0.0%` | — | — | — | — | `14.21 GiB` | — |
| **Official `BABILong qa7`** | **`RegisterLoRA` (Ours)** | **`32.04 KiB`** | `60.0%` | `48.0%` | `44.0%` | `48.0%` | **`46.0%`** `(50/50)` | **`14.63 GiB`** | **`2,683 tok/s`** |
| *(Object Counting, PG19)* | `MatchedLoRA Full-KV` *(YaRN)* | `211 MiB → OOM` | `84.0%` | `72.0%` | `68.0%` | `75.0%` `(4/20)`\* | **`CUDA OOM`** `(0/10)` | `> 21.5 GiB` | `OOM` |
| | `Stock 7B Full-KV` *(YaRN)* | `208 MiB → OOM` | `24.0%` | `20.0%` | `8.0%` | `0.0%` `(3/15)`\* | **`CUDA OOM`** `(0/8)` | `> 21.5 GiB` | `OOM` |
| | `MatchedLoRA Sliding-4K`‡ | `212 MiB` | `84.0%` | `64.0%` | `62.0%` | `54.0%` | `52.0%` `(50/50)` | `15.53 GiB` | `67,275 tok/s`† |
| | `RMT-LoRA` ($M=16$)‡ | `112.0 KiB` | `54.0%` | `56.0%` | `56.0%` | `75.0%` `(4/25)`\* | `50.0%` `(2/25)`\* | `14.24 GiB` | `1,034 tok/s` |
| **`RULER-VT` (2–4 Hop)** | **`RegisterLoRA` (Ours)** | **`32.04 KiB`** | `48.0%` | **`30.0%`** | `34.0%` | `36.0%` | **`14.0%`** `(50/50)` | **`14.87 GiB`** | **`2,604 tok/s`** |
| *(Unseen Vars + Overwrite)* | `MatchedLoRA Full-KV` *(YaRN)* | `202 MiB → OOM` | `52.0%` | `40.0%` | `48.0%` | `40.0%` `(5/20)`\* | **`CUDA OOM`** `(0/10)` | `> 21.5 GiB` | `OOM` |
| | `Stock 7B Full-KV` *(YaRN)* | `203 MiB → OOM` | `60.0%` | `24.0%` | `48.0%` | `50.0%` `(4/15)`\* | **`CUDA OOM`** `(0/8)` | `> 21.5 GiB` | `OOM` |
| | `MatchedLoRA Sliding-4K` | `213 MiB` | `52.0%` | `6.0%` | `0.0%` | `0.0%` | `0.0%` `(50/50)` | `15.53 GiB` | `58,114 tok/s`† |
| | `RMT-LoRA` ($M=16$) | `112.0 KiB` | `2.0%` | `4.0%` | `6.0%` | `0.0%` `(5/25)`\* | `0.0%` `(3/25)`\* | `14.25 GiB` | `1,158 tok/s` |
| **`SWE-bench + WikiText`** | **`RegisterLoRA v4.1` (0.8B)** | **`16.04 KiB`** | `35.0%` | `15.0%` | `15.0%` | `12.5%` | **`30.0%`** (`55%` Cnt) | **`2.10 GiB`** | **`5,407 tok/s`** |
| *(Real Prose, `2K→128K`)* | `Full-KV LoRA` (`0.8B`) | `1,638 MiB` | `72.5%` | `20.0%` | `14.3%` | `0.0%` | `0.0%` | `4.85 GiB` | `1,108 tok/s` |
| | `Sliding-4K LoRA` (`0.8B`) | `76 MiB` | `72.5%` | `12.5%` | `2.5%` | `10.0%` | `5.0%` | `2.18 GiB` | `3,156 tok/s` |
| | `Rolling /compact` (`0.8B`) | `~128 B` txt | `20.0%` | `0.0%` | `0.0%` | `—` | `—` | `2.48 GiB` | `899 tok/s` |

*\*Wall-clock cap (`150–200s`) reached due to $O(L)$ KV attention slowdown (`~1,100 tok/s`) or sequential non-batchable RMT recurrence (`~1,025 tok/s`); `128K Full-KV` fails with hard `CUDA OOM` on `24 GB L4` before completing even 1 example.*  
*†`Sliding-4K` only computes attention over the trailing `3,840` tokens, skipping `97%` of the `128K` document (hence collapsing to `0–8%` on `qa1` and `RULER-VT`).*  
*‡On `BABILong qa7`, the official bAbI class distribution is skewed toward `"one"`/`"none"` (`~54–56%` majority floor), which `RMT-LoRA` and `Sliding-4K` exploit without tracking state; see candid analysis below and `§6`.*

**Scientific Analysis of Table 2:**
1. **`BABILong qa1` (Balanced 6-Way Entity Overwriting):** `RegisterLoRA` (`32.04 KiB`) maintains **`82.0% → 90.0% → 82.0% → 68.0% → 56.0%`** across `4K → 128K` (`50/50` completed at every horizon, flat `14.63 GiB` VRAM). Pooled across `16K–128K` ($N=200$), `RegisterLoRA` beats `Sliding-4K` by **`+52.50 pp`** (`95% CI [+45.0, +60.0]`, $p = 7.74 \times 10^{-27}$); pooled across `4K–32K` ($N=150$), it beats `RMT-LoRA` by **`+72.00 pp`** (`95% CI [+64.0, +80.0]`, $p = 1.79 \times 10^{-28}$). At `16K`, `RegisterLoRA` (`90.0%`, `32 KiB`) even surpasses `Full-KV LoRA` (`80.0%`, `902 MiB`) by **`+10.0 pp`** with **$28{,}828\times$ smaller state**.
2. **`RULER-VT` (Multi-Hop Pointer Chaining + Overwrites):** Even `MatchedLoRA Full-KV` trained to `loss = 0.0000` achieves only `52% / 40% / 48% / 40%` across `4K–64K` and OOMs at `128K`, while `Sliding-4K` collapses to `6.0%` at `16K` (`0.0%` at `32K–128K`) and `RMT-LoRA` sits at random chance (`2–6%`). `RegisterLoRA` (`32.04 KiB`) achieves `48.0% → 30.0% → 34.0% → 36.0% → 14.0%`—beating `Sliding-4K` by **`+27.00 pp`** (`16K–128K`, $p = 1.19 \times 10^{-14}$), beating `RMT-LoRA` by **`+33.33 pp`** (`4K–32K`, $p = 1.04 \times 10^{-11}$), and surpassing `Stock 7B Full-KV` at `16K` (`30.0%` vs `24.0%`) and `128K` (`14.0%` vs `CUDA OOM`).
3. **Candid Diagnosis of `BABILong qa7`:** On `qa7`, `RegisterLoRA` exhibits **zero horizon decay from `16K → 128K`** (`48.0% → 44.0% → 48.0% → 46.0%` at `14.63 GiB`, crushing `Stock 7B Full-KV` `24% → 20% → 8% → 0% → OOM`). However, `RegisterLoRA` converged only to `loss = 0.2225` (vs `0.0056` on `qa1`) and sits near `qa7`'s ~54–56% majority-class floor achieved by `RMT-LoRA` and `Sliding-4K`. The architectural root cause is clear: `qa7` includes two-actor transfer sentences (`"Mary gave the football to John."`) that require **simultaneously decrementing actor A and incrementing actor B in a single chunk**, exceeding `AssocDeltaMemory`'s single-key rank-1 write per chunk (`§6`).

---

### 4.4 Hardware Systems Profile & Cross-Runtime Portability (`MLX ↔ PyTorch`)

#### Table 3: Systems Efficiency (`Qwen2.5-7B-Instruct` on `24 GB` NVIDIA `L4`) & Cross-Runtime Parity

| Metric / Property | `Full-KV LoRA` (`YaRN 128K`) | `RMT-LoRA` (`M=16`) | **`RegisterLoRA` (Ours)** | Advantage |
|---|---:|---:|---:|---|
| Persistent State @ `128K` (`7.6B`) | `7.00 GiB` (`7,168 MiB` exact formula) | `112.0 KiB` | **`16.04 KiB` / `32.04 KiB`** | **`234,000×–457,000×`** vs Full-KV (`3.5×–7×` vs RMT) |
| Peak GPU VRAM @ `4K → 64K → 128K` (`L4 24 GB`) | `15.54 → 19.46 → >21.5 GiB` (**OOM**) | `14.24 GiB` (flat) | **`14.63 → 14.63 → 14.63 GiB`** | **`+0.00 GiB`** VRAM growth across `32×` context |
| Ingestion Throughput @ `64K` / `128K` (`7.6B`) | `1,098 tok/s` / `OOM` | `1,035` / `1,023 tok/s` | **`2,705` / `2,695 tok/s`** | **`2.5×` faster** than Full-KV & **`2.6×` faster** than RMT |
| Parallel Chunk Prefix Batching | No ($O(L^2)$ sequential causal) | No (chunk $c+1$ needs $m_c$ at $L_0$) | **Yes** (`Frozen` $L_0..L_{\text{tap}}$ batched across chunks!) | Eliminates sequential GPU starvation |
| `MLX ↔ PyTorch` Pure `fp32` Module Parity | N/A | N/A | **`≤ 2.03 × 10⁻⁶`** max abs diff | Exact cross-framework math (`Qwen3.5` & `Granite`) |
| 4-Path Cross-Runtime Handoff (`n=25`) | N/A | N/A | **`25/25 (100%)`** (`cos ≥ 0.9968`, `< 1.8 ms`) | Zero-loss `.safetensors` state migration |

Because `RegisterLoRA`'s prefix feature extraction ($L_0 \dots L_{\text{tap}-1}$) is **independent of $S_{t-1}$**, ingestion across long documents batches `16–32` chunks concurrently through the frozen `7.6B` prefix on tensor cores before running the microsecond `SymState` recurrence—yielding **`2.6×` higher throughput than `RMT-LoRA`** (which must feed $m_{t-1}$ sequentially into layer 0 of chunk $t$) while keeping VRAM within `+0.44 GiB` of raw frozen weights.

---

### 4.5 Mechanistic Analysis: Discrete Gate Selectivity vs. Continuous Drift (`128K`)

![Figure 4: Discrete Gate Selectivity vs Continuous RMT Drift](figures/fig4_gate_dynamics.svg)

Figure 4 directly visualizes chunk-by-chunk state telemetry across a full **`128K`-token** `BABILong qa1` evaluation stream (`1,691` chunks of unseen `PG19` book text on `Qwen2.5-7B-Instruct`):
- **`RegisterLoRA` (`32.04 KiB`, Panel A):** Fires exact discrete **`NOWRITE` ($\beta=0$) on `99.07%`** of chunks, **`HOLD` ($g=1$) on `99.85%`** of chunks, and **`ALU NOOP` on `100.0%`**, writing selectively on only **`0.93%`** (`~15`) chunks containing genuine entity state transitions. Frobenius occupancy rises cleanly from `0.00 → 7.05` and stays completely flat across hundreds of intervening novel chapters.
- **`RMT-LoRA` (`112.0 KiB`, Panel B):** Despite residual gated `LayerNorm` updates initialized near identity, continuous soft-prompt recurrence exhibits **non-zero state drift ($\|\Delta m_t\| / \|m_t\| \approx 0.20$)** on *every single one* of `1,679` chunks. Cosine similarity with initial memory $\cos(m_t, m_0)$ collapses immediately (`1.0 → 0.077 → 0.0070`), explaining why `RMT-LoRA` degrades to `0–14%` on `qa1` and `0–6%` on `RULER-VT` (where its `128K` drift shows the exact same washout: $\|\Delta m_t\|/\|m_t\| \approx 0.14$, $\cos(m_t, m_0) \to 0.0029$).

---

## 5. Related Work

- **Recurrent & Soft-Prompt Transformers (`RMT`):** Bulatov et al. (2022, 2024) prepend/append $M$ continuous memory tokens passed across segments, demonstrating strong results when trained with long-horizon curriculum fine-tuning on full weights. Under parameter-matched frozen-LLM adaptation trained only on short `1–2K` segments, we show continuous soft-prompt recurrence suffers persistent distractor drift (`Fig. 4`), whereas RegisterLoRA's discrete `NOWRITE` gating preserves exact state out to `128K`.
- **Linear Attention, DeltaNet, Titans & Test-Time Training (`TTT`):** Modern sub-quadratic architectures—Mamba-2 (Dao & Gu, 2024), GatedDeltaNet (Yang et al., 2025), Titans (Behrouz et al., 2025), and TTT (Sun et al., 2024)—embed fast-weight or Delta-Rule updates inside every pre-trained layer. RegisterLoRA is orthogonal and complementary: it requires **zero pre-training**, attaches as a `0.3M–0.9M` frozen-LLM sidecar, and outperforms `Qwen3.5`'s own `18.84 MiB` native `GatedDeltaNet` states by `+49.67 pp` ($p=2.80\times 10^{-45}$) under KV eviction thanks to explicit discrete `NOWRITE` gating and dual-bank scalar/associative separation.
- **KV-Cache Eviction & Compression (`StreamingLLM`, `H2O`, `SnapKV`, `Infini-attention`):** Token-eviction methods (Xiao et al., 2024; Zhang et al., 2023; Li et al., 2024) still maintain $O(K)$ KV caches (`~212 MiB` for `Sliding-4K` on `7.6B`) and irretrievably drop evicted state transitions (`8%` on `128K qa1`, `0%` on `32K–128K RULER-VT`). RegisterLoRA eliminates the persistent KV cache altogether (`32 KiB`, `6,780×` smaller than `Sliding-4K`).
- **Parameter-Efficient Adaptation (`LoRA`):** Standard `LoRA` (Hu et al., 2022) adapts static weights without adding cross-chunk recurrent working memory (`Zero-KV` collapses to `10–12%`). RegisterLoRA keeps base weights untouched and achieves exact `0.000000` step-0 logit parity via zero-initialized readback.

---

## 6. Limitations & Future Work

We highlight four concrete limitations uncovered by our experiments:
1. **Single-Chunk Multi-Entity Simultaneous Updates (`BABILong qa7`):** `AssocDeltaMemory` extracts one write key per head per chunk (rank-1 delta update). When a single chunk contains a two-actor transfer (`"Mary gave the football to John"`), updating both source and recipient counts atomically in one tick bottlenecks learning (`loss=0.2225`, `46%` at `128K`). Extending Bank 2 to $K=2$ parallel multi-slot writes per chunk is a direct architectural remedy.
2. **Multi-Hop Pointer Attenuation (`RULER-VT` `128K`):** While `RegisterLoRA` sustains `30–36%` through `64K` on 2–4 hop unseen-identifier chains (`5–6×` random chance) and survives `128K` (`14%`) where `Full-KV` OOMs, multi-hop copying through an $8\text{d}$ value slot (`d_v=8`) accumulates retrieval noise across hops and `1,120` chunks. Scaling `d_v` to `16–32` (`64–128 KiB` state, still `< 0.002%` of `128K Full-KV`) or adding a discrete value-codebook quantization head should substantially sharpen multi-hop fidelity.
3. **Small-Model STE Hard-Snap Variance:** On `Qwen3.5-0.8B`, 1 of 3 seeds (`s=303`) experienced loss drift during the Stage 3–5 $\tau^{-1} \to 4.0$ hard-STE snap (`37%` OOD-Long vs `75%`/`74%`, yielding `±21.66%` std). At `7.6B` scale this variance vanished (`73%/75%/68%`, `±3.61%` std), suggesting sharper backbone tap features stabilize discrete gate snapping; cosine-annealed Gumbel/STE temperature schedules may further tighten small-model variance.
4. **Finite Associative Key Capacity:** With $d_k=256$ per head, `AssocDeltaMemory` stores roughly `30–60` nearly orthogonal active bindings before cross-talk degrades Frobenius occupancy and value retrieval—ample for typical coding sessions and document entities, though tracking thousands of concurrent entities would require proportionally larger $d_k$ or hierarchical banking.

---

## 7. Conclusion & Reproducibility Statement

**RegisterLoRA** demonstrates that frozen LLMs—up through frontier `7.6B` open-weight models—can acquire compaction-proof $O(1)$ symbolic working memory in just `16.04–32.04 KiB` of persistent state, without mutating a single base parameter or degrading held-out language modeling (`live WikiText-2 ΔNLL = -0.0389`). By replacing continuous recurrent drift with exact discrete `NOWRITE`/`HOLD` gating (`99.07%` selectivity across `128K` tokens) and pairing associative Delta-Rule matrices with Lyapunov-bounded scalar registers, RegisterLoRA outperforms `Full-KV LoRA` by `+21.0 pp` on `7.6B` `OOD-Long` coding compaction (`9,472×` less memory), breaks the `128K` `CUDA OOM` wall on `24 GB` GPUs across official `BABILong` and `RULER-VT`, and transfers losslessly across `MLX` and `PyTorch` in under `1.8 ms`.

**Reproducibility & Integrity Verification:** All code (`register_lora_torch.py`, `torch_trainer.py`, `baselines.py`, `benchmarks_128k.py`, `run_colab_experiments.py`, `stats_and_figures.py`, `test_conference.py`), lightweight `.safetensors` adapter checkpoints (`1.1–3.6 MB` each), vector figures, and complete machine-readable telemetry (`results_conference.json`) reside self-contained inside `conference_main_track/` (`< 20 MB` local footprint; `0` active cloud sessions post-run; `65.46` total Colab compute units; `10/10` pre/post SHA-256 integrity sentinels verified exact; `0` AST purity violations).

---

## References

- Behrouz, A., Zhong, P., & Mirrokni, V. (2025). *Titans: Learning to Memorize at Test Time*. arXiv:2501.00663.
- Bulatov, A., Kuratov, Y., & Burtsev, M. (2022). *Recurrent Memory Transformer*. NeurIPS 2022.
- Dao, T., & Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)*. ICML 2024.
- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM 2024.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
- Kuratov, Y., Bulatov, A., Anokhin, P., Rodkin, I., Sorokin, D., Sorokin, A., & Burtsev, M. (2024). *BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack*. NeurIPS 2024.
- Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., & Chen, D. (2024). *SnapKV: LLM Knows What You are Looking for Before Generation*. NeurIPS 2024.
- Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2024). *YaRN: Efficient Context Window Extension of Large Language Models*. ICLR 2024.
- Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024). *Learning to (Learn at Test Time): RNNs with Expressive Hidden States*. ICML 2024.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025.
- Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*. NeurIPS 2023.
