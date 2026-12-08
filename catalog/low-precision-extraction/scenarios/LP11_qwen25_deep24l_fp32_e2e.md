# LP11: Full Parameter Recovery of Qwen2.5 Style 2L–24L Transformers (GQA + SwiGLU + Tied Vocab) in Native FP32

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope | Headline Metric | Accompanying Source |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5 style`** (`2L–24L`, `d=40–80`, Pre-RMSNorm + Full RoPE $\Theta=10^6$ + GQA + SwiGLU + tied `V≤96`, random weights; plus `d=896` full-width modules) | **Scenario 2 · Continuous Input + Tied-Vocab Raw Logits** (+ `12–24` discrete queries)<br>Online **Native `FP32`** / Offline `FP64` | **Full Parameter Recovery** (complete `2L–24L` model incl. 76 unseen tied tokens; zero bottom peeling) | `24L` unseen `≤ 1.61e-5`; `RoPE[16k] ≤ 8.00e-6`; 76 unseen tokens `≤ 3.30e-5` (`1.88–2.29 q/param`); maps `48L–64L` depth wall | [`code/experiments/qwen25/qwen25_deep24l_fp32_e2e/`](../code/experiments/qwen25/qwen25_deep24l_fp32_e2e/) |

## 1. Abstract

Earlier `Qwen2.5` extraction worked only at `2` layers in `float64` and collapsed completely under online `FP32`, while applying standard deep extraction to Grouped-Query Attention (GQA) with non-zero QKV biases triggers three structural failures (shared-$W_V$ continuous degeneracy, finite-difference catastrophic cancellation, and Final-RMSNorm rank-1 interference). This work introduces **exact power-of-two low-order extrapolation**, **GQA-native two-stage low-rank OV separation**, and **zero-query QKV-bias causal ordering**, achieving **single-shot (zero bottom peeling) native IEEE-754 `FP32` end-to-end extraction across `38/38` targets up to 24 layers (matching `Qwen2.5-0.5B` depth, `197.6k–242.3k` params, including tied raw logits)**. Every deep target reaches **100% pre-polish GQA grouping, SwiGLU signs, and zero-query layer ordering**, requiring only **`1.88–2.29` queries per parameter** (`453k` queries at `24L`), with unseen errors `≤ 1.61e-5` (continuous), `≤ 8.00e-6` (`RoPE[16k]`), and `≤ 3.30e-5` (`76` strictly unseen vocabulary words). Probing up to `64` layers also quantitatively maps the **single-shot native-`FP32` tangential spectral-gap depth wall** (`32L` gap `12.53` → `48L` `2.74` → `64L` `1.57` noise floor).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 2 (Online Native FP32)"]
        X(["Continuous Sequences X_0 in R^(B×n×d), quantized to fp32"])
        DISC(["12–24 Discrete Queries on 12 Words (Decouples Tied E & gamma_final)"])
        K("Known: Qwen2.5 Micro-Rules (Pre-RMSNorm, Full RoPE 10^6, GQA + QKV Bias, SwiGLU, Tied E)")
    end

    subgraph MODEL["2. Target Qwen2.5 Style Deep Models (2L–24L, Random Weights, Tied Logits)"]
        GQA["TARGET · 2L–24L Causal GQA (Shared KV Groups, QKV Biases, Full RoPE 10^6)"]
        FFN["TARGET · 3-Matrix Biasless SwiGLU FFN (Up to 288 Pooled / 5.43x Wide)"]
        TIED["TARGET · Final RMSNorm + Tied Vocabulary W_head = E (Up to 76 Unseen Tokens)"]
        WALL["LIMIT · Single-Shot Native-FP32 Spectral-Gap Depth Wall (L=48–64)"]
    end

    subgraph REC["3. Zero-Bottom-Peeling Native-FP32 Pipeline (Offline FP64)"]
        OUT(["Returned Tied Raw Logits in Native fp32"])
        S1("1. Exact Power-of-Two Extrapolation + Final-RMSNorm Mode-1 R1SP")
        S2("2. GQA-Native Two-Stage LR-OV (Breaks Shared-W_V Degeneracy)")
        S3("3. Zero-Query QKV-Bias Causal BLAS-LSQR Ordering (q = 0, 100% Exact)")
        S4("4. Shared-Gram Cholesky PCG + Single-Pass SVD b_V Gauss-Newton Polish")
    end

    X --> GQA --> FFN --> TIED --> OUT --> S1 --> S2 --> S3 --> S4
    DISC -. "Only 12 words queried" .-> TIED
    GQA -. "LR-OV gap drops 12.53 (32L) -> 2.74 (48L) -> 1.57 (64L)" .-> WALL

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,DISC,K,S1,S2,S3,S4 known
    class GQA,FFN,TIED target
    class OUT obs
    class WALL barrier
```

> **Legend:** **Blue** = Continuous `float32` queries, 12-word discrete queries, and zero-peeling offline `FP64` solver · **Red** = Complete `2L–24L` GQA, SwiGLU, Full RoPE, and tied-vocabulary targets · **Amber** = Returned native `float32` tied raw logits · **Pink (dashed)** = Single-shot native-`FP32` tangential spectral-gap wall at `48–64` layers.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Modern `Qwen2.5` combines four features that break classic extraction in `FP32`: Pre-RMSNorm ($\varepsilon = 10^{-6}$), GQA where multiple query heads share one $W_V$ matrix, non-zero QKV biases $(b_Q, b_K, b_V)$ with biasless $W_O$, and three-matrix biasless SwiGLU. Four native-`FP32` methods resolve all of them without bottom peeling:
- **Exact power-of-two extrapolation & dimensionless Taylor blind scaling:** Using exact binary powers (`2^{-k}`) eliminates input rounding error during low-order tangent estimation, beating 6th-order Chebyshev differences by **`48,641×`** and recovering full-width `d=896` Stage 1 projections to `≤ 6.60e-8` (`>55,000×` improvement).
- **GQA-native two-stage LR-OV:** Because heads inside the same KV group share $W_V$, naive OV splitting encounters a continuous degeneracy. A two-stage decomposition first isolates shared KV-group subspaces and then separates individual query heads inside each group with `100%` exact grouping before polishing.
- **Final-RMSNorm Mode-1 R1SP & zero-query causal ordering (`q = 0`):** Augmenting the tangent basis with $\mathbb{R}I_k$ removes Final-RMSNorm radial interference on SwiGLU neurons (`100%` signs up to `5.43×` overcomplete width), while cross-layer QKV-bias interactions assign all `24` layers with **`q = 0` extra oracle queries** and `100%` raw `argmin` accuracy.
- **Shared-Gram Cholesky PCG + single-pass SVD $b_V$ Gauss–Newton:** Cuts polishing error by `192×–334×`, locking unseen errors to `10^{-5}` at `24` layers using only `1.88–2.29` queries per parameter (`46.5×–56.6×` more query-efficient than baseline `2L`).

### Algorithmic Workflow

1. **Stage 1 — Tied Output Head & Tangent Extrapolation:** Extract $\widetilde{W}_{\text{head}}$ via exact binary-power probes (`d=896` verified to `6.60e-8`) and decouple $E$ and $\gamma_{\text{final}}$ using 12–24 discrete queries on 12 words.
2. **Stage 2 — GQA-Native Attention & Mode-1 SwiGLU:** Separate all KV groups and query heads via two-stage LR-OV, recover Full RoPE ($\Theta_{\text{base}} = 10^6$), and extract all biasless SwiGLU triplets with `100%` signs.
3. **Stage 3 — Zero-Query Causal Ordering (`q = 0`):** Reuse attention/FFN tangent measurements in a streaming BLAS-LSQR system to assign every layer across `2L–24L` (`100%` pre-polish exact).
4. **Stage 4 — Cholesky-PCG & Compressed-$b_V$ Polishing:** Run shared-Gram Cholesky PCG and single-pass SVD-compressed Gauss–Newton refinement to lock continuous, long-context `RoPE[16k]`, and unseen-token logit accuracy.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Verified Value (`2L–24L` + `d=896` Modules) |
| :--- | :--- |
| **Targets Verified (`38/38` Pass)** | `25` main + `13` blind unseen seeds across `2L`, `6L`, `8L`, `16L` multi-group GQA, `24L`, and `d=896` |
| **Deep Query Efficiency (`16L` / `24L`)** | `16L (242.3k)`: `456.4k` queries (**`1.88` q/param**); `24L (197.6k)`: `452.9k` queries (**`2.29` q/param**) |
| **Live Online `float32` Assertions** | **`16,910,000+`** non-overlapping runtime `np.float32` assertions (`0` errors) |
| **Compliance & Leakage Checks** | `0` AST violations, strict `float32` forward auditing, zero bottom peeling, zero ground-truth leakage |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Target Configuration (`Qwen2.5 style`, Online Native `FP32` / Offline `FP64`) | Scale / Params | Pre-Polish Structure | Quantitative Unseen Verification |
| :--- | :---: | :---: | :--- |
| **Full-Width `d=896` Stage 1 & `5.43×` SwiGLU Modules** | `d=896, m=4,864, V=2,048` | `114/114` & `152/152` SwiGLU signs (`100%`) | $\widetilde{W}_{\text{head}} \le 6.60\times 10^{-8}$, $\Phi_{0,\perp} \le 3.16\times 10^{-5}$ (`>55,000×` gain) |
| **`2L` / `6L` / `8L` End-to-End (`h_Q/h_KV = 4/2`)** | `22.4k` / `59.6k` / `78.4k` | `100%` GQA, signs & `q=0` order | `100%` pass across all unseen continuous & discrete tests |
| **`16L` Multi-Group GQA End-to-End (`h_Q/h_KV = 4/2`)** | `d=80, H=64` (`242,256` params) | `100%` GQA, signs & `q=0` order | Unseen continuous & discrete **`≤ 5.66e-5`** (`1.88` q/param) |
| **`24L` End-to-End (`Qwen2.5-0.5B` Depth, `6/6` incl. 2 Blind)** | `d=72, h_Q/h_KV=2/1, m=288, V=88` (`197,640` params) | `100%` GQA, signs & `q=0` order | Unseen cont. **`≤ 1.61e-5`**; **`RoPE[16k] ≤ 8.00e-6`**; **76 unseen tokens `≤ 3.30e-5`**; `E_unseen/γ_final 3.89–7.33e-6`; FP32 copy `≤ 3.83e-5` (unscaled 24L `≤ 4.08e-5`) |
| **`32L / 48L / 64L` Depth-Wall Scan** | `32L–64L` native `FP32` | Maps single-shot limit | `G_0 / DG_1` stay healthy at `64L` (`2.96e-4 / 1.58e-2`), but `LR-OV` spectral gap drops `12.53` (`32L`) → `2.74` (`48L`) → `1.57` (`64L`, noise floor) |

> **Scope & Honest Boundaries:** Deep `24L` end-to-end models use random Gaussian weights and narrow widths (`d=72`, `d_ffn=12` per layer, pooled `m=288=4d`), while `d=896` full-width verification is modular (Stage 1 + `5.43×` SwiGLU). Per-layer $b_{OV}$ carries a small local residual (`1.90–2.62e-3`) while full multi-length continuous, `RoPE[16k]`, and 76-unseen-token discrete logit outputs remain within `10^{-5}`.

## 5. Verification & Source Code Links

- **Independent Verification:** Passed independent AST/precision auditing, zero-leakage checks, and `13` blind unseen seeds across `2L–24L` and `d=896` benchmarks (`38/38` targets pass).
- **Bundled Source Code (`code/`):** [`code/experiments/qwen25/qwen25_deep24l_fp32_e2e/`](../code/experiments/qwen25/qwen25_deep24l_fp32_e2e/) ([`model_fp32.py`](../code/experiments/qwen25/qwen25_deep24l_fp32_e2e/model_fp32.py), [`solver_deep24l_fp32.py`](../code/experiments/qwen25/qwen25_deep24l_fp32_e2e/solver_deep24l_fp32.py), [`run_qwen25_24l_benchmark.py`](../code/experiments/qwen25/qwen25_deep24l_fp32_e2e/run_qwen25_24l_benchmark.py)) · [`code/experiments/qwen25/qwen25_fullwidth_swiglu_fp32/`](../code/experiments/qwen25/qwen25_fullwidth_swiglu_fp32/) ([`run_fullwidth_swiglu_benchmark.py`](../code/experiments/qwen25/qwen25_fullwidth_swiglu_fp32/run_fullwidth_swiglu_benchmark.py)) · [`shared_tools/`](../code/shared_tools/).
