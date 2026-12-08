# LP11: Native FP32 End-to-End Extraction of Qwen2.5 Style 2L–24L Transformers (GQA + SwiGLU + Tied Vocab, L3)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5 style`** (`2L–24L` matching `Qwen2.5-0.5B` depth, `d=40–80`, GQA + Full RoPE $\Theta=10^6$ + SwiGLU + tied `V ≤ 96`, `197.6k–242.3k` params; random weights) | **Scenario 2 · Continuous Input + Tied Raw Logits** (+ `12–24` discrete queries)<br>Online **Native `FP32`** / Offline `FP64` | **Strict `L3`** — Complete zero-simplification deep GQA/SwiGLU backbone + unseen tied vocab (`38/38` targets, zero bottom peeling) | `24L` unseen cont. `≤ 1.61e-5`, `RoPE[16k] ≤ 8.00e-6`, 76 unseen tokens `≤ 3.30e-5`, `1.88–2.29` q/param; maps `L=48–64` depth wall (`B1-9`) | Track `1C_Qwen2.5` Phases 1–2 (`iter_01`–`iter_02`, `iter_04`–`iter_05`) |

## 1. Abstract

First-stage `Qwen2.5` extraction worked only in `FP64` at `2` layers and collapsed in `FP32`; meanwhile, transferring `D01`'s `FP64` deep pipeline directly to `Qwen2.5` in native `FP32` triggers three structural failures: 6-node Chebyshev explosion to `11–310` (`B1-6`), exact rank-$r$ continuous degeneracy of GQA groups under single-head LR-OV (`B1-7`), and `16.4% + 7.5%` bias leakage from nonzero QKV biases (`B1-8`). Across four certified milestones (`38/38` targets passed, `16.91M` live `float32` assertions, zero ground-truth bottom peeling), this work solves all three failures in **online native IEEE-754 `FP32` (23-bit)** with **zero micro-architectural simplification** (serial Pre-RMSNorm $\varepsilon=10^{-6}$, full $(b_Q,b_K,b_V)$ causal GQA, full HF `rotate_half` RoPE $\Theta=10^6$, bias-free SwiGLU, Final RMSNorm + tied LM head). Single-shot native `FP32` end-to-end extraction scales `12×` in depth to **`24` layers (matching `Qwen2.5-0.5B` depth, `197.6k` params)** and **`16L` multi-group GQA (`h_KV=2`, `242.3k` params)** at **`1.88–2.29` queries/param**, achieving `100%` pre-polish structure (`q=0` in Stage 3), `≤ 1.61e-5` unseen continuous error, `≤ 8.00e-6` at `RoPE[16k]`, and `≤ 3.30e-5` on 76 unseen discrete tokens — while quantitatively locating the single-shot `FP32` tangential spectral-gap wall at `L = 48–64` (`B1-9`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 2 (Online Native FP32, Zero Bottom Peeling)"]
        X(["Continuous Sequences X_0 + 12–24 Discrete Queries (12 Words) for Tied E"])
        K("Known: Qwen2.5 Rules (Pre-RMSNorm, Full RoPE 10^6, Causal GQA+QKV Bias, SwiGLU)")
    end

    subgraph MODEL["2. Target Qwen2.5 Style 2L–24L Stack (Up to 242.3k Params, Tied Vocab)"]
        GQA["TARGET · 2L–24L Causal GQA (Shared W_V Groups, b_Q/b_K/b_V, RoPE Theta=10^6)"]
        SWI["TARGET · Exact SiLU SwiGLU FFN (Up to 5.43x Wide / 24L Pooled m=288)"]
        HEAD["TARGET · Final RMSNorm + Tied Vocabulary Output Head (W_head = E)"]
        WALL["BARRIERS B1-6..B1-9 · Cheb6 Blow-Up, GQA Degeneracy, Bias Leak & L=48–64 Wall"]
    end

    subgraph REC["3. Single-Shot Native-FP32 Pipeline (P-05..P-08, P-12..P-14, P-38..P-41, P-43..P-45)"]
        OUT(["Returned Full Tied Raw Logits in Native fp32"])
        S1("1. Power-of-Two Adaptive Dyadic Extrapolation (Beats Cheb6 48,641x, P-38, P-43)")
        S2("2. GQA-Native 2-Stage LR-OV + Identity-Removed RoPE Pencil (P-13, P-39)")
        S3("3. Extended-Subspace R1SP + Matrix-Free Shared-Gram Cholesky PCG (P-40, P-44)")
        S4("4. Zero-Query Causal BLAS-LSQR + Single-Pass SVD-Compressed b_V GN (P-41, P-45)")
    end

    X --> GQA --> SWI --> HEAD --> OUT --> S1 --> S2 --> S3 --> S4
    GQA -. "2-stage nullspace breaks GQA degeneracy" .-> WALL
    S1 -. "LR-OV gap hits 23-bit noise floor at L=48–64" .-> WALL

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,S1,S2,S3,S4 known
    class GQA,SWI,HEAD target
    class OUT obs
    class WALL barrier
```

> **Legend:** **Blue** = Continuous `float32` probes, 12-word discrete decoupling queries, and single-shot solver · **Red** = Complete `2L–24L` Qwen2.5 stack and tied vocabulary · **Amber** = Returned native `float32` raw logits · **Pink (dashed)** = Verified `FP32`/GQA failures and `L=48–64` depth wall (`B1-6`–`B1-9`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Four core native-`FP32` innovations unlock `24`-layer zero-peeling Qwen2.5 extraction:
1. **Exact power-of-two adaptive dyadic extrapolation (`P-38`, `P-43`):** Because $\operatorname{fl}_{32}(2^k X_{32}) = 2^k X_{32}$ introduces zero cross-scale direction drift, 3-point dyadic weights calibrated blindly from 4 Stage-0 probes ($\eta_0^* \propto g_{0,\text{rel}}^{3/4}\epsilon_{32}^{-1/4}$) beat `q=6` Chebyshev (`B1-6`) by **`48,641×`** at `24L` (`DG_1 = 2–4e-3`).
2. **GQA-Native two-stage LR-OV (`P-39`):** Because heads sharing $W_V^{(c)}$ form a $g$-dimensional exact rank-$r$ manifold (`B1-7`), Stage 1 isolates each KV group via $\mathcal{G}_c = \ker(M \mapsto M V_{c,\perp})$ and Stage 2 separates individual query heads using the length-3 quadratic identity $(u_k^\top b_a)(u_k^\top e_a) = u_k^\top d_a$ with zero extra queries (`100%` GQA grouping).
3. **Final-RMSNorm extended-subspace `R1SP` & shared-Gram Cholesky PCG (`P-40`, `P-44`):** Appending $I_k/\sqrt{k}$ absorbs the radial derivative $-\mu(x)I_k$ (lifting SwiGLU spectral gaps from `1.01` to `19.5–73.1×`), mean-centering kills $M_{OV}^{\text{sum}}$ cross-stage leakage, and 7-step matrix-free PCG (`210 ms`, `134 MiB`) replaces a `720 MiB` dense solve.
4. **Zero-query causal ordering (`P-41`, `P-43`) & SVD-compressed dense $b_V$ GN (`P-45`):** Replaces leaked even projections (`B1-8`) with exact causal BLAS-LSQR + serial binary template matching (`q=0`, `100%` raw `argmin` order at `24L`); SVD compression of $W_{\text{eff}}$ computes exact `24L` $b_V$ Jacobians in one backward pass (`>50×` faster, cutting `24L` $b_{OV}$ `192×–334×`), paired with black-box natural embedding-scale weighting $s_{\text{nat}}$ (`9.4×` better `disc_u76`).

### Algorithmic Workflow

1. **Stage 0 (`P-05`, `P-43`):** Direct antipodal readout of $\widetilde{W}_{\text{head}}$ (`≤ 6.6e-8`, verified up to full `Qwen2.5-0.5B` width `d=896, m=4,864`) and 4-probe blind dyadic scale selection.
2. **Stages 1–2 (`P-13`, `P-39`, `P-40`, `P-44`):** Recover all SwiGLU neurons via mean-centered extended-subspace `R1SP` + PCG, and recover all GQA groups, query heads, and full RoPE ($\Theta=10^6$) via GQA-Native LR-OV + identity-removed RoPE pencils.
3. **Stage 3 (`P-41`, `P-43`):** Zero-extra-query (`q=0`) causal BLAS-LSQR + binary template matching assigns `100%` of heads and neurons across `24` layers.
4. **Stages 4–5 (`P-14`, `P-45`):** Run single-pass SVD-compressed $b_V$ GN warm-start + uninterrupted L-BFGS-B with black-box $s_{\text{nat}}$ weighting, then decouple tied $E$ and $\gamma_{\text{final}}$ using `12–24` discrete queries (`12` words).

### Query, Compute, and Audit Profile

| Milestone & Depth | Model Scale $(L, d, h_Q/h_{KV}, r, d_{\text{ffn}}, |V|)$ (Unique Params) | Queries / Target (Queries/Param) | Live Online `float32` Assertions | Independent Audit |
| :--- | :---: | :---: | :---: | :---: |
| **`iter_01`** (`d=896` Stage 1 & `5.43×` SwiGLU) | Full width `d=896, m=4,864, V=2,048` + `d=28, m=152` | Modular `L2` | `860,613` (`8/8` traps) | `ACCEPT` |
| **`iter_02`** (`2L` `Toy-Qwen2.5`) | `(2, 40, 4/2, 10, 41, 64)` (`22,360`) | `2.38M` (`106.4`) | `2,341,884` (`22/22` traps) | `ACCEPT` (`6/6`) |
| **`iter_04`** (`8L` + `6L` D1) | `(8, 48, 4/2, 12, 16, 64)` (`78,384`, exact $h_Q r = d$) | `178.3k` (`2.28`) | `2,936,632` (`0` errors) | `ACCEPT` (`7/7`) |
| **`iter_05`** (**`16L` & `24L`** D2) | `16L`: `(16,80,4/2,12,12,96)` (`242.3k`); **`24L`**: `(24,72,2/1,12,12,88)` (**`197.6k`**) | **`456.4k (1.88)`** / **`452.9k (2.29)`** | **`10,774,876`** (`0` errors) | `ACCEPT` (`7/7`) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Depth Suite (Online Native `FP32` / Offline `FP64`) | Targets (`Frozen+Blind`) | Pre-Polish Structure | Unseen Continuous `n=1..64` / `RoPE[16k]` | Unseen Tied Discrete / Re-Quantized FP32 Copy | $E_{\text{unseen}}$ / $\gamma_{\text{final}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`2L` (`iter_02`)** | `3 + 3 = 6/6` | `100%` (`8` H, `82` F) | `≤ 1.93e-6` / `≤ 2.46e-6` | `≤ 4.55e-6` (`u52`) | `≤ 1.70e-6` / `≤ 1.94e-6` |
| **`6L / 8L` (`iter_04`)** | `5 + 2 = 7/7` | `100%` (`q=0`) | `≤ 4.74e-5` / `≤ 4.03e-5` | `≤ 5.08e-5` (`u52`) / `≤ 5.67e-5` | `5.73e-6 – 1.29e-5` |
| **`16L` Multi-Group GQA (`iter_05`)** | `1/1` (`h_KV=2, H=64`) | `100%` (`q=0`) | **`2.38e-5`** / **`1.65e-5`** | **`5.66e-5`** (`u84`) / **`5.66e-5`** | `1.23e-5` / `1.25e-5` |
| **`24L` (`Qwen2.5-0.5B` depth, `iter_05`)** | **`4 + 2 = 6/6`** | **`100%`** (`288` H, `1,728` F, `q=0`) | Scaled **`≤ 1.61e-5`** / **`≤ 8.00e-6`**<br>Unscaled `3.84e-5` / `3.42e-5` | Scaled **`≤ 3.30e-5`** (`u76`) / **`≤ 3.83e-5`**<br>Unscaled `4.08e-5` / `4.08e-5` | `3.89e-6 – 7.33e-6` (unscaled `1.39e-5`) |
| **`32L / 48L / 64L` Depth Wall (`B1-9`)** | `Suite C5` | `32L`: `100%` order | `G_0 2.96e-4`, `DG_1 1.58e-2` at `64L` | **`LR-OV` spectral gap:** `32L: 12.53` → **`48L: 2.74`** (cliff) → **`64L: 1.57`** (23-bit floor) | Bit-exact verifier match |

> **Scope & Honest Boundaries:** All targets use synthetic random weights with reduced widths (`24L` uses `d=72, d_ffn=12, |V|=88`, undercomplete per layer though pooled `m=288=4d` is overcomplete; full `d=896, m=4,864` is verified in Stage 1 and exact `5.43×` SwiGLU in `iter_01`). Per-layer $b_{OV}$ retains `1.90–2.62e-3` at `24L` while all unseen multi-length, `RoPE[16k]`, and discrete-token outputs pass `≤ 3.83e-5`. Beyond `L = 32–48` in native `FP32`, single-shot extraction hits the tangential spectral-gap wall (`B1-9`) and requires leak-free layer peeling.

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Four consecutive independent `crypto-verifier` **`ACCEPT`** verdicts (`iter_01`, `iter_02`, `iter_04`, `iter_05`), totaling `25` frozen + `13` blind targets (`38/38`) and `16.91M` live `float32` assertions.
- **Registered Primitives & Barriers:** Primitives **`P-05`–`P-08`, `P-12`–`P-14`, `P-38`–`P-41`, `P-43`–`P-45`**; Barriers **`B1-6`–`B1-9`**.
- **Bundled Source Code (`code/`):** [`code/tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/`](../code/tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/) ([`model_fp32.py`](../code/tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/model_fp32.py), [`solver_deep24l_fp32.py`](../code/tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/solver_deep24l_fp32.py), [`run_iter05_verification.py`](../code/tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/run_iter05_verification.py)) · [`code/tracks/1C_Qwen2.5/iter_01_fp32_stage1_and_hessian_btd2_swiglu/`](../code/tracks/1C_Qwen2.5/iter_01_fp32_stage1_and_hessian_btd2_swiglu/) · [`shared_tools/`](../code/shared_tools/)
- **Local Workspace Artifacts:** `tracks/1C_Qwen2.5/FINAL_REPORT.md`, `tracks/1C_Qwen2.5/FINAL_REPORT_PHASE2.md`, `tracks/1C_Qwen2.5/iter_01`–`iter_05/`.
