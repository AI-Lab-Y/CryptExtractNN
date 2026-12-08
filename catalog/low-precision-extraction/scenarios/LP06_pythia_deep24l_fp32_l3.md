# LP06: Native FP32 End-to-End Extraction of Pythia Style 6L–24L Transformers (L3)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **`Pythia style`** (`6L` `15.6k`, `12L` `57.6k`, `16L` `79.5k`, **`24L` matching `Pythia-1.4B` depth, `158.3k`**, + unknown signed Final LN; random weights) | **Scenario 3 · Continuous Input + Residual / Final LN**<br>Online **`FP64` & Native `FP32`** / Offline `FP64` | **Strict `L3`** — Complete canonical deep parallel backbone (`129/129` targets pass) | `24L` `11/11 PASS` (`S2 1.11–2.10e-4`, `2.09` q/param, `100%` raw `argmin` order); `6L` `FP64` `3.70e-8` (rescues `seed143`) | Track `1B_Pythia` Phases 1–2 (`iter_01`–`iter_05`) |

## 1. Abstract

Earlier `Pythia`-style extraction relied on `binary128` + 80-digit arithmetic and still failed on 6-layer `seed143`, while `D01` used `float64` on bias-free serial architectures. Across five consecutive certified milestones (`iter_01`–`iter_05`, `129/129` targets passed), this work eliminates `>64-bit` arithmetic, rescues `seed143` in `FP64` (`3.70–6.29e-8`, beating `binary128+MP80` with `42%` fewer queries and `~120×` speedup), and scales **online native IEEE-754 `FP32` (23-bit)** end-to-end extraction of **zero-simplification parallel Pre-LN + full-bias + Partial RoPE + exact GELU + unknown signed Final LN** Transformers up to **24 layers (matching `Pythia-1.4B` depth, `158.3k` parameters)**. All `26/26` deep targets (`12L`, `16L`, `24L`, including `1/√2L` Pythia scaling and unknown signed Final LN) pass `2,808/2,808` held-out sequences with **`100%` raw `argmin` layer ordering** (`912` heads, `8,448` FFN neurons) at only **`2.09–2.18` queries per parameter**, while front-end `32L/48L` probes show native `FP32` dynamic range stays healthy even at `Pythia-12B+` depth.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 3 (Online Native FP32 / FP64)"]
        X(["Continuous Sequences X_0 in R^(B×n×d), quantized to fp32"])
        K("Known: L in {6,12,16,24}, Parallel Pre-LN, Partial RoPE, Exact GELU (erff <=1 ULP)")
    end

    subgraph MODEL["2. Target Pythia Style Stack (6L–24L, up to 158.3k Params, + Unknown FLN)"]
        ATTN["TARGET · 12–48 Parallel Attn Heads (Partial RoPE + Static Dim + Biases)"]
        FFN["TARGET · 120–384 Exact-GELU FFN Neurons (r=1 First-Order R1SP)"]
        FLN["TARGET · Unknown Signed Final LayerNorm (gamma_f, beta_f) & 24L Biases"]
        WALL["BARRIERS B1-1..B1-3 · Naive FLN Inversion, Cubic FP32 Collapse, B1-3 Rounding Floor"]
    end

    subgraph REC["3. Deep Native-FP32 Pipeline (P-01..P-04, P-09..P-11, P-18..P-20, P-34..P-37, P-42)"]
        OUT(["Returned Final Residual or Post-Final-LN State in fp32"])
        S1("1. Dynamic Spherical Harmonic LR-OV (D_2 >= 2.5H) + Lag-1 Refit (P-34)")
        S2("2. Exact-GELU r=1 First-Order R1SP + FLN R*I_k Augmentation (P-35)")
        S3("3. Parallel 2Hm + H(H-1) Matrix-Free BLAS-LSQR + blind4/3 (P-36)")
        S4("4. Three-Pillar P-42: Cumulative S_l + GH GN-S + Multi-Token Pre-Lock")
    end

    X --> ATTN --> FFN --> FLN --> OUT --> S1 --> S2 --> S3 --> S4
    FLN -. "Tangent decoupling avoids eta^3/eps cliff" .-> WALL

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,S1,S2,S3,S4 known
    class ATTN,FFN,FLN target
    class OUT obs
    class WALL barrier
```

> **Legend:** **Blue** = Continuous `float32` probes and matrix-free deep solver · **Red** = Full 6L–24L parallel Pre-LN backbone and optional unknown signed Final LN · **Amber** = Returned native `float32` state · **Pink (dashed)** = Verified low-precision barriers (`B1-1`–`B1-3`) bypassed by the pipeline.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Scaling native `FP32` end-to-end extraction from `6L` to `24L` encounters four fundamental numerical barriers, each solved algebraically:
1. **Final-LN $\eta^3/\varepsilon$ cliff (`B1-1`) & cubic `FP32` collapse (`B1-2`):** Naive Final-LN radial inversion explodes (`91.3–99.3`), and 3rd-order Chebyshev cubic derivatives explode to `265%–392%` in 23-bit `FP32`. Tangent-limit Final-LN decoupling (`P-11`), 2nd-order `HSA-R1-ALS` (`P-18`, `181×–281×` SNR gain), and 1st-order $r=1$ `R1SP` Mode 1 with mean-centering and $\mathbb{R}I_k$ augmentation (`P-35`) double capacity and lock FFN signs directly from 1st-order ridges.
2. **Spherical harmonic cliff at $H \ge 24$ (`P-34`):** Fixed anchor dimension $d_y = 6$ ($D_2 = 27$) collapses LR-OV at `12L–32L`. Scaling $d_y$ dynamically by $D_{\mathrm{all}}(d_y, 2) = \frac{d_y(d_y+3)}{2} \ge 2.5H$ lifts spectral gaps `2.1×–18.7×` (rescuing `32L` from `4.42` to `82.72`).
3. **Parallel residual ordering (`P-36`):** Serial complementarity $B_{\mathrm{FA}} = 1 - B_{\mathrm{AF}}$ misclassifies `94/288` (`12L`) and `121/384` (`24L`) neurons on parallel blocks. A zero-4D-tensor `2Hm + H(H-1) + Hp` BLAS-LSQR solver with self-calibrated `blind4/blind3` cuts residuals `30×` and reaches `100%` raw `argmin` ordering.
4. **24-layer bias curvature wall (`P-42`):** Raw biases $(c_1,\dots,c_L)$ suffer $O(L^2)$ conditioning from residual shortcut $\mathbf{1}_L\mathbf{1}_L^\top$, single-token `n=1` leaves a 31-dim nullspace per layer, and naive per-sequence weighting collapses Kish efficiency to `1.33×`. Three pillars — cumulative bias basis $S_\ell = \sum_{k\le \ell} c_k$, strictly positive Girard–Hutchinson `10L`-block `GN-S` preconditioning (`~1.1 s`), and zero-extra-query multi-token bias pre-locking `4A-MT` + uniform per-token weighting — rescue `24L` from failure (`42/48`, `B=0.173`) to `104/104 PASS` (`12×` tighter `B`, `10.1×` tighter `H`).

### Algorithmic Workflow

1. **Stage 0 (`P-11`):** Direct carrier-free Final-LN recovery $(\gamma_f, \beta_f)$ when Final LN is present (`3.32e-7` at `24L`).
2. **Stages 1–2 (`P-34`, `P-35`):** Dynamic-harmonic LR-OV + static pass-through $P_{\mathrm{stat}}$ + lag-1 refit for all heads; mean-centered 1st-order `R1SP` Mode 1 + 1D `GELU'` ridge regression for all FFN neurons.
3. **Stage 3 (`P-36`):** Matrix-free parallel BLAS-LSQR with `blind4/blind3` extrapolation (`100%` raw `argmin` assignment across `12L/16L/24L`).
4. **Stage 4 (`P-37`, `P-42`):** Cumulative $S_\ell$ basis + `GN-S` trace preconditioning + `4A-MT` pre-locking + zero-copy pure-BLAS multi-token L-BFGS.

### Query, Compute, and Audit Profile

| Milestone & Depth | Model Scale $(L, d, H, r, m)$ & Params | Queries / Target (Queries/Param) | Live Online `float32` Assertions | Independent Audit |
| :--- | :---: | :---: | :---: | :---: |
| **`iter_02`** (`6L` `FP64/FP64`) | `(6, 20, 12, 10, 120)` + `6L FLN` (`15.6k`) | `-42.1%` vs. Phase-1 (`~120×` faster) | Pure `FP64` audited | `ACCEPT` (incl. `seed143`) |
| **`iter_03`** (`6L` `FP32/FP64`) | `(6, 20, 12, 10, 120)` + `4L FLN` (`15.6k`) | `~919.5k` (`~58.9`) | `554,754` (`erff ≤ 1 ULP`) | `ACCEPT` (`44/44`) |
| **`iter_04`** (`12L` `FP32/FP64`) | `(12, 40, 24, 8, 288)` (`57.6k`) | `146.8k–154.6k` (`2.55–2.68`) | `5,677,621` (`0` errors) | `ACCEPT` (`12/12`) |
| **`iter_05`** (`16L / 24L` `FP32/FP64`) | `16L`: `79.5k`; **`24L`**: `(24, 64, 48, 8, 384)` (**`158.3k`**) | **`329.9k–344.9k`** (**`2.09–2.18`**) | **`18,274,630`** (`0` errors) | `ACCEPT` (`14/14`) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Depth Suite (Online Native `FP32` / Offline `FP64`) | Targets (`Frozen + Blind`) | Held-Out Pass | Raw `argmin` Order | Held-Out Error (`rand` / vs. `B1-3` Floor) | Canonical Param Error (`H / F / B / FLN`) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`6L` (`iter_02`, `FP64`)** | `5/5` incl. `seed143` + `11` FLN | `100%` | `100%` | Beats `binary128+MP80` (`8.28e-8`) | **`3.70e-8 – 6.29e-8`** (`FLN ≤ 5.33e-15`) |
| **`6L` + `4L FLN` (`iter_03`, `FP32`)** | `29 + 15 = 44/44` | `4,256/4,256` | `100%` | `3.60–6.95e-5` (`1.0–1.9×` `B1-3`) | `H 1.7–2.1e-4`, `F 2.1–3.0e-4`, `FLN ≤ 2.1e-6` |
| **`12L` (`Pythia-160M` depth, `iter_04`)** | `10 + 2 = 12/12` | `1,248/1,248` | `100%` (`288` H / `3,456` F) | S1 `3.1–3.9e-5`; S2 FLN `1.38e-4` (`1.00×`) | `H 1.2–2.3e-4`, `F 4.2–8.0e-4`, `FLN 3.5e-7–8.6e-6` |
| **`16L` (`iter_05`)** | `2 + 1 = 3/3` | `364/364` | `100%` (`96` H / `768` F) | **`1.77e-5 / 2.19e-5`** (`0.96–1.01×`) | `H 3.9–5.2e-5`, `F 2.4–3.5e-4`, `FLN 6.1–7.9e-6` |
| **`24L` (`Pythia-1.4B` depth, `iter_05`)** | **`10 + 1 = 11/11`** | **`1,196/1,196`** | **`100%`** (`528` H / `4,224` F) | S1 `1.62–3.23e-4`; **S2 `1.11–2.10e-4`** (`1.3×`) | **S2 `H 1.0–2.0e-4`, `F 7.4e-4–1.1e-3`, `B 1.2–1.5e-3`, `FLN 3.32e-7`** |
| **`32L / 48L` Front-End Probe** | `263k / 551k` SNR probe | — | — | `32L`: `G_0 3.1–5.2e-5`, `LROV 41–83`, `R1SP 25–33` | `48L`: `G_0 3.6–5.9e-5`, `FLN 3.8e-7`, `DG_1 4.8–8.6e-3` |

> **Scope & Honest Boundaries:** All targets in `LP06` use narrow-width synthetic random weights (`d ≤ 64`, `m ≤ 384`) under continuous Scenario 3 access. See `LP01`, `LP02`, and `LP05` for full real pretrained `Pythia-14M` and `Pythia-70M` checkpoints.

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Five consecutive independent `crypto-verifier` **`ACCEPT`** verdicts (`iter_01`–`iter_05`), totaling `95` frozen + `34` blind verifier targets (`129/129`) and `24.5M+` live `float32` assertions.
- **Registered Primitives & Barriers:** Primitives **`P-01`–`P-04`, `P-09`–`P-11`, `P-18`–`P-20`, `P-34`–`P-37`, `P-42`**; Barriers **`B1-1`–`B1-3`**.
- **Bundled Source Code (`code/`):** [`code/tracks/1B_Pythia/iter_05_fp32_deep24_e2e/`](../code/tracks/1B_Pythia/iter_05_fp32_deep24_e2e/) ([`run_iter05_benchmark.py`](../code/tracks/1B_Pythia/iter_05_fp32_deep24_e2e/run_iter05_benchmark.py), [`stage4_matrixfree_polish_fp32.py`](../code/tracks/1B_Pythia/iter_05_fp32_deep24_e2e/stage4_matrixfree_polish_fp32.py), [`test_iter05_audit.py`](../code/tracks/1B_Pythia/iter_05_fp32_deep24_e2e/test_iter05_audit.py)) · [`code/tracks/1B_Pythia/iter_02_fp64_e2e_l3/`](../code/tracks/1B_Pythia/iter_02_fp64_e2e_l3/) ([`run_l3_benchmark.py`](../code/tracks/1B_Pythia/iter_02_fp64_e2e_l3/run_l3_benchmark.py)) · [`shared_tools/`](../code/shared_tools/)
- **Local Workspace Artifacts:** `tracks/1B_Pythia/FINAL_REPORT.md`, `tracks/1B_Pythia/FINAL_REPORT_PHASE2.md`, and `tracks/1B_Pythia/iter_01`–`iter_05/`.
