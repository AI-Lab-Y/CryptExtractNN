# LP07: Real Pretrained GPT-2 Small (124M) Pre-ln_f Native FP32 Partial Extraction, 12-Layer Head Topology & Individual FFN Closure (L1/L2)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Real** `openai-community/gpt2` (`12L, d=768, H=144, r=64, M=36,864`; **`85,840,896`** visible pre-`ln_f` backbone + APE) | **Scenario 3 · Continuous Input + Pre-`ln_f` Residual**<br>Online **Native `FP32`** / Offline **100% Pure-NumPy `FP64`** (1 CPU core, `3.20 GiB`) | **`L1 / L1+ / L2`** — Partial parameter, 12-layer head topology & individual FFN closure (**strictly not `L3`**) | APE $L_\infty$ `9.27–9.37e-4` (`16q`); `139–142/144` heads (`0` FP, **`Exact 69.8–72.5%`**, `≤±1 90.7–92.3%`); `73–74` real FFN closed (`32.2%` DOF) | Track `1A_GPT2` Phase 3 (`iter_05`) |

## 1. Abstract

In `LP08`, observing official `50,257`-dim raw logits of real `openai-community/gpt2` hits a `3,934×` `ln_f` gain attenuation wall (`B1-13`) that blinds 10 weak channels (including `ch447` carrying `98.6%` of giant head `L11H8`). Lifting access to the standard pre-`ln_f` residual interface ($X_0 \to X_{12}$, `85,840,896` visible backbone + APE parameters) while remaining strictly **online native IEEE-754 `FP32`** and running **100% locally on a single Mac CPU core within `3.20 GiB` RAM (zero remote servers, zero SciPy, zero `np.linalg.qr`)**, this attack achieves four major upgrades across two independent attack seeds (`[501, 809]`, **`69.38M`** total live `float32` assertions), evaluated strictly under **signed zero-flip elementwise max absolute error $\max_k|\hat{\theta}_k - \theta_k|$ ($L_\infty$)**: (1) all `1,023 × 768` APE recovered in `16` queries to `9.27–9.37e-4` global $L_\infty$; (2) `139–142/144` attention heads (`99.77–99.92%` OV energy, `0` FP, `100%` signs) with full `768×767` OV (`med 0.079–0.098`) and `767×767` QK (`A_h med 0.0021–0.0038`); (3) **first 12-layer head topology ordering on real `GPT-2 Small`** (`Exact 69.8%–72.5%`, `≤±1 90.7%–92.3%`, `L10–L11 100%`); and (4) **`73–74` unique real FFN neurons closed in full `768×767` weights + bias + signs** (`97.3%` precision), covering `31.5%–32.2%` (`27.1M–27.6M`) of visible single-interface DOF.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 3 (Local 1-Core CPU, Peak 3.20 GiB)"]
        X(["Continuous Sequences X_0 in R^(B×n×768), quantized to fp32"])
        K("Known: Official GPT-2 Small (12L, d=768, H=144, M=36,864, gelu_new)")
    end

    subgraph MODEL["2. Target Real Pretrained openai-community/gpt2 (Pre-ln_f, 85.84M Visible)"]
        APE["TARGET · Full 1,023 x 768 Learnable APE (wpe)"]
        ATTN["TARGET · 144 Heads (Full 768x767 OV, 767x767 QK) + 12-Layer Head Order"]
        FFN["TARGET · Global Stein FFN + 73–74 Closed Real FFN Neurons (L0/L2/L11)"]
        BULK["BARRIER B1-14 · L1–L10 Bulk FFN (~36.8k, 300x weaker) & L1–L4 Weak Skew"]
    end

    subgraph REC["3. Four-Block Pure-NumPy Pipeline (Zero SciPy, Zero np.linalg.qr, P-67..P-71)"]
        OUT(["Returned Pre-ln_f Residual X_12 in Native fp32"])
        B1("Block 1: 16-Query Complementary Zero-Carrier Probe CM-ZCP -> Full APE (P-67)")
        B2("Block 2: RMS-Whitened R2-Deflated FC-R1SP + Radial-Free BLUE OV & QK (P-68)")
        B3("Block 3: Zero-Query F_tot PCA Streaming LSQR + Atomic Layer Swap -> 12L Order (P-69)")
        B4("Block 4: Antithetic Stein + Tight Spherical Caps H_v0 + KL-CHDL -> 74 FFN (P-70)")
    end

    X --> APE --> ATTN --> FFN --> OUT --> B1 --> B2 --> B3 --> B4
    FFN -. "Middle-layer bulk remains in BBP continuum" .-> BULK

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,B1,B2,B3,B4 known
    class APE,ATTN,FFN target
    class OUT obs
    class BULK barrier
```

> **Legend:** **Blue** = Local 1-core `float32` probes and pure-NumPy `FP64` solver · **Red** = Recovered APE, full-768d attention heads, 12-layer head topology, and closed individual FFN neurons · **Amber** = Pre-`ln_f` residual stream `X_12` · **Pink (dashed)** = Internal deep-layer bulk-FFN and early-layer ordering boundary (`B1-14`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Removing `ln_f` (`B1-13`) exposes new internal real-weight obstacles: a `31.6×` outlier residual channel (`ch447`), `94.5%` nonlinear `FFN → Attn` interference inside $\mathcal{D}G_1^{\text{full}}$, and `36,864` strongly negative-biased FFN neurons. Five new pure-NumPy primitives (`P-67`–`P-71`) resolve these within `3.20 GiB` RAM:
- **Complementary Zero-Carrier Probes (`CM-ZCP`, `P-67`):** Sets the read half of coordinates to exact `0.0` (eliminating $\eta\epsilon_{32}$ rounding drift) while placing the $\eta = 2^{26}$ Pre-LN carrier on the complementary half; `16` single-point queries beat naive 24-query extraction by `17.1×` global max and `140.4×` at `pos1`.
- **Full-768d RMS-whitened `FC-R1SP` (`P-68`):** Whitening across channel RMS removes `ch447` masking (`+14` heads vs. unwhitened), reaching `139–142/144` heads with `0` false positives and `100%` signs.
- **Zero-extra-query `F_tot` PCA streaming 12-layer ordering (`P-69`):** Reuses 3-point $\mathcal{D}G_1$ queries to subtract `94.5%` `FFN → Attn` background (`+70 MB` RAM), then runs heteroscedastic `1+2-Opt` + atomic whole-layer swap decoding (`+28.9 pp` exact accuracy over `P-48`).
- **Tight spherical caps + `KL-CHDL` individual FFN closure (`P-70`):** Focusing second-order probes inside tight spherical caps ($\cos\theta = 0.975$) with zero-query `R_even` kurtosis FastICA and 4-corner radial-free `KL-CHDL` expands closed real neurons `74×` over isotropic `J_1` while cutting `a_med` `56.6×`.
- **Crash-proof pure-NumPy `safe_qr_pure` (`P-71`):** Two-pass CholeskyQR2 + MGS2 + `eigh` completion (`≤ 6e-15` even at `cond=1e10`) replaces macOS ARM64 Apple Accelerate `dgeqrf` heap crashes.

### Algorithmic Workflow

1. **Block 1 (`P-67`):** Run 16-query `CM-ZCP` to recover all `1,023 × 768` official `wpe` relative positions.
2. **Block 2 (`P-68`):** Run RMS-whitened R1+R2 `FC-R1SP` for head pool detection, radial-free BLUE OV (`768×767`), and 3-band high-$N_y$ EB-Ridge QK (`767×767`).
3. **Block 3 (`P-69`):** Run zero-extra-query `F_tot` PCA streaming BLAS-LSQR + atomic layer-swap decoding across all `12` layers.
4. **Block 4 (`P-70`):** Extract full-768d global `M_OV^sum` / Stein FFN operators, then mine tight spherical caps and close `73–74` unique real FFN neurons (`a_j`, `w_j`, `b_j`, both signs).

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Seed `501` (+ Suite D) | Seed `809` |
| :--- | :---: | :---: |
| **Compute Envelope (100% Local Mac, Zero Remote)** | `1` CPU core, Peak RSS **`3,276.0 MB (3.20 GiB)`**, `5,920 s` | `1` CPU core, Peak RSS **`2,831.2 MB (2.76 GiB)`**, `5,005 s` |
| **Total Oracle Queries / Live `float32` Assertions** | `5,444,539` queries / `27,167,728` assertions (`0` errors) | `5,320,748` queries / `26,610,548` assertions (`+15.60M` verifier) |
| **Zero-Leakage & Pure-NumPy Isolation** | `forbidden_modules_loaded = []`, `0` `np.linalg.qr`, `HF diff = 0.0`, `"eval_prefln_posthoc" not in sys.modules` | Identical (`22/22` strict $L_\infty$ gates + `2` unseen verifier seeds) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

All parameter metrics below are **strict signed zero-flip elementwise max absolute errors $\max_k|\hat{\theta}_k - \theta_k|$ ($L_\infty$)** (zero relative parameter errors in the entire JSON; verifier explicit sign-flip stress tests accurately return `2·max|θ|`):

| Block & Evidence Grade (Pre-`ln_f`, `85.84M` Visible) | Seed `501` | Seed `809` | Highlights & Boundaries |
| :--- | :---: | :---: | :--- |
| **Block 1 (`L2` · Full `1,023×768` APE, `16`q)** | glob **`9.37e-4`**, `pos1 7.12e-5`, med `1.52e-4` | glob **`9.27e-4`**, `pos1 2.42e-5`, med `1.53e-4` | D1: `17.1×` glob / `140.4×` `pos1` vs. naive 24q |
| **Block 2 (`L1+` · Attention Head Pool)** | **`142/144`** (`99.92%` E, `0` FP, `100%` sgn) | **`139/144`** (`99.77%` E, `0` FP, `100%` sgn) | D2: `+14` heads vs. unwhitened |
| **Block 2 (`L2` · Full `768×767` OV $M_h$)** | med **`0.0793`**, `p90 0.1328`, `L11H8 1.430` | med **`0.0976`**, `p90 0.1511`, `L11H8 1.690` | `L11H8` truth `313.38` (`cos 0.99999`, `non_ch447 0.34–0.41`) |
| **Block 2 (`L2` · Full `767×767` QK `A_h / k_h`)** | `A_h` med **`0.00210`**, `k_h` med **`0.00225`** | `A_h` med **`0.00381`**, `k_h` med **`0.00370`** | `Q4` heads `A_h 0.00074–0.00112`; worst `L4H11/L2H2 ~1.0–1.27` |
| **Block 3 (`L2` · 12-Layer Head Topology)** | **`Exact 72.54% (103/142)`**, **`≤±1 92.25%`**, `r 0.945` | **`Exact 69.78% (97/139)`**, **`≤±1 90.65%`**, `r 0.959` | `L10–L11` `100%` both seeds; D3 `+28.9 pp` vs. `P-48` |
| **Block 4a (`L1` · Global `768×767` Operators)** | `M_OV^sum 0.298`, `L_tot 2.553`, `L_FFN 2.570` | `M_OV^sum 0.335`, `L_tot 2.719`, `L_FFN 2.743` | `M_OV^sum` truth `310.69` (`non_ch447 0.076–0.086`) |
| **Block 4b (`L2` · Closed Individual Real FFN)** | **`74`** unique (`97.37%` prec), `a 0.0572 / w 0.295 / b 0.0420` | **`73`** unique (`97.33%` prec), `a 0.0645 / w 0.298 / b 0.0479` | Covers `L0/L2/L11`; `L0 a_max ≤ 0.216`; exposes single sign flip `L0N2366` |
| **Single-Interface Visible DOF (`85.84M`)** | **`32.19%` (`27.64M`)** / strict-gated **`30.33%`** | **`31.53%` (`27.07M`)** / strict-gated **`28.79%`** | Suite D `4/4 PASS` |

> **Scope & Honest Boundaries (`L1/L1+/L2`, Strictly Not `L3`):** Documents internal boundary **`B1-14`**: early layers `L1–L4` carry `~10×` weaker ordering skew; middle-layer `L1–L10` bulk FFN norms (`0.78–1.11`) are `4.5×` smaller than `L0` (`4.21`), suppressing 2nd-order cap signals by `~300×` so `~36,790` bulk neurons remain behind the BBP continuum wall under `< 4 GiB` local native `FP32`; and `2–5` weakest heads (`< 0.24%` energy) sit at the single-shot `FP32` floor.

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Certified **`ACCEPT`** in both Round 1 and strict-$L_\infty$ Round 2 by independent `crypto-verifier` (`068f7175-5eda-4553-94ff-e8be70fd85de`), including live runs on unseen seeds `20261219` / `20261221` (`15.60M` live assertions).
- **Registered Primitives & Barriers:** Primitives **`P-67`–`P-71`**; Barrier **`B1-14`**.
- **Bundled Source Code (`code/`):** [`code/tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/`](../code/tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/) ([`target_real_gpt2_prefln_fp32.py`](../code/tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/target_real_gpt2_prefln_fp32.py), [`run_iter05_real_gpt2_prefln.py`](../code/tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/run_iter05_real_gpt2_prefln.py), [`linalg_pure_p3.py`](../code/tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/linalg_pure_p3.py), [`eval_prefln_posthoc.py`](../code/tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/eval_prefln_posthoc.py), [`test_iter05_audit.py`](../code/tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/test_iter05_audit.py)) · [`shared_tools/`](../code/shared_tools/) · [`MANIFEST.json`](../code/tracks/1A_GPT2/pretrained_cache/gpt2/MANIFEST.json)
- **Local Workspace Artifacts:** `tracks/1A_GPT2/FINAL_REPORT_PHASE3.md`, `tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/DERIVATION_AND_REPORT.md`, `VERIFIER_REVIEW_R2.md`, `iter05_results.json`.
