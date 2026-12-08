# LP08: Real Pretrained GPT-2 Small (124M) Official 50k-Logit Native FP32 Partial Recovery (L1/L2)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Real** `openai-community/gpt2` (`12L, d=768, H=144, M=36,864, V=50,257`; **`124,439,808`** native `F32` params) | **Scenario 2 · Continuous Input + Official 50,257-Dim Raw Logits**<br>Online **Native `FP32`** / Offline **100% Pure-NumPy `FP64`** (1 CPU core, `≤ 2.95 GiB`) | **`L1 / L1+ / L2`** — Partial parameter & property recovery (**strictly not `L3`**, no layer order) | `W_head 1.60e-6`; `133–135/144` heads (`99.4–99.6%` E, `OV757 0.988–0.991`); `L2N3034` (`0.9998`); **`51.7–52.0%` DOF** (`64.3–64.7M`) | Track `1A_GPT2` Phase 2 R2 (`iter_04`) |

## 1. Abstract

Accessing **100% unmodified official `openai-community/gpt2` (`124.44M` parameters)** solely through its **official `50,257`-dim tied biasless raw logits (Scenario 2, without bypassing `ln_f` or `lm_head`)** under **online native IEEE-754 `FP32`** and **single-core CPU `≤ 2.95 GiB` RAM (pure NumPy, zero SciPy)**, this attack recovers over **half of all canonical degrees of freedom (`51.69%–51.99%` / `64.32M–64.70M`; strict-gated `42.85%–44.82%`)**. It solves six severe real-checkpoint pathologies: a `3,934×` `ln_f.weight` gain span causing `cond(W_head) = 169,485.4`, `25×` residual norm growth, `247×` head-strength skew with giant near-rank-1 head `L11H8`, sharp softmax saturation, `87.3%` strongly negative FFN biases, and a coherent first-order Taylor wall hiding rogue neurons. Across two frozen seeds (`[401, 709]`, `23/23` gates) plus two unseen verifier seeds (`15.29M` live `float32` assertions), it recovers `W_head` (`1.60e-6`), all `1,023` APE on `Q_top757` (`3.34–4.48e-3`), `133–135/144` signed attention heads (`0` FP, `100%` signs, `OV757 cos med 0.988–0.991`, EB-Ridge `A_h cos med 0.870–0.898`), spherical Stein global FFN operators (`12.1×` over naive Jacobian), and deterministically locks the network's `#1` rogue neuron `L2N3034` (`cos = 0.9998`) on `4/4` seeds — while rigorously characterizing the `ln_f` attenuation barrier (`B1-13`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 2 (Local 1-Core CPU, Peak 2.95 GiB)"]
        X(["Continuous Sequences X_0 in R^(B×n×768), quantized to fp32"])
        K("Known: Official GPT-2 Small (12L, d=768, H=144, V=50,257, gelu_new)")
    end

    subgraph MODEL["2. Target Real Pretrained openai-community/gpt2 (Official 50k Logits, 124.44M)"]
        HEAD["TARGET · Fused lm_head + ln_f (W_head 50257x767, b_head) & 1,023 APE"]
        ATTN["TARGET · 133–135/144 Heads (757x767 Rank-64 OV, 767x767 EB-Ridge QK)"]
        FFN["TARGET · Spherical Stein FFN Operator & Dual-Band Rogue Neurons (L2N3034, L11)"]
        WALL["BARRIER B1-13 · ln_f 3,934x Gain Span (10 weak channels) + 36k Bulk BBP Wall"]
    end

    subgraph REC["3. Three-Block Pure-NumPy Pipeline (Zero SciPy, P-55..P-59)"]
        OUT(["Returned Official 50,257-Dim Raw Logits in Native fp32"])
        B1("Block 1: Chunked Gram-SVD + 3-Band Split (cond 169k -> 18.6) -> Head & APE (P-55)")
        B2("Block 2: 4-Chord sech^2 FC-R1SP + 512-SYRK OV + Zero-Query EB-Ridge QK (P-56..P-58)")
        B3("Block 3: 31-Pt Spherical Stein + Taylor-Wall Projection + Dual-Band BBP (P-59)")
    end

    X --> ATTN --> FFN --> HEAD --> OUT --> B1 --> B2 --> B3
    HEAD -. "Attenuates 10 tail channels (incl. ch447)" .-> WALL
    FFN -. "36,850+ bulk neurons in MP continuum" .-> WALL

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,B1,B2,B3 known
    class HEAD,ATTN,FFN target
    class OUT obs
    class WALL barrier
```

> **Legend:** **Blue** = Local 1-core `float32` queries and pure-NumPy solver · **Red** = Recovered `50k` output head, APE, `133–135` attention heads, Stein FFN operators, and outlier rogue neurons · **Amber** = Official 50,257-dim raw `float32` logits · **Pink (dashed)** = Real `ln_f` 10-channel gain wall and bulk-FFN barrier (`B1-13`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Real `openai-community/gpt2` has `ln_f.weight` spanning `[0.00443, 17.42]` (`3,934×`), driving `cond(W_head) = 169,485.4`. Five pure-NumPy primitives (`P-55`–`P-59`) extract maximum information directly through `50,257` raw logits within `2.95 GiB` RAM:
- **Black-box three-band spectral splitting (`P-55`):** Chunked Gram-SVD (`< 50 MB` scratch) and leverage-subsampled QR pseudoinverse split the output space into `Q_top / Q_mid / Q_tail` solely from $\widehat{W}_{\text{head}}$ singular values, cutting `cond(W_head)` by **`9,088.7×` (`169,485 → 18.65`)** while using `Q_tail_damped` at zero extra queries to surface early rogue neurons.
- **4-chord `sech²`-gated `FC-R1SP` & `512`-SYRK low-memory OV (`P-56`, `P-57`):** Multi-chord selection eliminates single-chord jitter; `sech² < 0.25` filtering yields `0` false positives (`100%` precision); scalar-only L-BFGS locks `100%` `u_h cos ≥ 0.99`; shared column scaling cuts `cond(Pi_L1)` by `>3,200×` (`7.52e11×` in D2); and `512`-blocked lower-triangular SYRK + in-place Cholesky keeps scratch under `35 MB`.
- **Three-band tight-chord QK + zero-query EB-Ridge (`P-58`):** Rescues the 5 sharpest heads (`15.4% → 100%` usability) and estimates per-column signal/noise variance directly from shared $Y_c^\top Y_c$ eigendecomposition (`A_h cos med` improves to `0.870–0.898` with zero extra queries).
- **31-point spherical Stein + Taylor-wall annihilation (`P-59`):** Accurate spherical Stein quadrature overcomes `87.3%` negative FFN biases (`12.1×` over $z=0$ Jacobian), and zero-query projection $\Pi_{[1,Z_s]^\perp}$ removes the coherent Taylor wall (`0 → 4–6` `L11` neurons `>0.95` + deterministic `#0` lock on `L2N3034`).

### Algorithmic Workflow

1. **Block 1 (`P-55`):** Recover `W_head (50,257×767)`, `b_head`, `bb_orth_norm = 8.456`, perform 3-band splitting, and recover all `1,023` APE on `Q_top757`.
2. **Block 2 (`P-56`–`P-58`):** Detect `133–135/144` heads (`0` FP, `100%` signs), solve rank-64 `757×767` OV via chunked SYRK + `M_OV^sum` calibration, and solve `767×767` QK via 3-band tight chords + EB-Ridge.
3. **Block 3 (`P-59`):** Recover `M_OV^sum`, 31-point spherical Stein `L_tot / L_FFN`, Band-1 `L11` outlier neurons, and zero-extra-query Band-2 early rogue neurons (`L2N3034`, `L1N242`).

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Seed `401` (+ Suite D) | Seed `709` |
| :--- | :---: | :---: |
| **Compute Envelope (Local Mac, 1 CPU Core)** | Peak RSS **`2.61 GiB`** (`2,669 MB`), `36.4 min` | Peak RSS **`2.95 GiB`** (`3,021 MB`), `32.2 min` |
| **Total Oracle Queries / Tokens Queried** | `1,341,406` queries / `2,529,968` tokens | `1,307,356` queries / `2,494,892` tokens |
| **Live Online `float32` Assertions** | `7,020,502` (`0` errors) | `6,892,132` (`+1,364,662` verifier live seeds) |
| **Compliance & Provenance** | Official HF `commit 607a30d7...`, `HF diff = 0.0`, zero SciPy, `17/17 + 5/5` traps | Same (`23/23` gates pass across `2` frozen + `2` unseen seeds) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Block & Evidence Grade (`50,257`-Dim Raw Logits, Interface B) | Seed `401` | Seed `709` | Unseen Verifier Seeds / Ablations |
| :--- | :---: | :---: | :--- |
| **Block 1 (`L2` · Output Head & `1,023` APE)** | `W_head 1.607e-6`, `b_head 4.751e-6`, APE `Q_top757 3.338e-3` | `W_head 1.604e-6`, `b_head 4.740e-6`, APE `Q_top757 4.484e-3` | D1: `9,089×` `cond` cut, `101×` gain |
| **Block 2 (`L1+` · Attention Head Pool)** | **`133/144`** (`99.37%` E, `0` FP, `100%` sgn, `min u_cos 0.9969`) | **`135/144`** (`99.55%` E, `0` FP, `100%` sgn, `min u_cos 0.9921`) | Seed `20261209`: `133/144`, `0` FP, `100%` sgn |
| **Block 2 (`L2` · `757×767` OV & `767×767` QK)** | `OV757 med 0.9882` (`103 ≥0.95`), `A_h med 0.8698`, `k_h 0.9535` | `OV757 med 0.9911` (`109 ≥0.95`), `A_h med 0.8984`, `k_h 0.9608` | `L11H8` `OV757 0.997–0.998`, `A_h 0.921–0.934` |
| **Block 3 (`L1` · Stein Operators & Dual-Band BBP)** | `M_OV^sum 4.88e-3`, `L_FFN 7.51e-2`; Band1 `4/4 L11`; **`#0 L2N3034 (0.9998)`** | `M_OV^sum 7.67e-3`, `L_FFN 7.53e-2`; Band1 `6/6 L11`; **`#0 L2N3034 (0.9998)`** | **`4/4` seeds lock `L2N3034` at `#0`** (`0.9992–0.9998`) |
| **Interface-B Canonical DOF (`124.44M`)** | **`51.69%` (`64.32M`)** / strict-gated **`42.85%` (`53.33M`)** | **`51.99%` (`64.70M`)** / strict-gated **`44.82%` (`55.77M`)** | Suite D **`4/4 PASS`** |

> **Scope & Honest Boundaries (`B1-13`, Strictly `L1/L1+/L2` Not `L3`):** Through 50k raw logits, `ln_f`'s `3,934×` gain span attenuates 10 tail channels (including `ch447`) into the `FP32` readout noise floor (`APE all767 7.4%–9.3%` vs. `Q_top757 0.33%–0.45%`; `L11H8 full767 0.119` vs. `OV757 0.998`). The weakest `9–11` heads (`< 0.63%` energy) sink below `FP32` noise; no 12-layer head ordering is performed here (see `LP07`), and `36,850+` bulk FFN neurons remain bounded by the BBP continuum wall (`B1-11`).

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Certified **`ACCEPT`** (Round 2) by independent `crypto-verifier` (`40b58b79-1a1d-4d22-b635-13ee66a986eb`), with live unseen-seed re-runs `[20261209, 314159]` (`1.98 GiB` Peak RSS).
- **Registered Primitives & Barriers:** Primitives **`P-55`–`P-59`**; Barrier **`B1-13`**.
- **Bundled Source Code (`code/`):** [`code/tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/`](../code/tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/) ([`target_real_gpt2_fp32.py`](../code/tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/target_real_gpt2_fp32.py), [`run_iter04_real_gpt2.py`](../code/tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/run_iter04_real_gpt2.py), [`stage1_attn_real_gpt2_fp32.py`](../code/tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/stage1_attn_real_gpt2_fp32.py), [`test_iter04_audit.py`](../code/tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/test_iter04_audit.py)) · [`shared_tools/`](../code/shared_tools/) · [`MANIFEST.json`](../code/tracks/1A_GPT2/pretrained_cache/gpt2/MANIFEST.json)
- **Local Workspace Artifacts:** `tracks/1A_GPT2/FINAL_REPORT_PHASE2.md`, `tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/DERIVATION_AND_REPORT.md`, `VERIFIER_REVIEW_R2.md`, `iter04_results.json`.
