# LP06: Full Parameter Recovery of Pythia Style 6L–24L Transformers in FP64 & Native FP32

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope | Headline Metric | Accompanying Source |
| :--- | :--- | :--- | :--- | :--- |
| **`Pythia style`** (`6L–24L`, `d=20–64`, up to `158.3k` params, parallel Pre-LN + Partial RoPE + exact GELU + unknown Final LN, random weights) | **Scenario 3 · Continuous Input + Final Residual / Final LN**<br>Online **`FP64` & Native `FP32`** / Offline Pure-NumPy `FP64` | **Full Parameter Recovery** (complete `6L–24L` backbone + unknown Final LN; scaled-down random weights) | `24L`: `100%` pass (`1/√(2L)`-scaled `1.11–2.10e-4`, `2.09 q/param`); `6L FP64`: `3.70e-8`; `32L/48L` dynamic range intact | [`code/experiments/pythia/pythia_deep24l_fp32_e2e/`](../code/experiments/pythia/pythia_deep24l_fp32_e2e/) |

## 1. Abstract

Earlier extraction of Pythia style parallel Pre-LN + Partial RoPE Transformers relied on 128-bit/80-bit extended arithmetic (`binary128` + `MP80`) and still failed on difficult 6-layer seeds such as `seed143`, while deep `float64` work (`D01`) covered only biasless serial models. This work eliminates all extended-precision online requirements, rescues `seed143` in pure `FP64` (`3.70e-8–6.29e-8` with `42.1%` fewer queries and `~120×` speedup), and scales **strict online native IEEE-754 `FP32`** end-to-end extraction all the way to **24 layers (matching `Pythia-1.4B` depth, `158.3k` parameters, including official $1/\sqrt{2L}$ residual scaling and unknown signed Final LayerNorm)**. Across `26/26` deep targets (`12L / 16L / 24L`) and `2,808/2,808` independent held-out sequences (`23.95M` live `float32` assertions), every single one of the `912` attention heads and `8,448` FFN neurons achieves `100%` raw `argmin` layer assignment, reaching `1.11e-4–2.10e-4` error at `24L` (`1.30–1.31×` the irreducible `FP32` canonical rounding floor) at only **`2.09–2.18` queries per parameter**. Front-end probes at `32L` and `48L` (`Pythia-12B+` depth) further verify that native `FP32` dynamic range remains intact.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 3 (Online FP64 & Native FP32)"]
        X(["Continuous Sequences X_0 in R^(B×n×d), quantized to fp32"])
        K("Known: 6L–24L Parallel Pre-LN, Full Biases, Partial RoPE, Exact GELU, Final LN")
    end

    subgraph MODEL["2. Target Pythia Style Deep Models (6L–24L, Random Weights, Up to 158.3k Params)"]
        ATTN["TARGET · 12–48 Parallel Pre-LN Attention Heads (M_OV, Partial RoPE, Biases)"]
        FFN["TARGET · 120–384 Exact-GELU FFN Neurons (W, A, b) Across 6–24 Layers"]
        FLN["TARGET · Unknown Signed Final LayerNorm (gamma_f, beta_f) & 24L Residual Scaling"]
        WALL["LIMIT · O(L^2) 24L Residual Bias Shortcut Wall & Irreducible FP32 Floor"]
    end

    subgraph REC["3. Deep Native-FP32 Extraction Pipeline (Offline Pure-NumPy FP64)"]
        OUT(["Returned Final Residual / Final-LN Output in Native fp32"])
        S1("1. Dynamic Harmonic LR-OV & First-Order R1SP (2.09–2.18 q/param)")
        S2("2. Zero-4D-Tensor Streaming Parallel BLAS-LSQR (100% Raw Argmin Order)")
        S3("3. Three-Pillar Deep Polishing: Cumulative Bias S_l + GH GN-S + Pre-Lock")
    end

    X --> ATTN --> FFN --> FLN --> OUT --> S1 --> S2 --> S3
    FLN -. "O(L^2) cross-layer bias coupling broken by S_l + GH GN-S" .-> WALL

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,S1,S2,S3 known
    class ATTN,FFN,FLN target
    class OUT obs
    class WALL barrier
```

> **Legend:** **Blue** = Continuous `float32` probes, architecture priors, and pure-NumPy `FP64` solver · **Red** = Full 6–24-layer parallel attention, exact-GELU FFN, and unknown signed Final LN targets · **Amber** = Returned native `float32` hidden representation · **Pink (dashed)** = 24-layer residual bias coupling wall and irreducible `FP32` canonical rounding floor.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Moving Pythia style parallel residual blocks from `binary128` `6L` to **native `FP32` `24L`** encounters three obstacles: finite-difference noise explosion under 23-bit rounding, memory blow-up of dense 4D layer-ordering tensors, and an $O(L^2)$ deep residual bias shortcut wall where perturbations in cumulative biases cancel across layers and stall standard optimization. Three algorithmic pillars overcome these:
- **First-order $r=1$ R1SP & dynamic quadratic harmonic LR-OV:** Replaces noisy high-order finite differences with low-order tangent chords and exact `float32` Sun `fdlibm` `erff` ($\le 1$ ULP), cutting per-parameter query complexity by `~27×` down to **`2.09–2.18` queries per parameter** at `24L`.
- **Zero-4D-tensor streaming parallel BLAS-LSQR:** Exploits the parallel residual decomposition $X_\ell = X_{\ell-1} + A_\ell + F_\ell$ to assign all heads and FFN neurons to layers without materializing a dense 4D interaction tensor, achieving `100%` raw `argmin` ordering across all `24` layers.
- **Three-pillar deep polishing:** Reparameterizes layer biases into the cumulative bias basis $S_\ell = \sum_{j \le \ell} c_j$, preconditions with strictly positive Girard–Hutchinson diagonal Gauss–Newton (`GN-S`), and runs zero-extra-query multi-token bias pre-locking with uniform Kish weighting. This breaks the 24-layer bias curvature wall, cutting bias error by `12×` and reaching `1.30×` the irreducible `FP32` canonical rounding floor.

### Algorithmic Workflow

1. **Stage 0 — Unknown Final LN Extraction:** When Final LayerNorm is present, recover signed $(\gamma_f, \beta_f)$ directly from spherical norm-invariance probes (`3.32e-7` in `FP32`, `≤ 5.33e-15` in `FP64`).
2. **Stage 1 — Attention & FFN Extraction:** Recover all `H` signed attention heads (`M_OV`, Partial RoPE factors) via dynamic harmonic LR-OV and all `m` exact-GELU FFN neurons via non-gated first-order R1SP.
3. **Stage 2 — Zero-4D Parallel Ordering:** Run matrix-free streaming BLAS-LSQR to assign every head and FFN neuron across all `6–24` layers (`100%` raw `argmin` accuracy).
4. **Stage 3 — Three-Pillar Matrix-Free Polishing:** Apply cumulative-bias `S_ℓ` reparameterization, `GN-S` preconditioning, and multi-token bias pre-locking to lock full-model accuracy.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | `6L` Native `FP64` & `FP32` | `12L / 16L / 24L` Native `FP32` |
| :--- | :---: | :---: |
| **Targets & Held-Out Coverage** | `95+` targets incl. `seed143`, zero-gap, $H=15>d=12$, Final LN | `26/26` deep targets (`22` main + `4` blind), `2,808/2,808` held-out sequences |
| **24L Query Budget (`158.3k` Params)** | `~120×` faster than prior `binary128` (`-42.1%` queries in `FP64`) | **`329.9k–344.9k`** queries (**`2.09–2.18` q/param**) |
| **Live Online `float32` Assertions** | `554,754` (`6L FP32`, `0` errors) | **`23,952,251`** (`12L–24L FP32`, `0` errors) |
| **Precision & Leakage Checks** | Pure `float32` `erff ≤ 1 ULP`, zero SciPy, zero leakage | Same (`0` AST violations, `17/17` traps, pure NumPy `FP64` offline) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Target Depth & Precision (`Pythia style`, Random Weights) | Model Size | Ordering & Structure | Quantitative Recovery Results |
| :--- | :---: | :---: | :--- |
| **`6L` Pure `FP64 / FP64` (`depth6 × 5` incl. `seed143`)** | `d=20, H=12, m=120` (`15.6k`) | `100%` heads, FFN & Final LN | `max_param = 3.70e-8–6.29e-8` (beats prior `binary128` `8.28e-8`); Final LN `≤ 5.33e-15` |
| **`6L` Native `FP32 / FP64` (`depth6`, $B=2/3$, `FLN × 9`)** | `d=12–20`, up to `H=15>d=12` | `100%` single-shot pass (`19/19`) | `H = 1.73–2.13e-4`, `F = 2.11–3.03e-4`, unseen `rand = 3.60–6.95e-5` |
| **`12L` Native `FP32` (`Pythia-160M` Depth, `12/12` Pass)** | `d=40, H=24, m=288` (`57.6k`) | `100%` raw `argmin` (`288` heads, `3,456` FFN) | `1,248/1,248` held-out pass (`5.68M` live `float32` assertions) |
| **`16L` & `24L` Native `FP32` (`Pythia-1.4B` Depth, `14/14` Pass)** | `16L`: `79.5k`; `24L`: `d=64, H=48, m=384` (`158.3k`, `+Final LN`) | `100%` raw `argmin` (`624` heads, `4,992` FFN) | `24L` `1/√(2L)`-scaled unseen **`1.11e-4–2.10e-4`** (`1.30–1.31×` irreducible `FP32` floor); `H = 1.0–2.0e-4`, `F = 7.4e-4–1.1e-3`, `Final LN = 3.32e-7`; bias error cut `12×` |
| **`32L / 48L` Native `FP32` Front-End Probes** | `263k / 551k` params (`Pythia-12B+` depth) | Dynamic range verified | `G_0 = 3.6–5.9e-5`, `Final LN = 3.8e-7`, `DG_1 = 4.8–8.6e-3` (no `FP32` overflow wall) |

> **Scope & Honest Boundaries:** All models here use scaled-down widths (`d = 20–64`) and random synthetic weights to isolate depth scaling up to 24–48 layers. Full-width extraction of real pretrained checkpoints is covered in `LP01` (`Pythia-14M` in `FP32`), `LP02` (`Pythia-70M` in `FP64`), and `LP05` (`Pythia-14M` via 50k logits).

## 5. Verification & Source Code Links

- **Independent Verification:** Passed independent AST/precision auditing, zero-leakage checks, and unseen-seed verification across all `6L–24L` regimes (`2,808/2,808` held-out sequences including `216` long sequences, zero failures).
- **Bundled Source Code (`code/`):** [`code/experiments/pythia/pythia_deep24l_fp32_e2e/`](../code/experiments/pythia/pythia_deep24l_fp32_e2e/) ([`run_deep24l_benchmark.py`](../code/experiments/pythia/pythia_deep24l_fp32_e2e/run_deep24l_benchmark.py), [`stage4_matrixfree_polish_fp32.py`](../code/experiments/pythia/pythia_deep24l_fp32_e2e/stage4_matrixfree_polish_fp32.py), [`test_compliance_audit.py`](../code/experiments/pythia/pythia_deep24l_fp32_e2e/test_compliance_audit.py)) · [`code/experiments/pythia/pythia_6l_fp64_e2e/`](../code/experiments/pythia/pythia_6l_fp64_e2e/) ([`run_pythia_6l_fp64_benchmark.py`](../code/experiments/pythia/pythia_6l_fp64_e2e/run_pythia_6l_fp64_benchmark.py)) · [`shared_tools/`](../code/shared_tools/).
