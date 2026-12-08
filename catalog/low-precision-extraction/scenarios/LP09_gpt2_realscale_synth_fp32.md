# LP09: Full-Scale GPT-2 Style (124M & 355M) 50k-Logit Native FP32 Head & OV/QK Recovery (L1/L2)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **`GPT-2 style`** (`12L/768` **`124.44M`**, `H=144` & `24L/1024` **`354.82M`**, `H=384`; `V=50,257`, random weights) | **Scenario 2 · Continuous Input + Official 50,257-Dim Raw Logits**<br>Online **Native `FP32`** / Offline `FP64` (1 CPU core) | **`L1 / L1+ / L2`** — Full-scale output head, APE, complete `144/384` head separation, `144`-head OV/QK & BBP boundary (**not `L3`**) | `124M`: **`144/144`** full rank-64 OV/QK (**`53.43%` DOF**, `cos_min 0.99986`); `355M`: **`384/384`** heads + `1,023` APE (`3.1 min`) | Track `1A_GPT2` Phase 2 R1 (`iter_03`) |

## 1. Abstract

Before tackling real pretrained `GPT-2` weights (`LP08`, `LP07`), this milestone breaks the high-dimension, high-head-count barrier at **exact production sizes (`124.44M` `GPT-2 Small` and `354.82M` `GPT-2 Medium`, `V = 50,257`)** under **online native IEEE-754 `FP32`** on a single CPU core. At $H \in \{144, 384\}$, second-order Hessian attention splitting (`SA-HSI`) doubles rank and collapses (`SV_gap = 1.01–1.52×`). By introducing **First-Order Fixed-Chord Rank-1 Subspace Pursuit (`FC-R1SP`, `P-49`)**, exact $\Delta\tilde{p}_1$ drift cancellation, closed-form SMW 16-query APE extraction, and $U_\perp$-annihilated row-whitened Khatri-Rao Block-CG + streaming Schur-CG (`P-50`), a single CPU core separates **100% of all `144/144` heads on `GPT-2 Small` in `13.9 s`** and **100% of all `384/384` heads on `GPT-2 Medium` in `3.1 min`** (`100%` signs across all seeds). On flagship `GPT-2 Small` (`26.05 min`), it recovers full **`144 × (767×767)` rank-64 OV (`cos_min = 0.99986`) and QK (`cos_med = 0.9924`)**, covering **`66,486,273` canonical DOF (`53.43%`)**. On FFN recovery, mid-width `12L/24L` models reach `100%` full-dimension recovery while full-size `M = 36,864` maps the **BBP phase-transition wall (`B1-11`)**.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 2 (Local 1-Core CPU, Native FP32)"]
        X(["Continuous Sequences X_0 in R^(B×n×768 or 1024), quantized to fp32"])
        K("Known: Official GPT-2 Small (124.4M) & Medium (354.8M), V=50,257")
    end

    subgraph MODEL["2. Target Full-Scale GPT-2 Style (124M & 355M, Random Weights, 50k Logits)"]
        HEAD["TARGET · Tied 50,257-Dim Output Head + Full 1,023 Learnable APE"]
        ATTN["TARGET · All 144 (Small) / 384 (Medium) Heads + Full 144-Head Rank-64 OV/QK"]
        FFN["TARGET · 100% Mid-Width FFN (384/576) + Global M_OV^sum & L_FFN_tf (36.8k)"]
        BBP["BARRIER B1-11 · 2nd-Order Hessian Collapse & 36,864 Bulk-FFN BBP Wall"]
    end

    subgraph REC["3. Scalable First-Order & Factorized Pipeline (P-49..P-51)"]
        OUT(["Returned 50,257-Dim Raw Logits in Native fp32"])
        S1("1. SMW 16-Query Full 1,023 APE + Output Head (W_head <= 4.1e-7)")
        S2("2. First-Order Fixed-Chord FC-R1SP + Delta-p1 Subtraction (13.7x fewer q)")
        S3("3. U_perp-Annihilated Row-Whitened KR Block-CG + Schur-CG + 2-Pass QK")
        S4("4. Constant 2-Token M_OV^sum Stripping + BBP Outlier Threshold Scan")
    end

    X --> ATTN --> FFN --> HEAD --> OUT --> S1 --> S2 --> S3 --> S4
    FFN -. "0/16 at 1x/25x -> 16/16 at 80x boost" .-> BBP

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,S1,S2,S3,S4 known
    class HEAD,ATTN,FFN target
    class OUT obs
    class BBP barrier
```

> **Legend:** **Blue** = Single-core `float32` queries and scalable first-order solver · **Red** = Full-size output head, APE, `144/384` attention heads, full OV/QK, and mid-width/global FFN targets · **Amber** = Official 50,257-dim raw `float32` logits · **Pink (dashed)** = Second-order collapse and bulk-FFN BBP continuum wall (`B1-11`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Scaling GPT-2 extraction from `d=24` (`LP10`) to `d=768/1024` (`H=144/384`) breaks quadratic-complexity second-order solvers. Three scalable native-`FP32` primitives (`P-49`–`P-51`) restore polynomial tractability:
- **First-order fixed-chord `FC-R1SP` (`P-49`):** Taking first-order chord differences along a constant probe width $k_{\text{probe}}=8$ avoids `2H` rank doubling, cuts queries by **`13.69×`**, boosts SNR by **`8.23×`**, and subtracts $J_y \Delta\tilde{p}_1$ exactly (removing a `2.29e+12` APE-induced explosion) to lock `100%` signs. Closed-form Sherman–Morrison–Woodbury (SMW) recovers all `1,023` APE vectors in `16` queries.
- **$U_\perp$-annihilated OV & row-whitened Khatri-Rao Block-CG (`P-50`):** Orthogonal projection $U_\perp$ identically kills $Q/K$ derivative leakage; row whitening cuts Khatri-Rao conditioning by **`64.65× / 211.5×`** down to `1.000`; centered $(P-\frac{1}{2})$ streaming Schur-CG completes the missing 64th row; and 2-pass factorized QK recovers full `767×767` QK matrices.
- **Zero-splitting $M_{\text{OV}}^{\text{sum}}$ stripping (`P-51`):** Using $\pi_h(y, y) \equiv \frac{1}{2}$ on constant 2-token sequences measures full-width $M_{\text{OV}}^{\text{sum}}$ in `5.85 s` (`1.23–1.31e-3`) without splitting any head, enabling `100%` mid-width FFN recovery (`384/576` neurons) and black-box `L_FFN_tf` isolation at `M=36,864`.

### Algorithmic Workflow

1. **Block 1 (`P-49`):** Extract `W_head`, `b_head`, Final-LN $(\gamma, \beta)$, and all `1,023` APE positions via `16`-query SMW.
2. **Block 2 (`P-49`, `P-50`):** Run `FC-R1SP` for `100%` signed head-pool separation (`144` or `384` heads), followed by rank-63 `M_sub` extraction, streaming Schur-CG 64th-row completion, and 2-pass factorized QK.
3. **Block 3 (`P-51`):** Strip $M_{\text{OV}}^{\text{sum}}$ via 2-token constant sequences; run full-dimension FFN `R1SP` + zero-query `J_ST` LSQR on mid-width `12L/24L` models and BBP phase-transition tests on full-width `M=36,864`.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Verified Value (`iter_03`) |
| :--- | :--- |
| **Compute Envelope** | Single CPU core; entire `24`-run benchmark `55.83 min` (Suite A flagship `s2026`: `26.05 min`; Suite B `355M`: `~3.1 min`/seed) |
| **Live Online `float32` Assertions** | **`20,603,920`** non-overlapping runtime `np.float32` assertions (`0` errors) |
| **Compliance & Parity** | `0` AST violations, `ISOLATED_OK 142`, `17/17 + 5/5` traps, full-size `(128,768)@(768,2304)` 32-bit BLAS confirmed, `.safetensors` `0.0` diff |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Suite & Target Architecture (Online Native `FP32` / Offline `FP64`) | Evidence Grade | Quantitative Results (`24/24` Frozen + `5/5` Unseen Verifier Seeds) |
| :--- | :---: | :--- |
| **Suite A · `GPT-2 Small` (`12L, d=768, H=144, M=36,864, 124.44M`, 4 seeds)** | `L1+ / L2` | `W_head 3.56–3.60e-7`, `1,023` APE `1.10–2.29e-4` (`16`q); `4/4` **`144/144`** signed heads (`13.9 s`); flagship `s2026` full `144×(767×767)` OV (`M_full med 1.62e-2`, `cos_min 0.99986`) + QK (`A_full cos_med 0.9924`), **`66.49M` DOF (`53.43%`)** |
| **Suite B · `GPT-2 Medium` (`24L, d=1024, H=384, M=98,304, 354.82M`, 3 seeds)** | `L1+ / L2` | `W_head 4.13–4.14e-7`, 24L `1,023` APE `1.22–1.34e-4`, `3/3` **`384/384 (100%)`** signed heads (`~3.1 min`/seed) |
| **Suite C1 · Mid-Width FFN (`12L d=128 M=384` & `24L d=192 M=576`, 6 seeds)** | `L2` FFN | **`384/384` & `576/576` (`100%`)** full-dim neurons & signs (`W_full med 1.87–1.91e-2`, `A_full 1.70–1.74e-2`) |
| **Suite C2 · Full-Width FFN (`12L d=768 M=36,864`, 7 runs)** | `L1` + BBP | Black-box `M_OV^sum 1.23–1.31e-3`, `L_FFN_tf 4.24–5.74e-2`; BBP transition: `1× / 25×` → `0/16`, `boost=80×` → `3/3` **`16/16 > 0.98 cos`** |
| **Suite D · Controlled Ablations (`D1–D4`)** | `4/4 PASS` | `D1` harmonic collapse `12.75×`; `D2` `FC-R1SP` `13.69×` fewer q / `8.23×` SNR; `D3` row whitening `64.7×/211.5×`; `D4` $\Delta\tilde{p}_1$ kills `2.29e12` blow-up |

> **Scope & Honest Boundaries:** Uses synthetic random weights (see `LP08` and `LP07` for real pretrained `openai-community/gpt2`). Does not perform cross-layer head ordering or individual recovery of bulk `36,864` FFN neurons (`B1-11`), and is strictly graded `L1/L1+/L2`.

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Certified **`ACCEPT`** (Round 2) by independent `crypto-verifier` (`3a55267b-0558-4c2c-a2bf-006aaecdda89`), with `5/5` live unseen-seed re-runs and full-size 32-bit BLAS confirmation.
- **Registered Primitives & Barriers:** Primitives **`P-49`–`P-51`**; Barrier **`B1-11`**.
- **Bundled Source Code (`code/`):** [`code/tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/`](../code/tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/) ([`model_realscale_fp32.py`](../code/tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/model_realscale_fp32.py), [`block2_attention_fcr1sp_fp32.py`](../code/tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/block2_attention_fcr1sp_fp32.py), [`run_iter03_benchmark.py`](../code/tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/run_iter03_benchmark.py), [`test_iter03_audit.py`](../code/tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/test_iter03_audit.py)) · [`shared_tools/`](../code/shared_tools/)
- **Local Workspace Artifacts:** `tracks/1A_GPT2/FINAL_REPORT_PHASE2.md`, `tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/DERIVATION_AND_REPORT.md`, `VERIFIER_REVIEW_R2.md`.
