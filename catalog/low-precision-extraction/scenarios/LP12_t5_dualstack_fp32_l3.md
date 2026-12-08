# LP12: T5 Style Shared-Bias ReLU Dual-Stack Online FP64 & Native FP32 End-to-End Extraction (L3)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **`T5 style`** (`2+2 d=32/16`, `2+3 d=12`, `3+3 d=16`, Pre-RMSNorm + official exact/log shared relative-bias buckets + ReLU $m=2d$; random weights) | **Scenario 3 · Continuous Dual-Stack $(X_{\text{enc}}, Y_{\text{dec}}) \to$ Post-Final-RMSNorm Decoder State**<br>Online **`FP64` & Native `FP32`** / Offline `FP64` | **Strict `L3`** — First `Encoder–decoder` Scenario 3 complete dual-stack extraction (`38/38` targets pass) | `100%` ReLU signs; `885` official buckets aligned; `FP64` param `≤ 6.46e-12`; **`FP32` param `≤ 5.17e-6`** (survives $\kappa \le 73{,}054$), unseen `(24,26)` `≤ 4.95e-5` | Track `3A_T5` Phase 1 (`iter_01`–`iter_03`) |

## 1. Abstract

First-stage `T5` extraction required **110-digit `mpmath`**, **$10^{14}$-norm probes**, hardcoded `d=4, H=2` dimensions, and still failed on `seed1013`; meanwhile, a scaled `T5-small` (`d=32, m=64`) attempt in `FP64` failed all three Encoder ReLU sign-recovery routes (`≤ 73.44%`), suffered a causal bucket bug, and leaked ground truth. This work delivers **`CryptExtractNN`'s first `Encoder–decoder` Scenario 3 full dual-stack recovery** across **three consecutive certified milestones** (`iter_01` `FP64` `L2`, `iter_02` `FP64` `L3`, and `iter_03` **online native `FP32` `L3`**), passing **`38/38` targets** (`24` frozen + `4` extreme ill-conditioned stress tests up to $\kappa(B_{\text{enc}}[0]) = 73{,}054$ + `10` blind verifier seeds, zero ground-truth leakage). Projective tail-Jacobian elimination (`P-15`, `P-31`) cuts radial RMSNorm conditioning from `~10^7` to `O(1)`, solving **100% of Encoder and Decoder ReLU signs**; inversion-free truncated-whitening joint pencils (`P-21`, `P-32`) align all **`885` official exact + logarithmic shared relative-bias buckets** even under $\kappa > 73{,}000$; and single-query memory orthogonal-continuation Jenrich (`P-23`, `P-33`) splits Cross-Attention heads, achieving worst canonical parameter errors of **`1.46–6.46e-12` (`FP64`)** and **`2.54–5.17e-6` (native `FP32`)** with sub-ULP Stage E residuals (`8.48e-8–1.03e-7`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 3 (Online FP64 & Native FP32)"]
        X(["Continuous Dual-Stack Inputs (X_enc, Y_dec), quantized to fp64 or fp32"])
        K("Known: Official T5 Dual-Stack (Pre-RMSNorm eps=1e-6, Exact+Log Shared Buckets, ReLU)")
    end

    subgraph MODEL["2. Target T5 Style Dual-Stack (2+2 / 2+3 / 3+3, Official Shared Buckets)"]
        ENC["TARGET · Encoder Stack (Bidir Self-Attn + Shared Buckets + Overcomplete ReLU)"]
        CROSS["TARGET · Cross-Attention Stack (Multi-Head Coupling Encoder -> Decoder)"]
        DEC["TARGET · Decoder Stack (Causal Self-Attn + Shared Buckets + ReLU + Final RMSNorm)"]
        COND["BARRIER · Final-RMSNorm 10^7 Radial Mode & Extreme Ill-Conditioning kappa <= 73,054"]
    end

    subgraph REC["3. Five-Stage Inversion-Free Dual-Stack Pipeline (P-15..P-17, P-21..P-24, P-31..P-33)"]
        OUT(["Returned Post-Final-RMSNorm Decoder Hidden State"])
        SA("A. Quantized Tangent Field S_tan + Rank-(d-1) Projective Sign Elimination -> 100% ReLU")
        SB("B/D. Truncated-Whitening Joint Pencil Split + 3-Token Mixed QK -> Self-Attn & 885 Buckets")
        SC("C. Single-Query Memory + (2d+1)-Dir Orthogonal Jenrich -> Cross-Attention Heads")
        SE("E. QR-Compressed Readout + Preconditioned Analytical Multi-Token LSMR-GN (<1 ULP)")
    end

    X --> ENC --> CROSS --> DEC --> OUT --> SA --> SB --> SC --> SE
    DEC -. "Inversion-free S_tan & rank-(d-1) projection" .-> COND
    ENC -. "Truncated right-whitened joint pencil avoids B_l^-1" .-> COND

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,SA,SB,SC,SE known
    class ENC,CROSS,DEC target
    class OUT obs
    class COND barrier
```

> **Legend:** **Blue** = Dual-stack continuous queries and 5-stage inversion-free solver · **Red** = Complete Encoder, Cross-Attention, Decoder, and all `885` official shared relative-bias buckets · **Amber** = Returned post-Final-RMSNorm decoder state · **Pink (dashed)** = Extreme radial-mode and layer-map conditioning challenges overcome without matrix inversion.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Ten reusable dual-stack primitives (`P-15`–`P-17`, `P-21`–`P-24`, `P-31`–`P-33`) eliminate `110`-bit arithmetic and solve ReLU sign failure down to native `FP32`:
- **Inversion-free tangent field $S_{\text{tan}}(\hat{u}_q; t)$ & rank-$(d-1)$ projective sign elimination (`P-15`, `P-16`, `P-31`):** Naive Final-RMSNorm radial inversion blows up as $O(t^3\epsilon_{\text{mach}}/(d\varepsilon))$ and full midpoint Jacobians have $\kappa = 1.17\times 10^7$. Quantized-unit tangent fields cut `FP32` 4th-difference noise `119.4×`, per-scale kink tracking avoids branch mixing, and left-singular rank-$(d-1)$ projection removes the radial mode ($\kappa: 10^7 \to 1.28$), locking **100% of Encoder and Decoder ReLU signs**.
- **Inversion-free truncated-whitening joint pencil splitting (`P-21`, `P-32`):** Never inverts ill-conditioned layer linear maps $B_\ell$ (surviving $\kappa(B_{\text{enc}}[0]) = 73{,}054$, dropping `s55` `Enc Self VO` error from `293.8` to `1.86e-6`), automatically aligns head indices across layers, and recovers all exact + logarithmic shared buckets with zero extra queries.
- **3-token mixed-derivative linear QK (`P-22`) & single-query memory Cross splitting (`P-23`, `P-33`):** Probing $(z+\theta w_A, z+\phi w_B, z)$ breaks the 2-token `null(VO)` blind spot and removes $\lambda I_d$ via the $(d-r)$-fold eigenvalue cluster; single-query memory ($s_{\text{enc}} = 2\times 10^7$, strictly normal in `FP32`) + 2-step orthogonal-continuation `(2d+1)`-direction Jenrich ($\kappa(W) \le 2.75$) splits Cross-Attention heads without Richardson (`123.5×` lower `R_s4` noise).
- **QR-compressed multi-token analytical LSMR-GN (`P-24`, `P-33`):** Bypasses $\kappa\sim 10^8$ trailing RMSNorm Jacobian inversion, uses `bias_scale=8.0` preconditioning for distant log buckets, and pushes native `FP32` Stage E residuals below `1` FP32 ULP (`8.48e-8–1.03e-7`).

### Algorithmic Workflow

1. **Stage A (`n=1` Dual-Stack Chain, `P-15`–`P-17`, `P-31`):** Recover Decoder & Encoder ReLU hyperplanes, signs (`100%`), linear maps $B_\ell$, and summed Cross matrices $C_\ell$ without Final-RMSNorm inversion.
2. **Stage B (Decoder Self-Attention, `P-21`, `P-22`, `P-32`):** Split causal heads via generalized pencils, align all official causal buckets, and solve linear 3-token QK.
3. **Stage C (Cross-Attention, `P-23`, `P-33`):** Extract memory directions and split Cross-Attention heads via orthogonal-continuation Jenrich + iterative outlier pruning.
4. **Stage D (Encoder Self-Attention, `P-21`, `P-32`):** Split bidirectional heads via truncated right-whitened joint pencils (robust to $\kappa > 73{,}000$), align all bidirectional buckets, and solve Encoder QK.
5. **Stage E (Multi-Token Joint Polishing, `P-24`, `P-33`):** Run bit-consistent `FP32`-input analytical JVP/VJP LSMR-GN across multi-length pairs up to `(24, 26)`.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | `iter_02` (Online `FP64` / Offline `FP64`) | `iter_03` (Online **Native `FP32`** / Offline `FP64`) |
| :--- | :---: | :---: |
| **Max Probe Norm `(X_e, Y_d)`** | `(8.0e4, 2.0e5)` (down from `1e14`) | `(2.0e7, 1.0e5)` (strictly normal `FP32`, `0` overflow/subnormals) |
| **Queries / Wall Time per Run (`iter_03`)** | Multi-token stages only `1.17%–2.11%` of queries | `2+2`: `4.75–5.02M` (`9–10 min`); `2+3`: `3.73–3.95M` (`7 min`); `3+3`: `12.0–12.3M` (`21–22 min`) |
| **Live Online Assertions & Traps** | AST + runtime `float64` + `4/4` guards | **`4.18M–31.08M`** `StrictDtypeAuditor(fp32)` ops/run, `17/17 + 16/16` traps, `32-bit BLAS = True`, `0` SciPy |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Dual-Stack Suite $(L_e{+}L_d, d, H, r, m, B, D_{\max})$ | `iter_02` (`FP64 / FP64` L3)<br>Worst Param / Unseen `(24,26)` | `iter_03` (**Native `FP32 / FP64` L3**)<br>Worst Param / Unseen FP32 Copy `max_abs` / Stage E |
| :--- | :---: | :---: |
| **Suite A:** `2+2, 16, 4, 4, 32, 16, 16` (`s7, s13, s29`) | `1.46–3.02e-12` / `1.01–2.47e-11` | **`3.42–4.99e-6`** / **`1.01–1.54e-5`** / `8.52–9.06e-8` |
| **Suite B (Asym):** `2+3, 12, 3, 4, 24, 12, 16` (`s42, s77, s101`) | `2.55–3.18e-12` / `9.40–1.94e-11` | **`2.64–3.23e-6`** / **`5.62–1.28e-5`** / `9.48–9.95e-8` |
| **Suite C (Deep `3+3`):** `3+3, 16, 4, 4, 32, 16, 16` (`192` ReLU) | `3.94–6.46e-12` / `6.98–2.52e-11` | **`4.08–5.17e-6`** / **`7.45–8.82e-6`** / `9.10–9.65e-8` |
| **High-$\kappa$ Stress Tests (`s55` $\kappa=46.6\text{k}$, `s77` $\kappa=73.1\text{k}$, `s81`, `s202`)** | `asym s202`: `1.27e-12` / `9.19e-12` | **`2.54–5.07e-6`** / **`5.78e-6 – 4.95e-5`** (`max_rel ≤ 1.75e-6`) |
| **Verifier Blind Seeds (`s88` asym + `s94` $\kappa=18.9\text{k}$)** | `2+2 d=8`: `6.60e-13` / `8.03e-12` | **`3.77–4.69e-6`** / **`6.74e-6 – 1.04e-5`** (`Stage E 9.07e-8`) |
| **Controlled FP32 Failure Contrasts (vs. `iter_02` Probes on `FP32` Oracle)** | `iter_02` probes fail `16%–71%` on `FP32` | **`59.4× – 1,928×` denoising gain** (`S_tan 119.4×`, `2-tok FD 1,928×`, `3-tok 59.4×`, `R_s4 123.5×`) |

> **Scope & Honest Boundaries:** Evaluated on scaled-down synthetic dual-stack models (`d ≤ 32`, `L_e + L_d ≤ 6`) under continuous Scenario 3 access. The Cross-Attention single-query memory norm $s_{\text{enc}} = 2\times 10^7$ stays cleanly inside `FP32` normal range (`max 3.4e38`) but would overflow `FP16` (`max 65,504`).

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Three consecutive independent `crypto-verifier` **`ACCEPT`** verdicts (`iter_01`: `818f0ec8...`, `iter_02`: `13da1d87...`, `iter_03`: `2e691008...`), `38/38` targets passed with bit-exact `0-diff` verifier replays.
- **Registered Primitives:** **`P-15`–`P-17`, `P-21`–`P-24`, `P-31`–`P-33`**.
- **Bundled Source Code (`code/`):** [`code/tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/`](../code/tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/) ([`t5_fp32_online_model.py`](../code/tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/t5_fp32_online_model.py), [`recovery_n1_fp32.py`](../code/tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/recovery_n1_fp32.py), [`recovery_l3_fp32.py`](../code/tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/recovery_l3_fp32.py), [`run_iter03.py`](../code/tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/run_iter03.py)) · [`code/tracks/3A_T5/iter_02_fp64_l3_multitoken_end2end/`](../code/tracks/3A_T5/iter_02_fp64_l3_multitoken_end2end/) · [`shared_tools/`](../code/shared_tools/)
- **Local Workspace Artifacts:** `tracks/3A_T5/FINAL_REPORT.md`, `tracks/3A_T5/iter_01`–`iter_03/`.
