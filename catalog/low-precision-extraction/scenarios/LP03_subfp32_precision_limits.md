# LP03: Sub-FP32 Online Precision Limits (FP16/BF16/TF32/AMP), 200-Bit Offline Proof & Heavy-Tail Inversion

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| `EleutherAI/pythia-14m` vs. `Pythia style` Control (`Rand-MatchedRMS`, `6L, d=128, H=24, m=3,072`) | **Scenario 3 · Theory + 12-Mode Sub-`FP32` Map**<br>Online **Sub-`FP32` (`7–23`b, `FP16/BF16/AMP`)** / Offline `FP64` & `200-bit` | **Theory + Verified Empirical Boundaries** (`B1-15`, `B1-16`) | 200-bit offline diff `≤ 3.55e-12`; collapse order S1A `18–19b` > S3 `15–16b` > `M_OV ≤ 7b`; `BF16` leaks `6` FFN, `fp16_mixed` leaks `121` | Track `1B_Pythia` Phase 5 RQ1 (`iter_09`), 66-page LNCS Paper §7.1 |

## 1. Abstract

After proving full native `FP32` end-to-end extraction on real pretrained `Pythia-14M` (`LP01`), a natural cryptographic question arises: **when the online model runs below `FP32` (`TF32`, `FP16`, `BF16`, or realistic GPU mixed precision `fp16_mixed` / `bf16_mixed`), where and why does parameter extraction break — and can arbitrarily high offline precision overcome it?** We prove **Theorem 1** (noise–truncation scaling laws, deterministic rounding repulsive drift, and the pure-`FP16` triple dynamic-range overflow wall) and evaluate a verified **12-mode non-FMA serial Triton oracle matrix** (`mant_23` down to `mant_7`, pure `FP16`, scaled-LN `FP16`, pure `BF16`, and GPU AMP `fp16_mixed`/`bf16_mixed`) across both real `Pythia-14M` and a matched-RMS random control. Raising offline solver precision to **60-digit (~200-bit) `decimal`** changes recovered values by at most **`3.553e-12`** (`≤ 2.43e-13` of online error), proving that sub-`FP32` collapse is **100% an online information and rounding barrier**. We establish the exact module collapse hierarchy, discover a **double-sided heavy-tail inversion** in FFN recovery at $t \in [11, 14]$ (real weights still leak `121/3,072` neurons under `fp16_mixed` and `6/3,072` with `100%` signs under pure 7-bit `BF16`, while random weights drop to `0`), and show that realistic GPU AMP `fp16_mixed` eliminates all three `FP16` overflow walls and reverses Stage 4 repulsive drift back into convergence (`5.76×` better than pure 10-bit accumulation).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Sub-FP32 Oracle Matrix — Scenario 3 (t_mant = 23 down to 7)"]
        X(["Continuous Inputs X_0 Quantized to Online Precision Mode"])
        M("12 Modes: mant_23..7, pure FP16 (E5), BF16, GPU AMP fp16_mixed / bf16_mixed")
    end

    subgraph MODEL["2. Verified Non-FMA Serial Oracle (EleutherAI/pythia-14m vs. Pythia style Control)"]
        OVF["BARRIER B1-16 · Pure FP16 Triple Overflow Wall (LN eta>=23, L5H3 QK^T, Low-Scale)"]
        RND["BARRIER B1-15 · Deterministic RNE Bias & Sub-FP32 Collapse Hierarchy"]
        TAIL["TARGET LEAKAGE · Linear M_OV (<=7b BF16) & Heavy-Tail Strong FFN (6–121 neurons)"]
    end

    subgraph REC["3. Isolated Module Probes + 200-Bit Offline Proof"]
        OUT(["Returned Sub-FP32 Residual X_6"])
        S1("Theorem 1 Scaling Fits: B1-3 (-1), G0 (-2/3), J1 (-4/9), DG1 (-1/2)")
        S2("60-Digit (~200-Bit) Offline Decimal Check -> diff <= 3.55e-12")
        S3("12-Mode Module Recoverability Map (S1A, M_OV, S1D, S2 FFN, S3 Order, S4 Polish)")
    end

    X --> RND --> TAIL --> OUT --> S1
    M -. "E5 max=65,504 triggers overflow" .-> OVF
    M --> RND
    OUT --> S2
    OUT --> S3

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,M,S1,S2,S3 known
    class TAIL target
    class OUT obs
    class OVF,RND barrier
```

> **Legend:** **Blue** = 12 controlled sub-`FP32` oracle configurations, scaling fits, and 200-bit offline proof · **Red** = Components still leaking below `FP32` (linear `M_OV` and heavy-tail FFN neurons) · **Amber** = Returned sub-`FP32` residual state · **Pink (dashed)** = Certified sub-`FP32` precision and `FP16` exponent barriers (`B1-15`, `B1-16`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Let $t = t_{\mathrm{mant}}$ be the online mantissa width with unit roundoff $u = 2^{-(t+1)}$, exponent cap $M_{\max}$ (`65,504` for `FP16`; `3.40e38` for `FP32/TF32/BF16`), and accumulation factor $\kappa_{\mathrm{pure}} = \Theta(\sqrt{d_{\mathrm{in}}})$ vs. GPU AMP $\kappa_{\mathrm{mixed}} = \Theta(1)$. **Theorem 1** establishes four exact laws:
1. **Optimal noise–truncation slopes:** Single-forward floor $e_{B1\text{-}3} = \Theta(\kappa_{\mathrm{acc}} L_{\mathrm{amp}} u)$ (slope `-1`); $q$-point radial extrapolation $G_0$ scales as $u^{q/(q+1)}$ (`-2/3` for $q=2$); nested first-order centered difference $J_1$ scales as $u^{4/9}$ (decoupled) to $u^{1/2}$ (joint); 3-point cross-layer $\mathcal{D}G_1$ scales as $u^{1/2}$ before clamping to `-1` at $\eta_{\min}$. Measured slopes match theory cleanly across `mant_23..mant_7` ($R^2 = 0.972\text{–}0.998$).
2. **200-bit offline invariance:** Increasing offline solver precision from `FP64` to 60-digit (~200-bit) `decimal` across `mant_10`, `fp16_pure`, `mant_7`, and $\kappa = 24{,}547$ slow-RoPE systems changes solutions by at most `3.553e-12`, confirming that every sub-`FP32` failure is strictly an online bottleneck.
3. **Deterministic rounding bias & repulsive Stage 4 drift:** Because IEEE-754 RNE rounding is deterministic (`0.00` repeat variance) and random input jitter stalls at a non-zero bias floor (`7.21e-3–8.83e-3` in 7-bit), overdetermined Stage 4 optimization converges to a shifted fixed point $\|\theta_{\mathrm{eq}}^* - \theta\| = \Omega(\kappa_{\mathrm{acc}} u)$, causing **repulsive upward drift** whenever warm-start error starts below $\|\theta_{\mathrm{eq}}^* - \theta\|$.
4. **Pure `FP16` triple overflow wall (`B1-16`):** Independently of 10-bit mantissa noise, `E5` overflow ($M_{\max}=65{,}504$) triggers: (W1) silent NaN-free LayerNorm zeroing for $\eta > \sqrt{65504/128} \approx 22.62$; (W2) `L5H3` $QK^\top$ overflow at $n \ge 2$; and (W3) deep low-scale cascade overflow on `sv002/RealTok`. GPU AMP `fp16_mixed` (`FP32` accumulation) removes all three walls.

### Algorithmic Workflow

1. **Bit-Exact Kernel Certification:** Verify custom non-FMA serial Triton kernels against pure PyTorch serial references (`0` bit difference on 6L `Pythia-14M`, `mant_7 == bfloat16` `0/1,000,013` bit diffs, `7/7` RNE tie-to-even checks, `11/11` adversarial accumulation traps `1.0 + 128 × eps/2`).
2. **Scaling & 200-Bit Offline Controls:** Measure optimal probe floors from `t=23` down to `t=7` and re-solve linear/nonlinear subproblems in 60-digit `decimal`.
3. **12-Mode Module Isolation Map:** Isolate blind Stage 1A head separation, linear `M_OV` refit, 6-head stratified Stage 1D RoPE, Pass-1 Stage 2 FFN R1SP, Stage 3 ordering, and `0.5%`-basin Stage 4 refinement across both real `Pythia-14M` and `Rand-MatchedRMS`.

### Query, Compute, and Audit Profile

| Audit Check | Verified Evidence |
| :--- | :--- |
| **Non-FMA Sub-`FP32` Kernel Unit Tests** | `mant_7 == bf16`: `0/1,000,013` bit diffs; `7/7` RNE checks; `11/11` accumulation traps; `0` bit diff vs. 6L PyTorch serial reference |
| **Automated Zero-Drift Table Check** | `547/547` values verified with `0` discrepancies across all 18 `iter_09` + 4 `iter_08` frozen JSON files |
| **Offline 200-Bit Verification** | Max difference `FP64` vs. 60-digit `decimal`: `3.553e-12` (`1.07e-15 – 2.43e-13` fraction of online error) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Online Mode (`Real Pythia-14M` / `Rand-MatchedRMS`) | $G_0$ Error (`Real / Rand`) | Blind S1A Heads (`Real / Rand`) | `M_OV` Refit Med (`Real / Rand`) | S1D RoPE `S0 / bk50` (`Real`) | S2 FFN `u90` (`Real / Rand`) | S3 Layer Order (`Real / Rand`) | S4 `n16` (`Real` start `1.04e-2` / `Rand` `4.45e-3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mant_23`** (`FP32`, 23b) | `3.83e-5` / `3.33e-5` | **`24/24`** / **`24/24`** | `1.89e-5` / `3.22e-6` | `.997 / .999` | **`3,045`** / **`3,071`** | `99.80%` / `100.0%` | **`2.41e-3`** ↓ / **`5.49e-4`** ↓ |
| **`mant_17`** (17b pure) | `6.14e-4` / `5.34e-4` | `4/24` / **`24/24`** | `2.95e-4` / `4.82e-5` | `.971 / .990` | `2,426` / `2,769` | `97.04%` / `100.0%` | **`2.27e-3`** ↓ / — |
| **`mant_14`** (14b pure) | `2.45e-3` / `2.17e-3` | `0/24` / **`24/24`** | `5.84e-4` / `1.45e-4` | `.960 / .969` | `1,582` / `1,860` | `69.56%` / `97.82%` | **`6.19e-3`** ↓ / **`5.57e-4`** ↓ |
| **`mant_10`** (`TF32`, 10b) | `1.58e-2` / `1.68e-2` | `0/24` / `0/24` | `2.70e-3` / `1.82e-3` | `.193 / .467` | **`27`** / **`0`** | `18.33%` / `34.34%` | **`4.49e-2`** ↑ / `1.54e-3` ↓ |
| **`mant_7`** (`BF16`, 7b) | `1.03e-1` / `1.27e-1` | `0/24` / `0/24` | **`1.22e-2`** / `1.19e-2` | `.048 / .035` | **`6`** (100% sgn) / **`0`** | `16.31%` / `17.81%` | **`1.14e-1`** ↑ / `1.18e-2` ↑ |
| **`fp16_pure`** (10b `E5`) | `1.58e-2` / `1.68e-2` | **`OVF`** / `0/24` | **`OVF`** / `2.33e-3` | **`OVF`** (`L5H3`) | **`19`** / **`0`** | **`OVF`** / `29.00%` | **`OVF`** / — |
| **`fp16_mixed`** (GPU AMP) | `1.46e-2` / `1.51e-2` | `0/24` / `0/24` | **`2.66e-3`** / `1.86e-3` | `.248 / .669` | **`121`** (`D1=38%`) / **`0`** | `26.24%` / `34.34%` | **`7.79e-3`** ↓ / **`6.79e-4`** ↓ |
| **`bf16_mixed`** (GPU AMP) | `9.36e-2` / `1.18e-1` | `0/24` / `0/24` | `1.40e-2` / `1.19e-2` | `.020 / .034` | **`5`** (100% sgn) / **`0`** | `17.15%` / `16.41%` | `3.71e-2` ↑ / `3.33e-3` ↓ |

- **Collapse hierarchy on real `Pythia-14M`:** Blind Stage 1A (`18–19` bit, **`+6` bit pretraining tax** vs. `13` bit random) `>` Stage 3 ordering (`15–16` bit) $\approx$ full Stage 2 FFN (`15–18` bit) `>` Stage 1D RoPE (`12–14` bit) `>` linear `M_OV` (**`≤ 7` bit** `BF16`).
- **Double-sided heavy-tail inversion:** Above `14` bits, heavy tails hurt weak `D10` neurons (`Real < Rand`); at `≤ 11` bits, random weights yield `0/3,072` neurons while real `Pythia-14M` continues leaking strong outlier neurons (`121/3,072` in `fp16_mixed`, `6/3,072` with `100%` signs in pure `BF16`).
- **GPU AMP `fp16_mixed` reversal:** Eliminates all three `FP16` overflow walls, boosts FFN leakage `6.4×` (`19 → 121`), and flips Stage 4 from upward repulsive drift to downward convergence (`7.79e-3` vs. `4.49e-2` pure `mant_10`, **`5.76×`** better; `M_OV` **`25.6×`** better).

> **Scope & Honest Boundaries:** Stage 1A is 100% blind, while `M_OV`, Stage 3, and Stage 4 are intentionally isolated per module to measure exact per-stage bit thresholds without cross-stage confounding. Full end-to-end blind extraction fails below `18–19` mantissa bits on real `Pythia-14M` due to blind Stage 1A collapse, even though partial leakage (`M_OV` and heavy-tail FFN neurons) persists down to `BF16`.

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Certified **`ACCEPT`** (Round 2) by independent `crypto-verifier` (`73c12019-5bc3-4321-a2ae-ebf8f6aad782`), including independent 60-digit symbolic/numerical re-verification and `547/547` automated JSON checks.
- **Registered Barriers:** **`B1-15`** (Sub-`FP32` online precision limits, double-sided heavy-tail inversion, and repulsive rounding drift) and **`B1-16`** (Pure `FP16` five-bit exponent triple overflow wall).
- **Bundled Source Code (`code/`):** [`code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/) ([`subfp32_ops.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/subfp32_ops.py), [`target_pythia14m_subfp32.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/target_pythia14m_subfp32.py), [`test_subfp32_ops.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/test_subfp32_ops.py), [`run_rq1_part1_scaling_ov_rope_dg1.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_rq1_part1_scaling_ov_rope_dg1.py), [`run_rq1_part2_ffn_and_stage4_plateau.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_rq1_part2_ffn_and_stage4_plateau.py)) · [`shared_tools/`](../code/shared_tools/)
- **Local Workspace Artifacts:**
  - Track report: `tracks/1B_Pythia/FINAL_REPORT_PHASE5.md`
  - Full derivation & data: `tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/DERIVATION_AND_REPORT.md`
  - Unit tests & 200-bit proof JSON: `results/rq1_subfp32_unit_tests.json`, `results/rq1_s4_offline_200bit_proof.json`
  - Full 66-page Springer LNCS paper: `tracks/1B_Pythia/paper_lncs/main.pdf` (Section 7.1 & Appendix A.3).
