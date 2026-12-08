# LP03: Sub-FP32 Limits of Full and Partial Parameter Recovery (FP16/BF16/TF32/AMP) & 200-Bit Offline Proof

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope | Headline Metric | Accompanying Source |
| :--- | :--- | :--- | :--- | :--- |
| `Pythia style` / `EleutherAI/pythia-14m` (matched-RMS random control vs. real weights, `6L, d=128, H=24, m=3,072`) | **Scenario 3 · Theory + 12-Mode Sub-`FP32` Map**<br>Online **Sub-`FP32` (`7–23`b, `FP16/BF16/AMP`)** / Offline `FP64` & `200-bit` | **Theoretical & Empirical Precision Boundary** (full recovery cutoff vs. partial leakage down to `BF16`) | 200-bit offline diff `≤ 3.55e-12`; collapse order blind head split `18–19b` > layer order `15–16b` > `M_OV ≤ 7b`; `BF16` leaks `6` FFN, `fp16_mixed` leaks `121` | [`code/experiments/pythia/pythia14m_subfp32_and_rope_limits/`](../code/experiments/pythia/pythia14m_subfp32_and_rope_limits/) |

## 1. Abstract

After proving full native `FP32` end-to-end extraction on real pretrained `EleutherAI/pythia-14m` (`LP01`), a natural cryptographic question arises: **when the online model runs below `FP32` (`TF32`, `FP16`, `BF16`, or realistic GPU mixed precision `fp16_mixed` / `bf16_mixed`), where and why does parameter extraction break — and can arbitrarily high offline precision overcome it?** We prove **Theorem 1** (noise–truncation scaling laws, deterministic rounding repulsive drift, and the pure-`FP16` triple dynamic-range overflow wall) and evaluate a verified **12-mode non-FMA serial Triton oracle matrix** (`mant_23` down to `mant_7`, pure `FP16`, scaled-LN `FP16`, pure `BF16`, and GPU AMP `fp16_mixed`/`bf16_mixed`) across both real `EleutherAI/pythia-14m` and a matched-RMS `Pythia style` random control. Raising offline solver precision to **60-digit (~200-bit) `decimal`** changes recovered values by at most **`3.553e-12`** (`≤ 2.43e-13` of online error), proving that sub-`FP32` collapse is **100% an online information and rounding barrier**. We establish the exact module collapse hierarchy, discover a **double-sided heavy-tail inversion** in FFN recovery at $t \in [11, 14]$ (real weights still leak `121/3,072` neurons under `fp16_mixed` and `6/3,072` with `100%` signs under pure 7-bit `BF16`, while random weights drop to `0`), and show that realistic GPU AMP `fp16_mixed` eliminates all three `FP16` overflow walls and reverses joint-polishing repulsive drift back into convergence (`5.76×` better than pure 10-bit accumulation).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Sub-FP32 Oracle Matrix — Scenario 3 (t_mant = 23 down to 7)"]
        X(["Continuous Inputs X_0 Quantized to Online Precision Mode"])
        M("12 Modes: mant_23..7, pure FP16 (E5), BF16, GPU AMP fp16_mixed / bf16_mixed")
    end

    subgraph MODEL["2. Verified Non-FMA Serial Oracle (EleutherAI/pythia-14m vs. Pythia style Control)"]
        OVF["LIMIT · Pure FP16 Triple Overflow Wall (LN eta>=23, L5H3 QK^T, Low-Scale)"]
        RND["LIMIT · Deterministic RNE Bias & Sub-FP32 Collapse Hierarchy"]
        TAIL["TARGET LEAKAGE · Linear M_OV (<=7b BF16) & Heavy-Tail Strong FFN (6–121 neurons)"]
    end

    subgraph REC["3. Isolated Module Probes + 200-Bit Offline Proof"]
        OUT(["Returned Sub-FP32 Residual X_6"])
        A1("Theorem 1 Scaling Fits: Single-Fwd (-1), G0 (-2/3), J1 (-4/9), DG1 (-1/2)")
        A2("60-Digit (~200-Bit) Offline Decimal Check -> diff <= 3.55e-12")
        A3("12-Mode Module Map (Head Split, M_OV, RoPE, FFN, Layer Order, Joint Polish)")
    end

    X --> RND --> TAIL --> OUT --> A1
    M -. "E5 max=65,504 triggers overflow" .-> OVF
    M --> RND
    OUT --> A2
    OUT --> A3

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,M,A1,A2,A3 known
    class TAIL target
    class OUT obs
    class OVF,RND barrier
```

> **Legend:** **Blue** = 12 controlled sub-`FP32` oracle configurations, scaling fits, and 200-bit offline proof · **Red** = Components still leaking below `FP32` (linear `M_OV` and heavy-tail FFN neurons) · **Amber** = Returned sub-`FP32` residual state · **Pink (dashed)** = Certified sub-`FP32` rounding and `FP16` dynamic-range barriers.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Let $t = t_{\mathrm{mant}}$ be the online mantissa width with unit roundoff $u = 2^{-(t+1)}$, exponent cap $M_{\max}$ (`65,504` for `FP16`; `3.40e38` for `FP32/TF32/BF16`), and accumulation factor $\kappa_{\mathrm{pure}} = \Theta(\sqrt{d_{\mathrm{in}}})$ vs. GPU AMP $\kappa_{\mathrm{mixed}} = \Theta(1)$. **Theorem 1** establishes four exact laws:
1. **Optimal noise–truncation slopes:** Single-forward canonical rounding floor scales as $\Theta(\kappa_{\mathrm{acc}} L_{\mathrm{amp}} u)$ (slope `-1`); $q$-point radial extrapolation $G_0$ scales as $u^{q/(q+1)}$ (`-2/3` for $q=2$); nested first-order centered difference $J_1$ scales as $u^{4/9}$ (decoupled) to $u^{1/2}$ (joint); 3-point cross-layer $\mathcal{D}G_1$ scales as $u^{1/2}$ before clamping to `-1` at $\eta_{\min}$. Measured slopes match theory cleanly across `mant_23..mant_7` ($R^2 = 0.972\text{–}0.998$).
2. **200-bit offline invariance:** Increasing offline solver precision from `FP64` to 60-digit (~200-bit) `decimal` across `mant_10`, `fp16_pure`, `mant_7`, and $\kappa = 24{,}547$ slow-RoPE systems changes solutions by at most `3.553e-12`, confirming that every sub-`FP32` failure is strictly an online bottleneck.
3. **Deterministic rounding bias & repulsive polishing drift:** Because IEEE-754 RNE rounding is deterministic (`0.00` repeat variance) and random input jitter stalls at a non-zero bias floor (`7.21e-3–8.83e-3` in 7-bit), overdetermined joint polishing converges to a shifted fixed point $\|\theta_{\mathrm{eq}}^* - \theta\| = \Omega(\kappa_{\mathrm{acc}} u)$, causing **repulsive upward drift** whenever warm-start error starts below $\|\theta_{\mathrm{eq}}^* - \theta\|$.
4. **Pure `FP16` triple overflow wall:** Independently of 10-bit mantissa noise, `E5` overflow ($M_{\max}=65{,}504$) triggers three distinct walls: (1) silent NaN-free LayerNorm zeroing for $\eta > \sqrt{65504/128} \approx 22.62$; (2) `L5H3` $QK^\top$ overflow at $n \ge 2$; and (3) deep low-scale cascade overflow on `sc=0.02` and real-token inputs. GPU AMP `fp16_mixed` (`FP32` accumulation) removes all three walls.

### Algorithmic Workflow

1. **Bit-Exact Kernel Certification:** Verify custom non-FMA serial Triton kernels against pure PyTorch serial references (`0` bit difference on 6L `Pythia-14M`, `mant_7 == bfloat16` `0/1,000,013` bit diffs, `7/7` RNE tie-to-even checks, `11/11` adversarial accumulation traps `1.0 + 128 × eps/2`).
2. **Scaling & 200-Bit Offline Controls:** Measure optimal probe floors from `t=23` down to `t=7` and re-solve linear/nonlinear subproblems in 60-digit `decimal`.
3. **12-Mode Module Isolation Map:** Isolate blind attention-head separation, linear `M_OV` refit, 6-head stratified RoPE recovery, Pass-1 FFN R1SP, layer ordering, and `0.5%`-basin joint polishing across both real `EleutherAI/pythia-14m` and the matched-RMS `Pythia style` control.

### Query, Compute, and Audit Profile

| Audit Check | Verified Evidence |
| :--- | :--- |
| **Non-FMA Sub-`FP32` Kernel Unit Tests** | `mant_7 == bf16`: `0/1,000,013` bit diffs; `7/7` RNE checks; `11/11` accumulation traps; `0` bit diff vs. 6L PyTorch serial reference |
| **Automated Zero-Drift Verification** | `547/547` reported numbers verified with `0` discrepancies against output JSONs |
| **Offline 200-Bit Verification** | Max difference `FP64` vs. 60-digit `decimal`: `3.553e-12` (`1.07e-15 – 2.43e-13` fraction of online error) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Online Mode (`Real Pythia-14M` / `Pythia style` Control) | $G_0$ Error (`Real / Rand`) | Blind Head Split (`Real / Rand`) | `M_OV` Refit Med (`Real / Rand`) | RoPE `S0 / bk50` (`Real`) | FFN Recall `u90` (`Real / Rand`) | Layer Order (`Real / Rand`) | Joint Polish `n16` (`Real` start `1.04e-2` / `Rand` `4.45e-3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mant_23`** (`FP32`, 23b) | `3.83e-5` / `3.33e-5` | **`24/24`** / **`24/24`** | `1.89e-5` / `3.22e-6` | `.997 / .999` | **`3,045`** / **`3,071`** | `99.80%` / `100.0%` | **`2.41e-3`** ↓ / **`5.49e-4`** ↓ |
| **`mant_17`** (17b pure) | `6.14e-4` / `5.34e-4` | `4/24` / **`24/24`** | `2.95e-4` / `4.82e-5` | `.971 / .990` | `2,426` / `2,769` | `97.04%` / `100.0%` | **`2.27e-3`** ↓ / — |
| **`mant_14`** (14b pure) | `2.45e-3` / `2.17e-3` | `0/24` / **`24/24`** | `5.84e-4` / `1.45e-4` | `.960 / .969` | `1,582` / `1,860` | `69.56%` / `97.82%` | **`6.19e-3`** ↓ / **`5.57e-4`** ↓ |
| **`mant_10`** (`TF32`, 10b) | `1.58e-2` / `1.68e-2` | `0/24` / `0/24` | `2.70e-3` / `1.82e-3` | `.193 / .467` | **`27`** / **`0`** | `18.33%` / `34.34%` | **`4.49e-2`** ↑ / `1.54e-3` ↓ |
| **`mant_7`** (`BF16`, 7b) | `1.03e-1` / `1.27e-1` | `0/24` / `0/24` | **`1.22e-2`** / `1.19e-2` | `.048 / .035` | **`6`** (100% sgn) / **`0`** | `16.31%` / `17.81%` | **`1.14e-1`** ↑ / `1.18e-2` ↑ |
| **`fp16_pure`** (10b `E5`) | `1.58e-2` / `1.68e-2` | **`OVF`** / `0/24` | **`OVF`** / `2.33e-3` | **`OVF`** (`L5H3`) | **`19`** / **`0`** | **`OVF`** / `29.00%` | **`OVF`** / — |
| **`fp16_mixed`** (GPU AMP) | `1.46e-2` / `1.51e-2` | `0/24` / `0/24` | **`2.66e-3`** / `1.86e-3` | `.248 / .669` | **`121`** (top-10% `38%`) / **`0`** | `26.24%` / `34.34%` | **`7.79e-3`** ↓ / **`6.79e-4`** ↓ |
| **`bf16_mixed`** (GPU AMP) | `9.36e-2` / `1.18e-1` | `0/24` / `0/24` | `1.40e-2` / `1.19e-2` | `.020 / .034` | **`5`** (100% sgn) / **`0`** | `17.15%` / `16.41%` | `3.71e-2` ↑ / `3.33e-3` ↓ |

- **Collapse hierarchy on real `Pythia-14M`:** Blind attention-head separation (`18–19` bit, **`+6` bit pretraining tax** vs. `13` bit random) `>` layer ordering (`15–16` bit) $\approx$ full FFN extraction (`15–18` bit) `>` RoPE recovery (`12–14` bit) `>` linear `M_OV` (**`≤ 7` bit** `BF16`).
- **Double-sided heavy-tail inversion:** Above `14` bits, heavy tails hurt the weakest-10% neurons (`Real < Rand`); at `≤ 11` bits, random weights yield `0/3,072` neurons while real `Pythia-14M` continues leaking strong outlier neurons (`121/3,072` in `fp16_mixed` with `38%` of the strongest decile recovered, and `6/3,072` with `100%` signs in pure `BF16`).
- **GPU AMP `fp16_mixed` reversal:** Eliminates all three `FP16` overflow walls, boosts FFN leakage `6.4×` (`19 → 121`), and flips joint polishing from upward repulsive drift to downward convergence (`7.79e-3` vs. `4.49e-2` pure `mant_10`, **`5.76×`** better; `M_OV` **`25.6×`** better).

> **Scope & Honest Boundaries:** Blind head separation is 100% end-to-end blind, while `M_OV`, layer ordering, and joint polishing are intentionally isolated per module to measure exact per-stage bit thresholds without cross-stage confounding. Full end-to-end blind extraction fails below `18–19` mantissa bits on real `Pythia-14M` due to blind head-splitting collapse, even though partial leakage (`M_OV` and heavy-tail FFN neurons) persists down to `BF16`.

## 5. Verification & Source Code Links

- **Independent Verification:** Passed independent 60-digit symbolic/numerical re-verification, bit-exact non-FMA Triton kernel unit tests, and automated `547/547` table checks.
- **Bundled Source Code (`code/`):** [`code/experiments/pythia/pythia14m_subfp32_and_rope_limits/`](../code/experiments/pythia/pythia14m_subfp32_and_rope_limits/) ([`subfp32_ops.py`](../code/experiments/pythia/pythia14m_subfp32_and_rope_limits/subfp32_ops.py), [`target_pythia14m_subfp32.py`](../code/experiments/pythia/pythia14m_subfp32_and_rope_limits/target_pythia14m_subfp32.py), [`test_subfp32_ops.py`](../code/experiments/pythia/pythia14m_subfp32_and_rope_limits/test_subfp32_ops.py), [`run_subfp32_scaling_and_attn.py`](../code/experiments/pythia/pythia14m_subfp32_and_rope_limits/run_subfp32_scaling_and_attn.py), [`run_subfp32_ffn_and_polish.py`](../code/experiments/pythia/pythia14m_subfp32_and_rope_limits/run_subfp32_ffn_and_polish.py)) · [`shared_tools/`](../code/shared_tools/).
