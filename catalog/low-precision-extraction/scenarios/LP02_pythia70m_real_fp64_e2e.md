# LP02: Full Parameter Recovery of Real Pretrained Pythia-70M (Pre-Final-LN, 18.87M) in Native FP64

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope | Headline Metric | Accompanying Source |
| :--- | :--- | :--- | :--- | :--- |
| `EleutherAI/pythia-70m` (`6L, d=512, H=48, r=64, 8-freq RoPE, m=12,288`; **`18,914,304`** raw / **`18,872,059`** canonical backbone) | **Scenario 3 · Continuous Input + Pre-Final-LN Residual**<br>Online **Native `FP64`** / Offline `FP64` | **Full Parameter Recovery** (all 6-layer pre-Final-LN backbone parameters; zero ground-truth leakage) | `48/48` heads + `12,288/12,288` (100%) FFN; 50-block $L_\infty$ `M_OV ≤ 9.44e-10`, `W ≤ 3.80e-8`; `n=1024 ≤ 5.82e-7`; `RealTok Top-1 100%` | [`code/experiments/pythia70m/pythia70m_real_fp64_e2e/`](../code/experiments/pythia70m/pythia70m_real_fp64_e2e/) |

## 1. Abstract

This scenario scales full end-to-end black-box backbone recovery of **unmodified real pretrained weights** to nearly **19 million canonical parameters** — **9.6× larger than wide FP64 baseline `D02`** (`1.97M` random synthetic weights). Targeting official `EleutherAI/pythia-70m` (`6L, d=512, H=48, r=64, m=12,288`, 8-frequency Partial RoPE down to $\theta_7 = 3.162 \times 10^{-4}$) through its continuous pre-Final-LN residual interface under strict **online native IEEE-754 `FP64`**, two unbroken from-scratch attack seeds (`seed=42`, `seed=2026`) recover **100.000% of all discrete components** (`48/48` heads, `12,288/12,288` FFN neurons with `min_cos = 1.0`, `100%` exact signs, exact 6-layer assignment, and all 8 RoPE frequencies) using only `~4.68M` queries (`0.25` queries per parameter) in `~3.2` hours. Evaluated under the strict 50-block signed zero-flip $L_\infty$ standard, core weight errors reach `M_OV ≤ 9.44e-10`, `W_eff ≤ 3.80e-8`, `A_eff ≤ 1.31e-8`, and `b_eff ≤ 1.19e-7`; unseen `n=1..1024` sequences stay within `6.27e-8 / 5.82e-7`, and post-hoc real-token evaluation achieves **100.00% Top-1 and Top-5 accuracy** across all tested sequence lengths.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 3 (Online Native FP64)"]
        X(["Continuous Sequences X_0 in R^(B×n×512), native float64"])
        K("Known: 6L, d=512, H=48, r=64, 8-freq Partial RoPE, m=12,288, GELU")
    end

    subgraph MODEL["2. Target Real Pretrained EleutherAI/pythia-70m (18.87M Canonical Backbone)"]
        ATTN["TARGET · 48 Heads (r=64, sharp std_l=21.5, 8 RoPE freqs down to 3.16e-4)"]
        FFN["TARGET · 12,288 Exact-GELU FFN Neurons (12.6M FFN params, collinear clusters)"]
        ORD["TARGET · 6-Layer Parallel Assignment & Cumulative Biases (18,872,059 canonical)"]
        SLOW["LIMIT · 8th RoPE Freq Phi_7(2048) = 0.647 (285x–793x operational cancellation)"]
    end

    subgraph REC["3. Scaled Four-Stage FP64 Cryptanalytic Pipeline"]
        OUT(["Returned Pre-Final-LN Residual X_6 in float64"])
        A1("1. High-eta Richardson + Homoscedastic WLS + HLITS Schur M_OV Lock")
        A2("2. Kronecker-Whitened 512x64 R1SP + Tangent Scalar Lifting + Sign Lock")
        A3("3. Alternating Layer-Grouped Streaming Ordering ALGO + 1-by-1 Closure")
        A4("4. Spectral Sign Repair + Ritz-Galerkin FP64 Multigrid + 8-Freq Pencil")
    end

    X --> ATTN --> FFN --> ORD --> OUT --> A1
    A1 --> A2 --> A3 --> A4
    ATTN -. "Cross-confirms Theorem 2 (LP04)" .-> SLOW
    K -. "Defines 50-block canonical gauge" .-> A4

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,A1,A2,A3,A4 known
    class ATTN,FFN,ORD target
    class OUT obs
    class SLOW barrier
```

> **Legend:** **Blue** = Continuous `float64` oracle inputs, public architecture metadata, and 4-stage `FP64` solver · **Red** = Complete `18.87M` canonical backbone of real `EleutherAI/pythia-70m` · **Amber** = Returned native `float64` pre-Final-LN residual · **Pink (dashed)** = Independent cross-confirmation of the ultra-slow RoPE finite-horizon limit (`LP04`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Moving from `Pythia-14M` (`d=128, H=24, m=3,072`) to `Pythia-70M` (`d=512, H=48, m=12,288`) increases hidden width `4×`, neuron count `4×`, and backbone parameter count **`16×`**, causing severe conditioning and memory explosions in naive methods (row conditioning `1,316`, lifting matrix $\Phi_S$ conditioning `13,248`, `151M` cross-pairs in layer ordering, softmax logits up to `std_l = 21.5`, and an 8th RoPE frequency $\theta_7 = 3.162 \times 10^{-4}$). Eight new algorithmic components overcome every scaling bottleneck:
- **Kronecker-whitened full-output R1SP & tangent scalar lifting:** Black-box bilinear whitening ($L=C_{\mathrm{row}}^{-0.28}, R=C_{\mathrm{col}}^{-0.28}$) preserves rank-1 activation curves while cutting row condition number `101×` (`1,316 → 13.1`); exact $2\times 2$ generalized-eigenvalue cluster Jennrich eliminates collinear misses; tangent scalar lifting replaces ill-conditioned $\Phi_S$ inversion (`105×` lower condition number), and uncentered `GELU'` fitting locks `100%` signs (vs. `49.3%` centered).
- **Alternating Layer-Grouped Ordering (`ALGO`):** Collapsing one side by layer (`H_eff=6` or `m_eff=6`) reduces `151M` head-neuron pairs to `27k–125k` unknowns (`52×` cheaper), followed by exact monotonic 1-by-1 `DG_1` layer closure at `10^{-9}` polished weights.
- **Exact HLITS Schur `M_OV` lock & Ritz–Galerkin `FP64` multigrid:** Using the 3-token identity $\pi_{h,x}^{(3)} = \pi_h^{(2)}(1-\pi_{h,z}^{(3)})$, exact Schur-projected GN-CG locks all `48` `M_OV` matrices to `~3e-10` with zero `Q/K` dependence; spectral-temperature probability GN + rank-16 long-lag pencils lock sharp heads and all 8 RoPE frequencies; Marchenko–Pastur spectral sign-flip repair + block Cholesky cluster relaxation (`1.83×10^8×` sharper than Jacobi-CG) fixes rare flipped neurons; and offline `FP32` inner CG trial vectors projected via exact `FP64` Ritz–Galerkin equations polish all `12.6M` FFN parameters to `~1e-9` on a single consumer GPU.

### Algorithmic Workflow

1. **Attention Extraction:** Amplitude-adaptive high-$\eta$ Richardson extrapolation (`2.52×10^6×` better `G_0`) and exact homoscedastic additive-noise logit WLS ($w = \pi(1-\pi)$, `5.93×` better worst-head `M_1`) recover all 48 heads.
2. **Full-Width FFN Extraction:** Kronecker-whitened `512×64` R1SP + top-2 cluster Jennrich + tangent scalar lifting + uncentered `GELU'` mirror sign lock recover all `12,288/12,288` FFN neurons (`0` misses).
3. **Layer Ordering:** Run streaming `ALGO` layer grouping to assign all `48` heads and `>99.9%` FFN neurons across the 6 parallel layers.
4. **Multigrid Polishing & Closure:** Permanently lock `M_OV` via `Q/K`-free HLITS Schur GN-CG, lock all 8 RoPE frequencies via rank-16 compressed pencils + 2,064-dim DiagLM homotopy, run spectral sign repair + Ritz–Galerkin `FP64` multigrid FFN polishing, close remaining layer swaps 1-by-1 (`100.000%`), and finish multi-token bias alignment.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Unbroken Seed `42` | Unbroken Seed `2026` |
| :--- | :---: | :---: |
| **Online Precision & Parity** | Native IEEE-754 `FP64` (`nmant=52`), `numpy vs torch_cuda ≤ 1.59e-13` | Identical frozen code (`0` AST violations, `6/6` traps) |
| **Total Oracle Queries / Tokens Queried** | `4.67M` queries (`0.25`/param) / `15.56M` tokens | `4.69M` queries (`0.25`/param) / `16.12M` tokens |
| **Wall Time / Peak RAM / Audited Ops** | `11,584 s` (`3.22 hr`) / `23.98 GiB` / `1.55M` `float64` ops | `11,236 s` (`3.12 hr`) / `24.06 GiB` / `1.63M` `float64` ops |
| **Zero-Leakage Enforcement** | Private oracle closure; `del oracle` strictly precedes post-hoc eval | Same; pure-NumPy post-hoc $L_\infty$ script (`diff = 0.0`) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

Evaluated via pure-NumPy 50-block strict signed zero-flip $L_\infty$ (`GT vs GT = 0.0`, full gauge invariance `2.43e-14`, `7/7` sign/shift negative traps triggered):

| Metric Category (50-Block Strict $L_\infty$ / Functional) | Seed `42` (From Scratch) | Seed `2026` (From Scratch) | Independent Check |
| :--- | :---: | :---: | :---: |
| **Discrete Structure (`Heads / FFN @0.999 / Signs / 6L Order`)** | `48/48` / **`12,288/12,288 (100%)`** / `100%` / `100%` | `48/48` / **`12,288/12,288 (100%)`** / `100%` / `100%` | `min_cos = 1.0`, `0` misses |
| **Core Weights $L_\infty$ (`M_OV / W_eff / A_eff / b_eff / c_mean / c_p`)** | `8.94e-10` / `3.80e-8` / `1.31e-8` / `1.19e-7` / `1.57e-9` / `8.56e-6` | `9.44e-10` / `1.39e-8` / `1.03e-8` / `4.25e-8` / `2.08e-8` / `2.93e-5` | Bit-exact `diff = 0.0` |
| **Operational Lags $L_\infty$ (`M_1 / M_1024 / bk_1 / bk_1024`)** | `1.04e-8` / `2.76e-6` / `9.56e-8` / `3.55e-6` | `1.65e-8` / `1.62e-6` / `6.54e-8` / `4.48e-6` | All 8 RoPE freqs locked |
| **Ultra-Slow RoPE Basis (`N_stat / C_7 / bk_C7`; $\Phi_7=0.647$)** | `3.59e-6` / `8.91e-7` / `2.72e-5` (`284.6×` cancel, `corr -0.831`) | `1.81e-6` / `9.77e-7` / `5.18e-5` (`793.0×` cancel, `corr -0.871`) | Cross-confirms Theorem 2 (`LP04`) |
| **Overall 18.87M Canonical Rel. Error (`DOF_overall`)** | **`4.692e-8`** (`block_med 1.004e-8`) | **`4.411e-8`** (`block_med 7.472e-9`) | Far below `1e-6` |
| **Unseen Continuous (`sc=1.0`, `mean_shift`, `n=512, 1024`)** | **`1.64e-8 – 6.27e-8`** (`sc=0.02 ≤ 8.68e-8`) | **`1.70e-7 – 5.82e-7`** (`sc=0.02 ≤ 1.31e-6`) | Fresh seeds `≤ 6.56e-8 / 5.75e-7` |
| **Post-Hoc Real Tokens (`n=1..256` + GT Final LN & `embed_out`)** | `8.82e-9 – 1.25e-7`, **`Top-1 / Top-5 = 100.00% / 100.00%`** | `8.40e-8 – 1.66e-6`, **`Top-1 / Top-5 = 100.00% / 100.00%`** | `100%` on all 5 lengths + fresh seeds |
| **Controlled Ablations (`9/9` Pass)** | `2.52e6×` high-$\eta$ `G_0`, `105×` lifting, `52×` ALGO, `1.83e8×` cluster Cholesky, `5.93×` WLS | Confirmed | Independently verified |

> **Scope & Honest Boundaries:** Online oracle precision is IEEE-754 `FP64` (not `FP32`). Access uses the continuous pre-Final-LN residual interface (excluding untied 50,304-token `embed_in` / `embed_out`, which comprise the remaining `51.5M` parameters of `Pythia-70M`).

## 5. Verification & Source Code Links

- **Independent Verification:** Passed full AST/precision auditing, independent remote re-evaluations on fresh unseen seeds `1000041` / `1002025`, audited NumPy oracle spot-checks, and bit-exact 50-block $L_\infty$ verification on both recovered checkpoints.
- **Bundled Source Code (`code/`):** [`code/experiments/pythia70m/pythia70m_real_fp64_e2e/`](../code/experiments/pythia70m/pythia70m_real_fp64_e2e/) ([`target_real_pythia70m_fp64.py`](../code/experiments/pythia70m/pythia70m_real_fp64_e2e/target_real_pythia70m_fp64.py), [`run_e2e_pythia70m_fp64.py`](../code/experiments/pythia70m/pythia70m_real_fp64_e2e/run_e2e_pythia70m_fp64.py), [`eval_posthoc_three_tier_linf.py`](../code/experiments/pythia70m/pythia70m_real_fp64_e2e/eval_posthoc_three_tier_linf.py), [`test_compliance_audit.py`](../code/experiments/pythia70m/pythia70m_real_fp64_e2e/test_compliance_audit.py)) · [`shared_tools/`](../code/shared_tools/) · [`MANIFEST.json`](../code/experiments/pythia70m/weights_cache/pythia-70m/MANIFEST.json).
