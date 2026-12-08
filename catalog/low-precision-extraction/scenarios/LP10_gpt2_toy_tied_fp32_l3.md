# LP10: Zero-Simplification GPT-2 Style (APE + tanh-GELU + Tied Vocab) Native FP32 End-to-End Extraction (L3)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **`GPT-2 style`** (`1L–6L`, `d=16–28`, `H ≤ 16`, `M ≤ 108`, `4×` wide, APE + `tanh-GELU` + Final LN + tied `V=64`; random weights) | **Scenario 2 · Continuous Input + Final LN / Tied Vocab Logits** (+ `d+4` discrete words)<br>Online **`FP64` & Native `FP32`** / Offline `FP64` | **Strict `L3`** — Complete zero-simplification backbone + unseen tied embeddings (`56/56` targets pass) | `FP64`: `3.08e-12–2.17e-9`; **`FP32`**: `rand ≤ 7.08e-5`, unseen tied tokens **`8.38e-6–5.70e-5`** (only `d+4` discrete words) | Track `1A_GPT2` Phase 1 (`iter_01`, `iter_02`) |

## 1. Abstract

First-stage `GPT-2` extraction required `256-bit MPFR` / 100-digit arithmetic, dropped learnable Absolute Positional Embeddings (APE), swapped official `gelu_new` (`tanh-GELU`) for exact GELU, remained locked to undercomplete FFN ($m \le d-3$) with failures on `M2` (`4L, H=16`) and `M3` (`2L, H=14`), and omitted the tied LM head. This study eliminates **all five limitations** in both **online `FP64`** and **online native `FP32` (23-bit)** across `48` frozen + `8` unseen verifier targets (`56/56 PASS`, zero ground-truth leakage). Three theoretical theorems establish centered APE identifiability, the **Final-LN + tied-vocabulary 1D blind-spot rescue condition** (with a black-box diagnostic `bb_orth_norm`), and RoPE-free two-token head separation (`SA-HSI`, replacing collapsed 1D block Loewner `B1-4`). For overcomplete `M ≤ 108` FFN in native `FP32`, **Riemannian Zero-Distance Rank-1 Manifold Hunting (`R1-NMH`, `P-28`)** replaces stalled Jennrich/CP-ALS (`B1-5`) and recovers all neurons in `0.25–1.77 s`, achieving `rand ≤ 7.08e-5` and decoupling `36–40` strictly unseen vocabulary embeddings to `8.38e-6–5.70e-5` from only `d+4` discrete token queries.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 2 (Online FP64 & Native FP32)"]
        X(["Continuous Sequences X_0 + Only d+4 Discrete Token Queries (Tied Head)"])
        K("Known: Official HF GPT2LMHeadModel (APE, Serial Pre-LN, tanh-GELU, Tied Head)")
    end

    subgraph MODEL["2. Target Zero-Simplification GPT-2 Style (1L–6L, M<=108, Tied V=64)"]
        APE["TARGET · Centered Learnable APE (Theorem 1)"]
        ATTN["TARGET · RoPE-Free Full-Bias Causal MHA (Rescues M2 H=16, M3 H=14, 6L)"]
        FFN["TARGET · Overcomplete tanh-GELU FFN (up to 4x wide, M=108)"]
        TIED["TARGET · Unknown Signed Final LN + Unseen Tied Vocabulary Table E (Theorem 2)"]
        WALL["BARRIERS B1-4 & B1-5 · 1D Loewner Collapse (4e-17) & High-Rank CP-ALS Stall"]
    end

    subgraph REC["3. Six-Stage Native-FP32 Pipeline (P-25..P-30)"]
        OUT(["Returned Post-Final-LN State (Interface A) or Tied Vocab Logits (Interface B)"])
        S1("1. Bit-Exact Constant-Sequence APE & Quantized Carrier Accounting (P-29)")
        S2("2. Single-Anchor 2-Token SA-HSI Attention Splitting (P-25, Replaces Loewner)")
        S3("3. Riemannian Rank-1 Manifold Hunting R1-NMH + P_a-ALS FFN (P-28, o_dim=0)")
        S4("4. Uninterrupted maxcor=100 Polish + Bounded TRF Tied-Vocab Decoupling (P-27, P-30)")
    end

    X --> APE --> ATTN --> FFN --> TIED --> OUT --> S1 --> S2 --> S3 --> S4
    ATTN -. "Bypasses 1D Cauchy Loewner collapse" .-> WALL
    FFN -. "Replaces stalled Jennrich/CP-ALS" .-> WALL

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,S1,S2,S3,S4 known
    class APE,ATTN,FFN,TIED target
    class OUT obs
    class WALL barrier
```

> **Legend:** **Blue** = Continuous `float32` probes, `d+4` discrete words, and 6-stage solver · **Red** = Complete official `GPT-2` components including APE, `4×` overcomplete `tanh-GELU` FFN, and unseen tied vocabulary · **Amber** = Returned native `float32` outputs · **Pink (dashed)** = Verified `1D` Loewner and high-rank CP-ALS barriers (`B1-4`, `B1-5`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

- **Theorem 1 (APE Identifiability) & Bit-Exact Relative APE (`P-29`):** Mean shifts $p_t \mapsto p_t + \alpha_t \mathbf{1}_d$ and static $b_K$ are unidentifiable, while all centered $\tilde{p}_t$ and attention pairs $(A_h, k_h)$ are uniquely identifiable. Evaluating constant sequences extracts all $N_{\max}-1$ relative APE vectors in `24` queries with zero carrier drift after exact quantized-input accounting $q_{32} = \operatorname{fl}_{32}(\eta U z)$.
- **Theorem 2 (Tied-Vocab 1D Blind-Spot Rescue, `P-27`):** Although Final LN removes the 1D mean projection $a = E\gamma_f$ from $\widetilde{W}_{\text{head}}$, whenever $\lambda = \frac{1}{d}\sum_i \beta_{f,i}/\gamma_{f,i} \ne 0$, the identity $b_{\text{head}} = \widetilde{W}_{\text{head}}(U^\top r) + \lambda a$ locks the **entire $|V|\times d$ vocabulary table $E(s, r)$** (including unseen words) using only $2d$ scalars solved via bounded TRF from $d+4$ discrete queries, monitored blindly by `bb_orth_norm = ||P_{W^perp} b_head||_2`.
- **`SA-HSI` (`P-25`) & `R1-NMH` (`P-28`):** Because 1D block Loewner Cauchy singular-value ratios drop below IEEE-754 `FP64` epsilon (`4.65e-17` on `M2`, `B1-4`), `SA-HSI` uses finite-radius 2-token single-anchor Hessian intersections (capacity $H \le p-2$, zero APE drift). Because 4-slice `FP32` Jennrich/CP-ALS stalls at $M \ge 80$ (`B1-5`), **`R1-NMH`** finds $\operatorname{span}(U_{1,M}) \cap \mathcal{M}_{\text{rank-1}}$ via vectorized damped Riemannian Gauss–Newton in `0.25–1.77 s` (`o_dim = 0`, skipping Step 3c entirely).

### Algorithmic Workflow

1. **Stages 0 & 0.5 (`P-29`):** Recover outer Final-LN / `LM Head` readout and all centered APE vectors via constant-sequence bit-difference queries.
2. **Stage 1 (`P-25`):** Run single-anchor `SA-HSI` + zero-query rank-$r$ lifting + `{y_q, y_m}^⊥` Gauss–Markov Fisher-WLS to recover all RoPE-free attention heads (`H ≤ 16`).
3. **Stage 2 (`P-26`, `P-28`):** Recover all overcomplete `tanh-GELU` FFN neurons (`M ≤ 108`) via one-step linear `OS-TO-HSA` (`FP64`) or `R1-NMH` + per-neuron `P_a`-ALS (`FP32`).
4. **Stages 4–6 (`P-27`, `P-30`):** Solve serial layer order (`0/0` mismatches), run two-stage uninterrupted `maxcor=100` multi-length L-BFGS-B (`3.9×–12.5×` deeper gain), and decouple the entire unseen tied vocabulary from `d+4` discrete words.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | `iter_01` (Online `FP64` / Offline `FP64`) | `iter_02` (Online **Native `FP32`** / Offline `FP64`) |
| :--- | :---: | :---: |
| **Compute Envelope (Single CPU Core)** | `2,308.9 s`, Peak RSS `310.7 MiB` (24 runs) | `4,390.4 s`, Peak RSS `409.3 MB` (24 runs) |
| **Queries per Target (Representative)** | `35.7k–310.0k` audited ops/run | `297k–1.76M` continuous + `72–84` discrete (`d+4` unique words) |
| **Live Online Assertions & Traps** | `0` AST violations, `10/10` FP64 + `17/17` FP32 traps | **`2,904,952`** live `float32` assertions, isolated online subprocess, `17/17` traps |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Benchmark Suite (Micro-Zero-Simplification `GPT-2`) | `iter_01` (`FP64 / FP64` L3) | `iter_02` (**Native `FP32 / FP64` L3**) |
| :--- | :--- | :--- |
| **Suite A · Rescued Prior Failures (`P1_M2 4L/H=16`, `P1_M3 2L/H=14`, `P1_6L`)** | `9/9 PASS`: unseen `7.21e-11–2.17e-9`, worst param `3.19e-8–3.72e-7` | **`9/9 PASS`**: `rand 1.46e-6–3.56e-5`, `msh ≤ 1.76e-4` (floor `1.74e-4`), `svar ≤ 4.03e-5` |
| **Suite B · Official Interface A (`1L 4× M=80`, `4L M=80`, `6L M=96`, APE + `tanh-GELU`)** | `9/9 PASS`: unseen `1.61e-11–7.96e-10`, worst param `5.72e-10–2.91e-8` | **`9/9 PASS`**: `rand 1.34e-6–3.59e-5`, `svar 5.05e-7–1.62e-6` (`0.81–1.75×` exact floor) |
| **Suite C · Official Interface B (`2L M=80`, `3L M=108`, Tied `V=64`, 36–40 Unseen Words)** | `6/6 PASS`: unseen tokens **`3.57e-12–2.49e-9`**, `E_unseen ≤ 4.19e-10` | **`6/6 PASS`**: unseen tokens **`8.38e-6–5.70e-5`**, `E_unseen 4.30e-6–6.41e-5` (even at `|λ|=0.0034`) |
| **Independent Unseen Verifier Seeds & Suite D Contrasts** | `3/3` unseen seeds + `4/4` contrasts `PASS` | **`5/5` unseen seeds (incl. `4L/6L`) + `5/5` contrasts `PASS`** (`100%` signs, `0` order errors) |

> **Scope & Honest Boundaries:** All targets in `LP10` are scaled-down synthetic sandbox models (`d ≤ 28, M ≤ 108, L ≤ 6, |V|=64`); full-scale and real pretrained `GPT-2` extensions appear in `LP09`, `LP08`, and `LP07`. Under Interface B, as $|\lambda| \to 0$, the 1D mean embedding direction $a = E\gamma_f$ becomes unidentifiable (detectable beforehand via black-box `bb_orth_norm`). `R1-NMH` in native `FP32` requires empirical capacity margin $c_{\text{dim}}=4$ and $q_{\text{null}} - (k-1) \ge 8$ (`B1-5`).

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Two consecutive independent `crypto-verifier` **`ACCEPT`** verdicts (`iter_01`: `2b023441-ee7b-48af-88ff-bd36addd6485`; `iter_02`: `52c60eb7-01f7-431a-a8a2-24d6aee5b1fb`), `56/56` total targets passed.
- **Registered Primitives & Barriers:** Primitives **`P-25`–`P-30`**; Barriers **`B1-4`–`B1-5`**.
- **Bundled Source Code (`code/`):** [`code/tracks/1A_GPT2/iter_02_fp32_e2e_l3/`](../code/tracks/1A_GPT2/iter_02_fp32_e2e_l3/) ([`run_iter02_benchmark.py`](../code/tracks/1A_GPT2/iter_02_fp32_e2e_l3/run_iter02_benchmark.py), [`ffn_1a_fp32.py`](../code/tracks/1A_GPT2/iter_02_fp32_e2e_l3/ffn_1a_fp32.py), [`test_iter02_audit.py`](../code/tracks/1A_GPT2/iter_02_fp32_e2e_l3/test_iter02_audit.py)) · [`code/tracks/1A_GPT2/iter_01_fp64_e2e_l3/`](../code/tracks/1A_GPT2/iter_01_fp64_e2e_l3/) ([`run_iter01_benchmark.py`](../code/tracks/1A_GPT2/iter_01_fp64_e2e_l3/run_iter01_benchmark.py)) · [`shared_tools/`](../code/shared_tools/)
- **Local Workspace Artifacts:** `tracks/1A_GPT2/FINAL_REPORT.md`, `tracks/1A_GPT2/iter_01_fp64_e2e_l3/`, `tracks/1A_GPT2/iter_02_fp32_e2e_l3/`.
