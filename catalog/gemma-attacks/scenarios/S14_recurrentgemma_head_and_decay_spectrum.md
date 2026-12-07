# S14: RecurrentGemma-Style Standalone RG-LRU Head & Decay-Spectrum Recovery

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A07](../architectures/A07_recurrentgemma_rglru.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Standalone 1-layer RG-LRU (`d=16`, `d=4`, uncapped) | **Enhanced-Control Black-Box (Regime II)** | Class A & B | `d=16` head `5.41e-10`; `d=4` 4-ctx max spectral error **`2.66e-6`** (1-ctx: `0.247–0.271`) | Sec. 5.2, Prop. 4, Table 5 |

## 1. Abstract

To isolate the exact algebraic identifiability of gated linear recurrence in RecurrentGemma's Griffin architecture, this scenario examines a **standalone single-layer uncapped RG-LRU** (unit final RMSNorm gains, no interleaved attention/FFN) under **enhanced-control black-box (Regime II)** temporal queries returning 8-decimal **absolute raw logits**. Stage 1 recovers uncentered $\mathrm{col}(\mathbf{E})$ (`5.41e-10` at `d=16`) and applies Final-RMSNorm gauge fixing ([S02](S02_gemma1_rmsnorm_gauge_fixing.md)) to recover $\mathbf{E}\bmod O(d)$ (`6.21e-7` at `d=4`), which feeds directly back into the recurrent input gate without row-mean shift ambiguity. Stage 2 overcomes both unconstrained projective ray ambiguity and single-context gate-nullspace underdetermination (Proposition 4) by jointly fitting $(\boldsymbol{\Lambda}, \mathbf{W}_r, \mathbf{R})$ across four spanning padding contexts ($q\in\{7,11,15,19\}$), achieving **`2.66e-6`** max absolute spectral error on fitted contexts — whereas single-context fitting incurs up to `0.247–0.271` cross-context error.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Temporal Probes — Regime II"]
        X(["Prefix + Repeated Pad q (4 Contexts)"])
    end
    subgraph MODEL["2. Standalone 1-Layer RG-LRU"]
        EMB["TARGET 1 · Uncentered E mod O(d)"]
        RGLRU["TARGET 2 · RG-LRU -> spec(A_q)"]
        RN{{"Unit-Gain Final-RMSNorm"}}
        HEAD["Uncapped Readout: z_t = E·r_t/s(r_t)"]
    end
    subgraph REC["3. Absolute Logits & 2-Stage Fit"]
        OUT(["Multi-Step 8-dec Absolute Raw Logits"])
        S1("Stage 1: SVD + RMSNorm Gauge Fixing")
        S2("Stage 2: 4-Context Joint LM/GN Fit")
    end
    X --> EMB --> RGLRU --> RN --> HEAD --> OUT --> S1 --> S2
    HEAD -. "Feeds back into x(q)" .-> EMB
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,S1,S2 known
    class EMB,RGLRU,HEAD target
    class OUT obs
    class RN internal
```

> **Legend:** **Blue** = Multi-context padding probes and two-stage joint solver · **Red** = Uncentered head $\mathbf{E}\bmod O(d)$ and decay spectra $\mathrm{spec}(\mathbf{A}_q)$ · **Amber** = Multi-step absolute raw logits (strictly stronger than shift-invariant logp).

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 4)

Over a repeated padding token $q$, RG-LRU reduces to the diagonal LTI affine recurrence $\mathbf{r}_t = \mathbf{A}_q\mathbf{r}_{t-1} + \mathbf{b}_q$ with $\mathbf{A}_q = \mathrm{diag}(\mathbf{a}(q))$, where $\mathbf{a}(q) = \exp(-\mathrm{softplus}(\boldsymbol{\Lambda})\odot\sigma(\mathbf{W}_r\mathbf{x}(q)))\in(0,1)^d$. Proposition 4 proves three structural facts:

1. **Basis Invariance (Prop. 4(a))**: Any invertible state basis change preserves $\mathrm{spec}(\mathbf{A}_q)$.
2. **Unconstrained Projective Ray Ambiguity (Prop. 4(b))**: At $\epsilon=0$, fractional-linear scaling $\mathbf{r}'_t = \mathbf{r}_t/(\mathbf{c}^{\mathsf{T}}\mathbf{r}_t+\delta)$ generates an **unconstrained** affine recurrence with identical unit rays but altered spectrum $\{1/a_k\}\cup\{a_j/a_k\}$ (explaining why Ho–Kalman and unconstrained bilinear estimators fail).
3. **Single-Context Underdetermination (Prop. 4(c))**: Within RG-LRU itself, any $\mathbf{W}'_r = \mathbf{W}_r + \mathbf{M}$ with $\mathbf{M}\mathbf{x}(q_0)=\mathbf{0}$ preserves all fixed-initial-state $q_0$-padded trajectories while altering $\mathbf{a}(q')$ for every unseen $q' \notin \mathrm{span}(\mathbf{x}(q_0))$. Jointly coupling $C \ge d$ spanning contexts breaks this nullspace.

### Algorithmic Workflow

1. **Stage 1 (Uncentered Gauge Fixing)**: Query $n_{\mathrm{head}} \ge d(d+1)/2$ absolute raw logits and run uncentered SVD + [S02](S02_gemma1_rmsnorm_gauge_fixing.md) to recover $\widetilde{\mathbf{W}} = \mathbf{E}\mathbf{Q}$ (absorbing sign flips into $\mathbf{W}_r$ reduces $\mathbf{Q}\in O(d)$ to $\mathbf{R}\in SO(d)$).
2. **Stage 2 (Multi-Context Trajectory Projection)**: Query $C \ge d$ spanning padding tokens (`q ∈ {7, 11, 15, 19}` for `d=4`) over $S_{\mathrm{seq}}$ probe prefixes and $T_{\mathrm{pad}}$ padded steps ($M_{\mathrm{tr}} = C S_{\mathrm{seq}} T_{\mathrm{pad}}$ scored steps; causal multi-step calls equal prefix batching), projecting trajectories via $\widetilde{\mathbf{W}}^{+}$.
3. **Stage 3 (Multi-Start Joint Nonlinear Least Squares)**: Jointly fit $(\boldsymbol{\Lambda}, \mathbf{W}_r, \mathbf{R})$ ($p_{\mathrm{rg}} = d + d^2 + d(d-1)/2 = \Theta(d^2)$ parameters) across all 4 contexts, selecting the lowest black-box objective `cost` to discard stalled local minima without ground truth.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | Stage 1: $n_{\mathrm{head}} \ge d(d+1)/2$; Stage 2: $CS_{\mathrm{seq}}$ seq. ($M_{\mathrm{tr}}$ single-pos.) | Multi-position causal returns = pure request batching |
| **Client Time** | $\mathcal{O}\bigl(M_{\mathrm{tr}}Vd + N_{\mathrm{start}}I_{\mathrm{opt}}(M_{\mathrm{tr}}d^5 + d^6)\bigr)$ | LM/GN step solves $\Theta(d^2)$-parameter normal equations; drives steep scaling beyond `d=4` |
| **Client Space** | $\mathcal{O}(Vd + M_{\mathrm{tr}}d^3 + d^4)$ | Jacobian & normal-equation storage |

## 4. Experimental Results

Standalone single-layer uncapped RG-LRU prototypes (unit final gains, $\epsilon=10^{-6}$; Table 5 & Sec. 5.2):

### (a) `d=16, V=64` Head & Single-Context Baselines

| Method | Target & Metric | Value | Takeaway |
| :--- | :--- | :---: | :--- |
| Uncentered SVD (8-dec raw logits) | Uncentered head $\mathrm{col}(\mathbf{E})$ (`e_align`) | **`5.41e-10`** | Head leaks accurately |
| Rank-limited Ho–Kalman (11 lag cols) | Decay spectrum (1-way nearest dist.) | `2.85` | Fails (rank limit + normalization) |
| Unconstrained bilinear alternating | Decay spectrum (1-way nearest dist.) | `5.79e-2` | Fails (Prop. 4(b) ray ambiguity) |
| Oracle RMSNorm scalars regression (diag.) | Sorted 1-to-1 max spectral error | `6.72e-7` | Isolates unknown norm scalars as blocker |

### (b) `d=4, V=64` End-to-End Black-Box Multi-Context vs. Single-Context Fit

Stage 1 Procrustes error: `6.21e-7`. Stage 2 multi-start selection (4/4 starts converge under archived SVD sign convention; 2/4 converge under alternative sign, with stalled starts at `cost ≈ 0.033–0.036` rejected purely by black-box `cost`):

| Fit Scope | Black-Box `cost` (per sequence) | Max Abs. Spectral Error (4 Contexts) | Theoretical Link |
| :--- | :---: | :---: | :--- |
| **4-Context Joint Fit** (16 seqs, fitted contexts) | `1.20e-9` (`≈ 7.5e-11` / seq) | **`2.66e-6`** | Spanning contexts lock $(\boldsymbol{\Lambda}, \mathbf{W}_r)$ |
| **Single-Context Fit** (4 seqs, 3 unfitted) | `2.78e-10` (`≈ 7.0e-11` / seq) | **`4.98e-5`–`0.247`** (up to **`0.271`**) | Empirical witness to Prop. 4(c) underdetermination |

> **Scaling Boundary:** Extending joint fitting beyond `d=4`, to shift-invariant log probabilities, to capped readouts (`c=30`), and to full attention-interleaved Griffin blocks remains open.

## 5. Source Code Links

- Primary RG-LRU experiment script: [`code/prototype_family_geglu/exp08_recurrent.py`](../code/prototype_family_geglu/exp08_recurrent.py) — `RGLRU` (L8), `logp` (L35), `hidden_read` (L45), `hr_exact` (L99), `raw4` (L129), `qf4` (L135), `proc4` (L141), `skew4` (L154), `predict4` (L157), `fit4` (L169)
- Control-directory counterpart: [`code/prototype_family_silu_control/exp08_recurrent.py`](../code/prototype_family_silu_control/exp08_recurrent.py)
