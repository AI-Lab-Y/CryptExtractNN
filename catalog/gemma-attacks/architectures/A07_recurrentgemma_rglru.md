# A07: RecurrentGemma (RG-LRU) Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S14 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Standalone 1-layer RG-LRU (Griffin core), unit gains, uncapped | Regime II (multi-step abs. raw logits) · Grey-Box | Class A ($\mathrm{col}(\mathbf{E})$, $\mathbf{E}\bmod O(d)$) · Class B ($\mathrm{spec}(\mathbf{A}_q)$ at `d=4`) · Class C | [S14](../scenarios/S14_recurrentgemma_head_and_decay_spectrum.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

RecurrentGemma combines local attention with Real-Gated Linear Recurrent Units (RG-LRU) in Griffin blocks. To isolate the exact identifiability of gated linear recurrence under discrete queries, the paper evaluates a **standalone single-layer uncapped RG-LRU** with unit final RMSNorm gains under **Regime II** multi-step 8-decimal **absolute raw logits** ([S14](../scenarios/S14_recurrentgemma_head_and_decay_spectrum.md)). Stage 1 recovers the uncentered head (`5.41e-10` at `d=16`) and fixes its orthogonal gauge $\mathbf{E}\bmod O(d)$ (`6.21e-7` at `d=4`). Stage 2 resolves both unconstrained projective ray ambiguity and single-context gate-nullspace underdetermination (Proposition 4) via four-context joint nonlinear fitting, recovering memory decay spectra to **`2.66e-6`** at `d=4` — whereas single-context fitting incurs up to `0.247–0.271` cross-context spectral error.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Temporal Probes — Regime II"]
        X(["Prefix + Repeated Pad q (C >= d)"])
    end
    subgraph MODEL["2. Standalone 1-Layer RG-LRU"]
        EMB["TARGET 1 · Uncentered E mod O(d)"]
        RGLRU["TARGET 2 · RG-LRU -> spec(A_q)"]
        RN{{"Unit-Gain Final-RMSNorm"}}
        HEAD["Uncapped Readout: z_t = E·r_t/s(r_t)"]
    end
    subgraph REC["3. Two-Stage Fit & Scaling Limits"]
        OUT(["Multi-Step 8-dec Absolute Raw Logits"])
        PIPE("SVD+Gauge -> 4-Ctx Joint Fit (2.66e-6)")
        LIM["LIMIT · O(d^6) Scaling & Griffin Open"]
    end
    X --> EMB --> RGLRU --> RN --> HEAD --> OUT --> PIPE
    HEAD -. "Tied E feeds gate x(q)" .-> EMB
    PIPE -. "Proven at d=4" .-> LIM
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,PIPE known
    class EMB,RGLRU,HEAD target
    class OUT obs
    class LIM neg
    class RN internal
```

> **Legend:** **Blue** = Multi-context padding probes & two-stage solver · **Red** = Uncentered head & internal decay spectra · **Pink dashed** = Scaling and architectural generalization boundaries.

## 3. Core Idea, Workflow, and Complexity

1. **Why Absolute Raw Logits Are Mandatory**: The recurrent gate $\mathbf{a}(q) = \exp(-\mathrm{softplus}(\boldsymbol{\Lambda})\odot\sigma(\mathbf{W}_r\mathbf{x}(q)))$ consumes the unshifted embedding $\mathbf{x}(q) = \sqrt{d}\,\mathbf{E}_{q,:}^{\mathsf{T}}$. Shift-invariant log probabilities leave an unknown row-mean offset $\mathbf{1}\mathbf{a}^{\mathsf{T}}$, breaking Stage 1-to-Stage 2 feedback.
2. **Two Structural Obstructions (Proposition 4)**:
   - *Unconstrained projective ray ambiguity (Prop. 4(b))*: Fractional-linear state rescaling alters unconstrained affine transition spectra to $\{1/a_k\}\cup\{a_j/a_k\}$ while leaving normalized rays identical, explaining why Ho–Kalman and unconstrained bilinear baselines fail.
   - *Single-context gate-nullspace underdetermination (Prop. 4(c))*: Perturbing $\mathbf{W}_r$ inside $\ker(\mathbf{x}(q_0)^{\mathsf{T}})$ preserves all fixed-initial-state $q_0$ suffixes while arbitrarily changing unseen contexts $q'$.
3. **Cross-Context Joint Fit & Complexity**: After Stage 1 gauge fixing ($n_{\mathrm{head}} \ge d(d+1)/2$), Stage 2 fits $p_{\mathrm{rg}} = \Theta(d^2)$ parameters $(\boldsymbol{\Lambda}, \mathbf{W}_r, \mathbf{R}\in SO(d))$ across $C \ge d$ spanning contexts in $\mathcal{O}\bigl(M_{\mathrm{tr}}Vd + N_{\mathrm{start}}I_{\mathrm{opt}}(M_{\mathrm{tr}}d^5 + d^6)\bigr)$ time and $\mathcal{O}(Vd + M_{\mathrm{tr}}d^3 + d^4)$ space — explaining steep computational growth beyond `d=4`.

## 4. Experimental Results Summary

Standalone single-layer uncapped RG-LRU prototypes (unit gains, $\epsilon=10^{-6}$; [S14](../scenarios/S14_recurrentgemma_head_and_decay_spectrum.md)):

| Scale & Estimator | Target | Quantitative Result | Interpretation |
| :--- | :--- | :---: | :--- |
| `d=16` Uncentered SVD | $\mathrm{col}(\mathbf{E})$ | `e_align = 5.41e-10` | Head exposes cleanly |
| `d=16` Ho–Kalman / Unconstrained bilinear | Decay spectrum (1-way dist.) | `2.85` / `5.79e-2` | Blocked by rank limit & Prop. 4(b) |
| `d=16` Oracle RMSNorm scalars (diag.) | Sorted max spectral error | `6.72e-7` | Confirms unknown norm scalars as blocker |
| `d=4` Stage 1 gauge fixing | $\mathbf{E}\bmod O(4)$ | Procrustes `6.21e-7` | Removes $GL(4)$ distortion |
| **`d=4` 4-Context Joint Black-Box Fit** | **4 fitted contexts' spectra** | **Max error `2.66e-6`** (`cost=1.20e-9`) | Spanning contexts lock gate parameters |
| `d=4` Single-Context Fit (`cost=2.78e-10`) | 4-context evaluation | **`4.98e-5`–`0.247`** (`0.271` alt. signs) | Empirical witness to Prop. 4(c) |

> **Hardening Guidance:** Never return absolute raw logits (enforce shift-invariant truncated probabilities and `c=30` soft-capping) and monitor anomalous repeated-padding suffix queries.

## 5. Source Code Links

- Standalone RG-LRU head, gauge fixing & 4-context joint fit: [`code/prototype_family_geglu/exp08_recurrent.py`](../code/prototype_family_geglu/exp08_recurrent.py) (`RGLRU` L8, `raw4` L129, `qf4` L135, `proc4` L141, `predict4` L157, `fit4` L169)
- Control-directory counterpart: [`code/prototype_family_silu_control/exp08_recurrent.py`](../code/prototype_family_silu_control/exp08_recurrent.py)
