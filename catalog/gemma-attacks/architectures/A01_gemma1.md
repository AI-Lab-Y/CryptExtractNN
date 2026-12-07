# A01: Gemma 1 Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S01 / S02 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Uncapped tied linear head, RoPE, GeGLU, Final-RMSNorm | Pure Black-Box (Regime I) · Grey-Box | Class A ($\mathcal{S}$, $d$, $\mathbf{E}_{\mathrm{eff}}\bmod O(d)$) · Class C (shift) | [S01](../scenarios/S01_gemma1_linear_head.md), [S02](../scenarios/S02_gemma1_rmsnorm_gauge_fixing.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

The Gemma 1 family represents the canonical **uncapped, tied-head, Final-RMSNorm** autoregressive decoder and establishes the linear baseline for the entire Gemma lineage. Under **pure discrete black-box (Regime I)** access, exposure proceeds in two progressively tighter stages: (1) $n \ge d$ full-vocabulary queries recover the centered readout subspace $\mathcal{S}$ to `10^-15–10^-10` and blindly identify hidden width $d$ ([S01](../scenarios/S01_gemma1_linear_head.md)); (2) $n \ge d(d+1)/2$ queries exploit the Final-RMSNorm sphere constraint to shrink ambiguity from $GL(d)$ down to $O(d)$, collapsing orthogonal-plus-scale Procrustes error from `0.223` to `4.83e-7` under unit gains ([S02](../scenarios/S02_gemma1_rmsnorm_gauge_fixing.md)). When fine-tuned from a public base $\mathbf{E}_0$, a **grey-box** adversary extracts the orthogonal-complement update column space at zero extra query cost ([S17](../scenarios/S17_public_base_finetuning_shift.md)).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs & Access Levels"]
        X(["Discrete Prefixes (Regime I)"])
        BASE(["Optional Public Base E_0 (Grey-Box)"])
    end
    subgraph MODEL["2. Gemma 1 Decoder Architecture"]
        EMB["Tied Embedding E"]
        BODY["RoPE + Attn + GeGLU + Pre-RMSNorm"]
        RN{{"Final-RMSNorm Sphere Constraint"}}
        HEAD["TARGET · S, d, E_eff mod O(d), Shift"]
    end
    subgraph REC["3. Three-Tier Extraction Pipeline"]
        OUT(["Full Raw / Logp / FP64 Probs"])
        L1("Tier 1 [S01]: Centered SVD -> S, d")
        L2("Tier 2 [S02]: Quadratic + Cholesky -> O(d)")
        L3("Tier 3 [S17]: Base Orthogonal Projection")
    end
    X --> EMB --> BODY --> RN --> HEAD --> OUT --> L1
    L1 --> L2
    L1 --> L3
    BASE -. "0 extra queries" .-> L3
    HEAD -. "Tied weights E" .-> EMB
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,BASE,L1,L2,L3 known
    class EMB,HEAD target
    class OUT obs
    class BODY,RN internal
```

> **Legend:** **Blue** = Attacker queries, optional public base, and 3-tier offline pipeline · **Red** = Tied readout parameter surfaces · **Amber** = Full-vocabulary score returns.

## 3. Core Idea, Workflow, and Complexity (Cross-Interface Synthesis)

1. **Tier 1 — Linear Subspace & Width (Proposition 1(a), [S01](../scenarios/S01_gemma1_linear_head.md))**: Implicit column-mean centering $\mathbf{P}\mathbf{L} = (\mathbf{P}\mathbf{E})\mathbf{H}$ cancels softmax normalizers and identifies $\mathcal{S}\bmod GL(d)$ and width $d$ in $n \ge d$ queries, $\mathcal{O}(Vn\mu)$ time, and $\mathcal{O}(Vn)$ space (scaling to large $V$ via blocked Gram $\mathcal{O}(Vn^2+n^3)$ as in [S10](../scenarios/S10_gemma3_270m_real_checkpoint_head.md)).
2. **Tier 2 — Final-RMSNorm Gauge Fixing (Proposition 1(b), [S02](../scenarios/S02_gemma1_rmsnorm_gauge_fixing.md))**: Solving $\hat{\mathbf{h}}_j^{\mathsf{T}}\mathbf{M}\hat{\mathbf{h}}_j = 1$ over $n \ge d(d+1)/2$ queries and applying Cholesky factorization $\mathbf{M} = \mathbf{L}_{\mathrm{c}}^{\mathsf{T}}\mathbf{L}_{\mathrm{c}}$ recovers $\mathbf{E}_{\mathrm{eff}}\bmod O(d)$ (raw logits) or $\mathbf{P}\mathbf{E}_{\mathrm{eff}}\bmod O(d)$ (log probabilities) in $\mathcal{O}(Vnd + nd^4)$ time and $\mathcal{O}(d^4+Vd)$ streaming space. Under **unequal** gains (Remark 1), raw row geometry $\mathbf{E}\mathbf{E}^{\mathsf{T}}$ remains masked by unknown $\mathbf{Q}\in O(d)$.
3. **Tier 3 — Public-Base Fine-Tuning Shift (Proposition 5, [S17](../scenarios/S17_public_base_finetuning_shift.md))**: Offline projection $(\mathbf{I}_V-\mathbf{\Pi}_0)\widehat{\mathbf{U}}_1$ isolates $\mathrm{col}((\mathbf{I}_V-\mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E})$ in $\mathcal{O}(Vd^2)$ time and `0` extra queries, while frozen-head LoRA stays invisible.
4. **Internal Layer Boundary**: Under single-model discrete queries, stacked nonlinear attention and GeGLU blocks expose no last-layer differential handle for internal body weights.

## 4. Experimental Results Summary

| Scenario | Scale (`L/d, V`) | Format & Regime | Key Metric | Operational Boundary |
| :---: | :--- | :--- | :--- | :--- |
| [S01](../scenarios/S01_gemma1_linear_head.md) | `6/128, V=512` (`n=288`) | Regime I 8-dec raw / logp | `e_align = 5.76e-10` / `5.77e-10`, $\hat{d}=128$ (gap `>10^8`) | Modulo $GL(d)$ only |
| [S01](../scenarios/S01_gemma1_linear_head.md) | `6/128, V=512` (`n=288`) | Regime I FP64 probs | `e_align = 2.22e-15` (`2.2–2.8e-15` across LAPACK) | Machine SVD floor |
| [S02](../scenarios/S02_gemma1_rmsnorm_gauge_fixing.md) | `2/32, V=128` (`n=1024`, unit gains) | Regime I 8-dec raw / logp | Procrustes `0.223 -> 4.83e-7` (raw), `0.224 -> 4.85e-7` (logp); SiLU `4.82–4.83e-7` | Unequal gains hide raw $\mathbf{E}\mathbf{E}^{\mathsf{T}}$; $\Theta(d^2)$ queries |
| [S17](../scenarios/S17_public_base_finetuning_shift.md) | Any public-base fine-tune | Grey-Box (knows $\mathbf{E}_0$) | Exact orthogonal-complement update column space (`0` extra queries) | Frozen-head LoRA invisible |

> **Hardening Guidance:** Suppress raw logits, avoid full-vocabulary returns, truncate/coarsen normalized probabilities, and disable `logit_bias`.

## 5. Source Code Links

- Linear head & prototype common library: [`code/prototype_family_geglu/exp01_gemma1.py`](../code/prototype_family_geglu/exp01_gemma1.py), [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) (`Transformer` L42, `svd_attack` L155) (SiLU control: [`code/prototype_family_silu_control/exp01_gemma1.py`](../code/prototype_family_silu_control/exp01_gemma1.py))
- Final-RMSNorm quadratic gauge fixing: [`code/prototype_family_geglu/exp11_gauge_fixing.py`](../code/prototype_family_geglu/exp11_gauge_fixing.py) (`qfeat` L15, `procrustes_err` L22) (SiLU control: [`code/prototype_family_silu_control/exp11_gauge_fixing.py`](../code/prototype_family_silu_control/exp11_gauge_fixing.py))
- `d=128` multi-format baseline: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) (`run_model` L548)
