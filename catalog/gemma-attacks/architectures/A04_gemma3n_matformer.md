# A04: Gemma 3n (MatFormer) Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S11 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Nested weight-sharing FFN widths, PLE, elastic serving | Regime I · Regime II (paired widths) · Conditional Diag. · Grey-Box | Class A ($\mathcal{S}$) · Class B ($\mathcal{S}_{\mathrm{extra}}$ at `L=1`; masked `L>=2`) · Class C | [S11](../scenarios/S11_gemma3n_matformer_single_and_multilayer.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

Gemma 3n's MatFormer design nests narrow FFN sub-models inside a wider parent checkpoint alongside per-layer embeddings (PLE), creating a sharp **permission-regime divide** ([S11](../scenarios/S11_gemma3n_matformer_single_and_multilayer.md)). Under single-configuration **Regime I** access, only the shared vocabulary head leaks (`5.91e-10`). When elastic serving permits submitting the same discrete prefix to paired wide and narrow weight-sharing configs (**Regime II**), alternating $\beta$-elimination (Proposition 3) removes Final-RMSNorm scaling coupling and isolates the 8 outer FFN channels' projected subspace $\mathcal{S}_{\mathrm{extra}}$ to `2.64e-8` at depth `L=1`. Across multilayer architectures (`L=2, 3, 6`), global width switching propagates earlier-layer perturbations through prefix-dependent Jacobians, masking the last-layer estimator (`0.515–0.755`) unless a privileged final-layer-only toggle is exposed (`2.50e-8–5.96e-6`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Control — Regime I & II"]
        X(["Single or Paired Wide/Narrow Prefix"])
    end
    subgraph MODEL["2. Gemma 3n MatFormer (Uncapped)"]
        SHARED["Shared Trunk: E + Inner 32 + PLE"]
        OUTER["TARGET · Final Outer 8 -> S_extra"]
        EARLY["MASK (L>=2) · Jacobian Spreading"]
        RN{{"RMSNorm: alpha_B(x) != alpha_S(x)"}}
        HEAD["TARGET · Single-Config Head S"]
    end
    subgraph REC["3. Outputs & Dual Recovery"]
        OUT(["Single or Paired 8-dec Logp"])
        A1("Class A: Head SVD -> 5.91e-10")
        B1("Class B: Beta-Elim. -> 2.6e-8 / Masked")
    end
    X --> SHARED --> RN --> HEAD --> OUT
    X --> OUTER --> RN
    X -. "Global switch L>=2" .-> EARLY -. "Spreads outside 8-dim" .-> RN
    OUT --> A1
    OUT --> B1
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,A1,B1 known
    class OUTER,HEAD target
    class EARLY neg
    class OUT obs
    class SHARED,RN internal
```

> **Legend:** **Blue** = Paired prefix queries and estimators · **Red** = Class A head & Class B outer-channel subspace · **Pink dashed** = Multilayer nonlinear Jacobian masking boundary (`L >= 2`).

## 3. Core Idea, Workflow, and Complexity (Cross-Depth Synthesis)

1. **Class A Single-Config Head**: Standard centered SVD recovers $\mathcal{S}$ identically regardless of width nesting or additive PLE (`n >= d`, $\mathcal{O}(Vn\mu)$).
2. **Class B Paired Differential Probing & $\beta$-Elimination (Proposition 3)**: Subtracting centered log probabilities on identical prefixes cancels all shared components (including additive PLE) at `L=1` but leaves a norm-coupling nuisance term $\beta(x)\mathbf{P}\boldsymbol{\ell}_{\mathrm{narrow}}(x)$. Projecting onto $(\mathbf{I}_V - \widehat{\mathbf{U}}\widehat{\mathbf{U}}^{\mathsf{T}})$ solves $\hat{\beta}(x)$ in closed form; 30 alternating rounds run in `2n` queries, $\mathcal{O}(KVnm_{\mathrm{out}})$ truncated-SVD time, and $\mathcal{O}(Vn)$ space.
3. **Multilayer Jacobian Obstruction (`L >= 2`)**: Earlier-layer outer perturbations pass through prefix-dependent nonlinear downstream blocks, leaking energy beyond 8 dimensions ($\sigma_9/\sigma_8$ grows from `0.165` to `0.390`) and masking simple last-layer differencing.
4. **Official Checkpoint Caveats**: Official Gemma 3n text checkpoints additionally employ hidden-state-gated PLE, post-FFN normalization, and a `c=30` final soft cap (invoking A02 soft-cap handling).

## 4. Experimental Results Summary

Uncapped GeGLU MatFormer prototypes (`d=32, V=128, m_S=32, m_B=40, m_out=8`; [S11](../scenarios/S11_gemma3n_matformer_single_and_multilayer.md)):

| Method / Metric | `L=1` | `L=2` | `L=3` | `L=6` |
| :--- | :---: | :---: | :---: | :---: |
| Regime I single wide head $\mathcal{S}$ | `5.91e-10` | — | — | — |
| Regime II naive diff SVD (no $\beta$-elim.) | `7.25e-2` (SiLU `6.87e-2`) | — | — | — |
| **Regime II global switch + $\beta$-elim.** | **`2.64e-8`** | `0.515` | `0.546` | `0.755` |
| Conditional diag.: final-layer-only toggle | `2.64e-8` | `2.50e-8` | `5.96e-6` (SiLU `2.15e-7`) | `2.83e-8` |
| Layer-1 Jacobian spread ratio $\sigma_9/\sigma_8$ | — | `0.165` | `0.255` | `0.390` (SiLU `0.167->0.389`) |

> **Hardening Guidance:** Serve one fixed width per endpoint (or isolate elastic tiers across separate checkpoints without shared weights), and never expose per-layer width toggles.

## 5. Source Code Links

- MatFormer paired recovery & multilayer diagnostics (GeGLU): [`code/prototype_family_geglu/exp04_gemma3n.py`](../code/prototype_family_geglu/exp04_gemma3n.py) (`run` L9, `diff_attack` L20, `forward_outer` L52, `residual_outer` L67, `logp_rows` L78)
- Matched SiLU control: [`code/prototype_family_silu_control/exp04_gemma3n.py`](../code/prototype_family_silu_control/exp04_gemma3n.py)
- Common utilities: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) (`svd_attack` L155, `align_metrics` L166)
