# S17: Public-Base Private Fine-Tuning Incremental Shift Projection (Class C)

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture View](../02_model_architectures_index.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Result | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Any tied Gemma service fine-tuned from public $\mathbf{E}_0$ | **Grey-Box** (white-box $\mathbf{E}_0$ + black-box API) | Class C | Exact column space $\mathrm{col}((\mathbf{I}_V-\mathbf{\Pi}_0)\mathbf{P}\Delta\mathbf{E})$ & blind spot (0 extra queries) | Sec. 7.1, Prop. 5 |

## 1. Abstract

Many commercial services initialize from an open-weight Gemma checkpoint $\mathbf{E}_0$ and apply private fine-tuning or LoRA adaptation before serving a discrete API. In this **grey-box** setting — where the adversary knows $\mathbf{E}_0$ verbatim and queries the fine-tuned endpoint via any Class A head-recovery protocol ([S01](S01_gemma1_linear_head.md)–[S16](S16_diffusiongemma_mask_schedule_vs_lastpos.md)) — the practically confidential asset is the incremental update $\Delta\mathbf{E} = \mathbf{E}_1 - \mathbf{E}_0$. Proposition 5 provides an exact algebraic characterization requiring **zero additional API queries** and $\mathcal{O}(Vd^2)$ offline computation: projecting the recovered fine-tuned basis $\widehat{\mathbf{U}}_1$ orthogonally to the public base subspace $\mathcal{S}_0$ reveals the exact **column space** $\mathrm{col}\bigl((\mathbf{I}_V-\mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E}\bigr)$ (without scalar scale or individual entries), while proving that any update in $\mathbf{E}_1 = \mathbf{E}_0\mathbf{G} + \mathbf{1}\mathbf{a}^{\mathsf{T}}$ (including frozen-head LoRA, $\Delta\mathbf{E}=\mathbf{0}$) lies in an exact head-space blind spot.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Grey-Box Prior & Class A Queries"]
        BASE(["Public Base E_0 -> Known S_0, Pi_0"])
        Q(["Class A API Queries (S01-S16)"])
    end
    subgraph MODEL["2. Privately Fine-Tuned Service"]
        SERV["TARGET · Adapted Head E_1 = E_0 + dE"]
    end
    subgraph REC["3. Zero-Query Projection & Blind Spot"]
        S1(["Recovered Adapted Basis U_hat_1"])
        PROJ("Offline: (I_V - Pi_0)·U_hat_1 -> SVD")
        LEAK["EXPOSED · col((I_V - Pi_0)·P·dE)"]
        BLIND["BLIND SPOT · Frozen-Head LoRA"]
    end
    Q --> SERV --> S1 --> PROJ
    BASE --> PROJ
    PROJ --> LEAK
    SERV -. "If dE = 0 or in S_0" .-> BLIND
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class BASE,Q,PROJ known
    class SERV,LEAK target
    class S1 obs
    class BLIND neg
```

> **Legend:** **Blue** = Public base $\mathbf{E}_0$, upstream Class A queries, and offline projector · **Red** = Private update $\Delta\mathbf{E}$ and its exposed orthogonal-complement column space · **Pink dashed** = Exact subspace-preserving blind spot (e.g., frozen-head LoRA).

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 5)

Let $\mathcal{S}_0 = \mathrm{col}(\mathbf{P}\mathbf{E}_0)$ have full column rank $d$ with orthogonal projector $\mathbf{\Pi}_0 = \mathbf{U}_0\mathbf{U}_0^{\mathsf{T}}$, so $(\mathbf{I}_V-\mathbf{\Pi}_0)\mathbf{P}\mathbf{E}_0 = \mathbf{0}$. For $\mathbf{E}_1 = \mathbf{E}_0 + \Delta\mathbf{E}$ on the same vocabulary indexing:

1. **Orthogonal-Complement Leakage Identity (Prop. 5(a))**:
   $$(\mathbf{I}_V - \mathbf{\Pi}_0)\mathbf{P}\mathbf{E}_1 = (\mathbf{I}_V - \mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E} \quad\Longrightarrow\quad (\mathbf{I}_V - \mathbf{\Pi}_0)\mathcal{S}_1 = \mathrm{col}\bigl((\mathbf{I}_V - \mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E}\bigr)$$
   Observing $\mathcal{S}_1 \not\subseteq \mathcal{S}_0$ proves $\Delta\mathbf{E} \neq \mathbf{0}$ and exposes this exact projected column space (though rescaling $\mathbf{E}_1$ preserves $\mathcal{S}_1$, leaving scale and raw entries undetermined).
2. **Exact Subspace-Preserving Blind Spot (Prop. 5(b))**:
   $$\mathcal{S}_1 = \mathcal{S}_0 \iff \exists\,\mathbf{G}\in GL(d),\,\mathbf{a}\in\mathbb{R}^d \text{ such that } \mathbf{E}_1 = \mathbf{E}_0\mathbf{G} + \mathbf{1}\mathbf{a}^{\mathsf{T}}$$
   Equivalently, $\Delta\mathbf{E} = \mathbf{E}_0(\mathbf{G}-\mathbf{I}_d) + \mathbf{1}\mathbf{a}^{\mathsf{T}}$. Any adaptation freezing the tied embedding table ($\Delta\mathbf{E} = \mathbf{0}$, e.g., internal-only LoRA) satisfies $\mathcal{S}_1 = \mathcal{S}_0$ identically.

### Algorithmic Workflow (Offline Post-Processing)

1. **Offline Base Orthonormalization**: Load public $\mathbf{E}_0\in\mathbb{R}^{V\times d}$ and compute orthonormal basis $\mathbf{U}_0$ of $\mathbf{P}\mathbf{E}_0$ via thin QR/SVD.
2. **Upstream Class A Recovery**: Extract adapted basis $\widehat{\mathbf{U}}_1\in\mathbb{R}^{V\times d}$ from the hosted service using any matching Class A attack ([S01](S01_gemma1_linear_head.md)–[S16](S16_diffusiongemma_mask_schedule_vs_lastpos.md)).
3. **Implicit Orthogonal-Complement Extraction**: Compute $\mathbf{R}_\perp = \widehat{\mathbf{U}}_1 - \mathbf{U}_0(\mathbf{U}_0^{\mathsf{T}}\widehat{\mathbf{U}}_1)$ (without forming $\mathbf{\Pi}_0\in\mathbb{R}^{V\times V}$) and run thin SVD to certify shift above interface noise and extract the projected update subspace.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Extra Logical Queries $N$** | **`0` extra queries** | Reuses Class A recovered basis directly |
| **Client Time** | $\mathcal{O}(Vd^2)$ | Orthonormalization of $\mathbf{P}\mathbf{E}_0$, implicit projection, and $V \times d$ thin SVD |
| **Client Space** | $\mathcal{O}(Vd)$ | Stores $\mathbf{U}_0$ and $\widehat{\mathbf{U}}_1$ only |

## 4. Operational Implications & Evidential Scope

- **Evidential Status**: Because the paper evaluates reduced-scale prototypes and an unmodified public checkpoint (`google/gemma-3-270m`) rather than a privately fine-tuned commercial endpoint, Proposition 5 establishes the **exact algebraic mechanism** governing incremental head exposure rather than empirical residuals on a specific proprietary fine-tune.
- **Frozen-Head LoRA / Internal Adapters**: Completely invariant under Class A head-subspace extraction ($\mathcal{S}_1 = \mathcal{S}_0$); internal adapter leakage occurs only if separate behavioral drift or Regime II internal controls ([S11](S11_gemma3n_matformer_single_and_multilayer.md), [S14](S14_recurrentgemma_head_and_decay_spectrum.md)) are exposed.
- **Adapted Tied Heads**: Continual pretraining, full fine-tuning, or vocabulary-head updates that leave $\mathcal{S}_0 + \mathrm{span}(\mathbf{1})$ expose their orthogonal-complement column space directly; certifying a genuine shift on finite transcripts requires bounding rounding and soft-cap estimation residuals.

## 5. Source Code Links

This scenario is an $\mathcal{O}(Vd^2)$ offline post-processing layer over any upstream Class A basis-recovery script:
- Reduced-scale Class A basis extraction & alignment: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `svd_attack` (L155), `align_metrics` (L166)
- Large-vocabulary (`V=262k`) implicit orthogonal projection & basis comparison reference: [`code/gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py`](../code/gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py) — `recover_right_subspace` (L427), `truth_equivalence` (L474)
- Soft-capped Gemma 2 upstream Class A basis recovery: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `full_output_scenarios` (L378), `clean_refinement` (L481)
