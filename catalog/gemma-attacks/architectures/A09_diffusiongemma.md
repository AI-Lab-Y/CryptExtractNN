# A09: DiffusionGemma Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S16 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Bidirectional masked-diffusion prototype (official: Gemma 4 26B MoE enc–dec) | Pure Black-Box (Regime I) · Grey-Box | Class A ($\mathcal{S}$ + `96×` trajectory call compression) · Class C | [S16](../scenarios/S16_diffusiongemma_mask_schedule_vs_lastpos.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

Masked-diffusion language models predict vocabulary distributions across multiple denoising steps and token positions in parallel. Using a reduced dense bidirectional masked-diffusion prototype (`L=2, d=32, V=64`, uncapped; noting official DiffusionGemma uses a Gemma 4 26B MoE encoder–decoder), this architecture profile highlights **score-vector amplification under trajectory APIs** ([S16](../scenarios/S16_diffusiongemma_mask_schedule_vs_lastpos.md)). Because every denoising step and every sequence position shares the identical tied readout $\mathbf{E}$, exposing an 8-step × 12-position mask schedule delivers `96` full-vocabulary score vectors per API call — recovering $\mathcal{S}$ to `e_align = 5.45e-10` in just **2 API calls**, versus `8.81e-10` under the 64-call tested last-position budget.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Masked or Unmasked Prompts"])
    end
    subgraph MODEL["2. Masked-Diffusion Prototype"]
        BODY["2-Layer Bidir. Denoiser (Off.: 26B MoE)"]
        HEAD["TARGET · Shared Head S Across Steps"]
    end
    subgraph REC["3. Return Policy & Offline SVD"]
        TRAJ(["Schedule: 96 Vecs/Call (2 Calls)"])
        LAST(["Last-Pos: 1 Vec/Call (64 Calls)"])
        SVD("Stack Delivered Vecs -> Centered SVD")
    end
    X --> BODY --> HEAD
    HEAD --> TRAJ --> SVD
    HEAD --> LAST --> SVD
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,SVD known
    class HEAD target
    class TRAJ,LAST obs
    class BODY internal
```

> **Legend:** **Blue** = Discrete prompts & centered SVD · **Red** = Shared tied vocabulary head $\mathcal{S}$ · **Amber** = Trajectory (`96×` amplification) vs. Last-Position return policy.

## 3. Core Idea, Workflow, and Complexity

1. **Cross-Step & Cross-Position Subspace Pooling**: Every `(step, position)` readout vector lies in the same $d$-dimensional subspace $\mathcal{S}$, so stacking $n_{\mathrm{vec}} = N_{\mathrm{call}} M_{\mathrm{vec}}$ delivered columns and running centered thin SVD recovers $\mathcal{S}$ in $N_{\mathrm{call}} \ge \lceil d / M_{\mathrm{vec}} \rceil$ calls, $\mathcal{O}\bigl(Vn_{\mathrm{vec}}\min(V, n_{\mathrm{vec}})\bigr)$ time, and $\mathcal{O}(Vn_{\mathrm{vec}})$ space.
2. **Bidirectional vs. Causal Multi-Position Semantics (Sec. 6.1)**: Unlike causal recurrences ([A07](A07_recurrentgemma_rglru.md)) where multi-position output is pure prefix batching, bidirectional masked diffusion lets later tokens influence earlier scores, making trajectory outputs genuinely richer than single-position calls ($\mathrm{LastPos} \preceq \mathrm{Trajectory}$).
3. **Grey-Box Adaptation**: Any fine-tuning shift atop a public base follows [S17](../scenarios/S17_public_base_finetuning_shift.md) with zero extra queries.

## 4. Experimental Results Summary

GeGLU reduced dense bidirectional masked-diffusion prototype (`L=2, d=32, V=64`, uncapped; [S16](../scenarios/S16_diffusiongemma_mask_schedule_vs_lastpos.md)):

| Return Policy | Vectors / Call $M_{\mathrm{vec}}$ | API Calls $N_{\mathrm{call}}$ | Total Vectors $n_{\mathrm{vec}}$ | $e_{\mathrm{align}}$ | Engineering Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **8-Step × 12-Pos Mask Schedule** | `96` | **`2`** | `192` | **`5.45e-10`** | HTTP-call rate limits miss `96×` vector throughput |
| **Last Position Only (tested)** | `1` | `64` | `64` | `8.81e-10` | Cuts per-call delivery `96×`, but high budgets still leak $\mathcal{S}$ |

> **Hardening Guidance:** Return final unmasked discrete outputs (or last-position truncated scores only), never expose intermediate denoising-step full-vocabulary distributions, and meter rate limits by **score vectors delivered** rather than raw HTTP calls alone. Official DiffusionGemma (Gemma 4 26B MoE encoder–decoder) additionally inherits A02/A06 readout considerations if capped.

## 5. Source Code Links

- Primary GeGLU diffusion prototype: [`code/prototype_family_geglu/exp10_diffusion.py`](../code/prototype_family_geglu/exp10_diffusion.py) (`logp` L9, `ar_query` L10, `diff_query` L13, `eval_fixed` L19, `masked_cond` L29)
- Matched SiLU control: [`code/prototype_family_silu_control/exp10_diffusion.py`](../code/prototype_family_silu_control/exp10_diffusion.py)
- Common prototype model & SVD: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) (`Transformer` L42, `svd_attack` L155)
