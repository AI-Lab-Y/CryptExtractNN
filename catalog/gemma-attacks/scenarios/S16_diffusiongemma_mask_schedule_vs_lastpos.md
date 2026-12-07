# S16: DiffusionGemma-Style Mask-Schedule Trajectory vs. Last-Position Head Recovery

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A09](../architectures/A09_diffusiongemma.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| DiffusionGemma-style (`2/32, V=64`, dense bidir. prototype) | **Pure Discrete Black-Box (Regime I)** | Class A | Schedule: **`5.45e-10`** in **2 calls** (192 vecs) vs. Last-Pos: `8.81e-10` in 64 calls | Sec. 4.4, Sec. 6.1, Table 5 |

## 1. Abstract

Non-autoregressive masked-diffusion language models evaluate vocabulary distributions across multiple denoising steps and sequence positions simultaneously. On a reduced dense bidirectional masked-diffusion prototype (`L=2, d=32, V=64`, uncapped; noting official DiffusionGemma uses a Gemma 4 26B MoE encoder–decoder), this **pure discrete black-box (Regime I)** scenario quantifies how trajectory return policies amplify extraction throughput. Returning an 8-step × 12-position synthetic mask schedule delivers `96` correlated full-vocabulary score vectors per API call, recovering $\mathcal{S}$ to `e_align = 5.45e-10` in just **2 API calls**, compared to `8.81e-10` at the 64-call tested budget when only last-position scores are returned.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Masked or Unmasked Prompts"])
    end
    subgraph MODEL["2. Dense Masked-Diffusion Prototype"]
        BODY["2-Layer Bidirectional Denoiser"]
        HEAD["TARGET · Shared Head S Across Steps"]
    end
    subgraph REC["3. Return Policies & Offline SVD"]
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

> **Legend:** **Blue** = Discrete prompts & centered SVD · **Red** = Shared vocabulary subspace $\mathcal{S}$ across all denoising steps/positions · **Amber** = Trajectory (`96×` vector amplification) vs. Last-Position return.

## 3. Core Idea, Workflow, and Complexity

### Core Idea (Shared Head Across Trajectories & Interface Partial Order)

Although bidirectional masked denoising couples earlier and later positions across steps — meaning trajectories cannot generally be emulated by single-position prefix calls (unlike causal models in [S14](S14_recurrentgemma_head_and_decay_spectrum.md)) — **every denoising step and every token position shares the identical readout matrix $\mathbf{E}$**. Stacking all $M_{\mathrm{vec}} = N_{\mathrm{step}} T_{\mathrm{pos}}$ delivered vectors per call produces $n_{\mathrm{vec}} = N_{\mathrm{call}} M_{\mathrm{vec}}$ score columns inside $\mathcal{S}$, collapsing required API call counts whenever $M_{\mathrm{vec}} \gg 1$ ($\mathrm{LastPos} \preceq \mathrm{Trajectory}$).

### Algorithmic Workflow

1. **Trajectory Mode (`diff_query`)**: Issue 2 masked-schedule calls (8 steps × 12 positions = 192 correlated full-vocab logp vectors).
2. **Last-Position Control (`ar_query`)**: Issue 64 unmasked last-position calls (smallest tested budget above the script's $n>d$ rank margin; algebraically 32 linearly independent vectors suffice).
3. **Centered Thin SVD**: Apply implicit vocabulary centering $\mathbf{P}\mathbf{L}$ and extract the top-$d$ ($d=32$) left singular vectors.

### Complexity (Appendix A, Table 10)

Let $M_{\mathrm{vec}}$ denote score vectors delivered per call (`96` for schedule, `1` for last-pos) and $n_{\mathrm{vec}} = N_{\mathrm{call}} M_{\mathrm{vec}}$:

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical API Calls $N_{\mathrm{call}}$** | $\ge \lceil d / M_{\mathrm{vec}} \rceil$ | `2` calls deliver `192` vectors in schedule mode |
| **Client Time** | $\mathcal{O}\bigl(Vn_{\mathrm{vec}}\min(V, n_{\mathrm{vec}})\bigr)$ | Thin SVD on stacked score columns |
| **Client Space** | $\mathcal{O}(Vn_{\mathrm{vec}})$ | Stores delivered full-vocab vectors |

## 4. Experimental Results

GeGLU reduced dense masked-diffusion prototype (`L=2, d=32, V=64`, uncapped; Table 5 & Sec. 6.1):

| Return Interface | Vectors / Call $M_{\mathrm{vec}}$ | API Calls $N_{\mathrm{call}}$ | Total Vectors $n_{\mathrm{vec}}$ | $e_{\mathrm{align}}$ | Rate-Limiting Implication |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Synthetic Mask Schedule (8 steps × 12 pos.)** | `96` | **`2`** | `192` | **`5.45e-10`** | Per-HTTP-call rate limits miss `96×` score-vector amplification |
| **Last Position Only (tested budget)** | `1` | `64` | `64` | `8.81e-10` | Restricting returns increases call cost but does not eliminate leakage |

> **Architecture Note:** Official DiffusionGemma is built on a Gemma 4 26B MoE encoder–decoder; this reduced dense bidirectional prototype specifically isolates the call-amplification mechanism of multi-step trajectory responses.

## 5. Source Code Links

- Primary GeGLU diffusion script: [`code/prototype_family_geglu/exp10_diffusion.py`](../code/prototype_family_geglu/exp10_diffusion.py) — `logp` (L9), `ar_query` (L10), `diff_query` (L13), `eval_fixed` (L19), `masked_cond` (L29)
- Matched SiLU control: [`code/prototype_family_silu_control/exp10_diffusion.py`](../code/prototype_family_silu_control/exp10_diffusion.py)
- Common model & SVD utilities: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `Transformer` (L42), `svd_attack` (L155)
