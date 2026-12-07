# A08: PaliGemma 2 Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S15 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| 2-pos bidirectional prefix mask + Gemma 2 `c=30` soft-capped backbone | Regime I (+ A02 Regime II transfer) · Grey-Box | Class A (pre-cap $\mathcal{S}$) · Class C (shift) | [S15](../scenarios/S15_paligemma2_bidirectional_prefix_head.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

PaliGemma 2 adapts the Gemma 2 `c=30` soft-capped backbone into a Prefix-LM by applying bidirectional attention across prefix positions and causal attention across subsequent generation positions. Excluding continuous vision embeddings, **pure discrete text-only black-box (Regime I)** evaluation on a 2-position bidirectional-prefix prototype (`L=4, d=32, V=128`; [S15](../scenarios/S15_paligemma2_bidirectional_prefix_head.md)) shows that Gemma 2's closed-form $\mathrm{arctanh}$ inversion transfers verbatim (`e_align = 6.33e-10`). Consequently, the entire A02 Gemma 2 soft-cap attack and defense taxonomy — as well as grey-box fine-tuning shift projection ([S17](../scenarios/S17_public_base_finetuning_shift.md)) — applies unchanged to PaliGemma 2's text endpoint.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Text Only"]
        X(["Discrete Text Prefixes (No Vision)"])
        K("Known Cap Constant: c = 30")
    end
    subgraph MODEL["2. PaliGemma 2 Text Backbone"]
        BODY["2-Pos Bidir. Prefix + Causal Suffix"]
        HEAD["TARGET · Pre-Cap Head S = col(P·E)"]
        CAP{{"Soft Cap: g_c(z) = c·tanh(z/c)"}}
    end
    subgraph REC["3. Tested Transfer & Inherited A02"]
        OUT(["Tested S15: Abs. Capped -> 6.33e-10"])
        INHERIT("Inherited A02: Logp & Bias (S04-S08)")
    end
    X --> BODY --> HEAD --> CAP --> OUT
    CAP -. "Same soft-cap head" .-> INHERIT
    K -. "Direct inverse" .-> OUT
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,INHERIT known
    class HEAD target
    class OUT obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Text-only discrete queries, cap prior, and inherited A02 protocols · **Red** = Pre-cap target subspace $\mathcal{S}$ · **Amber** = Tested absolute capped logit response.

## 3. Core Idea, Workflow, and Complexity

1. **Upstream Mask Transparency**: Bidirectional self-attention over prefix tokens operates exclusively prior to the terminal readout $\mathbf{u} = g_c(\mathbf{E}\mathbf{h})$. As long as discrete prompts produce full-rank final hidden states, readout extraction is unaffected.
2. **Verbatim Gemma 2 Transfer**: Under absolute capped logits ([S15](../scenarios/S15_paligemma2_bidirectional_prefix_head.md)), pointwise $c\,\mathrm{arctanh}(u/c)$ + centered thin SVD recovers $\mathcal{S}$ in $n\ge d$ queries, $\mathcal{O}(Vn\mu)$ time, and $\mathcal{O}(Vn)$ space. Under normalized or biased APIs, [S04](../scenarios/S04_gemma2_full_normalized_scores.md)–[S08](../scenarios/S08_gemma2_top1_post_cap_bias.md) transfer directly.
3. **Threat-Model Boundary**: Continuous image-encoder embeddings and cross-modal feature injection lie strictly outside this discrete-input catalog.

## 4. Experimental Results Summary

GeGLU PaliGemma 2-style text-only prototype (`L=4, d=32, V=128`, 2-pos bidirectional prefix, `c=30`; [S15](../scenarios/S15_paligemma2_bidirectional_prefix_head.md)):

| Architecture Prototype | Attention Mask | Return Format | $e_{\mathrm{align}}$ | Finding |
| :--- | :--- | :--- | :---: | :--- |
| **PaliGemma 2-style (`4/32, V=128`)** | 2-pos bidirectional + causal | 8-dec absolute capped logits | **`6.33e-10`** | Verbatim soft-cap transfer |
| Baseline: Gemma 2-style (`4/32`, [S03](../scenarios/S03_gemma2_abs_capped_logits.md)) | Full causal | 8-dec absolute capped logits | `6.30e-10` | Identical precision floor |

> **Hardening Guidance:** Mirror A02 controls — disable absolute capped logits, remove `logit_bias` (or enforce strictly post-cap placement), coarsen/truncate probabilities, and isolate any internal continuous vision-feature endpoints.

## 5. Source Code Links

- Primary GeGLU script: [`code/prototype_family_geglu/exp09_paligemma.py`](../code/prototype_family_geglu/exp09_paligemma.py) (SiLU control: [`code/prototype_family_silu_control/exp09_paligemma.py`](../code/prototype_family_silu_control/exp09_paligemma.py))
- Common prototype model & SVD: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) (`Transformer` L42, `svd_attack` L155)
