# A06: Gemma 4 MoE Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S13 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Sparse Top-2 (of 6) expert routing, tied vocabulary head | Regime I · Eval. Control (Negative Boundary) · Grey-Box | Class A ($\mathcal{S}$ exposed) · Class B (no hyperplane fit) · Class C | [S13](../scenarios/S13_gemma4_moe_head_and_discrete_probes.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

Gemma 4 MoE replaces dense FFNs with sparse Top-2 (of 6) routed experts per layer. On an uncapped reduced prototype (`L=2, d=16, V=64`; [S13](../scenarios/S13_gemma4_moe_head_and_discrete_probes.md)), discrete-only queries reveal a stark contrast between surface and internal confidentiality: **pure discrete black-box (Regime I)** full 8-dec log probabilities still recover the shared vocabulary head cleanly (`e_align = 6.16e-10`), whereas `1,000` single-token substitutions per position exhibit strongly position-dependent binary switch-discrimination AUROC (`0.598–0.733` raw $\|\Delta\mathbf{z}\|_2$; `0.520–0.689` under evaluator-assisted ground-truth embedding normalization) and **fail to fit any routing hyperplanes**.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Prompts & Single-Token Swaps"])
    end
    subgraph MODEL["2. Gemma 4 MoE Family (Top-2 / 6)"]
        EMB["Tied Embedding E"]
        MOE["NEG. BOUNDARY · Top-2 Sparse Router"]
        HEAD["TARGET · Shared Linear Head S"]
    end
    subgraph REC["3. Positive Head vs. Negative Routing"]
        OUT(["8-dec Logp (Head) / ||Delta z|| (Swaps)"])
        A1("Class A: Head SVD -> 6.16e-10")
        B1("Class B: AUROC Only · 0 Hyperplanes")
    end
    X --> EMB --> MOE --> HEAD --> OUT
    OUT --> A1
    OUT --> B1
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
    class X,A1 known
    class EMB,HEAD target
    class MOE,B1 neg
    class OUT obs
```

> **Legend:** **Blue** = Discrete prompts & head SVD · **Red** = Recovered shared head $\mathcal{S}$ · **Pink dashed** = Empirical negative boundary for sparse routing hyperplanes.

## 3. Core Idea, Workflow, and Complexity

1. **Class A Shared Head (Positive)**: All sparse expert paths converge into the same tied vocabulary readout $\mathbf{z}=\mathbf{E}\mathbf{h}$, so centered thin SVD recovers $\mathcal{S}$ in $n \ge d$ queries and $\mathcal{O}(Vn\mu)$ time (official capped `c=30` checkpoints additionally invoke A02 soft-cap protocols; frozen-head expert fine-tuning stays invisible to [S17](../scenarios/S17_public_base_finetuning_shift.md)).
2. **Class B Discrete Single-Token Switch Probes (Negative Boundary)**: Evaluating `P_mo = 200` prefixes × `M_sub = 5` substitutions per position ($P_{\mathrm{mo}}(1+M_{\mathrm{sub}})$ calls, $\mathcal{O}(P_{\mathrm{mo}}M_{\mathrm{sub}}(V+\log(P_{\mathrm{mo}}M_{\mathrm{sub}})))$ time) tests whether discrete jumps distinguish last-layer Top-2 switches. Because discrete tokens cannot be perturbed infinitesimally across a routing boundary, input embedding leaps confound routing transitions, leaving routing hyperplanes unrecovered.

## 4. Experimental Results Summary

GeGLU uncapped Gemma 4 MoE-style prototype (`L=2, d=16, V=64`, Top-2 of 6 experts; [S13](../scenarios/S13_gemma4_moe_head_and_discrete_probes.md)):

| Target & Position | Positive Switches | Metric / AUROC | Evidential Verdict |
| :--- | :---: | :---: | :--- |
| **Class A Shared Head $\mathcal{S}$** | — | **`e_align = 6.16e-10`** | Positive recovery confirmed |
| Class B Switch Probe (`t=5`, last token) | `920 / 1,000` | Raw `0.598` / Norm. `0.520` (SiLU `0.510`) | Negative boundary (near random) |
| Class B Switch Probe (`t=3`, middle) | `30 / 1,000` | Raw `0.733` / Norm. `0.689` | Descriptive AUROC on sparse draws; no hyperplane |
| Class B Switch Probe (`t=0`, first) | `34 / 1,000` | Raw `0.675` / Norm. `0.666` | Binary discrimination only; no hyperplane |

> **Hardening Guidance:** Apply Class A readout protections (disable raw logits and `logit_bias`, coarsen/truncate scores) and maintain strict multi-tenant batching isolation to prevent external side-channel leakage.

## 5. Source Code Links

- MoE head recovery script (GeGLU): [`code/prototype_family_geglu/exp07_gemma4_moe.py`](../code/prototype_family_geglu/exp07_gemma4_moe.py) (`fwd` L15, `router_input` L71) (SiLU control: [`code/prototype_family_silu_control/exp07_gemma4_moe.py`](../code/prototype_family_silu_control/exp07_gemma4_moe.py))
- Discrete single-token substitution AUROC audit: [`code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py`](../code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py) (`auroc` L24, `run_moe_discrete_audit` L30)
