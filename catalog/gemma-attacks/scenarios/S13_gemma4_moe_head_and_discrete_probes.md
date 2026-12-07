# S13: Gemma 4 MoE-Style Shared Head & Discrete Single-Token Switch Probes

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A06](../architectures/A06_gemma4_moe.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 4 MoE-style (`2/16, V=64`, Top-2 of 6) | **Regime I** (head & raw probes) + **Eval. Control** (norm. AUROC) | Class A & B | Head `6.16e-10`; switch AUROC `0.598–0.733` raw / `0.520–0.689` norm.; no hyperplane fit | Sec. 4.4, Sec. 5.3, Table 5 |

## 1. Abstract

On an uncapped Gemma 4 MoE-style prototype (`L=2, d=16, V=64`, sparse Top-2 of 6 experts per layer), this scenario contrasts surface head exposure against internal sparse-routing extraction under strictly discrete queries. First, **pure discrete black-box (Regime I)** full 8-decimal log probabilities recover the shared vocabulary head cleanly (`e_align = 6.16e-10`), proving sparse routing does not protect the tied readout. Second, testing `1,000` discrete single-token substitutions per position (`200 prefixes × 5 substitutions`) shows strongly position-dependent binary switch-discrimination AUROC (`0.598–0.733` raw $\|\Delta\mathbf{z}\|_2$; `0.520–0.689` under evaluator-assisted ground-truth embedding normalization) and **recovers zero routing hyperplanes**, establishing an empirical negative boundary for tested discrete probes.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Prompts & Single-Token Swaps (1k/pos)"])
    end
    subgraph MODEL["2. Gemma 4 MoE Prototype (Top-2/6)"]
        EMB["Tied Embedding E"]
        MOE["NEG. BOUNDARY · Top-2 Sparse Router"]
        HEAD["TARGET · Shared Linear Head S"]
    end
    subgraph REC["3. Dual Evaluation Branches"]
        OUT(["8-dec Logp (Head) / ||Delta z|| (Swaps)"])
        SVD("Head SVD -> e_align = 6.16e-10")
        PROBE("Switch AUROC Only · 0 Hyperplanes")
    end
    X --> EMB --> MOE --> HEAD --> OUT
    OUT --> SVD
    OUT --> PROBE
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
    class X,SVD known
    class EMB,HEAD target
    class MOE,PROBE neg
    class OUT obs
```

> **Legend:** **Blue** = Discrete queries & head SVD · **Red** = Recovered Class A head $\mathcal{S}$ · **Pink dashed** = Empirical negative boundary (binary switch discrimination only; no routing-hyperplane recovery).

## 3. Core Idea, Workflow, and Complexity

### Core Idea

1. **Shared Head Extraction (Positive)**: Every active expert subset feeds into the same residual stream and tied vocabulary matrix $\mathbf{E}$, so centered SVD ([S01](S01_gemma1_linear_head.md)) transfers unaffected.
2. **Discrete Single-Token Switch Probes (Negative Boundary)**: Unlike out-of-scope continuous hidden-state interpolation that detects piecewise-linear derivative kinks along arbitrary lines, discrete token substitutions jump abruptly across embedding space, confounding ordinary input variation with Top-2 expert-set switches. Measuring $\|\Delta\mathbf{z}\|_2$ (raw logits) and the evaluator-assisted ratio $\|\Delta\mathbf{z}\|_2 / \|\mathbf{E}_{t_{\mathrm{new}},:} - \mathbf{E}_{t_{\mathrm{old}},:}\|_2$ tests whether discrete jumps separate routing switches cleanly.

### Workflow

1. **Head Recovery**: Query $n \ge d$ full 8-dec log probabilities and run centered thin SVD.
2. **Per-Position Substitutions**: Across `P_mo = 200` length-6 prefixes and positions $t \in \{0, 3, 5\}$, apply `M_sub = 5` random single-token substitutions (`1,000` probes/position), record $\|\Delta\mathbf{z}\|_2$, and score AUROC against ground-truth last-layer, last-position unordered Top-2 routing changes.

### Complexity (Appendix A, Table 10)

| Task | Logical Queries $N$ | Client Time | Client Space |
| :--- | :--- | :--- | :--- |
| **Shared Head SVD** | $n \ge d$ | $\mathcal{O}(Vn\mu)$ | $\mathcal{O}(Vn)$ |
| **Discrete MoE Probes (per pos.)** | $P_{\mathrm{mo}}(1 + M_{\mathrm{sub}})$ (`1,200` calls) | $\mathcal{O}\bigl(P_{\mathrm{mo}}M_{\mathrm{sub}}(V + \log(P_{\mathrm{mo}}M_{\mathrm{sub}}))\bigr)$ | $\mathcal{O}(V + P_{\mathrm{mo}}M_{\mathrm{sub}})$ |

## 4. Experimental Results

GeGLU uncapped Gemma 4 MoE-style prototype (`L=2, d=16, V=64`, Top-2 of 6 experts; Table 5 & Sec. 5.3):

- **Class A Shared Head (Positive)**: Full 8-dec logp centered SVD reaches **`e_align = 6.16e-10`**.
- **Class B Discrete Routing-Switch Discrimination (Negative Boundary, 1,000 probes/position)**:

| Substituted Position $t$ | Switch Count | Raw $\|\Delta\mathbf{z}\|_2$ AUROC (requires raw logits) | Truth-Normalized AUROC (evaluator-assisted) | Interpretation |
| :---: | :---: | :---: | :---: | :--- |
| Last token `t=5` | `920 / 1,000` | `0.598` | `0.520` (SiLU: `0.510`) | Near chance; local token jump overwhelms routing switch |
| Middle token `t=3` | `30 / 1,000` | `0.733` | `0.689` | Above-chance descriptive sample AUROC on sparse positives (no CIs) |
| First token `t=0` | `34 / 1,000` | `0.675` | `0.666` | Binary discrimination only — **zero routing hyperplanes fitted** |

> **Distinction from Side Channels:** These results isolate single-model discrete APIs without multi-tenant batching side effects (Hayes et al., 2024) or continuous hidden-state oracles (Lin et al., 2026). Official capped Gemma 4 MoE checkpoints (`c=30`) additionally require soft-cap handling ([S03](S03_gemma2_abs_capped_logits.md)–[S08](S08_gemma2_top1_post_cap_bias.md)) for head extraction.

## 5. Source Code Links

- MoE head recovery prototype (GeGLU): [`code/prototype_family_geglu/exp07_gemma4_moe.py`](../code/prototype_family_geglu/exp07_gemma4_moe.py) — `fwd` (L15), `router_input` (L71) (SiLU control: [`code/prototype_family_silu_control/exp07_gemma4_moe.py`](../code/prototype_family_silu_control/exp07_gemma4_moe.py))
- Per-position discrete substitution AUROC audit: [`code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py`](../code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py) — `auroc` (L24), `run_moe_discrete_audit` (L30)
