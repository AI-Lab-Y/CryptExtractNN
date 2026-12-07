# A02: Gemma 2 Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S03–S08 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Final tanh soft cap (`c=30`), attn soft cap, sandwich RMSNorm | Regime I · Regime II (`logit_bias`) · Grey-Box | Class A (pre-cap $\mathcal{S}$, $d$, raw $\mathbf{z}_x$) · Class C (shift) | [S03](../scenarios/S03_gemma2_abs_capped_logits.md)–[S08](../scenarios/S08_gemma2_top1_post_cap_bias.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

Gemma 2 places the pointwise final soft cap $g_c(z) = c\tanh(z/c)$ ($c=30$) between the tied linear head and softmax. Across **six discrete black-box interfaces** ([S03](../scenarios/S03_gemma2_abs_capped_logits.md)–[S08](../scenarios/S08_gemma2_top1_post_cap_bias.md)) evaluated over four random seeds at `d=32` and `d=128`, the pre-cap centered subspace $\mathcal{S} = \mathrm{col}(\mathbf{P}\mathbf{E})$ remains recoverable through the nonlinearity, but risk stratifies sharply by **observation stage** and **`logit_bias` placement**: absolute capped logits invert in closed form (`5.9e-10`), pre-cap bias penetrates $g_c$ to `3.5–8.5e-9` even under Top-1 IDs, and post-cap bias or full normalized log probabilities reduce to exact-interval latent-reference refinement (`4.0e-7–5.5e-5`). Across every matched pair, **bias placement outweighs output length by `47–15,840×`**.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I & II"]
        X(["Discrete Prefix x"])
        PRE_B(["Pre-Cap Bias (S05/S06)"])
        POST_B(["Post-Cap Bias (S07/S08)"])
    end
    subgraph MODEL["2. Gemma 2 Readout Pipeline (c = 30)"]
        BODY["Local/Global Attn + Sandwich Norm"]
        HEAD["TARGET · Pre-Cap Subspace S, d"]
        ADD_PRE{{"Pre-Cap Injection: z + b"}}
        CAP{{"Soft Cap: g_c(·) = c·tanh(·/c)"}}
        ADD_POST{{"Post-Cap Injection: u + b"}}
    end
    subgraph REC["3. Four Extraction Pathways"]
        M1(["S03 Abs. Cap -> 5.9e-10"])
        M2(["S04 Full Logp -> 3.95e-5"])
        M3(["S05/06 Pre-Cap -> 3.5e-9"])
        M4(["S07/08 Post-Cap -> 2.0e-5"])
    end
    X --> BODY --> HEAD --> ADD_PRE --> CAP --> ADD_POST
    PRE_B --> ADD_PRE
    POST_B --> ADD_POST
    CAP --> M1
    CAP --> M2
    ADD_POST --> M3
    ADD_POST --> M4
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,PRE_B,POST_B,ADD_PRE,ADD_POST known
    class HEAD target
    class M1,M2,M3,M4 obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Discrete inputs and pre-/post-cap bias injection points · **Red** = Pre-cap target subspace $\mathcal{S}$ · **Amber** = Four distinct extraction pathways spanning S03–S08.

## 3. Core Idea, Workflow, and Complexity (Unified Across Interfaces)

1. **Absolute Capped Logits (Prop. 2(a), [S03](../scenarios/S03_gemma2_abs_capped_logits.md))**: No softmax shift -> pointwise $g_c^{-1}(u) = c\,\mathrm{arctanh}(u/c)$ + centered SVD in $n\ge d$ queries and $\mathcal{O}(Vn\mu)$ time.
2. **Full Normalized Logp/Probs (Prop. 2(b) & Alg. 1, [S04](../scenarios/S04_gemma2_full_normalized_scores.md))**: Softmax shift enters after $g_c$; alternate 1D offset optimization over exact feasible domain $(-c-\min_i \ell_{x,i},\; c-\max_i \ell_{x,i})$ with SVD updates in $n>d$ queries and $\mathcal{O}(K(nSVd + Vn\mu))$ time.
3. **Pre-Cap `logit_bias` (Thm. 1(a)-(b), [S05](../scenarios/S05_gemma2_topk_pre_cap_bias.md), [S06](../scenarios/S06_gemma2_top1_pre_cap_bias.md))**: Probes directly inside $g_c$ — Top-$k$ three-bias differences are globally injective for absolute $z_i$ ($\Theta(nV/k)$ calls), while Top-1 bisection exploits strict monotonicity to extract $z_r - z_i$ without needing $c$ or $\mathrm{arctanh}$ ($\Theta(nVq)$ calls).
4. **Post-Cap `logit_bias` (Thm. 1(c), [S07](../scenarios/S07_gemma2_topk_post_cap_bias.md), [S08](../scenarios/S08_gemma2_top1_post_cap_bias.md))**: Top-$k$ single-pass promotion ($\Theta(nV/k)$) and Top-1 bisection ($\Theta(nVq)$) recover the identical capped relative vector $t_i = u_i - u_r$ and execute identical 16-round exact-interval refinement over $(-c-\min_i t_i, c)$.
5. **Interface Partial Order (Sec. 6.1)**: Exact zero-bias full logp simulates every post-cap biased distribution via request mapping, whereas pre-cap bias genuinely enlarges observable information inside $g_c$.

## 4. Experimental Results Summary (4 Seeds × 2 Scales)

GeGLU prototypes (`c=30`, seeds `{13, 23, 43, 63}`, `d=32` with `V=128`, `d=128` with `V=512, n=288`):

| Scenario | Interface & Regime | `d=32` $e_{\mathrm{align}}$ (Queries) | `d=128` $e_{\mathrm{align}}$ (4 Seeds) | `d=128` Max $e_{\mathrm{test}}$ | `d=128` Queries |
| :---: | :--- | :---: | :---: | :---: | :---: |
| [S03](../scenarios/S03_gemma2_abs_capped_logits.md) | Regime I Abs. capped 8-dec | `6.30e-10` (`256`) | `[5.92, 5.96]e-10` | `8.09e-10` | `288` |
| [S04](../scenarios/S04_gemma2_full_normalized_scores.md) | Regime I Naive linear SVD | — | `[2.08, 2.14]e-2` | `2.90e-2` | `288` |
| [S04](../scenarios/S04_gemma2_full_normalized_scores.md) | Regime I Full logp/prob (fixed box, 12 rds) | `4.63e-9` (`256`) | `[3.94, 4.78]e-3` | `6.61e-3` | `288` |
| [S04](../scenarios/S04_gemma2_full_normalized_scores.md) | Regime I Full logp (exact interval, 12 rds) | — | `3.95e-5` (seed 13) | — | `288` |
| [S05](../scenarios/S05_gemma2_topk_pre_cap_bias.md) | Regime II Top-5 + Pre-cap bias | `(6.17–6.45)e-9` (`8,000`) | `(5.43–5.51)e-9` | `7.39e-9` | `111,744` |
| [S06](../scenarios/S06_gemma2_top1_pre_cap_bias.md) | Regime II Top-1 + Pre-cap bias | `(8.29–8.52)e-9` (`284,560`) | **`(3.49–3.50)e-9`** | **`4.74e-9`** | `4,415,328` |
| [S07](../scenarios/S07_gemma2_topk_post_cap_bias.md) | Regime II Top-5 + Post-cap bias (16 rds) | `4.00e-7–2.40e-6` (`2,640`) | `(1.97–5.52)e-5` | `6.71e-5` | `37,152` |
| [S08](../scenarios/S08_gemma2_top1_post_cap_bias.md) | Regime II Top-1 + Post-cap bias (16 rds) | `4.00e-7–2.40e-6` (`284,560`) | `(1.97–5.52)e-5` | `6.71e-5` | `4,415,328` |

> **Deployment Boundary & Defense:** Random-weight runs have `0%` entries exceeding `c=30` ($\max|\mathbf{z}| \le 26.39$); strongly saturated real Gemma 2 checkpoints ($|z|\gg c$) remain open. Primary defense: remove `logit_bias` (or enforce strictly post-cap injection), suppress absolute capped logits, and truncate/coarsen full probability outputs.

## 5. Source Code Links

- `d=32` full-output & alternating solver: [`code/prototype_family_geglu/exp02_gemma2.py`](../code/prototype_family_geglu/exp02_gemma2.py) (`alternating` L28, `alternating_v3` L64) (SiLU control: [`code/prototype_family_silu_control/exp02_gemma2.py`](../code/prototype_family_silu_control/exp02_gemma2.py))
- Scalar Top-5 / Top-1 oracle: [`code/gemma2_multiseed_restricted/reference_topk_top1.py`](../code/gemma2_multiseed_restricted/reference_topk_top1.py) (L28–L392)
- Batched simulator, dual-scale driver & multi-seed runner: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) (L92–L771), [`code/gemma2_multiseed_restricted/run_multiseed.py`](../code/gemma2_multiseed_restricted/run_multiseed.py) (L20), [`code/gemma2_multiseed_restricted/validate_results.py`](../code/gemma2_multiseed_restricted/validate_results.py) (L35)
- `d=128` exact feasible-domain ablation: [`code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py`](../code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py) (`run_gemma2_feasible_box_audit` L79)
