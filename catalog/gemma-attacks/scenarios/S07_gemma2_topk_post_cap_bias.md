# S07: Gemma 2-Style Top-5 Logp + Post-Cap Bias Latent-Reference Refinement

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_gemma2.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 2-style (`4/32`, `6/128`, `c=30`, 4 seeds) | **Enhanced-Control Black-Box (Regime II)** | Class A | `d=32`: `4.00e-7–2.40e-6` (2.64k); `d=128`: `(1.97–5.52)e-5` (37.2k queries) | Sec. 4.3, Thm. 1(c), Table 4 |

## 1. Abstract

When `logit_bias` is applied **after** Gemma 2's soft cap ($\mathbf{s}_{\mathrm{post}}(x,\mathbf{b}) = g_c(\mathbf{z}(x))+\mathbf{b}$), bias no longer probes inside $g_c$, yet an **enhanced-control black-box (Regime II)** caller can still defeat Top-5 output truncation in a single promotion pass (using 1/3 the queries of [S05](S05_gemma2_topk_pre_cap_bias.md)). Subtracting the promotion bias yields the exact capped relative vector $t_i = u_i - u_r$; Theorem 1(c) shows that reconstructing raw logits then reduces to estimating one scalar latent reference $a_x := u_r$ inside the exact open feasible interval $(-c-\min_i t_i,\; c)$ via 16-round alternating refinement (with zero ground-truth access). Across four seeds, alignment reaches `4.00e-7–2.40e-6` at `d=32` and `(1.97–5.52)e-5` at `d=128` (still decreasing at round 16).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Controls — Regime II"]
        X(["Discrete Prefix x"])
        B(["Post-Cap Bias b_p (1 Pass, <= k-1)"])
    end
    subgraph MODEL["2. Gemma 2 Model (Post-Cap Bias)"]
        BODY["Unknown Gemma 2 Decoder"]
        HEAD["TARGET · Pre-Cap Subspace S, d"]
        CAP{{"Soft Cap: u_x = g_c(z_x), c = 30"}}
        ADD{{"Post-Cap Injection: u_x + b"}}
    end
    subgraph REC["3. Top-5 Output & Refinement"]
        OUT(["Top-5 IDs & 8-dec Log Probabilities"])
        REL("Subtract b_p -> t_i = u_i - u_r")
        REF("16-Rd Exact-Interval Fit (Thm. 1c)")
    end
    X --> BODY --> HEAD --> CAP --> ADD --> OUT --> REL --> REF
    B --> ADD
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,B,ADD,REL,REF known
    class HEAD target
    class OUT obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Attacker inputs, post-cap promotion control, and 16-round exact-interval solver · **Red** = Pre-cap target subspace $\mathcal{S}$ · **Amber** = Truncated Top-5 log probabilities.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Theorem 1(c))

Under $\mathbf{s}_{\mathrm{post}}(x,\mathbf{b}) = \mathbf{u}+\mathbf{b}$, promoting a group of $\le k-1$ tokens (excluding unbiased winner $r$) by a single constant $b_{\mathrm{p}}$ keeps $r$ in Top-$k$, so softmax cancellation directly recovers:

$$t_i := (\ell_i - \ell_r) - b_{\mathrm{p}} = u_i - u_r \le 0, \qquad t_r = 0$$

Every raw relative logit then depends on a single unknown scalar $a_x := u_r$ via $z_i - z_r = g_c^{-1}(a_x + t_i) - g_c^{-1}(a_x)$, with strict feasibility $u_i \in (-c, c)$ characterized exactly by:

$$-c - \min_i t_i < a_x < c$$

### Algorithmic Workflow

1. **Single-Pass Promotion Collection**: Query unbiased Top-$k$ to find $r$, then sweep all $V-1$ remaining tokens in $\lceil(V-1)/(k-1)\rceil$ groups with fixed promotion bias $b_{\mathrm{p}}$ (`20` at `d=32`, `60` at `d=128`) to assemble $[\mathbf{t}_1,\dots,\mathbf{t}_n]$.
2. **Blind Feasible Initialization**: Project $a_x^{(0)} = 0$ into $(-c-\min_i t_{x,i},\; c)$ (zero ground truth) and initialize $\mathbf{U}^{(0)}$ via centered thin SVD.
3. **16-Round Multi-Start Refinement**: Alternate 9-start 1D minimization of $\|\mathbf{Q}_\perp\mathbf{P}\,g_c^{-1}(a_x\mathbf{1}+\mathbf{t}_x)\|_2^2$ over the exact feasible interval with thin SVD basis updates.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n\bigl(1 + \lceil\frac{V-1}{k-1}\rceil\bigr) = \Theta(nV/k)$ | One-third the queries of three-bias pre-cap ([S05](S05_gemma2_topk_pre_cap_bias.md)) |
| **Client Time** | $\mathcal{O}\bigl(K(nSVd + Vn\mu)\bigr)$ | Same offline refinement complexity as Algorithm 1 ($K=16$, 9 starts) |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores capped relative score and reconstructed matrices |

## 4. Experimental Results

Evaluated across 8 GeGLU Gemma 2-style prototypes (4 seeds `{13, 23, 43, 63}` per scale, `c=30`, 16 refinement rounds; Table 4):

| Scale (`d, V, n`) | Promotion Bias $b_{\mathrm{p}}$ | Logical Queries $N$ | Coverage Failures | Blind $\hat{d}$ | $e_{\mathrm{align}}$ (4 seeds) | Max $e_{\mathrm{test}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `d=32, V=128, n=80` | `20` | `2,640` | `0` | `32` (all) | `4.00e-7–2.40e-6` | `2.94e-6` |
| `d=128, V=512, n=288` | `60` | `37,152` | `0` | `128` (all) | `(1.97–5.52)e-5` | `6.71e-5` |

> **Reconciling the Apparent Reversal (Sec. 6.1):** Exact zero-bias full log probabilities ([S04](S04_gemma2_full_normalized_scores.md)) already contain $t_i = \ell_i - \ell_r$ in 1 query/prefix. S07 outperforms the archived `4e-3` S04 plateau only because S07 searches each prefix's **exact feasible interval** for 16 rounds rather than the truncated fixed box `[-17.5, 17.5]` for 12 rounds. Moving bias post-cap increases residuals `47–10,000×` relative to pre-cap ([S05](S05_gemma2_topk_pre_cap_bias.md)), but does not eliminate subspace leakage.

## 5. Source Code Links

- Scalar collection & exact-interval refinement: [`code/gemma2_multiseed_restricted/reference_topk_top1.py`](../code/gemma2_multiseed_restricted/reference_topk_top1.py) — `collect_topk_relative` (L135), `feasible_reference` (L197), `refine_latent_references` (L207)
- Batched simulator & refinement runner: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `collect_topk_relative_batch` (L206), `clean_refinement` (L481), `run_model` (L548)
- Multi-seed driver: [`code/gemma2_multiseed_restricted/run_multiseed.py`](../code/gemma2_multiseed_restricted/run_multiseed.py) (L20)
