# S08: Gemma 2-Style Top-1 ID + Post-Cap Bias Bisection & Refinement

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_gemma2.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 2-style (`4/32`, `6/128`, `c=30`, 4 seeds) | **Enhanced-Control Black-Box (Regime II)** | Class A | Matches S07 (`4.00e-7–2.40e-6` at `d=32`, `(1.97–5.52)e-5` at `d=128`) at `119×` queries | Sec. 4.3, Thm. 1(c), Table 4 |

## 1. Abstract

Under a deterministic greedy **Top-1 token ID** endpoint with real-valued **post-cap** `logit_bias` ($\mathbf{s}_{\mathrm{post}}(x,\mathbf{b}) = g_c(\mathbf{z}) + \mathbf{b}$), an **enhanced-control black-box (Regime II)** adversary bisects each non-winner token's winning threshold $\tilde{b}_i^\star = u_r - u_i = -t_i$. Theorem 1(c) establishes exact observable equivalence with Top-5 post-cap ([S07](S07_gemma2_topk_post_cap_bias.md)): both interfaces reconstruct the identical capped relative score matrix $[t_{x,i}]$ and run the exact same 16-round exact-interval latent-reference refinement. Empirically, S08 matches S07 nearly bit-for-bit across all 8 models (`(1.97–5.52)e-5` at `d=128`), while requiring **`119×`** more logical queries (`4,415,328` vs. `37,152`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Controls — Regime II"]
        X(["Discrete Prefix x"])
        B(["Post-Cap Single-Token Bias b"])
    end
    subgraph MODEL["2. Gemma 2 Model (Post-Cap Bias)"]
        BODY["Unknown Gemma 2 Decoder"]
        HEAD["TARGET · Pre-Cap Subspace S, d"]
        CAP{{"Soft Cap: u_x = g_c(z_x), c = 30"}}
        ADD{{"Post-Cap Injection: u_x + b·e_i"}}
    end
    subgraph REC["3. Top-1 Output & Refinement"]
        OUT(["Greedy Top-1 Token ID Only"])
        BISECT("q-Step Bisection -> t_i = u_i - u_r")
        REF("16-Rd Exact-Interval Fit (Same as S07)")
    end
    X --> BODY --> HEAD --> CAP --> ADD --> OUT --> BISECT --> REF
    B --> ADD
    BISECT -. "Adaptive midpoint" .-> B
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,B,ADD,BISECT,REF known
    class HEAD target
    class OUT obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Attacker inputs, post-cap bisection loop, and exact-interval refinement · **Red** = Pre-cap target subspace $\mathcal{S}$ · **Amber** = Deterministic Top-1 token ID only.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Theorem 1(c) Equivalence)

Applying scalar post-cap bias $b \ge 0$ solely to token $i \neq r$ beats unbiased Top-1 winner $r$ iff:

$$u_i + b > u_r \iff b > \tilde{b}_i^\star := u_r - u_i = -t_i$$

Thus, up to negligible finite-bisection precision ($\le B/2^{q+1} \approx 3\times 10^{-8}$, orders of magnitude below the 16-round refinement residual), Top-1 post-cap recovers the exact same observable vector $\mathbf{t}_x$ as Top-5 post-cap ([S07](S07_gemma2_topk_post_cap_bias.md)).

### Algorithmic Workflow

1. **Stage 1 (Post-Cap Bisection)**: Locate $r$ via zero-bias query, then run $q$ bisection steps on $[0, B]$ for each $i \neq r$ (`B=20, q=28` at `d=32`; `B=64, q=30` at `d=128`) to reconstruct $\hat{t}_i = -\hat{\tilde{b}}_i$.
2. **Stage 2 (Exact-Interval Alternating Refinement)**: Run the exact 16-round, 9-start refinement over $(-c-\min_i \hat{t}_{x,i},\; c)$ identical to [S07](S07_gemma2_topk_post_cap_bias.md).

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n\bigl(1 + (V-1)q\bigr) = \Theta(nVq)$ | Matches S06; `119×` more queries than S07 at `d=128` |
| **Client Time** | $\mathcal{O}\bigl(nVq + K(nSVd + Vn\mu)\bigr)$ | Bisection updates + 16-round refinement ($\mu = \min(V, n)$) |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores capped relative and reconstructed score matrices |

## 4. Experimental Results

Evaluated across 8 GeGLU Gemma 2-style prototypes (4 seeds `{13, 23, 43, 63}` per scale, `c=30`, 16 rounds; Table 4):

| Scale (`d, V, n`) | Bisection `(B, q)` | Logical Queries $N$ | Blind $\hat{d}$ | $e_{\mathrm{align}}$ (4 seeds) | Max $e_{\mathrm{test}}$ | Comparison vs. S07 (Top-5 Post-Cap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `d=32, V=128, n=80` | `B=20, q=28` | `284,560` | `32` (all) | `4.00e-7–2.40e-6` | `2.94e-6` | Seed 13: `3.995e-7` vs. `3.996e-7` (`108×` queries) |
| `d=128, V=512, n=288` | `B=64, q=30` | `4,415,328` | `128` (all) | `(1.97–5.52)e-5` | `6.71e-5` | Virtually identical accuracy at **`119×`** queries |

> **Defense Implication (Sec. 7.2):** Truncating Top-5 down to Top-1 ID does not alter the asymptotic precision of post-cap recovery — it only increases query volume ~100×. Disabling `logit_bias` completely is required to eliminate active restricted-API extraction.

## 5. Source Code Links

- Scalar bisection & refinement: [`code/gemma2_multiseed_restricted/reference_topk_top1.py`](../code/gemma2_multiseed_restricted/reference_topk_top1.py) — `top1_relative_logits` (L90), `feasible_reference` (L197), `refine_latent_references` (L207)
- Batched simulator & refinement runner: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `BatchOracle` (L92), `clean_refinement` (L481), `run_crosscheck` (L485), `run_model` (L548)
- Multi-seed driver: [`code/gemma2_multiseed_restricted/run_multiseed.py`](../code/gemma2_multiseed_restricted/run_multiseed.py) (L20)
