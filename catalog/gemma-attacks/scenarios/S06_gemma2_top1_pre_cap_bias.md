# S06: Gemma 2-Style Top-1 ID + Pre-Cap Bias Winning-Threshold Bisection

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_gemma2.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 2-style (`4/32`, `6/128`, `c=30`, 4 seeds) | **Enhanced-Control Black-Box (Regime II)** | Class A | `d=32`: `(8.29–8.52)e-9` (284.6k); `d=128`: **`(3.49–3.50)e-9`** (4.42M queries) | Sec. 4.3, Thm. 1(a), Table 4 |

## 1. Abstract

Even when an API withholds every numeric score and returns only the **deterministic greedy Top-1 winning token ID**, enabling real-valued **pre-cap** `logit_bias` ($\mathbf{s}_{\mathrm{pre}}(x,\mathbf{b}) = g_c(\mathbf{z}+\mathbf{b})$) completely bypasses Gemma 2's nonlinear soft cap — **without even needing to know the cap constant $c$**. Because $g_c$ is strictly increasing, Theorem 1(a) proves that the exact bias threshold $b_i^\star$ at which token $i$ overtakes the natural winner $r$ equals the pre-cap raw logit gap $z_r - z_i$. Running $q$-step binary search per token followed by centered SVD achieves `(3.49–3.50)e-9` alignment error at `d=128` across four seeds — the lowest error among all restricted protocols.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Controls — Regime II"]
        X(["Discrete Prefix x"])
        B(["Pre-Cap Single-Token Bias b in 0..B"])
    end
    subgraph MODEL["2. Gemma 2 Model (Pre-Cap Bias)"]
        BODY["Unknown Gemma 2 Decoder"]
        HEAD["TARGET · Relative z_i - z_r -> S, d"]
        ADD{{"Pre-Cap Injection: z_x + b·e_i"}}
        CAP{{"Monotone Cap g_c (c Not Needed)"}}
    end
    subgraph REC["3. Top-1 Output & Bisection"]
        OUT(["Greedy Top-1 Token ID Only"])
        BISECT("q-Step Bisection -> b_i* = z_r - z_i")
        SVD("Assemble Relative Matrix -> SVD")
    end
    X --> BODY --> HEAD --> ADD --> CAP --> OUT --> BISECT --> SVD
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
    class X,B,ADD,BISECT,SVD known
    class HEAD target
    class OUT obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Attacker prefix, adaptive pre-cap bias bisection, and SVD · **Red** = Pre-cap relative raw logits & subspace $\mathcal{S}$ · **Amber** = Deterministic Top-1 token ID only.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Theorem 1(a))

Let $r = \arg\max_j z_j = \arg\max_j u_j$ be the unique unbiased Top-1 winner. Applying scalar bias $b \ge 0$ solely to token $i \neq r$ leaves all other scores unchanged, and strict monotonicity of $g_c$ yields:

$$g_c(z_i + b) > g_c(z_r) \iff z_i + b > z_r \iff b > b_i^\star := z_r - z_i$$

Under deterministic tie-breaking, $\mathbb{I}[\mathrm{Top\text{-}1}(x, b\mathbf{e}_i) = i]$ is a monotone step function on $[0, B]$ ($B \ge z_r - \min_j z_j$) with unique threshold $b_i^\star$. Because no numerical $\mathrm{arctanh}$ inversion is ever performed, recovery is completely immune to $g_c$ curvature and independent of $c$.

### Algorithmic Workflow

1. **Locate Natural Winner**: Query zero-bias $\mathrm{Top\text{-}1}(x, \mathbf{0}) = r$ and set $\hat{t}_r = 0$.
2. **Per-Token Binary Search**: For every $i \neq r$, initialize $[\mathrm{lo}, \mathrm{hi}] = [0, B]$ and run $q$ bisection steps evaluating $\mathrm{Top\text{-}1}(x, m\mathbf{e}_i)$ at $m = (\mathrm{lo}+\mathrm{hi})/2$, contracting the bracket to width $B/2^q$ (midpoint error $\le B/2^{q+1}$). Record $\hat{z}_i - \hat{z}_r = -\hat{b}_i$.
3. **Centered Thin SVD**: Center the resulting $V \times n$ relative raw matrix (canceling $-z_r\mathbf{1}$) and extract $\widehat{\mathcal{S}}$ and $\hat{d}$.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n\bigl(1 + (V-1)q\bigr) = \Theta(nVq)$ | $q = \lceil\log_2(B/(2\varepsilon))\rceil$ achieves midpoint error $\le \varepsilon$ |
| **Client Time** | $\mathcal{O}\bigl(Vn(q + \mu)\bigr)$ | Bisection updates $\mathcal{O}(nVq)$ + 1 thin SVD ($\mu = \min(V, n)$) |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores relative raw score matrix |

## 4. Experimental Results

Evaluated across 8 GeGLU Gemma 2-style prototypes (4 seeds `{13, 23, 43, 63}` per scale, `c=30`; Table 4):

| Scale (`d, V, n`) | Bisection `(B, q)` | Midpoint Bound | Logical Queries $N$ | Blind $\hat{d}$ | $e_{\mathrm{align}}$ (4 seeds) | Max $e_{\mathrm{test}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `d=32, V=128, n=80` | `B=20, q=28` | `3.73e-8` | `284,560` | `32` (all) | `(8.29–8.52)e-9` | `1.16e-8` |
| `d=128, V=512, n=288` | `B=64, q=30` | `2.98e-8` | `4,415,328` | `128` (all) | **`(3.49–3.50)e-9`** | **`4.74e-9`** |

> **Key Insight:** Bias placement outweighs output length by orders of magnitude: Top-1 pre-cap achieves `5,600–15,840×` tighter alignment at `d=128` than Top-1 post-cap ([S08](S08_gemma2_top1_post_cap_bias.md)) at the exact same query count. Width-128 batched runs were cross-checked against scalar Top-1 calls on two training and two held-out prefixes per seed. Stochastic sampling or quantized bias grids define a noisier regime.

## 5. Source Code Links

- Scalar Top-1 bisection reference: [`code/gemma2_multiseed_restricted/reference_topk_top1.py`](../code/gemma2_multiseed_restricted/reference_topk_top1.py) — `Gemma2Oracle` (L28), `top1_relative_logits` (L90)
- Exact batched Top-1 simulator & scalar crosscheck: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `BatchOracle` (L92), `run_crosscheck` (L485), `run_model` (L548)
- Multi-seed driver: [`code/gemma2_multiseed_restricted/run_multiseed.py`](../code/gemma2_multiseed_restricted/run_multiseed.py) (L20)
