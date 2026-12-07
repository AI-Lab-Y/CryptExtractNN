# S05: Gemma 2-Style Top-5 Logp + Pre-Cap Bias Three-Bias Inversion

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_gemma2.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 2-style (`4/32`, `6/128`, `c=30`, 4 seeds) | **Enhanced-Control Black-Box (Regime II)** | Class A | `d=32`: `(6.17–6.45)e-9` (8k); `d=128`: `(5.43–5.51)e-9` (111.7k queries) | Sec. 4.3, Thm. 1(b), Table 4 |

## 1. Abstract

When a commercial Gemma 2-style API truncates outputs to Top-$k$ (e.g., $k=5$) log probabilities but exposes **pre-cap** per-token `logit_bias` ($\mathbf{s}_{\mathrm{pre}}(x,\mathbf{b}) = g_c(\mathbf{z}(x)+\mathbf{b})$), an **enhanced-control black-box (Regime II)** adversary can probe directly inside the nonlinear soft cap $g_c$. Using pigeonhole-guaranteed batch promotion of at most $k-1$ tokens against an unmodified reference token across three strictly ordered bias levels $b_0 < b_1 < b_2$, Theorem 1(b) proves that the two-difference response map is **globally injective**, uniquely recovering every **absolute raw logit** $z_i$. Across four weight seeds per scale, recovery reaches `(6.17–6.45)e-9` at `d=32` (`8,000` queries) and `(5.43–5.51)e-9` at `d=128` (`111,744` queries), outperforming paired post-cap refinement by `47–10,000×`.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Controls — Regime II"]
        X(["Discrete Prefix x"])
        B(["Pre-Cap Bias: 3 Levels b_0 < b_1 < b_2"])
    end
    subgraph MODEL["2. Gemma 2 Model (Pre-Cap Bias)"]
        BODY["Unknown Gemma 2 Decoder"]
        HEAD["TARGET · Raw Logits z_x -> S, d"]
        ADD{{"Pre-Cap Injection: z_x + b"}}
        CAP{{"Soft Cap: g_c(z_x + b), c = 30"}}
    end
    subgraph REC["3. Top-5 Output & 3-Bias Inversion"]
        OUT(["Top-5 IDs & 8-dec Log Probabilities"])
        DIFF("Compute Delta_10, Delta_20 (Thm. 1b)")
        SOLVE("1D Injective Fit -> z_hat -> SVD")
    end
    X --> BODY --> HEAD --> ADD --> CAP --> OUT --> DIFF --> SOLVE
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
    class X,B,ADD,DIFF,SOLVE known
    class HEAD target
    class OUT obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Attacker inputs, pre-cap bias control, and three-bias solver · **Red** = Absolute raw logits & pre-cap subspace $\mathcal{S}$ · **Amber** = Truncated Top-5 log probabilities.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Theorem 1(b))

Promote token $i$ with bias $b_j$ while keeping reference token $r_i \neq i$ unmodified so both appear in Top-$k$. Softmax normalization cancels in the log-probability gap $\delta_i(b_j) := \ell_i(b_j) - \ell_{r_i}(b_j) = g_c(z_i+b_j) - g_c(z_{r_i})$, and differencing across bias levels cancels $g_c(z_{r_i})$:

$$\Delta_{j,0}(z_i) := g_c(z_i + b_j) - g_c(z_i + b_0) = \delta_i(b_j) - \delta_i(b_0), \qquad j \in \{1, 2\}$$

- **Two-bias ambiguity**: $\Delta_{1,0}(z)$ is symmetric around $m_{01} = -(b_0+b_1)/2$, giving two preimages $z$ and $2m_{01}-z$ for every value below its peak.
- **Three-bias global injectivity**: For any $b_0 < b_1 < b_2$, equality on both pairs forces $-(b_0+b_1) = -(b_0+b_2)$, a contradiction; hence $z \mapsto (\Delta_{1,0}(z), \Delta_{2,0}(z))$ is globally injective on $\mathbb{R}$, uniquely pinning down the **absolute** raw logit $z_i$.

### Algorithmic Workflow

1. **Zero-Bias Anchor Query**: Locate unbiased Top-1 ($r_0$) and Top-2 ($r_1$) tokens for each prefix $x$.
2. **Pigeonhole-Guaranteed Three-Bias Batches**: Partition $V-1$ ordinary targets ($i \neq r_0$) into $\lceil(V-1)/(k-1)\rceil$ groups of size $\le k-1$ promoted against unmodified $r_0$ (demoting $r_0$ to at worst rank $k$), plus 1 group promoting $r_0$ against unmodified $r_1$. Query every group at $(b_0, b_1, b_2)$.
3. **Elementwise 1D Inversion**: Minimize $(\Delta_{1,0}(z)-\hat{\Delta}_{1,0})^2 + (\Delta_{2,0}(z)-\hat{\Delta}_{2,0})^2$ per $(x, i)$ to reconstruct $\widehat{\mathbf{Z}} \in \mathbb{R}^{V\times n}$.
4. **Centered Thin SVD**: Center $\mathbf{P}\widehat{\mathbf{Z}}$ and extract $\widehat{\mathcal{S}}$ and blind width $\hat{d}$.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n\bigl(1 + 3(\lceil\frac{V-1}{k-1}\rceil + 1)\bigr) = \Theta(nV/k)$ | Prefix caching reduces physical forward passes to $n$ |
| **Client Time** | $\mathcal{O}\bigl(Vn(S_{\mathrm{inv}} + \mu)\bigr)$ | $nV$ independent 1D fits ($S_{\mathrm{inv}}$ evals each) + thin SVD |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores reconstructed raw logit matrix |

## 4. Experimental Results

Evaluated across 8 GeGLU Gemma 2-style prototypes (4 seeds `{13, 23, 43, 63}` per scale, `c=30`, Top-5 return; Table 4):

| Scale (`d, V, n`) | Pre-Cap Biases `(b0, b1, b2)` | Logical Queries $N$ | Coverage Failures | Blind $\hat{d}$ | $e_{\mathrm{align}}$ (4 seeds) | Max $e_{\mathrm{test}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `d=32, V=128, n=80` | `(16, 24, 32)` | `8,000` | `0` | `32` (all) | `(6.17–6.45)e-9` | `8.54e-9` |
| `d=128, V=512, n=288` | `(32, 40, 48)` | `111,744` | `0` | `128` (all) | `(5.43–5.51)e-9` | `7.39e-9` |

> **Security Takeaway:** Despite returning only 5 tokens per call, pre-cap bias probes inside $g_c$ and delivers `3,608–10,000×` tighter subspace recovery at `d=128` than paired Top-5 post-cap refinement ([S07](S07_gemma2_topk_post_cap_bias.md)).

## 5. Source Code Links

- Scalar oracle (`d=32` per-call execution): [`code/gemma2_multiseed_restricted/reference_topk_top1.py`](../code/gemma2_multiseed_restricted/reference_topk_top1.py) — `Gemma2Oracle` (L28), `collect_topk_multibias_pre` (L299), `recover_raw_from_bias_response` (L337)
- Exact batched simulator (`d=128` four-seed driver): [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `BatchOracle` (L92), `collect_topk_multibias_pre_batch` (L237), `recover_raw_from_bias_response_batch` (L282)
- Multi-seed scheduler & validator: [`code/gemma2_multiseed_restricted/run_multiseed.py`](../code/gemma2_multiseed_restricted/run_multiseed.py) (L20), [`code/gemma2_multiseed_restricted/validate_results.py`](../code/gemma2_multiseed_restricted/validate_results.py) (L35)
