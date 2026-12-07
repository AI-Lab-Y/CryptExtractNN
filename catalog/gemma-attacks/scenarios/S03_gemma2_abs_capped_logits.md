# S03: Gemma 2-Style Absolute Soft-Capped Logits Direct Inversion

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_gemma2.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 2-style (`4/32`, `6/128`, `c=30`) | **Pure Discrete Black-Box (Regime I)** | Class A | `d=128` (4 seeds): `e_align ∈ [5.92, 5.96]e-10`, `e_test ∈ [7.88, 8.09]e-10` | Sec. 4.2, Prop. 2(a) |

## 1. Abstract

Gemma 2 inserts a pointwise final soft cap $g_c(z) = c\tanh(z/c)$ ($c=30$) between the raw projection $\mathbf{z}=\mathbf{E}\mathbf{h}$ and softmax, curving the linear head subspace into a nonlinear manifold. Whenever a **pure discrete black-box (Regime I)** API returns **absolute capped logits** $\mathbf{u} = g_c(\mathbf{z})$ (before softmax shift erasure), an adversary holding the public constant $c=30$ applies $g_c^{-1}(u) = c\,\mathrm{arctanh}(u/c)$ coordinatewise and runs centered SVD. Across four width-128 seeds, recovery matches the uncapped Gemma 1 baseline (`e_align ∈ [5.92, 5.96]e-10`, `e_test ∈ [7.88, 8.09]e-10`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Prefixes x (n >= d)"])
        K("Known Cap Constant: c = 30")
    end
    subgraph MODEL["2. Target Gemma 2 Model"]
        BODY["Decoder: Local/Global Attn + Norm"]
        HEAD["TARGET · Pre-Cap Head S = col(P·E)"]
        CAP{{"Soft Cap: u = c·tanh(z/c)"}}
    end
    subgraph REC["3. Output & Closed-Form Inversion"]
        OUT(["Full 8-dec Absolute Capped Logits"])
        INV("z_hat = c·arctanh(u/c) -> Centered SVD")
    end
    X --> BODY --> HEAD --> CAP --> OUT --> INV
    K -. "Direct inverse" .-> INV
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,INV known
    class HEAD target
    class OUT obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Attacker inputs, public cap $c=30$, and pointwise inverse · **Red** = Pre-cap linear subspace $\mathcal{S}$ · **Amber** = Absolute capped logits.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 2(a))

Because $g_c: \mathbb{R} \to (-c, c)$ is strictly increasing and bijective, its inverse $g_c^{-1}(u) = c\,\mathrm{arctanh}(u/c)$ has derivative $(g_c^{-1})'(u) = (1-(u/c)^2)^{-1} = \cosh^2(z/c)$. For any observed $\tilde{u}$ and true $u = g_c(z)$ inside $[-\rho c, \rho c]$ ($\rho \in [0, 1)$), the pointwise error amplification obeys:

$$\bigl|g_c^{-1}(\tilde{u}) - z\bigr| \le \frac{|\tilde{u} - u|}{1 - \rho^2}$$

With absolute capped scores (no unknown per-prefix softmax shift), inversion is closed-form and coordinate-independent, immediately reducing the problem to [S01](S01_gemma1_linear_head.md).

### Algorithmic Workflow

1. **Query Full Capped Logits**: Submit $n \ge d$ zero-bias prefixes (`n=256` at `d=32`; `n=288` at `d=128`) and collect $\widetilde{\mathbf{U}}\in(-c, c)^{V\times n}$.
2. **Safe Clip & Pointwise Inversion**: Clip $\tilde{u}/c$ safely inside $(-1, 1)$ to prevent endpoint overflow and compute $\widehat{\mathbf{Z}} = c\,\mathrm{arctanh}(\widetilde{\mathbf{U}}/c)$.
3. **Centered Thin SVD**: Implicitly center $\mathbf{P}\widehat{\mathbf{Z}}$ and extract its top-$d$ left singular subspace.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n \ge d$ | One full-vocabulary call per prefix |
| **Client Time** | $\mathcal{O}(Vn\mu)$ | Pointwise `arctanh` adds $\mathcal{O}(Vn)$ before thin SVD ($\mu=\min(V,n)$) |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores the score matrix only |

## 4. Experimental Results

GeGLU Gemma 2-style prototypes (`c=30`) across scales and four independent weight seeds (`{13, 23, 43, 63}`):

| Scale (`L/d, V`) | Prefixes | Seeds | $e_{\mathrm{align}}$ | $e_{\mathrm{test}}$ | Saturation & Conditioning |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `4/32, V=128` | `n=256` | Seed 13 | `6.30e-10` | — | Non-saturated direct inversion |
| `6/128, V=512` | `n=288` / `48` | 4 seeds | `[5.92, 5.96]e-10` | `[7.88, 8.09]e-10` | `0%` entries `> 30`; $\max|\mathbf{z}| \in [24.19, 26.39]$; worst $\cosh^2 \approx 2.00$ |

> **Saturation Caveat:** On these random-weight prototypes, no unbiased raw logit exceeds `c=30`. Strongly saturated production regimes (e.g., $|z|=90$) incur $\cosh^2(3) \approx 101$ error amplification and potential BF16 endpoint clipping.

## 5. Source Code Links

- `d=32` prototype script: [`code/prototype_family_geglu/exp02_gemma2.py`](../code/prototype_family_geglu/exp02_gemma2.py) (SiLU control: [`code/prototype_family_silu_control/exp02_gemma2.py`](../code/prototype_family_silu_control/exp02_gemma2.py))
- `d=128` multi-seed driver: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `inverse_cap_matrix` (L351), `full_output_scenarios` (L378), `run_model` (L548)
- Four-seed runner: [`code/gemma2_multiseed_restricted/run_multiseed.py`](../code/gemma2_multiseed_restricted/run_multiseed.py) — `main` (L20)
