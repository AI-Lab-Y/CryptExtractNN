# S01: Gemma 1-Style Linear Vocabulary-Head Subspace & Width Recovery

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A01](../architectures/A01_gemma1.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 1-style (`2/32`, `6/128`, uncapped) | **Pure Discrete Black-Box (Regime I)** | Class A | `e_align = 5.76e-10` (raw), `5.77e-10` (logp), `2.22e-15` (FP64 prob); $\hat{d}=128$ | Sec. 4.1, Prop. 1(a) |

## 1. Abstract

In uncapped Gemma 1-style autoregressive decoders with tied input/output embeddings, an external **pure discrete black-box (Regime I)** adversary submits $n \ge d$ zero-bias discrete token prefixes and collects full-vocabulary last-position scores (raw logits, log probabilities, or FP64 probabilities). Applying implicit per-column vocabulary-mean centering eliminates the unknown softmax normalizer, and thin SVD recovers the centered readout subspace $\mathcal{S} = \mathrm{col}(\mathbf{P}\mathbf{E})$ modulo $GL(d)$ while blindly identifying the hidden width $d$ from the spectral gap. On the `L=6, d=128, V=512` prototype (`n=288`), alignment error reaches `5.76e-10` (8-dec raw), `5.77e-10` (8-dec logp), and `2.22e-15` (FP64 probs), with a singular-value gap exceeding `10^8`.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Prefixes x (n >= d)"])
        K("Prior: Uncapped Tied Head")
    end
    subgraph MODEL["2. Target Gemma 1 Model"]
        EMB["Tied Embedding E"]
        BODY["Decoder Body: RoPE + GeGLU"]
        RN{{"Final-RMSNorm"}}
        HEAD["TARGET · Head z = E·h -> S, d"]
    end
    subgraph REC["3. Output & Offline Recovery"]
        OUT(["Full Raw / Logp / FP64 Probs"])
        ATK("Center P·L -> Thin SVD -> W_hat, d_hat")
    end
    X --> EMB --> BODY --> RN --> HEAD --> OUT --> ATK
    K -. "Guides SVD" .-> ATK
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
    class X,K,ATK known
    class EMB,HEAD target
    class OUT obs
    class BODY,RN internal
```

> **Legend:** **Blue** = Attacker-known inputs/priors/solver · **Red** = Recovery target ($\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$ and width $d$) · **Amber** = Returned API scores · **Gray** = Unknown model internals.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 1(a))

For an uncapped tied head ($g=\mathrm{id}$), prefix $j$ produces raw logits $\mathbf{z}_j = \mathbf{E}\mathbf{h}_j = \mathbf{E}_{\mathrm{eff}}\mathbf{r}_j/s(\mathbf{r}_j)$ and log probabilities $\boldsymbol{\ell}_j = \mathbf{z}_j - a_j\mathbf{1}$, where $a_j = \log\sum_{i=1}^V e^{z_{ij}}$. Applying the vocabulary-centering projector $\mathbf{P} = \mathbf{I}_V - \frac{1}{V}\mathbf{1}\mathbf{1}^{\mathsf{T}}$ ($\mathbf{P}\mathbf{1}=\mathbf{0}$) across $n$ queries gives:

$$\mathbf{P}\mathbf{L} = (\mathbf{P}\mathbf{E})\mathbf{H} = (\mathbf{P}\mathbf{E}_{\mathrm{eff}})\widetilde{\mathbf{R}}$$

Whenever $\mathrm{rank}(\mathbf{H}) = d$ (requiring $n \ge d$) and $\mathrm{rank}(\mathbf{P}\mathbf{E}) = d$, we obtain $\mathrm{col}(\mathbf{P}\mathbf{L}) = \mathrm{col}(\mathbf{P}\mathbf{E}) = \mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}}) = \mathcal{S}$ and $\mathrm{rank}(\mathbf{P}\mathbf{L}) = d$. Nonzero final RMSNorm gains $\mathrm{diag}(\boldsymbol{\gamma})\in GL(d)$ preserve the column space identically.

### Algorithmic Workflow

1. **Sample Discrete Prefixes**: Generate $n \ge d$ random discrete token sequences (`n=288` for `d=128`).
2. **Query Full-Vocabulary Scores**: Collect score columns into $\mathbf{L}\in\mathbb{R}^{V\times n}$ (taking $\log\mathbf{p}_j$ if probabilities are returned).
3. **Implicit Vocabulary Centering**: Subtract each column's mean from itself to form $\mathbf{P}\mathbf{L}$ without materializing $\mathbf{P}\in\mathbb{R}^{V\times V}$.
4. **Thin SVD & Blind Width Detection**: Compute $\mathbf{P}\mathbf{L} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\mathsf{T}}$, estimate $\hat{d} = \arg\max_k(\sigma_k/\sigma_{k+1})$, and return $\widehat{\mathbf{W}} = \mathbf{U}_{:,1:\hat{d}}\mathbf{\Sigma}_{1:\hat{d},1:\hat{d}}$.

### Complexity (Appendix A, Table 10)

Let $\mu := \min(V, n)$ (typically $\mu = n$ when $d \le n \le V$):

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n \ge d$ | One full-vocabulary call per prefix |
| **Client Time** | $\mathcal{O}(Vn\mu)$ | Implicit centering $\mathcal{O}(Vn)$ + thin SVD $\mathcal{O}(Vn\mu)$ |
| **Client Space** | $\mathcal{O}(Vn)$ | Never materializes $V \times V$ matrices |

## 4. Experimental Results

Results on the Gemma 1-style GeGLU prototype (`L=6, d=128, V=512`, `n=288` fitting prefixes):

| Observed Return Format | Blind $\hat{d}$ | Gap $\sigma_{128}/\sigma_{129}$ | $e_{\mathrm{align}}$ | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Full 8-dec raw logits | `128` | `> 10^8` | `5.76e-10` | Also exposes uncentered $\mathrm{col}(\mathbf{E})$ |
| Full 8-dec log probs | `128` | `> 10^8` | `5.77e-10` | Shift-invariant centered subspace $\mathcal{S}$ |
| Full FP64 probs | `128` | Machine floor | `2.22e-15` | `2.2–2.8e-15` across LAPACK builds ($\sim 10\,\varepsilon_{\mathrm{mach}}$) |

> **Symmetry Boundary:** Centered SVD identifies $\mathcal{S}$ only up to an invertible right transform $\mathbf{G}\in GL(d)$; orthogonal Procrustes row-geometry error remains `0.223–0.224` until Final-RMSNorm gauge fixing ([S02](S02_gemma1_rmsnorm_gauge_fixing.md)) is applied.

## 5. Source Code Links

- Prototype family baseline (`d=32`, GeGLU): [`code/prototype_family_geglu/exp01_gemma1.py`](../code/prototype_family_geglu/exp01_gemma1.py) (SiLU control: [`code/prototype_family_silu_control/exp01_gemma1.py`](../code/prototype_family_silu_control/exp01_gemma1.py))
- Core prototype model & centered SVD: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `Transformer` (L42), `BlackBox` (L141), `svd_attack` (L155), `align_metrics` (L166)
- `d=128` three-format comparison driver: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `model_config` (L542), `run_model` (L548)
