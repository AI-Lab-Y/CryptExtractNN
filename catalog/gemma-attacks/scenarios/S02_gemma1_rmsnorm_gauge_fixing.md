# S02: Gemma 1-Style Final-RMSNorm Quadratic Gauge Fixing

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A01](../architectures/A01_gemma1.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 1-style (`2/32, V=128`, unit gains) | **Pure Discrete Black-Box (Regime I)** | Class A | Procrustes drops `0.223 -> 4.83e-7` (raw) & `0.224 -> 4.85e-7` (logp) | Sec. 4.1, Prop. 1(b), Rem. 1 |

## 1. Abstract

Standard SVD head extraction ([S01](S01_gemma1_linear_head.md)) leaves an arbitrary invertible basis ambiguity $\mathbf{G}\in GL(d)$, concealing row norms and pairwise inner products. Because Gemma terminates in Final-RMSNorm, normalized pre-gain residuals satisfy the quadratic sphere constraint $\|\tilde{\mathbf{r}}_j\|_2^2 = d$ (as $\epsilon\to 0$). Under **pure discrete black-box (Regime I)** access with $n \ge d(d+1)/2$ queries, solving a symmetric positive-definite linear system and taking its Cholesky factor compresses ambiguity from $GL(d)$ down to the orthogonal group $O(d)$. On the `d=32, V=128` unit-gain prototype (`n=1024 > 528`), orthogonal-plus-scale Procrustes error drops by ~500,000× from `0.223` to `4.83e-7` (raw logits, recovering $\mathbf{E}$) and from `0.224` to `4.85e-7` (log probabilities, recovering $\mathbf{P}\mathbf{E}$).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Prefixes: n >= d(d+1)/2"])
        K("Prior: RMSNorm Sphere ||r_tilde||^2 = d")
    end
    subgraph MODEL["2. Target Gemma 1 Model"]
        BODY["Unknown Decoder -> Residual r_j"]
        RN{{"Final-RMSNorm Sphere Constraint"}}
        HEAD["TARGET · E_eff or P·E_eff mod O(d)"]
    end
    subgraph REC["3. Output & Two-Stage Gauge Fixing"]
        OUT(["Full 8-dec Raw Logits or Logp"])
        S1("Stage 1: SVD Basis -> h_hat = W_hat^+ y")
        S2("Stage 2: Solve h^T M h = 1 -> Cholesky")
    end
    X --> BODY --> RN --> HEAD --> OUT --> S1 --> S2
    K -. "Quadratic constraint" .-> S2
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,S1,S2 known
    class HEAD target
    class OUT obs
    class BODY,RN internal
```

> **Legend:** **Blue** = Attacker inputs, RMSNorm prior, and quadratic/Cholesky solver · **Red** = Effective head modulo $O(d)$ (transfers to raw $\mathbf{E}$ modulo $O(d)\times\mathbb{R}_+$ when $|\gamma_1|=\dots=|\gamma_d|$) · **Amber** = API observations.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 1(b) & Remark 1)

Let $\mathbf{B}$ denote $\mathbf{E}_{\mathrm{eff}}$ (raw logits) or $\mathbf{P}\mathbf{E}_{\mathrm{eff}}$ (log probabilities), and suppose Stage 1 yields a full-rank basis $\widehat{\mathbf{W}} = \mathbf{B}\mathbf{G}$ ($\mathbf{G}\in GL(d)$). Projecting each response $\mathbf{y}_j$ gives $\hat{\mathbf{h}}_j = \widehat{\mathbf{W}}^{+}\mathbf{y}_j = \mathbf{G}^{-1}\tilde{\mathbf{r}}_j$. In the $\epsilon=0$ limit, $\mathbf{M}_\star = \frac{1}{d}\mathbf{G}^{\mathsf{T}}\mathbf{G} \in \mathbb{S}^d$ uniquely satisfies:

$$\hat{\mathbf{h}}_j^{\mathsf{T}}\mathbf{M}\hat{\mathbf{h}}_j = \frac{1}{d}\|\tilde{\mathbf{r}}_j\|_2^2 = 1, \qquad j = 1,\dots,n$$

provided $\{\hat{\mathbf{h}}_j\hat{\mathbf{h}}_j^{\mathsf{T}}\}_{j=1}^n$ spans the $D_{\mathrm{sym}} = d(d+1)/2$-dimensional symmetric matrix space $\mathbb{S}^d$. Taking the Cholesky factorization $\mathbf{M}_\star = \mathbf{L}_{\mathrm{c}}^{\mathsf{T}}\mathbf{L}_{\mathrm{c}}$ and setting $\widetilde{\mathbf{W}} = d^{-1/2}\widehat{\mathbf{W}}\mathbf{L}_{\mathrm{c}}^{-1}$ yields $\widetilde{\mathbf{W}} = \mathbf{B}\mathbf{Q}$ with $\mathbf{Q} = d^{-1/2}\mathbf{G}\mathbf{L}_{\mathrm{c}}^{-1} \in O(d)$.

### Algorithmic Workflow

1. **Recover Initial Basis**: Run [S01](S01_gemma1_linear_head.md) to obtain $\widehat{\mathbf{W}}\in\mathbb{R}^{V\times d}$ and compute its pseudoinverse $\widehat{\mathbf{W}}^{+}$.
2. **Collect $\Theta(d^2)$ Responses**: Query $n \ge d(d+1)/2$ prefixes and project $\hat{\mathbf{h}}_j = \widehat{\mathbf{W}}^{+}\mathbf{y}_j$.
3. **Solve Quadratic System**: Vectorize each symmetric outer product $\hat{\mathbf{h}}_j\hat{\mathbf{h}}_j^{\mathsf{T}}$ into $\mathbb{R}^{D_{\mathrm{sym}}}$ and solve $\mathbf{A}_{\mathrm{quad}}\,\mathrm{vec}_{\mathrm{sym}}(\mathbf{M}) = \mathbf{1}_n$ by least squares.
4. **Cholesky Gauge Rescaling**: Factor $\widehat{\mathbf{M}} = \mathbf{L}_{\mathrm{c}}^{\mathsf{T}}\mathbf{L}_{\mathrm{c}}$ and output $\widetilde{\mathbf{W}} = d^{-1/2}\widehat{\mathbf{W}}\mathbf{L}_{\mathrm{c}}^{-1}$.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n \ge d(d+1)/2 = \Theta(d^2)$ | Required to span $\mathbb{S}^d$ (`205,120` queries at `d=640`) |
| **Client Time** | $\mathcal{O}(Vnd + nd^4)$ (given $\widehat{\mathbf{W}}$) | Projection $\mathcal{O}(Vnd)$ + QR/normal eqs. $\mathcal{O}(nd^4)$ + Cholesky $\mathcal{O}(d^3)$ |
| **Client Space** | $\mathcal{O}(nd^2 + Vd)$ (streaming: $\mathcal{O}(d^4 + Vd)$) | Streaming normal-equation accumulation avoids holding the $n \times D_{\mathrm{sym}}$ matrix |

## 4. Experimental Results

Evaluated on the `L=2, d=32, V=128` Gemma 1-style prototype with unit final gains ($\gamma_j=1$, $\epsilon=10^{-6}$, `n=1024 > 528`), reporting orthogonal-plus-scale Procrustes error:

| Format & Target | Activation | Before Gauge Fixing (SVD only) | After Prop. 1(b) | Improvement |
| :--- | :---: | :---: | :---: | :---: |
| 8-dec raw logits → $\mathbf{E}$ | GeGLU | `0.223` | `4.83e-7` | `~4.6e5×` |
| 8-dec log probs → $\mathbf{P}\mathbf{E}$ | GeGLU | `0.224` | `4.85e-7` | `~4.6e5×` |
| 8-dec raw logits → $\mathbf{E}$ | SiLU control | — | `4.82e-7` | Matched |
| 8-dec log probs → $\mathbf{P}\mathbf{E}$ | SiLU control | — | `4.83e-7` | Matched |

> **Key Boundary (Remark 1 — Non-Uniform Gains):** When $|\gamma_j|$ are unequal (e.g., `1,605×` spread in real `gemma-3-270m`, [S10](S10_gemma3_270m_real_checkpoint_head.md)), $\mathbf{E}\mathbf{E}^{\mathsf{T}} = \mathbf{C}\mathbf{Q}^{\mathsf{T}}\mathbf{\Gamma}^{-2}\mathbf{Q}\mathbf{C}^{\mathsf{T}}$ still depends on the unknown $\mathbf{Q}\in O(d)$. Thus, even if $\boldsymbol{\gamma}$ is known, Proposition 1(b) fixes only the **effective** head $\mathbf{E}_{\mathrm{eff}}$ rather than the raw embedding row geometry $\mathbf{E}\mathbf{E}^{\mathsf{T}}$.

## 5. Source Code Links

- Primary GeGLU gauge-fixing script: [`code/prototype_family_geglu/exp11_gauge_fixing.py`](../code/prototype_family_geglu/exp11_gauge_fixing.py) — `qfeat` (L15), `procrustes_err` (L22)
- Matched SiLU control: [`code/prototype_family_silu_control/exp11_gauge_fixing.py`](../code/prototype_family_silu_control/exp11_gauge_fixing.py)
- Base model & SVD utilities: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `Transformer` (L42), `svd_attack` (L155)
