# S11: Gemma 3n-Style MatFormer Single-Layer Isolation & Multilayer Masking

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A04](../architectures/A04_gemma3n_matformer.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 3n-style (`d=32, m=32/40`, `L=1,2,3,6`) | **Regime I** (head) / **Regime II** (paired) / **Conditional Diag.** | Class A & B | Head `5.91e-10`; `L=1` outer `2.64e-8`; global `L>=2` `0.515–0.755`; final-layer diag `2.5e-8–6.0e-6` | Sec. 5.1, Prop. 3, Table 7 |

## 1. Abstract

Gemma 3n adopts MatFormer nested feed-forward widths alongside per-layer embeddings (PLE), allowing one weight-sharing checkpoint to serve narrow (`m_S=32`) and wide (`m_B=40`) configurations. While single-config **Regime I** queries expose the shared head to `5.91e-10`, **enhanced-control black-box (Regime II)** elastic serving lets a caller submit the exact same discrete prefix $x$ to both widths. On an uncapped single-layer prototype (`L=1`), naive differencing incurs `7.25e-2` error due to Final-RMSNorm scaling coupling, whereas 30-round **alternating $\beta$-elimination** (Proposition 3) isolates the 8 outer channels' projected subspace $\mathcal{S}_{\mathrm{extra}}$ to `2.64e-8`. Conversely, when all layers switch simultaneously (`L=2, 3, 6`), prefix-dependent downstream Jacobians spread earlier-layer perturbations and raise residuals to `0.515–0.755` — while a **conditional diagnostic** toggling only the final layer restores `2.50e-8–5.96e-6` at every depth.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Control — Regime II"]
        X(["Same Prefix x -> Wide & Narrow"])
    end
    subgraph MODEL["2. Gemma 3n MatFormer (Uncapped)"]
        SHARED["Shared Trunk: E + Attn + Inner 32"]
        OUTER["TARGET · Final Outer 8 -> S_extra"]
        EARLY["MASK (L>=2) · Jacobian Spreading"]
        RN{{"RMSNorm Coupling: alpha_B != alpha_S"}}
        HEAD["TARGET · Single-Config Head S"]
    end
    subgraph REC["3. Paired Logp & Beta-Elimination"]
        OUT(["Paired 8-dec Logp: Wide & Narrow"])
        BETA("Prop. 3: 30-Rd Beta-Elimination SVD")
    end
    X --> SHARED --> RN --> HEAD --> OUT --> BETA
    X --> OUTER --> RN
    X -. "Global switch" .-> EARLY -. "Pollutes L>=2" .-> RN
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,BETA known
    class OUTER,HEAD target
    class EARLY neg
    class OUT obs
    class SHARED,RN internal
```

> **Legend:** **Blue** = Paired prefix control and Proposition 3 solver · **Red** = Class A head $\mathcal{S}$ and Class B outer-channel subspace $\mathcal{S}_{\mathrm{extra}}$ · **Pink dashed** = Multilayer Jacobian spreading mask (`L >= 2`) · **Amber** = Paired log probabilities.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 3)

When only the final FFN layer widens from $m_{\mathrm{S}}$ to $m_{\mathrm{B}}$ ($m_{\mathrm{out}} = m_{\mathrm{B}} - m_{\mathrm{S}} = 8$), shared embeddings, attention, inner channels, and additive PLE cancel identically in the pre-norm residual: $\mathbf{r}_{\mathrm{wide}}(x) = \mathbf{r}_{\mathrm{narrow}}(x) + \mathbf{D}\mathbf{v}(x)$. Accounting for distinct inverse RMS factors $\alpha_{\mathrm{B}}(x) \neq \alpha_{\mathrm{S}}(x)$ yields the exact centered differential identity (Proposition 3(a)):

$$\Delta\tilde{\mathbf{z}}(x) := \mathbf{P}\bigl(\boldsymbol{\ell}_{\mathrm{wide}}(x) - \boldsymbol{\ell}_{\mathrm{narrow}}(x)\bigr) = \beta(x)\,\mathbf{P}\boldsymbol{\ell}_{\mathrm{narrow}}(x) + \alpha_{\mathrm{B}}(x)\,\mathbf{P}\mathbf{E}_{\mathrm{eff}}\mathbf{D}\,\mathbf{v}(x)$$

where $\beta(x) := (\alpha_{\mathrm{B}}(x) - \alpha_{\mathrm{S}}(x))/\alpha_{\mathrm{S}}(x)$. Left-multiplying by $(\mathbf{I}_V - \mathbf{U}\mathbf{U}^{\mathsf{T}})$ for an orthonormal basis $\mathbf{U}$ of $\mathcal{S}_{\mathrm{extra}}$ annihilates the outer-channel term and yields $\beta(x)$ in closed form (Proposition 3(b)):

$$\beta(x) = \frac{\mathbf{q}_\Delta(x)^{\mathsf{T}}\mathbf{q}_{\mathrm{S}}(x)}{\|\mathbf{q}_{\mathrm{S}}(x)\|_2^2}, \qquad \mathbf{q}_\Delta = (\mathbf{I}_V - \mathbf{U}\mathbf{U}^{\mathsf{T}})\Delta\tilde{\mathbf{z}}(x),\quad \mathbf{q}_{\mathrm{S}} = (\mathbf{I}_V - \mathbf{U}\mathbf{U}^{\mathsf{T}})\mathbf{P}\boldsymbol{\ell}_{\mathrm{narrow}}(x)$$

### Algorithmic Workflow

1. **Paired Queries**: Query $n > m_{\mathrm{out}}$ prefixes on both wide and narrow models (`2n` calls total) and compute $\Delta\tilde{\mathbf{z}}(x)$ and $\mathbf{P}\boldsymbol{\ell}_{\mathrm{narrow}}(x)$.
2. **Initialize $\widehat{\mathbf{U}}^{(0)}$**: Take top-$m_{\mathrm{out}}$ left singular vectors of $[\Delta\tilde{\mathbf{z}}(x)]$ (naive SVD baseline).
3. **30-Round Alternating $\beta$-Elimination**: Update $\hat{\beta}(x)$ via closed-form Eq. above, subtract $\hat{\beta}(x)\mathbf{P}\boldsymbol{\ell}_{\mathrm{narrow}}(x)$, and update $\widehat{\mathbf{U}}$ via top-$m_{\mathrm{out}}$ SVD.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $2n$ ($n > m_{\mathrm{out}}$) | Paired wide + narrow queries per prefix |
| **Client Time** | $\mathcal{O}(KVn\mu)$ (truncated SVD: $\mathcal{O}(KVnm_{\mathrm{out}})$) | Closed-form $\beta(x)$ costs $\mathcal{O}(Vnm_{\mathrm{out}})$ per round ($K=30$) |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores paired centered log-probability matrices |

## 4. Experimental Results

GeGLU uncapped MatFormer prototypes (`d=32, V=128, m_S=32, m_B=40, m_out=8`; Tables 5 & 7):

| Depth / Baseline | All Layers Switch (Regime II) | Final Layer Only (Conditional Diag.) | Diagnostic Notes |
| :--- | :---: | :---: | :--- |
| Single wide-config head $\mathcal{S}$ (`L=1`) | `5.91e-10` (Regime I) | — | Nested FFN & PLE do not hide head |
| Naive diff SVD (`L=1`, no $\beta$-elim.) | `7.25e-2` (SiLU: `6.87e-2`) | — | RMSNorm scaling term corrupts naive diff |
| **Alternating $\beta$-elim. `L=1`** | **`2.64e-8`** | **`2.64e-8`** (coincide at `L=1`) | `> 2.7e6×` improvement over naive SVD |
| **Alternating $\beta$-elim. `L=2`** | `0.515` | `2.50e-8` | Propagated layer-1 ratio $\sigma_9/\sigma_8 = 0.165$ |
| **Alternating $\beta$-elim. `L=3`** | `0.546` | `5.96e-6` (SiLU: `2.15e-7`) | Propagated ratio $\sigma_9/\sigma_8 = 0.255$ |
| **Alternating $\beta$-elim. `L=6`** | `0.755` | `2.83e-8` | Propagated ratio $\sigma_9/\sigma_8 = 0.390$ (SiLU: `0.167->0.389`) |

> **Scope & Trust Boundary:** Official Gemma 3n checkpoints add hidden-state-gated PLE, post-FFN normalization, and final soft cap `c=30`, requiring separate verification. The `L >= 2` masking residual bounds this last-layer differential estimator rather than proving information-theoretic security against joint multilayer attacks.

## 5. Source Code Links

- Primary GeGLU MatFormer & multilayer diagnostic script: [`code/prototype_family_geglu/exp04_gemma3n.py`](../code/prototype_family_geglu/exp04_gemma3n.py) — `run` (L9), `diff_attack` (L20), `forward_outer` (L52), `residual_outer` (L67), `logp_rows` (L78)
- Matched SiLU control: [`code/prototype_family_silu_control/exp04_gemma3n.py`](../code/prototype_family_silu_control/exp04_gemma3n.py)
- Common utilities: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `svd_attack` (L155), `align_metrics` (L166)
