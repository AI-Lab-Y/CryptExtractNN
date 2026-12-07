# S04: Gemma 2-Style Full Normalized Scores Alternating Refinement

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_gemma2.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 2-style (`4/32`, `6/128`, `c=30`) | **Pure Discrete Black-Box (Regime I)** | Class A | `d=32`: `4.63e-9`; `d=128`: `[3.94, 4.78]e-3` (fixed box) -> `3.95e-5` (exact interval) | Sec. 4.2, Prop. 2(b), Alg. 1 |

## 1. Abstract

When a Gemma 2-style API returns only softmax-normalized full log probabilities $\boldsymbol{\ell}_x = g_c(\mathbf{z}_x) - c_x^\star\mathbf{1}$ (or probabilities $\mathbf{p}_x$), each prediction loses an unknown scalar offset $c_x^\star$ **after** the nonlinear soft cap $g_c$. Centering no longer cancels this offset, degrading naive linear SVD by seven orders of magnitude to `[2.08, 2.14]e-2`. Under **pure discrete black-box (Regime I)** access, **Algorithm 1** exploits cross-prefix low-rank consistency across $n > d$ prefixes, alternating 1D bounded optimization of each prefix's offset $c_x$ with thin SVD basis updates. It reaches `4.63e-9` at `d=32`; at `d=128`, the archived fixed box `[-17.5, 17.5]` plateaus at `[3.94, 4.78]e-3` (because `30.6%–35.8%` of true offsets lie outside `17.5`), while switching to per-prefix exact feasible intervals cuts 12-round error `102×` to `3.95e-5` (still decaying).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Prefixes x (n > d)"])
        K("Known Priors: c = 30, Rank d")
    end
    subgraph MODEL["2. Target Gemma 2 Model"]
        BODY["Unknown Gemma 2 Decoder"]
        HEAD["TARGET · Pre-Cap Subspace S"]
        CAP{{"Soft Cap: u_x = g_c(z_x)"}}
        SM{{"Softmax Shift: l_x = u_x - c_x*·1"}}
    end
    subgraph REC["3. Output & Alternating Refinement"]
        OUT(["Full 8-dec Logp or FP64 Probs"])
        INIT("Init U^(0) via Centered SVD of L")
        LOOP("Alg. 1: Min Residual over I_x -> SVD")
    end
    X --> BODY --> HEAD --> CAP --> SM --> OUT --> INIT --> LOOP
    K -. "Exact feasible domain I_x" .-> LOOP
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,INIT,LOOP known
    class HEAD target
    class OUT obs
    class BODY,CAP,SM internal
```

> **Legend:** **Blue** = Attacker inputs, priors, and Algorithm 1 loop · **Red** = Pre-cap target subspace $\mathcal{S}$ · **Amber** = Normalized full-vocabulary returns.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 2(b) & Algorithm 1)

For a single normalized output $\boldsymbol{\ell}_x = \mathbf{u}_x - c_x^\star\mathbf{1}$, shifting by $t\mathbf{1}$ before inverting $g_c^{-1}$ changes each coordinate nonlinearly with local derivative $\mathbf{P}[(1-(u_i/c)^2)^{-1}]_{i=1}^V \neq \mathbf{0}$ whenever $|u_i|$ are not all equal (Proposition 2(b)). Thus one query cannot resolve $c_x^\star$. Across $n > d$ prefixes, however, all centered pre-cap reconstructions $\mathbf{P}g_c^{-1}(\boldsymbol{\ell}_x + c_x^\star\mathbf{1})$ must simultaneously occupy the shared $d$-dimensional subspace $\mathcal{S}$, coupling $\{c_x\}$ inside each prefix's exact open feasible domain:

$$\mathcal{I}_x^{\mathrm{exact}} = \bigl(-c - \min_i \ell_{x,i},\; c - \max_i \ell_{x,i}\bigr)$$

### Algorithmic Workflow (Algorithm 1)

1. **Initialize Basis**: Compute the leading $d$ left singular vectors $\mathbf{U}^{(0)}$ of $[\mathbf{P}\boldsymbol{\ell}_1,\dots,\mathbf{P}\boldsymbol{\ell}_n]$.
2. **Alternating Loop ($k = 1,\dots,K$)**:
   - Define implicit orthogonal-complement projector $\mathbf{Q}_\perp\mathbf{w} = \mathbf{w} - \mathbf{U}^{(k-1)}((\mathbf{U}^{(k-1)})^{\mathsf{T}}\mathbf{w})$.
   - **Per-Prefix Scalar Step**: Over multi-start grid $\mathcal{G}_x \subset \mathcal{I}_x$, minimize $\bigl\|\mathbf{Q}_\perp\mathbf{P}\,g_c^{-1}(\boldsymbol{\ell}_x + c_x\mathbf{1})\bigr\|_2^2$ via bounded 1D optimization to obtain $\hat{c}_x$ and $\hat{\mathbf{z}}_x = g_c^{-1}(\boldsymbol{\ell}_x + \hat{c}_x\mathbf{1})$.
   - **Subspace Step**: Recompute thin SVD of $[\mathbf{P}\hat{\mathbf{z}}_1,\dots,\mathbf{P}\hat{\mathbf{z}}_n]$ to update $\mathbf{U}^{(k)}$ and weighted basis $\widehat{\mathbf{W}}$.

### Complexity (Appendix A, Table 10)

Let $K$ be alternating rounds, $S$ scalar objective evaluations per prefix per round, and $\mu = \min(V, n)$:

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n > d$ | Single zero-bias query per prefix; all optimization is offline |
| **Client Time** | $\mathcal{O}\bigl(K(nSVd + Vn\mu)\bigr)$ | Implicit projection costs $\mathcal{O}(Vd)$ per scalar eval + 1 thin SVD per round |
| **Client Space** | $\mathcal{O}(Vn)$ | Never materializes $\mathbf{Q}_\perp\in\mathbb{R}^{V\times V}$ |

## 4. Experimental Results

Paired evaluation on GeGLU Gemma 2-style models (`c=30`; `d=128` spans 4 seeds `{13, 23, 43, 63}`, `n=288` train / `48` held-out):

| Scale & Setup | Estimator & Search Interval | $e_{\mathrm{align}}$ | $e_{\mathrm{test}}$ | Diagnostic Finding |
| :--- | :--- | :---: | :---: | :--- |
| `d=128` (4 seeds) | Naive centered linear SVD | `[2.08, 2.14]e-2` | `[2.75, 2.90]e-2` | `> 10^7×` worse than absolute capped ([S03](S03_gemma2_abs_capped_logits.md)) |
| `d=32` (seed 13, `n=256`) | Algorithm 1 (box covers true `[5.49, 6.90]`) | `4.63e-9` | — | Rules out a universal precision floor across scales |
| `d=128` (4 seeds, 8-dec logp) | Algorithm 1 archived fixed box `[-17.5, 17.5]` (12 rds) | `[3.94, 4.78]e-3` | `[5.11, 6.61]e-3` | Captures `>99.995%` test energy; `30.6%–35.8%` true offsets exceed `17.5` |
| `d=128` (4 seeds, FP64 prob) | Same archived fixed-box config | Diff `<= 6.31e-12` | Same | Confirms box truncation (not 8-dec rounding) caused plateau |
| `d=128` (seed 13 ablation) | Algorithm 1 **per-prefix exact feasible domain** (12 rds) | **`3.95e-5`** | — | **102×** error reduction vs. `4.04e-3`, still decaying at round 12 |

> **Open Theory Question:** Shared rank alone does not mathematically guarantee global uniqueness for all matrices (e.g., an antipodal $d=1, c=1, n=2$ counterexample); formal global uniqueness over the full tied-model class remains open.

## 5. Source Code Links

- `d=32` alternating solver: [`code/prototype_family_geglu/exp02_gemma2.py`](../code/prototype_family_geglu/exp02_gemma2.py) — `alternating` (L28), `alternating_v3` (L64) (SiLU control: [`code/prototype_family_silu_control/exp02_gemma2.py`](../code/prototype_family_silu_control/exp02_gemma2.py))
- `d=128` archived four-seed runner: [`code/gemma2_multiseed_restricted/run_scale_experiments.py`](../code/gemma2_multiseed_restricted/run_scale_experiments.py) — `full_output_scenarios` (L378), `alternating_softmax_constants` (L420)
- `d=128` exact feasible-domain ablation (102× drop): [`code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py`](../code/verification_and_ablations/audit_moe_discrete_and_feasible_box.py) — `run_gemma2_feasible_box_audit` (L79)
