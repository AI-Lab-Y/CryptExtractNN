# B06: Original Post-LN BERT — Frozen-Baseline Final-FFN Bias Update Recovery via MLM-Only (K1)

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_postln_bert_synthetic.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Recovery Scope | Headline Result | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Synthetic Post-LN BERT (`2/12, H=3, V=32`, 3 seeds) | **Strong-Prior Grey-Box (K1)** | Centered final-FFN bias update $\mathbf{P}\boldsymbol{\delta}$ (mean strictly invisible) | Rel. err **`6.31e-15–2.81e-14`** (`12` queries, `6` LM evals) | `bert_token_recovery/` Exp. B |

## 1. Abstract

In a **narrow version-diff grey-box setting (K1)** where an adversary knows the **entire frozen Post-LN BERT baseline and MLM readout** verbatim while only the final encoder block's FFN output bias $\mathbf{b}_2$ changes privately ($\boldsymbol{\delta} = \mathbf{b}_{2,\mathrm{target}} - \mathbf{b}_{2,\mathrm{base}}$), querying just `12` discrete prompts on the target's raw MLM interface suffices to recover the **centered (mean-zero)** update $\mathbf{P}\boldsymbol{\delta}$ to machine precision. Parameterizing $\boldsymbol{\delta} = \mathbf{T}\mathbf{p}$ ($\mathbf{p}\in\mathbb{R}^{d-1}$) eliminates the strictly invisible all-ones Post-LN null direction, and Levenberg–Marquardt (LM) nonlinear least squares converges in only **`6` function evaluations** across all three seeds, achieving `6.305e-15–2.813e-14` relative error while confirming that true update means (`0.193–0.222`) remain unrecoverable.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Strong-Prior Grey-Box — K1"]
        BASE(["White-Box Frozen Baseline & MLM Head"])
        X(["12 Discrete Target Prompts"])
    end

    subgraph MODEL["2. Updated Post-LN BERT (Only b_2 Changed)"]
        ENC["Frozen Layers -> Pre-Final u_old,i"]
        UPD["TARGET · Centered Final FFN Update P·delta"]
        LN2{{"Post-LN2 Erases Mean Shift bar(delta)·1"}}
        MLM["Frozen MLM Head: Dense -> GELU -> LN -> E"]
    end

    subgraph REC["3. Raw MLM Logits & Local LM Fitting"]
        OUT(["Target Raw MLM Logits z_obs,i"])
        LM("Param delta = T·p -> LM Fit z_pred(p)")
        RES(["Centered P·delta (6e-15 - 2.8e-14)"])
    end

    X --> ENC --> UPD --> LN2 --> MLM --> OUT --> LM --> RES
    BASE -. "Caches u_old,i & predicts z_pred(p)" .-> LM

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class BASE,X,LM known
    class UPD target
    class OUT,RES obs
    class ENC,LN2,MLM internal
```

> **Legend:** **Blue** = Exact frozen baseline weights, 12 discrete prompts, and local LM solver · **Red** = Centered final-FFN bias update $\mathbf{P}\boldsymbol{\delta}$ · **Amber** = Observed target raw MLM logits.

## 3. Core Idea, Workflow, and Derived Complexity

### Mathematical Principle

Because every parameter prior to the final FFN output bias $\mathbf{b}_2$ is frozen and known, the adversary computes each prompt's pre-final-LN `[MASK]` state $\mathbf{u}_{\mathrm{old}, i}$ locally on the baseline model. In the target model, $\mathbf{u}_{\mathrm{new}, i} = \mathbf{u}_{\mathrm{old}, i} + \boldsymbol{\delta}$. Immediately applying Post-LN (`LN_2`) erases $\bar{\delta}\mathbf{1}$, so only the $(d-1)$-dimensional centered component $\mathbf{P}\boldsymbol{\delta} = \mathbf{T}\mathbf{p}$ influences the observable logits:

$$\mathbf{z}_{\mathrm{pred}, i}(\mathbf{p}) = \mathrm{MLM}_{\mathrm{base}}\!\Bigl(\mathrm{LN}_2\bigl(\mathbf{u}_{\mathrm{old}, i} + \mathbf{T}\mathbf{p}\bigr)\Bigr)$$

Minimizing $\sum_{i=1}^N \|\mathbf{z}_{\mathrm{pred}, i}(\mathbf{p}) - \mathbf{z}_{\mathrm{obs}, i}\|_2^2$ via forward nonlinear least squares sidesteps trying to invert non-injective GELU directly.

### Algorithmic Workflow

1. **Query Target**: Collect complete FP64 raw MLM logits $\mathbf{z}_{\mathrm{obs}, i}$ on `N=12` discrete prompts.
2. **Local Baseline Cache**: Run `baseline.encode(ids, return_cache=True)` locally to cache $\mathbf{u}_{\mathrm{old}, i}$ at `[MASK]`.
3. **Zero-Mean Parameterization & LM Fit**: Construct orthonormal basis $\mathbf{T}\in\mathbb{R}^{d\times(d-1)}$ of $\mathbf{1}_d^\perp$, initialize $\mathbf{p}_0 = \mathbf{0}$, and solve via `scipy.optimize.least_squares(..., method="lm", ftol=xtol=gtol=1e-13)`.

### Derived Complexity *(Derived directly from `recover_ffn_bias_update` in `run_bert_token_recovery.py`)*

Let $C_{\mathrm{blk}} := T^2 d + T d^2 + T d d_{\mathrm{ff}}$ denote per-layer baseline forward cost on length-$T$ prompt, and $I_{\mathrm{lm}}$ the number of LM iterations (`6` evaluations observed):

| Resource | Derived Asymptotic Complexity | Derivation Notes |
| :--- | :--- | :--- |
| **Target Queries $N$** | $N$ discrete queries (need $NV \ge d-1$; `N=12` used) | Multiple prompts ensure conditioning across GELU/LN curvature |
| **Client Time** | **$\mathcal{O}\bigl(N L C_{\mathrm{blk}} + I_{\mathrm{lm}} N (V d^2 + d^3)\bigr)$** | One-time baseline cache $\mathcal{O}(NL C_{\mathrm{blk}})$; each finite-diff LM Jacobian needs $d$ residual evals of $\mathcal{O}(N(d^2 + Vd))$ + $(d-1)\times(d-1)$ normal solve $\mathcal{O}(NV d^2 + d^3)$ |
| **Client Space** | **$\mathcal{O}(N V d + d^2)$** | Dominated by the $NV \times (d-1)$ LM Jacobian matrix |

## 4. Experimental Results

Synthetic Post-LN BERT (`L=2, d=12, H=3, d_ff=24, V=32, T=6`, `N=12` prompts; `results.json`):

| Seed | Queries | LM `nfev` | Baseline–Target Logit Diff | Centered $\mathbf{P}\boldsymbol{\delta}$ Rel. Err | Max Abs Err | True Mean (Unrecovered) | Post-Fit Logit Rel. Err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `7` | `12` | `6` | `0.0212` | **`2.813e-14`** | `2.047e-15` | `0.1929` (est. `~1e-18`) | `2.289e-16` |
| `19` | `12` | `6` | `0.0674` | **`6.305e-15`** | `9.957e-16` | `0.2155` (est. `~1e-18`) | `2.984e-16` |
| `37` | `12` | `6` | `0.0828` | **`9.432e-15`** | `1.214e-15` | `0.2223` (est. `~1e-18`) | `3.514e-16` |

> **Strict Boundary:** This is a local single-parameter version-diff audit requiring an exact frozen baseline; it does not provide a global convergence proof or generalize automatically to arbitrary multi-layer joint updates.

## 5. Source Code Links

- K1 FFN bias-update recovery & evaluation: [`code/postln_discrete_mlm_recovery/run_bert_token_recovery.py`](../code/postln_discrete_mlm_recovery/run_bert_token_recovery.py) — `predict_mlm_from_prefinal` (L84), `recover_ffn_bias_update` (L174), `evaluate_ffn_bias_update` (L219)
- Post-LN BERT reference implementation: [`code/postln_discrete_mlm_recovery/postln_bert_numpy.py`](../code/postln_discrete_mlm_recovery/postln_bert_numpy.py) — `PostLNBertNumpy` (L46)
- Independent artifact validator: [`code/postln_discrete_mlm_recovery/validate_bert_recovery.py`](../code/postln_discrete_mlm_recovery/validate_bert_recovery.py) — `main` (L104)
