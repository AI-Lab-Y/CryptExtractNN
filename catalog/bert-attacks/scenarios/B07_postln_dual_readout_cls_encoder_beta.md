# B07: Original Post-LN BERT — MLM-Blind Encoder LN Shift Recovery via Frozen `[CLS]` Head (K2)

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_postln_bert_synthetic.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Recovery Scope | Headline Result | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Synthetic Post-LN BERT (`2/12, H=3, V=32`, 3 seeds) | **Dual-Readout Strong-Prior Grey-Box (K2)** | **Full** $d$-dim encoder LN shift $\boldsymbol{\delta}$ (incl. mean) | MLM blind (`~1.5e-15`); `[CLS]` recovers full $\boldsymbol{\delta}$ to **`9.25e-14–1.05e-12`** | `bert_token_recovery/` Exp. C |

## 1. Abstract

In standard Post-LN BERT, shifting the final encoder LayerNorm bias by $\boldsymbol{\beta}_{e,\mathrm{target}} = \boldsymbol{\beta}_e + \boldsymbol{\delta}$ while compensating the MLM dense bias via $\mathbf{a}_{\mathrm{target}} = \mathbf{a} - \mathbf{A}\boldsymbol{\delta}$ leaves **every MLM logit across every position and input mathematically identical** (exact cross-module invariance). However, if the same backbone simultaneously serves a **frozen, known `[CLS]` pooler & 2-class sentence-level raw-score head** (dual-readout grey-box **K2**), the shifted `[CLS]` state bypasses the MLM compensation. Querying just `16` paired discrete prompts and fitting 2-class `[CLS]` raw scores via LM recovers the **full** $d$-dimensional shift $\boldsymbol{\delta}$ — **including its mean component** — to `9.251e-14–1.052e-12` relative error.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Dual-Readout Grey-Box — K2"]
        BASE(["Frozen Baseline + Known CLS Pooler/Head"])
        X(["16 Discrete Prompts (MLM + CLS)"])
    end

    subgraph MODEL["2. Compensated Post-LN BERT"]
        ENC["Frozen Layers -> Baseline State h_CLS"]
        SHIFT["TARGET · Full LN Shift beta_e + delta"]
        MLM["BLIND PATH · MLM Compensated (a - A·delta)"]
        CLS["EXPOSED · Frozen CLS Pooler + 2-Class"]
    end

    subgraph REC["3. Dual Outputs & CLS Nonlinear Fit"]
        OUT_M(["MLM Logits: Invariant (~1.5e-15 Diff)"])
        OUT_C(["Returned 2 Raw CLS Scores s_obs,i"])
        LM("LM Fit Full delta -> 9.3e-14 - 1.1e-12")
    end

    X --> ENC --> SHIFT
    SHIFT -. "Exactly cancelled" .-> MLM --> OUT_M
    SHIFT --> CLS --> OUT_C --> LM
    BASE -. "Caches h_CLS & predicts s_pred(delta)" .-> LM

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class BASE,X,LM known
    class SHIFT target
    class OUT_C obs
    class MLM,OUT_M neg
    class ENC,CLS internal
```

> **Legend:** **Blue** = Frozen baseline, known `[CLS]` head, and LM solver · **Red** = Full $d$-dim shift $\boldsymbol{\delta}$ (including mean) · **Pink dashed** = MLM-invariant compensated path · **Amber** = 2-class raw `[CLS]` scores.

## 3. Core Idea, Workflow, and Derived Complexity

### Mathematical Principle

Under the coupled edit $\boldsymbol{\beta}_e' = \boldsymbol{\beta}_e + \boldsymbol{\delta}$ and $\mathbf{a}' = \mathbf{a} - \mathbf{A}\boldsymbol{\delta}$, the MLM pre-activation $\mathbf{A}(\mathbf{h}+\boldsymbol{\delta}) + \mathbf{a}' = \mathbf{A}\mathbf{h} + \mathbf{a}$ is identically invariant across all positions. At `[CLS]` (index 0), however, the sentence head bypasses the MLM dense layer and receives $\mathbf{h}_{\mathrm{CLS},\mathrm{target}} = \mathbf{h}_{\mathrm{CLS},\mathrm{base}} + \boldsymbol{\delta}$ directly:

$$\mathbf{s}_{\mathrm{pred}, i}(\boldsymbol{\delta}) = \mathbf{W}_s \tanh\!\Bigl(\mathbf{W}_p(\mathbf{h}_{\mathrm{CLS},\mathrm{base}, i} + \boldsymbol{\delta}) + \mathbf{b}_p\Bigr) + \mathbf{b}_s \in \mathbb{R}^{C_{\mathrm{cls}}}$$

Unlike [B06](B06_postln_frozen_baseline_ffn_bias_update.md), no subsequent encoder LayerNorm removes the mean of $\boldsymbol{\delta}$, so fitting $\min_{\boldsymbol{\delta}\in\mathbb{R}^d} \sum_{i=1}^N \|\mathbf{s}_{\mathrm{pred}, i}(\boldsymbol{\delta}) - \mathbf{s}_{\mathrm{obs}, i}\|_2^2$ over $N \ge \lceil d / C_{\mathrm{cls}} \rceil$ prompts recovers all $d$ coordinates including the mean.

### Algorithmic Workflow

1. **Paired Target Query**: Query `N=16` discrete prompts for both MLM logits (to verify invariance) and 2 raw `[CLS]` scores $\mathbf{s}_{\mathrm{obs}, i}\in\mathbb{R}^2$.
2. **Local Baseline Cache**: Compute $\mathbf{h}_{\mathrm{CLS},\mathrm{base}, i}$ locally on the known baseline.
3. **Full-Space LM Optimization**: Starting at $\boldsymbol{\delta}_0 = \mathbf{0}\in\mathbb{R}^d$, run `scipy.optimize.least_squares(..., method="lm", ftol=xtol=gtol=1e-13)` using only the `[CLS]` residuals.

### Derived Complexity *(Derived directly from `recover_encoder_beta_with_cls` in `run_bert_token_recovery.py`)*

Let $C_{\mathrm{cls}} = 2$ be the number of raw sentence-head outputs per query, $C_{\mathrm{blk}} = T^2 d + T d^2 + T d d_{\mathrm{ff}}$, and $I_{\mathrm{lm}}$ the LM iterations (`7–10` evals observed):

| Resource | Derived Asymptotic Complexity | Derivation Notes |
| :--- | :--- | :--- |
| **Target Queries $N$** | $N \ge \lceil d / C_{\mathrm{cls}} \rceil$ (`6` min for `d=12, C=2`; `N=16` used) | Overdetermined `2N = 32` equations for `12` unknowns |
| **Client Time** | **$\mathcal{O}\bigl(N L C_{\mathrm{blk}} + I_{\mathrm{lm}} N d^3\bigr)$** | Vocabulary $V$ never enters `[CLS]` residual! Each residual eval is $\mathcal{O}(N d^2)$ (pooler $\mathbf{W}_p$); finite-diff Jacobian uses $d+1$ calls $\implies \mathcal{O}(N d^3)$ per step + $d\times d$ solve $\mathcal{O}(d^3)$ |
| **Client Space** | **$\mathcal{O}(N C_{\mathrm{cls}} d + d^2)$** | Stores $N C_{\mathrm{cls}} \times d$ Jacobian and $d\times d$ pooler weights |

## 4. Experimental Results

Synthetic Post-LN BERT (`L=2, d=12, H=3, d_ff=24, V=32, T=6`, `N=16` paired prompts; `results.json`):

| Seed | Queries | LM `nfev` | MLM Max Abs Diff (Blind) | Full $\boldsymbol{\delta}$ Rel. Err | Max Abs Err | Mean Component Abs Err | Post-Fit CLS Rel. Err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `7` | `16` | `10` | `1.332e-15` | **`1.052e-12`** | `6.676e-14` | `1.585e-14` | `1.815e-16` |
| `19` | `16` | `7` | `1.332e-15` | **`1.333e-13`** | `1.160e-14` | `7.618e-16` | `1.548e-16` |
| `37` | `16` | `8` | `1.554e-15` | **`9.251e-14`** | `1.400e-14` | `9.544e-16` | `1.999e-16` |

> **Security & Scope Boundary:** Proves that exposing a second frozen task head on a shared BERT encoder breaks MLM-only invisibility. Requires exact frozen baseline, known frozen `[CLS]` head returning raw scores (not hard labels), and single-shift model; does not recover arbitrary unknown encoders from binary classification scores.

## 5. Source Code Links

- K2 `[CLS]` dual-readout recovery & evaluation: [`code/postln_discrete_mlm_recovery/run_bert_token_recovery.py`](../code/postln_discrete_mlm_recovery/run_bert_token_recovery.py) — `recover_encoder_beta_with_cls` (L252), `evaluate_encoder_beta_with_cls` (L302)
- Post-LN BERT model with `[CLS]` pooler: [`code/postln_discrete_mlm_recovery/postln_bert_numpy.py`](../code/postln_discrete_mlm_recovery/postln_bert_numpy.py) — `PostLNBertNumpy` (L46)
- Independent artifact verification: [`code/postln_discrete_mlm_recovery/validate_bert_recovery.py`](../code/postln_discrete_mlm_recovery/validate_bert_recovery.py) — `structural_controls` (L30), `main` (L104)
