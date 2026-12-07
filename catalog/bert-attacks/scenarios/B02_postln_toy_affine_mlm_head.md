# B02: Original Post-LN BERT (Synthetic) — Discrete-Token Base Affine MLM Head Recovery (K0)

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A02](../architectures/A02_postln_bert_synthetic.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Recovery Scope | Headline Result | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Synthetic Post-LN BERT (`2/12, H=3, V=32`, 3 seeds) | **Pure Discrete Black-Box (K0 / Regime I)** | Fused affine MLM head $\mathbf{B}\bmod GL(d-1)$ & offset mod $\mathrm{col}(\mathbf{B})$ | Ranks `12/11`; aligned `1.08–1.85e-15`; held-out `3.72–7.33e-16` | `bert_token_recovery/` Exp. A |

## 1. Abstract

Unlike bias-free GPT-2 linear heads, original Post-LN BERT passes the masked encoder state $\mathbf{h}_i$ through an MLM dense layer, GELU, an **affine MLM LayerNorm** (enforcing $\mathbf{1}_d^{\mathsf{T}}\mathbf{n}_i = 0$), tied word projection $\mathbf{E}$, and an **independent vocabulary bias** $\mathbf{b}$. Under **pure discrete black-box (K0)** access returning complete FP64 raw MLM logits at `[MASK]`, subtracting the cross-query sample mean and taking thin SVD recovers the fused variation head $\mathbf{B} = \mathbf{E}\mathbf{\Gamma}_m\mathbf{T}\in\mathbb{R}^{V\times(d-1)}$ modulo $GL(d-1)$, the affine offset $\mathbf{c} = \mathbf{E}\boldsymbol{\beta}_m + \mathbf{b}$ modulo $\mathrm{col}(\mathbf{B})$, and exact centered/raw ranks ($d-1 = 11$ / $d = 12$). Across three seeds (`64` train / `16` held-out discrete prompts), aligned head error reaches `1.082e-15–1.847e-15`.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Pure Black-Box K0"]
        X(["Discrete Prompts (T=6, Masked Pos 2)"])
        K("Known Prior: Post-LN MLM Width d")
    end

    subgraph MODEL["2. Target Original-Order Post-LN BERT"]
        EMB["Entry: Word + Pos + Type -> Entry LN"]
        BODY["Unknown Body: 2 Bidir. Post-LN Blocks"]
        MLM{{"MLM: Dense -> GELU -> Affine LN (r=d-1)"}}
        HEAD["TARGET · Fused B = E·Gamma_m·T & Offset"]
    end

    subgraph REC["3. Raw MLM Logits & Query-Centered SVD"]
        OUT(["Complete FP64 Raw Logits z_i at MASK"])
        CTR("Cross-Query Mean mu -> Z_c = Z - 1·mu^T")
        SVD("Thin SVD of Z_c -> Top d-1 Basis B_hat")
    end

    X --> EMB --> BODY --> MLM --> HEAD --> OUT --> CTR --> SVD
    K -. "Sets rank r = d-1" .-> SVD
    HEAD -. "Tied word matrix E" .-> EMB

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,CTR,SVD known
    class HEAD target
    class OUT obs
    class EMB,BODY,MLM internal
```

> **Legend:** **Blue** = Discrete token prompts, width prior, and query-centered SVD · **Red** = Fused affine MLM head $\mathbf{B}$ & offset $\mathbf{c}$ · **Amber** = Complete raw MLM logits at `[MASK]`.

## 3. Core Idea, Workflow, and Derived Complexity

### Mathematical Principle

Because MLM LayerNorm outputs $\mathbf{n}_i$ lie strictly in the $(d-1)$-dimensional mean-zero subspace $\mathbf{1}_d^\perp = \mathrm{col}(\mathbf{T})$ ($\mathbf{T}\in\mathbb{R}^{d\times(d-1)}$ orthonormal), writing $\mathbf{n}_i = \mathbf{T}\mathbf{s}_i$ yields the exact affine low-rank model:

$$\mathbf{z}_i = \mathbf{c} + \mathbf{B}\mathbf{s}_i, \qquad \mathbf{B} := \mathbf{E}\mathbf{\Gamma}_m\mathbf{T} \in \mathbb{R}^{V\times(d-1)}, \qquad \mathbf{c} := \mathbf{E}\boldsymbol{\beta}_m + \mathbf{b} \in \mathbb{R}^V$$

Stacking $N$ discrete query outputs into $\mathbf{Z}\in\mathbb{R}^{N\times V}$ and subtracting the cross-query empirical mean $\boldsymbol{\mu} = \frac{1}{N}\sum_i \mathbf{z}_i$ cancels $\mathbf{c}$, leaving $\mathbf{Z}_c = (\mathbf{S} - \mathbf{1}_N\bar{\mathbf{s}}^{\mathsf{T}})\mathbf{B}^{\mathsf{T}}$ of rank at most $d-1$. Thin SVD of $\mathbf{Z}_c$ recovers $\widehat{\mathbf{B}} = \mathbf{V}_r\mathbf{\Sigma}_r = \mathbf{B}\mathbf{G}$ ($\mathbf{G}\in GL(d-1)$) via the **right** singular vectors, while $\boldsymbol{\mu} = \mathbf{c} + \mathbf{B}\bar{\mathbf{s}}$ determines $\mathbf{c}$ strictly modulo $\mathrm{col}(\mathbf{B})$.

### Algorithmic Workflow

1. **Query Discrete Contexts**: Sample $N \ge d$ (`64` used) discrete length-6 prompts varying both left and right context tokens around `[MASK]`, collecting $\mathbf{Z}\in\mathbb{R}^{N\times V}$.
2. **Cross-Query Centering**: Compute $\boldsymbol{\mu} = \mathrm{mean}(\mathbf{Z}, \text{axis}=0)$ and $\mathbf{Z}_c = \mathbf{Z} - \mathbf{1}_N\boldsymbol{\mu}^{\mathsf{T}}$.
3. **Thin SVD & Rank Estimation**: Compute thin SVD $\mathbf{Z}_c = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\mathsf{T}}$, take $\mathbf{V}_r = \mathbf{V}_{:, 1:d-1}$ and $\widehat{\mathbf{B}} = \mathbf{V}_r\mathbf{\Sigma}_r$, and verify centered/raw numerical ranks (`1e-10` relative threshold).

### Derived Complexity *(Derived from `recover_affine_mlm_head`)*

Let $\mu := \min(N, V)$ (for small $V=32, N=64$, $\mu=V$; for production $V \gg N \ge d$, $\mu = N$):

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $N \ge d$ (`N - 1 >= d - 1` DoF) | `64` training queries used in experiments |
| **Client Time** | $\mathcal{O}(NV\mu)$ | Mean centering $\mathcal{O}(NV)$ + thin SVD $\mathcal{O}(NV\min(N,V))$ |
| **Client Space** | $\mathcal{O}(NV)$ | Stores raw logit matrix $\mathbf{Z}$ and thin factors |

## 4. Experimental Results

Synthetic Post-LN BERT (`L=2, d=12, H=3, d_ff=24, V=32, T=6`, `eps=1e-12`, `64` train / `16` held-out prompts):

| Seed | Raw / Centered Rank | Gap $\sigma_{11}/\sigma_{12}$ | Aligned Head Rel. Err | Offset Orth. Rel. Err | Held-Out Proj. Rel. Err | $\mathrm{cond}(\mathbf{G})$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `7` | `12` / `11` | `6.45e12` | `1.847e-15` | `5.519e-15` | `3.716e-16` | `125.88` |
| `19` | `12` / `11` | `6.09e13` | `1.531e-15` | `4.747e-15` | `7.329e-16` | `35.44` |
| `37` | `12` / `11` | `8.19e13` | `1.082e-15` | `4.906e-15` | `5.639e-16` | `29.52` |

> **Identifiability Boundaries:** Recovery yields only the fused composite $\mathbf{B}\mathbf{G}$ and offset modulo $\mathrm{col}(\mathbf{B})$. It does **not** separate $\mathbf{E}, \boldsymbol{\gamma}_m, \boldsymbol{\beta}_m, \mathbf{b}$ (indeed $\boldsymbol{\beta}_m' = \boldsymbol{\beta}_m + \boldsymbol{\delta}, \mathbf{b}' = \mathbf{b} - \mathbf{E}\boldsymbol{\delta}$ is an exact invariance), nor does it recover encoder attention/FFN weights.

## 5. Source Code Links

- Post-LN BERT model: [`code/postln_discrete_mlm_recovery/postln_bert_numpy.py`](../code/postln_discrete_mlm_recovery/postln_bert_numpy.py) — `BertConfig` (L31), `PostLNBertNumpy` (L46)
- K0 affine MLM head recovery & evaluation: [`code/postln_discrete_mlm_recovery/run_bert_token_recovery.py`](../code/postln_discrete_mlm_recovery/run_bert_token_recovery.py) — `BertScoreOracle` (L66), `recover_affine_mlm_head` (L96), `evaluate_affine_mlm_head` (L125)
- Independent artifact verification: [`code/postln_discrete_mlm_recovery/validate_bert_recovery.py`](../code/postln_discrete_mlm_recovery/validate_bert_recovery.py) — `main` (L104)
