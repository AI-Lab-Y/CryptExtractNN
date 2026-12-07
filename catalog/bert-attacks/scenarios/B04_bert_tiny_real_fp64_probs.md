# B04: Real Pretrained `BERT-Tiny` — Discrete-Token FP64 Full Probabilities MLM Head Recovery

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A03](../architectures/A03_bert_tiny_real_checkpoint.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Recovery Scope | Headline Result | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Real `google/bert_uncased_L-2_H-128_A-2` (`4.43M`, `V=30,522`) | **Pure Discrete Black-Box (Regime I, Full Probs)** | Vocabulary-centered composite head $\mathbf{P}_V\mathbf{B}\bmod GL(127)$ | Rank `127/127` (gap `2.49e11`, `0` underflow); equiv. **`3.31e-15`**; held-out **`3.39e-15`** | `smallest_open_models_20261202/` |

## 1. Abstract

When a hosted BERT MLM endpoint withholds raw logits and returns only **normalized next-token probabilities** $\mathbf{p}_i = \mathrm{softmax}(\mathbf{z}_i)$, softmax erases one per-query vocabulary-common scalar constant $\log\sum_j e^{z_{ij}}$. Under **pure discrete black-box (Regime I)** access on the official `google/bert_uncased_L-2_H-128_A-2` (`BERT-Tiny`) checkpoint (`192` train / `32` held-out prompts), taking exact $\log\mathbf{p}_i$, subtracting each query's vocabulary mean ($\mathbf{P}_V = \mathbf{I}_V - \frac{1}{V}\mathbf{1}_V\mathbf{1}_V^{\mathsf{T}}$), and then performing cross-query centering and thin SVD recovers the **vocabulary-centered composite head** $\mathbf{P}_V\mathbf{B} = \mathbf{P}_V\mathbf{E}\mathbf{\Gamma}_m\mathbf{T}$ modulo $GL(127)$ to **`3.31e-15`** equivalence error (`3.39e-15` held-out residual, `0` FP64 underflows, `1.11 s` SVD).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["192 Train / 32 Test Length-8 Prompts"])
        K("Known: d=128, V=30,522, Softmax Shift")
    end

    subgraph MODEL["2. Official Pretrained BERT-Tiny (4.43M)"]
        EMB["Real WordPiece E: 30,522 × 128"]
        BODY["2 Post-LN Layers (H=2, d_ff=512)"]
        HEAD["TARGET · Vocab-Centered P_V·B (r=127)"]
        SM{{"Softmax Erases Per-Query Scalar a_i"}}
    end

    subgraph REC["3. Double Centering & Thin SVD (1.11 s)"]
        OUT(["Complete FP64 Probabilities p_i"])
        LOG("log(p_i) -> Subtract Vocab Mean (P_V)")
        SVD("Cross-Query Center -> Thin SVD (r=127)")
    end

    X --> EMB --> BODY --> HEAD --> SM --> OUT --> LOG --> SVD
    K -. "Two distinct projections" .-> SVD
    HEAD -. "Tied word_embeddings" .-> EMB

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,LOG,SVD known
    class HEAD target
    class OUT obs
    class EMB,BODY,SM internal
```

> **Legend:** **Blue** = Discrete prompts, log + vocabulary-mean centering ($\mathbf{P}_V$), and cross-query SVD · **Red** = Vocabulary-centered composite head $\mathbf{P}_V\mathbf{B}$ · **Amber** = Complete FP64 probabilities.

## 3. Core Idea, Workflow, and Derived Complexity

### Mathematical Principle (Two Distinct Centering Projections)

BERT's probability interface combines two **distinct** zero-mean projections operating on different axes:

1. **Vocabulary-axis centering ($\mathbf{P}_V\in\mathbb{R}^{V\times V}$)** cancels the per-query softmax constant:
   $$\mathbf{y}_i := \mathbf{P}_V\log\mathbf{p}_i = \mathbf{P}_V\bigl(\mathbf{z}_i - a_i\mathbf{1}_V\bigr) = \mathbf{P}_V\mathbf{z}_i = \mathbf{P}_V\mathbf{c} + (\mathbf{P}_V\mathbf{B})\mathbf{s}_i$$
2. **Hidden-axis LayerNorm centering ($\mathbf{T}\in\mathbb{R}^{d\times(d-1)}$)** restricts $\mathbf{s}_i$ to $d-1$ degrees of freedom, while **query-axis centering ($\mathbf{C}_N$)** removes the static affine offset $\mathbf{P}_V\mathbf{c}$.

Consequently, full probabilities identify $\mathbf{P}_V\mathbf{B}\bmod GL(127)$ and $\mathbf{P}_V\mathbf{c}\bmod\mathrm{col}(\mathbf{P}_V\mathbf{B})$, whereas any shift along $\mathbf{1}_V$ (including tied word-position shifts from [B08](B08_preln_vs_postln_structural_controls.md)) is permanently erased.

### Algorithmic Workflow

1. **Collect Probabilities**: Query `192` train / `32` held-out prompts for complete FP64 probability vectors (verifying `0` numerical underflows).
2. **Implicit Vocabulary Centering**: Compute $\mathbf{Y}_i = \log(\mathbf{p}_i) - \mathrm{mean}(\log\mathbf{p}_i)$ in $\mathcal{O}(NV)$ time without forming $\mathbf{P}_V$.
3. **Cross-Query Centering & Thin SVD**: Subtract training mean across queries and extract the top `127` right singular components via LAPACK `gesdd`.

### Derived Complexity *(Query lower bound from report; asymptotic time derived from `probability_observation` + `recover_affine_head`)*

| Resource | Complexity | Concrete Real-Checkpoint Footprint |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $N \ge d$ (`128` minimum) | `192` train (+ `32` held-out) discrete queries |
| **Client Time** | $\mathcal{O}(N^2 V + N^3)$ | $\log\mathbf{p}$ + row centering adds $\mathcal{O}(NV)$; SVD takes `1.11 s` |
| **Client Space** | $\mathcal{O}(NV)$ | `44.71 MiB` FP64 matrix (implicit $\mathbf{P}_V$ avoids $V\times V$ storage) |

## 4. Experimental Results

Real pretrained `google/bert_uncased_L-2_H-128_A-2` (`192` train / `32` held-out, FP64 full probabilities):

| Metric | Measured Value | Comparison vs. Raw Scores ([B03](B03_bert_tiny_real_fp64_raw.md)) |
| :--- | :---: | :--- |
| Target / Numerical Rank (`1e-10` rel.) | **`127` / `127`** | Identical centered rank $d - 1$ |
| Spectral Gap ($\sigma_{127} / \sigma_{128}$) | **`2.49e11`** | Even wider gap (`2.49e11` vs. `1.10e11`) |
| FP64 Probability Underflow Count | **`0`** | No tail truncation on random `T=8` prompts |
| Post-Hoc Equivalence Relative Error ($E$) | **`3.309e-15`** | Better conditioned alignment ($\mathrm{cond}=777.7$ vs. `4702.0`) |
| Held-Out Relative Residual ($H$) | **`3.389e-15`** | Max abs residual `6.83e-13`; retained energy `1.0` |
| Identifiable Offset Complement Rel. Error | **`1.165e-13`** | Modulo $\mathrm{col}(\mathbf{P}_V\mathbf{B})$ + $\mathrm{span}(\mathbf{1}_V)$ |

> **Critical Caveat:** Full FP64 probabilities exhibit zero underflow on random prompts; under FP16/BF16 probabilities or sharp natural-language tails, probability underflow to `0.0` can break $\log(\mathbf{p}_i)$ unless mitigated.

## 5. Source Code Links

- Probability transform & affine recovery: [`code/bert_tiny_real_checkpoint/run_real_checkpoint_output_head.py`](../code/bert_tiny_real_checkpoint/run_real_checkpoint_output_head.py) — `bert_observed` (L111), `probability_observation` (L365), `recover_affine_head` (L381), `run_model` (L473)
- Independent verifier: [`code/bert_tiny_real_checkpoint/verify_results.py`](../code/bert_tiny_real_checkpoint/verify_results.py) — `validate_results` (L54)
