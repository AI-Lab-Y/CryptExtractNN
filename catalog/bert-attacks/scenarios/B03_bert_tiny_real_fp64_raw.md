# B03: Real Pretrained `BERT-Tiny` — Discrete-Token FP64 Full Raw Scores MLM Head Recovery

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A03](../architectures/A03_bert_tiny_real_checkpoint.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Recovery Scope | Headline Result | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Real `google/bert_uncased_L-2_H-128_A-2` (`4.43M`, `V=30,522`) | **Pure Discrete Black-Box (Regime I, FP64)** | Effective post-MLM-LN composite head $\mathbf{B}\bmod GL(127)$ | Rank `127/127` (gap `1.10e11`); equiv. **`4.58e-15`**; held-out **`3.29e-15`** | `smallest_open_models_20261202/` |

## 1. Abstract

To test discrete MLM head recovery on authentic pretrained BERT weights at full WordPiece vocabulary scale (`V = 30,522`), this scenario evaluates the official open-weight `google/bert_uncased_L-2_H-128_A-2` (`BERT-Tiny`, `L=2, d=128, H=2, d_ff=512`, `4,433,468` parameters) under **pure discrete black-box (Regime I)** access. Submitting `192` random length-8 discrete prompts (`[CLS] ... [MASK]@4 ... [SEP]`) to a deterministic FP64 NumPy oracle and running query-centered thin SVD recovers the exact `127`-dimensional variation subspace (`d - 1 = 127`, spectral gap `1.10e11`) in **`1.00 s`** (`2.93 s` total), achieving `4.58e-15` post-hoc equivalence error and `3.29e-15` held-out residual.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["192 Train / 32 Test Length-8 Prompts"])
        K("Known: d=128, V=30,522, MASK=103")
    end

    subgraph MODEL["2. Official Pretrained BERT-Tiny (4.43M)"]
        EMB["Real WordPiece E: 30,522 × 128"]
        BODY["2 Post-LN Layers (H=2, d_ff=512)"]
        MLM{{"MLM: Dense -> GELU -> Affine LN (r=127)"}}
        HEAD["TARGET · Composite B = E·Gamma_m·T & c"]
    end

    subgraph REC["3. FP64 Raw Scores & Thin SVD (1.00 s)"]
        OUT(["Complete FP64 Raw Logits (44.71 MiB)"])
        CTR("Cross-Query Mean Centering Z_c")
        SVD("LAPACK gesdd Thin SVD -> Top 127 Basis")
    end

    X --> EMB --> BODY --> MLM --> HEAD --> OUT --> CTR --> SVD
    K -. "Target rank r = 127" .-> SVD
    HEAD -. "Tied word_embeddings" .-> EMB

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

> **Legend:** **Blue** = Discrete WordPiece prompts and query-centered thin SVD · **Red** = Real `30,522 × 127` composite MLM variation head · **Amber** = Complete FP64 raw MLM scores (`44.71 MiB`).

## 3. Core Idea, Workflow, and Derived Complexity

### Mathematical Principle

Following Hugging Face `transformers` v4.40.0 BERT semantics (`bert_observed`), the masked state passes through `cls.predictions.transform` (dense → erf GELU → LayerNorm with `eps=1e-12`) and multiplies the tied `bert.embeddings.word_embeddings.weight` plus `cls.predictions.bias`. Cross-query centering isolates $\mathbf{Z}_c = (\mathbf{U} - \mathbf{1}_N\bar{\mathbf{u}}^{\mathsf{T}})\mathbf{B}^{\mathsf{T}}$ of rank $r = d - 1 = 127$ (one less than $d=128$ due to MLM LayerNorm zero-mean normalization). Because $N = 192 \ll V = 30{,}522$, thin SVD via LAPACK `gesdd` directly returns the $127$ right singular vectors $\widehat{\mathbf{Q}}\in\mathbb{R}^{V\times 127}$ and composite estimate $\widehat{\mathbf{B}} = \widehat{\mathbf{Q}}\mathbf{\Sigma}_{127}$.

### Algorithmic Workflow

1. **Prompt Construction**: Sample `192` training and `32` disjoint held-out length-8 token sequences with `[CLS]=101`, `[SEP]=102`, and `[MASK]=103` at index `4` (random IDs from `1000..30521`).
2. **Oracle Query**: Evaluate complete FP64 raw MLM scores (head identity self-check relative error `4.98e-16`).
3. **Query-Centered Thin SVD**: Subtract training query mean $\boldsymbol{\mu}$, run `scipy.linalg.svd(..., full_matrices=False, lapack_driver="gesdd")`, retain `127` right singular components, and evaluate held-out residual without ground truth (checkpoint truth enters strictly post-hoc for alignment).

### Derived Complexity *(Query lower bound & memory from report; asymptotic time derived from `recover_affine_head`)*

With $V \gg N \ge d$ (`V = 30,522`, $N_{\min} = d = 128$, `N = 192`):

| Resource | Complexity | Concrete Real-Checkpoint Footprint |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $N \ge d$ (`128` minimum for rank `127` after centering) | `192` train (+ `32` held-out) discrete queries |
| **Client Time** | $\mathcal{O}(N^2 V + N^3)$ | `1.00 s` SVD (`2.93 s` total including FP64 forward) |
| **Client Space** | $\mathcal{O}(NV)$ | **`44.71 MiB`** FP64 score matrix (full head: `14.90 MiB` FP32 / `29.81 MiB` FP64) |

## 4. Experimental Results

Real pretrained `google/bert_uncased_L-2_H-128_A-2` (revision `30b0a37ccaaa32f332884b96992754e246e48c5f`, `192` train / `32` held-out):

| Metric | Measured Value | Notes |
| :--- | :---: | :--- |
| Target / Numerical Rank (`1e-10` rel. threshold) | **`127` / `127`** | Exact match to $d - 1$ |
| Spectral Gap ($\sigma_{127} / \sigma_{128}$) | **`1.10e11`** | $\sigma_{127} = 0.4786$, $\sigma_{128} = 4.35e-12$ |
| Post-Hoc Equivalence Relative Error ($E$) | **`4.578e-15`** | Normal-equations alignment ($\mathrm{cond}=4702.0$) |
| Held-Out Relative Residual ($H$) | **`3.292e-15`** | Max abs residual `5.11e-13`; retained energy `1.0` |
| Identifiable Offset Complement Rel. Error | **`1.295e-13`** | Modulo $\mathrm{col}(\mathbf{B})$ only |

> **Scope Caveat:** Uses real checkpoint tensors converted to FP64 with deterministic forward arithmetic; does not measure online FP16/BF16 services (see [B05](B05_bert_tiny_real_fp32_bf16_rounding.md)) or recover separate raw $\mathbf{E}, \boldsymbol{\gamma}_m, \boldsymbol{\beta}_m, \mathbf{b}$ or encoder weights.

## 5. Source Code Links

- Real-checkpoint recovery script: [`code/bert_tiny_real_checkpoint/run_real_checkpoint_output_head.py`](../code/bert_tiny_real_checkpoint/run_real_checkpoint_output_head.py) — `load_safetensors` (L49), `bert_observed` (L111), `collect_observations` (L308), `centered_composite_truth` (L340), `recover_affine_head` (L381), `run_model` (L473)
- SHA-256 & budget verification: [`code/bert_tiny_real_checkpoint/verify_results.py`](../code/bert_tiny_real_checkpoint/verify_results.py) — `validate_results` (L54), `calculate_budgets` (L109)
