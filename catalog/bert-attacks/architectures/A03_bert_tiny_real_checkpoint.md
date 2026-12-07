# A03: Real Pretrained `BERT-Tiny` Checkpoint — Production-Vocabulary Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios B03 / B04 / B05](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Checkpoint Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Official `google/bert_uncased_L-2_H-128_A-2` (`4.43M`, `L=2, d=128, H=2, d_ff=512, V=30,522`, tied Post-LN MLM) | Pure Discrete Black-Box (Regime I: FP64 raw, FP64 probs, FP32/BF16 rounded) | Effective `30,522×127` composite head $\mathbf{B}$ or $\mathbf{P}_V\mathbf{B}$ mod $GL(127)$ | [B03](../scenarios/B03_bert_tiny_real_fp64_raw.md), [B04](../scenarios/B04_bert_tiny_real_fp64_probs.md), [B05](../scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md) |

## 1. Abstract

Evaluating the official pretrained **`google/bert_uncased_L-2_H-128_A-2` (`BERT-Tiny`, `4,433,468` parameters, `V = 30,522`)** validates whether synthetic Post-LN MLM head extraction ([A02](A02_postln_bert_synthetic.md)) survives authentic trained weight spectra, full WordPiece vocabulary conditioning, probability-only outputs, and production output rounding. Under **pure discrete black-box (Regime I)** access with just **`192` random length-8 prompts** (`44.71 MiB` FP64 matrix, `~1.0 s` CPU thin SVD), both **FP64 complete raw scores** ([B03](../scenarios/B03_bert_tiny_real_fp64_raw.md)) and **FP64 complete probabilities** ([B04](../scenarios/B04_bert_tiny_real_fp64_probs.md)) recover the exact `127`-dimensional (`d-1`) post-MLM-LN composite subspace to **`3.3–4.6e-15`** (`gap > 10^11`, `0` probability underflows). Under output quantization ([B05](../scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md)), **FP32 RNE passes** strict `<1e-6` closure (`E = 4.68e-8, H = 1.00e-7`), while **BF16 RNE** breaks strict precision (`gap = 1.007`) yet still leaks a **`0.31%`-error approximate head** (`E = 3.08e-3`, `99.9995%` retained energy).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Pure Black-Box"]
        X(["192 Train / 32 Test Discrete Prompts"])
        K("Known: d=128, V=30,522, MASK=103")
    end

    subgraph MODEL["2. Real Pretrained BERT-Tiny (4.43M)"]
        EMB["Real WordPiece E (30,522 × 128)"]
        BODY["2 Post-LN Layers (H=2, d_ff=512)"]
        HEAD["TARGET · Composite B = E·Gamma_m·T"]
    end

    subgraph REC["3. Precision-Tiered Recovery Outcomes"]
        R1("B03 FP64 Raw: E=4.6e-15, Gap 1.1e11")
        R2("B04 FP64 Prob: P_V·B, E=3.3e-15")
        R3("B05 FP32 RNE: PASS · E=4.7e-8")
        R4["B05 BF16 RNE · Approx. Leak 0.31%"]
    end

    X --> EMB --> BODY --> HEAD
    HEAD --> R1
    HEAD --> R2
    HEAD --> R3
    HEAD --> R4
    K -. "r = d-1 = 127; thin SVD 1.0 s" .-> R1
    HEAD -. "Tied word_embeddings" .-> EMB

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,R1,R2,R3 known
    class HEAD target
    class R4 neg
    class EMB,BODY internal
```

> **Legend:** **Blue** = Discrete WordPiece prompts & high-precision thin-SVD recoveries (FP64 / FP32) · **Red** = Real `30,522 × 127` composite MLM head · **Pink dashed** = BF16 spectral-gap collapse that nonetheless retains `0.31%` approximate head leakage.

## 3. Core Idea, Workflow, and Derived Complexity (Cross-Interface Synthesis)

1. **Unified Affine MLM Model**: On `BERT-Tiny` (`d=128, V=30,522`), the Hugging Face `cls.predictions.transform` LayerNorm forces every masked-token readout into the $(d-1)=127$-dimensional subspace $\mathrm{col}(\mathbf{B})$ with $\mathbf{B} = \mathbf{E}\mathbf{\Gamma}_m\mathbf{T}$.
   - **Complete Raw Scores ([B03](../scenarios/B03_bert_tiny_real_fp64_raw.md))**: Subtract cross-query mean $\boldsymbol{\mu}$ and run LAPACK `gesdd` thin SVD (`r = 127`) to recover $\mathbf{B}\bmod GL(127)$ and offset complement modulo $\mathrm{col}(\mathbf{B})$.
   - **Complete Probabilities ([B04](../scenarios/B04_bert_tiny_real_fp64_probs.md))**: Apply $\log\mathbf{p}_i$ and subtract per-query vocabulary mean (implicit $\mathbf{P}_V$) before cross-query centering and thin SVD, recovering $\mathbf{P}_V\mathbf{B}\bmod GL(127)$ while permanently forfeiting vocabulary-common shifts along $\mathbf{1}_V$.
   - **Quantized Raw Scores ([B05](../scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md))**: Applying IEEE FP32 RNE or BF16 RNE output rounding lifts the discarded singular value $\sigma_{128}$ from `4.35e-12` (FP64) to `2.65e-5` (FP32) and `1.712` (BF16). By Wedin's theorem, FP32 maintains a wide gap (`1.81e4`) and `10^-8` accuracy, whereas BF16 swamps the weakest true singular value (`0.4786`) — collapsing blind rank separation (`gap = 1.007`) while still leaking `99.9995%` of total head energy (`E = 3.08e-3`).
2. **Derived Complexity & Real-World Footprint**:
   - **Queries**: $N \ge d = 128$ (`N = 192` train + `32` held-out used; scales linearly as $N = \Theta(d)$ for larger BERT checkpoints — e.g., $N \ge 768$ for `BERT-Base` and $N \ge 1024$ for `BERT-Large`).
   - **Client Time**: $\mathcal{O}(N^2 V + N^3)$ (`0.87–1.11 s` on CPU for `BERT-Tiny` thin SVD; for larger $d$, blocked dual-Gram SVD keeps peak RAM bounded without materializing $V\times V$).
   - **Client Space**: $\mathcal{O}(NV)$ (`44.71 MiB` FP64 score matrix for `BERT-Tiny`; raw checkpoint head occupies `14.90 MiB` FP32 / `29.81 MiB` FP64).
3. **Strict Boundary on What Remains Hidden**: Even with machine-precision `10^-15` composite head extraction, pure discrete MLM queries cannot disentangle raw $\mathbf{E}$ from MLM LayerNorm gains $\boldsymbol{\gamma}_m$, cannot separate $\boldsymbol{\beta}_m$ from `cls.predictions.bias`, and cannot recover `cls.predictions.transform.dense` or any of the 2 encoder Transformer layers.

## 4. Experimental Results Summary

Official `google/bert_uncased_L-2_H-128_A-2` (revision `30b0a37ccaaa32f332884b96992754e246e48c5f`, `192` train / `32` held-out prompts, target rank `r = 127`):

| Scenario & Interface | Target Object | Spectral Gap $\sigma_{127}/\sigma_{128}$ | Equivalence Err ($E$) | Held-Out Resid ($H$) | Offset Orth. Err | SVD Time | Strict `<1e-6` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [B03](../scenarios/B03_bert_tiny_real_fp64_raw.md) **FP64 Raw Scores** | $\mathbf{B}$ | **`1.10e11`** | **`4.58e-15`** | **`3.29e-15`** | `1.29e-13` | `1.00 s` | **PASS** |
| [B04](../scenarios/B04_bert_tiny_real_fp64_probs.md) **FP64 Full Probs** (`0` underflow) | $\mathbf{P}_V\mathbf{B}$ | **`2.49e11`** | **`3.31e-15`** | **`3.39e-15`** | `1.17e-13` | `1.11 s` | **PASS** |
| [B05](../scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md) **FP32 RNE Raw** | $\mathbf{B}$ | **`1.81e4`** | **`4.68e-8`** | **`1.00e-7`** | `4.61e-6` | `0.91 s` | **PASS** |
| [B05](../scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md) **BF16 RNE Raw** | $\mathbf{B}$ | **`1.007`** | **`3.08e-3`** | **`6.27e-3`** | `2.29e-1` | `0.87 s` | **FAIL** *(`0.31%` leak)* |

> **Hardening Guidance for Hosted BERT MLM Services:**
> 1. **Never return complete vocabulary logits or full probability vectors** — `192` queries suffice on `BERT-Tiny` (and ~`1,000` on `BERT-Base`) to extract the composite readout in seconds on CPU.
> 2. **Do not rely on FP32 or BF16 rounding alone as a defense** — FP32 still leaks to `4.68e-8`, and even BF16 leaks `99.9995%` of readout energy (`0.31%` relative error) without oversampling or denoising.
> 3. **Truncate MLM API responses to Top-$k$ tokens (small $k \ll V$)** without exposing arbitrary per-token logit biases.

## 5. Source Code Links

- Real-checkpoint FP64 raw & probability recovery: [`code/bert_tiny_real_checkpoint/run_real_checkpoint_output_head.py`](../code/bert_tiny_real_checkpoint/run_real_checkpoint_output_head.py) (`load_safetensors` L49, `bert_observed` L111, `collect_observations` L308, `centered_composite_truth` L340, `probability_observation` L365, `recover_affine_head` L381, `run_model` L473)
- Independent SHA-256 & budget verification: [`code/bert_tiny_real_checkpoint/verify_results.py`](../code/bert_tiny_real_checkpoint/verify_results.py) (`validate_results` L54, `calculate_budgets` L109)
- FP32 / BF16 output-rounding ablation & verifier: [`code/bert_tiny_real_checkpoint/output_rounding_validation/run_output_rounding.py`](../code/bert_tiny_real_checkpoint/output_rounding_validation/run_output_rounding.py) (`round_output` L38, `rounding_selftest` L68, `measure_small_quantization` L105, `run_small_model` L209), [`code/bert_tiny_real_checkpoint/output_rounding_validation/verify_output_rounding.py`](../code/bert_tiny_real_checkpoint/output_rounding_validation/verify_output_rounding.py) (`verify_small_model` L52)
