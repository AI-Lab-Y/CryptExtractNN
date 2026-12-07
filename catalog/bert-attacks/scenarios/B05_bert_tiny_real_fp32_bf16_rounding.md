# B05: Real Pretrained `BERT-Tiny` — FP32 & BF16 Output-Precision Rounding Ablation

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A03](../architectures/A03_bert_tiny_real_checkpoint.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Recovery Scope | Headline Result | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Real `google/bert_uncased_L-2_H-128_A-2` (`d=128, V=30,522`) | **Pure Discrete Black-Box (Quantized Raw Scores)** | Effective head $\mathbf{B}$ under fixed rank `r=127` | FP32 **PASS** (`E=4.68e-8, H=1.00e-7`); BF16 fails `<1e-6` yet leaks `0.31%` (`E=3.08e-3`) | `output_rounding_validation/` |

## 1. Abstract

Because production inference APIs rarely expose FP64 scores, this controlled sensitivity study measures how **output-interface precision rounding** (IEEE FP32 RNE and BF16 RNE) affects the exact real-checkpoint `BERT-Tiny` discrete raw-score attack ([B03](B03_bert_tiny_real_fp64_raw.md)) without altering query budget (`192` train / `32` held-out) or adding denoising. Under strict precision criteria (`H < 1e-6` and `E < 1e-6`), **FP32 passes cleanly** (`E = 4.68e-8`, `H = 1.00e-7`, spectral gap `1.81e4`). Under **BF16**, the spectral gap collapses to `1.007` and high-precision closure fails — yet fixed-rank (`r = 127`) recovery still achieves **`0.31%` global head equivalence error** (`E = 3.08e-3`, `H = 6.27e-3`, `99.9995%` retained energy), proving BF16 output rounding degrades precision without eliminating approximate parameter leakage.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Same 192 Train / 32 Test Prompts"])
        K("Known Target Rank: r = d-1 = 127")
    end

    subgraph MODEL["2. Official BERT-Tiny + Quantized Output"]
        BERT["BERT-Tiny FP64 Forward -> Raw z_i"]
        HEAD["TARGET · Composite Head B (30,522×127)"]
        QUANT{{"Output Rounding: FP32 RNE or BF16 RNE"}}
    end

    subgraph REC["3. Quantized Scores & Sensitivity Audit"]
        OUT(["Rounded Raw Logits (6.84M Entries)"])
        SVD("Cross-Query Center -> Fixed-Rank SVD")
        FP32(["FP32: PASS · E=4.7e-8, H=1.0e-7"])
        BF16(["BF16: Approx. Leak · E=3.1e-3, Gap 1.01"])
    end

    X --> BERT --> HEAD --> QUANT --> OUT --> SVD
    K -. "Fixed rank r=127" .-> SVD
    SVD --> FP32
    SVD --> BF16

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,SVD known
    class HEAD target
    class OUT,FP32 obs
    class BF16 neg
    class BERT,QUANT internal
```

> **Legend:** **Blue** = Fixed-budget prompts & SVD · **Red** = Real `BERT-Tiny` composite head · **Amber** = Rounded outputs & FP32 pass · **Pink dashed** = BF16 spectral-gap collapse (still leaks `0.31%` approximate head).

## 3. Core Idea, Workflow, and Derived Complexity

### Mathematical Principle

Rounding observed logits $\mathbf{Z} \mapsto \widetilde{\mathbf{Z}} = \mathbf{Z} + \mathbf{\Delta}$ adds a bounded quantization noise matrix whose singular values lift the discarded tail floor $\sigma_{d}$ (`2.65e-5` under FP32; `1.712` under BF16). By Wedin's subspace perturbation bound, recovery error scales with the ratio of noise floor to the weakest retained signal singular value ($\sigma_{127} \approx 0.4786$ in FP64): under FP32, $\sigma_{127}/\sigma_{128} \approx 1.81\times 10^4$ keeps perturbation near `10^-8`, whereas under BF16 the noise floor overtakes $\sigma_{127}$, collapsing $\sigma_{127}/\sigma_{128}$ to `1.007` and blurring tail directions while preserving dominant energy (`99.9995%`).

### Algorithmic Workflow

1. **Controlled Output Quantization**: Convert exact FP64 raw scores (`6,836,928` entries across `192+32` queries) via `FP64 -> FP32 RNE -> FP64` (for FP32) or `FP64 -> FP32 RNE -> BF16 RNE -> exact FP64` (for BF16), verified by tie-to-even unit tests.
2. **Unchanged Recovery Pipeline**: Run the exact same query-centered FP64 thin SVD (`r = 127`) as [B03](B03_bert_tiny_real_fp64_raw.md) without extra queries or denoising.
3. **Dual Evaluation**: Score held-out relative residual $H$ (no truth), post-hoc equivalence error $E$ (against exact FP64 truth), spectral gap, and offset complement error.

### Derived Complexity *(Derived from `run_output_rounding.py` + `recover_affine_head`)*

| Resource | Complexity | Concrete Measurement |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $N \ge d$ (`192` fixed budget) | Identical prompts to [B03](B03_bert_tiny_real_fp64_raw.md) |
| **Client Time** | $\mathcal{O}(N^2 V + N^3)$ | FP32 SVD `0.91 s` (`1.23 s` total); BF16 SVD `0.87 s` (`1.24 s` total) |
| **Client Space** | $\mathcal{O}(NV)$ | `44.71 MiB` FP64 working matrix |

## 4. Experimental Results

Real `BERT-Tiny` (`192` train / `32` held-out, target rank `127`; strict pass requires both `E < 1e-6` and `H < 1e-6`):

| Output Precision | Score Rounding Rel. Err | Spectral Gap $\sigma_{127}/\sigma_{128}$ | Equivalence Err ($E$) | Held-Out Resid ($H$) | Offset Orth. Err | Strict Verdict (`<1e-6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FP64 Baseline ([B03](B03_bert_tiny_real_fp64_raw.md)) | `0` | `1.10e11` | `4.58e-15` | `3.29e-15` | `1.29e-13` | **PASS** |
| **FP32 RNE** | `2.55e-8` | **`1.81e4`** | **`4.68e-8`** | **`1.00e-7`** | `4.61e-6` | **PASS** |
| **BF16 RNE** | `1.67e-3` | **`1.007`** | **`3.08e-3`** | **`6.27e-3`** | `2.29e-1` | **FAIL** *(still `0.31%` approx. leak)* |

> **Scope Caveat:** Isolates **output representation rounding** only; does not simulate internal BF16/FP16 matrix-multiplication noise, probability-vector rounding, Top-$k$ truncation, or oversampled denoising (`N >> 192`).

## 5. Source Code Links

- Output-rounding ablation runner: [`code/bert_tiny_real_checkpoint/output_rounding_validation/run_output_rounding.py`](../code/bert_tiny_real_checkpoint/output_rounding_validation/run_output_rounding.py) — `round_output` (L38), `rounding_selftest` (L68), `measure_small_quantization` (L105), `run_small_model` (L209)
- Independent verifier (222 checks): [`code/bert_tiny_real_checkpoint/output_rounding_validation/verify_output_rounding.py`](../code/bert_tiny_real_checkpoint/output_rounding_validation/verify_output_rounding.py) — `verify_small_model` (L52)
