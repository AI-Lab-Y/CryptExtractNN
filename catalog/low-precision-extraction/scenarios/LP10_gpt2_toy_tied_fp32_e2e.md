# LP10: Full Parameter Recovery of Zero-Simplification GPT-2 Style (APE + tanh-GELU + Tied Vocab) in FP64 & Native FP32

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope | Headline Metric | Accompanying Source |
| :--- | :--- | :--- | :--- | :--- |
| **`GPT-2 style`** (`1L–6L`, `d=16–28`, `M≤108`, learnable APE + `tanh-GELU` + `4×` FFN + Final LN + tied `V=64`, random weights) | **Scenario 2 · Continuous Input + Tied-Vocab Raw Logits** (+ `d+4` discrete word queries)<br>Online **`FP64` & Native `FP32`** / Offline `FP64` | **Full Parameter Recovery** (complete `1L–6L` model incl. strictly unseen tied vocabulary `E`) | `FP32` unseen cont. `≤ 7.08e-5`; `small_var 5.05e-7–1.62e-6`; unseen-token logits **`8.38e-6–5.70e-5`** (`d+4` discrete queries) | [`code/experiments/gpt2/gpt2_toy_tied_fp32_e2e/`](../code/experiments/gpt2/gpt2_toy_tied_fp32_e2e/) |

## 1. Abstract

Prior end-to-end GPT-2 style extraction relied on `256-bit` MPFR / 100-digit `mpmath` arithmetic, dropped learnable Absolute Positional Embeddings (APE), replaced official `tanh-GELU` (`gelu_new`), failed on under-determined multi-head configs (`4L/H=16`, `2L/H=14`, `6L`), restricted FFNs to undercomplete width $m \le d-3$, and omitted tied vocabulary heads. This work eliminates all five simplifications and achieves **strict online `FP64` and native IEEE-754 `FP32` end-to-end extraction across `56/56` targets** (`48` main + `8` unseen blind seeds, `2.90M` live `float32` assertions). By combining **Single-Anchor Hessian Subspace Identification (`SA-HSI`)**, **One-Shot Tensor-Completion (`OS-TO-HSA`)**, and **Riemannian Rank-1 Null-Manifold Hunting (`R1-NMH`)**, the attack recovers `4×` overcomplete `tanh-GELU` FFNs (`M = 108` in `0.25–1.77 s`) with `100%` signs and zero layer-ordering errors. Furthermore, it proves the **Final-LN + tied-vocabulary 1D mean blind-spot rescue theorem**, decoupling `36–40` strictly unseen vocabulary embeddings using only **`d+4` discrete token queries** (`8.38e-6–5.70e-5` unseen-token logit error in native `FP32`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 2 (Online FP64 & Native FP32)"]
        X(["Continuous Sequences X_0 in R^(B×n×d), quantized to fp32"])
        DISC(["d+4 Discrete Token IDs (to decouple tied E & gamma_f)"])
        K("Known: Official GPT-2 Micro-Rules (APE, Serial Pre-LN, tanh-GELU, Final LN, Tied E)")
    end

    subgraph MODEL["2. Target Zero-Simplification GPT-2 Style (1L–6L, d=16–28, Tied V=64, Random Weights)"]
        APE["TARGET · Full Learnable APE (W_pos) in Unique Centered Gauge"]
        ATTN["TARGET · 1L–6L Serial Pre-LN No-RoPE Causal MHA (H up to 16)"]
        FFN["TARGET · 4x Overcomplete tanh-GELU FFN (M up to 108) & Final LN"]
        TIED["TARGET · Tied Output Head W_head = E (36–40 Strictly Unseen Tokens)"]
        BLIND["LIMIT · Final-LN 1D Mean Blind Spot (Rescued When b_head != 0)"]
    end

    subgraph REC["3. Five-Stage Native-FP32 Pipeline (Offline FP64)"]
        OUT(["Returned Final-LN Output or 64-Dim Tied Raw Logits in fp32"])
        S1("1. Carrier-Aware Output Head & Unique Centered APE Extraction")
        S2("2. Single-Anchor SA-HSI + OS-TO-HSA Attention Separation")
        S3("3. Riemannian R1-NMH Overcomplete tanh-GELU FFN Recovery (0.25–1.77 s)")
        S4("4. Serial Ordering + 2-Phase L-BFGS Polish + Bounded TRF Vocab Decoupling")
    end

    X --> APE --> ATTN --> FFN --> TIED --> OUT --> S1 --> S2 --> S3 --> S4
    DISC -. "Only d+4 words queried" .-> TIED
    TIED -. "1D mean component diagnosed via bb_orth_norm" .-> BLIND

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,DISC,K,S1,S2,S3,S4 known
    class APE,ATTN,FFN,TIED target
    class OUT obs
    class BLIND barrier
```

> **Legend:** **Blue** = Continuous `float32` queries, `d+4` discrete token queries, and offline `FP64` solver · **Red** = Complete official GPT-2 micro-architecture targets including strictly unseen tied vocabulary rows · **Amber** = Returned native `float32` tied logits · **Pink (dashed)** = Final-LN + tied-vocabulary 1D mean blind-spot condition.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Removing RoPE and adding official `APE`, `tanh-GELU`, `4×` overcomplete FFNs, and tied `LM Head` creates three distinct mathematical challenges under `FP32`:
- **Single-Anchor Hessian Subspace Identification (`SA-HSI`) & `OS-TO-HSA`:** Without RoPE, attention heads cannot be separated by positional frequencies. Evaluating the second-order tangent operator at a single anchor and completing the interaction tensor in one linear step replaces fragile 1D Loewner interpolation, rescuing all previously failing multi-head configurations (`4L/H=16`, `2L/H=14`, `6L`).
- **Riemannian Rank-1 Null-Manifold Hunting (`R1-NMH`):** To separate `4×` overcomplete `tanh-GELU` neurons ($M \le 108$) without 256-bit arithmetic, `R1-NMH` searches for rank-1 singularities directly on the unit sphere manifold, solving `M = 108` in `0.25–1.77 s` with `100%` exact signs.
- **Tied-vocabulary 1D blind-spot theorem:** Because Final LayerNorm removes the all-ones mean vector before multiplying by `E`, continuous queries alone suffer an unidentifiable 1D shift along the mean direction unless the bias term `b_head` is non-zero. Using a black-box diagnostic (`bb_orth_norm`) and bounded trust-region (`TRF`) decoupling on just `d+4` discrete tokens unlocks the entire unseen vocabulary `E` (leaving `36–40` vocabulary words completely unqueried yet accurately recovered).

### Algorithmic Workflow

1. **Stage 1 — Output Head & Centered APE:** Extract `(W_head, b_head)` with exact quantized-input carrier accounting and recover learnable APE in its unique centered gauge.
2. **Stage 2 — No-RoPE Attention (`SA-HSI` + `OS-TO-HSA`):** Separate all attention heads and complete their rank-`r` OV and QK factors in one closed-form step.
3. **Stage 3 — Overcomplete `tanh-GELU` FFN (`R1-NMH`):** Hunt all `M ≤ 108` neurons on the Riemannian manifold and lock `100%` signs.
4. **Stage 4 — Serial Ordering, Polishing & Tied-Vocab Decoupling:** Assign all modules across `1L–6L` with zero errors, run two-phase `L-BFGS` (`maxcor=100`) polishing, and decouple the full tied vocabulary `E` + Final LN $(\gamma_f, \beta_f)$ from `d+4` discrete words.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Native `FP64` Benchmark | Native `FP32` Benchmark |
| :--- | :---: | :---: |
| **Targets Verified (`56/56` Pass)** | `24` main + `3` blind unseen seeds (`27/27`) | `24` main + `5` blind unseen seeds incl. `4L/6L` (`29/29`) |
| **Compute Envelope (`FP32` Full Suite)** | Standard single CPU core | Single CPU core, `4,390.4 s` total, `409 MB` peak RSS |
| **Query Budget (`FP32` per Target)** | — | `297k–1.76M` continuous queries + `72–84` discrete queries (`d+4` words) |
| **Live Online `float32` Assertions** | Pure `FP64` (`0` extended-precision calls) | **`2,904,952`** (`0` errors, isolated online subprocess, `17/17` traps) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Evaluation Regime (`GPT-2 style`, Random Weights) | Online `FP64 / FP64` | Online Native `FP32 / FP64` |
| :--- | :---: | :---: |
| **Rescued Prior Failures (`4L/H=16`, `2L/H=14`, `6L`)** | `100%` pass; unseen `3.08e-12–2.17e-9` | `100%` pass; `100%` FFN signs, `0/0` serial ordering errors |
| **Worst Canonical Parameter Error** | `2.00e-11–3.72e-7` (official `≤ 8.66e-8`) | Full end-to-end functional equivalence |
| **Unseen Continuous Multi-Length (`random` / `mean_shift`)** | `3.08e-12–2.17e-9` | **`≤ 7.08e-5`** (`FP32 copy ≤ 7.06e-5`) / `≤ 1.76e-4` (canonical floor `1.74e-4`) |
| **Overcomplete `4×` Official Configs (`1L m=80`, `4L`, `6L`, `small_var`)** | `≤ 8.66e-8` | **`5.05e-7–1.62e-6`** (`0.81×–1.75×` irreducible `FP32` floor) |
| **Tied Vocabulary Unseen Tokens (`2L/3L, V=64`, `36–40` Unseen Words)** | Logits `3.57e-12–2.49e-9`; `E_unseen 4.44e-13–4.19e-10` | Logits **`8.38e-6–5.70e-5`**; **`E_unseen 4.30e-6–6.41e-5`** (incl. $|\hat{\lambda}|=0.0034$) |
| **Controlled Ablations (`5/5` Pass)** | Verified | `5/5` controlled ablations confirmed |

> **Scope & Honest Boundaries:** Uses scaled-down random-weight models (`d ≤ 28`, `M ≤ 108`, `L ≤ 6`, `V = 64`) to achieve full end-to-end recovery with zero micro-architectural simplifications. Full-scale (`124M / 355M`) and real pretrained `openai-community/gpt2` studies are presented in `LP09`, `LP08`, and `LP07`.

## 5. Verification & Source Code Links

- **Independent Verification:** Passed independent AST/precision auditing, isolated online subprocess checks, zero-leakage checks, and `8` unseen blind seeds across both `FP64` and native `FP32` benchmarks.
- **Bundled Source Code (`code/`):** [`code/experiments/gpt2/gpt2_toy_tied_fp32_e2e/`](../code/experiments/gpt2/gpt2_toy_tied_fp32_e2e/) ([`run_gpt2_fp32_benchmark.py`](../code/experiments/gpt2/gpt2_toy_tied_fp32_e2e/run_gpt2_fp32_benchmark.py), [`ffn_gpt2_fp32.py`](../code/experiments/gpt2/gpt2_toy_tied_fp32_e2e/ffn_gpt2_fp32.py), [`test_compliance_audit.py`](../code/experiments/gpt2/gpt2_toy_tied_fp32_e2e/test_compliance_audit.py)) · [`code/experiments/gpt2/gpt2_toy_tied_fp64_e2e/`](../code/experiments/gpt2/gpt2_toy_tied_fp64_e2e/) ([`run_gpt2_fp64_benchmark.py`](../code/experiments/gpt2/gpt2_toy_tied_fp64_e2e/run_gpt2_fp64_benchmark.py)) · [`shared_tools/`](../code/shared_tools/).
