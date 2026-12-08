# LP12: Full Parameter Recovery of T5 Style Shared-Bias ReLU Dual-Stack Transformers in FP64 & Native FP32

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope | Headline Metric | Accompanying Source |
| :--- | :--- | :--- | :--- | :--- |
| **`T5 style`** (`2+2 / 2+3 / 3+3`, `d=12–32`, Pre-RMSNorm + official shared exact/log relative bias + ReLU dual-stack, random weights) | **Scenario 3 · Continuous Dual-Stack Input $(X_{\text{enc}}, Y_{\text{dec}})$ + Decoder Final-RMSNorm State**<br>Online **`FP64` & Native `FP32`** / Offline `FP64` | **Full Parameter Recovery** (complete dual-stack Encoder + Decoder + Cross-Attention + all `885` shared bias buckets) | `100%` ReLU signs; `FP64` worst param `≤ 6.46e-12`; **`FP32` worst param `≤ 5.17e-6`** (survives `κ ≤ 73,054`); sub-ULP post-polish residual | [`code/experiments/t5/t5_dualstack_fp32_e2e/`](../code/experiments/t5/t5_dualstack_fp32_e2e/) |

## 1. Abstract

This work provides the first **full dual-stack Encoder–Decoder end-to-end extraction under Scenario 3 in both IEEE-754 `FP64` and native `FP32`**. Prior T5 extraction either required `110-bit` `mpmath` arithmetic with extreme $10^{14}$ probes and hardcoded shapes, or failed completely on Encoder ReLU sign recovery in `FP64` (`≤ 73.44%` accuracy across three attempted methods). By introducing **projective / tangential tail-Jacobian elimination** (compressing sign-determination conditioning from $10^7$ to $O(1)$), **truncated-whitening joint eigenspace pencils** (avoiding $B_\ell^{-1}$ inversion even at $\kappa = 73{,}054$), and **single-query memory orthogonal-continuation Jennrich splitting** for Cross-Attention, this algorithm achieves **100% ReLU sign recovery and full dual-stack functional equivalence across `38/38` targets** (`2+2`, asymmetric `2+3`, and `3+3` including `4` ill-conditioned stress tests and `10` unseen blind seeds). Pure `FP64` reaches **`1.46e-12–6.46e-12`** worst canonical parameter error; **online native `FP32`** survives extreme ill-conditioning ($\kappa(B_{\text{enc}}[0]) = 73{,}054$) to reach **`2.54e-6–5.17e-6`** worst parameter error, **`5.62e-6–4.95e-5`** across `400` unseen sequences up to length `(24, 26)` (covering all `885` exact + logarithmic shared relative-bias buckets), and **`< 1` `FP32` ULP** (`8.48e-8–1.03e-7`) residual after polishing.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 3 (Online FP64 & Native FP32)"]
        XENC(["Continuous Encoder Input X_enc in R^(n_e × d), quantized to fp32"])
        YDEC(["Continuous Decoder Input Y_dec in R^(n_d × d), quantized to fp32"])
        K("Known: Official T5 Micro-Rules (Pre-RMSNorm, Shared Exact+Log Rel Bias, ReLU, No Scale)")
    end

    subgraph MODEL["2. Target T5 Style Dual-Stack Encoder-Decoder (2+2 / 2+3 / 3+3, Random Weights)"]
        ENC["TARGET · 2–3L Bidirectional Encoder (Self-Attn + 2x Overcomplete ReLU FFN)"]
        CROSS["TARGET · Cross-Attention Bridging Encoder Memory to Decoder"]
        DEC["TARGET · 2–3L Causal Decoder (Self-Attn + Cross-Attn + ReLU FFN + Final RMSNorm)"]
        BIAS["TARGET · All 885 Official Cross-Layer Shared Exact & Logarithmic Rel-Bias Buckets"]
    end

    subgraph REC["3. Five-Stage Dual-Stack Native-FP32 Pipeline (Offline FP64)"]
        OUT(["Returned Decoder Final-RMSNorm Hidden State in Native fp32"])
        S1("1. Projective Tail-Jacobian Elimination & Quantized Unit Tangent -> 100% ReLU Signs")
        S2("2. Truncated Right-Whitened Joint Pencils (No B_l^-1; Survives kappa <= 73,054)")
        S3("3. Single-Query Memory Orthogonal Jennrich Cross-Attention & 3-Token Linear QK")
        S4("4. Global Alignment of All 885 Shared Bias Buckets + Sub-ULP Polishing")
    end

    XENC --> ENC --> CROSS --> DEC --> OUT --> S1 --> S2 --> S3 --> S4
    YDEC --> DEC
    BIAS -. "Shared across layers (exact + log buckets)" .-> ENC
    BIAS -. "Shared across layers (exact + log buckets)" .-> DEC

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    class XENC,YDEC,K,S1,S2,S3,S4 known
    class ENC,CROSS,DEC,BIAS target
    class OUT obs
```

> **Legend:** **Blue** = Continuous dual-stack `float32` probes, T5 architecture priors, and offline `FP64` solver · **Red** = Full bidirectional Encoder, Cross-Attention, causal Decoder, and all `885` official shared relative-bias buckets · **Amber** = Returned native `float32` Decoder Final-RMSNorm representation.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Official `T5` uses biasless Pre-RMSNorm ($\varepsilon = 10^{-6}$, non-unit gain), unscaled dot-product attention (no $1/\sqrt{r}$), cross-layer shared exact + logarithmic relative position bias buckets, and $2\times$ overcomplete biasless ReLU FFNs. Three core numerical innovations unlock both `FP64` and native `FP32` without any extended precision:
- **Projective / tangential tail-Jacobian elimination (`100%` ReLU signs):** Because Encoder ReLU neurons are observed only after traversing the entire Decoder and Final RMSNorm, raw sign determination suffers $10^7$ conditioning. Projecting onto the unit tangent field $S_{\text{tan}}$ and eliminating tail Jacobians compresses conditioning to $O(1)$ and cuts `FP32` noise by **`119.4×`**, lifting Encoder ReLU sign recovery from `≤ 73.44%` failure to **`100.0%` across every single run**.
- **Truncated right-whitened joint eigenspace pencils:** Avoids explicit inversion of ill-conditioned layer transition matrices $B_\ell^{-1}$ during attention splitting. Even when an adversarial stress-test layer reaches $\kappa(B_{\text{enc}}[0]) = 73{,}054$, the joint pencil cleanly separates every head without blow-up.
- **Single-query memory orthogonal-continuation Jennrich Cross-Attention & 3-token linear QK:** Extracts Cross-Attention heads directly from orthogonal continuations of encoder memory while recovering unscaled QK matrices and all `885` official exact + logarithmic shared relative-bias buckets linearly from 3-token mixed derivatives. Controlled ablations verify **`59.4×–1,928×`** noise reduction across the four `FP32` denoising stages.

### Algorithmic Workflow

1. **Single-Token Chain & `100%` ReLU Signs:** Recover all Encoder and Decoder FFN neurons (`m = 2d`) and lock `100%` exact ReLU signs via projective tail-Jacobian elimination and quantized unit tangent fields.
2. **Truncated-Whitening Self-Attention Splitting:** Separate bidirectional Encoder and causal Decoder self-attention heads via joint eigenspace pencils without inverting $B_\ell$.
3. **Cross-Attention Splitting:** Run single-query memory orthogonal-continuation Jennrich splitting and 3-token mixed-derivative linear QK extraction.
4. **Shared Relative-Bias Alignment & Sub-ULP Polishing:** Globally align all `885` official exact + logarithmic relative-bias buckets and polish full dual-stack parameters to `< 1` `FP32` ULP (`8.48e-8–1.03e-7`).

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Pure `FP64 / FP64` | Online Native `FP32 / FP64` |
| :--- | :---: | :---: |
| **Targets Verified (`38/38` Pass)** | `6+3` ($n=1$) + `9+5` (dual-stack) = `23/23` | `9` main + `4` high-$\kappa$ stress + `2` blind = `15/15` |
| **Query Budget (`FP32` per Run)** | Standard CPU | `3.73M–12.30M` queries per dual-stack model |
| **Live Online `float32` Assertions** | Pure `FP64` (`0` extended-precision calls) | **`4.18M–31.08M`** per run (`0` errors) |
| **Precision & Leakage Checks** | Zero hardcoding, zero leakage | `0` AST violations, zero SciPy, `17/17 + 16/16` traps, `32-bit BLAS = True` |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Target Architecture (`T5 style`, Random Weights) | Online `FP64 / FP64` | Online Native `FP32 / FP64` |
| :--- | :---: | :---: |
| **Encoder & Decoder ReLU Sign Accuracy** | **`1,824/1,824` & `1,320/1,320` (`100%`)** | **`1,824+/1,824+` (`100%`)** |
| **Shared Exact + Log Relative-Bias Buckets (`885` Total)** | `885/885` aligned (`≤ 4.33e-12`) | `885/885` aligned globally |
| **Worst Canonical Parameter Error (`2+2`, `2+3`, `3+3`)** | **`1.46e-12–6.46e-12`** | **`2.536e-6–5.171e-6`** (even at $\kappa(B_{\text{enc}}[0]) = 73{,}054$) |
| **`400` Unseen Dual-Stack Sequences (incl. `(24, 26)` Log Buckets)** | **`6.98e-12–2.52e-11`** | `FP32` copy `max_abs` **`5.618e-6–4.950e-5`** (`max_rel ≤ 1.753e-6`) |
| **Post-Polish Residual & Controlled Ablations** | Machine-precision floor | **`8.476e-8–1.033e-7` (`< 1` `FP32` ULP)**; `59.4×–1,928×` ablation gains |

> **Scope & Honest Boundaries:** Uses scaled-down random-weight dual-stack models (`d ≤ 32`, up to `3+3` layers) with zero official T5 micro-architectural simplifications. The Cross-Attention single-query memory probe amplitude $s_{\text{enc}} = 2 \times 10^7$ stays cleanly inside IEEE-754 `FP32` normal range (`max = 3.4e38`) but is not compatible with `FP16` (`max = 65,504`). On rare unseen random `3+3` draws, a single solver seed may occasionally need a second seed restart for single-token FFN tail sensitivity.

## 5. Verification & Source Code Links

- **Independent Verification:** Passed independent AST/precision auditing, zero-leakage checks, `4` extreme ill-conditioning stress tests ($\kappa \le 73{,}054$), and `10` unseen blind seeds across `2+2`, `2+3`, and `3+3` architectures (`38/38` targets pass).
- **Bundled Source Code (`code/`):** [`code/experiments/t5/t5_dualstack_fp32_e2e/`](../code/experiments/t5/t5_dualstack_fp32_e2e/) ([`t5_fp32_online_model.py`](../code/experiments/t5/t5_dualstack_fp32_e2e/t5_fp32_online_model.py), [`recovery_n1_fp32.py`](../code/experiments/t5/t5_dualstack_fp32_e2e/recovery_n1_fp32.py), [`recovery_e2e_fp32.py`](../code/experiments/t5/t5_dualstack_fp32_e2e/recovery_e2e_fp32.py), [`run_t5_fp32_benchmark.py`](../code/experiments/t5/t5_dualstack_fp32_e2e/run_t5_fp32_benchmark.py)) · [`code/experiments/t5/t5_dualstack_fp64_e2e/`](../code/experiments/t5/t5_dualstack_fp64_e2e/) ([`run_t5_fp64_benchmark.py`](../code/experiments/t5/t5_dualstack_fp64_e2e/run_t5_fp64_benchmark.py)) · [`shared_tools/`](../code/shared_tools/).
