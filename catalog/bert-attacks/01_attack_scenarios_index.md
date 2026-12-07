# Document 1: BERT Attack Scenarios Index (B01–B08)

[← Back to Catalog Home](README.md) · [Architecture View (Document 2)](02_model_architectures_index.md) · [Source Code](code/README.md)

This index decomposes all BERT-related parameter-recovery attacks, real-checkpoint validations, and exact non-identifiability audits in `method_summary/` into **8 distinct scenarios (`B01`–`B08`)**, keyed by `(BERT architecture variant + attacker knowledge/interface + recovery target)`.

## Quick Comparison Table

| ID | Scenario | Target BERT Variant | Access Classification | Headline Result | Derived Dominant Complexity | Report |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **B01** | Pre-LN Continuous End-to-End Backbone | Pre-LN BERT (`1/16`, `2/16`) | Continuous-Input Black-Box (FP64) | `L=1`: param `2.09e-7`, out `5.46e-7`; `L=2`: param `7.25e-7`, out `1.07e-6` (hard cap `m <= d-2`) | Queries $\Theta(d^2 q_\theta + d^3)$; Time $\mathcal{O}(d^7 + H_{\mathrm{tot}} d^6)$ | [Open](scenarios/B01_preln_continuous_end_to_end.md) |
| **B02** | Post-LN Base Affine MLM Head (K0) | Synthetic Post-LN (`2/12, V=32`) | Pure Discrete Black-Box (K0) | Exact ranks `12/11`; aligned `1.08–1.85e-15`; held-out `3.72–7.33e-16` (3 seeds) | Queries $N \ge d$; Time $\mathcal{O}(NV\min(N,V))$ | [Open](scenarios/B02_postln_toy_affine_mlm_head.md) |
| **B03** | Real `BERT-Tiny` FP64 Full Raw Scores | `google/bert_uncased_L-2_H-128_A-2` | Pure Discrete Black-Box (Regime I) | Rank `127/127` (gap `1.10e11`); equiv. `4.58e-15`; held-out `3.29e-15` (`2.93 s`) | Queries $N \ge d$ (`192`); Time $\mathcal{O}(N^2 V + N^3)$ | [Open](scenarios/B03_bert_tiny_real_fp64_raw.md) |
| **B04** | Real `BERT-Tiny` FP64 Full Probabilities | `google/bert_uncased_L-2_H-128_A-2` | Pure Discrete Black-Box (Regime I) | Rank `127/127` (gap `2.49e11`, `0` underflow); equiv. `3.31e-15`; held-out `3.39e-15` | Queries $N \ge d$ (`192`); Time $\mathcal{O}(N^2 V + N^3)$ | [Open](scenarios/B04_bert_tiny_real_fp64_probs.md) |
| **B05** | Real `BERT-Tiny` FP32 & BF16 Rounding | `google/bert_uncased_L-2_H-128_A-2` | Pure Discrete Black-Box (Quantized) | FP32 **PASS** (`E=4.68e-8, H=1.00e-7`); BF16 fails `<1e-6` yet leaks `0.31%` (`E=3.08e-3`) | Queries $N \ge d$ (`192`); Time $\mathcal{O}(N^2 V + N^3)$ | [Open](scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md) |
| **B06** | Frozen-Baseline Final-FFN Bias Update (K1) | Synthetic Post-LN (`2/12, V=32`) | **Strong-Prior Grey-Box (K1)** | Centered $\mathbf{P}\boldsymbol{\delta}$ rel. err `6.31e-15–2.81e-14` (`12` queries, `6` LM evals); mean invisible | Queries $N$ (`12`); Time $\mathcal{O}(NL C_{\mathrm{blk}} + I_{\mathrm{lm}} N V d^2)$ | [Open](scenarios/B06_postln_frozen_baseline_ffn_bias_update.md) |
| **B07** | MLM-Blind Encoder LN Shift via `[CLS]` (K2) | Synthetic Post-LN (`2/12, V=32`) | **Dual-Readout Grey-Box (K2)** | MLM diff `~1.5e-15` (blind); `[CLS]` recovers **full** $\boldsymbol{\delta}$ incl. mean to `9.25e-14–1.05e-12` (`16` queries) | Queries $N \ge \lceil d/2\rceil$ (`16`); Time $\mathcal{O}(NL C_{\mathrm{blk}} + I_{\mathrm{lm}} N d^3)$ | [Open](scenarios/B07_postln_dual_readout_cls_encoder_beta.md) |
| **B08** | Exact Symmetries, Context Probes & Feature Inversion | Pre-LN vs. Post-LN (`2/12, V=32`) | Owner Audit & Conditional Bound | 7 exact symmetries verified (`<= 2.67e-15`); bidir. TV `0.0015–0.751`; Pre/Post FFN shift `0.584` vs `2.2e-15` | Probes: $2P_{\mathrm{pair}}$ calls; Cond. $\mathbf{P}\mathbf{v}$: $\mathcal{O}(Vd^2)$ setup + $\mathcal{O}(Vd)$/query | [Open](scenarios/B08_preln_vs_postln_structural_controls.md) |

---

## Structured Scenario Entries (B01–B08)

### B01: Pre-LN Bidirectional BERT — Continuous Residual-State End-to-End Extraction

- **(1) Target Model**: Synthetic Pre-LN bidirectional encoder (`X <- X + Attn(LN(X))`, `X <- X + FFN(LN(X))`, multi-head softmax with Q/K/V/O biases, exact GELU FFN, affine LN with $\epsilon=10^{-5}$; no tokenizer/embeddings/MLM head). Verified on `L=1, d=16, H=4, d_ff=8` and `L=2, d=16, H=2, d_ff=4` (`seed=0`); explicit failure boundaries on `L=3, d=16, m=12`, `L=2, d=20, m=8`, `>= 6 heads`, and `m = L·d_ff > d-2`.
- **(2) Attacker Knowledge & Classification**: Public architecture, dimensions, GELU, and LN $\epsilon=10^{-5}$; attacker chooses arbitrary continuous post-embedding matrices $X \in \mathbb{R}^{d\times n}$ and observes full final residual matrices in FP64 (zero weight/activation/gradient access). **Classification: Continuous-Input Black-Box Oracle (High-Precision FP64).**
- **(3) Recovery Target**: Complete functionally-equivalent effective backbone parameters in centered coordinates ($d_b = d-1$): attention $\{M_h, u_h, M_{OV,h}\}$, FFN $\{G, b, D\}$, sublayer precedence ordering, and per-sublayer constants $\{C_k\}$ (modulo permutation & LN all-ones nullspace).
- **(4) Recovery Effectiveness**: `L=1`: max aligned parameter error **`2.088e-7`**, max output error **`5.462e-7`** across 12 scale×length grids (`G0` error `9.758e-11`, `G1` rel. residual `5.386e-8`). `L=2`: max aligned parameter error **`7.246e-7`**, max output error **`1.074e-6`** (`G0` error `1.675e-10`, `G1` rel. residual `1.296e-8`).
- **(5) Detailed Attack Report**: [`scenarios/B01_preln_continuous_end_to_end.md`](scenarios/B01_preln_continuous_end_to_end.md)

---

### B02: Original Post-LN BERT (Synthetic) — Discrete-Token Base Affine MLM Head Recovery (K0)

- **(1) Target Model**: Synthetic original-order Post-LN BERT (`L=2, d=12, H=3, d_head=4, d_ff=24, V=32, T=6`, entry LN over word+position+token-type, exact erf GELU, tied dense→GELU→affine LN→vocab MLM head with independent vocab bias, `eps=1e-12`, seeds `{7, 19, 37}`).
- **(2) Attacker Knowledge & Classification**: Public architecture and hidden width $d$; discrete length-6 prompts `[CLS, left, MASK, SEP, right, SEP]` returning complete FP64 raw MLM logits at `[MASK]` (zero weights/activations/continuous inputs). **Classification: Pure Discrete Black-Box (K0 / Regime I).**
- **(3) Recovery Target**: Fused affine variation head $\mathbf{B} = \mathbf{E}\mathbf{\Gamma}_m\mathbf{T} \in \mathbb{R}^{V\times(d-1)}$ modulo $GL(d-1)$, affine offset $\mathbf{c} = \mathbf{E}\boldsymbol{\beta}_m + \mathbf{b}$ modulo $\mathrm{col}(\mathbf{B})$, and centered/raw effective ranks ($d-1=11$ / $d=12$).
- **(4) Recovery Effectiveness**: Over `64` training and `16` held-out prompts (3 seeds): exact raw rank `12` & centered rank `11` (gap ratio `6.45e12–8.19e13`), aligned head error **`1.082e-15–1.847e-15`**, orthogonal offset error `4.747e-15–5.519e-15`, held-out affine projection residual `3.716e-16–7.329e-16`.
- **(5) Detailed Attack Report**: [`scenarios/B02_postln_toy_affine_mlm_head.md`](scenarios/B02_postln_toy_affine_mlm_head.md)

---

### B03: Real Pretrained `BERT-Tiny` — Discrete-Token FP64 Full Raw Scores MLM Head Recovery

- **(1) Target Model**: Official open-weight `google/bert_uncased_L-2_H-128_A-2` (`BERT-Tiny`, `4,433,468` params, `L=2, d=128, H=2, d_ff=512, V=30,522`, Post-LN, tied MLM head with `cls.predictions.bias`, revision `30b0a37ccaaa32f332884b96992754e246e48c5f`).
- **(2) Attacker Knowledge & Classification**: Public architecture/tokenizer; `192` training and `32` held-out length-8 random discrete prompts (`[CLS] ... [MASK]@4 ... [SEP]`) returning complete FP64 raw MLM logits (local deterministic FP64 forward; checkpoint weights loaded strictly post-hoc for evaluation). **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Effective post-MLM-LN composite head $\mathbf{B} = \mathbf{E}\mathbf{\Gamma}_m\mathbf{T} \in \mathbb{R}^{30522\times 127}$ modulo $GL(127)$, numerical rank $d-1=127$, and identifiable offset complement modulo $\mathrm{col}(\mathbf{B})$.
- **(4) Recovery Effectiveness**: Exact numerical rank `127/127` (spectral gap `1.10e11`), post-hoc equivalence error **`4.58e-15`**, held-out relative residual **`3.29e-15`**, offset complement error `1.29e-13`; SVD runs in `1.00 s` (`44.71 MiB` training score matrix).
- **(5) Detailed Attack Report**: [`scenarios/B03_bert_tiny_real_fp64_raw.md`](scenarios/B03_bert_tiny_real_fp64_raw.md)

---

### B04: Real Pretrained `BERT-Tiny` — Discrete-Token FP64 Full Probabilities MLM Head Recovery

- **(1) Target Model**: Same official `google/bert_uncased_L-2_H-128_A-2` (`d=128, V=30,522`) and identical `192` train / `32` held-out prompts as B03.
- **(2) Attacker Knowledge & Classification**: Public architecture/tokenizer; discrete `[MASK]` prompts returning **complete FP64 probabilities** (softmax erases a per-query vocabulary-common scalar constant; `0` FP64 underflows). **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Vocabulary-centered composite head $\mathbf{P}_V\mathbf{B} = \mathbf{P}_V\mathbf{E}\mathbf{\Gamma}_m\mathbf{T}$ modulo $GL(127)$ and centered rank `127` (vocabulary-common shifts along $\mathbf{1}_V$ are erased and strictly unrecoverable).
- **(4) Recovery Effectiveness**: Exact numerical rank `127/127` (spectral gap `2.49e11`), post-hoc equivalence error **`3.31e-15`**, held-out relative residual **`3.39e-15`**, offset complement error `1.17e-13`; SVD runs in `1.11 s` (`0` probability underflows).
- **(5) Detailed Attack Report**: [`scenarios/B04_bert_tiny_real_fp64_probs.md`](scenarios/B04_bert_tiny_real_fp64_probs.md)

---

### B05: Real Pretrained `BERT-Tiny` — FP32 & BF16 Output-Precision Rounding Ablation

- **(1) Target Model**: Official `google/bert_uncased_L-2_H-128_A-2` (`d=128, V=30,522`) under identical `192` train / `32` held-out discrete `[MASK]` queries as B03, with attacker-observed complete raw MLM scores quantized via IEEE FP32 RNE or BF16 RNE (internal forward and recovery linear algebra stay FP64 to isolate output rounding).
- **(2) Attacker Knowledge & Classification**: **Pure Discrete Black-Box (Regime I, quantized score outputs)**; fixed target rank `r = 127`.
- **(3) Recovery Target**: Sensitivity of effective composite head $\mathbf{B}$ recovery, spectral gap, and held-out projection to FP32 and BF16 output rounding (strict pass threshold: both `E < 1e-6` and `H < 1e-6`).
- **(4) Recovery Effectiveness**: **FP32 PASSES** (`E = 4.68e-8`, `H = 1.00e-7`, spectral gap `1.81e4`, offset error `4.61e-6`). **BF16 FAILS** the `<1e-6` precision bar (spectral gap collapses to `1.007`), yet still leaks an approximate head with **`0.31%` equivalence error** (`E = 3.08e-3`, `H = 6.27e-3`, `99.9995%` retained energy).
- **(5) Detailed Attack Report**: [`scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md`](scenarios/B05_bert_tiny_real_fp32_bf16_rounding.md)

---

### B06: Original Post-LN BERT — Frozen-Baseline Final-FFN Bias Update Recovery via MLM-Only (K1)

- **(1) Target Model**: Synthetic original-order Post-LN BERT (`L=2, d=12, H=3, d_ff=24, V=32, T=6`, seeds `{7, 19, 37}`) where *only* the final Post-LN block's FFN output bias $\mathbf{b}_2$ changes ($\boldsymbol{\delta} = \mathbf{b}_{2,\mathrm{target}} - \mathbf{b}_{2,\mathrm{base}}$).
- **(2) Attacker Knowledge & Classification**: Full white-box knowledge of the **entire frozen baseline and MLM head** + discrete token queries (`N=12` prompts) returning complete FP64 raw MLM logits at `[MASK]` from the updated target (zero target hidden-state access). **Classification: Strong-Prior Grey-Box (K1 — narrow version-diff audit).**
- **(3) Recovery Target**: Centered (zero-mean) update $\mathbf{P}\boldsymbol{\delta} = \mathbf{T}\mathbf{p} \in \mathbb{R}^d$; the common-mean shift $\bar{\delta}\mathbf{1}$ is strictly annihilated by the immediately following Post-LN (`LN_2`).
- **(4) Recovery Effectiveness**: Converges in `6` LM evaluations across all 3 seeds (`N=12` queries): centered update relative error **`6.305e-15–2.813e-14`** (max abs `9.957e-16–2.047e-15`), post-recovery logit error `2.289e-16–3.514e-16`; true means (`0.193–0.222`) remain strictly unrecovered.
- **(5) Detailed Attack Report**: [`scenarios/B06_postln_frozen_baseline_ffn_bias_update.md`](scenarios/B06_postln_frozen_baseline_ffn_bias_update.md)

---

### B07: Original Post-LN BERT — MLM-Blind Final Encoder LN Shift Recovery via Frozen `[CLS]` Head (K2)

- **(1) Target Model**: Synthetic original-order Post-LN BERT (`L=2, d=12, H=3, d_ff=24, V=32, T=6`, seeds `{7, 19, 37}`) with exact cross-module compensation $\boldsymbol{\beta}_{e,\mathrm{target}} = \boldsymbol{\beta}_e + \boldsymbol{\delta}$ and $\mathbf{a}_{\mathrm{target}} = \mathbf{a} - \mathbf{A}\boldsymbol{\delta}$ (leaving all MLM logits mathematically unchanged).
- **(2) Attacker Knowledge & Classification**: Exact frozen baseline + K1 + **additional frozen, known `[CLS]` pooler & 2-class raw sentence-score readout** queried on `N=16` paired discrete prompts. **Classification: Dual-Readout Strong-Prior Grey-Box (K2).**
- **(3) Recovery Target**: **Full** $d$-dimensional shift $\boldsymbol{\delta}\in\mathbb{R}^d$, **including its common-mean component** (because $\boldsymbol{\beta}_e$ acts post-LN and enters the `[CLS]` pooler directly without another encoder LN).
- **(4) Recovery Effectiveness**: While MLM max abs difference stays at machine zero (`1.33e-15–1.55e-15`), `[CLS]` LM fitting (`7–10` evaluations, `N=16` prompts) recovers full $\boldsymbol{\delta}$ to relative error **`9.251e-14–1.052e-12`** (mean-component abs error `7.618e-16–1.585e-14`, CLS residual `1.548e-16–1.999e-16`).
- **(5) Detailed Attack Report**: [`scenarios/B07_postln_dual_readout_cls_encoder_beta.md`](scenarios/B07_postln_dual_readout_cls_encoder_beta.md)

---

### B08: Pre-LN vs. Post-LN BERT — Exact Symmetries, Bidirectional Probing & Conditional Feature Inversion

- **(1) Target Model**: Matched pair of `L=2, d=12, H=3, d_ff=24, V=32` encoders — Pre-LN `PreLNBert` augmented with tied MLM head (`T=4`) and original-order Post-LN `ToyBert` (`T=6`, entry LN, tied MLM, frozen `[CLS]` head), across seeds `{7, 19, 37}`.
- **(2) Attacker Knowledge & Classification**: **Owner-Side Structural Audit & Conditional Mathematical Bounds** (non-blind diagnostic / negative-boundary catalog): combines discrete cross-sentence perturbation probes, owner-constructed exact symmetry counterexamples, and conditional known-head activation inversion (`P v` given known `B, c, eps_m > 0`).
- **(3) Recovery Target**: Characterizes (a) bidirectional right-context leakage via TV distance; (b) **7 exact non-identifiability symmetries** (key bias, Q/K & V/O gauges, Post-LN common-mean attention/FFN bias, MLM $\boldsymbol{\beta}_m$/vocab-bias compensation, position/type transfer, tied word/position transfer under logprobs, and final-LN/MLM-dense compensation); (c) Pre-LN vs. Post-LN divergence on uniform final-FFN bias shifts; and (d) conditional exact recovery of post-GELU centered features $\mathbf{P}\mathbf{v}$ (but not $\mathbf{h}$ due to GELU non-injectivity).
- **(4) Recovery Effectiveness**: All 7 exact symmetries verified to machine zero (`0` to `2.67e-15`); bidirectional cross-sentence TV `0.00153–0.25934` (Post-LN) and `0.11301–0.75104` (Pre-LN), dropping to `0` when right keys are masked; Pre-LN uniform final-FFN shift produces `0.584` logit change vs. `2.22e-15` in Post-LN; tied word-position transfer changes raw logits (`0.249–0.306`) while remaining invisible to logprobs (`<= 2.67e-15`).
- **(5) Detailed Attack Report**: [`scenarios/B08_preln_vs_postln_structural_controls.md`](scenarios/B08_preln_vs_postln_structural_controls.md)
