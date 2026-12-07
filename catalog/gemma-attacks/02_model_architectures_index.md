# Document 2: Model Architectures Index (A01–A09)

[← Back to Catalog Home](README.md) · [Attack Scenarios (Document 1)](01_attack_scenarios_index.md) · [Source Code](code/README.md)

This index synthesizes all discrete-input attacks, operational boundaries, and API hardening guidance across the **9 Gemma-style model architecture families (`A01`–`A09`)** evaluated in *Partial Parameter Recovery from Gemma-Style Architectures via Black-Box Queries: Identifiability and Limits*. Each entry generalizes across every applicable API permission regime and links directly to its architecture-level report and underlying scenario reports (`S01`–`S17`).

> **Cross-Architecture Grey-Box Corollary (Class C, [S17](scenarios/S17_public_base_finetuning_shift.md)):** For *any* of the nine tied-head Gemma families fine-tuned from a public open-weight parent checkpoint $\mathbf{E}_0$, once any Class A interface recovers the adapted subspace $\mathcal{S}_1$, a grey-box adversary holding $\mathbf{E}_0$ requires **zero extra queries** to isolate the orthogonal-complement update column space $\mathrm{col}\bigl((\mathbf{I}_V-\mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E}\bigr)$; conversely, frozen-head LoRA ($\Delta\mathbf{E}=\mathbf{0}$) and updates $\mathbf{E}_1=\mathbf{E}_0\mathbf{G}+\mathbf{1}\mathbf{a}^{\mathsf{T}}$ remain completely invisible to head-subspace recovery.

## Quick Architecture Comparison Table

| ID | Architecture Family | Key Structural Features | Linked Scenarios | Applicable Regimes | Core Risk Profile & Boundary | Report |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: |
| **A01** | **Gemma 1 Family** | Tied linear head, RoPE, GeGLU, Final-RMSNorm, uncapped | S01, S02, S17 | Pure Black-Box (Regime I) + Grey-Box | Head $\mathcal{S}$ (`10^-15–10^-10`) & width $d$; RMSNorm fixes $\mathbf{E}_{\mathrm{eff}}\bmod O(d)$ (`4.8e-7` under unit gains); unequal gains block raw $\mathbf{E}\mathbf{E}^{\mathsf{T}}$ | [Open](architectures/A01_gemma1.md) |
| **A02** | **Gemma 2 Family** | Final tanh soft cap (`c=30`), attn soft cap, sandwich RMSNorm | S03–S08, S17 | Regime I + Regime II (`logit_bias`) + Grey-Box | All 6 interfaces expose pre-cap $\mathcal{S}$: abs. capped `5.9e-10`, pre-cap bias `3.5–8.5e-9`, post-cap/exact full logp `4.0e-7–5.5e-5`; bias placement dominates (`47–15,840×`) | [Open](architectures/A02_gemma2.md) |
| **A03** | **Gemma 3 Family** | 5:1 local/global SWA, QK-Norm, uncapped (incl. real 270M) | S09, S10, S17 | Pure Black-Box (Regime I) + Grey-Box | Real `270M` (`V=262k`, `1,605×` gains): FP64/8-dec/FP32 reach `10^-14–10^-7` & $\hat{d}=640$; BF16 breaks raw blind width ($\hat{d}=2$) yet retains `99.83–99.94%` energy | [Open](architectures/A03_gemma3.md) |
| **A04** | **Gemma 3n (MatFormer)** | Weight-sharing nested FFN widths, PLE, elastic serving | S11, S17 | Regime I + Regime II (paired) + Diag. + Grey-Box | Single head `5.91e-10`; paired `L=1` isolates 8 outer channels (`2.64e-8`); global `L>=2` masked (`0.515–0.755`) by Jacobian spreading | [Open](architectures/A04_gemma3n_matformer.md) |
| **A05** | **Gemma 4 E (4-Bit QAT)** | Synthetic uniform 4-bit tied embedding grid ($\Delta\approx 0.129$) | S12, S17 | Regime I (head) + Oracle Diag. + Grey-Box | 2-dec pre-rounding error `8.22e-4 << Delta/2` gives `100%` oracle snapping; blind extraction blocked by unknown $\mathbf{G}$/$\mathbf{Q}$ rotation | [Open](architectures/A05_gemma4E_quantized.md) |
| **A06** | **Gemma 4 MoE Family** | Top-2 of 6 sparse expert routing, tied vocabulary head | S13, S17 | Regime I + Eval Control (Neg.) + Grey-Box | Shared head leaks cleanly (`6.16e-10`); discrete single-token probes give position-dependent AUROC (`0.598–0.733` raw / `0.520–0.689` norm.) with zero hyperplane recovery | [Open](architectures/A06_gemma4_moe.md) |
| **A07** | **RecurrentGemma (RG-LRU)** | Standalone 1-layer gated linear recurrence (Griffin core) | S14, S17 | Regime II (temporal abs. raw) + Grey-Box | `d=16` head `5.41e-10`; `d=4` gauge fixing + 4-ctx fit recovers decay spectra to `2.66e-6`; 1-ctx fails cross-context (`0.247–0.271`) | [Open](architectures/A07_recurrentgemma_rglru.md) |
| **A08** | **PaliGemma 2 Family** | 2-pos bidirectional prefix mask + Gemma 2 `c=30` backbone | S15, S17 | Regime I (+ Regime II transfer) + Grey-Box | Bidirectional prefix leaves soft-capped readout intact; Gemma 2 `arctanh` inversion transfers verbatim (`6.33e-10`) | [Open](architectures/A08_paligemma2.md) |
| **A09** | **DiffusionGemma Family** | Bidirectional masked diffusion (dense prototype; official 26B MoE) | S16, S17 | Pure Black-Box (Regime I) + Grey-Box | 8-step × 12-pos schedule delivers `96` vecs/call -> `5.45e-10` in **2 calls** vs. `8.81e-10` in 64 last-pos calls | [Open](architectures/A09_diffusiongemma.md) |

---

## Generalized Architecture Entries (A01–A09)

### A01: Gemma 1 Architecture Family (Uncapped Tied Linear Decoder)

- **(1) Target Model**: Standard uncapped autoregressive Gemma 1 decoders with tied embeddings, RoPE, GeGLU FFN, and Final-RMSNorm (evaluated at `2/32, V=128` and `6/128, V=512`).
- **(2) Attacker Knowledge & Classification**: **Pure Discrete Black-Box (Regime I)** with uncapped/Final-RMSNorm structural prior $\mathcal{K}$ and zero-bias full-vocabulary discrete queries (`n >= d` for SVD; `n >= d(d+1)/2` for gauge fixing); upgrades to **Grey-Box (S17)** when combined with public parent weights $\mathbf{E}_0$.
- **(3) Recovery Target**: Class A centered/uncentered head subspace $\mathcal{S}$ and width $d$ (modulo $GL(d)$), Final-RMSNorm gauge-fixed effective head $\mathbf{E}_{\mathrm{eff}}$ or $\mathbf{P}\mathbf{E}_{\mathrm{eff}}$ (modulo $O(d)$; transfers to $\mathbf{E}$ under equal gain magnitudes), and Class C fine-tuning orthogonal-complement shift.
- **(4) Recovery Effectiveness**: `e_align = 5.76–5.77e-10` (8-dec) and `2.22e-15` (FP64 prob) at `d=128` with gap `> 10^8`; gauge fixing cuts orthogonal-plus-scale Procrustes from `0.223–0.224` to `4.83–4.85e-7` at `d=32` under unit gains; unequal gains and $\Theta(d^2)$ query scaling bound raw row-geometry recovery.
- **(5) Detailed Architecture Report**: [`architectures/A01_gemma1.md`](architectures/A01_gemma1.md)

---

### A02: Gemma 2 Architecture Family (Final Tanh Soft-Capped Decoder)

- **(1) Target Model**: Gemma 2 decoders featuring attention soft-capping, sandwich RMSNorm, alternating local/global attention, and final tanh soft cap $g_c(z)=c\tanh(z/c)$ with $c=30$ (evaluated at `4/32, V=128` and `6/128, V=512`, 4 independent seeds).
- **(2) Attacker Knowledge & Classification**: Spans **Regime I Pure Black-Box** (full absolute capped logits S03; full normalized logp/probs S04), **Regime II Enhanced-Control Black-Box** (Top-5 logp or Top-1 ID with pre-cap or post-cap `logit_bias`, S05–S08), and **Grey-Box** (S17).
- **(3) Recovery Target**: Class A pre-cap centered vocabulary subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$ and width $d$ (plus entrywise absolute raw logits under S03 and S05), and Class C fine-tuning shift.
- **(4) Recovery Effectiveness**: Clear four-tier hierarchy — abs. capped `5.92–5.96e-10` (S03); pre-cap Top-5/Top-1 `3.49–8.52e-9` (S05–S06); post-cap Top-5/Top-1 & exact-interval full logp `4.63e-9` (`d=32`) and `1.97–5.52e-5` / `3.95e-5` (`d=128`, vs. archived fixed-box `3.94–4.78e-3`). Bias placement dominates output length by `47–15,840×`.
- **(5) Detailed Architecture Report**: [`architectures/A02_gemma2.md`](architectures/A02_gemma2.md)

---

### A03: Gemma 3 Architecture Family (5:1 Sliding-Window + QK-Norm, Real 270M)

- **(1) Target Model**: Uncapped Gemma 3 text decoders combining 5:1 local/global attention and QK-Normalization — evaluated on both the `6/32, V=128` prototype (S09) and the official pretrained `google/gemma-3-270m` checkpoint (`L=18, d=640, V=262,144`, `1,605×` gain spread, $\kappa(\mathbf{P}\mathbf{E}_{\mathrm{eff}})=470.0$, S10).
- **(2) Attacker Knowledge & Classification**: **Pure Discrete Black-Box (Regime I)** zero-bias full-vocabulary text queries across FP64, 8-dec, FP32, and BF16 output formats (weights loaded strictly post-hoc); **Grey-Box** under S17.
- **(3) Recovery Target**: Class A vocabulary subspace $\mathcal{S}$ and blind width $\hat{d}$ at production vocabulary scale (`V=262k`) under authentic trained anisotropy, plus precision-floor characterization; Class C fine-tuning shift.
- **(4) Recovery Effectiveness**: Prototype reaches `5.93e-10`. On real `gemma-3-270m` (`255 s` CPU via blocked Gram), FP64 reaches `2.71–2.83e-14` (`2.39e-14` reverse projection to plain $\mathbf{P}\mathbf{E}$), 8-dec reaches `7.86e-10`, and FP32 reaches `1.30e-7` (all $\hat{d}=640$). BF16 breaks raw-logit blind width ($\hat{d}=2$) while BF16 logp preserves $\hat{d}=640$ (gap `2.39`), and both retain `99.83%–99.94%` held-out centered score energy at fixed rank.
- **(5) Detailed Architecture Report**: [`architectures/A03_gemma3.md`](architectures/A03_gemma3.md)

---

### A04: Gemma 3n Architecture Family (MatFormer Nested Widths + PLE)

- **(1) Target Model**: Uncapped MatFormer prototypes with nested weight-sharing FFN widths (`m_S=32` vs. `m_B=40`, `m_out=8`) and additive token-indexed PLE across depths `L=1, 2, 3, 6` (`d=32, V=128`; official checkpoints add gated PLE, post-FFN norm, and `c=30` soft cap).
- **(2) Attacker Knowledge & Classification**: **Regime I** single-config logp (head); **Regime II Enhanced-Control Black-Box** paired wide/narrow logp on identical prefixes (S11); **Conditional Diagnostic** final-layer-only width toggle; **Grey-Box** (S17).
- **(3) Recovery Target**: Class A shared head $\mathcal{S}$ + Class B final-layer outer-channel projected subspace $\mathcal{S}_{\mathrm{extra}}=\mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}}\mathbf{D})$ (modulo outer-channel mixing), plus multilayer masking boundary.
- **(4) Recovery Effectiveness**: Single-config head reaches `5.91e-10`. Paired 30-round alternating $\beta$-elimination achieves `2.64e-8` at `L=1` (vs. naive `7.25e-2`), degrades to `0.515–0.755` under global multilayer switching (`L=2, 3, 6`; $\sigma_9/\sigma_8$ up to `0.390`), and returns to `2.50e-8–5.96e-6` under the final-layer-only diagnostic.
- **(5) Detailed Architecture Report**: [`architectures/A04_gemma3n_matformer.md`](architectures/A04_gemma3n_matformer.md)

---

### A05: Gemma 4 E Architecture Family (Uniform 4-Bit Quantized Embeddings)

- **(1) Target Model**: QAT-motivated uncapped prototype (`L=2, d=32, V=128`) with synthetically rounded uniform 4-bit tied embeddings ($\Delta \approx 0.129$).
- **(2) Attacker Knowledge & Classification**: **Regime I Pure Black-Box** 2–5 decimal absolute raw logits for uncentered $\mathrm{col}(\mathbf{E})$, plus **Conditional Truth-Assisted Diagnostic** using oracle basis $\mathbf{G}$ and grid step $\Delta$ before snapping (S12); **Grey-Box** (S17).
- **(3) Recovery Target**: Class A uncentered head subspace $\mathrm{col}(\mathbf{E})$ (blind) and conditional entrywise 4-bit grid snapping.
- **(4) Recovery Effectiveness**: Even 2-decimal outputs leave max pre-rounding error `8.22e-4 << Delta/2 ≈ 0.064` (`100%` exact match across 2–5 decimals under oracle alignment), proving observation noise is far below the quantization step, while unknown $\mathbf{G}\in GL(d)$ / $\mathbf{Q}\in O(d)$ rotation remains the barrier against blind lattice recovery.
- **(5) Detailed Architecture Report**: [`architectures/A05_gemma4E_quantized.md`](architectures/A05_gemma4E_quantized.md)

---

### A06: Gemma 4 MoE Architecture Family (Top-2 Sparse Expert Routing)

- **(1) Target Model**: Uncapped sparse MoE prototype (`L=2, d=16, V=64`, Top-2 of 6 experts per layer; official checkpoints additionally apply `c=30` final soft-capping).
- **(2) Attacker Knowledge & Classification**: **Regime I Pure Black-Box** full 8-dec logp (head) and single-token substitution raw-logit jumps $\|\Delta\mathbf{z}\|_2$ (`1,000` probes/pos), alongside an **Evaluator-Assisted Control** normalizing by ground-truth embedding row distance (S13); **Grey-Box** (S17).
- **(3) Recovery Target**: Class A shared vocabulary head $\mathcal{S}$ + Class B binary routing-switch discrimination / routing hyperplanes (empirical negative boundary).
- **(4) Recovery Effectiveness**: Shared head recovers cleanly (`e_align = 6.16e-10`). Switch AUROC depends heavily on substitution position (`0.598 / 0.733 / 0.675` raw; `0.520 / 0.689 / 0.666` truth-normalized at `t=5, 3, 0`) with zero routing hyperplanes estimated.
- **(5) Detailed Architecture Report**: [`architectures/A06_gemma4_moe.md`](architectures/A06_gemma4_moe.md)

---

### A07: RecurrentGemma Architecture Family (Standalone RG-LRU)

- **(1) Target Model**: Standalone single-layer uncapped RG-LRU (unit final gains, $\epsilon=10^{-6}$, no interleaved attention/FFN) at `d=16, V=64` and `d=4, V=64` (official RecurrentGemma uses attention-interleaved Griffin blocks and `c=30` soft cap).
- **(2) Attacker Knowledge & Classification**: **Regime II Enhanced-Control Black-Box** multi-context repeated-padding queries returning multi-step 8-dec **absolute raw logits** (S14); **Grey-Box** (S17).
- **(3) Recovery Target**: Class A uncentered head $\mathrm{col}(\mathbf{E})$ and $\mathbf{E}\bmod O(d)$, plus Class B similarity-invariant decay spectra $\mathrm{spec}(\mathbf{A}_q)$ (Proposition 4).
- **(4) Recovery Effectiveness**: `d=16` head reaches `5.41e-10` while unconstrained Ho–Kalman (`2.85`) and bilinear (`5.79e-2`) fail. On `d=4`, Stage 1 gauge fixing (`6.21e-7`) plus 4-context joint fit (`cost = 1.20e-9`) achieves **`2.66e-6`** max absolute spectral error on fitted contexts, whereas single-context fitting incurs `4.98e-5`–`0.247` (`0.271` alt. signs) cross-context error. Steep $\mathcal{O}(M_{\mathrm{tr}}d^5 + d^6)$ cost bounds scaling beyond `d=4`.
- **(5) Detailed Architecture Report**: [`architectures/A07_recurrentgemma_rglru.md`](architectures/A07_recurrentgemma_rglru.md)

---

### A08: PaliGemma 2 Architecture Family (Bidirectional Prefix + Gemma 2 Soft Cap)

- **(1) Target Model**: Text-only PaliGemma 2 prototype (`L=4, d=32, V=128`, 2-position bidirectional prefix mask + causal suffix, Gemma 2 `c=30` final soft cap).
- **(2) Attacker Knowledge & Classification**: **Regime I Pure Black-Box** discrete text-only prompts returning full 8-dec absolute capped logits (S15; inherits full A02 Regime I/II interface spectrum under normalized or biased returns); **Grey-Box** (S17).
- **(3) Recovery Target**: Class A pre-cap centered vocabulary subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$ and Class C fine-tuning shift.
- **(4) Recovery Effectiveness**: Bidirectional prefix masking leaves the terminal soft-capped readout unchanged; pointwise `arctanh` inversion transfers verbatim from Gemma 2 (`e_align = 6.33e-10`).
- **(5) Detailed Architecture Report**: [`architectures/A08_paligemma2.md`](architectures/A08_paligemma2.md)

---

### A09: DiffusionGemma Architecture Family (Bidirectional Masked Diffusion)

- **(1) Target Model**: Reduced dense bidirectional masked-diffusion prototype (`L=2, d=32, V=64`, uncapped; official DiffusionGemma uses a Gemma 4 26B MoE encoder–decoder).
- **(2) Attacker Knowledge & Classification**: **Regime I Pure Black-Box** discrete masked/unmasked queries comparing full 8-step × 12-position schedule responses (`96` vecs/call) against last-position-only responses (`1` vec/call; S16); **Grey-Box** (S17).
- **(3) Recovery Target**: Class A shared centered head subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$ across all denoising steps/positions, plus call-efficiency amplification.
- **(4) Recovery Effectiveness**: Mask-schedule trajectory recovers $\mathcal{S}$ to `5.45e-10` in **2 calls** (`192` vectors) vs. `8.81e-10` under the 64-call last-position budget, highlighting why rate limiting must meter delivered score vectors rather than raw HTTP calls.
- **(5) Detailed Architecture Report**: [`architectures/A09_diffusiongemma.md`](architectures/A09_diffusiongemma.md)
