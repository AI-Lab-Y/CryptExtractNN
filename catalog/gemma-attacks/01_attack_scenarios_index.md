# Document 1: Attack Scenarios Index (S01–S17)

[← Back to Catalog Home](README.md) · [Architecture View (Document 2)](02_model_architectures_index.md) · [Source Code](code/README.md)

This index organizes every discrete-input attack, conditional diagnostic, and grey-box adaptation analysis in *Partial Parameter Recovery from Gemma-Style Architectures via Black-Box Queries: Identifiability and Limits* into **17 distinct attack scenarios (`S01`–`S17`)**, uniquely defined by `(target architecture + attacker knowledge/controls + recovery target)`.

## Quick Comparison Table

| ID | Scenario | Target Model | Access Classification | Class | Headline Result | Report |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| **S01** | Linear Head Subspace & Width | Gemma 1-style (`2/32`, `6/128`) | Pure Black-Box (Regime I) | A | `e_align = 5.76e-10` (raw), `5.77e-10` (logp), `2.22e-15` (FP64 prob); $\hat{d}=128$ | [Open](scenarios/S01_gemma1_linear_head.md) |
| **S02** | Final-RMSNorm Gauge Fixing | Gemma 1-style (`2/32`, unit gains) | Pure Black-Box (Regime I) | A | Procrustes drops `0.223 -> 4.83e-7` (raw) and `0.224 -> 4.85e-7` (logp) | [Open](scenarios/S02_gemma1_rmsnorm_gauge_fixing.md) |
| **S03** | Absolute Soft-Capped Logits | Gemma 2-style (`4/32`, `6/128`, `c=30`) | Pure Black-Box (Regime I) | A | `d=128` (4 seeds): `e_align ∈ [5.92, 5.96]e-10`, `e_test ∈ [7.88, 8.09]e-10` | [Open](scenarios/S03_gemma2_abs_capped_logits.md) |
| **S04** | Full Normalized Scores (Alg. 1) | Gemma 2-style (`4/32`, `6/128`, `c=30`) | Pure Black-Box (Regime I) | A | `d=32`: `4.63e-9`; `d=128`: `[3.94, 4.78]e-3` (fixed box) -> `3.95e-5` (exact interval) | [Open](scenarios/S04_gemma2_full_normalized_scores.md) |
| **S05** | Top-5 Logp + Pre-Cap Bias | Gemma 2-style (`4/32`, `6/128`, 4 seeds) | Enhanced Black-Box (Regime II) | A | `d=32`: `(6.17–6.45)e-9` (8k); `d=128`: `(5.43–5.51)e-9` (111.7k queries) | [Open](scenarios/S05_gemma2_topk_pre_cap_bias.md) |
| **S06** | Top-1 ID + Pre-Cap Bias | Gemma 2-style (`4/32`, `6/128`, 4 seeds) | Enhanced Black-Box (Regime II) | A | `d=32`: `(8.29–8.52)e-9` (284.6k); `d=128`: `(3.49–3.50)e-9` (4.42M queries) | [Open](scenarios/S06_gemma2_top1_pre_cap_bias.md) |
| **S07** | Top-5 Logp + Post-Cap Bias | Gemma 2-style (`4/32`, `6/128`, 4 seeds) | Enhanced Black-Box (Regime II) | A | `d=32`: `4.00e-7–2.40e-6` (2.64k); `d=128`: `(1.97–5.52)e-5` (37.2k queries) | [Open](scenarios/S07_gemma2_topk_post_cap_bias.md) |
| **S08** | Top-1 ID + Post-Cap Bias | Gemma 2-style (`4/32`, `6/128`, 4 seeds) | Enhanced Black-Box (Regime II) | A | Matches S07 accuracy nearly identically at `119×` query cost (`4.42M` at `d=128`) | [Open](scenarios/S08_gemma2_top1_post_cap_bias.md) |
| **S09** | Gemma 3 Prototype Text Head | Gemma 3-style (`6/32`, 5:1 SWA, QK-Norm) | Pure Black-Box (Regime I) | A | `e_align = 5.93e-10` under uncapped full 8-dec logp | [Open](scenarios/S09_gemma3_prototype_text_head.md) |
| **S10** | Real `gemma-3-270m` & Precision | `google/gemma-3-270m` (`18/640`, `V=262k`) | Pure Black-Box (Regime I) | A | FP64 `2.7–2.8e-14`, 8-dec `7.86e-10`, FP32 `1.30e-7`, BF16 `0.85–1.73e-2` (99.83–99.94% energy) | [Open](scenarios/S10_gemma3_270m_real_checkpoint_head.md) |
| **S11** | MatFormer Single & Multilayer | Gemma 3n-style (`L=1,2,3,6`, `m=32/40`) | Enhanced Black-Box + Diagnostic | A / B | Head `5.91e-10`; `L=1` outer `2.64e-8`; global `L>=2` `0.515–0.755`; final-layer diag `2.5e-8–6.0e-6` | [Open](scenarios/S11_gemma3n_matformer_single_and_multilayer.md) |
| **S12** | 4-Bit Uniform Lattice Snapping | Gemma 4 E-style (`2/32`, synthetic int4) | Pure Black-Box + Oracle Diag. | A | 2-dec max pre-round error `8.22e-4 << Delta/2`; 100% oracle match; blind rotation barrier open | [Open](scenarios/S12_gemma4E_4bit_quantized_snapping.md) |
| **S13** | MoE Head & Discrete Probes | Gemma 4 MoE-style (`2/16`, Top-2 of 6) | Pure Black-Box + Eval Control | A / B | Head `6.16e-10`; switch AUROC `0.598–0.733` raw / `0.520–0.689` norm.; no hyperplane fit | [Open](scenarios/S13_gemma4_moe_head_and_discrete_probes.md) |
| **S14** | RG-LRU Head & Decay Spectrum | RecurrentGemma (`d=16`, `d=4`, 1-layer) | Enhanced Black-Box (Regime II) | A / B | `d=16` head `5.41e-10`; `d=4` 4-context max spectral error `2.66e-6` (1-ctx: `0.247–0.271`) | [Open](scenarios/S14_recurrentgemma_head_and_decay_spectrum.md) |
| **S15** | Bidirectional Prefix Soft Cap | PaliGemma 2-style (`4/32`, 2-pos prefix) | Pure Black-Box (Regime I) | A | Pointwise `arctanh` transfers verbatim: `e_align = 6.33e-10` | [Open](scenarios/S15_paligemma2_bidirectional_prefix_head.md) |
| **S16** | Mask Schedule vs. Last-Position | DiffusionGemma-style (`2/32`, dense) | Pure Black-Box (Regime I) | A | 8-step × 12-pos schedule: `5.45e-10` in **2 calls** vs. last-pos `8.81e-10` in 64 calls | [Open](scenarios/S16_diffusiongemma_mask_schedule_vs_lastpos.md) |
| **S17** | Public-Base Fine-Tuning Shift | Any tied Gemma fine-tuned from $\mathbf{E}_0$ | **Grey-Box** | C | Exact algebraic column space $\mathrm{col}((\mathbf{I}_V-\mathbf{\Pi}_0)\mathbf{P}\Delta\mathbf{E})$ and blind spot (0 extra queries) | [Open](scenarios/S17_public_base_finetuning_shift.md) |

---

## Structured Scenario Entries (S01–S17)

### S01: Gemma 1-Style Linear Vocabulary-Head Subspace and Width Recovery

- **(1) Target Model**: Gemma 1-style reduced prototypes (uncapped tied output head, RoPE, GeGLU FFN, Final-RMSNorm) at `L=2, d=32, V=128` and `L=6, d=128, V=512` (primary GeGLU with matched SiLU controls).
- **(2) Attacker Knowledge & Classification**: Public architecture/tokenizer prior $\mathcal{K}$ (uncapped head) and single-model zero-bias discrete token queries returning full-vocabulary last-position scores (8-dec raw logits, 8-dec log probabilities, or FP64 probabilities); zero access to weights, gradients, or activations. **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Vocabulary-centered head subspace $\mathcal{S} = \mathrm{col}(\mathbf{P}\mathbf{E}) = \mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}})$ modulo $GL(d)$ and configured hidden width $d$ (plus uncentered $\mathrm{col}(\mathbf{E})$ under raw logits).
- **(4) Recovery Effectiveness**: On `6/128, V=512` (`n=288`), centered SVD achieves `e_align = 5.76e-10` (8-dec raw), `5.77e-10` (8-dec logp), and `2.22e-15` (FP64 probs; `2.2–2.8e-15` across LAPACK builds), with singular-value gaps `> 10^8` matching $\hat{d}=128$.
- **(5) Detailed Attack Report**: [`scenarios/S01_gemma1_linear_head.md`](scenarios/S01_gemma1_linear_head.md)

---

### S02: Gemma 1-Style Final-RMSNorm Quadratic Gauge Fixing

- **(1) Target Model**: Gemma 1-style reduced prototype (`L=2, d=32, V=128`, uncapped, unit final RMSNorm gains $\gamma_j=1$, $\epsilon=10^{-6}$; Proposition 1(b) holds for arbitrary nonzero gains on $\mathbf{E}_{\mathrm{eff}}$).
- **(2) Attacker Knowledge & Classification**: Public Final-RMSNorm prior $\mathcal{K}$ and width $d$, plus $n \ge d(d+1)/2$ (`n=1024 > 528`) zero-bias discrete queries returning full 8-dec raw logits or log probabilities; zero weight access. **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Effective head $\mathbf{E}_{\mathrm{eff}} \bmod O(d)$ (raw logits) or $\mathbf{P}\mathbf{E}_{\mathrm{eff}} \bmod O(d)$ (log probabilities), tightening ambiguity from $GL(d)$ to $O(d)$; under equal gain magnitudes, recovers raw row geometry of $\mathbf{E}$ (or $\mathbf{P}\mathbf{E}$) modulo $O(d)\times\mathbb{R}_+$.
- **(4) Recovery Effectiveness**: Orthogonal-plus-scale Procrustes residual drops from `0.223` to `4.83e-7` for $\mathbf{E}$ (raw logits) and from `0.224` to `4.85e-7` for $\mathbf{P}\mathbf{E}$ (log probs; SiLU controls: `4.82e-7`, `4.83e-7`). Under unequal gains (Remark 1), raw row geometry $\mathbf{E}\mathbf{E}^{\mathsf{T}}$ remains undetermined.
- **(5) Detailed Attack Report**: [`scenarios/S02_gemma1_rmsnorm_gauge_fixing.md`](scenarios/S02_gemma1_rmsnorm_gauge_fixing.md)

---

### S03: Gemma 2-Style Absolute Soft-Capped Logits Direct Inversion

- **(1) Target Model**: Gemma 2-style reduced prototypes (attention soft cap, final soft cap $g_c(z)=c\tanh(z/c)$ with $c=30$, sandwich RMSNorm, local/global attention) at `4/32, V=128` and `6/128, V=512` (4 independent seeds `{13, 23, 43, 63}`).
- **(2) Attacker Knowledge & Classification**: Public cap constant $c=30$ and single-model zero-bias discrete queries returning full 8-dec **absolute capped logits** $\mathbf{u} = g_c(\mathbf{z})$ prior to softmax; zero weight access. **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Pre-cap centered vocabulary subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$ and width $d$ (Proposition 2(a)).
- **(4) Recovery Effectiveness**: `d=32` reaches `e_align = 6.30e-10`; `d=128` (4 seeds) achieves `e_align ∈ [5.92, 5.96]e-10` and `e_test ∈ [7.88, 8.09]e-10` (`0%` raw logits exceed `c=30`, worst-case $\cosh^2 \approx 2.00$).
- **(5) Detailed Attack Report**: [`scenarios/S03_gemma2_abs_capped_logits.md`](scenarios/S03_gemma2_abs_capped_logits.md)

---

### S04: Gemma 2-Style Full Normalized Scores Alternating Refinement

- **(1) Target Model**: Gemma 2-style prototypes (`c=30`) at `4/32, V=128` (seed 13, `n=256`) and `6/128, V=512` (4 seeds, `n=288` train / `48` held-out).
- **(2) Attacker Knowledge & Classification**: Public cap $c=30$ and width $d$, plus single-model zero-bias discrete queries returning full 8-dec log probabilities or FP64 probabilities (per-prefix softmax offset $c_x^\star$ unknown); zero weight access. **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Joint recovery of per-prefix log-normalizers $c_x^\star$ and pre-cap centered subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$ via Algorithm 1 (Proposition 2(b)).
- **(4) Recovery Effectiveness**: Direct linear SVD degrades to `[2.08, 2.14]e-2`. Algorithm 1 reaches `4.63e-9` at `d=32`; at `d=128`, the archived fixed-box `[-17.5, 17.5]` configuration plateaus at `[3.94, 4.78]e-3` (`e_test ∈ [5.11, 6.61]e-3`, FP64 prob diff `<= 6.31e-12`), while switching to per-prefix exact feasible intervals on seed 13 drops error `102×` to `3.95e-5` at round 12 (still decaying).
- **(5) Detailed Attack Report**: [`scenarios/S04_gemma2_full_normalized_scores.md`](scenarios/S04_gemma2_full_normalized_scores.md)

---

### S05: Gemma 2-Style Top-5 Logp + Pre-Cap Bias Three-Bias Inversion

- **(1) Target Model**: Gemma 2-style prototypes (`c=30`) at `4/32, V=128` (`n=80`) and `6/128, V=512` (`n=288`), 4 seeds per scale.
- **(2) Attacker Knowledge & Classification**: Public cap $c=30$; API returns truncated Top-5 8-dec log probabilities and permits real-valued per-token **pre-cap** `logit_bias` $\mathbf{s}_{\mathrm{pre}}(x,\mathbf{b}) = g_c(\mathbf{z}+\mathbf{b})$; zero weight access. **Classification: Enhanced-Control Black-Box (Regime II).**
- **(3) Recovery Target**: Class A — Entrywise **absolute raw logits** $\mathbf{z}_x$ via global three-bias injectivity (Theorem 1(b)), yielding pre-cap $\mathcal{S}$ and width $d$.
- **(4) Recovery Effectiveness**: Zero coverage failures and exact blind $\hat{d}=d$; `d=32` (`8,000` queries) reaches `e_align ∈ (6.17–6.45)e-9` (max `e_test = 8.54e-9`); `d=128` (`111,744` queries) reaches `(5.43–5.51)e-9` (max `e_test = 7.39e-9`).
- **(5) Detailed Attack Report**: [`scenarios/S05_gemma2_topk_pre_cap_bias.md`](scenarios/S05_gemma2_topk_pre_cap_bias.md)

---

### S06: Gemma 2-Style Top-1 ID + Pre-Cap Bias Winning-Threshold Bisection

- **(1) Target Model**: Gemma 2-style prototypes (`c=30`) at `4/32, V=128` (`n=80`) and `6/128, V=512` (`n=288`), 4 seeds per scale.
- **(2) Attacker Knowledge & Classification**: Does not even require knowing $c$ (relies solely on strict monotonicity of $g_c$); API returns only deterministic greedy Top-1 token ID and permits real-valued **pre-cap** `logit_bias`; zero weight access. **Classification: Enhanced-Control Black-Box (Regime II).**
- **(3) Recovery Target**: Class A — Relative raw logits $z_i - z_r = -b_i^\star$ via bisection (Theorem 1(a)), yielding pre-cap $\mathcal{S}$ and width $d$.
- **(4) Recovery Effectiveness**: `d=32` (`B=20, q=28`, midpoint bound `3.73e-8`, `284,560` queries) reaches `(8.29–8.52)e-9` (max `e_test = 1.16e-8`); `d=128` (`B=64, q=30`, midpoint bound `2.98e-8`, `4,415,328` queries) reaches `(3.49–3.50)e-9` (max `e_test = 4.74e-9`) — tightest among all restricted APIs.
- **(5) Detailed Attack Report**: [`scenarios/S06_gemma2_top1_pre_cap_bias.md`](scenarios/S06_gemma2_top1_pre_cap_bias.md)

---

### S07: Gemma 2-Style Top-5 Logp + Post-Cap Bias Latent-Reference Refinement

- **(1) Target Model**: Gemma 2-style prototypes (`c=30`) at `4/32, V=128` (`n=80`) and `6/128, V=512` (`n=288`), 4 seeds per scale.
- **(2) Attacker Knowledge & Classification**: Public cap $c=30$ and width $d$; API returns truncated Top-5 8-dec log probabilities and permits **post-cap** `logit_bias` $\mathbf{s}_{\mathrm{post}}(x,\mathbf{b}) = g_c(\mathbf{z}) + \mathbf{b}$; zero weight access. **Classification: Enhanced-Control Black-Box (Regime II).**
- **(3) Recovery Target**: Class A — Capped relative scores $t_i = u_i - u_r$ in one promotion pass, followed by 16-round exact-interval latent-reference refinement for pre-cap $\mathcal{S}$ (Theorem 1(c)).
- **(4) Recovery Effectiveness**: Uses 1/3 the queries of S05; `d=32` (`2,640` queries) achieves `4.00e-7–2.40e-6` (max `e_test = 2.94e-6`); `d=128` (`37,152` queries) achieves `(1.97–5.52)e-5` (max `e_test = 6.71e-5`, still decreasing at round 16) — `47–10,000×` looser than paired pre-cap.
- **(5) Detailed Attack Report**: [`scenarios/S07_gemma2_topk_post_cap_bias.md`](scenarios/S07_gemma2_topk_post_cap_bias.md)

---

### S08: Gemma 2-Style Top-1 ID + Post-Cap Bias Bisection & Refinement

- **(1) Target Model**: Gemma 2-style prototypes (`c=30`) at `4/32, V=128` (`n=80`) and `6/128, V=512` (`n=288`), 4 seeds per scale.
- **(2) Attacker Knowledge & Classification**: Public cap $c=30$ and width $d$; API returns only deterministic Top-1 token ID with real-valued **post-cap** `logit_bias`; zero weight access. **Classification: Enhanced-Control Black-Box (Regime II).**
- **(3) Recovery Target**: Class A — Identical observable vector $t_i = u_i - u_r$ as S07 via bisection (Theorem 1(c)), followed by identical 16-round refinement for pre-cap $\mathcal{S}$.
- **(4) Recovery Effectiveness**: Matches S07 almost bit-for-bit (`4.00e-7–2.40e-6` at `d=32`, `(1.97–5.52)e-5` at `d=128`, max `e_test = 6.71e-5`), confirming Theorem 1(c) equivalence at `119×` higher logical query volume (`4,415,328` calls at `d=128`).
- **(5) Detailed Attack Report**: [`scenarios/S08_gemma2_top1_post_cap_bias.md`](scenarios/S08_gemma2_top1_post_cap_bias.md)

---

### S09: Gemma 3-Style Prototype Text Vocabulary-Head Recovery

- **(1) Target Model**: Gemma 3-style reduced prototype (`L=6, d=32, V=128`, 5:1 local sliding-window / global attention, QK-Normalization, uncapped).
- **(2) Attacker Knowledge & Classification**: Public uncapped text-decoder prior and single-model zero-bias discrete text prompts returning full 8-dec log probabilities; zero weight access. **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Centered vocabulary-head subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$.
- **(4) Recovery Effectiveness**: Achieves `e_align = 5.93e-10` (GeGLU), demonstrating that 5:1 SWA and QK-Norm do not impede linear head extraction.
- **(5) Detailed Attack Report**: [`scenarios/S09_gemma3_prototype_text_head.md`](scenarios/S09_gemma3_prototype_text_head.md)

---

### S10: Real Pretrained `google/gemma-3-270m` Blocked-Gram Recovery & Precision Ablation

- **(1) Target Model**: Official open-weight `google/gemma-3-270m` BF16 checkpoint (`268,098,176` params, `L=18, d=640, V=262,144`, 5:1 local/global attention, QK-Norm, tied head, uncapped; authentic Final-RMSNorm gain spread `1,605×` in `[0.1875, 301.0]`, $\kappa(\mathbf{P}\mathbf{E}_{\mathrm{eff}})=470.0$).
- **(2) Attacker Knowledge & Classification**: Public uncapped structure and vocabulary size; `n=768` training and `128` held-out random discrete prefixes (`T=8`) queried with zero bias across FP64, 8-dec, FP32, and BF16 output formats (checkpoint weights loaded strictly post-hoc for evaluation). **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Scalable blocked-Gram recovery of $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})=\mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}})$ (avoiding ~512 GiB projector) and blind width $\hat{d}$, plus output-precision boundary characterization.
- **(4) Recovery Effectiveness**: Runs end-to-end in `255 s` on CPU; FP64 raw/logp/prob reach `2.71–2.83e-14` (`e_test = 2.50–2.55e-14`, reverse residual to plain $\mathbf{P}\mathbf{E}$ is `2.39e-14`); 8-dec logp `7.86e-10` / `2.33e-9` ($\hat{d}=640$); FP32 logp `1.30e-7` / `3.70e-7` ($\hat{d}=640$); BF16 logp still selects $\hat{d}=640$ (gap `2.39`, fixed-rank `8.53e-3` / `2.37e-2`, `99.94%` energy); BF16 raw breaks blind width ($\hat{d}=2$, gap `1.05`), yet fixed-rank (`1.73e-2` / `4.16e-2`) still captures `99.83%` energy.
- **(5) Detailed Attack Report**: [`scenarios/S10_gemma3_270m_real_checkpoint_head.md`](scenarios/S10_gemma3_270m_real_checkpoint_head.md)

---

### S11: Gemma 3n-Style MatFormer Single-Layer Isolation & Multilayer Masking

- **(1) Target Model**: Gemma 3n-style uncapped MatFormer prototypes (`d=32, V=128`, narrow/wide FFN widths `m_S=32` vs. `m_B=40`, `m_out=8` outer channels, additive token-indexed PLE) at depths `L=1, 2, 3, 6`.
- **(2) Attacker Knowledge & Classification**: (a) Single wide-config full 8-dec logp (**Regime I Pure Black-Box**); (b) Paired wide/narrow full 8-dec logp on identical discrete prefixes (**Regime II Enhanced-Control Black-Box**); (c) Final-layer-only width toggle (**Conditional Diagnostic, non-end-to-end black-box**).
- **(3) Recovery Target**: Class A (single-config head $\mathcal{S}$) + Class B — Vocabulary-projected outer-channel subspace $\mathcal{S}_{\mathrm{extra}}=\mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}}\mathbf{D})$ (Proposition 3, modulo invertible outer-channel mixing).
- **(4) Recovery Effectiveness**: Single-config head reaches `5.91e-10`. On `L=1`, 30-round alternating $\beta$-elimination drops outer-channel error from naive SVD `7.25e-2` (SiLU `6.87e-2`) to `2.64e-8`. Under global multilayer switching (`L=2, 3, 6`), prefix-dependent Jacobian spreading ($\sigma_9/\sigma_8$: `0.165 -> 0.255 -> 0.390`) raises residuals to `0.515, 0.546, 0.755`, whereas the final-layer-only diagnostic restores `2.50e-8, 5.96e-6, 2.83e-8`.
- **(5) Detailed Attack Report**: [`scenarios/S11_gemma3n_matformer_single_and_multilayer.md`](scenarios/S11_gemma3n_matformer_single_and_multilayer.md)

---

### S12: Gemma 4 E-Style Uniform 4-Bit Quantized Embedding Snapping Diagnostic

- **(1) Target Model**: Gemma 4 E-style QAT-motivated uncapped prototype (`L=2, d=32, V=128`) with synthetically rounded uniform 4-bit tied embeddings ($\Delta \approx 0.129$).
- **(2) Attacker Knowledge & Classification**: Stage 1 queries 2–5 decimal rounded **absolute raw logits** (**Regime I Pure Black-Box**); Stage 2 calibrates the unknown basis $\mathbf{G}$ and grid spacing $\Delta$ using ground-truth weights before rounding (**Conditional Truth-Assisted Diagnostic, non-end-to-end black-box**).
- **(3) Recovery Target**: Class A — Uncentered $\mathrm{col}(\mathbf{E})$ (blind) and conditional zero-error entrywise 4-bit lattice snapping.
- **(4) Recovery Effectiveness**: Even 2-decimal absolute raw logits keep maximum pre-rounding error at `8.22e-4 << Delta/2 ≈ 0.064`, achieving `100%` exact entrywise match across 2–5 decimals under oracle alignment. Without oracle alignment, unknown $\mathbf{G}\in GL(d)$ (or residual $\mathbf{Q}\in O(d)$) rotates lattice entries off the grid, blocking blind snapping.
- **(5) Detailed Attack Report**: [`scenarios/S12_gemma4E_4bit_quantized_snapping.md`](scenarios/S12_gemma4E_4bit_quantized_snapping.md)

---

### S13: Gemma 4 MoE-Style Shared Head & Discrete Single-Token Switch Probes

- **(1) Target Model**: Gemma 4 MoE-style uncapped prototype (`L=2, d=16, V=64`, Top-2 of 6 sparse experts per layer).
- **(2) Attacker Knowledge & Classification**: Full 8-dec logp for head recovery and `1,000` single-token substitutions per position (`200 × 5`) measuring raw-logit jump $\|\Delta\mathbf{z}\|_2$ (**Regime I Pure Black-Box**, raw logits for probes), paired with an evaluator-assisted statistic normalized by ground-truth embedding row distance (**Conditional Control**).
- **(3) Recovery Target**: Class A (shared output head $\mathcal{S}$) + Class B (binary discrimination of last-layer last-position unordered Top-2 routing switches / routing hyperplanes — empirical negative boundary).
- **(4) Recovery Effectiveness**: Head recovers cleanly (`e_align = 6.16e-10`). Switch AUROC is strongly position-dependent: raw $\|\Delta\mathbf{z}\|_2$ yields `0.598` (`t=5`, `920/1,000` switches), `0.733` (`t=3`, `30/1,000`), and `0.675` (`t=0`, `34/1,000`); truth-normalized yields `0.520` (SiLU `0.510`), `0.689`, and `0.666`. No routing hyperplanes are recovered.
- **(5) Detailed Attack Report**: [`scenarios/S13_gemma4_moe_head_and_discrete_probes.md`](scenarios/S13_gemma4_moe_head_and_discrete_probes.md)

---

### S14: RecurrentGemma-Style Standalone RG-LRU Head & Decay-Spectrum Recovery

- **(1) Target Model**: Standalone single-layer uncapped RG-LRU (no interleaved attention/FFN, unit final RMSNorm gains, $\epsilon=10^{-6}$) at `d=16, V=64` and `d=4, V=64`.
- **(2) Attacker Knowledge & Classification**: Public single-layer RG-LRU recurrence and unit-gain prior; queries multi-context probe + repeated-padding sequences returning multi-step 8-dec **absolute raw logits** (required so gauge-fixed $\widetilde{\mathbf{W}}$ feeds back into the input gate without row-mean ambiguity); zero weight access. **Classification: Enhanced-Control Black-Box (Regime II).**
- **(3) Recovery Target**: Class A (uncentered $\mathrm{col}(\mathbf{E})$ and $\mathbf{E}\bmod O(d)$) + Class B — Similarity-invariant coordinatewise decay spectra $\mathrm{spec}(\mathbf{A}_q)$ (Proposition 4).
- **(4) Recovery Effectiveness**: `d=16` head reaches `5.41e-10`; rank-limited Ho–Kalman (`2.85`) and unconstrained bilinear (`5.79e-2`) fail, while oracle RMSNorm scalars yield `6.72e-7`. On `d=4`, Stage 1 gauge fixing reaches `6.21e-7`, and Stage 2 four-context joint nonlinear least squares ($q\in\{7,11,15,19\}$, `cost = 1.20e-9`) achieves **`2.66e-6`** max absolute spectral error on fitted contexts, whereas single-context fitting (`cost = 2.78e-10`) incurs `4.98e-5`–`0.247` (up to `0.271`) cross-context error.
- **(5) Detailed Attack Report**: [`scenarios/S14_recurrentgemma_head_and_decay_spectrum.md`](scenarios/S14_recurrentgemma_head_and_decay_spectrum.md)

---

### S15: PaliGemma 2-Style Bidirectional Prefix Soft-Capped Head Recovery

- **(1) Target Model**: PaliGemma 2-style text-only prototype (`L=4, d=32, V=128`, 2-position bidirectional prefix mask + causal suffix mask, Gemma 2 soft cap `c=30`).
- **(2) Attacker Knowledge & Classification**: Public `c=30` soft cap and discrete text-only prompts returning full 8-dec absolute capped logits (no continuous image embeddings); zero weight access. **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Pre-cap centered vocabulary subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$.
- **(4) Recovery Effectiveness**: Pointwise $\mathrm{arctanh}$ inversion transfers verbatim from Gemma 2, achieving `e_align = 6.33e-10`.
- **(5) Detailed Attack Report**: [`scenarios/S15_paligemma2_bidirectional_prefix_head.md`](scenarios/S15_paligemma2_bidirectional_prefix_head.md)

---

### S16: DiffusionGemma-Style Mask-Schedule Trajectory vs. Last-Position Head Recovery

- **(1) Target Model**: Reduced dense bidirectional masked-diffusion prototype (`L=2, d=32, V=64`, uncapped; official DiffusionGemma uses a Gemma 4 26B MoE encoder–decoder).
- **(2) Attacker Knowledge & Classification**: Single-model zero-bias discrete masked/unmasked prompts comparing full 8-step × 12-position schedule responses (`96` vectors/call) against last-position-only responses (`1` vector/call); zero weight access. **Classification: Pure Discrete Black-Box (Regime I).**
- **(3) Recovery Target**: Class A — Shared centered head subspace $\mathcal{S}=\mathrm{col}(\mathbf{P}\mathbf{E})$ and call-efficiency amplification ratio.
- **(4) Recovery Effectiveness**: Mask-schedule trajectory recovers $\mathcal{S}$ to `e_align = 5.45e-10` in just **2 API calls** (192 vectors), versus `8.81e-10` under the 64-call tested last-position budget (`96×` vector-delivery ratio per call).
- **(5) Detailed Attack Report**: [`scenarios/S16_diffusiongemma_mask_schedule_vs_lastpos.md`](scenarios/S16_diffusiongemma_mask_schedule_vs_lastpos.md)

---

### S17: Public-Base Private Fine-Tuning Incremental Shift Projection (Class C)

- **(1) Target Model**: Any proprietary tied-head Gemma-style service fine-tuned from a public open-weight parent checkpoint $\mathbf{E}_0$ on an aligned vocabulary indexing.
- **(2) Attacker Knowledge & Classification**: Full white-box knowledge of the public base embedding matrix $\mathbf{E}_0$ (hence $\mathcal{S}_0$ and $\mathbf{\Pi}_0$) combined with any Class A discrete black-box head-recovery interface (S01–S16) against the fine-tuned endpoint. **Classification: Grey-Box.**
- **(3) Recovery Target**: Class C — Exact orthogonal-complement column space $\mathrm{col}\bigl((\mathbf{I}_V - \mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E}\bigr)$ of the private update $\Delta\mathbf{E} = \mathbf{E}_1 - \mathbf{E}_0$, plus exact characterization of the subspace-preserving blind spot (Proposition 5).
- **(4) Recovery Effectiveness**: Exact algebraic characterization (no private commercial fine-tune empirically queried): zero extra API queries and $\mathcal{O}(Vd^2)$ offline computation reveal $\mathrm{col}\bigl((\mathbf{I}_V-\mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E}\bigr)$ (without scalar scale or entrywise values), while proving $\mathcal{S}_1 = \mathcal{S}_0 \iff \mathbf{E}_1 = \mathbf{E}_0\mathbf{G} + \mathbf{1}\mathbf{a}^{\mathsf{T}}$ (making frozen-head LoRA invisible to head-subspace queries).
- **(5) Detailed Attack Report**: [`scenarios/S17_public_base_finetuning_shift.md`](scenarios/S17_public_base_finetuning_shift.md)
