# Source Code Repository (Source-Only Edition)

[← Back to Catalog Home](../README.md) · [Scenario Index](../01_attack_scenarios_index.md) · [Architecture Index](../02_model_architectures_index.md)

This directory contains **only the Python source code and dependency specifications** required to reproduce the discrete-input parameter-recovery attacks, ablations, and diagnostics in *Partial Parameter Recovery from Gemma-Style Architectures via Black-Box Queries: Identifiability and Limits*.

All model checkpoints, datasets, JSON result caches, logs, plots, `__pycache__` folders, and out-of-scope continuous-input scripts (`method_B`, `exp06_gemma4_12B.py`) have been excluded.

## Repository Layout

| Subdirectory | Contents | Covered Paper Experiments & Scenarios |
| :--- | :---: | :--- |
| `prototype_family_geglu/` | 12 `.py` + `requirements.txt` | Primary GeGLU evaluation across 9 reduced-scale Gemma-style prototypes (`exp01`–`exp05`, `exp07`–`exp11`, `common.py`, `run_all.py`; S01–S04, S09, S11–S16) |
| `prototype_family_silu_control/` | 12 `.py` + `requirements.txt` | Matched SiLU / SwiGLU activation control suite on identical weights and prompts |
| `gemma2_multiseed_restricted/` | 5 `.py` + `requirements.txt` | Gemma 2 multi-seed (`{13, 23, 43, 63}`) and dual-scale (`d=32, 128`) full-output and restricted `logit_bias` experiments (S01, S03–S08) |
| `gemma3_270m_real_checkpoint/` | 3 `.py` | Real pretrained `google/gemma-3-270m` (`L=18, d=640, V=262,144`) blocked-Gram recovery and mathematical unit tests (S10) |
| `verification_and_ablations/` | 2 `.py` | Real Gemma 3 270M precision ablations (8-dec / FP32 / BF16), Gemma 4 MoE discrete substitution probes, and Gemma 2 `d=128` feasible-interval ablation (S04, S10, S13) |

## Script Reference

### 1. `prototype_family_geglu/` (and matched `prototype_family_silu_control/`)

- [`common.py`](prototype_family_geglu/common.py) — Core prototype Transformer (`Transformer` L42), RMSNorm (`rmsnorm` L10), GeGLU/RoPE, `BlackBox` wrapper (L141), centered SVD (`svd_attack` L155), and alignment metrics (`align_metrics` L166).
- [`exp01_gemma1.py`](prototype_family_geglu/exp01_gemma1.py) — Gemma 1 linear shared-head recovery (S01).
- [`exp02_gemma2.py`](prototype_family_geglu/exp02_gemma2.py) — Gemma 2 `d=32` absolute capped inversion and full-logprob alternating refinement (`alternating` L28, `alternating_v3` L64; S03–S04).
- [`exp03_gemma3.py`](prototype_family_geglu/exp03_gemma3.py) — Gemma 3 uncapped text-head recovery with 5:1 local/global attention and QK-Norm (S09; discrete text branch only).
- [`exp04_gemma3n.py`](prototype_family_geglu/exp04_gemma3n.py) — Gemma 3n MatFormer single-layer and multilayer outer-channel isolation (`diff_attack` L20, `forward_outer` L52, `residual_outer` L67; S11).
- [`exp05_gemma4E_qat.py`](prototype_family_geglu/exp05_gemma4E_qat.py) — Gemma 4 E synthetic uniform 4-bit embedding recovery and conditional oracle snapping diagnostic (S12).
- [`exp07_gemma4_moe.py`](prototype_family_geglu/exp07_gemma4_moe.py) — Gemma 4 MoE (Top-2 of 6) discrete text output-head recovery (S13).
- [`exp08_recurrent.py`](prototype_family_geglu/exp08_recurrent.py) — Standalone single-layer RG-LRU (`RGLRU` L8), uncentered head recovery, gauge fixing, and 4-context decay-spectrum fit (`predict4` L157, `fit4` L169; S14).
- [`exp09_paligemma.py`](prototype_family_geglu/exp09_paligemma.py) — PaliGemma 2 text-only 2-position bidirectional prefix soft-capped head recovery (S15).
- [`exp10_diffusion.py`](prototype_family_geglu/exp10_diffusion.py) — Reduced dense bidirectional masked-diffusion prototype comparing 8-step × 12-position schedule calls (`diff_query` L13) vs. last-position queries (`ar_query` L10; S16).
- [`exp11_gauge_fixing.py`](prototype_family_geglu/exp11_gauge_fixing.py) — Final-RMSNorm quadratic gauge fixing (`qfeat` L15, `procrustes_err` L22; S02).
- [`run_all.py`](prototype_family_geglu/run_all.py) — Sequential runner for the prototype suite.

### 2. `gemma2_multiseed_restricted/`

- [`model_common.py`](gemma2_multiseed_restricted/model_common.py) — Reduced-scale Gemma 1 / Gemma 2 model implementation.
- [`reference_topk_top1.py`](gemma2_multiseed_restricted/reference_topk_top1.py) — Scalar query oracle (`Gemma2Oracle` L28) implementing Top-1 bisection (`top1_relative_logits` L90), Top-k relative collection (`collect_topk_relative` L135), three-bias pre-cap inversion (`collect_topk_multibias_pre` L299, `recover_raw_from_bias_response` L337), and exact-interval latent-reference refinement (`feasible_reference` L197, `refine_latent_references` L207).
- [`run_scale_experiments.py`](gemma2_multiseed_restricted/run_scale_experiments.py) — Exact batched simulator (`BatchOracle` L92) and dual-scale (`d=32, 128`) experiment driver (`inverse_cap_matrix` L351, `full_output_scenarios` L378, `alternating_softmax_constants` L420, `clean_refinement` L481, `run_model` L548).
- [`run_multiseed.py`](gemma2_multiseed_restricted/run_multiseed.py) — Four-seed (`{13, 23, 43, 63}`) batch dispatcher adapted to relative paths.
- [`validate_results.py`](gemma2_multiseed_restricted/validate_results.py) — Result integrity and coverage validator.

### 3. `gemma3_270m_real_checkpoint/`

- [`run_gemma3_full_output_recovery.py`](gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py) — Pure-NumPy `google/gemma-3-270m` BF16 safetensors loader (`SafeTensorReader` L43), deterministic FP64 forward pass (`forward_normalized` L219), blocked centered query Gram accumulator (`centered_query_gram` L406), blocked basis reconstruction (`recover_right_subspace` L427), and held-out projection scoring (`heldout_projection` L444).
- [`test_recovery_math.py`](gemma3_270m_real_checkpoint/test_recovery_math.py) — Synthetic unit tests verifying algebraic equivalence between blocked-Gram recovery and direct SVD.
- [`verify_results.py`](gemma3_270m_real_checkpoint/verify_results.py) — Consistency verifier for archived real-checkpoint outputs.

### 4. `verification_and_ablations/`

- [`audit_gemma3_270m_ablation.py`](verification_and_ablations/audit_gemma3_270m_ablation.py) — Single-centered (Proposition 1(a)) precision ablation (8-dec / FP32 / BF16 logp and BF16 raw logits) on saved Gemma 3 270M scores (S10).
- [`audit_moe_discrete_and_feasible_box.py`](verification_and_ablations/audit_moe_discrete_and_feasible_box.py) — Two targeted audits: (1) Gemma 4 MoE discrete single-token routing-switch AUROC (`run_moe_discrete_audit` L30; S13), and (2) Gemma 2 `d=128` per-prefix exact feasible-interval ablation (`run_gemma2_feasible_box_audit` L79; S04).

## Environment Notes

- Core dependencies: `numpy` and `scipy` (see individual `requirements.txt` files).
- Running `gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py` requires downloading the official open-weight `google/gemma-3-270m` checkpoint (`model.safetensors` and `config.json`) locally; no weight files are bundled here.
- All 34 `.py` files have been verified to compile cleanly without syntax errors.
