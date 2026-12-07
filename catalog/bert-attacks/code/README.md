# BERT Attack Source Code Repository (Source-Only Edition)

[← Back to Catalog Home](../README.md) · [Scenario Index](../01_attack_scenarios_index.md) · [Architecture Index](../02_model_architectures_index.md)

This directory bundles **only the Python source files and dependency specifications** required to reproduce all BERT parameter-recovery attacks, structural non-identifiability controls, and real-checkpoint (`BERT-Tiny`) experiments collected from `method_summary/`.

All model weights, `.npz` artifacts, JSON result caches, execution logs, and `__pycache__` folders have been excluded.

## Repository Layout

| Subdirectory | Contents | Covered Scenarios |
| :--- | :---: | :--- |
| `preln_continuous_extraction/` | 8 `.py` + `requirements.txt` | Continuous residual-state end-to-end cryptanalytic extraction for Pre-LN bidirectional encoders (`B01`) |
| `postln_discrete_mlm_recovery/` | 3 `.py` | Original-order Post-LN BERT discrete-token recovery across K0 (affine MLM head), K1 (FFN bias update), and K2 (`[CLS]` encoder-LN shift) (`B02`, `B06`, `B07`, `B08`) |
| `bert_structural_audits/` | 4 `.py` | Matched Pre-LN vs. Post-LN bidirectional context probes, dual-readout controls, and exact symmetry verifiers (`B08`) |
| `bert_tiny_real_checkpoint/` | 4 `.py` | Official pretrained `google/bert_uncased_L-2_H-128_A-2` (`BERT-Tiny`) FP64 raw/probability head recovery and FP32/BF16 output-rounding sensitivity (`B03`, `B04`, `B05`) |

## Script Reference

### 1. `preln_continuous_extraction/` (Continuous Black-Box Pre-LN BERT)

- [`bert_core.py`](preln_continuous_extraction/bert_core.py) — Target `PreLNBert` model (L25), exact GELU/LN ops (`gelu` L8, `LN` L17), scaling limit (`scaling_fit` L91), circular scan generator (`scan_data` L143), and VarPro beam fitter (`varpro_polish_fast` L173, `scan_fit_beam` L184).
- [`e2e.py`](preln_continuous_extraction/e2e.py) — Centered hypersphere basis (`make_basis` L12), 4-scale Vandermonde `Oracle` (L16), `G0` pipeline (`recover_G0_components` L70), finite-$\epsilon$ `EquivModel` (L101), and ground-truth effective parameterization (`effective_truth` L142).
- [`attn_recover2.py`](preln_continuous_extraction/attn_recover2.py) — Multi-start VarPro scans (`fit_scan` L8), dual-invariant intra-group consensus (`fit_group` L33), cross-group $M_{OV}$ matching (`match_MO` L126), global driver (`recover_attention` L134), and linear $(M_h, u_h)$ solver (`solve_Mu` L203).
- [`ffn_recover2.py`](preln_continuous_extraction/ffn_recover2.py) — Spherical even/odd Hessian probes (`anchor_data` L17), tangent-space joint diagonalization (`joint_diag` L66, `refine_joint_diag` L105), $\mathrm{gelu}''$ curve fitting (`fit_neuron_curve` L135), FFN orchestrator (`recover_ffn2` L162), and GELU sign/constant resolver (`resolve_signs_and_c0` L285).
- [`order_recover.py`](preln_continuous_extraction/order_recover.py) — First-order cross-term design (`build_G1_design` L12), precedence-matrix solver (`recover_order` L54), and longest-path sublayer grouping & per-sublayer constant recovery (`group_sublayers` L79).
- [`assemble.py`](preln_continuous_extraction/assemble.py) — Multi-layer equivalent model assembly (`assemble_multi` L7) and permutation-aligned evaluation (`align_multi` L30).
- [`run_generic.py`](preln_continuous_extraction/run_generic.py) — Configurable CLI driver (`output_tests` L23, `main` L38) supporting checkpoint resumption (`--resume-g0`).
- [`self_test.py`](preln_continuous_extraction/self_test.py) — Basic forward, basis, and scaling sanity checks (`main_test` L12).

### 2. `postln_discrete_mlm_recovery/` (Discrete-Token Post-LN BERT)

- [`postln_bert_numpy.py`](postln_discrete_mlm_recovery/postln_bert_numpy.py) — Exact-FP64 NumPy implementation of original-order Post-LN BERT (`BertConfig` L31, `PostLNBertNumpy` L46) with entry LN, tied affine MLM head, and `[CLS]` pooler/sentence head.
- [`run_bert_token_recovery.py`](postln_discrete_mlm_recovery/run_bert_token_recovery.py) — Three discrete recovery protocols: K0 affine MLM SVD (`recover_affine_mlm_head` L96), K1 frozen-baseline FFN bias LM fit (`recover_ffn_bias_update` L174), and K2 dual-readout `[CLS]` encoder-LN shift LM fit (`recover_encoder_beta_with_cls` L252).
- [`validate_bert_recovery.py`](postln_discrete_mlm_recovery/validate_bert_recovery.py) — Independent artifact verification (`main` L104) and exact structural-symmetry controls (`structural_controls` L30).

### 3. `bert_structural_audits/` (Forward Controls & Symmetry Verifiers)

- [`bert_postln_readouts.py`](bert_structural_audits/bert_postln_readouts.py) — PyTorch owner-side forward controls on Post-LN `ToyBert` (L22) testing cross-sentence attention, MLM-blind encoder shifts, and uniform vs. centered final-FFN shifts (`run_seed` L71).
- [`bert_paired_controls.py`](bert_structural_audits/bert_paired_controls.py) — Matched Pre-LN `MaskedFixture` (L22) forward controls for right-neighbor blocking, MLM $\beta_m$/vocab-bias compensation, key/value bias, and tied word-position shifts (`run_seed` L76).
- [`cases_mlm.py`](bert_structural_audits/cases_mlm.py) — Synthetic MLM readout adapter (`_masked_case` L12).
- [`audit_support.py`](bert_structural_audits/audit_support.py) — Dynamic module loader for isolated audit fixtures (`load_model_module` L12).

### 4. `bert_tiny_real_checkpoint/` (Real Pretrained `BERT-Tiny` & Rounding Ablation)

- [`run_real_checkpoint_output_head.py`](bert_tiny_real_checkpoint/run_real_checkpoint_output_head.py) — Pure-NumPy safetensors loader (`load_safetensors` L49), official Hugging Face v4.40.0 BERT forward (`bert_observed` L111), probability transform (`probability_observation` L365), and query-centered affine head SVD (`recover_affine_head` L381).
- [`verify_results.py`](bert_tiny_real_checkpoint/verify_results.py) — SHA-256 checkpoint verification and recovery budget validation (`validate_results` L54, `calculate_budgets` L109).
- [`output_rounding_validation/run_output_rounding.py`](bert_tiny_real_checkpoint/output_rounding_validation/run_output_rounding.py) — IEEE FP32 / BF16 RNE output-score quantization (`round_output` L38, `run_small_model` L209) over the real `BERT-Tiny` raw-score attack.
- [`output_rounding_validation/verify_output_rounding.py`](bert_tiny_real_checkpoint/output_rounding_validation/verify_output_rounding.py) — Independent 222-check verifier (`verify_small_model` L52).

## Environment Notes

- Core dependencies: `numpy`, `scipy` (and `torch` only for `bert_structural_audits/bert_postln_readouts.py`).
- Running `bert_tiny_real_checkpoint/` scripts requires locally downloading `google/bert_uncased_L-2_H-128_A-2` (`revision: 30b0a37ccaaa32f332884b96992754e246e48c5f`).
- All 19 `.py` files have been verified to compile with zero syntax errors.
