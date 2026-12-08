# Low-Precision Transformer Extraction Source Code Repository (Source-Only Edition)

[← Back to Catalog Home](../README.md) · [Scenario Index](../01_attack_scenarios_index.md)

This directory bundles **only the verified Python source files, dependency specifications, and official HuggingFace provenance manifests** required to audit and reproduce all 12 low-precision Transformer parameter-extraction scenarios (`LP01`–`LP12`) across five closed research tracks (`1B_Pythia`, `1B-70M`, `1A_GPT2`, `1C_Qwen2.5`, and `3A_T5`).

All model weights (`.safetensors`), recovered checkpoints (`.npz`), JSON result caches, execution logs, and `__pycache__` folders are excluded. The original `shared_tools/` + `tracks/<track>/<iteration>/` relative layout is preserved so that every `.py` file remains **100% byte-identical** to its independently audited release and resolves `shared_tools` automatically with no path edits.

## Repository Layout (`129` `.py` Files + `3` Provenance Manifests)

| Subdirectory | Contents | Covered Scenarios | Key Dependencies |
| :--- | :---: | :---: | :--- |
| [`shared_tools/`](shared_tools/) | 4 `.py` | All (`LP01`–`LP12`) | `numpy` only (pure `float32` ops, Sun `fdlibm` `erff ≤ 1 ULP`, AST & anti-upcasting traps) |
| [`tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/) | 12 `.py` | **`LP01`** | `numpy`, `torch` (offline GPU); online oracle runs strictly in audited CPU `np.float32` |
| [`tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/) | 11 `.py` | **`LP02`** | `numpy`, `torch` (CUDA `float64`); post-hoc 50-block `P-72` $L_\infty$ script is pure `numpy` |
| [`tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/) | 19 `.py` | **`LP03`**, **`LP04`** | `numpy`, `torch`, `triton` (Linux/CUDA for non-FMA serial sub-`FP32` kernels) |
| [`tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/`](tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/) | 10 `.py` | **`LP05`** | **Pure `numpy` only** (zero SciPy; runs on `≤ 2` CPU cores, `≤ 2.82 GiB` RAM) |
| [`tracks/1B_Pythia/iter_02_fp64_e2e_l3/`](tracks/1B_Pythia/iter_02_fp64_e2e_l3/) | 9 `.py` | **`LP06`** (`Pythia style` `FP64` 6L) | **Pure `numpy` only** (`6L` `seed143` rescue + unknown Final LN) |
| [`tracks/1B_Pythia/iter_05_fp32_deep24_e2e/`](tracks/1B_Pythia/iter_05_fp32_deep24_e2e/) | 10 `.py` | **`LP06`** (`Pythia style` `FP32` 24L) | **Pure `numpy` only** (`16L/24L` matching `Pythia-1.4B` depth, three-pillar `P-42`) |
| [`tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/) | 10 `.py` | **`LP07`** (`openai-community/gpt2`) | **Pure `numpy` only** (zero SciPy, zero `np.linalg.qr`; local 1 CPU core, `≤ 3.20 GiB`) |
| [`tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/`](tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/) | 9 `.py` | **`LP08`** (`openai-community/gpt2`) | **Pure `numpy` only** (zero SciPy; local 1 CPU core, `≤ 2.95 GiB`) |
| [`tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/`](tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/) | 6 `.py` | **`LP09`** (`GPT-2 style` `124M/355M`) | `numpy`, `scipy` (local 1 CPU core; full-scale random-weight `GPT-2 style`) |
| [`tracks/1A_GPT2/iter_01_fp64_e2e_l3/`](tracks/1A_GPT2/iter_01_fp64_e2e_l3/) | 7 `.py` | **`LP10`** (`GPT-2 style` `FP64`) | `numpy`, `scipy` (zero-simplification `GPT-2 style` `FP64` `L3` + tied vocab) |
| [`tracks/1A_GPT2/iter_02_fp32_e2e_l3/`](tracks/1A_GPT2/iter_02_fp32_e2e_l3/) | 7 `.py` | **`LP10`** (`GPT-2 style` `FP32`) | `numpy`, `scipy` (zero-simplification `GPT-2 style` native `FP32` `L3` + `R1-NMH`) |
| [`tracks/1C_Qwen2.5/iter_01_fp32_stage1_and_hessian_btd2_swiglu/`](tracks/1C_Qwen2.5/iter_01_fp32_stage1_and_hessian_btd2_swiglu/) | 3 `.py` | **`LP11`** (`Qwen2.5 style` `L2`) | `numpy`, `scipy` (`d=896, m=4,864` Stage 1 & `5.43×` SwiGLU Hessian BTD-2) |
| [`tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/`](tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/) | 3 `.py` | **`LP11`** (`Qwen2.5 style` `24L`) | `numpy`, `scipy` (`24L` matching `Qwen2.5-0.5B` depth + `16L` multi-GQA + `L=48–64` wall) |
| [`tracks/3A_T5/iter_02_fp64_l3_multitoken_end2end/`](tracks/3A_T5/iter_02_fp64_l3_multitoken_end2end/) | 4 `.py` | **`LP12`** (`T5 style` `FP64`) | `numpy`, `scipy` (official shared-bias ReLU `T5 style` dual-stack `FP64` `L3`) |
| [`tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/`](tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/) | 5 `.py` | **`LP12`** (`T5 style` `FP32`) | `numpy`, `scipy` (official shared-bias ReLU `T5 style` dual-stack native `FP32` `L3`) |

## Downloading Official Public Weights (For Real-Checkpoint Scenarios Only)

Synthetic-weight scenarios (`LP06`, `LP09`, `LP10`, `LP11`, `LP12`) require **no external weight downloads**. For real-checkpoint scenarios (`LP01`–`LP05`, `LP07`, `LP08`), download `config.json` and `model.safetensors` from the exact official HuggingFace commits pinned in the included provenance manifests (every `target_*.py` script automatically verifies SHA-256 checksums on startup):

| Target Model | Scenarios | Pinned HuggingFace Commit & Local Target Directory | Manifest |
| :--- | :---: | :--- | :---: |
| `EleutherAI/pythia-14m` | `LP01`, `LP03`, `LP04`, `LP05` | `cf967c0a9a04383db6f7b1108d86b2962634b4ac` → `tracks/1B_Pythia/weights_cache/pythia-14m/` | [`MANIFEST.json`](tracks/1B_Pythia/weights_cache/pythia-14m/MANIFEST.json) |
| `EleutherAI/pythia-70m` | `LP02` | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` → `tracks/1B-70M/weights_cache/pythia-70m/` | [`MANIFEST.json`](tracks/1B-70M/weights_cache/pythia-70m/MANIFEST.json) |
| `openai-community/gpt2` | `LP07`, `LP08` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` → `tracks/1A_GPT2/pretrained_cache/gpt2/` | [`MANIFEST.json`](tracks/1A_GPT2/pretrained_cache/gpt2/MANIFEST.json) |

## Quick-Start Verification Commands

Run all commands from inside `code/` (with `pip install -r requirements.txt`):

```bash
# 1. Verify shared online-FP32 ops, Sun fdlibm erff <= 1 ULP, AST checks, and 17/17 upcasting traps
python3 shared_tools/test_shared_tools.py

# 2. Run compliance audits (AST, negative upcasting traps, 32-bit BLAS canary, HF bit-exact parity)
python3 tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/test_iter08_audit.py       # LP01
python3 tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/test_iter01_audit.py           # LP02
python3 tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/test_p5_audit.py  # LP03–LP04
python3 tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/test_iter05_audit.py  # LP07

# 3. Run synthetic end-to-end native-FP32 benchmarks (no external weights needed)
python3 tracks/1B_Pythia/iter_05_fp32_deep24_e2e/run_iter05_benchmark.py           # LP06 (24L Pythia)
python3 tracks/1A_GPT2/iter_02_fp32_e2e_l3/run_iter02_benchmark.py                 # LP10 (GPT-2 tied E2E)
python3 tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/run_iter05_verification.py  # LP11 (24L Qwen2.5)
python3 tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/run_iter03.py                    # LP12 (T5 dual-stack)
```

## Script Reference by Scenario

### 0. `shared_tools/` — Online Low-Precision Compliance & Audited Native `FP32` Ops
- [`fp32_forward_ops.py`](shared_tools/fp32_forward_ops.py) — `StrictDtypeAuditor`, pure-`float32` Sun `fdlibm` `erff` (`max_ulp = 1`), exact/`tanh` GELU, SiLU, ReLU, RMSNorm, LayerNorm, Softmax, and RoPE helpers.
- [`precision_audit.py`](shared_tools/precision_audit.py) — Static AST auditing (`fp32_forward`, `fp64`, `leak_only`), IEEE-754 runtime checks, 32-bit BLAS canaries, zero-leakage oracle checks, and 17 negative upcasting traps.
- [`test_shared_tools.py`](shared_tools/test_shared_tools.py) — Self-test suite verifying `0` AST violations, `17/17` traps, and `erff ≤ 1 ULP`.

### 1. `LP01` — Real `Pythia-14M` Native `FP32` Strict `L3` (`iter_08_real_pythia14m_prefln_l3/`)
- [`target_real_pythia14m_prefln_fp32.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/target_real_pythia14m_prefln_fp32.py) — Audited CPU `np.float32` pre-Final-LN oracle (HF `diff = 0.0`, private zero-leakage closure).
- [`stage1_prefln_attention_fp32.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/stage1_prefln_attention_fp32.py), [`stage2_prefln_ffn_full128_fp32.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/stage2_prefln_ffn_full128_fp32.py), [`stage3_gpu_order_and_swap_fp32.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/stage3_gpu_order_and_swap_fp32.py), [`stage4_gpu_multiscale_l3_polish.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/stage4_gpu_multiscale_l3_polish.py) — Stages 1–4 implementing `P-60`–`P-66`.
- [`run_iter08_prefln_l3.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/run_iter08_prefln_l3.py), [`eval_preset_linf_posthoc.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/eval_preset_linf_posthoc.py), [`run_suite_d_p4.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/run_suite_d_p4.py), [`test_iter08_audit.py`](tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/test_iter08_audit.py) — End-to-end driver, strict zero-flip $L_\infty$ evaluator, `Suite D1–D5` ablations, and audit suite.

### 2. `LP02` — Real `Pythia-70M` (`18.87M`) Native `FP64` Strict `L3` (`1B-70M/iter_01_pythia70m_fp64_e2e_l3/`)
- [`target_real_pythia70m_fp64.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/target_real_pythia70m_fp64.py) & [`common_fp64.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/common_fp64.py) — Native `FP64` oracle and amplitude-adaptive Richardson (`P-80`).
- [`stage1_attention_48h_fp64.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/stage1_attention_48h_fp64.py), [`stage2_ffn_12288_fp64.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/stage2_ffn_12288_fp64.py), [`stage3_algo_order_6l_fp64.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/stage3_algo_order_6l_fp64.py), [`stage4_p42_polish_fp64.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/stage4_p42_polish_fp64.py) — Stages 1–4 implementing `P-73`–`P-79`.
- [`run_e2e_pythia70m_fp64.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/run_e2e_pythia70m_fp64.py), [`eval_posthoc_linf_p72.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/eval_posthoc_linf_p72.py), [`suite_d_70m_contrasts.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/suite_d_70m_contrasts.py), [`test_iter01_audit.py`](tracks/1B-70M/iter_01_pythia70m_fp64_e2e_l3/test_iter01_audit.py) — Unbroken driver, pure-NumPy 50-block `P-72` $L_\infty$ evaluator, `Suite D1–D9`, and audit suite.

### 3. `LP03` & `LP04` — Sub-`FP32` Limits, Slow-RoPE Theorem & Two-Axis Law (`iter_09_phase5_lowprec_rope_weight_analysis/`)
- [`subfp32_ops.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/subfp32_ops.py), [`target_pythia14m_subfp32.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/target_pythia14m_subfp32.py), [`test_subfp32_ops.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/test_subfp32_ops.py) — Bit-exact non-FMA serial Triton sub-`FP32` kernels (`mant_23..7`, `FP16`, `BF16`, GPU AMP) and unit tests (`LP03`).
- [`run_rq1_part1_scaling_ov_rope_dg1.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_rq1_part1_scaling_ov_rope_dg1.py), [`run_rq1_part2_ffn_and_stage4_plateau.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_rq1_part2_ffn_and_stage4_plateau.py) — Theorem 1 scaling fits, 200-bit offline proof, and 12-mode module map (`LP03`).
- [`run_rq2_rope_theory_verify.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_rq2_rope_theory_verify.py), [`generate_random_pythia14m.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/generate_random_pythia14m.py), [`run_p5_random_e2e.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_p5_random_e2e.py), [`verify_p5_report_numbers.py`](tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/verify_p5_report_numbers.py) — 60-digit Theorem 2 checks across 11 architectures, byte-identical control generator, 4-control native-`FP32` E2E runner, and `547/547` automated verifier (`LP04`).

### 4. `LP05` & `LP06` — `Pythia-14M` 50k Logits & Synthetic `6L–24L` (`iter_07`, `iter_05`, `iter_02`)
- `LP05` ([`iter_07_real_pythia14m_full_fp32/`](tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/)): [`run_iter07_real_pythia14m_full.py`](tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/run_iter07_real_pythia14m_full.py), [`stage1_real_attention_multicopy_fp32.py`](tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/stage1_real_attention_multicopy_fp32.py) (`P-52`), [`stage2_real_ffn_full127_fp32.py`](tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/stage2_real_ffn_full127_fp32.py) (`P-53`), [`stage3_streaming_parallel_order_fp32.py`](tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/stage3_streaming_parallel_order_fp32.py) (`P-54`), [`test_iter07_audit.py`](tracks/1B_Pythia/iter_07_real_pythia14m_full_fp32/test_iter07_audit.py).
- `LP06` ([`iter_05_fp32_deep24_e2e/`](tracks/1B_Pythia/iter_05_fp32_deep24_e2e/) & [`iter_02_fp64_e2e_l3/`](tracks/1B_Pythia/iter_02_fp64_e2e_l3/)): [`run_iter05_benchmark.py`](tracks/1B_Pythia/iter_05_fp32_deep24_e2e/run_iter05_benchmark.py), [`stage4_matrixfree_polish_fp32.py`](tracks/1B_Pythia/iter_05_fp32_deep24_e2e/stage4_matrixfree_polish_fp32.py) (`P-42`), [`run_l3_benchmark.py`](tracks/1B_Pythia/iter_02_fp64_e2e_l3/run_l3_benchmark.py) (`FP64` `seed143` rescue).

### 5. `LP07`–`LP10` — `GPT-2` Track (`1A_GPT2/iter_01`–`iter_05`)
- `LP07` ([`iter_05_fp32_real_gpt2_prefln_upgrade/`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/)): [`run_iter05_real_gpt2_prefln.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/run_iter05_real_gpt2_prefln.py), [`stage0_ape_cmzcp_fp32.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/stage0_ape_cmzcp_fp32.py) (`P-67`), [`stage1_attn_prefln_fp32.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/stage1_attn_prefln_fp32.py) (`P-68`), [`stage2_ordering_prefln_fp32.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/stage2_ordering_prefln_fp32.py) (`P-69`), [`stage3_ffn_mining_prefln_fp32.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/stage3_ffn_mining_prefln_fp32.py) (`P-70`), [`linalg_pure_p3.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/linalg_pure_p3.py) (`P-71`), [`eval_prefln_posthoc.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/eval_prefln_posthoc.py), [`test_iter05_audit.py`](tracks/1A_GPT2/iter_05_fp32_real_gpt2_prefln_upgrade/test_iter05_audit.py).
- `LP08` ([`iter_04_fp32_real_gpt2_partial/`](tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/)): [`run_iter04_real_gpt2.py`](tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/run_iter04_real_gpt2.py), [`stage0_outer_ape_real_fp32.py`](tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/stage0_outer_ape_real_fp32.py) (`P-55`), [`stage1_attn_real_gpt2_fp32.py`](tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/stage1_attn_real_gpt2_fp32.py) (`P-56`–`P-58`), [`stage2_ffn_real_gpt2_fp32.py`](tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/stage2_ffn_real_gpt2_fp32.py) (`P-59`), [`test_iter04_audit.py`](tracks/1A_GPT2/iter_04_fp32_real_gpt2_partial/test_iter04_audit.py).
- `LP09` ([`iter_03_fp32_realscale_partial_recovery/`](tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/)): [`run_iter03_benchmark.py`](tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/run_iter03_benchmark.py), [`block2_attention_fcr1sp_fp32.py`](tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/block2_attention_fcr1sp_fp32.py) (`P-49`–`P-50`), [`block3_ffn_r1sp_fp32.py`](tracks/1A_GPT2/iter_03_fp32_realscale_partial_recovery/block3_ffn_r1sp_fp32.py) (`P-51`).
- `LP10` ([`iter_02_fp32_e2e_l3/`](tracks/1A_GPT2/iter_02_fp32_e2e_l3/) & [`iter_01_fp64_e2e_l3/`](tracks/1A_GPT2/iter_01_fp64_e2e_l3/)): [`run_iter02_benchmark.py`](tracks/1A_GPT2/iter_02_fp32_e2e_l3/run_iter02_benchmark.py), [`ffn_1a_fp32.py`](tracks/1A_GPT2/iter_02_fp32_e2e_l3/ffn_1a_fp32.py) (`P-28` `R1-NMH`), [`order_and_refine_1a_fp32.py`](tracks/1A_GPT2/iter_02_fp32_e2e_l3/order_and_refine_1a_fp32.py) (`P-27`, `P-30`), [`run_iter01_benchmark.py`](tracks/1A_GPT2/iter_01_fp64_e2e_l3/run_iter01_benchmark.py).

### 6. `LP11` & `LP12` — `Qwen2.5` (`1C_Qwen2.5`) & `T5` Dual-Stack (`3A_T5`)
- `LP11` ([`iter_05_fp32_deep24l_e2e_qwen25/`](tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/) & [`iter_01_fp32_stage1_and_hessian_btd2_swiglu/`](tracks/1C_Qwen2.5/iter_01_fp32_stage1_and_hessian_btd2_swiglu/)): [`model_fp32.py`](tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/model_fp32.py), [`solver_deep24l_fp32.py`](tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/solver_deep24l_fp32.py) (`P-38`–`P-41`, `P-43`–`P-45`), [`run_iter05_verification.py`](tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/run_iter05_verification.py), [`hessian_btd2_solver.py`](tracks/1C_Qwen2.5/iter_01_fp32_stage1_and_hessian_btd2_swiglu/hessian_btd2_solver.py) (`P-05`–`P-08`).
- `LP12` ([`iter_03_fp32_fp64_l3_end2end/`](tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/) & [`iter_02_fp64_l3_multitoken_end2end/`](tracks/3A_T5/iter_02_fp64_l3_multitoken_end2end/)): [`t5_fp32_online_model.py`](tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/t5_fp32_online_model.py), [`recovery_n1_fp32.py`](tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/recovery_n1_fp32.py) (`P-31`), [`recovery_l3_fp32.py`](tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/recovery_l3_fp32.py) (`P-32`–`P-33`), [`run_iter03.py`](tracks/3A_T5/iter_03_fp32_fp64_l3_end2end/run_iter03.py), [`run_iter02.py`](tracks/3A_T5/iter_02_fp64_l3_multitoken_end2end/run_iter02.py).
