# Low-Precision Transformer Extraction Source Code Repository (Source-Only Edition)

[← Back to Catalog Home](../README.md) · [Scenario Index](../01_attack_scenarios_index.md)

This directory bundles **only the verified Python source files, dependency specifications, and official HuggingFace provenance manifests** required to audit and reproduce all 12 low-precision Transformer parameter-extraction scenarios (`LP01`–`LP12`) across `Pythia`, `GPT-2`, `Qwen2.5`, and `T5` model families.

All model weights (`.safetensors`), recovered checkpoints (`.npz`), JSON result caches, execution logs, and `__pycache__` folders are excluded. The layout keeps `shared_tools/` alongside `experiments/<family>/<scenario>/` so every script resolves `shared_tools` and local checkpoint caches automatically with no path configuration.

## Repository Layout (`128` `.py` Files + `3` Provenance Manifests)

| Subdirectory | Contents | Covered Scenarios | Key Dependencies |
| :--- | :---: | :---: | :--- |
| [`shared_tools/`](shared_tools/) | 4 `.py` | All (`LP01`–`LP12`) | `numpy` only (pure `float32` ops, Sun `fdlibm` `erff ≤ 1 ULP`, AST & anti-upcasting traps) |
| [`experiments/pythia/pythia14m_real_fp32_e2e/`](experiments/pythia/pythia14m_real_fp32_e2e/) | 12 `.py` | **`LP01`** (`EleutherAI/pythia-14m`) | `numpy`, `torch` (offline GPU); online oracle runs strictly in audited CPU `np.float32` |
| [`experiments/pythia70m/pythia70m_real_fp64_e2e/`](experiments/pythia70m/pythia70m_real_fp64_e2e/) | 11 `.py` | **`LP02`** (`EleutherAI/pythia-70m`) | `numpy`, `torch` (CUDA `float64`); post-hoc 50-block $L_\infty$ script is pure `numpy` |
| [`experiments/pythia/pythia14m_subfp32_and_rope_limits/`](experiments/pythia/pythia14m_subfp32_and_rope_limits/) | 18 `.py` | **`LP03`**, **`LP04`** | `numpy`, `torch`, `triton` (Linux/CUDA for non-FMA serial sub-`FP32` kernels) |
| [`experiments/pythia/pythia14m_real_fp32_logits/`](experiments/pythia/pythia14m_real_fp32_logits/) | 10 `.py` | **`LP05`** (`EleutherAI/pythia-14m`) | **Pure `numpy` only** (zero SciPy; runs on `≤ 2` CPU cores, `≤ 2.82 GiB` RAM) |
| [`experiments/pythia/pythia_6l_fp64_e2e/`](experiments/pythia/pythia_6l_fp64_e2e/) | 9 `.py` | **`LP06`** (`Pythia style` `FP64` 6L) | **Pure `numpy` only** (`6L` `seed143` rescue + unknown Final LN) |
| [`experiments/pythia/pythia_deep24l_fp32_e2e/`](experiments/pythia/pythia_deep24l_fp32_e2e/) | 10 `.py` | **`LP06`** (`Pythia style` `FP32` 24L) | **Pure `numpy` only** (`16L/24L` matching `Pythia-1.4B` depth, three-pillar deep polish) |
| [`experiments/gpt2/gpt2_small_real_fp32_prefln/`](experiments/gpt2/gpt2_small_real_fp32_prefln/) | 10 `.py` | **`LP07`** (`openai-community/gpt2`) | **Pure `numpy` only** (zero SciPy, zero `np.linalg.qr`; local 1 CPU core, `≤ 3.20 GiB`) |
| [`experiments/gpt2/gpt2_small_real_fp32_logits/`](experiments/gpt2/gpt2_small_real_fp32_logits/) | 9 `.py` | **`LP08`** (`openai-community/gpt2`) | **Pure `numpy` only** (zero SciPy; local 1 CPU core, `≤ 2.95 GiB`) |
| [`experiments/gpt2/gpt2_realscale_synth_fp32/`](experiments/gpt2/gpt2_realscale_synth_fp32/) | 6 `.py` | **`LP09`** (`GPT-2 style` `124M/355M`) | `numpy`, `scipy` (local 1 CPU core; full-scale random-weight `GPT-2 style`) |
| [`experiments/gpt2/gpt2_toy_tied_fp64_e2e/`](experiments/gpt2/gpt2_toy_tied_fp64_e2e/) | 7 `.py` | **`LP10`** (`GPT-2 style` `FP64`) | `numpy`, `scipy` (zero-simplification `GPT-2 style` `FP64` end-to-end + tied vocab) |
| [`experiments/gpt2/gpt2_toy_tied_fp32_e2e/`](experiments/gpt2/gpt2_toy_tied_fp32_e2e/) | 7 `.py` | **`LP10`** (`GPT-2 style` `FP32`) | `numpy`, `scipy` (zero-simplification `GPT-2 style` native `FP32` end-to-end + `R1-NMH`) |
| [`experiments/qwen25/qwen25_fullwidth_swiglu_fp32/`](experiments/qwen25/qwen25_fullwidth_swiglu_fp32/) | 3 `.py` | **`LP11`** (`Qwen2.5 style` Full-Width) | `numpy`, `scipy` (`d=896, m=4,864` output head & `5.43×` SwiGLU Hessian BTD-2) |
| [`experiments/qwen25/qwen25_deep24l_fp32_e2e/`](experiments/qwen25/qwen25_deep24l_fp32_e2e/) | 3 `.py` | **`LP11`** (`Qwen2.5 style` `24L`) | `numpy`, `scipy` (`24L` matching `Qwen2.5-0.5B` depth + `16L` multi-GQA + `L=48–64` wall) |
| [`experiments/t5/t5_dualstack_fp64_e2e/`](experiments/t5/t5_dualstack_fp64_e2e/) | 4 `.py` | **`LP12`** (`T5 style` `FP64`) | `numpy`, `scipy` (official shared-bias ReLU `T5 style` dual-stack `FP64` end-to-end) |
| [`experiments/t5/t5_dualstack_fp32_e2e/`](experiments/t5/t5_dualstack_fp32_e2e/) | 5 `.py` | **`LP12`** (`T5 style` `FP32`) | `numpy`, `scipy` (official shared-bias ReLU `T5 style` dual-stack native `FP32` end-to-end) |

## Downloading Official Public Weights (For Real-Checkpoint Scenarios Only)

Random-weight `* style` scenarios (`LP06`, `LP09`, `LP10`, `LP11`, `LP12`) require **no external weight downloads**. For real-checkpoint scenarios (`LP01`–`LP05`, `LP07`, `LP08`), download `config.json` and `model.safetensors` from the exact official HuggingFace commits pinned in the included provenance manifests (every `target_*.py` script automatically verifies SHA-256 checksums on startup):

| Target Model | Scenarios | Pinned HuggingFace Commit & Local Target Directory | Manifest |
| :--- | :---: | :--- | :---: |
| `EleutherAI/pythia-14m` | `LP01`, `LP03`, `LP04`, `LP05` | `cf967c0a9a04383db6f7b1108d86b2962634b4ac` → `experiments/pythia/weights_cache/pythia-14m/` | [`MANIFEST.json`](experiments/pythia/weights_cache/pythia-14m/MANIFEST.json) |
| `EleutherAI/pythia-70m` | `LP02` | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` → `experiments/pythia70m/weights_cache/pythia-70m/` | [`MANIFEST.json`](experiments/pythia70m/weights_cache/pythia-70m/MANIFEST.json) |
| `openai-community/gpt2` | `LP07`, `LP08` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` → `experiments/gpt2/pretrained_cache/gpt2/` | [`MANIFEST.json`](experiments/gpt2/pretrained_cache/gpt2/MANIFEST.json) |

## Quick-Start Verification Commands

Run all commands from inside `code/` (after `pip install -r requirements.txt`):

```bash
# 1. Verify shared online-FP32 ops, Sun fdlibm erff <= 1 ULP, AST checks, and 17/17 upcasting traps
python3 shared_tools/test_shared_tools.py

# 2. Run compliance audits (AST, negative upcasting traps, 32-bit BLAS checks, HF bit-exact parity)
python3 experiments/pythia/pythia14m_real_fp32_e2e/test_compliance_audit.py       # LP01
python3 experiments/pythia70m/pythia70m_real_fp64_e2e/test_compliance_audit.py    # LP02
python3 experiments/pythia/pythia14m_subfp32_and_rope_limits/test_compliance_audit.py  # LP03–LP04
python3 experiments/gpt2/gpt2_small_real_fp32_prefln/test_compliance_audit.py     # LP07

# 3. Run random-weight end-to-end native-FP32 benchmarks (no external weights needed)
python3 experiments/pythia/pythia_deep24l_fp32_e2e/run_deep24l_benchmark.py       # LP06 (24L Pythia style)
python3 experiments/gpt2/gpt2_toy_tied_fp32_e2e/run_gpt2_fp32_benchmark.py        # LP10 (GPT-2 style tied E2E)
python3 experiments/qwen25/qwen25_deep24l_fp32_e2e/run_qwen25_24l_benchmark.py    # LP11 (24L Qwen2.5 style)
python3 experiments/t5/t5_dualstack_fp32_e2e/run_t5_fp32_benchmark.py             # LP12 (T5 style dual-stack)
```

## Script Reference by Scenario

### 0. `shared_tools/` — Online Low-Precision Compliance & Audited Native `FP32` Ops
- [`fp32_forward_ops.py`](shared_tools/fp32_forward_ops.py) — `StrictDtypeAuditor`, pure-`float32` Sun `fdlibm` `erff` (`max_ulp = 1`), exact/`tanh` GELU, SiLU, ReLU, RMSNorm, LayerNorm, Softmax, and RoPE helpers.
- [`precision_audit.py`](shared_tools/precision_audit.py) — Static AST auditing (`fp32_forward`, `fp64`, `leak_only`), IEEE-754 runtime checks, 32-bit BLAS checks, zero-leakage oracle checks, and 17 negative upcasting traps.
- [`test_shared_tools.py`](shared_tools/test_shared_tools.py) — Self-test suite verifying `0` AST violations, `17/17` traps, and `erff ≤ 1 ULP`.

### 1. `LP01` — `EleutherAI/pythia-14m` Native `FP32` End-to-End Backbone
- [`target_real_pythia14m_prefln_fp32.py`](experiments/pythia/pythia14m_real_fp32_e2e/target_real_pythia14m_prefln_fp32.py) — Audited CPU `np.float32` pre-Final-LN oracle (HF `diff = 0.0`, private zero-leakage closure).
- [`stage1_prefln_attention_fp32.py`](experiments/pythia/pythia14m_real_fp32_e2e/stage1_prefln_attention_fp32.py), [`stage2_prefln_ffn_full128_fp32.py`](experiments/pythia/pythia14m_real_fp32_e2e/stage2_prefln_ffn_full128_fp32.py), [`stage3_gpu_order_and_swap_fp32.py`](experiments/pythia/pythia14m_real_fp32_e2e/stage3_gpu_order_and_swap_fp32.py), [`stage4_gpu_multiscale_polish.py`](experiments/pythia/pythia14m_real_fp32_e2e/stage4_gpu_multiscale_polish.py) — Four-stage extraction and polishing pipeline.
- [`run_pythia14m_fp32_e2e.py`](experiments/pythia/pythia14m_real_fp32_e2e/run_pythia14m_fp32_e2e.py), [`eval_linf_posthoc.py`](experiments/pythia/pythia14m_real_fp32_e2e/eval_linf_posthoc.py), [`run_ablations.py`](experiments/pythia/pythia14m_real_fp32_e2e/run_ablations.py), [`test_compliance_audit.py`](experiments/pythia/pythia14m_real_fp32_e2e/test_compliance_audit.py) — End-to-end driver, strict zero-flip $L_\infty$ evaluator, controlled ablations, and compliance audit.

### 2. `LP02` — `EleutherAI/pythia-70m` (`18.87M`) Native `FP64` End-to-End Backbone
- [`target_real_pythia70m_fp64.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/target_real_pythia70m_fp64.py) & [`common_fp64.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/common_fp64.py) — Native `FP64` oracle and amplitude-adaptive Richardson extrapolation.
- [`stage1_attention_48h_fp64.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/stage1_attention_48h_fp64.py), [`stage2_ffn_12288_fp64.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/stage2_ffn_12288_fp64.py), [`stage3_algo_order_6l_fp64.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/stage3_algo_order_6l_fp64.py), [`stage4_multigrid_polish_fp64.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/stage4_multigrid_polish_fp64.py) — Four-stage extraction (`48` heads, `12,288` FFN, alternating layer-grouped ordering, and `FP64` Ritz–Galerkin multigrid).
- [`run_e2e_pythia70m_fp64.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/run_e2e_pythia70m_fp64.py), [`eval_posthoc_three_tier_linf.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/eval_posthoc_three_tier_linf.py), [`ablation_contrasts_70m.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/ablation_contrasts_70m.py), [`test_compliance_audit.py`](experiments/pythia70m/pythia70m_real_fp64_e2e/test_compliance_audit.py) — Unbroken driver, pure-NumPy 50-block $L_\infty$ evaluator, controlled ablations, and compliance audit.

### 3. `LP03` & `LP04` — Sub-`FP32` Limits, Slow-RoPE Theorem & Two-Axis Law
- [`subfp32_ops.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/subfp32_ops.py), [`target_pythia14m_subfp32.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/target_pythia14m_subfp32.py), [`test_subfp32_ops.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/test_subfp32_ops.py) — Bit-exact non-FMA serial Triton sub-`FP32` kernels (`mant_23..7`, `FP16`, `BF16`, GPU AMP) and unit tests (`LP03`).
- [`run_subfp32_scaling_and_attn.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/run_subfp32_scaling_and_attn.py), [`run_subfp32_ffn_and_polish.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/run_subfp32_ffn_and_polish.py) — Noise–truncation scaling fits, 200-bit offline proof, and 12-mode module map (`LP03`).
- [`run_rope_theory_verify.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/run_rope_theory_verify.py), [`generate_random_pythia14m.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/generate_random_pythia14m.py), [`run_twoaxis_random_e2e.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/run_twoaxis_random_e2e.py), [`test_compliance_audit.py`](experiments/pythia/pythia14m_subfp32_and_rope_limits/test_compliance_audit.py) — 60-digit RoPE lower-bound checks across 11 architectures, byte-identical control generator, 4-model native-`FP32` end-to-end runner, and compliance audit (`LP04`).

### 4. `LP05` & `LP06` — `EleutherAI/pythia-14m` 50k Logits & `Pythia style` `6L–24L`
- `LP05` ([`experiments/pythia/pythia14m_real_fp32_logits/`](experiments/pythia/pythia14m_real_fp32_logits/)): [`run_pythia14m_logits_fp32.py`](experiments/pythia/pythia14m_real_fp32_logits/run_pythia14m_logits_fp32.py), [`stage1_real_attention_multicopy_fp32.py`](experiments/pythia/pythia14m_real_fp32_logits/stage1_real_attention_multicopy_fp32.py), [`stage2_real_ffn_full127_fp32.py`](experiments/pythia/pythia14m_real_fp32_logits/stage2_real_ffn_full127_fp32.py), [`stage3_streaming_parallel_order_fp32.py`](experiments/pythia/pythia14m_real_fp32_logits/stage3_streaming_parallel_order_fp32.py), [`test_compliance_audit.py`](experiments/pythia/pythia14m_real_fp32_logits/test_compliance_audit.py).
- `LP06` ([`experiments/pythia/pythia_deep24l_fp32_e2e/`](experiments/pythia/pythia_deep24l_fp32_e2e/) & [`experiments/pythia/pythia_6l_fp64_e2e/`](experiments/pythia/pythia_6l_fp64_e2e/)): [`run_deep24l_benchmark.py`](experiments/pythia/pythia_deep24l_fp32_e2e/run_deep24l_benchmark.py), [`stage4_matrixfree_polish_fp32.py`](experiments/pythia/pythia_deep24l_fp32_e2e/stage4_matrixfree_polish_fp32.py), [`run_pythia_6l_fp64_benchmark.py`](experiments/pythia/pythia_6l_fp64_e2e/run_pythia_6l_fp64_benchmark.py).

### 5. `LP07`–`LP10` — `openai-community/gpt2` & `GPT-2 style`
- `LP07` ([`experiments/gpt2/gpt2_small_real_fp32_prefln/`](experiments/gpt2/gpt2_small_real_fp32_prefln/)): [`run_real_gpt2_prefln.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/run_real_gpt2_prefln.py), [`stage0_ape_cmzcp_fp32.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/stage0_ape_cmzcp_fp32.py), [`stage1_attn_prefln_fp32.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/stage1_attn_prefln_fp32.py), [`stage2_ordering_prefln_fp32.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/stage2_ordering_prefln_fp32.py), [`stage3_ffn_mining_prefln_fp32.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/stage3_ffn_mining_prefln_fp32.py), [`linalg_pure.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/linalg_pure.py), [`eval_prefln_posthoc.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/eval_prefln_posthoc.py), [`test_compliance_audit.py`](experiments/gpt2/gpt2_small_real_fp32_prefln/test_compliance_audit.py).
- `LP08` ([`experiments/gpt2/gpt2_small_real_fp32_logits/`](experiments/gpt2/gpt2_small_real_fp32_logits/)): [`run_real_gpt2_logits.py`](experiments/gpt2/gpt2_small_real_fp32_logits/run_real_gpt2_logits.py), [`stage0_outer_ape_real_fp32.py`](experiments/gpt2/gpt2_small_real_fp32_logits/stage0_outer_ape_real_fp32.py), [`stage1_attn_real_gpt2_fp32.py`](experiments/gpt2/gpt2_small_real_fp32_logits/stage1_attn_real_gpt2_fp32.py), [`stage2_ffn_real_gpt2_fp32.py`](experiments/gpt2/gpt2_small_real_fp32_logits/stage2_ffn_real_gpt2_fp32.py), [`test_compliance_audit.py`](experiments/gpt2/gpt2_small_real_fp32_logits/test_compliance_audit.py).
- `LP09` ([`experiments/gpt2/gpt2_realscale_synth_fp32/`](experiments/gpt2/gpt2_realscale_synth_fp32/)): [`run_realscale_benchmark.py`](experiments/gpt2/gpt2_realscale_synth_fp32/run_realscale_benchmark.py), [`block2_attention_fcr1sp_fp32.py`](experiments/gpt2/gpt2_realscale_synth_fp32/block2_attention_fcr1sp_fp32.py), [`block3_ffn_r1sp_fp32.py`](experiments/gpt2/gpt2_realscale_synth_fp32/block3_ffn_r1sp_fp32.py).
- `LP10` ([`experiments/gpt2/gpt2_toy_tied_fp32_e2e/`](experiments/gpt2/gpt2_toy_tied_fp32_e2e/) & [`experiments/gpt2/gpt2_toy_tied_fp64_e2e/`](experiments/gpt2/gpt2_toy_tied_fp64_e2e/)): [`run_gpt2_fp32_benchmark.py`](experiments/gpt2/gpt2_toy_tied_fp32_e2e/run_gpt2_fp32_benchmark.py), [`ffn_gpt2_fp32.py`](experiments/gpt2/gpt2_toy_tied_fp32_e2e/ffn_gpt2_fp32.py), [`order_and_refine_gpt2_fp32.py`](experiments/gpt2/gpt2_toy_tied_fp32_e2e/order_and_refine_gpt2_fp32.py), [`run_gpt2_fp64_benchmark.py`](experiments/gpt2/gpt2_toy_tied_fp64_e2e/run_gpt2_fp64_benchmark.py).

### 6. `LP11` & `LP12` — `Qwen2.5 style` & `T5 style` Dual-Stack
- `LP11` ([`experiments/qwen25/qwen25_deep24l_fp32_e2e/`](experiments/qwen25/qwen25_deep24l_fp32_e2e/) & [`experiments/qwen25/qwen25_fullwidth_swiglu_fp32/`](experiments/qwen25/qwen25_fullwidth_swiglu_fp32/)): [`model_fp32.py`](experiments/qwen25/qwen25_deep24l_fp32_e2e/model_fp32.py), [`solver_deep24l_fp32.py`](experiments/qwen25/qwen25_deep24l_fp32_e2e/solver_deep24l_fp32.py), [`run_qwen25_24l_benchmark.py`](experiments/qwen25/qwen25_deep24l_fp32_e2e/run_qwen25_24l_benchmark.py), [`hessian_btd2_solver.py`](experiments/qwen25/qwen25_fullwidth_swiglu_fp32/hessian_btd2_solver.py).
- `LP12` ([`experiments/t5/t5_dualstack_fp32_e2e/`](experiments/t5/t5_dualstack_fp32_e2e/) & [`experiments/t5/t5_dualstack_fp64_e2e/`](experiments/t5/t5_dualstack_fp64_e2e/)): [`t5_fp32_online_model.py`](experiments/t5/t5_dualstack_fp32_e2e/t5_fp32_online_model.py), [`recovery_n1_fp32.py`](experiments/t5/t5_dualstack_fp32_e2e/recovery_n1_fp32.py), [`recovery_e2e_fp32.py`](experiments/t5/t5_dualstack_fp32_e2e/recovery_e2e_fp32.py), [`run_t5_fp32_benchmark.py`](experiments/t5/t5_dualstack_fp32_e2e/run_t5_fp32_benchmark.py), [`run_t5_fp64_benchmark.py`](experiments/t5/t5_dualstack_fp64_e2e/run_t5_fp64_benchmark.py).
