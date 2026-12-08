"""Unified Zero-Leakage End-to-End Native-FP32 24-Layer 1B Pythia Recovery Pipeline.

Supports L = 16..24+ parallel-residual Pre-LN 1B Transformers (matching Pythia-1.4B 24-layer depth)
under strictly audited native IEEE-754 float32 online forward passes and standard IEEE-754 float64
pure-NumPy offline recovery (zero SciPy, zero >64-bit libraries, zero ground-truth leakage).

Stages:
  - Stage 0 (if use_final_ln): Uncapped self-calibrated unknown signed Final LN (gamma_f, beta_f).
  - Stage 2 (Attention first): Dynamic-dy spherical-harmonic LR-OV (D_all(dy, 2) >= 2.8*H) +
    exact sphere-normalized central differences + Fixed-Q Rank-r Pursuit + Length-3 signed scales +
    Lag-1 augmented ALS (P-10 GM Fisher-WLS, N_1 >= 0.85*H*p) + Partial-RoPE optimal-lag s*
    projected T-solver + zero-query b_k^{rot} & Step-2D OV linear refit.
  - Stage 1 (FFN second): Dynamic-dc anchor-mean-centered first-order r=1 R1SP Mode 1
    (zero Stage-2 cross-error; Final-LN T x T + R*I_k exact augmentation) + Fixed-Q Schur-GN +
    1D GELU' ridge regression + SPD scale/sign + zero-query Final-LN S-row CG + bilinear-balanced
    single-token G0 polish.
  - Stage 3 (Parallel Layer Ordering & Biases): Zero-4D-tensor chunked BLAS-factorized LSQR on
    2Hm + H(H-1) + Hp unknowns (b_{h->j} = b_{j->h} = 0 same-layer) with self-calibrated blind
    Chebyshev DG1 (q=4 on deep S1, q=3 on Pythia S2) + matched-filter template decoding +
    chunked normal-equations binary-fixed layer-bias refit (O(((L-1)p)^2) RAM).
  - Stage 4 (Three-Pillar Cumulative-S + Girard-Hutchinson GN-S + Uniform Per-Token Polish):
      4A-MT: Zero-extra-query multi-token (n in {1,2,5,9}) bias-only pre-lock in cumulative
             bias basis S_l = sum_{k<=l} c_k (eliminates n=1 rank deficiency and rank-1 c_tot wall).
      4B: Dynamically >= 3.5x overdetermined (100% Kish uniform per-token relative weighting,
          n in {1,2,5,9,16}, + n=24 for slow Partial RoPE) Girard-Hutchinson 10L-block GN-S
          preconditioned zero-copy pure-BLAS L-BFGS (m_hist=180, max_iters=2200).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from oracle_utils_fp64 import (
    DeepRadialFP32Oracle,
    export_recovered_layers,
    helmert_basis_fp64,
    recover_final_ln_deep_fp32,
)
from stage1_r1sp_ffn_fp32 import recover_deep_ffn_r1sp_fp32
from stage2_deep_attention_fp32 import recover_deep_attention_fp32
from stage3_parallel_lsqr_fp32 import recover_parallel_order_and_biases_fp32
from stage4_matrixfree_polish_fp32 import polish_deep_e2e_fp32
from target_fp32_model import NativeFP32PythiaOracle


def recover_1b_deep24_fp32(
    oracle: NativeFP32PythiaOracle,
    *,
    solver_seed: int = 0,
    do_stage4_polish: bool = True,
    max_iters_4b: int = 2200,
    m_hist_4b: int = 180,
    overdet_factor: float = 3.5,
    return_pre_polish: bool = False,
) -> Tuple[List[dict], Optional[Dict[str, np.ndarray]], Dict[str, object]]:
    """Recover all L parallel-residual 1B layers (and optional Final LN) with zero ground-truth access."""
    t_all = time.perf_counter()
    cfg = oracle.config
    basis = helmert_basis_fp64(cfg.d)
    calls_0 = oracle.calls

    # --- Stage 0: Unknown Signed Final LN (when enabled) ---
    t0 = time.perf_counter()
    final_norm_hat: Optional[Dict[str, np.ndarray]] = None
    s0_info: Optional[Dict[str, object]] = None
    if cfg.use_final_ln:
        final_norm_hat, s0_info = recover_final_ln_deep_fp32(
            oracle, basis, seed=solver_seed + 101
        )
        s0_info["elapsed_s"] = time.perf_counter() - t0
        s0_info["stage0_raw_calls"] = oracle.calls - calls_0

    # --- Self-Calibrating Deep FP32 Radial Oracle ---
    rad_oracle = DeepRadialFP32Oracle(
        oracle, basis, final_norm_hat, calib_seed=solver_seed + 202
    )
    calib_info = {
        "g0_rms_est": float(rad_oracle.g0_rms_est),
        "etas_g0_deriv": [float(e) for e in rad_oracle.etas_g0_deriv],
        "etas_g0_point": [float(e) for e in rad_oracle.etas_g0_point],
        "etas_dg1": [float(e) for e in rad_oracle.etas_dg1],
        "etas_dg1_blind": [float(e) for e in rad_oracle.etas_dg1_blind],
        "dg1_blind_order_q": int(len(rad_oracle.etas_dg1_blind)),
    }

    # --- Stage 2: Deep Attention ---
    t2 = time.perf_counter()
    heads_hat, s2_info = recover_deep_attention_fp32(
        rad_oracle, seed=solver_seed + 303
    )
    s2_info["elapsed_s"] = time.perf_counter() - t2

    # --- Stage 1: Non-Gated Exact GELU r=1 R1SP Mode 1 ---
    t1 = time.perf_counter()
    units_hat, c_tot_hat, s1_info = recover_deep_ffn_r1sp_fp32(
        rad_oracle, heads_hat, seed=solver_seed + 404
    )
    s1_info["elapsed_s"] = time.perf_counter() - t1

    # --- Stage 3: 1B Parallel-Residual Zero-4D-Tensor BLAS-LSQR Ordering & Biases ---
    t3 = time.perf_counter()
    layers_pre, s3_info = recover_parallel_order_and_biases_fp32(
        rad_oracle, heads_hat, units_hat, c_tot_hat, seed=solver_seed + 505
    )
    s3_info["elapsed_s"] = time.perf_counter() - t3

    exported_pre = export_recovered_layers(layers_pre, basis) if return_pre_polish else None

    # --- Stage 4: Three-Pillar Cumulative-S + GN-S Block-Trace + Uniform Per-Token Polish ---
    t4 = time.perf_counter()
    if do_stage4_polish:
        layers_fin, final_norm_fin, s4_info = polish_deep_e2e_fp32(
            oracle,
            layers_pre,
            final_norm_hat,
            basis,
            seed=solver_seed + 606,
            max_iters_4b=max_iters_4b,
            m_hist_4b=m_hist_4b,
            overdet_factor=overdet_factor,
            freeze_fln=True,
        )
        s4_info["elapsed_s"] = time.perf_counter() - t4
    else:
        layers_fin = layers_pre
        final_norm_fin = final_norm_hat
        s4_info = {"skipped": True, "elapsed_s": 0.0, "stage4_raw_calls": 0}

    exported_layers = export_recovered_layers(layers_fin, basis)
    total_elapsed = time.perf_counter() - t_all

    diagnostics: Dict[str, object] = {
        "forward_precision": "IEEE-754 FP32 (native np.float32, 23-bit)",
        "solver_precision": "IEEE-754 FP64 / complex128 (pure NumPy, zero SciPy)",
        "total_raw_calls": int(oracle.calls - calls_0),
        "total_fp32_assertions": int(oracle.auditor.checked_ops),
        "total_elapsed_s": float(total_elapsed),
        "calibration": calib_info,
        "stage0": s0_info,
        "stage2_attention": s2_info,
        "stage1_ffn": s1_info,
        "stage3_ordering": s3_info,
        "stage4_polish": s4_info,
    }
    if return_pre_polish:
        diagnostics["pre_polish_exported_layers"] = exported_pre
    return exported_layers, final_norm_fin, diagnostics
