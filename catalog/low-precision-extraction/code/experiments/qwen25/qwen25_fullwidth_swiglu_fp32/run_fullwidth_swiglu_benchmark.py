"""
Iteration 1 Frozen Verification Suite (L2 Milestone — Native IEEE-754 FP32 / Solver IEEE-754 FP64)
Track 1C: Qwen2.5 (Pre-RMSNorm + full-dim rotate_half RoPE + QKV-bias GQA + overcomplete SwiGLU + tied head)

Separated Precision Guarantee:
  - Target Model Forward Pass : Native IEEE-754 float32 (strictly runtime-audited on every op)
  - Offline Extraction Solver : Standard IEEE-754 float64 (NumPy/SciPy only; ZERO >64-bit arithmetic)

Zero-Leakage Guarantee:
  - All extraction functions live in `hessian_btd2_solver.py` and interact ONLY with
    `BlackBoxLogitsOracle` or `BlackBoxSingleLayerFFNOracle` plus public `Qwen25Config`.
  - Ground-truth weights are accessed ONLY inside post-hoc evaluation helpers in this script.

Run command:
  VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
  tracks/1C_Qwen2.5/.venv/bin/python -W ignore::RuntimeWarning \\
  tracks/1C_Qwen2.5/iter_01_fp32_stage1_and_hessian_btd2_swiglu/run_fullwidth_swiglu_benchmark.py
"""
from __future__ import annotations

import os

for _var in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import gc
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from qwen25_fp32_model import (  # noqa: E402
    BlackBoxLogitsOracle,
    BlackBoxSingleLayerFFNOracle,
    Qwen25Config,
    Qwen25Model,
    get_peak_rss_mb,
    verify_dtype_audit_self_test,
)
from hessian_btd2_solver import (  # noqa: E402
    eval_phi0_perp_batch_fp32,
    extract_multilayer_pooled_swiglu_fp32,
    extract_single_layer_swiglu_fp32,
    extract_stage1_head_fp32,
    polish_pooled_swiglu_on_phi0,
    silu_fp64,
)


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def unit_rms_rows(X: np.ndarray) -> np.ndarray:
    return X / np.sqrt(np.mean(X * X, axis=1, keepdims=True))


def assert_all_finite(*arrs: np.ndarray) -> None:
    for a in arrs:
        if not np.all(np.isfinite(a)):
            raise FloatingPointError("Non-finite values detected in recovered parameters!")


def true_phi0_perp_batch_fp64(model: Qwen25Model, X_u: np.ndarray) -> np.ndarray:
    """Post-hoc ground-truth Phi_{0,perp}(x_u) in FP64 (evaluation ONLY)."""
    d = model.cfg.d
    phi0 = np.zeros_like(X_u, dtype=np.float64)
    for l_idx, ly in enumerate(model.layers):
        mov_sum = np.sum(model.layer_fused_mov_fp64(l_idx), axis=0)
        bov_sum = model.layer_bov_sum_fp64(l_idx)
        x_g2 = X_u * ly.gamma2.astype(np.float64)[None, :]
        Wg = ly.W_gate.astype(np.float64)
        Wu = ly.W_up.astype(np.float64)
        Wd = ly.W_down.astype(np.float64)
        swi = (silu_fp64(x_g2 @ Wg.T) * (x_g2 @ Wu.T)) @ Wd.T
        phi0 += X_u @ mov_sum.T + bov_sum[None, :] + swi
    dots = np.sum(phi0 * X_u, axis=1, keepdims=True) / float(d)
    return phi0 - dots * X_u


# ======================================================================================
# Exp 1.0: Strict Runtime Dtype Audit Self-Test + Batch-Invariance Check
# ======================================================================================
def run_exp10_dtype_audit() -> dict:
    t0 = time.perf_counter()
    res = verify_dtype_audit_self_test()

    # Check batch invariance (B=1 vs B=4 for n=1 and n=3) in strictly audited native FP32
    cfg = Qwen25Config(L=2, d=40, h_Q=4, h_KV=2, m=41, vocab_size=64, dtype=np.float32)
    model = Qwen25Model.random_init(cfg, seed=100, strict_audit=True)
    oracle = BlackBoxLogitsOracle(model)
    rng = np.random.default_rng(101)
    X_n1 = rng.standard_normal((4, cfg.d)).astype(np.float32)
    Y_n1_b = oracle.query_batch(X_n1)
    Y_n1_s = np.vstack([oracle.query_batch(X_n1[i : i + 1]) for i in range(4)])
    diff_n1 = float(np.max(np.abs(Y_n1_b.astype(np.float64) - Y_n1_s.astype(np.float64))))

    X_n3 = rng.standard_normal((4, 3, cfg.d)).astype(np.float32)
    Y_n3_b = oracle.query_batch(X_n3)
    Y_n3_s = np.vstack([oracle.query_batch(X_n3[i : i + 1]) for i in range(4)])
    diff_n3 = float(np.max(np.abs(Y_n3_b.astype(np.float64) - Y_n3_s.astype(np.float64))))

    forbidden_runtime = [m for m in ("mpmath", "gmpy2", "bigfloat", "sympy") if m in sys.modules]
    assert len(forbidden_runtime) == 0, f"Forbidden high-precision module loaded: {forbidden_runtime}"
    # Also statically verify our own source files never import Decimal/mpmath/gmpy2 or use longdouble/float128
    import ast
    forbidden_tokens = ("mpmath", "gmpy2", "decimal", "Decimal", "float128", "longdouble")
    source_violations = []
    for pyf in ("qwen25_fp32_model.py", "hessian_btd2_solver.py"):
        tree = ast.parse((THIS_DIR / pyf).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if any(tok in al.name for tok in forbidden_tokens):
                        source_violations.append(f"{pyf}:{al.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(tok in mod for tok in forbidden_tokens):
                    source_violations.append(f"{pyf}:{mod}")
            elif isinstance(node, ast.Attribute) and node.attr in ("float128", "longdouble"):
                source_violations.append(f"{pyf}:attr.{node.attr}")
    assert len(source_violations) == 0, f"Forbidden precision constructs in solver/model: {source_violations}"

    # Static zero-leakage check on hessian_btd2_solver.py: must NEVER access private oracle/model attributes
    gt_attrs = {
        "_model", "_layer", "layers", "embed", "W_head", "gamma_final",
        "gamma1", "gamma2", "W_Q", "W_K", "W_V", "W_O", "W_gate", "W_up", "W_down",
        "fused_head_fp64", "layer_fused_mov_fp64", "layer_bov_sum_fp64",
    }
    leak_violations = []
    solver_tree = ast.parse((THIS_DIR / "hessian_btd2_solver.py").read_text(encoding="utf-8"))
    for node in ast.walk(solver_tree):
        if isinstance(node, ast.Attribute) and node.attr in gt_attrs:
            leak_violations.append(f"hessian_btd2_solver.py:attr.{node.attr}")
    assert len(leak_violations) == 0, f"Zero-leakage violation in solver: {leak_violations}"
    assert diff_n1 < 1e-5 and diff_n3 < 1e-5

    res.update({
        "batch_invariance_n1_max_abs_diff": diff_n1,
        "batch_invariance_n3_max_abs_diff": diff_n3,
        "forbidden_hp_modules_loaded": forbidden_runtime,
        "source_precision_violations": source_violations,
        "solver_static_leak_violations": leak_violations,
        "runtime_s": float(time.perf_counter() - t0),
    })
    return res


# ======================================================================================
# Exp 1.1: Stage 1 Full-Width (d=896, m=4864 [5.43x]) across 3 Seeds + Phase 1 Control
# ======================================================================================
def run_exp11_stage1_full_width(seeds: List[int] = [2025, 2026, 2027]) -> dict:
    t0 = time.perf_counter()
    cfg = Qwen25Config(L=2, d=896, h_Q=14, h_KV=2, m=4864, vocab_size=2048, dtype=np.float32)
    d = cfg.d
    sqrt_d = np.sqrt(float(d))
    seed_runs = []

    for sd in seeds:
        ts = time.perf_counter()
        model = Qwen25Model.random_init(cfg, seed=sd, weight_scale=0.60, bias_scale=0.15, strict_audit=True)
        oracle = BlackBoxLogitsOracle(model)
        W_true = model.fused_head_fp64()

        # --- NEW Stage 1 FP32 Primitive ---
        W_rec, Q_H, R_H = extract_stage1_head_fp32(oracle, n_orth_frames=4, tau_head=1e7, seed=sd + 10)
        q_head = oracle.n_queries
        assert_all_finite(W_rec, Q_H, R_H)
        w_new_err = rel_err(W_rec, W_true)

        rng_ev = np.random.default_rng(sd + 999)
        X_test = unit_rms_rows(rng_ev.standard_normal((32, d)))
        Phi_gt = true_phi0_perp_batch_fp64(model, X_test)
        Phi_new = eval_phi0_perp_batch_fp32(oracle, Q_H, R_H, X_test, taus=(10.0, 20.0, 40.0), tau_inf=1e7)
        assert_all_finite(Phi_new)
        phi_new_errs = [rel_err(Phi_new[i], Phi_gt[i]) for i in range(X_test.shape[0])]

        # --- NEGATIVE CONTROL: Phase 1 Stage 1 baseline on identical FP32 model & test points ---
        oracle_p1 = BlackBoxLogitsOracle(model)
        E_std = np.eye(d, dtype=np.float64) * sqrt_d
        Y_800 = oracle_p1.query_batch((E_std * 800.0).astype(np.float32)).astype(np.float64).T
        W_p1_1pt = Y_800 / sqrt_d
        w_p1_err = rel_err(W_p1_1pt, W_true)
        Q1, R1 = np.linalg.qr(W_p1_1pt, mode="reduced")

        def obs_p1(X):
            Y = oracle_p1.query_batch(X.astype(np.float32)).astype(np.float64)
            return np.linalg.solve(R1, Q1.T @ Y.T).T

        tau0 = 200.0
        g1 = tau0 * (obs_p1(X_test * tau0) - X_test)
        g2 = (2.0 * tau0) * (obs_p1(X_test * (2.0 * tau0)) - X_test)
        g4 = (4.0 * tau0) * (obs_p1(X_test * (4.0 * tau0)) - X_test)
        Phi_p1 = (1.0 / 3.0) * g1 - 2.0 * g2 + (8.0 / 3.0) * g4
        phi_p1_errs = [rel_err(Phi_p1[i], Phi_gt[i]) for i in range(X_test.shape[0])]

        seed_runs.append({
            "seed": sd,
            "queries_head_new": q_head,
            "audit_ops_new": oracle.audit_ops,
            "W_tilde_head_rel_err_new": w_new_err,
            "Phi0_perp_median_rel_err_new": float(np.median(phi_new_errs)),
            "Phi0_perp_max_rel_err_new": float(np.max(phi_new_errs)),
            "phase1_ctrl_W_head_1pt_rel_err": w_p1_err,
            "phase1_ctrl_Phi0_perp_median_rel_err": float(np.median(phi_p1_errs)),
            "improvement_factor_phi0": float(np.median(phi_p1_errs) / max(np.median(phi_new_errs), 1e-30)),
            "runtime_s": float(time.perf_counter() - ts),
        })
        del model, oracle, oracle_p1, W_true, W_rec, Q_H, R_H
        gc.collect()

    return {
        "config": {"L": cfg.L, "d": cfg.d, "h_Q": cfg.h_Q, "h_KV": cfg.h_KV, "r": cfg.r, "m": cfg.m, "vocab_size": cfg.vocab_size},
        "target_forward_dtype": "float32",
        "solver_dtype": "float64",
        "seeds": seed_runs,
        "summary": {
            "W_tilde_head_worst_rel_err": max(r["W_tilde_head_rel_err_new"] for r in seed_runs),
            "Phi0_perp_worst_median_rel_err": max(r["Phi0_perp_median_rel_err_new"] for r in seed_runs),
            "phase1_ctrl_Phi0_perp_best_median_rel_err": min(r["phase1_ctrl_Phi0_perp_median_rel_err"] for r in seed_runs),
            "runtime_s": float(time.perf_counter() - t0),
        },
    }


# ======================================================================================
# Post-Hoc Single-Layer Evaluation & Phase 1 Negative Controls
# ======================================================================================
def eval_single_layer_swiglu(
    model: Qwen25Model,
    W_gate_rec: np.ndarray,
    W_up_rec: np.ndarray,
    W_down_rec: np.ndarray,
    seed_ev: int = 9999,
) -> dict:
    ly = model.layers[0]
    d, m = model.cfg.d, model.cfg.m
    G_gt = ly.W_gate.astype(np.float64) * ly.gamma2.astype(np.float64)[None, :]
    U_gt = ly.W_up.astype(np.float64) * ly.gamma2.astype(np.float64)[None, :]
    D_gt = ly.W_down.astype(np.float64)

    # Permutation matching via normalized gate cosine (invariant to scale, detects sign flips)
    Gn_gt = G_gt / np.linalg.norm(G_gt, axis=1, keepdims=True)
    Gn_r = W_gate_rec / np.linalg.norm(W_gate_rec, axis=1, keepdims=True)
    _, ci = linear_sum_assignment(1.0 - np.abs(Gn_gt @ Gn_r.T))
    Gp, Up, Dp = W_gate_rec[ci], W_up_rec[ci], W_down_rec[:, ci]

    cos_signed = np.sum(Gn_gt * (Gp / np.linalg.norm(Gp, axis=1, keepdims=True)), axis=1)
    signs_exact = int(np.sum(cos_signed > 0.999))
    gate_errs = np.linalg.norm(Gp - G_gt, axis=1) / np.linalg.norm(G_gt, axis=1)
    outer_errs = [
        rel_err(np.outer(Dp[:, j], Up[j]), np.outer(D_gt[:, j], U_gt[j]))
        for j in range(m)
    ]

    # Unseen functional equivalence on 512 general-norm random inputs through Pre-RMSNorm_2!
    rng = np.random.default_rng(seed_ev)
    U_raw = rng.standard_normal((512, d)).astype(np.float32) * np.float32(1.5)
    U_hat64 = U_raw.astype(np.float64) / np.sqrt(
        np.mean(U_raw.astype(np.float64) ** 2, axis=1, keepdims=True) + model.cfg.rms_norm_eps
    )
    Y_gt64 = (silu_fp64(U_hat64 @ G_gt.T) * (U_hat64 @ U_gt.T)) @ D_gt.T
    Y_rec64 = (silu_fp64(U_hat64 @ W_gate_rec.T) * (U_hat64 @ W_up_rec.T)) @ W_down_rec.T

    # Also compare directly against the native FP32 forward output of the target FFN!
    Y_fp32_target = (model.forward_layer_ffn_batched(U_raw[:, None, :], ly)[:, 0, :] - U_raw).astype(np.float64)

    return {
        "m_total": m,
        "signs_exact": signs_exact,
        "gate_min_signed_cos": float(np.min(cos_signed)),
        "gate_median_rel_err": float(np.median(gate_errs)),
        "gate_max_rel_err": float(np.max(gate_errs)),
        "outer_median_rel_err": float(np.median(outer_errs)),
        "outer_max_rel_err": float(np.max(outer_errs)),
        "unseen_func_rel_err_vs_fp64_exact": rel_err(Y_rec64, Y_gt64),
        "unseen_func_rel_err_vs_fp32_target": rel_err(Y_rec64, Y_fp32_target),
    }


def run_phase1_single_layer_fp32_controls(model: Qwen25Model) -> dict:
    """
    Negative Controls on the exact same native FP32 d=21, m=114 model:
      1. Phase 1 Exp 3B/3D 4th-order & 3rd-order finite-difference breakdown vs our 2nd-order D^2.
      2. Phase 1 Exp 3 `c3/c5` Vandermonde parameter solve (t=[0.05,0.10,0.15,0.20]) even when
         handed the EXACT ground-truth unit directions (G_bar_true, D_bar_true) on native FP32!
    """
    oracle = BlackBoxSingleLayerFFNOracle(model, layer_idx=0)
    d, m = model.cfg.d, model.cfg.m
    ly = model.layers[0]
    G_gt = ly.W_gate.astype(np.float64) * ly.gamma2.astype(np.float64)[None, :]
    U_gt = ly.W_up.astype(np.float64) * ly.gamma2.astype(np.float64)[None, :]
    D_gt = ly.W_down.astype(np.float64)
    rng = np.random.default_rng(7777)

    def eval_ffn_uhat(U_hat: np.ndarray) -> np.ndarray:
        n2 = np.sum(U_hat * U_hat, axis=-1, keepdims=True)
        U_raw = (np.sqrt((float(d) * model.cfg.rms_norm_eps) / (float(d) - n2)) * U_hat).astype(np.float32)
        return (oracle.query_raw_batch(U_raw) - U_raw).astype(np.float64)

    # Control A: Single-direction D^4 (Phase 1 Exp 3B h=1.2e-2 & tuned h=0.15) & D^3 vs our D^2 (2-radius 0.14,0.28)
    u0 = rng.standard_normal(d); u0 = u0 / np.linalg.norm(u0) * 1.9
    V4 = np.linalg.qr(rng.standard_normal((d, 4)))[0]
    v1, v2, v3, v4 = V4[:, 0], V4[:, 1], V4[:, 2], V4[:, 3]
    z = G_gt @ u0; p = U_gt @ u0
    s = 1.0 / (1.0 + np.exp(-z)); sp = s * (1.0 - s); spp = sp * (1.0 - 2.0 * s)
    s3 = sp * (1.0 - 6.0 * s + 6.0 * s * s)
    s4 = sp * (1.0 - 14.0 * s + 36.0 * s * s - 24.0 * s ** 3)
    f1 = s + z * sp; f2 = 2.0 * sp + z * spp; f3 = 3.0 * spp + z * s3; f4 = 4.0 * s3 + z * s4
    g1, g2, g3, g4 = G_gt @ v1, G_gt @ v2, G_gt @ v3, G_gt @ v4
    u1, u2, u3, u4 = U_gt @ v1, U_gt @ v2, U_gt @ v3, U_gt @ v4
    d2_ex = D_gt @ (p * f2 * g1 * g2 + f1 * (u1 * g2 + g1 * u2))
    d3_ex = D_gt @ (p * f3 * g1 * g2 * g3 + f2 * (u1 * g2 * g3 + g1 * u2 * g3 + g1 * g2 * u3))
    d4_ex = D_gt @ (p * f4 * g1 * g2 * g3 * g4 + f3 * (u1 * g2 * g3 * g4 + g1 * u2 * g3 * g4 + g1 * g2 * u3 * g4 + g1 * g2 * g3 * u4))

    s2 = np.array([[a, b] for a in (-1., 1.) for b in (-1., 1.)])
    w2 = s2[:, 0] * s2[:, 1]
    s3_g = np.array([[a, b, c] for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.)])
    w3 = s3_g[:, 0] * s3_g[:, 1] * s3_g[:, 2]
    s4_g = np.array([[a, b, c, e] for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.) for e in (-1., 1.)])
    w4 = s4_g[:, 0] * s4_g[:, 1] * s4_g[:, 2] * s4_g[:, 3]

    def fd2(h):
        return (w2 @ eval_ffn_uhat(np.array([u0 + h * (a * v1 + b * v2) for a, b in s2]))) / (4.0 * h ** 2)

    def fd3(h):
        return (w3 @ eval_ffn_uhat(np.array([u0 + h * (a * v1 + b * v2 + c * v3) for a, b, c in s3_g]))) / (8.0 * h ** 3)

    def fd4(h):
        return (w4 @ eval_ffn_uhat(np.array([u0 + h * (a * v1 + b * v2 + c * v3 + e * v4) for a, b, c, e in s4_g]))) / (16.0 * h ** 4)

    d2_new_err = rel_err((4.0 / 3.0) * fd2(0.14) - (1.0 / 3.0) * fd2(0.28), d2_ex)
    d3_p1_h012_err = rel_err(fd3(1.2e-2), d3_ex)
    d3_best_h010_err = rel_err(fd3(0.10), d3_ex)
    d4_p1_h012_err = rel_err(fd4(1.2e-2), d4_ex)
    d4_best_h020_err = rel_err(fd4(0.20), d4_ex)

    # Control B: Phase 1 `c3/c5` Vandermonde parameter solve on native FP32 EVEN WITH EXACT (G_bar, D_bar)!
    G_bar_gt = G_gt / np.linalg.norm(G_gt, axis=1, keepdims=True)
    D_bar_gt = (D_gt / np.linalg.norm(D_gt, axis=0, keepdims=True)).T  # (m, d)
    t_grid = np.array([0.05, 0.10, 0.15, 0.20], dtype=np.float64)
    V_inv = np.linalg.inv(np.vander(t_grid ** 2, N=4, increasing=True))
    S_up = m + 16
    V_dirs = rng.standard_normal((S_up, d))
    V_dirs /= np.linalg.norm(V_dirs, axis=1, keepdims=True)
    Y_odd_norm = np.empty((4, S_up, d), dtype=np.float64)
    for ti, t in enumerate(t_grid):
        Y_odd_norm[ti] = 0.5 * (eval_ffn_uhat(t * V_dirs) - eval_ffn_uhat(-t * V_dirs)) / (t ** 3)
    C3 = np.tensordot(V_inv[0], Y_odd_norm, axes=(0, 0))
    C5 = np.tensordot(V_inv[1], Y_odd_norm, axes=(0, 0))
    GV = V_dirs @ G_bar_gt.T
    M_sys = np.einsum("jo,sj,sr->sojr", D_bar_gt, 0.25 * GV ** 2, V_dirs).reshape(S_up * d, m * d)
    A_up = np.linalg.solve(M_sys.T @ M_sys, M_sys.T @ C3.reshape(S_up * d)).reshape(m, d)
    S_lam = min(S_up, int(np.ceil(m / d)) + 12)
    M_lam = (-1.0 / 48.0) * np.einsum(
        "jo,sj,sj->soj", D_bar_gt, GV[:S_lam] ** 4, V_dirs[:S_lam] @ A_up.T
    ).reshape(S_lam * d, m)
    lam2_p1, *_ = np.linalg.lstsq(M_lam, C5[:S_lam].reshape(S_lam * d), rcond=None)
    n_neg_lam2 = int(np.sum(lam2_p1 <= 0.0))
    lam_gt = np.linalg.norm(G_gt, axis=1)
    lam_p1 = np.sqrt(np.maximum(lam2_p1, 1e-18))
    lam_p1_med_err = float(np.median(np.abs(lam_p1 - lam_gt) / lam_gt))

    return {
        "fd_d2_new_rich2_rel_err": d2_new_err,
        "fd_d3_phase1_h0012_rel_err": d3_p1_h012_err,
        "fd_d3_tuned_h010_rel_err": d3_best_h010_err,
        "fd_d4_phase1_h0012_rel_err": d4_p1_h012_err,
        "fd_d4_tuned_h020_rel_err": d4_best_h020_err,
        "phase1_c3c5_vandermonde_even_with_exact_dirs": {
            "num_negative_lam2_out_of_m": n_neg_lam2,
            "min_lam2": float(np.min(lam2_p1)),
            "lam_median_rel_err": lam_p1_med_err,
        },
        "audit_ops": oracle.audit_ops,
    }


# ======================================================================================
# Exp 1.2A & 1.2B: Single-Layer Exact 5.43x Overcomplete SwiGLU (Full & Subspace)
# ======================================================================================
def run_exp12_single_layer() -> dict:
    # Part 1.2A: d=21, m=114 (exact 38/7 = 5.4286x, full space k=21, PURE ALGEBRAIC)
    t0 = time.perf_counter()
    cfg_a = Qwen25Config(L=1, d=21, h_Q=3, h_KV=1, m=114, vocab_size=32, dtype=np.float32)
    runs_a = []
    ctrl_a = None
    for sd in (707, 708, 709):
        ts = time.perf_counter()
        model = Qwen25Model.random_init(cfg_a, seed=sd, weight_scale=0.85, bias_scale=0.22, strict_audit=True)
        oracle = BlackBoxSingleLayerFFNOracle(model, layer_idx=0)
        Wg, Wu, Wd, diag = extract_single_layer_swiglu_fp32(
            oracle, subspace_k=None, S_bp=270, t_radii=(0.14, 0.28), u0_radius=1.9, seed=sd + 100
        )
        assert_all_finite(Wg, Wu, Wd)
        ev = eval_single_layer_swiglu(model, Wg, Wu, Wd, seed_ev=sd + 9000)
        runs_a.append({"seed": sd, "runtime_s": float(time.perf_counter() - ts), "diag": diag, "eval": ev})
        if sd == 707:
            ctrl_a = run_phase1_single_layer_fp32_controls(model)

    # Part 1.2B: d=28, m=152 (exact 38/7 = 5.4286x, STRICT SUBSPACE k=25 -> d=28, ZERO lifting queries!)
    cfg_b = Qwen25Config(L=1, d=28, h_Q=4, h_KV=2, m=152, vocab_size=32, dtype=np.float32)
    runs_b = []
    for sd in (909, 910, 911):
        ts = time.perf_counter()
        model = Qwen25Model.random_init(cfg_b, seed=sd, weight_scale=0.85, bias_scale=0.22, strict_audit=True)
        oracle = BlackBoxSingleLayerFFNOracle(model, layer_idx=0)
        Wg, Wu, Wd, diag = extract_single_layer_swiglu_fp32(
            oracle, subspace_k=25, S_bp=344, t_radii=(0.14, 0.28), u0_radius=2.1, seed=sd + 100
        )
        assert_all_finite(Wg, Wu, Wd)
        ev = eval_single_layer_swiglu(model, Wg, Wu, Wd, seed_ev=sd + 9000)
        runs_b.append({"seed": sd, "runtime_s": float(time.perf_counter() - ts), "diag": diag, "eval": ev})

    return {
        "exp12A_d21_m114_full_space_pure_alg": {
            "config": {"d": 21, "m": 114, "overcompleteness": 114 / 21, "subspace_k": 21},
            "seeds": runs_a,
            "summary": {
                "all_seeds_100pct_signs": all(r["eval"]["signs_exact"] == 114 for r in runs_a),
                "worst_func_rel_err_vs_fp64": max(r["eval"]["unseen_func_rel_err_vs_fp64_exact"] for r in runs_a),
                "worst_gate_median_rel_err": max(r["eval"]["gate_median_rel_err"] for r in runs_a),
                "worst_gate_max_rel_err": max(r["eval"]["gate_max_rel_err"] for r in runs_a),
                "worst_outer_median_rel_err": max(r["eval"]["outer_median_rel_err"] for r in runs_a),
            },
            "negative_controls_seed707": ctrl_a,
        },
        "exp12B_d28_m152_subspace_k25_zero_lift_queries_pure_alg": {
            "config": {"d": 28, "m": 152, "overcompleteness": 152 / 28, "subspace_k": 25},
            "seeds": runs_b,
            "summary": {
                "all_seeds_100pct_signs": all(r["eval"]["signs_exact"] == 152 for r in runs_b),
                "all_seeds_zero_lifting_queries": all(r["diag"]["queries_lifting"] == 0 for r in runs_b),
                "worst_func_rel_err_vs_fp64": max(r["eval"]["unseen_func_rel_err_vs_fp64_exact"] for r in runs_b),
                "worst_gate_median_rel_err": max(r["eval"]["gate_median_rel_err"] for r in runs_b),
                "worst_gate_max_rel_err": max(r["eval"]["gate_max_rel_err"] for r in runs_b),
                "worst_outer_median_rel_err": max(r["eval"]["outer_median_rel_err"] for r in runs_b),
            },
        },
        "runtime_s": float(time.perf_counter() - t0),
    }


# ======================================================================================
# Exp 1.3: Multi-Layer Full-Vocab Native FP32 Logits Toy-Qwen2.5 (L=2, d=40, M=82)
#          + Phase 1 M3 Negative Control + Random-Init Polish Negative Control
# ======================================================================================
def eval_multilayer_pooled(model: Qwen25Model, rec: dict, seed_ev: int = 8888) -> dict:
    cfg = model.cfg
    d, L, m = cfg.d, cfg.L, cfg.m
    M = L * m
    W_gt = model.fused_head_fp64()
    w_err = rel_err(rec["W_tilde_head"], W_gt)

    G_gt = np.vstack([ly.W_gate.astype(np.float64) * ly.gamma2.astype(np.float64)[None, :] for ly in model.layers])
    U_gt = np.vstack([ly.W_up.astype(np.float64) * ly.gamma2.astype(np.float64)[None, :] for ly in model.layers])
    D_gt = np.hstack([ly.W_down.astype(np.float64) for ly in model.layers])  # (d, M)
    M_gt = sum(np.sum(model.layer_fused_mov_fp64(l), axis=0) for l in range(L))
    b_gt = sum(model.layer_bov_sum_fp64(l) for l in range(L))

    G_r, U_r, D_r = rec["G_pool"], rec["U_pool"], rec["D_pool"]
    Gn_gt = G_gt / np.linalg.norm(G_gt, axis=1, keepdims=True)
    Gn_r = G_r / np.linalg.norm(G_r, axis=1, keepdims=True)
    _, ci = linear_sum_assignment(1.0 - np.abs(Gn_gt @ Gn_r.T))
    Gp, Up, Dp = G_r[ci], U_r[ci], D_r[:, ci]

    cos_s = np.sum(Gn_gt * (Gp / np.linalg.norm(Gp, axis=1, keepdims=True)), axis=1)
    signs_exact = int(np.sum(cos_s > 0.9))
    gate_errs = np.linalg.norm(Gp - G_gt, axis=1) / np.linalg.norm(G_gt, axis=1)
    d_cos = np.abs(
        np.sum(
            (D_gt / np.linalg.norm(D_gt, axis=0, keepdims=True))
            * (Dp / np.linalg.norm(Dp, axis=0, keepdims=True)),
            axis=0,
        )
    )
    outer_errs = [rel_err(np.outer(Dp[:, j], Up[j]), np.outer(D_gt[:, j], U_gt[j])) for j in range(M)]
    b_err = rel_err(rec["b_tot"], b_gt)
    M_rec_tr0 = rec["M_tot_attn"] - (np.trace(rec["M_tot_attn"]) / float(d)) * np.eye(d)
    M_gt_tr0 = M_gt - (np.trace(M_gt) / float(d)) * np.eye(d)
    m_err = rel_err(M_rec_tr0, M_gt_tr0)

    # Unseen Phi_{0,perp} functional equivalence on 512 unseen random unit-RMS vectors
    rng = np.random.default_rng(seed_ev)
    X_ev = unit_rms_rows(rng.standard_normal((512, d)))
    Y_gt = true_phi0_perp_batch_fp64(model, X_ev)
    raw_rc = X_ev @ rec["M_tot_attn"].T + rec["b_tot"][None, :] + (silu_fp64(X_ev @ G_r.T) * (X_ev @ U_r.T)) @ D_r.T
    Y_rc = raw_rc - (np.sum(raw_rc * X_ev, axis=1, keepdims=True) / float(d)) * X_ev
    func_err = rel_err(Y_rc, Y_gt)

    # End-to-end single-token logit residual prediction check on 64 unseen unit-RMS points:
    # Compare reconstructed W_tilde_head @ Phi_{0,perp}(x) against 3-pt Richardson observed native FP32
    # first-order logit shift at taus = (10, 20, 40)
    X_l = X_ev[:64]
    Y_t10 = model.forward_logits_batched((X_l * 10.0).astype(np.float32)[:, None, :])[:, 0, :].astype(np.float64)
    Y_t20 = model.forward_logits_batched((X_l * 20.0).astype(np.float32)[:, None, :])[:, 0, :].astype(np.float64)
    Y_t40 = model.forward_logits_batched((X_l * 40.0).astype(np.float32)[:, None, :])[:, 0, :].astype(np.float64)
    Y_inf = model.forward_logits_batched((X_l * 1e7).astype(np.float32)[:, None, :])[:, 0, :].astype(np.float64)
    dY_obs = (
        (1.0 / 3.0) * 10.0 * (Y_t10 - Y_inf)
        - 2.0 * 20.0 * (Y_t20 - Y_inf)
        + (8.0 / 3.0) * 40.0 * (Y_t40 - Y_inf)
    )
    dY_pred = Y_rc[:64] @ rec["W_tilde_head"].T
    logit_resid_err = rel_err(dY_pred, dY_obs)

    return {
        "M_total": M,
        "W_tilde_head_rel_err": w_err,
        "signs_exact": signs_exact,
        "gate_min_signed_cos": float(np.min(cos_s)),
        "gate_median_rel_err": float(np.median(gate_errs)),
        "gate_max_rel_err": float(np.max(gate_errs)),
        "D_pool_min_abs_cos": float(np.min(d_cos)),
        "outer_median_rel_err": float(np.median(outer_errs)),
        "outer_max_rel_err": float(np.max(outer_errs)),
        "b_tot_rel_err": b_err,
        "M_tot_attn_mod_I_rel_err": m_err,
        "unseen_Phi0_perp_func_rel_err": func_err,
        "unseen_first_order_logit_residual_rel_err": logit_resid_err,
    }


def run_phase1_multilayer_M3_control(model: Qwen25Model) -> dict:
    """Negative Control 1.3A: Phase 1 3rd-order BTD-2 unfolding SV_164 gap on identical FP32 Toy-Qwen2.5."""
    oracle = BlackBoxLogitsOracle(model)
    d = model.cfg.d
    M_tot = model.cfg.L * model.cfg.m
    sqrt_d = np.sqrt(float(d))
    W_rec, Q_H, R_H = extract_stage1_head_fp32(oracle, n_orth_frames=4, tau_head=1e7, seed=3030)
    rng = np.random.default_rng(3031)
    Q_dec, _ = np.linalg.qr(rng.standard_normal((d, d)))
    B5, V1_15, V2_20 = Q_dec[:, :5], Q_dec[:, 5:20], Q_dec[:, 20:40]
    pairs_20 = [(i, j) for i in range(20) for j in range(i + 1, 20)]
    row_pairs_15 = [(o, a) for o in range(15) for a in range(15) if o != a]
    bp0 = sqrt_d * B5[:, 0]
    signs3 = np.array([[a, b, c] for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.)])
    ws3 = signs3[:, 0] * signs3[:, 1] * signs3[:, 2]

    def build_M3_gap(taus, h_a, h_b):
        T_arr = np.empty((15, 190, 15), dtype=np.float64)
        for a in range(15):
            va = V1_15[:, a]
            pts_a, pts_b = [], []
            for i, j in pairs_20:
                vi, vj = V2_20[:, i], V2_20[:, j]
                for s_i in range(8):
                    st = signs3[s_i, 0] * va + signs3[s_i, 1] * vi + signs3[s_i, 2] * vj
                    pts_a.append(bp0 + h_a * st)
                    pts_b.append(bp0 + h_b * st)
            Ya = (eval_phi0_perp_batch_fp32(oracle, Q_H, R_H, np.array(pts_a), taus=taus) @ V1_15).reshape(190, 8, 15)
            Yb = (eval_phi0_perp_batch_fp32(oracle, Q_H, R_H, np.array(pts_b), taus=taus) @ V1_15).reshape(190, 8, 15)
            T_arr[a] = (
                (4.0 / 3.0) * np.tensordot(Ya, ws3, axes=([1], [0])) / (8.0 * h_a ** 3)
                - (1.0 / 3.0) * np.tensordot(Yb, ws3, axes=([1], [0])) / (8.0 * h_b ** 3)
            )
        M_mat = np.array([T_arr[a, :, o] for (o, a) in row_pairs_15])
        S = np.linalg.svd(M_mat, compute_uv=False)
        return float(S[2 * M_tot - 1] / max(S[2 * M_tot], 1e-30))

    gap_p1 = build_M3_gap((600.0, 1200.0, 2400.0), 7.5e-2, 1.5e-1)
    gap_mod = build_M3_gap((20.0, 40.0, 80.0), 1.5e-1, 3.0e-1)
    return {
        "phase1_M3_tau600_sv164_gap": gap_p1,
        "phase1_M3_mod_tau20_sv164_gap": gap_mod,
        "audit_ops": oracle.audit_ops,
    }


def run_random_init_polish_control(model: Qwen25Model, W_tilde_head: np.ndarray, Q_H: np.ndarray, R_H: np.ndarray) -> dict:
    """
    Negative Control 1.3B: Run the EXACT SAME 0th-order Phi_{0,perp} L-BFGS-B polish (600 black-box samples,
    maxiter=800) starting from RANDOM initialization (same scale) instead of our 2nd-order Hessian BTD-2
    algebraic recovery, proving algebraic initialization is strictly necessary to reach the global basin!
    """
    oracle = BlackBoxLogitsOracle(model)
    d, M = model.cfg.d, model.cfg.L * model.cfg.m
    rng = np.random.default_rng(4040)
    X_pol = unit_rms_rows(rng.standard_normal((600, d)))
    Y_pol = eval_phi0_perp_batch_fp32(oracle, Q_H, R_H, X_pol, taus=(12.0, 24.0, 48.0))

    G0 = rng.standard_normal((M, d)) * (0.8 / np.sqrt(d))
    U0 = rng.standard_normal((M, d)) * (0.7 / np.sqrt(d))
    D0 = rng.standard_normal((d, M)) * (0.7 / np.sqrt(model.cfg.m))
    M0 = rng.standard_normal((d, d)) * (0.5 / np.sqrt(d))
    b0 = rng.standard_normal(d) * 0.2

    Gp, Up, Dp, Mp, bp, stats = polish_pooled_swiglu_on_phi0(G0, U0, D0, M0, b0, X_pol, Y_pol, maxiter=800)
    rec_rand = {
        "W_tilde_head": W_tilde_head,
        "G_pool": Gp,
        "U_pool": Up,
        "D_pool": Dp,
        "M_tot_attn": Mp,
        "b_tot": bp,
    }
    ev = eval_multilayer_pooled(model, rec_rand, seed_ev=8888)
    return {"polish_stats": stats, "eval": ev, "audit_ops": oracle.audit_ops}


def run_exp13_multilayer_toy(seeds: List[int] = [2026, 2027, 2028]) -> dict:
    t0 = time.perf_counter()
    cfg = Qwen25Config(L=2, d=40, h_Q=4, h_KV=2, m=41, vocab_size=64, dtype=np.float32)
    seed_runs = []
    ctrl_m3 = None
    ctrl_rand = None

    for sd in seeds:
        ts = time.perf_counter()
        model = Qwen25Model.random_init(cfg, seed=sd, weight_scale=0.72, bias_scale=0.22, strict_audit=True)
        oracle = BlackBoxLogitsOracle(model)
        rec_alg, rec_pol, diag = extract_multilayer_pooled_swiglu_fp32(
            oracle,
            b_dim=11,
            k1=9,
            S_bp=420,
            taus_hess=(10.0, 20.0, 40.0),
            t_radii=(0.85, 1.70),
            alpha_lift=0.90,
            n_als_iters=120,
            do_phi0_polish=True,
            n_polish_samples=600,
            seed=sd + 100,
        )
        for rec in (rec_alg, rec_pol):
            assert_all_finite(
                rec["W_tilde_head"], rec["G_pool"], rec["U_pool"], rec["D_pool"], rec["M_tot_attn"], rec["b_tot"]
            )
        ev_alg = eval_multilayer_pooled(model, rec_alg, seed_ev=sd + 8000)
        ev_pol = eval_multilayer_pooled(model, rec_pol, seed_ev=sd + 8000)
        seed_runs.append({
            "seed": sd,
            "runtime_s": float(time.perf_counter() - ts),
            "diag": diag,
            "eval_pure_alg": ev_alg,
            "eval_post_phi0_polish": ev_pol,
        })
        if sd == seeds[0]:
            ctrl_m3 = run_phase1_multilayer_M3_control(model)
            Q_H, R_H = np.linalg.qr(rec_alg["W_tilde_head"], mode="reduced")
            ctrl_rand = run_random_init_polish_control(model, rec_alg["W_tilde_head"], Q_H, R_H)

    return {
        "config": {"L": cfg.L, "d": cfg.d, "h_Q": cfg.h_Q, "h_KV": cfg.h_KV, "r": cfg.r, "m": cfg.m, "M_tot": cfg.L * cfg.m, "vocab_size": cfg.vocab_size},
        "target_forward_dtype": "float32",
        "solver_dtype": "float64",
        "seeds": seed_runs,
        "summary": {
            "all_seeds_100pct_signs_pure_alg": all(r["eval_pure_alg"]["signs_exact"] == 82 for r in seed_runs),
            "all_seeds_100pct_signs_polished": all(r["eval_post_phi0_polish"]["signs_exact"] == 82 for r in seed_runs),
            "pure_alg_worst_gate_min_cos": min(r["eval_pure_alg"]["gate_min_signed_cos"] for r in seed_runs),
            "pure_alg_worst_D_min_cos": min(r["eval_pure_alg"]["D_pool_min_abs_cos"] for r in seed_runs),
            "pure_alg_worst_func_rel_err": max(r["eval_pure_alg"]["unseen_Phi0_perp_func_rel_err"] for r in seed_runs),
            "polished_worst_W_head_rel_err": max(r["eval_post_phi0_polish"]["W_tilde_head_rel_err"] for r in seed_runs),
            "polished_worst_gate_median_rel_err": max(r["eval_post_phi0_polish"]["gate_median_rel_err"] for r in seed_runs),
            "polished_worst_gate_max_rel_err": max(r["eval_post_phi0_polish"]["gate_max_rel_err"] for r in seed_runs),
            "polished_worst_outer_median_rel_err": max(r["eval_post_phi0_polish"]["outer_median_rel_err"] for r in seed_runs),
            "polished_worst_outer_max_rel_err": max(r["eval_post_phi0_polish"]["outer_max_rel_err"] for r in seed_runs),
            "polished_worst_b_tot_rel_err": max(r["eval_post_phi0_polish"]["b_tot_rel_err"] for r in seed_runs),
            "polished_worst_M_attn_rel_err": max(r["eval_post_phi0_polish"]["M_tot_attn_mod_I_rel_err"] for r in seed_runs),
            "polished_worst_func_rel_err": max(r["eval_post_phi0_polish"]["unseen_Phi0_perp_func_rel_err"] for r in seed_runs),
            "polished_worst_logit_resid_rel_err": max(r["eval_post_phi0_polish"]["unseen_first_order_logit_residual_rel_err"] for r in seed_runs),
        },
        "negative_control_13A_phase1_M3_seed2026": ctrl_m3,
        "negative_control_13B_random_init_polish_seed2026": ctrl_rand,
        "runtime_s": float(time.perf_counter() - t0),
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 88)
    print("Track 1C (Qwen2.5) — Iteration 1 Frozen Verification Suite (FP32 Target / FP64 Solver)")
    print("=" * 88, flush=True)

    print("\n[Exp 1.0] Running Strict Runtime Dtype Audit Self-Test & Batch-Invariance Check...", flush=True)
    res10 = run_exp10_dtype_audit()
    print(f"  PASS | pos_ops={res10['positive_fp32_audit_ops']}, neg_fp64_arr={res10['negative_fp64_array_caught']}, "
          f"neg_py_scalar={res10['negative_py_float_scalar_caught']}, "
          f"batch_diff(n1/n3)={res10['batch_invariance_n1_max_abs_diff']:.2e}/{res10['batch_invariance_n3_max_abs_diff']:.2e}", flush=True)

    print("\n[Exp 1.1] Stage 1 Full-Width (d=896, m=4864 [5.43x], L=2, |V|=2048) x 3 seeds + Phase 1 Control...", flush=True)
    res11 = run_exp11_stage1_full_width()
    for r in res11["seeds"]:
        print(f"  Seed {r['seed']} ({r['runtime_s']:.1f}s) | W_head={r['W_tilde_head_rel_err_new']:.2e} (P1: {r['phase1_ctrl_W_head_1pt_rel_err']:.2e}) | "
              f"Phi0_med={r['Phi0_perp_median_rel_err_new']:.2e} (P1: {r['phase1_ctrl_Phi0_perp_median_rel_err']:.2e}, {r['improvement_factor_phi0']:.0f}x gain)", flush=True)

    print("\n[Exp 1.2] Single-Layer Exact 5.43x Overcomplete SwiGLU (Pure Algebraic) x 3 seeds + Phase 1 Controls...", flush=True)
    res12 = run_exp12_single_layer()
    for r in res12["exp12A_d21_m114_full_space_pure_alg"]["seeds"]:
        ev = r["eval"]; dg = r["diag"]
        print(f"  1.2A (d=21,m=114) Seed {r['seed']} ({r['runtime_s']:.1f}s, q={dg['queries_total']}) | "
              f"signs={ev['signs_exact']}/114 | gate(med/max)={ev['gate_median_rel_err']:.2e}/{ev['gate_max_rel_err']:.2e} | "
              f"outer_med={ev['outer_median_rel_err']:.2e} | func={ev['unseen_func_rel_err_vs_fp64_exact']:.2e}", flush=True)
    ca = res12["exp12A_d21_m114_full_space_pure_alg"]["negative_controls_seed707"]
    print(f"  1.2A Controls (seed 707) | FD err: D2_new={ca['fd_d2_new_rich2_rel_err']:.2e} vs D3_P1={ca['fd_d3_phase1_h0012_rel_err']:.2e} "
          f"(tuned {ca['fd_d3_tuned_h010_rel_err']:.2e}) vs D4_P1={ca['fd_d4_phase1_h0012_rel_err']:.2e} (tuned {ca['fd_d4_tuned_h020_rel_err']:.2e}) | "
          f"P1 c3/c5 Vandermonde (even w/ EXACT dirs): neg_lam2={ca['phase1_c3c5_vandermonde_even_with_exact_dirs']['num_negative_lam2_out_of_m']}/114, "
          f"lam_med_err={ca['phase1_c3c5_vandermonde_even_with_exact_dirs']['lam_median_rel_err']:.2e}", flush=True)
    for r in res12["exp12B_d28_m152_subspace_k25_zero_lift_queries_pure_alg"]["seeds"]:
        ev = r["eval"]; dg = r["diag"]
        print(f"  1.2B (d=28,m=152,k=25->28,q_lift=0) Seed {r['seed']} ({r['runtime_s']:.1f}s, q={dg['queries_total']}) | "
              f"signs={ev['signs_exact']}/152 | gate(med/max)={ev['gate_median_rel_err']:.2e}/{ev['gate_max_rel_err']:.2e} | "
              f"outer_med={ev['outer_median_rel_err']:.2e} | func={ev['unseen_func_rel_err_vs_fp64_exact']:.2e}", flush=True)

    print("\n[Exp 1.3] Multi-Layer Full-Vocab Native FP32 Logits Toy-Qwen2.5 (L=2, d=40, M=82) x 3 seeds + Controls...", flush=True)
    res13 = run_exp13_multilayer_toy()
    for r in res13["seeds"]:
        ea = r["eval_pure_alg"]; ep = r["eval_post_phi0_polish"]; dg = r["diag"]
        print(f"  Seed {r['seed']} ({r['runtime_s']:.1f}s, q={dg['queries_total']}, sv_row={dg['sv_2M_row_gap']:.2f}, sv_col={dg['sv_2M_col_gap']:.2f})", flush=True)
        print(f"    PURE ALG : W={ea['W_tilde_head_rel_err']:.2e} | signs={ea['signs_exact']}/82 (min_cos={ea['gate_min_signed_cos']:.4f}, D_min_cos={ea['D_pool_min_abs_cos']:.4f}) | "
              f"gate_med={ea['gate_median_rel_err']:.2e} | outer_med={ea['outer_median_rel_err']:.2e} | func={ea['unseen_Phi0_perp_func_rel_err']:.2e}", flush=True)
        print(f"    +POLISH  : W={ep['W_tilde_head_rel_err']:.2e} | signs={ep['signs_exact']}/82 (min_cos={ep['gate_min_signed_cos']:.6f}) | "
              f"gate(med/max)={ep['gate_median_rel_err']:.2e}/{ep['gate_max_rel_err']:.2e} | outer(med/max)={ep['outer_median_rel_err']:.2e}/{ep['outer_max_rel_err']:.2e} | "
              f"b={ep['b_tot_rel_err']:.2e} | M_attn={ep['M_tot_attn_mod_I_rel_err']:.2e} | func={ep['unseen_Phi0_perp_func_rel_err']:.2e} | logit_res={ep['unseen_first_order_logit_residual_rel_err']:.2e}", flush=True)
    c13a = res13["negative_control_13A_phase1_M3_seed2026"]
    c13b = res13["negative_control_13B_random_init_polish_seed2026"]["eval"]
    print(f"  1.3A Control (Phase 1 M3 on FP32 Toy) : SV_164 gap = {c13a['phase1_M3_tau600_sv164_gap']:.3f} (tau=600) / {c13a['phase1_M3_mod_tau20_sv164_gap']:.3f} (tau=20)", flush=True)
    print(f"  1.3B Control (Random-Init L-BFGS-B)   : signs={c13b['signs_exact']}/82 | gate_med={c13b['gate_median_rel_err']:.2e} | func={c13b['unseen_Phi0_perp_func_rel_err']:.2e}", flush=True)

    peak_mb = get_peak_rss_mb()
    tot_s = float(time.perf_counter() - t_all)

    # Compute total strictly audited FP32 operations across the entire suite
    total_audit_ops = (
        res10["positive_fp32_audit_ops"]
        + sum(r["audit_ops_new"] for r in res11["seeds"])
        + sum(r["diag"]["audit_ops"] for r in res12["exp12A_d21_m114_full_space_pure_alg"]["seeds"])
        + sum(r["diag"]["audit_ops"] for r in res12["exp12B_d28_m152_subspace_k25_zero_lift_queries_pure_alg"]["seeds"])
        + sum(r["diag"]["audit_ops"] for r in res13["seeds"])
    )

    # Programmatic L2 acceptance check against TRACK_SPEC.md criteria
    l2_checks = {
        "dtype_audit_passed": bool(res10["negative_fp64_array_caught"] and res10["negative_py_float_scalar_caught"]),
        "no_forbidden_hp_libs": len(res10["forbidden_hp_modules_loaded"]) == 0,
        "exp11_stage1_d896_W_head_le_1e-6": res11["summary"]["W_tilde_head_worst_rel_err"] <= 1e-6,
        "exp11_stage1_d896_Phi0_le_1e-3": res11["summary"]["Phi0_perp_worst_median_rel_err"] <= 1e-3,
        "exp12A_d21_m114_all_100pct_signs_and_le_1e-2": (
            res12["exp12A_d21_m114_full_space_pure_alg"]["summary"]["all_seeds_100pct_signs"]
            and res12["exp12A_d21_m114_full_space_pure_alg"]["summary"]["worst_func_rel_err_vs_fp64"] <= 1e-2
            and res12["exp12A_d21_m114_full_space_pure_alg"]["summary"]["worst_gate_max_rel_err"] <= 1e-2
            and res12["exp12A_d21_m114_full_space_pure_alg"]["summary"]["worst_outer_median_rel_err"] <= 1e-2
        ),
        "exp12B_d28_m152_subspace_all_100pct_signs_zero_lift_q_and_le_1e-2": (
            res12["exp12B_d28_m152_subspace_k25_zero_lift_queries_pure_alg"]["summary"]["all_seeds_100pct_signs"]
            and res12["exp12B_d28_m152_subspace_k25_zero_lift_queries_pure_alg"]["summary"]["all_seeds_zero_lifting_queries"]
            and res12["exp12B_d28_m152_subspace_k25_zero_lift_queries_pure_alg"]["summary"]["worst_func_rel_err_vs_fp64"] <= 1e-2
            and res12["exp12B_d28_m152_subspace_k25_zero_lift_queries_pure_alg"]["summary"]["worst_gate_max_rel_err"] <= 1e-2
        ),
        "exp13_multilayer_L2_d40_M82_all_100pct_signs_and_polished_le_1e-3": (
            res13["summary"]["all_seeds_100pct_signs_pure_alg"]
            and res13["summary"]["all_seeds_100pct_signs_polished"]
            and res13["summary"]["polished_worst_func_rel_err"] <= 1e-3
            and res13["summary"]["polished_worst_gate_max_rel_err"] <= 1e-3
            and res13["summary"]["polished_worst_outer_max_rel_err"] <= 1e-3
        ),
    }

    payload = {
        "metadata": {
            "track": "1C_Qwen2.5",
            "iteration": "iter_01_fp32_stage1_and_hessian_btd2_swiglu",
            "target_milestone": "L2",
            "precision_separated": {
                "target_forward": "IEEE-754 float32 (strict runtime audited)",
                "attack_solver": "IEEE-754 float64 (standard numpy/scipy; zero >64-bit arithmetic)",
            },
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "total_runtime_s": tot_s,
            "peak_rss_mb": peak_mb,
            "total_audited_fp32_ops": int(total_audit_ops),
        },
        "l2_acceptance_checks": l2_checks,
        "exp10_dtype_audit": res10,
        "exp11_stage1_full_width_d896": res11,
        "exp12_single_layer_543x_swiglu": res12,
        "exp13_multilayer_toy_qwen25_full_logits": res13,
    }

    out_path = THIS_DIR / "iter01_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 88)
    print(f"ALL L2 CHECKS PASSED: {all(l2_checks.values())} | Checks: {l2_checks}")
    print(f"Total Runtime: {tot_s:.1f}s | Peak RSS: {peak_mb:.1f} MiB | Total Audited FP32 Ops: {total_audit_ops:,}")
    print(f"Saved JSON log to: {out_path}")
    print("=" * 88, flush=True)
    assert all(l2_checks.values()), f"One or more L2 checks failed: {l2_checks}"


if __name__ == "__main__":
    main()
