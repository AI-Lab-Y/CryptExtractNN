"""Controlled Pure-FP64 Failure Contrasts for L3 Stage 4 (T_x / Order) and Final LN.

Isolates two low-precision failure modes directly in pure IEEE-754 float64:
  1. Phase-1 large-scale doubling T_x extrapolation (eta0=8192, points=6, alpha=2)
     vs our finite-scale high-ratio T_x (eta0=128, points=6, alpha=8), both on
     standalone T_x accuracy and when plugged into Stage 4 order/bias recovery
     (even when given clean Stage 1-3 parameters, before Stage 5 bias refinement).
  2. Exact naive Final-LN C_eps inversion:
       P X_L = u * sqrt(eps / (1 - ||u||_2^2 / d))
     evaluated both at the same (eta0=512, points=5) stencil AND across a full
     Pareto sweep over points in {3, 4, 5}, eta0 in {4, 8, ..., 512} (using both
     recovered Stage-0 and exact ground-truth (gamma_f, beta_f)), contrasted against
     our direct tangent-projected G0^perp oracle.

Strictly IEEE-754 float64. Zero Ground-Truth Leakage during solver calls.
"""

from __future__ import annotations

import math

import numpy as np

from attention_fp64 import recover_attention_fp64
from ffn_fp64 import recover_ffn_fp64
from final_ln_fp64 import FinalLNTangentOracle, recover_final_ln_fp64
from oracle_fp64 import (
    BlackBoxOracle,
    PythiaConfig,
    RadialOracle,
    _vandermonde_w0,
    export_recovered_layers,
    generate_pythia_target,
    helmert_basis_fp64,
    verify_end_to_end,
)
from order_fp64 import OrderRecoveryError, recover_order_fp64, recover_signs_fp64


def analytic_tx_ground_truth_fp64(config: PythiaConfig, layers: list[dict],
                                  basis: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Exact analytic first-source asymptotic field T_x(x, y) for diagnostic error measurement ONLY."""
    d, p = basis.shape
    r = config.head_dim
    inv_sr = 1.0 / math.sqrt(r)
    B = X.shape[0]
    from oracle_fp64 import gelu_fp64
    from order_fp64 import _inverse_rotation_fp64

    Rinv = _inverse_rotation_fp64(r, config.angles)
    I_p = np.eye(p, dtype=np.float64)
    Jx = I_p[None, :, :] - np.einsum("ki,kj->kij", X, X) / float(d)

    prefix = np.zeros((B, p), dtype=np.float64)
    total = np.zeros((B, d), dtype=np.float64)

    for ly in layers:
        ag, ab = ly["attention_norm"]["gamma"], ly["attention_norm"]["beta"]
        fg, fb = ly["ffn_norm"]["gamma"], ly["ffn_norm"]["beta"]

        for h in ly["heads"]:
            Q = (h["Q"] * ag) @ basis
            K = (h["K"] * ag) @ basis
            V = (h["V"] * ag) @ basis
            O = h["O"]
            M = O @ V
            bq = h["Q"] @ ab + h["bq"]
            bk = h["K"] @ ab + h["bk"]

            qy = Y @ Q.T + bq[None, :]
            kx = X @ K.T + bk[None, :]
            ky = Y @ K.T + bk[None, :]
            rkx = kx @ Rinv.T
            logits = np.sum(qy * (rkx - ky), axis=1) * inv_sr
            pi = 1.0 / (1.0 + np.exp(-logits))
            alpha = pi * (1.0 - pi)
            g = (qy @ (Rinv @ K)) * inv_sr
            M_diff = (X - Y) @ M.T
            dx = np.einsum("kpq,kq->kp", Jx, prefix)
            total += pi[:, None] * (dx @ M.T) + (alpha * np.sum(g * dx, axis=1))[:, None] * M_diff

        layer_out = np.broadcast_to((ly["attention_bias"] + ly["ffn_bias"])[None, :], (B, d)).copy()
        for h in ly["heads"]:
            V = (h["V"] * ag) @ basis
            bv_eff = h["V"] @ ab + h["bv"]
            layer_out += (X @ V.T + bv_eff[None, :]) @ h["O"].T
        for u in ly["units"]:
            w_eff = (u["w"] * fg) @ basis
            b_eff = float(u["w"] @ fb + u["b"])
            layer_out += np.outer(gelu_fp64(X @ w_eff + b_eff), u["a"])
        prefix += (layer_out - layer_out.mean(axis=1, keepdims=True)) @ basis

    return total


def contrast_phase1_tx_and_order_fp64(seed: int = 143) -> dict:
    """Compare Phase-1 large-scale doubling T_x vs our finite-scale high-ratio T_x in pure FP64."""
    cfg = PythiaConfig(d=20, layers=6, heads_per_layer=2, units_per_layer=20, head_dim=10, angles=(1.0,))
    layers, _ = generate_pythia_target(cfg, seed)
    basis = helmert_basis_fp64(cfg.d)
    rng = np.random.default_rng(9001 + seed)
    X = rng.normal(size=(32, cfg.p)).astype(np.float64)
    X *= math.sqrt(cfg.d) / np.linalg.norm(X, axis=1, keepdims=True)
    Y = rng.normal(size=(32, cfg.p)).astype(np.float64)
    Y *= math.sqrt(cfg.d) / np.linalg.norm(Y, axis=1, keepdims=True)
    tx_true = analytic_tx_ground_truth_fp64(cfg, layers, basis, X, Y)

    stencils = [
        ("phase1_depth6_dbl_eta8192_pts6_a2", 8192.0, 6, 2.0),
        ("phase1_dbl_eta1024_pts6_a2", 1024.0, 6, 2.0),
        ("ours_highratio_eta128_pts6_a8", 128.0, 6, 8.0),
    ]
    tx_metrics = {}
    for name, eta0, pts, alpha in stencils:
        o = BlackBoxOracle(cfg, layers, None)
        rad = RadialOracle(o, basis, eta0_tx=eta0, points_tx=pts, alpha_tx=alpha)
        tx_est = rad.tx_batch(X, Y)
        rel = float(np.linalg.norm(tx_est - tx_true) / np.linalg.norm(tx_true))
        max_abs = float(np.max(np.abs(tx_est - tx_true)))
        tx_metrics[name] = {
            "eta0": eta0, "points": pts, "alpha": alpha,
            "tx_rel_error": rel, "tx_max_abs_error": max_abs,
        }

    # Plug Phase-1's (8192, 6, alpha=2) T_x directly into Stage 4 EVEN WITH clean Stage 1-3 inputs
    oracle_clean = BlackBoxOracle(cfg, layers, None)
    rad_clean = RadialOracle(oracle_clean, basis)
    heads, _ = recover_attention_fp64(rad_clean, cfg.d, cfg.p, cfg.head_count, cfg.head_dim, cfg.angles, seed=432)
    units, _, _ = recover_ffn_fp64(rad_clean, cfg.d, cfg.p, cfg.unit_count, seed=433)
    signed_units, total_const, _ = recover_signs_fp64(rad_clean, heads, units, cfg.d, cfg.p, seed=434)

    o_p1 = BlackBoxOracle(cfg, layers, None)
    rad_p1_tx = RadialOracle(o_p1, basis, eta0_tx=8192.0, points_tx=6, alpha_tx=2.0)
    try:
        rec_p1, info_p1 = recover_order_fp64(rad_p1_tx, heads, signed_units, total_const, basis, cfg.angles, seed=435)
        ver_p1 = verify_end_to_end(cfg, layers, export_recovered_layers(rec_p1, basis))
        p1_stage4 = {
            "order_succeeded": True,
            "verify_pass": ver_p1["pass"],
            "held_out_48_passed": ver_p1["held_out_48_passed"],
            "max_abs_output_error_48": ver_p1["max_abs_output_error_48"],
            "max_abs_effective_parameter_error": ver_p1["max_abs_effective_parameter_error"],
            "distance_to_boolean": info_p1["rounds"][-1]["distance_to_boolean"],
            "constant_relative_residual": info_p1["constant_relative_residual"],
        }
    except OrderRecoveryError as exc:
        p1_stage4 = {
            "order_succeeded": False,
            "verify_pass": False,
            "error": str(exc),
            "last_round": exc.info.get("rounds", [{}])[-1] if isinstance(exc.info, dict) else {},
        }

    o_ours = BlackBoxOracle(cfg, layers, None)
    rad_ours_tx = RadialOracle(o_ours, basis, eta0_tx=128.0, points_tx=6, alpha_tx=8.0)
    rec_ours, info_ours = recover_order_fp64(rad_ours_tx, heads, signed_units, total_const, basis, cfg.angles, seed=435)
    ver_ours = verify_end_to_end(cfg, layers, export_recovered_layers(rec_ours, basis))
    ours_stage4 = {
        "order_succeeded": True,
        "verify_pass": ver_ours["pass"],
        "held_out_48_passed": ver_ours["held_out_48_passed"],
        "max_abs_output_error_48": ver_ours["max_abs_output_error_48"],
        "max_abs_effective_parameter_error": ver_ours["max_abs_effective_parameter_error"],
        "distance_to_boolean": info_ours["rounds"][-1]["distance_to_boolean"],
        "constant_relative_residual": info_ours["constant_relative_residual"],
    }

    return {
        "seed": seed,
        "tx_stencil_comparison": tx_metrics,
        "stage4_with_phase1_tx_8192_a2": p1_stage4,
        "stage4_with_ours_tx_128_a8": ours_stage4,
    }


def _eval_naive_ceps_inversion(
    o_fln: BlackBoxOracle,
    basis: np.ndarray,
    Z: np.ndarray,
    full: np.ndarray,
    g0_ref_c: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    d: int,
    eps: float,
    eta0: float,
    points: int,
) -> dict:
    """Exact naive C_eps inversion:
         u = (Y_fln - beta) / gamma = P X_L / sqrt(||P X_L||^2 / d + eps)
         => 1 - ||u||^2 / d = eps / (||P X_L||^2 / d + eps)
         => P X_L = u * sqrt(eps / (1 - ||u||^2 / d)).
    """
    weights = _vandermonde_w0(points)
    etas = np.array([eta0 * (2.0 ** i) for i in range(points)], dtype=np.float64)
    g0_naive = np.zeros_like(Z, dtype=np.float64)
    invalid_denom_count = 0
    for eta, w in zip(etas, weights):
        raw_out = o_fln.forward_batch((eta * full)[:, None, :])[:, 0, :]
        u_d = (raw_out - beta[None, :]) / gamma[None, :]
        u_p = u_d @ basis
        denom = 1.0 - np.sum(u_p * u_p, axis=1) / float(d)
        bad = denom <= 0.0
        invalid_denom_count += int(np.sum(bad))
        safe_denom = np.where(bad, np.nan, denom)
        scale_est = np.sqrt(eps / safe_denom)
        x_est = u_p * scale_est[:, None]
        g0_naive += w * (x_est - eta * Z)

    finite_mask = np.all(np.isfinite(g0_naive), axis=1)
    if int(np.sum(finite_mask)) > 0:
        rel = float(
            np.linalg.norm(g0_naive[finite_mask] - g0_ref_c[finite_mask])
            / np.linalg.norm(g0_ref_c[finite_mask])
        )
    else:
        rel = float("inf")
    return {
        "eta0": float(eta0),
        "points": int(points),
        "invalid_denom_count": int(invalid_denom_count),
        "total_evals": int(Z.shape[0] * points),
        "finite_samples": int(np.sum(finite_mask)),
        "g0_rel_error": rel,
    }


def contrast_final_ln_naive_vs_tangent_fp64(seed: int = 143) -> dict:
    """Demonstrate the exact eta^3/eps FP64 cancellation barrier of naive Final-LN
    C_eps inversion (both same-stencil eta0=512 and optimal small-eta0 Pareto floor,
    with both recovered Stage-0 and exact GT (gamma_f, beta_f)) vs direct tangent G0^perp.
    """
    cfg_fln = PythiaConfig(d=20, layers=6, heads_per_layer=2, units_per_layer=20, head_dim=10,
                           angles=(1.0,), use_final_ln=True)
    cfg_raw = PythiaConfig(d=20, layers=6, heads_per_layer=2, units_per_layer=20, head_dim=10,
                           angles=(1.0,), use_final_ln=False)
    layers, target_fn = generate_pythia_target(cfg_fln, seed)
    basis = helmert_basis_fp64(cfg_fln.d)
    d, p, eps = cfg_fln.d, cfg_fln.p, cfg_fln.epsilon

    o_fln = BlackBoxOracle(cfg_fln, layers, target_fn)
    rec_fn, _ = recover_final_ln_fp64(o_fln, basis, seed=431)
    fln_oracle = FinalLNTangentOracle(o_fln, basis, rec_fn)

    o_raw = BlackBoxOracle(cfg_raw, layers, None)
    rad_raw = RadialOracle(o_raw, basis)

    rng = np.random.default_rng(7700 + seed)
    Z = rng.normal(size=(24, p)).astype(np.float64)
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    full = Z @ basis.T

    g0_ref_c = rad_raw.g0_batch(Z[:, None, :])[:, 0, :] @ basis
    g0_ref_perp = g0_ref_c - (np.sum(g0_ref_c * Z, axis=1, keepdims=True) / float(d)) * Z

    # Direct tangent-projected G0^perp (eta0=512, points=5)
    g0_tan = fln_oracle.g0_batch(Z[:, None, :])[:, 0, :]
    tan_rel = float(np.linalg.norm(g0_tan - g0_ref_perp) / np.linalg.norm(g0_ref_perp))

    # Same-stencil (eta0=512, points=5) exact naive C_eps inversion
    same_rec = _eval_naive_ceps_inversion(
        o_fln, basis, Z, full, g0_ref_c, rec_fn["gamma"], rec_fn["beta"], d, eps, 512.0, 5
    )
    same_gt = _eval_naive_ceps_inversion(
        o_fln, basis, Z, full, g0_ref_c, target_fn["gamma"], target_fn["beta"], d, eps, 512.0, 5
    )

    # Full Pareto sweep over pts in (3, 4, 5), eta0 in (4, 8, 16, 32, 64, 128, 256, 512)
    best_rec = None
    best_gt = None
    scaling_pts5_rec = []
    for pts in (3, 4, 5):
        for eta0 in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0):
            r_rec = _eval_naive_ceps_inversion(
                o_fln, basis, Z, full, g0_ref_c, rec_fn["gamma"], rec_fn["beta"], d, eps, eta0, pts
            )
            r_gt = _eval_naive_ceps_inversion(
                o_fln, basis, Z, full, g0_ref_c, target_fn["gamma"], target_fn["beta"], d, eps, eta0, pts
            )
            if pts == 5 and eta0 >= 16.0:
                scaling_pts5_rec.append({"eta0": eta0, "g0_rel_error": r_rec["g0_rel_error"]})
            if best_rec is None or r_rec["g0_rel_error"] < best_rec["g0_rel_error"]:
                best_rec = r_rec
            if best_gt is None or r_gt["g0_rel_error"] < best_gt["g0_rel_error"]:
                best_gt = r_gt

    return {
        "seed": seed,
        "stage0_gamma_max_abs_err": float(np.max(np.abs(rec_fn["gamma"] - target_fn["gamma"]))),
        "stage0_beta_max_abs_err": float(np.max(np.abs(rec_fn["beta"] - target_fn["beta"]))),
        "tangent_g0_perp_rel_error": tan_rel,
        "naive_same_stencil_512_pts5_recovered_fn": same_rec,
        "naive_same_stencil_512_pts5_oracle_gt_fn": same_gt,
        "naive_pareto_best_recovered_fn": best_rec,
        "naive_pareto_best_oracle_gt_fn": best_gt,
        "naive_pts5_cubic_scaling_recovered_fn": scaling_pts5_rec,
    }
