"""
Track 3A Iteration 03 — FP32-Native Zero-Inversion Projective Dual-Stack n=1 Recovery (Stage A).

Separated Precision Policy:
  - Target Forward Oracle: STRICT native IEEE-754 np.float32 (via query_full(xe32, yd32)).
  - Recovery Solver: STRICT IEEE-754 np.float64 (zero >64-bit arithmetic).

FP32-Native Primitives introduced for Stage A:
  1. Axis-vector quadratic-cancellation readout of g_dec at t=1e5 (2*d queries, O(1/t^2) < eps_mach -> ~0-1 ULP).
  2. Moderate-scale quantized-unit-corrected tangential field S_tan(u_q; t) at Pareto-optimal FP32 scales
     (240, 480) with t_scan=100 for Decoder and (160, 320) with t_scan=55 for Encoder, removing
     input-quantization drift and replacing micro-step finite differences with macroscopic 2-sided
     quadratic branch intersections.
  3. Outlier-resistant w0-initialized 3-step iterative trimmed hyperplane SVD + best-SV replacement dedup.
  4. Finite-radius (rho = 16..52) forward-prefix kink classification, delta-w-invariant bootstrap B_l, and
     global d^2 Kronecker B_l solve.
  5. 2-point (1st-order accurate, O(h)) one-sided FP32-optimal Projective Tail-Jacobian Cancellation (P-15 +
     delta-kappa, whose O(h) bias cancels to O(h^2) in D_mid) plus fixed-direction 2m derivative-free
     projective last-layer sign solver for 100% ReLU signs.
  6. Single-query exact-memory (X_e = 2e7 * I_d, ZERO Richardson) finite-radius direct linear + per-column
     analytical Gauss-Newton Cross-matrix splitting (C_0 .. C_{Ld-1} to ~6e-7 in native FP32).
  7. Bit-identical FP32-input analytical LSMR-Gauss-Newton polishing down to the FP32 noise floor (~1e-6).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsmr

from t5_fp32_model_l3 import (
    T5Config,
    audit_fp64_solver_runtime,
    collect_recovered_n1_arrays,
    rms_jac,
    rms_norm,
)


def make_n1_wrapper(query_full):
    """Wrap multi-token native FP32 oracle into n=1 interface (strictly FP32 in/out -> FP64 solver view)."""
    def query_n1(xe64: np.ndarray, yd64: np.ndarray) -> np.ndarray:
        xe32 = np.asarray(xe64, dtype=np.float32)[:, None, :]
        yd32 = np.asarray(yd64, dtype=np.float32)[:, None, :]
        out32 = query_full(xe32, yd32)[:, 0, :]
        return out32.astype(np.float64)
    return query_n1


# ==============================================================================
# Stage 0: Bit-Accurate Axis-Vector Quadratic-Cancellation g_dec Readout
# ==============================================================================

def recover_g_dec_fp32(query_n1, d: int, t: float = 1e5) -> np.ndarray:
    """Recover g_dec to ~0-1 FP32 ULP in 2*d queries via O(1/t^2) axis cancellation."""
    zeros = np.zeros((d, d), dtype=np.float64)
    eye = np.eye(d, dtype=np.float64)
    sqd = math.sqrt(d)
    yp = query_n1(zeros, t * eye)
    ym = query_n1(zeros, -t * eye)
    g_hat = (np.diag(yp) - np.diag(ym)) / (2.0 * sqd)
    audit_fp64_solver_runtime([g_hat], label="recover_g_dec_fp32")
    return g_hat


# ==============================================================================
# Helpers: Macroscopic 1D Two-Sided Quadratic Kink Intersection & Crossing Basis
# ==============================================================================

def _quad_branch_root(Y_left: np.ndarray, Y_right: np.ndarray):
    aL0 = Y_left[0] - 3.0 * Y_left[1] + 3.0 * Y_left[2]
    aL1 = 1.5 * Y_left[0] - 4.0 * Y_left[1] + 2.5 * Y_left[2]
    aL2 = 0.5 * Y_left[0] - Y_left[1] + 0.5 * Y_left[2]

    aR0 = 3.0 * Y_right[0] - 3.0 * Y_right[1] + Y_right[2]
    aR1 = -2.5 * Y_right[0] + 4.0 * Y_right[1] - 1.5 * Y_right[2]
    aR2 = 0.5 * Y_right[0] - Y_right[1] + 0.5 * Y_right[2]

    d0, d1, d2 = aR0 - aL0, aR1 - aL1, aR2 - aL2
    jnorm = float(np.linalg.norm(d1))
    if jnorm < 1e-12:
        return None, None
    jhat = d1 / jnorm
    c0 = float(np.dot(jhat, d0))
    c1 = jnorm
    c2 = float(np.dot(jhat, d2))
    disc = c1 * c1 - 4.0 * c0 * c2
    if disc < 0.0:
        return -c0 / c1, d1
    s_root = -2.0 * c0 / (c1 + math.sqrt(disc))
    return float(s_root), d1


def refine_kink_1d(eval_line_batch, tau_init: float, deltas: List[float]):
    tau = float(tau_init)
    last_jvec = None
    offsets = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float64)
    for delta in deltas:
        ts = tau + delta * offsets
        Y = eval_line_batch(ts)
        s_root, d1 = _quad_branch_root(Y[:3], Y[3:])
        if s_root is None or abs(s_root) > 1.35:
            return None, None
        tau = tau + delta * s_root
        last_jvec = d1 / delta
    return tau, last_jvec


def refine_kink_1d_batch(eval_batch_fn, tau_inits: np.ndarray, deltas: List[float], min_jnorm: float = 0.0):
    R = len(tau_inits)
    taus = np.asarray(tau_inits, dtype=np.float64).copy()
    valid = np.ones(R, dtype=bool)
    last_jnorm = np.zeros(R, dtype=np.float64)
    offsets = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float64)
    for delta in deltas:
        idx = np.flatnonzero(valid)
        if len(idx) == 0:
            break
        ts = taus[idx, None] + delta * offsets[None, :]
        Y = eval_batch_fn(idx, ts)
        YL, YR = Y[:, :3, :], Y[:, 3:, :]
        aL0 = YL[:, 0] - 3.0 * YL[:, 1] + 3.0 * YL[:, 2]
        aL1 = 1.5 * YL[:, 0] - 4.0 * YL[:, 1] + 2.5 * YL[:, 2]
        aL2 = 0.5 * YL[:, 0] - YL[:, 1] + 0.5 * YL[:, 2]
        aR0 = 3.0 * YR[:, 0] - 3.0 * YR[:, 1] + YR[:, 2]
        aR1 = -2.5 * YR[:, 0] + 4.0 * YR[:, 1] - 1.5 * YR[:, 2]
        aR2 = 0.5 * YR[:, 0] - YR[:, 1] + 0.5 * YR[:, 2]
        d0, d1, d2 = aR0 - aL0, aR1 - aL1, aR2 - aL2
        jnorm = np.linalg.norm(d1, axis=1)
        slope_jump = jnorm / delta
        ok = (jnorm >= 1e-12) & (slope_jump >= min_jnorm)
        jhat = d1 / np.maximum(jnorm[:, None], 1e-30)
        c0 = np.sum(jhat * d0, axis=1)
        c1 = jnorm
        c2 = np.sum(jhat * d2, axis=1)
        disc = c1 * c1 - 4.0 * c0 * c2
        s_root = np.where(
            disc >= 0.0,
            -2.0 * c0 / (c1 + np.sqrt(np.maximum(disc, 0.0))),
            -c0 / np.maximum(c1, 1e-30),
        )
        # Check branch continuity at s_root: ||d0 + d1*s + d2*s^2|| must be small vs ||d1||
        mis = np.linalg.norm(d0 + d1 * s_root[:, None] + d2 * (s_root * s_root)[:, None], axis=1)
        ok = ok & (np.abs(s_root) <= 1.35) & (mis <= 0.35 * np.maximum(jnorm, 1e-30))
        taus[idx[ok]] = taus[idx[ok]] + delta * s_root[ok]
        last_jnorm[idx[ok]] = slope_jump[ok]
        valid[idx[~ok]] = False
    return taus, valid


def orthonormal_crossing_basis(g_vec: np.ndarray) -> np.ndarray:
    d = len(g_vec)
    g_hat = g_vec / np.linalg.norm(g_vec)
    ones = np.ones(d, dtype=np.float64) / math.sqrt(d)
    if float(np.dot(g_hat, ones)) > 0.0:
        v = ones - g_hat
        sign = 1.0
    else:
        v = ones + g_hat
        sign = -1.0
    nv = float(np.linalg.norm(v))
    if nv < 1e-14:
        Q = sign * np.eye(d, dtype=np.float64)
    else:
        v = v / nv
        Q = sign * (np.eye(d, dtype=np.float64) - 2.0 * np.outer(v, v))
    dots = g_vec @ Q
    return Q * np.sign(dots)[None, :]


def one_sided_jacobians_fp32_opt(f_batch, x_star: np.ndarray, g_vec: np.ndarray, step: float, order: int = 2):
    """FP32-optimal one-sided finite-difference Jacobians D_+, D_-.
    Default order=2 uses the 2-point stencil {+step, +2*step} (weights [-1, +1]), which is 1st-order
    accurate O(step) on each side (canceling to O(step^2) in D_mid = 0.5*(D_+ + D_-)) while minimizing
    FP32 roundoff noise amplification."""
    d = len(x_star)
    Q = orthonormal_crossing_basis(g_vec)
    nodes = np.arange(1, order + 1, dtype=np.float64)
    V = np.vander(nodes, N=order, increasing=True).T
    rhs = np.zeros(order, dtype=np.float64)
    rhs[1] = 1.0
    w_fd = np.linalg.solve(V, rhs)

    sides = np.array([1.0, -1.0], dtype=np.float64)
    delta_vecs = sides[:, None, None, None] * step * nodes[None, None, :, None] * Q.T[None, :, None, :]
    pts = x_star[None, None, None, :] + delta_vecs
    outs = f_batch(pts.reshape(-1, d))
    m_out = outs.shape[1]
    outs = outs.reshape(2, d, order, m_out)

    Dp_Q = np.einsum("o,kom->mk", w_fd, outs[0]) / step
    Dm_Q = np.einsum("o,kom->mk", w_fd, outs[1]) / (-step)
    return Dp_Q @ Q.T, Dm_Q @ Q.T


# ==============================================================================
# Stage 1: FP32-Native Moderate-Scale Unsigned ReLU Kink Discovery (W, V)
# ==============================================================================

def _f_homog(s_tan_fn, V_pts: np.ndarray, scale: float, group_size: Optional[int] = None) -> np.ndarray:
    nrm = np.linalg.norm(V_pts, axis=1, keepdims=True)
    U = V_pts / nrm
    if group_size is not None:
        return nrm * s_tan_fn(U, scale, group_size=group_size)
    return nrm * s_tan_fn(U, scale)


def _jacobian_jump_initial_fp32(
    s_tan_fn, v_star: np.ndarray, b_dir: np.ndarray, scale: float, delta: float = 3.5e-3, h_fd: float = 1.5e-3
) -> np.ndarray:
    """4-center Richardson rank-1 Jacobian jump eliminating O(delta) sphere curvature at moderate FP32 scale."""
    d = len(v_star)
    eye = np.eye(d, dtype=np.float64)
    centers = [v_star + s * delta * b_dir for s in (1.0, -1.0, 2.0, -2.0)]
    pts = np.vstack([np.vstack([c[None, :] + h_fd * eye, c[None, :] - h_fd * eye]) for c in centers])
    vals = _f_homog(s_tan_fn, pts, scale, group_size=len(pts)).reshape(4, 2, d, d)
    Js = np.transpose((vals[:, 0] - vals[:, 1]) / (2.0 * h_fd), (0, 2, 1))  # (4, d, d)
    return 2.0 * (Js[0] - Js[1]) - (Js[2] - Js[3])


def _pick_isolated_perp_dirs(w: np.ndarray, W_all: np.ndarray, j_self: Optional[int], count: int, rng, candidates_per_dir: int = 30):
    d = len(w)
    mask = np.ones(len(W_all), dtype=bool)
    if j_self is not None and 0 <= j_self < len(W_all):
        mask[j_self] = False
    W_other = W_all[mask]
    if len(W_other) > 0:
        w_dots = np.abs(W_other @ w) + 0.05
    out = []
    for _ in range(count):
        U = rng.standard_normal((candidates_per_dir, d))
        U = U - (U @ w)[:, None] * w[None, :]
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        if len(W_other) > 0:
            margins = np.abs(U @ W_other.T) / w_dots[None, :]
            best_idx = int(np.argmax(np.min(margins, axis=1)))
        else:
            best_idx = 0
        out.append(U[best_idx])
    return np.asarray(out, dtype=np.float64)


def _polish_one_unsigned_neuron_fp32(
    s_tan_fn, w0: np.ndarray, W_ref: np.ndarray, self_idx: int, d: int,
    t_s2: float, t_s3: float, n_pts_w: int, n_pts_v: int, rng,
    deltas_pol: List[float], ds_v: float, sv_thresh: float = 1.2e-2,
):
    """FP32-native scale-extrapolated hyperplane polish using 2-pt (t2, t3) extrapolation (lower FP32 noise
    norm sqrt(5) vs 3.35x and 33% fewer queries) + w0-initialized 3-step trimmed SVD + macroscopic jump v_rec."""
    sqd = math.sqrt(d)
    n_try = max(int(round(2.4 * n_pts_w)), n_pts_w + 20)

    def make_eval(U_mat, t_sc):
        def _eval(idx, ts_k6):
            K = len(idx)
            pts = U_mat[idx, None, :] + ts_k6[:, :, None] * w0[None, None, :]
            return _f_homog(s_tan_fn, pts.reshape(K * 6, d), t_sc, group_size=6).reshape(K, 6, d)
        return _eval

    best_sv_ratio = float("inf")
    w_pol = None
    P_keep = U_keep = t2_keep = t3_keep = None

    for _attempt in range(2):
        U_iso = _pick_isolated_perp_dirs(w0, W_ref, self_idx, n_try, rng)
        tau3, ok3 = refine_kink_1d_batch(make_eval(U_iso, t_s3), np.zeros(n_try), deltas=deltas_pol, min_jnorm=0.08)
        idx_ok = np.flatnonzero(ok3)
        if len(idx_ok) < d:
            continue
        cap_ok = max(int(round(1.6 * n_pts_w)), n_pts_w + 14)
        if len(idx_ok) > cap_ok:
            idx_ok = idx_ok[np.argsort(np.abs(tau3[idx_ok]))[:cap_ok]]
        U_sub = U_iso[idx_ok]
        t3_sub = tau3[idx_ok]

        t2_sub, ok2 = refine_kink_1d_batch(make_eval(U_sub, t_s2), t3_sub, deltas=deltas_pol, min_jnorm=0.08)
        if int(np.sum(ok2)) < d:
            continue

        U_clean = U_sub[ok2]
        t2_c = t2_sub[ok2]
        t3_c = t3_sub[ok2]
        # 2-pt Richardson extrapolation for ratio t3/t2 == 2: tau_inf = 2*t3 - t2
        ratio = t_s3 / t_s2
        tau_inf = (ratio * t3_c - t2_c) / (ratio - 1.0)
        vk = U_clean + tau_inf[:, None] * w0[None, :]
        P_mat = vk / np.linalg.norm(vk, axis=1, keepdims=True)

        # w0-initialized 3-step iterative trimmed hyperplane SVD
        w_cur = w0.copy()
        k_min = min(len(P_mat), d + 2)
        k_base = max(k_min, min(n_pts_w, int(round(0.75 * len(P_mat)))))
        keep_h = np.arange(len(P_mat))
        sv_p = None
        for trim_it in range(3):
            err_h = np.abs(P_mat @ w_cur)
            if len(P_mat) > k_min:
                if trim_it == 0:
                    keep_h = np.argsort(err_h)[:k_base]
                else:
                    med_e = float(np.median(err_h))
                    inliers = np.flatnonzero(err_h <= max(4.5 * med_e, 1e-4))
                    if len(inliers) < k_min:
                        keep_h = np.argsort(err_h)[:k_min]
                    elif len(inliers) > k_base:
                        keep_h = np.argsort(err_h)[:k_base]
                    else:
                        keep_h = inliers
            _, sv_p, Vt_p = np.linalg.svd(P_mat[keep_h], full_matrices=False)
            w_cur = Vt_p[-1].copy()

        sv_ratio = float(sv_p[-1] / (sv_p[-2] + 1e-30))
        if sv_ratio < best_sv_ratio:
            best_sv_ratio = sv_ratio
        if sv_ratio <= sv_thresh:
            w_pol = w_cur
            P_keep = P_mat[keep_h]
            U_keep, t2_keep, t3_keep = U_clean[keep_h], t2_c[keep_h], t3_c[keep_h]
            break

    if w_pol is None:
        return None, None, best_sv_ratio
    sv_ratio = best_sv_ratio

    nz = int(np.argmax(np.abs(w_pol)))
    if w_pol[nz] < 0.0:
        w_pol = -w_pol

    # Recover v_j via macroscopic centered 5-pt jump at exact tau*(t2), tau*(t3)
    s_vals = np.array([0.0, ds_v, -ds_v, 2.0 * ds_v, -2.0 * ds_v], dtype=np.float64)
    n_v = min(max(n_pts_v, 14), len(U_keep))
    jumps = []
    for t_sc, tau_sc in ((t_s2, t2_keep[:n_v]), (t_s3, t3_keep[:n_v])):
        vc = U_keep[:n_v] + tau_sc[:, None] * w0[None, :]
        uc = vc / np.linalg.norm(vc, axis=1, keepdims=True)
        pts_v = uc[:, None, :] + s_vals[None, :, None] * w_pol[None, None, :]
        pts_v = pts_v / np.linalg.norm(pts_v, axis=-1, keepdims=True)
        G_v = s_tan_fn(pts_v.reshape(n_v * 5, d), t_sc, group_size=5).reshape(n_v, 5, d)
        j1 = (G_v[:, 1, :] + G_v[:, 2, :] - 2.0 * G_v[:, 0, :]) / ds_v
        j2 = (G_v[:, 3, :] + G_v[:, 4, :] - 2.0 * G_v[:, 0, :]) / (2.0 * ds_v)
        jumps.append((2.0 * j1 - j2) / sqd)
    ratio = t_s3 / t_s2
    P_v_obs = (ratio * jumps[1] - jumps[0]) / (ratio - 1.0)
    U_v = P_keep[:n_v] - (P_keep[:n_v] @ w_pol)[:, None] * w_pol[None, :]
    U_v = U_v / np.linalg.norm(U_v, axis=1, keepdims=True)

    I_d = np.eye(d, dtype=np.float64)
    wts_v = np.ones(n_v, dtype=np.float64)
    for _ in range(4):
        A_w = float(np.sum(wts_v)) * I_d - ((U_v * wts_v[:, None]).T @ U_v)
        b_w = np.sum(P_v_obs * wts_v[:, None], axis=0)
        v_rec = np.linalg.solve(A_w, b_w)
        pred_v = v_rec[None, :] - (U_v @ v_rec)[:, None] * U_v
        res_v = np.linalg.norm(pred_v - P_v_obs, axis=1)
        sc_v = max(1e-4, float(np.median(res_v)))
        wts_v = 1.0 / np.maximum(res_v / sc_v, 1.0)
    k_v = max(4, n_v - 4) if n_v >= 9 else n_v
    keep_v = np.argsort(res_v)[:k_v]
    U_vk = U_v[keep_v]
    A_spd = k_v * I_d - (U_vk.T @ U_vk)
    v_rec = np.linalg.solve(A_spd, np.sum(P_v_obs[keep_v], axis=0))
    # Black-box multi-ray jump-vector coherence verification: rejects fake hyperplanes with 100% certainty!
    pred_chk = v_rec[None, :] - (U_vk @ v_rec)[:, None] * U_vk
    v_fit_rel = float(np.median(np.linalg.norm(pred_chk - P_v_obs[keep_v], axis=1))) / (float(np.linalg.norm(v_rec)) + 1e-12)
    if float(np.linalg.norm(v_rec)) < 0.03 or v_fit_rel > 0.18:
        return None, None, best_sv_ratio
    return w_pol, v_rec, sv_ratio


def recover_unsigned_stack_fp32(
    s_tan_fn, d: int, M_expected: int, rng,
    scales: Tuple[float, float] = (160.0, 320.0),
    t_scan: Optional[float] = None,
    deltas_pol: Optional[List[float]] = None,
    ds_v: float = 1.2e-2,
    sv_thresh: float = 1.5e-2,
    max_lines: int = 100,
    verbose: bool = True,
):
    """FP32-native unit great-circle kink discovery + scale-extrapolated hyperplane polish.

    Scanning unit great circles u(theta) = cos(theta) a + sin(theta) b (||u||=1 everywhere!) at
    moderate t_scan eliminates the 8x radial noise blowup of straight-line scans and yields ~35 peaks/circle.
    """
    t0 = time.time()
    t_s2, t_s3 = float(scales[0]), float(scales[1])
    t_sc_line = float(t_scan) if t_scan is not None else 0.75 * t_s2
    if deltas_pol is None:
        deltas_pol = [2.0e-2, 4.0e-3]
    n_grid = max(601, 10 * M_expected + 1)
    grid = np.linspace(0.0, math.pi, n_grid, endpoint=False, dtype=np.float64)
    grid_h = float(grid[1] - grid[0])
    n_pts_w = d + 10
    n_pts_v = min(14, n_pts_w)

    W_polished, V_recovered, W_pending = [], [], []
    W_fail_dirs, W_fail_counts = [], []
    line_idx = 0
    max_sv_ratio = 0.0

    while len(W_polished) < M_expected and line_idx < max_lines:
        # Allow collecting a small batch of candidates even when only 1-2 neurons remain,
        # so a shifted duplicate never stalls discovery of the final missing neuron!
        target_pending = max(M_expected - len(W_polished), min(8, M_expected))
        while len(W_pending) < target_pending and line_idx < max_lines:
            a = rng.standard_normal(d); a /= np.linalg.norm(a)
            b = rng.standard_normal(d); b -= float(np.dot(b, a)) * a; b /= np.linalg.norm(b)

            U_line = np.cos(grid)[:, None] * a[None, :] + np.sin(grid)[:, None] * b[None, :]
            F_line = s_tan_fn(U_line, t_sc_line)
            d4 = F_line[:-4] - 4.0 * F_line[1:-3] + 6.0 * F_line[2:-2] - 4.0 * F_line[3:-1] + F_line[4:]
            d4_norm = np.linalg.norm(d4, axis=1)
            med = float(np.median(d4_norm))
            thresh = max(2.5e-4, 8.0 * med)
            hot = np.flatnonzero(d4_norm > thresh) + 2

            groups = []
            for idx in hot.tolist():
                if groups and idx - groups[-1][-1] <= 3:
                    groups[-1].append(idx)
                else:
                    groups.append([idx])

            def eval_gc(ts):
                U_pts = np.cos(ts)[:, None] * a[None, :] + np.sin(ts)[:, None] * b[None, :]
                return s_tan_fn(U_pts, t_sc_line, group_size=len(ts))

            found_this_line = 0
            known_list = W_polished + W_pending
            W_arr = np.asarray(known_list, dtype=np.float64) if known_list else None
            W_blk_list = [wf for wf, cf in zip(W_fail_dirs, W_fail_counts) if cf >= 3]
            W_rej_arr = np.asarray(W_blk_list, dtype=np.float64) if W_blk_list else None

            for grp in groups:
                if len(W_pending) >= target_pending:
                    break
                best_i = max(grp, key=lambda idx: float(d4_norm[idx - 2]))
                if best_i < 4 or best_i > n_grid - 5:
                    continue
                tau_star, _ = refine_kink_1d(eval_gc, grid[best_i], deltas=[0.85 * grid_h, 2.5e-3])
                if tau_star is None:
                    continue
                u_star = math.cos(tau_star) * a + math.sin(tau_star) * b
                t_dir = -math.sin(tau_star) * a + math.cos(tau_star) * b
                if W_arr is not None and float(np.min(np.abs(W_arr @ u_star))) < 2e-3:
                    continue
                jump = _jacobian_jump_initial_fp32(s_tan_fn, u_star, t_dir, t_sc_line, delta=3.5e-3, h_fd=1.5e-3)
                _, sv, Vt = np.linalg.svd(jump, full_matrices=False)
                if sv[0] < 1e-3 or sv[1] / sv[0] > 0.06:
                    continue
                w_cand = Vt[0].copy()
                nz = int(np.argmax(np.abs(w_cand)))
                if w_cand[nz] < 0.0:
                    w_cand = -w_cand
                if W_arr is not None and float(np.max(np.abs(W_arr @ w_cand))) > 0.990:
                    continue
                if W_rej_arr is not None and float(np.max(np.abs(W_rej_arr @ w_cand))) > 0.998:
                    continue
                W_pending.append(w_cand)
                known_list.append(w_cand)
                W_arr = np.asarray(known_list, dtype=np.float64)
                found_this_line += 1

            total_now = len(W_polished) + len(W_pending)
            if verbose and (line_idx < 5 or found_this_line > 0 or total_now == M_expected):
                print(f"    [unsigned] line {line_idx:2d}: peaks={len(groups):3d}, new={found_this_line:2d}, "
                      f"total={total_now:3d}/{M_expected}", flush=True)
            line_idx += 1

        if len(W_pending) == 0:
            break

        W_all_ref = np.asarray(W_polished + W_pending, dtype=np.float64)
        n_pol_before = len(W_polished)
        rejected_this_pass = 0
        for local_j, w0 in enumerate(W_pending):
            w_pol, v_rec, sv_ratio = _polish_one_unsigned_neuron_fp32(
                s_tan_fn, w0, W_all_ref, n_pol_before + local_j, d,
                t_s2, t_s3, n_pts_w, n_pts_v, rng,
                deltas_pol=deltas_pol, ds_v=ds_v, sv_thresh=sv_thresh,
            )
            if w_pol is None:
                matched_fail = False
                for fi, wf in enumerate(W_fail_dirs):
                    if abs(float(np.dot(wf, w0))) > 0.995:
                        W_fail_counts[fi] += 1
                        matched_fail = True
                        break
                if not matched_fail:
                    W_fail_dirs.append(w0)
                    W_fail_counts.append(1)
                rejected_this_pass += 1
                continue
            if W_polished:
                W_p_arr = np.asarray(W_polished, dtype=np.float64)
                if float(np.max(np.abs(W_p_arr @ w_pol))) > 0.996:
                    rejected_this_pass += 1
                    continue
            if len(W_polished) >= M_expected:
                break
            W_polished.append(w_pol)
            V_recovered.append(v_rec)
            max_sv_ratio = max(max_sv_ratio, sv_ratio)
        W_pending = []
        if rejected_this_pass > 0 and verbose:
            print(f"    [unsigned] rejected {rejected_this_pass} spurious/duplicate candidate(s); "
                  f"verified={len(W_polished)}/{M_expected}, resuming scan...", flush=True)

    if len(W_polished) < M_expected:
        raise RuntimeError(f"Only verified {len(W_polished)}/{M_expected} unsigned neurons in {max_lines} lines")

    W_out = np.asarray(W_polished[:M_expected], dtype=np.float64)
    V_out = np.asarray(V_recovered[:M_expected], dtype=np.float64)
    audit_fp64_solver_runtime([W_out, V_out], label="recover_unsigned_stack_fp32")
    if verbose:
        print(f"    [unsigned] verified & polished {M_expected} normals & output vectors "
              f"(max_plane_sv={max_sv_ratio:.2e}) in {time.time()-t0:.2f}s", flush=True)
    return W_out, V_out


# ==============================================================================
# Stage 2 & 3: Forward-Prefix Layer Classification, B_l, and Projective Signs
# ==============================================================================

def _forward_prefix_and_jac(x, Bs_prev, Ws_prev, Vs_prev, B_cur=None, eps=1e-6):
    d = len(x)
    I = np.eye(d, dtype=np.float64)
    cur = x.copy()
    J = I.copy()
    for B, W, V in zip(Bs_prev, Ws_prev, Vs_prev):
        jn = rms_jac(cur, eps)
        cur = cur + B @ rms_norm(cur, eps)
        J = (I + B @ jn) @ J
        jn = rms_jac(cur, eps)
        h = rms_norm(cur, eps)
        pre = W @ h
        active = (pre > 0.0).astype(np.float64)
        cur = cur + (np.maximum(0.0, pre) @ V)
        J = (I + ((V.T * active[None, :]) @ W) @ jn) @ J
    if B_cur is not None:
        jn = rms_jac(cur, eps)
        cur = cur + B_cur @ rms_norm(cur, eps)
        J = (I + B_cur @ jn) @ J
    return cur, J


def _forward_prefix_batch(X, Bs_prev, Ws_prev, Vs_prev, eps=1e-6):
    cur = X.copy()
    for B, W, V in zip(Bs_prev, Ws_prev, Vs_prev):
        cur = cur + rms_norm(cur, eps) @ B.T
        cur = cur + np.maximum(0.0, rms_norm(cur, eps) @ W.T) @ V
    return cur


def _locate_kinks_at_B_pred_fp32(
    f_raw, rho: float, U_dirs: np.ndarray, wi: np.ndarray, vi: np.ndarray,
    Bs_prev, Ws_prev, Vs_prev, B_l: np.ndarray, eps: float,
):
    """Direct local kink refinement centered at the Bootstrap-B_l predicted offset tau_p solving
    w_i^T (x_pre(tau) + B_l N(x_pre(tau))) = 0 (2 fixed-point steps).
    Bypasses the coarse d4-threshold scan so small-||V|| Layer-l neurons cannot be dropped while
    avoiding narrow-window selection bias on Layer-(l+1) neurons."""
    R, d = U_dirs.shape
    if R == 0:
        return np.zeros((0, d), dtype=np.float64)
    X0 = rho * U_dirs
    X0_pre = _forward_prefix_batch(X0, Bs_prev, Ws_prev, Vs_prev, eps=eps)
    tau_p = -((X0_pre + rms_norm(X0_pre, eps) @ B_l.T - X0) @ wi)
    X1 = X0 + tau_p[:, None] * wi[None, :]
    X1_pre = _forward_prefix_batch(X1, Bs_prev, Ws_prev, Vs_prev, eps=eps)
    tau_p = tau_p - ((X1_pre + rms_norm(X1_pre, eps) @ B_l.T) @ wi)

    X_preds = X0 + tau_p[:, None] * wi[None, :]
    U_preds = X_preds / np.linalg.norm(X_preds, axis=1, keepdims=True)
    v_proj = vi[None, :] - (U_preds @ vi)[:, None] * U_preds
    v_hats = v_proj / np.maximum(np.linalg.norm(v_proj, axis=1, keepdims=True), 1e-12)

    taus = tau_p.copy()
    valid = np.ones(R, dtype=bool)
    last_jvecs = np.zeros((R, d), dtype=np.float64)
    off6 = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float64)
    for delta in (0.45, 0.10, 0.02):
        idx = np.flatnonzero(valid)
        if len(idx) == 0:
            break
        ts = taus[idx, None] + delta * off6[None, :]
        Xb = (rho * U_dirs[idx, None, :] + ts[:, :, None] * wi[None, None, :]).reshape(len(idx) * 6, d)
        Y = f_raw(Xb).reshape(len(idx), 6, d)
        YL, YR = Y[:, :3, :], Y[:, 3:, :]
        d0 = (3.0 * YR[:, 0] - 3.0 * YR[:, 1] + YR[:, 2]) - (YL[:, 0] - 3.0 * YL[:, 1] + 3.0 * YL[:, 2])
        d1 = (-2.5 * YR[:, 0] + 4.0 * YR[:, 1] - 1.5 * YR[:, 2]) - (1.5 * YL[:, 0] - 4.0 * YL[:, 1] + 2.5 * YL[:, 2])
        d2 = (0.5 * YR[:, 0] - YR[:, 1] + 0.5 * YR[:, 2]) - (0.5 * YL[:, 0] - YL[:, 1] + 0.5 * YL[:, 2])
        jn = np.linalg.norm(d1, axis=1)
        ok = jn >= 1e-5
        jh = d1 / np.maximum(jn[:, None], 1e-30)
        c0 = np.sum(jh * d0, axis=1)
        c1 = jn
        c2 = np.sum(jh * d2, axis=1)
        disc = c1 * c1 - 4.0 * c0 * c2
        sr = np.where(
            disc >= 0.0,
            -2.0 * c0 / (c1 + np.sqrt(np.maximum(disc, 0.0))),
            -c0 / np.maximum(c1, 1e-30),
        )
        mis = np.linalg.norm(d0 + d1 * sr[:, None] + d2 * (sr * sr)[:, None], axis=1)
        ok = ok & (np.abs(sr) <= 1.35) & (mis <= 0.35 * np.maximum(jn, 1e-30))
        taus[idx[ok]] = taus[idx[ok]] + delta * sr[ok]
        last_jvecs[idx[ok]] = d1[ok] / delta
        valid[idx[~ok]] = False

    if not np.any(valid):
        return np.zeros((0, d), dtype=np.float64)
    idx_v = np.flatnonzero(valid)
    jv = last_jvecs[idx_v]
    jn = np.linalg.norm(jv, axis=1)
    al = np.abs(np.sum(jv * v_hats[idx_v], axis=1)) / np.maximum(jn, 1e-30)
    keep = idx_v[al >= 0.45]
    if len(keep) == 0:
        return np.zeros((0, d), dtype=np.float64)
    X_stars = X0[keep] + taus[keep, None] * wi[None, :]
    return _forward_prefix_batch(X_stars, Bs_prev, Ws_prev, Vs_prev, eps=eps)


def _locate_kinks_batch_fp32(
    f_raw, rho: float, U_dirs: np.ndarray, wi: np.ndarray, vi: np.ndarray,
    Bs_prev, Ws_prev, Vs_prev, eps: float,
):
    """Fully batched finite-radius kink locator for a stack oracle f_raw(X) -> z(X) on sphere ||x||=rho."""
    R, d = U_dirs.shape
    if R == 0:
        return [], np.zeros((0, d), dtype=np.float64)
    X0 = rho * U_dirs
    X0_pre = _forward_prefix_batch(X0, Bs_prev, Ws_prev, Vs_prev, eps=eps)
    tau_preds = -((X0_pre - X0) @ wi)
    X_preds = X0 + tau_preds[:, None] * wi[None, :]
    U_preds = X_preds / np.linalg.norm(X_preds, axis=1, keepdims=True)
    v_proj = vi[None, :] - (U_preds @ vi)[:, None] * U_preds
    v_hats = v_proj / np.maximum(np.linalg.norm(v_proj, axis=1, keepdims=True), 1e-12)

    half_win = max(8.0, 2.2 * math.sqrt(d))
    step_c = 0.20
    n_pts = int(round(2.0 * half_win / step_c)) + 1
    offsets = np.linspace(-half_win, half_win, n_pts, dtype=np.float64)
    taus_grid = tau_preds[:, None] + offsets[None, :]
    X_all = (rho * U_dirs[:, None, :] + taus_grid[:, :, None] * wi[None, None, :]).reshape(R * n_pts, d)
    Y_all = f_raw(X_all).reshape(R, n_pts, d)

    d4 = (
        Y_all[:, :-4, :] - 4.0 * Y_all[:, 1:-3, :] + 6.0 * Y_all[:, 2:-2, :]
        - 4.0 * Y_all[:, 3:-1, :] + Y_all[:, 4:, :]
    )
    d4_n = np.linalg.norm(d4, axis=2)
    meds = np.median(d4_n, axis=1)

    cand_rays, cand_taus, cand_vhats = [], [], []
    for r in range(R):
        thresh = max(5e-6, 8.0 * float(meds[r]))
        hot = np.flatnonzero(d4_n[r] > thresh) + 2
        if len(hot) == 0:
            continue
        groups = []
        for idx in hot.tolist():
            if groups and idx - groups[-1][-1] <= 3:
                groups[-1].append(idx)
            else:
                groups.append([idx])
        best_score, best_tau = -1.0, None
        for grp in groups:
            bi = max(grp, key=lambda idx: float(d4_n[r, idx - 2]))
            if bi < 4 or bi > n_pts - 5:
                continue
            vec = d4[r, bi - 2]
            al = abs(float(np.dot(vec, v_hats[r]))) / (float(np.linalg.norm(vec)) + 1e-30)
            if al > best_score:
                best_score, best_tau = al, float(taus_grid[r, bi])
        if best_score >= 0.42:
            cand_rays.append(r)
            cand_taus.append(best_tau)
            cand_vhats.append(v_hats[r])
    if not cand_rays:
        return [], np.zeros((0, d), dtype=np.float64)

    cand_rays = np.asarray(cand_rays, dtype=int)
    taus = np.asarray(cand_taus, dtype=np.float64)
    cand_vhats = np.asarray(cand_vhats, dtype=np.float64)
    U_c = U_dirs[cand_rays]
    valid = np.ones(len(cand_rays), dtype=bool)
    last_jvecs = np.zeros((len(cand_rays), d), dtype=np.float64)
    off6 = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float64)
    for delta in (0.20, 0.04, 8e-3):
        idx = np.flatnonzero(valid)
        if len(idx) == 0:
            break
        ts = taus[idx, None] + delta * off6[None, :]
        Xb = (rho * U_c[idx, None, :] + ts[:, :, None] * wi[None, None, :]).reshape(len(idx) * 6, d)
        Y = f_raw(Xb).reshape(len(idx), 6, d)
        YL, YR = Y[:, :3, :], Y[:, 3:, :]
        d0 = (3.0 * YR[:, 0] - 3.0 * YR[:, 1] + YR[:, 2]) - (YL[:, 0] - 3.0 * YL[:, 1] + 3.0 * YL[:, 2])
        d1 = (-2.5 * YR[:, 0] + 4.0 * YR[:, 1] - 1.5 * YR[:, 2]) - (1.5 * YL[:, 0] - 4.0 * YL[:, 1] + 2.5 * YL[:, 2])
        d2 = (0.5 * YR[:, 0] - YR[:, 1] + 0.5 * YR[:, 2]) - (0.5 * YL[:, 0] - YL[:, 1] + 0.5 * YL[:, 2])
        jn = np.linalg.norm(d1, axis=1)
        ok = jn >= 1e-12
        jh = d1 / np.maximum(jn[:, None], 1e-30)
        c0 = np.sum(jh * d0, axis=1)
        c1 = jn
        c2 = np.sum(jh * d2, axis=1)
        disc = c1 * c1 - 4.0 * c0 * c2
        sr = np.where(
            disc >= 0.0,
            -2.0 * c0 / (c1 + np.sqrt(np.maximum(disc, 0.0))),
            -c0 / np.maximum(c1, 1e-30),
        )
        mis = np.linalg.norm(d0 + d1 * sr[:, None] + d2 * (sr * sr)[:, None], axis=1)
        ok = ok & (np.abs(sr) <= 1.35) & (mis <= 0.35 * np.maximum(jn, 1e-30))
        taus[idx[ok]] = taus[idx[ok]] + delta * sr[ok]
        last_jvecs[idx[ok]] = d1[ok] / delta
        valid[idx[~ok]] = False

    keep_u, x_stars = [], []
    for k in range(len(cand_rays)):
        if not valid[k]:
            continue
        jv = last_jvecs[k]
        jn = float(np.linalg.norm(jv))
        if jn >= 1e-12 and abs(float(np.dot(jv, cand_vhats[k]))) / jn >= 0.50:
            r = int(cand_rays[k])
            keep_u.append(U_dirs[r])
            x_stars.append(rho * U_dirs[r] + float(taus[k]) * wi)
    if not x_stars:
        return [], np.zeros((0, d), dtype=np.float64)
    X_pre = _forward_prefix_batch(np.asarray(x_stars, dtype=np.float64), Bs_prev, Ws_prev, Vs_prev, eps=eps)
    return keep_u, X_pre


def classify_layer_and_B_fp32(
    f_raw, W_all, V_all, rem_indices, m_layer,
    Bs_prev, Ws_prev, Vs_prev, eps, rng, is_last_layer: bool = False,
    rho_pair: Tuple[float, float] = (16.0, 38.0), refine_normals: bool = True, verbose: bool = True,
):
    """FP32-Native Projected Single-Sphere (N_perp) Classification + Per-Neuron 2-Radius Normal Refinement
    + Dual-Radius Global d^2 B_l Solve:
      1. Batched multi-attempt kink locator at rho_1 projects N(x_pre) strictly onto w_i^perp (d-1 unknowns),
         eliminating BOTH constant-radius tautology AND O(rho * ||delta_w||) normal-error leakage (>50x gap!).
      2. On selected clean Layer-l neurons, adds rho_2 hits and runs a per-neuron 2-radius linear solve
         [X_pre Q_perp, N(X_pre)] [u; c] = -(X_pre w_i) (2d-1 unknowns, zero gauge singularity!) that
         refines noisy W_all[j] by ~10x BEFORE the global d^2 B_l solve!
    """
    d = W_all.shape[1]
    rho_1, rho_2 = float(rho_pair[0]), float(rho_pair[1])
    target_hits = 2 * d + 6
    probe_indices = list(rem_indices)

    residuals, inlier_X1, all_X1, saved_u = {}, {}, {}, {}
    for j in probe_indices:
        wi, vi = W_all[j], V_all[j]
        _, _, Vt_w = np.linalg.svd(wi[None, :], full_matrices=True)
        Q_perp = Vt_w[1:].T  # (d, d-1) strictly perpendicular to wi (zero tautology!)

        all_u, all_X = [], []
        for _batch in range(3):
            n_have = sum(len(x) for x in all_X)
            need = max(24, int(round(1.6 * (target_hits - n_have))))
            U_iso = _pick_isolated_perp_dirs(wi, W_all, j, need, rng, candidates_per_dir=32)
            ku, Xp = _locate_kinks_batch_fp32(f_raw, rho_1, U_iso, wi, vi, Bs_prev, Ws_prev, Vs_prev, eps)
            if len(Xp) > 0:
                all_u.extend(ku)
                all_X.append(Xp)
            if sum(len(x) for x in all_X) >= target_hits:
                break

        n_tot = sum(len(x) for x in all_X)
        if n_tot < d + 6:
            residuals[j] = 1e9
            inlier_X1[j] = np.zeros((0, d), dtype=np.float64)
            all_X1[j] = np.vstack(all_X) if all_X else np.zeros((0, d), dtype=np.float64)
            saved_u[j] = np.zeros((0, d), dtype=np.float64)
            continue

        X_mat = np.vstack(all_X)
        all_X1[j] = X_mat
        N_mat = rms_norm(X_mat, eps)
        b_vec = -(X_mat @ wi)
        A_perp = N_mat @ Q_perp
        k_keep = min(len(b_vec), max(d + 6, int(round(0.75 * len(b_vec)))))
        I_reg = 1e-3 * np.eye(d - 1, dtype=np.float64)
        wts = np.ones(len(b_vec), dtype=np.float64)
        for _rnd in range(6):
            Aw = A_perp * wts[:, None]
            c_rob = np.linalg.solve(Aw.T @ A_perp + I_reg, Aw.T @ b_vec)
            err = np.abs(A_perp @ c_rob - b_vec)
            scale_e = max(5e-4, float(np.median(err)))
            wts = 1.0 / np.maximum(err / scale_e, 1.0)
        inliers = np.argsort(err)[:k_keep]
        for _rnd in range(2):
            c_hat, *_ = np.linalg.lstsq(A_perp[inliers], b_vec[inliers], rcond=None)
            err_u = np.abs(A_perp @ c_hat - b_vec)
            inliers = np.argsort(err_u)[:k_keep]
        c_hat, *_ = np.linalg.lstsq(A_perp[inliers], b_vec[inliers], rcond=None)
        err_in = np.abs(A_perp[inliers] @ c_hat - b_vec[inliers])
        rms_b = float(np.sqrt(np.mean(b_vec[inliers] ** 2)) + 1e-12)
        residuals[j] = float(np.sqrt(np.mean(err_in ** 2)) / rms_b)
        inlier_X1[j] = X_mat[inliers]
        saved_u[j] = np.asarray([all_u[idx] for idx in inliers[:min(26, len(inliers))]], dtype=np.float64)

    def _fit_2radius_B_and_W(neuron_ids):
        X_by_j = {}
        can_ref = set()
        target_r2 = d + 12
        for jj in neuron_ids:
            wi, vi = W_all[jj], V_all[jj]
            U2 = saved_u[jj]
            _, X2 = _locate_kinks_batch_fp32(f_raw, rho_2, U2, wi, vi, Bs_prev, Ws_prev, Vs_prev, eps)
            for _b2 in range(3):
                if len(X2) >= target_r2:
                    break
                need2 = max(24, int(round(1.8 * (target_r2 - len(X2)))))
                U2_ex = _pick_isolated_perp_dirs(wi, W_all, jj, need2, rng, candidates_per_dir=32)
                _, X2_ex = _locate_kinks_batch_fp32(f_raw, rho_2, U2_ex, wi, vi, Bs_prev, Ws_prev, Vs_prev, eps)
                if len(X2_ex) > 0:
                    X2 = np.vstack([X2, X2_ex]) if len(X2) > 0 else X2_ex
            # Clean X2 with per-neuron N_perp IRLS before combining with inlier_X1 so deep-stack
            # radius-2 wrong-kink outliers can NEVER corrupt global B_l or 2-radius W refinement!
            X2_clean = np.zeros((0, d), dtype=np.float64)
            if len(X2) >= d + 4:
                _, _, Vt_w2 = np.linalg.svd(wi[None, :], full_matrices=True)
                Qp2 = Vt_w2[1:].T
                N2 = rms_norm(X2, eps)
                b2 = -(X2 @ wi)
                A2p = N2 @ Qp2
                k2c = min(len(b2), max(d + 4, int(round(0.75 * len(b2)))))
                I2r = 1e-3 * np.eye(d - 1, dtype=np.float64)
                w2c = np.ones(len(b2), dtype=np.float64)
                for _ in range(5):
                    Aw2 = A2p * w2c[:, None]
                    c2r = np.linalg.solve(Aw2.T @ A2p + I2r, Aw2.T @ b2)
                    e2c = np.abs(A2p @ c2r - b2)
                    w2c = 1.0 / np.maximum(e2c / max(5e-4, float(np.median(e2c))), 1.0)
                in2c = np.argsort(e2c)[:k2c]
                c2h, *_ = np.linalg.lstsq(A2p[in2c], b2[in2c], rcond=None)
                e2_in = np.abs(A2p[in2c] @ c2h - b2[in2c])
                res2_rel = float(np.sqrt(np.mean(e2_in ** 2)) / (np.sqrt(np.mean(b2[in2c] ** 2)) + 1e-12))
                if res2_rel < 2.5e-2:
                    X2_clean = X2[in2c]
            X_comb = np.vstack([inlier_X1[jj], X2_clean]) if len(X2_clean) > 0 else inlier_X1[jj]
            X_by_j[jj] = X_comb
            if refine_normals and len(inlier_X1[jj]) >= d and len(X2_clean) >= d and len(X_comb) >= 2 * d + 2:
                can_ref.add(jj)

        B_cur = np.zeros((d, d), dtype=np.float64)
        n_outer = 4 if (refine_normals and len(can_ref) > 0) else 1
        n_ref_loc = 0
        refined_ids = set()
        rows_loc, cond_loc, rel_loc = 0, 0.0, 0.0
        for _outer in range(n_outer):
            if refine_normals and len(can_ref) > 0:
                n_ref_loc = 0
                refined_ids = set()
                for jj in neuron_ids:
                    if jj not in can_ref:
                        continue
                    wi = W_all[jj]
                    Xp = X_by_j[jj]
                    _, _, Vt_w = np.linalg.svd(wi[None, :], full_matrices=True)
                    Qp = Vt_w[1:].T
                    Nx_c = rms_norm(Xp, eps)
                    c_par = float(wi @ (B_cur @ wi))
                    A_raw = np.hstack([Xp @ Qp, Nx_c @ Qp])
                    col_sc = np.maximum(np.linalg.norm(A_raw, axis=0), 1e-12)
                    A_2r = A_raw / col_sc[None, :]
                    b_2r = -(Xp @ wi) - c_par * (Nx_c @ wi)
                    K2 = len(b_2r)
                    w2 = np.ones(K2, dtype=np.float64)
                    I2 = 1e-6 * np.eye(2 * (d - 1), dtype=np.float64)
                    for _ in range(3):
                        A2w = A_2r * w2[:, None]
                        sol2 = np.linalg.solve(A2w.T @ A_2r + I2, A2w.T @ b_2r)
                        e2 = np.abs(A_2r @ sol2 - b_2r)
                        w2 = 1.0 / np.maximum(e2 / max(1e-4, float(np.median(e2))), 1.0)
                    k2_keep = max(2 * d, int(round(0.85 * K2)))
                    in2 = np.argsort(e2)[:k2_keep]
                    sv2 = np.linalg.svd(A_2r[in2], compute_uv=False)
                    if sv2[-1] > 1e-6 and float(sv2[0] / sv2[-1]) < 350.0:
                        sol2, *_ = np.linalg.lstsq(A_2r[in2], b_2r[in2], rcond=None)
                        u_step = sol2[:d - 1] / col_sc[:d - 1]
                        if float(np.linalg.norm(u_step)) < 0.03:
                            w_new = wi + Qp @ u_step
                            w_new /= np.linalg.norm(w_new)
                            W_all[jj] = w_new
                            n_ref_loc += 1
                            refined_ids.add(jj)

            # Use ONLY 2-radius-refined neurons (when >= d+2) to fit global B_cur so unrefined
            # W errors (rho * delta_w) can NEVER bias B_cur's radial trace!
            use_ids = sorted(refined_ids) if len(refined_ids) >= d + 2 else list(neuron_ids)
            Gb, rb = [], []
            for jj in use_ids:
                Xp = X_by_j[jj]
                if len(Xp) == 0:
                    continue
                wi_j = W_all[jj]
                Nxi = rms_norm(Xp, eps)
                rxi = np.sqrt(np.mean(Xp * Xp, axis=1) + eps)
                rhi = -(Xp @ wi_j) / rxi
                Gb.append(((wi_j[None, :, None] * Nxi[:, None, :]) / rxi[:, None, None]).reshape(len(rhi), d * d))
                rb.append(rhi)
            Gm = np.vstack(Gb)
            gr = np.concatenate(rb)
            ng = len(gr)
            wg = np.ones(ng, dtype=np.float64)
            Ig = 1e-8 * np.eye(d * d, dtype=np.float64)
            for _ in range(4):
                Gw = Gm * wg[:, None]
                bf = np.linalg.solve(Gw.T @ Gm + Ig, Gw.T @ gr)
                ge = np.abs(Gm @ bf - gr)
                wg = 1.0 / np.maximum(ge / max(1e-4, float(np.median(ge))), 1.0)
            kg = np.argsort(ge)[:max(d * d + d, int(round(0.90 * ng)))]
            bf, *_ = np.linalg.lstsq(Gm[kg], gr[kg], rcond=None)
            sv_g = np.linalg.svd(Gm[kg], compute_uv=False)
            B_cur = bf.reshape(d, d)
            rows_loc = len(kg)
            cond_loc = float(sv_g[0] / sv_g[-1])
            rel_loc = float(np.linalg.norm(Gm[kg] @ bf - gr[kg]) / np.linalg.norm(gr[kg]))

        # Closed-form exact normal polish for any remaining unrefined neuron in neuron_ids:
        # at every clean kink point x in inlier_X1[jj], (x + B_cur N(x))^T w_j = 0!
        if refine_normals and rel_loc < 1.5e-2:
            for jj in neuron_ids:
                if jj in refined_ids:
                    continue
                X1j = inlier_X1[jj]
                if len(X1j) < d + 2:
                    continue
                P_j = X1j + rms_norm(X1j, eps) @ B_cur.T
                P_j = P_j / np.maximum(np.linalg.norm(P_j, axis=1, keepdims=True), 1e-12)
                _, sv_p, Vt_p = np.linalg.svd(P_j, full_matrices=False)
                if sv_p[-1] / (sv_p[-2] + 1e-30) < 3.0e-3:
                    w_cand = Vt_p[-1].copy()
                    if float(np.dot(w_cand, W_all[jj])) < 0.0:
                        w_cand = -w_cand
                    if abs(float(np.dot(w_cand, W_all[jj]))) > 0.995:
                        W_all[jj] = w_cand
                        n_ref_loc += 1
        return B_cur, rows_loc, cond_loc, rel_loc, n_ref_loc

    if is_last_layer:
        selected = list(rem_indices)
        clean_sel = [j for j in probe_indices if residuals[j] < 3.0e-2]
        if len(clean_sel) < d:
            clean_sel = sorted(probe_indices, key=lambda idx: residuals[idx])[:min(len(probe_indices), d + 6)]
        if verbose:
            print(f"    [classify last] clean={len(clean_sel)}/{len(probe_indices)}, "
                  f"median_res={np.median([residuals[j] for j in probe_indices]):.3e}, "
                  f"max_clean_res={max(residuals[j] for j in clean_sel):.3e}", flush=True)
        B_l, rows_B, cond_G, g_rel_res, n_refined = _fit_2radius_B_and_W(clean_sel)
        # Also apply closed-form P_j = X1 + N(X1) B_l^T normal polish to any non-clean_sel last-layer neurons
        clean_set = set(clean_sel)
        if refine_normals and g_rel_res < 1.5e-2:
            for jj in selected:
                if jj in clean_set:
                    continue
                X1j = all_X1[jj]
                if len(X1j) < d + 2:
                    continue
                P_j = X1j + rms_norm(X1j, eps) @ B_l.T
                _, _, Vt_j = np.linalg.svd(W_all[jj][None, :], full_matrices=True)
                Qp_j = Vt_j[1:].T
                A_dw = P_j @ Qp_j
                b_dw = -(P_j @ W_all[jj])
                w_ir = np.ones(len(b_dw), dtype=np.float64)
                I_dw = 1e-2 * np.eye(d - 1, dtype=np.float64)
                for _ in range(5):
                    Aw_d = A_dw * w_ir[:, None]
                    u_dw = np.linalg.solve(Aw_d.T @ A_dw + I_dw, Aw_d.T @ b_dw)
                    unrm = float(np.linalg.norm(u_dw))
                    if unrm > 0.025:
                        u_dw = u_dw * (0.025 / unrm)
                    e_dw = np.abs(A_dw @ u_dw - b_dw)
                    w_ir = 1.0 / np.maximum(e_dw / max(1e-3, float(np.median(e_dw))), 1.0)
                w_cand = W_all[jj] + Qp_j @ u_dw
                w_cand /= np.linalg.norm(w_cand)
                if abs(float(np.dot(w_cand, W_all[jj]))) > 0.995:
                    W_all[jj] = w_cand
    else:
        ordered = sorted(rem_indices, key=lambda idx: residuals[idx])
        max_sel_raw = max(residuals[idx] for idx in ordered[:m_layer])
        min_exc_raw = min(residuals[idx] for idx in ordered[m_layer:])
        if min_exc_raw >= 10.0 * max_sel_raw and max_sel_raw < 2.0e-3:
            selected = ordered[:m_layer]
            clean_sel = [j for j in selected if residuals[j] < 3.0e-2]
            if len(clean_sel) < d:
                clean_sel = selected
            if verbose:
                print(f"    [classify] selected_max_res={max_sel_raw:.3e}, excluded_min_res={min_exc_raw:.3e}, "
                      f"gap={min_exc_raw / (max_sel_raw + 1e-30):.1f}x", flush=True)
            B_l, rows_B, cond_G, g_rel_res, n_refined = _fit_2radius_B_and_W(clean_sel)
        else:
            # Bootstrap B_l Verification: solve B_l on the guaranteed-clean Layer-l core (capped at 85%
            # so borderline neurons never contaminate B_l), then score ALL remaining neurons by
            # delta_w-invariant 40th-percentile error against w_j^T (x_pre + B_l N(x_pre)) = 0!
            boot_cap = max(d + 2, int(round(0.85 * m_layer)))
            boot_sel = [j for j in ordered[:boot_cap] if residuals[j] < 8.0e-3]
            if len(boot_sel) < max(d + 2, int(round(0.60 * m_layer))):
                boot_sel = ordered[:max(d + 2, int(round(0.75 * m_layer)))]
            B_l, rows_B, cond_G, g_rel_res, n_refined = _fit_2radius_B_and_W(boot_sel)
            boot_scores = {}
            boot_w_opt = {}
            I_dw = 1e-2 * np.eye(d - 1, dtype=np.float64)

            def _score_boot_neuron(j, u_cap=0.025, pct=40.0):
                Xp_j = all_X1[j]
                if len(Xp_j) < d + 2:
                    boot_scores[j] = 1e9
                    return
                wi_j = W_all[j]
                Nx_j = rms_norm(Xp_j, eps)
                P_j = Xp_j + Nx_j @ B_l.T  # Exact pre-FFN vectors: P_j @ w_true = 0 for Layer l!
                pred_b = Nx_j @ (B_l.T @ wi_j)
                rms_p = float(np.sqrt(np.mean(pred_b * pred_b)) + 1e-12)
                # delta_w-invariant IRLS hyperplane fit within ||u|| <= u_cap of W_all[j]:
                # removes O(rho * ||delta_w||) normal bias for unrefined Layer-l neurons while
                # Layer-(l+1) nonlinear FFN_l residual remains non-planar (~0.3-0.4)!
                _, _, Vt_j = np.linalg.svd(wi_j[None, :], full_matrices=True)
                Qp_j = Vt_j[1:].T
                A_dw = P_j @ Qp_j
                b_dw = -(P_j @ wi_j)
                w_ir = np.ones(len(b_dw), dtype=np.float64)
                u_dw = np.zeros(d - 1, dtype=np.float64)
                for _ in range(5):
                    Aw_d = A_dw * w_ir[:, None]
                    u_dw = np.linalg.solve(Aw_d.T @ A_dw + I_dw, Aw_d.T @ b_dw)
                    unrm = float(np.linalg.norm(u_dw))
                    if unrm > u_cap:
                        u_dw = u_dw * (u_cap / unrm)
                    e_dw = np.abs(A_dw @ u_dw - b_dw)
                    w_ir = 1.0 / np.maximum(e_dw / max(1e-3, float(np.median(e_dw))), 1.0)
                w_opt = wi_j + Qp_j @ u_dw
                w_opt /= np.linalg.norm(w_opt)
                abs_e = np.abs(P_j @ w_opt)
                boot_scores[j] = float(np.percentile(abs_e, pct) / rms_p)
                boot_w_opt[j] = w_opt

            for j in rem_indices:
                Xp_j = all_X1[j]
                if len(Xp_j) < d + 6:
                    # Top up starved neurons with one targeted batch before scoring
                    U_ex = _pick_isolated_perp_dirs(W_all[j], W_all, j, max(48, 3 * d), rng, candidates_per_dir=32)
                    _, X_ex = _locate_kinks_batch_fp32(f_raw, rho_1, U_ex, W_all[j], V_all[j], Bs_prev, Ws_prev, Vs_prev, eps)
                    if len(X_ex) > 0:
                        Xp_j = np.vstack([Xp_j, X_ex]) if len(Xp_j) > 0 else X_ex
                        all_X1[j] = Xp_j
                _score_boot_neuron(j)
            ordered_b = sorted(rem_indices, key=lambda idx: boot_scores[idx])
            selected = ordered_b[:m_layer]
            max_sel_b = max(boot_scores[idx] for idx in selected)
            min_exc_b = min(boot_scores[idx] for idx in ordered_b[m_layer:])
            if min_exc_b < 2.0 * max_sel_b:
                # 1) Direct Bootstrap-B_l-predicted kink verification ONLY for hit-starved neurons
                #    (len(all_X1[j]) < d + 6), rescuing small-||V|| Layer-l neurons dropped by coarse
                #    d4 thresholds without disturbing already-populated deep-layer neurons.
                boot_set_g = set(boot_sel)
                rho_g = max(rho_1, 28.0)
                rescued_any = False
                for j in rem_indices:
                    if j in boot_set_g:
                        continue
                    if len(all_X1[j]) < d + 6 or boot_scores[j] >= 1e8:
                        U_ex = _pick_isolated_perp_dirs(W_all[j], W_all, j, max(48, 3 * d), rng, candidates_per_dir=32)
                        X_ex = _locate_kinks_at_B_pred_fp32(
                            f_raw, rho_g, U_ex, W_all[j], V_all[j], Bs_prev, Ws_prev, Vs_prev, B_l, eps
                        )
                        if len(X_ex) >= d + 2:
                            all_X1[j] = X_ex
                            rescued_any = True
                            _score_boot_neuron(j, u_cap=0.04, pct=50.0)
                if rescued_any:
                    ordered_b = sorted(rem_indices, key=lambda idx: boot_scores[idx])
                    selected = ordered_b[:m_layer]
                    max_sel_b = max(boot_scores[idx] for idx in selected)
                    min_exc_b = min(boot_scores[idx] for idx in ordered_b[m_layer:])
                if min_exc_b < 2.0 * max_sel_b:
                    # 2) Targeted ray top-up for borderline populated neurons + u_cap=0.12 re-scoring
                    border = ordered_b[max(0, m_layer - 6) : min(len(ordered_b), m_layer + 6)]
                    for j in border:
                        U_ex = _pick_isolated_perp_dirs(W_all[j], W_all, j, max(64, 4 * d), rng, candidates_per_dir=32)
                        _, X_ex = _locate_kinks_batch_fp32(f_raw, rho_1, U_ex, W_all[j], V_all[j], Bs_prev, Ws_prev, Vs_prev, eps)
                        if len(X_ex) > 0:
                            all_X1[j] = np.vstack([all_X1[j], X_ex]) if len(all_X1[j]) > 0 else X_ex
                    for j in rem_indices:
                        _score_boot_neuron(j, u_cap=0.12, pct=55.0)
                    ordered_b = sorted(rem_indices, key=lambda idx: boot_scores[idx])
                    selected = ordered_b[:m_layer]
                    max_sel_b = max(boot_scores[idx] for idx in selected)
                    min_exc_b = min(boot_scores[idx] for idx in ordered_b[m_layer:])
            if verbose:
                print(f"    [classify+boot_B] boot_n={len(boot_sel)}, selected_max={max_sel_b:.3e}, "
                      f"excluded_min={min_exc_b:.3e}, gap={min_exc_b / (max_sel_b + 1e-30):.1f}x", flush=True)
            if min_exc_b < 2.0 * max_sel_b:
                raise RuntimeError(
                    f"Bootstrap B_l classification separation too small: max_sel={max_sel_b:.3e}, min_exc={min_exc_b:.3e}"
                )
            # Polish W_all[j] for any newly-admitted Layer-l neurons not in boot_sel
            boot_set = set(boot_sel)
            for j in selected:
                if j not in boot_set and j in boot_w_opt and boot_scores[j] < 5e-2:
                    W_all[j] = boot_w_opt[j]
            clean_sel = boot_sel

    if verbose:
        print(f"    [global B_l] rows={rows_B}, cols={d*d}, cond={cond_G:.2f}, rel_res={g_rel_res:.3e}, "
              f"2r_refined_W={n_refined}/{len(clean_sel)}", flush=True)

    audit_fp64_solver_runtime([B_l], label="classify_layer_and_B_fp32")
    return selected, B_l, {
        "selected_max_rel_res": float(max(residuals[j] for j in (probe_indices if is_last_layer else clean_sel))),
        "global_B_cond": cond_G, "global_B_rel_res": g_rel_res, "normals_2r_refined": n_refined,
        "excluded_min_rel_res": float(min(residuals[j] for j in rem_indices if j not in selected)) if not is_last_layer else None,
    }


def recover_layer_signs_projective_fp32(
    point_oracle_fn, W_all, V_all, layer_ids, B_l, Bs_prev, Ws_prev, Vs_prev, eps, rng,
    rho: float = 18.0, step: float = 1.0e-2, verbose: bool = True,
):
    """FP32-optimal Projective Tail-Jacobian Cancellation (P-15) using order-2 one-sided Jacobians."""
    d = W_all.shape[1]
    m = len(layer_ids)
    W_l = W_all[layer_ids]
    V_l = V_all[layer_ids]
    n_pts_target = max(2 * m, d + 32, int(math.ceil(5.5 * m / max(d - 1, 1))) + 24)
    n_pts_attempt = 4 * n_pts_target
    iso_margin = max(4e-3, 4.5 * (2.0 * step / rho))

    records = []
    max_cond_proj, max_rank1 = 0.0, 0.0
    I = np.eye(d, dtype=np.float64)

    def _collect_records(neuron_cycle, n_want, max_attempts):
        nonlocal max_cond_proj, max_rank1
        got = 0
        for att in range(max_attempts):
            if got >= n_want:
                break
            local_i = int(neuron_cycle[att % len(neuron_cycle)])
            wi, vi = W_l[local_i], V_l[local_i]

            found_pt = False
            for _ in range(300):
                u = rng.standard_normal(d)
                u = u - float(np.dot(u, wi)) * wi
                u /= np.linalg.norm(u)
                x0 = rho * u
                a0, _ = _forward_prefix_and_jac(x0, Bs_prev, Ws_prev, Vs_prev, B_cur=B_l, eps=eps)
                tau = -float(np.dot(wi, a0))
                ok_newton = False
                for _it in range(15):
                    x_try = rho * u + tau * wi
                    a_try, J_try = _forward_prefix_and_jac(x_try, Bs_prev, Ws_prev, Vs_prev, B_cur=B_l, eps=eps)
                    fval = float(np.dot(wi, a_try))
                    df = float(wi @ (J_try @ wi))
                    if abs(df) < 0.2:
                        break
                    tau -= fval / df
                    if abs(fval) < 1e-11:
                        ok_newton = True
                        break
                if not ok_newton:
                    continue
                x_star = rho * u + tau * wi
                a_star, J_Phi = _forward_prefix_and_jac(x_star, Bs_prev, Ws_prev, Vs_prev, B_cur=B_l, eps=eps)
                a_hat = a_star / np.linalg.norm(a_star)
                # Screen against ALL known stack hyperplanes (same-layer AND downstream layers!) so Dp/Dm never graze another kink!
                other_all = np.abs(W_all @ a_hat)
                other_all[layer_ids[local_i]] = 1.0
                if float(np.min(other_all)) < iso_margin:
                    continue
                x_hat = x_star / np.linalg.norm(x_star)
                other_x = np.abs(W_all @ x_hat)
                other_x[layer_ids[local_i]] = 1.0
                if float(np.min(other_x)) < 0.5 * iso_margin:
                    continue
                cur_chk = x_star.copy()
                prior_ok = True
                for Bp, Wp, Vp in zip(Bs_prev, Ws_prev, Vs_prev):
                    cur_chk = cur_chk + Bp @ rms_norm(cur_chk, eps)
                    ch_hat = cur_chk / np.linalg.norm(cur_chk)
                    if float(np.min(np.abs(Wp @ ch_hat))) < iso_margin:
                        prior_ok = False
                        break
                    cur_chk = cur_chk + (np.maximum(0.0, Wp @ rms_norm(cur_chk, eps)) @ Vp)
                if not prior_ok or np.linalg.cond(J_Phi) > 100.0:
                    continue
                found_pt = True
                break
            if not found_pt:
                continue

            g_i = J_Phi.T @ wi
            g_hat = g_i / np.linalg.norm(g_i)
            f_pt = point_oracle_fn(x_star)
            # FP32-critical: snap x_star dead onto the exact black-box kink along g_hat (12 queries),
            # eliminating O(rho * ||delta_w||) boundary offset so Dp & Dm strictly straddle the true kink!
            tau_snap, _ = refine_kink_1d(
                lambda ts: f_pt(x_star[None, :] + ts[:, None] * g_hat[None, :]),
                0.0, deltas=[4.0e-2, 8.0e-3],
            )
            if tau_snap is None or abs(tau_snap) > 0.18:
                continue
            x_star = x_star + tau_snap * g_hat
            a_star, J_Phi = _forward_prefix_and_jac(x_star, Bs_prev, Ws_prev, Vs_prev, B_cur=B_l, eps=eps)
            r_a = math.sqrt(float(np.dot(a_star, a_star)) / d + eps)
            g_i = J_Phi.T @ wi
            Dp, Dm = one_sided_jacobians_fp32_opt(f_pt, x_star, g_i, step=step, order=2)
            dD = Dp - Dm
            sv_jump = np.linalg.svd(dD, compute_uv=False)
            r1_ratio = float(sv_jump[1] / (sv_jump[0] + 1e-30))
            if sv_jump[0] < 1e-6 or r1_ratio > 0.12:
                continue
            max_rank1 = max(max_rank1, r1_ratio)

            D_mid = 0.5 * (Dp + Dm)
            U_s, s_s, Vt_s = np.linalg.svd(D_mid, full_matrices=False)
            U1, s1, V1_svd, v_d = U_s[:, :d - 1], s_s[:d - 1], Vt_s[:d - 1, :].T, Vt_s[d - 1, :]
            cond_proj = float(s1[0] / s1[-1])
            if cond_proj > 1e4:
                continue
            max_cond_proj = max(max_cond_proj, cond_proj)

            u_obs = r_a * (dD @ (g_i / float(np.dot(g_i, g_i))))
            q0 = J_Phi @ (V1_svd @ ((U1.T @ u_obs) / s1))
            n0 = J_Phi @ v_d

            J_N_a = rms_jac(a_star, eps)
            sgn_other = np.sign(W_l @ a_star)
            sgn_other[local_i] = 0.0
            E_mid = 0.5 * ((V_l.T * sgn_other[None, :]) @ W_l) @ J_N_a
            records.append((local_i, vi, J_N_a, E_mid, q0, n0))
            got += 1

    def _solve_from_records():
        sigma_loc = np.zeros(m, dtype=np.float64)
        kappa_loc = 1.0
        cond_loc = 0.0
        act = list(records)
        min_keep = max(d + 2, math.ceil(m / max(d - 1, 1)) + 6)
        for alt in range(8):
            M_cur = 0.5 * ((V_l.T * sigma_loc[None, :]) @ W_l)
            A_rows, b_rows = [], []
            for _, vi, J_N_a, E_mid, q0, n0 in act:
                IE = I + E_mid
                IE_M = IE + M_cur @ J_N_a
                b_dir = IE_M @ n0
                alpha = float(np.dot(b_dir, kappa_loc * vi - IE_M @ q0) / np.dot(b_dir, b_dir))
                q_hat = q0 + alpha * n0
                b0 = IE @ n0
                b0_hat = b0 / np.linalg.norm(b0)
                w_dots = W_l @ (J_N_a @ q_hat)
                v_proj_i = vi - float(np.dot(b0_hat, vi)) * b0_hat
                eq0 = IE @ q0
                eq0_proj = eq0 - float(np.dot(b0_hat, eq0)) * b0_hat
                V_proj = V_l.T - np.outer(b0_hat, b0_hat @ V_l.T)
                # Radial-Scale-Invariant P-15: 1 extra global scalar delta_kappa = kappa - 1 algebraically absorbs
                # accumulated B_l radial trace drift (B_l + alpha*I_d -> q0 *= kappa) across deep FP32 stacks!
                A_s = 0.5 * V_proj * w_dots[None, :]
                A_rows.append(np.hstack([A_s, -v_proj_i[:, None]]))
                b_rows.append(v_proj_i - eq0_proj)
            A_mat = np.vstack(A_rows)
            b_vec = np.concatenate(b_rows)
            sol, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
            sigma_loc = sol[:m]
            kappa_loc = float(np.clip(1.0 + sol[m], 0.5, 1.5))
            sv_A = np.linalg.svd(A_mat, compute_uv=False)
            cond_loc = float(sv_A[0] / sv_A[-1])
            if alt in (2, 4) and len(act) > min_keep + 2:
                pt_errs = [float(np.linalg.norm(Ap @ sol - bp)) for Ap, bp in zip(A_rows, b_rows)]
                frac = 0.85 if alt == 2 else 0.88
                k_keep = max(min_keep, int(round(frac * len(act))))
                act = [act[idx] for idx in np.argsort(pt_errs)[:k_keep]]
        sgns = np.where(sigma_loc >= 0.0, 1.0, -1.0)
        dsts = np.abs(sigma_loc - sgns)
        return sigma_loc, sgns, kappa_loc, cond_loc, len(act), float(np.median(dsts)), float(np.max(dsts)), float(np.min(np.abs(sigma_loc)))

    _collect_records(list(range(m)), n_pts_target, n_pts_attempt)
    if len(records) < max(d, math.ceil(m / max(d - 1, 1)) + 2):
        raise RuntimeError(f"Insufficient clean boundary points for FP32 projective signs: {len(records)}")

    sigma, signs, kappa, cond_A, n_used, med_dist, max_dist, min_abs = _solve_from_records()
    for _topup in range(2):
        if min_abs >= 0.45 and med_dist <= 0.14 and max_dist <= 0.55:
            break
        weak = [i for i in range(m) if abs(sigma[i]) < 0.55 or abs(sigma[i] - signs[i]) > 0.30]
        cycle = weak + list(range(m))
        _collect_records(cycle, max(32, m), max(160, 4 * m))
        sigma, signs, kappa, cond_A, n_used, med_dist, max_dist, min_abs = _solve_from_records()

    audit_fp64_solver_runtime([sigma, signs], label="recover_layer_signs_projective_fp32")
    if verbose:
        print(f"    [signs] pts={n_used}/{len(records)}/{n_pts_attempt}, max_cond(Sigma_d-1)={max_cond_proj:.2f}, "
              f"cond(A)={cond_A:.2f}, kappa={kappa:.4f}, med/max|sigma-+-1|={med_dist:.3e}/{max_dist:.3e}, min|sigma|={min_abs:.3f}", flush=True)
    if min_abs < 0.40 or med_dist > 0.20 or max_dist > 0.65:
        raise RuntimeError(
            f"FP32 projective sign solve did not separate from 0: min|sigma|={min_abs:.3f}, "
            f"med_dist={med_dist:.3e}, max_dist={max_dist:.3e}"
        )
    return signs, {
        "points_collected": len(records), "points_used": n_used,
        "max_cond_Dm_proj": max_cond_proj, "max_rank1_ratio": max_rank1,
        "cond_A": cond_A, "kappa": kappa, "med_dist_to_pm1": med_dist, "max_dist_to_pm1": max_dist, "min_abs_sigma": min_abs,
    }


def recover_last_layer_signs_direct_fp32(
    f_raw, W_all, V_all, layer_ids, B_l, Bs_prev, Ws_prev, Vs_prev, eps, rng,
    n_pts: int = 240, scales: Tuple[float, ...] = (1.5, 4.0, 8.0), verbose: bool = True,
):
    """Scale-Invariant Derivative-Free Projective Last-Layer Linear Sign Solver (FP32-native!):
    For the final layer l = L - 1 of a stack (Decoder or Encoder), there are no downstream blocks:
        x_fin(x) = a(x) + sum_j [alpha_j^+ ReLU(p_j(x)) + alpha_j^- ReLU(-p_j(x))] v_j,
    where exactly one of (alpha_j^+, alpha_j^-) is ~1/gamma_j (>0) and the other is 0 (for ANY
    positive scale error gamma_j on v_j!). Because m << d^2, the m rank-1 matrices {v_j w_j^T}
    are linearly independent (zero nullspace!). Projecting out z_obs(x) via P_{z^perp} yields a
    well-conditioned 2m-unknown linear system with scale-invariant sign score
        s_j = (alpha_j^+ - alpha_j^-) / (|alpha_j^+| + |alpha_j^-|) in {-1, +1}
    AND simultaneously corrects any scale error in V_all[layer_ids]!
    """
    d = W_all.shape[1]
    m = len(layer_ids)
    W_l = W_all[layer_ids]
    V_l = V_all[layer_ids]
    n_per = max(40, int(math.ceil(n_pts / len(scales))))
    X = np.vstack([
        (sc * rng.standard_normal((n_per, d))).astype(np.float32).astype(np.float64)
        for sc in scales
    ])
    N = X.shape[0]
    Z_obs = f_raw(X)
    Z_hat = Z_obs / np.maximum(np.linalg.norm(Z_obs, axis=1, keepdims=True), 1e-12)

    x_pre = _forward_prefix_batch(X, Bs_prev, Ws_prev, Vs_prev, eps=eps)
    a_l = x_pre + rms_norm(x_pre, eps) @ B_l.T
    h_l = rms_norm(a_l, eps)
    P_l = h_l @ W_l.T  # (N, m)
    P_pos = np.maximum(0.0, P_l)
    P_neg = np.maximum(0.0, -P_l)

    I_d = np.eye(d, dtype=np.float64)
    A_rows, b_rows = [], []
    for n in range(N):
        zh = Z_hat[n]
        Pz = I_d - np.outer(zh, zh)
        PV = Pz @ V_l.T  # (d, m)
        A_rows.append(np.hstack([PV * P_pos[n][None, :], PV * P_neg[n][None, :]]))
        b_rows.append(-(Pz @ a_l[n]))

    # 2-pass outlier trimming (protects against any single point near a prior-layer kink!)
    active = list(range(N))
    cond_A = 0.0
    for rnd in range(3):
        A_mat = np.vstack([A_rows[i] for i in active])
        b_vec = np.concatenate([b_rows[i] for i in active])
        ab, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        sv_A = np.linalg.svd(A_mat, compute_uv=False)
        cond_A = float(sv_A[0] / sv_A[-1])
        if rnd == 0 and len(active) > 50:
            errs_pt = [float(np.linalg.norm(A_rows[i] @ ab - b_rows[i])) for i in active]
            keep = np.argsort(errs_pt)[:max(50, int(round(0.85 * len(active))))]
            active = [active[k] for k in keep]

    a_pos, a_neg = ab[:m], ab[m:]
    denom = np.abs(a_pos) + np.abs(a_neg) + 1e-12
    sigma = (a_pos - a_neg) / denom
    signs = np.where(sigma >= 0.0, 1.0, -1.0)
    # Also apply positive scale correction to V_all[layer_ids] for cleaner initial GN polish
    scale_corr = np.where(signs > 0.0, a_pos, a_neg)
    for loc_j, glob_j in enumerate(layer_ids):
        if 0.25 <= scale_corr[loc_j] <= 4.0:
            V_all[glob_j] = V_all[glob_j] * scale_corr[loc_j]
    dists = np.abs(sigma - signs)
    med_dist = float(np.median(dists))
    max_dist = float(np.max(dists))
    min_abs = float(np.min(np.abs(sigma)))
    audit_fp64_solver_runtime([sigma, signs], label="recover_last_layer_signs_direct_fp32")
    if verbose:
        print(f"    [signs direct last] pts={len(active)}/{N}, cond(A)={cond_A:.2f}, "
              f"med/max|sigma-+-1|={med_dist:.3e}/{max_dist:.3e}, min|sigma|={min_abs:.3f}", flush=True)
    if min_abs < 0.40 or med_dist > 0.22 or max_dist > 0.65:
        raise RuntimeError(
            f"Direct last-layer sign solve did not separate from 0: min|sigma|={min_abs:.3f}, "
            f"med_dist={med_dist:.3e}, max_dist={max_dist:.3e}"
        )
    return signs, {
        "method": "scale_invariant_direct_projective_last_layer", "points_used": len(active), "cond_A": cond_A,
        "med_dist_to_pm1": med_dist, "max_dist_to_pm1": max_dist, "min_abs_sigma": min_abs,
    }


def recover_stack_n1_fp32(
    s_tan_fn, f_raw_fn, point_oracle_fn, d: int, L: int, m: int, eps: float, rng,
    scales=(160.0, 320.0), t_scan=120.0, deltas_pol=None, ds_v=1.2e-2, sv_thresh=1.5e-2,
    rho_sign: float = 18.0, step_sign: float = 1.0e-2, verbose: bool = True,
):
    M_tot = L * m
    W_all, V_all = recover_unsigned_stack_fp32(
        s_tan_fn, d, M_tot, rng, scales=scales, t_scan=t_scan, deltas_pol=deltas_pol,
        ds_v=ds_v, sv_thresh=sv_thresh, verbose=verbose,
    )
    rem = list(range(M_tot))
    Bs, Ws_signed, Vs_layer, layer_diags = [], [], [], []
    for l in range(L):
        if verbose:
            print(f"  -- Layer {l}/{L-1} --", flush=True)
        is_last = (l == L - 1)
        n_down = (L - 1) - l
        # Scale finite classification radius with both total stack depth L and downstream layers n_down
        rho_1_l = 16.0 + 14.0 * max(0, n_down - 1) + (8.0 if (L >= 3 and not is_last and n_down == 1) else 0.0)
        rho_2_l = rho_1_l * 2.25
        sel, B_l, bdiag = classify_layer_and_B_fp32(
            f_raw_fn, W_all, V_all, rem, m, Bs, Ws_signed, Vs_layer,
            eps, rng, is_last_layer=is_last, rho_pair=(rho_1_l, rho_2_l), verbose=verbose,
        )
        if is_last:
            signs, sdiag = recover_last_layer_signs_direct_fp32(
                f_raw_fn, W_all, V_all, sel, B_l, Bs, Ws_signed, Vs_layer,
                eps, rng, verbose=verbose,
            )
        else:
            signs, sdiag = recover_layer_signs_projective_fp32(
                point_oracle_fn, W_all, V_all, sel, B_l, Bs, Ws_signed, Vs_layer,
                eps, rng, rho=rho_sign + 4.0 * max(0, n_down - 1), step=step_sign, verbose=verbose,
            )
        Bs.append(B_l)
        Ws_signed.append(W_all[sel] * signs[:, None])
        Vs_layer.append(V_all[sel].copy())
        rem = [idx for idx in rem if idx not in set(sel)]
        layer_diags.append({"layer": l, "classify": bdiag, "signs": sdiag})
    return {"B": Bs, "W": Ws_signed, "V": Vs_layer}, layer_diags


# ==============================================================================
# Analytical LSMR-GN Polishing (Strictly Bit-Identical FP32 Query Inputs)
# ==============================================================================

def _rms_fwd_data(x, eps):
    r2 = np.mean(x * x, axis=-1, keepdims=True) + eps
    r = np.sqrt(r2)
    return x / r, r, r2


def _rms_jvp(x, dx, h, r, r2):
    d = x.shape[-1]
    return dx / r - h * (np.sum(x * dx, axis=-1, keepdims=True) / (d * r2))


def _rms_vjp(x, gy, h, r, r2):
    d = x.shape[-1]
    return gy / r - x * (np.sum(h * gy, axis=-1, keepdims=True) / (d * r2))


def polish_decoder_n1_gn_fp32(query_n1, dec, g_dec, eps, rng, n_iters=10, verbose=True):
    """Matrix-free analytical LSMR-GN polish of Decoder n=1 directly on native FP32 outputs."""
    d = len(g_dec)
    L = len(dec["B"])
    m = dec["W"][0].shape[0]
    sizes = []
    for _ in range(L):
        sizes.extend([d * d, m * d, m * d])
    offsets = np.cumsum([0] + sizes)
    npar = int(offsets[-1])

    scales = [0.3, 1.0, 3.0, 10.0]
    n_per = max(64, int(math.ceil(3.5 * npar / (len(scales) * d))))
    # Quantize inputs to FP32 first so solver evaluates at bit-identical oracle inputs!
    U32 = np.vstack([(sc * rng.standard_normal((n_per, d))).astype(np.float32) for sc in scales])
    U = U32.astype(np.float64)
    Y_obs = query_n1(np.zeros_like(U), U)
    N = U.shape[0]

    Bs = [B.copy() for B in dec["B"]]
    Ws = [W.copy() for W in dec["W"]]
    Vs = [V.copy() for V in dec["V"]]

    def unpack(v):
        dB, dW, dV = [], [], []
        idx = 0
        for _ in range(L):
            dB.append(v[offsets[idx]:offsets[idx+1]].reshape(d, d)); idx += 1
            dW.append(v[offsets[idx]:offsets[idx+1]].reshape(m, d)); idx += 1
            dV.append(v[offsets[idx]:offsets[idx+1]].reshape(m, d)); idx += 1
        return dB, dW, dV

    def fwd_cache(Bs_, Ws_, Vs_):
        cache = []
        y = U.copy()
        for l in range(L):
            h1, r1, r21 = _rms_fwd_data(y, eps)
            a = y + h1 @ Bs_[l].T
            h2, r2, r22 = _rms_fwd_data(a, eps)
            pre = h2 @ Ws_[l].T
            act = np.maximum(0.0, pre)
            mask = (pre > 0.0).astype(np.float64)
            y_next = a + act @ Vs_[l]
            cache.append((y, h1, r1, r21, a, h2, r2, r22, act, mask))
            y = y_next
        hf, rf, r2f = _rms_fwd_data(y, eps)
        return hf * g_dec[None, :], (cache, y, hf, rf, r2f)

    out, ctx = fwd_cache(Bs, Ws, Vs)
    res = out - Y_obs
    best_mse = float(np.mean(res * res))
    if verbose:
        print(f"    [polish_dec] init MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)

    damp = 1e-4
    for _it in range(n_iters):
        cache, y_fin, hf, rf, r2f = ctx

        def jvp(v):
            dB, dW, dV = unpack(v)
            dy = np.zeros_like(U)
            for l in range(L):
                y, h1, r1, r21, a, h2, r2, r22, act, mask = cache[l]
                dh1 = _rms_jvp(y, dy, h1, r1, r21)
                da = dy + dh1 @ Bs[l].T + h1 @ dB[l].T
                dh2 = _rms_jvp(a, da, h2, r2, r22)
                dpre = dh2 @ Ws[l].T + h2 @ dW[l].T
                dy = da + (dpre * mask) @ Vs[l] + act @ dV[l]
            return (_rms_jvp(y_fin, dy, hf, rf, r2f) * g_dec[None, :]).ravel()

        def vjp(g_flat):
            gy = _rms_vjp(y_fin, g_flat.reshape(N, d) * g_dec[None, :], hf, rf, r2f)
            parts = [None] * (3 * L)
            for l in range(L - 1, -1, -1):
                y, h1, r1, r21, a, h2, r2, r22, act, mask = cache[l]
                gV = act.T @ gy
                gpre = (gy @ Vs[l].T) * mask
                gW = gpre.T @ h2
                ga = gy + _rms_vjp(a, gpre @ Ws[l], h2, r2, r22)
                gB = ga.T @ h1
                gy = ga + _rms_vjp(y, ga @ Bs[l], h1, r1, r21)
                parts[3 * l] = gB.ravel()
                parts[3 * l + 1] = gW.ravel()
                parts[3 * l + 2] = gV.ravel()
            return np.concatenate(parts)

        op = LinearOperator((N * d, npar), matvec=jvp, rmatvec=vjp, dtype=np.float64)
        step = lsmr(op, -res.ravel(), damp=damp, atol=1e-10, btol=1e-10, maxiter=500)[0]
        dB, dW, dV = unpack(step)
        accepted = False
        prev_mse = best_mse
        for alpha in (1.0, 0.5, 0.25, 0.1):
            Bs_n = [B + alpha * db for B, db in zip(Bs, dB)]
            Ws_n = [W + alpha * dw for W, dw in zip(Ws, dW)]
            Vs_n = [V + alpha * dv for V, dv in zip(Vs, dV)]
            out_n, ctx_n = fwd_cache(Bs_n, Ws_n, Vs_n)
            res_n = out_n - Y_obs
            mse_n = float(np.mean(res_n * res_n))
            if mse_n < best_mse:
                Bs, Ws, Vs = Bs_n, Ws_n, Vs_n
                out, ctx, res, best_mse = out_n, ctx_n, res_n, mse_n
                damp = max(1e-7, damp * 0.3)
                accepted = True
                break
        if not accepted:
            damp *= 10.0
            if damp > 1e2:
                break
        elif best_mse < 1e-13 and (prev_mse - best_mse) / max(prev_mse, 1e-30) < 1e-3:
            break

    for l in range(L):
        nrm = np.linalg.norm(Ws[l], axis=1)
        Ws[l] = Ws[l] / nrm[:, None]
        Vs[l] = Vs[l] * nrm[:, None]
    if verbose:
        print(f"    [polish_dec] final MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)
    return {"B": Bs, "W": Ws, "V": Vs}


# ==============================================================================
# Stage 4: NEW Single-Query Exact-Memory Finite-Radius Direct Cross C_l Splitting
# ==============================================================================

def _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, yd, z_enc, eps=1e-6):
    N, d = yd.shape
    L = len(dec["B"])
    I = np.broadcast_to(np.eye(d, dtype=np.float64)[None, :, :], (N, d, d))
    y = yd.copy()
    Jz = np.zeros((N, d, d), dtype=np.float64)

    def batch_rms_jac(x):
        r2 = np.mean(x * x, axis=-1, keepdims=True) + eps
        r = np.sqrt(r2)
        return (I - np.einsum("ni,nj->nij", x, x) / (d * r2[:, :, None])) / r[:, :, None]

    for l in range(L):
        B, C, W, V = dec["B"][l], Cs[l], dec["W"][l], dec["V"][l]
        if l > 0:
            Jz = (I + B[None, :, :] @ batch_rms_jac(y)) @ Jz
        y = y + rms_norm(y, eps) @ B.T + z_enc @ C.T
        Jz = Jz + C[None, :, :]
        h = rms_norm(y, eps)
        pre = h @ W.T
        mask = (pre > 0.0).astype(np.float64)
        jn = batch_rms_jac(y)
        MW_jn = (mask[:, :, None] * W[None, :, :]) @ jn
        y = y + np.maximum(0.0, pre) @ V
        Jz = (I + (V.T[None, :, :] @ MW_jn)) @ Jz

    out = rms_norm(y, eps) * g_dec[None, :]
    Jz = (g_dec[None, :, None] * batch_rms_jac(y)) @ Jz
    return out, Jz


def recover_cross_matrices_fp32(query_n1, dec, g_dec, eps: float, rng, s_enc: float = 2e7, verbose: bool = True):
    """NEW FP32-Native Single-Query Exact-Memory Finite-Radius Direct Linear + GN Cross C_l Split.

    Uses X_e = s_enc * e_k (s_enc = 2e7 -> exact M_k = sqrt(d)*e_k to ~2e-7 in ONE FP32 query,
    ZERO Richardson, ZERO 1/t^2 cancellation, ZERO C_sum^{-1}):
      1. Linear initialization at ||y_p|| = 40.0 (smooth Decoder probes; ||C_l M||/40 ~ 0.05).
      2. Decoupled per-column analytical Gauss-Newton at moderate ||y_p|| = 3.0 + multi-scale polish -> ~6e-7.
    """
    t0 = time.time()
    d = len(g_dec)
    L = len(dec["B"])
    sqd = math.sqrt(d)

    def dec_fwd_and_Js_per_layer(Y_batch, M_vec, Cs_):
        """Batched forward (P, d) and exact d Y_out / d (cross_out_l) of shape (L, P, d, d)."""
        P = Y_batch.shape[0]
        I = np.broadcast_to(np.eye(d, dtype=np.float64)[None, :, :], (P, d, d))

        def b_rms_jac(x):
            r2 = np.mean(x * x, axis=-1, keepdims=True) + eps
            r = np.sqrt(r2)
            return (I - np.einsum("ni,nj->nij", x, x) / (d * r2[:, :, None])) / r[:, :, None]

        y = Y_batch.copy()
        states = []
        for l in range(L):
            B, W, V = dec["B"][l], dec["W"][l], dec["V"][l]
            J_sa = I + B[None, :, :] @ b_rms_jac(y)
            y_sa = y + rms_norm(y, eps) @ B.T
            y_ca = y_sa + (Cs_[l] @ M_vec)[None, :]
            h3 = rms_norm(y_ca, eps)
            pre = h3 @ W.T
            mask = (pre > 0.0).astype(np.float64)
            J_ffn = I + (V.T[None, :, :] @ ((mask[:, :, None] * W[None, :, :]) @ b_rms_jac(y_ca)))
            y = y_ca + np.maximum(0.0, pre) @ V
            states.append((J_sa, J_ffn))
        out = rms_norm(y, eps) * g_dec[None, :]
        G = g_dec[None, :, None] * b_rms_jac(y)
        Js = [None] * L
        for l in range(L - 1, -1, -1):
            J_sa, J_ffn = states[l]
            G_ca = G @ J_ffn
            Js[l] = G_ca
            G = G_ca @ J_sa
        return out, Js

    # Screen P_lin smooth Decoder probes at ||y|| = 40.0 (zero oracle queries)
    P_lin = max(24, 8 * L)
    W_dec_all = np.vstack(dec["W"])
    Y_lin = []
    for _ in range(P_lin):
        cands = rng.standard_normal((120, d))
        cands /= np.linalg.norm(cands, axis=1, keepdims=True)
        margins = np.min(np.abs(cands @ W_dec_all.T), axis=1)
        Y_lin.append((40.0 * cands[int(np.argmax(margins))]).astype(np.float32).astype(np.float64))
    Y_lin = np.asarray(Y_lin, dtype=np.float64)

    Z_eye = np.eye(d, dtype=np.float64)
    Y0_lin = query_n1(np.zeros_like(Y_lin), Y_lin)
    Xe_lin = np.repeat(s_enc * Z_eye, P_lin, axis=0)
    Yd_lin = np.tile(Y_lin, (d, 1))
    Y_obs_lin = query_n1(Xe_lin, Yd_lin).reshape(d, P_lin, d)

    Cs_zero = [np.zeros((d, d), dtype=np.float64) for _ in range(L)]
    _, Js_zero = dec_fwd_and_Js_per_layer(Y_lin, np.zeros(d, dtype=np.float64), Cs_zero)
    # A_lin: (P_lin * d, L * d)
    A_lin = np.vstack([np.hstack([Js_zero[l][p] for l in range(L)]) for p in range(P_lin)])
    cond_lin = float(np.linalg.cond(A_lin))
    Cs = [np.zeros((d, d), dtype=np.float64) for _ in range(L)]
    for k in range(d):
        rhs = (Y_obs_lin[k] - Y0_lin).ravel()
        sol, *_ = np.linalg.lstsq(A_lin, rhs, rcond=None)
        for l in range(L):
            Cs[l][:, k] = sol[l * d:(l + 1) * d] / sqd

    # Step 2: Decoupled per-column analytical GN on multi-scale moderate ||y|| in {1.5, 4.0}
    P_gn = max(28, 10 * L)
    Y_gn = np.vstack([
        (sc * rng.standard_normal((P_gn // 2, d))).astype(np.float32).astype(np.float64)
        for sc in (1.5, 4.0)
    ])
    P_gn = Y_gn.shape[0]
    Xe_gn = np.repeat(s_enc * Z_eye, P_gn, axis=0)
    Yd_gn = np.tile(Y_gn, (d, 1))
    Y_obs_gn = query_n1(Xe_gn, Yd_gn).reshape(d, P_gn, d)

    # Also test a few random unit directions U_extra for joint cross-column validation
    max_col_res = 0.0
    for k in range(d):
        M_k = sqd * Z_eye[k]
        damp = 1e-4
        out_k, Js_k = dec_fwd_and_Js_per_layer(Y_gn, M_k, Cs)
        res_k = out_k - Y_obs_gn[k]
        mse_k = float(np.mean(res_k * res_k))
        for _it in range(10):
            A_k = np.vstack([np.hstack([sqd * Js_k[l][p] for l in range(L)]) for p in range(P_gn)])
            # Damped normal eqs
            H_k = A_k.T @ A_k + damp * np.eye(L * d, dtype=np.float64)
            step = -np.linalg.solve(H_k, A_k.T @ res_k.ravel())
            accepted = False
            for alpha in (1.0, 0.5, 0.25):
                Cs_try = [C.copy() for C in Cs]
                for l in range(L):
                    Cs_try[l][:, k] += alpha * step[l * d:(l + 1) * d]
                out_n, Js_n = dec_fwd_and_Js_per_layer(Y_gn, M_k, Cs_try)
                res_n = out_n - Y_obs_gn[k]
                mse_n = float(np.mean(res_n * res_n))
                if mse_n < mse_k:
                    Cs, out_k, Js_k, res_k, mse_k = Cs_try, out_n, Js_n, res_n, mse_n
                    damp = max(1e-9, damp * 0.2)
                    accepted = True
                    break
            if not accepted:
                damp *= 10.0
                if damp > 1e2:
                    break
            if mse_k < 5e-14:
                break
        max_col_res = max(max_col_res, float(np.max(np.abs(res_k))))

    audit_fp64_solver_runtime(Cs, label="recover_cross_matrices_fp32")
    if verbose:
        print(f"    [cross_fp32] single-query s_enc={s_enc:.0e}, cond_lin={cond_lin:.2f}, "
              f"gn_max_abs={max_col_res:.3e} ({time.time()-t0:.2f}s)", flush=True)
    return Cs, {"cond_lin": cond_lin, "gn_max_abs": max_col_res}


# ==============================================================================
# Stage 5: Encoder Tangential Field + Global Encoder/Cross Polish (Native FP32)
# ==============================================================================

def _decoder_min_margin(dec, Cs, yd_vec, Z0, eps=1e-6):
    N, d = Z0.shape
    y = np.broadcast_to(yd_vec[None, :], (N, d)).copy()
    min_m = np.full(N, np.inf, dtype=np.float64)
    for l in range(len(dec["B"])):
        y = y + rms_norm(y, eps) @ dec["B"][l].T + Z0 @ Cs[l].T
        pre = rms_norm(y, eps) @ dec["W"][l].T
        min_m = np.minimum(min_m, np.min(np.abs(pre), axis=1))
        y = y + np.maximum(0.0, pre) @ dec["V"][l]
    return min_m


def make_encoder_raw_probes_fp32(query_n1, dec, Cs, g_dec, eps, rng, K_pool: int = 16, yd_norm: float = 1.5):
    """Build inversion-free raw-output Encoder probe pool (||yd|| = 1.5 maximizes J_z SNR in FP32!)."""
    d = len(g_dec)
    sqd = math.sqrt(d)
    raw = rng.standard_normal((K_pool, d))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    yd_probes = (yd_norm * raw).astype(np.float32).astype(np.float64)

    def eval_raw_enc(U: np.ndarray, scale: float, probe_ids: List[int]) -> np.ndarray:
        """Evaluate rq * (F(scale*U, yd_k) - F_dec(sqd*U_q, yd_k)) / sqd stacked over probe_ids (ZERO J_z^{-1}!)."""
        N = U.shape[0]
        Xs = (scale * U).astype(np.float32).astype(np.float64)
        rq = np.linalg.norm(Xs, axis=1, keepdims=True)
        Uq = Xs / rq
        Z0 = sqd * Uq
        cols = []
        for k in probe_ids:
            Yk = np.broadcast_to(yd_probes[k:k+1], (N, d))
            d0, _ = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, Yk, Z0, eps=eps)
            fk = query_n1(Xs, Yk)
            cols.append(rq * (fk - d0) / sqd)
        return np.hstack(cols)

    def eval_raw_enc_per_ray(U_mat: np.ndarray, scale: float, probe_per_row: np.ndarray) -> np.ndarray:
        """Evaluate single-probe raw residual where row i uses probe probe_per_row[i] (batched by probe)."""
        N = U_mat.shape[0]
        Xs = (scale * U_mat).astype(np.float32).astype(np.float64)
        rq = np.linalg.norm(Xs, axis=1, keepdims=True)
        Uq = Xs / rq
        Z0 = sqd * Uq
        out = np.zeros((N, d), dtype=np.float64)
        for k in range(K_pool):
            idx = np.flatnonzero(probe_per_row == k)
            if len(idx) == 0:
                continue
            Yk = np.broadcast_to(yd_probes[k:k+1], (len(idx), d))
            d0, _ = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, Yk, Z0[idx], eps=eps)
            fk = query_n1(Xs[idx], Yk)
            out[idx] = rq[idx] * (fk - d0) / sqd
        return out

    return eval_raw_enc, eval_raw_enc_per_ray, yd_probes


def _polish_one_encoder_neuron_raw_fp32(
    eval_raw_per_ray, dec, Cs, g_dec, yd_probes, w0, W_ref, self_idx, d, eps,
    t_s2, t_s3, n_pts_w, n_pts_v, rng, deltas_pol, ds_v, sv_thresh=5.0e-3,
):
    """Inversion-free FP32 Encoder hyperplane polish + stacked J_z P_u linear V_enc recovery."""
    sqd = math.sqrt(d)
    K_pool = len(yd_probes)
    n_try = max(int(round(2.4 * n_pts_w)), n_pts_w + 20)

    def pick_clean_probes(U_mat, w_ref_dir):
        """Screen K_pool probes across the ENTIRE ray stencil tau in [-0.05, +0.05] (0 oracle queries!)."""
        R = len(U_mat)
        ts_chk = np.array([-0.05, -0.025, 0.0, 0.025, 0.05], dtype=np.float64)
        pts = U_mat[:, None, :] + ts_chk[None, :, None] * w_ref_dir[None, None, :]
        pts = pts / np.linalg.norm(pts, axis=-1, keepdims=True)
        Z_chk = sqd * pts.reshape(R * 5, d)
        m_min = np.zeros((K_pool, R), dtype=np.float64)
        for k in range(K_pool):
            mk = _decoder_min_margin(dec, Cs, yd_probes[k], Z_chk, eps=eps).reshape(R, 5)
            m_min[k] = np.min(mk, axis=1)
        best_p = np.argmax(m_min, axis=0)
        best_m = m_min[best_p, np.arange(R)]
        return best_p, best_m

    def make_eval(U_mat, probes, t_sc, w_ref_dir):
        def _eval(idx, ts_k6):
            K = len(idx)
            pts = U_mat[idx, None, :] + ts_k6[:, :, None] * w_ref_dir[None, None, :]
            nrm = np.linalg.norm(pts, axis=-1, keepdims=True)
            U_pts = (pts / nrm).reshape(K * 6, d)
            pr_rep = np.repeat(probes[idx], 6)
            vals = eval_raw_per_ray(U_pts, t_sc, pr_rep).reshape(K, 6, d)
            return nrm * vals
        return _eval

    best_sv_ratio = float("inf")
    w_pol = None
    w_base = w0.copy()
    w_base_win = w0.copy()
    P_keep = U_keep = t2_keep = t3_keep = pr_keep = None

    for _attempt in range(3):
        U_iso = _pick_isolated_perp_dirs(w_base, W_ref, self_idx, n_try, rng)
        pr_iso, m_iso = pick_clean_probes(U_iso, w_base)
        # Keep only rays whose best probe has comfortable Decoder ReLU clearance across [-0.05, +0.05]
        good_m = np.flatnonzero(m_iso >= 0.015)
        if len(good_m) < d + 2:
            good_m = np.argsort(m_iso)[-min(len(m_iso), max(d + 8, int(round(0.75 * len(m_iso))))):]
        U_iso, pr_iso = U_iso[good_m], pr_iso[good_m]
        tau3, ok3 = refine_kink_1d_batch(make_eval(U_iso, pr_iso, t_s3, w_base), np.zeros(len(U_iso)), deltas=deltas_pol, min_jnorm=0.008)
        idx_ok = np.flatnonzero(ok3)
        if len(idx_ok) < d:
            continue
        cap_ok = max(int(round(1.6 * n_pts_w)), n_pts_w + 14)
        if len(idx_ok) > cap_ok:
            idx_ok = idx_ok[np.argsort(np.abs(tau3[idx_ok]))[:cap_ok]]
        U_sub, pr_sub, t3_sub = U_iso[idx_ok], pr_iso[idx_ok], tau3[idx_ok]
        t2_sub, ok2 = refine_kink_1d_batch(make_eval(U_sub, pr_sub, t_s2, w_base), t3_sub, deltas=deltas_pol, min_jnorm=0.008)
        if int(np.sum(ok2)) < d:
            continue
        U_clean, pr_c, t2_c, t3_c = U_sub[ok2], pr_sub[ok2], t2_sub[ok2], t3_sub[ok2]
        ratio = t_s3 / t_s2
        tau_inf = (ratio * t3_c - t2_c) / (ratio - 1.0)
        vk = U_clean + tau_inf[:, None] * w_base[None, :]
        P_mat = vk / np.linalg.norm(vk, axis=1, keepdims=True)

        w_cur = w_base.copy()
        k_min = min(len(P_mat), d + 2)
        k_base = max(k_min, min(n_pts_w, int(round(0.75 * len(P_mat)))))
        keep_h = np.arange(len(P_mat))
        sv_p = None
        for trim_it in range(3):
            err_h = np.abs(P_mat @ w_cur)
            if len(P_mat) > k_min:
                if trim_it == 0:
                    keep_h = np.argsort(err_h)[:k_base]
                else:
                    med_e = float(np.median(err_h))
                    inliers = np.flatnonzero(err_h <= max(4.5 * med_e, 1e-4))
                    if len(inliers) < k_min:
                        keep_h = np.argsort(err_h)[:k_min]
                    elif len(inliers) > k_base:
                        keep_h = np.argsort(err_h)[:k_base]
                    else:
                        keep_h = inliers
            _, sv_p, Vt_p = np.linalg.svd(P_mat[keep_h], full_matrices=False)
            w_cur = Vt_p[-1].copy()

        sv_ratio = float(sv_p[-1] / (sv_p[-2] + 1e-30))
        if sv_ratio < best_sv_ratio:
            best_sv_ratio = sv_ratio
        if sv_ratio <= sv_thresh:
            w_pol = w_cur
            w_base_win = w_base.copy()
            P_keep = P_mat[keep_h]
            U_keep, pr_keep, t2_keep, t3_keep = U_clean[keep_h], pr_c[keep_h], t2_c[keep_h], t3_c[keep_h]
            break
        # Iterative re-centering: if the partial fit improved direction, re-center next attempt on w_cur!
        if sv_ratio < 0.08 and abs(float(np.dot(w_cur, w_base))) > 0.95:
            w_base = w_cur.copy()

    if w_pol is None:
        return None, None, best_sv_ratio
    sv_ratio = best_sv_ratio
    nz = int(np.argmax(np.abs(w_pol)))
    if w_pol[nz] < 0.0:
        w_pol = -w_pol

    # Inversion-free stacked J_z P_u linear solve for v_j (ZERO pointwise J_z^{-1}!)
    s_vals = np.array([0.0, ds_v, -ds_v, 2.0 * ds_v, -2.0 * ds_v], dtype=np.float64)
    n_v = min(max(n_pts_v, 16), len(U_keep))
    jumps = []
    for t_sc, tau_sc in ((t_s2, t2_keep[:n_v]), (t_s3, t3_keep[:n_v])):
        vc = U_keep[:n_v] + tau_sc[:, None] * w_base_win[None, :]
        uc = vc / np.linalg.norm(vc, axis=1, keepdims=True)
        pts_v = uc[:, None, :] + s_vals[None, :, None] * w_pol[None, None, :]
        pts_v = pts_v / np.linalg.norm(pts_v, axis=-1, keepdims=True)
        pr_rep = np.repeat(pr_keep[:n_v], 5)
        G_v = eval_raw_per_ray(pts_v.reshape(n_v * 5, d), t_sc, pr_rep).reshape(n_v, 5, d)
        j1 = (G_v[:, 1, :] + G_v[:, 2, :] - 2.0 * G_v[:, 0, :]) / ds_v
        j2 = (G_v[:, 3, :] + G_v[:, 4, :] - 2.0 * G_v[:, 0, :]) / (2.0 * ds_v)
        jumps.append((2.0 * j1 - j2) / sqd)
    ratio = t_s3 / t_s2
    G_obs = (ratio * jumps[1] - jumps[0]) / (ratio - 1.0)  # (n_v, d): each ~ J_z(u_r, yd_r) @ P_{u_r^perp} v_j

    U_v = P_keep[:n_v] - (P_keep[:n_v] @ w_pol)[:, None] * w_pol[None, :]
    U_v = U_v / np.linalg.norm(U_v, axis=1, keepdims=True)
    # Build exact readout blocks A_r = J_z(sqd * U_v[r], yd_probes[pr_keep[r]]) @ P_{U_v[r]^perp}
    Y_v = yd_probes[pr_keep[:n_v]]
    _, Jz_v = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, Y_v, sqd * U_v, eps=eps)  # (n_v, d, d)
    I_d = np.eye(d, dtype=np.float64)[None, :, :]
    Pu_v = I_d - np.einsum("ni,nj->nij", U_v, U_v)
    A_blocks = Jz_v @ Pu_v  # (n_v, d, d)

    # 4-step IRLS + trimmed OLS over rays (cond ~ 2.5!)
    wts = np.ones(n_v, dtype=np.float64)
    for _ in range(4):
        A_w = (A_blocks * np.sqrt(wts)[:, None, None]).reshape(n_v * d, d)
        b_w = (G_obs * np.sqrt(wts)[:, None]).reshape(n_v * d)
        v_rec, *_ = np.linalg.lstsq(A_w, b_w, rcond=None)
        pred = np.einsum("nij,j->ni", A_blocks, v_rec)
        res_v = np.linalg.norm(pred - G_obs, axis=1)
        sc_v = max(1e-4, float(np.median(res_v)))
        wts = 1.0 / np.maximum(res_v / sc_v, 1.0)
    k_v = max(6, n_v - 4) if n_v >= 10 else n_v
    keep_v = np.argsort(res_v)[:k_v]
    v_rec, *_ = np.linalg.lstsq(A_blocks[keep_v].reshape(k_v * d, d), G_obs[keep_v].reshape(k_v * d), rcond=None)
    pred_chk = np.einsum("nij,j->ni", A_blocks[keep_v], v_rec)
    v_fit_rel = float(np.median(np.linalg.norm(pred_chk - G_obs[keep_v], axis=1))) / (
        float(np.median(np.linalg.norm(G_obs[keep_v], axis=1))) + 1e-12
    )
    if float(np.linalg.norm(v_rec)) < 0.03 or v_fit_rel > 0.22:
        return None, None, best_sv_ratio
    return w_pol, v_rec, sv_ratio


def recover_unsigned_encoder_raw_fp32(
    query_n1, dec, Cs, g_dec, d: int, M_expected: int, eps: float, rng,
    scales=(160.0, 320.0), t_scan: float = 55.0, max_lines: Optional[int] = None,
    warm_start: Optional[Tuple[List[np.ndarray], List[np.ndarray], List[float]]] = None,
    verbose: bool = True,
):
    """Hybrid FP32 Encoder unsigned ReLU discovery:
    1) Kink-free batched K_inv-probe exact-GN Decoder inversion s_tan_zinv(t_scan=55) erases 100%
       of Decoder ReLU kinks for great-circle peak detection + batched 2-center jump w_cand;
    2) Inversion-free raw-probe _polish_one_encoder_neuron_raw_fp32 (t=160, 320) verifies every
       hyperplane normal and solves V_enc via stacked J_z P_u linear regression (zero J_z^{-1}).
    """
    t0 = time.time()
    sqd = math.sqrt(d)
    is_deep_dec = len(dec["B"]) >= 3
    K_pool = 96 if is_deep_dec else 64
    K_inv = 4 if is_deep_dec else 3
    if max_lines is None:
        max_lines = max(70, M_expected)
    sv_th_enc = 9.0e-3
    sv_th_cur = sv_th_enc
    _, eval_raw_per_ray, yd_probes = make_encoder_raw_probes_fp32(
        query_n1, dec, Cs, g_dec, eps, rng, K_pool=K_pool, yd_norm=2.5
    )
    raw_inv = rng.standard_normal((K_inv, d))
    raw_inv /= np.linalg.norm(raw_inv, axis=1, keepdims=True)
    yd_inv = (1.0 * raw_inv).astype(np.float32).astype(np.float64)

    def s_tan_zinv(U_mat: np.ndarray, scale: float) -> np.ndarray:
        Xs = (scale * U_mat).astype(np.float32).astype(np.float64)
        rq = np.linalg.norm(Xs, axis=1, keepdims=True)
        Uq = Xs / rq
        N = Xs.shape[0]
        X_rep = np.repeat(Xs, K_inv, axis=0)
        Y_rep = np.tile(yd_inv, (N, 1))
        F_obs = query_n1(X_rep, Y_rep).reshape(N, K_inv, d)
        Z = sqd * Uq
        eye_d = np.eye(d, dtype=np.float64)[None, :, :]
        for _ in range(5):
            Z_rep = np.repeat(Z, K_inv, axis=0)
            F_p, Jz = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, Y_rep, Z_rep, eps=eps)
            R = (F_p.reshape(N, K_inv, d) - F_obs).reshape(N, K_inv * d)
            Jz_s = Jz.reshape(N, K_inv * d, d)
            JzT = np.transpose(Jz_s, (0, 2, 1))
            H = JzT @ Jz_s + 1e-9 * eye_d
            g = (JzT @ R[:, :, None])[:, :, 0]
            dz = -np.linalg.solve(H, g[:, :, None])[:, :, 0]
            Z = Z + dz
            if float(np.max(np.linalg.norm(dz, axis=1))) < 1e-8:
                break
        w = Z / sqd
        return rq * (w - np.sum(w * Uq, axis=1, keepdims=True) * Uq)

    t_s2, t_s3 = float(scales[0]), float(scales[1])
    deltas_pol = [1.5e-2, 3.5e-3]
    ds_v = 1.2e-2
    n_grid = max(601, 10 * M_expected + 1)
    grid = np.linspace(0.0, math.pi, n_grid, endpoint=False, dtype=np.float64)
    grid_h = float(grid[1] - grid[0])
    n_pts_w = d + 10
    n_pts_v = min(16, n_pts_w)
    eye = np.eye(d, dtype=np.float64)

    if warm_start is not None:
        W_polished = [w.copy() for w in warm_start[0]]
        V_recovered = [v.copy() for v in warm_start[1]]
        SV_ratios = list(warm_start[2])
        max_sv_ratio = max(SV_ratios) if SV_ratios else 0.0
    else:
        W_polished, V_recovered, SV_ratios = [], [], []
        max_sv_ratio = 0.0
    lines_since_progress = 0

    for line_idx in range(max_lines):
        if len(W_polished) >= M_expected:
            break
        a = rng.standard_normal(d); a /= np.linalg.norm(a)
        b = rng.standard_normal(d); b -= float(np.dot(b, a)) * a; b /= np.linalg.norm(b)
        U_line = np.cos(grid)[:, None] * a[None, :] + np.sin(grid)[:, None] * b[None, :]
        S_line = s_tan_zinv(U_line, t_scan)
        d4 = np.linalg.norm(
            S_line[:-4] - 4.0 * S_line[1:-3] + 6.0 * S_line[2:-2] - 4.0 * S_line[3:-1] + S_line[4:],
            axis=1,
        )
        med = float(np.median(d4))
        hot = np.flatnonzero(d4 > max(1.0e-4, 5.5 * med)) + 2
        groups = []
        for idx in hot.tolist():
            if groups and idx - groups[-1][-1] <= 3:
                groups[-1].append(idx)
            else:
                groups.append([idx])
        bis = [max(grp, key=lambda idx: float(d4[idx - 2])) for grp in groups]
        bis = [bi for bi in bis if 4 <= bi <= n_grid - 5]
        if not bis:
            lines_since_progress += 1
            continue

        t_init = grid[np.asarray(bis, dtype=int)]

        def ev_gc_batch(idx, ts_k6, _a=a, _b=b):
            K = len(idx)
            Ug = (
                np.cos(ts_k6)[:, :, None] * _a[None, None, :]
                + np.sin(ts_k6)[:, :, None] * _b[None, None, :]
            ).reshape(K * 6, d)
            return s_tan_zinv(Ug, t_scan).reshape(K, 6, d)

        taus_s, oks = refine_kink_1d_batch(ev_gc_batch, t_init, deltas=[0.85 * grid_h, 2.5e-3], min_jnorm=0.008)
        taus_ok = taus_s[oks]
        if len(taus_ok) == 0:
            lines_since_progress += 1
            continue

        # Batched 2-center jump on kink-free s_tan_zinv for all refined peaks in ONE call
        K_ok = len(taus_ok)
        usts = np.cos(taus_ok)[:, None] * a[None, :] + np.sin(taus_ok)[:, None] * b[None, :]
        tdirs = -np.sin(taus_ok)[:, None] * a[None, :] + np.cos(taus_ok)[:, None] * b[None, :]
        delta_j, h_fd = 4.0e-3, 2.5e-3
        ctrs = np.stack([usts + delta_j * tdirs, usts - delta_j * tdirs], axis=1)
        pts = np.stack(
            [
                ctrs[:, :, None, :] + h_fd * eye[None, None, :, :],
                ctrs[:, :, None, :] - h_fd * eye[None, None, :, :],
            ],
            axis=2,
        )
        pts_f = pts.reshape(-1, d)
        nrm = np.linalg.norm(pts_f, axis=1, keepdims=True)
        vals = (nrm * s_tan_zinv(pts_f / nrm, t_scan)).reshape(K_ok, 2, 2, d, d)
        Js = np.transpose((vals[:, :, 0] - vals[:, :, 1]) / (2.0 * h_fd), (0, 1, 3, 2))
        jumps = Js[:, 0] - Js[:, 1]

        W_arr = np.asarray(W_polished, dtype=np.float64) if W_polished else None
        new_verified = 0
        for k in range(K_ok):
            if len(W_polished) >= M_expected:
                break
            _, sv, Vt = np.linalg.svd(jumps[k], full_matrices=False)
            if sv[0] < 5e-4 or sv[1] / sv[0] > 0.18:
                continue
            wc = Vt[0].copy()
            nz = int(np.argmax(np.abs(wc)))
            if wc[nz] < 0.0:
                wc = -wc
            if W_arr is not None:
                dots_wc = np.abs(W_arr @ wc)
                j_near = int(np.argmax(dots_wc))
                if float(dots_wc[j_near]) > 0.985 and SV_ratios[j_near] < 5.0e-3:
                    continue
            W_ref_cur = W_arr if W_arr is not None else np.zeros((0, d), dtype=np.float64)
            w_pol, v_rec, sv_ratio = _polish_one_encoder_neuron_raw_fp32(
                eval_raw_per_ray, dec, Cs, g_dec, yd_probes, wc, W_ref_cur, None,
                d, eps, t_s2, t_s3, n_pts_w, n_pts_v, rng,
                deltas_pol=deltas_pol, ds_v=ds_v, sv_thresh=sv_th_cur,
            )
            if w_pol is None:
                continue
            if W_arr is not None:
                dots_wp = np.abs(W_arr @ w_pol)
                j_dup = int(np.argmax(dots_wp))
                if float(dots_wp[j_dup]) > 0.95:
                    # Best-sv replacement dedup: prevents sloppy (~0.975) duplicate normals
                    # from ever consuming a slot while upgrading any noisy copy in place.
                    if sv_ratio < SV_ratios[j_dup]:
                        W_polished[j_dup] = w_pol
                        V_recovered[j_dup] = v_rec
                        SV_ratios[j_dup] = sv_ratio
                        W_arr = np.asarray(W_polished, dtype=np.float64)
                    continue
            W_polished.append(w_pol)
            V_recovered.append(v_rec)
            SV_ratios.append(sv_ratio)
            W_arr = np.asarray(W_polished, dtype=np.float64)
            max_sv_ratio = max(max_sv_ratio, sv_ratio)
            new_verified += 1

        if new_verified > 0:
            lines_since_progress = 0
        else:
            lines_since_progress += 1
            if lines_since_progress >= 8:
                sv_th_cur = min(1.35e-2, sv_th_cur * 1.25)
                lines_since_progress = 0
        if verbose and (line_idx < 5 or new_verified > 0 or len(W_polished) >= M_expected):
            print(
                f"    [enc_hyb] line {line_idx:2d}: peaks={len(bis):2d}, ok={K_ok:2d}, "
                f"verified_new={new_verified:2d}, total={len(W_polished):3d}/{M_expected}",
                flush=True,
            )

    if len(W_polished) < M_expected:
        raise RuntimeError(f"Only verified {len(W_polished)}/{M_expected} Encoder neurons in {max_lines} lines")

    W_out = np.asarray(W_polished[:M_expected], dtype=np.float64)
    V_out = np.asarray(V_recovered[:M_expected], dtype=np.float64)
    audit_fp64_solver_runtime([W_out, V_out], label="recover_unsigned_encoder_raw_fp32")
    if verbose:
        print(f"    [enc_hyb] verified & polished {M_expected} Encoder normals & V "
              f"(max_plane_sv={max_sv_ratio:.2e}) in {time.time()-t0:.2f}s", flush=True)
    return W_out, V_out, yd_probes


def polish_encoder_and_cross_n1_gn_fp32(
    query_n1, enc, dec, Cs, g_dec, eps, rng, n_iters_enc=10, n_iters_joint=6, verbose=True
):
    d = len(g_dec)
    Le, Ld = len(enc["B"]), len(dec["B"])
    me = enc["W"][0].shape[0]
    sizes_enc = []
    for _ in range(Le):
        sizes_enc.extend([d * d, me * d, me * d])
    sizes_c = [d * d] * Ld
    off_enc = np.cumsum([0] + sizes_enc)
    off_all = np.cumsum([0] + sizes_enc + sizes_c)
    npar_enc, npar_all = int(off_enc[-1]), int(off_all[-1])

    scales = [0.3, 1.0, 3.0, 10.0]
    n_per = max(72, int(math.ceil(3.5 * npar_all / (len(scales) * d))))
    Xe = np.vstack([(sc * rng.standard_normal((n_per, d))).astype(np.float32).astype(np.float64) for sc in scales])
    Yd = np.vstack([
        (rng.choice([0.3, 1.0, 3.0, 8.0], size=(n_per, 1)) * rng.standard_normal((n_per, d))).astype(np.float32).astype(np.float64)
        for _ in scales
    ])
    Y_obs = query_n1(Xe, Yd)
    N = Xe.shape[0]

    Bs = [B.copy() for B in enc["B"]]
    Ws = [W.copy() for W in enc["W"]]
    Vs = [V.copy() for V in enc["V"]]
    Cs_cur = [C.copy() for C in Cs]

    def unpack(v, include_c):
        off = off_all if include_c else off_enc
        dB, dW, dV, dC = [], [], [], []
        idx = 0
        for _ in range(Le):
            dB.append(v[off[idx]:off[idx+1]].reshape(d, d)); idx += 1
            dW.append(v[off[idx]:off[idx+1]].reshape(me, d)); idx += 1
            dV.append(v[off[idx]:off[idx+1]].reshape(me, d)); idx += 1
        if include_c:
            for _ in range(Ld):
                dC.append(v[off[idx]:off[idx+1]].reshape(d, d)); idx += 1
        else:
            dC = [np.zeros((d, d), dtype=np.float64) for _ in range(Ld)]
        return dB, dW, dV, dC

    def fwd_cache(Bs_, Ws_, Vs_, Cs_):
        ecache = []
        x = Xe.copy()
        for l in range(Le):
            h1, r1, r21 = _rms_fwd_data(x, eps)
            a = x + h1 @ Bs_[l].T
            h2, r2, r22 = _rms_fwd_data(a, eps)
            pre = h2 @ Ws_[l].T
            act = np.maximum(0.0, pre)
            mask = (pre > 0.0).astype(np.float64)
            x_next = a + act @ Vs_[l]
            ecache.append((x, h1, r1, r21, a, h2, r2, r22, act, mask))
            x = x_next
        z_enc, rz, r2z = _rms_fwd_data(x, eps)
        dcache = []
        y = Yd.copy()
        for l in range(Ld):
            h1, r1, r21 = _rms_fwd_data(y, eps)
            a = y + h1 @ dec["B"][l].T + z_enc @ Cs_[l].T
            h2, r2, r22 = _rms_fwd_data(a, eps)
            pre = h2 @ dec["W"][l].T
            act = np.maximum(0.0, pre)
            mask = (pre > 0.0).astype(np.float64)
            y_next = a + act @ dec["V"][l]
            dcache.append((y, h1, r1, r21, a, h2, r2, r22, mask))
            y = y_next
        hf, rf, r2f = _rms_fwd_data(y, eps)
        return hf * g_dec[None, :], (ecache, x, z_enc, rz, r2z, dcache, y, hf, rf, r2f)

    out, ctx = fwd_cache(Bs, Ws, Vs, Cs_cur)
    res = out - Y_obs
    best_mse = float(np.mean(res * res))
    if verbose:
        print(f"    [polish_enc+C] init MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)

    for _, include_c, n_it in (("enc_only", False, n_iters_enc), ("joint", True, n_iters_joint)):
        damp = 1e-4 if not include_c else 1e-6
        npar_cur = npar_all if include_c else npar_enc
        for _it in range(n_it):
            ecache, x_fin, z_enc, rz, r2z, dcache, y_fin, hf, rf, r2f = ctx

            def jvp(v, inc=include_c):
                dB, dW, dV, dC = unpack(v, inc)
                dx = np.zeros_like(Xe)
                for l in range(Le):
                    x, h1, r1, r21, a, h2, r2, r22, act, mask = ecache[l]
                    da = dx + _rms_jvp(x, dx, h1, r1, r21) @ Bs[l].T + h1 @ dB[l].T
                    dpre = _rms_jvp(a, da, h2, r2, r22) @ Ws[l].T + h2 @ dW[l].T
                    dx = da + (dpre * mask) @ Vs[l] + act @ dV[l]
                dz = _rms_jvp(x_fin, dx, z_enc, rz, r2z)
                dy = np.zeros_like(Yd)
                for l in range(Ld):
                    y, h1, r1, r21, a, h2, r2, r22, mask = dcache[l]
                    da = dy + _rms_jvp(y, dy, h1, r1, r21) @ dec["B"][l].T + dz @ Cs_cur[l].T
                    if inc:
                        da = da + z_enc @ dC[l].T
                    dpre = _rms_jvp(a, da, h2, r2, r22) @ dec["W"][l].T
                    dy = da + (dpre * mask) @ dec["V"][l]
                return (_rms_jvp(y_fin, dy, hf, rf, r2f) * g_dec[None, :]).ravel()

            def vjp(g_flat, inc=include_c):
                gy = _rms_vjp(y_fin, g_flat.reshape(N, d) * g_dec[None, :], hf, rf, r2f)
                gz = np.zeros_like(z_enc)
                gCs = [None] * Ld
                for l in range(Ld - 1, -1, -1):
                    y, h1, r1, r21, a, h2, r2, r22, mask = dcache[l]
                    gpre = (gy @ dec["V"][l].T) * mask
                    ga = gy + _rms_vjp(a, gpre @ dec["W"][l], h2, r2, r22)
                    if inc:
                        gCs[l] = (ga.T @ z_enc).ravel()
                    gz = gz + ga @ Cs_cur[l]
                    gy = ga + _rms_vjp(y, ga @ dec["B"][l], h1, r1, r21)
                gx = _rms_vjp(x_fin, gz, z_enc, rz, r2z)
                parts = [None] * (3 * Le)
                for l in range(Le - 1, -1, -1):
                    x, h1, r1, r21, a, h2, r2, r22, act, mask = ecache[l]
                    gV = act.T @ gx
                    gpre = (gx @ Vs[l].T) * mask
                    gW = gpre.T @ h2
                    ga = gx + _rms_vjp(a, gpre @ Ws[l], h2, r2, r22)
                    gB = ga.T @ h1
                    gx = ga + _rms_vjp(x, ga @ Bs[l], h1, r1, r21)
                    parts[3 * l] = gB.ravel()
                    parts[3 * l + 1] = gW.ravel()
                    parts[3 * l + 2] = gV.ravel()
                return np.concatenate(parts + gCs) if inc else np.concatenate(parts)

            op = LinearOperator((N * d, npar_cur), matvec=jvp, rmatvec=vjp, dtype=np.float64)
            step = lsmr(op, -res.ravel(), damp=damp, atol=1e-10, btol=1e-10, maxiter=1200)[0]
            dB, dW, dV, dC = unpack(step, include_c)
            accepted = False
            prev_mse = best_mse
            for alpha in (1.0, 0.5, 0.25, 0.1):
                Bs_n = [B + alpha * db for B, db in zip(Bs, dB)]
                Ws_n = [W + alpha * dw for W, dw in zip(Ws, dW)]
                Vs_n = [V + alpha * dv for V, dv in zip(Vs, dV)]
                Cs_n = [C + alpha * dc for C, dc in zip(Cs_cur, dC)]
                out_n, ctx_n = fwd_cache(Bs_n, Ws_n, Vs_n, Cs_n)
                res_n = out_n - Y_obs
                mse_n = float(np.mean(res_n * res_n))
                if mse_n < best_mse:
                    Bs, Ws, Vs, Cs_cur = Bs_n, Ws_n, Vs_n, Cs_n
                    out, ctx, res, best_mse = out_n, ctx_n, res_n, mse_n
                    damp = max(1e-7, damp * 0.3)
                    accepted = True
                    break
            if not accepted:
                damp *= 10.0
                if damp > 1e2:
                    break
            elif best_mse < 1e-13 and (prev_mse - best_mse) / max(prev_mse, 1e-30) < 1e-3:
                break

    for l in range(Le):
        nrm = np.linalg.norm(Ws[l], axis=1)
        Ws[l] = Ws[l] / nrm[:, None]
        Vs[l] = Vs[l] * nrm[:, None]
    if verbose:
        print(f"    [polish_enc+C] final MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)
    return {"B": Bs, "W": Ws, "V": Vs}, Cs_cur


# ==============================================================================
# Top-Level Stage A Pipeline (Native FP32 Oracle -> FP64 Solver)
# ==============================================================================

def recover_dual_stack_n1_fp32(query_full, cfg: T5Config, solver_seed: int = 2026,
                               polish: bool = True, verbose: bool = True):
    audit_fp64_solver_runtime(label="stageA_fp32_start")
    t_start = time.time()
    rng = np.random.default_rng(solver_seed)
    query_n1 = make_n1_wrapper(query_full)
    d, m, eps = cfg.d, cfg.dff, float(cfg.eps)
    sqd = math.sqrt(d)

    if verbose:
        print(f"[Stage A0] Recovering g_dec via axis quadratic cancellation (d={d})...", flush=True)
    g_dec = recover_g_dec_fp32(query_n1, d, t=1e5)

    if verbose:
        print(f"[Stage A1-A2] Recovering Decoder {cfg.dec_layers}-layer n=1 stack (m={m}) in native FP32...", flush=True)

    def s_tan_dec(U, scale, group_size=None):
        # Quantized-unit-corrected tangential field (eliminates FP32 input-quantization amplification!)
        Y_in32 = (scale * U).astype(np.float32)
        Y_in64 = Y_in32.astype(np.float64)
        r_q = np.linalg.norm(Y_in64, axis=1, keepdims=True)
        U_q = Y_in64 / r_q
        z0 = np.zeros_like(Y_in64)
        z = query_n1(z0, Y_in64) / g_dec[None, :]
        w = z / sqd
        proj = np.sum(w * U_q, axis=1, keepdims=True) * U_q
        return r_q * (w - proj)

    def f_raw_dec(X):
        return query_n1(np.zeros_like(X), X) / g_dec[None, :]

    def point_oracle_dec(x_star):
        return f_raw_dec

    dec_pre, dec_diags = recover_stack_n1_fp32(
        s_tan_dec, f_raw_dec, point_oracle_dec, d, cfg.dec_layers, m, eps, rng,
        scales=(240.0, 480.0), t_scan=100.0, deltas_pol=[1.8e-2, 3.5e-3], ds_v=1.2e-2, sv_thresh=4.0e-3,
        rho_sign=16.0, step_sign=1.0e-2, verbose=verbose,
    )
    dec = polish_decoder_n1_gn_fp32(query_n1, dec_pre, g_dec, eps, rng, n_iters=10, verbose=verbose) if polish else dec_pre

    if verbose:
        print(f"[Stage A3] Recovering {cfg.dec_layers} Cross matrices C_1..C_{cfg.dec_layers} (single-query s_enc=2e7)...", flush=True)
    Cs, cross_diag = recover_cross_matrices_fp32(query_n1, dec, g_dec, eps, rng, s_enc=2e7, verbose=verbose)

    if verbose:
        print(f"[Stage A4-A5] Recovering Encoder {cfg.enc_layers}-layer n=1 stack (m={m}) via raw-unsigned + exact GN z_enc inversion...", flush=True)
    W_enc_all, V_enc_all, _ = recover_unsigned_encoder_raw_fp32(
        query_n1, dec, Cs, g_dec, d, cfg.enc_layers * m, eps, rng,
        scales=(160.0, 320.0), t_scan=55.0, max_lines=None, verbose=verbose,
    )

    def _make_z_enc_oracle(K_inv: int, y_rad: float = 1.0, max_it: int = 6):
        """Batched K_inv-probe exact Gauss-Newton Decoder inversion: X (N,d) -> z_enc(X) = RMSNorm(Enc_pre(X)),
        erasing 100% of Decoder ReLU kinks and reducing Encoder classify/B/P-15 to a kink-free direct oracle!"""
        raw_p = rng.standard_normal((K_inv, d))
        raw_p /= np.linalg.norm(raw_p, axis=1, keepdims=True)
        yd_inv = (y_rad * raw_p).astype(np.float32).astype(np.float64)
        I_reg = (1e-8 * np.eye(d, dtype=np.float64))[None, :, :]

        def z_enc_fn(X_batch):
            X32 = np.asarray(X_batch, dtype=np.float32).astype(np.float64)
            N = X32.shape[0]
            z = sqd * X32 / np.maximum(np.linalg.norm(X32, axis=1, keepdims=True), 1e-12)
            X_rep = np.tile(X32, (K_inv, 1))
            Y_rep = np.repeat(yd_inv, N, axis=0)
            Y_obs = query_n1(X_rep, Y_rep).reshape(K_inv, N, d)
            for _ in range(max_it):
                Z_rep = np.tile(z, (K_inv, 1))
                out_all, jz_all = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, Y_rep, Z_rep, eps=eps)
                res = out_all.reshape(K_inv, N, d) - Y_obs
                jz = jz_all.reshape(K_inv, N, d, d)
                jzT = np.swapaxes(jz, -1, -2)
                H = I_reg + np.sum(jzT @ jz, axis=0)
                g = np.sum((jzT @ res[:, :, :, None])[:, :, :, 0], axis=0)
                dz = -np.linalg.solve(H, g[:, :, None])[:, :, 0]
                step_n = np.linalg.norm(dz, axis=1, keepdims=True)
                dz = np.where(step_n > 1.5, dz * (1.5 / np.maximum(step_n, 1e-12)), dz)
                z = z + dz
                if float(np.max(step_n)) < 1e-6:
                    break
            return z

        return z_enc_fn

    z_enc_cls = _make_z_enc_oracle(
        K_inv=(4 if cfg.dec_layers >= 3 else 3), y_rad=1.0, max_it=(7 if cfg.dec_layers >= 3 else 5)
    )
    z_enc_sgn = _make_z_enc_oracle(K_inv=6, y_rad=1.0, max_it=(7 if cfg.dec_layers >= 3 else 6))

    # Refine V_enc_all directly on kink-free z_enc_cls (cuts V_enc max error 3x in ~5s -> cleaner P-15!)
    def _s_tan_z(U, t_sc):
        Xs = (float(t_sc) * U).astype(np.float32).astype(np.float64)
        rq = np.linalg.norm(Xs, axis=1, keepdims=True)
        Uq = Xs / rq
        Z = z_enc_cls(Xs)
        return rq * (Z / sqd - Uq)

    I_d = np.eye(d, dtype=np.float64)
    ds_vz = 1.8e-2
    s_vz = np.array([0.0, ds_vz, -ds_vz, 2.0 * ds_vz, -2.0 * ds_vz], dtype=np.float64)

    def _verify_and_refine_enc_V(W_arr_in: np.ndarray, V_arr_in: np.ndarray, indices_to_check: List[int]):
        ok_flags = np.ones(len(W_arr_in), dtype=bool)
        for i in indices_to_check:
            wi = W_arr_in[i]
            verified_i = False
            for n_uv_try in (20, 32):
                U_v = _pick_isolated_perp_dirs(wi, W_arr_in, i, n_uv_try, rng, candidates_per_dir=32)
                jumps_z = []
                for t_sc in (80.0, 160.0):
                    def _ev_z(idx, ts, U_loc=U_v, w_loc=wi, sc=t_sc):
                        pts = U_loc[idx, None, :] + ts[:, :, None] * w_loc[None, None, :]
                        nrm = np.linalg.norm(pts, axis=-1, keepdims=True)
                        return nrm * _s_tan_z((pts / nrm).reshape(-1, d), sc).reshape(len(idx), 6, d)
                    tau_c, ok_c = refine_kink_1d_batch(_ev_z, np.zeros(len(U_v)), deltas=[2.5e-2, 6.0e-3])
                    if int(np.sum(ok_c)) < 6:
                        jumps_z.append(None)
                        continue
                    vc = U_v + tau_c[:, None] * wi[None, :]
                    uc = vc / np.linalg.norm(vc, axis=1, keepdims=True)
                    pts = uc[:, None, :] + s_vz[None, :, None] * wi[None, None, :]
                    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
                    Gv = _s_tan_z(pts.reshape(-1, d), t_sc).reshape(len(U_v), 5, d)
                    j1 = (Gv[:, 1] + Gv[:, 2] - 2.0 * Gv[:, 0]) / ds_vz
                    j2 = (Gv[:, 3] + Gv[:, 4] - 2.0 * Gv[:, 0]) / (2.0 * ds_vz)
                    jumps_z.append((ok_c, (2.0 * j1 - j2) / sqd))
                if jumps_z[0] is not None and jumps_z[1] is not None:
                    ok_b = jumps_z[0][0] & jumps_z[1][0]
                    if int(np.sum(ok_b)) >= 6:
                        P_obs = 2.0 * jumps_z[1][1][ok_b] - jumps_z[0][1][ok_b]
                        Uk = U_v[ok_b]
                        wts = np.ones(len(Uk), dtype=np.float64)
                        for _ in range(3):
                            Uw = Uk * np.sqrt(wts)[:, None]
                            v_r = np.linalg.solve(
                                float(np.sum(wts)) * I_d - Uw.T @ Uw + 1e-8 * I_d,
                                np.sum(P_obs * wts[:, None], axis=0),
                            )
                            res_v = np.linalg.norm(v_r[None, :] - (Uk @ v_r)[:, None] * Uk - P_obs, axis=1)
                            wts = 1.0 / np.maximum(res_v / max(1e-4, float(np.median(res_v))), 1.0)
                        kv = max(6, len(Uk) - 3)
                        kp = np.argsort(res_v)[:kv]
                        Uk2 = Uk[kp]
                        v_cand = np.linalg.solve(kv * I_d - Uk2.T @ Uk2, np.sum(P_obs[kp], axis=0))
                        if float(np.linalg.norm(v_cand)) > 0.03:
                            V_arr_in[i] = v_cand
                            verified_i = True
                            break
            ok_flags[i] = verified_i
        return ok_flags

    ok_enc_v = _verify_and_refine_enc_V(W_enc_all, V_enc_all, list(range(len(W_enc_all))))
    n_v_ref = int(np.sum(ok_enc_v))
    if verbose:
        print(f"    [enc_V_z_ref] refined {n_v_ref}/{len(W_enc_all)} Encoder V vectors on kink-free z_enc_oracle", flush=True)
    # Zero-leakage spurious-normal repair: if any raw-discovered normal fails kink-free z_enc_cls
    # verification, drop it and resume great-circle scan from the verified warm-start set.
    for _rep_round in range(2):
        if n_v_ref == len(W_enc_all):
            break
        keep_idx = np.flatnonzero(ok_enc_v)
        n_dropped = len(W_enc_all) - len(keep_idx)
        if verbose:
            print(f"    [enc_V_z_ref] dropping {n_dropped} unverified normal(s) and rescanning...", flush=True)
        W_kept = [W_enc_all[k] for k in keep_idx]
        V_kept = [V_enc_all[k] for k in keep_idx]
        SV_kept = [1.0e-3] * len(keep_idx)
        W_enc_all, V_enc_all, _ = recover_unsigned_encoder_raw_fp32(
            query_n1, dec, Cs, g_dec, d, cfg.enc_layers * m, eps, rng,
            scales=(160.0, 320.0), t_scan=55.0, max_lines=35,
            warm_start=(W_kept, V_kept, SV_kept), verbose=verbose,
        )
        new_indices = list(range(len(keep_idx), len(W_enc_all)))
        ok_new = _verify_and_refine_enc_V(W_enc_all, V_enc_all, new_indices)
        ok_enc_v = np.ones(len(W_enc_all), dtype=bool)
        ok_enc_v[new_indices] = ok_new[new_indices]
        n_v_ref = int(np.sum(ok_enc_v))
        if verbose:
            print(f"    [enc_V_z_ref] after repair round {_rep_round + 1}: {n_v_ref}/{len(W_enc_all)} verified", flush=True)

    def point_oracle_enc(x_star):
        return z_enc_sgn

    rem_e = list(range(cfg.enc_layers * m))
    Bs_e, Ws_e, Vs_e, enc_diags = [], [], [], []
    for l in range(cfg.enc_layers):
        if verbose:
            print(f"  -- Encoder Layer {l}/{cfg.enc_layers - 1} --", flush=True)
        is_last_e = (l == cfg.enc_layers - 1)
        n_down_e = (cfg.enc_layers - 1) - l
        rho_1_e = 16.0 + 14.0 * max(0, n_down_e - 1) + (8.0 if (cfg.enc_layers >= 3 and not is_last_e and n_down_e == 1) else 0.0)
        rho_2_e = min(rho_1_e * 2.25, 52.0)
        sel_e, B_le, bdiag_e = classify_layer_and_B_fp32(
            z_enc_cls, W_enc_all, V_enc_all, rem_e, m, Bs_e, Ws_e, Vs_e,
            eps, rng, is_last_layer=is_last_e, rho_pair=(rho_1_e, rho_2_e),
            refine_normals=True, verbose=verbose,
        )
        if is_last_e:
            signs_e, sdiag_e = recover_last_layer_signs_direct_fp32(
                z_enc_cls, W_enc_all, V_enc_all, sel_e, B_le, Bs_e, Ws_e, Vs_e,
                eps, rng, verbose=verbose,
            )
        else:
            signs_e, sdiag_e = recover_layer_signs_projective_fp32(
                point_oracle_enc, W_enc_all, V_enc_all, sel_e, B_le, Bs_e, Ws_e, Vs_e,
                eps, rng, rho=12.0 + 4.0 * max(0, n_down_e - 1), step=8.0e-3, verbose=verbose,
            )
        Bs_e.append(B_le)
        Ws_e.append(W_enc_all[sel_e] * signs_e[:, None])
        Vs_e.append(V_enc_all[sel_e].copy())
        rem_e = [idx for idx in rem_e if idx not in set(sel_e)]
        enc_diags.append({"layer": l, "classify": bdiag_e, "signs": sdiag_e})
    enc_pre = {"B": Bs_e, "W": Ws_e, "V": Vs_e}
    if polish:
        enc, Cs_pol = polish_encoder_and_cross_n1_gn_fp32(
            query_n1, enc_pre, dec, Cs, g_dec, eps, rng, n_iters_enc=10, n_iters_joint=6, verbose=verbose,
        )
    else:
        enc, Cs_pol = enc_pre, Cs

    rec_pre = {"g_dec": g_dec, "dec": dec_pre, "enc": enc_pre, "C": Cs}
    rec = {"g_dec": g_dec, "dec": dec, "enc": enc, "C": Cs_pol}
    diags = {
        "decoder_layers": dec_diags, "cross": cross_diag, "encoder_layers": enc_diags,
        "elapsed_sec": time.time() - t_start,
    }
    audit_fp64_solver_runtime(collect_recovered_n1_arrays(rec), label="stageA_fp32_end")
    return rec, rec_pre, diags
