"""Track 3A Iteration 03 — Online Native FP32 / Offline FP64 Zero-Leakage End-to-End
Multi-Token (L3) T5 Dual-Stack Recovery.

Separated Precision Policy (`AGENTS.md` §2–3):
  - Online Target Forward Oracle: STRICT native IEEE-754 `np.float32` via `query_full(xe32, yd32)`.
    Every input sent to the oracle is explicitly `np.float32`, every output returned is `np.float32`.
  - Offline Parameter Recovery Solver: Clean IEEE-754 `np.float64` (unrestricted offline precision;
    zero >64-bit libraries needed, strictly zero ground-truth leakage).

FP32-Native Multi-Token Primitives (Stages B–E):
  - Stage B (Decoder Self-Attn): FP32-optimal central FD (h = 2e-2, exact quantized step,
    n_b_gn = max(24, round(1.75*d))) -> analytical k=1,2 GN -> multi-layer optimal-gap
    bilateral (left/right min-cond) generalized pencil (VO_dec, b_1, b_2) -> zero-query
    sequential LM for all causal dec_bias buckets -> macroscopic 3-token QK (theta=phi=0.04,
    2-pass trimmed OLS, bit-identical FP32 inputs) -> bias-preconditioned analytical LSMR-GN.
  - Stage C (Decoder Cross-Attn): Single-query exact memory at s_enc = 2e7 (0.5 ULP in 1 query;
    eliminates 4-pt Richardson!) + macroscopic 2-key symmetric tanh(s*beta_h) angles
    ({0.06, 0.12} for s^2; {0.12, 0.20} for s^4 with live s^2 subtraction) + 2-step
    orthogonal-continuation (2d+1)-direction Jenrich (cond(W) ~ 2.5-2.75) with retry +
    exact sum-to-C_l scale/sign fix + single-query multi-key LSMR-GN polish.
  - Stage D (Encoder Self-Attn): FP32-optimal central FD (h = 2e-2, exact quantized step,
    n_b_gn = max(24, round(1.75*d))) + QR-compressed readout (zero rms_jac inversion) +
    (S, Delta) GN + multi-layer bilateral (left/right min-cond) pencil (VO_enc, all reachable
    bidirectional enc_bias) + dist=2 last-layer linear fallback + macroscopic 3-token QK
    (theta=phi=0.04, 2-pass trimmed OLS) + bias-preconditioned analytical LSMR-GN polish.
  - Stage E (Joint Polish): Multi-scale ({0.25, 1.0, 2.5, 8.0}) bit-identical FP32-input
    mixed-length full-model LSMR-GN polish.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import eigvals as scipy_eigvals
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, lsmr

from t5_fp32_model_l3 import (
    T5Config,
    audit_fp64_solver_runtime,
    canon_fwd,
    canon_jvp,
    canon_vjp,
    collect_recovered_l3_arrays,
    factor_rank_r,
    reachable_bucket_info,
    relative_position_bucket_t5,
    rms_jac,
    rms_norm,
    softmax_np,
)
from recovery_n1_fp32 import recover_dual_stack_n1_fp32


# ==============================================================================
# Strict FP32 Online Oracle Boundary Helper
# ==============================================================================

def _make_q32(query_full):
    """Wrap the strict-FP32 black-box oracle: casts inputs to np.float32, asserts np.float32 output,
    returns float64 view for offline solving."""
    def q32(xe64: np.ndarray, yd64: np.ndarray) -> np.ndarray:
        xe32 = np.asarray(xe64, dtype=np.float32)
        yd32 = np.asarray(yd64, dtype=np.float32)
        out32 = query_full(xe32, yd32)
        if out32.dtype != np.float32:
            raise TypeError(f"[L3Solver] Oracle returned {out32.dtype}, expected np.float32")
        return out32.astype(np.float64)
    return q32


# ==============================================================================
# Shared Helpers: Optimal-Gap Spectral Clustering, (d-r) Eigenvalue Shift,
# and Generic Multi-Dataset Analytical LSMR Gauss-Newton Polisher (FP32-Floor Aware)
# ==============================================================================

def _find_best_spectral_mix(A_mat, B_mat, B_base, H, r):
    """Choose (c1, c2) on the unit circle maximizing inter-cluster generalized eigenvalue separation
    for the matrix pencil (c1*A_mat + c2*B_mat, B_base) WITHOUT inverting B_base.
    """
    best_score = -1e18
    best = None
    best_soft_score = -1e18
    best_soft = None
    for idx in range(36):
        phi = math.pi * idx / 36.0
        c1, c2 = math.cos(phi), math.sin(phi)
        evs = scipy_eigvals(c1 * A_mat + c2 * B_mat, B_base)
        if not np.all(np.isfinite(evs)):
            continue
        max_im = float(np.max(np.abs(evs.imag)))
        if max_im > 0.25:
            continue
        ev_r = np.sort(evs.real)
        clusters = [ev_r[h * r : (h + 1) * r] for h in range(H)]
        lams = np.array([float(np.mean(cl)) for cl in clusters], dtype=np.float64)
        intra = max(float(cl[-1] - cl[0]) for cl in clusters)
        inter = float(np.min(np.diff(lams))) if H > 1 else 1.0
        score = inter - 5.0 * intra - 2.0 * max_im
        if max_im <= 8e-2 and score > best_score:
            best_score = score
            best = (c1, c2, lams, inter, intra)
        if score > best_soft_score:
            best_soft_score = score
            best_soft = (c1, c2, lams, inter, intra)
    if best is not None:
        return best
    if best_soft is not None:
        return best_soft
    evs = np.sort(scipy_eigvals(A_mat, B_base).real)
    lams = np.array([float(np.mean(evs[h * r : (h + 1) * r])) for h in range(H)])
    return 1.0, 0.0, lams, float(np.min(np.diff(lams))) if H > 1 else 1.0, 0.0


def _find_best_spectral_mix_multilayer(A_list, B_list, B_base_list, H, r):
    """Jointly choose the layer l_spec and mixing angle (c1, c2) maximizing inter-cluster
    eigenvalue separation minus intra-cluster spread across all candidate layers."""
    best_score = -1e18
    best = None
    for l in range(len(B_base_list)):
        c1, c2, lams, inter, intra = _find_best_spectral_mix(A_list[l], B_list[l], B_base_list[l], H, r)
        score = inter - 5.0 * intra
        if score > best_score:
            best_score = score
            best = (l, c1, c2, lams, inter, intra)
    return best


def _extract_svd_eigenspace_projections(M_mix, B_base, lam_heads, H, r):
    """Extract H rank-r spectral projections P_h via orthonormal SVD right nullspaces
    of the pencil (M_mix - lam_h * B_base) — completely avoiding inversion of B_base!
    Uses mild Tikhonov damping only when cond(U_all) > 500 so VO_h can never blow up.
    """
    U_blocks = []
    for h in range(H):
        _, _, Vt = np.linalg.svd(M_mix - lam_heads[h] * B_base, full_matrices=True)
        U_blocks.append(Vt[-r:, :].T)
    U_all = np.hstack(U_blocks)
    sv_u = np.linalg.svd(U_all, compute_uv=False)
    cond_u = float(sv_u[0] / max(sv_u[-1], 1e-30))
    if cond_u > 500.0:
        reg = (2.0e-3 * float(sv_u[0])) ** 2
        U_inv = np.linalg.solve(
            U_all.T @ U_all + reg * np.eye(U_all.shape[1], dtype=np.float64), U_all.T
        )
    else:
        U_inv = np.linalg.inv(U_all)
    P_list = [
        (U_all[:, h * r : (h + 1) * r] @ U_inv[h * r : (h + 1) * r, :]).astype(np.float64)
        for h in range(H)
    ]
    return P_list, cond_u


def _extract_bilateral_vo_projections(M_mix, B_base, lam_heads, H, r):
    """Dual-sided (left vs right) SVD eigenspace splitting for B_base = O V^T.
    When one of O or V randomly draws a small singular value (making cond(B_base) large),
    choosing argmin(cond_right, cond_left) automatically operates in the well-conditioned factor.
    """
    P_r, cond_r = _extract_svd_eigenspace_projections(M_mix, B_base, lam_heads, H, r)
    P_l, cond_l = _extract_svd_eigenspace_projections(M_mix.T, B_base.T, lam_heads, H, r)
    if cond_r <= cond_l:
        vo_list = [(B_base @ P_r[h]).astype(np.float64) for h in range(H)]
        return vo_list, P_r, cond_r, "right"
    vo_list = [(B_base.T @ P_l[h]).T.astype(np.float64) for h in range(H)]
    return vo_list, P_l, cond_l, "left"


def _pencil_eigenvalue_from_proj(A_mat, B_base, P_h, side="right"):
    """Recover exact scalar lambda_h satisfying A_mat @ P_h = lambda_h * (B_base @ P_h)
    (or transposed for side='left') without inverting B_base."""
    if side == "left":
        V_h = B_base.T @ P_h
        AV_h = A_mat.T @ P_h
    else:
        V_h = B_base @ P_h
        AV_h = A_mat @ P_h
    return float(np.sum(AV_h * V_h) / max(float(np.sum(V_h * V_h)), 1e-30))


def _extract_joint_pencil_vo(U_mat, V_mat, B_base, alpha_vec, gamma_vec, H, r):
    """Extract H rank-r VO_h blocks using B-whitened stacked joint-pencil SVD nullspaces
    [U - alpha_h B; V - gamma_h B] (bilateral min-cond over right vs left).
    When B_base is ill-conditioned (cond(B_base) > 2000), right-whitening by truncated singular
    values s_reg = max(s, 3e-3 * s_0) prevents B_base's near-nullspace vector v_tiny from
    appearing in every head's nullspace block (dropping cond(U_all) from ~1e4 to ~20-45)."""
    use_whiten = float(np.linalg.cond(B_base)) > 2000.0
    bn = max(float(np.linalg.norm(B_base)), 1e-12)
    Un, Vn, Bn = U_mat / bn, V_mat / bn, B_base / bn
    best_res = None
    for side in ("right", "left"):
        if use_whiten:
            U_s = U_mat if side == "right" else U_mat.T
            V_s = V_mat if side == "right" else V_mat.T
            B_s = B_base if side == "right" else B_base.T
            _, sb, Zbt = np.linalg.svd(B_s, full_matrices=False)
            s_reg = np.maximum(sb, 3.0e-3 * float(sb[0]))
            T_inv = Zbt.T * (1.0 / s_reg)[None, :]
            Uw = U_s @ T_inv
            Vw = V_s @ T_inv
            Bw = B_s @ T_inv
            T_fwd = s_reg[:, None] * Zbt
        else:
            Uw = Un if side == "right" else Un.T
            Vw = Vn if side == "right" else Vn.T
            Bw = Bn if side == "right" else Bn.T
            T_fwd = None
        Y_blocks = []
        for h in range(H):
            M = np.vstack([Uw - alpha_vec[h] * Bw, Vw - gamma_vec[h] * Bw])
            _, _, Vt = np.linalg.svd(M, full_matrices=True)
            Y_blocks.append(Vt[-r:, :].T)
        Y_all = np.hstack(Y_blocks)
        sv_y = np.linalg.svd(Y_all, compute_uv=False)
        cond_y = float(sv_y[0] / max(sv_y[-1], 1e-30))
        if cond_y > 300.0:
            reg = (3.0e-3 * float(sv_y[0])) ** 2
            Y_inv = np.linalg.solve(
                Y_all.T @ Y_all + reg * np.eye(Y_all.shape[1], dtype=np.float64), Y_all.T
            )
        else:
            Y_inv = np.linalg.inv(Y_all)
        P_list = [
            (Y_all[:, h * r : (h + 1) * r] @ Y_inv[h * r : (h + 1) * r, :]).astype(np.float64)
            for h in range(H)
        ]
        if use_whiten:
            vo_list = [
                (Bw @ P_list[h] @ T_fwd).astype(np.float64)
                if side == "right"
                else (Bw @ P_list[h] @ T_fwd).T.astype(np.float64)
                for h in range(H)
            ]
        else:
            vo_list = [
                (B_base @ P_list[h]).astype(np.float64)
                if side == "right"
                else (B_base.T @ P_list[h]).T.astype(np.float64)
                for h in range(H)
            ]
        if best_res is None or cond_y < best_res[1]:
            best_res = (vo_list, cond_y, side)
    return best_res


def _joint_pencil_gamma_and_vo(U_mat, V_mat, B_base, alpha_vec, H, r):
    """Recover paired gamma_h for each known alpha_h via 2-pencil joint SVD nullspace
    minimization of sigma_{d-r+1}([2*(U - alpha_h B); V - gamma B]) — completely avoiding
    inversion of ill-conditioned B_base — then extract VO_h via bilateral stacked SVD."""
    bn = max(float(np.linalg.norm(B_base)), 1e-12)
    Un, Vn, Bn = U_mat / bn, V_mat / bn, B_base / bn
    g_grid = np.linspace(-0.95, 0.95, 191)
    best_res = None
    for side in ("right", "left"):
        U_s = Un if side == "right" else Un.T
        V_s = Vn if side == "right" else Vn.T
        B_s = Bn if side == "right" else Bn.T
        scores = np.full((H, len(g_grid)), 1e9, dtype=np.float64)
        for h in range(H):
            A_u = 2.0 * (U_s - alpha_vec[h] * B_s)
            for ig, g in enumerate(g_grid):
                if abs(alpha_vec[h]) + abs(g) >= 0.99:
                    continue
                sv = np.linalg.svd(np.vstack([A_u, V_s - g * B_s]), compute_uv=False)
                scores[h, ig] = float(sv[-r])
        gammas = np.array([g_grid[int(np.argmin(scores[h]))] for h in range(H)], dtype=np.float64)
        # Disambiguate if two heads with near-equal alpha collapsed onto the same gamma minimum
        for h1 in range(H):
            for h2 in range(h1 + 1, H):
                if abs(alpha_vec[h1] - alpha_vec[h2]) < 0.04 and abs(gammas[h1] - gammas[h2]) < 0.04:
                    # Pick the second-best distinct local minimum for whichever head has worse score
                    s1 = float(np.min(scores[h1]))
                    s2 = float(np.min(scores[h2]))
                    ht = h2 if s2 >= s1 else h1
                    sc = scores[ht].copy()
                    sc[np.abs(g_grid - gammas[h1 if ht == h2 else h2]) < 0.06] = 1e9
                    if float(np.min(sc)) < 1e8:
                        gammas[ht] = float(g_grid[int(np.argmin(sc))])
        # Local 51-point refinement per head
        for h in range(H):
            A_u = 2.0 * (U_s - alpha_vec[h] * B_s)
            gf = np.linspace(max(-0.98, gammas[h] - 0.025), min(0.98, gammas[h] + 0.025), 51)
            best_v, best_g = 1e9, gammas[h]
            for g in gf:
                if abs(alpha_vec[h]) + abs(g) >= 0.995:
                    continue
                sv = np.linalg.svd(np.vstack([A_u, V_s - g * B_s]), compute_uv=False)
                if sv[-r] < best_v:
                    best_v, best_g = float(sv[-r]), float(g)
            gammas[h] = best_g
        vo_list, cond_u, vo_side = _extract_joint_pencil_vo(U_mat, V_mat, B_base, alpha_vec, gammas, H, r)
        if best_res is None or cond_u < best_res[2]:
            best_res = (gammas, vo_list, cond_u, vo_side)
    return best_res


def _damped_bias_gn(eval_res_fn, n_params, max_iters=16):
    """Damped Levenberg-Marquardt with step clamp & backtracking line search for softmax bias scalars."""
    th = np.zeros(n_params, dtype=np.float64)
    r0 = eval_res_fn(th)
    best_n = float(np.linalg.norm(r0))
    lam = 1e-4
    eps_b = 1e-6
    for _ in range(max_iters):
        Jb = np.zeros((r0.size, n_params), dtype=np.float64)
        for k in range(n_params):
            tp = th.copy(); tp[k] += eps_b
            tm = th.copy(); tm[k] -= eps_b
            Jb[:, k] = (eval_res_fn(tp) - eval_res_fn(tm)) / (2.0 * eps_b)
        JTJ = Jb.T @ Jb
        JTr = Jb.T @ r0
        step = np.linalg.solve(JTJ + lam * np.eye(n_params, dtype=np.float64), -JTr)
        max_s = float(np.max(np.abs(step)))
        if max_s > 1.5:
            step = step * (1.5 / max_s)
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            th_try = th + alpha * step
            r_try = eval_res_fn(th_try)
            n_try = float(np.linalg.norm(r_try))
            if n_try < best_n:
                th, r0, best_n = th_try, r_try, n_try
                lam = max(lam * 0.2, 1e-10)
                accepted = True
                break
        if not accepted:
            lam = min(lam * 10.0, 1e3)
            if lam >= 1e3:
                break
        if float(np.linalg.norm(step)) < 1e-8:
            break
    return th


def _extract_rank_r_with_identity_shift(M, r):
    """Remove the unique (d-r)-multiplicity real eigenvalue shift lambda*I_d from QK + lambda*I_d
    and project the shifted matrix onto its best rank-r SVD approximation.
    """
    d = M.shape[0]
    k_win = d - r
    evs = np.linalg.eigvals(M)
    real_evs = np.sort(evs[np.abs(evs.imag) < 1.5e-1].real)
    if len(real_evs) < k_win:
        real_evs = np.sort(evs.real)
    spans = [real_evs[i + k_win - 1] - real_evs[i] for i in range(len(real_evs) - k_win + 1)]
    i0 = int(np.argmin(spans))
    lam_shift = float(np.median(real_evs[i0 : i0 + k_win]))
    M_clean = M - lam_shift * np.eye(d, dtype=np.float64)
    U, s, Vt = np.linalg.svd(M_clean, full_matrices=False)
    return ((U[:, :r] * s[:r]) @ Vt[:r, :]).astype(np.float64)


def _zero_canon_dp(p):
    return {
        "dec_g": np.zeros_like(p["dec_g"]),
        "enc_bias": np.zeros_like(p["enc_bias"]),
        "dec_bias": np.zeros_like(p["dec_bias"]),
        "enc": [{k: np.zeros_like(v) for k, v in blk.items()} for blk in p["enc"]],
        "dec": [{k: np.zeros_like(v) for k, v in blk.items()} for blk in p["dec"]],
    }


def _add_canon_p(p, dp, alpha):
    return {
        "dec_g": (p["dec_g"] + alpha * dp["dec_g"]).astype(np.float64),
        "enc_bias": (p["enc_bias"] + alpha * dp["enc_bias"]).astype(np.float64),
        "dec_bias": (p["dec_bias"] + alpha * dp["dec_bias"]).astype(np.float64),
        "enc": [
            {k: (b[k] + alpha * db[k]).astype(np.float64) for k in b}
            for b, db in zip(p["enc"], dp["enc"])
        ],
        "dec": [
            {k: (b[k] + alpha * db[k]).astype(np.float64) for k in b}
            for b, db in zip(p["dec"], dp["dec"])
        ],
    }


def _lsmr_gn_polish(
    p_init,
    cfg: T5Config,
    datasets,
    mode: str,
    binfo: dict,
    n_iters: int = 10,
    damp_init: float = 1e-2,
    lsmr_maxiter: int = 150,
    tol_rel: float = 5e-7,
    bias_scale: float = 4.0,
    verbose: bool = True,
    label: str = "polish",
):
    """Matrix-free analytical multi-token LSMR Gauss-Newton polisher with bias preconditioning
    and FP32-noise-floor early stopping (all dataset inputs are bit-identical float32!)."""
    t0 = time.time()
    dec_bkts = binfo["dec_buckets"]
    enc_bkts = binfo["enc_buckets"]
    p = _add_canon_p(p_init, _zero_canon_dp(p_init), 0.0)
    b_sc = float(bias_scale) if mode not in ("enc_bias", "dec_bias") else 1.0

    def pack(pd, is_grad=False):
        s_b = b_sc if is_grad else (1.0 / b_sc)
        parts = []
        if mode in ("dec_self", "joint"):
            for blk in pd["dec"]:
                for k in ("sq", "sk", "sv", "so"):
                    parts.append(blk[k].ravel())
            parts.append((s_b * pd["dec_bias"][:, dec_bkts]).ravel())
        elif mode == "dec_bias":
            parts.append((s_b * pd["dec_bias"][:, dec_bkts]).ravel())
        if mode in ("cross", "joint"):
            for blk in pd["dec"]:
                for k in ("cq", "ck", "cv", "co"):
                    parts.append(blk[k].ravel())
        if mode in ("enc_self", "joint"):
            for blk in pd["enc"]:
                for k in ("q", "k", "v", "o"):
                    parts.append(blk[k].ravel())
            parts.append((s_b * pd["enc_bias"][:, enc_bkts]).ravel())
        elif mode == "enc_bias":
            parts.append((s_b * pd["enc_bias"][:, enc_bkts]).ravel())
        if mode == "joint":
            parts.append(pd["dec_g"].ravel())
            for blk in pd["dec"]:
                parts.append(blk["wi"].ravel())
                parts.append(blk["wo"].ravel())
            for blk in pd["enc"]:
                parts.append(blk["wi"].ravel())
                parts.append(blk["wo"].ravel())
        return np.concatenate(parts)

    def unpack_dp(vec):
        dp = _zero_canon_dp(p)
        off = 0
        if mode in ("dec_self", "joint"):
            for blk in dp["dec"]:
                for k in ("sq", "sk", "sv", "so"):
                    sz = blk[k].size
                    blk[k] = vec[off : off + sz].reshape(blk[k].shape)
                    off += sz
            sz = cfg.heads * len(dec_bkts)
            dp["dec_bias"][:, dec_bkts] = b_sc * vec[off : off + sz].reshape(cfg.heads, len(dec_bkts))
            off += sz
        elif mode == "dec_bias":
            sz = cfg.heads * len(dec_bkts)
            dp["dec_bias"][:, dec_bkts] = b_sc * vec[off : off + sz].reshape(cfg.heads, len(dec_bkts))
            off += sz
        if mode in ("cross", "joint"):
            for blk in dp["dec"]:
                for k in ("cq", "ck", "cv", "co"):
                    sz = blk[k].size
                    blk[k] = vec[off : off + sz].reshape(blk[k].shape)
                    off += sz
        if mode in ("enc_self", "joint"):
            for blk in dp["enc"]:
                for k in ("q", "k", "v", "o"):
                    sz = blk[k].size
                    blk[k] = vec[off : off + sz].reshape(blk[k].shape)
                    off += sz
            sz = cfg.heads * len(enc_bkts)
            dp["enc_bias"][:, enc_bkts] = b_sc * vec[off : off + sz].reshape(cfg.heads, len(enc_bkts))
            off += sz
        elif mode == "enc_bias":
            sz = cfg.heads * len(enc_bkts)
            dp["enc_bias"][:, enc_bkts] = b_sc * vec[off : off + sz].reshape(cfg.heads, len(enc_bkts))
            off += sz
        if mode == "joint":
            sz = dp["dec_g"].size
            dp["dec_g"] = vec[off : off + sz].reshape(dp["dec_g"].shape)
            off += sz
            for blk in dp["dec"]:
                for k in ("wi", "wo"):
                    sz = blk[k].size
                    blk[k] = vec[off : off + sz].reshape(blk[k].shape)
                    off += sz
            for blk in dp["enc"]:
                for k in ("wi", "wo"):
                    sz = blk[k].size
                    blk[k] = vec[off : off + sz].reshape(blk[k].shape)
                    off += sz
        return dp

    n_var = int(pack(p).size)
    targ_norm = math.sqrt(sum(float(np.sum(ds[2] ** 2)) for ds in datasets))
    n_eq = sum(int(ds[2].size) for ds in datasets)
    damp = damp_init

    def eval_all(p_cur):
        res_parts, caches = [], []
        for Xe, Yd, Y_targ, fixed_M in datasets:
            pred, c = canon_fwd(p_cur, cfg, Xe, Yd, fixed_M=fixed_M)
            res_parts.append((pred - Y_targ).ravel())
            caches.append(c)
        return np.concatenate(res_parts), caches

    res_vec, caches = eval_all(p)
    best_norm = float(np.linalg.norm(res_vec))
    rel = best_norm / max(targ_norm, 1e-12)
    if verbose:
        print(
            f"    [{label}] init rel_res={rel:.3e} (n_eq={n_eq}, n_var={n_var})",
            flush=True,
        )

    for it in range(n_iters):
        if rel <= tol_rel:
            break

        def matvec(v, _p=p, _caches=caches):
            dp = unpack_dp(v)
            outs = []
            for (Xe, Yd, _, _), c in zip(datasets, _caches):
                outs.append(canon_jvp(_p, dp, cfg, Xe, Yd, c).ravel())
            return np.concatenate(outs)

        def rmatvec(u, _p=p, _caches=caches):
            gp_tot = _zero_canon_dp(_p)
            off = 0
            for (_, _, Y_targ, _), c in zip(datasets, _caches):
                sz = Y_targ.size
                g_u = u[off : off + sz].reshape(Y_targ.shape)
                off += sz
                gp = canon_vjp(_p, cfg, g_u, c)
                gp_tot = _add_canon_p(gp_tot, gp, 1.0)
            return pack(gp_tot, is_grad=True)

        Jop = LinearOperator((n_eq, n_var), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
        sol = lsmr(Jop, -res_vec, damp=damp, atol=1e-10, btol=1e-10, maxiter=lsmr_maxiter)
        step = sol[0]
        dp_step = unpack_dp(step)
        prev_rel = rel
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            p_try = _add_canon_p(p, dp_step, alpha)
            r_try, c_try = eval_all(p_try)
            nrm_try = float(np.linalg.norm(r_try))
            if nrm_try < best_norm:
                p, res_vec, caches, best_norm = p_try, r_try, c_try, nrm_try
                rel = best_norm / max(targ_norm, 1e-12)
                damp = max(damp * 0.25, 1e-8)
                accepted = True
                break
        if not accepted:
            damp = min(damp * 5.0, 1.0)
        if verbose and (it in (0, 2, 5, n_iters - 1) or rel <= tol_rel):
            print(
                f"    [{label}] iter {it:2d}: rel_res={rel:.3e}, damp={damp:.1e}, lsmr_it={sol[2]}",
                flush=True,
            )
        if not accepted and damp >= 1.0:
            break
        if accepted and rel < 3e-6 and (prev_rel - rel) / max(prev_rel, 1e-30) < 2e-3:
            break

    if verbose:
        print(f"    [{label}] done in {time.time() - t0:.2f}s (final rel_res={rel:.3e})", flush=True)
    return p, rel


# ==============================================================================
# Stage B: Decoder Self-Attention (X_e = 0) in Online Native FP32
# ==============================================================================

def _screen_smooth_dec_bases_fp32(B_dec, W_dec, V_dec_col, cfg: T5Config, rng, K_y, scale=1.6, n_cand=8000):
    """Zero-query screening of float32-quantized Decoder inputs Y far from all ReLU hyperplanes."""
    d, eps = cfg.d, float(cfg.eps)
    cand = (rng.standard_normal((n_cand, d)) * scale).astype(np.float32).astype(np.float64)
    y = cand.copy()
    margins = np.full(n_cand, np.inf, dtype=np.float64)
    for l in range(cfg.dec_layers):
        y = y + rms_norm(y, eps) @ B_dec[l].T
        z = rms_norm(y, eps) @ W_dec[l].T
        margins = np.minimum(margins, np.min(np.abs(z), axis=1))
        y = y + np.maximum(z, 0.0) @ V_dec_col[l].T
    return cand[np.argsort(margins)[-K_y:]]


def _dec_n1_cache(y, B_dec, W_dec, V_dec_col, g_dec, cfg: T5Config):
    d, eps = cfg.d, float(cfg.eps)
    h = y.copy()
    JN1, Jffn = [], []
    for l in range(cfg.dec_layers):
        JN1.append(rms_jac(h, eps))
        h = h + B_dec[l] @ rms_norm(h, eps)
        jn3 = rms_jac(h, eps)
        z = W_dec[l] @ rms_norm(h, eps)
        Jffn.append(np.eye(d, dtype=np.float64) + (V_dec_col[l] * (z > 0.0)[None, :]) @ W_dec[l] @ jn3)
        h = h + V_dec_col[l] @ np.maximum(z, 0.0)
    J_fin = g_dec[:, None] * rms_jac(h, eps)
    return JN1, Jffn, J_fin


def recover_decoder_self_attention_fp32(query_full, rec_n1, cfg: T5Config, binfo: dict, rng, verbose=True):
    """Stage B: Complete zero-leakage Decoder Self-Attention recovery under online native FP32."""
    t0 = time.time()
    q32 = _make_q32(query_full)
    d, H, r, Ld, B, D_max, eps = (
        cfg.d, cfg.heads, cfg.dkv, cfg.dec_layers, cfg.buckets, cfg.max_distance, float(cfg.eps)
    )
    g_dec = rec_n1["g_dec"]
    B_dec = rec_n1["dec"]["B"]
    W_dec = rec_n1["dec"]["W"]
    V_dec_col = [v.T for v in rec_n1["dec"]["V"]]

    n_dec = binfo["dec_max_dist"] + 1
    n_b_gn = max(24, int(round(1.75 * d)))
    K_y = max(n_b_gn, d + 8)
    Y_base = _screen_smooth_dec_bases_fp32(B_dec, W_dec, V_dec_col, cfg, rng, K_y=K_y)
    dec_caches = [_dec_n1_cache(Y_base[ix], B_dec, W_dec, V_dec_col, g_dec, cfg) for ix in range(K_y)]

    # Step B.1: FP32-optimal central FD sweep (h_fd = 2e-2, exact quantized step!) across ALL k = 1..n_dec-1
    h_fd = 2.0e-2
    B_tot = n_b_gn * d * 2
    Xe_z = np.zeros((B_tot, 1, d), dtype=np.float32)
    Yd_b = np.empty((B_tot, n_dec, d), dtype=np.float32)
    denom_c = np.empty((n_b_gn, d), dtype=np.float64)
    idx = 0
    for ix in range(n_b_gn):
        yb32 = Y_base[ix].astype(np.float32)
        for c in range(d):
            yp = yb32.copy(); yp[c] = np.float32(float(yb32[c]) + h_fd)
            ym = yb32.copy(); ym[c] = np.float32(float(yb32[c]) - h_fd)
            denom_c[ix, c] = float(yp[c]) - float(ym[c])
            Yd_b[idx] = yb32; Yd_b[idx, 0] = yp; idx += 1
            Yd_b[idx] = yb32; Yd_b[idx, 0] = ym; idx += 1
    out_b = q32(Xe_z, Yd_b).reshape(n_b_gn, d, 2, n_dec, d)
    J_all = np.transpose(
        (out_b[:, :, 0, :, :] - out_b[:, :, 1, :, :]) / denom_c[:, :, None, None],
        (0, 2, 3, 1),
    )

    D0_all = []
    for ix in range(n_b_gn):
        JN1, Jffn, _ = dec_caches[ix]
        D0_list = [np.eye(d, dtype=np.float64)]
        for l in range(Ld):
            D0_list.append(Jffn[l] @ (D0_list[l] + B_dec[l] @ (JN1[l] @ D0_list[l])))
        D0_all.append(D0_list)

    # Step B.2a: Analytical GN on k=1 -> Bt1[0..Ld-1]
    def eval_k1(Bt1_list):
        out = np.zeros((n_b_gn, d, d), dtype=np.float64)
        for ix in range(n_b_gn):
            JN1, Jffn, J_fin = dec_caches[ix]
            D1 = np.zeros((d, d), dtype=np.float64)
            for l in range(Ld):
                D0n = JN1[l] @ D0_all[ix][l]
                D1n = JN1[l] @ D1
                D1 = Jffn[l] @ (D1 + (B_dec[l] - Bt1_list[l]) @ D1n + Bt1_list[l] @ D0n)
            out[ix] = J_fin @ D1
        return out

    Bt1 = [0.3 * B_dec[l].copy() for l in range(Ld)]
    n_p1 = Ld * d * d
    lam = 1e-6
    Y1_targ = J_all[:, 1]
    for _it in range(15):
        res_l, J_l = [], []
        for ix in range(n_b_gn):
            JN1, Jffn, J_fin = dec_caches[ix]
            D1_arr = [np.zeros((d, d), dtype=np.float64)]
            diff_n, A_1 = [], []
            for l in range(Ld):
                D0n = JN1[l] @ D0_all[ix][l]
                D1n = JN1[l] @ D1_arr[l]
                diff_n.append(D0n - D1n)
                A_1.append(Jffn[l] @ (np.eye(d) + (B_dec[l] - Bt1[l]) @ JN1[l]))
                D1_arr.append(Jffn[l] @ (D1_arr[l] + (B_dec[l] - Bt1[l]) @ D1n + Bt1[l] @ D0n))
            res_l.append((J_fin @ D1_arr[Ld] - Y1_targ[ix]).ravel())
            L_back = [None] * (Ld + 1)
            L_back[Ld] = J_fin
            for l in range(Ld - 1, -1, -1):
                L_back[l] = L_back[l + 1] @ A_1[l]
            J_ix = np.zeros((d * d, n_p1), dtype=np.float64)
            for l in range(Ld):
                J_ix[:, l * d * d : (l + 1) * d * d] = np.kron(L_back[l + 1] @ Jffn[l], diff_n[l].T)
            J_l.append(J_ix)
        J_m = np.vstack(J_l)
        r_v = np.concatenate(res_l)
        step = np.linalg.solve(J_m.T @ J_m + lam * np.eye(n_p1), -(J_m.T @ r_v))
        best_n = float(np.linalg.norm(r_v))
        for alpha in (1.0, 0.5, 0.25, 0.1):
            Bt_try = [Bt1[l] + alpha * step[l * d * d : (l + 1) * d * d].reshape(d, d) for l in range(Ld)]
            if float(np.linalg.norm((eval_k1(Bt_try) - Y1_targ).ravel())) < best_n:
                Bt1 = Bt_try
                lam = max(lam * 0.25, 1e-11)
                break
        else:
            lam *= 10.0
        if float(np.linalg.norm(step)) < 1e-8:
            break
    rel_k1 = float(np.linalg.norm(eval_k1(Bt1) - Y1_targ) / np.linalg.norm(Y1_targ))

    D1_all = []
    for ix in range(n_b_gn):
        JN1, Jffn, _ = dec_caches[ix]
        D1_list = [np.zeros((d, d), dtype=np.float64)]
        for l in range(Ld):
            D0n = JN1[l] @ D0_all[ix][l]
            D1n = JN1[l] @ D1_list[l]
            D1_list.append(Jffn[l] @ (D1_list[l] + (B_dec[l] - Bt1[l]) @ D1n + Bt1[l] @ D0n))
        D1_all.append(D1_list)

    # Step B.2b: Analytical GN on k=2 -> W20[0..Ld-1], W21[1..Ld-1]
    def eval_k2(W20_l, W21_l):
        out = np.zeros((n_b_gn, d, d), dtype=np.float64)
        for ix in range(n_b_gn):
            JN1, Jffn, J_fin = dec_caches[ix]
            D2 = np.zeros((d, d), dtype=np.float64)
            for l in range(Ld):
                D0n = JN1[l] @ D0_all[ix][l]
                D1n = JN1[l] @ D1_all[ix][l]
                D2n = JN1[l] @ D2
                if l == 0:
                    D2 = Jffn[l] @ (W20_l[0] @ D0n)
                else:
                    W21_c = W21_l[l - 1]
                    D2 = Jffn[l] @ (
                        D2 + (B_dec[l] - W20_l[l] - W21_c) @ D2n + W20_l[l] @ D0n + W21_c @ D1n
                    )
            out[ix] = J_fin @ D2
        return out

    W20 = [0.25 * B_dec[l].copy() for l in range(Ld)]
    W21 = [0.25 * B_dec[l].copy() for l in range(1, Ld)]
    n_p2 = (2 * Ld - 1) * d * d
    lam = 1e-6
    Y2_targ = J_all[:, 2]
    for _it in range(15):
        res_l, J_l = [], []
        for ix in range(n_b_gn):
            JN1, Jffn, J_fin = dec_caches[ix]
            D2_arr = [np.zeros((d, d), dtype=np.float64)]
            d02_n, d12_n, A_2 = [], [], []
            for l in range(Ld):
                D0n = JN1[l] @ D0_all[ix][l]
                D1n = JN1[l] @ D1_all[ix][l]
                D2n = JN1[l] @ D2_arr[l]
                d02_n.append(D0n - D2n)
                d12_n.append(D1n - D2n)
                if l == 0:
                    A_2.append(np.zeros((d, d), dtype=np.float64))
                    D2_arr.append(Jffn[l] @ (W20[0] @ D0n))
                else:
                    W21_c = W21[l - 1]
                    A_2.append(Jffn[l] @ (np.eye(d) + (B_dec[l] - W20[l] - W21_c) @ JN1[l]))
                    D2_arr.append(
                        Jffn[l] @ (D2_arr[l] + (B_dec[l] - W20[l] - W21_c) @ D2n + W20[l] @ D0n + W21_c @ D1n)
                    )
            res_l.append((J_fin @ D2_arr[Ld] - Y2_targ[ix]).ravel())
            L_back = [None] * (Ld + 1)
            L_back[Ld] = J_fin
            for l in range(Ld - 1, -1, -1):
                L_back[l] = L_back[l + 1] @ A_2[l]
            J_ix = np.zeros((d * d, n_p2), dtype=np.float64)
            for l in range(Ld):
                J_ix[:, l * d * d : (l + 1) * d * d] = np.kron(L_back[l + 1] @ Jffn[l], d02_n[l].T)
            for l in range(1, Ld):
                off = (Ld + l - 1) * d * d
                J_ix[:, off : off + d * d] = np.kron(L_back[l + 1] @ Jffn[l], d12_n[l].T)
            J_l.append(J_ix)
        J_m = np.vstack(J_l)
        r_v = np.concatenate(res_l)
        step = np.linalg.solve(J_m.T @ J_m + lam * np.eye(n_p2), -(J_m.T @ r_v))
        best_n = float(np.linalg.norm(r_v))
        for alpha in (1.0, 0.5, 0.25, 0.1):
            w20_t = [W20[l] + alpha * step[l * d * d : (l + 1) * d * d].reshape(d, d) for l in range(Ld)]
            w21_t = [
                W21[l - 1] + alpha * step[(Ld + l - 1) * d * d : (Ld + l) * d * d].reshape(d, d)
                for l in range(1, Ld)
            ]
            if float(np.linalg.norm((eval_k2(w20_t, w21_t) - Y2_targ).ravel())) < best_n:
                W20, W21 = w20_t, w21_t
                lam = max(lam * 0.25, 1e-11)
                break
        else:
            lam *= 10.0
        if float(np.linalg.norm(step)) < 1e-8:
            break
    rel_k2 = float(np.linalg.norm(eval_k2(W20, W21) - Y2_targ) / np.linalg.norm(Y2_targ))

    # Step B.3: Multi-Layer Optimal-Gap Bilateral (Left/Right Min-Cond) Generalized Pencil Splitting
    l_spec, c1, c2, lam_heads, spec_gap, _ = _find_best_spectral_mix_multilayer(Bt1, W20, B_dec, H, r)
    VO_dec_rec = np.zeros((Ld, H, d, d), dtype=np.float64)
    pi1_rec = np.zeros(H, dtype=np.float64)
    p20_rec = np.zeros(H, dtype=np.float64)
    max_cond_u = 0.0
    for l in range(Ld):
        vo_l, P_list, cond_u, side = _extract_bilateral_vo_projections(
            c1 * Bt1[l] + c2 * W20[l], B_dec[l], lam_heads, H, r
        )
        max_cond_u = max(max_cond_u, cond_u)
        for h in range(H):
            VO_dec_rec[l, h] = vo_l[h]
            if l == l_spec:
                pi1_rec[h] = _pencil_eigenvalue_from_proj(Bt1[l_spec], B_dec[l_spec], P_list[h], side=side)
                p20_rec[h] = _pencil_eigenvalue_from_proj(W20[l_spec], B_dec[l_spec], P_list[h], side=side)

    pi1_c = np.clip(pi1_rec, 1e-6, 1.0 - 1e-6)
    p20_c = np.clip(p20_rec, 1e-6, 1.0 - 1e-6)
    dec_bias_rec = np.zeros((H, B), dtype=np.float64)
    dec_bias_rec[:, 1] = np.log(pi1_c / (1.0 - pi1_c))
    dec_bias_rec[:, 2] = np.log(p20_c / ((1.0 - p20_c) * (1.0 - pi1_c)))

    # Step B.4: Sequential damped LM for ALL remaining causal dec_bias buckets (ZERO extra queries!)
    def exact_dec_J_k(bias_tab, k_end, n_b_use=3):
        pos = np.arange(k_end + 1, dtype=np.int64)
        bkt = relative_position_bucket_t5(pos[None, :] - pos[:, None], False, B, D_max)
        mask = pos[None, :] > pos[:, None]
        A_d = np.zeros((H, k_end + 1, k_end + 1), dtype=np.float64)
        for h in range(H):
            sc = np.where(mask, -np.inf, bias_tab[h][bkt])
            A_d[h] = softmax_np(sc, axis=-1)
        out = np.zeros((n_b_use, d, d), dtype=np.float64)
        for ix in range(n_b_use):
            JN1, Jffn, J_fin = dec_caches[ix]
            X = np.zeros((k_end + 1, d, d), dtype=np.float64)
            X[0] = np.eye(d, dtype=np.float64)
            for l in range(Ld):
                Xn = np.einsum("ab,jbc->jac", JN1[l], X)
                att = np.zeros_like(X)
                for h in range(H):
                    att += np.einsum("ab,ij,jbc->iac", VO_dec_rec[l, h], A_d[h], Xn)
                X = np.einsum("ab,ibc->iac", Jffn[l], X + att)
            out[ix] = J_fin @ X[k_end]
        return out

    n_b_bias = min(3, n_b_gn)
    for bk in binfo["dec_buckets"]:
        dist_k = binfo["dec_first_dist"][bk]
        if dist_k <= 2:
            continue
        target_v = J_all[:n_b_bias, dist_k].ravel()

        def _res_dec_bk(th_b, _bk=bk, _dk=dist_k, _tv=target_v):
            b_try = dec_bias_rec.copy()
            b_try[:, _bk] = th_b
            return exact_dec_J_k(b_try, _dk, n_b_bias).ravel() - _tv

        dec_bias_rec[:, bk] = _damped_bias_gn(_res_dec_bk, H)

    # Step B.5: Macroscopic 3-Token Mixed-Derivative PURE LINEAR SOLVE for QK_dec (th=ph=0.04!)
    pos3 = np.arange(3, dtype=np.int64)
    bkt3 = relative_position_bucket_t5(pos3[None, :] - pos3[:, None], False, B, D_max)
    mask3 = pos3[None, :] > pos3[:, None]
    A_d3 = np.array([softmax_np(np.where(mask3, -np.inf, dec_bias_rec[h][bkt3]), axis=-1) for h in range(H)])

    def fwd_dec_qk0_batch(Yd_batch):
        y = Yd_batch.copy()
        for l in range(Ld):
            hn = rms_norm(y, eps)
            att = np.zeros_like(y)
            for h in range(H):
                att += np.einsum("ij,bjd,de->bie", A_d3[h], hn, VO_dec_rec[l, h].T)
            y = y + att
            y = y + np.maximum(rms_norm(y, eps) @ W_dec[l].T, 0.0) @ V_dec_col[l].T
        return rms_norm(y, eps) * g_dec[None, None, :]

    def dec_qk_linear_op_sample(ix, wA, wB):
        yb = Y_base[ix]
        JN1_list, Jffn_list, J_fin = dec_caches[ix]
        y_l = yb.copy()
        YA = np.zeros((3, d), dtype=np.float64); YA[0] = wA
        YB = np.zeros((3, d), dtype=np.float64); YB[1] = wB
        u0_l, uA_l, uB_l = [], [], []
        for l in range(Ld):
            u0 = rms_norm(y_l, eps)
            jn1 = JN1_list[l]
            uA = YA @ jn1.T
            uB = YB @ jn1.T
            u0_l.append(u0); uA_l.append(uA); uB_l.append(uB)
            y_mid = y_l + B_dec[l] @ u0
            y_l = y_mid + V_dec_col[l] @ np.maximum(W_dec[l] @ rms_norm(y_mid, eps), 0.0)
            attA = np.zeros((3, d), dtype=np.float64)
            attB = np.zeros((3, d), dtype=np.float64)
            for h in range(H):
                attA += (A_d3[h] @ uA) @ VO_dec_rec[l, h].T
                attB += (A_d3[h] @ uB) @ VO_dec_rec[l, h].T
            YA = (YA + attA) @ Jffn_list[l].T
            YB = (YB + attB) @ Jffn_list[l].T
        L_rows = np.zeros((2 * d, Ld * H * d * d), dtype=np.float64)
        for out_tok_idx, tok_out in enumerate((1, 2)):
            G_post = [None] * Ld
            G_cur = np.zeros((3, d, d), dtype=np.float64)
            G_cur[tok_out] = J_fin
            for l in range(Ld - 1, -1, -1):
                G_mid = np.einsum("iab,bc->iac", G_cur, Jffn_list[l])
                G_post[l] = G_mid
                if l > 0:
                    G_pre = G_mid.copy()
                    for h in range(H):
                        GM = np.einsum("iab,bc->iac", G_mid, VO_dec_rec[l, h] @ JN1_list[l])
                        G_pre += np.einsum("ij,iac->jac", A_d3[h], GM)
                    G_cur = G_pre
            for l in range(Ld):
                u0, uA, uB = u0_l[l], uA_l[l], uB_l[l]
                for h in range(H):
                    Ah = A_d3[h]
                    bar_uA = Ah @ uA
                    bar_uB = Ah @ uB
                    GV = np.einsum("iab,bc->iac", G_post[l], VO_dec_rec[l, h])
                    C_right = np.zeros((d, d), dtype=np.float64)
                    for j in range(3):
                        v_j = np.einsum("iab,ib->a", GV, Ah[:, j : j + 1] * (uB[j][None, :] - bar_uB))
                        w_j = np.einsum("iab,ib->a", GV, Ah[:, j : j + 1] * (uA[j][None, :] - bar_uA))
                        C_right += np.outer(v_j, uA[j]) + np.outer(w_j, uB[j])
                    col0 = (l * H + h) * d * d
                    L_rows[out_tok_idx * d : (out_tok_idx + 1) * d, col0 : col0 + d * d] = np.einsum(
                        "p,oq->opq", u0, C_right
                    ).reshape(d, d * d)
        return L_rows

    n_samp = max(240, int(math.ceil(1.8 * Ld * H * d * d / (2 * d))))
    th_m, ph_m = 0.04, 0.04
    ix_list = [s % K_y for s in range(n_samp)]
    wA_list = rng.standard_normal((n_samp, d))
    wA_list /= np.linalg.norm(wA_list, axis=1, keepdims=True)
    wB_list = rng.standard_normal((n_samp, d))
    wB_list /= np.linalg.norm(wB_list, axis=1, keepdims=True)

    Yd_q = np.empty((n_samp, 4, 3, d), dtype=np.float64)
    for s in range(n_samp):
        yb, wA, wB = Y_base[ix_list[s]], wA_list[s], wB_list[s]
        Yd_q[s, 0] = [yb + th_m * wA, yb + ph_m * wB, yb]
        Yd_q[s, 1] = [yb + th_m * wA, yb - ph_m * wB, yb]
        Yd_q[s, 2] = [yb - th_m * wA, yb + ph_m * wB, yb]
        Yd_q[s, 3] = [yb - th_m * wA, yb - ph_m * wB, yb]
    # Bit-identical FP32 quantization for both oracle and QK=0 baseline!
    Yd_flat = Yd_q.reshape(-1, 3, d).astype(np.float32).astype(np.float64)
    Xe_flat = np.zeros((Yd_flat.shape[0], 1, d), dtype=np.float32)
    Yt_f = q32(Xe_flat, Yd_flat).reshape(n_samp, 4, 3, d)
    Y0_f = fwd_dec_qk0_batch(Yd_flat).reshape(n_samp, 4, 3, d)
    diff_mix = (
        (Yt_f[:, 0] - Yt_f[:, 1] - Yt_f[:, 2] + Yt_f[:, 3])
        - (Y0_f[:, 0] - Y0_f[:, 1] - Y0_f[:, 2] + Y0_f[:, 3])
    ) / (4.0 * th_m * ph_m)

    A_qk = np.zeros((n_samp * 2 * d, Ld * H * d * d), dtype=np.float64)
    b_qk = np.zeros(n_samp * 2 * d, dtype=np.float64)
    for s in range(n_samp):
        A_qk[s * 2 * d : (s + 1) * 2 * d] = dec_qk_linear_op_sample(ix_list[s], wA_list[s], wB_list[s])
        b_qk[s * 2 * d : (s + 1) * 2 * d] = np.concatenate([diff_mix[s, 1], diff_mix[s, 2]])

    qk_sol, *_ = np.linalg.lstsq(A_qk, b_qk, rcond=1e-5)
    # 2-pass trimmed OLS to reject any macroscopic th=ph=0.04 samples that grazed a ReLU kink
    s_res = np.linalg.norm((A_qk @ qk_sol - b_qk).reshape(n_samp, 2 * d), axis=1)
    k_keep = max(int(math.ceil(0.80 * n_samp)), int(math.ceil(1.25 * Ld * H * d * d / (2 * d))))
    if k_keep < n_samp:
        keep_s = np.argsort(s_res)[:k_keep]
        rows_keep = np.concatenate([np.arange(s * 2 * d, (s + 1) * 2 * d) for s in keep_s])
        qk_sol, *_ = np.linalg.lstsq(A_qk[rows_keep], b_qk[rows_keep], rcond=1e-5)
        rel_qk = float(np.linalg.norm(A_qk[rows_keep] @ qk_sol - b_qk[rows_keep]) / np.linalg.norm(b_qk[rows_keep]))
    else:
        rel_qk = float(np.linalg.norm(A_qk @ qk_sol - b_qk) / np.linalg.norm(b_qk))

    QK_dec_rec = np.zeros((Ld, H, d, d), dtype=np.float64)
    for l in range(Ld):
        for h in range(H):
            col0 = (l * H + h) * d * d
            M_raw = qk_sol[col0 : col0 + d * d].reshape(d, d)
            QK_lh = _extract_rank_r_with_identity_shift(M_raw, r)
            qk_nrm = float(np.linalg.norm(QK_lh))
            if qk_nrm > 1.25:
                QK_lh = QK_lh * (1.25 / qk_nrm)
            QK_dec_rec[l, h] = QK_lh

    p_canon = {
        "dec_g": g_dec.copy(),
        "enc_bias": np.zeros((H, B), dtype=np.float64),
        "dec_bias": dec_bias_rec.copy(),
        "enc": [],
        "dec": [],
    }
    for l in range(cfg.enc_layers):
        p_canon["enc"].append({
            "q": np.zeros((H, d, r), dtype=np.float64),
            "k": np.zeros((H, d, r), dtype=np.float64),
            "v": np.zeros((H, d, r), dtype=np.float64),
            "o": np.zeros((H, r, d), dtype=np.float64),
            "wi": rec_n1["enc"]["W"][l].T.copy(),
            "wo": rec_n1["enc"]["V"][l].copy(),
        })
    for l in range(Ld):
        sq = np.zeros((H, d, r), dtype=np.float64)
        sk = np.zeros((H, d, r), dtype=np.float64)
        sv = np.zeros((H, d, r), dtype=np.float64)
        so = np.zeros((H, r, d), dtype=np.float64)
        for h in range(H):
            A_q, B_k = factor_rank_r(QK_dec_rec[l, h], r)
            sq[h], sk[h] = A_q, B_k.T
            A_v, B_o = factor_rank_r(VO_dec_rec[l, h].T, r)
            sv[h], so[h] = A_v, B_o
        p_canon["dec"].append({
            "sq": sq, "sk": sk, "sv": sv, "so": so,
            "cq": np.zeros((H, d, r), dtype=np.float64),
            "ck": np.zeros((H, d, r), dtype=np.float64),
            "cv": np.zeros((H, d, r), dtype=np.float64),
            "co": np.zeros((H, r, d), dtype=np.float64),
            "wi": rec_n1["dec"]["W"][l].T.copy(),
            "wo": rec_n1["dec"]["V"][l].copy(),
        })

    if verbose:
        print(
            f"  [Stage B init] k1_res={rel_k1:.2e}, k2_res={rel_k2:.2e}, spec_gap={spec_gap:.4f}, "
            f"cond_U={max_cond_u:.1f}, qk_res={rel_qk:.2e} ({time.time() - t0:.2f}s)",
            flush=True,
        )

    # Step B.6: Bit-identical FP32-input Multi-Token Analytical LSMR-GN Polish on X_e = 0
    n_dec_pol = n_dec + 2
    n_dec_vars = Ld * H * 4 * d * r + H * len(binfo["dec_buckets"])
    n_short = max(90, int(math.ceil(2.4 * n_dec_vars / (5 * d))))
    n_long = max(24, int(math.ceil(0.9 * n_dec_vars / (n_dec_pol * d))))
    Yd_s = (rng.standard_normal((n_short, 5, d)) * 1.4).astype(np.float32).astype(np.float64)
    Yt_s = q32(np.zeros((n_short, 1, d), dtype=np.float32), Yd_s)
    Yd_l = (rng.standard_normal((n_long, n_dec_pol, d)) * 1.4).astype(np.float32).astype(np.float64)
    Yt_l = q32(np.zeros((n_long, 1, d), dtype=np.float32), Yd_l)
    datasets = [
        (None, Yd_s, Yt_s, np.zeros((n_short, 1, d), dtype=np.float64)),
        (None, Yd_l, Yt_l, np.zeros((n_long, 1, d), dtype=np.float64)),
    ]
    p_canon, rel_pol = _lsmr_gn_polish(
        p_canon, cfg, datasets, mode="dec_self", binfo=binfo,
        n_iters=18, damp_init=5e-3, lsmr_maxiter=160, tol_rel=1.5e-7, bias_scale=4.0,
        verbose=verbose, label="Stage B dec_self polish"
    )
    p_canon, rel_pol = _lsmr_gn_polish(
        p_canon, cfg, datasets, mode="dec_bias", binfo=binfo,
        n_iters=4, damp_init=1e-7, lsmr_maxiter=80, tol_rel=1.5e-7,
        verbose=verbose, label="Stage B dec_bias polish"
    )
    if rel_pol > 1e-5:
        p_canon, rel_pol = _lsmr_gn_polish(
            p_canon, cfg, datasets, mode="dec_self", binfo=binfo,
            n_iters=8, damp_init=1e-6, lsmr_maxiter=180, tol_rel=1.5e-7, bias_scale=6.0,
            verbose=verbose, label="Stage B dec_self polish-2"
        )
    diag = {
        "rel_k1": rel_k1, "rel_k2": rel_k2, "spec_gap": spec_gap, "max_cond_u": max_cond_u,
        "rel_qk_linear": rel_qk, "polish_rel_res": rel_pol, "elapsed_sec": time.time() - t0,
    }
    return p_canon, diag


# ==============================================================================
# Stage C: Decoder Cross-Attention in Online Native FP32
#   Single-Query Exact Memory (s_enc = 2e7, ZERO Richardson!) +
#   Macroscopic 2-Key Symmetric tanh(s*beta_h) Tensor-Jenrich + Polish
# ==============================================================================

def recover_cross_attention_fp32(query_full, rec_n1, p_canon, cfg: T5Config, binfo: dict, rng, verbose=True):
    """Stage C: Complete zero-leakage Decoder Cross-Attention recovery under online native FP32."""
    t0 = time.time()
    q32 = _make_q32(query_full)
    d, H, r, Ld, eps = cfg.d, cfg.heads, cfg.dkv, cfg.dec_layers, float(cfg.eps)
    sd = math.sqrt(float(d))
    g_dec = rec_n1["g_dec"]
    B_dec = rec_n1["dec"]["B"]
    C_dec = rec_n1["C"]
    W_dec = rec_n1["dec"]["W"]
    V_dec_col = [v.T for v in rec_n1["dec"]["V"]]

    # Single-query exact memory at s_enc = 2e7: residual O(1/s_enc) = 5e-8 < 0.5 FP32 ULP -> ZERO Richardson!
    s_enc = 2.0e7

    def query_exact_memory_single(V_keys_batch, Yd_batch):
        """V_keys_batch: (K, ne, d) unit-norm keys; Yd_batch: (K, nd, d) float32-quantized ->
        (out_64, M_exact_64) in ONE SINGLE QUERY per sample!"""
        Xe_32 = (s_enc * V_keys_batch).astype(np.float32)
        Yd_32 = Yd_batch.astype(np.float32)
        out = q32(Xe_32, Yd_32)
        Xe_64 = Xe_32.astype(np.float64)
        M_exact = sd * Xe_64 / np.maximum(np.linalg.norm(Xe_64, axis=-1, keepdims=True), 1e-12)
        return out, M_exact

    def query_exact_memory_2key(v0, v1, Yd_2d):
        K = Yd_2d.shape[0]
        V_k = np.broadcast_to(np.stack([v0, v1], axis=0)[None, :, :], (K, 2, d)).copy()
        out, _ = query_exact_memory_single(V_k, Yd_2d[:, None, :])
        return out[:, 0, :]

    def dec_fwd_live(m_base, Yd_2d, M_live=None, s2=0.0):
        K = Yd_2d.shape[0]
        y = Yd_2d.copy()
        q_list, y_pre_self, y_pre_ffn = [], [], []
        for l in range(Ld):
            y_pre_self.append(y.copy())
            y = y + rms_norm(y, eps) @ B_dec[l].T
            qn = rms_norm(y, eps)
            q_list.append(qn)
            cr = np.broadcast_to((C_dec[l] @ m_base)[None, :], (K, d))
            if M_live is not None and s2 != 0.0:
                cr = cr + (s2 * (qn @ M_live[l].T))
            y = y + cr
            y_pre_ffn.append(y.copy())
            z = rms_norm(y, eps) @ W_dec[l].T
            y = y + np.maximum(z, 0.0) @ V_dec_col[l].T
        return rms_norm(y, eps) * g_dec[None, :], q_list, y_pre_self, y_pre_ffn, y

    def compute_J_cross(y_pre_self, y_pre_ffn, y_fin):
        K = y_fin.shape[0]
        J_res = np.zeros((Ld, K, d, d), dtype=np.float64)
        for k in range(K):
            G = g_dec[:, None] * rms_jac(y_fin[k], eps)
            for l in range(Ld - 1, -1, -1):
                jn3 = rms_jac(y_pre_ffn[l][k], eps)
                z = W_dec[l] @ rms_norm(y_pre_ffn[l][k], eps)
                G = G @ (np.eye(d) + (V_dec_col[l] * (z > 0.0)[None, :]) @ W_dec[l] @ jn3)
                J_res[l, k] = G
                if l > 0:
                    G = G @ (np.eye(d) + B_dec[l] @ rms_jac(y_pre_self[l][k], eps))
        return J_res

    def screen_smooth_Y_for_v(v_unit, K_y):
        cand = (rng.standard_normal((8000, d)) * 1.8).astype(np.float32).astype(np.float64)
        y = cand.copy()
        margins = np.full(8000, np.inf, dtype=np.float64)
        m0 = sd * v_unit
        for l in range(Ld):
            y = y + rms_norm(y, eps) @ B_dec[l].T + (C_dec[l] @ m0)[None, :]
            z = rms_norm(y, eps) @ W_dec[l].T
            margins = np.minimum(margins, np.min(np.abs(z), axis=1))
            y = y + np.maximum(z, 0.0) @ V_dec_col[l].T
        return cand[np.argsort(margins)[-K_y:]]

    cubic_triples, cubic_mult = [], []
    for i in range(H):
        for j in range(i, H):
            for k in range(j, H):
                cubic_triples.append((i, j, k))
                cubic_mult.append(1.0 if i == j == k else (3.0 if (i == j or j == k) else 6.0))
    n_cub = len(cubic_triples)
    K_y = max(140, 5 * d + 32, int(math.ceil(3.2 * Ld * H * n_cub / d)) + 20)

    def jenrich_dir(w_unit, v_unit):
        Yd_b = screen_smooth_Y_for_v(v_unit, K_y)
        K = Yd_b.shape[0]
        # Macroscopic FP32-optimal angles balancing s^4 SNR (~750x) vs O(s^6 beta^5) tanh truncation!
        th1, th2 = 0.06, 0.12
        s1, s2 = math.sin(th1), math.sin(th2)
        c1, c2 = math.cos(th1), math.cos(th2)
        y_th1 = query_exact_memory_2key(c1 * v_unit + s1 * w_unit, c1 * v_unit - s1 * w_unit, Yd_b)
        y_th2 = query_exact_memory_2key(c2 * v_unit + s2 * w_unit, c2 * v_unit - s2 * w_unit, Yd_b)
        y0_1, *_ = dec_fwd_live(sd * c1 * v_unit, Yd_b)
        y0_2, *_ = dec_fwd_live(sd * c2 * v_unit, Yd_b)
        R_s2 = (s2 * s2 * ((y_th1 - y0_1) / (s1 * s1)) - s1 * s1 * ((y_th2 - y0_2) / (s2 * s2))) / (
            s2 * s2 - s1 * s1
        )
        _, q_0, ys0, yf0, yfin0 = dec_fwd_live(sd * v_unit, Yd_b)
        J_0 = compute_J_cross(ys0, yf0, yfin0)
        A_m = np.zeros((K * d, Ld * d * d), dtype=np.float64)
        for l in range(Ld):
            for k in range(K):
                A_m[k * d : (k + 1) * d, l * d * d : (l + 1) * d * d] = np.kron(
                    sd * J_0[l, k], q_0[l][k][None, :]
                )
        # 2-pass IRLS trim against any Decoder ReLU crossing at th2=0.12
        m_sol, *_ = np.linalg.lstsq(A_m, R_s2.ravel(), rcond=None)
        res_m = np.linalg.norm((A_m @ m_sol).reshape(K, d) - R_s2, axis=1)
        keep_m = np.argsort(res_m)[:max(int(round(0.80 * K)), Ld * d + 8)]
        A_mk = A_m.reshape(K, d, -1)[keep_m].reshape(-1, Ld * d * d)
        m_sol, *_ = np.linalg.lstsq(A_mk, R_s2[keep_m].ravel(), rcond=None)
        M_list = [m_sol[l * d * d : (l + 1) * d * d].reshape(d, d) for l in range(Ld)]

        # Order s^4 subtracting live s^2 Decoder response (th3=0.12, th4=0.20 keeps |s*beta| << 1!)
        M_live = [sd * M for M in M_list]
        th3, th4 = 0.12, 0.20
        s3, s4 = math.sin(th3), math.sin(th4)
        c3, c4 = math.cos(th3), math.cos(th4)
        y_th3 = query_exact_memory_2key(c3 * v_unit + s3 * w_unit, c3 * v_unit - s3 * w_unit, Yd_b)
        y_th4 = query_exact_memory_2key(c4 * v_unit + s4 * w_unit, c4 * v_unit - s4 * w_unit, Yd_b)
        y_l3, *_ = dec_fwd_live(sd * c3 * v_unit, Yd_b, M_live=M_live, s2=s3 * s3)
        y_l4, *_ = dec_fwd_live(sd * c4 * v_unit, Yd_b, M_live=M_live, s2=s4 * s4)
        R_s4 = (s4 * s4 * ((y_th3 - y_l3) / (s3 ** 4)) - s3 * s3 * ((y_th4 - y_l4) / (s4 ** 4))) / (
            s4 * s4 - s3 * s3
        )

        U_sub, V_sub = [], []
        A_4 = np.zeros((K * d, Ld * H * n_cub), dtype=np.float64)
        for l in range(Ld):
            U_l, _, Vt_l = np.linalg.svd(M_list[l], full_matrices=False)
            Ul, Vl = U_l[:, :H], Vt_l[:H, :].T
            U_sub.append(Ul); V_sub.append(Vl)
            Z = q_0[l] @ Vl
            Phi = np.empty((K, n_cub), dtype=np.float64)
            for im, ((i1, i2, i3), mc) in enumerate(zip(cubic_triples, cubic_mult)):
                Phi[:, im] = mc * Z[:, i1] * Z[:, i2] * Z[:, i3]
            off = l * H * n_cub
            for k in range(K):
                A_4[k * d : (k + 1) * d, off : off + H * n_cub] = np.kron(
                    -(sd / 3.0) * (J_0[l, k] @ Ul), Phi[k][None, :]
                )
        # 2-pass trimmed OLS on s^4 to eject ReLU crossings & high-|beta| tail points!
        k_sol, *_ = np.linalg.lstsq(A_4, R_s4.ravel(), rcond=None)
        res_4_pt = np.linalg.norm((A_4 @ k_sol).reshape(K, d) - R_s4, axis=1)
        keep_4 = np.argsort(res_4_pt)[:max(int(round(0.65 * K)), int(math.ceil(1.5 * Ld * H * n_cub / d)) + 10)]
        A_4k = A_4.reshape(K, d, -1)[keep_4].reshape(-1, Ld * H * n_cub)
        R_4k = R_s4[keep_4].ravel()
        k_sol, *_ = np.linalg.lstsq(A_4k, R_4k, rcond=None)
        res_s4 = float(np.linalg.norm(A_4k @ k_sol - R_4k) / np.linalg.norm(R_4k))

        u_out = np.zeros((Ld, H, d), dtype=np.float64)
        a_out = np.zeros((Ld, H, d), dtype=np.float64)
        max_imag = 0.0
        for l in range(Ld):
            Ul, Vl = U_sub[l], V_sub[l]
            M_sub = Ul.T @ M_list[l] @ Vl
            K_mat = k_sol[l * H * n_cub : (l + 1) * H * n_cub].reshape(H, n_cub)
            T = np.zeros((H, H, H, H), dtype=np.float64)
            for im, (i1, i2, i3) in enumerate(cubic_triples):
                val = K_mat[:, im]
                for p3 in set([(i1,i2,i3),(i1,i3,i2),(i2,i1,i3),(i2,i3,i1),(i3,i1,i2),(i3,i2,i1)]):
                    T[:, p3[0], p3[1], p3[2]] = val
            best_score, best_A, best_im = -1e18, None, 1e9
            M_sub_inv = np.linalg.inv(M_sub)
            for _ in range(36):
                g = rng.standard_normal(H)
                E_mat = np.einsum("pijk,j,k->pi", T, g, g) @ M_sub_inv
                ev, evec = np.linalg.eig(E_mat)
                im = float(np.max(np.abs(ev.imag)))
                ev_r = ev.real
                order = np.argsort(ev_r)
                gap = float(np.min(np.diff(ev_r[order]))) if H > 1 else 1.0
                score = gap if im < 5e-2 else -1e3 - im
                if score > best_score:
                    best_score, best_A, best_im = score, evec[:, order].real, im
            max_imag = max(max_imag, best_im)
            B_hat = (np.linalg.solve(best_A, M_sub)).T
            U_hat = Ul @ best_A
            V_hat = Vl @ B_hat
            c_fix, *_ = np.linalg.lstsq(U_hat, C_dec[l] @ w_unit, rcond=None)
            for h in range(H):
                u_out[l, h] = c_fix[h] * U_hat[:, h]
                a_out[l, h] = V_hat[:, h] / c_fix[h]
        return u_out, a_out, res_s4, max_imag

    # Well-conditioned 2-step orthogonal continuation (cond(W) ~ 1.4 vs 55!) + c_fix guard + trimmed OLS!
    Q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
    w0 = np.sum(Q_orth, axis=0)
    w0 /= np.linalg.norm(w0)
    v_ref = rng.standard_normal(d); v_ref /= np.linalg.norm(v_ref)
    v0 = v_ref - float(np.dot(v_ref, w0)) * w0; v0 /= np.linalg.norm(v0)

    def _pick_v_perp(w_vec, v_prev):
        vv = v_prev - float(np.dot(v_prev, w_vec)) * w_vec
        if float(np.linalg.norm(vv)) < 0.2:
            vv = rng.standard_normal(d)
            vv = vv - float(np.dot(vv, w_vec)) * w_vec
        return vv / np.linalg.norm(vv)

    def _safe_jenrich(w_vec, v_hint):
        """Retry with fresh orthogonal v if an unlucky probe draws r4 > 0.10 (e.g. near-kink beta_h)."""
        best_res = None
        v_cur = v_hint
        for _try in range(3):
            u_t, a_t, r4_t, im_t = jenrich_dir(w_vec, v_cur)
            if best_res is None or r4_t < best_res[2]:
                best_res = (u_t, a_t, r4_t, im_t)
            if r4_t <= 0.10:
                break
            rv = rng.standard_normal(d)
            rv -= float(np.dot(rv, w_vec)) * w_vec
            v_cur = rv / np.linalg.norm(rv)
        return best_res

    def _match_heads(u_ref, a_ref, u_new, a_new):
        u_m = np.zeros_like(u_new)
        a_m = np.zeros_like(a_new)
        for l in range(Ld):
            cost = np.zeros((H, H), dtype=np.float64)
            for h0 in range(H):
                for hk in range(H):
                    cost[h0, hk] = (
                        np.linalg.norm(u_new[l, hk] - u_ref[l, h0]) / (np.linalg.norm(u_ref[l, h0]) + 1e-12)
                        + np.linalg.norm(a_new[l, hk] - a_ref[l, h0]) / (np.linalg.norm(a_ref[l, h0]) + 1e-12)
                    )
            _, perm_k = linear_sum_assignment(cost)
            for h0 in range(H):
                u_m[l, h0] = u_new[l, perm_k[h0]]
                a_m[l, h0] = a_new[l, perm_k[h0]]
        return u_m, a_m

    u0, a0, worst_r4, worst_im = _safe_jenrich(w0, v0)
    W_dirs = [w0]
    U_list = [u0]
    A_list = [a0]
    r4_list = [worst_r4]
    for k in range(d):
        qk = Q_orth[k]
        # Intermediate bridge w_mid (angle ~35 deg from w0 and ~28 deg from qk) for 100% safe head tracking
        w_mid = 0.65 * w0 + 0.76 * qk
        w_mid /= np.linalg.norm(w_mid)
        v_mid = _pick_v_perp(w_mid, v0)
        um_raw, am_raw, r4_m, im_m = _safe_jenrich(w_mid, v_mid)
        worst_r4 = max(worst_r4, r4_m); worst_im = max(worst_im, im_m)
        um, am = _match_heads(u0, a0, um_raw, am_raw)
        W_dirs.append(w_mid); U_list.append(um); A_list.append(am); r4_list.append(r4_m)

        vq = _pick_v_perp(qk, v_mid)
        uq_raw, aq_raw, r4_q, im_q = _safe_jenrich(qk, vq)
        worst_r4 = max(worst_r4, r4_q); worst_im = max(worst_im, im_q)
        uq, aq = _match_heads(um, am, uq_raw, aq_raw)
        W_dirs.append(qk); U_list.append(uq); A_list.append(aq); r4_list.append(r4_q)

    W_mat = np.stack(W_dirs, axis=0)  # (2d+1, d), cond(W_mat) ~ 2.75!
    U_all = np.transpose(np.stack(U_list, axis=0), (1, 2, 0, 3))  # (Ld, H, 2d+1, d)
    A_all = np.transpose(np.stack(A_list, axis=0), (1, 2, 0, 3))  # (Ld, H, 2d+1, d)
    r4_arr = np.asarray(r4_list, dtype=np.float64)
    n_dirs = len(W_dirs)
    k_trim = max(d + 4, int(round(0.85 * n_dirs)))

    for l in range(Ld):
        cq = np.zeros((H, d, r), dtype=np.float64)
        ck = np.zeros((H, d, r), dtype=np.float64)
        cv = np.zeros((H, d, r), dtype=np.float64)
        co = np.zeros((H, r, d), dtype=np.float64)
        for h in range(H):
            # 2-pass trimmed OLS across 2d+1 well-conditioned directions (rejecting any bad r4 / tiny c_fix!)
            un = np.linalg.norm(U_all[l, h], axis=1)
            an = np.linalg.norm(A_all[l, h], axis=1)
            ok_mag = (r4_arr <= 0.15) & (an <= 5.0 * float(np.median(an)) + 1e-12) & (un <= 5.0 * float(np.median(un)) + 1e-12)
            idx_m = np.flatnonzero(ok_mag)
            if len(idx_m) < d + 2:
                idx_m = np.arange(n_dirs)
            C_tmp = np.linalg.lstsq(W_mat[idx_m], U_all[l, h, idx_m], rcond=None)[0]
            Q_tmp = np.linalg.lstsq(W_mat[idx_m], A_all[l, h, idx_m], rcond=None)[0]
            e_dir = (
                np.linalg.norm(W_mat[idx_m] @ C_tmp - U_all[l, h, idx_m], axis=1) / (float(np.median(un)) + 1e-12)
                + np.linalg.norm(W_mat[idx_m] @ Q_tmp - A_all[l, h, idx_m], axis=1) / (float(np.median(an)) + 1e-12)
            )
            keep_d = idx_m[np.argsort(e_dir)[:min(len(idx_m), k_trim)]]
            C_lh_col = np.linalg.lstsq(W_mat[keep_d], U_all[l, h, keep_d], rcond=None)[0].T
            QK_lh = (np.linalg.lstsq(W_mat[keep_d], A_all[l, h, keep_d], rcond=None)[0].T) / sd
            A_q, B_k = factor_rank_r(QK_lh, r)
            cq[h], ck[h] = A_q, B_k.T
            A_v, B_o = factor_rank_r(C_lh_col.T, r)
            cv[h], co[h] = A_v, B_o
        p_canon["dec"][l]["cq"] = cq
        p_canon["dec"][l]["ck"] = ck
        p_canon["dec"][l]["cv"] = cv
        p_canon["dec"][l]["co"] = co

    if verbose:
        print(
            f"  [Stage C init] single-query s_enc={s_enc:.0e} {n_dirs}-dir Orth-Jenrich: "
            f"worst_r4={worst_r4:.2e}, worst_imag={worst_im:.2e}, cond(W)={np.linalg.cond(W_mat):.2f} "
            f"({time.time() - t0:.2f}s)",
            flush=True,
        )

    # Single-Query Exact-Memory Multi-Key Analytical LSMR-GN Polish (ZERO Richardson!)
    n_cross_vars = Ld * H * 4 * d * r
    n_keep = max(112, int(math.ceil(2.4 * n_cross_vars / (4 * d))))
    W_enc_all = np.vstack(rec_n1["enc"]["W"])
    W_enc_u = W_enc_all / np.maximum(np.linalg.norm(W_enc_all, axis=1, keepdims=True), 1e-12)
    pool_keys = rng.standard_normal((n_keep * 4 * 8, d)).astype(np.float64)
    pool_keys /= np.linalg.norm(pool_keys, axis=-1, keepdims=True)
    key_margins = np.min(np.abs(pool_keys @ W_enc_u.T), axis=1)
    top_keys = pool_keys[np.argsort(key_margins)[-(n_keep * 4) :]]
    rng.shuffle(top_keys)
    V_keys = top_keys.reshape(n_keep, 4, d)

    Yd_pol = (rng.standard_normal((n_keep, 4, d)) * 1.4).astype(np.float32).astype(np.float64)
    Y_targ, M_exact = query_exact_memory_single(V_keys, Yd_pol)
    cur_Yd, cur_Yt, cur_M = Yd_pol, Y_targ, M_exact
    p_canon, rel_pol = _lsmr_gn_polish(
        p_canon, cfg, [(None, cur_Yd, cur_Yt, cur_M)], mode="cross", binfo=binfo,
        n_iters=10, damp_init=1e-2, lsmr_maxiter=150, tol_rel=5e-7, verbose=verbose, label="Stage C cross polish-1"
    )
    min_keep_abs = max(int(0.80 * n_keep), int(math.ceil(1.6 * n_cross_vars / (4 * d))))
    for trim_pass in range(1, 3):
        if rel_pol <= 1e-6:
            break
        pred_chk, _ = canon_fwd(p_canon, cfg, None, cur_Yd, fixed_M=cur_M)
        s_err = np.max(np.abs(pred_chk - cur_Yt), axis=(1, 2))
        med_e = float(np.median(s_err))
        if len(cur_Yd) > min_keep_abs and float(np.max(s_err)) > 4.0 * max(med_e, 1e-6):
            good_mask = s_err <= max(3.5 * med_e, 2e-6)
            n_good = int(np.sum(good_mask))
            idx2 = np.argsort(s_err)[:min_keep_abs] if n_good < min_keep_abs else np.where(good_mask)[0]
            if len(idx2) < len(cur_Yd):
                if verbose:
                    print(
                        f"    [Stage C outlier trim-{trim_pass}] kept {len(idx2)}/{len(cur_Yd)} samples "
                        f"(med={med_e:.2e}, max_before={np.max(s_err):.2e}, max_after={np.max(s_err[idx2]):.2e})",
                        flush=True,
                    )
                cur_Yd, cur_Yt, cur_M = cur_Yd[idx2], cur_Yt[idx2], cur_M[idx2]
                p_canon, rel_pol = _lsmr_gn_polish(
                    p_canon, cfg, [(None, cur_Yd, cur_Yt, cur_M)], mode="cross", binfo=binfo,
                    n_iters=6, damp_init=max(1e-6, 0.1 * rel_pol), lsmr_maxiter=150, tol_rel=5e-7,
                    verbose=verbose, label=f"Stage C cross polish-{trim_pass + 1}"
                )
    diag = {
        "worst_r4": worst_r4, "worst_imag": worst_im, "cond_W": float(np.linalg.cond(W_mat)),
        "polish_rel_res": rel_pol, "elapsed_sec": time.time() - t0,
    }
    return p_canon, diag


# ==============================================================================
# Stage D: Encoder Self-Attention in Online Native FP32
# ==============================================================================

def recover_encoder_self_attention_fp32(query_full, rec_n1, p_canon, cfg: T5Config, binfo: dict, rng, verbose=True):
    """Stage D: Complete zero-leakage Encoder Self-Attention recovery under online native FP32."""
    t0 = time.time()
    q32 = _make_q32(query_full)
    d, H, r, Le, Ld, B, D_max, eps = (
        cfg.d, cfg.heads, cfg.dkv, cfg.enc_layers, cfg.dec_layers, cfg.buckets, cfg.max_distance, float(cfg.eps)
    )
    g_dec = rec_n1["g_dec"]
    B_dec = rec_n1["dec"]["B"]
    C_dec = rec_n1["C"]
    W_dec = rec_n1["dec"]["W"]
    V_dec_col = [v.T for v in rec_n1["dec"]["V"]]
    B_enc = rec_n1["enc"]["B"]
    W_enc = rec_n1["enc"]["W"]
    V_enc_col = [v.T for v in rec_n1["enc"]["V"]]

    def enc_n1_cache(x):
        h = x.copy()
        JN1, Jffn = [], []
        for l in range(Le):
            JN1.append(rms_jac(h, eps))
            h = h + B_enc[l] @ rms_norm(h, eps)
            jn2 = rms_jac(h, eps)
            z = W_enc[l] @ rms_norm(h, eps)
            Jffn.append(np.eye(d) + (V_enc_col[l] * (z > 0.0)[None, :]) @ W_enc[l] @ jn2)
            h = h + V_enc_col[l] @ np.maximum(z, 0.0)
        return rms_norm(h, eps), rms_jac(h, eps), JN1, Jffn

    def dec_dF_dM_n1(m_unit, yd):
        y = yd.copy()
        J_m = np.zeros((d, d), dtype=np.float64)
        for l in range(Ld):
            J_y1 = np.eye(d) + B_dec[l] @ rms_jac(y, eps)
            y = y + B_dec[l] @ rms_norm(y, eps)
            J_m = J_y1 @ J_m + C_dec[l]
            y = y + C_dec[l] @ m_unit
            jn3 = rms_jac(y, eps)
            z = W_dec[l] @ rms_norm(y, eps)
            J_m = (np.eye(d) + (V_dec_col[l] * (z > 0.0)[None, :]) @ W_dec[l] @ jn3) @ J_m
            y = y + V_dec_col[l] @ np.maximum(z, 0.0)
        return (g_dec[:, None] * rms_jac(y, eps)) @ J_m

    n_b_gn = max(24, int(round(1.75 * d)))
    K_x = max(n_b_gn, d + 12)
    cand_x = (rng.standard_normal((12000, d)) * 1.5).astype(np.float32).astype(np.float64)
    margins_x = np.full(12000, np.inf, dtype=np.float64)
    hc = cand_x.copy()
    for l in range(Le):
        hc = hc + rms_norm(hc, eps) @ B_enc[l].T
        zc = rms_norm(hc, eps) @ W_enc[l].T
        margins_x = np.minimum(margins_x, np.min(np.abs(zc), axis=1))
        hc = hc + np.maximum(zc, 0.0) @ V_enc_col[l].T
    X_base = cand_x[np.argsort(margins_x)[-K_x:]]

    Y_probes = np.zeros((K_x, 2, d), dtype=np.float64)
    Q_read, T_read, enc_caches = [], [], []
    for ix in range(K_x):
        m_u, jn_fin, JN1, Jffn = enc_n1_cache(X_base[ix])
        enc_caches.append((m_u, jn_fin, JN1, Jffn))
        cand_y = (rng.standard_normal((1500, d)) * 1.8).astype(np.float32).astype(np.float64)
        my = np.full(1500, np.inf, dtype=np.float64)
        yc = cand_y.copy()
        for l in range(Ld):
            yc = yc + rms_norm(yc, eps) @ B_dec[l].T + (C_dec[l] @ m_u)[None, :]
            zc = rms_norm(yc, eps) @ W_dec[l].T
            my = np.minimum(my, np.min(np.abs(zc), axis=1))
            yc = yc + np.maximum(zc, 0.0) @ V_dec_col[l].T
        Y_probes[ix] = cand_y[np.argsort(my)[-2:]]
        R_ix = np.vstack([dec_dF_dM_n1(m_u, Y_probes[ix, p]) @ jn_fin for p in range(2)])
        q_r, t_r = np.linalg.qr(R_ix, mode="reduced")
        Q_read.append(q_r)
        T_read.append(t_r)

    h_fd = 2.0e-2

    def measure_QTdY(ne, j0, n_bases=n_b_gn):
        B_tot = n_bases * 2 * d * 2
        Xe_b = np.empty((B_tot, ne, d), dtype=np.float32)
        Yd_b = np.empty((B_tot, 1, d), dtype=np.float32)
        denom_c = np.empty((n_bases, d), dtype=np.float64)
        k = 0
        for ix in range(n_bases):
            xb32 = X_base[ix].astype(np.float32)
            for c in range(d):
                xp = xb32.copy(); xp[c] = np.float32(float(xb32[c]) + h_fd)
                xm = xb32.copy(); xm[c] = np.float32(float(xb32[c]) - h_fd)
                denom_c[ix, c] = float(xp[c]) - float(xm[c])
            for p in range(2):
                yd32 = Y_probes[ix, p].astype(np.float32)
                for c in range(d):
                    xp = xb32.copy(); xp[c] = np.float32(float(xb32[c]) + h_fd)
                    xm = xb32.copy(); xm[c] = np.float32(float(xb32[c]) - h_fd)
                    Xe_b[k] = xb32; Xe_b[k, j0] = xp; Yd_b[k, 0] = yd32; k += 1
                    Xe_b[k] = xb32; Xe_b[k, j0] = xm; Yd_b[k, 0] = yd32; k += 1
        out = q32(Xe_b, Yd_b)[:, 0, :].reshape(n_bases, 2, d, 2, d)
        dY = np.transpose(
            (out[:, :, :, 0, :] - out[:, :, :, 1, :]) / denom_c[:, None, :, None],
            (0, 1, 3, 2),
        ).reshape(n_bases, 2 * d, d)
        return np.array([Q_read[ix].T @ dY[ix] for ix in range(n_bases)], dtype=np.float64)

    def exact_TG_from_params(VO_T, enc_bias, ne, j0, n_bases=2):
        pos = np.arange(ne, dtype=np.int64)
        bkt = relative_position_bucket_t5(pos[None, :] - pos[:, None], True, B, D_max)
        A = np.array([softmax_np(enc_bias[h][bkt], axis=-1) for h in range(H)])
        TG = np.zeros((n_bases, d, d), dtype=np.float64)
        for ix in range(n_bases):
            _, _, JN1, Jffn = enc_caches[ix]
            X = np.zeros((ne, d, d), dtype=np.float64)
            X[j0] = np.eye(d, dtype=np.float64)
            for l in range(Le):
                Xn = np.einsum("ab,jbc->jac", JN1[l], X)
                att = np.zeros_like(X)
                for h in range(H):
                    att += np.einsum("ab,ij,jbc->iac", VO_T[l, h], A[h], Xn)
                X = np.einsum("ab,ibc->iac", Jffn[l], X + att)
            TG[ix] = T_read[ix] @ X.mean(axis=0)
        return TG

    # Step D.1: QR-compressed (S, Delta) analytical GN on n_e = 2, j0 = 0
    Y2_meas = measure_QTdY(2, 0, n_bases=n_b_gn)

    def eval_SDelta_TG(U_list, V_list):
        out = np.zeros((n_b_gn, d, d), dtype=np.float64)
        for ix in range(n_b_gn):
            _, _, JN1, Jffn = enc_caches[ix]
            S = np.eye(d, dtype=np.float64)
            D = np.eye(d, dtype=np.float64)
            for l in range(Le):
                Sn = JN1[l] @ S
                Dn = JN1[l] @ D
                S = Jffn[l] @ (S + B_enc[l] @ Sn + U_list[l] @ Dn)
                if l < Le - 1:
                    D = Jffn[l] @ (D + V_list[l] @ Dn)
            out[ix] = 0.5 * (T_read[ix] @ S)
        return out

    U_rec = [np.zeros((d, d), dtype=np.float64) for _ in range(Le)]
    V_rec = [np.zeros((d, d), dtype=np.float64) for _ in range(Le - 1)]
    n_p = (2 * Le - 1) * d * d
    lam = 1e-6
    for _it in range(16):
        res_l, J_l = [], []
        for ix in range(n_b_gn):
            _, _, JN1, Jffn = enc_caches[ix]
            S_arr, D_arr, Dn_arr, A_S, A_U, A_D = (
                [np.eye(d, dtype=np.float64)], [np.eye(d, dtype=np.float64)], [], [], [], []
            )
            for l in range(Le):
                Sn = JN1[l] @ S_arr[l]
                Dn = JN1[l] @ D_arr[l]
                Dn_arr.append(Dn)
                A_S.append(Jffn[l] @ (np.eye(d) + B_enc[l] @ JN1[l]))
                A_U.append(Jffn[l] @ U_rec[l] @ JN1[l])
                S_arr.append(Jffn[l] @ (S_arr[l] + B_enc[l] @ Sn + U_rec[l] @ Dn))
                if l < Le - 1:
                    A_D.append(Jffn[l] @ (np.eye(d) + V_rec[l] @ JN1[l]))
                    D_arr.append(Jffn[l] @ (D_arr[l] + V_rec[l] @ Dn))
            res_l.append((0.5 * (T_read[ix] @ S_arr[Le]) - Y2_meas[ix]).ravel())
            L_S = [None] * (Le + 1)
            L_D = [None] * (Le + 1)
            L_S[Le] = 0.5 * T_read[ix]
            L_D[Le] = np.zeros((d, d), dtype=np.float64)
            for l in range(Le - 1, -1, -1):
                L_S[l] = L_S[l + 1] @ A_S[l]
                L_D[l] = L_S[l + 1] @ A_U[l] + (L_D[l + 1] @ A_D[l] if l < Le - 1 else 0.0)
            J_ix = np.zeros((d * d, n_p), dtype=np.float64)
            for l in range(Le):
                J_ix[:, l * d * d : (l + 1) * d * d] = np.kron(L_S[l + 1] @ Jffn[l], Dn_arr[l].T)
            for l in range(Le - 1):
                off = (Le + l) * d * d
                J_ix[:, off : off + d * d] = np.kron(L_D[l + 1] @ Jffn[l], Dn_arr[l].T)
            J_l.append(J_ix)
        J_m = np.vstack(J_l)
        r_v = np.concatenate(res_l)
        step = np.linalg.solve(J_m.T @ J_m + lam * np.eye(n_p), -(J_m.T @ r_v))
        best_n = float(np.linalg.norm(r_v))
        for alpha in (1.0, 0.5, 0.25, 0.1):
            U_try = [U_rec[l] + alpha * step[l * d * d : (l + 1) * d * d].reshape(d, d) for l in range(Le)]
            V_try = [
                V_rec[l] + alpha * step[(Le + l) * d * d : (Le + l + 1) * d * d].reshape(d, d)
                for l in range(Le - 1)
            ]
            if float(np.linalg.norm((eval_SDelta_TG(U_try, V_try) - Y2_meas).ravel())) < best_n:
                U_rec, V_rec = U_try, V_try
                lam = max(lam * 0.25, 1e-11)
                break
        else:
            lam *= 10.0
        if float(np.linalg.norm(step)) < 1e-8:
            break
    rel_sd = float(np.linalg.norm(eval_SDelta_TG(U_rec, V_rec) - Y2_meas) / np.linalg.norm(Y2_meas))

    # Step D.2: Multi-Layer Optimal-Gap Bilateral (Left/Right Min-Cond) Generalized Pencil Splitting
    # with Last-Layer Cross-Check when early layers draw high cond(B_enc[l]) (e.g. cond > 3000)
    l_spec, c1, c2, lam_heads, spec_gap, _ = _find_best_spectral_mix_multilayer(
        U_rec[: Le - 1], V_rec[: Le - 1], B_enc[: Le - 1], H, r
    )
    VO_enc_rec = np.zeros((Le, H, d, d), dtype=np.float64)
    alpha_rec = np.zeros(H, dtype=np.float64)
    gamma_rec = np.zeros(H, dtype=np.float64)
    cond_u_layers = np.zeros(Le, dtype=np.float64)
    vo_ratio_layers = np.zeros(Le, dtype=np.float64)
    for l in range(Le - 1):
        vo_l, P_list, cond_u, side = _extract_bilateral_vo_projections(
            c1 * U_rec[l] + c2 * V_rec[l], B_enc[l], lam_heads, H, r
        )
        cond_u_layers[l] = cond_u
        bn = max(float(np.linalg.norm(B_enc[l])), 1e-12)
        vo_ratio_layers[l] = max(float(np.linalg.norm(vo_l[h])) / bn for h in range(H))
        for h in range(H):
            VO_enc_rec[l, h] = vo_l[h]
            if l == l_spec:
                alpha_rec[h] = _pencil_eigenvalue_from_proj(U_rec[l_spec], B_enc[l_spec], P_list[h], side=side)
                gamma_rec[h] = _pencil_eigenvalue_from_proj(V_rec[l_spec], B_enc[l_spec], P_list[h], side=side)

    vo_last, _, cond_u_last, _ = _extract_bilateral_vo_projections(
        U_rec[Le - 1], B_enc[Le - 1], alpha_rec, H, r
    )
    cond_u_layers[Le - 1] = cond_u_last
    bn_last = max(float(np.linalg.norm(B_enc[Le - 1])), 1e-12)
    vo_ratio_layers[Le - 1] = max(float(np.linalg.norm(vo_last[h])) / bn_last for h in range(H))
    for h in range(H):
        VO_enc_rec[Le - 1, h] = vo_last[h]

    max_cond_u = float(np.max(cond_u_layers[: Le - 1]))
    max_vo_early = float(np.max(vo_ratio_layers[: Le - 1]))
    cond_B_spec = float(np.linalg.cond(B_enc[l_spec]))
    cond_B_last = float(np.linalg.cond(B_enc[Le - 1]))

    # Cross-check / rescue via last-layer (U_rec[Le-1], B_enc[Le-1]) + joint 2-pencil SVD
    # whenever early l_spec is ill-conditioned (completely avoiding inversion of B_enc[l_spec])
    if (cond_B_spec > 2500.0 or max_cond_u > 150.0 or max_vo_early > 2.5 or cond_u_last > 200.0) and cond_B_last < cond_B_spec:
        evs_last = scipy_eigvals(U_rec[Le - 1], B_enc[Le - 1])
        if np.all(np.isfinite(evs_last)) and float(np.max(np.abs(evs_last.imag))) <= 0.25:
            ev_lr = np.sort(evs_last.real)
            alpha_l1 = np.array([float(np.median(ev_lr[h * r : (h + 1) * r])) for h in range(H)], dtype=np.float64)
            vo_last_c, _, cond_last_c, _ = _extract_bilateral_vo_projections(
                U_rec[Le - 1], B_enc[Le - 1], alpha_l1, H, r
            )
            gamma_c, vo_spec_c, cond_spec_c, _ = _joint_pencil_gamma_and_vo(
                U_rec[l_spec], V_rec[l_spec], B_enc[l_spec], alpha_l1, H, r
            )
            VO_alt = np.zeros((Le, H, d, d), dtype=np.float64)
            cond_alt = np.zeros(Le, dtype=np.float64)
            ratio_alt = np.zeros(Le, dtype=np.float64)
            for l in range(Le - 1):
                if l == l_spec:
                    vo_l, c_l = vo_spec_c, cond_spec_c
                else:
                    vo_l, c_l, _ = _extract_joint_pencil_vo(
                        U_rec[l], V_rec[l], B_enc[l], alpha_l1, gamma_c, H, r
                    )
                cond_alt[l] = c_l
                bn_l = max(float(np.linalg.norm(B_enc[l])), 1e-12)
                ratio_alt[l] = max(float(np.linalg.norm(vo_l[h])) / bn_l for h in range(H))
                for h in range(H):
                    VO_alt[l, h] = vo_l[h]
            cond_alt[Le - 1] = cond_last_c
            ratio_alt[Le - 1] = max(float(np.linalg.norm(vo_last_c[h])) / bn_last for h in range(H))
            for h in range(H):
                VO_alt[Le - 1, h] = vo_last_c[h]
            gap_alt = 0.0
            for idx_m in range(36):
                phi_m = math.pi * idx_m / 36.0
                lm = math.cos(phi_m) * alpha_l1 + math.sin(phi_m) * gamma_c
                gm = float(np.min(np.diff(np.sort(lm)))) if H > 1 else 1.0
                if gm > gap_alt:
                    gap_alt = gm

            # Accept last-layer-seeded joint-pencil solution when early B_enc[l_spec] is ill-conditioned
            # or conditioning/VO-ratio improves
            cur_bad = max(max_cond_u, cond_u_last) * max(1.0, max_vo_early)
            alt_bad = float(np.max(cond_alt)) * max(1.0, float(np.max(ratio_alt)))
            if alt_bad < cur_bad or (cond_B_spec > 3000.0 and cond_B_last < 0.5 * cond_B_spec and cond_last_c < 250.0):
                VO_enc_rec = VO_alt
                alpha_rec = alpha_l1
                gamma_rec = gamma_c
                cond_u_layers = cond_alt
                vo_ratio_layers = ratio_alt
                max_cond_u = float(np.max(cond_u_layers[: Le - 1]))
                cond_u_last = float(cond_u_layers[Le - 1])
                spec_gap = gap_alt

    p00_c = np.clip(0.5 * (1.0 + alpha_rec + gamma_rec), 1e-6, 1.0 - 1e-6)
    p10_c = np.clip(0.5 * (1.0 + alpha_rec - gamma_rec), 1e-6, 1.0 - 1e-6)
    enc_bias_rec = np.zeros((H, B), dtype=np.float64)
    enc_bias_rec[:, 1] = np.log(p10_c / (1.0 - p10_c))
    enc_bias_rec[:, B // 2 + 1] = np.log((1.0 - p00_c) / p00_c)
    min_alpha_gap = float(np.min(np.diff(np.sort(alpha_rec)))) if H > 1 else 1.0

    # Step D.3: Sequential damped LM for ALL remaining reachable bidirectional enc_bias buckets
    # with full-rank multi-length inversion-free linear VO refit for ANY ill-conditioned layer
    dist_to_bkts: Dict[int, List[int]] = {}
    for bk, (dist, _) in binfo["enc_first_dist"].items():
        if dist >= 2:
            dist_to_bkts.setdefault(dist, []).append(bk)

    n_b_eb = 2
    n_fb = min(6, n_b_gn)
    meas_cache: Dict[Tuple[int, int], np.ndarray] = {(2, 0): Y2_meas}

    def get_meas(ne_c: int, j0_c: int, nb_req: int) -> np.ndarray:
        key = (ne_c, j0_c)
        if key not in meas_cache or len(meas_cache[key]) < nb_req:
            meas_cache[key] = measure_QTdY(ne_c, j0_c, n_bases=nb_req)
        return meas_cache[key][:nb_req]

    def _solve_bias_dist(d_val: int):
        bks = sorted(dist_to_bkts[d_val])
        ne_d = d_val + 1
        Y0_d = get_meas(ne_d, 0, n_b_eb)
        Ye_d = get_meas(ne_d, ne_d - 1, n_b_eb)
        tv_d = np.concatenate([Y0_d.ravel(), Ye_d.ravel()])
        nb_d = len(bks)

        def _res_fn(th_b, _bkts=bks, _ne=ne_d, _tv=tv_d):
            b_try = enc_bias_rec.copy()
            for ib, bk in enumerate(_bkts):
                b_try[:, bk] = th_b[ib * H : (ib + 1) * H]
            return np.concatenate([
                exact_TG_from_params(VO_enc_rec, b_try, _ne, 0, n_b_eb).ravel(),
                exact_TG_from_params(VO_enc_rec, b_try, _ne, _ne - 1, n_b_eb).ravel(),
            ]) - _tv

        th_s = _damped_bias_gn(_res_fn, nb_d * H)
        for ib, bk in enumerate(bks):
            enc_bias_rec[:, bk] = th_s[ib * H : (ib + 1) * H]

    def _linear_refit_enc_layer(l_targ: int, ne_list: List[int]) -> bool:
        """Exact inversion-free full-rank multi-length linear least-squares refit (proximal-damped)
        for ANY ill-conditioned Encoder layer VO_enc[l_targ, 0..H-1] holding other layers fixed.
        Uses out-of-sample cross-validation on 2 held-out base states so overfits are rejected."""
        nonlocal VO_enc_rec
        n_val = 2
        n_tot_fb = min(n_fb + n_val, n_b_gn)
        n_tr = n_tot_fb - n_val
        pairs = []
        for ne_c in ne_list:
            j0s = list(range(ne_c)) if ne_c <= 3 else [0, 1, ne_c // 2, ne_c - 1]
            for j0_c in j0s:
                pairs.append((ne_c, j0_c, get_meas(ne_c, j0_c, n_tot_fb)))
        res_before = math.sqrt(
            sum(
                float(np.sum((exact_TG_from_params(VO_enc_rec, enc_bias_rec, ne_c, j0_c, n_tot_fb)[n_tr:] - Ym[n_tr:]) ** 2))
                for ne_c, j0_c, Ym in pairs
            )
        )
        A_rows, b_rows = [], []
        for ne_c, j0_c, Y_m_c in pairs:
            pos_c = np.arange(ne_c, dtype=np.int64)
            bkt_c = relative_position_bucket_t5(pos_c[None, :] - pos_c[:, None], True, B, D_max)
            A_c = np.array([softmax_np(enc_bias_rec[h][bkt_c], axis=-1) for h in range(H)])
            for ix in range(n_tr):
                _, _, JN1, Jffn = enc_caches[ix]
                X = np.zeros((ne_c, d, d), dtype=np.float64)
                X[j0_c] = np.eye(d, dtype=np.float64)
                for l in range(l_targ):
                    Xn = np.einsum("ab,jbc->jac", JN1[l], X)
                    att = np.zeros_like(X)
                    for h in range(H):
                        att += np.einsum("ab,ij,jbc->iac", VO_enc_rec[l, h], A_c[h], Xn)
                    X = np.einsum("ab,ibc->iac", Jffn[l], X + att)
                G_cur = np.broadcast_to((1.0 / ne_c) * T_read[ix], (ne_c, d, d)).copy()
                for l in range(Le - 1, l_targ, -1):
                    G_mid = np.einsum("iab,bc->iac", G_cur, Jffn[l])
                    G_pre = G_mid.copy()
                    for h in range(H):
                        GM = np.einsum("iab,bc->iac", G_mid, VO_enc_rec[l, h] @ JN1[l])
                        G_pre += np.einsum("ij,iac->jac", A_c[h], GM)
                    G_cur = G_pre
                P_i = np.einsum("iab,bc->iac", G_cur, Jffn[l_targ])
                rhs = Y_m_c[ix] - np.einsum("iab,ibc->ac", P_i, X)
                Xn_t = np.einsum("ab,jbc->jac", JN1[l_targ], X)
                J_blk = np.zeros((d * d, H * d * d), dtype=np.float64)
                for h in range(H):
                    AX_h = np.einsum("ij,jbc->ibc", A_c[h], Xn_t)
                    K_h = np.zeros((d * d, d * d), dtype=np.float64)
                    for i_t in range(ne_c):
                        K_h += np.kron(P_i[i_t], AX_h[i_t].T)
                    J_blk[:, h * d * d : (h + 1) * d * d] = K_h
                A_rows.append(J_blk)
                b_rows.append(rhs.ravel())
        # Algebraic sum constraints weighted by relative Stage-A/D.1 accuracy
        I_dd = np.eye(d * d, dtype=np.float64)
        A_rows.append(10.0 * np.hstack([I_dd for _ in range(H)]))
        b_rows.append(10.0 * B_enc[l_targ].ravel())
        A_rows.append(2.0 * np.hstack([alpha_rec[h] * I_dd for h in range(H)]))
        b_rows.append(2.0 * U_rec[l_targ].ravel())
        if l_targ < Le - 1:
            A_rows.append(0.5 * np.hstack([gamma_rec[h] * I_dd for h in range(H)]))
            b_rows.append(0.5 * V_rec[l_targ].ravel())
        A_m = np.vstack(A_rows)
        b_v = np.concatenate(b_rows)
        # Mild proximal Tikhonov regularization towards current VO prevents any near-singular blow-up
        v_cur = np.concatenate([VO_enc_rec[l_targ, h].ravel() for h in range(H)])
        lam_prox = 1.0e-4
        v_sol = np.linalg.solve(
            A_m.T @ A_m + lam_prox * np.eye(H * d * d, dtype=np.float64),
            A_m.T @ b_v + lam_prox * v_cur,
        )
        VO_try = VO_enc_rec.copy()
        bn_t = max(float(np.linalg.norm(B_enc[l_targ])), 1e-12)
        for h in range(H):
            VO_try[l_targ, h] = v_sol[h * d * d : (h + 1) * d * d].reshape(d, d)
        cur_ratio = max(float(np.linalg.norm(VO_enc_rec[l_targ, h])) / bn_t for h in range(H))
        new_ratio = max(float(np.linalg.norm(VO_try[l_targ, h])) / bn_t for h in range(H))
        res_after = math.sqrt(
            sum(
                float(np.sum((exact_TG_from_params(VO_try, enc_bias_rec, ne_c, j0_c, n_tot_fb)[n_tr:] - Ym[n_tr:]) ** 2))
                for ne_c, j0_c, Ym in pairs
            )
        )
        if res_after < res_before and new_ratio <= max(3.5, 1.5 * cur_ratio):
            VO_enc_rec = VO_try
            return True
        return False

    cond_B_early = [float(np.linalg.cond(B_enc[l])) for l in range(Le - 1)]
    need_early_fb = [
        l for l in range(Le - 1)
        if cond_u_layers[l] > 120.0 or vo_ratio_layers[l] > 2.0 or cond_B_early[l] > 2500.0
    ]
    need_last_fb = (
        cond_u_last > 120.0
        or vo_ratio_layers[Le - 1] > 2.0
        or (min_alpha_gap < 0.025 and cond_u_last > 45.0)
    )
    sorted_dists = sorted(dist_to_bkts)
    refit_full_dist = min(sorted_dists[-1], max(3, H)) if sorted_dists else 2

    for dist in sorted_dists:
        _solve_bias_dist(dist)
        if dist == 2 and need_early_fb:
            improved_e = False
            for l_bad in need_early_fb:
                improved_e = _linear_refit_enc_layer(l_bad, [2, 3]) or improved_e
            if improved_e:
                _solve_bias_dist(2)
        if dist == refit_full_dist and (need_early_fb or need_last_fb):
            ne_full = list(range(2, dist + 2))
            for _pass in range(2):
                improved_any = False
                for l_bad in need_early_fb:
                    improved_any = _linear_refit_enc_layer(l_bad, ne_full) or improved_any
                if need_last_fb:
                    improved_any = _linear_refit_enc_layer(Le - 1, ne_full) or improved_any
                if not improved_any:
                    break
                for d_r in sorted_dists:
                    if d_r <= dist:
                        _solve_bias_dist(d_r)

    # Step D.4: Macroscopic 3-Token Mixed-Derivative PURE LINEAR SOLVE for QK_enc (th=ph=0.04!)
    p_qk0 = _add_canon_p(p_canon, _zero_canon_dp(p_canon), 0.0)
    p_qk0["enc_bias"] = enc_bias_rec.copy()
    for l in range(Le):
        p_qk0["enc"][l]["q"] = np.zeros((H, d, r), dtype=np.float64)
        p_qk0["enc"][l]["k"] = np.zeros((H, d, r), dtype=np.float64)
        sv_e = np.zeros((H, d, r), dtype=np.float64)
        so_e = np.zeros((H, r, d), dtype=np.float64)
        for h in range(H):
            A_v, B_o = factor_rank_r(VO_enc_rec[l, h].T, r)
            sv_e[h], so_e[h] = A_v, B_o
        p_qk0["enc"][l]["v"] = sv_e
        p_qk0["enc"][l]["o"] = so_e

    pos3 = np.arange(3, dtype=np.int64)
    bkt3 = relative_position_bucket_t5(pos3[None, :] - pos3[:, None], True, B, D_max)
    A_e3 = np.array([softmax_np(enc_bias_rec[h][bkt3], axis=-1) for h in range(H)])

    def enc_qk_linear_op_sample(ix, wA, wB):
        xb = X_base[ix]
        _, _, JN1_l, Jffn_l = enc_caches[ix]
        x_l = xb.copy()
        XA = np.zeros((3, d), dtype=np.float64); XA[0] = wA
        XB = np.zeros((3, d), dtype=np.float64); XB[1] = wB
        u0_l, uA_l, uB_l = [], [], []
        for l in range(Le):
            u0 = rms_norm(x_l, eps)
            jn1 = JN1_l[l]
            uA = XA @ jn1.T
            uB = XB @ jn1.T
            u0_l.append(u0); uA_l.append(uA); uB_l.append(uB)
            x_mid = x_l + B_enc[l] @ u0
            x_l = x_mid + V_enc_col[l] @ np.maximum(W_enc[l] @ rms_norm(x_mid, eps), 0.0)
            attA = np.zeros((3, d), dtype=np.float64)
            attB = np.zeros((3, d), dtype=np.float64)
            for h in range(H):
                attA += (A_e3[h] @ uA) @ VO_enc_rec[l, h].T
                attB += (A_e3[h] @ uB) @ VO_enc_rec[l, h].T
            XA = (XA + attA) @ Jffn_l[l].T
            XB = (XB + attB) @ Jffn_l[l].T
        G_post = [None] * Le
        G_cur = np.broadcast_to((1.0 / 3.0) * T_read[ix], (3, d, d)).copy()
        for l in range(Le - 1, -1, -1):
            G_mid = np.einsum("iab,bc->iac", G_cur, Jffn_l[l])
            G_post[l] = G_mid
            if l > 0:
                G_pre = G_mid.copy()
                for h in range(H):
                    GM = np.einsum("iab,bc->iac", G_mid, VO_enc_rec[l, h] @ JN1_l[l])
                    G_pre += np.einsum("ij,iac->jac", A_e3[h], GM)
                G_cur = G_pre
        L_mat = np.zeros((d, Le * H * d * d), dtype=np.float64)
        for l in range(Le):
            u0, uA, uB = u0_l[l], uA_l[l], uB_l[l]
            for h in range(H):
                Ah = A_e3[h]
                bar_uA = Ah @ uA
                bar_uB = Ah @ uB
                GV = np.einsum("iab,bc->iac", G_post[l], VO_enc_rec[l, h])
                C_right = np.zeros((d, d), dtype=np.float64)
                for j in range(3):
                    v_j = np.einsum("iab,ib->a", GV, Ah[:, j : j + 1] * (uB[j][None, :] - bar_uB))
                    w_j = np.einsum("iab,ib->a", GV, Ah[:, j : j + 1] * (uA[j][None, :] - bar_uA))
                    C_right += np.outer(v_j, uA[j]) + np.outer(w_j, uB[j])
                col0 = (l * H + h) * d * d
                L_mat[:, col0 : col0 + d * d] = np.einsum("p,oq->opq", u0, C_right).reshape(d, d * d)
        return L_mat

    n_samp = max(300, int(math.ceil(1.85 * Le * H * d * d / d)))
    th_m, ph_m = 0.04, 0.04
    ix_list = [s % K_x for s in range(n_samp)]
    wA_list = rng.standard_normal((n_samp, d))
    wA_list /= np.linalg.norm(wA_list, axis=1, keepdims=True)
    wB_list = rng.standard_normal((n_samp, d))
    wB_list /= np.linalg.norm(wB_list, axis=1, keepdims=True)

    Xe_q = np.empty((n_samp, 2, 4, 3, d), dtype=np.float64)
    Yd_q = np.empty((n_samp, 2, 4, 1, d), dtype=np.float64)
    for s in range(n_samp):
        ix = ix_list[s]; xb = X_base[ix]; wA = wA_list[s]; wB = wB_list[s]
        Xe_4 = np.array([
            [xb + th_m * wA, xb + ph_m * wB, xb],
            [xb + th_m * wA, xb - ph_m * wB, xb],
            [xb - th_m * wA, xb + ph_m * wB, xb],
            [xb - th_m * wA, xb - ph_m * wB, xb],
        ])
        for p in range(2):
            Xe_q[s, p] = Xe_4
            Yd_q[s, p, :, 0] = Y_probes[ix, p]

    # Bit-identical FP32 inputs for both oracle and QK=0 baseline!
    Xe_flat = Xe_q.reshape(-1, 3, d).astype(np.float32).astype(np.float64)
    Yd_flat = Yd_q.reshape(-1, 1, d).astype(np.float32).astype(np.float64)
    Yt_f = q32(Xe_flat, Yd_flat)[:, 0, :].reshape(n_samp, 2, 4, d)
    Y0_f = canon_fwd(p_qk0, cfg, Xe_flat, Yd_flat)[0][:, 0, :].reshape(n_samp, 2, 4, d)
    diff_mix = (
        (Yt_f[:, :, 0] - Yt_f[:, :, 1] - Yt_f[:, :, 2] + Yt_f[:, :, 3])
        - (Y0_f[:, :, 0] - Y0_f[:, :, 1] - Y0_f[:, :, 2] + Y0_f[:, :, 3])
    ) / (4.0 * th_m * ph_m)

    A_qk = np.zeros((n_samp * d, Le * H * d * d), dtype=np.float64)
    b_qk = np.zeros(n_samp * d, dtype=np.float64)
    for s in range(n_samp):
        ix = ix_list[s]
        A_qk[s * d : (s + 1) * d] = enc_qk_linear_op_sample(ix, wA_list[s], wB_list[s])
        b_qk[s * d : (s + 1) * d] = Q_read[ix].T @ diff_mix[s].ravel()

    qk_sol, *_ = np.linalg.lstsq(A_qk, b_qk, rcond=1e-5)
    # 2-pass trimmed OLS to reject any macroscopic th=ph=0.04 samples that grazed a ReLU kink
    s_res = np.linalg.norm((A_qk @ qk_sol - b_qk).reshape(n_samp, d), axis=1)
    k_keep = max(int(math.ceil(0.80 * n_samp)), int(math.ceil(1.25 * Le * H * d * d / d)))
    if k_keep < n_samp:
        keep_s = np.argsort(s_res)[:k_keep]
        rows_keep = np.concatenate([np.arange(s * d, (s + 1) * d) for s in keep_s])
        qk_sol, *_ = np.linalg.lstsq(A_qk[rows_keep], b_qk[rows_keep], rcond=1e-5)
        rel_qk = float(np.linalg.norm(A_qk[rows_keep] @ qk_sol - b_qk[rows_keep]) / np.linalg.norm(b_qk[rows_keep]))
    else:
        rel_qk = float(np.linalg.norm(A_qk @ qk_sol - b_qk) / np.linalg.norm(b_qk))

    p_canon["enc_bias"] = enc_bias_rec.copy()
    for l in range(Le):
        eq = np.zeros((H, d, r), dtype=np.float64)
        ek = np.zeros((H, d, r), dtype=np.float64)
        ev = np.zeros((H, d, r), dtype=np.float64)
        eo = np.zeros((H, r, d), dtype=np.float64)
        for h in range(H):
            col0 = (l * H + h) * d * d
            QK_lh = _extract_rank_r_with_identity_shift(qk_sol[col0 : col0 + d * d].reshape(d, d), r)
            # Soft-norm guard: prevents noise-amplified deep-layer QK init (||QK||_F >> 1.2)
            # from saturating softmax in LSMR-GN iter 0 while keeping true QK direction intact.
            qk_nrm = float(np.linalg.norm(QK_lh))
            if qk_nrm > 1.25:
                QK_lh = QK_lh * (1.25 / qk_nrm)
            A_q, B_k = factor_rank_r(QK_lh, r)
            eq[h], ek[h] = A_q, B_k.T
            A_v, B_o = factor_rank_r(VO_enc_rec[l, h].T, r)
            ev[h], eo[h] = A_v, B_o
        p_canon["enc"][l]["q"] = eq
        p_canon["enc"][l]["k"] = ek
        p_canon["enc"][l]["v"] = ev
        p_canon["enc"][l]["o"] = eo

    if verbose:
        print(
            f"  [Stage D init] SD_res={rel_sd:.2e}, spec_gap={spec_gap:.4f}, "
            f"cond_U={max_cond_u:.1f}, cond_U_last={cond_u_last:.1f}, qk_res={rel_qk:.2e} "
            f"({time.time() - t0:.2f}s)",
            flush=True,
        )

    # Step D.5: Bit-identical FP32-input End-to-End Multi-Token LSMR-GN Polish for Encoder Self!
    n_enc_len = binfo["enc_max_dist"] + 3
    n_enc_vars = Le * H * 4 * d * r + H * len(binfo["enc_buckets"])
    n_short = max(90, int(math.ceil(2.1 * n_enc_vars / (4 * d))))
    n_long = max(28, int(math.ceil(0.9 * n_enc_vars / (3 * d))))
    Xe_s = (rng.standard_normal((n_short, 5, d)) * 1.4).astype(np.float32).astype(np.float64)
    Yd_s = (rng.standard_normal((n_short, 4, d)) * 1.4).astype(np.float32).astype(np.float64)
    Yt_s = q32(Xe_s, Yd_s)
    Xe_l = (rng.standard_normal((n_long, n_enc_len, d)) * 1.4).astype(np.float32).astype(np.float64)
    Yd_l = (rng.standard_normal((n_long, 3, d)) * 1.4).astype(np.float32).astype(np.float64)
    Yt_l = q32(Xe_l, Yd_l)
    datasets = [
        (Xe_s, Yd_s, Yt_s, None),
        (Xe_l, Yd_l, Yt_l, None),
    ]
    p_canon, rel_pol = _lsmr_gn_polish(
        p_canon, cfg, datasets, mode="enc_self", binfo=binfo,
        n_iters=16, damp_init=2e-3, lsmr_maxiter=180, tol_rel=1.5e-7, bias_scale=8.0,
        verbose=verbose, label="Stage D enc_self polish"
    )
    p_canon, _ = _lsmr_gn_polish(
        p_canon, cfg, [datasets[1]], mode="enc_bias", binfo=binfo,
        n_iters=4, damp_init=1e-7, lsmr_maxiter=80, tol_rel=1.5e-7,
        verbose=verbose, label="Stage D enc_bias polish"
    )
    p_canon, rel_pol = _lsmr_gn_polish(
        p_canon, cfg, datasets, mode="enc_self", binfo=binfo,
        n_iters=18, damp_init=1e-6, lsmr_maxiter=200, tol_rel=1.5e-7, bias_scale=10.0,
        verbose=verbose, label="Stage D enc_self polish-2"
    )
    diag = {
        "rel_sd": rel_sd, "spec_gap": spec_gap, "max_cond_u": max_cond_u,
        "cond_u_last": cond_u_last, "min_alpha_gap": min_alpha_gap, "rel_qk_linear": rel_qk,
        "polish_rel_res": rel_pol, "elapsed_sec": time.time() - t0,
    }
    return p_canon, diag


# ==============================================================================
# Complete End-to-End Online-FP32 / Offline-FP64 L3 Multi-Token Pipeline
# ==============================================================================

def recover_dual_stack_l3_fp32(oracle: dict, solver_seed: int = 2026, verbose: bool = True):
    """Complete zero-leakage Online-FP32 / Offline-FP64 multi-token L3 recovery of ReLU T5 Dual-Stack.

    Inputs:
      oracle: dict with keys 'cfg', 'query_full', 'get_stats' (strictly black-box native FP32).
    Returns:
      (rec_canon, diagnostics_dict)
    """
    audit_fp64_solver_runtime(label="l3_fp32_recover_start")
    t_all = time.time()
    cfg = oracle["cfg"]
    query_full = oracle["query_full"]
    q32 = _make_q32(query_full)
    binfo = reachable_bucket_info(cfg)
    rng = np.random.default_rng(solver_seed)
    d = cfg.d

    if verbose:
        print(
            f"[Stage A] Dual-stack n=1 recovery in online FP32 ({cfg.enc_layers}+{cfg.dec_layers}, "
            f"d={cfg.d}, H={cfg.heads}, r={cfg.dkv}, m={cfg.dff}, B={cfg.buckets}, Dmax={cfg.max_distance})...",
            flush=True,
        )
    rec_n1, _, diag_n1 = recover_dual_stack_n1_fp32(
        query_full, cfg, solver_seed=solver_seed, polish=True, verbose=verbose
    )
    q_after_a = oracle["get_stats"]()["queries"]

    if verbose:
        print("[Stage B] Recovering Decoder Self-Attention (VO, QK, all causal dec_bias)...", flush=True)
    p_canon, diag_b = recover_decoder_self_attention_fp32(query_full, rec_n1, cfg, binfo, rng, verbose=verbose)
    q_after_b = oracle["get_stats"]()["queries"]

    if verbose:
        print("[Stage C] Recovering Decoder Cross-Attention (single-query s_enc=2e7 Tensor-Jenrich + polish)...", flush=True)
    p_canon, diag_c = recover_cross_attention_fp32(query_full, rec_n1, p_canon, cfg, binfo, rng, verbose=verbose)
    q_after_c = oracle["get_stats"]()["queries"]

    if verbose:
        print("[Stage D] Recovering Encoder Self-Attention ((S,Delta) spectral + 3-tok QK + polish)...", flush=True)
    p_canon, diag_d = recover_encoder_self_attention_fp32(query_full, rec_n1, p_canon, cfg, binfo, rng, verbose=verbose)
    q_after_d = oracle["get_stats"]()["queries"]

    if verbose:
        print("[Stage E] Joint full-model multi-token analytical LSMR-GN polish (bit-identical FP32 inputs)...", flush=True)
    t_e = time.time()
    n_dec_len = binfo["dec_max_dist"] + 3
    n_enc_len = binfo["enc_max_dist"] + 3
    n_tot_vars = (
        (cfg.enc_layers + cfg.dec_layers) * (cfg.heads * 4 * d * cfg.dkv + 2 * d * cfg.dff)
        + cfg.dec_layers * cfg.heads * 4 * d * cfg.dkv
        + d
        + cfg.heads * (len(binfo["dec_buckets"]) + len(binfo["enc_buckets"]))
    )
    def _ms_batch(n_b, seq_len):
        scs = rng.choice(np.array([0.25, 1.0, 2.5, 8.0], dtype=np.float64), size=(n_b, 1, 1))
        return (rng.standard_normal((n_b, seq_len, d)) * scs).astype(np.float32).astype(np.float64)

    n_mid = max(100, int(math.ceil(1.6 * n_tot_vars / (5 * d))))
    Xe_1 = _ms_batch(48, 1)
    Yd_1 = _ms_batch(48, 1)
    Xe_m = _ms_batch(n_mid, 5)
    Yd_m = _ms_batch(n_mid, 5)
    Xe_le = _ms_batch(40, n_enc_len)
    Yd_le = _ms_batch(40, 3)
    Xe_ld = _ms_batch(40, 2)
    Yd_ld = _ms_batch(40, n_dec_len)
    joint_ds = [
        (Xe_1, Yd_1, q32(Xe_1, Yd_1), None),
        (Xe_m, Yd_m, q32(Xe_m, Yd_m), None),
        (Xe_le, Yd_le, q32(Xe_le, Yd_le), None),
        (Xe_ld, Yd_ld, q32(Xe_ld, Yd_ld), None),
    ]
    p_canon, rel_joint = _lsmr_gn_polish(
        p_canon, cfg, joint_ds, mode="joint", binfo=binfo,
        n_iters=8, damp_init=1e-6, lsmr_maxiter=180, tol_rel=8.5e-8, bias_scale=8.0,
        verbose=verbose, label="Stage E joint polish"
    )
    diag_e = {"polish_rel_res": rel_joint, "elapsed_sec": time.time() - t_e}

    audit_fp64_solver_runtime(collect_recovered_l3_arrays(p_canon), label="l3_fp32_recover_end")
    stats = oracle["get_stats"]()
    diags = {
        "stage_A_n1": {"elapsed_sec": diag_n1["elapsed_sec"], "queries": q_after_a},
        "stage_B_dec_self": {**diag_b, "queries": q_after_b - q_after_a},
        "stage_C_cross": {**diag_c, "queries": q_after_c - q_after_b},
        "stage_D_enc_self": {**diag_d, "queries": q_after_d - q_after_c},
        "stage_E_joint": {**diag_e, "queries": stats["queries"] - q_after_d},
        "oracle_stats": stats,
        "total_elapsed_sec": time.time() - t_all,
    }
    return p_canon, diags
