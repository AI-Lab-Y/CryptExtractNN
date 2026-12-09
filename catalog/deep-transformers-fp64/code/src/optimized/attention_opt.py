"""Stage 2 Optimizations (Attention Head Recovery):
  - Opt 2A: Prefix reuse + second-center OV shortcut (~4x fewer OV queries, works for H <= d(d-1))
  - Opt 2B: Lag-2 score matrix M_2 + O(d_head^3) eigendecomposition of T:
            breaks 2*d_head <= d+1 (supports d_head = d), eliminates O(H d^2 d_head^4 + H d_head^6),
            recovers UNKNOWN RoPE frequencies (Ext 5C), and caches antipodal G1 for ZERO-query Stage 3!
  - Opt 2C: Complexified RoPE-block rank-2 factorization:
            simultaneously breaks BOTH H <= d (up to H <= d(d-1)) AND 2*d_head <= d+1 (up to d_head <= d)!
  - Ext 5A: Full penetration through Final-RMSNorm + Unembedding (Logits).
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..baseline.attention import RecoveredAttentionHeads
from ..model import build_rope_matrix
from ..oracle import TransformerOracle, chebyshev_symmetric_nodes, uniform_symmetric_nodes
from .ordering_opt import CachedAntipodalG1


def _solve_tall_ls(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Fast low-RAM least-squares solver for well-conditioned tall matrices (uses in-place Cholesky
    when n_cols >= 400 to avoid dgelsd's 5x SVD workspace allocation on wide d=48/64 models)."""
    if A.shape[1] < 400:
        return np.linalg.lstsq(A, B, rcond=None)[0]
    AtA = A.T @ A
    AtB = A.T @ B
    try:
        c, low = cho_factor(AtA, overwrite_a=True, check_finite=False)
        return cho_solve((c, low), AtB, check_finite=False)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


def _extract_jac_nodes(prec_mode: int) -> np.ndarray:
    """Choose accurate differentiation stencil for 1st/2nd attention derivatives."""
    if prec_mode == 0:
        # Pure float64: 6-point macroscopic Chebyshev stencil at r=0.18 balances truncation vs roundoff!
        return chebyshev_symmetric_nodes(6, 0.18)
    else:
        # dd106 / mpfr113: 2-point symmetric stencil at 1e-6 gives ~12+ digits!
        return uniform_symmetric_nodes(2, 1e-6)


def _map_out_dim(raw: np.ndarray, W_eff_pinv: Optional[np.ndarray]) -> np.ndarray:
    if W_eff_pinv is None:
        return raw
    return np.einsum("...v,dv->...d", raw, W_eff_pinv)


def recover_ov_optimized(
    oracle: TransformerOracle,
    W_eff_pinv: Optional[np.ndarray] = None,
    final_norm_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Opt 2A: Prefix-reuse + Second-center OV shortcut.
    Works for ALL H <= d(d-1) (and in final_norm_mode up to H <= (d-1)^2).
    Returns (M_OV [H, d, d], WO [H, d, dh], WV [H, dh, d]).
    """
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    t_nodes = _extract_jac_nodes(oracle.prec_mode)

    # --- Center 1: y_star1 = sqrt(d) * e_{d-1}, oversampled Exact-DMD prefix reuse! ---
    # Oversampling lags (n_lags > H) improves cond(Y_n0) by ~100x-300x (critical for pure binary64
    # and large H!), while rank-H Exact-DMD projects out noise cleanly!
    n_lags = min(2 * H, H + 10) if H >= 4 else H
    y1 = np.zeros(d, dtype=np.float64)
    y1[d - 1] = np.sqrt(d)
    dirs1 = np.eye(d, dtype=np.float64)[: d - 1]  # e_0 .. e_{d-2}
    n0 = n_lags + 1
    n1 = n_lags + 2
    pos_n1 = list(range(n1 - 1))  # 0 .. n_lags
    raw_1 = oracle.eval_attn_perturb(n1, y1, pos_n1, dirs1, t_nodes, orders=(1,))[0]
    out_1 = _map_out_dim(raw_1, W_eff_pinv)  # [n_lags+1, d-1, n1, d]

    rows_1 = list(range(d - 1)) if final_norm_mode else list(range(d))
    r1 = len(rows_1)

    J_n0 = np.empty((n_lags, r1, d - 1), dtype=np.float64)
    J_n1 = np.empty((n_lags, r1, d - 1), dtype=np.float64)
    for delta in range(1, n_lags + 1):
        J_n0[delta - 1] = out_1[(n0 - 1) - delta, :, n0 - 1, :][:, rows_1].T
        J_n1[delta - 1] = out_1[(n1 - 1) - delta, :, n1 - 1, :][:, rows_1].T
    J_new = out_1[0, :, n1 - 1, :][:, rows_1].T  # lag n0 (pos 0)

    Y_n0 = np.column_stack([J_n0[i].reshape(-1, order="F") for i in range(n_lags)])
    Y_n1 = np.column_stack([J_n1[i].reshape(-1, order="F") for i in range(n_lags)])

    # Rank-H Exact-DMD subspace eigendecomposition
    U_y, s_y, Vt_y = np.linalg.svd(Y_n0, full_matrices=False)
    U_H = U_y[:, :H]
    s_H = s_y[:H]
    V_H = Vt_y[:H, :].T
    B_tilde = (U_H.T @ Y_n1 @ V_H) / s_H[None, :]
    evals, evecs = np.linalg.eig(B_tilde)
    lams = np.real(evals)
    U_dirs = U_H @ np.real(evecs)
    omegas, _, _, _ = np.linalg.lstsq(U_dirs, J_new.reshape(-1, order="F"), rcond=None)

    M_part1 = np.empty((H, r1, d - 1), dtype=np.float64)
    for h in range(H):
        M_part1[h] = ((omegas[h] / (1.0 - lams[h])) * U_dirs[:, h]).reshape((r1, d - 1), order="F")

    M_OV = np.zeros((H, d, d), dtype=np.float64)
    if not final_norm_mode:
        M_OV[:, :, : d - 1] = M_part1
        # --- Center 2 shortcut: y2 = sqrt(d)*e_{d-2}, ONLY length n0 = n_lags+1 and (r_ov + 1) directions! ---
        y2 = np.zeros(d, dtype=np.float64)
        y2[d - 2] = np.sqrt(d)
        r_ov = min(d - 2, int(np.ceil(H / d)) + 1)
        shared_cols = list(range(r_ov))
        dirs2 = np.zeros((r_ov + 1, d), dtype=np.float64)
        for i, c in enumerate(shared_cols):
            dirs2[i, c] = 1.0
        dirs2[r_ov, d - 1] = 1.0  # missing column d-1!

        pos_n0 = [n0 - 1 - delta for delta in range(1, n_lags + 1)]
        raw_2 = oracle.eval_attn_perturb(n0, y2, pos_n0, dirs2, t_nodes, orders=(1,))[0]
        out_2 = _map_out_dim(raw_2, W_eff_pinv)  # [n_lags, r_ov+1, n0, d]

        # Build known basis of shared columns [r_ov * d, H]
        A_sh = np.column_stack([M_OV[h][:, shared_cols].reshape(-1, order="F") for h in range(H)])
        P2 = np.empty((H, n_lags), dtype=np.float64)  # P2[h, delta-1] = p_h^{(n0, delta)}(y2)
        J_col_d = np.empty((d, n_lags), dtype=np.float64)
        for lag_i in range(n_lags):
            rhs_sh = out_2[lag_i, :r_ov, n0 - 1, :].T.reshape(-1, order="F")
            p_lag, _, _, _ = np.linalg.lstsq(A_sh, rhs_sh, rcond=None)
            P2[:, lag_i] = p_lag
            J_col_d[:, lag_i] = out_2[lag_i, r_ov, n0 - 1, :]
        # Overdetermined least-squares solve M_OV[:, :, d-1] @ P2 = J_col_d
        col_d_all = np.linalg.lstsq(P2.T, J_col_d.T, rcond=None)[0].T  # [d, H]
        for h in range(H):
            M_OV[h, :, d - 1] = col_d_all[:, h]
    else:
        # Final-RMSNorm mode (Ext 5A):
        M_OV[:, : d - 1, : d - 1] = M_part1
        y2 = np.zeros(d, dtype=np.float64)
        y2[d - 2] = np.sqrt(d)
        cols2 = list(range(d - 2)) + [d - 1]
        dirs2 = np.eye(d, dtype=np.float64)[cols2]
        pos_n0 = [n0 - 1 - delta for delta in range(1, n_lags + 1)]
        raw_2 = oracle.eval_attn_perturb(n0, y2, pos_n0, dirs2, t_nodes, orders=(1,))[0]
        out_2 = _map_out_dim(raw_2, W_eff_pinv)  # [n_lags, d-1, n0, d]
        r_sh = list(range(d - 2))
        A_sh2 = np.column_stack([M_OV[h][np.ix_(r_sh, r_sh)].reshape(-1, order="F") for h in range(H)])
        P2 = np.empty((H, n_lags), dtype=np.float64)
        for lag_i in range(n_lags):
            rhs = out_2[lag_i, : d - 2, n0 - 1, :][:, r_sh].T.reshape(-1, order="F")
            P2[:, lag_i], _, _, _ = np.linalg.lstsq(A_sh2, rhs, rcond=None)
        P2_pinv = np.linalg.pinv(P2)
        rows2 = list(range(d - 2)) + [d - 1]
        J2_obs = np.column_stack(
            [out_2[lag_i, :, n0 - 1, :][:, rows2].T.reshape(-1, order="F") for lag_i in range(n_lags)]
        )
        M2_rec = J2_obs @ P2_pinv
        for h in range(H):
            blk = M2_rec[:, h].reshape((len(rows2), len(cols2)), order="F")
            for ir, r in enumerate(rows2):
                for ic, c in enumerate(cols2):
                    M_OV[h, r, c] = blk[ir, ic]
        y3 = np.zeros(d, dtype=np.float64)
        y3[0] = np.sqrt(d)
        r_ov3 = min(d - 3, int(np.ceil(H / max(1, d - 1))) + 1)
        sh_cols3 = list(range(1, 1 + r_ov3))
        dirs3_idx = sh_cols3 + [d - 2, d - 1]
        dirs3 = np.eye(d, dtype=np.float64)[dirs3_idx]
        raw_3 = oracle.eval_attn_perturb(n0, y3, pos_n0, dirs3, t_nodes, orders=(1,))[0]
        out_3 = _map_out_dim(raw_3, W_eff_pinv)
        r_sh3 = list(range(1, d - 1))
        A_sh3 = np.column_stack([M_OV[h][np.ix_(r_sh3, sh_cols3)].reshape(-1, order="F") for h in range(H)])
        P3 = np.empty((H, n_lags), dtype=np.float64)
        for lag_i in range(n_lags):
            rhs = out_3[lag_i, :r_ov3, n0 - 1, :][:, r_sh3].T.reshape(-1, order="F")
            P3[:, lag_i], _, _, _ = np.linalg.lstsq(A_sh3, rhs, rcond=None)
        P3_pinv = np.linalg.pinv(P3)
        v_a = out_3[:, r_ov3, n0 - 1, d - 1] @ P3_pinv
        v_b = out_3[:, r_ov3 + 1, n0 - 1, d - 2] @ P3_pinv
        M_OV[:, d - 1, d - 2] = v_a
        M_OV[:, d - 2, d - 1] = v_b

    # Factor M_OV = WO @ WV via rank-dh SVD
    WO = np.empty((H, d, dh), dtype=np.float64)
    WV = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M_OV[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 0.0))
        WO[h] = U[:, :dh] * sr[None, :]
        WV[h] = sr[:, None] * Vt[:dh, :]
    return M_OV, WO, WV


def _min_rope_gap(theta: np.ndarray, s: int) -> float:
    """Minimum pairwise separation in C among {e^{+i s theta_r}, e^{-i s theta_r}}."""
    eigs = np.concatenate([np.exp(1j * s * theta), np.exp(-1j * s * theta)])
    D = np.abs(eigs[:, None] - eigs[None, :])
    np.fill_diagonal(D, np.inf)
    return float(np.min(D))


def _choose_optimal_rope_step(theta: np.ndarray, s_max: int = 256, target_gap: float = 0.20) -> int:
    """Choose smallest integer lag step s in [1, s_max] achieving pairwise complex RoPE
    separation >= target_gap (or maximizing separation over [1, s_max] if target_gap is not reached).
    Eliminates low-frequency RoPE eigenvector ill-conditioning in pure binary64!
    """
    best_s, best_gap = 1, _min_rope_gap(theta, 1)
    if best_gap >= target_gap:
        return 1
    for s in range(2, s_max + 1):
        g = _min_rope_gap(theta, s)
        if g >= target_gap:
            return s
        if g > best_gap:
            best_gap, best_s = g, s
    return best_s


def sample_conditioned_pairs(
    M_OV: np.ndarray,
    n_pairs: int,
    rng: np.random.Generator,
    cond_max: float = 200.0,
    antipodal: bool = False,
    final_norm_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Sample sphere pairs (X_p, Y_p) of norm sqrt(d), pre-filtering BEFORE oracle queries
    whenever H >= d - 2 so M_OV_dx = [M_OV^{(h)} (x - y)] has condition number <= cond_max.

    Rejected pairs are never queried and never reinstated.
    """
    H, d, _ = M_OV.shape
    check_cond = (H >= d - 2)
    if not check_cond:
        X_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
        X_p = X_p / np.linalg.norm(X_p, axis=-1, keepdims=True) * np.sqrt(d)
        Y_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
        Y_p = Y_p / np.linalg.norm(Y_p, axis=-1, keepdims=True) * np.sqrt(d)
        return X_p, Y_p, {"pairs_proposed": n_pairs, "pairs_accepted": n_pairs, "cond_filtered": False}

    X_acc = np.empty((n_pairs, d), dtype=np.float64)
    Y_acc = np.empty((n_pairs, d), dtype=np.float64)
    n_got = 0
    n_prop = 0
    max_cond_acc = 0.0
    cur_cap = float(cond_max)
    max_b_mem = max(64, int((256 * 1024 * 1024) // max(1, (2 if antipodal else 1) * d * H * 8)))
    max_rounds = max(60, 4 * int(np.ceil(n_pairs / max(1, max_b_mem))) + 24)

    for rd in range(max_rounds):
        if n_got >= n_pairs:
            break
        need = n_pairs - n_got
        batch = min(max_b_mem, max(64, int(np.ceil(1.6 * need))))
        Xb = rng.normal(0.0, 1.0, size=(batch, d))
        Xb = Xb / np.linalg.norm(Xb, axis=-1, keepdims=True) * np.sqrt(d)
        Yb = rng.normal(0.0, 1.0, size=(batch, d))
        Yb = Yb / np.linalg.norm(Yb, axis=-1, keepdims=True) * np.sqrt(d)
        n_prop += batch

        Mp = np.einsum("hij,pj->pih", M_OV, Xb - Yb)
        if final_norm_mode:
            proj = np.einsum("pi,pih->ph", Yb, Mp) / d
            Mp = Mp - np.einsum("pi,ph->pih", Yb, proj)
        sv_p = np.linalg.svd(Mp, compute_uv=False)
        cond_p = np.where(sv_p[:, 0] > 1e-14, sv_p[:, 0] / np.maximum(sv_p[:, -1], 1e-30), np.inf)

        if antipodal:
            Mn = np.einsum("hij,pj->pih", M_OV, -Xb - Yb)
            if final_norm_mode:
                proj_n = np.einsum("pi,pih->ph", Yb, Mn) / d
                Mn = Mn - np.einsum("pi,ph->pih", Yb, proj_n)
            sv_n = np.linalg.svd(Mn, compute_uv=False)
            cond_n = np.where(sv_n[:, 0] > 1e-14, sv_n[:, 0] / np.maximum(sv_n[:, -1], 1e-30), np.inf)
            cond_eff = np.maximum(cond_p, cond_n)
        else:
            cond_eff = cond_p

        ok = np.where(cond_eff <= cur_cap)[0]
        if len(ok) > 0:
            take = ok[: min(len(ok), need)]
            k_take = len(take)
            X_acc[n_got : n_got + k_take] = Xb[take]
            Y_acc[n_got : n_got + k_take] = Yb[take]
            max_cond_acc = max(max_cond_acc, float(np.max(cond_eff[take])))
            n_got += k_take
        if rd >= 20 and n_got < int(0.8 * n_pairs * (rd + 1) / max_rounds):
            cur_cap *= 1.35

    if n_got < n_pairs:
        raise RuntimeError(
            f"Pre-filtering conditioned pairs only accepted {n_got}/{n_pairs} (H={H}, d={d}, cap={cur_cap})."
        )
    return X_acc, Y_acc, {
        "pairs_proposed": int(n_prop),
        "pairs_accepted": int(n_got),
        "cond_filtered": True,
        "max_cond_accepted": round(max_cond_acc, 2),
    }


def _factor_T_eigendecomp(
    T: np.ndarray,
    L_Q: np.ndarray,
    L_K: np.ndarray,
    known_theta: Optional[np.ndarray],
    step_s: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(d_head^3) eigendecomposition of T ~ R^{-step_s} (Opt 2B + Ext 5C unknown RoPE!).

    If known_theta is provided, matches each complex target e^{+i * step_s * theta_r}
    directly in C (handles wrap-around past pi cleanly for any step_s >= 1!).
    If known_theta is None (Ext 5C, step_s=1), recovers exact RoPE angles theta_r = |arg(lambda_r)|.

    Returns (WQ_h [dh, d], WK_h [dh, d], theta_rec [dh/2]).
    """
    from scipy.optimize import linear_sum_assignment

    dh = T.shape[0]
    half = dh // 2
    evals, evecs = np.linalg.eig(T)

    if known_theta is not None:
        # Match complex eigenvalues directly to targets e^{+i * step_s * theta_r}
        targets = np.exp(1j * step_s * known_theta)
        cost = np.abs(targets[:, None] - evals[None, :])  # [half, dh]
        _, col_ind = linear_sum_assignment(cost)
        ordered_idx = [int(c) for c in col_ind]
        theta_use = known_theta.copy()
    else:
        # Select the half eigenvalues with positive imaginary part: lambda = e^{+i theta_r}
        pos_idx = [i for i in range(dh) if np.imag(evals[i]) > 0]
        if len(pos_idx) != half:
            pos_idx = list(np.argsort(np.imag(evals))[-half:])
        thetas_found = np.array([float(np.angle(evals[i])) for i in pos_idx], dtype=np.float64)
        order = np.argsort(-thetas_found)
        ordered_idx = [pos_idx[i] for i in order]
        theta_use = thetas_found[order]

    S_R = np.empty((dh, dh), dtype=np.float64)
    for r, idx in enumerate(ordered_idx):
        v = evecs[:, idx]
        S_R[:, 2 * r] = np.real(v)
        S_R[:, 2 * r + 1] = np.imag(v)

    R_inv = build_rope_matrix(theta_use, step=-1)
    scale_dh = dh ** 0.25
    # Verify: (R_inv @ (L_Q @ S_R)^T)^T = L_Q @ S_R @ R -> at delta=1: L_Q S_R R R^{-1} S_R^{-1} L_K = M_1!
    WQ_h = scale_dh * (R_inv @ (L_Q @ S_R).T)
    WK_h = scale_dh * (np.linalg.inv(S_R) @ L_K)
    return WQ_h, WK_h, theta_use


def _factor_complex_sym_rank2(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Factor complex symmetric rank-2 matrix Z = u v^T + v u^T in C^{d x d} (Opt 2C).
    Returns balanced (u, v) in C^d with ||u|| == ||v||.
    """
    U, _, _ = np.linalg.svd(Z, full_matrices=False)
    U2 = U[:, :2]  # [d, 2]
    # Z = U2 @ S2 @ U2.T where S2 = U2^H @ Z @ conj(U2) is 2x2 complex symmetric!
    S2 = U2.conj().T @ Z @ U2.conj()
    S2 = 0.5 * (S2 + S2.T)
    a, b, c = S2[0, 0], S2[0, 1], S2[1, 1]
    delta = np.sqrt(b * b - a * c + 0j)
    if abs(a) >= abs(c):
        alpha = np.array([a, b + delta], dtype=np.complex128)
        beta = np.array([a, b - delta], dtype=np.complex128) / (2.0 * a)
    else:
        alpha = np.array([b + delta, c], dtype=np.complex128)
        beta = np.array([b - delta, c], dtype=np.complex128) / (2.0 * c)
    u = U2 @ alpha
    v = U2 @ beta
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    scale = np.sqrt(nv / max(nu, 1e-30))
    return u * scale, v / scale


def recover_qk_lag2(
    oracle: TransformerOracle,
    M_OV: np.ndarray,
    WO: np.ndarray,
    WV: np.ndarray,
    unknown_rope: bool = False,
    capture_g1_for_ordering: bool = True,
    W_eff_pinv: Optional[np.ndarray] = None,
    final_norm_mode: bool = False,
    seed: int = 202,
) -> Tuple[RecoveredAttentionHeads, Optional[CachedAntipodalG1]]:
    """Opt 2B: Lag-2 M_2 + Eigendecomposition of T (for H <= d, ANY d_head <= d!).
    Also captures antipodal G1 cache during Stage-2 queries so Stage 3 needs ZERO extra queries!
    """
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    rng = np.random.default_rng(seed)

    D2 = (d * (d + 1)) // 2
    n_unknowns = d * d + D2
    n_pairs = n_unknowns + 2 * d  # distinct sphere pairs so A_qk has full column rank!

    known_theta = None if unknown_rope else cfg.rope_theta
    step_s = 1 if unknown_rope else _choose_optimal_rope_step(cfg.rope_theta, s_max=48)
    X_p, Y_p, pair_diag = sample_conditioned_pairs(
        M_OV,
        n_pairs,
        rng,
        cond_max=200.0,
        antipodal=(step_s > 1),
        final_norm_mode=final_norm_mode,
    )

    seq2 = np.stack([X_p, Y_p], axis=1)
    seq1 = Y_p[:, None, :]

    if not final_norm_mode:
        G0_2, G1_2, _ = oracle.eval_G0_G1(seq2, need_G1=capture_g1_for_ordering)
        G0_1, G1_1, _ = oracle.eval_G0_G1(seq1, need_G1=capture_g1_for_ordering)
        diff = G0_2[:, 1, :] - G0_1[:, 0, :]
        cached_g1 = None
        if capture_g1_for_ordering:
            # Stage 3 needs ceil(1.25 * H * m / d) + 4 antipodal pairs; +(x,y) & +(y) are ALREADY
            # captured above for FREE, so only query -(x,y) & -(y) for n_cache pairs (50% savings)!
            m_tot = cfg.total_ffn
            n_cache = min(n_pairs, int(np.ceil(1.25 * H * m_tot / d)) + 4)
            seq2_m = np.stack([-X_p[:n_cache], -Y_p[:n_cache]], axis=1)
            seq1_m = (-Y_p[:n_cache])[:, None, :]
            _, G1_2m, _ = oracle.eval_G0_G1(seq2_m, need_G1=True)
            _, G1_1m, _ = oracle.eval_G0_G1(seq1_m, need_G1=True)
            dG1_p = G1_2[:n_cache, 1, :] - G1_1[:n_cache, 0, :]
            dG1_m = G1_2m[:, 1, :] - G1_1m[:, 0, :]
            cached_g1 = CachedAntipodalG1(
                X_pos=X_p[:n_cache], Y_pos=Y_p[:n_cache], delta_G1_even=0.5 * (dG1_p + dG1_m)
            )
    else:
        # In Final-RMSNorm mode, G1 output (order 1/eta) of eval_G0_G1(sub_res=0) is W_eff Pi_{y^perp} G0!
        _, C1_2, _ = oracle.eval_G0_G1(seq2, need_G1=True)
        _, C1_1, _ = oracle.eval_G0_G1(seq1, need_G1=True)
        G0_2_tan = _map_out_dim(C1_2[:, 1, :], W_eff_pinv)
        G0_1_tan = _map_out_dim(C1_1[:, 0, :], W_eff_pinv)
        diff = G0_2_tan - G0_1_tan
        cached_g1 = None  # Final-RMSNorm Stage 3 uses C2 after G0_fn is assembled

    # Solve Eq. (35) for p_h(x, y) (with tangent projection in final_norm_mode)
    dx = X_p - Y_p
    M_OV_dx = np.einsum("hij,pj->pih", M_OV, dx)  # [n_pairs, d, H]
    if final_norm_mode:
        proj = np.einsum("pi,pih->ph", Y_p, M_OV_dx) / d
        M_OV_dx = M_OV_dx - np.einsum("pi,ph->pih", Y_p, proj)
    probs = np.empty((n_pairs, H), dtype=np.float64)
    for p in range(n_pairs):
        ph, _, _, _ = np.linalg.lstsq(M_OV_dx[p], diff[p], rcond=None)
        probs[p] = np.clip(ph, 1e-15, 1.0 - 1e-15)

    tri_i, tri_j = np.triu_indices(d)
    sym_mult = np.where(tri_i == tri_j, -1.0, -2.0)
    log_odds = np.log(probs / (1.0 - probs))
    if n_unknowns < 500:
        A_qk = np.empty((n_pairs, n_unknowns), dtype=np.float64)
        A_qk[:, : d * d] = (Y_p[:, :, None] * X_p[:, None, :]).reshape(n_pairs, d * d)
        A_qk[:, d * d :] = sym_mult[None, :] * Y_p[:, tri_i] * Y_p[:, tri_j]
        sol_all, _, _, _ = np.linalg.lstsq(A_qk, log_odds, rcond=None)
        del A_qk
    else:
        # Streaming normal equations + in-place Cholesky: saves ~1.6 GB RAM & ~25x time at d=64!
        AtA = np.zeros((n_unknowns, n_unknowns), dtype=np.float64)
        AtB = np.zeros((n_unknowns, H), dtype=np.float64)
        blk = 512
        for s0 in range(0, n_pairs, blk):
            e0 = min(n_pairs, s0 + blk)
            Ab = np.empty((e0 - s0, n_unknowns), dtype=np.float64)
            Ab[:, : d * d] = (Y_p[s0:e0, :, None] * X_p[s0:e0, None, :]).reshape(e0 - s0, d * d)
            Ab[:, d * d :] = sym_mult[None, :] * Y_p[s0:e0, tri_i] * Y_p[s0:e0, tri_j]
            AtA += Ab.T @ Ab
            AtB += Ab.T @ log_odds[s0:e0]
        c_qk, low_qk = cho_factor(AtA, overwrite_a=True, check_finite=False)
        sol_all = cho_solve((c_qk, low_qk), AtB, check_finite=False)
        del AtA, AtB, c_qk

    M1_all = np.empty((H, d, d), dtype=np.float64)
    M0_sym_all = np.empty((H, d, d), dtype=np.float64)
    for h in range(H):
        M1_all[h] = sol_all[: d * d, h].reshape(d, d)
        ms = np.zeros((d, d), dtype=np.float64)
        ms[tri_i, tri_j] = sol_all[d * d :, h]
        ms[tri_j, tri_i] = ms[tri_i, tri_j]
        M0_sym_all[h] = ms

    # --- Opt 2B: Recover M_{1 + step_s} at the spectral-gap-optimal lag delta = 1 + step_s! ---
    # When step_s == 1 (unknown RoPE or already well-separated frequencies), query length-3 [x, y, y].
    # When step_s > 1 (low-frequency RoPE like theta_min ~ 1e-3), use the exact antipodal cancellation:
    #   0.5 * (logit(p([+x, y, ..., y])) - logit(p([-x, y, ..., y]))) = y^T M_{1+step_s} x
    # which cancels log(sum_{tau=0}^{step_s} exp(y^T M_tau y)) IDENTICALLY without needing intermediate lags!
    # known_theta and step_s were selected above before pair pre-filtering.
    n_m2 = min(n_pairs, d * d + 2 * d)
    X_2 = X_p[:n_m2]
    Y_2 = Y_p[:n_m2]
    A_m2 = (Y_2[:, :, None] * X_2[:, None, :]).reshape(n_m2, d * d)

    if step_s == 1:
        seq3 = np.stack([X_2, Y_2, Y_2], axis=1)  # [n_m2, 3, d]
        if not final_norm_mode:
            G0_3 = oracle.eval_G0(seq3)[:, 2, :]
            diff3 = G0_3 - G0_1[:n_m2, 0, :]
        else:
            _, C1_3, _ = oracle.eval_G0_G1(seq3, need_G1=True)
            diff3 = _map_out_dim(C1_3[:, 2, :], W_eff_pinv) - G0_1_tan[:n_m2]

        probs2 = np.empty((n_m2, H), dtype=np.float64)
        for p in range(n_m2):
            ph, _, _, _ = np.linalg.lstsq(M_OV_dx[p], diff3[p], rcond=None)
            probs2[p] = np.clip(ph, 1e-15, 1.0 - 1e-15)

        s1_yy = np.einsum("pi,hij,pj->ph", Y_2, M1_all, Y_2)
        s0_yy = np.einsum("pi,hij,pj->ph", Y_2, M0_sym_all, Y_2)
        m_yy = np.maximum(s1_yy, s0_yy)
        log_denom_yy = m_yy + np.log(np.exp(s1_yy - m_yy) + np.exp(s0_yy - m_yy))
        rhs_m2 = np.log(probs2 / (1.0 - probs2)) + log_denom_yy  # [n_m2, H]
        sol_m2 = _solve_tall_ls(A_m2, rhs_m2)  # [d^2, H]
    else:
        seq_len_s = step_s + 2  # lag delta = step_s + 1
        Y_rep = np.repeat(Y_2[:, None, :], step_s + 1, axis=1)  # [n_m2, step_s+1, d]
        seq_pos = np.concatenate([X_2[:, None, :], Y_rep], axis=1)   # [n_m2, seq_len_s, d]
        seq_neg = np.concatenate([-X_2[:, None, :], Y_rep], axis=1)  # [n_m2, seq_len_s, d]
        if not final_norm_mode:
            G0_pos = oracle.eval_G0(seq_pos)[:, -1, :]
            G0_neg = oracle.eval_G0(seq_neg)[:, -1, :]
            diff_pos = G0_pos - G0_1[:n_m2, 0, :]
            diff_neg = G0_neg - G0_1[:n_m2, 0, :]
        else:
            _, C1_pos, _ = oracle.eval_G0_G1(seq_pos, need_G1=True)
            _, C1_neg, _ = oracle.eval_G0_G1(seq_neg, need_G1=True)
            diff_pos = _map_out_dim(C1_pos[:, -1, :], W_eff_pinv) - G0_1_tan[:n_m2]
            diff_neg = _map_out_dim(C1_neg[:, -1, :], W_eff_pinv) - G0_1_tan[:n_m2]

        dx_neg = -X_2 - Y_2
        M_OV_dx_neg = np.einsum("hij,pj->pih", M_OV, dx_neg)
        if final_norm_mode:
            proj_n = np.einsum("pi,pih->ph", Y_2, M_OV_dx_neg) / d
            M_OV_dx_neg = M_OV_dx_neg - np.einsum("pi,ph->pih", Y_2, proj_n)

        p_pos = np.empty((n_m2, H), dtype=np.float64)
        p_neg = np.empty((n_m2, H), dtype=np.float64)
        for p in range(n_m2):
            p_pos[p], _, _, _ = np.linalg.lstsq(M_OV_dx[p], diff_pos[p], rcond=None)
            p_neg[p], _, _, _ = np.linalg.lstsq(M_OV_dx_neg[p], diff_neg[p], rcond=None)

        sol_m2 = np.empty((d * d, H), dtype=np.float64)
        p_lo = 1e-5 if oracle.prec_mode == 0 else 1e-9
        # Pre-factor A_m2^T A_m2 once when valid covers all rows (huge speedup at d=48/64!)
        AtA_m2_full = (A_m2.T @ A_m2) if d * d >= 400 else None
        for h in range(H):
            valid = (p_pos[:, h] > p_lo) & (p_pos[:, h] < 1.0 - p_lo) & (p_neg[:, h] > p_lo) & (p_neg[:, h] < 1.0 - p_lo)
            if int(np.sum(valid)) < d * d + 4:
                pp = np.clip(p_pos[:, h], 1e-12, 1.0 - 1e-12)
                pn = np.clip(p_neg[:, h], 1e-12, 1.0 - 1e-12)
                rhs_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
                sol_m2[:, h] = _solve_tall_ls(A_m2, rhs_h)
            elif AtA_m2_full is not None and int(np.sum(~valid)) < 200:
                pp = p_pos[valid, h]
                pn = p_neg[valid, h]
                rhs_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
                # Fast low-rank downdate from precomputed AtA_m2_full!
                inv_mask = ~valid
                AtA_v = AtA_m2_full - (A_m2[inv_mask].T @ A_m2[inv_mask]) if np.any(inv_mask) else AtA_m2_full.copy()
                Atb_v = A_m2[valid].T @ rhs_h
                c_v, low_v = cho_factor(AtA_v, overwrite_a=True, check_finite=False)
                sol_m2[:, h] = cho_solve((c_v, low_v), Atb_v, check_finite=False)
            else:
                pp = p_pos[valid, h]
                pn = p_neg[valid, h]
                rhs_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
                sol_m2[:, h] = _solve_tall_ls(A_m2[valid], rhs_h)

    WQ = np.empty((H, dh, d), dtype=np.float64)
    WK = np.empty((H, dh, d), dtype=np.float64)
    theta_collected = []

    for h in range(H):
        M1 = M1_all[h]
        M_delta = sol_m2[:, h].reshape(d, d)
        U, s, Vt = np.linalg.svd(M1, full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 1e-30))
        L_Q = U[:, :dh] * sr[None, :]     # [d, dh]
        L_K = sr[:, None] * Vt[:dh, :]    # [dh, d]
        # Closed-form T = L_Q^+ M_{1+step_s} L_K^+ = S_R R^{-step_s} S_R^{-1}
        T = ((U[:, :dh].T @ M_delta @ Vt[:dh, :].T) / sr[:, None]) / sr[None, :]
        WQ[h], WK[h], th_h = _factor_T_eigendecomp(T, L_Q, L_K, known_theta, step_s=step_s)
        theta_collected.append(th_h)

    rope_rec = cfg.rope_theta.copy() if not unknown_rope else np.mean(np.array(theta_collected), axis=0)
    if unknown_rope:
        # Re-align all heads to the shared averaged rope_rec for exact consistency
        for h in range(H):
            M1 = M1_all[h]
            M_delta = sol_m2[:, h].reshape(d, d)
            U, s, Vt = np.linalg.svd(M1, full_matrices=False)
            sr = np.sqrt(np.maximum(s[:dh], 1e-30))
            L_Q = U[:, :dh] * sr[None, :]
            L_K = sr[:, None] * Vt[:dh, :]
            T = ((U[:, :dh].T @ M_delta @ Vt[:dh, :].T) / sr[:, None]) / sr[None, :]
            WQ[h], WK[h], _ = _factor_T_eigendecomp(T, L_Q, L_K, rope_rec, step_s=1)

    attn = RecoveredAttentionHeads(
        WQ=WQ, WK=WK, WV=WV, WO=WO, M_OV=M_OV, rope_theta=rope_rec,
        diagnostics={
            "mode": "lag_opt2B", "step_s": step_s,
            "n_pairs_m1": n_pairs, "n_pairs_m2": n_m2, "unknown_rope": unknown_rope,
            **pair_diag,
        },
    )
    return attn, cached_g1


def recover_qk_complexified_rope(
    oracle: TransformerOracle,
    M_OV: np.ndarray,
    WO: np.ndarray,
    WV: np.ndarray,
    seed: int = 202,
) -> RecoveredAttentionHeads:
    """Opt 2C: Complexified RoPE-Block Rank-2 Factorization!
    Simultaneously breaks BOTH:
      - H <= d         ---> works all the way up to H <= d(d - 1)!
      - 2*d_head <= d+1 ---> works for ANY d_head <= d (d >= 4)!
    """
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    half = dh // 2
    H = cfg.total_heads
    assert H <= d * (d - 1), f"Requires H <= d(d-1) (got H={H}, d*(d-1)={d*(d-1)})"
    assert d >= 4, "Complexified rank-2 factorization requires d >= 4"
    rng = np.random.default_rng(seed)

    D2 = (d * (d + 1)) // 2
    n_y = D2 + d  # sphere points y to recover symmetric difference matrices D_delta^{(h)}
    Y_pts = rng.normal(0.0, 1.0, size=(n_y, d))
    Y_pts = Y_pts / np.linalg.norm(Y_pts, axis=-1, keepdims=True) * np.sqrt(d)

    # Frequency-adaptive lag selection via pivoted QR on trigonometric differences
    # [cos(delta*theta_r) - cos(delta0*theta_r), sin(delta*theta_r) - sin(delta0*theta_r)]
    # using reference lag delta0 = 1! Eliminates the 1e9 Vandermonde blowup when theta_min << 1!
    from scipy.linalg import qr as _scipy_qr
    theta = cfg.rope_theta
    theta_min = float(np.min(theta))
    # Guarantee at least dh candidate lags even when dh >= 72!
    max_lag_floor = dh + 16
    max_lag_cap = max(72, max_lag_floor)
    max_lag = min(max_lag_cap, max(max_lag_floor, int(np.ceil(0.35 / max(theta_min, 1e-4)))))
    delta0 = 1
    cand_lags = np.arange(2, max_lag + 1, dtype=np.int32)
    assert len(cand_lags) >= dh, f"Need at least dh={dh} candidate lags, got {len(cand_lags)}"
    V_cand = np.empty((len(cand_lags), dh), dtype=np.float64)
    for idx_l, dl in enumerate(cand_lags):
        for r in range(half):
            V_cand[idx_l, 2 * r] = np.cos(dl * theta[r]) - np.cos(delta0 * theta[r])
            V_cand[idx_l, 2 * r + 1] = np.sin(dl * theta[r]) - np.sin(delta0 * theta[r])
    _, _, piv = _scipy_qr(V_cand.T, pivoting=True)
    chosen_lags = sorted(cand_lags[piv[:dh]].tolist())
    all_lags = [delta0] + chosen_lags  # dh + 1 lags total!
    n_seq = max(all_lags) + 1
    pos_list = [n_seq - 1 - dl for dl in all_lags]
    V_trig = np.empty((dh, dh), dtype=np.float64)
    for idx_l, dl in enumerate(chosen_lags):
        for r in range(half):
            V_trig[idx_l, 2 * r] = np.cos(dl * theta[r]) - np.cos(delta0 * theta[r])
            V_trig[idx_l, 2 * r + 1] = np.sin(dl * theta[r]) - np.sin(delta0 * theta[r])
    V_trig_inv = np.linalg.inv(V_trig)

    # Number of tangent directions per point y needed so r_dir * d >= H
    r_dir = min(d - 1, int(np.ceil(H / d)) + 1)
    t_nodes = _extract_jac_nodes(oracle.prec_mode)

    # Measure log(p_h^{(n, dl)}(y) / p_h^{(n, delta0)}(y)) for every y and chosen lag dl
    log_ratios = np.empty((n_y, dh, H), dtype=np.float64)
    for yi in range(n_y):
        y = Y_pts[yi]
        V_raw = rng.normal(0.0, 1.0, size=(r_dir, d))
        V_raw = V_raw - (V_raw @ y)[:, None] * y[None, :] / d
        Q_v, _ = np.linalg.qr(V_raw.T, mode="reduced")
        dirs_y = Q_v.T  # [r_dir, d]

        out_y = oracle.eval_attn_perturb(n_seq, y, pos_list, dirs_y, t_nodes, orders=(1,))[0]
        # out_y shape: [dh + 1, r_dir, n_seq, d] -> last token: [dh + 1, r_dir, d]
        J_last = out_y[:, :, n_seq - 1, :]

        A_y = np.einsum("hij,rj->rih", M_OV, dirs_y).reshape(r_dir * d, H)
        Q_ay, R_ay = np.linalg.qr(A_y, mode="reduced")
        rhs_y = J_last.reshape(dh + 1, r_dir * d).T
        P_y = np.linalg.solve(R_ay, Q_ay.T @ rhs_y).T  # [dh + 1, H]
        P_y = np.clip(P_y, 1e-15, 1.0)
        p_ref = P_y[0]   # [H] at lag delta0
        P_ch = P_y[1:]   # [dh, H] at chosen_lags
        log_ratios[yi] = np.log(P_ch / p_ref[None, :])

    # Fit symmetric D_dl^{(h)} = sym(M_dl - M_delta0) for all chosen lags and heads simultaneously!
    tri_i, tri_j = np.triu_indices(d)
    sym_mult = np.where(tri_i == tri_j, 1.0, 2.0)
    A_sym = sym_mult[None, :] * Y_pts[:, tri_i] * Y_pts[:, tri_j]  # [n_y, D2]
    rhs_sym = log_ratios.reshape(n_y, dh * H)
    sol_sym, _, _, _ = np.linalg.lstsq(A_sym, rhs_sym, rcond=None)  # [D2, dh * H]
    sol_sym = sol_sym.reshape(D2, dh, H)

    # Recover per-head, per-2D-block candidate (WQ_cand, WK_cand) via complex rank-2 factorization!
    WQ = np.empty((H, dh, d), dtype=np.float64)
    WK = np.empty((H, dh, d), dtype=np.float64)
    # Also store per-block symmetric and skew-symmetric parts of M1_{h, r} for binary swap disambiguation!
    M1_sym_all = np.zeros((H, d, d), dtype=np.float64)
    K1_blocks = np.empty((H, half, d, d), dtype=np.float64)
    scale_dh = dh ** 0.25
    inv_sqrt_dh = 1.0 / np.sqrt(dh)

    for h in range(H):
        # Solve all D2 entries for (A_r, B_r) at once: [dh, D2] = V_trig_inv @ [dh, D2]
        AB_flat = V_trig_inv @ sol_sym[:, :, h].T  # [dh, D2]
        for r in range(half):
            Ar = np.zeros((d, d), dtype=np.float64)
            Br = np.zeros((d, d), dtype=np.float64)
            Ar[tri_i, tri_j] = AB_flat[2 * r]
            Ar[tri_j, tri_i] = Ar[tri_i, tri_j]
            Br[tri_i, tri_j] = AB_flat[2 * r + 1]
            Br[tri_j, tri_i] = Br[tri_i, tri_j]

            # Z_r = 2*(A_r - i*B_r) = q_C k_C^T + k_C q_C^T (exact identity!)
            Z_r = 2.0 * (Ar - 1j * Br)
            q_C, k_C = _factor_complex_sym_rank2(Z_r)
            q1, q2 = np.real(q_C), np.imag(q_C)
            k1, k2 = np.real(k_C), -np.imag(k_C)
            # Multiply by dh^{1/4} so M_delta = (WQ^T R^{-delta} WK) / sqrt(dh)
            WQ_r = scale_dh * np.vstack([q1, q2])  # [2, d]
            WK_r = scale_dh * np.vstack([k1, k2])  # [2, d]
            WQ[h, 2 * r : 2 * r + 2] = WQ_r
            WK[h, 2 * r : 2 * r + 2] = WK_r

            # Lag-1 contribution of block r: M1_r = WQ_r^T R_r^{-1} WK_r / sqrt(dh)
            c_th, s_th = np.cos(theta[r]), np.sin(theta[r])
            R1_inv_r = np.array([[c_th, s_th], [-s_th, c_th]], dtype=np.float64)
            M1_r = (WQ_r.T @ R1_inv_r @ WK_r) * inv_sqrt_dh
            M1_sym_all[h] += 0.5 * (M1_r + M1_r.T)
            K1_blocks[h, r] = 0.5 * (M1_r - M1_r.T)

    # --- Step 3: Disambiguate ALL H * half binary swap signs sigma_{h, r} in {+1, -1} via t^2 probe! ---
    # On [y(t), y], the t^2 Taylor coefficient of G0([y(t), y])_last is:
    #   c_2(y, v) = sum_h [ -(p_h/(2d)) M_OV_h y + p_h(1-p_h) (y^T M1_h v) M_OV_h v ]
    # where y^T M1_h v = y^T M1_sym_h v + sum_r sigma_{h, r} (y^T K1_{h, r} v) is LINEAR in sigma_{h, r}!
    n_bits = H * half
    n_dis = int(np.ceil(1.5 * n_bits / d)) + 4
    # Need t^2 stencil: symmetric nodes with orders=(2,) (and 0 at t=0 via 3 or 4 symmetric points!)
    t_nodes_2 = chebyshev_symmetric_nodes(6, 0.08) if oracle.prec_mode == 0 else chebyshev_symmetric_nodes(4, 1e-3)

    # Compute exact known p_h(y, y) from M1_sym - M0_sym (independent of swap signs!)
    M0_sym_all = np.zeros((H, d, d), dtype=np.float64)
    for h in range(H):
        M0_h = (WQ[h].T @ WK[h]) * inv_sqrt_dh
        M0_sym_all[h] = 0.5 * (M0_h + M0_h.T)

    A_sig = np.empty((n_dis * d, n_bits), dtype=np.float64)
    rhs_sig = np.empty(n_dis * d, dtype=np.float64)
    for di in range(n_dis):
        y = rng.normal(0.0, 1.0, size=d)
        y = y / np.linalg.norm(y) * np.sqrt(d)
        v = rng.normal(0.0, 1.0, size=d)
        v = v - (np.dot(v, y) / d) * y
        v = v / np.linalg.norm(v)

        # Evaluate t^2 coefficient of G0([y(t), y])_last
        c2 = oracle.eval_attn_perturb(2, y, [0], v[None, :], t_nodes_2, orders=(2,))[0, 0, 0, 1, :]  # [d]

        # Known p_h(y, y)
        ds_yy = np.einsum("i,hij,j->h", y, M1_sym_all - M0_sym_all, y)
        p_yy = 1.0 / (1.0 + np.exp(-np.clip(ds_yy, -500.0, 500.0)))
        p1p = p_yy * (1.0 - p_yy)

        MOV_y = np.einsum("hij,j->hi", M_OV, y)  # [H, d]
        MOV_v = np.einsum("hij,j->hi", M_OV, v)  # [H, d]
        s_sym_yv = np.einsum("i,hij,j->h", y, M1_sym_all, v)  # [H]

        known_c2 = np.sum((-(p_yy / (2.0 * d))[:, None] * MOV_y) + (p1p * s_sym_yv)[:, None] * MOV_v, axis=0)
        rhs_sig[di * d : (di + 1) * d] = c2 - known_c2

        for h in range(H):
            for r in range(half):
                val = float(y @ K1_blocks[h, r] @ v)
                A_sig[di * d : (di + 1) * d, h * half + r] = (p1p[h] * val) * MOV_v[h]

    sig_sol, _, _, _ = np.linalg.lstsq(A_sig, rhs_sig, rcond=None)
    sig_bin = np.where(sig_sol >= 0.0, 1.0, -1.0).reshape(H, half)
    sig_dev = float(np.max(np.abs(np.abs(sig_sol) - 1.0)))

    # Apply swaps where sig_bin[h, r] < 0: swap q_C <-> k_C, i.e., (q1, q2) <-> (k1, -k2) and (k1, k2) <-> (q1, -q2)
    for h in range(H):
        for r in range(half):
            if sig_bin[h, r] < 0.0:
                q1 = WQ[h, 2 * r].copy()
                q2 = WQ[h, 2 * r + 1].copy()
                k1 = WK[h, 2 * r].copy()
                k2 = WK[h, 2 * r + 1].copy()
                WQ[h, 2 * r] = k1
                WQ[h, 2 * r + 1] = -k2
                WK[h, 2 * r] = q1
                WK[h, 2 * r + 1] = -q2

    return RecoveredAttentionHeads(
        WQ=WQ, WK=WK, WV=WV, WO=WO, M_OV=M_OV, rope_theta=cfg.rope_theta.copy(),
        diagnostics={"mode": "complexified_rope_opt2C", "n_y": n_y, "r_dir": r_dir, "n_dis": n_dis, "sig_dev": sig_dev},
    )


def recover_attention_optimized(
    oracle: TransformerOracle,
    unknown_rope: bool = False,
    capture_g1_for_ordering: bool = True,
    force_complexified: bool = False,
    W_eff_pinv: Optional[np.ndarray] = None,
    final_norm_mode: bool = False,
    seed: int = 202,
) -> Tuple[RecoveredAttentionHeads, Optional[CachedAntipodalG1]]:
    """Unified optimized Stage 2 attention extractor:
    - Always uses Opt 2A (prefix reuse + 2nd-center OV shortcut).
    - Automatically selects Opt 2B (Lag-2 M_2 + T eigendecomp) when H <= d (fastest, supports unknown RoPE &
      zero-query Stage 3 G1 caching, breaks 2*d_head <= d+1), OR Opt 2C (Complexified RoPE-block rank-2
      factorization) whenever H > d (or force_complexified=True), breaking BOTH H <= d and 2*d_head <= d+1!
    """
    cfg = oracle.config
    M_OV, WO, WV = recover_ov_optimized(
        oracle, W_eff_pinv=W_eff_pinv, final_norm_mode=final_norm_mode
    )
    if force_complexified or (cfg.total_heads > cfg.d):
        assert not unknown_rope, "Complexified RoPE mode requires known RoPE frequencies"
        attn = recover_qk_complexified_rope(oracle, M_OV, WO, WV, seed=seed)
        return attn, None
    else:
        return recover_qk_lag2(
            oracle, M_OV, WO, WV,
            unknown_rope=unknown_rope,
            capture_g1_for_ordering=capture_g1_for_ordering,
            W_eff_pinv=W_eff_pinv,
            final_norm_mode=final_norm_mode,
            seed=seed,
        )
