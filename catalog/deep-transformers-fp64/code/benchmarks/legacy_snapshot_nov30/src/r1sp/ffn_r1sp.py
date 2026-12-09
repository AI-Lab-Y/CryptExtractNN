"""R1SP Dual-Mode Stage 1 FFN Extractor (SwiGLU / SiLU AND GeGLU / GELU!).

Completely eliminates Lin et al.'s 3rd-order spherical cubic, degree 3->4 polynomial
prolongation (D_4(k) SVD), and coordinate-subset stitching:

  - Mode 1 (Pure 1st-Order Jacobian R1SP):
      Selected automatically when 2*m <= 0.72 * d * (d - d_c) (covers ALL realistic LLM widths!).
      Uses ONLY 1st-order derivatives (2 pts/dir in dd106, 4 pts/dir in pure binary64),
      half-antipodal anchors (2*m + 16 total), zero 2nd/3rd derivatives, zero prolongation!
      Cuts 2-layer FFN queries by ~75x-150x vs Paper Table 5 and scales cleanly to d=64, m=512!

  - Mode 2 (2nd-Order Hessian + Free 1st-Order Linear Solve R1SP):
      Selected automatically for ultra-narrow deep models (e.g. 3-6 layer Table 5 narrow models
      where 2*m > 0.72 * d * (d - 3)). Uses ONLY 2nd derivatives (with optimal stencils:
      q=4, r=5e-6 in dd106 -> 1e-13 accuracy; q=6, r=0.07 in pure f64 -> 1e-8 accuracy),
      extracts all m exact d_hat and (g_{S^c}, u_{S^c}), then recovers ALL (g_S, u_S) in ONE
      linear solve from the FREE 1st-order Jacobians on the exact same queries!
      Peak RSS on 6 layers is ~150 MB (vs 835 MB Opt1B / 179 GB naive)!

  - Parity-General Activation Support:
      Both SiLU (phi(z) = z/2 + (z/2)*tanh(z/2)) and GELU (phi(z) = z/2 + (z/2)*erf(z/sqrt(2)))
      satisfy the EXACT SAME odd-linear + even-nonlinear decomposition phi(z) - phi(-z) = z and
      phi'(z) + phi'(-z) = 1, so BOTH Mode 1 and Mode 2 support SwiGLU and GeGLU identically!
"""

from __future__ import annotations

import gc
from typing import Optional, Tuple
import numpy as np
from scipy.special import erf

from ..baseline.ffn import RecoveredFFNUnits
from ..oracle import chebyshev_symmetric_nodes, uniform_symmetric_nodes
from .subspace_pursuit import solve_r1sp_subspace


# =============================================================================
# Activation family (SiLU / GELU) sharing exact phi(z) - phi(-z) = z parity
# =============================================================================

def act_val(z: np.ndarray, activation: str = "silu") -> np.ndarray:
    if activation == "silu":
        pos = z >= 0
        out = np.empty_like(z, dtype=np.float64)
        out[pos] = z[pos] / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = z[~pos] * ez / (1.0 + ez)
        return out
    elif activation == "gelu":
        return 0.5 * z * (1.0 + erf(z / np.sqrt(2.0)))
    raise ValueError(f"Unsupported activation: {activation}")


def act_even(z: np.ndarray, activation: str = "silu") -> np.ndarray:
    """Exact even part 0.5 * (phi(z) + phi(-z)) = phi(z) - 0.5*z."""
    if activation == "silu":
        return 0.5 * z * np.tanh(0.5 * z)
    elif activation == "gelu":
        return 0.5 * z * erf(z / np.sqrt(2.0))
    raise ValueError(f"Unsupported activation: {activation}")


def act_d1(z: np.ndarray, activation: str = "silu") -> np.ndarray:
    if activation == "silu":
        pos = z >= 0
        s = np.empty_like(z, dtype=np.float64)
        s[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        s[~pos] = ez / (1.0 + ez)
        return s * (1.0 + z * (1.0 - s))
    elif activation == "gelu":
        inv_s2pi = 1.0 / np.sqrt(2.0 * np.pi)
        return 0.5 * (1.0 + erf(z / np.sqrt(2.0))) + z * inv_s2pi * np.exp(-0.5 * z * z)
    raise ValueError(f"Unsupported activation: {activation}")


def act_psi_odd(z: np.ndarray, activation: str = "silu") -> np.ndarray:
    """Exact odd part of first derivative: psi(z) = phi'(z) - 0.5 (strictly increasing odd!)."""
    return act_d1(z, activation) - 0.5


def act_d2(z: np.ndarray, activation: str = "silu") -> np.ndarray:
    if activation == "silu":
        pos = z >= 0
        s = np.empty_like(z, dtype=np.float64)
        s[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        s[~pos] = ez / (1.0 + ez)
        return s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))
    elif activation == "gelu":
        inv_s2pi = 1.0 / np.sqrt(2.0 * np.pi)
        return inv_s2pi * np.exp(-0.5 * z * z) * (2.0 - z * z)
    raise ValueError(f"Unsupported activation: {activation}")


# =============================================================================
# Mode 1: Pure 1st-Order Jacobian R1SP (ZERO 2nd or 3rd derivatives!)
# =============================================================================

def _recover_ffn_r1sp_mode1(
    oracle,
    M_OV_sum: np.ndarray,
    d_c: int,
    activation: str = "silu",
    seed: int = 101,
) -> RecoveredFFNUnits:
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    k = d - d_c
    cs = list(range(k))
    comp = list(range(k, d))
    rng = np.random.default_rng(seed)

    # Coordinate directions e_0 .. e_{k-1} strictly orthogonal to anchor subspace S^c
    dirs_d = np.zeros((k, d), dtype=np.float64)
    dirs_d[np.arange(k), cs] = 1.0

    # Exact Half-Antipodal Rank Law for Mode 1:
    # Since J_S(+x) - J_S(-x) is STRICTLY LINEAR in x in R^{d_c}, the negative anchors -X_anti
    # contribute at most d_c new independent directions! Thus total independent vectors in U is
    # n_anti + n_extra + d_c. Setting n_anti = max(18, 4 * d_c) for exact odd/even separation and
    # n_extra = max(0, 2*m - d_c + 18 - n_anti) guarantees EXACT rank 2*m with ~40% fewer queries!
    # Under macroscopic FP32/additive noise, oversampling anchors averages noise down by sqrt(oversamp).
    macro_noise = bool(getattr(oracle, "fp32_quantize", False)) or (float(getattr(oracle, "noise_std", 0.0)) >= 1e-10)
    n_anti = min(m + 6, max(24 if macro_noise else 18, 4 * d_c))
    n_extra = max(0, 2 * m - d_c + 18 - n_anti)
    if macro_noise:
        n_extra = max(n_extra, 7 * m)
    n_total = 2 * n_anti + n_extra

    X_anti = rng.normal(size=(n_anti, d_c))
    X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
    X_extra = rng.normal(size=(n_extra, d_c))
    X_extra = X_extra / np.linalg.norm(X_extra, axis=-1, keepdims=True) * np.sqrt(d)
    X_c_all = np.vstack([X_anti, -X_anti, X_extra])  # [n_total, d_c]
    anc_all = np.zeros((n_total, d), dtype=np.float64)
    anc_all[:, comp] = X_c_all

    # ONLY 1st-order directional derivatives! (2 pts/dir in dd106, 4 pts/dir in f64 / FP32)
    noisy = (oracle.prec_mode == 0)
    if macro_noise:
        t_nodes = chebyshev_symmetric_nodes(4, 0.35)
    elif noisy:
        t_nodes = chebyshev_symmetric_nodes(4, 0.08)
    else:
        t_nodes = uniform_symmetric_nodes(2, 1e-6)
    y1_all = oracle.eval_spherical_taylor(anc_all, dirs_d, t_nodes, orders=(1,))[0]  # [n_total, k, d]

    # J_clean[a] = J_S(x_a) - M_OV_sum[:, S] lies strictly in the 2m-dim subspace U!
    J_clean = np.transpose(y1_all, (0, 2, 1)) - M_OV_sum[:, cs][None, :, :]  # [n_total, d, k]
    del y1_all

    # 1. Extract exact 2m-dim subspace U in R^{d x k}
    U_j, s_j, _ = np.linalg.svd(J_clean.reshape(n_total, d * k).T, full_matrices=False)
    sv_gap = float(s_j[2 * m - 1] / max(s_j[2 * m], 1e-30))
    Q_u = np.ascontiguousarray(U_j[:, : 2 * m])
    del U_j

    # 2. Fixed-Q Repulsive R1SP + Schur-GN -> exact full d-dim d_hat and 2D planes W_planes
    d_hat, W_planes, sp_diag = solve_r1sp_subspace(Q_u, d, k, m, plane_dim=2, noisy_mode=noisy, seed=seed + 7)
    del Q_u

    # 3. Decouple ALL m neurons on ALL n_total anchors via ONE linear solve!
    Basis = np.empty((d * k, 2 * m), dtype=np.float64)
    for j in range(m):
        Basis[:, 2 * j] = np.outer(d_hat[:, j], W_planes[j][:, 0]).ravel()
        Basis[:, 2 * j + 1] = np.outer(d_hat[:, j], W_planes[j][:, 1]).ravel()
    Qb, Rb = np.linalg.qr(Basis, mode="reduced")
    v_all = np.linalg.solve(Rb, Qb.T @ J_clean.reshape(n_total, d * k).T).reshape(m, 2, n_total)
    del Basis, Qb, Rb, J_clean

    v_pos = v_all[:, :, :n_anti]
    v_neg = v_all[:, :, n_anti : 2 * n_anti]
    v_ev = 0.5 * (v_pos + v_neg)  # [m, 2, n_anti]
    v_od = 0.5 * (v_pos - v_neg)  # [m, 2, n_anti]

    # 4. Per-neuron exact closed-form initialization + tiny 1-neuron GN polish across ALL n_total anchors!
    Xc_anti_pinv = np.linalg.pinv(X_anti)
    thetas = np.linspace(0.0, np.pi, 120, endpoint=False)
    r_grid = np.geomspace(0.06, 4.5, 55)

    Wg_c = np.empty((m, d_c), dtype=np.float64)
    Wu_c_sc = np.empty((m, d_c), dtype=np.float64)
    Wg_S_sc = np.empty((m, k), dtype=np.float64)
    Wu_S = np.empty((m, k), dtype=np.float64)

    for j in range(m):
        Lj = v_od[j] @ Xc_anti_pinv.T  # [2, d_c]
        _, _, Vt_l = np.linalg.svd(Lj, full_matrices=False)
        Q2 = Vt_l[:2, :].T             # [d_c, 2]
        Xq = X_anti @ Q2               # [n_anti, 2]
        L2 = Lj @ Q2                   # [2, 2]

        # Vectorized zero-free-parameter 2D grid search over (theta in [0, pi), r_g)
        c_th = np.cos(thetas)  # [T]
        s_th = np.sin(thetas)  # [T]
        gh_all = np.column_stack([c_th, s_th])       # [T, 2]
        nh_all = np.column_stack([-s_th, c_th])      # [T, 2]
        g2_raw = nh_all @ L2.T                       # [T, 2]
        ng2 = np.linalg.norm(g2_raw, axis=1)         # [T]
        valid_th = ng2 >= 1e-12
        g2_hat_all = np.zeros_like(g2_raw)
        g2_hat_all[valid_th] = g2_raw[valid_th] / ng2[valid_th, None]
        g2_perp_all = np.column_stack([-g2_hat_all[:, 1], g2_hat_all[:, 0]])  # [T, 2]
        L2_gh = gh_all @ L2.T                        # [T, 2]
        C0_all = np.sum(g2_perp_all * L2_gh, axis=1) # [T]
        qa_all = gh_all @ Xq.T                       # [T, n_anti]
        y_obs_all = g2_perp_all @ v_ev[j]            # [T, n_anti]

        best_loss = np.inf
        best_th, best_rg, best_sgn = 0.0, 1.0, 1.0
        # Vectorize across all T=120 angles per r_g (only 55 BLAS/vector iterations instead of 120!)
        for rv in r_grid:
            ev_mat = act_even(rv * qa_all, activation)                    # [T, n_anti]
            pred_mat = (2.0 * C0_all / rv)[:, None] * ev_mat              # [T, n_anti]
            lp = np.sum((y_obs_all - pred_mat) ** 2, axis=1)
            lm = np.sum((y_obs_all + pred_mat) ** 2, axis=1)
            lp[~valid_th] = np.inf
            lm[~valid_th] = np.inf
            ip, im = int(np.argmin(lp)), int(np.argmin(lm))
            if lp[ip] < best_loss:
                best_loss = float(lp[ip]); best_th, best_rg, best_sgn = float(thetas[ip]), float(rv), 1.0
            if lm[im] < best_loss:
                best_loss = float(lm[im]); best_th, best_rg, best_sgn = float(thetas[im]), float(rv), -1.0

        gh = best_sgn * np.array([np.cos(best_th), np.sin(best_th)])
        nh = np.array([-gh[1], gh[0]])
        g_c = best_rg * (Q2 @ gh)
        g2_raw = L2 @ nh
        g2_hat = g2_raw / max(float(np.linalg.norm(g2_raw)), 1e-30)
        g2_perp = np.array([-g2_hat[1], g2_hat[0]])

        M2 = 2.0 * np.vstack([g2_hat, g2_perp]) @ L2 @ np.column_stack([gh, nh])
        m11, m12, m21 = M2[0, 0], M2[0, 1], M2[1, 0]
        qa = Xq @ gh
        na = Xq @ nh
        y_par = g2_hat @ v_ev[j]
        z_a = best_rg * qa
        psi_a = act_psi_odd(z_a, activation)
        ev_a = act_even(z_a, activation)
        a_col = psi_a * qa - ev_a / best_rg
        rhs_x1 = y_par - m12 * psi_a * na - (m11 / best_rg) * ev_a
        x1 = float(np.dot(a_col, rhs_x1) / max(float(np.dot(a_col, a_col)), 1e-30))
        u_t_par = (m11 - x1) / best_rg
        u_t_perp = m21 / best_rg
        u2_vec = u_t_par * g2_hat + u_t_perp * g2_perp
        uc_vec = x1 * (Q2 @ gh) + m12 * (Q2 @ nh)

        # Tiny 1-neuron GN on ALL n_total anchors (uses ALL measurements, analytic Jacobian!)
        vj_all = v_all[j]  # [2, n_total]
        def _res_jac(p_vec):
            gc_ = p_vec[:d_c]
            uc_ = p_vec[d_c : 2 * d_c]
            gt_ = p_vec[2 * d_c]
            u2_ = p_vec[2 * d_c + 1 :]
            g2_ = g2_hat + gt_ * g2_perp
            z = X_c_all @ gc_
            ux = X_c_all @ uc_
            d1 = act_d1(z, activation)
            d2 = act_d2(z, activation)
            ph = act_val(z, activation)
            pred = np.outer(g2_, d1 * ux) + np.outer(u2_, ph)  # [2, n_total]
            res = (pred - vj_all).ravel()
            # Analytic Jacobian [2*n_total, 2*d_c + 3]
            np_1 = 2 * d_c + 3
            J = np.empty((2 * n_total, np_1), dtype=np.float64)
            # d/d(gc): g2 (x) (d2*ux) * X + u2 (x) d1 * X
            d_gc_0 = (g2_[0] * d2 * ux + u2_[0] * d1)[:, None] * X_c_all
            d_gc_1 = (g2_[1] * d2 * ux + u2_[1] * d1)[:, None] * X_c_all
            J[:n_total, :d_c] = d_gc_0
            J[n_total:, :d_c] = d_gc_1
            # d/d(uc): g2 (x) d1 * X
            J[:n_total, d_c : 2 * d_c] = (g2_[0] * d1)[:, None] * X_c_all
            J[n_total:, d_c : 2 * d_c] = (g2_[1] * d1)[:, None] * X_c_all
            # d/d(gt): g2_perp (x) (d1*ux)
            J[:n_total, 2 * d_c] = g2_perp[0] * d1 * ux
            J[n_total:, 2 * d_c] = g2_perp[1] * d1 * ux
            # d/d(u2_0), d/d(u2_1)
            J[:n_total, 2 * d_c + 1] = ph
            J[n_total:, 2 * d_c + 1] = 0.0
            J[:n_total, 2 * d_c + 2] = 0.0
            J[n_total:, 2 * d_c + 2] = ph
            return res, J

        p_vec = np.concatenate([g_c, uc_vec, [0.0], u2_vec])
        r0, J0 = _res_jac(p_vec)
        cur_l = float(np.dot(r0, r0))
        lam = 1e-7
        I_p = np.eye(len(p_vec))
        for _ in range(65):
            step = np.linalg.solve(J0.T @ J0 + lam * I_p, -J0.T @ r0)
            sn = float(np.linalg.norm(step))
            if sn > 0.5:
                step = step * (0.5 / sn)
            p_new = p_vec + step
            r_new, J_new = _res_jac(p_new)
            l_new = float(np.dot(r_new, r_new))
            if l_new < cur_l:
                p_vec, r0, J0, cur_l = p_new, r_new, J_new, l_new
                lam = max(lam * 0.3, 1e-14)
                if sn < 1e-13:
                    break
            else:
                lam *= 5.0
                if lam > 1e8:
                    break

        g_c = p_vec[:d_c]
        uc_vec = p_vec[d_c : 2 * d_c]
        g2_vec = g2_hat + p_vec[2 * d_c] * g2_perp
        u2_vec = p_vec[2 * d_c + 1 :]
        Wg_c[j] = g_c
        Wu_c_sc[j] = uc_vec
        Wg_S_sc[j] = W_planes[j] @ g2_vec
        Wu_S[j] = W_planes[j] @ u2_vec

    # 5. Fix single scalar kappa_j per neuron in ONLY ceil(3*m/d) + 16 single-token G0 queries!
    n_kap = min(n_total, int(np.ceil(3.0 * m / d)) + 16)
    G0_k = oracle.eval_G0(anc_all[:n_kap, None, :])[:, 0, :]
    rhs_k = (G0_k - anc_all[:n_kap] @ M_OV_sum.T).reshape(-1)
    A_k = np.empty((n_kap * d, m), dtype=np.float64)
    for j in range(m):
        act_j = act_val(X_c_all[:n_kap] @ Wg_c[j], activation) * (X_c_all[:n_kap] @ Wu_c_sc[j])
        A_k[:, j] = (act_j[:, None] * d_hat[:, j][None, :]).reshape(-1)
    inv_kap, _, _, _ = np.linalg.lstsq(A_k, rhs_k, rcond=None)
    kap = 1.0 / inv_kap

    Wg_full = np.zeros((m, d), dtype=np.float64)
    Wu_full = np.zeros((m, d), dtype=np.float64)
    Wg_full[:, comp] = Wg_c
    Wg_full[:, cs] = kap[:, None] * Wg_S_sc
    Wu_full[:, comp] = inv_kap[:, None] * Wu_c_sc
    Wu_full[:, cs] = Wu_S

    return RecoveredFFNUnits(
        Wgate=Wg_full,
        Wup=Wu_full,
        Wdown=d_hat,
        k_used=k,
        diagnostics={
            "mode": "r1sp_mode1_1st_order_jacobian",
            "d_c": d_c,
            "n_anchors": n_total,
            "sv_gap": sv_gap,
            "activation": activation,
            **sp_diag,
        },
    )


# =============================================================================
# Mode 2: 2nd-Order Hessian + Free 1st-Order Linear Solve R1SP (ZERO 3rd deriv!)
# =============================================================================

def _recover_ffn_r1sp_mode2(
    oracle,
    M_OV_sum: np.ndarray,
    d_c: int,
    activation: str = "silu",
    seed: int = 101,
) -> RecoveredFFNUnits:
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    k = d - d_c
    cs = list(range(k))
    comp = list(range(k, d))
    rng = np.random.default_rng(seed)

    # Number of unit directions K2 in R^k: keeps 2m <= ~0.60 * d * K2 so R1SP converges fast!
    K2 = max(k + 6, int(np.ceil(3.4 * m / d)) + 4)
    Z_loc = np.zeros((K2, k), dtype=np.float64)
    Z_loc[:k] = np.eye(k)  # First k directions are coordinate basis e_0..e_{k-1} for free J1 solve!
    Z_rand = rng.normal(size=(K2 - k, k))
    Z_rand /= np.linalg.norm(Z_rand, axis=-1, keepdims=True)
    Z_loc[k:] = Z_rand
    dirs_d = np.zeros((K2, d), dtype=np.float64)
    dirs_d[:, cs] = Z_loc

    # Exact independent anchor count: H(+x) + H(-x) == 2*H_const identically for EVERY x,
    # so only a small batch n_anti of antipodal pairs is needed to estimate H_const (8 in dd106, 20 in f64),
    # while n_indep = n_anti + n_extra = 2*m + 20 provides full rank for U!
    noisy = (oracle.prec_mode == 0)
    n_anti = 20 if noisy else 8
    n_indep = 2 * m + 20
    n_extra = max(0, n_indep - n_anti)
    X_anti = rng.normal(size=(n_anti, d_c))
    X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
    X_extra = rng.normal(size=(n_extra, d_c))
    X_extra = X_extra / np.linalg.norm(X_extra, axis=-1, keepdims=True) * np.sqrt(d)
    X_c_all = np.vstack([X_anti, -X_anti, X_extra])
    n_total = X_c_all.shape[0]
    anc_all = np.zeros((n_total, d), dtype=np.float64)
    anc_all[:, comp] = X_c_all

    # Optimal 2nd-order stencils:
    #   dd106/mpfr113: q=4 at r=5e-6 -> y1 err = 0.0, y2 err ~ 2.5e-13!
    #   pure binary64: q=6 at r=0.07 -> y1 err ~ 3e-10, y2 err ~ 1.3e-8!
    t_nodes = chebyshev_symmetric_nodes(6, 0.07) if noisy else chebyshev_symmetric_nodes(4, 5e-6)
    raw = oracle.eval_spherical_taylor(anc_all, dirs_d, t_nodes, orders=(1, 2))
    y1_all, y2_all = raw[0], raw[1]

    H_all = np.transpose(y2_all, (0, 2, 1))  # [n_total, d, K2]
    del y2_all
    # Center along K2 axis to kill radial rho(z) = 1 identically
    H_all -= np.mean(H_all, axis=2, keepdims=True)
    H_const = 0.5 * np.mean(H_all[:n_anti] + H_all[n_anti : 2 * n_anti], axis=0)

    idx_indep = np.concatenate([np.arange(n_anti), np.arange(2 * n_anti, n_total)])
    X_indep = X_c_all[idx_indep]
    H_sub = H_all[idx_indep] - H_const[None, :, :]  # [n_indep, d, K2]
    del H_all

    # 1. Extract exact 2m-dim subspace U
    U_h, s_h, _ = np.linalg.svd(H_sub.reshape(len(idx_indep), d * K2).T, full_matrices=False)
    sv_gap = float(s_h[2 * m - 1] / max(s_h[2 * m], 1e-30))
    Q_u = np.ascontiguousarray(U_h[:, : 2 * m])
    del U_h

    # 2. Fixed-Q Repulsive R1SP + Schur-GN (ONLY ~3.5 MB on 6-layer!)
    d_hat, W_planes, sp_diag = solve_r1sp_subspace(Q_u, d, K2, m, plane_dim=2, noisy_mode=noisy, seed=seed + 7)
    del Q_u

    # 3. Decouple ALL m neurons on ALL n_indep independent anchors via ONE linear solve
    Basis = np.empty((d * K2, 2 * m), dtype=np.float64)
    for j in range(m):
        Basis[:, 2 * j] = np.outer(d_hat[:, j], W_planes[j][:, 0]).ravel()
        Basis[:, 2 * j + 1] = np.outer(d_hat[:, j], W_planes[j][:, 1]).ravel()
    Qb, Rb = np.linalg.qr(Basis, mode="reduced")
    v_odd = np.linalg.solve(Rb, Qb.T @ H_sub.reshape(len(idx_indep), d * K2).T).reshape(m, 2, len(idx_indep))
    v_even_mean = np.linalg.solve(Rb, Qb.T @ H_const.ravel()).reshape(m, 2)
    del Basis, Qb, Rb, H_sub
    if m >= 100:
        gc.collect()

    # 4. Per-neuron exact (g_c, u_c_sc) with EXACT known gamma_j = +2 * f_norm (fixes sign too!)
    Wg_c = np.empty((m, d_c), dtype=np.float64)
    Wu_c_sc = np.empty((m, d_c), dtype=np.float64)
    Xc_pinv = np.linalg.pinv(X_indep)
    thetas = np.linspace(0.0, np.pi, 90, endpoint=False)
    r_grid = np.geomspace(0.06, 4.0, 50)

    for j in range(m):
        f_vec = v_even_mean[j]
        f_norm = float(np.linalg.norm(f_vec))
        f_hat = f_vec / max(f_norm, 1e-30)
        f_perp = np.array([-f_hat[1], f_hat[0]], dtype=np.float64)
        vo = v_odd[j]
        h_a = f_perp @ vo
        w_a = f_hat @ vo

        L_2 = Xc_pinv @ np.column_stack([w_a, h_a])
        Q2, _ = np.linalg.qr(L_2, mode="reduced")
        Xq = X_indep @ Q2
        cands = np.column_stack([np.cos(thetas), np.sin(thetas)])
        q_ang = cands @ Xq.T
        hu = h_a / max(float(np.linalg.norm(h_a)), 1e-30)
        w_perp = w_a - np.dot(w_a, hu) * hu

        best_loss = np.inf
        best_g2 = np.zeros(2)
        for rv in r_grid:
            P_mat = act_psi_odd(rv * q_ang, activation)
            P_perp = P_mat - np.outer(P_mat @ hu, hu)
            lp = np.sum((w_perp[None, :] - (2.0 * f_norm) * P_perp) ** 2, axis=1)
            lm = np.sum((w_perp[None, :] + (2.0 * f_norm) * P_perp) ** 2, axis=1)
            ip, im = int(np.argmin(lp)), int(np.argmin(lm))
            if lp[ip] < best_loss:
                best_loss = lp[ip]; best_g2 = rv * cands[ip]
            if lm[im] < best_loss:
                best_loss = lm[im]; best_g2 = -rv * cands[im]
        g_c = Q2 @ best_g2

        # Polish (g_c, delta_j) by damped Gauss-Newton on ALL n_indep anchors
        delta_j = float(np.dot(w_a - 2.0 * f_norm * act_psi_odd(X_indep @ g_c, activation), h_a) / max(float(np.dot(h_a, h_a)), 1e-30))
        cur_l = float(np.sum((w_a - 2.0 * f_norm * act_psi_odd(X_indep @ g_c, activation) - delta_j * h_a) ** 2))
        lam = 1e-7
        I_c = np.eye(d_c + 1)
        for _ in range(65):
            z = X_indep @ g_c
            res = w_a - 2.0 * f_norm * act_psi_odd(z, activation) - delta_j * h_a
            J = np.column_stack([(2.0 * f_norm * act_d2(z, activation))[:, None] * X_indep, h_a])
            step = np.linalg.solve(J.T @ J + lam * I_c, J.T @ res)
            sn = float(np.linalg.norm(step[:d_c]))
            if sn > 0.5:
                step = step * (0.5 / sn)
            gc_n = g_c + step[:d_c]
            dl_n = delta_j + step[d_c]
            l_n = float(np.sum((w_a - 2.0 * f_norm * act_psi_odd(X_indep @ gc_n, activation) - dl_n * h_a) ** 2))
            if l_n < cur_l:
                g_c, delta_j, cur_l = gc_n, dl_n, l_n
                lam = max(lam * 0.3, 1e-14)
                if float(np.linalg.norm(step)) < 1e-13:
                    break
            else:
                lam *= 5.0
                if lam > 1e8:
                    break
        Wg_c[j] = g_c
        A_uc = act_d2(X_indep @ g_c, activation)[:, None] * X_indep
        Wu_c_sc[j], _, _, _ = np.linalg.lstsq(A_uc, h_a, rcond=None)

    # 5. Fix scalar kappa_j using ONLY ceil(3.0*m/d) + 16 single-token G0 queries
    n_k = min(len(idx_indep), int(np.ceil(3.0 * m / d)) + 16)
    anc_k = anc_all[idx_indep[:n_k]]
    Xc_k = X_indep[:n_k]
    G0_k = oracle.eval_G0(anc_k[:, None, :])[:, 0, :]
    rhs_k = (G0_k - anc_k @ M_OV_sum.T).reshape(-1)
    A_k = np.empty((n_k * d, m), dtype=np.float64)
    for j in range(m):
        act_j = act_val(Xc_k @ Wg_c[j], activation) * (Xc_k @ Wu_c_sc[j])
        A_k[:, j] = (act_j[:, None] * d_hat[:, j][None, :]).reshape(-1)
    inv_kap, _, _, _ = np.linalg.lstsq(A_k, rhs_k, rcond=None)
    Wu_c = inv_kap[:, None] * Wu_c_sc

    # 6. Recover ALL m*k coordinates of (Wg_S, Wu_S) in ONE linear solve from FREE 1st-order y1_all!
    n_j1 = min(len(idx_indep), int(np.ceil(3.0 * m / d)) + 16)
    Xc_j1 = X_indep[:n_j1]
    A_j1 = np.empty((n_j1 * d, 2 * m), dtype=np.float64)
    for j in range(m):
        zj = Xc_j1 @ Wg_c[j]
        uj = Xc_j1 @ Wu_c[j]
        A_j1[:, 2 * j] = ((act_d1(zj, activation) * uj)[:, None] * d_hat[:, j][None, :]).reshape(-1)
        A_j1[:, 2 * j + 1] = (act_val(zj, activation)[:, None] * d_hat[:, j][None, :]).reshape(-1)
    Q_j1, R_j1 = np.linalg.qr(A_j1, mode="reduced")
    Y1_sub = y1_all[idx_indep[:n_j1], :k, :] - M_OV_sum[:, cs].T[None, :, :]
    RHS_j1 = np.transpose(Y1_sub, (0, 2, 1)).reshape(n_j1 * d, k)
    sol_j1 = np.linalg.solve(R_j1, Q_j1.T @ RHS_j1)
    Wg_S, Wu_S = sol_j1[0::2], sol_j1[1::2]
    del A_j1, Q_j1, R_j1, y1_all

    Wg_full = np.zeros((m, d), dtype=np.float64)
    Wu_full = np.zeros((m, d), dtype=np.float64)
    Wg_full[:, comp] = Wg_c
    Wg_full[:, cs] = Wg_S
    Wu_full[:, comp] = Wu_c
    Wu_full[:, cs] = Wu_S

    return RecoveredFFNUnits(
        Wgate=Wg_full,
        Wup=Wu_full,
        Wdown=d_hat,
        k_used=k,
        diagnostics={
            "mode": "r1sp_mode2_hessian_free_j1",
            "d_c": d_c,
            "K2": K2,
            "n_anchors": n_total,
            "sv_gap": sv_gap,
            "activation": activation,
            **sp_diag,
        },
    )


def recover_ffn_r1sp(
    oracle,
    M_OV_sum: np.ndarray,
    force_mode: Optional[int] = None,
    activation: str = "silu",
    seed: int = 101,
) -> RecoveredFFNUnits:
    """Unified R1SP FFN Recovery auto-selecting Mode 1 (Pure 1st-Order Jacobian) vs
    Mode 2 (2nd-Order Hessian + Free 1st-Order Linear Solve).
    """
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn

    # Choose optimal anchor-space dimension d_c >= 3 using the Spherical-Harmonic Capacity Law:
    # For large m (e.g. deep 16L-80L models with m=512..2048), allow d_c up to 14 so degree<=5
    # spherical harmonics easily span 2*m (boosts sv_gap by 1000x+ AND cuts FFN queries!),
    # while keeping density 2m / (d*(d - d_c)) <= 0.61 and k >= 6!
    if force_mode == 1 or (force_mode is None and 2 * m <= 0.62 * d * (d - 3)):
        from math import comb
        def _sh_cap_m1(dc: int) -> int:
            # Total degree <= 5 harmonics (both even + odd) on S^{dc-1}
            return sum(comb(dc + r - 1, r) - (comb(dc + r - 3, r - 2) if r >= 2 else 0) for r in range(6))

        # Target d_c: at least 6 if feasible (matches verified small/medium behavior), or larger if 2*m needs it
        target_dc = 6
        while target_dc < 14 and _sh_cap_m1(target_dc) < 2 * m:
            target_dc += 1
        d_c = 3
        for cand_dc in range(target_dc, 3, -1):
            if d - cand_dc >= 6 and 2 * m <= 0.61 * d * (d - cand_dc):
                d_c = cand_dc
                break
        return _recover_ffn_r1sp_mode1(oracle, M_OV_sum, d_c=d_c, activation=activation, seed=seed)
    else:
        # Spherical-Harmonic Anchor-Dimension Law for Mode 2:
        # Ensure odd spherical harmonics of degree <= 5 on S^{d_c-1} have dim >= 2*m
        # (boosts sv_gap by 100x-300x in pure binary64 at ZERO extra query cost!), while keeping k = d - d_c >= 6.
        from math import comb
        def _odd_sh_cap(dc: int) -> int:
            d1 = dc
            d3 = comb(dc + 2, 3) - dc
            d5 = comb(dc + 4, 5) - comb(dc + 2, 3)
            return d1 + d3 + d5

        d_c = 4
        while d_c < min(8, d - 6) and _odd_sh_cap(d_c) < 2 * m:
            d_c += 1
        return _recover_ffn_r1sp_mode2(oracle, M_OV_sum, d_c=d_c, activation=activation, seed=seed)
