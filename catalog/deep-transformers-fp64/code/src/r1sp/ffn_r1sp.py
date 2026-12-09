"""R1SP Dual-Mode Stage 1 FFN Extractor (SwiGLU / SiLU AND GeGLU / GELU) + Stage 1.5 G0-GN-CG.

Completely eliminates Lin et al.'s 3rd-order spherical cubic, degree 3->4 polynomial
prolongation (D_4(k) SVD), and coordinate-subset stitching:

  - Mode 1 (Mean-Centered 1st-Order Jacobian R1SP + Sub-Probe Column Completion):
      Selected automatically when 2*m <= 0.62 * d * (d - 3) (covers ALL realistic LLM widths
      and normal-architecture deep models!). Uses ONLY 1st-order derivatives (2 pts/dir in
      dd106/mpfr113, 4-pt symmetric Chebyshev stencil in pure binary64), mean-centered subspace
      extraction (immune to Stage 2 M_OV_sum error), quadratic-capacity anchor subspaces, and
      one-shot mean-centered Hadamard-Gram column completion for any unprobed coordinates.

  - Mode 2 (2nd-Order Hessian + M_OV-Immune Free 1st-Order Hadamard-Gram R1SP):
      Selected automatically for ultra-narrow deep models where 2*m > 0.62 * d * (d - 3)
      (e.g., normal-architecture continuation (L, 20, 2, 10, 40) for L = 6..12). Uses optimal
      2nd-order stencils (q=4, r=5e-6 in dd106; q=8, r=0.22 in pure binary64), dynamic anchor
      dimension d_c respecting BOTH odd spherical-harmonic and centered quadratic capacities,
      M_OV-immune even-part G0 scaling, and M_OV-immune mean-centered all-anchor Hadamard J1 solve.

  - Stage 1.5 (Layer-Order-Invariant 1-Token G0 Matrix-Free Damped Gauss-Newton-CG):
      Refines (Wgate, Wup, Wdown, M_lin) jointly on 1-token G0(x) BEFORE Stage 3 ordering
      whenever raw Stage 1 residual warrants it (e.g., pure binary64 Mode 2), driving FFN
      errors from ~1e-3..1e-2 down to ~1e-9..1e-7 in pure binary64 with exact query accounting!

  - Parity-General Activation Support:
      Both SiLU (phi(z) = z/2 + (z/2)*tanh(z/2)) and GELU (phi(z) = z/2 + (z/2)*erf(z/sqrt(2)))
      satisfy the exact odd-linear + even-nonlinear decomposition phi(z) - phi(-z) = z and
      phi'(z) + phi'(-z) = 1, so Mode 1, Mode 2, and Stage 1.5 support SwiGLU and GeGLU identically.
"""

from __future__ import annotations

import gc
from math import comb
import time
from typing import List, Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve as scipy_solve
from scipy.special import erf, erfc

from ..baseline.ffn import RecoveredFFNUnits
from ..model import gelu as _model_gelu
from ..oracle import chebyshev_symmetric_nodes, uniform_symmetric_nodes
from .subspace_pursuit import compute_r1sp_basis, solve_r1sp_subspace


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
        return _model_gelu(z)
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
        return 0.5 * erfc(-z / np.sqrt(2.0)) + z * inv_s2pi * np.exp(-0.5 * z * z)
    raise ValueError(f"Unsupported activation: {activation}")


def act_psi_odd(z: np.ndarray, activation: str = "silu") -> np.ndarray:
    """Exact odd part of first derivative: psi(z) = phi'(z) - 0.5 (smooth odd function)."""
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
# Stage 1.5: Layer-Order-Invariant 1-Token G0 Matrix-Free Damped Gauss-Newton-CG
# =============================================================================

def polish_ffn_g0_gn_cg(
    oracle,
    ffn: RecoveredFFNUnits,
    M_OV_sum: np.ndarray,
    activation: str = "silu",
    max_gn: int = 25,
    cg_iters: int = 140,
    seed: int = 151,
) -> RecoveredFFNUnits:
    """Exact Matrix-Free Damped Gauss-Newton-CG on Layer-Order-Invariant 1-token G0(x).

    Because the asymptotic 1-token response
        G0(x) = M_OV_sum @ x + sum_{j=1}^m d_j * phi(g_j^T x) * (u_j^T x)
    is strictly invariant to layer ordering, we can jointly refine (Wgate, Wup, Wdown, M_lin)
    BEFORE Stage 3 ordering using pure 1-token G0 queries! This breaks error amplification
    from 2nd-order finite differences (Mode 2 in binary64) and ensures exact Stage 3 ordering.
    """
    t0 = time.perf_counter()
    cfg = oracle.config
    d, m = cfg.d, cfg.total_ffn
    rng = np.random.default_rng(seed)

    # 3*m*d + d^2 unknowns; each 1-token G0 sample gives d equations (~5x overdetermined)
    N_g0 = 15 * m + 5 * d
    X = rng.normal(size=(N_g0, d))
    X = X / np.linalg.norm(X, axis=-1, keepdims=True) * np.sqrt(d)
    q0 = oracle.query_count
    G0 = oracle.eval_G0(X[:, None, :])[:, 0, :]
    n_q = oracle.query_count - q0

    sz = m * d
    Wg = ffn.Wgate.copy()
    Wu = ffn.Wup.copy()
    Wd = ffn.Wdown.copy()
    Ml = M_OV_sum.copy()

    def _pack(wg, wu, wd, ml):
        return np.concatenate([wg.ravel(), wu.ravel(), wd.ravel(), ml.ravel()])

    def _unpack(th):
        return (
            th[:sz].reshape(m, d),
            th[sz : 2 * sz].reshape(m, d),
            th[2 * sz : 3 * sz].reshape(d, m),
            th[3 * sz :].reshape(d, d),
        )

    def _fwd_cache(wg, wu, wd, ml):
        ag = X @ wg.T
        au = X @ wu.T
        ph = act_val(ag, activation)
        dph = act_d1(ag, activation)
        h = ph * au
        pred = h @ wd.T + X @ ml.T
        res = pred - G0
        return res, (ag, au, ph, dph, h, wg, wu, wd)

    def _jvp(dth, cache):
        ag, au, ph, dph, h, wg, wu, wd = cache
        dwg, dwu, dwd, dml = _unpack(dth)
        dag = X @ dwg.T
        dau = X @ dwu.T
        dh = (dph * dag) * au + ph * dau
        return dh @ wd.T + h @ dwd.T + X @ dml.T

    def _vjp(dR, cache):
        ag, au, ph, dph, h, wg, wu, wd = cache
        gWd = dR.T @ h
        gMl = dR.T @ X
        dh = dR @ wd
        gWg = (dh * au * dph).T @ X
        gWu = (dh * ph).T @ X
        return _pack(gWg, gWu, gWd, gMl)

    th = _pack(Wg, Wu, Wd, Ml)
    res, cache = _fwd_cache(Wg, Wu, Wd, Ml)
    loss = 0.5 * float(np.sum(res * res))
    rmse0 = float(np.sqrt(2.0 * loss / G0.size))
    max_r0 = float(np.max(np.abs(res)))
    lam = max(1e-6 * loss / G0.size, 1e-10)
    P = th.size
    gn_iters_used = 0
    total_cg_iters = 0

    for it in range(max_gn):
        max_r = float(np.max(np.abs(res)))
        if max_r < 5e-10:
            break
        gn_iters_used = it + 1
        g = -_vjp(res, cache)
        gn = float(np.linalg.norm(g))
        if gn < 1e-15:
            break
        cg_tol = min(1e-4, max(1e-7, 1e-3 * max_r)) * gn
        delta = np.zeros(P, dtype=np.float64)
        r_cg = g.copy()
        p_cg = r_cg.copy()
        rs_old = float(np.dot(r_cg, r_cg))
        for _ in range(cg_iters):
            total_cg_iters += 1
            Jp = _jvp(p_cg, cache)
            Ap = _vjp(Jp, cache) + lam * p_cg
            pAp = float(np.dot(p_cg, Ap))
            if pAp <= 1e-30:
                break
            a = rs_old / pAp
            delta += a * p_cg
            r_cg -= a * Ap
            rs_new = float(np.dot(r_cg, r_cg))
            if np.sqrt(rs_new) < cg_tol:
                break
            p_cg = r_cg + (rs_new / rs_old) * p_cg
            rs_old = rs_new

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            th_c = th + alpha * delta
            wg_c, wu_c, wd_c, ml_c = _unpack(th_c)
            res_c, cache_c = _fwd_cache(wg_c, wu_c, wd_c, ml_c)
            loss_c = 0.5 * float(np.sum(res_c * res_c))
            if loss_c < loss:
                th, res, cache, loss = th_c, res_c, cache_c, loss_c
                lam = max(lam * 0.2, 1e-14)
                accepted = True
                break
        if not accepted:
            lam *= 10.0
            if lam > 1e6:
                break

    Wg_f, Wu_f, Wd_f, Ml_f = _unpack(th)
    dn = np.linalg.norm(Wd_f, axis=0)
    dn = np.where(dn > 1e-12, dn, 1.0)
    Wd_f /= dn[None, :]
    Wu_f *= dn[:, None]
    rmse1_joint = float(np.sqrt(2.0 * loss / G0.size))
    max_r1_joint = float(np.max(np.abs(res)))
    # Evaluate residual of the ACTUAL RETURNED FFN weights paired with the fixed supplied M_OV_sum!
    res_fixed = (act_val(X @ Wg_f.T, activation) * (X @ Wu_f.T)) @ Wd_f.T + X @ M_OV_sum.T - G0
    rmse1_fixed = float(np.sqrt(np.mean(res_fixed * res_fixed)))
    max_r1_fixed = float(np.max(np.abs(res_fixed)))
    ml_rel_drift = float(np.linalg.norm(Ml_f - M_OV_sum) / max(float(np.linalg.norm(M_OV_sum)), 1e-30))

    new_diag = dict(ffn.diagnostics)
    new_diag.update(
        {
            "s15_triggered": True,
            "s15_g0_q": int(n_q),
            "s15_rmse0": rmse0,
            "s15_rmse1": rmse1_fixed,
            "s15_max_r0": max_r0,
            "s15_max_r1": max_r1_fixed,
            "s15_rmse1_joint": rmse1_joint,
            "s15_max_r1_joint": max_r1_joint,
            "s15_ml_rel_drift": ml_rel_drift,
            "s15_gn_iters": gn_iters_used,
            "s15_cg_iters": total_cg_iters,
            "s15_time_s": round(time.perf_counter() - t0, 3),
        }
    )
    return RecoveredFFNUnits(
        Wgate=Wg_f,
        Wup=Wu_f,
        Wdown=Wd_f,
        k_used=ffn.k_used,
        diagnostics=new_diag,
    )


def _eval_g0_even_rel_residual(
    oracle,
    ffn: RecoveredFFNUnits,
    M_OV_sum: Optional[np.ndarray] = None,
    activation: str = "silu",
    n_pairs: int = 32,
    seed: int = 999,
) -> float:
    """Pure black-box check of Stage 1 FFN accuracy via BOTH even and odd parts of 1-token G0(x).

    Even part 0.5*(G0(x)+G0(-x)) is M_OV-independent; when M_OV_sum is supplied, we also
    check full G0(x) - M_OV_sum @ x so gate/up swaps or odd-part errors are always caught.
    """
    d = oracle.config.d
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_pairs, d))
    X = X / np.linalg.norm(X, axis=-1, keepdims=True) * np.sqrt(d)
    G0_p = oracle.eval_G0(X[:, None, :])[:, 0, :]
    G0_m = oracle.eval_G0((-X)[:, None, :])[:, 0, :]
    ev_true = 0.5 * (G0_p + G0_m)
    ev_pred = (0.5 * (X @ ffn.Wgate.T) * (X @ ffn.Wup.T)) @ ffn.Wdown.T
    ev_rel = float(np.linalg.norm(ev_pred - ev_true) / max(float(np.linalg.norm(ev_true)), 1e-30))
    if M_OV_sum is None:
        return ev_rel
    full_pred = (act_val(X @ ffn.Wgate.T, activation) * (X @ ffn.Wup.T)) @ ffn.Wdown.T + X @ M_OV_sum.T
    full_rel = float(np.linalg.norm(full_pred - G0_p) / max(float(np.linalg.norm(G0_p)), 1e-30))
    return max(ev_rel, full_rel)


# =============================================================================
# Mode 1: Mean-Centered 1st-Order Jacobian R1SP (+ Pure-f64 Sub-Probe Completion)
# =============================================================================

def _decouple_mode1_neurons(
    v_all: np.ndarray,
    X_c_all: np.ndarray,
    W_planes: List[np.ndarray],
    n_anti: int,
    activation: str = "silu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recover (Wg_c, Wu_c_sc, Wg_T1_sc, Wu_T1) from 2D plane coefficients v_all [m, 2, n_total]."""
    m, _, n_total = v_all.shape
    d_c = X_c_all.shape[1]
    k_probe = W_planes[0].shape[0]

    v_pos = v_all[:, :, :n_anti]
    v_neg = v_all[:, :, n_anti : 2 * n_anti]
    v_ev = 0.5 * (v_pos + v_neg)
    v_od = 0.5 * (v_pos - v_neg)

    X_anti = X_c_all[:n_anti]
    Xc_anti_pinv = np.linalg.pinv(X_anti)
    thetas = np.linspace(0.0, np.pi, 120, endpoint=False)
    r_grid = np.geomspace(0.05, 6.0, 58)

    # Cap per-neuron GN anchors to 384 when n_total >> 2*d_c+3 (still >= 3x overdetermined!)
    n_gn = min(n_total, max(2 * n_anti, 384))
    X_gn = X_c_all[:n_gn]
    I_p = np.eye(2 * d_c + 3, dtype=np.float64)
    I_7 = np.eye(7, dtype=np.float64)

    Wg_c = np.empty((m, d_c), dtype=np.float64)
    Wu_c_sc = np.empty((m, d_c), dtype=np.float64)
    Wg_T1_sc = np.empty((m, k_probe), dtype=np.float64)
    Wu_T1 = np.empty((m, k_probe), dtype=np.float64)

    c_th = np.cos(thetas)
    s_th = np.sin(thetas)
    gh_all = np.column_stack([c_th, s_th])
    nh_all = np.column_stack([-s_th, c_th])

    for j in range(m):
        Lj = v_od[j] @ Xc_anti_pinv.T  # [2, d_c]
        _, _, Vt_l = np.linalg.svd(Lj, full_matrices=False)
        Q2 = Vt_l[:2, :].T             # [d_c, 2]
        Xq = X_anti @ Q2               # [n_anti, 2]
        L2 = Lj @ Q2                   # [2, 2]

        g2_raw = nh_all @ L2.T
        ng2 = np.linalg.norm(g2_raw, axis=1)
        valid_th = ng2 >= 1e-12
        g2_hat_all = np.zeros_like(g2_raw)
        g2_hat_all[valid_th] = g2_raw[valid_th] / ng2[valid_th, None]
        g2_perp_all = np.column_stack([-g2_hat_all[:, 1], g2_hat_all[:, 0]])
        L2_gh = gh_all @ L2.T
        C0_all = np.sum(g2_perp_all * L2_gh, axis=1)
        qa_all = gh_all @ Xq.T
        y_obs_all = g2_perp_all @ v_ev[j]

        best_loss = np.inf
        best_th, best_rg, best_sgn = 0.0, 1.0, 1.0
        for rv in r_grid:
            ev_mat = act_even(rv * qa_all, activation)
            pred_mat = (2.0 * C0_all / rv)[:, None] * ev_mat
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
        g2_raw_1 = L2 @ nh
        g2_hat = g2_raw_1 / max(float(np.linalg.norm(g2_raw_1)), 1e-30)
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

        vj_gn = v_all[j, :, :n_gn]
        gt_init = 0.0
        do_full_gn = True
        full_steps = 65

        if d_c > 20:
            # Fast exact 7-param GN inside the 2D subspace Q2 = span(g_c, u_c)
            X_gn2 = X_gn @ Q2
            gc2_0 = Q2.T @ g_c
            uc2_0 = Q2.T @ uc_vec

            def _res_jac2(p7):
                gc2_ = p7[:2]
                uc2_ = p7[2:4]
                gt_ = p7[4]
                u2_ = p7[5:]
                g2_ = g2_hat + gt_ * g2_perp
                z = X_gn2 @ gc2_
                ux = X_gn2 @ uc2_
                d1 = act_d1(z, activation)
                d2 = act_d2(z, activation)
                ph = act_val(z, activation)
                pred = np.outer(g2_, d1 * ux) + np.outer(u2_, ph)
                res = (pred - vj_gn).ravel()
                J = np.empty((2 * n_gn, 7), dtype=np.float64)
                J[:n_gn, :2] = (g2_[0] * d2 * ux + u2_[0] * d1)[:, None] * X_gn2
                J[n_gn:, :2] = (g2_[1] * d2 * ux + u2_[1] * d1)[:, None] * X_gn2
                J[:n_gn, 2:4] = (g2_[0] * d1)[:, None] * X_gn2
                J[n_gn:, 2:4] = (g2_[1] * d1)[:, None] * X_gn2
                J[:n_gn, 4] = g2_perp[0] * d1 * ux
                J[n_gn:, 4] = g2_perp[1] * d1 * ux
                J[:n_gn, 5] = ph
                J[n_gn:, 5] = 0.0
                J[:n_gn, 6] = 0.0
                J[n_gn:, 6] = ph
                return res, J

            p7 = np.concatenate([gc2_0, uc2_0, [0.0], u2_vec])
            r0, J0 = _res_jac2(p7)
            cur_l = float(np.dot(r0, r0))
            lam = 1e-7
            for _ in range(40):
                step = np.linalg.solve(J0.T @ J0 + lam * I_7, -J0.T @ r0)
                sn = float(np.linalg.norm(step))
                if sn > 0.5:
                    step = step * (0.5 / sn)
                p_new = p7 + step
                r_new, J_new = _res_jac2(p_new)
                l_new = float(np.dot(r_new, r_new))
                if l_new < cur_l:
                    p7, r0, J0, cur_l = p_new, r_new, J_new, l_new
                    lam = max(lam * 0.3, 1e-14)
                    if sn < 1e-13:
                        break
                else:
                    lam *= 5.0
                    if lam > 1e8:
                        break
            g_c = Q2 @ p7[:2]
            uc_vec = Q2 @ p7[2:4]
            gt_init = float(p7[4])
            u2_vec = p7[5:]
            rel_rms = np.sqrt(cur_l / max(float(np.sum(vj_gn * vj_gn)), 1e-30))
            # If Q2-projected GN already reached < 1e-9 relative error and m is huge, skip full-d_c GN
            if rel_rms < 1e-9 and m > 1024:
                do_full_gn = False
            else:
                full_steps = 12

        if do_full_gn:
            def _res_jac(p_vec):
                gc_ = p_vec[:d_c]
                uc_ = p_vec[d_c : 2 * d_c]
                gt_ = p_vec[2 * d_c]
                u2_ = p_vec[2 * d_c + 1 :]
                g2_ = g2_hat + gt_ * g2_perp
                z = X_gn @ gc_
                ux = X_gn @ uc_
                d1 = act_d1(z, activation)
                d2 = act_d2(z, activation)
                ph = act_val(z, activation)
                pred = np.outer(g2_, d1 * ux) + np.outer(u2_, ph)
                res = (pred - vj_gn).ravel()
                J = np.empty((2 * n_gn, 2 * d_c + 3), dtype=np.float64)
                J[:n_gn, :d_c] = (g2_[0] * d2 * ux + u2_[0] * d1)[:, None] * X_gn
                J[n_gn:, :d_c] = (g2_[1] * d2 * ux + u2_[1] * d1)[:, None] * X_gn
                J[:n_gn, d_c : 2 * d_c] = (g2_[0] * d1)[:, None] * X_gn
                J[n_gn:, d_c : 2 * d_c] = (g2_[1] * d1)[:, None] * X_gn
                J[:n_gn, 2 * d_c] = g2_perp[0] * d1 * ux
                J[n_gn:, 2 * d_c] = g2_perp[1] * d1 * ux
                J[:n_gn, 2 * d_c + 1] = ph
                J[n_gn:, 2 * d_c + 1] = 0.0
                J[:n_gn, 2 * d_c + 2] = 0.0
                J[n_gn:, 2 * d_c + 2] = ph
                return res, J

            p_vec = np.concatenate([g_c, uc_vec, [gt_init], u2_vec])
            r0, J0 = _res_jac(p_vec)
            cur_l = float(np.dot(r0, r0))
            lam = 1e-7
            for _ in range(full_steps):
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
        else:
            g2_vec = g2_hat + gt_init * g2_perp

        Wg_c[j] = g_c
        Wu_c_sc[j] = uc_vec
        Wg_T1_sc[j] = W_planes[j] @ g2_vec
        Wu_T1[j] = W_planes[j] @ u2_vec

    return Wg_c, Wu_c_sc, Wg_T1_sc, Wu_T1


def _recover_ffn_r1sp_mode1(
    oracle,
    M_OV_sum: np.ndarray,
    d_c: int,
    k_probe: Optional[int] = None,
    activation: str = "silu",
    seed: int = 101,
) -> RecoveredFFNUnits:
    t0 = time.perf_counter()
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    k_full = d - d_c
    if k_probe is None or k_probe >= k_full:
        k_probe = k_full
    t1_idx = np.arange(0, k_probe, dtype=np.int64)
    t2_idx = np.arange(k_probe, k_full, dtype=np.int64)
    s_idx = np.arange(k_full, d, dtype=np.int64)
    rng = np.random.default_rng(seed)

    dirs_t1 = np.zeros((k_probe, d), dtype=np.float64)
    dirs_t1[np.arange(k_probe), t1_idx] = 1.0

    macro_noise = bool(getattr(oracle, "fp32_quantize", False)) or (float(getattr(oracle, "noise_std", 0.0)) >= 1e-10)
    noisy = (oracle.prec_mode == 0)

    # Half-Antipodal Rank Law: n_anti >= 2*d_c + 12 keeps pinv(X_anti) well-conditioned (cond < 6)
    n_anti = min(m + 8, max(24 if macro_noise else 18, 2 * d_c + 12))
    n_extra = max(0, 2 * m - d_c + 24 - n_anti)
    if macro_noise:
        n_extra = max(n_extra, 7 * m)
    n_total = 2 * n_anti + n_extra

    X_anti = rng.normal(size=(n_anti, d_c))
    X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
    X_extra = rng.normal(size=(n_extra, d_c))
    X_extra = X_extra / np.linalg.norm(X_extra, axis=-1, keepdims=True) * np.sqrt(d)
    X_c_all = np.vstack([X_anti, -X_anti, X_extra])  # [n_total, d_c]
    anc_all = np.zeros((n_total, d), dtype=np.float64)
    anc_all[:, s_idx] = X_c_all

    # Dimension-invariant spherical stencil (ZERO 2-pt/forward-diff shortcuts in pure f64!)
    if macro_noise:
        t_nodes = chebyshev_symmetric_nodes(4, 0.35 * max(1.0, np.sqrt(d / 20.0)))
    elif noisy:
        t_nodes = chebyshev_symmetric_nodes(4, 0.02 * np.sqrt(d))
    else:
        t_nodes = uniform_symmetric_nodes(2, 1e-6)
    # Chunked fill directly into J_clean (zero duplicate y1_all allocation for 32L-48L models!)
    J_clean = np.empty((n_total, d, k_probe), dtype=np.float64)
    M_ov_t1 = M_OV_sum[:, t1_idx][None, :, :]
    anc_blk = max(64, int((1024 * 1024 * 1024) // max(1, d * k_probe * 8)))
    for s0 in range(0, n_total, anc_blk):
        e0 = min(n_total, s0 + anc_blk)
        y1_blk = oracle.eval_spherical_taylor(anc_all[s0:e0], dirs_t1, t_nodes, orders=(1,))[0]
        J_clean[s0:e0] = np.transpose(y1_blk, (0, 2, 1)) - M_ov_t1
        del y1_blk

    # 1. Mean-Centered R1SP Subspace Extraction (in-place centering; 100% immune to M_OV_sum error!)
    Y_mat = J_clean.reshape(n_total, d * k_probe)
    Y_mean = np.mean(Y_mat, axis=0)
    Y_mat -= Y_mean[None, :]
    Q_T, sv_gap, _ = compute_r1sp_basis(Y_mat, 2 * m, return_transposed=True)

    # Project original uncentered Y_orig = Y_cent + 1 * Y_mean^T into Q coordinates right now
    # and free J_clean / Y_mat BEFORE pursuit so peak RAM stays minimal at 32L-48L!
    Z_proj = Q_T @ Y_mat.T
    Z_proj += (Q_T @ Y_mean)[:, None]
    del Y_mat, J_clean, Y_mean
    if m >= 512:
        gc.collect()

    # 2. Pure-f64 Batched Fixed-Q Repulsive R1SP + Batched Schur-GN (with exact C_cov!)
    d_hat, W_planes, sp_diag = solve_r1sp_subspace(
        None, d, k_probe, m,
        plane_dim=2,
        noisy_mode=noisy,
        macro_noise=macro_noise,
        seed=seed + 7,
        return_c_cov=True,
        B_flat_in=Q_T,
    )
    del Q_T
    C_cov = sp_diag.pop("C_cov")

    # 3. Decouple ALL m neurons in Q_u coordinates via ONE in-place [2m, 2m] solve (ZERO d*k QR!)
    v_all = scipy_solve(
        C_cov, Z_proj, overwrite_a=True, overwrite_b=True, check_finite=False
    ).reshape(m, 2, n_total)
    del C_cov, Z_proj
    if m >= 512:
        gc.collect()

    # 4. Per-neuron exact closed-form initialization + 1-neuron GN
    Wg_c, Wu_c_sc, Wg_T1_sc, Wu_T1 = _decouple_mode1_neurons(
        v_all, X_c_all, W_planes, n_anti=n_anti, activation=activation
    )
    del v_all

    # 5. Fix scalar kappa_j per neuron using M_OV-immune even-part G0 whenever quadratic capacity holds
    quad_cap_dc = d * (d_c * (d_c + 1) // 2)
    use_even_kap = (quad_cap_dc >= int(1.4 * m) + 16) and (not macro_noise)
    if use_even_kap:
        n_kap = min(n_total, int(np.ceil(4.0 * m / d)) + 20)
        anc_k = anc_all[:n_kap]
        Xc_k = X_c_all[:n_kap]
        G0_kp = oracle.eval_G0(anc_k[:, None, :])[:, 0, :]
        G0_km = oracle.eval_G0((-anc_k)[:, None, :])[:, 0, :]
        rhs_ev = 0.5 * (G0_kp + G0_km)  # [n_kap, d]
        # Solve Hadamard normal equations (D^T D) * (P^T P) inv_kap = sum_a P_a * (D^T rhs_a)
        P_k = 0.5 * (Xc_k @ Wg_c.T) * (Xc_k @ Wu_c_sc.T)  # [n_kap, m]
        DtD = d_hat.T @ d_hat
        MtM_k = DtD * (P_k.T @ P_k)
        MtR_k = np.sum(P_k * (rhs_ev @ d_hat), axis=0)
        try:
            cf_k, lf_k = cho_factor(MtM_k + 1e-13 * float(np.mean(np.diag(MtM_k))) * np.eye(m), overwrite_a=True, check_finite=False)
            inv_kap = cho_solve((cf_k, lf_k), MtR_k, check_finite=False)
        except np.linalg.LinAlgError:
            inv_kap, _, _, _ = np.linalg.lstsq(MtM_k, MtR_k, rcond=None)
    else:
        n_kap = min(n_total, int(np.ceil(3.5 * m / d)) + 16)
        anc_k = anc_all[:n_kap]
        Xc_k = X_c_all[:n_kap]
        G0_k = oracle.eval_G0(anc_k[:, None, :])[:, 0, :]
        rhs_k = G0_k - anc_k @ M_OV_sum.T  # [n_kap, d]
        P_k = act_val(Xc_k @ Wg_c.T, activation) * (Xc_k @ Wu_c_sc.T)  # [n_kap, m]
        DtD = d_hat.T @ d_hat
        MtM_k = DtD * (P_k.T @ P_k)
        MtR_k = np.sum(P_k * (rhs_k @ d_hat), axis=0)
        try:
            cf_k, lf_k = cho_factor(MtM_k + 1e-13 * float(np.mean(np.diag(MtM_k))) * np.eye(m), overwrite_a=True, check_finite=False)
            inv_kap = cho_solve((cf_k, lf_k), MtR_k, check_finite=False)
        except np.linalg.LinAlgError:
            inv_kap, _, _, _ = np.linalg.lstsq(MtM_k, MtR_k, rcond=None)

    kap = 1.0 / inv_kap
    Wu_c = inv_kap[:, None] * Wu_c_sc

    Wg_full = np.zeros((m, d), dtype=np.float64)
    Wu_full = np.zeros((m, d), dtype=np.float64)
    Wg_full[:, s_idx] = Wg_c
    Wg_full[:, t1_idx] = kap[:, None] * Wg_T1_sc
    Wu_full[:, s_idx] = Wu_c
    Wu_full[:, t1_idx] = Wu_T1

    # 6. One-Shot Mean-Centered Hadamard-Gram Column Completion for unprobed T2 columns (if any)
    n_t2 = len(t2_idx)
    if n_t2 > 0:
        A_2 = int(np.ceil(3.0 * m / d)) + 20
        X_c2 = rng.normal(size=(A_2, d_c))
        X_c2 = X_c2 / np.linalg.norm(X_c2, axis=-1, keepdims=True) * np.sqrt(d)
        anc_2 = np.zeros((A_2, d), dtype=np.float64)
        anc_2[:, s_idx] = X_c2

        dirs_t2 = np.zeros((n_t2, d), dtype=np.float64)
        dirs_t2[np.arange(n_t2), t2_idx] = 1.0
        y1_t2 = oracle.eval_spherical_taylor(anc_2, dirs_t2, t_nodes, orders=(1,))[0]  # [A_2, n_t2, d]

        zg2 = X_c2 @ Wg_c.T
        zu2 = X_c2 @ Wu_c.T
        Ac = act_d1(zg2, activation) * zu2
        Bc = act_val(zg2, activation)
        # Mean-center along anchors so M_OV_sum[:, t2_idx] cancels IDENTICALLY!
        Ac_c = Ac - np.mean(Ac, axis=0, keepdims=True)
        Bc_c = Bc - np.mean(Bc, axis=0, keepdims=True)

        DtD = d_hat.T @ d_hat
        MtM = np.empty((2 * m, 2 * m), dtype=np.float64)
        MtM[:m, :m] = DtD * (Ac_c.T @ Ac_c)
        MtM[:m, m:] = DtD * (Ac_c.T @ Bc_c)
        MtM[m:, :m] = MtM[:m, m:].T
        MtM[m:, m:] = DtD * (Bc_c.T @ Bc_c)
        reg = 1e-13 * float(np.mean(np.diag(MtM)))
        MtM[np.arange(2 * m), np.arange(2 * m)] += reg

        Y2_raw = np.transpose(y1_t2, (0, 2, 1))  # [A_2, d, n_t2]
        Y2_cent = Y2_raw - np.mean(Y2_raw, axis=0, keepdims=True)
        # DR[a, j, c] = sum_i d_hat[i, j] * Y2_cent[a, i, c]
        DR = np.matmul(d_hat.T[None, :, :], Y2_cent)  # [A_2, m, n_t2]
        MtR = np.empty((2 * m, n_t2), dtype=np.float64)
        MtR[:m, :] = np.einsum("aj,ajc->jc", Ac_c, DR)
        MtR[m:, :] = np.einsum("aj,ajc->jc", Bc_c, DR)
        cf, lf = cho_factor(MtM, overwrite_a=True, check_finite=False)
        sol_t2 = cho_solve((cf, lf), MtR, check_finite=False)
        Wg_full[:, t2_idx] = sol_t2[:m, :]
        Wu_full[:, t2_idx] = sol_t2[m:, :]
        del MtM, DR, y1_t2

    return RecoveredFFNUnits(
        Wgate=Wg_full,
        Wup=Wu_full,
        Wdown=d_hat,
        k_used=k_probe,
        diagnostics={
            "mode": "r1sp_mode1_subprobe" if n_t2 > 0 else "r1sp_mode1_1st_order_jacobian",
            "d_c": d_c,
            "k_probe": k_probe,
            "n_t2": n_t2,
            "n_anchors": n_total,
            "use_even_kap": use_even_kap,
            "sv_gap": sv_gap,
            "activation": activation,
            "time_s": round(time.perf_counter() - t0, 3),
            **sp_diag,
        },
    )


# =============================================================================
# Mode 2: 2nd-Order Hessian + M_OV-Immune Free 1st-Order Hadamard-Gram R1SP
# =============================================================================

def _recover_ffn_r1sp_mode2(
    oracle,
    M_OV_sum: np.ndarray,
    d_c: int,
    activation: str = "silu",
    seed: int = 101,
) -> RecoveredFFNUnits:
    t0 = time.perf_counter()
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    k = d - d_c
    cs = list(range(k))
    comp = list(range(k, d))
    rng = np.random.default_rng(seed)

    # Cap K2 near exact centered quadratic capacity k*(k+1)//2 - 1 so no redundant zero-rank dirs
    max_q = (k * (k + 1)) // 2
    K2 = min(max_q + 4, max(k + 6, int(np.ceil(3.4 * m / d)) + 4))
    Z_loc = np.zeros((K2, k), dtype=np.float64)
    Z_loc[:k] = np.eye(k)
    if K2 > k:
        Z_rand = rng.normal(size=(K2 - k, k))
        Z_rand /= np.linalg.norm(Z_rand, axis=-1, keepdims=True)
        Z_loc[k:] = Z_rand
    dirs_d = np.zeros((K2, d), dtype=np.float64)
    dirs_d[:, cs] = Z_loc

    macro_noise = bool(getattr(oracle, "fp32_quantize", False)) or (float(getattr(oracle, "noise_std", 0.0)) >= 1e-10)
    noisy = (oracle.prec_mode == 0)
    n_anti = 24 if noisy else 10
    n_indep = 2 * m + 24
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
    #   dd106/mpfr113: q=4 at r=5e-6 -> y1 err ~ 0, y2 err ~ 2.5e-13
    #   pure binary64: q=8 at r=0.22 -> beats q=6 r=0.07 by ~50x on deep narrow models!
    t_nodes = chebyshev_symmetric_nodes(8, 0.22) if noisy else chebyshev_symmetric_nodes(4, 5e-6)
    raw = oracle.eval_spherical_taylor(anc_all, dirs_d, t_nodes, orders=(1, 2))
    y1_all, y2_all = raw[0], raw[1]

    H_all = np.transpose(y2_all, (0, 2, 1))  # [n_total, d, K2]
    del y2_all
    H_all -= np.mean(H_all, axis=2, keepdims=True)
    H_const = 0.5 * np.mean(H_all[:n_anti] + H_all[n_anti : 2 * n_anti], axis=0)

    idx_indep = np.concatenate([np.arange(n_anti), np.arange(2 * n_anti, n_total)])
    X_indep = X_c_all[idx_indep]
    H_sub = H_all[idx_indep] - H_const[None, :, :]  # [n_indep, d, K2]
    del H_all

    # 1. Extract exact 2m-dim subspace U
    Q_u, sv_gap, _ = compute_r1sp_basis(H_sub.reshape(len(idx_indep), d * K2), 2 * m)

    # 2. Strict Pure-f64 Batched Fixed-Q Repulsive R1SP + Batched Schur-GN
    d_hat, W_planes, sp_diag = solve_r1sp_subspace(
        Q_u, d, K2, m,
        plane_dim=2,
        noisy_mode=noisy,
        macro_noise=macro_noise,
        seed=seed + 7,
        return_c_cov=True,
    )
    C_cov = sp_diag.pop("C_cov")

    # 3. Decouple ALL m neurons on ALL n_indep anchors in Q_u coordinates
    Z_odd = Q_u.T @ H_sub.reshape(len(idx_indep), d * K2).T
    Z_ev = Q_u.T @ H_const.ravel()
    del Q_u, H_sub
    v_odd = np.linalg.solve(C_cov, Z_odd).reshape(m, 2, len(idx_indep))
    v_even_mean = np.linalg.solve(C_cov, Z_ev).reshape(m, 2)
    del C_cov, Z_odd, Z_ev
    if m >= 100:
        gc.collect()

    # 4. Per-neuron exact (g_c, u_c_sc) with exact gamma_j = +2 * f_norm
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

        delta_j = float(
            np.dot(w_a - 2.0 * f_norm * act_psi_odd(X_indep @ g_c, activation), h_a)
            / max(float(np.dot(h_a, h_a)), 1e-30)
        )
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

    # 5. M_OV-immune even-part G0 scaling (0.5*(G0(x)+G0(-x))) when quadratic capacity permits
    quad_cap_dc = d * (d_c * (d_c + 1) // 2)
    use_even_kap = (quad_cap_dc >= int(1.25 * m) + 12) and (not macro_noise)
    n_k = min(len(idx_indep), int(np.ceil(5.0 * m / d)) + 24)
    anc_k = anc_all[idx_indep[:n_k]]
    Xc_k = X_indep[:n_k]
    if use_even_kap:
        G0_kp = oracle.eval_G0(anc_k[:, None, :])[:, 0, :]
        G0_km = oracle.eval_G0((-anc_k)[:, None, :])[:, 0, :]
        rhs_k_ev = (0.5 * (G0_kp + G0_km)).reshape(-1)
        A_k_ev = np.empty((n_k * d, m), dtype=np.float64)
        for j in range(m):
            act_j = 0.5 * (Xc_k @ Wg_c[j]) * (Xc_k @ Wu_c_sc[j])
            A_k_ev[:, j] = (act_j[:, None] * d_hat[:, j][None, :]).reshape(-1)
        inv_kap, _, _, _ = np.linalg.lstsq(A_k_ev, rhs_k_ev, rcond=None)
    else:
        G0_k = oracle.eval_G0(anc_k[:, None, :])[:, 0, :]
        rhs_k = (G0_k - anc_k @ M_OV_sum.T).reshape(-1)
        A_k = np.empty((n_k * d, m), dtype=np.float64)
        for j in range(m):
            act_j = act_val(Xc_k @ Wg_c[j], activation) * (Xc_k @ Wu_c_sc[j])
            A_k[:, j] = (act_j[:, None] * d_hat[:, j][None, :]).reshape(-1)
        inv_kap, _, _, _ = np.linalg.lstsq(A_k, rhs_k, rcond=None)
    Wu_c = inv_kap[:, None] * Wu_c_sc

    # 6. M_OV-immune Mean-Centered ALL-Anchor Hadamard-Gram J1 Solve (ZERO extra queries!)
    zg = X_indep @ Wg_c.T
    zu = X_indep @ Wu_c.T
    Ac = act_d1(zg, activation) * zu
    Bc = act_val(zg, activation)
    Ac_c = Ac - np.mean(Ac, axis=0, keepdims=True)
    Bc_c = Bc - np.mean(Bc, axis=0, keepdims=True)
    DtD = d_hat.T @ d_hat
    MtM = np.empty((2 * m, 2 * m), dtype=np.float64)
    MtM[:m, :m] = DtD * (Ac_c.T @ Ac_c)
    MtM[:m, m:] = DtD * (Ac_c.T @ Bc_c)
    MtM[m:, :m] = MtM[:m, m:].T
    MtM[m:, m:] = DtD * (Bc_c.T @ Bc_c)
    reg = (1e-12 if noisy else 1e-15) * max(float(np.mean(np.diag(MtM))), 1.0)
    MtM[np.arange(2 * m), np.arange(2 * m)] += reg

    Y1_raw = np.transpose(y1_all[idx_indep, :k, :], (0, 2, 1))  # [n_indep, d, k]
    Y1_cent = Y1_raw - np.mean(Y1_raw, axis=0, keepdims=True)
    DR = np.matmul(d_hat.T[None, :, :], Y1_cent)  # [n_indep, m, k]
    MtR = np.empty((2 * m, k), dtype=np.float64)
    MtR[:m, :] = np.einsum("aj,ajc->jc", Ac_c, DR)
    MtR[m:, :] = np.einsum("aj,ajc->jc", Bc_c, DR)
    cf, lf = cho_factor(MtM, overwrite_a=True, check_finite=False)
    sol_j1 = cho_solve((cf, lf), MtR, check_finite=False)
    Wg_S, Wu_S = sol_j1[:m, :], sol_j1[m:, :]
    del MtM, DR, y1_all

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
            "use_even_kap": use_even_kap,
            "sv_gap": sv_gap,
            "activation": activation,
            "time_s": round(time.perf_counter() - t0, 3),
            **sp_diag,
        },
    )


def recover_ffn_r1sp(
    oracle,
    M_OV_sum: np.ndarray,
    force_mode: Optional[int] = None,
    activation: str = "silu",
    enable_stage15: bool = True,
    seed: int = 101,
) -> RecoveredFFNUnits:
    """Unified R1SP FFN Recovery auto-selecting Mode 1 vs Mode 2, with optional Stage 1.5 G0-GN-CG."""
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    macro_noise = bool(getattr(oracle, "fp32_quantize", False)) or (float(getattr(oracle, "noise_std", 0.0)) >= 1e-10)

    if force_mode == 1 or (force_mode is None and 2 * m <= 0.62 * d * (d - 3)):
        def _sh_cap_m1(dc: int) -> int:
            return sum(comb(dc + r - 1, r) - (comb(dc + r - 3, r - 2) if r >= 2 else 0) for r in range(6))

        if d >= 48 and not macro_noise:
            # Quadratic-capacity Sub-Probe Mode 1: pick minimum k_probe for load <= 0.58,
            # allocate rich anchor subspace d_c up to min(64, max(8, m//2), d - k_probe),
            # and complete any remaining T2 columns in ONE mean-centered Hadamard-Gram solve!
            k_need = max(12, int(np.ceil(2.0 * m / (0.58 * d))) + 4)
            if k_need > d - 16 and 2.0 * m <= 0.61 * d * (d - 16):
                k_probe = d - 16
            else:
                k_probe = min(d - 6, k_need)
            d_c_avail = d - k_probe
            dc_quad = max(8, int(np.ceil(np.sqrt(4.5 * m))) + 3)
            d_c = min(d_c_avail, min(64, max(8, m // 2)), dc_quad)
            # If T2 would be tiny (<= 4 cols), just fold into d_c (if <= 64) or k_probe
            rem_t2 = d - k_probe - d_c
            if 0 < rem_t2 <= 4:
                if d_c + rem_t2 <= 64 and d_c + rem_t2 <= max(8, m // 2):
                    d_c += rem_t2
                else:
                    k_probe += rem_t2
            ffn = _recover_ffn_r1sp_mode1(
                oracle, M_OV_sum, d_c=d_c, k_probe=k_probe, activation=activation, seed=seed
            )
        else:
            target_dc = 6
            while target_dc < 14 and _sh_cap_m1(target_dc) < 2 * m:
                target_dc += 1
            d_c = 3
            for cand_dc in range(target_dc, 3, -1):
                if d - cand_dc >= 6 and 2 * m <= 0.61 * d * (d - cand_dc):
                    d_c = cand_dc
                    break
            ffn = _recover_ffn_r1sp_mode1(
                oracle, M_OV_sum, d_c=d_c, k_probe=None, activation=activation, seed=seed
            )

        # Frozen black-box Stage 1.5 check for Mode 1 in pure binary64 (always evaluates residual!)
        if enable_stage15 and oracle.prec_mode == 0 and (not macro_noise):
            g0_ev_rel = _eval_g0_even_rel_residual(
                oracle, ffn, M_OV_sum=M_OV_sum, activation=activation, seed=seed + 41
            )
            ffn.diagnostics["s15_check_ev_rel"] = g0_ev_rel
            if g0_ev_rel > 2e-6 and m <= 2048:
                ffn = polish_ffn_g0_gn_cg(
                    oracle, ffn, M_OV_sum, activation=activation, max_gn=15, cg_iters=100, seed=seed + 50
                )
            else:
                ffn.diagnostics["s15_triggered"] = False
        return ffn
    else:
        # Mode 2 dynamic d_c selection respecting BOTH odd spherical-harmonic capacity AND
        # exact centered quadratic capacity d * (k*(k+1)//2 - 1) <= load 0.72!
        def _odd_sh_cap(dc: int) -> int:
            d1 = dc
            d3 = comb(dc + 2, 3) - dc
            d5 = comb(dc + 4, 5) - comb(dc + 2, 3)
            return d1 + d3 + d5

        def _quad_feasible(dc: int) -> bool:
            k_c = d - dc
            if k_c < 6:
                return False
            quad_cap = (k_c * (k_c + 1)) // 2 - 1
            return 2 * m <= 0.72 * d * quad_cap

        feasible_dcs = [dc for dc in range(4, min(11, d - 5)) if _quad_feasible(dc)]
        if not feasible_dcs:
            raise ValueError(
                f"Mode 2 quadratic capacity exceeded for d={d}, m={m} "
                f"(2*m={2*m} > 0.72*d*(((d-4)*(d-3)//2)-1)={0.72*d*(((d-4)*(d-3)//2)-1):.0f})."
            )
        # Prefer smallest feasible d_c with _odd_sh_cap(dc) >= 2*m; else largest feasible d_c
        d_c = feasible_dcs[-1]
        for dc in feasible_dcs:
            if _odd_sh_cap(dc) >= 2 * m:
                d_c = dc
                break

        if oracle.prec_mode == 0 or macro_noise:
            ffn = _recover_ffn_r1sp_mode2(oracle, M_OV_sum, d_c=d_c, activation=activation, seed=seed)
        else:
            # Try the default split first, then smaller d_c (more room per neuron). Keep the first fit
            # whose one-token G0 error is small; otherwise report the last failure instead of
            # passing wrong neurons on.
            ffn, tried, last = None, [], None
            for dc_try in [d_c] + [x for x in reversed(feasible_dcs) if x < d_c][:2]:
                try:
                    cand = _recover_ffn_r1sp_mode2(oracle, M_OV_sum, d_c=dc_try, activation=activation, seed=seed)
                    chk = _eval_g0_even_rel_residual(
                        oracle, cand, M_OV_sum=M_OV_sum, activation=activation, seed=seed + 41
                    )
                    tried.append((dc_try, chk))
                    if chk <= 1e-1:
                        ffn = cand
                        break
                    last = RuntimeError(f"Mode 2 fit at d_c={dc_try} misses G0 (relative error {chk:.1e}).")
                except RuntimeError as exc:
                    tried.append((dc_try, "pursuit stopped early"))
                    last = exc
            if ffn is None:
                raise RuntimeError(f"Mode 2 failed for every split tried: {tried}") from last
            ffn.diagnostics["mode2_tried"] = [(int(a), b if isinstance(b, str) else float(b)) for a, b in tried]

        # Stage 1.5 G0-GN-CG: always triggered in pure binary64 Mode 2, and triggered in high-precision
        # Mode 2 whenever the black-box 1-token G0 residual exceeds 2e-6!
        if enable_stage15 and (not macro_noise):
            if oracle.prec_mode == 0:
                ffn = polish_ffn_g0_gn_cg(
                    oracle, ffn, M_OV_sum, activation=activation, max_gn=45, cg_iters=160, seed=seed + 50
                )
            else:
                g0_ev_rel = _eval_g0_even_rel_residual(
                    oracle, ffn, M_OV_sum=M_OV_sum, activation=activation, seed=seed + 41
                )
                ffn.diagnostics["s15_check_ev_rel"] = g0_ev_rel
                if g0_ev_rel > 2e-6 and m <= 4096:
                    ffn = polish_ffn_g0_gn_cg(
                        oracle, ffn, M_OV_sum, activation=activation, max_gn=45, cg_iters=160, seed=seed + 50
                    )
                else:
                    ffn.diagnostics["s15_triggered"] = False
        else:
            ffn.diagnostics["s15_triggered"] = False
        return ffn
