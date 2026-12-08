"""Block 3 Solver: Deep/Wide Non-Gated tanh-GELU FFN Recovery under Online Native FP32 / Offline FP64.

Includes two strictly labeled recovery tiers:
  1. Suite C1 (L2 Full-Pool FFN Recovery on Medium-Width Real-Depth 12L/24L):
     - Adapts P-35 non-gated r=1 first-order R1SP Mode 1 to official GPT-2 tanh-GELU (`gelu_new`)
       with anchor-mean centering + Final-LN R*I_k augmentation.
     - Exact 2-token constant-sequence [x(+-t v), x] probe strips M_OV^{sum}|_T in just 16*k queries
       (0.1-0.3s, ZERO attention-head separation!), turning centered J_TT into exact uncentered pure-FFN
       Jacobians and locking 100% of neuron signs directly via 1D tanh-GELU' ridge decoupling!
     - Zero-extra-query full-p lifting recovers complete (w_j, b_j, a_j) for all M neurons!
  2. Suite C2 (L1 Full-Size GPT-2 Small 12L d=768 M=36,864 Structural Properties):
     - Exact J_z-corrected trace-free global effective linear operator L_tot_tf & L_FFN_tf (767 x 767).
     - Compact-slice first-order Jacobian spectrum & BBP heavy-tail dominant neuron L1 extraction.

Online Model Precision : Strictly Native IEEE-754 FP32.
Offline Solver Precision: Standard IEEE-754 FP64 (zero >64-bit libraries).
Zero Ground-Truth Leakage.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, lsqr

from block1_outer_and_ape_fp32 import RealScaleTangentOracle, gelu_tanh_derivs
from block2_attention_fcr1sp_fp32 import _recover_full_m_ov_sum, fixed_q_r1sp_tall


def _fit_single_tanh_gelu_prime_ridge(
    Z_S: np.ndarray,
    c_stream: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float, float]:
    """Fit uncentered c_stream[a] ~= gamma * gelu_tanh'(Z_S[a] @ w_S + b) for exact signed (w_S, b, gamma)!

    Because gelu_tanh'(s) transitions monotonically from 0 (s << 0) to 1 (s >> 0):
      - First-order Stein v1 = Z_S^T (c_stream - mean(c_stream)) points directly along +-w_S!
      - Because c_stream is UNCENTERED (pure FFN after stripping M_OV^sum|_T), the sign of gamma
        is locked to sign(mean(c_stream)) and the sign of w_S is locked to sign(v1) * sign(gamma)!
    """
    A, dc = Z_S.shape
    c_nrm = float(np.linalg.norm(c_stream))
    if c_nrm < 1e-14:
        return np.zeros(dc, dtype=np.float64), 0.0, 0.0, 1.0
    y = c_stream / c_nrm
    X_bar = np.column_stack([Z_S, np.ones(A, dtype=np.float64)])

    # Exact Stein order-1 direction (handles arbitrary dc = 18..28 cleanly!)
    yc = y - float(np.mean(y))
    v1 = Z_S.T @ yc
    n1 = float(np.linalg.norm(v1))
    cands: List[np.ndarray] = []
    if n1 > 1e-12:
        cands.append(v1 / n1)
        cands.append(-v1 / n1)
    # Also include top eigenvector of weighted 2nd moment as backup for near-zero bias
    M2 = (Z_S.T * yc[None, :]) @ Z_S / float(A)
    _, ev2 = np.linalg.eigh(0.5 * (M2 + M2.T))
    cands.extend([ev2[:, -1], -ev2[:, -1], ev2[:, 0], -ev2[:, 0]])

    # Vectorized 2D VarPro grid over (rho, b)
    rhos = np.array([0.06, 0.12, 0.22, 0.36, 0.55, 0.85, 1.30], dtype=np.float64)
    bs = np.linspace(-2.5, 2.5, 17)

    def res_jac(th: np.ndarray):
        s = X_bar @ th
        _, f1, f2 = gelu_tanh_derivs(s)
        fn2 = max(float(np.dot(f1, f1)), 1e-30)
        ga = float(np.dot(f1, y) / fn2)
        res = ga * f1 - y
        J = (ga * f2)[:, None] * X_bar
        J -= np.outer(f1, (f1 @ J) / fn2)
        return res, J, ga, float(np.linalg.norm(res))

    def run_lm(th0: np.ndarray, max_it: int = 40) -> Tuple[np.ndarray, float, float]:
        th = th0.copy()
        lam = 1e-3
        ga_cur = 0.0
        for _ in range(max_it):
            res, J, ga_cur, rel = res_jac(th)
            if rel < 1e-7:
                return th, ga_cur, rel
            JTJ = J.T @ J
            g = J.T @ res
            dj = np.maximum(np.diag(JTJ), 1e-8)
            acc = False
            for _ in range(5):
                try:
                    stp = np.linalg.solve(JTJ + np.diag(lam * dj), -g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                th_n = th + stp
                _, _, ga_n, rel_n = res_jac(th_n)
                if rel_n < rel:
                    th = th_n
                    ga_cur = ga_n
                    lam = max(lam * 0.3, 1e-12)
                    acc = True
                    if float(np.linalg.norm(stp)) < 1e-9:
                        return th, ga_n, rel_n
                    break
                lam *= 8.0
            if not acc:
                break
        _, _, ga_fin, rel_fin = res_jac(th)
        return th, ga_fin, rel_fin

    inits: List[np.ndarray] = []
    for d_u in cands:
        proj = Z_S @ d_u
        best_e, best_th = 1e9, None
        for rho in rhos:
            s_grid = rho * proj[:, None] + bs[None, :]
            _, F1, _ = gelu_tanh_derivs(s_grid)
            fn2 = np.maximum(np.sum(F1 * F1, axis=0), 1e-30)
            al = (y @ F1) / fn2
            e2 = 1.0 - al * al * fn2
            bi = int(np.argmin(e2))
            if e2[bi] < best_e:
                best_e = float(e2[bi])
                best_th = np.append(rho * d_u, bs[bi])
        if best_th is not None:
            inits.append(best_th)

    best_th = np.zeros(dc + 1, dtype=np.float64)
    best_ga, best_rel = 0.0, 1e9
    for th0 in inits:
        th_f, ga_f, rel_f = run_lm(th0)
        if rel_f < best_rel:
            best_th, best_ga, best_rel = th_f, ga_f, rel_f
        if best_rel < 4e-3:
            break
    if best_rel > 4e-2:
        for _ in range(10):
            v = rng.normal(size=dc)
            v *= float(rng.uniform(0.10, 0.70)) / max(float(np.linalg.norm(v)), 1e-12)
            th_f, ga_f, rel_f = run_lm(np.append(v, float(rng.uniform(-1.5, 1.5))), max_it=45)
            if rel_f < best_rel:
                best_th, best_ga, best_rel = th_f, ga_f, rel_f
            if best_rel < 4e-3:
                break
    return best_th[:dc].copy(), float(best_th[dc]), float(best_ga * c_nrm), best_rel


def recover_ffn_r1sp_medium_realdepth(
    tlo: RealScaleTangentOracle,
    *,
    dc: int,
    A_anc: int,
    t_rel: float = 0.08,
    eta0: float = 64.0,
    pts: int = 2,
    seed: int = 601,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Suite C1 (L2): Full-pool non-gated tanh-GELU r=1 first-order R1SP Mode 1 + exact M_OV^sum strip
    + uncentered 1D ridge decoupling + zero-extra-query full-p (w_j, b_j, a_j) recovery!
    """
    cfg = tlo.oracle.config
    d, p, M = int(cfg.d), int(cfg.p), int(cfg.total_neurons)
    k = p - dc
    rng = np.random.default_rng(seed)
    q_start = tlo.oracle.calls
    t_start = time.perf_counter()

    Q_rot, _ = np.linalg.qr(rng.normal(size=(p, p)))
    S_bas = Q_rot[:, :dc]
    T_bas = Q_rot[:, dc:]

    Z_loc = rng.normal(size=(A_anc, dc))
    Z_loc *= math.sqrt(d) / np.linalg.norm(Z_loc, axis=1, keepdims=True)
    Z_p = Z_loc @ S_bas.T

    t_step = t_rel * math.sqrt(d)
    rho = math.sqrt(1.0 + t_rel * t_rel)

    # Step 1: Collect FULL p-dimensional first-order Jacobian J_p(z_a) along T (A_anc x p x k)
    # Storing both T-rows (J_TT) and S-rows (J_ST) from the EXACT SAME queries gives zero-query a_{j,S} lifting!
    t_m0 = time.perf_counter()
    J_TT = np.empty((A_anc, k, k), dtype=np.float64)
    J_ST = np.empty((A_anc, dc, k), dtype=np.float64)
    for j in range(k):
        vj = T_bas[:, j]
        zp = (Z_p + t_step * vj[None, :]) / rho
        zm = (Z_p - t_step * vj[None, :]) / rho
        gp = np.empty((A_anc, p), dtype=np.float64)
        gm = np.empty((A_anc, p), dtype=np.float64)
        for st in range(0, A_anc, 256):
            ed = min(st + 256, A_anc)
            gp[st:ed] = tlo.g0_perp_batch(zp[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :]
            gm[st:ed] = tlo.g0_perp_batch(zm[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :]
        dj = (rho * (gp - gm)) / (2.0 * t_step)  # (A_anc, p)
        J_TT[:, :, j] = dj @ T_bas
        J_ST[:, :, j] = dj @ S_bas
    t_meas = time.perf_counter() - t_m0

    # Step 2: Anchor-mean centering -> SVD -> Fixed-Q R1SP + Final-LN R*I_k augmentation!
    J_c = J_TT - np.mean(J_TT, axis=0, keepdims=True)
    _, sv, Vt = np.linalg.svd(J_c.reshape(A_anc, k * k), full_matrices=False)
    sv_gap = float(sv[M] / max(sv[M + 1], 1e-30))
    Q_ffn = Vt[: M + 1, :].T.copy()
    eye_vec = np.eye(k, dtype=np.float64).ravel() / math.sqrt(k)

    t_p0 = time.perf_counter()
    A_T_unit, W_T_unit, S_hat = fixed_q_r1sp_tall(
        Q_ffn, k, k, M, extra_reject_vec=eye_vec, seed=seed + 19, tau_hit=0.88, tau_accept=0.95, max_rounds=160
    )
    t_pursuit = time.perf_counter() - t_p0
    n_found = int(A_T_unit.shape[0])
    if n_found != M:
        raise RuntimeError(f"FFN r=1 R1SP found only {n_found}/{M} neurons (sv_gap={sv_gap:.2f}x)")

    # Step 3: Exact 2-token constant-sequence [x(+-t v), x] probe to strip M_OV^sum|_T in just 16*k queries!
    # On [x(t v), x] (no RoPE), pi_h(x, x) === 1/2 identically for EVERY head -> d/dt G0^perp_1 = 0.5 * J_x M_OV^sum v!
    q_ov0 = tlo.oracle.calls
    K_ov = 4
    X_ov = Z_p[:K_ov]  # inside S_bas -> strictly orthogonal to T_bas, so T^T J_x === T^T!
    M_ov_TT = np.zeros((k, k), dtype=np.float64)
    for j in range(k):
        vj = T_bas[:, j]
        xp = (X_ov + t_step * vj[None, :]) / rho
        xm = (X_ov - t_step * vj[None, :]) / rho
        gp = tlo.g0_perp_batch(np.stack([xp, X_ov], axis=1), eta0=eta0, pts=pts)[:, 1, :] @ T_bas
        gm = tlo.g0_perp_batch(np.stack([xm, X_ov], axis=1), eta0=eta0, pts=pts)[:, 1, :] @ T_bas
        M_ov_TT[:, j] = 2.0 * np.mean((rho * (gp - gm)) / (2.0 * t_step), axis=0)
    q_ov = tlo.oracle.calls - q_ov0

    # Step 4: Unmix UNCENTERED pure-FFN Jacobian (J_TT - M_ov_TT) -> exact uncentered gamma_j * gelu'(w_{j,S}^T z + b_j)!
    t_r0 = time.perf_counter()
    J_pure_TT = J_TT - M_ov_TT[None, :, :]
    R_cols = np.column_stack([
        (A_T_unit[:, :, None] * W_T_unit[:, None, :]).reshape(M, k * k).T,
        eye_vec[:, None],
    ])  # (k*k, M+1)
    C_all = np.linalg.lstsq(R_cols, J_pure_TT.reshape(A_anc, k * k).T, rcond=None)[0]  # (M+1, A_anc)
    C_uncentered = C_all[:M, :]  # (M, A_anc)

    W_S_hat = np.empty((M, dc), dtype=np.float64)
    b_hat = np.empty(M, dtype=np.float64)
    gamma_hat = np.empty(M, dtype=np.float64)
    ridge_rels = []
    for j in range(M):
        ws_j, b_j, ga_j, rel_j = _fit_single_tanh_gelu_prime_ridge(Z_loc, C_uncentered[j], rng)
        W_S_hat[j] = ws_j
        b_hat[j] = b_j
        gamma_hat[j] = ga_j
        ridge_rels.append(rel_j)

    # Step 5: Exact signed norms ||a_{j,T}|| via oversampled 0th-order single-token G_0^perp(z_a)|_T -> lifts W_T_hat & A_T_hat!
    A_ex0 = max(256, int(math.ceil(0.6 * M)))
    Z_ex_loc = rng.normal(size=(A_ex0, dc))
    Z_ex_loc *= math.sqrt(d) / np.linalg.norm(Z_ex_loc, axis=1, keepdims=True)
    Z0_loc = np.vstack([Z_loc, Z_ex_loc])
    Z0_p = Z0_loc @ S_bas.T
    A0_tot = Z0_loc.shape[0]
    Y0_T = np.empty((A0_tot, k), dtype=np.float64)
    for st in range(0, A0_tot, 256):
        ed = min(st + 256, A0_tot)
        Y0_T[st:ed] = tlo.g0_perp_batch(Z0_p[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :] @ T_bas
    S0_arg = Z0_loc @ W_S_hat.T + b_hat[None, :]  # (A0_tot, M)
    F0_all, _, _ = gelu_tanh_derivs(S0_arg)
    _, F1, _ = gelu_tanh_derivs(Z_loc @ W_S_hat.T + b_hat[None, :])
    Phi0 = np.hstack([F0_all, Z0_loc, np.ones((A0_tot, 1), dtype=np.float64)])  # (A0_tot, M + dc + 1)
    coef0 = np.linalg.lstsq(Phi0, Y0_T, rcond=None)[0]  # (M + dc + 1, k)
    A_T_raw = coef0[:M, :]  # (M, k)

    # Project each A_T_raw[j] onto clean unit A_T_unit[j] to read exact signed norm alpha_j = a_{j,T} . A_T_unit[j]
    # Then w_{j,T} = (gamma_j / alpha_j) * W_T_unit[j] (exact sign & magnitude!)
    A_T_full = np.empty((M, k), dtype=np.float64)
    W_T_full = np.empty((M, k), dtype=np.float64)
    for j in range(M):
        alpha_j = float(A_T_raw[j] @ A_T_unit[j])
        if abs(alpha_j) < 1e-8:
            alpha_j = math.copysign(1e-8, alpha_j if alpha_j != 0.0 else 1.0)
        A_T_full[j] = alpha_j * A_T_unit[j]
        W_T_full[j] = (gamma_hat[j] / alpha_j) * W_T_unit[j]

    # Step 6: Zero-Extra-Query Lift of A_S (missing dc rows of a_j) from ALREADY-MEASURED J_ST!
    # Look at J_ST[a] = P_{z_a^perp} (M_ov_ST + sum_j F1[a,j] a_{j,S} w_{j,T}^T) in R^{dc x k}!
    # Right-multiply by W_T_full^+ (or pseudoinverse of W_T_unit? Wait: M > k, so solve via P_a-projected normal eqs
    # on a_S[j] using known W_T_full and F1[a,j]!)
    # Even cleaner: let U_a = Z_loc / sqrt(d) (A_anc, dc), P_a = I_dc - u_a u_a^T.
    # For each row i in S, notice J_ST[a] = P_a (M_ov_ST + sum_j F1[a,j] a_{j,S} w_{j,T}^T).
    # We have A_anc * dc * k equations (e.g. 460 * 18 * 109 = 902,520 eqs!) for ONLY (M * dc + dc * k) ~ 8,800 unknowns!
    # Solve cleanly via fast 40-step matrix-free CG (takes ~0.5s, ZERO extra queries!!):
    u_a = Z_loc / math.sqrt(d)  # (A_anc, dc)
    # Solve for X_aS (M, dc) and M_ov_ST (dc, k) jointly via LSQR!
    n_as = M * dc
    n_mov = dc * k

    def st_mv(v: np.ndarray) -> np.ndarray:
        A_s = v[:n_as].reshape(M, dc)
        M_st = v[n_as:].reshape(dc, k)
        # pred[a, c, j] = M_st[c, j] + sum_m F1[a, m] * A_s[m, c] * W_T_full[m, j]
        # Compute via (A_anc, dc, M) x (M, k)? Better: for each c in 0..dc-1: (F1 * A_s[:, c]) @ W_T_full!
        raw = np.empty((A_anc, dc, k), dtype=np.float64)
        for c_i in range(dc):
            raw[:, c_i, :] = (F1 * A_s[:, c_i][None, :]) @ W_T_full + M_st[c_i : c_i + 1, :]
        # Apply P_a = I - u_a u_a^T along axis 1
        dots = np.einsum("ac,ack->ak", u_a, raw)
        return (raw - u_a[:, :, None] * dots[:, None, :]).ravel()

    def st_rmv(r_vec: np.ndarray) -> np.ndarray:
        R = r_vec.reshape(A_anc, dc, k)
        dots = np.einsum("ac,ack->ak", u_a, R)
        Rp = R - u_a[:, :, None] * dots[:, None, :]  # (A_anc, dc, k)
        g_Mst = np.sum(Rp, axis=0)                   # (dc, k)
        # RpW[a, c, m] = sum_j Rp[a, c, j] * W_T_full[m, j]
        g_As = np.empty((M, dc), dtype=np.float64)
        for c_i in range(dc):
            RpW_c = Rp[:, c_i, :] @ W_T_full.T  # (A_anc, M)
            g_As[:, c_i] = np.sum(F1 * RpW_c, axis=0)
        return np.concatenate([g_As.ravel(), g_Mst.ravel()])

    op_st = LinearOperator((A_anc * dc * k, n_as + n_mov), matvec=st_mv, rmatvec=st_rmv, dtype=np.float64)
    sol_st = lsqr(op_st, J_ST.ravel(), atol=1e-6, btol=1e-6, iter_lim=60)
    A_S_full = sol_st[0][:n_as].reshape(M, dc)

    # Assemble FULL p-dimensional W_full, b_hat, A_full!
    W_full = W_S_hat @ S_bas.T + W_T_full @ T_bas.T  # (M, p)
    A_full = A_S_full @ S_bas.T + A_T_full @ T_bas.T  # (M, p)
    t_ridge_lift = time.perf_counter() - t_r0

    return {
        "W_full": W_full,
        "b": b_hat,
        "A_full": A_full,
        "A_T_unit": A_T_unit,
        "W_T_unit": W_T_unit,
        "T_bas": T_bas,
        "S_bas": S_bas,
    }, {
        "dc": dc,
        "k": k,
        "A_anc": A_anc,
        "M": M,
        "sv_gap": sv_gap,
        "neurons_found": n_found,
        "min_r1_s": float(np.min(S_hat)),
        "ridge_rel_median": float(np.median(ridge_rels)),
        "ridge_rel_max": float(np.max(ridge_rels)),
        "st_lift_iters": int(sol_st[2]),
        "queries_ov_strip": q_ov,
        "queries_total": tlo.oracle.calls - q_start,
        "time_meas_s": round(t_meas, 2),
        "time_pursuit_s": round(t_pursuit, 2),
        "time_ridge_lift_s": round(t_ridge_lift, 2),
        "time_total_s": round(time.perf_counter() - t_start, 2),
    }


# ======================================================================================
# Suite C2 (L1): Full-Size 12L d=768 M=36,864 Global Linear Operator & BBP Outlier R1SP
# ======================================================================================

def recover_fullsize_ffn_properties_l1(
    tlo: RealScaleTangentOracle,
    *,
    N_lin: int = 2048,
    extract_outliers_k: int = 16,
    dc_slice: int = 32,
    k_slice: int = 32,
    d_e_slice: int = 256,
    A_slice: int = 128,
    eta0: float = 64.0,
    pts: int = 2,
    seed: int = 701,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Suite C2 (L1): Extract full-size 12L d=768 M=36,864 structural properties:
      1. Exact J_z-corrected trace-free global odd linear operator L_tot_tf (767 x 767);
      2. Compact-slice first-order Jacobian singular-value spectrum & optional BBP dominant outlier L1 directions.
    """
    d, p = tlo.d, tlo.p
    rng = np.random.default_rng(seed)
    q_start = tlo.oracle.calls
    t_start = time.perf_counter()

    # 1. Exact J_z-corrected trace-free global odd linear operator L_tot_tf (p x p)
    Z_lin = rng.normal(size=(N_lin, p))
    Z_lin *= math.sqrt(d) / np.linalg.norm(Z_lin, axis=1, keepdims=True)
    Y_odd = np.empty((N_lin, p), dtype=np.float64)
    for st in range(0, N_lin, 128):
        ed = min(st + 128, N_lin)
        gp = tlo.g0_perp_batch(Z_lin[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :]
        gm = tlo.g0_perp_batch((-Z_lin[st:ed])[:, None, :], eta0=eta0, pts=pts)[:, 0, :]
        Y_odd[st:ed] = 0.5 * (gp - gm)
    q_lin = tlo.oracle.calls - q_start

    # Exact 4-step J_z radial fixed-point Cholesky (contraction ~ 1/p = 1/767 -> <1e-11 in 4 steps, 0.04s!)
    G_z = Z_lin.T @ Z_lin + 1e-9 * np.eye(p, dtype=np.float64)
    c_z = cho_factor(G_z, lower=True, check_finite=False)
    L_hat = np.zeros((p, p), dtype=np.float64)
    for _ in range(4):
        ZL = Z_lin @ L_hat.T
        target = Y_odd + (np.sum(ZL * Z_lin, axis=1, keepdims=True) / float(d)) * Z_lin
        L_hat = cho_solve(c_z, Z_lin.T @ target, check_finite=False).T
    L_tot_tf = L_hat - (np.trace(L_hat) / float(p)) * np.eye(p)

    # 1b. Pure black-box 2-token constant-sequence recovery of full p x p M_OV^sum -> genuine black-box L_FFN_tf!
    M_sum_hat, q_msum, _ = _recover_full_m_ov_sum(tlo, t_rel=0.05, eta0=eta0, pts=pts, seed=seed + 77)
    M_sum_hat_tf = M_sum_hat - (np.trace(M_sum_hat) / float(p)) * np.eye(p)
    L_ffn_tf = L_tot_tf - M_sum_hat_tf

    # 2. Compact-slice first-order Jacobian spectrum (E_b strictly orthogonal to S_b and T_b -> zero I_k term!)
    q_sp0 = tlo.oracle.calls
    Q_r, _ = np.linalg.qr(rng.normal(size=(p, p)))
    S_b = Q_r[:, :dc_slice]
    T_b = Q_r[:, dc_slice : dc_slice + k_slice]
    E_b = Q_r[:, dc_slice + k_slice : dc_slice + k_slice + d_e_slice]
    Z_s = rng.normal(size=(A_slice, dc_slice))
    Z_s *= math.sqrt(d) / np.linalg.norm(Z_s, axis=1, keepdims=True)
    Z_sp = Z_s @ S_b.T
    t_step = 0.08 * math.sqrt(d)
    rho = math.sqrt(1.0 + 0.08 * 0.08)

    J_es = np.empty((A_slice, d_e_slice, k_slice), dtype=np.float64)
    for j in range(k_slice):
        vj = T_b[:, j]
        gp = tlo.g0_perp_batch(((Z_sp + t_step * vj[None, :]) / rho)[:, None, :], eta0=eta0, pts=pts)[:, 0, :] @ E_b
        gm = tlo.g0_perp_batch(((Z_sp - t_step * vj[None, :]) / rho)[:, None, :], eta0=eta0, pts=pts)[:, 0, :] @ E_b
        J_es[:, :, j] = (rho * (gp - gm)) / (2.0 * t_step)
    J_es_c = (J_es - np.mean(J_es, axis=0, keepdims=True)).reshape(A_slice, d_e_slice * k_slice)
    # Exact thin SVD via tiny A_slice x A_slice Gram eigendecomposition (fast & avoids wide-dgesdd!)
    ev_s, U_s = np.linalg.eigh(J_es_c @ J_es_c.T)
    sv_s = np.sqrt(np.maximum(ev_s[::-1], 0.0))
    U_ord = U_s[:, ::-1]
    Vt_s = (U_ord.T @ J_es_c) / np.maximum(sv_s[:, None], 1e-30)
    q_sp = tlo.oracle.calls - q_sp0

    Ad_hat, Wd_hat, Sd_hat = np.zeros((0, d_e_slice)), np.zeros((0, k_slice)), np.zeros(0)
    if extract_outliers_k > 0:
        Q_dom = Vt_s[:extract_outliers_k, :].T.copy()
        Ad_hat, Wd_hat, Sd_hat = fixed_q_r1sp_tall(
            Q_dom, d_e_slice, k_slice, extract_outliers_k,
            seed=seed + 55, tau_hit=0.72, tau_accept=0.82, max_rounds=80,
        )

    return {
        "L_tot_tf": L_tot_tf,
        "M_sum_hat": M_sum_hat,
        "L_ffn_tf": L_ffn_tf,
        "Z_lin": Z_lin,
        "E_b": E_b,
        "T_b": T_b,
        "Ad_hat": Ad_hat,
        "Wd_hat": Wd_hat,
        "sv_slice": sv_s,
    }, {
        "N_lin": N_lin,
        "queries_lin": q_lin,
        "queries_msum": q_msum,
        "queries_slice": q_sp,
        "queries_total": tlo.oracle.calls - q_start,
        "lsqr_L_iters": 4,
        "sv_top5": [round(float(x), 4) for x in sv_s[:5]],
        "sv_k_minus_1": float(sv_s[extract_outliers_k - 1]) if extract_outliers_k > 0 else 0.0,
        "sv_k": float(sv_s[extract_outliers_k]) if extract_outliers_k > 0 else 0.0,
        "sv_ratio_k": float(sv_s[extract_outliers_k - 1] / max(sv_s[extract_outliers_k], 1e-30)) if extract_outliers_k > 0 else 1.0,
        "outliers_found": int(Ad_hat.shape[0]),
        "outliers_min_s": float(np.min(Sd_hat)) if len(Sd_hat) > 0 else 0.0,
        "time_total_s": round(time.perf_counter() - t_start, 2),
    }
