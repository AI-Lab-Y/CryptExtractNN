"""Stage 2 (Overcomplete tanh-GELU / Exact-GELU FFN) & Stage 3 (Linear Sign Disambiguation) in Online FP64.

Introduces One-Step Tri-Orthogonal Projection-Free FFN Extraction (`OS-TO-HSA`):
  Splits centered R^p = T_bas (+) C_bas (+) O_bas (dim k + c_dim + o_dim = p) with
  D_sym0(k) = k(k+1)/2 - 1 >= m, c_dim in {3, 4} (so S^{c_dim - 1} spherical harmonics
  comfortably span overcomplete widths M up to 108+), and o_dim >= 1.

  For anchors c_a in C_bas (||c_a|| = sqrt(d)) and probes v in T_bas (||v|| = 1),
  every query z_pm = (c_a +/- t v)/rho satisfies O_bas^T z_pm == 0 IDENTICALLY!
  Hence:
    1. The o_dim observer slice(s) Y_O in R^{D_sym0 x A_anc x o_dim} have ZERO Final-LN
       projection loss; a single SVD yields exact mode-1 and mode-2 subspaces (U1_m, U2_m).
    2. Knowing the exact mode-2 subspace B = U2_m turns P_a-projected completion of the
       c_dim anchor-subspace slices Y_C into ONE CLOSED-FORM linear system (0 iterations,
       0 local minima!), yielding a complete (m x m x (c_dim + o_dim)) core tensor G with
       c_dim + o_dim >= 4 exact unprojected slices even when o_dim = 1!
    3. Exact Jennrich + HSA-R1-ALS on G -> spherical sigma'' profile fit in R^{c_dim}
       -> zero-extra-query 1st/2nd-derivative lifting across all (c_dim + o_dim) coords
       -> projection-free T_bas^T G_0^perp(c_a) & o_dim O_bas 1st-derivs -> full signed w_j.
    4. Direct-G0^perp linear output solve + Stage 3 exact zero-enumeration linear sign
       disambiguation (sigma(-s) = sigma(s) - s) + sign-locked analytic L-BFGS-B polish.

Zero Ground-Truth Leakage. Strictly IEEE-754 float64.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from oracle_tangent_fp64 import TangentLimitFP64Oracle, gelu_derivs


class FFNRecoveryError(RuntimeError):
    """Raised when public FFN tensor completion, CP-ALS, lifting, sign solve, or G0^perp checks fail."""


def _project_rank1_tr0(
    A_full: np.ndarray,
    k: int,
    Q_d0: np.ndarray,
    io: np.ndarray,
    jo: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Orthogonal projection of each column onto traceless rank-1 symmetric matrices vec0(u u^T)."""
    m = A_full.shape[1]
    A_proj = np.empty_like(A_full)
    U_dirs = np.empty((m, k), dtype=np.float64)
    s2 = math.sqrt(2.0)
    for j in range(m):
        v = A_full[:, j]
        M0 = np.zeros((k, k), dtype=np.float64)
        np.fill_diagonal(M0, Q_d0 @ v[: k - 1])
        off = v[k - 1 :] / s2
        M0[io, jo] = off
        M0[jo, io] = off
        evals, evecs = np.linalg.eigh(M0)
        idx = int(np.argmax(np.abs(evals)))
        u = evecs[:, idx]
        u = u / max(float(np.linalg.norm(u)), 1e-30)
        U_dirs[j] = u
        v0 = np.concatenate([Q_d0.T @ (u * u), s2 * u[io] * u[jo]])
        scale = float(np.dot(v, v0) / max(float(np.dot(v0, v0)), 1e-30))
        A_proj[:, j] = scale * v0
    return A_proj, U_dirs


def _fit_spherical_d2_profile(
    anc_loc: np.ndarray,
    y_obs: np.ndarray,
    activation: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    """VarPro Levenberg-Marquardt fit of alpha * sigma''(w_C^T c_a + b) to spherical Mode-2 profile."""
    A, c_dim = anc_loc.shape
    y_u = y_obs / max(float(np.linalg.norm(y_obs)), 1e-30)
    X_bar = np.column_stack([anc_loc, np.ones(A, dtype=np.float64)])

    def make_inits(n_rand: int) -> List[np.ndarray]:
        inits = []
        p_idx = int(np.argmax(np.abs(y_u)))
        for sgn_try in (1.0 if y_u[p_idx] >= 0 else -1.0, -1.0 if y_u[p_idx] >= 0 else 1.0):
            y_signed = sgn_try * y_u
            top_mask = y_signed > 0.35 * np.max(y_signed)
            if int(np.sum(top_mask)) >= c_dim:
                _, _, vh = np.linalg.svd(X_bar[top_mask], full_matrices=False)
                hp = vh[-1]
                for sc in (0.35, 0.75, 1.35, 2.2):
                    inits.append(hp * sc)
        for _ in range(n_rand):
            w0 = rng.normal(size=c_dim)
            w0 *= float(rng.uniform(0.20, 1.8)) / max(float(np.linalg.norm(w0)), 1e-12)
            inits.append(np.append(w0, float(rng.uniform(-1.0, 1.0))))
        return inits

    def run_lm(th0: np.ndarray, max_it: int = 50) -> Tuple[np.ndarray, float]:
        th = th0.copy()
        lam = 1e-3
        for _ in range(max_it):
            s = X_bar @ th
            _, _, f, f3 = gelu_derivs(s, activation)
            fn2 = float(np.dot(f, f))
            if fn2 < 1e-24:
                return th, 1.0
            alpha = float(np.dot(f, y_u) / fn2)
            res = alpha * f - y_u
            rel = float(np.linalg.norm(res))
            if rel < 1e-10:
                return th, rel
            J = (alpha * f3)[:, None] * X_bar
            J -= np.outer(f, (f @ J) / fn2)
            JTJ = J.T @ J
            g = J.T @ res
            dj = np.maximum(np.diag(JTJ), 1e-8)
            acc = False
            for _ in range(6):
                try:
                    stp = np.linalg.solve(JTJ + np.diag(lam * dj), -g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                th_n = th + stp
                _, _, fn, _ = gelu_derivs(X_bar @ th_n, activation)
                fn2_n = float(np.dot(fn, fn))
                if fn2_n < 1e-24:
                    lam *= 10.0
                    continue
                rel_n = float(np.linalg.norm((float(np.dot(fn, y_u) / fn2_n)) * fn - y_u))
                if rel_n < rel:
                    th = th_n
                    lam = max(lam * 0.3, 1e-13)
                    acc = True
                    if np.linalg.norm(stp) < 1e-12:
                        return th, rel_n
                    break
                lam *= 8.0
            if not acc:
                break
        _, _, f, _ = gelu_derivs(X_bar @ th, activation)
        fn2 = max(float(np.dot(f, f)), 1e-30)
        return th, float(np.linalg.norm((float(np.dot(f, y_u) / fn2)) * f - y_u))

    best_rel, best_th = 1e9, np.zeros(c_dim + 1, dtype=np.float64)
    for th0 in make_inits(16):
        th_f, rel_f = run_lm(th0)
        if rel_f < best_rel:
            best_rel, best_th = rel_f, th_f
        if best_rel < 1e-4:
            break
    if best_rel > 5e-3:
        for th0 in make_inits(40):
            th_f, rel_f = run_lm(th0, max_it=60)
            if rel_f < best_rel:
                best_rel, best_th = rel_f, th_f
            if best_rel < 1e-4:
                break
    best_th, best_rel = run_lm(best_th, max_it=80)
    return best_th[:c_dim].copy(), float(best_th[c_dim]), best_rel


def select_ffn_hyperparams(p: int, m: int) -> Tuple[int, int, int, int, float]:
    """Deterministic public-dimension choice of (k, c_dim, o_dim, A_anc, t_val) for OS-TO-HSA.

    Guarantees D_sym0(k) >= m, c_dim in {3, 4} (2-sphere/3-sphere so spherical harmonics easily
    span M up to 108+), and o_dim >= 1 (sufficient for exact one-step linear completion!).
    """
    k_min = 3
    while (k_min * (k_min + 1)) // 2 - 1 < m:
        k_min += 1
    if p - k_min < 4:
        raise FFNRecoveryError(
            f"Insufficient dimension p={p} for OS-TO-HSA with M={m} (k_min={k_min}, need p - k_min >= 4)."
        )
    k = k_min
    while p - (k + 1) >= 8 and (k < 8 or (k * (k + 1)) // 2 - 1 < m + 8):
        k += 1
    rem = p - k
    c_dim = 4 if rem >= 7 else 3
    o_dim = p - k - c_dim
    # Overdetermined one-step linear completion: A_anc * (c_dim - 1) >= 1.55 * m * c_dim + 24
    A_anc = max(72, int(math.ceil(1.55 * m * c_dim / max(c_dim - 1, 1))) + 18)
    t_val = 0.06
    return k, c_dim, o_dim, A_anc, t_val


def _recover_ffn_once(
    tlo: TangentLimitFP64Oracle,
    M_sum_attn: np.ndarray,
    rng: np.random.Generator,
    k: int,
    c_dim: int,
    o_dim: int,
    A_anc: int,
    t_val: float,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    cfg = tlo.oracle.config
    d, p, m = int(cfg.d), int(cfg.p), int(cfg.total_neurons)
    act_name = str(cfg.activation)
    assert k + c_dim + o_dim == p
    co_dim = c_dim + o_dim

    # Tri-orthogonal decomposition R^p = T_bas (+) C_bas (+) O_bas
    Q_rot, _ = np.linalg.qr(rng.normal(size=(p, p)))
    T_bas = Q_rot[:, :k]
    C_bas = Q_rot[:, k : k + c_dim]
    O_bas = Q_rot[:, k + c_dim :]
    CO_bas = Q_rot[:, k:]  # (p, c_dim + o_dim)

    io, jo = np.triu_indices(k, k=1)
    n_off = len(io)
    D_sym0 = (k - 1) + n_off
    V_list = [np.eye(k)[i] for i in range(k)]
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i, j in zip(io, jo):
        vp = np.zeros(k); vp[i] = inv_s2; vp[j] = inv_s2
        vm = np.zeros(k); vm[i] = inv_s2; vm[j] = -inv_s2
        V_list.extend([vp, vm])
    V_p = np.stack(V_list, axis=0) @ T_bas.T  # (k^2, p)
    M_d = np.eye(k); M_d[:, 0] = 1.0 / math.sqrt(k)
    Q_d0, _ = np.linalg.qr(M_d); Q_d0 = Q_d0[:, 1:]

    anc_loc = rng.normal(size=(A_anc, c_dim))
    anc_loc *= math.sqrt(d) / np.linalg.norm(anc_loc, axis=1, keepdims=True)
    anc_p = anc_loc @ C_bas.T  # (A_anc, p)
    u_a = anc_loc / math.sqrt(d)
    P_a = np.eye(c_dim)[None, :, :] - np.einsum("ai,aj->aij", u_a, u_a)

    t1, t2 = t_val, t_val / math.sqrt(2.0)
    # Use eta0=1024, pts=4 (O(eta^-4) ~ 1e-12 in FP64, 20% faster than pts=5!)
    eta_f, pts_f = 1024.0, 4

    # Step 1: Collect BOTH P_a-projected C_bas slices AND exact projection-free O_bas slices!
    def meas_CO(t_cur: float) -> Tuple[np.ndarray, np.ndarray]:
        rho = math.sqrt(1.0 + (t_cur * t_cur) / float(d))
        rho2 = rho * rho
        zp = ((anc_p[:, None, :] + t_cur * V_p[None, :, :]) / rho).reshape(-1, 1, p)
        zm = ((anc_p[:, None, :] - t_cur * V_p[None, :, :]) / rho).reshape(-1, 1, p)
        yp = np.empty((zp.shape[0], co_dim), dtype=np.float64)
        ym = np.empty((zm.shape[0], co_dim), dtype=np.float64)
        for st in range(0, zp.shape[0], 4096):
            en = min(st + 4096, zp.shape[0])
            yp[st:en] = tlo.g0_perp_batch(zp[st:en], eta0=eta_f, pts=pts_f)[:, 0, :] @ CO_bas
            ym[st:en] = tlo.g0_perp_batch(zm[st:en], eta0=eta_f, pts=pts_f)[:, 0, :] @ CO_bas
        yp = yp.reshape(A_anc, k * k, co_dim)
        ym = ym.reshape(A_anc, k * k, co_dim)
        # Apply P_a ONLY to the first c_dim coordinates; O_bas coordinates are ALREADY exact!
        yp[:, :, :c_dim] = np.einsum("aij,akj->aki", P_a, yp[:, :, :c_dim])
        ym[:, :, :c_dim] = np.einsum("aij,akj->aki", P_a, ym[:, :, :c_dim])
        avg = 0.5 * (yp + ym)
        avg -= avg[:, :k, :].mean(axis=1, keepdims=True)
        odd = 0.5 * (yp[:, :k, :] - ym[:, :k, :])
        diag_tr0 = (2.0 * rho2 / (t_cur * t_cur)) * np.einsum("kd,akc->dac", Q_d0, avg[:, :k, :])
        off_iso = (math.sqrt(2.0) * rho2 / (t_cur * t_cur)) * np.transpose(
            avg[:, k::2, :] - avg[:, k + 1::2, :], (1, 0, 2)
        )
        return np.concatenate([diag_tr0, off_iso], axis=0), (rho / t_cur) * np.transpose(odd, (1, 0, 2))

    H1, J1 = meas_CO(t1)
    H2, J2 = meas_CO(t2)
    Y_CO = 2.0 * H2 - H1  # (D_sym0, A_anc, c_dim + o_dim)
    J_CO = 2.0 * J2 - J1  # (k, A_anc, c_dim + o_dim)
    Y_C, Y_O = Y_CO[:, :, :c_dim], Y_CO[:, :, c_dim:]
    J_C, J_O = J_CO[:, :, :c_dim], J_CO[:, :, c_dim:]

    # Step 2a: Exact mode-1 & mode-2 subspaces from projection-free Y_O, plus ONE-STEP closed-form
    #          linear completion of Y_C -> full exact core G in R^{m x m x (c_dim + o_dim)}!
    U1, sv1, _ = np.linalg.svd(Y_O.reshape(D_sym0, A_anc * o_dim), full_matrices=False)
    U2, sv2, _ = np.linalg.svd(np.transpose(Y_O, (1, 0, 2)).reshape(A_anc, D_sym0 * o_dim), full_matrices=False)
    U1_m = U1[:, :m]
    U2_m = U2[:, :m]
    G_O = np.einsum("sp,aq,sac->pqc", U1_m, U2_m, Y_O)  # (m, m, o_dim)
    hosvd_trunc_rel = float(
        np.linalg.norm(Y_O - np.einsum("sp,aq,pqc->sac", U1_m, U2_m, G_O)) / max(float(np.linalg.norm(Y_O)), 1e-20)
    )

    Y_C_comp = np.einsum("sp,sac->pac", U1_m, Y_C)  # (m, A_anc, c_dim)
    H_mc = np.einsum("aq,ar,aik->qirk", U2_m, U2_m, P_a).reshape(m * c_dim, m * c_dim)
    rhs_mc = np.einsum("aq,pac->qcp", U2_m, Y_C_comp).reshape(m * c_dim, m)
    W_C_core = np.linalg.solve(H_mc + 1e-13 * np.eye(m * c_dim, dtype=np.float64), rhs_mc).reshape(m, c_dim, m)
    G_C = np.transpose(W_C_core, (2, 0, 1))  # (m, m, c_dim)
    Y_C_rec = np.einsum("aq,pqc->pac", U2_m, G_C)
    one_step_mc_rel = float(
        np.linalg.norm(np.einsum("aij,paj->pai", P_a, Y_C_rec) - Y_C_comp) / max(float(np.linalg.norm(Y_C_comp)), 1e-20)
    )

    G = np.concatenate([G_C, G_O], axis=2)  # (m, m, c_dim + o_dim), >= 4 complete slices!
    G_norm = max(float(np.linalg.norm(G)), 1e-20)

    # Step 2b: Jennrich + HSA-R1-ALS on exact complete core G
    I_g, J_g, K_g = G.shape
    G1 = G.reshape(I_g, J_g * K_g)
    G2 = np.transpose(G, (1, 0, 2)).reshape(J_g, I_g * K_g)
    G3 = np.transpose(G, (2, 0, 1)).reshape(K_g, I_g * J_g)

    best_rel, best_fac = 1e9, None
    for trial in range(6):
        A_f = rng.normal(size=(I_g, m))
        B_f = rng.normal(size=(J_g, m))
        C_f = rng.normal(size=(K_g, m))
        if trial < 2:
            best_sc, best_R = -1.0, None
            for _ in range(60):
                ga = rng.normal(size=co_dim); gb = rng.normal(size=co_dim)
                Ma = np.tensordot(G, ga, axes=([2], [0]))
                Mb = np.tensordot(G, gb, axes=([2], [0]))
                svb = np.linalg.svd(Mb, compute_uv=False)
                if svb[-1] < 1e-9 * svb[0]:
                    continue
                ev, evec = np.linalg.eig(np.linalg.solve(Mb, Ma))
                if np.max(np.abs(ev.imag)) > 1e-3 * max(1.0, float(np.max(np.abs(ev.real)))):
                    continue
                re = np.sort(ev.real)
                sc = (float(np.min(np.diff(re))) / max(float(re[-1] - re[0]), 1e-12)) * (svb[-1] / svb[0])
                if sc > best_sc:
                    best_sc, best_R = sc, evec.real
            if best_R is not None:
                B_f = np.linalg.pinv(best_R).T
                G_unb = np.einsum("pqc,qj->pjc", G, best_R)
                A_f = np.column_stack([np.linalg.svd(G_unb[:, j, :], full_matrices=False)[0][:, 0] for j in range(m)])
                C_f = np.column_stack([np.linalg.svd(G_unb[:, j, :], full_matrices=False)[2][0] for j in range(m)])
        A_f /= np.maximum(np.linalg.norm(A_f, axis=0, keepdims=True), 1e-30)
        B_f /= np.maximum(np.linalg.norm(B_f, axis=0, keepdims=True), 1e-30)
        prev = 1e9
        for it in range(250):
            KR_bc = np.einsum("jr,kr->jkr", B_f, C_f).reshape(J_g * K_g, m)
            A_f = np.linalg.solve((B_f.T @ B_f) * (C_f.T @ C_f) + 1e-13 * np.eye(m), (G1 @ KR_bc).T).T
            if it >= 5 and it % 5 == 0 and it < 220:
                A_p, _ = _project_rank1_tr0(U1_m @ A_f, k, Q_d0, io, jo)
                A_f = U1_m.T @ A_p
            A_f /= np.maximum(np.linalg.norm(A_f, axis=0, keepdims=True), 1e-30)
            KR_ac = np.einsum("ir,kr->ikr", A_f, C_f).reshape(I_g * K_g, m)
            B_f = np.linalg.solve((A_f.T @ A_f) * (C_f.T @ C_f) + 1e-13 * np.eye(m), (G2 @ KR_ac).T).T
            B_f /= np.maximum(np.linalg.norm(B_f, axis=0, keepdims=True), 1e-30)
            KR_ab = np.einsum("ir,jr->ijr", A_f, B_f).reshape(I_g * J_g, m)
            C_f = np.linalg.solve((A_f.T @ A_f) * (B_f.T @ B_f) + 1e-13 * np.eye(m), (G3 @ KR_ab).T).T
            if (it + 1) % 10 == 0:
                rel = float(np.linalg.norm(G - np.einsum("ir,jr,kr->ijk", A_f, B_f, C_f)) / G_norm)
                if rel < 1e-9 or (abs(prev - rel) < 1e-10 and it > 30):
                    break
                prev = rel
        rel = float(np.linalg.norm(G - np.einsum("ir,jr,kr->ijk", A_f, B_f, C_f)) / G_norm)
        if rel < best_rel:
            best_rel, best_fac = rel, (A_f, B_f, C_f)
        if rel < 1e-5:
            break

    Af, Bf, _ = best_fac
    _, U_T_hat = _project_rank1_tr0(U1_m @ Af, k, Q_d0, io, jo)
    S_rec = U2_m @ Bf  # (A_anc, m)

    # Step 3a: Fit spherical sigma'' profile in R^{c_dim} (c_dim in {3, 4}) -> (w_C_tilde, b_tilde)
    W_C_rec = np.empty((m, c_dim), dtype=np.float64)
    b_rec = np.empty(m, dtype=np.float64)
    prof_rels = []
    for j in range(m):
        W_C_rec[j], b_rec[j], pr_j = _fit_spherical_d2_profile(anc_loc, S_rec[:, j], act_name, rng)
        prof_rels.append(pr_j)

    # Step 3b: Zero-extra-query 1st/2nd-derivative lifting across ALL (c_dim + o_dim >= 4) coords!
    S_arg = anc_loc @ W_C_rec.T + b_rec[None, :]
    F_d0, P_d1, Q_d2, _ = gelu_derivs(S_arg, act_name)
    Phi1 = np.hstack([P_d1, np.ones((A_anc, 1), dtype=np.float64)])  # (A_anc, m + 1)

    # O_bas (unprojected)
    X2_O = np.linalg.lstsq(Q_d2, np.transpose(Y_O, (1, 0, 2)).reshape(A_anc, D_sym0 * o_dim), rcond=None)[0].reshape(
        m, D_sym0, o_dim
    )
    X1_O = np.linalg.lstsq(Phi1, np.transpose(J_O, (1, 0, 2)).reshape(A_anc, k * o_dim), rcond=None)[0][:m].reshape(
        m, k, o_dim
    )
    # C_bas (P_a-projected normal equations, closed-form!)
    H2_c = np.einsum("aq,ar,aik->qirk", Q_d2, Q_d2, P_a).reshape(m * c_dim, m * c_dim)
    rhs2_c = np.einsum("aq,sac->qcs", Q_d2, Y_C).reshape(m * c_dim, D_sym0)
    X2_C = np.linalg.solve(H2_c + 1e-13 * np.eye(m * c_dim), rhs2_c).reshape(m, c_dim, D_sym0).transpose(0, 2, 1)

    H1_c = np.einsum("aq,ar,aik->qirk", Phi1, Phi1, P_a).reshape((m + 1) * c_dim, (m + 1) * c_dim)
    rhs1_c = np.einsum("aq,kac->qck", Phi1, J_C).reshape((m + 1) * c_dim, k)
    X1_C = np.linalg.solve(H1_c + 1e-13 * np.eye((m + 1) * c_dim), rhs1_c).reshape(m + 1, c_dim, k)[:m].transpose(0, 2, 1)

    X2_all = np.concatenate([X2_C, X2_O], axis=2)  # (m, D_sym0, co_dim)
    X1_all = np.concatenate([X1_C, X1_O], axis=2)  # (m, k, co_dim)

    s2 = math.sqrt(2.0)
    W_T_rec = np.empty((m, k), dtype=np.float64)
    for j in range(m):
        u_hat = U_T_hat[j]
        v0 = np.concatenate([Q_d0.T @ (u_hat * u_hat), s2 * u_hat[io] * u_hat[jo]])
        vec2 = (v0 @ X2_all[j]) / max(float(np.dot(v0, v0)), 1e-30)
        vec1 = u_hat @ X1_all[j]
        s_norm = float(np.dot(vec2, vec1) / max(float(np.dot(vec1, vec1)), 1e-30))
        W_T_rec[j] = s_norm * u_hat

    # Step 3c: Projection-free T_bas^T G_0^perp(c_a) -> exact a_T, plus o_dim O_bas 1st-derivs -> exact signed w_O!
    Y0_T = tlo.g0_perp_batch(anc_p[:, None, :], eta0=eta_f, pts=pts_f)[:, 0, :] @ T_bas  # (A_anc, k)
    Phi0 = np.hstack([F_d0, anc_loc, np.ones((A_anc, 1), dtype=np.float64)])
    A_T_rec = np.linalg.lstsq(Phi0, Y0_T, rcond=None)[0][:m, :]  # (m, k)

    def meas_dO_on_T(t_cur: float) -> np.ndarray:
        rho = math.sqrt(1.0 + (t_cur * t_cur) / float(d))
        E_O = O_bas.T  # (o_dim, p)
        zp = ((anc_p[:, None, :] + t_cur * E_O[None, :, :]) / rho).reshape(-1, 1, p)
        zm = ((anc_p[:, None, :] - t_cur * E_O[None, :, :]) / rho).reshape(-1, 1, p)
        yp = tlo.g0_perp_batch(zp, eta0=eta_f, pts=pts_f)[:, 0, :] @ T_bas
        ym = tlo.g0_perp_batch(zm, eta0=eta_f, pts=pts_f)[:, 0, :] @ T_bas
        odd = 0.5 * (yp - ym).reshape(A_anc, o_dim, k)
        return (rho / t_cur) * odd

    J_T = 2.0 * meas_dO_on_T(t2) - meas_dO_on_T(t1)  # (A_anc, o_dim, k)
    X_O = np.linalg.lstsq(Phi1, J_T.reshape(A_anc, o_dim * k), rcond=None)[0][:m].reshape(m, o_dim, k)
    W_O_rec = np.empty((m, o_dim), dtype=np.float64)
    for j in range(m):
        at = A_T_rec[j]
        at_n2 = max(float(np.dot(at, at)), 1e-30)
        W_O_rec[j] = (X_O[j] @ at) / at_n2

    W_init = W_T_rec @ T_bas.T + W_C_rec @ C_bas.T + W_O_rec @ O_bas.T  # (m, p)

    # Step 4: Fast Direct-G0^perp Linear Output Solve + Stage 3 Exact Linear Sign Disambiguation
    #         + Sign-Locked Direct-G0^perp Analytic L-BFGS-B Polish!
    Nz = max(240, int(math.ceil(4.5 * m)) + 2 * p)
    Z = rng.normal(size=(Nz, p))
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    Y_raw = tlo.g0_perp_batch(Z[:, None, :], eta0=eta_f, pts=pts_f)[:, 0, :]
    attn_single = Z @ M_sum_attn.T
    attn_perp = attn_single - (np.sum(attn_single * Z, axis=1, keepdims=True) / float(d)) * Z
    Y_ffn = Y_raw - attn_perp
    Y_norm = max(float(np.linalg.norm(Y_ffn)), 1e-20)

    def proj_J(V: np.ndarray) -> np.ndarray:
        return V - (np.sum(V * Z, axis=1, keepdims=True) / float(d)) * Z

    S0 = Z @ W_init.T + b_rec[None, :]
    F0, _, _, _ = gelu_derivs(S0, act_name)
    n_lin = m + p + 1
    Phi_lin = np.hstack([F0, Z, np.ones((Nz, 1), dtype=np.float64)])

    def lin_lg(th: np.ndarray) -> Tuple[float, np.ndarray]:
        C = th.reshape(n_lin, p)
        diff = proj_J(Phi_lin @ C) - Y_ffn
        loss = 0.5 * float(np.sum(diff * diff))
        gC = Phi_lin.T @ proj_J(diff)
        return loss, gC.ravel()

    C0 = np.linalg.lstsq(Phi_lin, Y_ffn, rcond=None)[0]
    res_lin = minimize(lin_lg, C0.ravel(), method="L-BFGS-B", jac=True,
                       options={"maxiter": 600, "maxcor": 25, "ftol": 1e-30, "gtol": 1e-14})
    C_sol = res_lin.x.reshape(n_lin, p)
    A_init = C_sol[:m, :]
    L_rem_init = C_sol[m : m + p, :].T
    c_init = C_sol[m + p, :]
    init_rel = float(np.linalg.norm(proj_J(Phi_lin @ C_sol) - Y_ffn) / Y_norm)

    def pack_pre(W_m, b_v, A_m, L_m, c_v):
        return np.concatenate([W_m.ravel(), b_v.ravel(), A_m.ravel(), L_m.ravel(), c_v.ravel()])

    def unpack_pre(th):
        pos = 0
        W_m = th[pos : pos + m * p].reshape(m, p); pos += m * p
        b_v = th[pos : pos + m]; pos += m
        A_m = th[pos : pos + m * p].reshape(m, p); pos += m * p
        L_m = th[pos : pos + p * p].reshape(p, p); pos += p * p
        c_v = th[pos : pos + p]
        return W_m, b_v, A_m, L_m, c_v

    def lg_pre(th):
        W_m, b_v, A_m, L_m, c_v = unpack_pre(th)
        S = Z @ W_m.T + b_v[None, :]
        f0, f1, _, _ = gelu_derivs(S, act_name)
        raw = f0 @ A_m + Z @ L_m.T + c_v[None, :]
        diff = proj_J(raw) - Y_ffn
        loss = 0.5 * float(np.sum(diff * diff))
        d_raw = proj_J(diff)
        g_A = f0.T @ d_raw
        g_L = d_raw.T @ Z
        g_c = np.sum(d_raw, axis=0)
        d_S = (d_raw @ A_m.T) * f1
        g_W = d_S.T @ Z
        g_b = np.sum(d_S, axis=0)
        return loss, pack_pre(g_W, g_b, g_A, g_L, g_c)

    res_pre = minimize(lg_pre, pack_pre(W_init, b_rec, A_init, L_rem_init, c_init),
                       method="L-BFGS-B", jac=True,
                       options={"maxiter": 600, "maxcor": 25, "ftol": 1e-30, "gtol": 1e-14})
    W_p, b_p, A_p, L_p, c_p = unpack_pre(res_pre.x)
    pre_sign_rel = float(math.sqrt(2.0 * res_pre.fun) / Y_norm)

    # ------------------------------------------------------------------
    # STAGE 3: Exact Linear Sign Disambiguation (sigma(-s) = sigma(s) - s)
    # ------------------------------------------------------------------
    S_p = Z @ W_p.T + b_p[None, :]
    F_p, _, _, _ = gelu_derivs(S_p, act_name)
    R_sign = Y_ffn - proj_J(F_p @ A_p)
    D_sign = np.empty((Nz * p, m + p), dtype=np.float64)
    Zw = Z @ W_p.T
    for j in range(m):
        col_j = proj_J(-Zw[:, j : j + 1] * A_p[j : j + 1, :])
        D_sign[:, j] = col_j.ravel()
    I_p = np.eye(p, dtype=np.float64)
    for q_idx in range(p):
        e_q = np.broadcast_to(I_p[q_idx : q_idx + 1, :], (Nz, p))
        D_sign[:, m + q_idx] = proj_J(e_q).ravel()

    sol_sign = np.linalg.lstsq(D_sign, R_sign.ravel(), rcond=None)[0]
    delta_cont = sol_sign[:m]
    delta_bin = (delta_cont > 0.5).astype(np.float64)
    sign_max_dist = float(np.max(np.abs(delta_cont - delta_bin)))
    sign_rel_res = float(
        np.linalg.norm(D_sign[:, :m] @ delta_bin + D_sign[:, m:] @ sol_sign[m:] - R_sign.ravel())
        / max(float(np.linalg.norm(R_sign)), 1e-30)
    )

    sgn_vec = np.where(delta_bin > 0.5, -1.0, 1.0)
    W_s = W_p * sgn_vec[:, None]
    b_s = b_p * sgn_vec
    c_s = sol_sign[m:] + np.sum((delta_bin * b_p)[:, None] * A_p, axis=0)

    def pack_post(W_m, b_v, A_m, c_v):
        return np.concatenate([W_m.ravel(), b_v.ravel(), A_m.ravel(), c_v.ravel()])

    def unpack_post(th):
        pos = 0
        W_m = th[pos : pos + m * p].reshape(m, p); pos += m * p
        b_v = th[pos : pos + m]; pos += m
        A_m = th[pos : pos + m * p].reshape(m, p); pos += m * p
        c_v = th[pos : pos + p]
        return W_m, b_v, A_m, c_v

    def lg_post(th):
        W_m, b_v, A_m, c_v = unpack_post(th)
        S = Z @ W_m.T + b_v[None, :]
        f0, f1, _, _ = gelu_derivs(S, act_name)
        raw = f0 @ A_m + c_v[None, :]
        diff = proj_J(raw) - Y_ffn
        loss = 0.5 * float(np.sum(diff * diff))
        d_raw = proj_J(diff)
        g_A = f0.T @ d_raw
        g_c = np.sum(d_raw, axis=0)
        d_S = (d_raw @ A_m.T) * f1
        g_W = d_S.T @ Z
        g_b = np.sum(d_S, axis=0)
        return loss, pack_post(g_W, g_b, g_A, g_c)

    res_post = minimize(lg_post, pack_post(W_s, b_s, A_p, c_s),
                        method="L-BFGS-B", jac=True,
                        options={"maxiter": 2200, "maxcor": 45, "ftol": 1e-31, "gtol": 1e-14})
    W_fin, b_fin, A_fin, c_fin = unpack_post(res_post.x)
    post_sign_rel = float(math.sqrt(2.0 * res_post.fun) / Y_norm)

    units = [{"w": W_fin[j].copy(), "b": float(b_fin[j]), "a": A_fin[j].copy()} for j in range(m)]
    diag = {
        "k": k,
        "c_dim": c_dim,
        "o_dim": o_dim,
        "A_anc": A_anc,
        "t_val": t_val,
        "hosvd_trunc_rel": hosvd_trunc_rel,
        "one_step_mc_rel": one_step_mc_rel,
        "cp_rel_residual": best_rel,
        "profile_max_rel": float(max(prof_rels)),
        "direct_g0_init_rel": init_rel,
        "direct_g0_pre_sign_rel": pre_sign_rel,
        "sign_max_dist_to_binary": sign_max_dist,
        "sign_rel_res": sign_rel_res,
        "direct_g0_post_sign_rel": post_sign_rel,
        "c_total_est": c_fin.copy(),
    }
    return units, diag


def stage2_and_3_recover_ffn_fp64(
    tlo: TangentLimitFP64Oracle,
    heads: List[Dict[str, np.ndarray]],
    *,
    seed: int = 401,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Recover all M (overcomplete) FFN units with exact signs behind Final LN / Tied LM Head."""
    cfg = tlo.oracle.config
    p, m = int(cfg.p), int(cfg.total_neurons)
    q_before = tlo.oracle.calls
    M_sum_attn = sum((hd["M"] for hd in heads), np.zeros((p, p), dtype=np.float64))
    k, c_dim, o_dim, A_anc, t_val = select_ffn_hyperparams(p, m)

    best_units, best_diag = None, None
    for attempt in range(3):
        rng = np.random.default_rng(seed + 1009 * attempt)
        cur_A = A_anc if attempt == 0 else int(math.ceil(A_anc * 1.25))
        units, diag = _recover_ffn_once(tlo, M_sum_attn, rng, k, c_dim, o_dim, cur_A, t_val)
        diag["attempts"] = attempt + 1
        if best_diag is None or diag["direct_g0_post_sign_rel"] < best_diag["direct_g0_post_sign_rel"]:
            best_units, best_diag = units, diag
        if diag["direct_g0_post_sign_rel"] <= 5e-7 and diag["sign_max_dist_to_binary"] <= 2e-2:
            break

    best_diag["queries_total"] = tlo.oracle.calls - q_before
    if best_diag["direct_g0_post_sign_rel"] > 1e-3 or best_diag["sign_max_dist_to_binary"] > 0.15:
        raise FFNRecoveryError(
            f"FFN Stage 2/3 failed public verification: post_sign_rel={best_diag['direct_g0_post_sign_rel']:.3e}, "
            f"sign_dist={best_diag['sign_max_dist_to_binary']:.3e}"
        )
    return best_units, best_diag
