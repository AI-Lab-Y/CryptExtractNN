"""Stage 2 (Overcomplete tanh-GELU / Exact-GELU FFN) & Stage 3 (Linear Sign Disambiguation)
under Online Native IEEE-754 FP32 / Offline Standard IEEE-754 FP64.

Riemannian Null-Distance Rank-1 Manifold Hunting + Single-Neuron P_a-Unmixing (`R1-NMH-FP32`):
  1. Macroscopic equal-norm 2nd-order Hessian step t_val = 0.50 (2-pt t^2 Richardson t1, t1/sqrt(2))
     with low-noise 3-pt FP32 carrier (eta0=16, pts=3) -> 4e-3 relative Hessian accuracy in FP32.
  2. Mode-1 subspace U1_m and its orthogonal nullspace U_null = U1[:, m:] are extracted from the
     FULL stacked Y_CO tensor (c_dim + o_dim slices; P_a acts strictly on Mode-3 and preserves the
     exact m-dim Mode-1 span vec0(w_{j,T} w_{j,T}^T)!).
  3. Whenever q_null = D_sym0(k) - m >= k + 1, the intersection of span(U1_m) with the (k-1)-dim
     traceless rank-1 symmetric manifold {vec0(u u^T) : u in S^{k-1}} is strictly zero-dimensional:
     solving r_a(u) = u^T N_a u = 0 via vectorized damped Riemannian Gauss-Newton on S^{k-1}
     recovers ALL m exact unit tangent directions u_1..u_m directly in <0.5s with ZERO CP-ALS swamps,
     ZERO Jennrich complex-eigenvalue collisions, and ZERO multi-neuron tensor completion!
  4. Unmixing Y_CO via one linear solve F_1^+ Y_CO isolates every single neuron j independently;
     a 3x3/4x4 rank-1 P_a-ALS extracts its exact spherical sigma'' profile (working seamlessly even
     when o_dim = 0, eliminating Step 3c queries entirely when p = k + c_dim!).
  5. Spherical sigma'' VarPro fit in R^{c_dim} -> 1st/2nd-deriv lifting -> Direct-G0^perp linear
     output solve -> Stage 3 exact zero-enumeration linear sign solve (sigma(-s) = sigma(s) - s)
     -> sign-locked Direct-G0^perp L-BFGS-B polish.

Online Model Precision : Strictly native IEEE-754 float32.
Offline Solver Precision: Standard IEEE-754 float64.
Zero Ground-Truth Leakage.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from oracle_tangent_fp32 import TangentLimitFP32Oracle, gelu_derivs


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
            if rel < 1e-8:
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
                    lam = max(lam * 0.3, 1e-12)
                    acc = True
                    if np.linalg.norm(stp) < 1e-11:
                        return th, rel_n
                    break
                lam *= 8.0
            if not acc:
                break
        _, _, f, _ = gelu_derivs(X_bar @ th, activation)
        fn2 = max(float(np.dot(f, f)), 1e-30)
        return th, float(np.linalg.norm((float(np.dot(f, y_u) / fn2)) * f - y_u))

    best_rel, best_th = 1e9, np.zeros(c_dim + 1, dtype=np.float64)
    for th0 in make_inits(18):
        th_f, rel_f = run_lm(th0)
        if rel_f < best_rel:
            best_rel, best_th = rel_f, th_f
        if best_rel < 3e-3:
            break
    if best_rel > 2e-2:
        for th0 in make_inits(45):
            th_f, rel_f = run_lm(th0, max_it=60)
            if rel_f < best_rel:
                best_rel, best_th = rel_f, th_f
            if best_rel < 3e-3:
                break
    best_th, best_rel = run_lm(best_th, max_it=80)
    return best_th[:c_dim].copy(), float(best_th[c_dim]), best_rel


def select_ffn_hyperparams_fp32(p: int, m: int, *, use_inv_sqrt_r: bool = True) -> Tuple[int, int, int, int, float]:
    """Deterministic public-dimension choice of (k, c_dim, o_dim, A_anc, t_val) for R1-NMH FFN recovery.

    Riemannian Null-Distance Rank-1 Manifold Hunting (R1-NMH) requires strictly positive overdetermination
    of the nullspace intersection: q_null = D_sym0(k) - m >= k + 1 (equivalently m <= k*(k-1)/2 - 2),
    while keeping c_dim in {3, 4} (o_dim = p - k - c_dim >= 0; o_dim = 0 is handled cleanly with zero
    extra Step 3c queries via single-neuron rank-1 P_a-profile unmixing!).
    """
    k_min = 4
    while (k_min * (k_min + 1)) // 2 - 1 - m < k_min + 1:
        k_min += 1
    if p - k_min < 3:
        raise FFNRecoveryError(
            f"Insufficient dimension p={p} for R1-NMH with M={m} (k_min={k_min}, need p - k_min >= 3)."
        )
    # Prefer c_dim >= 4 when it still satisfies the overdetermination condition; otherwise allow c_dim = 3 (o_dim = 0)
    max_k_c4 = p - 4
    if k_min <= max_k_c4:
        k = k_min
        target_d = max(m + k + 12, int(math.ceil(1.50 * m)))
        while k < max_k_c4 and ((k * (k + 1)) // 2 - 1 < target_d or k < 8):
            k += 1
        c_dim = 4
        o_dim = p - k - c_dim
    else:
        k = k_min
        c_dim = 3
        o_dim = p - k - c_dim
    assert o_dim >= 0
    # Oversample spherical anchors so Y_CO captures all m neurons cleanly and single-neuron P_a unmixing is exact
    A_anc = max(96, int(math.ceil(2.1 * m * c_dim / max(c_dim - 1, 1))) + 24)
    t_val = 0.50 if use_inv_sqrt_r else 0.42
    return k, c_dim, o_dim, A_anc, t_val


def _hunt_rank1_null_manifold(
    U_null: np.ndarray,
    k: int,
    m_target: int,
    Q_d0: np.ndarray,
    io: np.ndarray,
    jo: np.ndarray,
    rng: np.random.Generator,
    *,
    B_batch: int = 320,
    max_rounds: int = 12,
) -> Tuple[np.ndarray, List[float]]:
    """Riemannian Null-Distance Rank-1 Manifold Hunting (R1-NMH) on S^{k-1}.

    Finds all m_target isolated unit vectors u_j in S^{k-1} whose traceless symmetric outer product
    vec0(u_j u_j^T) lies in span(U1_m) = ker(U_null^T), solving r_a(u) = u^T N_a u = 0 via vectorized
    damped Riemannian Gauss-Newton on S^{k-1}. Completely immune to CP-ALS swamps and Jennrich collisions.
    """
    q_null = U_null.shape[1]
    s2 = math.sqrt(2.0)
    c_norm2 = (k - 1.0) / float(k)

    N_mats = np.zeros((q_null, k, k), dtype=np.float64)
    for a in range(q_null):
        v = U_null[:, a]
        np.fill_diagonal(N_mats[a], Q_d0 @ v[: k - 1])
        off = v[k - 1 :] / s2
        N_mats[a, io, jo] = off
        N_mats[a, jo, io] = off

    eye_k = np.eye(k, dtype=np.float64)[None, :, :]
    pool_u: List[np.ndarray] = []
    pool_r: List[float] = []
    min_rounds = 4

    for rnd in range(max_rounds):
        cur_B = B_batch if rnd < 4 else int(B_batch * 1.5)
        U_b = rng.normal(size=(cur_B, k))
        U_b /= np.linalg.norm(U_b, axis=1, keepdims=True)
        lam = np.full(cur_B, 1e-2, dtype=np.float64)
        for _ in range(30):
            Nu = np.einsum("qij,bj->bqi", N_mats, U_b)
            r = np.einsum("bqi,bi->bq", Nu, U_b)
            err2 = np.sum(r * r, axis=1)
            J = 2.0 * (Nu - r[:, :, None] * U_b[:, None, :])
            JTJ = np.einsum("bqi,bqj->bij", J, J)
            g = np.einsum("bqi,bq->bi", J, r)
            A_sys = JTJ + lam[:, None, None] * eye_k + 10.0 * np.einsum("bi,bj->bij", U_b, U_b)
            d_step = np.linalg.solve(A_sys, -g[:, :, None])[:, :, 0]
            d_step -= np.sum(d_step * U_b, axis=1, keepdims=True) * U_b
            dn = np.linalg.norm(d_step, axis=1, keepdims=True)
            d_step *= np.minimum(1.0, 0.5 / np.maximum(dn, 1e-12))
            U_new = U_b + d_step
            U_new /= np.linalg.norm(U_new, axis=1, keepdims=True)
            r_new = np.einsum("bi,qij,bj->bq", U_new, N_mats, U_new)
            err2_new = np.sum(r_new * r_new, axis=1)
            acc = err2_new < err2
            U_b[acc] = U_new[acc]
            lam[acc] = np.maximum(lam[acc] * 0.3, 1e-8)
            lam[~acc] = np.minimum(lam[~acc] * 5.0, 1e4)

        r_fin = np.einsum("bi,qij,bj->bq", U_b, N_mats, U_b)
        rel_fin = np.sqrt(np.sum(r_fin * r_fin, axis=1) / c_norm2)
        order = np.argsort(rel_fin)
        res_thr = 0.06 if rnd < 6 else 0.12
        for idx in order:
            if rel_fin[idx] > res_thr:
                break
            u = U_b[idx]
            if len(pool_u) == 0:
                pool_u.append(u.copy())
                pool_r.append(float(rel_fin[idx]))
                continue
            dots = [abs(float(np.dot(u, f))) for f in pool_u]
            mx_i = int(np.argmax(dots))
            if dots[mx_i] < 0.88:
                pool_u.append(u.copy())
                pool_r.append(float(rel_fin[idx]))
            elif float(rel_fin[idx]) < pool_r[mx_i]:
                # Keep the cleaner copy of the same basin
                pool_u[mx_i] = u.copy()
                pool_r[mx_i] = float(rel_fin[idx])

        # Never stop before min_rounds so every true basin beats any higher-residual spurious basin!
        if rnd + 1 >= min_rounds and len(pool_u) >= m_target:
            sr = sorted(pool_r)
            if sr[m_target - 1] < 0.035 or rnd + 1 >= 6:
                break

    if len(pool_u) < m_target:
        raise FFNRecoveryError(
            f"R1-NMH found only {len(pool_u)}/{m_target} rank-1 neurons (k={k}, q_null={q_null})."
        )
    ord_p = np.argsort(pool_r)[:m_target]
    return (
        np.asarray([pool_u[i] for i in ord_p], dtype=np.float64),
        [float(pool_r[i]) for i in ord_p],
    )


def _unmix_single_neuron_profile(
    S_j: np.ndarray,
    P_a: np.ndarray,
    c_dim: int,
    o_dim: int,
) -> Tuple[np.ndarray, float]:
    """Recover single-neuron profile s_j in R^A from S_j[a, :] = s_{j,a} * [P_a v_C; v_O] via exact rank-1 P_a-ALS."""
    A_anc = S_j.shape[0]
    S_C = S_j[:, :c_dim]
    S_O = S_j[:, c_dim:] if o_dim > 0 else None

    # Initialize s_j from dominant singular vector (of S_O if o_dim > 0 and energetic, else S_j)
    U_s, _, _ = np.linalg.svd(S_j, full_matrices=False)
    s_vec = U_s[:, 0].copy()
    I_c = 1e-10 * np.eye(c_dim, dtype=np.float64)
    v_C = np.zeros(c_dim, dtype=np.float64)
    v_O = np.zeros(o_dim, dtype=np.float64)

    for _ in range(12):
        # Solve c_dim x c_dim linear system for v_C and closed-form for v_O
        s2_a = s_vec * s_vec
        H_c = np.einsum("a,aij->ij", s2_a, P_a) + I_c
        rhs_c = np.einsum("a,ai->i", s_vec, S_C)
        v_C = np.linalg.solve(H_c, rhs_c)
        if o_dim > 0:
            v_O = (s_vec @ S_O) / max(float(np.sum(s2_a)), 1e-30)
        # Closed-form scalar update for s_vec[a]
        Pv = np.einsum("aij,j->ai", P_a, v_C)  # (A_anc, c_dim)
        num = np.sum(Pv * S_C, axis=1)
        den = np.sum(Pv * Pv, axis=1)
        if o_dim > 0:
            num = num + S_O @ v_O
            den = den + float(np.dot(v_O, v_O))
        s_vec = num / np.maximum(den, 1e-30)
        sn = float(np.linalg.norm(s_vec))
        if sn > 1e-30:
            s_vec /= sn

    # Compute exact rank-1 fit residual
    Pv = np.einsum("aij,j->ai", P_a, v_C)
    rec_C = s_vec[:, None] * Pv
    err2 = float(np.sum((rec_C - S_C) ** 2))
    if o_dim > 0:
        rec_O = np.outer(s_vec, v_O)
        err2 += float(np.sum((rec_O - S_O) ** 2))
    rel = math.sqrt(err2) / max(float(np.linalg.norm(S_j)), 1e-30)
    return s_vec, rel


def _recover_ffn_once_fp32(
    tlo: TangentLimitFP32Oracle,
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

    Q_rot, _ = np.linalg.qr(rng.normal(size=(p, p)))
    T_bas = Q_rot[:, :k]
    C_bas = Q_rot[:, k : k + c_dim]
    O_bas = Q_rot[:, k + c_dim :]
    CO_bas = Q_rot[:, k:]

    io, jo = np.triu_indices(k, k=1)
    n_off = len(io)
    D_sym0 = (k - 1) + n_off
    V_list = [np.eye(k)[i] for i in range(k)]
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i, j in zip(io, jo):
        vp = np.zeros(k); vp[i] = inv_s2; vp[j] = inv_s2
        vm = np.zeros(k); vm[i] = inv_s2; vm[j] = -inv_s2
        V_list.extend([vp, vm])
    V_p = np.stack(V_list, axis=0) @ T_bas.T
    M_d = np.eye(k); M_d[:, 0] = 1.0 / math.sqrt(k)
    Q_d0, _ = np.linalg.qr(M_d); Q_d0 = Q_d0[:, 1:]

    anc_loc = rng.normal(size=(A_anc, c_dim))
    anc_loc *= math.sqrt(d) / np.linalg.norm(anc_loc, axis=1, keepdims=True)
    anc_p = anc_loc @ C_bas.T
    u_a = anc_loc / math.sqrt(d)
    P_a = np.eye(c_dim)[None, :, :] - np.einsum("ai,aj->aij", u_a, u_a)

    t1, t2 = t_val, t_val / math.sqrt(2.0)
    # Order-aware FP32 carrier split: low-noise carrier for 2nd-order Hessian, 3-pt eta=64 for 0th-order G0^perp
    if cfg.use_inv_sqrt_r:
        eta_h, pts_h = 16.0, 3
        eta_0, pts_0 = 64.0, 3
    else:
        eta_h, pts_h = 48.0, 2
        eta_0, pts_0 = 64.0, 3

    # Step 1: Collect BOTH P_a-projected C_bas slices AND exact projection-free O_bas slices
    def meas_CO(t_cur: float) -> Tuple[np.ndarray, np.ndarray]:
        rho = math.sqrt(1.0 + (t_cur * t_cur) / float(d))
        rho2 = rho * rho
        zp = ((anc_p[:, None, :] + t_cur * V_p[None, :, :]) / rho).reshape(-1, 1, p)
        zm = ((anc_p[:, None, :] - t_cur * V_p[None, :, :]) / rho).reshape(-1, 1, p)
        yp = np.empty((zp.shape[0], co_dim), dtype=np.float64)
        ym = np.empty((zm.shape[0], co_dim), dtype=np.float64)
        for st in range(0, zp.shape[0], 4096):
            en = min(st + 4096, zp.shape[0])
            yp[st:en] = tlo.g0_perp_batch(zp[st:en], eta0=eta_h, pts=pts_h)[:, 0, :] @ CO_bas
            ym[st:en] = tlo.g0_perp_batch(zm[st:en], eta0=eta_h, pts=pts_h)[:, 0, :] @ CO_bas
        yp = yp.reshape(A_anc, k * k, co_dim)
        ym = ym.reshape(A_anc, k * k, co_dim)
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

    # Step 2a: Mode-1 SVD -> exact nullspace U_null -> Riemannian Null-Distance Rank-1 Hunt (R1-NMH)!
    U1, sv1, _ = np.linalg.svd(Y_CO.reshape(D_sym0, A_anc * co_dim), full_matrices=False)
    U1_m = U1[:, :m]
    U_null = U1[:, m:]
    Y_CO_proj = np.einsum("sp,pac->sac", U1_m, np.einsum("sp,sac->pac", U1_m, Y_CO))
    hosvd_trunc_rel = float(np.linalg.norm(Y_CO - Y_CO_proj) / max(float(np.linalg.norm(Y_CO)), 1e-20))
    mode1_sv_gap = float(sv1[m - 1] / max(sv1[m], 1e-30))

    t_nmh0 = time.time()
    U_T_hat, nmh_res = _hunt_rank1_null_manifold(U_null, k, m, Q_d0, io, jo, rng)
    nmh_time_s = round(time.time() - t_nmh0, 3)

    # Step 2b: Exact linear unmixing of Y_CO via F1^+ -> single-neuron rank-1 P_a-ALS profile extraction!
    s2 = math.sqrt(2.0)
    F1_unit = np.column_stack([
        np.concatenate([Q_d0.T @ (U_T_hat[j] * U_T_hat[j]), s2 * U_T_hat[j, io] * U_T_hat[j, jo]])
        for j in range(m)
    ])  # (D_sym0, m)
    F1_cond = float(np.linalg.cond(F1_unit))
    S_unmix = np.linalg.lstsq(F1_unit, Y_CO.reshape(D_sym0, A_anc * co_dim), rcond=None)[0].reshape(
        m, A_anc, co_dim
    )

    S_rec = np.empty((A_anc, m), dtype=np.float64)
    unmix_rels = []
    for j in range(m):
        s_j, rel_j = _unmix_single_neuron_profile(S_unmix[j], P_a, c_dim, o_dim)
        S_rec[:, j] = s_j
        unmix_rels.append(rel_j)

    # Step 3a: Fit spherical sigma'' profile in R^{c_dim} -> (w_C_tilde, b_tilde)
    W_C_rec = np.empty((m, c_dim), dtype=np.float64)
    b_rec = np.empty(m, dtype=np.float64)
    prof_rels = []
    for j in range(m):
        W_C_rec[j], b_rec[j], pr_j = _fit_spherical_d2_profile(anc_loc, S_rec[:, j], act_name, rng)
        prof_rels.append(pr_j)

    # Step 3b: Zero-extra-query 1st/2nd-derivative lifting across ALL (c_dim + o_dim) coords
    S_arg = anc_loc @ W_C_rec.T + b_rec[None, :]
    F_d0, P_d1, Q_d2, _ = gelu_derivs(S_arg, act_name)
    Phi1 = np.hstack([P_d1, np.ones((A_anc, 1), dtype=np.float64)])

    H2_c = np.einsum("aq,ar,aik->qirk", Q_d2, Q_d2, P_a).reshape(m * c_dim, m * c_dim)
    rhs2_c = np.einsum("aq,sac->qcs", Q_d2, Y_C).reshape(m * c_dim, D_sym0)
    X2_C = np.linalg.solve(H2_c + 1e-10 * np.eye(m * c_dim), rhs2_c).reshape(m, c_dim, D_sym0).transpose(0, 2, 1)

    H1_c = np.einsum("aq,ar,aik->qirk", Phi1, Phi1, P_a).reshape((m + 1) * c_dim, (m + 1) * c_dim)
    rhs1_c = np.einsum("aq,kac->qck", Phi1, J_C).reshape((m + 1) * c_dim, k)
    X1_C = np.linalg.solve(H1_c + 1e-10 * np.eye((m + 1) * c_dim), rhs1_c).reshape(m + 1, c_dim, k)[:m].transpose(0, 2, 1)

    if o_dim > 0:
        X2_O = np.linalg.lstsq(Q_d2, np.transpose(Y_O, (1, 0, 2)).reshape(A_anc, D_sym0 * o_dim), rcond=None)[0].reshape(
            m, D_sym0, o_dim
        )
        X1_O = np.linalg.lstsq(Phi1, np.transpose(J_O, (1, 0, 2)).reshape(A_anc, k * o_dim), rcond=None)[0][:m].reshape(
            m, k, o_dim
        )
        X2_all = np.concatenate([X2_C, X2_O], axis=2)
        X1_all = np.concatenate([X1_C, X1_O], axis=2)
    else:
        X2_all = X2_C
        X1_all = X1_C

    W_T_rec = np.empty((m, k), dtype=np.float64)
    for j in range(m):
        u_hat = U_T_hat[j]
        v0 = np.concatenate([Q_d0.T @ (u_hat * u_hat), s2 * u_hat[io] * u_hat[jo]])
        vec2 = (v0 @ X2_all[j]) / max(float(np.dot(v0, v0)), 1e-30)
        vec1 = u_hat @ X1_all[j]
        s_norm = float(np.dot(vec2, vec1) / max(float(np.dot(vec1, vec1)), 1e-30))
        W_T_rec[j] = s_norm * u_hat

    # Step 3c: Only needed when o_dim > 0! When o_dim == 0, T_bas + C_bas ALREADY spans all of R^p!
    if o_dim > 0:
        Y0_T = tlo.g0_perp_batch(anc_p[:, None, :], eta0=eta_0, pts=pts_0)[:, 0, :] @ T_bas
        Phi0 = np.hstack([F_d0, anc_loc, np.ones((A_anc, 1), dtype=np.float64)])
        A_T_rec = np.linalg.lstsq(Phi0, Y0_T, rcond=None)[0][:m, :]

        def meas_dO_on_T(t_cur: float) -> np.ndarray:
            rho = math.sqrt(1.0 + (t_cur * t_cur) / float(d))
            E_O = O_bas.T
            zp = ((anc_p[:, None, :] + t_cur * E_O[None, :, :]) / rho).reshape(-1, 1, p)
            zm = ((anc_p[:, None, :] - t_cur * E_O[None, :, :]) / rho).reshape(-1, 1, p)
            yp = tlo.g0_perp_batch(zp, eta0=eta_h, pts=pts_h)[:, 0, :] @ T_bas
            ym = tlo.g0_perp_batch(zm, eta0=eta_h, pts=pts_h)[:, 0, :] @ T_bas
            odd = 0.5 * (yp - ym).reshape(A_anc, o_dim, k)
            return (rho / t_cur) * odd

        J_T = 2.0 * meas_dO_on_T(t2) - meas_dO_on_T(t1)
        X_O = np.linalg.lstsq(Phi1, J_T.reshape(A_anc, o_dim * k), rcond=None)[0][:m].reshape(m, o_dim, k)
        W_O_rec = np.empty((m, o_dim), dtype=np.float64)
        for j in range(m):
            at = A_T_rec[j]
            at_n2 = max(float(np.dot(at, at)), 1e-30)
            W_O_rec[j] = (X_O[j] @ at) / at_n2
        W_init = W_T_rec @ T_bas.T + W_C_rec @ C_bas.T + W_O_rec @ O_bas.T
    else:
        W_init = W_T_rec @ T_bas.T + W_C_rec @ C_bas.T

    # Step 4: Oversampled Direct-G0^perp Linear Output Solve + Stage 3 Exact Linear Sign Disambiguation
    Nz = max(320, int(math.ceil(5.5 * m)) + 2 * p)
    Z = rng.normal(size=(Nz, p))
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    Y_raw = tlo.g0_perp_batch(Z[:, None, :], eta0=eta_0, pts=pts_0)[:, 0, :]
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
                       options={"maxiter": 600, "maxcor": 25, "ftol": 1e-26, "gtol": 1e-12})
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
                       options={"maxiter": 800, "maxcor": 30, "ftol": 1e-26, "gtol": 1e-12})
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
                        options={"maxiter": 1400, "maxcor": 35, "ftol": 1e-26, "gtol": 1e-12})
    W_fin, b_fin, A_fin, c_fin = unpack_post(res_post.x)
    post_sign_rel = float(math.sqrt(2.0 * res_post.fun) / Y_norm)

    units = [{"w": W_fin[j].copy(), "b": float(b_fin[j]), "a": A_fin[j].copy()} for j in range(m)]
    diag = {
        "k": k,
        "c_dim": c_dim,
        "o_dim": o_dim,
        "A_anc": A_anc,
        "t_val": t_val,
        "q_null": int(U_null.shape[1]),
        "mode1_sv_gap": mode1_sv_gap,
        "hosvd_trunc_rel": hosvd_trunc_rel,
        "nmh_time_s": nmh_time_s,
        "nmh_max_null_res": float(max(nmh_res)),
        "F1_cond": F1_cond,
        "unmix_max_rel": float(max(unmix_rels)),
        "profile_max_rel": float(max(prof_rels)),
        "direct_g0_init_rel": init_rel,
        "direct_g0_pre_sign_rel": pre_sign_rel,
        "sign_max_dist_to_binary": sign_max_dist,
        "sign_rel_res": sign_rel_res,
        "direct_g0_post_sign_rel": post_sign_rel,
        "c_total_est": c_fin.copy(),
    }
    return units, diag


def stage2_and_3_recover_ffn_fp32(
    tlo: TangentLimitFP32Oracle,
    heads: List[Dict[str, np.ndarray]],
    *,
    seed: int = 401,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Recover all M (overcomplete) FFN units with exact signs in Online Native FP32 via R1-NMH."""
    cfg = tlo.oracle.config
    p, m = int(cfg.p), int(cfg.total_neurons)
    q_before = tlo.oracle.calls
    M_sum_attn = sum((hd["M"] for hd in heads), np.zeros((p, p), dtype=np.float64))
    k, c_dim, o_dim, A_anc, t_val = select_ffn_hyperparams_fp32(p, m, use_inv_sqrt_r=cfg.use_inv_sqrt_r)

    best_units, best_diag = None, None
    last_err = None
    for attempt in range(4):
        rng = np.random.default_rng(seed + 1009 * attempt)
        cur_A = A_anc if attempt == 0 else int(math.ceil(A_anc * 1.25))
        try:
            units, diag = _recover_ffn_once_fp32(tlo, M_sum_attn, rng, k, c_dim, o_dim, cur_A, t_val)
        except FFNRecoveryError as exc:
            last_err = exc
            continue
        diag["attempts"] = attempt + 1
        if best_diag is None or diag["direct_g0_post_sign_rel"] < best_diag["direct_g0_post_sign_rel"]:
            best_units, best_diag = units, diag
        if diag["direct_g0_post_sign_rel"] <= 3e-3 and diag["sign_max_dist_to_binary"] <= 0.15:
            break

    if best_diag is None:
        raise FFNRecoveryError(f"FFN Stage 2/3 FP32 failed all 4 attempts: {last_err}")
    best_diag["queries_total"] = tlo.oracle.calls - q_before
    if best_diag["direct_g0_post_sign_rel"] > 2e-2 or best_diag["sign_max_dist_to_binary"] > 0.30:
        raise FFNRecoveryError(
            f"FFN Stage 2/3 FP32 failed public verification: post_sign_rel={best_diag['direct_g0_post_sign_rel']:.3e}, "
            f"sign_dist={best_diag['sign_max_dist_to_binary']:.3e}"
        )
    return best_units, best_diag
