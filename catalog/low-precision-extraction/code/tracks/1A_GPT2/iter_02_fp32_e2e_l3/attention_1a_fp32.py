"""Stage 1: No-RoPE Full-Bias Multi-Head Attention Recovery (OV + QK) under Online Native FP32 / Offline FP64.

Adapts SA-HSI (Stage 1A) + {y_q, y_m}^perp Gauss-Markov Fisher-WLS & Zero-Query Rank-r Lifting (Stage 1B)
to Online Native IEEE-754 FP32 optimal-SNR finite-radius windows:
  - Order-aware carrier split: low-noise 2-pt carrier (eta_h=48/64, pts_h=2) for 2nd-order SA-HSI Hessians
    and high-accuracy 3-pt carrier (eta_0=64, pts_0=3) for 0th-order G0^perp readouts.
  - Macroscopic 2-pt t^2 Richardson Hessian step schedule (tau in [0.42, 0.56] for standard 1/sqrt(r),
    [0.22, 0.30] for unscaled Phase-1) with a zero-leakage Stage 1A early-rejection gate.
  - Full-sphere / active-angle sampling & relaxed FP32 readout filtering + joint rank-r L-BFGS-B polish.

Online Model Precision : Strictly native IEEE-754 float32.
Offline Solver Precision: Standard IEEE-754 float64.
Zero Ground-Truth Leakage.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from oracle_tangent_fp32 import TangentLimitFP32Oracle


def _sym_index_maps(k: int):
    iu, ju = np.triu_indices(k)
    off_mask = iu != ju
    return iu, ju, off_mask


def _vec_sym_full(M: np.ndarray, iu: np.ndarray, ju: np.ndarray, off_mask: np.ndarray) -> np.ndarray:
    v = M[..., iu, ju].copy()
    v[..., off_mask] *= math.sqrt(2.0)
    return v


def _unvec_sym_full(v: np.ndarray, k: int, iu: np.ndarray, ju: np.ndarray, off_mask: np.ndarray) -> np.ndarray:
    M = np.zeros(v.shape[:-1] + (k, k), dtype=np.float64)
    vals = v.copy()
    vals[..., off_mask] /= math.sqrt(2.0)
    M[..., iu, ju] = vals
    M[..., ju, iu] = vals
    return M


def _foobi1_from_full_subspace(
    B_mat: np.ndarray,
    k: int,
    H: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Extract H unit directions g_1..g_H from span{I_k, g_1 g_1^T, ..., g_H g_H^T} via FOOBI-1 + Jacobi JADE."""
    iu, ju, off_mask = _sym_index_maps(k)
    R_sub = B_mat.shape[1]
    mats = [_unvec_sym_full(B_mat[:, r], k, iu, ju, off_mask) for r in range(R_sub)]

    pairs_ij = [(i, j) for i in range(k) for j in range(i + 1, k)]
    n_pairs = len(pairs_ij)
    sym_pairs = [(a, b) for a in range(R_sub) for b in range(a, R_sub)]
    n_sym = len(sym_pairs)

    if n_pairs <= 65:
        quads = [(pairs_ij[a][0], pairs_ij[a][1], pairs_ij[b][0], pairs_ij[b][1])
                 for a in range(n_pairs) for b in range(a, n_pairs)]
    else:
        n_q = min(n_pairs * (n_pairs + 1) // 2, max(2800, 14 * n_sym))
        idx_a = rng.integers(0, n_pairs, size=n_q)
        idx_b = rng.integers(0, n_pairs, size=n_q)
        quads = [(pairs_ij[a][0], pairs_ij[a][1], pairs_ij[b][0], pairs_ij[b][1]) for a, b in zip(idx_a, idx_b)]
    I1 = np.array([q[0] for q in quads])
    J1 = np.array([q[1] for q in quads])
    I2 = np.array([q[2] for q in quads])
    J2 = np.array([q[3] for q in quads])

    Phi = np.empty((len(quads), n_sym), dtype=np.float64)
    for col, (a, b) in enumerate(sym_pairs):
        Ma, Mb = mats[a], mats[b]
        v = Ma[I1, I2] * Mb[J1, J2] + Mb[I1, I2] * Ma[J1, J2] - Ma[I1, J2] * Mb[J1, I2] - Mb[I1, J2] * Ma[J1, I2]
        if a != b:
            v *= 2.0
        Phi[:, col] = v

    _, sv, Vt = np.linalg.svd(Phi, full_matrices=False)
    sv_gap = float(sv[n_sym - H - 1] / max(sv[n_sym - H], 1e-30))
    K_null = Vt[-H:, :]

    Cs = []
    for h in range(H):
        C = np.zeros((R_sub, R_sub), dtype=np.float64)
        for col, (a, b) in enumerate(sym_pairs):
            C[a, b] = C[b, a] = K_null[h, col]
        Cs.append(C)

    if H == 1:
        ev, evec = np.linalg.eigh(Cs[0])
        c_vec = evec[:, int(np.argmax(np.abs(ev)))]
        M0 = sum(c_vec[r] * mats[r] for r in range(R_sub))
        ev_m, evec_m = np.linalg.eigh(M0)
        g = evec_m[:, int(np.argmax(np.abs(ev_m)))]
        return (g / np.linalg.norm(g))[None, :], sv_gap

    Uc, _, _ = np.linalg.svd(np.hstack(Cs), full_matrices=False)
    Uc = Uc[:, :H]
    Cs_red = [Uc.T @ C @ Uc for C in Cs]

    best_V = None
    best_im = 1e9
    for _ in range(30):
        w0 = rng.normal(size=H)
        w1 = rng.normal(size=H)
        M0 = sum(w0[h] * Cs_red[h] for h in range(H))
        M1 = sum(w1[h] * Cs_red[h] for h in range(H))
        if np.linalg.cond(M0) > 1e8:
            continue
        ev, Vc = np.linalg.eig(np.linalg.solve(M0, M1))
        im_max = float(np.max(np.abs(ev.imag)))
        if im_max < best_im:
            best_im = im_max
            cols_r = []
            used = [False] * H
            for i in range(H):
                if used[i]:
                    continue
                if abs(ev[i].imag) < 1e-7:
                    cols_r.append(Vc[:, i].real)
                    used[i] = True
                else:
                    j_best = i
                    for j in range(i + 1, H):
                        if not used[j] and abs(ev[j] - np.conj(ev[i])) < 1e-4 * (1.0 + abs(ev[i])):
                            j_best = j
                            break
                    cols_r.append(Vc[:, i].real)
                    if j_best != i:
                        cols_r.append(Vc[:, i].imag)
                        used[j_best] = True
                    used[i] = True
            V_try = np.column_stack(cols_r[:H])
            if V_try.shape == (H, H) and np.linalg.cond(V_try) < 1e10:
                best_V = V_try
        if best_im < 1e-7:
            break
    if best_V is None:
        best_V = np.eye(H, dtype=np.float64)

    B_wh = best_V.copy()
    B_wh /= np.maximum(np.linalg.norm(B_wh, axis=0, keepdims=True), 1e-30)
    Ms = [B_wh.T @ C @ B_wh for C in Cs_red]
    Q_jac = np.eye(H, dtype=np.float64)
    for _ in range(25):
        changed = False
        for pi in range(H):
            for qi in range(pi + 1, H):
                g1 = np.array([M[pi, pi] - M[qi, qi] for M in Ms])
                g2 = np.array([M[pi, qi] + M[qi, pi] for M in Ms])
                G2 = np.array([[np.dot(g1, g1), np.dot(g1, g2)], [np.dot(g1, g2), np.dot(g2, g2)]])
                _, ev2 = np.linalg.eigh(G2)
                v = ev2[:, 1]
                if v[0] < 0:
                    v = -v
                c_a = math.sqrt(0.5 * (1.0 + v[0]))
                s_a = v[1] / (2.0 * c_a) if c_a > 1e-12 else 0.0
                if abs(s_a) > 1e-11:
                    changed = True
                    for M in Ms:
                        rp = c_a * M[pi, :] + s_a * M[qi, :]
                        rq = -s_a * M[pi, :] + c_a * M[qi, :]
                        M[pi, :], M[qi, :] = rp, rq
                        cp = c_a * M[:, pi] + s_a * M[:, qi]
                        cq = -s_a * M[:, pi] + c_a * M[:, qi]
                        M[:, pi], M[:, qi] = cp, cq
                    qp = c_a * Q_jac[:, pi] + s_a * Q_jac[:, qi]
                    qq = -s_a * Q_jac[:, pi] + c_a * Q_jac[:, qi]
                    Q_jac[:, pi], Q_jac[:, qi] = qp, qq
        if not changed:
            break
    C_coeff = Uc @ np.linalg.pinv(B_wh @ Q_jac).T
    dirs = np.empty((H, k), dtype=np.float64)
    for h in range(H):
        Mh = sum(C_coeff[r, h] * mats[r] for r in range(R_sub))
        evals, evecs = np.linalg.eigh(Mh)
        g = evecs[:, int(np.argmax(np.abs(evals)))]
        dirs[h] = g / np.linalg.norm(g)
    return dirs, sv_gap


def _sample_multiradius_cap_anchors(
    y_loc: np.ndarray,
    A: int,
    d: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample A anchors on S^{c_dim - 1}(sqrt(d)) spanning close, medium, and full-sphere angles from y_loc."""
    c_dim = len(y_loc)
    y_u = y_loc / np.linalg.norm(y_loc)
    U_perp = np.linalg.svd(y_u[None, :], full_matrices=True)[2][1:].T
    X_loc = np.empty((A, c_dim), dtype=np.float64)
    n1 = A // 3
    n2 = A // 3
    for a in range(A):
        if a < n1:
            th = float(rng.uniform(0.10, 0.35))
        elif a < n1 + n2:
            th = float(rng.uniform(0.35, 1.00))
        else:
            th = float(rng.uniform(1.00, math.pi - 0.10))
        dir_p = rng.normal(size=c_dim - 1)
        dir_p /= max(float(np.linalg.norm(dir_p)), 1e-12)
        u = math.cos(th) * y_u + math.sin(th) * (U_perp @ dir_p)
        X_loc[a] = math.sqrt(d) * u
    return X_loc


def _fit_sech2_profile(D_loc: np.ndarray, p_obs: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """VarPro Levenberg-Marquardt fit of alpha * sech^2(0.5 * D_loc @ v) to p_obs (zero free bias!)."""
    A, c_dim = D_loc.shape
    p_u = p_obs / max(float(np.linalg.norm(p_obs)), 1e-30)
    if float(np.sum(p_u)) < 0.0:
        p_u = -p_u

    def sech2_val_jac(v: np.ndarray):
        u = 0.5 * (D_loc @ v)
        u_clip = np.clip(u, -25.0, 25.0)
        th = np.tanh(u_clip)
        f = 1.0 - th * th
        fn2 = max(float(np.dot(f, f)), 1e-30)
        alpha = float(np.dot(f, p_u) / fn2)
        res = alpha * f - p_u
        df = -(f * th)[:, None] * D_loc
        J = alpha * df - np.outer(f, (f @ (alpha * df)) / fn2)
        return res, J, float(np.linalg.norm(res))

    def run_lm(v0: np.ndarray, max_it: int = 50) -> Tuple[np.ndarray, float]:
        v = v0.copy()
        lam = 1e-3
        for _ in range(max_it):
            res, J, rel = sech2_val_jac(v)
            if rel < 1e-8:
                return v, rel
            JTJ = J.T @ J
            g = J.T @ res
            dj = np.maximum(np.diag(JTJ), 1e-8)
            acc = False
            for _ in range(7):
                try:
                    stp = np.linalg.solve(JTJ + np.diag(lam * dj), -g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                vn = v + stp
                _, _, rel_n = sech2_val_jac(vn)
                if rel_n < rel:
                    v = vn
                    lam = max(lam * 0.3, 1e-12)
                    acc = True
                    if np.linalg.norm(stp) < 1e-11:
                        return v, rel_n
                    break
                lam *= 8.0
            if not acc:
                break
        return v, sech2_val_jac(v)[2]

    inits = []
    p_max = float(np.max(p_u))
    for thr in (0.65, 0.45, 0.25):
        mask = p_u > thr * p_max
        if int(np.sum(mask)) >= c_dim - 1:
            _, _, vh = np.linalg.svd(D_loc[mask], full_matrices=False)
            hp = vh[-1]
            for sc in (0.15, 0.4, 1.0, 2.5, 6.0):
                inits.append(hp * sc)
    for _ in range(24):
        w = rng.normal(size=c_dim)
        w *= float(rng.uniform(0.15, 4.0)) / max(float(np.linalg.norm(w)), 1e-12)
        inits.append(w)

    best_v, best_rel = np.zeros(c_dim), 1e9
    for v0 in inits:
        vf, rf = run_lm(v0)
        if rf < best_rel:
            best_v, best_rel = vf, rf
        if best_rel < 2e-3:
            break
    if best_rel > 2e-2:
        for _ in range(40):
            w = rng.normal(size=c_dim)
            w *= float(rng.uniform(0.05, 8.0)) / max(float(np.linalg.norm(w)), 1e-12)
            vf, rf = run_lm(w, max_it=65)
            if rf < best_rel:
                best_v, best_rel = vf, rf
            if best_rel < 2e-3:
                break
    best_v, best_rel = run_lm(best_v, max_it=80)
    return best_v, best_rel


def _factor_rank_r_score(A_h: np.ndarray, k_h: np.ndarray, r: int, use_inv_sqrt_r: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor augmented rank-<=r matrix [A_h; k_h^T] = inv_sr * [Q^T; b_Q^T] @ K into (Q, K, b_Q)."""
    p = A_h.shape[0]
    inv_sr = 1.0 / math.sqrt(r) if use_inv_sqrt_r else 1.0
    Aug = np.vstack([A_h, k_h[None, :]]) / inv_sr
    U, s, Vt = np.linalg.svd(Aug, full_matrices=False)
    r_eff = min(r, len(s))
    sq = np.sqrt(np.maximum(s[:r_eff], 0.0))
    Q_aug = np.zeros((r, p + 1), dtype=np.float64)
    K_eff = np.zeros((r, p), dtype=np.float64)
    Q_aug[:r_eff, :] = (U[:, :r_eff] * sq[None, :]).T
    K_eff[:r_eff, :] = sq[:, None] * Vt[:r_eff, :]
    return Q_aug[:, :p].copy(), K_eff, Q_aug[:, p].copy()


def _factor_rank_r_ov(M_h: np.ndarray, r: int) -> Tuple[np.ndarray, np.ndarray]:
    """Factor rank-<=r M_h = O_eff @ V_eff."""
    p = M_h.shape[0]
    U, s, Vt = np.linalg.svd(M_h, full_matrices=False)
    r_eff = min(r, len(s))
    sq = np.sqrt(np.maximum(s[:r_eff], 0.0))
    O_eff = np.zeros((p, r), dtype=np.float64)
    V_eff = np.zeros((r, p), dtype=np.float64)
    O_eff[:, :r_eff] = U[:, :r_eff] * sq[None, :]
    V_eff[:r_eff, :] = sq[:, None] * Vt[:r_eff, :]
    return O_eff, V_eff


def _stage1_once_fp32(
    tlo: TangentLimitFP32Oracle,
    rng: np.random.Generator,
    tau_hess: float,
    eta_h: float,
    pts_h: int,
    eta_0: float,
    pts_0: int,
    polish_qk_ov: bool,
) -> Tuple[List[Dict[str, np.ndarray]], Dict[str, object]]:
    cfg = tlo.oracle.config
    d, p, H_tot, r = int(cfg.d), int(cfg.p), int(cfg.total_heads), int(cfg.r)
    q_start = tlo.oracle.calls

    # ------------------------------------------------------------------
    # STAGE 1A: 2-Token SA-HSI at ONE Fixed Query y_q in C (dim 4)
    # ------------------------------------------------------------------
    c_dim = 4
    k = p - c_dim
    assert k >= 6, f"Need p - 4 >= 6 for SA-HSI, got d={d}"
    iu, ju, off_mask = _sym_index_maps(k)
    D_sym = len(iu)
    if 2 * H_tot + 1 >= D_sym:
        raise RuntimeError(f"SA-HSI capacity exceeded: 2H+1={2*H_tot+1} >= D_sym={D_sym}")

    Q_orth, _ = np.linalg.qr(rng.normal(size=(p, p)))
    T_bas = Q_orth[:, :k]
    C_bas = Q_orth[:, k:]
    y_loc = rng.normal(size=c_dim)
    y_loc *= math.sqrt(d) / np.linalg.norm(y_loc)
    y_q = C_bas @ y_loc
    Jy = np.eye(p) - np.outer(y_q, y_q) / d

    A_anc = max(4 * H_tot + 18, 48)
    if cfg.use_inv_sqrt_r:
        X_loc = rng.normal(size=(A_anc, c_dim))
        X_loc *= math.sqrt(d) / np.linalg.norm(X_loc, axis=1, keepdims=True)
    else:
        X_loc = _sample_multiradius_cap_anchors(y_loc, A_anc, d, rng)
    X_anc = X_loc @ C_bas.T
    D_loc = X_loc - y_loc[None, :]

    def measure_stencil_at_t(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho1 = math.sqrt(1.0 + t * t / d)
        rho2 = math.sqrt(1.0 + 2.0 * t * t / d)
        H_t = np.zeros((D_sym, A_anc, p), dtype=np.float64)
        J1_t = np.zeros((A_anc, p, k), dtype=np.float64)
        f0_t = np.zeros((A_anc, p), dtype=np.float64)
        g_yy = tlo.g0_perp_batch(np.stack([y_q, y_q], axis=0)[None, :, :], eta0=eta_h, pts=pts_h)[0, 1, :]
        for a in range(A_anc):
            xa = X_anc[a]
            x0_list = [xa]
            for i in range(k):
                vi = T_bas[:, i]
                x0_list.append((xa + t * vi) / rho1)
                x0_list.append((xa - t * vi) / rho1)
            for i in range(k):
                for j in range(i + 1, k):
                    vi, vj = T_bas[:, i], T_bas[:, j]
                    x0_list.append((xa + t * vi + t * vj) / rho2)
                    x0_list.append((xa + t * vi - t * vj) / rho2)
                    x0_list.append((xa - t * vi + t * vj) / rho2)
                    x0_list.append((xa - t * vi - t * vj) / rho2)
            x0_arr = np.asarray(x0_list)
            seq = np.stack([x0_arr, np.broadcast_to(y_q[None, :], x0_arr.shape)], axis=1)
            G = tlo.g0_perp_batch(seq, eta0=eta_h, pts=pts_h)[:, 1, :]
            g0 = G[0]
            f0_t[a] = g0 - g_yy
            Mat = np.zeros((p, k, k), dtype=np.float64)
            idx = 1
            for i in range(k):
                gp, gm = G[idx], G[idx + 1]
                idx += 2
                J1_t[a, :, i] = rho1 * (gp - gm) / (2.0 * t)
                Mat[:, i, i] = (rho1 * rho1) * (gp + gm - 2.0 * g0) / (t * t)
            for i in range(k):
                for j in range(i + 1, k):
                    hij = (rho2 * rho2) * (G[idx] - G[idx + 1] - G[idx + 2] + G[idx + 3]) / (4.0 * t * t)
                    Mat[:, i, j] = Mat[:, j, i] = hij
                    idx += 4
            H_t[:, a, :] = _vec_sym_full(Mat, iu, ju, off_mask).T
        return H_t, J1_t, f0_t

    H1, J1_a, f0_anc = measure_stencil_at_t(tau_hess)
    H2, J1_b, _ = measure_stencil_at_t(tau_hess * math.sqrt(2.0))
    H_obs = 2.0 * H1 - H2
    J1_obs = 2.0 * J1_a - J1_b
    q_after_hess = tlo.oracle.calls

    # Step 1: Subspace Intersection across L_proj=24 random slices eta in T_y
    L_proj = 24
    r_slice = 2 * H_tot + 1
    P_avg = np.zeros((D_sym, D_sym), dtype=np.float64)
    U_projs = []
    H_slices = []
    slice_gaps = []
    for _ in range(L_proj):
        eta = Jy @ rng.normal(size=p)
        eta /= np.linalg.norm(eta)
        H_eta = np.einsum("sap,p->sa", H_obs, eta)
        U_e, s_e, _ = np.linalg.svd(H_eta, full_matrices=False)
        slice_gaps.append(float(s_e[r_slice - 1] / max(s_e[r_slice], 1e-30)))
        U_sub = U_e[:, :r_slice]
        U_projs.append(U_sub)
        H_slices.append(H_eta)
        P_avg += U_sub @ U_sub.T
    P_avg /= L_proj
    evals_p, evecs_p = np.linalg.eigh(P_avg)
    evals_p = evals_p[::-1]
    evecs_p = evecs_p[:, ::-1]
    B_G = evecs_p[:, : H_tot + 1]

    # Step 2: FOOBI-1 + Jacobi JADE -> all H unit tangent key directions g_hat_T
    g_hat_T, foobi_gap = _foobi1_from_full_subspace(B_G, k, H_tot, rng)

    # Step 3: Exact 1D intersection (P_{G^perp} S(eta_l)) cap V_h -> fuse sigma'_h(x_a)
    I_vec = _vec_sym_full(np.eye(k), iu, ju, off_mask)
    G_vecs = np.column_stack([I_vec] + [_vec_sym_full(np.outer(g_hat_T[h], g_hat_T[h]), iu, ju, off_mask) for h in range(H_tot)])
    QG, _ = np.linalg.qr(G_vecs)

    QV_list = []
    for h in range(H_tot):
        gh = g_hat_T[h]
        Uh = np.linalg.svd(gh[None, :], full_matrices=True)[2][1:].T
        Vh_raw = np.column_stack([_vec_sym_full(np.outer(gh, Uh[:, j]) + np.outer(Uh[:, j], gh), iu, ju, off_mask) for j in range(k - 1)])
        Vh_perp = Vh_raw - QG @ (QG.T @ Vh_raw)
        QVh, _ = np.linalg.qr(Vh_perp)
        QV_list.append(QVh)

    sig1_bank = [np.empty((L_proj, A_anc), dtype=np.float64) for _ in range(H_tot)]
    inter_min_top = 1.0
    inter_max_2nd = 0.0
    for l_idx in range(L_proj):
        S_perp = U_projs[l_idx] - QG @ (QG.T @ U_projs[l_idx])
        QS, _, _ = np.linalg.svd(S_perp, full_matrices=False)
        QS = QS[:, :H_tot]
        Psi_l = np.empty((D_sym, H_tot), dtype=np.float64)
        for h in range(H_tot):
            u_int, sv_int, _ = np.linalg.svd(QS.T @ QV_list[h], full_matrices=False)
            inter_min_top = min(inter_min_top, float(sv_int[0]))
            if len(sv_int) > 1:
                inter_max_2nd = max(inter_max_2nd, float(sv_int[1]))
            vec_int = QS @ u_int[:, 0]
            Psi_l[:, h] = vec_int / max(float(np.linalg.norm(vec_int)), 1e-30)
        H_perp_l = H_slices[l_idx] - QG @ (QG.T @ H_slices[l_idx])
        coeff_l = np.linalg.lstsq(Psi_l, H_perp_l, rcond=None)[0]
        for h in range(H_tot):
            sig1_bank[h][l_idx] = coeff_l[h]

    # Step 4: Fit bell-shaped sigma'(g_{h,C}^T (x_a - y)) -> exact g_{h,C} up to +-1!
    g_hat_C = np.empty((H_tot, c_dim), dtype=np.float64)
    profile_rels = []
    for h in range(H_tot):
        _, _, vt_p = np.linalg.svd(sig1_bank[h], full_matrices=False)
        p_fused = vt_p[0]
        if float(np.sum(p_fused)) < 0.0:
            p_fused = -p_fused
        vh, rel_h = _fit_sech2_profile(D_loc, p_fused, rng)
        g_hat_C[h] = vh
        profile_rels.append(rel_h)

    # Step 5: Recover J_y M_h (both C and T blocks) & exact signs tau_h in {-1, +1}
    A_extra = max(3 * (H_tot + 2) * c_dim, 220)
    if cfg.use_inv_sqrt_r:
        X_ex_loc = rng.normal(size=(A_extra, c_dim))
        X_ex_loc *= math.sqrt(d) / np.linalg.norm(X_ex_loc, axis=1, keepdims=True)
    else:
        X_ex_loc = _sample_multiradius_cap_anchors(y_loc, A_extra, d, rng)
    X_ex_all_loc = np.vstack([X_loc, X_ex_loc])
    D_all_loc = X_ex_all_loc - y_loc[None, :]
    X_ex_p = X_ex_loc @ C_bas.T
    g_yy = tlo.g0_perp_batch(np.stack([y_q, y_q], axis=0)[None, :, :], eta0=eta_0, pts=pts_0)[0, 1, :]
    seq_ex = np.stack([X_ex_p, np.broadcast_to(y_q[None, :], X_ex_p.shape)], axis=1)
    f0_ex = tlo.g0_perp_batch(seq_ex, eta0=eta_0, pts=pts_0)[:, 1, :] - g_yy[None, :]
    # Also refresh f0_anc at high-accuracy 0th-order (eta_0, pts_0) when different from (eta_h, pts_h)
    if (eta_0 != eta_h) or (pts_0 != pts_h):
        seq_a0 = np.stack([X_anc, np.broadcast_to(y_q[None, :], X_anc.shape)], axis=1)
        f0_anc_0 = tlo.g0_perp_batch(seq_a0, eta0=eta_0, pts=pts_0)[:, 1, :] - g_yy[None, :]
        f0_all = np.vstack([f0_anc_0, f0_ex])
    else:
        f0_all = np.vstack([f0_anc, f0_ex])

    S_all = D_all_loc @ g_hat_C.T
    tsig_all = 0.5 * np.tanh(0.5 * np.clip(S_all, -40.0, 40.0))
    Phi_C_mat = np.hstack([D_all_loc] + [tsig_all[:, h : h + 1] * D_all_loc for h in range(H_tot)])
    coef_C = np.linalg.lstsq(Phi_C_mat, f0_all, rcond=None)[0]
    Lam_C = coef_C[:c_dim].T
    Mtilde_C = np.array([coef_C[(h + 1) * c_dim : (h + 2) * c_dim].T for h in range(H_tot)])
    c_fit_rel = float(np.linalg.norm(Phi_C_mat @ coef_C - f0_all) / max(float(np.linalg.norm(f0_all)), 1e-30))

    S_anc = D_loc @ g_hat_C.T
    tsig_anc = 0.5 * np.tanh(0.5 * np.clip(S_anc, -40.0, 40.0))
    th_a = np.tanh(0.5 * np.clip(S_anc, -40.0, 40.0))
    sig1_anc = 0.25 * (1.0 - th_a * th_a)
    F_lin = np.column_stack([np.ones(A_anc), tsig_anc])
    QF, _ = np.linalg.qr(F_lin)

    J1_flat = J1_obs.reshape(A_anc, p * k)
    J1_proj = J1_flat - QF @ (QF.T @ J1_flat)
    B_gam = np.empty((A_anc * p * k, H_tot), dtype=np.float64)
    terms_gam = []
    for h in range(H_tot):
        u_ha = D_loc @ Mtilde_C[h].T
        term_h = (sig1_anc[:, h][:, None, None] * u_ha[:, :, None] * g_hat_T[h][None, None, :]).reshape(A_anc, p * k)
        terms_gam.append(term_h)
        B_gam[:, h] = (term_h - QF @ (QF.T @ term_h)).reshape(-1)
    gamma_tilde = np.linalg.lstsq(B_gam, J1_proj.reshape(-1), rcond=None)[0]

    J1_clean = J1_flat.copy()
    for h in range(H_tot):
        J1_clean -= gamma_tilde[h] * terms_gam[h]
    coef_T = np.linalg.lstsq(F_lin, J1_clean, rcond=None)[0]
    Lam_T = coef_T[0].reshape(p, k)
    Mtilde_T = coef_T[1:].reshape(H_tot, p, k)
    t_fit_rel = float(np.linalg.norm(F_lin @ coef_T - J1_clean) / max(float(np.linalg.norm(J1_clean)), 1e-30))

    Lam_full = Lam_T @ T_bas.T + Lam_C @ C_bas.T
    Mtilde_full = np.array([Mtilde_T[h] @ T_bas.T + Mtilde_C[h] @ C_bas.T for h in range(H_tot)])
    A_sign = Mtilde_full.reshape(H_tot, p * p).T
    tau_cont = np.linalg.lstsq(A_sign, (2.0 * Lam_full).reshape(-1), rcond=None)[0]
    tau_bin = np.where(tau_cont >= 0.0, 1.0, -1.0)
    sign_max_dist = float(np.max(np.abs(tau_cont - tau_bin)))
    sign_rel_res = float(np.linalg.norm(A_sign @ tau_bin - (2.0 * Lam_full).reshape(-1)) / max(float(np.linalg.norm(2.0 * Lam_full)), 1e-30))

    # Public zero-leakage Stage 1A quality gate: if random y_q hit a degenerate head alignment,
    # skip expensive Stage 1B queries & L-BFGS-B polish and let the outer loop draw a fresh y_q!
    if sign_max_dist > 0.42 or foobi_gap < 1.8:
        q_after_1a = tlo.oracle.calls
        return [], {
            "queries_total": q_after_1a - q_start,
            "queries_stage1a_hess": q_after_hess - q_start,
            "queries_stage1a_extra_c": q_after_1a - q_after_hess,
            "queries_stage1b_pairs": 0,
            "tau_hess": tau_hess,
            "SA_HSI_slice_sv_gap_median": float(np.median(slice_gaps)),
            "SA_HSI_P_avg_lam_Hplus1": float(evals_p[H_tot]),
            "SA_HSI_P_avg_lam_Hplus2": float(evals_p[H_tot + 1]),
            "SA_HSI_foobi_gap": foobi_gap,
            "SA_HSI_1D_inter_min_top": inter_min_top,
            "SA_HSI_1D_inter_max_2nd": inter_max_2nd,
            "SA_HSI_sech2_max_rel": float(max(profile_rels)),
            "SA_HSI_C_fit_rel": c_fit_rel,
            "SA_HSI_T_fit_rel": t_fit_rel,
            "SA_HSI_sign_max_dist": sign_max_dist,
            "SA_HSI_sign_rel_res": sign_rel_res,
            "Stage1B_min_samples_per_head": 0,
            "Stage1B_qk_max_fit_rel": 1.0,
            "Stage1B_lift_rel_res": 1.0,
            "Stage1B_2tok_pre_polish_rel": 1.0,
            "Stage1B_2tok_post_polish_rel": 1.0,
            "stage1a_rejected_early": True,
        }

    JyM_list = []
    for h in range(H_tot):
        JM = Jy @ (tau_bin[h] * Mtilde_full[h])
        Um, sm, Vtm = np.linalg.svd(JM, full_matrices=False)
        r_e = min(r, len(sm))
        JyM_list.append((Um[:, :r_e] * sm[:r_e]) @ Vtm[:r_e, :])

    q_after_1a = tlo.oracle.calls

    # ------------------------------------------------------------------
    # STAGE 1B: {y_q, y_m}^perp-Projected Per-Head Gauss-Markov Fisher-WLS
    #           + Zero-Query Rank-r Lifting of y_u^T O_h + Joint Polish
    # ------------------------------------------------------------------
    n_feat = p * p + p
    N_pairs = max(int(3.2 * n_feat), 1600)
    ys = rng.normal(size=(N_pairs, p))
    ys *= math.sqrt(d) / np.linalg.norm(ys, axis=1, keepdims=True)
    xs = np.empty((N_pairs, p), dtype=np.float64)
    if cfg.use_inv_sqrt_r:
        n_c1 = int(0.30 * N_pairs)
        n_c2 = int(0.65 * N_pairs)
        th_ranges = ((0.08, 0.30), (0.30, 0.90), (0.90, math.pi - 0.10))
    else:
        # Unscaled logits are sqrt(r)x steeper -> concentrate more pairs in active unsaturated angles!
        n_c1 = int(0.50 * N_pairs)
        n_c2 = int(0.85 * N_pairs)
        th_ranges = ((0.05, 0.28), (0.28, 0.72), (0.72, math.pi - 0.12))
    for m in range(N_pairs):
        ym_u = ys[m] / math.sqrt(d)
        v_raw = rng.normal(size=p)
        v_raw -= float(np.dot(v_raw, ym_u)) * ym_u
        v_raw /= max(float(np.linalg.norm(v_raw)), 1e-12)
        if m < n_c1:
            th = float(rng.uniform(*th_ranges[0]))
        elif m < n_c2:
            th = float(rng.uniform(*th_ranges[1]))
        else:
            th = float(rng.uniform(*th_ranges[2]))
        xs[m] = math.sqrt(d) * (math.cos(th) * ym_u + math.sin(th) * v_raw)

    seq_pairs = np.stack([xs, ys], axis=1)
    seq_same = np.stack([ys, ys], axis=1)
    chunk = 256
    deltas = np.empty((N_pairs, p), dtype=np.float64)
    for st in range(0, N_pairs, chunk):
        ed = min(st + chunk, N_pairs)
        gp = tlo.g0_perp_batch(seq_pairs[st:ed], eta0=eta_0, pts=pts_0)[:, 1, :]
        gs = tlo.g0_perp_batch(seq_same[st:ed], eta0=eta_0, pts=pts_0)[:, 1, :]
        deltas[st:ed] = gp - gs
    q_after_1b_queries = tlo.oracle.calls

    if p - 2 < H_tot:
        raise RuntimeError(f"Need p - 2 >= H for single-query projection readout, got p-2={p-2}, H={H_tot}")
    y_u = y_q / math.sqrt(d)
    P_obs = np.empty((N_pairs, H_tot), dtype=np.float64)
    W_gm_inv_std = np.empty((N_pairs, H_tot), dtype=np.float64)
    readout_rel = np.empty(N_pairs, dtype=np.float64)

    for m in range(N_pairs):
        ym_u = ys[m] / math.sqrt(d)
        v2 = ym_u - float(np.dot(ym_u, y_u)) * y_u
        vn = float(np.linalg.norm(v2))
        if vn < 1e-5:
            P_obs[m] = -1.0
            W_gm_inv_std[m] = 0.0
            readout_rel[m] = 1.0
            continue
        v2 /= vn
        dx = xs[m] - ys[m]
        D_m = np.column_stack([JM @ dx for JM in JyM_list])
        D_m = D_m - np.outer(y_u, y_u @ D_m) - np.outer(v2, v2 @ D_m)
        rhs_m = deltas[m] - float(np.dot(y_u, deltas[m])) * y_u - float(np.dot(v2, deltas[m])) * v2
        U_d, s_d, Vt_d = np.linalg.svd(D_m, full_matrices=False)
        if s_d[-1] < 1e-7 * s_d[0]:
            P_obs[m] = -1.0
            W_gm_inv_std[m] = 0.0
            readout_rel[m] = 1.0
            continue
        D_pinv = (Vt_d.T / s_d[None, :]) @ U_d.T
        pm = D_pinv @ rhs_m
        P_obs[m] = pm
        W_gm_inv_std[m] = 1.0 / np.maximum(np.linalg.norm(D_pinv, axis=1), 1e-30)
        readout_rel[m] = float(np.linalg.norm(D_m @ pm - rhs_m) / max(float(np.linalg.norm(rhs_m)), 1e-30))

    dxs = xs - ys
    Phi_qk = np.hstack([np.einsum("ni,nj->nij", ys, dxs).reshape(N_pairs, p * p), dxs])

    A_list = []
    k_list = []
    qk_fit_rels = []
    per_head_used = []
    good_readout = readout_rel < 6e-2
    for h in range(H_tot):
        ph = P_obs[:, h]
        mask = good_readout & (ph > 2e-2) & (ph < 1.0 - 2e-2)
        if int(np.sum(mask)) < n_feat + 40:
            mask = good_readout & (ph > 5e-3) & (ph < 1.0 - 5e-3)
        if int(np.sum(mask)) < n_feat + 20:
            mask = good_readout & (ph > 1e-3) & (ph < 1.0 - 1e-3)
        per_head_used.append(int(np.sum(mask)))
        pm = ph[mask]
        lg = np.log(pm / (1.0 - pm))
        # Extra curvature weight (pi(1-pi)) protects against FP32 logit tail amplification
        w_h = (pm * (1.0 - pm)) * W_gm_inv_std[mask, h]
        Xw = Phi_qk[mask] * w_h[:, None]
        yw = lg * w_h
        theta_h = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        A_raw = theta_h[: p * p].reshape(p, p)
        k_raw = theta_h[p * p :]
        Q_e, K_e, bQ_e = _factor_rank_r_score(A_raw, k_raw, r, cfg.use_inv_sqrt_r)
        inv_sr = 1.0 / math.sqrt(r) if cfg.use_inv_sqrt_r else 1.0
        A_proj = inv_sr * (Q_e.T @ K_e)
        k_proj = inv_sr * (K_e.T @ bQ_e)
        A_list.append(A_proj)
        k_list.append(k_proj)
        rel_h = float(np.linalg.norm(Xw @ np.concatenate([A_proj.ravel(), k_proj]) - yw) / max(float(np.linalg.norm(yw)), 1e-30))
        qk_fit_rels.append(rel_h)

    # Zero-Query Lifting of the single missing row c_h^T = y_u^T O_h for all H heads
    O_proj_list = []
    V_list = []
    for h in range(H_tot):
        Oh, Vh = _factor_rank_r_ov(JyM_list[h], r)
        O_proj_list.append(Oh)
        V_list.append(Vh)

    Pi_all = np.empty((N_pairs, H_tot), dtype=np.float64)
    for h in range(H_tot):
        ds = np.einsum("ni,ij,nj->n", ys, A_list[h], dxs) + dxs @ k_list[h]
        Pi_all[:, h] = 1.0 / (1.0 + np.exp(-np.clip(ds, -60.0, 60.0)))

    pred_known = np.zeros((N_pairs, p), dtype=np.float64)
    for h in range(H_tot):
        pred_known += Pi_all[:, h : h + 1] * (dxs @ JyM_list[h].T)
    dots_pk = np.sum(pred_known * ys, axis=1, keepdims=True) / d
    pred_known = pred_known - dots_pk * ys
    res_y = (deltas - pred_known) @ y_u

    ym_dot_yu = (ys @ y_u) / math.sqrt(d)
    sin2_ang = 1.0 - ym_dot_yu * ym_dot_yu
    A_lift = np.empty((N_pairs, H_tot * r), dtype=np.float64)
    for h in range(H_tot):
        Vdx = dxs @ V_list[h].T
        A_lift[:, h * r : (h + 1) * r] = (Pi_all[:, h] * sin2_ang)[:, None] * Vdx
    c_lift = np.linalg.lstsq(A_lift, res_y, rcond=None)[0]
    lift_rel_res = float(np.linalg.norm(A_lift @ c_lift - res_y) / max(float(np.linalg.norm(res_y)), 1e-30))

    heads = []
    for h in range(H_tot):
        ch = c_lift[h * r : (h + 1) * r]
        O_full = O_proj_list[h] + np.outer(y_u, ch)
        M_full = O_full @ V_list[h]
        Q_e, K_e, bQ_e = _factor_rank_r_score(A_list[h], k_list[h], r, cfg.use_inv_sqrt_r)
        heads.append({
            "O_eff": O_full,
            "V_eff": V_list[h],
            "M": M_full,
            "Q_eff": Q_e,
            "K_eff": K_e,
            "bQ_eff": bQ_e,
            "A": A_list[h],
            "k": k_list[h],
        })

    def eval_delta_pred(hds: List[Dict[str, np.ndarray]], idx_sub: np.ndarray) -> np.ndarray:
        ys_s, dxs_s = ys[idx_sub], dxs[idx_sub]
        out = np.zeros((len(idx_sub), p), dtype=np.float64)
        for hd in hds:
            ds = np.einsum("ni,ij,nj->n", ys_s, hd["A"], dxs_s) + dxs_s @ hd["k"]
            pi = 1.0 / (1.0 + np.exp(-np.clip(ds, -60.0, 60.0)))
            out += pi[:, None] * (dxs_s @ hd["M"].T)
        dots = np.sum(out * ys_s, axis=1, keepdims=True) / d
        return out - dots * ys_s

    pre_polish_rel = float(
        np.linalg.norm(eval_delta_pred(heads, np.arange(N_pairs)) - deltas)
        / max(float(np.linalg.norm(deltas)), 1e-30)
    )

    post_polish_rel = pre_polish_rel
    if polish_qk_ov and pre_polish_rel > 1e-8:
        N_pol = min(N_pairs, max(800, 5 * H_tot * r * 2))
        ys_p = ys[:N_pol]
        dxs_p = dxs[:N_pol]
        del_p = deltas[:N_pol]
        inv_sr = 1.0 / math.sqrt(r) if cfg.use_inv_sqrt_r else 1.0

        def pack_heads(hds):
            parts = []
            for hd in hds:
                parts.extend([hd["Q_eff"].ravel(), hd["K_eff"].ravel(), hd["bQ_eff"].ravel(),
                              hd["O_eff"].ravel(), hd["V_eff"].ravel()])
            return np.concatenate(parts)

        sz_q, sz_k, sz_bq, sz_o, sz_v = r * p, r * p, r, p * r, r * p
        sz_tot = sz_q + sz_k + sz_bq + sz_o + sz_v

        def unpack_heads(th):
            out_h = []
            for h in range(H_tot):
                base = h * sz_tot
                Qe = th[base : base + sz_q].reshape(r, p); base += sz_q
                Ke = th[base : base + sz_k].reshape(r, p); base += sz_k
                bQe = th[base : base + sz_bq]; base += sz_bq
                Oe = th[base : base + sz_o].reshape(p, r); base += sz_o
                Ve = th[base : base + sz_v].reshape(r, p)
                out_h.append((Qe, Ke, bQe, Oe, Ve))
            return out_h

        def loss_grad(th):
            unp = unpack_heads(th)
            raw = np.zeros((N_pol, p), dtype=np.float64)
            caches = []
            for Qe, Ke, bQe, Oe, Ve in unp:
                qy = ys_p @ Qe.T + bQe[None, :]
                kdx = dxs_p @ Ke.T
                ds = inv_sr * np.sum(qy * kdx, axis=1)
                pi = 1.0 / (1.0 + np.exp(-np.clip(ds, -60.0, 60.0)))
                vdx = dxs_p @ Ve.T
                ov = vdx @ Oe.T
                raw += pi[:, None] * ov
                caches.append((Qe, Ke, bQe, Oe, Ve, qy, kdx, pi, vdx, ov))
            dots = np.sum(raw * ys_p, axis=1, keepdims=True) / d
            pred = raw - dots * ys_p
            diff = pred - del_p
            loss = 0.5 * float(np.sum(diff * diff))
            d_raw = diff - (np.sum(diff * ys_p, axis=1, keepdims=True) / d) * ys_p
            g_parts = []
            for Qe, Ke, bQe, Oe, Ve, qy, kdx, pi, vdx, ov in caches:
                d_pi = np.sum(d_raw * ov, axis=1)
                d_ds = d_pi * pi * (1.0 - pi) * inv_sr
                d_qy = d_ds[:, None] * kdx
                d_kdx = d_ds[:, None] * qy
                g_Q = d_qy.T @ ys_p
                g_bQ = np.sum(d_qy, axis=0)
                g_K = d_kdx.T @ dxs_p
                d_ov = pi[:, None] * d_raw
                g_O = d_ov.T @ vdx
                d_vdx = d_ov @ Oe
                g_V = d_vdx.T @ dxs_p
                g_parts.extend([g_Q.ravel(), g_K.ravel(), g_bQ.ravel(), g_O.ravel(), g_V.ravel()])
            return loss, np.concatenate(g_parts)

        th0 = pack_heads(heads)
        res_opt = minimize(loss_grad, th0, method="L-BFGS-B", jac=True,
                           options={"maxiter": 1800, "maxcor": 35, "ftol": 1e-26, "gtol": 1e-12})
        unp_fin = unpack_heads(res_opt.x)
        heads_pol = []
        for Qe, Ke, bQe, Oe, Ve in unp_fin:
            heads_pol.append({
                "O_eff": Oe,
                "V_eff": Ve,
                "M": Oe @ Ve,
                "Q_eff": Qe,
                "K_eff": Ke,
                "bQ_eff": bQe,
                "A": inv_sr * (Qe.T @ Ke),
                "k": inv_sr * (Ke.T @ bQe),
            })
        rel_pol = float(
            np.linalg.norm(eval_delta_pred(heads_pol, np.arange(N_pairs)) - deltas)
            / max(float(np.linalg.norm(deltas)), 1e-30)
        )
        if rel_pol < pre_polish_rel:
            heads = heads_pol
            post_polish_rel = rel_pol

    diag = {
        "queries_total": tlo.oracle.calls - q_start,
        "queries_stage1a_hess": q_after_hess - q_start,
        "queries_stage1a_extra_c": q_after_1a - q_after_hess,
        "queries_stage1b_pairs": q_after_1b_queries - q_after_1a,
        "tau_hess": tau_hess,
        "SA_HSI_slice_sv_gap_median": float(np.median(slice_gaps)),
        "SA_HSI_P_avg_lam_Hplus1": float(evals_p[H_tot]),
        "SA_HSI_P_avg_lam_Hplus2": float(evals_p[H_tot + 1]),
        "SA_HSI_foobi_gap": foobi_gap,
        "SA_HSI_1D_inter_min_top": inter_min_top,
        "SA_HSI_1D_inter_max_2nd": inter_max_2nd,
        "SA_HSI_sech2_max_rel": float(max(profile_rels)),
        "SA_HSI_C_fit_rel": c_fit_rel,
        "SA_HSI_T_fit_rel": t_fit_rel,
        "SA_HSI_sign_max_dist": sign_max_dist,
        "SA_HSI_sign_rel_res": sign_rel_res,
        "Stage1B_min_samples_per_head": min(per_head_used),
        "Stage1B_qk_max_fit_rel": float(max(qk_fit_rels)),
        "Stage1B_lift_rel_res": lift_rel_res,
        "Stage1B_2tok_pre_polish_rel": pre_polish_rel,
        "Stage1B_2tok_post_polish_rel": post_polish_rel,
    }
    return heads, diag


def stage1_recover_attention_fp32(
    tlo: TangentLimitFP32Oracle,
    *,
    seed: int = 301,
    polish_qk_ov: bool = True,
) -> Tuple[List[Dict[str, np.ndarray]], Dict[str, object]]:
    """Recover all H attention heads in Online Native FP32 with order-aware SNR calibration."""
    cfg = tlo.oracle.config
    q_before = tlo.oracle.calls
    # Public architectural scale selection: standard 1/sqrt(r) GPT-2 vs unscaled high-slope Phase-1
    if cfg.use_inv_sqrt_r:
        tau_sched = (0.50, 0.45, 0.56, 0.42, 0.50, 0.48)
        eta_h, pts_h, eta_0, pts_0 = 48.0, 2, 64.0, 3
    else:
        tau_sched = (0.28, 0.24, 0.30, 0.25, 0.22, 0.26)
        eta_h, pts_h, eta_0, pts_0 = 64.0, 2, 64.0, 3

    best_heads, best_diag = None, None
    for attempt, cur_tau in enumerate(tau_sched):
        rng = np.random.default_rng(seed + 1009 * attempt)
        heads, diag = _stage1_once_fp32(tlo, rng, cur_tau, eta_h, pts_h, eta_0, pts_0, polish_qk_ov)
        diag["attempts"] = attempt + 1
        diag["eta_h"] = eta_h
        diag["pts_h"] = pts_h
        diag["eta_0"] = eta_0
        diag["pts_0"] = pts_0
        if best_diag is None or (len(heads) > 0 and diag["Stage1B_2tok_post_polish_rel"] < best_diag["Stage1B_2tok_post_polish_rel"]):
            best_heads, best_diag = heads, diag
        if len(heads) > 0 and diag["Stage1B_2tok_post_polish_rel"] <= 6e-3 and diag["SA_HSI_sign_max_dist"] <= 0.18:
            break
    best_diag["queries_total"] = tlo.oracle.calls - q_before
    if not best_heads or best_diag["Stage1B_2tok_post_polish_rel"] > 5e-2:
        raise RuntimeError(
            f"Stage 1 FP32 failed public 2-token verification: post_polish_rel={best_diag['Stage1B_2tok_post_polish_rel']:.3e}"
        )
    return best_heads, best_diag
