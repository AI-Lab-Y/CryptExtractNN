"""Stage 1: No-RoPE Full-Bias Multi-Head Attention Recovery (OV + QK) in Online FP64.

Methodological Innovations (1A-Native Low-Precision Primitives):
  1. Stage 1A — 2-Token Shifted-Anchor Hessian Subspace Intersection (SA-HSI):
     Works strictly with short length-2 sequences (n=2 only), zero 1D Loewner poles,
     zero Final-LN distortion (query y strictly fixed), zero APE drift, and scales
     cleanly beyond 2H > p (e.g., 6L d=16 H=12, M2 d=24 H=16, M3 d=28 H=14, and H > d):
       - Multi-radius spherical-cap anchors x_a in C = T^perp guarantee unsaturated
         sigma'(x_a) and sigma''(x_a) even on large-score heads (Phase-1 M2/M3).
       - Subspace intersection P_avg = (1/L) sum U_l U_l^T extracts span{I_k, g_h g_h^T}.
       - FOOBI-1 + complex-safe Jacobi JADE ejects I_k and recovers all H key gradients g_{h,T}.
       - Exact 1D intersection (P_{G^perp} S(eta)) cap V_h fuses across slices to yield
         clean bell-shaped profiles sigma'(g_{h,C}^T (x_a - y)) with zero free bias.
       - Schur-complement J_1 regression + zero-query linear sign solve sum tau_h M_tilde_h = 2 Lambda
         recovers exact projected J_y M_h for all H heads from ONE single query y!
  2. Stage 1B — {y, y_m}^perp-Projected Per-Head Gauss-Markov Fisher-WLS + Zero-Query
     Rank-r Lifting of y^T O_h + Joint Rank-r Factored LM-GN Polish:
       - Eliminates Phase-1 redundant S_h features (unified y^T A_h (x-y) + k_h^T (x-y),
         p^2 + p features) and fixes Phase-1 M2/M3 simultaneous-saturation crash via
         multi-radius 2-token pairs and per-head Gauss-Markov Fisher weights.
       - Lifts the single missing row y^T O_h per head via a zero-extra-query H*r linear solve.
       - Polishes factored rank-r (Q_h, K_h, b_{Q,h}, O_h, V_h) directly on G0^perp differences.

Zero Ground-Truth Leakage. Strictly IEEE-754 float64.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from oracle_tangent_fp64 import TangentLimitFP64Oracle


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
    for _ in range(20):
        w0 = rng.normal(size=H)
        w1 = rng.normal(size=H)
        M0 = sum(w0[h] * Cs_red[h] for h in range(H))
        M1 = sum(w1[h] * Cs_red[h] for h in range(H))
        if np.linalg.cond(M0) > 1e10:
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
                if abs(ev[i].imag) < 1e-9:
                    cols_r.append(Vc[:, i].real)
                    used[i] = True
                else:
                    j_best = i
                    for j in range(i + 1, H):
                        if not used[j] and abs(ev[j] - np.conj(ev[i])) < 1e-6 * (1.0 + abs(ev[i])):
                            j_best = j
                            break
                    cols_r.append(Vc[:, i].real)
                    if j_best != i:
                        cols_r.append(Vc[:, i].imag)
                        used[j_best] = True
                    used[i] = True
            V_try = np.column_stack(cols_r[:H])
            if V_try.shape == (H, H) and np.linalg.cond(V_try) < 1e12:
                best_V = V_try
        if best_im < 1e-9:
            break
    if best_V is None:
        best_V = np.eye(H, dtype=np.float64)

    B_wh = best_V.copy()
    B_wh /= np.maximum(np.linalg.norm(B_wh, axis=0, keepdims=True), 1e-30)
    Ms = [B_wh.T @ C @ B_wh for C in Cs_red]
    Q_jac = np.eye(H, dtype=np.float64)
    for _ in range(20):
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
    # Orthonormal basis of y_u^perp inside R^{c_dim}
    U_perp = np.linalg.svd(y_u[None, :], full_matrices=True)[2][1:].T  # (c_dim, c_dim - 1)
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
        # df/dv = -2 * sech^2(u) * tanh(u) * 0.5 * D_loc = -(f * th)[:, None] * D_loc
        df = -(f * th)[:, None] * D_loc
        J = alpha * df - np.outer(f, (f @ (alpha * df)) / fn2)
        return res, J, float(np.linalg.norm(res))

    def run_lm(v0: np.ndarray, max_it: int = 50) -> Tuple[np.ndarray, float]:
        v = v0.copy()
        lam = 1e-3
        for _ in range(max_it):
            res, J, rel = sech2_val_jac(v)
            if rel < 1e-11:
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
                    lam = max(lam * 0.3, 1e-13)
                    acc = True
                    if np.linalg.norm(stp) < 1e-12:
                        return v, rel_n
                    break
                lam *= 8.0
            if not acc:
                break
        return v, sech2_val_jac(v)[2]

    inits = []
    # Hyperplane init from peak anchors (sech^2 peaks where D_loc @ v == 0!)
    p_max = float(np.max(p_u))
    for thr in (0.65, 0.45, 0.25):
        mask = p_u > thr * p_max
        if int(np.sum(mask)) >= c_dim - 1:
            _, _, vh = np.linalg.svd(D_loc[mask], full_matrices=False)
            hp = vh[-1]
            for sc in (0.15, 0.4, 1.0, 2.5, 6.0):
                inits.append(hp * sc)
    for _ in range(20):
        w = rng.normal(size=c_dim)
        w *= float(rng.uniform(0.15, 4.0)) / max(float(np.linalg.norm(w)), 1e-12)
        inits.append(w)

    best_v, best_rel = np.zeros(c_dim), 1e9
    for v0 in inits:
        vf, rf = run_lm(v0)
        if rf < best_rel:
            best_v, best_rel = vf, rf
        if best_rel < 1e-5:
            break
    if best_rel > 1e-3:
        for _ in range(36):
            w = rng.normal(size=c_dim)
            w *= float(rng.uniform(0.05, 8.0)) / max(float(np.linalg.norm(w)), 1e-12)
            vf, rf = run_lm(w, max_it=65)
            if rf < best_rel:
                best_v, best_rel = vf, rf
            if best_rel < 1e-5:
                break
    best_v, best_rel = run_lm(best_v, max_it=100)
    return best_v, best_rel


def _factor_rank_r_score(A_h: np.ndarray, k_h: np.ndarray, r: int, use_inv_sqrt_r: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor augmented rank-<=r matrix [A_h; k_h^T] = inv_sr * [Q^T; b_Q^T] @ K into (Q, K, b_Q)."""
    p = A_h.shape[0]
    inv_sr = 1.0 / math.sqrt(r) if use_inv_sqrt_r else 1.0
    Aug = np.vstack([A_h, k_h[None, :]]) / inv_sr  # (p + 1, p)
    U, s, Vt = np.linalg.svd(Aug, full_matrices=False)
    r_eff = min(r, len(s))
    sq = np.sqrt(np.maximum(s[:r_eff], 0.0))
    Q_aug = np.zeros((r, p + 1), dtype=np.float64)
    K_eff = np.zeros((r, p), dtype=np.float64)
    Q_aug[:r_eff, :] = (U[:, :r_eff] * sq[None, :]).T
    K_eff[:r_eff, :] = sq[:, None] * Vt[:r_eff, :]
    Q_eff = Q_aug[:, :p].copy()
    bQ_eff = Q_aug[:, p].copy()
    return Q_eff, K_eff, bQ_eff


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


def stage1_recover_attention_fp64(
    tlo: TangentLimitFP64Oracle,
    *,
    seed: int = 301,
    tau_hess: float = 0.03,
    polish_qk_ov: bool = True,
) -> Tuple[List[Dict[str, np.ndarray]], Dict[str, object]]:
    """Recover all H attention heads (M_h, O_eff, V_eff, A_h, k_h, Q_eff, K_eff, bQ_eff) in Online FP64."""
    cfg = tlo.oracle.config
    d, p, H_tot, r = int(cfg.d), int(cfg.p), int(cfg.total_heads), int(cfg.r)
    rng = np.random.default_rng(seed)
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

    A_anc = max(3 * H_tot + 10, 32)
    X_loc = _sample_multiradius_cap_anchors(y_loc, A_anc, d, rng)
    X_anc = X_loc @ C_bas.T  # (A_anc, p)
    D_loc = X_loc - y_loc[None, :]  # (A_anc, c_dim)

    # Measure H[D_sym, A_anc, p], J1[A_anc, p, k], and f0[A_anc, p] via 2-pt t^2 Richardson on 4-corner stencil
    def measure_stencil_at_t(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho1 = math.sqrt(1.0 + t * t / d)
        rho2 = math.sqrt(1.0 + 2.0 * t * t / d)
        H_t = np.zeros((D_sym, A_anc, p), dtype=np.float64)
        J1_t = np.zeros((A_anc, p, k), dtype=np.float64)
        f0_t = np.zeros((A_anc, p), dtype=np.float64)
        g_yy = tlo.g0_perp_batch(np.stack([y_q, y_q], axis=0)[None, :, :], eta0=512.0, pts=5)[0, 1, :]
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
            G = tlo.g0_perp_batch(seq, eta0=512.0, pts=5)[:, 1, :]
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

    # Step 1: Subspace Intersection across L_proj=12 random slices eta in T_y
    L_proj = 12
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

    # Step 3: Exact 1D intersection (P_{G^perp} S(eta_l)) cap V_h -> fuse sigma'_h(x_a) across all L_proj slices!
    I_vec = _vec_sym_full(np.eye(k), iu, ju, off_mask)
    G_vecs = np.column_stack([I_vec] + [_vec_sym_full(np.outer(g_hat_T[h], g_hat_T[h]), iu, ju, off_mask) for h in range(H_tot)])
    QG, _ = np.linalg.qr(G_vecs)  # (D_sym, H + 1)

    QV_list = []
    for h in range(H_tot):
        gh = g_hat_T[h]
        Uh = np.linalg.svd(gh[None, :], full_matrices=True)[2][1:].T  # (k, k - 1)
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
        coeff_l = np.linalg.lstsq(Psi_l, H_perp_l, rcond=None)[0]  # (H, A_anc)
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

    # Step 5: Recover exact J_y M_h (both C and T blocks) & exact signs tau_h in {-1, +1}
    # 5a) Extra cheap 0th-order anchors in C so C-block regression is massively overdetermined!
    A_extra = max(2 * (H_tot + 2) * c_dim, 160)
    X_ex_loc = _sample_multiradius_cap_anchors(y_loc, A_extra, d, rng)
    X_ex_all_loc = np.vstack([X_loc, X_ex_loc])
    D_all_loc = X_ex_all_loc - y_loc[None, :]
    X_ex_p = X_ex_loc @ C_bas.T
    g_yy = tlo.g0_perp_batch(np.stack([y_q, y_q], axis=0)[None, :, :], eta0=512.0, pts=5)[0, 1, :]
    seq_ex = np.stack([X_ex_p, np.broadcast_to(y_q[None, :], X_ex_p.shape)], axis=1)
    f0_ex = tlo.g0_perp_batch(seq_ex, eta0=512.0, pts=5)[:, 1, :] - g_yy[None, :]
    f0_all = np.vstack([f0_anc, f0_ex])  # (A_tot, p)

    # Odd sigmoid feature tilde_sigma(s) = 0.5 * tanh(0.5 * s)
    S_all = D_all_loc @ g_hat_C.T  # (A_tot, H)
    tsig_all = 0.5 * np.tanh(0.5 * np.clip(S_all, -40.0, 40.0))
    # Design for f0_all: [D_all_loc, tsig_all[:,0]*D_all_loc, ..., tsig_all[:,H-1]*D_all_loc]
    Phi_C = [D_all_loc] + [tsig_all[:, h : h + 1] * D_all_loc for h in range(H_tot)]
    Phi_C_mat = np.hstack(Phi_C)  # (A_tot, (H+1)*c_dim)
    coef_C = np.linalg.lstsq(Phi_C_mat, f0_all, rcond=None)[0]  # ((H+1)*c_dim, p)
    Lam_C = coef_C[:c_dim].T  # (p, c_dim) = 0.5 * sum J_y M_h|_C
    Mtilde_C = np.array([coef_C[(h + 1) * c_dim : (h + 2) * c_dim].T for h in range(H_tot)])  # (H, p, c_dim)
    c_fit_rel = float(np.linalg.norm(Phi_C_mat @ coef_C - f0_all) / max(float(np.linalg.norm(f0_all)), 1e-30))

    # 5b) Schur-complement recovery of tangent norms gamma_h and tangent blocks J_y M_h|_T from J1_obs (0 extra queries!)
    S_anc = D_loc @ g_hat_C.T  # (A_anc, H)
    tsig_anc = 0.5 * np.tanh(0.5 * np.clip(S_anc, -40.0, 40.0))
    th_a = np.tanh(0.5 * np.clip(S_anc, -40.0, 40.0))
    sig1_anc = 0.25 * (1.0 - th_a * th_a)  # (A_anc, H)
    F_lin = np.column_stack([np.ones(A_anc), tsig_anc])  # (A_anc, H + 1)
    QF, _ = np.linalg.qr(F_lin)  # (A_anc, H + 1)

    # Project J1_obs orthogonal to F_lin along anchor axis -> isolates sum_h gamma_tilde_h * sig1 * (Mtilde_C d_a) g_hat_T^T!
    J1_flat = J1_obs.reshape(A_anc, p * k)
    J1_proj = J1_flat - QF @ (QF.T @ J1_flat)
    B_gam = np.empty((A_anc * p * k, H_tot), dtype=np.float64)
    terms_gam = []
    for h in range(H_tot):
        u_ha = D_loc @ Mtilde_C[h].T  # (A_anc, p)
        term_h = (sig1_anc[:, h][:, None, None] * u_ha[:, :, None] * g_hat_T[h][None, None, :]).reshape(A_anc, p * k)
        terms_gam.append(term_h)
        B_gam[:, h] = (term_h - QF @ (QF.T @ term_h)).reshape(-1)
    gamma_tilde = np.linalg.lstsq(B_gam, J1_proj.reshape(-1), rcond=None)[0]  # (H,)

    # Subtract score-derivative terms from J1_obs and solve linearly for [Lam_T, Mtilde_T_0, ..., Mtilde_T_{H-1}]
    J1_clean = J1_flat.copy()
    for h in range(H_tot):
        J1_clean -= gamma_tilde[h] * terms_gam[h]
    coef_T = np.linalg.lstsq(F_lin, J1_clean, rcond=None)[0]  # (H + 1, p * k)
    Lam_T = coef_T[0].reshape(p, k)
    Mtilde_T = coef_T[1:].reshape(H_tot, p, k)
    t_fit_rel = float(np.linalg.norm(F_lin @ coef_T - J1_clean) / max(float(np.linalg.norm(J1_clean)), 1e-30))

    # Assemble full p x p projected matrices J_y Lambda and J_y Mtilde_h, then solve sum_h tau_h Mtilde_h = 2 Lambda!
    Lam_full = Lam_T @ T_bas.T + Lam_C @ C_bas.T  # (p, p)
    Mtilde_full = np.array([Mtilde_T[h] @ T_bas.T + Mtilde_C[h] @ C_bas.T for h in range(H_tot)])  # (H, p, p)
    A_sign = Mtilde_full.reshape(H_tot, p * p).T
    tau_cont = np.linalg.lstsq(A_sign, (2.0 * Lam_full).reshape(-1), rcond=None)[0]
    tau_bin = np.where(tau_cont >= 0.0, 1.0, -1.0)
    sign_max_dist = float(np.max(np.abs(tau_cont - tau_bin)))
    sign_rel_res = float(np.linalg.norm(A_sign @ tau_bin - (2.0 * Lam_full).reshape(-1)) / max(float(np.linalg.norm(2.0 * Lam_full)), 1e-30))

    # Exact projected J_y M_h for all H heads (projected strictly to rank r!)
    JyM_list = []
    for h in range(H_tot):
        JM = Jy @ (tau_bin[h] * Mtilde_full[h])
        Um, sm, Vtm = np.linalg.svd(JM, full_matrices=False)
        r_e = min(r, len(sm))
        JyM_list.append((Um[:, :r_e] * sm[:r_e]) @ Vtm[:r_e, :])

    q_after_1a = tlo.oracle.calls

    # ------------------------------------------------------------------
    # STAGE 1B: {y_q, y_m}^perp-Projected Per-Head GM Fisher-WLS Q/K
    #           + Zero-Query Rank-r Lifting of y_q^T O_h + Joint Polish
    # ------------------------------------------------------------------
    n_feat = p * p + p
    # Oversample multi-radius 2-token pairs (fixes Phase-1 M2/M3 saturation completely!)
    N_pairs = max(int(2.2 * n_feat), 1400)
    ys = rng.normal(size=(N_pairs, p))
    ys *= math.sqrt(d) / np.linalg.norm(ys, axis=1, keepdims=True)
    xs = np.empty((N_pairs, p), dtype=np.float64)
    n_c1 = int(0.25 * N_pairs)
    n_c2 = int(0.60 * N_pairs)
    for m in range(N_pairs):
        ym_u = ys[m] / math.sqrt(d)
        v_raw = rng.normal(size=p)
        v_raw -= float(np.dot(v_raw, ym_u)) * ym_u
        v_raw /= max(float(np.linalg.norm(v_raw)), 1e-12)
        if m < n_c1:
            th = float(rng.uniform(0.08, 0.30))
        elif m < n_c2:
            th = float(rng.uniform(0.30, 0.90))
        else:
            th = float(rng.uniform(0.90, math.pi - 0.10))
        xs[m] = math.sqrt(d) * (math.cos(th) * ym_u + math.sin(th) * v_raw)

    seq_pairs = np.stack([xs, ys], axis=1)
    seq_same = np.stack([ys, ys], axis=1)
    # Batch query G0^perp([x_m, y_m])_1 - G0^perp([y_m, y_m])_1
    chunk = 256
    deltas = np.empty((N_pairs, p), dtype=np.float64)
    for st in range(0, N_pairs, chunk):
        ed = min(st + chunk, N_pairs)
        gp = tlo.g0_perp_batch(seq_pairs[st:ed], eta0=512.0, pts=5)[:, 1, :]
        gs = tlo.g0_perp_batch(seq_same[st:ed], eta0=512.0, pts=5)[:, 1, :]
        deltas[st:ed] = gp - gs
    q_after_1b_queries = tlo.oracle.calls

    # Read out per-head probabilities pi_{m, h} on {y_q, y_m}^perp (dim p - 2 >= H!)
    if p - 2 < H_tot:
        raise RuntimeError(f"Need p - 2 >= H for single-query projection readout, got p-2={p-2}, H={H_tot}")
    y_u = y_q / math.sqrt(d)
    P_obs = np.empty((N_pairs, H_tot), dtype=np.float64)
    W_gm_inv_std = np.empty((N_pairs, H_tot), dtype=np.float64)
    readout_rel = np.empty(N_pairs, dtype=np.float64)

    for m in range(N_pairs):
        ym_u = ys[m] / math.sqrt(d)
        # Orthonormal basis of span{y_u, ym_u} -> 2 vectors -> projector onto orthogonal complement!
        v2 = ym_u - float(np.dot(ym_u, y_u)) * y_u
        vn = float(np.linalg.norm(v2))
        if vn < 1e-6:
            P_obs[m] = -1.0
            W_gm_inv_std[m] = 0.0
            readout_rel[m] = 1.0
            continue
        v2 /= vn
        # Project delta and D_m columns onto {y_u, v2}^perp
        dx = xs[m] - ys[m]
        D_m = np.column_stack([JM @ dx for JM in JyM_list])  # (p, H)
        D_m = D_m - np.outer(y_u, y_u @ D_m) - np.outer(v2, v2 @ D_m)
        rhs_m = deltas[m] - float(np.dot(y_u, deltas[m])) * y_u - float(np.dot(v2, deltas[m])) * v2
        U_d, s_d, Vt_d = np.linalg.svd(D_m, full_matrices=False)
        if s_d[-1] < 1e-10 * s_d[0]:
            P_obs[m] = -1.0
            W_gm_inv_std[m] = 0.0
            readout_rel[m] = 1.0
            continue
        D_pinv = (Vt_d.T / s_d[None, :]) @ U_d.T  # (H, p)
        pm = D_pinv @ rhs_m
        P_obs[m] = pm
        W_gm_inv_std[m] = 1.0 / np.maximum(np.linalg.norm(D_pinv, axis=1), 1e-30)
        readout_rel[m] = float(np.linalg.norm(D_m @ pm - rhs_m) / max(float(np.linalg.norm(rhs_m)), 1e-30))

    # Build unified (p^2 + p)-feature matrix: [y_m otimes (x_m - y_m), (x_m - y_m)]
    dxs = xs - ys  # (N_pairs, p)
    Phi_qk = np.hstack([np.einsum("ni,nj->nij", ys, dxs).reshape(N_pairs, p * p), dxs])  # (N_pairs, p^2 + p)

    # Per-head Gauss-Markov Fisher-WLS (NEVER drops a sample because another head saturated!)
    A_list = []
    k_list = []
    qk_fit_rels = []
    per_head_used = []
    good_readout = readout_rel < 1e-2
    for h in range(H_tot):
        ph = P_obs[:, h]
        mask = good_readout & (ph > 5e-4) & (ph < 1.0 - 5e-4)
        if int(np.sum(mask)) < n_feat + 20:
            mask = good_readout & (ph > 1e-6) & (ph < 1.0 - 1e-6)
        per_head_used.append(int(np.sum(mask)))
        pm = ph[mask]
        lg = np.log(pm / (1.0 - pm))
        # Exact Gauss-Markov Fisher inverse-std weight: pi(1-pi) / ||(D^+)_h||_2
        w_h = (pm * (1.0 - pm)) * W_gm_inv_std[mask, h]
        Xw = Phi_qk[mask] * w_h[:, None]
        yw = lg * w_h
        theta_h = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        A_raw = theta_h[: p * p].reshape(p, p)
        k_raw = theta_h[p * p :]
        # Enforce exact rank <= r on [A_h; k_h^T]!
        Q_e, K_e, bQ_e = _factor_rank_r_score(A_raw, k_raw, r, cfg.use_inv_sqrt_r)
        inv_sr = 1.0 / math.sqrt(r) if cfg.use_inv_sqrt_r else 1.0
        A_proj = inv_sr * (Q_e.T @ K_e)
        k_proj = inv_sr * (K_e.T @ bQ_e)
        A_list.append(A_proj)
        k_list.append(k_proj)
        rel_h = float(np.linalg.norm(Xw @ np.concatenate([A_proj.ravel(), k_proj]) - yw) / max(float(np.linalg.norm(yw)), 1e-30))
        qk_fit_rels.append(rel_h)

    # Zero-Query Lifting of the single missing row c_h^T = y_u^T O_h for all H heads!
    # Recompute exact probabilities from recovered (A_h, k_h) on ALL N_pairs!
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

    # Predict contribution from J_y M_h on full delta_m = J_{y_m} sum pi_{m,h} (J_y M_h + y_u (c_h^T V_h)) dx_m
    # Contracting with y_u gives:
    #   y_u^T (delta_m - pred_known_m) = sum_h pi_{m,h} * (1 - (y_u^T ym_u)^2) * (c_h^T (V_h dx_m))
    pred_known = np.zeros((N_pairs, p), dtype=np.float64)
    for h in range(H_tot):
        contrib = Pi_all[:, h : h + 1] * (dxs @ JyM_list[h].T)
        pred_known += contrib
    # Project pred_known by J_{y_m}
    dots_pk = np.sum(pred_known * ys, axis=1, keepdims=True) / d
    pred_known = pred_known - dots_pk * ys
    res_y = (deltas - pred_known) @ y_u  # (N_pairs,)

    ym_dot_yu = (ys @ y_u) / math.sqrt(d)
    sin2_ang = 1.0 - ym_dot_yu * ym_dot_yu  # (N_pairs,)
    A_lift = np.empty((N_pairs, H_tot * r), dtype=np.float64)
    for h in range(H_tot):
        Vdx = dxs @ V_list[h].T  # (N_pairs, r)
        A_lift[:, h * r : (h + 1) * r] = (Pi_all[:, h] * sin2_ang)[:, None] * Vdx
    c_lift = np.linalg.lstsq(A_lift, res_y, rcond=None)[0]  # (H * r,)
    lift_rel_res = float(np.linalg.norm(A_lift @ c_lift - res_y) / max(float(np.linalg.norm(res_y)), 1e-30))

    heads = []
    for h in range(H_tot):
        ch = c_lift[h * r : (h + 1) * r]  # (r,)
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

    # Compute pre-polish G0^perp 2-token residual on already-queried pairs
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

    # Optional zero-extra-query joint rank-r polish on already-queried 2-token pairs (exact analytic Jacobian!)
    post_polish_rel = pre_polish_rel
    if polish_qk_ov and pre_polish_rel > 1e-11:
        # Use up to 700 pairs (massive overdetermination, fast analytic TRF/LM!)
        N_pol = min(N_pairs, max(500, 4 * H_tot * r * 2))
        ys_p = ys[:N_pol]
        dxs_p = dxs[:N_pol]
        del_p = deltas[:N_pol]
        inv_sr = 1.0 / math.sqrt(r) if cfg.use_inv_sqrt_r else 1.0

        # Alternating exact-analytic-gradient L-BFGS-B polish over factored rank-r (Q, K, bQ, O, V) (0 extra queries!)
        from scipy.optimize import minimize

        def pack_heads(hds):
            parts = []
            for hd in hds:
                parts.extend([hd["Q_eff"].ravel(), hd["K_eff"].ravel(), hd["bQ_eff"].ravel(),
                              hd["O_eff"].ravel(), hd["V_eff"].ravel()])
            return np.concatenate(parts)

        sz_q = r * p
        sz_k = r * p
        sz_bq = r
        sz_o = p * r
        sz_v = r * p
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
                qy = ys_p @ Qe.T + bQe[None, :]     # (N, r)
                kdx = dxs_p @ Ke.T                  # (N, r)
                ds = inv_sr * np.sum(qy * kdx, axis=1)
                pi = 1.0 / (1.0 + np.exp(-np.clip(ds, -60.0, 60.0)))
                vdx = dxs_p @ Ve.T                  # (N, r)
                ov = vdx @ Oe.T                     # (N, p)
                raw += pi[:, None] * ov
                caches.append((Qe, Ke, bQe, Oe, Ve, qy, kdx, pi, vdx, ov))
            dots = np.sum(raw * ys_p, axis=1, keepdims=True) / d
            pred = raw - dots * ys_p
            diff = pred - del_p
            loss = 0.5 * float(np.sum(diff * diff))
            # J_{y_m} is symmetric!
            d_raw = diff - (np.sum(diff * ys_p, axis=1, keepdims=True) / d) * ys_p
            g_parts = []
            for Qe, Ke, bQe, Oe, Ve, qy, kdx, pi, vdx, ov in caches:
                # d/d(pi) = sum(d_raw * ov, axis=1)
                d_pi = np.sum(d_raw * ov, axis=1)
                d_ds = d_pi * pi * (1.0 - pi) * inv_sr  # (N,)
                # ds = sum_a (y Q_a + bQ_a) * (dx K_a)
                d_qy = d_ds[:, None] * kdx          # (N, r)
                d_kdx = d_ds[:, None] * qy          # (N, r)
                g_Q = d_qy.T @ ys_p                 # (r, p)
                g_bQ = np.sum(d_qy, axis=0)         # (r,)
                g_K = d_kdx.T @ dxs_p               # (r, p)
                # raw += pi * (vdx @ O^T)
                d_ov = pi[:, None] * d_raw          # (N, p)
                g_O = d_ov.T @ vdx                  # (p, r)
                d_vdx = d_ov @ Oe                   # (N, r)
                g_V = d_vdx.T @ dxs_p               # (r, p)
                g_parts.extend([g_Q.ravel(), g_K.ravel(), g_bQ.ravel(), g_O.ravel(), g_V.ravel()])
            return loss, np.concatenate(g_parts)

        th0 = pack_heads(heads)
        res_opt = minimize(loss_grad, th0, method="L-BFGS-B", jac=True,
                           options={"maxiter": 2200, "maxcor": 35, "ftol": 1e-31, "gtol": 1e-14})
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
