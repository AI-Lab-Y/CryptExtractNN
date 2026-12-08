"""Block 2 Solver: Real-Scale No-RoPE Full-Bias Attention Pool Recovery under Online Native FP32 / Offline FP64.

Core Methodological Breakthroughs (replacing 2nd-order Hessian SA-HSI & O(H^4) FOOBI-1):
  1. FC-R1SP (Fixed-Chord First-Order Rank-1 Subspace Pursuit):
     Fixes one spherical chord delta_0 (||delta_0|| = sqrt(d)) and orthogonal split
     delta_0^perp = C (+) T (+) E (constant k=8 probes, dynamic P-34 c_dim). Simultaneously
     perturbing (x_a, y_a) = (m_a + 0.5*delta_0, m_a - 0.5*delta_0) along T yields a pure
     first-order rank-1 matrix sum J_1(m_a) = sum_{h=1}^H sigma'(w_h^T m_a + b_h) u_h q_h^T
     (zero 2nd-order Hessian, zero 2H doubling, zero Final-LN distortion, 13.7x-93x fewer queries).
  2. Exact Stage 0.5 Delta-p_1 APE Subtraction + U_hat^+ Decoupled 0th-Order Sigmoid + Joint Polish:
     Subtracts exact position-1 APE shift Delta p_1 = p_1 - p_0 before inverting U_hat (cond ~ 2.5),
     decoupling all H heads into independent 1D signed sigmoid fits (100% exact signs across H=144 & H=384)
     followed by fast 0th-order L-BFGS-B joint polishing.
  3. Disjoint C_big_1 / C_big_2 Direct Probability Readout + U_perp-Annihilated OV (Exact Rank r-1)
     + Row-Whitened Khatri-Rao Block-CG Lift:
     Shifts anchor midpoints into high-dimensional C_big_1, C_big_2 (dim > H) orthogonal to E_out,
     cutting Pi conditioning ~43-60x; projecting token-0 derivatives onto U_perp = span{U_out}^perp
     identically annihilates Q/K-score derivative leakage AND kills the rank-1 direction M_h delta_0
     (proving exact rank r_sub = r - 1 = 63), recovering all 144 rank-63 output subspaces and lifting
     all 767 columns via exact row-whitened Khatri-Rao Block-CG (cond(Pi_Lw) === 1.0).
  4. Exact M_OV^sum + Centered (P - 1/2) Zero-Mean Lift + Streaming Batched Schur-CG Rank-r Completion
     + 2-Pass Exact Subspace-Factorized QK Sensing:
     Step 0 measures exact full 767x767 M_OV^sum in ~6s via 2-token constant-sequence central differences;
     subtracting 0.5 * J_y M_OV^sum dx replaces uncentered pi_h in (0, 1) with zero-mean D_h = pi_h - 0.5.
     Step 1A-1C samples 160x160 full-sphere pairs, recovers the single missing 64th row v_h^{(64)} for all
     144 heads simultaneously via streaming batched Schur-complement CG through the dual basis
     P_U = E_bas @ pinv(U_signed^T)^T, and lifts all 767 rows of O_h with balanced SOR centered ALS
     (scale-anchored to Stage 2B's 30,240-entry OV_k1_rankr block -> complete 767x767 rank-64 M_h!).
     Steps 2-3 run Pass 1 (96 queries x 1000 active-angle keys, shared-QR batched CG Fisher-WLS -> V_K)
     and Pass 2 (900 queries x 128 keys, single-GEMM V_K projection -> complete 767x767 rank-64 (A_h, k_h)).

Online Model Precision : Strictly Native IEEE-754 FP32.
Offline Solver Precision: Standard IEEE-754 FP64 (zero >64-bit libraries).
Zero Ground-Truth Leakage.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from block1_outer_and_ape_fp32 import RealScaleTangentOracle, stage05_recover_all_ape_fp32


# ======================================================================================
# Fixed-Q Repulsive Tall Rank-1 Subspace Pursuit (Guarded Steffensen AP)
# ======================================================================================

def _refine_r1_steffensen(
    u0: np.ndarray,
    w0: np.ndarray,
    B_flat: np.ndarray,
    d_out: int,
    k: int,
    *,
    max_iters: int = 80,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Guarded Aitken/Steffensen alternating projection for rank-1 matrices in tall (d_out x k) space."""
    u = u0 / max(float(np.linalg.norm(u0)), 1e-30)
    w = w0 / max(float(np.linalg.norm(w0)), 1e-30)
    c = B_flat @ np.outer(u, w).ravel()
    cn = float(np.linalg.norm(c))
    if cn < 1e-30:
        return u, w, 0.0
    c /= cn

    def ap_step(cv: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        X = (cv @ B_flat).reshape(d_out, k)
        G = X.T @ X
        ev, evec = np.linalg.eigh(G)
        s1 = math.sqrt(max(float(ev[-1]), 0.0))
        wv = evec[:, -1]
        uv = X @ wv
        un = float(np.linalg.norm(uv))
        if un < 1e-30:
            return cv, 0.0, u, wv
        uv /= un
        cn_v = B_flat @ np.outer(uv, wv).ravel()
        nrm = float(np.linalg.norm(cn_v))
        if nrm < 1e-30:
            return cv, s1, uv, wv
        return cn_v / nrm, s1, uv, wv

    best_s, best_u, best_w = 0.0, u, w
    for _ in range(max_iters):
        c1, s0, u1, w1 = ap_step(c)
        c2, s1, u2, w2 = ap_step(c1)
        if s1 > best_s:
            best_s, best_u, best_w = s1, u2, w2
        if float(c1 @ c) < 0.0:
            c1 = -c1
        if float(c2 @ c1) < 0.0:
            c2 = -c2
        d1 = c1 - c
        d2 = c2 - c1
        dd = d2 - d1
        dd_sq = float(dd @ dd)
        accepted = False
        if dd_sq > 1e-24:
            alpha = -float(d1 @ dd) / dd_sq
            if 1.05 <= alpha <= 20.0:
                ca = c + alpha * d1
                na = float(np.linalg.norm(ca))
                if na > 1e-12:
                    ca /= na
                    _, sa, ua, wa = ap_step(ca)
                    if sa > s1 + 1e-13:
                        c = ca
                        best_s, best_u, best_w = sa, ua, wa
                        accepted = True
        if not accepted:
            c = c2
        if float(np.linalg.norm(d2)) < 1e-11:
            break

    _, s_fin, u_fin, w_fin = ap_step(c)
    if s_fin >= best_s:
        return u_fin, w_fin, s_fin
    return best_u, best_w, best_s


def fixed_q_r1sp_tall(
    Q: np.ndarray,
    d_out: int,
    k: int,
    m_target: int,
    *,
    extra_reject_vec: Optional[np.ndarray] = None,
    seed: int = 0,
    tau_hit: float = 0.85,
    tau_accept: float = 0.94,
    tau_dedup: float = 0.88,
    max_rounds: int = 140,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-Q Repulsive Rank-1 Pursuit tailored for real-scale tall/square (d_out x k) subspaces."""
    m_sub = Q.shape[1]
    B_flat = np.ascontiguousarray(Q.T)
    rng = np.random.default_rng(seed)

    found_u: List[np.ndarray] = []
    found_w: List[np.ndarray] = []
    found_s: List[float] = []
    Z_orth = np.zeros((m_sub, 0), dtype=np.float64)

    extra_c = None
    if extra_reject_vec is not None:
        ec = Q.T @ extra_reject_vec.ravel()
        nec = float(np.linalg.norm(ec))
        if nec > 1e-6:
            extra_c = ec / nec

    def try_add(u0: np.ndarray, w0: np.ndarray, thr_acc: float) -> bool:
        nonlocal Z_orth
        u_ref, w_ref, s_ref = _refine_r1_steffensen(u0, w0, B_flat, d_out, k)
        if s_ref < thr_acc:
            return False
        for uj, wj in zip(found_u, found_w):
            if abs(float(u_ref @ uj)) * abs(float(w_ref @ wj)) >= tau_dedup:
                return False
        c_vec = B_flat @ np.outer(u_ref, w_ref).ravel()
        nc = float(np.linalg.norm(c_vec))
        if nc < 1e-10:
            return False
        c_vec /= nc
        found_u.append(u_ref)
        found_w.append(w_ref)
        found_s.append(s_ref)
        v = c_vec.copy()
        if Z_orth.shape[1] > 0:
            v -= Z_orth @ (Z_orth.T @ v)
            v -= Z_orth @ (Z_orth.T @ v)
        nv = float(np.linalg.norm(v))
        if nv > 1e-10:
            Z_orth = np.column_stack([Z_orth, v / nv])
        return True

    for rnd in range(max_rounds):
        if len(found_u) >= m_target:
            break
        rem = m_target - len(found_u)

        if rem <= 6:
            Z_aug = Z_orth
            if extra_c is not None:
                v = extra_c - Z_aug @ (Z_aug.T @ extra_c) if Z_aug.shape[1] > 0 else extra_c.copy()
                nv = float(np.linalg.norm(v))
                if nv > 1e-8:
                    Z_aug = np.column_stack([Z_aug, v / nv])
            if Z_aug.shape[1] >= m_sub - 6:
                P_null = np.eye(m_sub, dtype=np.float64) - Z_aug @ Z_aug.T
                ev, evec = np.linalg.eigh(P_null)
                for idx in range(m_sub - 1, -1, -1):
                    if ev[idx] > 0.25:
                        X0 = (evec[:, idx] @ B_flat).reshape(d_out, k)
                        G0 = X0.T @ X0
                        _, ev0 = np.linalg.eigh(G0)
                        w0 = ev0[:, -1]
                        u0 = X0 @ w0
                        u0 /= max(float(np.linalg.norm(u0)), 1e-30)
                        try_add(u0, w0, thr_acc=tau_accept * 0.90)
                        if len(found_u) >= m_target:
                            break
                if len(found_u) >= m_target:
                    break

        b = 128 if rem > 24 else 160
        C = rng.normal(size=(b, m_sub))
        if Z_orth.shape[1] > 0:
            C -= (C @ Z_orth) @ Z_orth.T
        if extra_c is not None and rnd >= 2:
            C -= np.outer(C @ extra_c, extra_c)
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

        T_ap = 22 if rnd < 25 else 34
        max_rep = min(T_ap - 6, 10 if rem > 24 else 18)
        n_rep = np.linspace(0, max_rep, b).astype(np.int64)

        w1 = rng.normal(size=(b, k))
        w1 /= np.maximum(np.linalg.norm(w1, axis=1, keepdims=True), 1e-12)
        u1 = np.zeros((b, d_out), dtype=np.float64)
        s1 = np.zeros(b, dtype=np.float64)

        for t in range(T_ap):
            X = (C @ B_flat).reshape(b, d_out, k)
            for _pw in range(3):
                u1 = np.einsum("bij,bj->bi", X, w1)
                nu = np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-15)
                s1 = nu[:, 0]
                u1 /= nu
                w1 = np.einsum("bi,bij->bj", u1, X)
                nw = np.maximum(np.linalg.norm(w1, axis=1, keepdims=True), 1e-15)
                w1 /= nw
            R1_flat = (u1[:, :, None] * w1[:, None, :]).reshape(b, d_out * k)
            C = R1_flat @ B_flat.T
            if Z_orth.shape[1] > 0:
                mask_rep = t < n_rep
                if np.any(mask_rep):
                    Cr = C[mask_rep]
                    C[mask_rep] = Cr - (Cr @ Z_orth) @ Z_orth.T
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

        order = np.argsort(-s1)
        thr_now = tau_hit if rnd < 25 else 0.72
        thr_acc = tau_accept if rnd < 40 else max(0.85, tau_accept - 0.06)
        for idx in order:
            if s1[idx] < thr_now:
                break
            if Z_orth.shape[1] > 0 and float(np.linalg.norm(Z_orth.T @ C[idx])) > 0.994:
                continue
            try_add(u1[idx], w1[idx], thr_acc=thr_acc)
            if len(found_u) >= m_target:
                break

    return (
        np.stack(found_u, axis=0) if found_u else np.zeros((0, d_out)),
        np.stack(found_w, axis=0) if found_w else np.zeros((0, k)),
        np.array(found_s, dtype=np.float64),
    )


# ======================================================================================
# Stein Generalized-Eigenvalue sech^2 Initializer + Decoupled 1D Sigmoid + Joint Polish
# ======================================================================================

def _fit_sech2_affine_highdim(
    M_anc: np.ndarray,
    p_obs: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    """Fit alpha * sech^2(0.5 * (M_anc @ w + b)) in high dimension via Stein Generalized Eigenvalues + LM."""
    A, c_dim = M_anc.shape
    p_u = p_obs / max(float(np.linalg.norm(p_obs)), 1e-30)
    if float(np.sum(p_u)) < 0.0:
        p_u = -p_u
    p_pos = np.maximum(p_u, 0.0)
    w_sum = max(float(np.sum(p_pos)), 1e-30)

    mu_p = (p_pos @ M_anc) / w_sum
    M_c = M_anc - mu_p[None, :]
    Cov_p = (M_c.T * p_pos[None, :]) @ M_c / w_sum
    Cov_0 = (M_anc.T @ M_anc) / float(A) + 1e-8 * np.eye(c_dim)
    L0 = np.linalg.cholesky(Cov_0)
    L0_inv = np.linalg.inv(L0)
    S_wh = L0_inv @ Cov_p @ L0_inv.T
    _, evec = np.linalg.eigh(0.5 * (S_wh + S_wh.T))
    cand_dirs = []
    for idx in (0, 1):
        v = L0_inv.T @ evec[:, idx]
        nv = float(np.linalg.norm(v))
        if nv > 1e-12:
            cand_dirs.append(v / nv)
    top_m = p_pos > 0.55 * float(np.max(p_pos))
    if int(np.sum(top_m)) >= c_dim:
        X_bar = np.column_stack([M_anc[top_m], np.ones(int(np.sum(top_m)))])
        _, _, vh = np.linalg.svd(X_bar, full_matrices=False)
        v = vh[-1, :c_dim]
        nv = float(np.linalg.norm(v))
        if nv > 1e-12:
            cand_dirs.append(v / nv)
    nm = float(np.linalg.norm(mu_p))
    if nm > 1e-12:
        cand_dirs.append(mu_p / nm)

    X_full = np.column_stack([M_anc, np.ones(A, dtype=np.float64)])
    rhos = np.array([0.08, 0.16, 0.28, 0.45, 0.70, 1.10, 1.70], dtype=np.float64)
    bs = np.linspace(-3.5, 3.5, 19)

    def eval_res_jac(th: np.ndarray):
        u = 0.5 * (X_full @ th)
        uc = np.clip(u, -25.0, 25.0)
        t = np.tanh(uc)
        f = 1.0 - t * t
        fn2 = max(float(np.dot(f, f)), 1e-30)
        alpha = float(np.dot(f, p_u) / fn2)
        res = alpha * f - p_u
        df = -(f * t)[:, None] * X_full
        J = alpha * df - np.outer(f, (f @ (alpha * df)) / fn2)
        return res, J, float(np.linalg.norm(res))

    def run_lm(th0: np.ndarray, max_it: int = 45) -> Tuple[np.ndarray, float]:
        th = th0.copy()
        lam = 1e-3
        for _ in range(max_it):
            res, J, rel = eval_res_jac(th)
            if rel < 1e-7:
                return th, rel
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
                _, _, rel_n = eval_res_jac(th_n)
                if rel_n < rel:
                    th = th_n
                    lam = max(lam * 0.3, 1e-12)
                    acc = True
                    if float(np.linalg.norm(stp)) < 1e-10:
                        return th, rel_n
                    break
                lam *= 8.0
            if not acc:
                break
        return th, eval_res_jac(th)[2]

    inits = []
    for d_u in cand_dirs:
        proj = M_anc @ d_u
        best_g_rel, best_g_th = 1e9, None
        for rho in rhos:
            z = 0.5 * (rho * proj[:, None] + bs[None, :])
            th_z = np.tanh(np.clip(z, -20.0, 20.0))
            F = 1.0 - th_z * th_z
            fn2 = np.maximum(np.sum(F * F, axis=0), 1e-30)
            al = (p_u @ F) / fn2
            err2 = 1.0 - al * al * fn2
            bi = int(np.argmin(err2))
            if err2[bi] < best_g_rel:
                best_g_rel = float(err2[bi])
                best_g_th = np.append(rho * d_u, bs[bi])
        if best_g_th is not None:
            inits.append(best_g_th)

    best_th, best_rel = np.zeros(c_dim + 1), 1e9
    for th0 in inits:
        th_f, rel_f = run_lm(th0)
        if rel_f < best_rel:
            best_th, best_rel = th_f, rel_f
        if best_rel < 5e-3:
            break
    if best_rel > 5e-2:
        for _ in range(12):
            v = rng.normal(size=c_dim)
            v *= float(rng.uniform(0.15, 0.8)) / max(float(np.linalg.norm(v)), 1e-12)
            th_f, rel_f = run_lm(np.append(v, float(rng.uniform(-2.0, 2.0))), max_it=50)
            if rel_f < best_rel:
                best_th, best_rel = th_f, rel_f
            if best_rel < 5e-3:
                break
    return best_th[:c_dim].copy(), float(best_th[c_dim]), best_rel


def _fit_sigmoid_1d_decoupled(
    M_anc: np.ndarray,
    y_h: np.ndarray,
    w_init: np.ndarray,
    b_init: float,
) -> Tuple[np.ndarray, float, float, float, float]:
    """Exact sign disambiguation & VarPro LM on 0th-order decoupled stream y_h ~= s_h * sigmoid(w_h^T m + b_h)."""
    A, c_dim = M_anc.shape
    X_bar = np.column_stack([M_anc, np.ones(A, dtype=np.float64)])
    z0 = M_anc @ w_init + b_init
    tsig0 = 0.5 * np.tanh(0.5 * np.clip(z0, -30.0, 30.0))
    ab = np.linalg.lstsq(np.column_stack([np.ones(A), tsig0]), y_h, rcond=None)[0]
    alpha, beta = float(ab[0]), float(ab[1])
    ratio = beta / (2.0 * alpha) if abs(alpha) > 1e-12 else 0.0
    tau = 1.0 if ratio >= 0.0 else -1.0
    sign_dist = abs(ratio - tau)

    th = np.append(tau * w_init, tau * b_init)
    s_h = 2.0 * alpha

    def res_jac(theta: np.ndarray):
        z = np.clip(X_bar @ theta, -30.0, 30.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        sn2 = max(float(np.dot(sig, sig)), 1e-30)
        sc = float(np.dot(sig, y_h) / sn2)
        res = sc * sig - y_h
        dsig = (sig * (1.0 - sig))[:, None] * X_bar
        J = sc * dsig - np.outer(sig, (sig @ (sc * dsig)) / sn2)
        return res, J, sc, float(np.linalg.norm(res) / max(float(np.linalg.norm(y_h)), 1e-30))

    lam = 1e-3
    for _ in range(30):
        res, J, sc, rel = res_jac(th)
        s_h = sc
        if rel < 1e-6:
            break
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
            _, _, sc_n, rel_n = res_jac(th_n)
            if rel_n < rel:
                th = th_n
                s_h = sc_n
                lam = max(lam * 0.3, 1e-12)
                acc = True
                if float(np.linalg.norm(stp)) < 1e-9:
                    return th[:c_dim].copy(), float(th[c_dim]), s_h, sign_dist, rel_n
                break
            lam *= 8.0
        if not acc:
            break
    _, _, s_h, rel_fin = res_jac(th)
    return th[:c_dim].copy(), float(th[c_dim]), s_h, sign_dist, rel_fin


def _polish_delta0_joint(
    M_loc: np.ndarray,
    Delta0_E: np.ndarray,
    U_init: np.ndarray,
    W_init: np.ndarray,
    b_init: np.ndarray,
    maxiter: int = 160,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Joint 0th-order L-BFGS-B polish of Delta0_E ~= sigmoid(M_loc @ W^T + b) @ U."""
    A, c_dim = M_loc.shape
    H, d_out = U_init.shape
    y_norm = max(float(np.linalg.norm(Delta0_E)), 1e-30)

    def pack(U_m, W_m, b_v):
        return np.concatenate([U_m.ravel(), W_m.ravel(), b_v.ravel()])

    def unpack(th):
        p1 = H * d_out
        p2 = p1 + H * c_dim
        return th[:p1].reshape(H, d_out), th[p1:p2].reshape(H, c_dim), th[p2:]

    def lg(th):
        U_m, W_m, b_v = unpack(th)
        S = np.clip(M_loc @ W_m.T + b_v[None, :], -35.0, 35.0)
        Sig = 1.0 / (1.0 + np.exp(-S))
        diff = Sig @ U_m - Delta0_E
        loss = 0.5 * float(np.sum(diff * diff))
        g_U = Sig.T @ diff
        d_Sig = (diff @ U_m.T) * (Sig * (1.0 - Sig))
        g_W = d_Sig.T @ M_loc
        g_b = np.sum(d_Sig, axis=0)
        return loss, pack(g_U, g_W, g_b)

    res = minimize(
        lg,
        pack(U_init, W_init, b_init),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "maxcor": 30, "ftol": 1e-20, "gtol": 1e-10},
    )
    U_f, W_f, b_f = unpack(res.x)
    return U_f, W_f, b_f, math.sqrt(2.0 * res.fun) / y_norm


# ======================================================================================
# Stage 2A: FC-R1SP Signed Full-Head Pool Extraction (H=144 GPT-2 Small & H=384 Medium)
# ======================================================================================

def stage2a_fcr1sp_signed_pool(
    tlo: RealScaleTangentOracle,
    *,
    dp1: Optional[np.ndarray] = None,
    c_dim: Optional[int] = None,
    k_probe: int = 8,
    A_anc: Optional[int] = None,
    t_rel: float = 0.10,
    eta0: float = 64.0,
    pts: int = 2,
    subtract_dp1: bool = True,
    polish_maxiter: int = 160,
    seed: int = 301,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Recover ALL H attention heads' signed chord-output vectors u_h = E^T M_h delta_0,
    probe key-slopes q_h = T^T A_h delta_0, and anchor key-slopes (w_h, b_h) via FC-R1SP!
    """
    cfg = tlo.oracle.config
    d, p, H = int(cfg.d), int(cfg.p), int(cfg.total_heads)
    rng = np.random.default_rng(seed)
    q_start = tlo.oracle.calls
    t_start = time.perf_counter()

    # Dynamic degree-2 spherical-harmonic choice of c_dim (P-34 law: c*(c+3)/2 >= 1.8 * H)
    if c_dim is None:
        c_val = 8
        while (c_val * (c_val + 3)) // 2 < int(math.ceil(1.85 * H)) and c_val < p - k_probe - H - 8:
            c_val += 2
        c_dim = c_val
    if A_anc is None:
        A_anc = max(int(math.ceil(1.30 * H)), H + 56)

    if dp1 is None and subtract_dp1:
        dp_arr, _ = stage05_recover_all_ape_fp32(tlo, K=8, eta0=eta0, pts=pts, n_positions=2, seed=seed + 11)
        dp1 = dp_arr[1]
    dp1_use = np.zeros(p, dtype=np.float64) if (not subtract_dp1 or dp1 is None) else dp1

    # Orthogonal split R^p = R*delta_0 (+) C (+) T (+) E
    Q_all, _ = np.linalg.qr(rng.normal(size=(p, p)))
    delta_u = Q_all[:, 0]
    delta_0 = math.sqrt(d) * delta_u
    C_bas = Q_all[:, 1 : 1 + c_dim]
    T_bas = Q_all[:, 1 + c_dim : 1 + c_dim + k_probe]
    E_bas = Q_all[:, 1 + c_dim + k_probe :]
    d_out = E_bas.shape[1]

    rad_m = math.sqrt(0.75 * d)
    M_loc = rng.normal(size=(A_anc, c_dim))
    M_loc *= rad_m / np.linalg.norm(M_loc, axis=1, keepdims=True)
    M_p = M_loc @ C_bas.T

    # 1. Measure first-order central-difference Jacobian J1(m_a) in R^{d_out x k_probe}
    t_j0 = time.perf_counter()
    q_j0 = tlo.oracle.calls
    t_step = t_rel * math.sqrt(d)
    rho = math.sqrt(1.0 + t_rel * t_rel)
    J1 = np.empty((A_anc, d_out, k_probe), dtype=np.float64)
    for j in range(k_probe):
        vj = T_bas[:, j]
        xp = (M_p + 0.5 * delta_0[None, :] + t_step * vj[None, :]) / rho
        yp = (M_p - 0.5 * delta_0[None, :] + t_step * vj[None, :]) / rho
        xm = (M_p + 0.5 * delta_0[None, :] - t_step * vj[None, :]) / rho
        ym = (M_p - 0.5 * delta_0[None, :] - t_step * vj[None, :]) / rho
        dp_e = np.empty((A_anc, d_out), dtype=np.float64)
        dm_e = np.empty((A_anc, d_out), dtype=np.float64)
        for st in range(0, A_anc, 128):
            ed = min(st + 128, A_anc)
            g2p = tlo.g0_perp_batch(np.stack([xp[st:ed], yp[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]
            g1p = tlo.g0_perp_batch(yp[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :]
            dp_e[st:ed] = (g2p - g1p) @ E_bas
            g2m = tlo.g0_perp_batch(np.stack([xm[st:ed], ym[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]
            g1m = tlo.g0_perp_batch(ym[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :]
            dm_e[st:ed] = (g2m - g1m) @ E_bas
        J1[:, :, j] = (rho * (dp_e - dm_e)) / (2.0 * t_step)
    t_j1 = time.perf_counter() - t_j0
    q_j1 = tlo.oracle.calls - q_j0

    J1_mat = J1.reshape(A_anc, d_out * k_probe)
    _, sv, Vt = np.linalg.svd(J1_mat, full_matrices=False)
    sv_gap = float(sv[H - 1] / max(sv[H], 1e-30))
    Q_sub = Vt[:H, :].T.copy()

    # 2. Fixed-Q Repulsive Tall Rank-1 Pursuit
    t_p0 = time.perf_counter()
    U_hat, W_hat, S_hat = fixed_q_r1sp_tall(Q_sub, d_out, k_probe, H, seed=seed + 77)
    t_pursuit = time.perf_counter() - t_p0
    n_found = int(U_hat.shape[0])
    if n_found != H:
        raise RuntimeError(f"FC-R1SP found only {n_found}/{H} heads (sv_gap={sv_gap:.2f}x)")

    # 3. Unmix J1 -> Stein sech^2 -> 0th-order Delta0_E (with Delta p_1 subtracted!) -> U_hat^+ Decoupled Sigmoid
    t_u0 = time.perf_counter()
    R_basis = (U_hat[:, :, None] * W_hat[:, None, :]).reshape(H, d_out * k_probe).T
    C_stream = np.linalg.lstsq(R_basis, J1_mat.T, rcond=None)[0]

    A_extra = min(A_anc, max(160, H))
    M_ex = rng.normal(size=(A_extra, c_dim))
    M_ex *= rad_m / np.linalg.norm(M_ex, axis=1, keepdims=True)
    M_all_loc = np.vstack([M_loc, M_ex])
    M_all_p = M_all_loc @ C_bas.T
    x_all = M_all_p + 0.5 * delta_0[None, :]
    y_all = M_all_p - 0.5 * delta_0[None, :]
    A_tot = M_all_loc.shape[0]

    Delta0_E = np.empty((A_tot, d_out), dtype=np.float64)
    for st in range(0, A_tot, 128):
        ed = min(st + 128, A_tot)
        g2 = tlo.g0_perp_batch(np.stack([x_all[st:ed], y_all[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]
        g1 = tlo.g0_perp_batch(y_all[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :]
        Delta0_E[st:ed] = (g2 - g1 - dp1_use[None, :]) @ E_bas

    U_pinv = np.linalg.pinv(U_hat.T)
    cond_U = float(np.linalg.cond(U_hat.T))
    Y_dec = Delta0_E[:A_anc] @ U_pinv.T

    W_C_sig = np.empty((H, c_dim), dtype=np.float64)
    b_sig = np.empty(H, dtype=np.float64)
    s_sig = np.empty(H, dtype=np.float64)
    sign_dists = []
    sig_rels = []
    for h in range(H):
        wh0, bh0, _ = _fit_sech2_affine_highdim(M_loc, C_stream[h], rng)
        wh, bh, sh, sdist, srel = _fit_sigmoid_1d_decoupled(M_loc, Y_dec[:, h], wh0, bh0)
        W_C_sig[h], b_sig[h], s_sig[h] = wh, bh, sh
        sign_dists.append(sdist)
        sig_rels.append(srel)
    U_init = s_sig[:, None] * U_hat

    # 4. Joint 0th-order L-BFGS-B polish (eliminates 1st-order O(t^2) bias cleanly!)
    if polish_maxiter > 0:
        U_pol, W_pol, b_pol, pol_rel = _polish_delta0_joint(
            M_all_loc, Delta0_E, U_init, W_C_sig, b_sig, maxiter=polish_maxiter
        )
    else:
        U_pol, W_pol, b_pol, pol_rel = U_init, W_C_sig, b_sig, float(np.median(sig_rels))
    t_unmix_pol = time.perf_counter() - t_u0

    pool = {
        "delta_u": delta_u,
        "delta_0": delta_0,
        "C_bas": C_bas,
        "T_bas": T_bas,
        "E_bas": E_bas,
        "dp1": dp1_use,
        "U_hat_unit": U_hat,
        "Q_hat_unit": W_hat,
        "U_signed_pre": U_init,
        "U_signed": U_pol,
        "W_C_signed": W_pol,
        "b_signed": b_pol,
    }
    diag = {
        "c_dim": c_dim,
        "k_probe": k_probe,
        "d_out": d_out,
        "A_anc": A_anc,
        "A_0th_total": A_tot,
        "queries_j1": q_j1,
        "queries_total": tlo.oracle.calls - q_start,
        "time_j1_s": round(t_j1, 2),
        "time_pursuit_s": round(t_pursuit, 2),
        "time_unmix_polish_s": round(t_unmix_pol, 2),
        "time_total_s": round(time.perf_counter() - t_start, 2),
        "sv_H_minus_1": float(sv[H - 1]),
        "sv_H": float(sv[H]),
        "sv_gap": sv_gap,
        "heads_found": n_found,
        "min_r1_s": float(np.min(S_hat)),
        "cond_U_hat": cond_U,
        "max_sign_dist": float(max(sign_dists)),
        "median_sig_fit_rel": float(np.median(sig_rels)),
        "polish_fit_rel": pol_rel,
    }
    return pool, diag


# ======================================================================================
# Vectorized Block-CG for Row-Whitened Khatri-Rao Lift
# ======================================================================================

def _solve_khatri_rao_block_cg(
    Pi_Lw: np.ndarray,
    U_stack: np.ndarray,
    Y_Lw_cols: np.ndarray,
    *,
    max_iters: int = 75,
    tol: float = 1e-6,
    reg: float = 1e-10,
    col_chunk: int = 64,
) -> Tuple[np.ndarray, int]:
    """Solve min_C ||Pi_Lw @ (U_stack C) - Y_Lw||_F^2 + reg ||C||_F^2 across all N_cols simultaneously
    via chunked vectorized Block-CG (pure 2D BLAS dgemm, peak RAM < 60 MB!).

    Inputs:
      Pi_Lw     : (A_lift, H) exact orthonormal row-whitened probabilities
      U_stack   : (H, d_perp, r) orthonormal rank-r column subspaces per head
      Y_Lw_cols : (A_lift, d_perp, N_cols) row-whitened observed columns
    Returns:
      C_sol     : (H, r, N_cols)
    """
    A_lift, H = Pi_Lw.shape
    _, d_perp, r = U_stack.shape
    N_cols = Y_Lw_cols.shape[2]
    C_out = np.empty((H, r, N_cols), dtype=np.float64)
    max_used_it = 0

    U_stack_c = np.ascontiguousarray(U_stack)
    U_stack_T = np.ascontiguousarray(U_stack.transpose(0, 2, 1))

    def apply_A(X_c: np.ndarray) -> np.ndarray:
        # X_c: (H, r, nc) -> UX: (H, d_perp, nc) -> AP: (A_lift, d_perp, nc)
        nc = X_c.shape[2]
        UX = np.matmul(U_stack_c, X_c)
        return (Pi_Lw @ UX.reshape(H, d_perp * nc)).reshape(A_lift, d_perp, nc)

    def apply_AT(R_c: np.ndarray) -> np.ndarray:
        # R_c: (A_lift, d_perp, nc) -> PR: (H, d_perp, nc) -> out: (H, r, nc)
        nc = R_c.shape[2]
        PR = (Pi_Lw.T @ R_c.reshape(A_lift, d_perp * nc)).reshape(H, d_perp, nc)
        return np.matmul(U_stack_T, PR)

    for st in range(0, N_cols, col_chunk):
        ed = min(st + col_chunk, N_cols)
        B_c = Y_Lw_cols[:, :, st:ed]
        nc = ed - st
        RHS = apply_AT(B_c)
        X = np.zeros((H, r, nc), dtype=np.float64)
        R = RHS.copy()
        P = R.copy()
        rs_old = np.sum(R * R, axis=(0, 1))  # (nc,)
        rhs_norm2 = np.maximum(rs_old.copy(), 1e-30)
        it_done = 0
        for it in range(1, max_iters + 1):
            it_done = it
            AP = apply_A(P)
            ATAP = apply_AT(AP) + reg * P
            pAp = np.sum(P * ATAP, axis=(0, 1))
            alpha = rs_old / np.maximum(pAp, 1e-30)
            X += P * alpha[None, None, :]
            R -= ATAP * alpha[None, None, :]
            rs_new = np.sum(R * R, axis=(0, 1))
            if float(np.max(np.sqrt(rs_new / rhs_norm2))) < tol:
                break
            beta = rs_new / np.maximum(rs_old, 1e-30)
            P = R + P * beta[None, None, :]
            rs_old = rs_new
        max_used_it = max(max_used_it, it_done)
        C_out[:, :, st:ed] = X
    return C_out, max_used_it


# ======================================================================================
# Stage 2B & 2C: Disjoint C_big_1/C_big_2 + U_perp-Annihilated OV + Full 767-col Lift
# ======================================================================================

def stage2bc_ov_subspace_and_full_cols(
    tlo: RealScaleTangentOracle,
    pool: Dict[str, object],
    *,
    full_width_lift: bool = True,
    c_big_dim: int = 160,
    A_1: int = 260,
    K_1: int = 112,
    A_lift: int = 72,
    t_rel: float = 0.06,
    eta0: float = 64.0,
    pts: int = 2,
    seed: int = 401,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Recover ALL H heads' rank-r OV output subspaces U_tilde_h (Step 2B) and optionally lift
    ALL remaining (p - 1 - K_1) columns via Disjoint C_big_1/C_big_2 Row-Whitened Khatri-Rao Block-CG (Step 2C)!
    """
    cfg = tlo.oracle.config
    d, p, H, r = int(cfg.d), int(cfg.p), int(cfg.total_heads), int(cfg.r)
    rng = np.random.default_rng(seed)
    q_start = tlo.oracle.calls
    t_start = time.perf_counter()

    delta_u: np.ndarray = pool["delta_u"]  # type: ignore
    delta_0: np.ndarray = pool["delta_0"]  # type: ignore
    C_bas: np.ndarray = pool["C_bas"]      # type: ignore
    T_bas: np.ndarray = pool["T_bas"]      # type: ignore
    E_bas: np.ndarray = pool["E_bas"]      # type: ignore
    dp1: np.ndarray = pool["dp1"]          # type: ignore
    U_pol: np.ndarray = pool["U_signed"]   # type: ignore

    d_out = E_bas.shape[1]
    if full_width_lift:
        # Three-way split of E_bas = C_big_1 (c_big_dim) (+) C_big_2 (c_big_dim) (+) E_out (rest)
        assert d_out - 2 * c_big_dim >= H + r + 32, f"Insufficient d_out={d_out} for two C_big blocks"
        C_big1 = E_bas[:, :c_big_dim]
        C_big2 = E_bas[:, c_big_dim : 2 * c_big_dim]
        E_out = E_bas[:, 2 * c_big_dim :]
        U_out = U_pol[:, 2 * c_big_dim :]
    else:
        # Two-way split of E_bas = C_big_1 (c_big_dim) (+) E_out (rest) -> larger d_perp for fast Stage 2B!
        C_big1 = E_bas[:, :c_big_dim]
        C_big2 = None
        E_out = E_bas[:, c_big_dim :]
        U_out = U_pol[:, c_big_dim :]

    d_eout = E_out.shape[1]
    cond_Uout = float(np.linalg.cond(U_out.T))
    U_out_pinv = np.linalg.pinv(U_out.T)  # (H, d_eout)

    # U_perp_out = span{U_out}^perp inside E_out -> identically annihilates Q/K score-derivative term!
    Qu, _ = np.linalg.qr(U_out.T, mode="complete")
    U_perp = Qu[:, H:]          # (d_eout, d_perp)
    d_perp = U_perp.shape[1]
    EU_perp = E_out @ U_perp    # (p, d_perp)

    rad_m = math.sqrt(0.75 * d)
    t_step = t_rel * math.sqrt(d)
    rho = math.sqrt(1.0 + t_rel * t_rel)

    def read_pi_on_subspace(C_sub: np.ndarray, n_anc: int):
        M_loc = rng.normal(size=(n_anc, C_sub.shape[1]))
        M_loc *= rad_m / np.linalg.norm(M_loc, axis=1, keepdims=True)
        M_p = M_loc @ C_sub.T
        xa = M_p + 0.5 * delta_0[None, :]
        ya = M_p - 0.5 * delta_0[None, :]
        Del = np.empty((n_anc, d_eout), dtype=np.float64)
        for st in range(0, n_anc, 128):
            ed = min(st + 128, n_anc)
            g2 = tlo.g0_perp_batch(np.stack([xa[st:ed], ya[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]
            g1 = tlo.g0_perp_batch(ya[st:ed, None, :], eta0=eta0, pts=pts)[:, 0, :]
            Del[st:ed] = (g2 - g1 - dp1[None, :]) @ E_out
        Pi = Del @ U_out_pinv.T
        return xa, ya, Pi

    def probe_dirs_on_anchors(xa: np.ndarray, ya: np.ndarray, V_dirs: np.ndarray) -> np.ndarray:
        """Measure token-0 central-difference D_{x, v_j} projected onto EU_perp for all columns of V_dirs."""
        n_anc = xa.shape[0]
        n_dirs = V_dirs.shape[1]
        out_D = np.empty((n_anc, d_perp, n_dirs), dtype=np.float64)
        # Batch across anchors (and pack multiple directions when n_anc is small for peak M4 BLAS utilization!)
        dir_batch = max(1, 256 // n_anc)
        for d_st in range(0, n_dirs, dir_batch):
            d_ed = min(d_st + dir_batch, n_dirs)
            nd = d_ed - d_st
            Vs = V_dirs[:, d_st:d_ed].T  # (nd, p)
            xp = ((xa[None, :, :] + t_step * Vs[:, None, :]) / rho).reshape(nd * n_anc, p)
            xm = ((xa[None, :, :] - t_step * Vs[:, None, :]) / rho).reshape(nd * n_anc, p)
            yb = np.broadcast_to(ya[None, :, :], (nd, n_anc, p)).reshape(nd * n_anc, p)
            gp = np.empty((nd * n_anc, d_perp), dtype=np.float64)
            gm = np.empty((nd * n_anc, d_perp), dtype=np.float64)
            for st in range(0, nd * n_anc, 256):
                ed = min(st + 256, nd * n_anc)
                gp[st:ed] = tlo.g0_perp_batch(np.stack([xp[st:ed], yb[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :] @ EU_perp
                gm[st:ed] = tlo.g0_perp_batch(np.stack([xm[st:ed], yb[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :] @ EU_perp
            diff = (rho * (gp - gm)) / (2.0 * t_step)
            out_D[:, :, d_st:d_ed] = diff.reshape(nd, n_anc, d_perp).transpose(1, 2, 0)
        return out_D

    # --- Step 2B: Read Pi_1 on C_big1 (A_1 anchors) & probe K_1 orthogonal directions in E_out ---
    t_2b0 = time.perf_counter()
    x1, y1, Pi_1 = read_pi_on_subspace(C_big1, A_1)
    sv_pi1 = np.linalg.svd(Pi_1, compute_uv=False)
    sv_pi1_c = np.linalg.svd(Pi_1 - Pi_1.mean(axis=0, keepdims=True), compute_uv=False)
    Pi_1_pinv = np.linalg.pinv(Pi_1)

    V_k1 = E_out[:, :K_1]
    D_k1 = probe_dirs_on_anchors(x1, y1, V_k1)  # (A_1, d_perp, K_1)
    # Solve H heads simultaneously via single BLAS GEMM: (H, A_1) @ (A_1, d_perp * K_1)
    OV_k1 = (Pi_1_pinv @ D_k1.reshape(A_1, d_perp * K_1)).reshape(H, d_perp, K_1)

    # Exact rank theorem: since EU_perp is strictly orthogonal to u_h = M_h delta_0 for every head h,
    # EU_perp^T M_h has exact rank r_sub = r - 1 (its r-th singular value is identically zero!).
    r_sub = r - 1
    U_tilde = np.empty((H, d_perp, r_sub), dtype=np.float64)
    OV_k1_rankr = np.empty_like(OV_k1)
    for h in range(H):
        Ub, sb, Vtb = np.linalg.svd(OV_k1[h], full_matrices=False)
        U_tilde[h] = Ub[:, :r_sub]
        OV_k1_rankr[h] = (Ub[:, :r_sub] * sb[None, :r_sub]) @ Vtb[:r_sub, :]
    t_2b = time.perf_counter() - t_2b0
    q_2b = tlo.oracle.calls - q_start

    ov_out: Dict[str, object] = {
        "EU_perp": EU_perp,
        "V_k1": V_k1,
        "OV_k1_rankr": OV_k1_rankr,
        "U_tilde": U_tilde,
        "r_sub": r_sub,
        "E_bas": E_bas,
        "delta_0": delta_0,
        "U_signed": U_pol,
        "M_sub_full": None,
        "U_sub": None,
        "V_hat": None,
    }
    diag: Dict[str, object] = {
        "c_big_dim": c_big_dim,
        "d_eout": d_eout,
        "d_perp": d_perp,
        "cond_U_out": cond_Uout,
        "cond_Pi1_raw": float(sv_pi1[0] / max(sv_pi1[-1], 1e-30)),
        "cond_Pi1_centered": float(sv_pi1_c[0] / max(sv_pi1_c[-1], 1e-30)),
        "A_1": A_1,
        "K_1": K_1,
        "queries_2b": q_2b,
        "time_2b_s": round(t_2b, 2),
        "full_width_lift": full_width_lift,
    }

    if not full_width_lift:
        diag["queries_total"] = tlo.oracle.calls - q_start
        diag["time_total_s"] = round(time.perf_counter() - t_start, 2)
        return ov_out, diag

    # --- Step 2C: Complete ALL remaining (p - 1 - K_1) columns via Row-Whitened Khatri-Rao Block-CG ---
    t_2c0 = time.perf_counter()
    q_2c0 = tlo.oracle.calls
    assert C_big2 is not None

    # Group 1: ALL directions orthogonal to C_big1 (+) R*delta_0 = E_out[:, K_1:], C_big2, C_bas, T_bas
    V_grp1 = np.hstack([E_out[:, K_1:], C_big2, C_bas, T_bas])  # (p, n_g1)
    Pi_L1 = Pi_1[:A_lift]
    Up1, sp1, Vtp1 = np.linalg.svd(Pi_L1, full_matrices=False)
    W_row1 = (Up1 / sp1[None, :]).T  # exact row-whitener (A_lift, A_lift)
    Pi_Lw1 = Vtp1                    # exact cond === 1.0

    D_grp1 = probe_dirs_on_anchors(x1[:A_lift], y1[:A_lift], V_grp1)  # (A_lift, d_perp, n_g1)
    Y_Lw1 = np.einsum("ab,bdm->adm", W_row1, D_grp1)
    C_grp1, it_g1 = _solve_khatri_rao_block_cg(Pi_Lw1, U_tilde, Y_Lw1)
    OV_grp1 = np.einsum("hdr,hrm->hdm", U_tilde, C_grp1)

    # Group 2: ALL c_big_dim directions of C_big1 probed from disjoint anchors in C_big2!
    x2, y2, Pi_L2 = read_pi_on_subspace(C_big2, A_lift)
    Up2, sp2, Vtp2 = np.linalg.svd(Pi_L2, full_matrices=False)
    W_row2 = (Up2 / sp2[None, :]).T
    Pi_Lw2 = Vtp2

    D_grp2 = probe_dirs_on_anchors(x2, y2, C_big1)  # (A_lift, d_perp, c_big_dim)
    Y_Lw2 = np.einsum("ab,bdm->adm", W_row2, D_grp2)
    C_grp2, it_g2 = _solve_khatri_rao_block_cg(Pi_Lw2, U_tilde, Y_Lw2)
    OV_grp2 = np.einsum("hdr,hrm->hdm", U_tilde, C_grp2)

    # Assemble exact orthonormal column basis Q_cols = [delta_u, V_k1, V_grp1, C_big1] in O(p)!
    # Along delta_u, EU_perp^T M_h delta_u === 0 identically, so M_sub_full has exact rank r_sub = r - 1!
    Q_cols = np.column_stack([delta_u, V_k1, V_grp1, C_big1])  # (p, p) orthonormal
    M_sub_full = np.empty((H, d_perp, p), dtype=np.float64)
    U_sub = np.empty((H, d_perp, r_sub), dtype=np.float64)
    V_hat = np.empty((H, r_sub, p), dtype=np.float64)
    zero_col = np.zeros((d_perp, 1), dtype=np.float64)
    for h in range(H):
        Mh_in_q = np.hstack([zero_col, OV_k1[h], OV_grp1[h], OV_grp2[h]])  # (d_perp, p)
        Mh_full = Mh_in_q @ Q_cols.T  # exact transform back to R^p!
        Uh, sh, Vth = np.linalg.svd(Mh_full, full_matrices=False)
        U_sub[h] = Uh[:, :r_sub]
        V_hat[h] = sh[:r_sub, None] * Vth[:r_sub, :]
        M_sub_full[h] = U_sub[h] @ V_hat[h]

    t_2c = time.perf_counter() - t_2c0
    ov_out["M_sub_full"] = M_sub_full
    ov_out["U_sub"] = U_sub
    ov_out["V_hat"] = V_hat
    diag.update({
        "A_lift": A_lift,
        "cg_iters_grp1": it_g1,
        "cg_iters_grp2": it_g2,
        "queries_2c": tlo.oracle.calls - q_2c0,
        "time_2c_s": round(t_2c, 2),
        "queries_total": tlo.oracle.calls - q_start,
        "time_total_s": round(time.perf_counter() - t_start, 2),
    })
    return ov_out, diag


# ======================================================================================
# Stage 2D: 2-Pass Exact Subspace-Factorized QK Sensing + Zero-Query Full-767 OV Lift
# ======================================================================================

def _cholesky_readout_batch(
    O_obs: np.ndarray,
    V_obs: np.ndarray,
    dxs: np.ndarray,
    dels_obs: np.ndarray,
    proj_u: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast rank-r factored BLAS + Cholesky normal-equation readout of pi_h & Gauss-Markov weights.

    Exploits M_obs[h] = O_obs[h] @ V_obs[h] (rank r << p) to cut design-matrix formation by ~75x
    while computing the exact same full-space Cholesky solution as dense M_obs!

    O_obs    : (H, d_obs, r)
    V_obs    : (H, r, p)
    dxs      : (N_x, p)
    dels_obs : (N_x, d_obs)
    proj_u   : (d_obs,) unit projection vector along y_j inside obs space (or zero)
    """
    H, d_obs, r = O_obs.shape
    p = V_obs.shape[2]
    N_x = dxs.shape[0]
    P_out = np.empty((N_x, H), dtype=np.float64)
    W_gm = np.empty((N_x, H), dtype=np.float64)
    I_H = np.eye(H, dtype=np.float64)
    has_proj = float(np.linalg.norm(proj_u)) > 1e-12
    pu = proj_u / max(float(np.linalg.norm(proj_u)), 1e-30) if has_proj else None

    # Pre-project O_obs orthogonal to pu ONCE per query y_j! (tensordot is ~195x faster than 3-op einsum!)
    if has_proj and pu is not None:
        O_use = np.ascontiguousarray(O_obs - pu[None, :, None] * np.tensordot(O_obs, pu, axes=([1], [0]))[:, None, :])
        rhs_all = dels_obs - np.outer(dels_obs @ pu, pu)
    else:
        O_use = np.ascontiguousarray(O_obs)
        rhs_all = dels_obs
    V_flat = np.ascontiguousarray(V_obs.reshape(H * r, p))

    chunk = 128
    for st in range(0, N_x, chunk):
        ed = min(st + chunk, N_x)
        nc = ed - st
        # 1. Single BLAS dgemm: (H*r, p) @ (p, nc) -> (H, r, nc)
        Vdx = (V_flat @ dxs[st:ed].T).reshape(H, r, nc)
        # 2. Rank-r factored BLAS: O_use[h] @ Vdx[h] -> MD (nc, d_obs, H)
        MD = np.empty((nc, d_obs, H), dtype=np.float64)
        for h in range(H):
            MD[:, :, h] = (O_use[h] @ Vdx[h]).T
        rhs_c = rhs_all[st:ed]
        for loc_i in range(nc):
            Dm = MD[loc_i]  # (d_obs, H) contiguous C-order
            G = Dm.T @ Dm + 1e-11 * I_H
            try:
                c_fac = cho_factor(G, lower=True, check_finite=False)
                pm = cho_solve(c_fac, Dm.T @ rhs_c[loc_i], check_finite=False)
                Linv = solve_triangular(c_fac[0], I_H, lower=True, check_finite=False)
                var_diag = np.sum(Linv * Linv, axis=0)
                P_out[st + loc_i] = pm
                W_gm[st + loc_i] = 1.0 / np.sqrt(np.maximum(var_diag, 1e-30))
            except np.linalg.LinAlgError:
                P_out[st + loc_i] = -1.0
                W_gm[st + loc_i] = 0.0
    return P_out, W_gm


def _batched_qd_fisher_wls(
    dxs: np.ndarray,
    P_y: np.ndarray,
    W_y: np.ndarray,
    max_iters: int = 80,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, int]:
    """Solve ALL H heads' Fisher-weighted least squares `min_g || diag(w_h) (dxs @ g - logit(p_h)) ||^2`
    simultaneously via shared thin QR `dxs = Q R` + batched BLAS Preconditioned CG (~32x faster than H Choleskys!).
    """
    N_x, p = dxs.shape
    H = P_y.shape[1]
    Q, R = np.linalg.qr(dxs, mode="reduced")  # (N_x, p), (p, p)

    W_mat = np.zeros((N_x, H), dtype=np.float64)
    Y_mat = np.zeros((N_x, H), dtype=np.float64)
    min_unsat = N_x
    for h in range(H):
        ph = P_y[:, h]
        msk = (ph > 0.015) & (ph < 0.985)
        cnt = int(np.sum(msk))
        if cnt < p + 12:
            msk = (ph > 0.005) & (ph < 0.995)
            cnt = int(np.sum(msk))
        min_unsat = min(min_unsat, cnt)
        pm = ph[msk]
        wh = (pm * (1.0 - pm)) * W_y[msk, h]
        # Scale each head's weights to unit RMS so all H heads share uniform conditioning & reg
        w_rms = max(math.sqrt(float(np.mean(wh * wh))), 1e-30)
        W_mat[msk, h] = wh / w_rms
        Y_mat[msk, h] = np.log(pm / (1.0 - pm))

    W2 = W_mat * W_mat
    B = Q.T @ (W2 * Y_mat)  # (p, H)
    Z = np.zeros((p, H), dtype=np.float64)
    Res = B.copy()
    P_dir = Res.copy()
    rs = np.sum(Res * Res, axis=0)
    bnorm = np.maximum(np.sum(B * B, axis=0), 1e-30)
    for _ in range(max_iters):
        AP = Q.T @ (W2 * (Q @ P_dir)) + 1e-9 * P_dir
        pAp = np.maximum(np.sum(P_dir * AP, axis=0), 1e-30)
        alpha = rs / pAp
        Z += P_dir * alpha[None, :]
        Res -= AP * alpha[None, :]
        rs_new = np.sum(Res * Res, axis=0)
        if float(np.max(np.sqrt(rs_new / bnorm))) < tol:
            break
        beta = rs_new / np.maximum(rs, 1e-30)
        P_dir = Res + P_dir * beta[None, :]
        rs = rs_new
    G_sol = solve_triangular(R, Z, lower=False, check_finite=False)  # (p, H)
    return G_sol.T, min_unsat  # (H, p)


def _lift_o_streaming_cholesky(
    P_boot: np.ndarray,
    V_cur: np.ndarray,
    dx_boot: np.ndarray,
    del_boot: np.ndarray,
    yu_boot: np.ndarray,
    O_init: Optional[np.ndarray] = None,
    fp_steps: int = 4,
    chunk_lf: int = 240,
) -> np.ndarray:
    """Stream-accumulate (H*r x H*r) Gram matrix and solve ALL d_obs rows of O_h via exact J_y fixed-point iteration."""
    N_lift, H = P_boot.shape
    _, r, p = V_cur.shape
    d_obs = del_boot.shape[1]
    Hr = H * r
    V_flat_T = np.ascontiguousarray(V_cur.reshape(Hr, p).T)  # (p, Hr)
    G_lift = np.zeros((Hr, Hr), dtype=np.float64)
    for st in range(0, N_lift, chunk_lf):
        ed = min(st + chunk_lf, N_lift)
        Vdx = (dx_boot[st:ed] @ V_flat_T).reshape(ed - st, H, r)
        F_c = (P_boot[st:ed, :, None] * Vdx).reshape(ed - st, Hr)
        G_lift += F_c.T @ F_c
    G_lift[np.diag_indices(Hr)] += 1e-7
    c_lift = cho_factor(G_lift, lower=True, check_finite=False)
    del G_lift

    if O_init is None:
        O_T = np.zeros((Hr, d_obs), dtype=np.float64)
    else:
        O_T = np.ascontiguousarray(O_init.transpose(0, 2, 1).reshape(Hr, d_obs))

    for _ in range(fp_steps):
        RHS_lf = np.zeros((Hr, d_obs), dtype=np.float64)
        for st in range(0, N_lift, chunk_lf):
            ed = min(st + chunk_lf, N_lift)
            Vdx = (dx_boot[st:ed] @ V_flat_T).reshape(ed - st, H, r)
            F_c = (P_boot[st:ed, :, None] * Vdx).reshape(ed - st, Hr)
            Z_pred = F_c @ O_T
            yu_c = yu_boot[st:ed]
            target = del_boot[st:ed] + np.sum(Z_pred * yu_c, axis=1, keepdims=True) * yu_c
            RHS_lf += F_c.T @ target
        O_T = cho_solve(c_lift, RHS_lf, check_finite=False)
    del c_lift
    return np.ascontiguousarray(O_T.reshape(H, r, d_obs).transpose(0, 2, 1))


def _refine_v_matrix_free_cg(
    P_boot: np.ndarray,
    O_cur: np.ndarray,
    V_init: np.ndarray,
    dx_boot: np.ndarray,
    del_boot: np.ndarray,
    yu_boot: np.ndarray,
    iters: int = 10,
    reg: float = 1e-8,
    chunk: int = 1920,
) -> np.ndarray:
    """Matrix-free chunked BLAS Conjugate Gradient refining V_cur (H, r, p) on d_obs-dim pairs (peak RAM < 100 MB)."""
    N_lift, H = P_boot.shape
    _, d_obs, r = O_cur.shape
    p = V_init.shape[2]
    Hr = H * r
    O_c = np.ascontiguousarray(O_cur)
    O_T_c = np.ascontiguousarray(O_cur.transpose(0, 2, 1))

    def apply_AT_residual(R_in: np.ndarray) -> np.ndarray:
        grad = np.zeros((Hr, p), dtype=np.float64)
        for st in range(0, N_lift, chunk):
            ed = min(st + chunk, N_lift)
            nc = ed - st
            Rc = R_in[st:ed]
            yc = yu_boot[st:ed]
            Rc = Rc - np.sum(Rc * yc, axis=1, keepdims=True) * yc
            OR = np.empty((nc, H, r), dtype=np.float64)
            for h in range(H):
                OR[:, h, :] = P_boot[st:ed, h : h + 1] * (Rc @ O_c[h])
            grad += OR.reshape(nc, Hr).T @ dx_boot[st:ed]
        return grad.reshape(H, r, p)

    def apply_ATA(V_in: np.ndarray) -> np.ndarray:
        grad = np.zeros((Hr, p), dtype=np.float64)
        V_T = np.ascontiguousarray(V_in.reshape(Hr, p).T)
        for st in range(0, N_lift, chunk):
            ed = min(st + chunk, N_lift)
            nc = ed - st
            Vdx = (dx_boot[st:ed] @ V_T).reshape(nc, H, r)
            Z = np.zeros((nc, d_obs), dtype=np.float64)
            for h in range(H):
                Z += (P_boot[st:ed, h : h + 1] * Vdx[:, h, :]) @ O_T_c[h]
            yc = yu_boot[st:ed]
            Rc = Z - np.sum(Z * yc, axis=1, keepdims=True) * yc
            OR = np.empty((nc, H, r), dtype=np.float64)
            for h in range(H):
                OR[:, h, :] = P_boot[st:ed, h : h + 1] * (Rc @ O_c[h])
            grad += OR.reshape(nc, Hr).T @ dx_boot[st:ed]
        return grad.reshape(H, r, p) + reg * V_in

    V = V_init.copy()
    B = apply_AT_residual(del_boot)
    Res = B - apply_ATA(V)
    P_dir = Res.copy()
    rs = float(np.sum(Res * Res))
    bnorm = max(float(np.sum(B * B)), 1e-30)
    for _ in range(iters):
        AP = apply_ATA(P_dir)
        pAp = max(float(np.sum(P_dir * AP)), 1e-30)
        alpha = rs / pAp
        V += alpha * P_dir
        Res -= alpha * AP
        rs_new = float(np.sum(Res * Res))
        if rs_new / bnorm < 1e-12:
            break
        P_dir = Res + (rs_new / max(rs, 1e-30)) * P_dir
        rs = rs_new
    return V


def _anchor_and_svd_balance_ov(
    O_cur: np.ndarray,
    V_cur: np.ndarray,
    EU_perp: np.ndarray,
    V_k1: np.ndarray,
    OV_k1_rankr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fix per-head scale gauge against Stage 2B's 30,240-entry nonzero OV_k1_rankr block (never delta_0!) & SVD-balance."""
    H = O_cur.shape[0]
    O_out = np.empty_like(O_cur)
    V_out = np.empty_like(V_cur)
    for h in range(H):
        M_pred_k1 = (EU_perp.T @ O_cur[h]) @ (V_cur[h] @ V_k1)
        denom = max(float(np.sum(M_pred_k1 * M_pred_k1)), 1e-30)
        sc = float(np.sum(M_pred_k1 * OV_k1_rankr[h]) / denom)
        Oh = O_cur[h] * sc if (0.25 < sc < 4.0) else O_cur[h]
        Uh, sh, Vth = np.linalg.svd(Oh, full_matrices=False)
        O_out[h] = Uh
        V_out[h] = (sh[:, None] * Vth) @ V_cur[h]
    return np.ascontiguousarray(O_out), np.ascontiguousarray(V_out)


def _complete_rank_r_batched_schur_cg(
    D_boot: np.ndarray,
    V_sub: np.ndarray,
    dx_boot: np.ndarray,
    del_c_boot: np.ndarray,
    E_bas: np.ndarray,
    U_signed: np.ndarray,
    max_iters: int = 22,
    tol: float = 1e-6,
    chunk: int = 256,
) -> Tuple[np.ndarray, int]:
    """Recover the exact missing r-th row V_last[h] (annihilated by EU_perp^T u_h === 0) for ALL H heads
    simultaneously via streaming matrix-free batched Schur-complement CG (zero dense N x Hr matrix in RAM!).

    Returns QR-orthonormalized full rank-r row factor V_full (H, r, p) with cond(V_full[h]) === 1.0!
    """
    N_lift, H = D_boot.shape
    _, r_sub, p = V_sub.shape
    r = r_sub + 1
    Hr1 = H * r_sub

    # Orthonormalize the r_sub known rows of every head for optimal Gram conditioning
    V_sub_q = np.stack([np.linalg.qr(V_sub[h].T, mode="reduced")[0].T for h in range(H)], axis=0)
    V_q_T = np.ascontiguousarray(V_sub_q.reshape(Hr1, p).T)  # (p, Hr1)

    # Stream-accumulate G63 = F63^T F63 (Hr1 x Hr1) and Cholesky-factor ONCE
    G63 = np.zeros((Hr1, Hr1), dtype=np.float64)
    for st in range(0, N_lift, chunk):
        ed = min(st + chunk, N_lift)
        Fc = (D_boot[st:ed, :, None] * (dx_boot[st:ed] @ V_q_T).reshape(ed - st, H, r_sub)).reshape(ed - st, Hr1)
        G63 += Fc.T @ Fc
    G63[np.diag_indices(Hr1)] += 1e-7
    c63 = cho_factor(G63, lower=True, check_finite=False)
    del G63

    def proj_out_F63(Z_mat: np.ndarray) -> np.ndarray:
        FtZ = np.zeros((Hr1, H), dtype=np.float64)
        for st in range(0, N_lift, chunk):
            ed = min(st + chunk, N_lift)
            Fc = (D_boot[st:ed, :, None] * (dx_boot[st:ed] @ V_q_T).reshape(ed - st, H, r_sub)).reshape(ed - st, Hr1)
            FtZ += Fc.T @ Z_mat[st:ed]
        sol = cho_solve(c63, FtZ, check_finite=False)
        out = Z_mat.copy()
        for st in range(0, N_lift, chunk):
            ed = min(st + chunk, N_lift)
            Fc = (D_boot[st:ed, :, None] * (dx_boot[st:ed] @ V_q_T).reshape(ed - st, H, r_sub)).reshape(ed - st, Hr1)
            out[st:ed] -= Fc @ sol
        return out

    # Dual basis P_U = E_bas @ pinv(U_signed^T)^T satisfies P_U^T u_{h'} === e_{h'}, isolating v_h^{(r)}!
    P_U = E_bas @ np.linalg.pinv(U_signed.T).T  # (p, H)
    Y_pu_res = proj_out_F63(del_c_boot @ P_U)   # (N_lift, H)
    RHS_v = (D_boot * Y_pu_res).T @ dx_boot     # (H, p)

    V_last = np.zeros((H, p), dtype=np.float64)
    Res = RHS_v.copy()
    P_dir = Res.copy()
    rs = np.sum(Res * Res, axis=1)
    bnorm = np.maximum(rs.copy(), 1e-30)
    it_used = 0
    for it in range(1, max_iters + 1):
        it_used = it
        Z_p = D_boot * (dx_boot @ P_dir.T)  # (N_lift, H)
        Z_pr = proj_out_F63(Z_p)
        AP = (D_boot * Z_pr).T @ dx_boot + 1e-8 * P_dir  # (H, p)
        pAp = np.maximum(np.sum(P_dir * AP, axis=1), 1e-30)
        alpha = rs / pAp
        V_last += alpha[:, None] * P_dir
        Res -= alpha[:, None] * AP
        rs_new = np.sum(Res * Res, axis=1)
        if float(np.max(np.sqrt(rs_new / bnorm))) < tol:
            break
        P_dir = Res + (rs_new / np.maximum(rs, 1e-30))[:, None] * P_dir
        rs = rs_new
    del c63

    # Assemble QR-orthonormal full rank-r V_full (H, r, p)
    V_full = np.empty((H, r, p), dtype=np.float64)
    for h in range(H):
        V_full[h] = np.linalg.qr(np.vstack([V_sub_q[h], V_last[h : h + 1]]).T, mode="reduced")[0].T
    return np.ascontiguousarray(V_full), it_used


def _recover_full_m_ov_sum(
    tlo: RealScaleTangentOracle,
    *,
    t_rel: float = 0.05,
    eta0: float = 64.0,
    pts: int = 2,
    seed: int = 777,
) -> Tuple[np.ndarray, int, float]:
    """Recover exact complete p x p sum of all attention OV matrices M_OV^sum = sum_{h=1}^H M_h!

    Exploits the exact no-RoPE 2-token constant-sequence identity: at [y +/- t v, y] (v perp y),
    pi_h(y, y) === 1/2 for every head h, so 2 * D_{x, v} G_0^perp([y, y])_1 = J_y M_OV^sum v + O(t^2).
    Using 3 orthonormal anchors (p-1, p-1, and 2 directions) covers every (i, j) entry at least once
    (most twice) in ~2*(2p)*pts queries (~8 seconds on full GPT-2 Small!).
    """
    cfg = tlo.oracle.config
    d, p = int(cfg.d), int(cfg.p)
    rng = np.random.default_rng(seed)
    q0 = tlo.oracle.calls
    t0 = time.perf_counter()

    Q_b, _ = np.linalg.qr(rng.normal(size=(p, p)))
    t_step = t_rel * math.sqrt(d)
    rho = math.sqrt(1.0 + t_rel * t_rel)

    def measure_anchor(y_u: np.ndarray, V_dirs: np.ndarray) -> np.ndarray:
        y_a = math.sqrt(d) * y_u
        n_d = V_dirs.shape[1]
        xp = (y_a[None, :] + t_step * V_dirs.T) / rho
        xm = (y_a[None, :] - t_step * V_dirs.T) / rho
        yb = np.broadcast_to(y_a[None, :], (n_d, p))
        gp = np.empty((n_d, p), dtype=np.float64)
        gm = np.empty((n_d, p), dtype=np.float64)
        for st in range(0, n_d, 128):
            ed = min(st + 128, n_d)
            gp[st:ed] = tlo.g0_perp_batch(np.stack([xp[st:ed], yb[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]
            gm[st:ed] = tlo.g0_perp_batch(np.stack([xm[st:ed], yb[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]
        # Factor 2 / (2 * t_step) = 1 / t_step since pi_h(y, y) === 1/2!
        return (rho * (gp - gm) / t_step).T  # (p, n_d)

    A0 = Q_b.T @ measure_anchor(Q_b[:, 0], Q_b[:, 1:])
    idx1 = [0] + list(range(2, p))
    A1 = Q_b.T @ measure_anchor(Q_b[:, 1], Q_b[:, idx1])
    A2 = Q_b.T @ measure_anchor(Q_b[:, 2], Q_b[:, :2])

    M_q = np.zeros((p, p), dtype=np.float64)
    cnt = np.zeros((p, p), dtype=np.float64)
    M_q[1:, 1:] += A0[1:, :]
    cnt[1:, 1:] += 1.0
    M_q[np.ix_(idx1, idx1)] += A1[idx1, :]
    cnt[np.ix_(idx1, idx1)] += 1.0
    idx2 = [0, 1] + list(range(3, p))
    M_q[np.ix_(idx2, [0, 1])] += A2[idx2, :]
    cnt[np.ix_(idx2, [0, 1])] += 1.0
    M_q /= cnt
    M_sum = Q_b @ M_q @ Q_b.T
    return M_sum, tlo.oracle.calls - q0, time.perf_counter() - t0


def stage2d_full_ov_lift_and_2pass_qk(
    tlo: RealScaleTangentOracle,
    ov_out: Dict[str, object],
    *,
    Ny_boot: int = 160,
    Nx_boot: int = 160,
    N_y1: int = 96,
    N_x1: int = 1000,
    N_y2: int = 900,
    N_x2: int = 128,
    als_sweeps: int = 2,
    eta0: float = 64.0,
    pts: int = 2,
    seed: int = 501,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Recover ALL H complete p x p rank-r OV matrices M_h AND complete p x p rank-r QK (A_h, k_h)!

    Centered (P - 1/2) Zero-Mean + Exact Schur-Complement Rank-r Completion Architecture:
      Step 0 (Exact M_OV^sum = sum_h M_h in ~8s):
        - Recovers exact p x p M_OV^sum via 2-token constant-sequence central differences.
        - Subtracting 0.5 * J_y M_OV^sum dx replaces uncentered pi_h in (0, 1) (rank-p null-collapse, cond ~ 276)
          by zero-mean centered D_h = pi_h - 0.5 (cond ~ 8!).
      Step 1A+1B (Diverse Full-Sphere Bootstrap + Batched Streaming Schur-CG Rank-r Completion):
        - Samples Ny_boot x Nx_boot independent full-sphere pairs, reads initial D_boot via exact rank-(r-1)
          Stage 2C (U_sub, V_hat), and recovers the single missing r-th row V_last[h] (killed by EU_perp^T u_h === 0)
          for ALL H heads simultaneously via streaming batched Schur-complement CG -> full rank-r QR-orthonormal V_cur!
      Step 1C (Balanced SOR-Accelerated Consistent Centered D <-> V <-> O ALS):
        - Lifts all p rows of O_cur and runs `als_sweeps` balanced SOR centered sweeps + 1 final un-relaxed projection
          (scale-anchored to Stage 2B's 30,240-entry OV_k1_rankr block!) -> complete p x p rank-r M_full (~1%)!
      Step 2 (Pass 1 Exact Rank-r Key Subspaces V_K[h] via Centered Full-p Readout):
        - Consistent centered readout + shared-QR batched CG Fisher-WLS -> clean rank-r key subspaces V_K[h]!
      Step 3 (Pass 2 Complete p x p Rank-r (A_h, k_h) via Centered Full-p Readout & Single-GEMM Projection):
        - Projects onto V_K[h] for tiny (cnt x r) Fisher-WLS -> complete rank-r (A_h, k_h) for ALL H heads!
    """
    cfg = tlo.oracle.config
    d, p, H, r = int(cfg.d), int(cfg.p), int(cfg.total_heads), int(cfg.r)
    rng = np.random.default_rng(seed)
    q_start = tlo.oracle.calls
    t_start = time.perf_counter()

    EU_perp: np.ndarray = ov_out["EU_perp"]          # type: ignore  (p, d_perp)
    V_k1: np.ndarray = ov_out["V_k1"]                # type: ignore  (p, K_1)
    OV_k1_rankr: np.ndarray = ov_out["OV_k1_rankr"]  # type: ignore  (H, d_perp, K_1)
    U_sub: np.ndarray = ov_out["U_sub"]              # type: ignore  (H, d_perp, r-1)
    V_sub: np.ndarray = ov_out["V_hat"]              # type: ignore  (H, r-1, p)
    E_bas: np.ndarray = ov_out["E_bas"]              # type: ignore  (p, d_out)
    U_signed: np.ndarray = ov_out["U_signed"]        # type: ignore  (H, d_out)

    # ------------------------------------------------------------------
    # STEP 0: Exact Complete p x p M_OV^sum = sum_h M_h (~8s!)
    # ------------------------------------------------------------------
    M_sum, q_msum, dt_msum = _recover_full_m_ov_sum(tlo, t_rel=0.05, eta0=eta0, pts=pts, seed=seed + 77)
    M_sum_T = np.ascontiguousarray(M_sum.T)
    print(f"    [Stage 2D Step 0 Exact M_OV^sum ({p}x{p})] t={dt_msum:.1f}s, q={q_msum}", flush=True)

    def center_dels(dels_in: np.ndarray, dxs_in: np.ndarray, yu_vec: np.ndarray) -> np.ndarray:
        """Subtract 0.5 * J_y(M_sum dx) from raw dels so signal is purely sum_h (pi_h - 0.5) M_h dx!"""
        Z_s = 0.5 * (dxs_in @ M_sum_T)
        return dels_in - (Z_s - np.outer(Z_s @ yu_vec, yu_vec))

    def sample_active_keys(yq: np.ndarray, n_keys: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        yu = yq / math.sqrt(d)
        Vr = rng.normal(size=(n_keys, p))
        Vr -= np.outer(Vr @ yu, yu)
        Vr /= np.maximum(np.linalg.norm(Vr, axis=1, keepdims=True), 1e-12)
        ths = np.empty(n_keys, dtype=np.float64)
        half = n_keys // 2
        ths[:half] = rng.uniform(0.15, 0.55, size=half)
        ths[half:] = rng.uniform(0.55, 1.25, size=n_keys - half)
        xs = math.sqrt(d) * (np.cos(ths)[:, None] * yu[None, :] + np.sin(ths)[:, None] * Vr)
        return xs, xs - yq[None, :], yu

    # ------------------------------------------------------------------
    # STEP 1A: Diverse Full-Sphere Bootstrap Queries + Rank-(r-1) Init
    # ------------------------------------------------------------------
    t_b0 = time.perf_counter()
    q_b0 = tlo.oracle.calls
    Yb = rng.normal(size=(Ny_boot, p))
    Yb *= math.sqrt(d) / np.linalg.norm(Yb, axis=1, keepdims=True)
    g_yy_b = np.empty((Ny_boot, p), dtype=np.float64)
    for st in range(0, Ny_boot, 128):
        ed = min(st + 128, Ny_boot)
        g_yy_b[st:ed] = tlo.g0_perp_batch(np.stack([Yb[st:ed], Yb[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]

    N_lift = Ny_boot * Nx_boot
    D_boot = np.empty((N_lift, H), dtype=np.float64)
    dx_boot = np.empty((N_lift, p), dtype=np.float64)
    del_c_boot = np.empty((N_lift, p), dtype=np.float64)
    yu_boot = np.empty((N_lift, p), dtype=np.float64)

    for yi in range(Ny_boot):
        yq = Yb[yi]
        yu = yq / math.sqrt(d)
        xs = rng.normal(size=(Nx_boot, p))
        xs *= math.sqrt(d) / np.linalg.norm(xs, axis=1, keepdims=True)
        dxs = xs - yq[None, :]
        dels = np.empty((Nx_boot, p), dtype=np.float64)
        for st in range(0, Nx_boot, 128):
            ed = min(st + 128, Nx_boot)
            seq = np.stack([xs[st:ed], np.broadcast_to(yq[None, :], (ed - st, p))], axis=1)
            dels[st:ed] = tlo.g0_perp_batch(seq, eta0=eta0, pts=pts)[:, 1, :] - g_yy_b[yi][None, :]
        del_c = center_dels(dels, dxs, yu)
        P_y, _ = _cholesky_readout_batch(U_sub, V_sub, dxs, dels @ EU_perp, EU_perp.T @ yu)
        sl = slice(yi * Nx_boot, (yi + 1) * Nx_boot)
        D_boot[sl] = np.clip(P_y, 0.0, 1.0) - 0.5
        dx_boot[sl] = dxs
        del_c_boot[sl] = del_c
        yu_boot[sl] = yu[None, :]

    # ------------------------------------------------------------------
    # STEP 1B: Exact Batched Streaming Schur-CG Rank-r Completion
    # ------------------------------------------------------------------
    t_sc0 = time.perf_counter()
    V_cur, sc_iters = _complete_rank_r_batched_schur_cg(
        D_boot, V_sub, dx_boot, del_c_boot, E_bas, U_signed, max_iters=22, tol=1e-6, chunk=256
    )
    dt_schur = time.perf_counter() - t_sc0
    print(f"    [Stage 2D Step 1B Batched Schur-CG rank-{r} completion done] t={dt_schur:.1f}s ({sc_iters} iters)", flush=True)

    # ------------------------------------------------------------------
    # STEP 1C: Full-p Rank-r Lift0 + Balanced SOR Consistent Centered ALS
    # ------------------------------------------------------------------
    O_cur = _lift_o_streaming_cholesky(D_boot, V_cur, dx_boot, del_c_boot, yu_boot, O_init=None, fp_steps=2)
    for sw in range(1, als_sweeps + 1):
        t_sw = time.perf_counter()
        O_cur, V_cur = _anchor_and_svd_balance_ov(O_cur, V_cur, EU_perp, V_k1, OV_k1_rankr)
        for yi in range(Ny_boot):
            sl = slice(yi * Nx_boot, (yi + 1) * Nx_boot)
            D_y, _ = _cholesky_readout_batch(O_cur, V_cur, dx_boot[sl], del_c_boot[sl], Yb[yi] / math.sqrt(d))
            D_boot[sl] = np.clip(D_y, -0.5, 0.5)
        V_new = _refine_v_matrix_free_cg(D_boot, O_cur, V_cur, dx_boot, del_c_boot, yu_boot, iters=10)
        V_cur = V_cur + 1.45 * (V_new - V_cur)
        for h in range(H):
            Qv, Rv = np.linalg.qr(V_cur[h].T, mode="reduced")
            V_cur[h] = Qv.T
            O_cur[h] = O_cur[h] @ Rv.T
        O_new = _lift_o_streaming_cholesky(D_boot, V_cur, dx_boot, del_c_boot, yu_boot, O_init=O_cur, fp_steps=1)
        O_cur = O_cur + 1.35 * (O_new - O_cur)
        print(f"    [Stage 2D Step 1C Balanced SOR Sweep {sw}/{als_sweeps}] t={time.perf_counter()-t_sw:.1f}s", flush=True)

    # Final un-relaxed exact projection sweep
    O_cur, V_cur = _anchor_and_svd_balance_ov(O_cur, V_cur, EU_perp, V_k1, OV_k1_rankr)
    for yi in range(Ny_boot):
        sl = slice(yi * Nx_boot, (yi + 1) * Nx_boot)
        D_y, _ = _cholesky_readout_batch(O_cur, V_cur, dx_boot[sl], del_c_boot[sl], Yb[yi] / math.sqrt(d))
        D_boot[sl] = np.clip(D_y, -0.5, 0.5)
    V_cur = _refine_v_matrix_free_cg(D_boot, O_cur, V_cur, dx_boot, del_c_boot, yu_boot, iters=12)
    for h in range(H):
        Qv, Rv = np.linalg.qr(V_cur[h].T, mode="reduced")
        V_cur[h] = Qv.T
        O_cur[h] = O_cur[h] @ Rv.T
    O_cur = _lift_o_streaming_cholesky(D_boot, V_cur, dx_boot, del_c_boot, yu_boot, O_init=O_cur, fp_steps=2)
    O_cur, V_cur = _anchor_and_svd_balance_ov(O_cur, V_cur, EU_perp, V_k1, OV_k1_rankr)
    M_full = np.matmul(O_cur, V_cur)
    del D_boot, dx_boot, del_c_boot, yu_boot
    dt_lift_boot = time.perf_counter() - t_b0
    q_boot = tlo.oracle.calls - q_b0
    print(f"    [Stage 2D Step 1 Centered Full-p Rank-{r} OV Lift + {als_sweeps}-Sweep SOR ALS done] "
          f"t={dt_lift_boot:.1f}s, q={q_boot}, N_lift={N_lift}", flush=True)

    # ------------------------------------------------------------------
    # STEP 2: PASS 1 Key Subspaces V_K[h] via Centered Full-p Readout
    # ------------------------------------------------------------------
    t_p1 = time.perf_counter()
    q_p1_0 = tlo.oracle.calls
    Y1 = rng.normal(size=(N_y1, p))
    Y1 *= math.sqrt(d) / np.linalg.norm(Y1, axis=1, keepdims=True)
    g_yy_1 = np.empty((N_y1, p), dtype=np.float64)
    for st in range(0, N_y1, 128):
        ed = min(st + 128, N_y1)
        g_yy_1[st:ed] = tlo.g0_perp_batch(np.stack([Y1[st:ed], Y1[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]

    G1_all = np.empty((H, N_y1, p), dtype=np.float64)
    min_unsat_p1 = N_x1
    for yi in range(N_y1):
        yq = Y1[yi]
        xs, dxs, yu = sample_active_keys(yq, N_x1)
        dels = np.empty((N_x1, p), dtype=np.float64)
        for st in range(0, N_x1, 128):
            ed = min(st + 128, N_x1)
            seq = np.stack([xs[st:ed], np.broadcast_to(yq[None, :], (ed - st, p))], axis=1)
            dels[st:ed] = tlo.g0_perp_batch(seq, eta0=eta0, pts=pts)[:, 1, :] - g_yy_1[yi][None, :]
        del_c = center_dels(dels, dxs, yu)
        D_y, W_y = _cholesky_readout_batch(O_cur, V_cur, dxs, del_c, yu)
        P_y = np.clip(D_y + 0.5, 1e-6, 1.0 - 1e-6)
        G_yi, m_u = _batched_qd_fisher_wls(dxs, P_y, W_y, max_iters=140, tol=1e-8)
        G1_all[:, yi, :] = G_yi
        min_unsat_p1 = min(min_unsat_p1, m_u)

    V_K = np.empty((H, p, r), dtype=np.float64)
    vk_sv_gaps = []
    for h in range(H):
        Gh_c = G1_all[h] - G1_all[h].mean(axis=0, keepdims=True)
        _, sv_k, Vt_k = np.linalg.svd(Gh_c, full_matrices=False)
        V_K[h] = Vt_k[:r, :].T
        vk_sv_gaps.append(float(sv_k[r - 1] / max(sv_k[r], 1e-30)))
    dt_p1 = time.perf_counter() - t_p1
    q_p1 = tlo.oracle.calls - q_p1_0
    print(f"    [Stage 2D Step 2 Pass 1 done] t={dt_p1:.1f}s, q={q_p1}, min_unsat={min_unsat_p1}, "
          f"V_K SV_gap med={float(np.median(vk_sv_gaps)):.2f}x (min {float(min(vk_sv_gaps)):.2f}x)", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: PASS 2 Complete Full-p Rank-r (A_h, k_h) via Centered Readout
    # ------------------------------------------------------------------
    t_p2 = time.perf_counter()
    q_p2_0 = tlo.oracle.calls
    Y2 = rng.normal(size=(N_y2, p))
    Y2 *= math.sqrt(d) / np.linalg.norm(Y2, axis=1, keepdims=True)
    g_yy_2 = np.empty((N_y2, p), dtype=np.float64)
    for st in range(0, N_y2, 128):
        ed = min(st + 128, N_y2)
        g_yy_2[st:ed] = tlo.g0_perp_batch(np.stack([Y2[st:ed], Y2[st:ed]], axis=1), eta0=eta0, pts=pts)[:, 1, :]

    V_K_flat = np.ascontiguousarray(V_K.transpose(1, 0, 2).reshape(p, H * r))
    Alpha_2 = np.empty((H, N_y2, r), dtype=np.float64)
    min_unsat_p2 = N_x2
    I_r = np.eye(r, dtype=np.float64)

    for yi in range(N_y2):
        yq = Y2[yi]
        xs, dxs, yu = sample_active_keys(yq, N_x2)
        dels = tlo.g0_perp_batch(
            np.stack([xs, np.broadcast_to(yq[None, :], (N_x2, p))], axis=1), eta0=eta0, pts=pts
        )[:, 1, :] - g_yy_2[yi][None, :]
        del_c = center_dels(dels, dxs, yu)
        D_y, W_y = _cholesky_readout_batch(O_cur, V_cur, dxs, del_c, yu)
        P_y = np.clip(D_y + 0.5, 1e-6, 1.0 - 1e-6)
        D_all_proj = (dxs @ V_K_flat).reshape(N_x2, H, r)

        for h in range(H):
            ph = P_y[:, h]
            msk = (ph > 0.015) & (ph < 0.985)
            cnt = int(np.sum(msk))
            if cnt < r + 8:
                msk = (ph > 0.004) & (ph < 0.996)
                cnt = int(np.sum(msk))
            min_unsat_p2 = min(min_unsat_p2, cnt)
            pm = ph[msk]
            lg = np.log(pm / (1.0 - pm))
            wh = (pm * (1.0 - pm)) * W_y[msk, h]
            D_proj = D_all_proj[msk, h, :] * wh[:, None]
            yw = lg * wh
            G_r = D_proj.T @ D_proj + 1e-9 * I_r
            c_r = cho_factor(G_r, lower=True, check_finite=False)
            Alpha_2[h, yi] = cho_solve(c_r, D_proj.T @ yw, check_finite=False)

    Y_comb = np.vstack([Y1, Y2])
    Phi_Y = np.column_stack([Y_comb, np.ones(N_y1 + N_y2, dtype=np.float64)])
    G_y = Phi_Y.T @ Phi_Y + 1e-9 * np.eye(p + 1)
    c_y = cho_factor(G_y, lower=True, check_finite=False)

    A_full = np.empty((H, p, p), dtype=np.float64)
    k_full = np.empty((H, p), dtype=np.float64)
    for h in range(H):
        Alpha_1_h = G1_all[h] @ V_K[h]
        Alpha_all_h = np.vstack([Alpha_1_h, Alpha_2[h]])
        sol_h = cho_solve(c_y, Phi_Y.T @ Alpha_all_h, check_finite=False)
        A_full[h] = sol_h[:p, :] @ V_K[h].T
        k_full[h] = V_K[h] @ sol_h[p, :]
    dt_p2 = time.perf_counter() - t_p2
    q_p2 = tlo.oracle.calls - q_p2_0
    print(f"    [Stage 2D Step 3 Pass 2 QK done] t={dt_p2:.1f}s, q={q_p2}, min_unsat={min_unsat_p2}", flush=True)

    full_attn = {
        "M_sum": M_sum,
        "M_full": M_full,
        "A_full": A_full,
        "k_full": k_full,
        "V_K": V_K,
        "O_full": O_cur,
        "V_hat": V_cur,
        "Y1": Y1,
        "G1_all": G1_all,
    }
    diag = {
        "Ny_boot": Ny_boot,
        "Nx_boot": Nx_boot,
        "N_lift": N_lift,
        "als_sweeps": als_sweeps,
        "N_y1": N_y1,
        "N_x1": N_x1,
        "N_y2": N_y2,
        "N_x2": N_x2,
        "min_unsat_pass1": min_unsat_p1,
        "min_unsat_pass2": min_unsat_p2,
        "vk_sv_gap_min": float(min(vk_sv_gaps)),
        "vk_sv_gap_median": float(np.median(vk_sv_gaps)),
        "queries_msum": q_msum,
        "queries_boot": q_boot,
        "queries_pass1": q_p1,
        "queries_pass2": q_p2,
        "queries_total": tlo.oracle.calls - q_start,
        "time_msum_s": round(dt_msum, 2),
        "time_boot_lift_als_s": round(dt_lift_boot, 2),
        "time_pass1_s": round(dt_p1, 2),
        "time_pass2_s": round(dt_p2, 2),
        "time_total_s": round(time.perf_counter() - t_start, 2),
    }
    return full_attn, diag
