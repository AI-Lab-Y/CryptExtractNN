"""100% Pure-NumPy Linear Algebra & Optimization Primitives for Milestone R2 (ZERO SciPy!).

Eliminates both Apple M4 OpenBLAS/Accelerate SIGSEGV conflicts AND transitive `decimal` imports,
enabling `audit_ieee754_runtime(..., forbid_hp_modules=True, forbid_scipy=True)` across the ENTIRE
process (both online FP32 oracle and offline FP64 solver)!

Includes:
  - `inplace_blocked_cholesky` & `blocked_cholesky_solve` (< 40 MB scratch for 9216x9216!);
  - `solve_khatri_rao_block_cg` (chunked 2D BLAS Block-CG for Stage 2C);
  - `fixed_q_r1sp_steffensen` (Steffensen-accelerated rank-1 alternating projection pursuit);
  - `fit_sech2_pure`, `fit_sigmoid_1d_pure`, `lbfgs_pure` (pure-NumPy Stage 2A unmixing & polish).
"""
from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np


def inplace_blocked_cholesky(A: np.ndarray, block: int = 512) -> np.ndarray:
    """Factor SPD matrix A in-place into lower-triangular L (A_orig = L @ L.T), zeroing upper triangle.

    Peak temporary scratch is O(n * block) (< 40 MB for n=9216, block=512), saving ~650 MB over
    out-of-place `np.linalg.cholesky`!
    """
    n = A.shape[0]
    for j in range(0, n, block):
        j1 = min(j + block, n)
        L_jj = np.linalg.cholesky(A[j:j1, j:j1])
        A[j:j1, j:j1] = L_jj
        if j1 < n:
            P = np.linalg.solve(L_jj, A[j1:, j:j1].T).T
            A[j1:, j:j1] = P
            A[j:j1, j1:] = 0.0
            for i in range(j1, n, block):
                i1 = min(i + block, n)
                A[i:i1, j1:i1] -= P[i - j1 : i1 - j1] @ P[: i1 - j1].T
    return A


def blocked_cholesky_solve(L: np.ndarray, B: np.ndarray, block: int = 512) -> np.ndarray:
    """Solve (L @ L.T) @ X = B using blocked forward & backward triangular substitution (pure BLAS)."""
    n = L.shape[0]
    is_1d = (B.ndim == 1)
    X = B[:, None].copy() if is_1d else B.copy()
    for j in range(0, n, block):
        j1 = min(j + block, n)
        X[j:j1] = np.linalg.solve(L[j:j1, j:j1], X[j:j1])
        if j1 < n:
            X[j1:] -= L[j1:, j:j1] @ X[j:j1]
    blocks = list(range(0, n, block))
    for j in reversed(blocks):
        j1 = min(j + block, n)
        X[j:j1] = np.linalg.solve(L[j:j1, j:j1].T, X[j:j1])
        if j > 0:
            X[:j] -= L[j:j1, :j].T @ X[j:j1]
    return X[:, 0] if is_1d else X


def solve_khatri_rao_block_cg(
    Pi_Lw: np.ndarray,
    U_stack: np.ndarray,
    Y_Lw_cols: np.ndarray,
    *,
    max_iters: int = 75,
    tol: float = 1e-6,
    reg: float = 1e-9,
    col_chunk: int = 64,
) -> Tuple[np.ndarray, int]:
    """Chunked vectorized Block-CG solving min_C ||Pi_Lw @ (U_stack C) - Y_Lw||_F^2 + reg ||C||_F^2."""
    A_lift, H = Pi_Lw.shape
    _, d_perp, r = U_stack.shape
    N_cols = Y_Lw_cols.shape[2]
    C_out = np.empty((H, r, N_cols), dtype=np.float64)
    max_used_it = 0
    U_c = np.ascontiguousarray(U_stack)
    U_T = np.ascontiguousarray(U_stack.transpose(0, 2, 1))

    def apply_A(X_c: np.ndarray) -> np.ndarray:
        nc = X_c.shape[2]
        return (Pi_Lw @ np.matmul(U_c, X_c).reshape(H, d_perp * nc)).reshape(A_lift, d_perp, nc)

    def apply_AT(R_c: np.ndarray) -> np.ndarray:
        nc = R_c.shape[2]
        return np.matmul(U_T, (Pi_Lw.T @ R_c.reshape(A_lift, d_perp * nc)).reshape(H, d_perp, nc))

    for st in range(0, N_cols, col_chunk):
        ed = min(st + col_chunk, N_cols)
        nc = ed - st
        RHS = apply_AT(Y_Lw_cols[:, :, st:ed])
        X = np.zeros((H, r, nc), dtype=np.float64)
        R = RHS.copy()
        P = R.copy()
        rs_old = np.sum(R * R, axis=(0, 1))
        rhs_norm2 = np.maximum(rs_old.copy(), 1e-30)
        it_done = 0
        for it in range(1, max_iters + 1):
            it_done = it
            ATAP = apply_AT(apply_A(P)) + reg * P
            pAp = np.sum(P * ATAP, axis=(0, 1))
            alpha = rs_old / np.maximum(pAp, 1e-30)
            X += P * alpha[None, None, :]
            R -= ATAP * alpha[None, None, :]
            rs_new = np.sum(R * R, axis=(0, 1))
            if float(np.max(np.sqrt(rs_new / rhs_norm2))) < tol:
                break
            P = R + P * (rs_new / np.maximum(rs_old, 1e-30))[None, None, :]
            rs_old = rs_new
        max_used_it = max(max_used_it, it_done)
        C_out[:, :, st:ed] = X
    return C_out, max_used_it


def _refine_r1_steffensen_pure(
    u0: np.ndarray,
    w0: np.ndarray,
    B_flat: np.ndarray,
    d_out: int,
    k: int,
    max_iters: int = 80,
) -> Tuple[np.ndarray, np.ndarray, float]:
    u = u0 / max(float(np.linalg.norm(u0)), 1e-30)
    w = w0 / max(float(np.linalg.norm(w0)), 1e-30)
    c = B_flat @ np.outer(u, w).ravel()
    cn = float(np.linalg.norm(c))
    if cn < 1e-30:
        return u, w, 0.0
    c /= cn

    def ap_step(cv: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        X = (cv @ B_flat).reshape(d_out, k)
        ev, evec = np.linalg.eigh(X.T @ X)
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
        c1, _, _, _ = ap_step(c)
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
        acc = False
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
                        acc = True
        if not acc:
            c = c2
        if float(np.linalg.norm(d2)) < 1e-11:
            break
    _, sf, uf, wf = ap_step(c)
    return (uf, wf, sf) if sf >= best_s else (best_u, best_w, best_s)


def fixed_q_r1sp_steffensen(
    Q: np.ndarray,
    d_out: int,
    k: int,
    m_target: int,
    *,
    seed: int = 0,
    tau_hit: float = 0.80,
    tau_accept: float = 0.88,
    max_rounds: int = 140,
    patience: int = 10,
    u_dedup_thr: float = 0.995,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-Q Rank-1 Subspace Pursuit with Steffensen AP refinement and stale-round early stopping."""
    m_sub = Q.shape[1]
    B_flat = np.ascontiguousarray(Q.T)
    rng = np.random.default_rng(seed)
    found_u, found_w, found_s = [], [], []
    Z_buf = np.zeros((m_sub, m_target), dtype=np.float64)
    n_z = 0

    def try_add(u0: np.ndarray, w0: np.ndarray, thr: float) -> bool:
        nonlocal n_z
        ur, wr, sr = _refine_r1_steffensen_pure(u0, w0, B_flat, d_out, k)
        if sr < thr:
            return False
        for uj, wj in zip(found_u, found_w):
            au = abs(float(ur @ uj))
            if au >= u_dedup_thr or au * abs(float(wr @ wj)) >= 0.88:
                return False
        cv = B_flat @ np.outer(ur, wr).ravel()
        nc = float(np.linalg.norm(cv))
        if nc < 1e-10:
            return False
        cv /= nc
        found_u.append(ur)
        found_w.append(wr)
        found_s.append(sr)
        v = cv.copy()
        if n_z > 0:
            Zo = Z_buf[:, :n_z]
            v -= Zo @ (Zo.T @ v)
            v -= Zo @ (Zo.T @ v)
        nv = float(np.linalg.norm(v))
        if nv > 1e-10 and n_z < m_target:
            Z_buf[:, n_z] = v / nv
            n_z += 1
        return True

    stale_rounds = 0
    for rnd in range(max_rounds):
        if len(found_u) >= m_target:
            break
        n_before = len(found_u)
        rem = m_target - len(found_u)
        if rem <= 8 and n_z >= m_sub - 8:
            Zo = Z_buf[:, :n_z]
            ev, evec = np.linalg.eigh(np.eye(m_sub) - Zo @ Zo.T)
            for idx in range(m_sub - 1, -1, -1):
                if ev[idx] > 0.25:
                    X0 = (evec[:, idx] @ B_flat).reshape(d_out, k)
                    _, ev0 = np.linalg.eigh(X0.T @ X0)
                    w0 = ev0[:, -1]
                    u0 = X0 @ w0
                    u0 /= max(float(np.linalg.norm(u0)), 1e-30)
                    try_add(u0, w0, tau_accept * 0.90)
                    if len(found_u) >= m_target:
                        break
            if len(found_u) >= m_target:
                break

        b = 128 if rem > 24 else 160
        C = rng.normal(size=(b, m_sub))
        if n_z > 0:
            Zo = Z_buf[:, :n_z]
            C -= (C @ Zo) @ Zo.T
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        T_ap = 22 if rnd < 25 else 34
        n_rep = np.linspace(0, min(T_ap - 6, 14), b).astype(np.int64)
        w1 = rng.normal(size=(b, k))
        w1 /= np.maximum(np.linalg.norm(w1, axis=1, keepdims=True), 1e-12)
        s1 = np.zeros(b)
        u1 = np.zeros((b, d_out))
        for t in range(T_ap):
            X = (C @ B_flat).reshape(b, d_out, k)
            for _ in range(3):
                u1 = np.einsum("bij,bj->bi", X, w1)
                nu = np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-15)
                s1 = nu[:, 0]
                u1 /= nu
                w1 = np.einsum("bi,bij->bj", u1, X)
                w1 /= np.maximum(np.linalg.norm(w1, axis=1, keepdims=True), 1e-15)
            C = (u1[:, :, None] * w1[:, None, :]).reshape(b, d_out * k) @ B_flat.T
            if n_z > 0:
                msk = t < n_rep
                if np.any(msk):
                    Zo = Z_buf[:, :n_z]
                    C[msk] -= (C[msk] @ Zo) @ Zo.T
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        order = np.argsort(-s1)[:32]
        thr_now = tau_hit if rnd < 20 else max(0.65, tau_hit - 0.10)
        thr_acc = tau_accept if rnd < 30 else max(0.76, tau_accept - 0.08)
        for idx in order:
            if s1[idx] < thr_now:
                break
            if n_z > 0 and float(np.linalg.norm(Z_buf[:, :n_z].T @ C[idx])) > 0.994:
                continue
            try_add(u1[idx], w1[idx], thr_acc)
            if len(found_u) >= m_target:
                break
        if len(found_u) == n_before:
            stale_rounds += 1
            if stale_rounds >= patience:
                break
        else:
            stale_rounds = 0
    return (
        np.stack(found_u, axis=0) if found_u else np.zeros((0, d_out)),
        np.stack(found_w, axis=0) if found_w else np.zeros((0, k)),
        np.array(found_s, dtype=np.float64),
    )


def fit_sech2_pure(M_anc: np.ndarray, p_obs: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Pure-NumPy Stein Generalized-Eigenvalue sech^2 initializer + VarPro Levenberg-Marquardt."""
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
    nm = float(np.linalg.norm(mu_p))
    if nm > 1e-12:
        cand_dirs.append(mu_p / nm)

    X_full = np.column_stack([M_anc, np.ones(A, dtype=np.float64)])
    rhos = np.array([0.04, 0.08, 0.16, 0.28, 0.45, 0.70, 1.10, 1.70], dtype=np.float64)
    bs = np.linspace(-4.5, 4.5, 23)

    def eval_rj(th: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        u = np.clip(0.5 * (X_full @ th), -25.0, 25.0)
        t = np.tanh(u)
        f = 1.0 - t * t
        fn2 = max(float(np.dot(f, f)), 1e-30)
        al = float(np.dot(f, p_u) / fn2)
        res = al * f - p_u
        df = -(f * t)[:, None] * X_full
        J = al * df - np.outer(f, (f @ (al * df)) / fn2)
        return res, J, float(np.linalg.norm(res))

    def run_lm(th0: np.ndarray, max_it: int = 40) -> Tuple[np.ndarray, float]:
        th = th0.copy()
        lam = 1e-3
        for _ in range(max_it):
            res, J, rel = eval_rj(th)
            if rel < 1e-7:
                return th, rel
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
                _, _, rel_n = eval_rj(th_n)
                if rel_n < rel:
                    th = th_n
                    lam = max(lam * 0.3, 1e-12)
                    acc = True
                    if float(np.linalg.norm(stp)) < 1e-9:
                        return th, rel_n
                    break
                lam *= 8.0
            if not acc:
                break
        return th, eval_rj(th)[2]

    best_th, best_rel = np.zeros(c_dim + 1), 1e9
    for d_u in cand_dirs:
        proj = M_anc @ d_u
        best_e, best_g = 1e9, None
        for rho in rhos:
            z = np.clip(0.5 * (rho * proj[:, None] + bs[None, :]), -20.0, 20.0)
            F = 1.0 - np.tanh(z) ** 2
            fn2 = np.maximum(np.sum(F * F, axis=0), 1e-30)
            al = (p_u @ F) / fn2
            e2 = 1.0 - al * al * fn2
            bi = int(np.argmin(e2))
            if e2[bi] < best_e:
                best_e = float(e2[bi])
                best_g = np.append(rho * d_u, bs[bi])
        if best_g is not None:
            th_f, rel_f = run_lm(best_g)
            if rel_f < best_rel:
                best_th, best_rel = th_f, rel_f
            if best_rel < 5e-3:
                break
    return best_th[:c_dim].copy(), float(best_th[c_dim]), best_rel


def fit_sigmoid_1d_pure(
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
    y_nrm = max(float(np.linalg.norm(y_h)), 1e-30)

    def rj(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        z = np.clip(X_bar @ theta, -30.0, 30.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        sn2 = max(float(np.dot(sig, sig)), 1e-30)
        sc = float(np.dot(sig, y_h) / sn2)
        res = sc * sig - y_h
        dsig = (sig * (1.0 - sig))[:, None] * X_bar
        J = sc * dsig - np.outer(sig, (sig @ (sc * dsig)) / sn2)
        return res, J, sc, float(np.linalg.norm(res) / y_nrm)

    lam = 1e-3
    s_h = 2.0 * alpha
    for _ in range(30):
        res, J, sc, rel = rj(th)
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
            _, _, sc_n, rel_n = rj(th_n)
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
    _, _, s_h, rel_fin = rj(th)
    return th[:c_dim].copy(), float(th[c_dim]), s_h, sign_dist, rel_fin


def lbfgs_pure(
    fn_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    x0: np.ndarray,
    *,
    maxiter: int = 140,
    m_hist: int = 20,
) -> Tuple[np.ndarray, float]:
    """Pure-NumPy two-loop L-BFGS with Armijo backtracking (zero SciPy)."""
    x = x0.astype(np.float64).copy()
    f, g = fn_grad(x)
    s_list, y_list, rho_list = [], [], []
    for _ in range(maxiter):
        gn = float(np.linalg.norm(g))
        if gn < 1e-9:
            break
        q = g.copy()
        alphas = []
        for s, y, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho * float(np.dot(s, q))
            alphas.append(a)
            q -= a * y
        if y_list:
            gamma = float(np.dot(s_list[-1], y_list[-1])) / max(float(np.dot(y_list[-1], y_list[-1])), 1e-30)
            r = gamma * q
        else:
            r = q / max(gn, 1.0)
        for (s, y, rho), a in zip(zip(s_list, y_list, rho_list), reversed(alphas)):
            b = rho * float(np.dot(y, r))
            r += s * (a - b)
        p_dir = -r
        dg = float(np.dot(g, p_dir))
        if dg >= 0.0:
            p_dir = -g
            dg = -gn * gn
        step = 1.0
        accepted = False
        for _ in range(18):
            xn = x + step * p_dir
            fn, gn_v = fn_grad(xn)
            if fn <= f + 1e-4 * step * dg:
                s_k = xn - x
                y_k = gn_v - g
                sy = float(np.dot(s_k, y_k))
                if sy > 1e-18:
                    s_list.append(s_k)
                    y_list.append(y_k)
                    rho_list.append(1.0 / sy)
                    if len(s_list) > m_hist:
                        s_list.pop(0)
                        y_list.pop(0)
                        rho_list.pop(0)
                x, f, g = xn, fn, gn_v
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    return x, f
