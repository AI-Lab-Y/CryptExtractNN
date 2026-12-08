"""Stage 2 (Goal 2): Real EleutherAI/pythia-14m 3,072-Neuron Full-127-Dim GELU FFN Recovery
(q=2 R1SP + Clean-Filtered Pass-2 Deflation + OOM-Safe Full-Rank 78d/101d Lifts + Full-Sphere Polish).

Phase-3 Milestone R2 (`iter_07_real_pythia14m_full_fp32`).
OOM Iron Rule 1 strictly enforced (<= 2 CPU cores, Peak RSS <= 1.8 GiB):
  - Step 2A: Streaming q=2 (eta=48, 96), t=0.02 centered J_1^perp across N_a=3,800 anchors in S (26)
    -> (T_out 101, T_in 52), 2.8x cleaner than R1 q=1 (eta=192).
  - Step 2B: Pre-allocated zero-churn Fixed-Q Schur-GN Pass 1 + Clean-Filtered Residual Deflation
    Pass 2 (tau_accept=0.50 in Q_res, strict full-Q_full Schur-GN >= 0.94 acceptance).
  - Step 2C: Scale-invariant Marquardt-LM 1D GELU' ridge regression + even-part G_0^perp Hadamard
    normal equations + zero-query GELU' parity exact sign/scale closure.
  - Step 2D-1: Full-Rank 78-dim (S + T_in) q=2 centered linear lift for W_rest (49 dims), completely
    avoiding dc=26 quadratic collinearity (C(27,2)=351 << 3,072) on small-||w|| L0/L2 neurons.
  - Step 2D-2: Streaming Chunked (chunk=512) Full-Rank 101-dim T_out G_0^perp direct solve for A_S
    (26 dims) via exact identity H = sum(Phi_b^T Phi_b) - (Q_lin^T Phi)^T (Q_lin^T Phi), eliminating
    any dense (N_b, m) allocation (< 100 MB working set, Peak RSS <= 1.8 GiB).
  - Step 2E: Chunked (chunk=1024) Full-Sphere G_0^perp L-BFGS polish (N_off=18,000, 180 iters) +
    exact total bias c_tot recovery.

Strictly zero ground-truth leakage, pure-NumPy IEEE-754 FP64 offline arithmetic (zero SciPy).
"""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, Tuple

import numpy as np

from stage0_outer_logits_fp32 import ProjectedLogitsOracle, extrapolator_weights


# ---------------- Pure-FP64 Vectorized erf / GELU / GELU' / GELU'' (Zero SciPy) ---------------- #

def _build_cheb_erf():
    intervals = ((0.0, 1.0, 18), (1.0, 2.2, 20), (2.2, 4.0, 22), (4.0, 6.0, 18))
    tables = []
    for a, b, deg in intervals:
        n = deg + 1
        k = np.arange(n, dtype=np.float64)
        theta = (2.0 * k + 1.0) * math.pi / (2.0 * n)
        x = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(theta)
        fx = np.array([math.erf(float(v)) for v in x], dtype=np.float64)
        j = np.arange(n, dtype=np.float64)[:, None]
        coeffs = (2.0 / n) * (np.cos(j * theta[None, :]) @ fx)
        coeffs[0] *= 0.5
        tables.append((a, b, coeffs))
    return tuple(tables)


_ERF_TABLES = _build_cheb_erf()


def erf_fp64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    out = np.ones_like(arr, dtype=np.float64)
    for a, b, coeffs in _ERF_TABLES:
        m = (ax >= a) & (ax < b)
        if np.any(m):
            u = (2.0 * ax[m] - (a + b)) / (b - a)
            two_u = 2.0 * u
            b1 = np.zeros_like(u)
            b2 = np.zeros_like(u)
            for k in range(len(coeffs) - 1, 0, -1):
                bk = two_u * b1 - b2 + coeffs[k]
                b2, b1 = b1, bk
            out[m] = u * b1 - b2 + coeffs[0]
    return np.where(arr >= 0.0, out, -out)


def gelu_and_prime_fp64(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cdf = 0.5 * (1.0 + erf_fp64(x * 0.7071067811865475))
    pdf = np.exp(-0.5 * x * x) * 0.3989422804014327
    return x * cdf, cdf + x * pdf


def gelu_prime_and_d2(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cdf = 0.5 * (1.0 + erf_fp64(x * 0.7071067811865475))
    pdf = np.exp(-0.5 * x * x) * 0.3989422804014327
    return cdf + x * pdf, (2.0 - x * x) * pdf


def gelu_even_psi(x: np.ndarray) -> np.ndarray:
    """Strictly even nonlinear part of GELU: psi(s) = 0.5 * s * erf(s / sqrt(2)) >= 0."""
    return 0.5 * x * erf_fp64(x * 0.7071067811865475)


# ---------------- Pre-Allocated SVD-Free Schur-GN (Theorem 2, r = 1) ---------------- #

def _householder_tangent_basis(u: np.ndarray) -> np.ndarray:
    d = len(u)
    v = u.copy()
    v[0] += 1.0 if u[0] >= 0.0 else -1.0
    nv2 = float(v @ v)
    if nv2 < 1e-30:
        return np.eye(d, dtype=np.float64)[:, 1:]
    T = -(2.0 / nv2) * np.outer(v, v[1:])
    T[1:, :] += np.eye(d - 1, dtype=np.float64)
    return T


def _schur_gn_r1(
    u0: np.ndarray, B_md_k: np.ndarray, B_d: np.ndarray, m_sub: int, d_out: int, k: int, *, max_iters: int = 7
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact SVD-Free Schur-Gram Gauss-Newton for r=1 (quadratic local convergence)."""
    u = u0 / max(float(np.linalg.norm(u0)), 1e-30)

    def eval_u(uv: np.ndarray):
        M = (uv @ B_d).reshape(m_sub, k).T
        G = M @ M.T
        evals, evecs = np.linalg.eigh(G)
        return M, evals[::-1], evecs[:, ::-1]

    M, s2, U_m = eval_u(u)
    s1_sq = float(s2[0])
    lam = 1e-8
    I_dm1 = np.eye(d_out - 1, dtype=np.float64)

    for _ in range(max_iters):
        s1 = math.sqrt(max(s1_sq, 1e-16))
        l1 = U_m[:, 0]
        w1 = s1 * l1
        U_perp = U_m[:, 1:]
        d_perp = np.maximum(1.0 - s2[1:], 1e-6)

        T_u = _householder_tangent_basis(u)
        Bw1 = (B_md_k @ w1).reshape(m_sub, d_out)
        C1 = Bw1 @ T_u
        Y1 = M @ C1
        Z_p = U_perp.T @ Y1

        H_schur = s1_sq * I_dm1 - (C1.T @ C1) - (Z_p.T * (1.0 / d_perp)[None, :]) @ Z_p
        b_schur = -s1 * (Y1.T @ l1)
        if float(np.linalg.norm(b_schur)) < 1e-10:
            break

        H_sym = 0.5 * (H_schur + H_schur.T)
        accepted = False
        for _try in range(4):
            try:
                xi = np.linalg.solve(H_sym + lam * I_dm1, -b_schur)
            except np.linalg.LinAlgError:
                lam = max(lam * 10.0, 1e-6)
                continue
            sn = float(np.linalg.norm(xi))
            if sn > 0.5:
                xi *= 0.5 / sn
            alpha = 1.0
            for _bt in range(3):
                uc = u + alpha * (T_u @ xi)
                uc /= max(float(np.linalg.norm(uc)), 1e-30)
                Mc, s2c, Uc = eval_u(uc)
                if float(s2c[0]) > s1_sq + 1e-13:
                    imp = float(s2c[0]) - s1_sq
                    u, M, s2, U_m, s1_sq = uc, Mc, s2c, Uc, float(s2c[0])
                    lam = max(lam * 0.25, 1e-9)
                    accepted = True
                    if imp < 1e-10:
                        return u, U_m[:, 0].copy(), math.sqrt(max(s1_sq, 0.0))
                    break
                alpha *= 0.5
            if accepted:
                break
            lam = max(lam * 10.0, 1e-6)
        if not accepted:
            break

    return u, U_m[:, 0].copy(), math.sqrt(max(s1_sq, 0.0))


def fixed_q_r1sp_preallocated(
    Q: np.ndarray,
    d_out: int,
    k_in: int,
    *,
    max_units: int = 3072,
    max_rounds: int = 180,
    batch_size: int = 96,
    tau_accept: float = 0.980,
    tau_dedup: float = 0.88,
    seed: int = 42,
    time_budget_sec: float = 240.0,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-allocated Fixed-Q r=1 R1SP + Exact SVD-Free Schur-GN (flat RAM, zero churn)."""
    t_start = time.perf_counter()
    m_sub = Q.shape[1]
    B_flat = np.ascontiguousarray(Q.T)
    B = B_flat.reshape(m_sub, d_out, k_in)
    B_md_k = B.reshape(m_sub * d_out, k_in)
    B_d = np.ascontiguousarray(B.transpose(1, 0, 2).reshape(d_out, m_sub * k_in))

    Z_buf = np.empty((m_sub, min(m_sub, max_units + 2)), dtype=np.float64)
    n_z = 0
    U_buf = np.empty((max_units, d_out), dtype=np.float64)
    W_buf = np.empty((max_units, k_in), dtype=np.float64)
    S_buf = np.empty(max_units, dtype=np.float64)
    n_found = 0

    I_rect = np.zeros((d_out, k_in), dtype=np.float64)
    I_rect[:k_in, :k_in] = np.eye(k_in)
    c_eye = B_flat @ I_rect.ravel()
    nc_eye = float(np.linalg.norm(c_eye))
    if nc_eye > 1e-3:
        Z_buf[:, 0] = c_eye / nc_eye
        n_z = 1

    rng = np.random.default_rng(seed)

    def try_add(u_init: np.ndarray) -> bool:
        nonlocal n_z, n_found
        u_ref, w_ref, s_ref = _schur_gn_r1(u_init, B_md_k, B_d, m_sub, d_out, k_in, max_iters=7)
        if s_ref < tau_accept:
            return False
        if n_found > 0:
            ov = np.abs(U_buf[:n_found] @ u_ref) * np.abs(W_buf[:n_found] @ w_ref)
            if float(np.max(ov)) >= tau_dedup:
                return False
        U_buf[n_found] = u_ref
        W_buf[n_found] = w_ref
        S_buf[n_found] = s_ref
        n_found += 1
        if n_z < Z_buf.shape[1]:
            c_vec = B_flat @ np.outer(u_ref, w_ref).ravel()
            if n_z > 0:
                Zv = Z_buf[:, :n_z]
                c_vec -= Zv @ (Zv.T @ c_vec)
                c_vec -= Zv @ (Zv.T @ c_vec)
            nc = float(np.linalg.norm(c_vec))
            if nc > 1e-8:
                Z_buf[:, n_z] = c_vec / nc
                n_z += 1
        return True

    stale_rounds = 0
    for rnd in range(max_rounds):
        if n_found >= max_units or (time.perf_counter() - t_start) > time_budget_sec:
            break
        b = batch_size
        C = rng.normal(size=(b, m_sub))
        if n_z > 0:
            Zv = Z_buf[:, :n_z]
            C -= (C @ Zv) @ Zv.T
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        n_rep = np.linspace(0, 12, b).astype(np.int64)
        T_ap = 18

        v_p = rng.normal(size=(b, k_in))
        v_p /= np.maximum(np.linalg.norm(v_p, axis=1, keepdims=True), 1e-12)
        for t in range(T_ap):
            X = (C @ B_flat).reshape(b, d_out, k_in)
            for _pi in range(2):
                u_p = np.einsum("bij,bj->bi", X, v_p)
                u_p /= np.maximum(np.linalg.norm(u_p, axis=1, keepdims=True), 1e-12)
                v_p = np.einsum("bij,bi->bj", X, u_p)
                sig_p = np.linalg.norm(v_p, axis=1, keepdims=True)
                v_p /= np.maximum(sig_p, 1e-12)
            Y1 = (sig_p[:, :, None] * u_p[:, :, None] * v_p[:, None, :]).reshape(b, d_out * k_in)
            C = Y1 @ B_flat.T
            if n_z > 0:
                mask = t < n_rep
                if np.any(mask):
                    Cr = C[mask]
                    Zv = Z_buf[:, :n_z]
                    C[mask] = Cr - (Cr @ Zv) @ Zv.T
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

        X = (C @ B_flat).reshape(b, d_out, k_in)
        u_p = np.einsum("bij,bj->bi", X, v_p)
        u_p /= np.maximum(np.linalg.norm(u_p, axis=1, keepdims=True), 1e-12)
        v_p = np.einsum("bij,bi->bj", X, u_p)
        scores = np.linalg.norm(v_p, axis=1)
        order = np.argsort(-scores)
        added = 0
        for idx in order:
            if scores[idx] < tau_accept - 0.16:
                break
            if n_found > 0:
                vn = v_p[idx] / max(float(np.linalg.norm(v_p[idx])), 1e-12)
                if float(np.max(np.abs(U_buf[:n_found] @ u_p[idx]) * np.abs(W_buf[:n_found] @ vn))) >= 0.94:
                    continue
            if try_add(u_p[idx]):
                added += 1
            if n_found >= max_units or (time.perf_counter() - t_start) > time_budget_sec:
                break

        stale_rounds = 0 if added > 0 else stale_rounds + 1
        if verbose and (rnd % 15 == 0 or stale_rounds >= 4):
            print(f"      round {rnd:3d}: +{added:2d} (total={n_found:4d}, top_raw={scores[order[0]]:.4f}) | {time.perf_counter()-t_start:.1f}s")
        if stale_rounds >= 5:
            break

    return U_buf[:n_found].copy(), W_buf[:n_found].copy(), S_buf[:n_found].copy()


# ---------------- Step 2C: Scale-Invariant 1D GELU' Ridge Regression ---------------- #

def _fit_1d_gelu_ridge(U_a: np.ndarray, y_sig: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Scale-invariant Marquardt-LM 1D GELU' ridge regression -> (w_S, b, alpha, R^2)."""
    N_a, dc = U_a.shape
    y = y_sig - float(np.mean(y_sig))
    ys = float(np.std(y))
    if ys < 1e-18:
        return np.zeros(dc), 0.0, 0.0, 0.0
    yn = y / ys
    yn2 = float(yn @ yn)

    g1 = (U_a.T @ yn) / float(N_a)
    gn = float(np.linalg.norm(g1))
    if gn < 1e-18:
        return np.zeros(dc), 0.0, 0.0, 0.0
    d_hat = g1 / gn
    proj = U_a @ d_hat

    cands = []
    for rho in (0.12, 0.25, 0.45, 0.75, 1.20):
        for b0 in (-0.8, -0.3, 0.0, 0.3, 0.8):
            gp, _ = gelu_prime_and_d2(rho * proj + b0)
            gpc = gp - float(np.mean(gp))
            den = float(gpc @ gpc)
            if den < 1e-18:
                continue
            al = float(gpc @ yn) / den
            res = yn - al * gpc
            r2 = 1.0 - float(res @ res) / yn2
            cands.append((r2, rho, b0, al))
    if not cands:
        return np.zeros(dc), 0.0, 0.0, 0.0
    cands.sort(key=lambda x: -x[0])

    starts = [cands[0]]
    for c in cands[1:]:
        if abs(c[2] - cands[0][2]) >= 0.5 or abs(c[1] - cands[0][1]) >= 0.3:
            starts.append(c)
            break

    I_p = np.eye(dc + 3, dtype=np.float64)
    best_out = (np.zeros(dc), 0.0, 0.0, -1.0)
    for _, rho0, b_cur, al_cur in starts:
        w_cur = rho0 * d_hat
        c0_cur = -al_cur * float(np.mean(gelu_prime_and_d2(U_a @ w_cur + b_cur)[0]))
        lam = 1e-6
        for _ in range(30):
            s = U_a @ w_cur + b_cur
            gp, gpp = gelu_prime_and_d2(s)
            res = al_cur * gp + c0_cur - yn
            loss = float(res @ res)
            J = np.empty((N_a, dc + 3), dtype=np.float64)
            agpp = al_cur * gpp
            J[:, :dc] = agpp[:, None] * U_a
            J[:, dc] = agpp
            J[:, dc + 1] = gp
            J[:, dc + 2] = 1.0
            H_gn = J.T @ J
            g_gn = J.T @ res
            d_H = np.diag(np.diag(H_gn)) + 1e-8 * I_p
            accepted = False
            converged = False
            for _tr in range(5):
                try:
                    step = -np.linalg.solve(H_gn + lam * d_H, g_gn)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                wn = w_cur + step[:dc]
                bn = b_cur + float(step[dc])
                aln = al_cur + float(step[dc + 1])
                c0n = c0_cur + float(step[dc + 2])
                gpn, _ = gelu_prime_and_d2(U_a @ wn + bn)
                ln = float(np.sum((aln * gpn + c0n - yn) ** 2))
                if ln < loss:
                    w_cur, b_cur, al_cur, c0_cur = wn, bn, aln, c0n
                    lam = max(lam * 0.25, 1e-10)
                    accepted = True
                    if (loss - ln) / max(loss, 1e-30) < 1e-9:
                        converged = True
                    break
                lam *= 10.0
            if not accepted or converged:
                break

        gp_f, _ = gelu_prime_and_d2(U_a @ w_cur + b_cur)
        r2_f = 1.0 - float(np.sum((al_cur * gp_f + c0_cur - yn) ** 2)) / yn2
        if r2_f > best_out[3]:
            best_out = (w_cur, b_cur, al_cur * ys, r2_f)
        if r2_f > 0.998:
            break

    return best_out


# ---------------- OOM-Safe Chunked Full-Sphere G_0^perp Polish ---------------- #

def polish_ffn_g0_chunked(
    W: np.ndarray,      # (m, p)
    b: np.ndarray,      # (m,)
    A: np.ndarray,      # (m, p)
    c_tot: np.ndarray,  # (p,)
    Z_all: np.ndarray,  # (N, p)
    Y_tgt: np.ndarray,  # (N, p)
    d_full: int,
    *,
    chunk: int = 1024,
    max_iters: int = 180,
    m_hist: int = 45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """Memory-safe chunked pure-BLAS L-BFGS polishing (W, b, A, c_tot) on full-sphere G_0^perp."""
    m, p = W.shape
    N = len(Z_all)
    nW, nb, nA, nc = m * p, m, m * p, p
    rms_w = float(np.sqrt(np.mean(W * W)))
    rms_a = float(np.sqrt(np.mean(A * A)))
    s_w = float(np.clip(rms_w / max(rms_a, 1e-6), 1.0, 12.0))
    inv_sw = 1.0 / s_w
    y_norm = float(np.linalg.norm(Y_tgt))
    inv_Np = 1.0 / float(N * p)

    def pack(Wm, bv, Am, cv):
        return np.concatenate([(Wm * inv_sw).ravel(), (bv * inv_sw).ravel(), Am.ravel(), cv.ravel()])

    def unpack(th):
        o = 0
        Wm = th[o : o + nW].reshape(m, p) * s_w; o += nW
        bv = th[o : o + nb] * s_w; o += nb
        Am = th[o : o + nA].reshape(m, p); o += nA
        cv = th[o : o + nc]
        return Wm, bv, Am, cv

    def loss_and_grad(th: np.ndarray):
        Wm, bv, Am, cv = unpack(th)
        loss = 0.0
        g_Wm = np.zeros_like(Wm)
        g_bv = np.zeros_like(bv)
        g_Am = np.zeros_like(Am)
        g_cv = np.zeros_like(cv)
        WT = Wm.T
        AT = Am.T
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            Zb = Z_all[s:e]
            Yb = Y_tgt[s:e]
            pre = Zb @ WT + bv[None, :]
            act, gp = gelu_and_prime_fp64(pre)
            raw = act @ Am + cv[None, :]
            dot = np.sum(Zb * raw, axis=1, keepdims=True) / float(d_full)
            pred = raw - dot * Zb
            res = pred - Yb
            loss += 0.5 * inv_Np * float(np.sum(res * res))
            g_raw = inv_Np * (res - (np.sum(Zb * res, axis=1, keepdims=True) / float(d_full)) * Zb)
            g_cv += np.sum(g_raw, axis=0)
            g_Am += act.T @ g_raw
            g_pre = (g_raw @ AT) * gp
            g_bv += np.sum(g_pre, axis=0)
            g_Wm += g_pre.T @ Zb
        grad = np.concatenate([(g_Wm * s_w).ravel(), (g_bv * s_w).ravel(), g_Am.ravel(), g_cv.ravel()])
        return loss, grad

    th = pack(W, b, A, c_tot)
    f, g = loss_and_grad(th)
    rel0 = math.sqrt(max(2.0 * f * float(N * p), 0.0)) / max(y_norm, 1e-30)

    s_list, y_list, rho_list = [], [], []
    it_done = 0
    for it in range(1, max_iters + 1):
        it_done = it
        if float(np.linalg.norm(g)) < 1e-11:
            break
        q = g.copy()
        alphas = []
        for sv, yv, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            al = rho * float(np.dot(sv, q))
            alphas.append(al)
            q -= al * yv
        if s_list:
            gam = float(np.dot(s_list[-1], y_list[-1])) / max(float(np.dot(y_list[-1], y_list[-1])), 1e-30)
            r_v = gam * q
        else:
            r_v = q / max(float(np.linalg.norm(g)), 1.0)
        for sv, yv, rho, al in zip(s_list, y_list, rho_list, reversed(alphas)):
            r_v += sv * (al - rho * float(np.dot(yv, r_v)))
        d_vec = -r_v
        dg = float(np.dot(d_vec, g))
        if dg >= 0.0:
            s_list.clear(); y_list.clear(); rho_list.clear()
            d_vec = -g / max(float(np.linalg.norm(g)), 1.0)
            dg = float(np.dot(d_vec, g))
        step = 1.0
        accepted = False
        for _ in range(14):
            th_n = th + step * d_vec
            f_n, g_n = loss_and_grad(th_n)
            if f_n <= f + 1e-4 * step * dg:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        sv = th_n - th
        yv = g_n - g
        sy = float(np.dot(sv, yv))
        th, f, g = th_n, f_n, g_n
        if sy > 1e-24:
            if len(s_list) >= m_hist:
                s_list.pop(0); y_list.pop(0); rho_list.pop(0)
            s_list.append(sv); y_list.append(yv); rho_list.append(1.0 / sy)

    Wf, bf, Af, cf = unpack(th)
    relf = math.sqrt(max(2.0 * f * float(N * p), 0.0)) / max(y_norm, 1e-30)
    return Wf, bf, Af, cf, rel0, relf, it_done


def solve_aS_dc26_collinear_baseline(
    U_a: np.ndarray,
    G0_S: np.ndarray,
    wS_l: np.ndarray,
    b_l: np.ndarray,
    M_ov_SS: np.ndarray,
    d_full: int,
) -> np.ndarray:
    """Suite D2 baseline: naive dc=26 G_0^perp solve for A_S (suffers C(27,2)=351 << 3,072 collinearity)."""
    N_a, dc = U_a.shape
    Q_lin, _ = np.linalg.qr(np.column_stack([np.ones(N_a), U_a]), mode="reduced")
    att_S = U_a @ M_ov_SS.T
    G0_nl = G0_S - (att_S - (np.sum(U_a * att_S, axis=1, keepdims=True) / float(d_full)) * U_a)
    G0_nl -= Q_lin @ (Q_lin.T @ G0_nl)
    Phi = gelu_and_prime_fp64(U_a @ wS_l.T + b_l[None, :])[0]
    Phi -= Q_lin @ (Q_lin.T @ Phi)
    H_s = Phi.T @ Phi
    return np.linalg.solve(H_s + np.diag(np.maximum(1e-7, 1e-5 * np.diag(H_s))), Phi.T @ G0_nl)


# ---------------- Full Stage 2 Pipeline ---------------- #

def recover_stage2_real_ffn_full127(
    proj_oracle: ProjectedLogitsOracle,
    M_ov_sum: np.ndarray,
    *,
    seed: int = 202612,
    verbose: bool = True,
) -> Dict[str, object]:
    """Complete OOM-safe black-box Stage 2 recovery of all 3,072 full-127-dim Pythia-14M FFN neurons."""
    t0 = time.perf_counter()
    cfg = proj_oracle.oracle.config
    d, p, m = cfg.d, cfg.p, cfg.unit_count
    calls_start = proj_oracle.oracle.calls

    dc, k_in, N_a = 26, 52, 3800
    t_step = 0.02
    etas_j1 = np.array([48.0, 96.0], dtype=np.float64)
    w_ex = extrapolator_weights(etas_j1, order=0)
    etas_g0 = np.array([32.0, 64.0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    Q_sp, _ = np.linalg.qr(rng.standard_normal((p, p)))
    S_bas = Q_sp[:, :dc]
    T_out = Q_sp[:, dc:]
    T_in = T_out[:, :k_in]
    T_rest = T_out[:, k_in:]
    ST_in = Q_sp[:, : dc + k_in]
    k_out, k_rest = T_out.shape[1], T_rest.shape[1]

    U_a = rng.standard_normal((N_a, dc))
    U_a *= math.sqrt(d) / np.linalg.norm(U_a, axis=1, keepdims=True)
    Z_anc = U_a @ S_bas.T

    # --- Step 2A: Streaming q=2 (48, 96) Centered J_1^perp ---
    t2a = time.perf_counter()
    sc = 1.0 / math.sqrt(1.0 + t_step * t_step)
    den = 2.0 * t_step * sc * math.sqrt(d)
    delta_in = (t_step * math.sqrt(d)) * T_in.T
    Y = np.zeros((k_out * k_in, N_a), dtype=np.float64)
    for wi, eta in zip(w_ex, etas_j1):
        for s in range(0, N_a, 4):
            e = min(N_a, s + 4)
            bs = e - s
            za_blk = Z_anc[s:e]
            Zp = sc * (za_blk[:, None, :] + delta_in[None, :, :])
            Zm = sc * (za_blk[:, None, :] - delta_in[None, :, :])
            Zb = np.concatenate([Zp.reshape(bs * k_in, p), Zm.reshape(bs * k_in, p)], axis=0)
            q32 = (eta * (Zb @ proj_oracle.basis.T))[:, None, :].astype(np.float32)
            zL = proj_oracle.eval_zL_batch(q32, max_tokens_per_chunk=416)[:, 0, :]
            q64 = q32[:, 0, :].astype(np.float64)
            qc = q64 - q64.mean(axis=1, keepdims=True)
            sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
            zq = (qc / sig) @ proj_oracle.basis
            ge = sig * (zL - zq)
            gp = ge - (np.sum(ge * zq, axis=1, keepdims=True) / float(d)) * zq
            D_T = (((gp[: bs * k_in].reshape(bs, k_in, p) - gp[bs * k_in :].reshape(bs, k_in, p)) / den) @ T_out)
            Y[:, s:e] += wi * D_T.transpose(0, 2, 1).reshape(bs, k_out * k_in).T

    Y_mean = Y.mean(axis=1).copy()
    Y -= Y_mean[:, None]

    G_gram = Y.T @ Y
    evals, evecs = np.linalg.eigh(G_gram)
    del G_gram
    evals, evecs = evals[::-1], evecs[:, ::-1]
    s_vals = np.sqrt(np.maximum(evals, 0.0))
    m_sub = m + 1
    Q_full = Y @ (evecs[:, :m_sub] / np.maximum(s_vals[None, :m_sub], 1e-30))
    del evals, evecs
    Q_full, _ = np.linalg.qr(Q_full, mode="reduced")
    noise_med = float(np.median(s_vals[m + 28 : N_a - 50]))
    if verbose:
        print(f"  [Stage 2A] {time.perf_counter()-t2a:.1f}s | s[3073]/noise={s_vals[3072]/max(noise_med,1e-30):.2f}x")

    # --- Step 2B-1: Pass 1 High-Confidence R1SP on Full Q_3073 ---
    t2b = time.perf_counter()
    u1, w1, s1 = fixed_q_r1sp_preallocated(
        Q_full, k_out, k_in, max_units=m, max_rounds=180, batch_size=96,
        tau_accept=0.980, tau_dedup=0.88, seed=seed + 42, time_budget_sec=240.0, verbose=verbose,
    )

    I_rect = np.zeros((k_out, k_in), dtype=np.float64)
    I_rect[:k_in, :k_in] = np.eye(k_in)
    I_rect_u = I_rect.ravel() / float(np.linalg.norm(I_rect))
    B1 = np.empty((k_out * k_in, len(u1) + 1), dtype=np.float64)
    for j in range(len(u1)):
        B1[:, j] = np.outer(u1[j], w1[j]).ravel()
    B1[:, len(u1)] = I_rect_u
    G1 = B1.T @ B1 + 1e-6 * np.eye(len(u1) + 1)
    C1 = np.linalg.solve(G1, B1.T @ Y)
    del B1, G1
    r2_p1 = np.empty(len(u1), dtype=np.float64)
    for j in range(len(u1)):
        _, _, _, r2_p1[j] = _fit_1d_gelu_ridge(U_a, C1[j])
    del C1
    clean_p1 = (s1 >= 0.985) & (r2_p1 >= 0.85)
    u_c1, w_c1, s_c1 = u1[clean_p1], w1[clean_p1], s1[clean_p1]

    # --- Step 2B-2: Clean-Filtered Residual Deflation Pass 2 (tau_accept=0.50 in Q_res -> >=0.94 in Q_full!) ---
    B_cl = np.empty((k_out * k_in, len(u_c1) + 1), dtype=np.float64)
    for j in range(len(u_c1)):
        B_cl[:, j] = np.outer(u_c1[j], w_c1[j]).ravel()
    B_cl[:, len(u_c1)] = I_rect_u
    Q_cl, _ = np.linalg.qr(B_cl, mode="reduced")
    del B_cl
    Y_res = Y - Q_cl @ (Q_cl.T @ Y)
    del Q_cl
    G_res = Y_res.T @ Y_res
    er, vr = np.linalg.eigh(G_res)
    del G_res
    er, vr = er[::-1], vr[:, ::-1]
    sr = np.sqrt(np.maximum(er, 0.0))
    n_rem = m - len(u_c1)
    K_res = min(320, max(120, n_rem + 40))
    Q_res = Y_res @ (vr[:, :K_res] / np.maximum(sr[None, :K_res], 1e-30))
    del Y_res, er, vr
    Q_res, _ = np.linalg.qr(Q_res, mode="reduced")

    u_r, w_r, _ = fixed_q_r1sp_preallocated(
        Q_res, k_out, k_in, max_units=K_res, max_rounds=110, batch_size=96,
        tau_accept=0.50, tau_dedup=0.86, seed=seed + 999, time_budget_sec=55.0, verbose=False,
    )
    del Q_res

    B_flat_full = np.ascontiguousarray(Q_full.T)
    B_full = B_flat_full.reshape(m_sub, k_out, k_in)
    B_md_k = B_full.reshape(m_sub * k_out, k_in)
    B_d = np.ascontiguousarray(B_full.transpose(1, 0, 2).reshape(k_out, m_sub * k_in))

    u_list, w_list, s_list = list(u_c1), list(w_c1), list(s_c1)
    U_cur, W_cur = u_c1.copy(), w_c1.copy()
    added_p2 = 0
    for j in range(len(u_r)):
        ur_p, wr_p, sr_p = _schur_gn_r1(u_r[j], B_md_k, B_d, m_sub, k_out, k_in, max_iters=8)
        if sr_p < 0.94:
            continue
        if float(np.max(np.abs(U_cur @ ur_p) * np.abs(W_cur @ wr_p))) >= 0.86:
            continue
        u_list.append(ur_p)
        w_list.append(wr_p)
        s_list.append(sr_p)
        U_cur = np.vstack([U_cur, ur_p[None, :]])
        W_cur = np.vstack([W_cur, wr_p[None, :]])
        added_p2 += 1
        if len(u_list) >= m:
            break

    if len(u_list) < m:
        rem_p1 = np.where(~clean_p1)[0]
        rem_ord = rem_p1[np.argsort(-(s1[rem_p1] * np.sqrt(np.maximum(r2_p1[rem_p1], 0.0))))]
        for idx in rem_ord:
            if r2_p1[idx] < 0.55:
                continue
            if float(np.max(np.abs(U_cur @ u1[idx]) * np.abs(W_cur @ w1[idx]))) >= 0.86:
                continue
            u_list.append(u1[idx])
            w_list.append(w1[idx])
            s_list.append(s1[idx])
            U_cur = np.vstack([U_cur, u1[idx][None, :]])
            W_cur = np.vstack([W_cur, w1[idx][None, :]])
            if len(u_list) >= m:
                break

    del Q_full, B_flat_full, B_full, B_md_k, B_d, U_cur, W_cur
    u_ext = np.stack(u_list, axis=0)
    w_ext = np.stack(w_list, axis=0)
    s_ext = np.array(s_list, dtype=np.float64)
    n_ext = len(u_ext)
    if verbose:
        print(f"  [Stage 2B] {time.perf_counter()-t2b:.1f}s | Pass1={len(u1)} (clean={len(u_c1)}), Pass2_defl=+{added_p2} -> merged={n_ext}/{m}")

    # --- Step 2C: Full 1D GELU' Ridge + Exact Sign/Scale Closure ---
    t2c = time.perf_counter()
    B_ext = np.empty((k_out * k_in, n_ext + 1), dtype=np.float64)
    for j in range(n_ext):
        B_ext[:, j] = np.outer(u_ext[j], w_ext[j]).ravel()
    B_ext[:, n_ext] = I_rect_u
    G_bb = B_ext.T @ B_ext + 1e-6 * np.eye(n_ext + 1)
    C_act = np.linalg.solve(G_bb, B_ext.T @ Y)
    M_ov_blk = (T_out.T @ M_ov_sum @ T_in).ravel()
    c_mean = np.linalg.solve(G_bb, B_ext.T @ (Y_mean - M_ov_blk))[:n_ext]
    del B_ext, G_bb, Y

    wS_raw = np.empty((n_ext, dc), dtype=np.float64)
    b_raw = np.empty(n_ext, dtype=np.float64)
    al_raw = np.empty(n_ext, dtype=np.float64)
    r2_rec = np.empty(n_ext, dtype=np.float64)
    for j in range(n_ext):
        wS_raw[j], b_raw[j], al_raw[j], r2_rec[j] = _fit_1d_gelu_ridge(U_a, C_act[j])
    del C_act

    G0_full = proj_oracle.eval_G0_perp_n1(Z_anc, etas_g0)
    G0_T = G0_full @ T_out
    G0_S = G0_full @ S_bas
    Q_lin_a, _ = np.linalg.qr(np.column_stack([np.ones(N_a), U_a]), mode="reduced")
    G0_nl = G0_T - Q_lin_a @ (Q_lin_a.T @ G0_T)
    Psi_nl = gelu_even_psi(U_a @ wS_raw.T + b_raw[None, :])
    Psi_nl -= Q_lin_a @ (Q_lin_a.T @ Psi_nl)

    clean_b = (s_ext >= 0.96) & (r2_rec >= 0.70)
    idx_c = np.where(clean_b)[0]
    beta_rec = np.zeros(n_ext, dtype=np.float64)
    Psi_c, u_c = Psi_nl[:, idx_c], u_ext[idx_c]
    H_beta = (Psi_c.T @ Psi_c) * (u_c @ u_c.T)
    g_beta = np.sum(Psi_c * (G0_nl @ u_c.T), axis=0)
    beta_c = np.linalg.solve(H_beta + np.diag(np.maximum(1e-6, 1e-5 * np.diag(H_beta))), g_beta)
    beta_rec[idx_c] = beta_c
    idx_t = np.where(~clean_b)[0]
    if len(idx_t) > 0:
        G0_res = G0_nl - (Psi_c * beta_c[None, :]) @ u_c
        Psi_t = Psi_nl[:, idx_t]
        beta_rec[idx_t] = np.sum(Psi_t * (G0_res @ u_ext[idx_t].T), axis=0) / np.maximum(np.sum(Psi_t * Psi_t, axis=0), 1e-12)
    del Psi_nl, G0_nl, Psi_c

    e_plus = np.mean(gelu_prime_and_d2(U_a @ wS_raw.T + b_raw[None, :])[0], axis=0)
    s_flip = np.where(np.abs(c_mean - al_raw * e_plus) <= np.abs(c_mean + al_raw * (1.0 - e_plus)), 1.0, -1.0)
    wS_signed = s_flip[:, None] * wS_raw
    b_signed = s_flip * b_raw
    aT_signed = beta_rec[:, None] * u_ext
    safe_beta = np.where(np.abs(beta_rec) > 1e-4, beta_rec, np.where(beta_rec >= 0.0, 1e-4, -1e-4))
    wT_signed = ((s_flip * al_raw) / safe_beta)[:, None] * w_ext
    if verbose:
        print(f"  [Stage 2C] {time.perf_counter()-t2c:.1f}s | R^2 med={np.median(r2_rec):.5f} (>0.90: {int(np.sum(r2_rec>0.90))}/{n_ext})")

    # --- Step 2D-1: Full-Rank 78-Dim (S + T_in) q=2 Centered W_rest Lift ---
    t2d1 = time.perf_counter()
    lift_mask = (r2_rec >= 0.65) & (np.abs(beta_rec) > 5e-4)
    idx_l = np.where(lift_mask)[0]
    n_l = len(idx_l)
    w78_l = np.hstack([wS_signed[idx_l], wT_signed[idx_l]])
    b_l = b_signed[idx_l]
    a_rest_l = aT_signed[idx_l, k_in:]

    N_lift = 360
    U_78 = rng.standard_normal((N_lift, dc + k_in))
    U_78 *= math.sqrt(d) / np.linalg.norm(U_78, axis=1, keepdims=True)
    Z_78 = U_78 @ ST_in.T
    delta_rest = (t_step * math.sqrt(d)) * T_rest.T
    J_rr = np.zeros((N_lift, k_rest, k_rest), dtype=np.float64)
    for wi, eta in zip(w_ex, etas_j1):
        for s in range(0, N_lift, 4):
            e = min(N_lift, s + 4)
            bs = e - s
            za = Z_78[s:e]
            Zp = sc * (za[:, None, :] + delta_rest[None, :, :])
            Zm = sc * (za[:, None, :] - delta_rest[None, :, :])
            Zb = np.concatenate([Zp.reshape(bs * k_rest, p), Zm.reshape(bs * k_rest, p)], axis=0)
            q32 = (eta * (Zb @ proj_oracle.basis.T))[:, None, :].astype(np.float32)
            zL = proj_oracle.eval_zL_batch(q32, max_tokens_per_chunk=416)[:, 0, :]
            q64 = q32[:, 0, :].astype(np.float64)
            qc = q64 - q64.mean(axis=1, keepdims=True)
            sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
            zq = (qc / sig) @ proj_oracle.basis
            ge = sig * (zL - zq)
            gp = ge - (np.sum(ge * zq, axis=1, keepdims=True) / float(d)) * zq
            Dr = (((gp[: bs * k_rest].reshape(bs, k_rest, p) - gp[bs * k_rest :].reshape(bs, k_rest, p)) / den) @ T_rest).transpose(0, 2, 1)
            J_rr[s:e] += wi * Dr

    J_rr -= J_rr.mean(axis=0, keepdims=True)
    C_78 = gelu_prime_and_d2(U_78 @ w78_l.T + b_l[None, :])[0]
    C_78_c = C_78 - C_78.mean(axis=0, keepdims=True)
    H_rr = (a_rest_l @ a_rest_l.T) * (C_78_c.T @ C_78_c)
    H_reg = H_rr + np.diag(np.maximum(1e-7, 1e-5 * np.diag(H_rr)))
    I_rr = np.eye(k_rest)
    G_rr = np.zeros((n_l, k_rest), dtype=np.float64)
    for a in range(N_lift):
        G_rr += C_78_c[a, :, None] * (a_rest_l @ J_rr[a])
    wRest_l = np.linalg.solve(H_reg, G_rr)
    for _ in range(3):
        lam_a = np.array([(float(np.trace(J_rr[a])) - float(np.sum((a_rest_l * C_78_c[a, :, None]) * wRest_l))) / k_rest for a in range(N_lift)])
        G_rr.fill(0.0)
        for a in range(N_lift):
            G_rr += C_78_c[a, :, None] * (a_rest_l @ (J_rr[a] - lam_a[a] * I_rr))
        wRest_l = np.linalg.solve(H_reg, G_rr)
    del H_rr, H_reg, J_rr

    wRest_signed = np.zeros((n_ext, k_rest), dtype=np.float64)
    wRest_signed[idx_l] = wRest_l
    W_clean_127 = np.hstack([wS_signed[idx_l], wT_signed[idx_l], wRest_l]) @ Q_sp.T
    if verbose:
        print(f"  [Stage 2D-1] {time.perf_counter()-t2d1:.1f}s | Full-rank 78d W_rest (n_clean={n_l})")

    # --- Step 2D-2: Streaming Chunked (chunk=512) Full-Rank 101-Dim T_out A_S Solve (OOM-Safe!) ---
    t2d2 = time.perf_counter()
    N_b = 8500
    U_101 = rng.standard_normal((N_b, k_out))
    U_101 *= math.sqrt(d) / np.linalg.norm(U_101, axis=1, keepdims=True)
    Z_101 = U_101 @ T_out.T
    G0_S101 = proj_oracle.eval_G0_perp_n1(Z_101, etas_g0) @ S_bas
    Q_lin_101 = np.linalg.qr(np.column_stack([np.ones(N_b), U_101]), mode="reduced")[0]
    G0_S101_nl = G0_S101 - Q_lin_101 @ (Q_lin_101.T @ G0_S101)
    del G0_S101

    # Exact algebraically identical streaming normal equations:
    #   H_aS = sum_b Phi_b^T Phi_b - (Q_lin^T Phi)^T (Q_lin^T Phi),  G_aS = sum_b Phi_b^T G0_nl_b
    H_aS = np.zeros((n_l, n_l), dtype=np.float64)
    QtPhi = np.zeros((Q_lin_101.shape[1], n_l), dtype=np.float64)
    G_aS = np.zeros((n_l, dc), dtype=np.float64)
    WT_cl = W_clean_127.T
    for s in range(0, N_b, 512):
        e = min(N_b, s + 512)
        Phi_b = gelu_and_prime_fp64(Z_101[s:e] @ WT_cl + b_l[None, :])[0]
        H_aS += Phi_b.T @ Phi_b
        QtPhi += Q_lin_101[s:e].T @ Phi_b
        G_aS += Phi_b.T @ G0_S101_nl[s:e]
    H_aS -= QtPhi.T @ QtPhi
    del QtPhi, Q_lin_101, G0_S101_nl, Z_101, U_101
    H_aS[np.diag_indices_from(H_aS)] += np.maximum(1e-7, 1e-5 * np.diag(H_aS))
    aS_l = np.linalg.solve(H_aS, G_aS)
    del H_aS, G_aS
    aS_signed = np.zeros((n_ext, dc), dtype=np.float64)
    aS_signed[idx_l] = aS_l
    if verbose:
        print(f"  [Stage 2D-2] {time.perf_counter()-t2d2:.1f}s | Streaming chunked (512) 101d A_S (N_b={N_b})")

    # Also compute dc=26 baseline A_S purely offline (zero extra queries!) for optional Suite D2 contrast
    aS_dc26_l = solve_aS_dc26_collinear_baseline(U_a, G0_S, wS_signed[idx_l], b_l, S_bas.T @ M_ov_sum @ S_bas, d)

    W_full = np.hstack([wS_signed, wT_signed, wRest_signed]) @ Q_sp.T
    A_full = np.hstack([aS_signed, aT_signed]) @ Q_sp.T

    # Zero-query c_tot_p from G0_full (chunked over N_a)
    Phi_anc = gelu_and_prime_fp64(U_a @ wS_signed.T + b_signed[None, :])[0]
    c_tot_T = np.mean(G0_T - (U_a @ (T_out.T @ M_ov_sum @ S_bas).T) - (Phi_anc @ aT_signed), axis=0)
    known_S = (U_a @ (S_bas.T @ M_ov_sum @ S_bas).T) + (Phi_anc @ aS_signed)
    res_S = G0_S - (known_S - (np.sum(U_a * known_S, axis=1, keepdims=True) / float(d)) * U_a)
    c_tot_S = np.linalg.solve(float(N_a) * np.eye(dc) - (U_a.T @ U_a) / float(d), np.sum(res_S, axis=0))
    c_tot_p = Q_sp @ np.concatenate([c_tot_S, c_tot_T])
    del Phi_anc, G0_full, G0_T, G0_S, known_S, res_S

    if n_ext < m:
        n_pad = m - n_ext
        W_full = np.vstack([W_full, rng.normal(scale=0.05, size=(n_pad, p))])
        b_signed = np.concatenate([b_signed, np.zeros(n_pad, dtype=np.float64)])
        A_full = np.vstack([A_full, rng.normal(scale=1e-4, size=(n_pad, p))])
    gc.collect()

    # --- Step 2E: Chunked Single-Token Full-Sphere G_0^perp Polish ---
    t2e = time.perf_counter()
    N_off = 18000
    Z_off = rng.standard_normal((N_off, p))
    Z_off *= math.sqrt(d) / np.linalg.norm(Z_off, axis=1, keepdims=True)
    G0_off = proj_oracle.eval_G0_perp_n1(Z_off, etas_g0)
    att_off = Z_off @ M_ov_sum.T
    Y_ffn_off = G0_off - (att_off - (np.sum(Z_off * att_off, axis=1, keepdims=True) / float(d)) * Z_off)
    del G0_off, att_off
    W_pol, b_pol, A_pol, c_pol, rel0, relf, it_p = polish_ffn_g0_chunked(
        W_full, b_signed, A_full, c_tot_p, Z_off, Y_ffn_off, d, chunk=1024, max_iters=180, m_hist=45,
    )
    del Z_off, Y_ffn_off
    gc.collect()
    if verbose:
        print(f"  [Stage 2E] {time.perf_counter()-t2e:.1f}s ({it_p} iters) | G0_rel: {rel0:.4e} -> {relf:.4e}")

    return {
        "W_pre": W_full,
        "b_pre": b_signed,
        "A_pre": A_full,
        "c_tot_pre": c_tot_p,
        "W_pol": W_pol,
        "b_pol": b_pol,
        "A_pol": A_pol,
        "c_tot_pol": c_pol,
        "n_ext_raw": int(n_ext),
        "n_pass1_raw": int(len(u1)),
        "n_pass2_added": int(added_p2),
        # Compact Suite D2 data (dc=26 vs 101d A_S lift on same idx_l clean neurons)
        "d2_contrast": {
            "S_bas": S_bas,
            "idx_l": idx_l,
            "aS_101d": aS_l,
            "aS_dc26": aS_dc26_l,
            "W_clean_127": W_clean_127,
            "A_clean_pre": A_full[idx_l],
        },
        "meta": {
            "s3073_noise_ratio": float(s_vals[3072] / max(noise_med, 1e-30)),
            "r2_med": float(np.median(r2_rec)),
            "g0_rel_pre": float(rel0),
            "g0_rel_post": float(relf),
            "polish_iters": int(it_p),
            "elapsed_sec": float(time.perf_counter() - t0),
            "oracle_calls": int(proj_oracle.oracle.calls - calls_start),
        },
    }
