"""Stage 1 (Run After Stage 2): 1B Non-Gated Exact GELU r=1 First-Order R1SP Mode 1.

Customized for 1B (Non-Gated Exact GELU with Nonzero Biases + Dual Pre-LN + Optional Final LN):
  1. Dynamic Anchor Dimension dc & Anchor-Mean Centering:
     Chooses dc via the spherical-harmonic law D_all(dc, 3) >= 0.85*m while preserving
     (k - 1)^2 >= 2.0*m. Centering first-order tangential Jacobians J_1(z_a) - mean(J_1)
     identically cancels M_OV^{sum}|_T (and any Stage-2 error!). Under Final LN, operates
     on the T x T block augmented by 1D span(I_k) (exact dim m + 1, zero radial distortion!).
  2. Non-Destructive Fixed-Q Repulsive Pursuit + Exact SVD-Free Schur-GN (Theorem 2, r=1):
     Uses Householder tangent bases T_u and tiny k x k symmetric eigh(M M^T) for exact
     local quadratic convergence in O(m d k) memory, plus deterministic 1D nullspace launch
     for the final neuron (incorporating Pi_Q(I_k) under Final LN).
  3. Uncentered 1D Ridge Decoupling (Stein Order-1/2 Init + 2D VarPro Grid + Analytic LM):
     Directly resolves (w_{j,S}, b_j, gamma_j) INCLUDING exact signs (since GELU'(s) -> 0/1).
  4. Single Closed-Form SPD Scale/Sign Solve on G_0(z_a) + Zero-Extra-Query Final-LN S-Row
     Matrix-Free CG for a_{j,S} + Fast Full-Sphere Single-Token G_0 L-BFGS Polish.

Strict pure NumPy FP64 offline solver; zero SciPy; zero ground-truth leakage.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from oracle_utils_fp64 import DeepRadialFP32Oracle, gelu_and_prime_fp64, gelu_d2_fp64, gelu_fp64, gelu_prime_fp64


class DeepFFNRecoveryError(RuntimeError):
    pass


# ---------------- Dynamic Anchor Dimension Selection ---------------- #

def _d_all_deg3(c: int) -> int:
    # Dimension of all spherical polynomials of degree <= 3 on S^{c-1}: C(c+2,3) + C(c+1,2)
    return (c * (c + 1) * (c + 2)) // 6 + (c * (c + 1)) // 2


def choose_r1sp_dc(p: int, m: int, use_fln: bool) -> int:
    """Choose anchor dimension dc balancing spherical-harmonic capacity vs rank-1 isolation."""
    d_full = p + 1
    target_d3 = int(math.ceil(0.85 * m))
    best_dc = 6
    for dc in range(6, p - 8):
        k = p - dc
        cap = ((k - 1) * (k - 1) - 1) if use_fln else ((d_full - 1) * (k - 1))
        if cap < int(math.ceil(2.0 * m)):
            break
        best_dc = dc
        if _d_all_deg3(dc) >= target_d3:
            break
    return best_dc


# ---------------- Exact SVD-Free Schur-GN (Theorem 2, r = 1) ---------------- #

def _householder_tangent_basis(u: np.ndarray) -> np.ndarray:
    """Orthonormal basis T_u in R^{d x (d-1)} of u^perp in O(d^2) without QR/SVD."""
    d = len(u)
    v = u.copy()
    s = 1.0 if u[0] >= 0.0 else -1.0
    v[0] += s
    nv2 = float(v @ v)
    if nv2 < 1e-30:
        return np.eye(d, dtype=np.float64)[:, 1:]
    # Columns 1..d-1 of H = I - 2 v v^T / (v^T v)
    scale = 2.0 / nv2
    T = -scale * np.outer(v, v[1:])
    T[1:, :] += np.eye(d - 1, dtype=np.float64)
    return T


def _schur_gn_r1(
    u0: np.ndarray,
    B: np.ndarray,
    B_d: np.ndarray,
    *,
    max_iters: int = 16,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact SVD-Free Diagonalized Implicit Schur-Gram Gauss-Newton for r = 1 (Theorem 2)."""
    m_sub, d_out, k = B.shape
    B_md_k = B.reshape(m_sub * d_out, k)
    u = u0 / max(float(np.linalg.norm(u0)), 1e-30)

    def eval_u(uv: np.ndarray):
        M = (uv @ B_d).reshape(m_sub, k).T  # (k, m_sub)
        G = M @ M.T                         # (k, k)
        evals, evecs = np.linalg.eigh(G)
        # Reverse to descending
        s2 = evals[::-1]
        U_m = evecs[:, ::-1]
        return M, s2, U_m

    M, s2, U_m = eval_u(u)
    s1_sq = float(s2[0])
    lam = 1e-9
    I_dm1 = np.eye(d_out - 1, dtype=np.float64)

    for _ in range(max_iters):
        s1 = math.sqrt(max(s1_sq, 1e-16))
        l1 = U_m[:, 0]
        w1 = s1 * l1
        U_perp = U_m[:, 1:]
        d_perp = np.maximum(1.0 - s2[1:], 1e-6)

        T_u = _householder_tangent_basis(u)            # (d_out, d_out - 1)
        Bw1 = (B_md_k @ w1).reshape(m_sub, d_out)      # (m_sub, d_out)
        C1 = Bw1 @ T_u                                 # (m_sub, d_out - 1)
        Y1 = M @ C1                                    # (k, d_out - 1)
        Z_p = U_perp.T @ Y1                            # (k - 1, d_out - 1)

        H_schur = s1_sq * I_dm1 - (C1.T @ C1) - (Z_p.T * (1.0 / d_perp)[None, :]) @ Z_p
        b_schur = -s1 * (Y1.T @ l1)
        if float(np.linalg.norm(b_schur)) < 1e-13:
            break

        # Symmetrize & solve with adaptive LM damping + backtracking retraction on S^{d_out - 1}
        H_sym = 0.5 * (H_schur + H_schur.T)
        accepted = False
        for _try in range(6):
            try:
                xi = np.linalg.solve(H_sym + lam * I_dm1, -b_schur)
            except np.linalg.LinAlgError:
                lam = max(lam * 10.0, 1e-6)
                continue
            step_norm = float(np.linalg.norm(xi))
            if step_norm > 0.5:
                xi = xi * (0.5 / step_norm)
            alpha = 1.0
            for _bt in range(5):
                u_cand = u + alpha * (T_u @ xi)
                u_cand /= max(float(np.linalg.norm(u_cand)), 1e-30)
                M_c, s2_c, U_c = eval_u(u_cand)
                if float(s2_c[0]) > s1_sq + 1e-15:
                    imp = float(s2_c[0]) - s1_sq
                    u, M, s2, U_m, s1_sq = u_cand, M_c, s2_c, U_c, float(s2_c[0])
                    lam = max(lam * 0.25, 1e-10)
                    accepted = True
                    if imp < 1e-13:
                        return u, U_m[:, 0].copy(), math.sqrt(max(s1_sq, 0.0))
                    break
                alpha *= 0.5
            if accepted:
                break
            lam = max(lam * 10.0, 1e-6)
        if not accepted:
            break

    return u, U_m[:, 0].copy(), math.sqrt(max(s1_sq, 0.0))


def fixed_q_r1sp_pursuit(
    Q: np.ndarray,
    d_out: int,
    k: int,
    m: int,
    *,
    extra_reject_vec: Optional[np.ndarray] = None,
    seed: int = 0,
    tau_hit: float = 0.90,
    tau_accept: float = 0.96,
    tau_dedup: float = 0.90,
    max_rounds: int = 120,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Algorithm 1 (r=1): Recover all m unit rank-1 factors (a_hat_j, w_T_hat_j) from Q."""
    m_sub = Q.shape[1]
    B_flat = np.ascontiguousarray(Q.T)                 # (m_sub, d_out * k)
    B = B_flat.reshape(m_sub, d_out, k)
    # B_d: (d_out, m_sub * k) for single BLAS GEMV u^T B_d -> (m_sub, k)
    B_d = np.ascontiguousarray(B.transpose(1, 0, 2).reshape(d_out, m_sub * k))

    rng = np.random.default_rng(seed)
    found_u: List[np.ndarray] = []
    found_w: List[np.ndarray] = []
    found_s: List[float] = []
    found_c: List[np.ndarray] = []
    Z_orth = np.zeros((m_sub, 0), dtype=np.float64)

    # Optional known non-rank-1 direction (e.g., Pi_Q(vec(I_k)) under Final LN) for nullspace launch
    extra_c = None
    if extra_reject_vec is not None:
        ec = Q.T @ extra_reject_vec.ravel()
        nec = float(np.linalg.norm(ec))
        if nec > 1e-6:
            extra_c = ec / nec

    def try_add_u(u_init: np.ndarray) -> bool:
        nonlocal Z_orth
        u_ref, w_ref, s_ref = _schur_gn_r1(u_init, B, B_d)
        if s_ref < tau_accept:
            return False
        # Deduplicate using full rank-1 matrix inner product |<u w^T, u_j w_j^T>| = |u.u_j|*|w.w_j|
        for uj, wj in zip(found_u, found_w):
            if abs(float(u_ref @ uj)) * abs(float(w_ref @ wj)) >= tau_dedup:
                return False
        # Coordinate vector in Q-basis
        c_vec = B_flat @ np.outer(u_ref, w_ref).ravel()
        nc = float(np.linalg.norm(c_vec))
        if nc < 1e-10:
            return False
        c_vec /= nc
        # Also verify orthogonality against already-found c_vec? No, neurons aren't orthogonal,
        # just check exact rank-1 duplicate above!
        found_u.append(u_ref)
        found_w.append(w_ref)
        found_s.append(s_ref)
        found_c.append(c_vec)
        # Orthonormalize c_vec into Z_orth
        v = c_vec.copy()
        if Z_orth.shape[1] > 0:
            v = v - Z_orth @ (Z_orth.T @ v)
            v = v - Z_orth @ (Z_orth.T @ v)
        nv = float(np.linalg.norm(v))
        if nv > 1e-10:
            Z_orth = np.column_stack([Z_orth, v / nv])
        return True

    for rnd in range(max_rounds):
        if len(found_u) >= m:
            break
        rem = m - len(found_u)

        # Deterministic nullspace launch when <= 4 neurons remain!
        if rem <= 4:
            Z_aug = Z_orth
            if extra_c is not None:
                v = extra_c - Z_aug @ (Z_aug.T @ extra_c) if Z_aug.shape[1] > 0 else extra_c.copy()
                nv = float(np.linalg.norm(v))
                if nv > 1e-8:
                    Z_aug = np.column_stack([Z_aug, v / nv])
            if Z_aug.shape[1] >= m_sub - 4:
                P_null = np.eye(m_sub, dtype=np.float64) - Z_aug @ Z_aug.T
                evals, evecs = np.linalg.eigh(P_null)
                for idx in range(m_sub - 1, -1, -1):
                    if evals[idx] > 0.3:
                        X0 = (evecs[:, idx] @ B_flat).reshape(d_out, k)
                        U0, _, _ = np.linalg.svd(X0, full_matrices=False)
                        try_add_u(U0[:, 0])
                        if len(found_u) >= m:
                            break
                if len(found_u) >= m:
                    break

        b = 96 if rem > 16 else 128
        C = rng.normal(size=(b, m_sub)).astype(np.float64)
        if Z_orth.shape[1] > 0:
            C -= (C @ Z_orth) @ Z_orth.T
        if extra_c is not None and rnd >= 2:
            # Softly orthogonalize starts away from I_k
            C -= np.outer(C @ extra_c, extra_c)
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

        T_ap = 22 if rnd < 20 else 36
        max_rep = min(T_ap - 6, 10 if rem > 20 else 20)
        n_rep = np.linspace(0, max_rep, b).astype(np.int64)

        # Warm-started 3-step batched power iteration inside AP!
        u1 = rng.normal(size=(b, d_out)).astype(np.float64)
        u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-12)
        w1 = np.zeros((b, k), dtype=np.float64)
        s1 = np.zeros(b, dtype=np.float64)

        for t in range(T_ap):
            X = (C @ B_flat).reshape(b, d_out, k)
            # 3-step batched power iteration for top singular triplet (u1, w1, s1)
            for _pw in range(3):
                w1 = np.einsum("bi,bij->bj", u1, X)
                nw = np.maximum(np.linalg.norm(w1, axis=1, keepdims=True), 1e-15)
                w1 /= nw
                u1 = np.einsum("bij,bj->bi", X, w1)
                nu = np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-15)
                s1 = nu[:, 0]
                u1 /= nu
            # Project rank-1 matrices (u1 otimes w1) back onto B_flat
            R1_flat = (u1[:, :, None] * w1[:, None, :]).reshape(b, d_out * k)
            C = R1_flat @ B_flat.T
            if Z_orth.shape[1] > 0:
                mask_rep = t < n_rep
                if np.any(mask_rep):
                    Cr = C[mask_rep]
                    C[mask_rep] = Cr - (Cr @ Z_orth) @ Z_orth.T
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

        # Candidate selection
        order = np.argsort(-s1)
        hits_this_round = 0
        thr_now = tau_hit if rnd < 30 else 0.78
        for idx in order:
            if s1[idx] < thr_now:
                break
            if Z_orth.shape[1] > 0 and float(np.linalg.norm(Z_orth.T @ C[idx])) > 0.992:
                continue
            if try_add_u(u1[idx]):
                hits_this_round += 1
                if len(found_u) >= m:
                    break
        # If stuck late with a few missing, relax tau_accept slightly on best converged peaks
        if hits_this_round == 0 and rnd >= 50 and len(found_u) < m:
            for idx in order[:24]:
                u_ref, w_ref, s_ref = _schur_gn_r1(u1[idx], B, B_d)
                if s_ref >= 0.90 and all(
                    abs(float(u_ref @ uj)) * abs(float(w_ref @ wj)) < tau_dedup
                    for uj, wj in zip(found_u, found_w)
                ):
                    found_u.append(u_ref); found_w.append(w_ref); found_s.append(s_ref)
                    c_vec = B_flat @ np.outer(u_ref, w_ref).ravel()
                    c_vec /= max(float(np.linalg.norm(c_vec)), 1e-12)
                    found_c.append(c_vec)
                    v = c_vec - Z_orth @ (Z_orth.T @ c_vec) if Z_orth.shape[1] > 0 else c_vec.copy()
                    nv = float(np.linalg.norm(v))
                    if nv > 1e-10:
                        Z_orth = np.column_stack([Z_orth, v / nv])
                    if len(found_u) >= m:
                        break

    if len(found_u) != m:
        raise DeepFFNRecoveryError(f"r=1 R1SP found only {len(found_u)}/{m} neurons")

    return (
        np.stack(found_u, axis=0),
        np.stack(found_w, axis=0),
        np.array(found_s, dtype=np.float64),
    )


# ---------------- Step 1B: 1D Ridge Decoupling for Non-Gated GELU ---------------- #

def _fit_single_gelu_prime_ridge(
    Z_S: np.ndarray,
    c_stream: np.ndarray,
    d_full: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float, float]:
    """Fit c_stream[a] ~= gamma * GELU'(Z_S[a] @ w_S + b) for (w_S, b, gamma) with exact signs!

    Uses Stein order-1 & order-2 direction initializers + vectorized 2D VarPro grid over (rho, b)
    + analytic-Jacobian Levenberg-Marquardt (with automatic random-restart fallback if residual > 0.03).
    """
    N, dc = Z_S.shape
    c_nrm = float(np.linalg.norm(c_stream))
    if c_nrm < 1e-14:
        return np.zeros(dc, dtype=np.float64), 0.0, 0.0, 1.0
    y = c_stream / c_nrm  # unit-norm target

    # 1. Stein order-1 & order-2 unit direction candidates
    cands: List[np.ndarray] = []
    v1 = Z_S.T @ y
    nv1 = float(np.linalg.norm(v1))
    if nv1 > 1e-12:
        u1 = v1 / nv1
        cands.extend([u1, -u1])

    yc = y - float(np.mean(y))
    M2 = (Z_S.T * yc[None, :]) @ Z_S / N
    M2 = 0.5 * (M2 + M2.T)
    e2, V2 = np.linalg.eigh(M2)
    # Largest-magnitude eigenvalue of centered second moment
    idx_max = int(np.argmax(np.abs(e2)))
    u2 = V2[:, idx_max]
    cands.extend([u2, -u2])

    rho_grid = np.geomspace(0.12, 2.5, 16)
    b_grid = np.linspace(-2.2, 2.2, 17)

    def grid_search_dir(u_dir: np.ndarray) -> Tuple[float, np.ndarray, float, float]:
        t = Z_S @ u_dir  # (N,)
        # Evaluate all (16, 17) combinations: s shape (16, 17, N)
        s_all = rho_grid[:, None, None] * t[None, None, :] + b_grid[None, :, None]
        F = gelu_prime_fp64(s_all)  # (16, 17, N)
        num = np.einsum("ijn,n->ij", F, y)
        den = np.einsum("ijn,ijn->ij", F, F)
        gamma_opt = num / np.maximum(den, 1e-20)
        # Residual squared = 1 - num^2 / den (since ||y|| = 1)
        res_sq = 1.0 - (num * num) / np.maximum(den, 1e-20)
        best_flat = int(np.argmin(res_sq))
        ir, ib = divmod(best_flat, len(b_grid))
        return float(res_sq[ir, ib]), rho_grid[ir] * u_dir, float(b_grid[ib]), float(gamma_opt[ir, ib])

    def lm_polish(w0: np.ndarray, b0: float, g0: float, max_it: int = 18) -> Tuple[np.ndarray, float, float, float]:
        w = w0.copy()
        b = float(b0)
        g = float(g0)
        lam = 1e-4
        I_p = np.eye(dc + 2, dtype=np.float64)
        s = Z_S @ w + b
        fp = gelu_prime_fp64(s)
        res = g * fp - y
        cost = 0.5 * float(res @ res)
        for _ in range(max_it):
            fpp = gelu_d2_fp64(s)
            J = np.empty((N, dc + 2), dtype=np.float64)
            J[:, :dc] = (g * fpp)[:, None] * Z_S
            J[:, dc] = g * fpp
            J[:, dc + 1] = fp
            H_lm = J.T @ J + lam * I_p
            grad = J.T @ res
            try:
                step = -np.linalg.solve(H_lm, grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if float(np.linalg.norm(step)) < 1e-12:
                break
            wc = w + step[:dc]
            bc = b + float(step[dc])
            gc = g + float(step[dc + 1])
            sc = Z_S @ wc + bc
            fpc = gelu_prime_fp64(sc)
            resc = gc * fpc - y
            cost_c = 0.5 * float(resc @ resc)
            if cost_c < cost:
                imp = (cost - cost_c) / max(cost, 1e-30)
                w, b, g, s, fp, res, cost = wc, bc, gc, sc, fpc, resc, cost_c
                lam = max(lam * 0.3, 1e-10)
                if imp < 1e-10:
                    break
            else:
                lam *= 5.0
                if lam > 1e6:
                    break
        return w, b, g, math.sqrt(2.0 * cost)

    best_r, best_w, best_b, best_g = 1e9, None, 0.0, 0.0
    for u_dir in cands:
        rsq, w0, b0, g0 = grid_search_dir(u_dir)
        if rsq < best_r:
            best_r, best_w, best_b, best_g = rsq, w0, b0, g0

    w_hat, b_hat, g_hat, rel_err = lm_polish(best_w, best_b, best_g)

    # Extra random-restart guard if fit isn't super tight
    if rel_err > 0.03:
        for _ in range(8):
            u_r = rng.normal(size=dc)
            u_r /= max(float(np.linalg.norm(u_r)), 1e-12)
            _, w0, b0, g0 = grid_search_dir(u_r)
            wr, br, gr, er = lm_polish(w0, b0, g0)
            if er < rel_err:
                w_hat, b_hat, g_hat, rel_err = wr, br, gr, er
                if rel_err < 0.015:
                    break

    return w_hat, b_hat, g_hat * c_nrm, rel_err


# ---------------- Final LN Zero-Extra-Query Matrix-Free CG for A_S ---------------- #

def _solve_fln_aS_cg(
    Z_S: np.ndarray,
    C_prime: np.ndarray,
    W_T: np.ndarray,
    Y_ST: np.ndarray,
    d_full: int,
    *,
    max_iters: int = 80,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, float]:
    """Solve min_{A_S in R^{m x dc}} sum_a || Pi_{z_a^perp} (A_S^T diag(C'[a]) W_T^T) - Y_ST[a] ||_F^2
    via exact matrix-free conjugate gradient (zero extra queries, < 5 MB RAM).
    """
    N, m = C_prime.shape
    dc = Z_S.shape[1]
    G_W = W_T @ W_T.T  # (m, m)

    # Compute RHS: B_rhs[j, :] = sum_a C'[a, j] * (Pi_{z_a^perp} (Y_ST[a] @ W_T[j]))
    # First contract Y_ST (N, dc, k) with W_T^T (k, m) -> YW (N, dc, m)
    YW = np.einsum("nck,mk->ncm", Y_ST, W_T)
    # Apply Pi_{z_a^perp} along axis 1 (dc)
    dot_yw = np.einsum("nc,ncm->nm", Z_S, YW) / d_full
    YW_p = YW - Z_S[:, :, None] * dot_yw[:, None, :]
    rhs = np.einsum("nm,ncm->mc", C_prime, YW_p)  # (m, dc)

    def matvec(A_S: np.ndarray) -> np.ndarray:
        # For each anchor a:
        #   P_a = Pi_{z_a^perp}(A_S^T) -> shape (m, dc): A_S - ((A_S @ z_a)/d) z_a^T
        #   Then Q_a = diag(C'[a]) @ G_W @ diag(C'[a]) @ P_a, projected again by Pi_{z_a^perp}
        #   Wait: since Pi is idempotent & symmetric, sum_a C'[a,i] G_W[i,j] C'[a,j] Pi_a a_j!
        # Let's chunk over N anchors to keep peak memory tiny!
        out = np.zeros((m, dc), dtype=np.float64)
        AZ = A_S @ Z_S.T / d_full  # (m, N)
        chunk = 64
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            bc = e - s
            Zs = Z_S[s:e]              # (bc, dc)
            Cs = C_prime[s:e]          # (bc, m)
            # P_a[b, j, c] = A_S[j, c] - AZ[j, b] * Zs[b, c]
            P_a = A_S[None, :, :] - AZ[:, s:e].T[:, :, None] * Zs[:, None, :]  # (bc, m, dc)
            # Weight by Cs
            CP = Cs[:, :, None] * P_a  # (bc, m, dc)
            # Multiply by G_W: (bc, m, dc) -> (m, bc * dc)
            GCP = (G_W @ CP.transpose(1, 0, 2).reshape(m, bc * dc)).reshape(m, bc, dc).transpose(1, 0, 2)
            # Multiply by Cs and project by Pi_{z_a^perp}
            CGCP = Cs[:, :, None] * GCP
            dot_c = np.einsum("bc,bmc->bm", Zs, CGCP) / d_full
            CGCP -= Zs[:, None, :] * dot_c[:, :, None]
            out += np.sum(CGCP, axis=0)
        return out + 1e-10 * A_S

    x = np.zeros((m, dc), dtype=np.float64)
    r_v = rhs.copy()
    p_v = r_v.copy()
    rs_old = float(np.sum(r_v * r_v))
    rhs_norm = math.sqrt(max(rs_old, 1e-30))
    for _ in range(max_iters):
        if math.sqrt(rs_old) <= tol * rhs_norm:
            break
        Ap = matvec(p_v)
        pAp = float(np.sum(p_v * Ap))
        if pAp <= 1e-30:
            break
        alpha = rs_old / pAp
        x = x + alpha * p_v
        r_v = r_v - alpha * Ap
        rs_new = float(np.sum(r_v * r_v))
        p_v = r_v + (rs_new / rs_old) * p_v
        rs_old = rs_new

    return x, math.sqrt(rs_old) / rhs_norm


# ---------------- Step 1D: Fast Single-Token Full-Sphere G0 L-BFGS Polish ---------------- #

def _polish_ffn_single_token_g0(
    W: np.ndarray,
    b: np.ndarray,
    A: np.ndarray,
    c_tot: np.ndarray,
    Z_all: np.ndarray,
    Y_target: np.ndarray,
    d_full: int,
    use_fln: bool,
    *,
    max_iters: int = 500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Pure-NumPy two-loop L-BFGS polishing all FFN (W, b, A, c_tot) against single-token G0 (or G0^perp).

    Uses black-box data-driven bilinear curvature balancing `s_w = clip(rms(W) / rms(A), 1.0, 12.0)`
    so Hessian curvature of (W, b) matches A under both S1 (O(1)) and S2 (1/sqrt(2L)) scalings.
    """
    m, p = W.shape
    d_out = A.shape[1]
    nW, nb, nA, nc = m * p, m, m * d_out, d_out

    rms_w = float(np.sqrt(np.mean(W * W)))
    rms_a = float(np.sqrt(np.mean(A * A)))
    s_w = float(np.clip(rms_w / max(rms_a, 1e-6), 1.0, 12.0))
    inv_sw = 1.0 / s_w

    def pack(Wm, bv, Am, cv):
        return np.concatenate([(Wm * inv_sw).ravel(), (bv * inv_sw).ravel(), Am.ravel(), cv.ravel()])

    def unpack(th):
        o = 0
        Wm = th[o : o + nW].reshape(m, p) * s_w; o += nW
        bv = th[o : o + nb] * s_w; o += nb
        Am = th[o : o + nA].reshape(m, d_out); o += nA
        cv = th[o : o + nc]
        return Wm, bv, Am, cv

    y_norm = float(np.linalg.norm(Y_target))

    def loss_and_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
        Wm, bv, Am, cv = unpack(th)
        pre = Z_all @ Wm.T + bv[None, :]     # (N, m)
        act, gp = gelu_and_prime_fp64(pre)   # (N, m)
        raw = act @ Am + cv[None, :]         # (N, d_out)
        if use_fln:
            dot = np.sum(Z_all * raw, axis=1, keepdims=True) / d_full
            pred = raw - dot * Z_all
            diff = pred - Y_target
            # Adjoint of Pi_{z^perp} is Pi_{z^perp} itself!
            d_dot = np.sum(Z_all * diff, axis=1, keepdims=True) / d_full
            g_raw = diff - d_dot * Z_all
        else:
            diff = raw - Y_target
            g_raw = diff
        loss = 0.5 * float(np.sum(diff * diff))
        g_cv = np.sum(g_raw, axis=0)
        g_Am = act.T @ g_raw                 # (m, d_out)
        g_act = g_raw @ Am.T                 # (N, m)
        g_pre = g_act * gp                   # (N, m)
        g_bv = np.sum(g_pre, axis=0) * s_w
        g_Wm = (g_pre.T @ Z_all) * s_w       # (m, p)
        return loss, np.concatenate([g_Wm.ravel(), g_bv.ravel(), g_Am.ravel(), g_cv.ravel()])

    th = pack(W, b, A, c_tot)
    f, g = loss_and_grad(th)
    rel_init = math.sqrt(2.0 * f) / max(y_norm, 1e-30)

    m_hist = 60
    S_h: List[np.ndarray] = []
    Y_h: List[np.ndarray] = []
    R_h: List[float] = []

    for _ in range(max_iters):
        if float(np.linalg.norm(g)) < 1e-10 * max(y_norm, 1.0):
            break
        q = g.copy()
        alphas_l = []
        for s_i, y_i, rho_i in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            al = rho_i * float(s_i @ q)
            alphas_l.append(al)
            q = q - al * y_i
        if S_h:
            gamma = float(S_h[-1] @ Y_h[-1]) / max(float(Y_h[-1] @ Y_h[-1]), 1e-30)
            r_dir = gamma * q
        else:
            r_dir = q / max(float(np.linalg.norm(g)), 1.0)
        for s_i, y_i, rho_i, al in zip(S_h, Y_h, R_h, reversed(alphas_l)):
            beta = rho_i * float(y_i @ r_dir)
            r_dir = r_dir + s_i * (al - beta)
        d_dir = -r_dir
        gtd = float(g @ d_dir)
        if gtd >= 0.0:
            d_dir = -g
            gtd = float(g @ d_dir)
            S_h.clear(); Y_h.clear(); R_h.clear()

        # Armijo backtracking line search
        step = 1.0
        accepted = False
        for _ls in range(12):
            th_c = th + step * d_dir
            f_c, g_c = loss_and_grad(th_c)
            if f_c <= f + 1e-4 * step * gtd:
                s_v = th_c - th
                y_v = g_c - g
                sy = float(s_v @ y_v)
                if sy > 1e-18 * float(np.linalg.norm(s_v)) * float(np.linalg.norm(y_v)):
                    if len(S_h) >= m_hist:
                        S_h.pop(0); Y_h.pop(0); R_h.pop(0)
                    S_h.append(s_v); Y_h.append(y_v); R_h.append(1.0 / sy)
                th, f, g = th_c, f_c, g_c
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    Wf, bf, Af, cf = unpack(th)
    rel_fin = math.sqrt(2.0 * f) / max(y_norm, 1e-30)
    return Wf, bf, Af, cf, rel_init, rel_fin


# ---------------- Main Stage 1 Entry Point ---------------- #

def recover_deep_ffn_r1sp_fp32(
    rad_oracle: DeepRadialFP32Oracle,
    heads_recovered: List[Dict[str, np.ndarray]],
    *,
    seed: int = 0,
    t_step: float = 0.22,
    override_dc: Optional[int] = None,
    do_g0_polish: bool = True,
) -> Tuple[List[Dict[str, object]], np.ndarray, Dict[str, object]]:
    """Recover all m unordered FFN neurons (w_j, b_j, a_j) + total bias c_tot in native FP32."""
    cfg = rad_oracle.config
    d, p, m = cfg.d, cfg.p, cfg.unit_count
    use_fln = rad_oracle.use_fln
    rng = np.random.default_rng(seed)
    calls_start = rad_oracle.oracle.calls

    # Sum of attention OV matrices from Stage 2
    if use_fln:
        M_ov_sum = np.sum([h["M_ov_c"] for h in heads_recovered], axis=0)  # (p, p)
    else:
        M_ov_sum = np.sum([h["M_ov"] for h in heads_recovered], axis=0)    # (d, p)

    # --- Step 1A: Centered First-Order Tangential Jacobians on S oplus T ---
    dc = choose_r1sp_dc(p, m, use_fln) if override_dc is None else int(override_dc)
    k = p - dc
    N_anc = max(int(math.ceil(1.85 * m)) + 32, m + 64)
    Z_S = rng.normal(size=(N_anc, dc)).astype(np.float64)
    Z_S *= math.sqrt(d) / np.linalg.norm(Z_S, axis=1, keepdims=True)
    Z_anc = np.zeros((N_anc, p), dtype=np.float64)
    Z_anc[:, :dc] = Z_S

    # Single-token unperturbed G0(z_a) on the N_anc anchors
    G0_anc = rad_oracle.g0_batch(Z_anc[:, None, :], mode="point")[:, 0, :]  # (N_anc, d_out_full)

    # First-order central differences along T = [dc : p]
    sc_n = 1.0 / math.sqrt(1.0 + (t_step * t_step) / d)
    d_out_r1 = k if use_fln else d
    J_main = np.empty((N_anc, d_out_r1, k), dtype=np.float64)
    J_ST = np.empty((N_anc, dc, k), dtype=np.float64) if use_fln else None

    for q in range(k):
        zp = Z_anc.copy(); zp[:, dc + q] = t_step; zp *= sc_n
        zm = Z_anc.copy(); zm[:, dc + q] = -t_step; zm *= sc_n
        gp = rad_oracle.g0_batch(zp[:, None, :], mode="deriv")[:, 0, :]
        gm = rad_oracle.g0_batch(zm[:, None, :], mode="deriv")[:, 0, :]
        diff = (gp - gm) / (2.0 * sc_n * t_step)
        if use_fln:
            J_main[:, :, q] = diff[:, dc:]
            J_ST[:, :, q] = diff[:, :dc]
        else:
            J_main[:, :, q] = diff

    # Anchor-mean centering identically cancels M_OV^{sum}|_T (and any Stage-2 error!)
    J_cent = J_main - J_main.mean(axis=0, keepdims=True)
    X_cent = J_cent.reshape(N_anc, -1)
    _, svals, Vt = np.linalg.svd(X_cent, full_matrices=False)
    m_sub = (m + 1) if use_fln else m
    sv_gap = float(svals[m_sub - 1] / max(svals[m_sub], 1e-30))
    Q = Vt[:m_sub].T.copy()  # ((d_out_r1 * k), m_sub)

    extra_ik = (np.eye(k, dtype=np.float64).ravel() / math.sqrt(k)) if use_fln else None
    A_hat, W_T_hat, s_hits = fixed_q_r1sp_pursuit(
        Q, d_out_r1, k, m, extra_reject_vec=extra_ik, seed=seed + 31
    )

    # --- Step 1B: Uncentered Linear Decoupling & 1D GELU' Ridge Regression ---
    if use_fln:
        J_uncent = J_main - M_ov_sum[None, dc:, dc:]
        cols = [np.outer(A_hat[j], W_T_hat[j]).ravel() for j in range(m)]
        cols.append(np.eye(k, dtype=np.float64).ravel() / math.sqrt(k))
        B_dec = np.stack(cols, axis=1)  # (k^2, m + 1)
    else:
        J_uncent = J_main - M_ov_sum[None, :, dc:]
        B_dec = np.stack([np.outer(A_hat[j], W_T_hat[j]).ravel() for j in range(m)], axis=1)

    C_all = np.linalg.lstsq(B_dec, J_uncent.reshape(N_anc, -1).T, rcond=None)[0].T
    C_streams = C_all[:, :m]  # (N_anc, m)

    W_S = np.empty((m, dc), dtype=np.float64)
    b_vec = np.empty(m, dtype=np.float64)
    gamma_vec = np.empty(m, dtype=np.float64)
    ridge_rels = np.empty(m, dtype=np.float64)

    for j in range(m):
        w_s, b_j, g_j, r_j = _fit_single_gelu_prime_ridge(Z_S, C_streams[:, j], d, rng)
        W_S[j] = w_s
        b_vec[j] = b_j
        gamma_vec[j] = g_j
        ridge_rels[j] = r_j

    # --- Step 1C: Exact Signed Scale beta_j & c_tot from Single-Token G0(z_a) ---
    Phi = gelu_fp64(Z_S @ W_S.T + b_vec[None, :])  # (N_anc, m)
    if use_fln:
        # On T-rows, P_T G0^perp(z_a) = P_T G0_c(z_a) with ZERO radial distortion!
        R_main = G0_anc[:, dc:] - (Z_anc @ M_ov_sum[dc:, :].T)  # (N_anc, k)
    else:
        R_main = G0_anc - (Z_anc @ M_ov_sum.T)                  # (N_anc, d)

    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    R_c = R_main - R_main.mean(axis=0, keepdims=True)
    H_beta = (Phi_c.T @ Phi_c) * (A_hat @ A_hat.T) + 1e-12 * np.eye(m, dtype=np.float64)
    g_beta = np.sum(Phi_c * (R_c @ A_hat.T), axis=0)
    beta_vec = np.linalg.solve(H_beta, g_beta)

    if float(np.min(np.abs(beta_vec))) < 1e-8:
        raise DeepFFNRecoveryError(f"Near-zero FFN scale recovered: min|beta|={np.min(np.abs(beta_vec)):.3e}")

    A_main = beta_vec[:, None] * A_hat                       # (m, k) or (m, d)
    W_T = (gamma_vec / beta_vec)[:, None] * W_T_hat          # (m, k)
    W_full = np.hstack([W_S, W_T])                           # (m, p)
    c_tot_main = R_main.mean(axis=0) - Phi.mean(axis=0) @ A_main

    fln_cg_res = 0.0
    if use_fln:
        # Zero-extra-query recovery of missing S-rows A_S (m x dc) from J_ST!
        # J_ST(z_a) + (1/d) z_a (P_T G0^perp(z_a))^T - Pi_{z_a^perp} M_ov_sum_{S, T}
        #   = Pi_{z_a^perp} (A_S^T diag(phi'(z_a)) W_T^T)
        C_prime = gelu_prime_fp64(Z_S @ W_S.T + b_vec[None, :])  # (N_anc, m)
        M_ST = M_ov_sum[:dc, dc:]                                # (dc, k)
        # Apply Pi_{z_a^perp} to M_ST
        zM = np.einsum("nc,ck->nk", Z_S, M_ST) / d
        Pi_M_ST = M_ST[None, :, :] - Z_S[:, :, None] * zM[:, None, :]
        Y_ST = J_ST + np.einsum("nc,nk->nck", Z_S, G0_anc[:, dc:]) / d - Pi_M_ST
        A_S, fln_cg_res = _solve_fln_aS_cg(Z_S, C_prime, W_T, Y_ST, d)
        A_full_out = np.hstack([A_S, A_main])                    # (m, p) in centered coords

        # Recover missing c_tot_S (dc,) from S-rows of G0_anc (zero extra queries!)
        # P_S G0^perp(z_a) - Pi_{z_a^perp}(M_ov_sum_{S,:} z_a + sum_j Phi_{a,j} a_{j,S}) = Pi_{z_a^perp} c_tot_S
        known_S = (Z_anc @ M_ov_sum[:dc, :].T) + (Phi @ A_S)
        dot_k = np.sum(Z_S * known_S, axis=1, keepdims=True) / d
        res_S = G0_anc[:, :dc] - (known_S - dot_k * Z_S)         # (N_anc, dc)
        # Normal equations: (sum_a Pi_{z_a^perp}) c_S = sum_a res_S[a]
        H_cS = N_anc * np.eye(dc, dtype=np.float64) - (Z_S.T @ Z_S) / d
        g_cS = np.sum(res_S, axis=0)
        c_tot_S = np.linalg.solve(H_cS, g_cS)
        c_tot_out = np.concatenate([c_tot_S, c_tot_main])        # (p,) in centered coords
    else:
        A_full_out = A_main                                      # (m, d)
        c_tot_out = c_tot_main                                   # (d,)

    # --- Step 1D: Overdetermined Full-Sphere Single-Token G0 Verification & Polish ---
    # Guarantee >= 2.4x overdetermination over all m*(p + 1 + d_out) FFN parameters on full sphere!
    d_out_ffn = p if use_fln else d
    n_ffn_params = m * (p + 1 + d_out_ffn) + d_out_ffn
    eq_per_pt = (p - 1) if use_fln else d
    N_off = max(int(math.ceil(2.4 * n_ffn_params / eq_per_pt)), 384)
    Z_off = rng.normal(size=(N_off, p)).astype(np.float64)
    Z_off *= math.sqrt(d) / np.linalg.norm(Z_off, axis=1, keepdims=True)
    G0_off = rad_oracle.g0_batch(Z_off[:, None, :], mode="point")[:, 0, :]

    Z_comb = np.vstack([Z_anc, Z_off])
    G0_comb = np.vstack([G0_anc, G0_off])
    if use_fln:
        att_part = Z_comb @ M_ov_sum.T
        dot_a = np.sum(Z_comb * att_part, axis=1, keepdims=True) / d
        Y_ffn_comb = G0_comb - (att_part - dot_a * Z_comb)
    else:
        Y_ffn_comb = G0_comb - (Z_comb @ M_ov_sum.T)

    if do_g0_polish:
        W_full, b_vec, A_full_out, c_tot_out, rel_pre, rel_post = _polish_ffn_single_token_g0(
            W_full, b_vec, A_full_out, c_tot_out, Z_comb, Y_ffn_comb, d, use_fln, max_iters=500
        )
    else:
        pre_c = Z_comb @ W_full.T + b_vec[None, :]
        raw_c = gelu_fp64(pre_c) @ A_full_out + c_tot_out[None, :]
        if use_fln:
            raw_c = raw_c - (np.sum(Z_comb * raw_c, axis=1, keepdims=True) / d) * Z_comb
        rel_pre = float(np.linalg.norm(raw_c - Y_ffn_comb) / max(float(np.linalg.norm(Y_ffn_comb)), 1e-30))
        rel_post = rel_pre

    units_recovered: List[Dict[str, object]] = []
    for j in range(m):
        a_d = (rad_oracle.basis @ A_full_out[j]) if use_fln else A_full_out[j].copy()
        a_c = A_full_out[j].copy() if use_fln else (rad_oracle.basis.T @ A_full_out[j])
        units_recovered.append({
            "w": W_full[j].copy(),
            "b": float(b_vec[j]),
            "a": a_d,
            "a_c": a_c,
        })
    c_tot_d = (rad_oracle.basis @ c_tot_out) if use_fln else c_tot_out.copy()

    info = {
        "dc": dc,
        "k": k,
        "N_anc": N_anc,
        "N_off": N_off,
        "r1sp_sv_gap": sv_gap,
        "min_rank1_s1": float(np.min(s_hits)),
        "max_ridge_rel": float(np.max(ridge_rels)),
        "med_ridge_rel": float(np.median(ridge_rels)),
        "fln_aS_cg_rel": fln_cg_res,
        "g0_rel_pre_polish": rel_pre,
        "g0_rel_post_polish": rel_post,
        "stage1_raw_calls": rad_oracle.oracle.calls - calls_start,
    }
    return units_recovered, c_tot_d, info
