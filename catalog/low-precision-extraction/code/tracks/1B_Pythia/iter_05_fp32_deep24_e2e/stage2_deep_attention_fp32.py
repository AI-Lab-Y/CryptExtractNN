"""Stage 2 (Run First): Deep Native-FP32 1B Attention Recovery.

Algorithms customized for 1B (Partial RoPE + Full Biases + Dual Pre-LN + Optional Final LN):
  1. Dynamic Degree-2 Spherical-Harmonic Length-2 LR-OV:
     Chooses anchor subspace dimension dy dynamically so D_all(dy, 2) = dy*(dy+3)/2 >= 2.8*H
     (breaking the FP32 spherical-harmonic cliff found in Phase 0), using low-variance q=3
     Chebyshev G0/G0^perp and exact sphere-normalized central step t=0.25. Under Final LN,
     extracts the zero-distortion E x E block (saving S_y x E rows for zero-extra-query completion).
  2. Fixed-Q Rank-r Repulsive Alternating Projections + Guarded Steffensen Acceleration
     (with deterministic 1D nullspace launch for the final head).
  3. Division-Free Weighted Closed-Form Length-3 Signed Scale Law + Disjoint S_y' Missing
     Column/Row Completion (enforcing exact rank-r OV factorization).
  4. Antipodal Lag-1 Rank-r Matrix Sensing ALS on Augmented M~_1 in R^{(p+1) x p}
     (absorbing b_q at zero extra rank) with P-10 Gauss-Markov Fisher-WLS weights.
  5. Partial-RoPE Spectral-Gap Optimal Lag s* (including static theta_0 = 0 eigenvalue +1),
     Projected r x r T_{h, s*} Solver, Degeneracy-Free Static Projector P_stat = I - sum P_nu,
     Zero-Query Antipodal Half-Sum Rotary Key-Bias b_k^{rot} Recovery, Zero-Query Per-Head
     Joint Fisher-WLS QK-GN Polish, and Step 2D Zero-Query Lag-1 OV Linear Refit.

Strict pure NumPy FP64 offline solver; zero SciPy; zero ground-truth leakage.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from oracle_utils_fp64 import DeepRadialFP32Oracle, rope_mat_fp64


class DeepAttentionRecoveryError(RuntimeError):
    pass


# ---------------- Step 2A: Fixed-Q Rank-r Repulsive Pursuit + Steffensen ---------------- #

def _top_r_energy_and_proj(mat: np.ndarray, r: int) -> Tuple[float, np.ndarray]:
    U, s, Vt = np.linalg.svd(mat, full_matrices=False)
    e = float(np.sum(s[:r] ** 2))
    proj = (U[:, :r] * s[None, :r]) @ Vt[:r, :]
    return e, proj


def _refine_rank_r_steffensen(
    c0: np.ndarray,
    Q_ov: np.ndarray,
    d_out: int,
    K_ov: int,
    r: int,
    max_iters: int = 80,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Monotone rank-r alternating projections with guarded scalar Steffensen acceleration."""
    c = c0 / max(float(np.linalg.norm(c0)), 1e-30)

    def ap_step(cv: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        X = (Q_ov @ cv).reshape(d_out, K_ov)
        e, Y = _top_r_energy_and_proj(X, r)
        cn = Q_ov.T @ Y.ravel()
        nrm = float(np.linalg.norm(cn))
        if nrm < 1e-30:
            return cv, e, Y
        return cn / nrm, e, Y

    e_best = -1.0
    Y_best = None
    for _ in range(max_iters):
        c1, e0, Y0 = ap_step(c)
        c2, e1, Y1 = ap_step(c1)
        if e1 > e_best:
            e_best, Y_best = e1, Y1
        # Align signs for smooth Aitken difference
        if float(c1 @ c) < 0.0:
            c1 = -c1
        if float(c2 @ c1) < 0.0:
            c2 = -c2
        d1 = c1 - c
        d2 = c2 - c1
        dd = d2 - d1
        dd_sq = float(dd @ dd)
        accepted_acc = False
        if dd_sq > 1e-24:
            alpha = -float(d1 @ dd) / dd_sq
            if 1.05 <= alpha <= 16.0:
                ca = c + alpha * d1
                na = float(np.linalg.norm(ca))
                if na > 1e-12:
                    ca /= na
                    _, ea, Ya = ap_step(ca)
                    if ea > e1 + 1e-13:
                        c = ca
                        e_best, Y_best = ea, Ya
                        accepted_acc = True
        if not accepted_acc:
            c = c2
        if float(np.linalg.norm(d2)) < 1e-11:
            break

    # Final exact rank-r projection
    X_fin = (Q_ov @ c).reshape(d_out, K_ov)
    e_fin, Y_fin = _top_r_energy_and_proj(X_fin, r)
    Y_fin /= max(float(np.linalg.norm(Y_fin)), 1e-30)
    return c, e_fin, Y_fin


def fixed_q_rank_r_pursuit(
    Q_ov: np.ndarray,
    d_out: int,
    K_ov: int,
    H: int,
    r: int,
    *,
    seed: int = 0,
    tau_hit: float = 0.96,
    tau_accept: float = 0.985,
    tau_dedup: float = 0.85,
    max_rounds: int = 40,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    """Separate all H unit-Frobenius rank-r matrices from H-dim subspace Q_ov."""
    rng = np.random.default_rng(seed)
    found_c: List[np.ndarray] = []
    found_M: List[np.ndarray] = []
    found_e: List[float] = []
    Z_orth = np.zeros((H, 0), dtype=np.float64)

    def try_add(c_cand: np.ndarray) -> bool:
        nonlocal Z_orth
        c_ref, e_ref, M_ref = _refine_rank_r_steffensen(c_cand, Q_ov, d_out, K_ov, r)
        if e_ref < tau_accept:
            return False
        for c_prev in found_c:
            if abs(float(c_ref @ c_prev)) >= tau_dedup:
                return False
        found_c.append(c_ref)
        found_M.append(M_ref)
        found_e.append(e_ref)
        # Orthonormalize into Z_orth
        v = c_ref.copy()
        if Z_orth.shape[1] > 0:
            v = v - Z_orth @ (Z_orth.T @ v)
            v = v - Z_orth @ (Z_orth.T @ v)
        nv = float(np.linalg.norm(v))
        if nv > 1e-10:
            Z_orth = np.column_stack([Z_orth, v / nv])
        return True

    for rnd in range(max_rounds):
        if len(found_c) >= H:
            break
        # Deterministic nullspace launch when only 1-2 heads remain!
        if H - len(found_c) <= 2 and Z_orth.shape[1] == len(found_c):
            P_null = np.eye(H, dtype=np.float64) - Z_orth @ Z_orth.T
            evals, evecs = np.linalg.eigh(P_null)
            for idx in range(H - 1, -1, -1):
                if evals[idx] > 0.5:
                    try_add(evecs[:, idx])
                    if len(found_c) >= H:
                        break
            if len(found_c) >= H:
                break

        b = 64
        C = rng.normal(size=(b, H)).astype(np.float64)
        if Z_orth.shape[1] > 0:
            C = C - (C @ Z_orth) @ Z_orth.T
        nrm = np.linalg.norm(C, axis=1, keepdims=True)
        C /= np.maximum(nrm, 1e-12)

        n_rep = np.linspace(0, 14 if rnd < 10 else 22, b).astype(np.int64)
        T_ap = 32 if rnd < 10 else 48

        for t in range(T_ap):
            X = (C @ Q_ov.T).reshape(b, d_out, K_ov)
            U, s, Vt = np.linalg.svd(X, full_matrices=False)
            Y = (U[:, :, :r] * s[:, None, :r]) @ Vt[:, :r, :]
            C = Y.reshape(b, -1) @ Q_ov
            if Z_orth.shape[1] > 0:
                mask_rep = t < n_rep
                if np.any(mask_rep):
                    Cr = C[mask_rep]
                    C[mask_rep] = Cr - (Cr @ Z_orth) @ Z_orth.T
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

        # Score final batch candidates
        X = (C @ Q_ov.T).reshape(b, d_out, K_ov)
        s_fin = np.linalg.svd(X, full_matrices=False, compute_uv=False)
        energies = np.sum(s_fin[:, :r] ** 2, axis=1)
        order = np.argsort(-energies)
        for idx in order:
            if energies[idx] < tau_hit and rnd < max_rounds // 2:
                break
            if Z_orth.shape[1] > 0 and float(np.linalg.norm(Z_orth.T @ C[idx])) > 0.992:
                continue
            try_add(C[idx])
            if len(found_c) >= H:
                break

    if len(found_c) < H:
        # Fallback: relax acceptance slightly on best remaining orthogonalized candidates
        for extra in range(10):
            if len(found_c) >= H:
                break
            C = rng.normal(size=(96, H))
            if Z_orth.shape[1] > 0:
                C -= (C @ Z_orth) @ Z_orth.T
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
            for t in range(60):
                X = (C @ Q_ov.T).reshape(96, d_out, K_ov)
                U, s, Vt = np.linalg.svd(X, full_matrices=False)
                Y = (U[:, :, :r] * s[:, None, :r]) @ Vt[:, :r, :]
                C = Y.reshape(96, -1) @ Q_ov
                if t < 18 and Z_orth.shape[1] > 0:
                    C -= (C @ Z_orth) @ Z_orth.T
                C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
            X = (C @ Q_ov.T).reshape(96, d_out, K_ov)
            s_fin = np.linalg.svd(X, full_matrices=False, compute_uv=False)
            energies = np.sum(s_fin[:, :r] ** 2, axis=1)
            for idx in np.argsort(-energies)[:16]:
                c_ref, e_ref, M_ref = _refine_rank_r_steffensen(C[idx], Q_ov, d_out, K_ov, r)
                if e_ref >= 0.95 and all(abs(float(c_ref @ cp)) < tau_dedup for cp in found_c):
                    found_c.append(c_ref)
                    found_M.append(M_ref)
                    found_e.append(e_ref)
                    v = c_ref - Z_orth @ (Z_orth.T @ c_ref) if Z_orth.shape[1] > 0 else c_ref.copy()
                    nv = float(np.linalg.norm(v))
                    if nv > 1e-10:
                        Z_orth = np.column_stack([Z_orth, v / nv])
                    if len(found_c) >= H:
                        break

    if len(found_c) != H:
        raise DeepAttentionRecoveryError(f"LR-OV found only {len(found_c)}/{H} rank-{r} heads")
    return found_c, found_M, found_e


# ---------------- Dynamic Anchor Dimension Selection ---------------- #

def choose_lrov_dy(p: int, H: int, r: int, use_fln: bool) -> int:
    """Apply the Phase-0 FP32 LR-OV Degree-2 Spherical-Harmonic Law:
    choose smallest dy >= 6 with dy*(dy+3)/2 >= 2.8*H while keeping enough K = p - dy
    for both rank-r isolation ((K - r)^2 >= 3*H) and disjoint S_y' column completion (p - 2*dy >= max(r, 6)).
    """
    max_dy = (p - max(r + 2, 8)) // 2
    target_d2 = max(27, int(math.ceil(2.8 * H)))
    chosen = 6
    for dy in range(6, max_dy + 1):
        K = p - dy
        iso_ok = ((K - r) * (K - r) >= 3 * H) if use_fln else ((p + 1 - r) * (K - r) >= 3 * H)
        if not iso_ok:
            break
        chosen = dy
        if dy * (dy + 3) // 2 >= target_d2:
            break
    return chosen


# ---------------- Step 2C: Partial-RoPE Lag Selection, ALS, T-Solver & Polish ---------------- #

def select_optimal_lag_partial_rope(
    angles: Sequence[float],
    max_s: int = 24,
) -> Tuple[int, float]:
    """Select integer s* >= 1 maximizing minimum pairwise spectral gap among
    {e^{+/- i s theta_nu}}_{nu=1}^B union {+1 (static theta_0 = 0)}.
    """
    ang_list = [float(a) for a in angles]
    best_s, best_score, best_gap = 1, -1.0, -1.0
    for s in range(1, max_s + 1):
        # Collect all distinct unit-circle phases: 0 (static) and +/- s*theta_nu
        phases = [0.0]
        for th in ang_list:
            phases.append(s * th)
            phases.append(-s * th)
        gap = 2.0
        for i in range(len(phases)):
            for j in range(i + 1, len(phases)):
                # Skip duplicate rotary angles if intentionally repeated
                d_chord = 2.0 * abs(math.sin(0.5 * (phases[i] - phases[j])))
                if d_chord < gap:
                    gap = d_chord
        # Mild preference for moderate lag s so 1/(s+2) attention probability keeps high FP32 SNR
        score = gap / (1.0 + 0.012 * s)
        if score > best_score:
            best_score = score
            best_s = s
            best_gap = gap
    return best_s, best_gap


def _weighted_rank_r_als(
    Y_aug: np.ndarray,
    X_key: np.ndarray,
    vals: np.ndarray,
    weights: np.ndarray,
    r: int,
    *,
    n_sweeps: int = 28,
    ridge: float = 1e-10,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Weighted rank-r bilinear matrix sensing ALS for vals_i ~= Y_aug[i]^T (L_Q L_K) X_key[i].

    Y_aug: (N, p+1), X_key: (N, p), vals: (N,), weights: (N,) (non-negative sqrt-precision).
    Returns L_Q ((p+1) x r), L_K (r x p), weighted relative residual.
    """
    N, p1 = Y_aug.shape
    p = X_key.shape[1]
    w = weights / max(float(np.mean(weights)), 1e-12)

    # Spectral initialization (weighted empirical cross-moment)
    w2v = (w * w) * vals
    M0 = (Y_aug.T * w2v[None, :]) @ X_key
    U0, s0, Vt0 = np.linalg.svd(M0, full_matrices=False)
    L_Q = U0[:, :r].copy()
    L_K = (s0[:r, None] * Vt0[:r, :]) / max(float(np.sum(w * w)), 1.0)
    if float(np.linalg.norm(L_K)) < 1e-12:
        rng = np.random.default_rng(seed)
        L_Q, _ = np.linalg.qr(rng.normal(size=(p1, r)))

    w_vals = w * vals
    I_rk = ridge * np.eye(r * p, dtype=np.float64)
    I_rq = ridge * np.eye(r * p1, dtype=np.float64)

    for _ in range(n_sweeps):
        # 1. Fix L_Q (p1 x r), solve for L_K (r x p): feature row = (Y_aug @ L_Q) otimes X_key
        YL = Y_aug @ L_Q  # (N, r)
        A_k = (w[:, None, None] * YL[:, :, None] * X_key[:, None, :]).reshape(N, r * p)
        G_k = A_k.T @ A_k + I_rk
        b_k = A_k.T @ w_vals
        L_K = np.linalg.solve(G_k, b_k).reshape(r, p)

        # Orthonormalize L_K rows via QR for conditioning
        Qk, Rk = np.linalg.qr(L_K.T, mode="reduced")
        L_K = Qk.T

        # 2. Fix L_K (r x p), solve for L_Q (p1 x r): feature row = Y_aug otimes (X_key @ L_K^T)
        XL = X_key @ L_K.T  # (N, r)
        A_q = (w[:, None, None] * Y_aug[:, :, None] * XL[:, None, :]).reshape(N, p1 * r)
        G_q = A_q.T @ A_q + I_rq
        b_q = A_q.T @ w_vals
        L_Q = np.linalg.solve(G_q, b_q).reshape(p1, r)

        # Re-orthonormalize L_Q columns and absorb R into L_K
        Qq, Rq = np.linalg.qr(L_Q, mode="reduced")
        L_Q = Qq
        L_K = Rq @ L_K

    pred = np.sum((Y_aug @ L_Q) * (X_key @ L_K.T), axis=1)
    rel = float(np.linalg.norm(w * (pred - vals)) / max(float(np.linalg.norm(w_vals)), 1e-30))
    return L_Q, L_K, rel


def _factor_partial_rope_from_T(
    L_Q: np.ndarray,
    L_K: np.ndarray,
    T_s: np.ndarray,
    angles: Sequence[float],
    s_lag: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Factor T_s = S^{-1} R_{-s} S for Partial RoPE into (Q_h, b_q_h, K_h) + eig residual.

    Handles B distinct rotary pairs e^{+/- i s theta_nu} AND the repeated static eigenvalue +1
    of multiplicity r_stat = r - 2B cleanly via the degeneracy-free projector P_stat = I - sum P_nu.
    """
    p1, r = L_Q.shape
    p = L_K.shape[1]
    B = len(angles)
    r_stat = r - 2 * B
    sr = math.sqrt(r)

    evals, evecs = np.linalg.eig(T_s)
    V_inv = np.linalg.inv(evecs)

    used = set()
    Q_aug = np.zeros((r, p1), dtype=np.float64)
    K_mat = np.zeros((r, p), dtype=np.float64)
    P_rot_sum = np.zeros((r, r), dtype=np.float64)
    max_eig_err = 0.0

    for nu, th in enumerate(angles):
        target = complex(math.cos(s_lag * float(th)), math.sin(s_lag * float(th)))
        # Pick unused eigenvalue closest to target = e^{+i s theta_nu}
        best_idx = -1
        best_dist = 1e9
        for idx, lam in enumerate(evals):
            if idx in used:
                continue
            dist = abs(lam - target)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx < 0:
            raise DeepAttentionRecoveryError(f"Failed to match rotary pair {nu} eigenvalue")
        max_eig_err = max(max_eig_err, best_dist)
        used.add(best_idx)
        # Also mark its complex conjugate as used
        conj_idx = -1
        best_cd = 1e9
        for idx, lam in enumerate(evals):
            if idx in used:
                continue
            cd = abs(lam - np.conj(evals[best_idx]))
            if cd < best_cd:
                best_cd = cd
                conj_idx = idx
        if conj_idx >= 0:
            used.add(conj_idx)

        v = evecs[:, best_idx]
        u_row = V_inv[best_idx, :]  # satisfies u_row @ v = 1, u_row @ conj(v) = 0
        # Normalize so ||Re(v)||^2 + ||Im(v)||^2 ~ 1
        nrm_v = float(np.linalg.norm(v))
        v = v / nrm_v
        u_row = u_row * nrm_v

        f1, f2 = np.real(v), np.imag(v)
        e1, e2 = 2.0 * np.real(u_row), -2.0 * np.imag(u_row)
        F_nu = np.column_stack([f1, f2])        # (r, 2)
        E_nu = np.vstack([e1, e2])              # (2, r)
        P_rot_sum += F_nu @ E_nu

        # R_{-1}^{(nu)}
        c1, s1 = math.cos(-float(th)), math.sin(-float(th))
        R_m1 = np.array([[c1, -s1], [s1, c1]], dtype=np.float64)
        Q_aug[2 * nu : 2 * nu + 2, :] = sr * (R_m1 @ (F_nu.T @ L_Q.T))
        K_mat[2 * nu : 2 * nu + 2, :] = E_nu @ L_K

    if r_stat > 0:
        P_stat = np.eye(r, dtype=np.float64) - P_rot_sum
        Us, ss, Vts = np.linalg.svd(P_stat, full_matrices=False)
        sq = np.sqrt(np.maximum(ss[:r_stat], 1e-12))
        Q_aug[2 * B :, :] = sr * ((L_Q @ (Us[:, :r_stat] * sq[None, :])).T)
        K_mat[2 * B :, :] = (sq[:, None] * Vts[:r_stat, :]) @ L_K

    Q_mat = Q_aug[:, :p].copy()
    bq = Q_aug[:, p].copy()
    return Q_mat, bq, K_mat, max_eig_err


def _recover_bk_rot_zero_query(
    Q_h: np.ndarray,
    bq_h: np.ndarray,
    K_h: np.ndarray,
    angles: Sequence[float],
    Y1: np.ndarray,
    half_sum1: np.ndarray,
    w1: np.ndarray,
    Ys: np.ndarray,
    half_sum_s: np.ndarray,
    ws: np.ndarray,
    s_lag: int,
) -> np.ndarray:
    """Zero-extra-query recovery of rotary key bias b_k^{rot} (length 2B) from already-queried
    antipodal half-sums at lag 1 (exact closed-form linear solve) + lag (1 + s*) (8-step LM).
    Static key bias entries (2B : r) cancel identically in softmax and are set to 0.
    """
    r, p = Q_h.shape
    B = len(angles)
    inv_sr = 1.0 / math.sqrt(r)
    R0 = rope_mat_fp64(r, angles, 0)
    R1 = rope_mat_fp64(r, angles, 1)

    # 1. Exact linear solve from lag-1 half-sum:
    # 0.5*(logit(p+) + logit(p-)) + y^T M_0 y + nu_0^T y = (1/sqrt(r)) * (Q_rot y + bq_rot)^T (R_{-1}^{rot} - I) b_k^{rot}
    M0 = inv_sr * (Q_h.T @ R0 @ K_h)
    nu0 = inv_sr * (K_h.T @ R0.T @ bq_h)
    q_y1 = Y1 @ Q_h[: 2 * B].T + bq_h[None, : 2 * B]          # (N1, 2B)
    dR1 = R1[: 2 * B, : 2 * B] - np.eye(2 * B, dtype=np.float64)
    A1 = inv_sr * (q_y1 @ dR1)                                # (N1, 2B)
    rhs1 = half_sum1 + np.einsum("np,pq,nq->n", Y1, M0, Y1) + Y1 @ nu0
    w1n = w1 / max(float(np.mean(w1)), 1e-12)
    bk_rot = np.linalg.lstsq(A1 * w1n[:, None], rhs1 * w1n, rcond=None)[0]

    # 2. 10-step LM polish jointly on lag-1 AND lag-(1+s*) half-sums (zero extra queries!)
    delta = 1 + s_lag
    R_lags = [rope_mat_fp64(r, angles, j)[: 2 * B, : 2 * B] for j in range(delta + 1)]
    # Precompute base logits (with bk=0) at all lags 0..delta-1 on Ys
    q_ys_full = Ys @ Q_h.T + bq_h[None, :]
    k_ys_full = Ys @ K_h.T
    base_s = np.empty((len(Ys), delta), dtype=np.float64)
    for j in range(delta):
        Rj = rope_mat_fp64(r, angles, j)
        base_s[:, j] = inv_sr * np.sum((q_ys_full @ Rj) * k_ys_full, axis=1)
    q_ys_rot = q_ys_full[:, : 2 * B]                          # (Ns, 2B)
    A_s_lags = np.stack([inv_sr * (q_ys_rot @ R_lags[j]) for j in range(delta + 1)], axis=1)  # (Ns, delta+1, 2B)
    wsn = ws / max(float(np.mean(ws)), 1e-12) if len(ws) > 0 else np.zeros(0)

    def eval_res_jac(bkr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r1 = (A1 @ bkr - rhs1) * w1n
        J1 = A1 * w1n[:, None]
        if len(Ys) == 0:
            return r1, J1
        # At lag delta: half_sum_s = A_s_lags[:, delta] @ bkr - logsumexp_{j=0..delta-1}(base_s[:, j] + A_s_lags[:, j] @ bkr)
        scores_j = base_s + np.einsum("njk,k->nj", A_s_lags[:, :delta, :], bkr)
        m_sc = np.max(scores_j, axis=1, keepdims=True)
        ex = np.exp(scores_j - m_sc)
        sum_ex = np.sum(ex, axis=1, keepdims=True)
        probs = ex / sum_ex
        lse = m_sc[:, 0] + np.log(sum_ex[:, 0])
        pred_s = A_s_lags[:, delta, :] @ bkr - lse
        rs = (pred_s - half_sum_s) * wsn
        # d(pred_s)/d(bkr) = A_s_lags[:, delta] - sum_{j<delta} probs[:, j] A_s_lags[:, j]
        Js = (A_s_lags[:, delta, :] - np.einsum("nj,njk->nk", probs, A_s_lags[:, :delta, :])) * wsn[:, None]
        return np.concatenate([r1, rs]), np.vstack([J1, Js])

    lam = 1e-6
    res, J = eval_res_jac(bk_rot)
    cost = 0.5 * float(res @ res)
    for _ in range(12):
        H_lm = J.T @ J + lam * np.eye(2 * B, dtype=np.float64)
        g_lm = J.T @ res
        step = -np.linalg.solve(H_lm, g_lm)
        if float(np.linalg.norm(step)) < 1e-12:
            break
        cand = bk_rot + step
        res_c, J_c = eval_res_jac(cand)
        cost_c = 0.5 * float(res_c @ res_c)
        if cost_c < cost:
            bk_rot, res, J, cost = cand, res_c, J_c, cost_c
            lam = max(lam * 0.3, 1e-10)
        else:
            lam *= 5.0

    bk_full = np.zeros(r, dtype=np.float64)
    bk_full[: 2 * B] = bk_rot
    return bk_full


def _polish_head_qk_zero_query(
    Q_h: np.ndarray,
    bq_h: np.ndarray,
    K_h: np.ndarray,
    bk_h: np.ndarray,
    angles: Sequence[float],
    X1: np.ndarray, Y1: np.ndarray, lp1: np.ndarray, lm1: np.ndarray, wp1: np.ndarray, wm1: np.ndarray,
    Xs: np.ndarray, Ys: np.ndarray, lps: np.ndarray, lms: np.ndarray, wps: np.ndarray, wms: np.ndarray,
    s_lag: int,
    max_iters: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Zero-extra-query per-head damped Gauss-Newton jointly refining (Q, bq, K, bk_rot)
    directly against ALL measured antipodal logits logit(p^+) and logit(p^-) at lag 1 and lag 1+s*.
    """
    r, p = Q_h.shape
    B = len(angles)
    inv_sr = 1.0 / math.sqrt(r)
    delta = 1 + s_lag
    R_lags = [rope_mat_fp64(r, angles, j) for j in range(delta + 1)]

    # Pack theta = [Q (r*p), bq (r), K (r*p), bk_rot (2B)]
    nQ, nbq, nK, nbk = r * p, r, r * p, 2 * B
    n_tot = nQ + nbq + nK + nbk

    def pack(Q, bq, K, bk):
        return np.concatenate([Q.ravel(), bq.ravel(), K.ravel(), bk[: 2 * B].ravel()])

    def unpack(th):
        o = 0
        Q = th[o : o + nQ].reshape(r, p); o += nQ
        bq = th[o : o + nbq]; o += nbq
        K = th[o : o + nK].reshape(r, p); o += nK
        bk = np.zeros(r, dtype=np.float64)
        bk[: 2 * B] = th[o : o + nbk]
        return Q, bq, K, bk

    # Normalize weights so lag-1 and lag-delta contribute cleanly
    w_scale = max(float(np.mean(np.concatenate([wp1, wm1]))), 1e-12)
    wp1n, wm1n = wp1 / w_scale, wm1 / w_scale
    wpsn = wps / w_scale if len(wps) > 0 else np.zeros(0)
    wmsn = wms / w_scale if len(wms) > 0 else np.zeros(0)

    def eval_lag(Q, bq, K, bk, X, Y, lp, lm, wp, wm, lag_d):
        N = len(X)
        if N == 0:
            return np.zeros(0), np.zeros((0, n_tot))
        qy = Y @ Q.T + bq[None, :]        # (N, r)
        ky = Y @ K.T + bk[None, :]        # (N, r)
        kxp = X @ K.T + bk[None, :]       # (N, r)
        kxm = (-X) @ K.T + bk[None, :]    # (N, r)

        Rd = R_lags[lag_d]
        # Scores at pos 0 (lag_d) for +x and -x
        qy_Rd = qy @ Rd                   # (N, r)
        sp0 = inv_sr * np.sum(qy_Rd * kxp, axis=1)
        sm0 = inv_sr * np.sum(qy_Rd * kxm, axis=1)

        # Denominator sum_{j=0}^{lag_d-1} exp(s_j(y, y))
        sc_bg = np.empty((N, lag_d), dtype=np.float64)
        qy_Rj = [qy @ R_lags[j] for j in range(lag_d)]
        for j in range(lag_d):
            sc_bg[:, j] = inv_sr * np.sum(qy_Rj[j] * ky, axis=1)
        m_sc = np.max(sc_bg, axis=1, keepdims=True)
        ex = np.exp(sc_bg - m_sc)
        sum_ex = np.sum(ex, axis=1, keepdims=True)
        pr = ex / sum_ex
        lse = m_sc[:, 0] + np.log(sum_ex[:, 0])

        res_p = (sp0 - lse - lp) * wp
        res_m = (sm0 - lse - lm) * wm

        # Gradients of lse w.r.t. qy and ky:
        # d(lse)/d(qy) = inv_sr * sum_j pr_j (ky @ R_j^T)
        # d(lse)/d(ky) = inv_sr * sum_j pr_j (qy @ R_j)
        dlse_dqy = np.zeros((N, r), dtype=np.float64)
        dlse_dky = np.zeros((N, r), dtype=np.float64)
        for j in range(lag_d):
            pj = pr[:, j : j + 1]
            dlse_dqy += pj * (ky @ R_lags[j].T)
            dlse_dky += pj * qy_Rj[j]
        dlse_dqy *= inv_sr
        dlse_dky *= inv_sr

        # For +x: d(sp0 - lse)/d(qy) = inv_sr*(kxp @ Rd^T) - dlse_dqy; d/d(kxp)=inv_sr*qy_Rd; d/d(ky)=-dlse_dky
        g_qy_p = (inv_sr * (kxp @ Rd.T) - dlse_dqy) * wp[:, None]
        g_qy_m = (inv_sr * (kxm @ Rd.T) - dlse_dqy) * wm[:, None]
        g_kxp = (inv_sr * qy_Rd) * wp[:, None]
        g_kxm = (inv_sr * qy_Rd) * wm[:, None]
        g_ky_p = (-dlse_dky) * wp[:, None]
        g_ky_m = (-dlse_dky) * wm[:, None]

        Jp = np.empty((N, n_tot), dtype=np.float64)
        Jm = np.empty((N, n_tot), dtype=np.float64)
        Jp[:, :nQ] = (g_qy_p[:, :, None] * Y[:, None, :]).reshape(N, nQ)
        Jm[:, :nQ] = (g_qy_m[:, :, None] * Y[:, None, :]).reshape(N, nQ)
        Jp[:, nQ : nQ + nbq] = g_qy_p
        Jm[:, nQ : nQ + nbq] = g_qy_m
        oK = nQ + nbq
        Jp[:, oK : oK + nK] = (g_kxp[:, :, None] * X[:, None, :] + g_ky_p[:, :, None] * Y[:, None, :]).reshape(N, nK)
        Jm[:, oK : oK + nK] = (g_kxm[:, :, None] * (-X)[:, None, :] + g_ky_m[:, :, None] * Y[:, None, :]).reshape(N, nK)
        obk = oK + nK
        Jp[:, obk:] = (g_kxp + g_ky_p)[:, : 2 * B]
        Jm[:, obk:] = (g_kxm + g_ky_m)[:, : 2 * B]
        return np.concatenate([res_p, res_m]), np.vstack([Jp, Jm])

    def eval_all(th):
        Q, bq, K, bk = unpack(th)
        r1, J1 = eval_lag(Q, bq, K, bk, X1, Y1, lp1, lm1, wp1n, wm1n, 1)
        rs, Js = eval_lag(Q, bq, K, bk, Xs, Ys, lps, lms, wpsn, wmsn, delta)
        return np.concatenate([r1, rs]), np.vstack([J1, Js])

    th = pack(Q_h, bq_h, K_h, bk_h)
    res, J = eval_all(th)
    cost = 0.5 * float(res @ res)
    lam = 1e-4
    I_n = np.eye(n_tot, dtype=np.float64)
    for _ in range(max_iters):
        H_lm = J.T @ J + lam * I_n
        g_lm = J.T @ res
        try:
            step = -np.linalg.solve(H_lm, g_lm)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        if float(np.linalg.norm(step)) < 1e-10:
            break
        cand = th + step
        res_c, J_c = eval_all(cand)
        cost_c = 0.5 * float(res_c @ res_c)
        if cost_c < cost:
            rel_imp = (cost - cost_c) / max(cost, 1e-30)
            th, res, J, cost = cand, res_c, J_c, cost_c
            lam = max(lam * 0.3, 1e-7)
            if rel_imp < 1e-8:
                break
        else:
            lam *= 5.0
            if lam > 1e6:
                break

    Q_f, bq_f, K_f, bk_f = unpack(th)
    rms_res = math.sqrt(2.0 * cost / max(len(res), 1))
    return Q_f, bq_f, K_f, bk_f, rms_res


# ---------------- Main Stage 2 Entry Point ---------------- #

def recover_deep_attention_fp32(
    rad_oracle: DeepRadialFP32Oracle,
    *,
    seed: int = 0,
    t_ov: float = 0.25,
    override_dy: Optional[int] = None,
    do_qk_polish: bool = True,
    return_pre_step2d: bool = False,
) -> Tuple[List[Dict[str, np.ndarray]], Dict[str, object]]:
    """Recover all H unordered attention heads (O, V, M_ov, Q, bq, K, bk) in native FP32."""
    cfg = rad_oracle.config
    d, p, H, r = cfg.d, cfg.p, cfg.head_count, cfg.head_dim
    use_fln = rad_oracle.use_fln
    angles = tuple(float(a) for a in cfg.angles)
    rng = np.random.default_rng(seed)
    calls_start = rad_oracle.oracle.calls

    # --- Step 2A: Length-2 LR-OV Subspace & Fixed-Q Rank-r Pursuit ---
    dy = choose_lrov_dy(p, H, r, use_fln) if override_dy is None else int(override_dy)
    K_ov = p - dy
    N_y = max(int(2.2 * H) + 24, 72)
    Y_s = rng.normal(size=(N_y, dy)).astype(np.float64)
    Y_s *= math.sqrt(d) / np.linalg.norm(Y_s, axis=1, keepdims=True)
    Y_anc = np.zeros((N_y, p), dtype=np.float64)
    Y_anc[:, :dy] = Y_s

    sc_ov = 1.0 / math.sqrt(1.0 + (t_ov * t_ov) / d)
    d_out_ov = K_ov if use_fln else d
    J_ov_main = np.empty((N_y, d_out_ov, K_ov), dtype=np.float64)
    J_ov_SE = np.empty((N_y, dy, K_ov), dtype=np.float64) if use_fln else None

    for q in range(K_ov):
        zp = Y_anc.copy(); zp[:, dy + q] = t_ov; zp *= sc_ov
        zm = Y_anc.copy(); zm[:, dy + q] = -t_ov; zm *= sc_ov
        gp = rad_oracle.g0_batch(np.stack([zp, Y_anc], axis=1), mode="deriv")[:, 1, :]
        gm = rad_oracle.g0_batch(np.stack([zm, Y_anc], axis=1), mode="deriv")[:, 1, :]
        diff = (gp - gm) / (2.0 * sc_ov * t_ov)
        if use_fln:
            J_ov_main[:, :, q] = diff[:, dy:]
            J_ov_SE[:, :, q] = diff[:, :dy]
        else:
            J_ov_main[:, :, q] = diff

    X_ov = J_ov_main.reshape(N_y, -1)
    _, s_ov, Vt_ov = np.linalg.svd(X_ov, full_matrices=False)
    sv_gap_ov = float(s_ov[H - 1] / max(s_ov[H], 1e-30))
    Q_ov = Vt_ov[:H].T.copy()  # ((d_out_ov * K_ov), H)

    _, unit_M_list, hit_energies = fixed_q_rank_r_pursuit(
        Q_ov, d_out_ov, K_ov, H, r, seed=seed + 17
    )
    B_unit = np.stack([M.ravel() for M in unit_M_list], axis=1)  # ((d_out_ov * K_ov), H)
    # Solve exact Step-2A weights c^{(2,1)}_{a, h} = alpha_h * p_h^{(2,1)}(y_a)
    C_2a = np.linalg.lstsq(B_unit, X_ov.T, rcond=None)[0].T  # (N_y, H)

    # --- Step 2B: Division-Free Weighted Closed-Form Length-3 Scale alpha_h ---
    N_3 = 20
    Y3_s = rng.normal(size=(N_3, dy)).astype(np.float64)
    Y3_s *= math.sqrt(d) / np.linalg.norm(Y3_s, axis=1, keepdims=True)
    Y3 = np.zeros((N_3, p), dtype=np.float64)
    Y3[:, :dy] = Y3_s

    r_sh = max(int(math.ceil(H / d_out_ov)) + 4, 6)
    V_sh = rng.normal(size=(r_sh, K_ov)).astype(np.float64)
    V_sh, _ = np.linalg.qr(V_sh.T, mode="reduced")
    V_sh = V_sh.T  # (r_sh, K_ov) orthonormal probe vectors in E

    # Design matrix mapping H weights -> (r_sh * d_out_ov) response
    A_sh = np.empty((r_sh * d_out_ov, H), dtype=np.float64)
    for h in range(H):
        # unit_M_list[h] is (d_out_ov, K_ov)
        A_sh[:, h] = (unit_M_list[h] @ V_sh.T).T.ravel()  # (r_sh, d_out_ov) -> flat

    c21 = np.empty((N_3, H), dtype=np.float64)
    c31 = np.empty((N_3, H), dtype=np.float64)
    c32 = np.empty((N_3, H), dtype=np.float64)
    R21 = np.empty((N_3, r_sh, d_out_ov), dtype=np.float64)
    R31 = np.empty((N_3, r_sh, d_out_ov), dtype=np.float64)
    R32 = np.empty((N_3, r_sh, d_out_ov), dtype=np.float64)

    for s_i in range(r_sh):
        v_full = np.zeros(p, dtype=np.float64)
        v_full[dy:] = V_sh[s_i]
        zp = (Y3 + t_ov * v_full[None, :]) * sc_ov
        zm = (Y3 - t_ov * v_full[None, :]) * sc_ov

        # [z, y] pos 0 (lag 1)
        gp21 = rad_oracle.g0_batch(np.stack([zp, Y3], axis=1), mode="deriv")[:, 1, :]
        gm21 = rad_oracle.g0_batch(np.stack([zm, Y3], axis=1), mode="deriv")[:, 1, :]
        d21 = (gp21 - gm21) / (2.0 * sc_ov * t_ov)
        R21[:, s_i, :] = d21[:, dy:] if use_fln else d21

        # [y, z, y] pos 1 (lag 1)
        gp31 = rad_oracle.g0_batch(np.stack([Y3, zp, Y3], axis=1), mode="deriv")[:, 2, :]
        gm31 = rad_oracle.g0_batch(np.stack([Y3, zm, Y3], axis=1), mode="deriv")[:, 2, :]
        d31 = (gp31 - gm31) / (2.0 * sc_ov * t_ov)
        R31[:, s_i, :] = d31[:, dy:] if use_fln else d31

        # [z, y, y] pos 0 (lag 2)
        gp32 = rad_oracle.g0_batch(np.stack([zp, Y3, Y3], axis=1), mode="deriv")[:, 2, :]
        gm32 = rad_oracle.g0_batch(np.stack([zm, Y3, Y3], axis=1), mode="deriv")[:, 2, :]
        d32 = (gp32 - gm32) / (2.0 * sc_ov * t_ov)
        R32[:, s_i, :] = d32[:, dy:] if use_fln else d32

    c21 = np.linalg.lstsq(A_sh, R21.reshape(N_3, -1).T, rcond=None)[0].T
    c31 = np.linalg.lstsq(A_sh, R31.reshape(N_3, -1).T, rcond=None)[0].T
    c32 = np.linalg.lstsq(A_sh, R32.reshape(N_3, -1).T, rcond=None)[0].T

    alphas = np.empty(H, dtype=np.float64)
    for h in range(H):
        # Filter well-conditioned anchors where p^(3,2) = 1 - c31/c21 is bounded away from 0
        c21_h, c31_h, c32_h = c21[:, h], c31[:, h], c32[:, h]
        thr = 0.05 * max(float(np.max(np.abs(c21_h))), 1e-12)
        good = np.abs(c21_h) > thr
        p32_est = np.zeros(N_3, dtype=np.float64)
        p32_est[good] = 1.0 - c31_h[good] / c21_h[good]
        good &= (p32_est > 0.06) & (p32_est < 0.96)
        if int(np.sum(good)) >= 3:
            ratios = c32_h[good] / p32_est[good]
            med = float(np.median(ratios))
            mad = float(np.median(np.abs(ratios - med))) + 1e-6 * abs(med)
            inliers = good & (np.abs(c32_h / np.where(good, p32_est, 1.0) - med) <= 3.5 * mad)
            if int(np.sum(inliers)) >= 3:
                diff_c = c21_h[inliers] - c31_h[inliers]
                prod_c = c21_h[inliers] * c32_h[inliers]
                alphas[h] = float((diff_c @ prod_c) / max(float(diff_c @ diff_c), 1e-30))
            else:
                alphas[h] = med
        else:
            # Division-free global fallback
            diff_c = c21_h - c31_h
            prod_c = c21_h * c32_h
            alphas[h] = float((diff_c @ prod_c) / max(float(diff_c @ diff_c), 1e-30))

    # Scaled E-blocks (exact rank-r)
    M_E_scaled = [alphas[h] * unit_M_list[h] for h in range(H)]

    # --- Step 2B-ii: Final LN Zero-Extra-Query Missing S_y Rows ---
    if use_fln:
        P_2a = C_2a / alphas[None, :]  # (N_y, H) exact p_h^{(2,1)}(y_a)!
        # Build (N_y * dy) x (H * dy) design matrix mapping [m_{1,q}; ...; m_{H,q}] -> Pi_{y_a^perp} sum p_{a,h} m_{h,q}
        A_row = np.empty((N_y, dy, H, dy), dtype=np.float64)
        I_dy = np.eye(dy, dtype=np.float64)
        for a in range(N_y):
            Pi_a = I_dy - np.outer(Y_s[a], Y_s[a]) / d
            A_row[a] = np.einsum("ij,h->ihj", Pi_a, P_2a[a])
        A_row_2d = A_row.reshape(N_y * dy, H * dy)
        Y_SE_2d = J_ov_SE.reshape(N_y * dy, K_ov)
        M_SE_all = np.linalg.lstsq(A_row_2d, Y_SE_2d, rcond=None)[0].reshape(H, dy, K_ov)

        # Assemble full p x K_ov matrices and enforce exact rank r
        O_full_list: List[np.ndarray] = []
        V_E_list: List[np.ndarray] = []
        M_full_E_list: List[np.ndarray] = []
        for h in range(H):
            Mh_E = np.vstack([M_SE_all[h], M_E_scaled[h]])  # (p, K_ov)
            Uh, sh, Vth = np.linalg.svd(Mh_E, full_matrices=False)
            sq = np.sqrt(np.maximum(sh[:r], 1e-14))
            Oh = Uh[:, :r] * sq[None, :]
            Vh_E = sq[:, None] * Vth[:r, :]
            O_full_list.append(Oh)
            V_E_list.append(Vh_E)
            M_full_E_list.append(Oh @ Vh_E)
    else:
        M_full_E_list = M_E_scaled

    # --- Step 2B-iii: Disjoint S_y' Missing S_y Columns Completion ---
    # S_y' = [dy : 2*dy] subset of E; E'' = [2*dy : p]
    K_rem = p - 2 * dy
    N_y2 = max(int(2.2 * H) + 20, 72)
    Y2_s = rng.normal(size=(N_y2, dy)).astype(np.float64)
    Y2_s *= math.sqrt(d) / np.linalg.norm(Y2_s, axis=1, keepdims=True)
    Y2_anc = np.zeros((N_y2, p), dtype=np.float64)
    Y2_anc[:, dy : 2 * dy] = Y2_s

    # Output indices orthogonal to S_y' under Final LN: [0..dy-1] U [2*dy..p-1] (dim p - dy)
    out_idx2 = np.concatenate([np.arange(0, dy), np.arange(2 * dy, p)]) if use_fln else np.arange(d)
    d_out2 = len(out_idx2)

    # 1. Measure p_h^{(2,1)}(y'_a) by probing r_sh2 directions in E'' = [2*dy : p]
    r_sh2 = max(int(math.ceil(H / d_out2)) + 4, 6)
    r_sh2 = min(r_sh2, K_rem)
    V_sh2 = rng.normal(size=(r_sh2, K_rem)).astype(np.float64)
    V_sh2, _ = np.linalg.qr(V_sh2.T, mode="reduced")
    V_sh2 = V_sh2.T  # (r_sh2, K_rem)

    A_sh2 = np.empty((r_sh2 * d_out2, H), dtype=np.float64)
    for h in range(H):
        # Columns of M_full_E_list[h] corresponding to E'' are [dy:] (since M_full_E covers [dy : p])
        Mh_rem = M_full_E_list[h][out_idx2, dy:]  # (d_out2, K_rem)
        A_sh2[:, h] = (Mh_rem @ V_sh2.T).T.ravel()

    R_sh2 = np.empty((N_y2, r_sh2, d_out2), dtype=np.float64)
    for s_i in range(r_sh2):
        v_full = np.zeros(p, dtype=np.float64)
        v_full[2 * dy :] = V_sh2[s_i]
        zp = (Y2_anc + t_ov * v_full[None, :]) * sc_ov
        zm = (Y2_anc - t_ov * v_full[None, :]) * sc_ov
        gp = rad_oracle.g0_batch(np.stack([zp, Y2_anc], axis=1), mode="deriv")[:, 1, :]
        gm = rad_oracle.g0_batch(np.stack([zm, Y2_anc], axis=1), mode="deriv")[:, 1, :]
        R_sh2[:, s_i, :] = ((gp - gm) / (2.0 * sc_ov * t_ov))[:, out_idx2]

    P_y2 = np.linalg.lstsq(A_sh2, R_sh2.reshape(N_y2, -1).T, rcond=None)[0].T  # (N_y2, H)
    cond_Py2 = float(np.linalg.cond(P_y2))

    # 2. Probe along all dy coordinates of S_y = [0 : dy]
    J_Sy = np.empty((N_y2, d_out2, dy), dtype=np.float64)
    for q in range(dy):
        zp = Y2_anc.copy(); zp[:, q] = t_ov; zp *= sc_ov
        zm = Y2_anc.copy(); zm[:, q] = -t_ov; zm *= sc_ov
        gp = rad_oracle.g0_batch(np.stack([zp, Y2_anc], axis=1), mode="deriv")[:, 1, :]
        gm = rad_oracle.g0_batch(np.stack([zm, Y2_anc], axis=1), mode="deriv")[:, 1, :]
        J_Sy[:, :, q] = ((gp - gm) / (2.0 * sc_ov * t_ov))[:, out_idx2]

    M_Sy_perp = np.linalg.lstsq(P_y2, J_Sy.reshape(N_y2, -1), rcond=None)[0].reshape(H, d_out2, dy)

    # Assemble FULL exact rank-r M_OV, O, V for all H heads
    M_ov_list: List[np.ndarray] = []
    O_list: List[np.ndarray] = []
    V_list: List[np.ndarray] = []
    for h in range(H):
        if use_fln:
            Oh = O_full_list[h]  # (p, r)
            Vh_Sy = np.linalg.lstsq(Oh[out_idx2, :], M_Sy_perp[h], rcond=None)[0]  # (r, dy)
            Vh = np.hstack([Vh_Sy, V_E_list[h]])  # (r, p)
            Mh = Oh @ Vh                          # (p, p) exact rank r
            # Re-balance SVD factors cleanly
            Uh, sh, Vth = np.linalg.svd(Mh, full_matrices=False)
            sq = np.sqrt(np.maximum(sh[:r], 1e-14))
            O_list.append(Uh[:, :r] * sq[None, :])   # (p, r) in centered coords
            V_list.append(sq[:, None] * Vth[:r, :])  # (r, p)
            M_ov_list.append(Mh)
        else:
            Mh_raw = np.hstack([M_Sy_perp[h], M_full_E_list[h]])  # (d, p)
            Uh, sh, Vth = np.linalg.svd(Mh_raw, full_matrices=False)
            sq = np.sqrt(np.maximum(sh[:r], 1e-14))
            Oh = Uh[:, :r] * sq[None, :]
            Vh = sq[:, None] * Vth[:r, :]
            O_list.append(Oh)
            V_list.append(Vh)
            M_ov_list.append(Oh @ Vh)

    M_ov_arr = np.stack(M_ov_list, axis=0)  # (H, d_out, p) where d_out = p (FLN) or d (Std)

    # --- Step 2C: Antipodal Lag-1 Rank-r Sensing ALS + Projected T_{h, s*} + Zero-Query b_k & QK-GN ---
    def sample_antipodal_logits(N_pairs: int, lag_d: int, p_min: float) -> dict:
        X = rng.normal(size=(N_pairs, p)).astype(np.float64)
        X *= math.sqrt(d) / np.linalg.norm(X, axis=1, keepdims=True)
        Y = rng.normal(size=(N_pairs, p)).astype(np.float64)
        Y *= math.sqrt(d) / np.linalg.norm(Y, axis=1, keepdims=True)

        # Evaluate [y], [+x, y, ..., y], [-x, y, ..., y]
        g_y = rad_oracle.g0_batch(Y[:, None, :], mode="point")[:, 0, :]
        if lag_d == 1:
            seq_p = np.stack([X, Y], axis=1)
            seq_m = np.stack([-X, Y], axis=1)
        else:
            Y_rep = np.broadcast_to(Y[:, None, :], (N_pairs, lag_d, p))
            seq_p = np.concatenate([X[:, None, :], Y_rep], axis=1)
            seq_m = np.concatenate([(-X)[:, None, :], Y_rep], axis=1)
        g_p = rad_oracle.g0_batch(seq_p, mode="point")[:, lag_d, :]
        g_m = rad_oracle.g0_batch(seq_m, mode="point")[:, lag_d, :]
        diff_p = g_p - g_y
        diff_m = g_m - g_y

        p_plus = np.full((N_pairs, H), np.nan, dtype=np.float64)
        p_minus = np.full((N_pairs, H), np.nan, dtype=np.float64)
        w_plus = np.zeros((N_pairs, H), dtype=np.float64)
        w_minus = np.zeros((N_pairs, H), dtype=np.float64)

        dx_p = X - Y
        dx_m = -X - Y
        # Precompute M_ov_arr @ dx for all pairs: (N_pairs, d_out, H)
        Rp_all = np.einsum("hdp,np->ndh", M_ov_arr, dx_p)
        Rm_all = np.einsum("hdp,np->ndh", M_ov_arr, dx_m)

        kept_pairs = 0
        for i in range(N_pairs):
            Rp = Rp_all[i]
            Rm = Rm_all[i]
            if use_fln:
                yi = Y[i]
                Rp = Rp - np.outer(yi, yi @ Rp) / d
                Rm = Rm - np.outer(yi, yi @ Rm) / d
            # SVD for pseudoinverse & exact Gauss-Markov row norms ||(R^+)_h||_2
            Up, sp, Vtp = np.linalg.svd(Rp, full_matrices=False)
            Um, sm, Vtm = np.linalg.svd(Rm, full_matrices=False)
            kp = float(sp[0] / max(sp[-1], 1e-30))
            km = float(sm[0] / max(sm[-1], 1e-30))
            if kp > 200.0 or km > 200.0:
                continue
            kept_pairs += 1
            pinv_p = (Vtp.T / sp[None, :]) @ Up.T
            pinv_m = (Vtm.T / sm[None, :]) @ Um.T
            pp = pinv_p @ diff_p[i]
            pm = pinv_m @ diff_m[i]
            row_np = np.linalg.norm(pinv_p, axis=1)
            row_nm = np.linalg.norm(pinv_m, axis=1)
            p_plus[i] = pp
            p_minus[i] = pm
            # Exact Gauss-Markov inverse-std weight for logit(p): p(1-p) / ||(R^+)_h||_2
            vp_ok = (pp > p_min) & (pp < 1.0 - p_min)
            vm_ok = (pm > p_min) & (pm < 1.0 - p_min)
            w_plus[i, vp_ok] = pp[vp_ok] * (1.0 - pp[vp_ok]) / np.maximum(row_np[vp_ok], 1e-12)
            w_minus[i, vm_ok] = pm[vm_ok] * (1.0 - pm[vm_ok]) / np.maximum(row_nm[vm_ok], 1e-12)

        return {
            "X": X, "Y": Y, "p_plus": p_plus, "p_minus": p_minus,
            "w_plus": w_plus, "w_minus": w_minus, "kept_pairs": kept_pairs,
            "diff_p": diff_p, "diff_m": diff_m,
        }

    N_1 = max(int(math.ceil(4.2 * p * r)), int(math.ceil(0.85 * H * p)), 640)
    d1 = sample_antipodal_logits(N_1, lag_d=1, p_min=0.015)

    s_star, gap_s = select_optimal_lag_partial_rope(angles, max_s=24)
    delta_star = 1 + s_star
    N_s = max(int(math.ceil(5.0 * r * r)) + 48, 320)
    p_min_s = max(0.004, 0.08 / (delta_star + 1.0))
    ds = sample_antipodal_logits(N_s, lag_d=delta_star, p_min=p_min_s)

    heads_recovered: List[Dict[str, np.ndarray]] = []
    als_rels, t_rels, eig_errs, qk_pol_rms = [], [], [], []

    Y1_aug_all = np.column_stack([d1["Y"], np.ones(N_1, dtype=np.float64)])
    Ys_aug_all = np.column_stack([ds["Y"], np.ones(N_s, dtype=np.float64)])

    for h in range(H):
        ok1 = (d1["w_plus"][:, h] > 0.0) & (d1["w_minus"][:, h] > 0.0)
        if int(np.sum(ok1)) < r * (p + 1) // 2:
            raise DeepAttentionRecoveryError(f"Head {h}: too few unsaturated lag-1 pairs ({np.sum(ok1)})")
        pp1 = d1["p_plus"][ok1, h]
        pm1 = d1["p_minus"][ok1, h]
        lp1 = np.log(pp1 / (1.0 - pp1))
        lm1 = np.log(pm1 / (1.0 - pm1))
        wp1 = d1["w_plus"][ok1, h]
        wm1 = d1["w_minus"][ok1, h]
        # Combined Gauss-Markov weight for half-diff & half-sum: 1 / sqrt(1/wp^2 + 1/wm^2)
        w1_comb = 1.0 / np.sqrt(1.0 / (wp1 * wp1) + 1.0 / (wm1 * wm1))
        hdiff1 = 0.5 * (lp1 - lm1)
        hsum1 = 0.5 * (lp1 + lm1)

        L_Q, L_K, rel_als = _weighted_rank_r_als(
            Y1_aug_all[ok1], d1["X"][ok1], hdiff1, w1_comb, r, seed=seed + 100 + h
        )
        als_rels.append(rel_als)

        oks = (ds["w_plus"][:, h] > 0.0) & (ds["w_minus"][:, h] > 0.0)
        if int(np.sum(oks)) < r * r + 8:
            raise DeepAttentionRecoveryError(f"Head {h}: too few unsaturated lag-{delta_star} pairs ({np.sum(oks)})")
        pps = ds["p_plus"][oks, h]
        pms = ds["p_minus"][oks, h]
        lps = np.log(pps / (1.0 - pps))
        lms = np.log(pms / (1.0 - pms))
        wps = ds["w_plus"][oks, h]
        wms = ds["w_minus"][oks, h]
        ws_comb = 1.0 / np.sqrt(1.0 / (wps * wps) + 1.0 / (wms * wms))
        hdiffs = 0.5 * (lps - lms)
        hsums = 0.5 * (lps + lms)

        # Solve projected r x r T_{h, s*} linearly via Gauss-Markov WLS
        u_s = Ys_aug_all[oks] @ L_Q            # (Ns_ok, r)
        v_s = ds["X"][oks] @ L_K.T             # (Ns_ok, r)
        wsn = ws_comb / max(float(np.mean(ws_comb)), 1e-12)
        A_T = (wsn[:, None, None] * u_s[:, :, None] * v_s[:, None, :]).reshape(-1, r * r)
        T_vec = np.linalg.lstsq(A_T, wsn * hdiffs, rcond=None)[0]
        T_s = T_vec.reshape(r, r)
        t_rel = float(np.linalg.norm(A_T @ T_vec - wsn * hdiffs) / max(float(np.linalg.norm(wsn * hdiffs)), 1e-30))
        t_rels.append(t_rel)

        Q_h, bq_h, K_h, e_eig = _factor_partial_rope_from_T(L_Q, L_K, T_s, angles, s_star)
        eig_errs.append(e_eig)

        bk_h = _recover_bk_rot_zero_query(
            Q_h, bq_h, K_h, angles,
            d1["Y"][ok1], hsum1, w1_comb,
            ds["Y"][oks], hsums, ws_comb,
            s_star,
        )

        rms_pol = 0.0
        if do_qk_polish:
            Q_h, bq_h, K_h, bk_h, rms_pol = _polish_head_qk_zero_query(
                Q_h, bq_h, K_h, bk_h, angles,
                d1["X"][ok1], d1["Y"][ok1], lp1, lm1, wp1, wm1,
                ds["X"][oks], ds["Y"][oks], lps, lms, wps, wms,
                s_star, max_iters=10,
            )
        qk_pol_rms.append(rms_pol)

        # Store O in d-dim (lifting centered O via basis when use_fln=True)
        O_d = (rad_oracle.basis @ O_list[h]) if use_fln else O_list[h].copy()
        M_ov_d = (rad_oracle.basis @ M_ov_list[h]) if use_fln else M_ov_list[h].copy()
        heads_recovered.append({
            "O": O_d,
            "V": V_list[h].copy(),
            "M_ov": M_ov_d,
            "M_ov_c": M_ov_list[h].copy() if use_fln else (rad_oracle.basis.T @ M_ov_list[h]),
            "Q": Q_h,
            "bq": bq_h,
            "K": K_h,
            "bk": bk_h,
        })

    heads_pre_step2d = None
    if return_pre_step2d:
        heads_pre_step2d = [{k: v.copy() for k, v in hh.items()} for hh in heads_recovered]

    # --- Step 2D: Zero-Extra-Query Zero-Difference OV Linear Refit on Lag-1 Antipodal Pairs ---
    # Eliminates the O(t_ov^2) central-difference bias in M_ov completely using the already-queried
    # exact zero-difference responses g_0([+/-x, y])_last - g_0([y]) = sum_h p_h^+/- M_ov_h (+/-x - y)!
    X1_all, Y1_all = d1["X"], d1["Y"]
    R0_f = rope_mat_fp64(r, angles, 0)
    R1_f = rope_mat_fp64(r, angles, 1)
    inv_sr_f = 1.0 / math.sqrt(r)
    P_pred_p = np.empty((N_1, H), dtype=np.float64)
    P_pred_m = np.empty((N_1, H), dtype=np.float64)
    for h_i, hh in enumerate(heads_recovered):
        Q, K, bq, bk = hh["Q"], hh["K"], hh["bq"], hh["bk"]
        qy = Y1_all @ Q.T + bq[None, :]
        ky = Y1_all @ K.T + bk[None, :]
        kxp = X1_all @ K.T + bk[None, :]
        kxm = (-X1_all) @ K.T + bk[None, :]
        s0 = inv_sr_f * np.sum((qy @ R0_f) * ky, axis=1)
        qyR1 = qy @ R1_f
        sp1 = inv_sr_f * np.sum(qyR1 * kxp, axis=1)
        sm1 = inv_sr_f * np.sum(qyR1 * kxm, axis=1)
        P_pred_p[:, h_i] = 1.0 / (1.0 + np.exp(-np.clip(sp1 - s0, -50.0, 50.0)))
        P_pred_m[:, h_i] = 1.0 / (1.0 + np.exp(-np.clip(sm1 - s0, -50.0, 50.0)))

    dx_p1 = X1_all - Y1_all
    dx_m1 = -X1_all - Y1_all
    # Design matrix A_ov of shape (2 * N_1, H * p)
    A_ov_p = (P_pred_p[:, :, None] * dx_p1[:, None, :]).reshape(N_1, H * p)
    A_ov_m = (P_pred_m[:, :, None] * dx_m1[:, None, :]).reshape(N_1, H * p)
    A_ov_all = np.vstack([A_ov_p, A_ov_m])                       # (2 * N_1, H * p)
    Y_ov_obs = np.vstack([d1["diff_p"], d1["diff_m"]])           # (2 * N_1, d_out)

    # Precompute QR / pseudoinverse of A_ov_all once (~0.04 s)
    Qa_ov, Ra_ov = np.linalg.qr(A_ov_all, mode="reduced")
    if not use_fln:
        M_refit_flat = np.linalg.solve(Ra_ov, Qa_ov.T @ Y_ov_obs)  # (H * p, d)
        M_refit = M_refit_flat.T.reshape(d, H, p).transpose(1, 0, 2)  # (H, d, p)
    else:
        # Contractive radial imputation (rate 1/p ~= 1/39 per iter; 6 iters -> < 1e-9!)
        Y_rep2 = np.vstack([Y1_all, Y1_all])                     # (2 * N_1, p)
        M_cur = np.stack([hh["M_ov_c"] for hh in heads_recovered], axis=0)  # (H, p, p)
        for _imp in range(6):
            M_flat_cur = M_cur.transpose(0, 2, 1).reshape(H * p, p)  # (H * p, p_out)
            pred_full = A_ov_all @ M_flat_cur                        # (2 * N_1, p_out)
            rad = (np.sum(Y_rep2 * pred_full, axis=1, keepdims=True) / d) * Y_rep2
            Y_aug_obs = Y_ov_obs + rad
            M_flat_new = np.linalg.solve(Ra_ov, Qa_ov.T @ Y_aug_obs)
            M_cur = M_flat_new.reshape(H, p, p).transpose(0, 2, 1)   # (H, p_out, p_in)
        M_refit = M_cur

    for h_i in range(H):
        Uh, sh, Vth = np.linalg.svd(M_refit[h_i], full_matrices=False)
        sq = np.sqrt(np.maximum(sh[:r], 1e-14))
        Oh_r = Uh[:, :r] * sq[None, :]
        Vh_r = sq[:, None] * Vth[:r, :]
        Mh_r = Oh_r @ Vh_r
        if use_fln:
            heads_recovered[h_i]["O"] = rad_oracle.basis @ Oh_r
            heads_recovered[h_i]["V"] = Vh_r
            heads_recovered[h_i]["M_ov_c"] = Mh_r
            heads_recovered[h_i]["M_ov"] = rad_oracle.basis @ Mh_r
        else:
            heads_recovered[h_i]["O"] = Oh_r
            heads_recovered[h_i]["V"] = Vh_r
            heads_recovered[h_i]["M_ov"] = Mh_r
            heads_recovered[h_i]["M_ov_c"] = rad_oracle.basis.T @ Mh_r

    info = {
        "dy": dy,
        "K_ov": K_ov,
        "N_y": N_y,
        "lrov_sv_gap": sv_gap_ov,
        "min_rank_r_energy": float(min(hit_energies)),
        "cond_Py2": cond_Py2,
        "s_star": s_star,
        "s_star_spectral_gap": gap_s,
        "N_1": N_1,
        "N_1_kept": d1["kept_pairs"],
        "N_s": N_s,
        "N_s_kept": ds["kept_pairs"],
        "max_als_rel": float(max(als_rels)),
        "max_T_rel": float(max(t_rels)),
        "max_eig_err": float(max(eig_errs)),
        "max_qk_polish_rms": float(max(qk_pol_rms)),
        "stage2_raw_calls": rad_oracle.oracle.calls - calls_start,
    }
    if return_pre_step2d:
        info["heads_pre_step2d"] = heads_pre_step2d
    return heads_recovered, info
