"""
Core Methodological Primitives for Native IEEE-754 FP32 Parameter Extraction of Qwen2.5 (1C):

1. Stage 1 FP32 Primitive:
   - Saturation-free antipodal orthogonal-frame readout of W_tilde_head (sub-ULP ~7e-8 in FP32)
   - Logit-differenced moderate-tau WLS/Richardson carrier projection for Phi_{0,perp}
   - Carrier-canceling 4-corner 2nd-order mixed difference (carrier W_tilde_head * x cancels
     IDENTICALLY across the 4 corners; exact rho^2 = 1 + 2t^2/d geometric compensation)

2. Stage 3 FP32 Core Innovation — 2nd-Order Hessian BTD-2:
   - Reduces overcomplete SwiGLU Rank-(2,2,1) BTD-2 from 3rd/4th-order FD to 2nd-order Hessian
   - Multi-eta stacked SVD + projective RP^1 chordal-gap Generalized Schur (ordqz) splitting
     (diagonalizable 2x2 scalar blocks, zero Jordan sqrt(eps) sensitivity, zero single-eta blind spots)
   - Multi-bipartition double-root vertex rank-1 gate extraction + alternating off-diagonal polish
   - Zero-extra-query uncontaminated B_{s,j} = c_j * phi'(<g_j, u0^(s)>) extraction:
       * Single-layer subspace lifting k -> d with ZERO extra queries!
       * Multi-layer full-d D_pool lifting + B_b signed gate recovery with ZERO extra queries!
   - Macroscopic-step phi' Gauss-Newton lifting (maximal sensitivity phi''(0)=0.5, no z=0 blind spot)
   - Zero-FD macroscopic spherical odd/even parity recovery of U_pool, exact signs s_j, M_tot_attn, b_tot.

STRICT ZERO-LEAKAGE: No function in this module ever accesses any ground-truth model weights.
STRICT PRECISION BOUND: Offline solver uses standard IEEE-754 FP64 only (no mpmath/MPFR/float128).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import ordqz
from scipy.optimize import minimize

from qwen25_fp32_model import BlackBoxLogitsOracle, BlackBoxSingleLayerFFNOracle


def silu_fp64(z: np.ndarray) -> np.ndarray:
    pos = z >= 0.0
    out = np.empty_like(z, dtype=np.float64)
    out[pos] = z[pos] / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = z[~pos] * (ez / (1.0 + ez))
    return out


def silu_derivs_fp64(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (phi, phi', phi'', phi''') in FP64."""
    pos = z >= 0.0
    s = np.empty_like(z, dtype=np.float64)
    s[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    s[~pos] = ez / (1.0 + ez)
    sp = s * (1.0 - s)
    spp = sp * (1.0 - 2.0 * s)
    sppp = sp * (1.0 - 6.0 * s + 6.0 * s * s)
    f0 = z * s
    f1 = s + z * sp
    f2 = 2.0 * sp + z * spp
    f3 = 3.0 * spp + z * sppp
    return f0, f1, f2, f3


def sym2_pairs(k: int, include_diag: bool = True) -> List[Tuple[int, int]]:
    if include_diag:
        return [(i, j) for i in range(k) for j in range(i, k)]
    return [(i, j) for i in range(k) for j in range(i + 1, k)]


# ======================================================================================
# Stage 1 FP32 Primitive: Saturation-Free Head Readout & Moderate-Tau Observer
# ======================================================================================
def extract_stage1_head_fp32(
    oracle: BlackBoxLogitsOracle,
    n_orth_frames: int = 4,
    tau_head: float = 1e7,
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Recover fused output head W_tilde_head = W_head * diag(gamma_final) from native FP32 logits
    using antipodal averaging across `n_orth_frames` random orthogonal bases at tau_head=1e7.
    Returns (W_tilde_head, Q_H, R_H) where W_tilde_head = Q_H @ R_H (thin QR).
    """
    d = oracle.cfg.d
    V = oracle.cfg.vocab_size
    sqrt_d = np.sqrt(float(d))
    rng = np.random.default_rng(seed)

    W_acc = np.zeros((V, d), dtype=np.float64)
    for _ in range(n_orth_frames):
        Q_f, _ = np.linalg.qr(rng.standard_normal((d, d)))
        X_f = Q_f.T * sqrt_d  # (d, d), each row has RMS = 1 (norm sqrt(d))
        Yp = oracle.query_batch((X_f * tau_head).astype(np.float32)).astype(np.float64).T
        Ym = oracle.query_batch((-X_f * tau_head).astype(np.float32)).astype(np.float64).T
        W_acc += (0.5 * (Yp - Ym) / sqrt_d) @ Q_f.T
    W_rec = W_acc / float(n_orth_frames)
    Q_H, R_H = np.linalg.qr(W_rec, mode="reduced")
    return W_rec, Q_H, R_H


def eval_phi0_perp_batch_fp32(
    oracle: BlackBoxLogitsOracle,
    Q_H: np.ndarray,
    R_H: np.ndarray,
    X_dirs: np.ndarray,
    taus: Tuple[float, ...] = (10.0, 20.0, 40.0),
    tau_inf: float = 1e7,
) -> np.ndarray:
    """
    Evaluate P_{x^perp} Phi_0(unit_rms(x)) for a batch of directions X_dirs (B, d)
    using logit-space differencing against Y(tau_inf * x_u) and moderate-tau Richardson.
    """
    d = oracle.cfg.d
    X_u = X_dirs / np.sqrt(np.mean(X_dirs * X_dirs, axis=1, keepdims=True))
    Y_inf = oracle.query_batch((X_u * tau_inf).astype(np.float32)).astype(np.float64)
    inv_t = np.array([1.0 / t for t in taus], dtype=np.float64)
    w_r = np.linalg.inv(np.vander(inv_t, N=len(taus), increasing=True))[0]
    acc = np.zeros_like(X_u)
    for idx, tau in enumerate(taus):
        Yt = oracle.query_batch((X_u * tau).astype(np.float32)).astype(np.float64)
        dh = np.linalg.solve(R_H, Q_H.T @ (Yt - Y_inf).T).T * tau
        acc += w_r[idx] * dh
    # Explicitly project orthogonally to X_u to clean any radial roundoff residual
    dots = np.sum(acc * X_u, axis=1, keepdims=True) / float(d)
    return acc - dots * X_u


# ======================================================================================
# Core Algebraic Engine: Projective RP^1 Generalized QZ 2D-Block Splitting
# ======================================================================================
def split_2d_invariant_subspaces_qz(
    A_list: List[np.ndarray],
    Q_cur: np.ndarray,
    Z_cur: np.ndarray,
    rng: np.random.Generator,
    n_trials: int = 24,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Recursively partition a 2m-dimensional pencil family A_r = L_t * diag(d_r kron I_2) * R_t^T
    into m exact 2D left/right deflating subspaces (Q_j, Z_j) using Generalized Schur (ordqz)
    with projective RP^1 chordal-angle gap maximization (zero matrix inversion, zero beta=0 blowup).
    """
    s = Q_cur.shape[1]
    if s == 2:
        return [(Q_cur, Z_cur)]
    k1 = len(A_list)
    best_score = -1.0
    best_cfg = None

    # Adaptive trial count: fewer trials needed at large s (many neurons give wide RP^1 gaps quickly)
    trials = 10 if s > 64 else (16 if s > 16 else max(n_trials, 32))
    for tr_i in range(trials):
        if tr_i < k1 and k1 >= 2:
            c1 = np.zeros(k1); c1[tr_i] = 1.0
            c2 = np.zeros(k1); c2[(tr_i + 1) % k1] = 1.0
        else:
            c1 = rng.standard_normal(k1); c1 /= np.linalg.norm(c1)
            c2 = rng.standard_normal(k1)
            c2 -= np.dot(c2, c1) * c1
            n2 = np.linalg.norm(c2)
            if n2 < 1e-12:
                continue
            c2 /= n2

        A_op = sum(c1[r] * A_list[r] for r in range(k1))
        B_op = sum(c2[r] * A_list[r] for r in range(k1))
        Al = Q_cur.T @ A_op @ Z_cur
        Bl = Q_cur.T @ B_op @ Z_cur

        try:
            _, _, alpha, beta, _, _ = ordqz(Al, Bl, sort="lhp")
        except Exception:
            continue

        # Group complex conjugate pairs into atomic size-2 units; map to RP^1 angle in [0, pi)
        atoms: List[Tuple[float, int]] = []
        used = [False] * s
        for i in range(s):
            if used[i]:
                continue
            scale_ab = abs(alpha[i]) + abs(beta[i]) + 1e-15
            if abs(alpha[i].imag) > 1e-9 * scale_ab or abs(beta[i].imag) > 1e-9 * scale_ab:
                cands = [jj for jj in range(i + 1, s) if not used[jj]]
                if not cands:
                    used[i] = True
                    re_num = float((alpha[i] * np.conj(beta[i])).real)
                    den = float(abs(beta[i]) ** 2)
                    th = float(np.arctan2(re_num, den) % np.pi) if den > 1e-28 * scale_ab ** 2 else 0.5 * np.pi
                    atoms.append((th, 1))
                    continue
                j = min(
                    cands,
                    key=lambda jj: abs(alpha[jj] * np.conj(beta[i]) - np.conj(alpha[i]) * beta[jj])
                    / (abs(alpha[jj]) * abs(beta[i]) + abs(alpha[i]) * abs(beta[jj]) + 1e-15),
                )
                used[i] = used[j] = True
                re_num = float((alpha[i] * np.conj(beta[i])).real)
                den = float(abs(beta[i]) ** 2)
                th = float(np.arctan2(re_num, den) % np.pi) if den > 1e-28 * scale_ab ** 2 else 0.5 * np.pi
                atoms.append((th, 2))
            else:
                used[i] = True
                th = float(np.arctan2(alpha[i].real, beta[i].real) % np.pi)
                atoms.append((th, 1))

        atoms.sort(key=lambda x: x[0])
        n_at = len(atoms)
        if n_at < 2:
            continue
        gaps = [(atoms[(i + 1) % n_at][0] - atoms[i][0]) % np.pi for i in range(n_at)]
        # Also allow picking any top-2 largest gaps as cut0 (handles rare wraparound odd-count cases)
        g_order = np.argsort(gaps)[::-1]
        for g0 in g_order[: min(3, n_at)]:
            gap0 = gaps[g0]
            if gap0 <= best_score:
                break
            order = [(g0 + 1 + t) % n_at for t in range(n_at)]
            cum = 0
            for pos in range(n_at - 1):
                idx_a = order[pos]
                cum += atoms[idx_a][1]
                if cum % 2 == 0 and 2 <= cum <= s - 2:
                    gap1 = gaps[idx_a]
                    score = min(gap0, gap1)
                    if score > best_score:
                        best_score = score
                        th_lo = (atoms[g0][0] + 0.5 * gap0) % np.pi
                        th_hi = (atoms[idx_a][0] + 0.5 * gap1) % np.pi
                        best_cfg = (Al, Bl, th_lo, th_hi, cum)

    if best_cfg is None or best_score <= 1e-9:
        raise RuntimeError(f"Generalized QZ split failed at dim s={s}, best_score={best_score:.3e}")

    Al, Bl, th_lo, th_hi, left_dim = best_cfg

    def in_arc(alpha_v: np.ndarray, beta_v: np.ndarray) -> np.ndarray:
        re_num = (alpha_v * np.conj(beta_v)).real
        den = np.abs(beta_v) ** 2
        scale2 = np.abs(alpha_v) ** 2 + den + 1e-30
        th = np.where(den > 1e-28 * scale2, np.arctan2(re_num, den) % np.pi, 0.5 * np.pi)
        if th_lo < th_hi:
            return (th >= th_lo) & (th <= th_hi)
        return (th >= th_lo) | (th <= th_hi)

    _, _, a1, b1, Q1, Z1 = ordqz(Al, Bl, sort=in_arc)
    _, _, a2, b2, Q2, Z2 = ordqz(Al, Bl, sort=lambda a, b: ~in_arc(a, b))
    c1_cnt = int(np.sum(in_arc(a1, b1)))
    c2_cnt = int(np.sum(~in_arc(a2, b2)))
    if c1_cnt != left_dim or c2_cnt != s - left_dim:
        raise RuntimeError(f"QZ count mismatch at s={s}: got ({c1_cnt}, {c2_cnt}), expected ({left_dim}, {s - left_dim})")

    Ql = Q_cur @ Q1[:, :left_dim]
    Zl = Z_cur @ Z1[:, :left_dim]
    Qr = Q_cur @ Q2[:, : (s - left_dim)]
    Zr = Z_cur @ Z2[:, : (s - left_dim)]
    return (
        split_2d_invariant_subspaces_qz(A_list, Ql, Zl, rng, n_trials=n_trials)
        + split_2d_invariant_subspaces_qz(A_list, Qr, Zr, rng, n_trials=n_trials)
    )


def decompose_hessian_btd2_whitened_qz_ml_als(
    H_cent: np.ndarray,
    m_neurons: int,
    rng: np.random.Generator,
    n_als_iters: int = 35,
    qz_proj_dim: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Two-stage Maximum-Likelihood Rank-(2,2,1) BTD-2 Decomposition of centered 3-way Hessian tensor
    H_cent of shape (S_bp, P, k_out):

      Stage I  (Bilateral Whitened Projective RP^1 QZ):
        1. Extract orthonormal 2m-dim bases (U2m, Sc) and (V2m, Sr) from multi-eta stacked SVDs
           (zero single-eta blind spots).
        2. Form bilaterally whitened reduced slices A_w[r] = Sc^{-1} (U2m^T H_cent[:,:,r] V2m) Sr^{-1},
           collapsing factor condition numbers from O(1e3) to O(1).
        3. Split into m exact 2D blocks via projective RP^1 Generalized Schur (ordqz).

      Stage II (Unwhitened Maximum-Likelihood BTD-(2,2,1) ALS Polish, zero extra queries):
        Unwhiten back into the exact orthonormal compressed tensor A_raw[o] = U2m^T H_cent[:,:,o] V2m
        (whose Frobenius norm equals the exact unweighted Frobenius norm of H_cent, i.e., Gauss-Markov
        MLE under isotropic FP32 noise!) and run `n_als_iters` closed-form block-ALS iterations across
        ALL k_out slices simultaneously.

    Returns:
      - R_subspaces: (P, 2*m) full right-factor 2D blocks (cols 2j:2j+2 span S_j in R^P)
      - D_out_bar:   (m, k_out) unit output directions in R^{k_out}
      - Q_left_full: (S_bp, 2*m) full left-factor 2D blocks
      - info:        diagnostics dict (sv_row_gap, sv_col_gap, cond_Q_white, als_rel_loss_before/after)
    """
    S_bp, P, k_out = H_cent.shape
    r2 = 2 * m_neurons

    U_col, S_col, _ = np.linalg.svd(H_cent.reshape(S_bp, P * k_out), full_matrices=False)
    _, S_row, Vt_row = np.linalg.svd(H_cent.transpose(2, 0, 1).reshape(k_out * S_bp, P), full_matrices=False)
    sv_col_gap = float(S_col[r2 - 1] / max(S_col[r2], 1e-30))
    sv_row_gap = float(S_row[r2 - 1] / max(S_row[r2], 1e-30))

    U2m, Sc = U_col[:, :r2], S_col[:r2]
    V2m, Sr = Vt_row[:r2, :].T, S_row[:r2]

    # Exact unweighted reduced tensor A_raw (k_out, 2m, 2m)
    A_raw = np.empty((k_out, r2, r2), dtype=np.float64)
    for o in range(k_out):
        A_raw[o] = U2m.T @ H_cent[:, :, o] @ V2m

    # Bilaterally whitened slices for Stage I QZ splitting
    inv_ScSr = 1.0 / (Sc[:, None] * Sr[None, :])
    k_proj = min(k_out, qz_proj_dim)
    if k_proj == k_out:
        A_white_qz = [A_raw[o] * inv_ScSr for o in range(k_out)]
    else:
        Q_eta, _ = np.linalg.qr(rng.standard_normal((k_out, k_proj)))
        A_white_qz = [np.tensordot(Q_eta[:, r], A_raw, axes=([0], [0])) * inv_ScSr for r in range(k_proj)]

    leaves = split_2d_invariant_subspaces_qz(A_white_qz, np.eye(r2), np.eye(r2), rng)
    Q_w = np.hstack([q for q, _ in leaves])
    Z_w = np.hstack([z for _, z in leaves])
    cond_Qw = float(np.linalg.cond(Q_w))
    cond_Zw = float(np.linalg.cond(Z_w))
    Q_w_inv = np.linalg.inv(Q_w)
    R_w = np.linalg.inv(Z_w).T

    # Extract initial D_mat (m, k_out) and absorb 2x2 core K_j into Q_w (in whitened space)
    D_mat = np.empty((m_neurons, k_out), dtype=np.float64)
    for j in range(m_neurons):
        blks = np.empty((k_out, 4), dtype=np.float64)
        for o in range(k_out):
            A_wo = A_raw[o] * inv_ScSr
            blks[o] = (Q_w_inv[2 * j : 2 * j + 2, :] @ A_wo @ Z_w[:, 2 * j : 2 * j + 2]).ravel()
        u_d, s_d, vt_d = np.linalg.svd(blks, full_matrices=False)
        D_mat[j] = u_d[:, 0] * s_d[0]
        Q_w[:, 2 * j : 2 * j + 2] = Q_w[:, 2 * j : 2 * j + 2] @ vt_d[0].reshape(2, 2)

    # Unwhiten factors back into the exact orthonormal MLE compressed space A_raw!
    Q_all = Sc[:, None] * Q_w
    R_all = Sr[:, None] * R_w
    norm_A_raw = float(np.linalg.norm(A_raw))

    def eval_rel_loss(Q: np.ndarray, R: np.ndarray, D: np.ndarray) -> float:
        tot = 0.0
        for o in range(k_out):
            lam = np.repeat(D[:, o], 2)
            diff = A_raw[o] - (Q * lam[None, :]) @ R.T
            tot += float(np.sum(diff * diff))
        return float(np.sqrt(tot) / max(norm_A_raw, 1e-30))

    # Balance blocks before measuring initial MLE loss
    for j in range(m_neurons):
        qr_r, rr_r = np.linalg.qr(R_all[:, 2 * j : 2 * j + 2])
        R_all[:, 2 * j : 2 * j + 2] = qr_r
        Q_all[:, 2 * j : 2 * j + 2] = Q_all[:, 2 * j : 2 * j + 2] @ rr_r.T
        nq = float(np.linalg.norm(Q_all[:, 2 * j : 2 * j + 2], "fro"))
        if nq > 1e-30:
            Q_all[:, 2 * j : 2 * j + 2] /= nq
            D_mat[j] *= nq

    loss_before = eval_rel_loss(Q_all, R_all, D_mat)

    # Stage II: Unwhitened Gauss-Markov MLE BTD-(2,2,1) ALS Polish across ALL k_out slices!
    # Tiny ridge 1e-12 guards against numerical near-singularity without biasing convergence
    eye_r2 = np.eye(r2, dtype=np.float64)
    eye_m = np.eye(m_neurons, dtype=np.float64)
    for _ in range(n_als_iters):
        # 1. Update Q_all given (R_all, D_mat)
        RtR = R_all.T @ R_all
        G_Q = np.zeros((r2, r2), dtype=np.float64)
        RHS_Q = np.zeros((r2, r2), dtype=np.float64)
        for o in range(k_out):
            lam = np.repeat(D_mat[:, o], 2)
            G_Q += (lam[:, None] * RtR) * lam[None, :]
            RHS_Q += (A_raw[o] @ R_all) * lam[None, :]
        G_Q += (1e-12 * np.trace(G_Q) / r2) * eye_r2
        Q_all = np.linalg.solve(G_Q.T, RHS_Q.T).T

        # 2. Update R_all given (Q_all, D_mat)
        QtQ = Q_all.T @ Q_all
        G_R = np.zeros((r2, r2), dtype=np.float64)
        RHS_R = np.zeros((r2, r2), dtype=np.float64)
        for o in range(k_out):
            lam = np.repeat(D_mat[:, o], 2)
            G_R += (lam[:, None] * QtQ) * lam[None, :]
            RHS_R += (A_raw[o].T @ Q_all) * lam[None, :]
        G_R += (1e-12 * np.trace(G_R) / r2) * eye_r2
        R_all = np.linalg.solve(G_R.T, RHS_R.T).T

        # 3. Block-orthonormalize R_j, normalize Q_j, and solve exact m x m Gram system for D_mat
        for j in range(m_neurons):
            qr_r, rr_r = np.linalg.qr(R_all[:, 2 * j : 2 * j + 2])
            R_all[:, 2 * j : 2 * j + 2] = qr_r
            Q_all[:, 2 * j : 2 * j + 2] = Q_all[:, 2 * j : 2 * j + 2] @ rr_r.T
            nq = float(np.linalg.norm(Q_all[:, 2 * j : 2 * j + 2], "fro"))
            if nq > 1e-30:
                Q_all[:, 2 * j : 2 * j + 2] /= nq
                D_mat[j] *= nq

        QtQ = Q_all.T @ Q_all
        RtR = R_all.T @ R_all
        Gram_D = (QtQ * RtR).reshape(m_neurons, 2, m_neurons, 2).sum(axis=(1, 3))
        Gram_D += (1e-12 * np.trace(Gram_D) / m_neurons) * eye_m
        RHS_D = np.empty((m_neurons, k_out), dtype=np.float64)
        for o in range(k_out):
            # Tr(Q_j^T A_raw[o] R_j) = sum(Q_j * (A_raw[o] @ R_j))
            AR = A_raw[o] @ R_all
            RHS_D[:, o] = np.sum(Q_all * AR, axis=0).reshape(m_neurons, 2).sum(axis=1)
        D_mat = np.linalg.solve(Gram_D, RHS_D)

    loss_after = eval_rel_loss(Q_all, R_all, D_mat)
    D_out_bar = D_mat / np.maximum(np.linalg.norm(D_mat, axis=1, keepdims=True), 1e-30)
    R_subspaces = V2m @ R_all
    Q_left_full = U2m @ Q_all
    info = {
        "sv_row_gap": sv_row_gap,
        "sv_col_gap": sv_col_gap,
        "cond_Q_white": cond_Qw,
        "cond_Z_white": cond_Zw,
        "als_mle_rel_loss_before": loss_before,
        "als_mle_rel_loss_after": loss_after,
    }
    return R_subspaces, D_out_bar, Q_left_full, info


# ======================================================================================
# Rank-1 Gate Extraction from 2D Subspaces (Full Sym^2 and Strictly Off-Diagonal Sym^2)
# ======================================================================================
def extract_rank1_gate_full_sym2(
    e1: np.ndarray, e2: np.ndarray, k: int, pairs: List[Tuple[int, int]]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given basis (e1, e2) of S_j = span{g g^T, g u^T + u g^T} in full Sym^2(R^k):
    Restrict to common 2D range Q2, use exact double-root vertex t* = -c1/(2c2) of det(A + t B)=0.
    Returns orthonormal (g_bar, u_perp_bar) in R^k.
    """
    E1 = np.zeros((k, k), dtype=np.float64)
    E2 = np.zeros((k, k), dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        E1[i, j] = E1[j, i] = e1[idx]
        E2[i, j] = E2[j, i] = e2[idx]
    U_sp, _, _ = np.linalg.svd(np.hstack([E1, E2]), full_matrices=False)
    Q2 = U_sp[:, :2]
    A = Q2.T @ E1 @ Q2
    B = Q2.T @ E2 @ Q2
    c2 = B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0]
    c1 = A[0, 0] * B[1, 1] + A[1, 1] * B[0, 0] - 2.0 * A[0, 1] * B[0, 1]
    c0 = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(c2) >= abs(c0):
        t_star = -c1 / (2.0 * c2)
        M_2 = A + t_star * B
    else:
        s_star = -c1 / (2.0 * c0)
        M_2 = s_star * A + B
    evals, evecs = np.linalg.eigh(M_2)
    idx_max = int(np.argmax(np.abs(evals)))
    g_bar = Q2 @ evecs[:, idx_max]
    g_bar /= np.linalg.norm(g_bar)
    u_perp = Q2 @ evecs[:, 1 - idx_max]
    u_perp -= np.dot(u_perp, g_bar) * g_bar
    u_perp /= np.linalg.norm(u_perp)
    return g_bar, u_perp


def extract_rank1_gate_offdiag_robust(
    e1: np.ndarray,
    e2: np.ndarray,
    k: int,
    pairs: List[Tuple[int, int]],
    rng: np.random.Generator,
    n_bipartitions: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Noise-robust rank-1 gate extraction from a 2D subspace of strictly off-diagonal Sym^2(R^k).
    1. Evaluates `n_bipartitions` balanced random bipartitions (A, B) of {0..k-1} and selects
       the angle theta* minimizing sum of normalized squared determinants across ALL bipartitions
       (preventing any single unlucky coordinate split under FP32 noise!).
    2. Polishes g_bar via 12 iterations of alternating rank-1 off-diagonal matrix completion
       using ALL k*(k-1)/2 off-diagonal entries simultaneously.
    3. Solves u_perp_bar via global linear least squares on the complementary basis matrix.
    """
    E1 = np.zeros((k, k), dtype=np.float64)
    E2 = np.zeros((k, k), dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        E1[i, j] = E1[j, i] = e1[idx]
        E2[i, j] = E2[j, i] = e2[idx]
    # Orthonormalize E1, E2 in Frobenius norm for balanced parameterization cos(th)*E1 + sin(th)*E2
    n1 = np.linalg.norm(E1, "fro")
    E1 = E1 / max(n1, 1e-30)
    E2 = E2 - np.sum(E1 * E2) * E1
    E2 = E2 / max(np.linalg.norm(E2, "fro"), 1e-30)

    h = k // 2
    bips = []
    # Include canonical split + random balanced bipartitions
    perm0 = np.arange(k)
    bips.append((perm0[:h], perm0[h:]))
    for _ in range(n_bipartitions - 1):
        pm = rng.permutation(k)
        bips.append((pm[:h], pm[h:]))

    # For each bipartition, project B1, B2 to common 2D (U2, V2) and collect quadratic det(cos*A + sin*B)
    # = c20 cos^2 + c11 cos sin + c02 sin^2
    # Exact rank-1 angle th* makes det == 0 for ALL bipartitions simultaneously (double root!).
    # Evaluate weighted sum of sigma_2(cos*B1 + sin*B2)^2 over a coarse grid + golden refinement, OR
    # directly use the exact double-root vertex on the best-conditioned bipartition + refine over all!
    quad_AB = []
    for idxA, idxB in bips:
        B1 = E1[np.ix_(idxA, idxB)]
        B2 = E2[np.ix_(idxA, idxB)]
        Ul, _, _ = np.linalg.svd(np.hstack([B1, B2]), full_matrices=False)
        _, _, Vrt = np.linalg.svd(np.vstack([B1, B2]), full_matrices=False)
        A = Ul[:, :2].T @ B1 @ Vrt[:2, :].T
        B = Ul[:, :2].T @ B2 @ Vrt[:2, :].T
        quad_AB.append((A, B))

    # Minimize sum_p (det(cos*A_p + sin*B_p))^2? Wait: det is a double-root -> near th*, det ~ (th - th*)^2,
    # whereas sigma_2(cos*A_p + sin*B_p)^2 is quadratic ~ (th - th*)^2 (sharper and exact!).
    # Wait: on 2x2 matrices M(th), sigma_2(M)^2 = (||M||_F^2 - sqrt(||M||_F^4 - 4 det(M)^2)) / 2!
    # Minimize f(th) = sum_p |det(M_p(th))| / ||M_p(th)||_F^2 -> sharp V-shape at exact double root!
    # Even better: check the exact vertex of the sum of squared norms of the 2nd singular value:
    # Let's evaluate sum_p sigma_2(cos*A_p + sin*B_p)^2 on 180 angles in [0, pi) and refine via Brent!
    ths = np.linspace(0.0, np.pi, 180, endpoint=False)
    cs, ss = np.cos(ths), np.sin(ths)
    scores = np.zeros_like(ths)
    for A, B in quad_AB:
        M = cs[:, None, None] * A[None, :, :] + ss[:, None, None] * B[None, :, :]
        frob2 = np.sum(M * M, axis=(1, 2))
        det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
        disc = np.maximum(frob2 * frob2 - 4.0 * det * det, 0.0)
        sig2_sq = 0.5 * (frob2 - np.sqrt(disc))
        scores += sig2_sq / np.maximum(frob2, 1e-30)

    th_init = float(ths[int(np.argmin(scores))])

    def obj_th(th_arr):
        th = float(th_arr[0])
        c, s = np.cos(th), np.sin(th)
        tot = 0.0
        for A, B in quad_AB:
            M = c * A + s * B
            frob2 = float(np.sum(M * M))
            det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
            disc = max(frob2 * frob2 - 4.0 * det * det, 0.0)
            tot += 0.5 * (frob2 - np.sqrt(disc)) / max(frob2, 1e-30)
        return tot

    res = minimize(obj_th, np.array([th_init]), method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-16, "maxiter": 200})
    th_star = float(res.x[0])
    M_off = np.cos(th_star) * E1 + np.sin(th_star) * E2
    M_other = -np.sin(th_star) * E1 + np.cos(th_star) * E2

    # Initial g_bar from best-balanced bipartition of M_off
    best_bip = max(bips, key=lambda ab: float(np.linalg.norm(M_off[np.ix_(ab[0], ab[1])], "fro")))
    idxA, idxB = best_bip
    Ub, _, Vbt = np.linalg.svd(M_off[np.ix_(idxA, idxB)], full_matrices=False)
    uA, vB = Ub[:, 0], Vbt[0, :]
    maskA = ~np.eye(len(idxA), dtype=bool)
    maskB = ~np.eye(len(idxB), dtype=bool)
    uuA = np.outer(uA, uA)[maskA]
    vvB = np.outer(vB, vB)[maskB]
    cA = float(np.dot(M_off[np.ix_(idxA, idxA)][maskA], uuA) / max(np.dot(uuA, uuA), 1e-30))
    cB = float(np.dot(M_off[np.ix_(idxB, idxB)][maskB], vvB) / max(np.dot(vvB, vvB), 1e-30))
    sgn_al = 1.0 if (cA + cB) >= 0.0 else -1.0
    g_raw = np.zeros(k, dtype=np.float64)
    g_raw[idxA] = np.sqrt(max(sgn_al * cA, 1e-30)) * uA
    g_raw[idxB] = (sgn_al * np.sqrt(max(sgn_al * cB, 1e-30))) * vB
    g_bar = g_raw / np.linalg.norm(g_raw)

    # Polish g_bar via alternating rank-1 off-diagonal completion using ALL k*(k-1)/2 entries!
    off_mask = ~np.eye(k, dtype=bool)
    for _ in range(15):
        gg_off = np.outer(g_bar, g_bar)[off_mask]
        alpha_est = float(np.dot(M_off[off_mask], gg_off) / max(np.dot(gg_off, gg_off), 1e-30))
        M_comp = M_off.copy()
        np.fill_diagonal(M_comp, alpha_est * (g_bar ** 2))
        evals, evecs = np.linalg.eigh(M_comp)
        idx_dom = int(np.argmax(np.abs(evals)))
        g_bar = evecs[:, idx_dom]
        g_bar /= np.linalg.norm(g_bar)

    # Solve u_perp_bar from M_other[i, j] = g[i] w[j] + g[j] w[i] (i < j)
    n_p = len(pairs)
    A_w = np.zeros((n_p, k), dtype=np.float64)
    b_w = np.empty(n_p, dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        A_w[idx, j] = g_bar[i]
        A_w[idx, i] = g_bar[j]
        b_w[idx] = M_other[i, j]
    w_sol, *_ = np.linalg.lstsq(A_w, b_w, rcond=None)
    u_perp = w_sol - np.dot(w_sol, g_bar) * g_bar
    u_perp /= np.linalg.norm(u_perp)
    return g_bar, u_perp


# ======================================================================================
# Canonical Factorization & Uncontaminated phi'(<g_j, u0>) Fitting
# ======================================================================================
def build_canonical_R_matrix(
    G_k_bar: np.ndarray,
    U_k_perp: np.ndarray,
    pairs: List[Tuple[int, int]],
) -> np.ndarray:
    """
    Build canonical right basis R_canon (P, 2*m):
      col 2*j     = vec(g_bar * g_bar^T)
      col 2*j + 1 = vec(g_bar * u_perp^T + u_perp * g_bar^T)
    In this canonical basis, the coefficient of col (2*j + 1) is PURELY c_j * phi'(<g_j, u0>)
    with ZERO leakage from phi''(z_j) * p_j!
    """
    m = G_k_bar.shape[0]
    idx_i = np.array([p[0] for p in pairs])
    idx_j = np.array([p[1] for p in pairs])
    P = len(pairs)
    R_canon = np.empty((P, 2 * m), dtype=np.float64)
    R_canon[:, 0::2] = (G_k_bar[:, idx_i] * G_k_bar[:, idx_j]).T
    R_canon[:, 1::2] = (G_k_bar[:, idx_i] * U_k_perp[:, idx_j] + U_k_perp[:, idx_i] * G_k_bar[:, idx_j]).T
    return R_canon


def fit_phi_prime_curve(
    X_pts: np.ndarray,
    y_vals: np.ndarray,
    fixed_dir: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, float]:
    """
    Fit y_vals[s] ~ c * phi'(<w, X_pts[s]>) via variable-projection BFGS!
    If `fixed_dir` (unit vector in R^b) is given? No, we support TWO modes:
      - `fixed_dir is None`: fit unconstrained vector w in R^b (initialized by exact linear regression
        since phi'(z) = 0.5 + 0.5*z + O(z^3) is monotone linear near z=0!).
      - `fixed_dir` is a basis matrix or scalar constraint: handled externally via projected coordinates!
    Returns (c_opt, w_opt, rel_fit_residual).
    """
    # Exact monotone linear-regression initialization!
    # y ~ c*(0.5 + 0.5*<w, x>) => intercept ~ 0.5*c, slope ~ 0.5*c*w => w_init ~ slope / intercept!
    S, b = X_pts.shape
    X_aug = np.column_stack([np.ones(S, dtype=np.float64), X_pts])
    coef, *_ = np.linalg.lstsq(X_aug, y_vals, rcond=None)
    c0_half = coef[0]
    slope = coef[1:]
    if abs(c0_half) > 1e-8 * np.linalg.norm(y_vals) / np.sqrt(S):
        w_init = slope / c0_half
        # Clamp extreme initial norm for safety
        wn = np.linalg.norm(w_init)
        if wn > 4.0:
            w_init = w_init * (2.0 / wn)
    else:
        w_init = slope / max(np.linalg.norm(slope), 1e-12)

    def vp_loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = X_pts @ w
        _, f1, f2, _ = silu_derivs_fp64(z)
        denom = max(float(np.dot(f1, f1)), 1e-30)
        c_opt = float(np.dot(f1, y_vals)) / denom
        res = c_opt * f1 - y_vals
        loss = 0.5 * float(np.dot(res, res))
        # Exact variable-projection envelope gradient: dL/dw = c_opt * (res * f2)^T X_pts!
        grad = (c_opt * (res * f2)) @ X_pts
        return loss, grad

    starts = [w_init, 0.5 * w_init, 1.5 * w_init, -w_init]
    best_res = None
    for st in starts:
        op = minimize(vp_loss_and_grad, st, method="BFGS", jac=True, options={"gtol": 1e-12, "maxiter": 250})
        if best_res is None or op.fun < best_res.fun:
            best_res = op
    w_opt = best_res.x
    _, f1_o, _, _ = silu_derivs_fp64(X_pts @ w_opt)
    c_opt = float(np.dot(f1_o, y_vals) / max(np.dot(f1_o, f1_o), 1e-30))
    rel_res = float(np.linalg.norm(c_opt * f1_o - y_vals) / max(np.linalg.norm(y_vals), 1e-30))
    return c_opt, w_opt, rel_res


# ======================================================================================
# Solver 1: Single-Layer Overcomplete SwiGLU (Full d OR Subspace k < d with Zero-Query Lifting!)
# ======================================================================================
def extract_single_layer_swiglu_fp32(
    oracle: BlackBoxSingleLayerFFNOracle,
    subspace_k: Optional[int] = None,
    S_bp: Optional[int] = None,
    t_radii: Tuple[float, ...] = (0.14, 0.28),
    u0_radius: float = 1.9,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Zero-leakage native-FP32 overcomplete SwiGLU extractor via 2nd-Order Hessian BTD-2.
    Supports BOTH full-space (subspace_k=None) and strict subspace sketching (subspace_k < d)
    with ZERO-EXTRA-QUERY phi' lifting from R^k -> R^d!
    Returns (W_gate_rec, W_up_rec, W_down_rec, diag).
    """
    cfg = oracle.cfg
    d, m = cfg.d, cfg.m
    k = d if subspace_k is None else subspace_k
    rng = np.random.default_rng(seed)

    if k == d:
        Pi = np.eye(d, dtype=np.float64)
        Pi_perp = np.zeros((d, 0), dtype=np.float64)
    else:
        Q_r, _ = np.linalg.qr(rng.standard_normal((d, d)))
        Pi = Q_r[:, :k]
        Pi_perp = Q_r[:, k:]

    pairs = sym2_pairs(k, include_diag=True)
    P = len(pairs)
    assert P > 2 * m, f"Need D2(k)={P} > 2*m={2*m}"
    if S_bp is None:
        S_bp = int(2 * m + max(40, int(0.25 * m)))

    idx_i = np.array([p[0] for p in pairs])
    idx_j = np.array([p[1] for p in pairs])
    V_pp = Pi[:, idx_i].T + Pi[:, idx_j].T  # (P, d)
    V_pm = Pi[:, idx_i].T - Pi[:, idx_j].T  # (P, d)

    def eval_ffn_uhat(U_hat: np.ndarray) -> np.ndarray:
        """Exact input-side closed-form RMSNorm_2 inverse -> native FP32 FFN query."""
        n2 = np.sum(U_hat * U_hat, axis=-1, keepdims=True)
        U_raw = (np.sqrt((float(d) * cfg.rms_norm_eps) / (float(d) - n2)) * U_hat).astype(np.float32)
        out = oracle.query_raw_batch(U_raw) - U_raw
        return out.astype(np.float64)

    # Sample S_bp basepoints across ALL of R^d (||u0|| = u0_radius, well below sqrt(d))
    U_bp = rng.standard_normal((S_bp, d))
    U_bp = U_bp / np.linalg.norm(U_bp, axis=1, keepdims=True) * u0_radius

    w_t = np.linalg.inv(np.vander(np.array([t * t for t in t_radii]), N=len(t_radii), increasing=True))[0]
    H_ten = np.zeros((S_bp, P, d), dtype=np.float64)
    for s_i in range(S_bp):
        u0 = U_bp[s_i]
        for ti, t_step in enumerate(t_radii):
            pts = np.vstack([
                u0[None, :] + t_step * V_pp,
                u0[None, :] - t_step * V_pp,
                u0[None, :] + t_step * V_pm,
                u0[None, :] - t_step * V_pm,
            ])
            Y = eval_ffn_uhat(pts)
            d_t = (Y[0:P] + Y[P : 2 * P] - Y[2 * P : 3 * P] - Y[3 * P : 4 * P]) / (4.0 * t_step ** 2)
            H_ten[s_i] += w_t[ti] * d_t
    q_hess = oracle.n_queries

    # Center across basepoints to remove shared 0.5*1_S mean for optimal SVD conditioning
    H_cent = H_ten - np.mean(H_ten, axis=0, keepdims=True)

    # Bilaterally Whitened Projective RP^1 QZ + Unwhitened Gauss-Markov MLE BTD-(2,2,1) ALS Polish!
    R_subspaces, D_bar, _, btd_info = decompose_hessian_btd2_whitened_qz_ml_als(
        H_cent, m_neurons=m, rng=rng, n_als_iters=35, qz_proj_dim=min(d, 10)
    )

    # Extract (G_k_bar, U_k_perp) from each polished 2D right subspace
    G_k_bar = np.empty((m, k), dtype=np.float64)
    U_k_perp = np.empty((m, k), dtype=np.float64)
    for j in range(m):
        S_sub = R_subspaces[:, 2 * j : 2 * j + 2]
        G_k_bar[j], U_k_perp[j] = extract_rank1_gate_full_sym2(S_sub[:, 0], S_sub[:, 1], k, pairs)

    # Recover UNCENTERED canonical left factors B_tilde[s, j] = c_j * phi'(<g_j, U_bp[s]>)!
    # Solve the exact joint (P * d) x (2m) Gauss-Markov normal equations using ALL d output
    # coordinates simultaneously (zero extra queries, avoids cond(R_canon) amplification!):
    R_canon = build_canonical_R_matrix(G_k_bar, U_k_perp, pairs)
    D_rep = np.repeat(D_bar, 2, axis=0)  # (2m, d)
    Gram_L = (R_canon.T @ R_canon) * (D_rep @ D_rep.T)  # (2m, 2m)
    HR_all = np.einsum("spo,pq->sqo", H_ten, R_canon)   # (S_bp, 2m, d)
    RHS_L = np.einsum("sqo,qo->sq", HR_all, D_rep)      # (S_bp, 2m)
    L_full = np.linalg.solve(Gram_L, RHS_L.T).T         # (S_bp, 2m)
    B_tilde = L_full[:, 1::2]                           # (S_bp, m)

    # ZERO-EXTRA-QUERY Gate Magnitude, Sign, AND Subspace Lifting (R^k -> R^d)!
    # Parameterize g_j = alpha_j * (Pi @ G_k_bar[j]) + Pi_perp @ beta_j
    # Only 1 + (d - k) unknowns per neuron fitted to S_bp measurements of c_j * phi'(<g_j, U_bp[s]>)!
    G_full_rec = np.empty((m, d), dtype=np.float64)
    phi_fit_res = np.empty(m, dtype=np.float64)
    U_bp_perp = U_bp @ Pi_perp  # (S_bp, d - k)
    for j in range(m):
        g_k_dir_d = Pi @ G_k_bar[j]  # unit vector in R^d
        x_proj_k = U_bp @ g_k_dir_d  # (S_bp,)
        X_feat = np.column_stack([x_proj_k, U_bp_perp])  # (S_bp, 1 + d - k)
        _, w_opt, r_fit = fit_phi_prime_curve(X_feat, B_tilde[:, j])
        G_full_rec[j] = w_opt[0] * g_k_dir_d + (Pi_perp @ w_opt[1:] if k < d else 0.0)
        phi_fit_res[j] = r_fit

    # Zero-FD Macroscopic Odd-Parity Solve for W_up (NO t=0.05, NO c3/c5 Vandermonde!!)
    S_odd = m + 32
    U_odd = rng.standard_normal((S_odd, d))
    U_odd = U_odd / np.linalg.norm(U_odd, axis=1, keepdims=True) * 1.8
    Y_odd = 0.5 * (eval_ffn_uhat(U_odd) - eval_ffn_uhat(-U_odd))
    Z_odd = U_odd @ G_full_rec.T
    Psi_odd = 0.5 * Z_odd * np.tanh(0.5 * Z_odd)  # Even in Z -> independent of gate sign!
    A_u = np.einsum("jo,sj,sr->sojr", D_bar, Psi_odd, U_odd).reshape(S_odd * d, m * d)
    W_up_rec = np.linalg.solve(A_u.T @ A_u, A_u.T @ Y_odd.reshape(-1)).reshape(m, d)
    del A_u

    # Zero-FD Even-Parity Sign Verification & Locking via Q_2(u)!
    S_ev = int(np.ceil(m / d)) + 16
    U_ev = U_odd[:S_ev]
    Y_ev = 0.5 * (eval_ffn_uhat(U_ev) + eval_ffn_uhat(-U_ev))
    GU_ev = U_ev @ G_full_rec.T
    UU_ev = U_ev @ W_up_rec.T
    A_sign = 0.5 * np.einsum("jo,sj,sj->soj", D_bar, GU_ev, UU_ev).reshape(S_ev * d, m)
    s_cont, *_ = np.linalg.lstsq(A_sign, Y_ev.reshape(-1), rcond=None)
    s_max_dev = float(np.max(np.abs(np.abs(s_cont) - 1.0)))
    signs_fix = np.where(s_cont >= 0.0, 1.0, -1.0)
    W_gate_rec = signs_fix[:, None] * G_full_rec
    W_down_rec = D_bar.T

    diag = {
        "d": d, "m": m, "subspace_k": k, "D2_k": P, "S_bp": S_bp,
        "queries_hessian": q_hess,
        "queries_lifting": 0,  # ZERO extra queries!
        "queries_total": oracle.n_queries,
        "sv_2m_row_gap": btd_info["sv_row_gap"],
        "sv_2m_col_gap": btd_info["sv_col_gap"],
        "cond_Q_white": btd_info["cond_Q_white"],
        "cond_Z_white": btd_info["cond_Z_white"],
        "als_mle_rel_loss_before": btd_info["als_mle_rel_loss_before"],
        "als_mle_rel_loss_after": btd_info["als_mle_rel_loss_after"],
        "cond_R_canon": float(np.linalg.cond(R_canon)),
        "phi_prime_fit_median_res": float(np.median(phi_fit_res)),
        "phi_prime_fit_max_res": float(np.max(phi_fit_res)),
        "phi_prime_pre_lock_sign_agreement": int(np.sum(signs_fix > 0.0)),
        "sign_cont_max_dev_from_pm1": s_max_dev,
        "audit_ops": oracle.audit_ops,
    }
    return W_gate_rec, W_up_rec, W_down_rec, diag


# ======================================================================================
# Solver 2: Multi-Layer Full-Logits Pooled SwiGLU Extractor in Native FP32
# ======================================================================================
def extract_multilayer_pooled_swiglu_fp32(
    oracle: BlackBoxLogitsOracle,
    b_dim: int = 11,
    k1: int = 9,
    S_bp: int = 420,
    taus_hess: Tuple[float, ...] = (10.0, 20.0, 40.0),
    t_radii: Tuple[float, ...] = (0.85, 1.70),
    alpha_lift: float = 0.90,
    n_als_iters: int = 120,
    do_phi0_polish: bool = True,
    n_polish_samples: int = 600,
    seed: int = 555,
) -> Tuple[dict, dict, dict]:
    """
    100% Zero-Leakage Native FP32 Full-Vocab-Logits Extractor for Stage 1 + Pooled Multi-Layer
    Overcomplete SwiGLU (M = L * m neurons) + Pooled Attention Linear Term (M_tot_attn, b_tot).
    NEVER accesses oracle._model or any Stage-2 ground truth!
    Returns (recovered_pure_alg, recovered_polished, diag).
    """
    cfg = oracle.cfg
    d, L, m = cfg.d, cfg.L, cfg.m
    M = L * m
    k = d - b_dim - k1
    sqrt_d = np.sqrt(float(d))
    rng = np.random.default_rng(seed)

    # 1. Stage 1: Sub-ULP W_tilde_head readout in native FP32
    W_tilde_head, Q_H, R_H = extract_stage1_head_fp32(oracle, n_orth_frames=4, tau_head=1e7, seed=seed + 1)
    q_s1 = oracle.n_queries

    # 2. Orthogonal split R^d = B_sub (b_dim) + V1_sub (k1) + V2_sub (k)
    pairs = sym2_pairs(k, include_diag=False)
    P = len(pairs)
    assert P > 2 * M, f"Need C(k,2)={P} > 2*M={2*M}"
    Q_dec, _ = np.linalg.qr(rng.standard_normal((d, d)))
    B_sub = Q_dec[:, :b_dim]
    V1_sub = Q_dec[:, b_dim : b_dim + k1]
    V2_sub = Q_dec[:, b_dim + k1 :]

    idx_i = np.array([p[0] for p in pairs])
    idx_j = np.array([p[1] for p in pairs])
    V_pp = V2_sub[:, idx_i].T + V2_sub[:, idx_j].T
    V_pm = V2_sub[:, idx_i].T - V2_sub[:, idx_j].T

    # Precompute full-d logit-to-h_hat projector Q_H @ R_H^{-T} -> shape (V, d)
    Proj_full = Q_H @ np.linalg.solve(R_H.T, np.eye(d, dtype=np.float64))  # (V, d)
    Proj_dec = Proj_full @ Q_dec  # (V, d) in [B_sub | V1_sub | V2_sub] coordinates!
    w_tau = np.linalg.inv(np.vander(np.array([1.0 / t for t in taus_hess]), N=len(taus_hess), increasing=True))[0]
    w_t = np.linalg.inv(np.vander(np.array([t * t for t in t_radii]), N=len(t_radii), increasing=True))[0]

    def eval_4corner_hess_dec(x0: np.ndarray, pair_subset: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Carrier-canceling 4-corner 2nd-order mixed derivative at basepoint x0 (RMS=1, norm sqrt(d)).
        Returns tensor of shape (P_sub, d) in Q_dec = [B_sub | V1_sub | V2_sub] output coordinates!
        """
        Vp = V_pp if pair_subset is None else V_pp[pair_subset]
        Vm = V_pm if pair_subset is None else V_pm[pair_subset]
        Ps = Vp.shape[0]
        H_out = np.zeros((Ps, d), dtype=np.float64)
        for ti, t_step in enumerate(t_radii):
            pts = np.vstack([
                x0[None, :] + t_step * Vp,
                x0[None, :] - t_step * Vp,
                x0[None, :] + t_step * Vm,
                x0[None, :] - t_step * Vm,
            ])
            # Exact constant norm rho = sqrt(1 + 2*t^2/d) across all 4 corners (carrier cancels identically!)
            rho = np.sqrt(1.0 + 2.0 * (t_step ** 2) / float(d))
            X_u = pts / rho
            acc = np.zeros((Ps, d), dtype=np.float64)
            for idx, tau in enumerate(taus_hess):
                Y = oracle.query_batch((X_u * tau).astype(np.float32)).astype(np.float64)
                dY = Y[0:Ps] + Y[Ps : 2 * Ps] - Y[2 * Ps : 3 * Ps] - Y[3 * Ps : 4 * Ps]
                acc += (w_tau[idx] * tau) * (dY @ Proj_dec)
            H_out += w_t[ti] * acc * (rho ** 2) / (4.0 * t_step ** 2)
        return H_out

    # Sample S_bp unit-RMS basepoints inside B_sub
    C_bp = rng.standard_normal((S_bp, b_dim))
    C_bp = C_bp / np.linalg.norm(C_bp, axis=1, keepdims=True) * sqrt_d  # ||c|| = sqrt(d)
    X_bp = C_bp @ B_sub.T  # (S_bp, d), unit RMS!

    H_full = np.empty((S_bp, P, d), dtype=np.float64)
    for s_i in range(S_bp):
        H_full[s_i] = eval_4corner_hess_dec(X_bp[s_i])
    q_hess = oracle.n_queries - q_s1

    # Slice clean V1 output coordinates (indices b_dim : b_dim + k1) -> ZERO projection contamination!
    H_v1 = H_full[:, :, b_dim : b_dim + k1]  # (S_bp, P, k1)
    H_v1_cent = H_v1 - np.mean(H_v1, axis=0, keepdims=True)

    # Bilaterally Whitened Projective RP^1 QZ + Unwhitened Gauss-Markov MLE BTD-(2,2,1) ALS Polish!
    R_subspaces, D_v1_bar, _, btd_info = decompose_hessian_btd2_whitened_qz_ml_als(
        H_v1_cent, m_neurons=M, rng=rng, n_als_iters=n_als_iters, qz_proj_dim=k1
    )

    # Extract (G_k_bar, U_k_perp) in V2_sub (dim k) using multi-bipartition off-diagonal rank-1 polish!
    G_k_bar = np.empty((M, k), dtype=np.float64)
    U_k_perp = np.empty((M, k), dtype=np.float64)
    for j in range(M):
        S_sub = R_subspaces[:, 2 * j : 2 * j + 2]
        G_k_bar[j], U_k_perp[j] = extract_rank1_gate_offdiag_robust(S_sub[:, 0], S_sub[:, 1], k, pairs, rng)

    # Canonical R_canon (P, 2M) -> recover uncontaminated L_v1 and B_tilde via EXACT joint
    # (P * k1) x (2M) Gauss-Markov normal equations (zero R_canon_pinv noise amplification!):
    R_canon = build_canonical_R_matrix(G_k_bar, U_k_perp, pairs)
    RtR_canon = R_canon.T @ R_canon                      # (2M, 2M)
    D_v1_rep = np.repeat(D_v1_bar, 2, axis=0)            # (2M, k1)
    Gram_L = RtR_canon * (D_v1_rep @ D_v1_rep.T)         # (2M, 2M)
    HR_v1 = np.einsum("spo,pq->sqo", H_v1, R_canon)      # (S_bp, 2M, k1)
    RHS_L = np.einsum("sqo,qo->sq", HR_v1, D_v1_rep)     # (S_bp, 2M)
    L_v1 = np.linalg.solve(Gram_L, RHS_L.T).T            # (S_bp, 2M)
    B_tilde = L_v1[:, 1::2]                              # (S_bp, M) = c_j * phi'(<g_j|_{B_sub}, C_bp[s]>)!

    # ZERO-EXTRA-QUERY LIFTING OF FULL d-DIM D_pool_bar!
    # (a) V1 coords: already known as D_v1_bar (M, k1)
    # (b) B_sub coords (indices 0 : b_dim): project H_B[s] onto P_{c_s^perp} FIRST so the radial
    #     product-rule term d_ij(<x, Phi_0>) * x_0 along c_s is ANNIHILATED identically, then solve
    #     the exact joint (M * b_dim) x (M * b_dim) Gauss-Markov Gram system (zero R_canon_pinv!).
    P_B_all = np.eye(b_dim)[None, :, :] - np.einsum("si,sj->sij", C_bp, C_bp) / float(d)
    H_B_clean = np.einsum("spi,sij->spj", H_full[:, :, :b_dim], P_B_all)
    LtL = L_v1.T @ L_v1                                  # (2M, 2M)
    HR_B = np.einsum("spa,pq->sqa", H_B_clean, R_canon)  # (S_bp, 2M, b_dim)
    RHS_B = np.einsum("sq,sqa->qa", L_v1, HR_B).reshape(M, 2, b_dim).sum(axis=1)  # (M, b_dim)
    G_I = (LtL * RtR_canon).reshape(M, 2, M, 2).sum(axis=(1, 3))                  # (M, M)
    C_u = C_bp / sqrt_d                                                           # (S_bp, b_dim)
    LC = (L_v1[:, :, None] * C_u[:, None, :]).reshape(S_bp, 2 * M * b_dim)
    LCtLC = (LC.T @ LC).reshape(2 * M, b_dim, 2 * M, b_dim)
    G_C = (LCtLC * RtR_canon[:, None, :, None]).reshape(M, 2, b_dim, M, 2, b_dim).sum(axis=(1, 4))
    G_B = np.einsum("nm,ab->namb", G_I, np.eye(b_dim)) - G_C
    D_B_raw = np.linalg.solve(G_B.reshape(M * b_dim, M * b_dim), RHS_B.reshape(M * b_dim)).reshape(M, b_dim)

    # (c) V2 coords (indices b_dim + k1 : d): EXACT M x M Gram-matrix least squares on clean pairs
    #     (excluding m_idx -> zero projection contamination, zero L_pinv noise amplification!)
    H_V2 = H_full[:, :, b_dim + k1 :]
    D_V2_raw = np.empty((M, k), dtype=np.float64)
    for m_idx in range(k):
        ok = np.array([p_i for p_i, (ii, jj) in enumerate(pairs) if ii != m_idx and jj != m_idx], dtype=np.int64)
        R_ok = R_canon[ok, :]
        Gram = (LtL * (R_ok.T @ R_ok)).reshape(M, 2, M, 2).sum(axis=(1, 3))
        RHS = np.sum(L_v1 * (H_V2[:, ok, m_idx] @ R_ok), axis=0).reshape(M, 2).sum(axis=1)
        D_V2_raw[:, m_idx] = np.linalg.solve(Gram, RHS)

    D_dec_raw = np.hstack([D_B_raw, D_v1_bar, D_V2_raw])  # (M, d) in Q_dec coords
    D_pool_raw = D_dec_raw @ Q_dec.T
    D_pool_bar = D_pool_raw / np.linalg.norm(D_pool_raw, axis=1, keepdims=True)

    # 3. ZERO-EXTRA-QUERY fit of (C_rec[j], G_B_rec[j]) in B_sub (dim b_dim) from B_tilde!
    C_rec = np.empty(M, dtype=np.float64)
    G_B_rec = np.empty((M, b_dim), dtype=np.float64)
    phi_fit_res = np.empty(M, dtype=np.float64)
    for j in range(M):
        c_j, g_b_j, r_j = fit_phi_prime_curve(C_bp, B_tilde[:, j])
        C_rec[j] = c_j
        G_B_rec[j] = g_b_j
        phi_fit_res[j] = r_j

    # 4. Macroscopic phi' Inversion Lifting for V1_sub (k1 coords) & V2_sub scale (5 held-out probes)
    q_before_lift = oracle.n_queries
    n_v2_probes = min(5, max(3, k - 15))
    # 3 diverse unit-RMS basepoints inside B_sub; fuse ALL 3 jointly in 1D Gauss-Newton!
    bps_3_c = np.zeros((3, b_dim), dtype=np.float64)
    bps_3_c[0, 0] = sqrt_d
    bps_3_c[1, 1] = sqrt_d
    bps_3_c[2, 2] = sqrt_d
    bps_3 = bps_3_c @ B_sub.T  # (3, d)
    Z_3 = bps_3_c @ G_B_rec.T  # (3, M)
    _, _, F2_3, _ = silu_derivs_fp64(Z_3)

    # Build compact design matrix using P_lift pairs in V2_sub (excluding first n_v2_probes axes!)
    avail_pairs = [p_i for p_i, (ii, jj) in enumerate(pairs) if ii >= n_v2_probes and jj >= n_v2_probes]
    P_lift = min(len(avail_pairs), max(55, int(np.ceil(2 * M / max(k1 - 1, 1))) + 20))
    lift_pair_idx = np.array(avail_pairs[:P_lift], dtype=np.int64)

    # Prebuild lifting design matrices D_lift_by_o (k1, P_lift, 2M)
    D_lift_by_o = np.empty((k1, P_lift, 2 * M), dtype=np.float64)
    R_lift = R_canon[lift_pair_idx, :]  # (P_lift, 2M)
    for o in range(k1):
        D_lift_by_o[o, :, 0::2] = R_lift[:, 0::2] * D_v1_bar[None, :, o]
        D_lift_by_o[o, :, 1::2] = R_lift[:, 1::2] * D_v1_bar[None, :, o]

    def eval_B_at_shifted(bp: np.ndarray, shift_vec: np.ndarray, drop_v1: Optional[int] = None) -> np.ndarray:
        """Evaluate B_tilde(unit_rms(bp + shift_vec)) = c_j * phi'(z_j) using only P_lift pairs."""
        pt = bp + shift_vec
        pt_u = pt / np.sqrt(np.mean(pt * pt))
        H_sub = eval_4corner_hess_dec(pt_u, pair_subset=lift_pair_idx)[:, b_dim : b_dim + k1]  # (P_lift, k1)
        keep_o = [o for o in range(k1) if o != drop_v1]
        A_des = D_lift_by_o[keep_o].reshape(len(keep_o) * P_lift, 2 * M)
        Y_vec = H_sub[:, keep_o].T.reshape(-1)
        th, *_ = np.linalg.lstsq(A_des, Y_vec, rcond=None)
        return th[1::2]  # (M,) = C_rec * phi'(z_j)

    inv_s_al = 1.0 / np.sqrt(1.0 + (alpha_lift ** 2) / float(d))

    def solve_gc_phi_prime_joint(yp_all: np.ndarray, ym_all: np.ndarray) -> np.ndarray:
        """Jointly invert y_{+-} across ALL 3 basepoints via 1D Gauss-Newton (max SNR, zero extra queries)."""
        w_lin = 2.0 * alpha_lift * inv_s_al * C_rec[None, :] * F2_3
        gc = np.sum(w_lin * (yp_all - ym_all), axis=0) / np.maximum(np.sum(w_lin * w_lin, axis=0), 1e-12)
        gc = np.clip(gc, -2.5, 2.5)
        for _ in range(12):
            zp = (Z_3 + alpha_lift * gc[None, :]) * inv_s_al
            zm = (Z_3 - alpha_lift * gc[None, :]) * inv_s_al
            _, f1p, f2p, _ = silu_derivs_fp64(zp)
            _, f1m, f2m, _ = silu_derivs_fp64(zm)
            rp = C_rec[None, :] * f1p - yp_all
            rm = C_rec[None, :] * f1m - ym_all
            jp = C_rec[None, :] * f2p * (alpha_lift * inv_s_al)
            jm = -C_rec[None, :] * f2m * (alpha_lift * inv_s_al)
            step = np.sum(rp * jp + rm * jm, axis=0) / np.maximum(np.sum(jp * jp + jm * jm, axis=0), 1e-30)
            gc -= np.clip(step, -0.5, 0.5)
        return gc

    def lift_dir_nl(v_dir: np.ndarray, drop_v1: Optional[int]) -> np.ndarray:
        yp_all = np.array([eval_B_at_shifted(bps_3[bi], alpha_lift * v_dir, drop_v1) for bi in range(3)])
        ym_all = np.array([eval_B_at_shifted(bps_3[bi], -alpha_lift * v_dir, drop_v1) for bi in range(3)])
        return solve_gc_phi_prime_joint(yp_all, ym_all)

    # Lift ALL k1 coordinates of V1_sub (for coord c, drop output o=c to preserve exact zero projection!)
    G_V1_rec = np.column_stack([lift_dir_nl(V1_sub[:, c], drop_v1=c) for c in range(k1)])  # (M, k1)

    # Lock exact signed scale s_v2 of G_k_bar using n_v2_probes held-out V2 axes!
    g_v2_probes = np.column_stack([lift_dir_nl(V2_sub[:, c], drop_v1=None) for c in range(n_v2_probes)])
    c_v2_p = G_k_bar[:, :n_v2_probes]
    s_v2 = np.sum(c_v2_p * g_v2_probes, axis=1) / np.maximum(np.sum(c_v2_p * c_v2_p, axis=1), 1e-12)
    G_V2_rec = s_v2[:, None] * G_k_bar  # (M, k)

    # Assemble FULL signed d-dim gate vectors G_pool_pre (M, d)!
    G_pool_pre = G_B_rec @ B_sub.T + G_V1_rec @ V1_sub.T + G_V2_rec @ V2_sub.T
    q_lift = oracle.n_queries - q_before_lift

    # 5. Zero-FD Spherical Odd & Even Parity Recovery (JOINTLY recovers U_pool + M_tot_attn + b_tot + exact signs!)
    q_before_par = oracle.n_queries
    S_odd = int(np.ceil((M * d + d * d) / (d - 1))) + 45  # ~170 random unit-RMS vectors
    X_odd = rng.standard_normal((S_odd, d))
    X_odd = X_odd / np.sqrt(np.mean(X_odd * X_odd, axis=1, keepdims=True))

    Fp = eval_phi0_perp_batch_fp32(oracle, Q_H, R_H, X_odd, taus=taus_hess)
    Fm = eval_phi0_perp_batch_fp32(oracle, Q_H, R_H, -X_odd, taus=taus_hess)
    Y_odd = 0.5 * (Fp - Fm)
    Y_even = 0.5 * (Fp + Fm)

    # Solve U_pool (M, d) AND M_tot_attn (d, d) JOINTLY from Y_odd!
    # Y_odd[s] = P_{x_s^perp} [ M_tot_attn @ x_s + sum_j D_bar[j] * Psi_odd(z_{s,j}) * <U_pool[j], x_s> ]
    # Notice: M_tot_attn is unique up to c * I_d (since P_{x^perp} (c*I_d) x == 0 identically!)
    # Wait: trace(M_tot_attn) along I_d is in the nullspace of P_{x^perp} (only 1 scalar out of d^2 = 1600!),
    # which SVD/lstsq handles cleanly (minimum-norm sets trace = 0, leaving U_pool 100% UNAFFECTED!).
    Z_odd = X_odd @ G_pool_pre.T
    Psi_odd = 0.5 * Z_odd * np.tanh(0.5 * Z_odd)
    DX = (X_odd @ D_pool_bar.T) / float(d)  # (S_odd, M)
    P_D = D_pool_bar[None, :, :] - DX[:, :, None] * X_odd[:, None, :]  # (S_odd, M, d)
    A_u_part = np.einsum("sjo,sj,sr->sojr", P_D, Psi_odd, X_odd).reshape(S_odd * d, M * d)
    # Build P_{x_s^perp} @ (M_tot x_s): P_x[s, o, a] * X_odd[s, r]
    P_x = np.eye(d)[None, :, :] - np.einsum("so,sa->soa", X_odd, X_odd) / float(d)
    A_m_part = np.einsum("soa,sr->soar", P_x, X_odd).reshape(S_odd * d, d * d)
    A_joint = np.hstack([A_u_part, A_m_part])
    del A_u_part, A_m_part
    # Tiny Tikhonov (1e-12) only stabilizes the 1-dim c*I_d gauge of M_tot_attn; does not bias U_pool!
    AtA = A_joint.T @ A_joint
    AtA[M * d :, M * d :] += 1e-12 * np.eye(d * d)
    sol_odd = np.linalg.solve(AtA, A_joint.T @ Y_odd.reshape(-1))
    del A_joint, AtA
    U_pool_rec = sol_odd[: M * d].reshape(M, d)
    M_tot_attn_rec = sol_odd[M * d :].reshape(d, d)

    # Lock ALL M gate signs s_j in {-1, +1} AND recover b_tot via PURE EVEN PARITY Y_even!
    S_ev = min(S_odd, int(np.ceil((M + d) / (d - 1))) + 24)
    X_ev = X_odd[:S_ev]
    Y_ev = Y_even[:S_ev]
    P_D_ev = P_D[:S_ev]
    GX_ev = X_ev @ G_pool_pre.T
    UX_ev = X_ev @ U_pool_rec.T
    A_sign = 0.5 * np.einsum("sjo,sj,sj->soj", P_D_ev, GX_ev, UX_ev).reshape(S_ev * d, M)
    A_btot = P_x[:S_ev].reshape(S_ev * d, d)
    sol_ev, *_ = np.linalg.lstsq(np.hstack([A_sign, A_btot]), Y_ev.reshape(-1), rcond=None)
    s_cont = sol_ev[:M]
    b_tot_rec = sol_ev[M:]
    s_max_dev = float(np.max(np.abs(np.abs(s_cont) - 1.0)))
    signs_fix = np.where(s_cont >= 0.0, 1.0, -1.0)
    G_pool_rec = signs_fix[:, None] * G_pool_pre
    q_par = oracle.n_queries - q_before_par

    recovered_alg = {
        "W_tilde_head": W_tilde_head,
        "G_pool": G_pool_rec,
        "U_pool": U_pool_rec,
        "D_pool": D_pool_bar.T,  # (d, M)
        "M_tot_attn": M_tot_attn_rec,
        "b_tot": b_tot_rec,
    }

    # 6. Optional 0th-order Phi_{0,perp} Black-Box L-BFGS-B Polish (ZERO ground-truth access!)
    q_before_pol = oracle.n_queries
    pol_info = {"enabled": do_phi0_polish}
    if do_phi0_polish:
        X_pol = rng.standard_normal((n_polish_samples, d))
        X_pol /= np.sqrt(np.mean(X_pol * X_pol, axis=1, keepdims=True))
        Y_pol = eval_phi0_perp_batch_fp32(oracle, Q_H, R_H, X_pol, taus=(12.0, 24.0, 48.0))
        Gp, Up, Dp, Mp, bp, p_stats = polish_pooled_swiglu_on_phi0(
            G_pool_rec, U_pool_rec, D_pool_bar.T, M_tot_attn_rec, b_tot_rec, X_pol, Y_pol, maxiter=800
        )
        recovered_pol = {
            "W_tilde_head": W_tilde_head,
            "G_pool": Gp,
            "U_pool": Up,
            "D_pool": Dp,
            "M_tot_attn": Mp,
            "b_tot": bp,
        }
        pol_info.update(p_stats)
        pol_info["X_pol_cached"] = X_pol
        pol_info["Y_pol_cached"] = Y_pol
    else:
        recovered_pol = recovered_alg
    q_pol = oracle.n_queries - q_before_pol

    diag = {
        "L": L, "d": d, "m": m, "M_tot": M,
        "b_dim": b_dim, "k1": k1, "k": k, "D2_off": P, "S_bp": S_bp,
        "queries_stage1": q_s1,
        "queries_hessian": q_hess,
        "queries_lifting": q_lift,
        "queries_parity": q_par,
        "queries_polish": q_pol,
        "queries_total": oracle.n_queries,
        "sv_2M_row_gap": btd_info["sv_row_gap"],
        "sv_2M_col_gap": btd_info["sv_col_gap"],
        "cond_Q_white": btd_info["cond_Q_white"],
        "cond_Z_white": btd_info["cond_Z_white"],
        "als_mle_rel_loss_before": btd_info["als_mle_rel_loss_before"],
        "als_mle_rel_loss_after": btd_info["als_mle_rel_loss_after"],
        "cond_R_canon": float(np.linalg.cond(R_canon)),
        "phi_prime_fit_median_res": float(np.median(phi_fit_res)),
        "phi_prime_fit_max_res": float(np.max(phi_fit_res)),
        "phi_prime_pre_lock_sign_agreement": int(np.sum(signs_fix > 0.0)),
        "sign_cont_max_dev_from_pm1": s_max_dev,
        "polish": {k_p: v_p for k_p, v_p in pol_info.items() if k_p not in ("X_pol_cached", "Y_pol_cached")},
        "audit_ops": oracle.audit_ops,
    }
    return recovered_alg, recovered_pol, diag


def polish_pooled_swiglu_on_phi0(
    G_init: np.ndarray,
    U_init: np.ndarray,
    D_init: np.ndarray,
    M_attn_init: np.ndarray,
    b_tot_init: np.ndarray,
    X_pol: np.ndarray,
    Y_pol: np.ndarray,
    maxiter: int = 800,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Zero-finite-difference, strictly black-box L-BFGS-B polish of pooled Phi_{0,perp}(x)
    parameters (G, U, D, M_tot_attn, b_tot) on cached 0th-order spherical observations (X_pol, Y_pol).
    D_init has shape (d, M).
    """
    M, d = G_init.shape

    def pack(G, U, DT, Ma, ba):
        return np.concatenate([G.ravel(), U.ravel(), DT.ravel(), Ma.ravel(), ba.ravel()])

    def unpack(th):
        pos = 0
        G = th[pos : pos + M * d].reshape(M, d); pos += M * d
        U = th[pos : pos + M * d].reshape(M, d); pos += M * d
        DT = th[pos : pos + M * d].reshape(M, d); pos += M * d
        Ma = th[pos : pos + d * d].reshape(d, d); pos += d * d
        ba = th[pos : pos + d]
        return G, U, DT, Ma, ba

    def loss_and_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
        G, U, DT, Ma, ba = unpack(th)
        Z = X_pol @ G.T
        P_u = X_pol @ U.T
        f0, f1, _, _ = silu_derivs_fp64(Z)
        hid = f0 * P_u
        raw = X_pol @ Ma.T + ba[None, :] + hid @ DT
        dots = np.sum(raw * X_pol, axis=1, keepdims=True) / float(d)
        pred = raw - dots * X_pol
        diff = pred - Y_pol
        loss = 0.5 * float(np.sum(diff * diff))
        d_raw = diff - (np.sum(diff * X_pol, axis=1, keepdims=True) / float(d)) * X_pol
        g_ba = np.sum(d_raw, axis=0)
        g_Ma = d_raw.T @ X_pol
        g_DT = hid.T @ d_raw
        d_hid = d_raw @ DT.T
        g_G = (d_hid * P_u * f1).T @ X_pol
        g_U = (d_hid * f0).T @ X_pol
        return loss, pack(g_G, g_U, g_DT, g_Ma, g_ba)

    th0 = pack(G_init, U_init, D_init.T, M_attn_init, b_tot_init)
    loss0, _ = loss_and_grad(th0)
    res = minimize(
        loss_and_grad,
        th0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-28, "gtol": 1e-12, "maxcor": 40},
    )
    Gp, Up, DTp, Mp, bp = unpack(res.x)
    stats = {
        "n_samples": int(X_pol.shape[0]),
        "loss_before": float(loss0),
        "loss_after": float(res.fun),
        "nit": int(res.nit),
    }
    return Gp, Up, DTp.T, Mp, bp, stats
