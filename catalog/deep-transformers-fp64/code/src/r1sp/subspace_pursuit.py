"""Core R1SP Engine: Fixed-Q Repulsive Rank-1 Subspace Pursuit + Batched Schur Gauss-Newton.

Given an orthonormal basis Q [d*K, r*m] of a matrix subspace
    U = direct_sum_{j=1}^m ( d^{(j)} (x) W_j )  subset  R^{d x K}
where each W_j is an r-dimensional subspace of R^K (r = 2 for SwiGLU/GeGLU, r = 1 for standard MLP),
extracts ALL m exact full d-dimensional unit vectors d^{(j)} and orthonormal plane bases W_j [K, r]
in pure binary64 without ever forming an O(m^2) x O(m^2) FOOBI matrix or a D_4(k) prolongation matrix.
"""

from __future__ import annotations

import gc
import time
from typing import List, Optional, Tuple
import numpy as np
from scipy.linalg import eigh as scipy_eigh, solve_triangular


def compute_r1sp_basis(
    Y: np.ndarray,
    rank: int,
    return_transposed: bool = False,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Extract top-`rank` orthonormal basis Q [D, rank] (or Q.T [rank, D] if
    `return_transposed=True`) of the row space of Y [A, D] (where A >= rank and
    D >= rank) in pure binary64.

    Uses in-place Gram eigh(Y @ Y.T) + in-place Cholesky-QR re-orthogonalization
    when well-conditioned (cond_est < 3e3), falling back to un-squared reduced QR
    + tiny A x A SVD otherwise so full 53-bit precision is always preserved.
    """
    A, D = Y.shape
    assert A >= rank and D >= rank, f"Need A>=rank and D>=rank, got Y={Y.shape}, rank={rank}"
    if A == 0 or D == 0 or rank <= 0:
        raise ValueError(f"Invalid inputs to compute_r1sp_basis: Y={Y.shape}, rank={rank}")
    G = Y @ Y.T  # [A, A] via BLAS-3 DGEMM
    evals, V = scipy_eigh(G, overwrite_a=True, check_finite=False)
    evals = np.maximum(evals[::-1], 0.0)
    V = V[:, ::-1]
    s = np.sqrt(evals)
    if s[0] <= 0.0 or not np.isfinite(s[0]):
        raise ValueError("compute_r1sp_basis received a zero or non-finite input matrix.")
    # Scale-invariant numerical rank check BEFORE Gram conditioning (no absolute 1e-30 floor!)
    gram_rank_ok = (s[rank - 1] > 1e-12 * s[0])
    sv_floor = max(1e-300, 1e-16 * float(s[0]))
    sv_gap = float(s[rank - 1] / max(float(s[rank]), sv_floor)) if A > rank else float("inf")
    cond_est = float(s[0] / s[rank - 1]) if gram_rank_ok else float("inf")

    if gram_rank_ok and cond_est < 3e3 and (A > rank and sv_gap > 2.0 or A == rank):
        V_top_T = np.ascontiguousarray(V[:, :rank].T)  # [rank, A]
        del V
        Q_T = V_top_T @ Y  # [rank, D]
        del V_top_T
        Q_T /= np.maximum(s[:rank][:, None], sv_floor)
        try:
            L_chol = np.linalg.cholesky(Q_T @ Q_T.T)
            # Assign return value explicitly! SciPy solve_triangular allocates when b is C-contiguous.
            Q_T = np.ascontiguousarray(
                solve_triangular(L_chol, Q_T, lower=True, overwrite_b=True, check_finite=False)
            )
            del L_chol
        except np.linalg.LinAlgError:
            Q_orth, _ = np.linalg.qr(Q_T.T, mode="reduced")
            Q_T = np.ascontiguousarray(Q_orth.T)
            del Q_orth
        out = Q_T if return_transposed else np.ascontiguousarray(Q_T.T)
        return out, sv_gap, s[: min(len(s), rank + 8)]
    else:
        del V
        # Un-squared conditioning via reduced QR of Y.T [D, A] -> Q_y [D, min(D,A)], R_y [min(D,A), A]
        Q_y, R_y = np.linalg.qr(Y.T, mode="reduced")
        U_r, s_r, _ = np.linalg.svd(R_y, full_matrices=False)
        if len(s_r) < rank or s_r[0] <= 0.0 or s_r[rank - 1] <= 1e-13 * s_r[0]:
            raise ValueError(
                f"Input matrix is numerically rank-deficient for rank={rank}: "
                f"s_0={float(s_r[0]) if len(s_r) else 0.0:.3e}, "
                f"s_{rank-1}={float(s_r[rank-1]) if len(s_r) >= rank else 0.0:.3e}"
            )
        sv_floor_r = max(1e-300, 1e-16 * float(s_r[0]))
        sv_gap_r = float(s_r[rank - 1] / max(float(s_r[rank]), sv_floor_r)) if len(s_r) > rank else float("inf")
        Q = Q_y @ U_r[:, :rank]
        del Q_y
        out = np.ascontiguousarray(Q.T) if return_transposed else np.ascontiguousarray(Q)
        return out, sv_gap_r, s_r[: min(len(s_r), rank + 8)]


def refine_plane_schur_gn(
    B: np.ndarray,
    u0: np.ndarray,
    plane_dim: int = 2,
    n_steps: int = 12,
    B_d_first: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quadratically convergent Gauge-Fixed SVD-Free Diagonalized Schur-Gram Gauss-Newton
    refinement of a single r-dimensional rank-1 plane u (x) W_j inside subspace B [r*m, d, K].

    Returns:
        u:      [d] refined unit left vector
        W_orth: [K, plane_dim] orthonormal right plane basis
        C_sub:  [r*m, plane_dim] orthonormal subspace coordinates in B
        s_top:  [plane_dim] top-r singular values of M(u) (close to 1.0 at convergence)
    """
    dim_u, d, K = B.shape
    u = u0 / max(float(np.linalg.norm(u0)), 1e-30)
    n_du = d - 1
    I_du = np.eye(n_du, dtype=np.float64)
    B_flat_k = B.reshape(dim_u * d, K)
    if B_d_first is None:
        B_d_first = np.ascontiguousarray(B.transpose(1, 0, 2)).reshape(d, dim_u * K)

    def _compute_M_and_gram(u_vec: np.ndarray):
        M = (u_vec @ B_d_first).reshape(dim_u, K).T  # [K, dim_u]
        evals, U_e = np.linalg.eigh(M @ M.T)         # [K, K]
        s_sq = np.maximum(evals[::-1], 0.0)
        U_m = U_e[:, ::-1]
        return M, U_m, s_sq

    M_u, U_m, s_sq = _compute_M_and_gram(u)

    for _ in range(n_steps):
        s_top = np.sqrt(s_sq[:plane_dim])
        W = (U_m[:, :plane_dim] * s_top[None, :]).T  # [plane_dim, K]
        _, _, Vtu = np.linalg.svd(u[None, :], full_matrices=True)
        T_u = Vtu[1:, :].T  # [d, d - 1]

        has_w = (K > plane_dim)
        if has_w:
            U_perp_T = U_m[:, plane_dim:].T
            inv_one_minus_s2 = 1.0 / np.maximum(1.0 - s_sq[plane_dim:], 1e-12)

        H_schur = np.zeros((n_du, n_du), dtype=np.float64)
        b_schur = np.zeros(n_du, dtype=np.float64)
        for a in range(plane_dim):
            wa = W[a]
            sa = float(s_top[a])
            sa_sq = float(s_sq[a])
            Bwa = (B_flat_k @ wa).reshape(dim_u, d)
            C_u = Bwa @ T_u
            MC = M_u @ C_u
            G_uu = sa_sq * I_du - C_u.T @ C_u
            b_schur -= sa * (U_m[:, a] @ MC)
            if has_w:
                UMC = U_perp_T @ MC
                H_schur += G_uu - (UMC.T * inv_one_minus_s2[None, :]) @ UMC
            else:
                H_schur += G_uu

        if float(np.linalg.norm(b_schur)) < 1e-13:
            break

        try:
            sol = np.linalg.solve(H_schur + 1e-12 * I_du, -b_schur)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(H_schur, -b_schur, rcond=1e-12)
        step_norm = float(np.linalg.norm(sol))
        if step_norm < 1e-12:
            break
        if step_norm > 0.30:
            sol *= 0.30 / step_norm

        cur_score = float(np.sum(s_sq[:plane_dim]))
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.05):
            u_new = u + alpha * (T_u @ sol)
            u_new /= max(float(np.linalg.norm(u_new)), 1e-30)
            M_new, U_new, s_sq_new = _compute_M_and_gram(u_new)
            if float(np.sum(s_sq_new[:plane_dim])) >= cur_score - 1e-14:
                u = u_new
                M_u, U_m, s_sq = M_new, U_new, s_sq_new
                accepted = True
                break
        if not accepted:
            break

    s_top = np.sqrt(s_sq[:plane_dim])
    W_orth = np.ascontiguousarray(U_m[:, :plane_dim])
    C_sub = (M_u.T @ W_orth) / np.maximum(s_top[None, :], 1e-30)
    return u, W_orth, np.ascontiguousarray(C_sub), s_top


def refine_planes_schur_gn_batched(
    B_flat_k: np.ndarray,
    B_d_first: Optional[np.ndarray],
    U_init: np.ndarray,
    dim_u: int,
    d: int,
    K: int,
    plane_dim: int = 2,
    n_steps: int = 10,
    max_blk_mb: float = 1024.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure binary64 Batched BLAS-3 SVD-Free Diagonalized Schur-Gram Gauss-Newton refinement.

    Refines B_h candidate left vectors U_init [B_h, d] simultaneously using Householder
    projection onto u^perp and batched BLAS-3 DGEMMs, driving residual to ~1e-15 in 4-6 steps.
    When `B_d_first is None` (large models where duplicating `B` wastes tens of GB), computes
    `U_mat @ B` in 2048-row BLAS-3 chunks with identical floating-point results.
    """
    B_h = U_init.shape[0]
    # Outer mini-batching so M_all [B_h, dim_u, K] never exceeds ~max_blk_mb (avoids 33+ GiB spikes at 48L)
    bytes_m_per_cand = dim_u * K * 8
    cand_cap = max(1, int((max_blk_mb * 1024 * 1024) // max(1, bytes_m_per_cand)))
    if B_h > cand_cap:
        U_out = np.empty((B_h, d), dtype=np.float64)
        W_out = np.empty((B_h, K, plane_dim), dtype=np.float64)
        C_out = np.empty((B_h, dim_u, plane_dim), dtype=np.float64)
        s_out = np.empty((B_h, plane_dim), dtype=np.float64)
        for i0 in range(0, B_h, cand_cap):
            i1 = min(B_h, i0 + cand_cap)
            u_b, w_b, c_b, s_b = refine_planes_schur_gn_batched(
                B_flat_k, B_d_first, U_init[i0:i1], dim_u, d, K,
                plane_dim=plane_dim, n_steps=n_steps, max_blk_mb=max_blk_mb,
            )
            U_out[i0:i1], W_out[i0:i1], C_out[i0:i1], s_out[i0:i1] = u_b, w_b, c_b, s_b
        return U_out, W_out, C_out, s_out

    U_cur = U_init / np.maximum(np.linalg.norm(U_init, axis=1, keepdims=True), 1e-30)
    n_du = d - 1
    I_du = np.eye(n_du, dtype=np.float64)
    has_w = (K > plane_dim)
    B_3d = B_flat_k.reshape(dim_u, d, K)

    bytes_per_cand = dim_u * d * plane_dim * 8
    gn_blk = max(1, min(B_h, int((max_blk_mb * 1024 * 1024) // max(1, bytes_per_cand))))

    def _proj_M(U_mat: np.ndarray) -> np.ndarray:
        nb = U_mat.shape[0]
        if B_d_first is not None:
            return (U_mat @ B_d_first).reshape(nb, dim_u, K)
        M_out = np.empty((nb, dim_u, K), dtype=np.float64)
        blk_u = max(256, min(dim_u, int((256 * 1024 * 1024) // max(1, d * K * 8))))
        for u0 in range(0, dim_u, blk_u):
            u1 = min(dim_u, u0 + blk_u)
            B_c = np.ascontiguousarray(B_3d[u0:u1].transpose(1, 0, 2)).reshape(d, (u1 - u0) * K)
            M_out[:, u0:u1, :] = (U_mat @ B_c).reshape(nb, u1 - u0, K)
        return M_out

    def _batch_M_gram(U_mat: np.ndarray):
        M_all = _proj_M(U_mat)
        G_all = np.matmul(M_all.transpose(0, 2, 1), M_all)
        evals, U_e = np.linalg.eigh(G_all)
        s_sq = np.maximum(evals[:, ::-1], 0.0)
        U_m = U_e[:, :, ::-1]
        return M_all, U_m, s_sq

    M_all, U_m, s_sq = _batch_M_gram(U_cur)
    active = np.ones(B_h, dtype=bool)

    for _ in range(n_steps):
        act_idx = np.where(active)[0]
        if len(act_idx) == 0:
            break
        n_act = len(act_idx)
        s_top_act = np.sqrt(s_sq[act_idx, :plane_dim])
        W_act = U_m[act_idx, :, :plane_dim] * s_top_act[:, None, :]

        U_next = U_cur.copy()
        still_active = active.copy()

        for c0 in range(0, n_act, gn_blk):
            c1 = min(n_act, c0 + gn_blk)
            sub_ids = act_idx[c0:c1]
            nb = len(sub_ids)
            W_mat = W_act[c0:c1].transpose(1, 0, 2).reshape(K, nb * plane_dim)
            Bwa_mat = np.ascontiguousarray(
                (B_flat_k @ W_mat).reshape(dim_u, d, nb, plane_dim).transpose(2, 3, 0, 1)
            )

            for bi in range(nb):
                idx = int(sub_ids[bi])
                u = U_cur[idx]
                M_u = M_all[idx].T  # [K, dim_u]
                Um_i = U_m[idx]
                ssq_i = s_sq[idx]
                stop_i = np.sqrt(ssq_i[:plane_dim])

                sgn = 1.0 if u[0] >= 0.0 else -1.0
                v_h = u.copy()
                v_h[0] += sgn
                beta = 2.0 / max(float(np.dot(v_h, v_h)), 1e-30)

                if has_w:
                    U_perp_T = Um_i[:, plane_dim:].T
                    inv_1ms2 = 1.0 / np.maximum(1.0 - ssq_i[plane_dim:], 1e-12)

                H_schur = np.zeros((n_du, n_du), dtype=np.float64)
                b_schur = np.zeros(n_du, dtype=np.float64)
                for a in range(plane_dim):
                    sa = float(stop_i[a])
                    sa_sq = float(ssq_i[a])
                    Bwa = Bwa_mat[bi, a]
                    G_raw = Bwa.T @ Bwa
                    MB = M_u @ Bwa

                    MB_H = MB - np.outer(MB @ v_h, beta * v_h)
                    MC = MB_H[:, 1:]

                    p_vec = beta * (G_raw @ v_h)
                    w_vec = p_vec - (0.5 * beta * float(np.dot(v_h, p_vec))) * v_h
                    G_proj = G_raw[1:, 1:] - np.outer(w_vec[1:], v_h[1:]) - np.outer(v_h[1:], w_vec[1:])

                    G_uu = sa_sq * I_du - G_proj
                    b_schur -= sa * (Um_i[:, a] @ MC)
                    if has_w:
                        UMC = U_perp_T @ MC
                        H_schur += G_uu - (UMC.T * inv_1ms2[None, :]) @ UMC
                    else:
                        H_schur += G_uu

                if float(np.linalg.norm(b_schur)) < 1e-13:
                    still_active[idx] = False
                    continue

                try:
                    sol = np.linalg.solve(H_schur + 1e-12 * I_du, -b_schur)
                except np.linalg.LinAlgError:
                    sol, _, _, _ = np.linalg.lstsq(H_schur, -b_schur, rcond=1e-12)
                sn = float(np.linalg.norm(sol))
                if sn < 1e-12:
                    still_active[idx] = False
                    continue
                if sn > 0.30:
                    sol *= 0.30 / sn
                du_vec = -beta * float(np.dot(v_h[1:], sol)) * v_h
                du_vec[1:] += sol
                u_cand = u + du_vec
                u_cand /= max(float(np.linalg.norm(u_cand)), 1e-30)
                U_next[idx] = u_cand

            del Bwa_mat

        eval_ids = np.where(still_active)[0]
        if len(eval_ids) == 0:
            break
        M_new, Um_new, ssq_new = _batch_M_gram(U_next[eval_ids])
        for loc, idx in enumerate(eval_ids):
            old_sc = float(np.sum(s_sq[idx, :plane_dim]))
            new_sc = float(np.sum(ssq_new[loc, :plane_dim]))
            if new_sc >= old_sc - 1e-13:
                U_cur[idx] = U_next[idx]
                M_all[idx] = M_new[loc]
                U_m[idx] = Um_new[loc]
                s_sq[idx] = ssq_new[loc]
            else:
                accepted_ls = False
                for alpha in (0.5, 0.25, 0.125):
                    u_ls = (1.0 - alpha) * U_cur[idx] + alpha * U_next[idx]
                    u_ls /= max(float(np.linalg.norm(u_ls)), 1e-30)
                    M_h = _proj_M(u_ls[None, :])[0]
                    ev_h, Ue_h = np.linalg.eigh(M_h.T @ M_h)
                    ssq_h = np.maximum(ev_h[::-1], 0.0)
                    if float(np.sum(ssq_h[:plane_dim])) >= old_sc - 1e-13:
                        U_cur[idx] = u_ls
                        M_all[idx] = M_h
                        U_m[idx] = Ue_h[:, ::-1]
                        s_sq[idx] = ssq_h
                        accepted_ls = True
                        break
                if not accepted_ls:
                    still_active[idx] = False
        active = still_active

    s_top = np.sqrt(s_sq[:, :plane_dim])
    W_orth = np.ascontiguousarray(U_m[:, :, :plane_dim])
    C_sub = np.matmul(M_all, W_orth) / np.maximum(s_top[:, None, :], 1e-30)
    return U_cur, W_orth, np.ascontiguousarray(C_sub), s_top


def solve_r1sp_subspace(
    Q: Optional[np.ndarray],
    d: int,
    K: int,
    m: int,
    plane_dim: int = 2,
    noisy_mode: bool = False,
    macro_noise: bool = False,
    seed: int = 7,
    return_c_cov: bool = False,
    B_flat_in: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[np.ndarray], dict]:
    """Fixed-Q Repulsive Rank-1 Subspace Pursuit (R1SP) + Pure-f64 Batched Schur-GN.

    Crucial invariants:
      1. Pure binary64 throughout (zero FP32 alternating projection!).
      2. Strict acceptance thresholds in pure binary64 (`plane_thresh = 0.985`,
         `hit_thresh = 0.995`) so spurious rank-1 false positives can NEVER poison
         the neuron basis; relaxed only when `macro_noise=True` (explicit FP32/additive noise).
      3. Every accepted neuron must contribute `plane_dim` genuinely linearly independent
         directions orthogonal to `Z_orth`, guaranteeing full-rank subspace coverage.
    """
    t0 = time.perf_counter()
    dim_u = plane_dim * m
    if B_flat_in is not None:
        assert B_flat_in.shape == (dim_u, d * K), f"Expected B_flat_in {(dim_u, d*K)}, got {B_flat_in.shape}"
        B_flat = np.ascontiguousarray(B_flat_in, dtype=np.float64)
    else:
        assert Q is not None and Q.shape == (d * K, dim_u), f"Expected Q shape {(d*K, dim_u)}, got {None if Q is None else Q.shape}"
        B_flat = np.ascontiguousarray(Q.T, dtype=np.float64)  # [dim_u, d*K]
    rng = np.random.default_rng(seed)

    B = B_flat.reshape(dim_u, d, K)
    B_flat_k = B_flat.reshape(dim_u * d, K)
    # Materialize transposed B_d_first only when <= 2 GiB; for larger models compute M_all in chunks
    # directly from B_flat (saves 8-30 GiB of duplicate RAM with bit-identical results).
    B_d_first = (
        np.ascontiguousarray(B.transpose(1, 0, 2)).reshape(d, dim_u * K)
        if B_flat.nbytes <= 2 * 1024**3
        else None
    )

    found_D = np.empty((d, m), dtype=np.float64)
    found_W: List[np.ndarray] = []
    C_cov = np.empty((dim_u, dim_u), dtype=np.float64)
    n_found = 0
    Z_buf = np.empty((dim_u, dim_u), dtype=np.float64)
    n_z = 0
    min_gs_nv = 1.0

    batch = min(512, max(64, m // 6))
    if macro_noise:
        hit_thresh = 0.985
        plane_thresh_strict = 0.90
        plane_thresh_fallback = 0.88
        dedup_cos = 0.985
    elif noisy_mode:
        # Pure binary64: strict plane_thresh prevents spurious-neuron basis poisoning!
        hit_thresh = 0.995
        plane_thresh_strict = 0.985
        plane_thresh_fallback = 0.96
        dedup_cos = 0.992
    else:
        # dd106 / mpfr113
        hit_thresh = 0.9975
        # A real plane scores 1 up to rounding here. Looser values let fake neurons in, and
        # one fake spoils the joint solve for every neuron (seen at 16 layers, width 20).
        plane_thresh_strict = 1.0 - 1e-7
        plane_thresh_fallback = 1.0 - 1e-7
        dedup_cos = 0.995

    stale_rounds = 0
    rounds_used = 0
    max_rounds = max(600, 8 * m)
    total_ap_time = 0.0
    total_gn_time = 0.0
    min_accepted_s = 1.0

    for rd in range(max_rounds):
        rem = m - n_found
        if rem == 0:
            break
        rounds_used = rd + 1
        cur_batch = min(batch, max(64, 4 * rem)) if rem < batch // 4 else batch
        Z_orth = Z_buf[:, :n_z]

        t_ap = time.perf_counter()
        C = rng.normal(size=(cur_batch, dim_u))
        if n_z > 0:
            C = C - (C @ Z_orth) @ Z_orth.T
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-30)

        if n_z == 0:
            n_rep_vec = np.zeros(cur_batch, dtype=np.int32)
        elif stale_rounds >= 3:
            n_rep_vec = np.linspace(1, min(20, 8 + 2 * stale_rounds), cur_batch).astype(np.int32)
        elif rem <= max(16, m // 10):
            n_rep_vec = np.linspace(2, 12, cur_batch).astype(np.int32)
        elif rem < m // 2:
            n_rep_vec = np.linspace(2, 6, cur_batch).astype(np.int32)
        else:
            n_rep_vec = np.full(cur_batch, 3, dtype=np.int32)
        max_n_rep = int(np.max(n_rep_vec))

        n_ap_iters = max(90, max_n_rep + 75) if stale_rounds >= 2 else max(75, max_n_rep + 60)
        u1 = rng.normal(size=(cur_batch, d))
        u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-30)
        s1 = np.zeros(cur_batch, dtype=np.float64)

        min_harvest = min(rem, max(1, cur_batch // 3)) if rem > 32 else 1

        for it in range(n_ap_iters):
            X = (C @ B_flat).reshape(cur_batch, d, K)
            p_steps = 6 if (it == 0 or it == max_n_rep or (it % 15 == 0)) else 3
            for _ in range(p_steps):
                w1 = np.matmul(X.transpose(0, 2, 1), u1[:, :, None])[:, :, 0]
                w1 /= np.maximum(np.linalg.norm(w1, axis=1, keepdims=True), 1e-30)
                u_raw = np.matmul(X, w1[:, :, None])[:, :, 0]
                s1 = np.linalg.norm(u_raw, axis=1)
                u1 = u_raw / np.maximum(s1[:, None], 1e-30)
            UW = (u1[:, :, None] * w1[:, None, :]).reshape(cur_batch, d * K)
            C_new = UW @ B_flat.T
            if it < max_n_rep and n_z > 0:
                mask = (it < n_rep_vec)
                C_new[mask] = C_new[mask] - (C_new[mask] @ Z_orth) @ Z_orth.T
            C = C_new / np.maximum(np.linalg.norm(C_new, axis=1, keepdims=True), 1e-30)
            if it >= max_n_rep + 20 and it % 5 == 0:
                cand_idx = np.where(s1 > hit_thresh)[0]
                if len(cand_idx) >= min_harvest:
                    if n_z == 0:
                        break
                    projs = np.linalg.norm(C[cand_idx] @ Z_orth, axis=1)
                    if int(np.sum(projs < 0.96)) >= min_harvest:
                        break
        total_ap_time += time.perf_counter() - t_ap

        hits = np.where(s1 > hit_thresh)[0]
        if len(hits) == 0 and stale_rounds >= 3:
            if n_z > 0:
                p_all = np.linalg.norm(C @ Z_orth, axis=1)
                order = np.argsort(-(s1 - 0.5 * (p_all > 0.97)))
            else:
                order = np.argsort(-s1)
            hits = order[: min(16, cur_batch)]

        if len(hits) == 0:
            stale_rounds += 1
            if stale_rounds > 35:
                break
            continue

        if n_z > 0:
            p_hits = np.linalg.norm(C[hits] @ Z_orth, axis=1)
            hits = hits[p_hits < 0.985]
        if len(hits) == 0:
            stale_rounds += 1
            if stale_rounds > 35:
                break
            continue

        hits = hits[np.argsort(-s1[hits])]
        u_cands = u1[hits].copy()
        u_cands /= np.maximum(np.linalg.norm(u_cands, axis=1, keepdims=True), 1e-30)

        keep_cands: List[np.ndarray] = []
        D_exist = found_D[:, :n_found] if n_found > 0 else None
        cos_exist = np.max(np.abs(u_cands @ D_exist), axis=1) if D_exist is not None else np.zeros(len(u_cands))
        for ci in range(len(u_cands)):
            if cos_exist[ci] > dedup_cos - 0.015:
                continue
            uc = u_cands[ci]
            if any(abs(float(np.dot(uc, ku))) > dedup_cos - 0.015 for ku in keep_cands):
                continue
            keep_cands.append(uc)
            if len(keep_cands) >= rem + 16:
                break

        if len(keep_cands) == 0:
            stale_rounds += 1
            if stale_rounds > 35:
                break
            continue

        t_gn = time.perf_counter()
        U_ref, W_ref, C_ref, s_ref = refine_planes_schur_gn_batched(
            B_flat_k,
            B_d_first,
            np.stack(keep_cands, axis=0),
            dim_u=dim_u,
            d=d,
            K=K,
            plane_dim=plane_dim,
            n_steps=10,
        )
        total_gn_time += time.perf_counter() - t_gn

        cur_plane_thresh = plane_thresh_strict if stale_rounds < 15 else plane_thresh_fallback
        added_this_round = 0
        for bi in range(len(keep_cands)):
            if n_found == m:
                break
            min_s = float(np.min(s_ref[bi]))
            if float(s_ref[bi, 0]) < hit_thresh - 0.015 or min_s < cur_plane_thresh:
                continue
            u_fin = U_ref[bi]
            if n_found > 0 and float(np.max(np.abs(found_D[:, :n_found].T @ u_fin))) > dedup_cos:
                continue

            # Verify that ALL plane_dim columns of C_ref[bi] add genuine new rank outside Z_orth
            # before committing the neuron (prevents rank-deficient false duplicates from poisoning Basis!).
            new_vecs: List[np.ndarray] = []
            new_nvs: List[float] = []
            rank_ok = True
            for a in range(plane_dim):
                v = C_ref[bi, :, a].copy()
                if n_z > 0:
                    Z_cur = Z_buf[:, :n_z]
                    v -= Z_cur @ (Z_cur.T @ v)
                    v -= Z_cur @ (Z_cur.T @ v)
                for pv in new_vecs:
                    v -= pv * float(np.dot(pv, v))
                nv = float(np.linalg.norm(v))
                if nv <= 1e-4:
                    rank_ok = False
                    break
                new_vecs.append(v / nv)
                new_nvs.append(nv)
            if not rank_ok:
                continue

            found_D[:, n_found] = u_fin
            found_W.append(np.ascontiguousarray(W_ref[bi]))
            # Exact Q^T @ vec(u_fin (x) W_ref[bi]) = C_ref[bi] * s_ref[bi] (ZERO extra flops!)
            C_cov[:, plane_dim * n_found : plane_dim * (n_found + 1)] = (
                C_ref[bi] * s_ref[bi][None, :]
            )
            n_found += 1
            added_this_round += 1
            min_accepted_s = min(min_accepted_s, min_s)
            min_gs_nv = min(min_gs_nv, min(new_nvs))
            for nv_vec in new_vecs:
                if n_z < dim_u:
                    Z_buf[:, n_z] = nv_vec
                    n_z += 1

        if added_this_round == 0:
            stale_rounds += 1
            if stale_rounds > 35:
                break
        else:
            stale_rounds = 0

    if n_found != m:
        raise RuntimeError(
            f"R1SP recovered {n_found}/{m} neurons (d={d}, K={K}, noisy={noisy_mode}, macro_noise={macro_noise}). "
            "Increase K or stencil precision."
        )

    # Post-pursuit subspace coverage check using exact C_cov = Q^T Basis
    if dim_u <= 2048:
        s_cov = np.linalg.svd(C_cov, compute_uv=False)
        s_cov_min = float(s_cov[-1])
        s_cov_exact = True
    else:
        # Honest lower-bound proxy when full 2m x 2m SVD is skipped; exact singular value is NOT claimed
        s_cov_min = float(min_gs_nv)
        s_cov_exact = False
    del B_flat, B_d_first, Z_buf
    if m >= 256:
        gc.collect()

    diag = {
        "rounds": rounds_used,
        "dim_u": dim_u,
        "n_z": n_z,
        "min_accepted_s": min_accepted_s,
        "min_gs_nv": min_gs_nv,
        "s_cov_min": s_cov_min,
        "s_cov_exact": s_cov_exact,
        "ap_time_s": round(total_ap_time, 3),
        "gn_time_s": round(total_gn_time, 3),
        "total_time_s": round(time.perf_counter() - t0, 3),
        "B_ram_mb": round((dim_u * d * K * 8) / 1e6, 3),
    }
    if return_c_cov:
        diag["C_cov"] = C_cov
    return found_D, found_W, diag
