"""Faithful baseline Section 5: Attention Head Recovery (OV and QK)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..model import build_rope_matrix
from ..oracle import TransformerOracle, uniform_symmetric_nodes


@dataclass
class RecoveredAttentionHeads:
    WQ: np.ndarray     # [H, d_head, d]
    WK: np.ndarray     # [H, d_head, d]
    WV: np.ndarray     # [H, d_head, d]
    WO: np.ndarray     # [H, d, d_head]
    M_OV: np.ndarray   # [H, d, d]
    rope_theta: np.ndarray
    diagnostics: dict


def _recover_ov_at_center(
    oracle: TransformerOracle,
    center_idx: int,
    tau_jac: float,
    use_prefix_reuse: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Section 5.1 OV separation at center sqrt(d) * e_{center_idx}.
    Returns:
        M_ov_bar: [H, d, d-1] restricted OV columns for coords != center_idx
        pert_coords: [d-1] list of perturbed coordinate indices
    """
    cfg = oracle.config
    d = cfg.d
    H = cfg.total_heads
    y_star = np.zeros(d, dtype=np.float64)
    y_star[center_idx] = np.sqrt(d)
    pert_coords = [i for i in range(d) if i != center_idx]
    dirs = np.zeros((d - 1, d), dtype=np.float64)
    for r, c in enumerate(pert_coords):
        dirs[r, c] = 1.0

    t_nodes = uniform_symmetric_nodes(2, tau_jac)  # [-tau, +tau] -> (G0(tau) - G0(-tau))/(2*tau)
    n0 = H + 1
    n1 = H + 2

    if use_prefix_reuse:
        # Perturb positions 0..H at length n1 = H + 2; reuse output pos H (0-indexed) for length n0!
        pos_n1 = list(range(n1 - 1))  # 0..H (lags n1-1 .. 1 at last token n1-1)
        out_n1 = oracle.eval_attn_perturb(n1, y_star, pos_n1, dirs, t_nodes, orders=(1,))[0]
        # out_n1 shape: [H+1, d-1, n1, d]
        # For n0 = H+1 (last token index H): lags delta = 1..H correspond to pos = H - delta = H-1 .. 0
        J_n0 = np.empty((H, d, d - 1), dtype=np.float64)
        for delta in range(1, H + 1):
            p = (n0 - 1) - delta
            J_n0[delta - 1] = out_n1[p, :, n0 - 1, :].T
        # For n1 = H+2 (last token index H+1): lags delta = 1..H+1 correspond to pos = H+1 - delta = H .. 0
        J_n1 = np.empty((H, d, d - 1), dtype=np.float64)
        for delta in range(1, H + 1):
            p = (n1 - 1) - delta
            J_n1[delta - 1] = out_n1[p, :, n1 - 1, :].T
        J_new = out_n1[0, :, n1 - 1, :].T  # lag n0 = H+1 (pos 0)
    else:
        # Faithful paper budget before prefix reuse: query n0 and n1 separately
        pos_n0 = [n0 - 1 - delta for delta in range(1, H + 1)]
        out_n0 = oracle.eval_attn_perturb(n0, y_star, pos_n0, dirs, t_nodes, orders=(1,))[0]
        J_n0 = np.transpose(out_n0[:, :, n0 - 1, :], (0, 2, 1))  # [H, d, d-1]

        pos_n1 = [n1 - 1 - delta for delta in range(1, H + 2)]
        out_n1 = oracle.eval_attn_perturb(n1, y_star, pos_n1, dirs, t_nodes, orders=(1,))[0]
        J_n1 = np.transpose(out_n1[:H, :, n1 - 1, :], (0, 2, 1))
        J_new = out_n1[H, :, n1 - 1, :].T  # lag n0 (pos 0)

    # Vectorize columns Fortran-order (stacking columns left to right, Eq. 32)
    Y_n0 = np.column_stack([J_n0[i].reshape(-1, order="F") for i in range(H)])  # [d*(d-1), H]
    Y_n1 = np.column_stack([J_n1[i].reshape(-1, order="F") for i in range(H)])

    # Eq. (33): Y_n0 @ B = Y_n1
    B, _, _, _ = np.linalg.lstsq(Y_n0, Y_n1, rcond=None)
    evals, evecs = np.linalg.eig(B)
    # Eigenvalues are real positive in (0, 1)
    lams = np.real(evals)
    vecs = np.real(evecs)

    # Basis directions Y_n0 @ c^{(h)}
    U_dirs = Y_n0 @ vecs  # [d*(d-1), H]
    # Eq. (34): vec(J^{(n1, n0)}) = sum_h omega^{(h)} U_dirs[:, h], scale = omega^{(h)} / (1 - lam^{(h)})
    v_new = J_new.reshape(-1, order="F")
    omegas, _, _, _ = np.linalg.lstsq(U_dirs, v_new, rcond=None)

    M_ov_bar = np.empty((H, d, d - 1), dtype=np.float64)
    for h in range(H):
        vec_h = (omegas[h] / (1.0 - lams[h])) * U_dirs[:, h]
        M_ov_bar[h] = vec_h.reshape((d, d - 1), order="F")

    return M_ov_bar, np.array(pert_coords, dtype=np.int32)


def _solve_similarity_to_Rinv(T: np.ndarray, R_inv: np.ndarray) -> np.ndarray:
    """Solve T @ S = S @ R_inv for invertible S in R^{dh x dh} (Section 5.2, p. 22)."""
    dh = T.shape[0]
    # Kronecker system: (I kron T - R_inv^T kron I) vec(S) = 0
    I = np.eye(dh, dtype=np.float64)
    K = np.kron(I, T) - np.kron(R_inv.T, I)
    _, s, Vt = np.linalg.svd(K, full_matrices=True)
    # Nullspace dimension is dh (2 parameters per 2D RoPE block); take random linear combination of null vectors
    null_dim = dh
    null_vecs = Vt[-null_dim:, :].T  # [dh^2, dh]
    rng = np.random.default_rng(7)
    best_S = None
    best_cond = np.inf
    for _ in range(16):
        c = rng.normal(0.0, 1.0, size=null_dim)
        S = (null_vecs @ c).reshape((dh, dh), order="F")
        cond = np.linalg.cond(S)
        if cond < best_cond:
            best_cond = cond
            best_S = S
    assert best_S is not None and np.isfinite(best_cond)
    return best_S


def recover_attention_baseline(
    oracle: TransformerOracle,
    tau_jac: float = 1e-5,
    seed: int = 202,
    use_prefix_reuse: bool = False,
) -> RecoveredAttentionHeads:
    """Faithful baseline reproduction of Section 5 (Attention recovery)."""
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    assert H <= d, f"Baseline Section 5.2 requires H <= d (got H={H}, d={d})"
    assert 2 * dh <= d + 1, f"Baseline Eq. (37) requires 2*d_head <= d+1 (got dh={dh}, d={d})"

    rng = np.random.default_rng(seed)

    # 1. Section 5.1: Recover M^{(OV, h)} using two centers e_{d-1} and e_{d-2} (0-indexed)
    M_bar_1, coords_1 = _recover_ov_at_center(oracle, d - 1, tau_jac, use_prefix_reuse=use_prefix_reuse)
    M_bar_2, coords_2 = _recover_ov_at_center(oracle, d - 2, tau_jac, use_prefix_reuse=use_prefix_reuse)

    # Shared first d-2 columns: coords 0..d-3
    shared_1 = [int(np.where(coords_1 == c)[0][0]) for c in range(d - 2)]
    shared_2 = [int(np.where(coords_2 == c)[0][0]) for c in range(d - 2)]
    col_d_in_2 = int(np.where(coords_2 == d - 1)[0][0])

    cost = np.empty((H, H), dtype=np.float64)
    for h1 in range(H):
        A1 = M_bar_1[h1][:, shared_1]
        for h2 in range(H):
            A2 = M_bar_2[h2][:, shared_2]
            cost[h1, h2] = float(np.linalg.norm(A1 - A2))
    _, perm = linear_sum_assignment(cost)

    M_OV = np.empty((H, d, d), dtype=np.float64)
    for h in range(H):
        M_OV[h, :, : d - 1] = M_bar_1[h]
        M_OV[h, :, d - 1] = M_bar_2[perm[h], :, col_d_in_2]

    # Factor M^{(OV, h)} = WO_hat @ WV_hat via rank-dh SVD
    WO = np.empty((H, d, dh), dtype=np.float64)
    WV = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M_OV[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 0.0))
        WO[h] = U[:, :dh] * sr[None, :]
        WV[h] = sr[:, None] * Vt[:dh, :]

    # 2. Section 5.2: Recover M_1 and M_0^{(sym)} via two-token pairs (x, y) and singleton (y)
    D2 = (d * (d + 1)) // 2
    n_unknowns = d * d + D2
    n_pairs = n_unknowns + 2 * d  # slight oversampling for numerical conditioning

    X_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
    X_p = X_p / np.linalg.norm(X_p, axis=-1, keepdims=True) * np.sqrt(d)
    Y_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
    Y_p = Y_p / np.linalg.norm(Y_p, axis=-1, keepdims=True) * np.sqrt(d)

    seq2 = np.stack([X_p, Y_p], axis=1)  # [n_pairs, 2, d]
    seq1 = Y_p[:, None, :]               # [n_pairs, 1, d]

    G0_2 = oracle.eval_G0(seq2)[:, 1, :]  # last token output [n_pairs, d]
    G0_1 = oracle.eval_G0(seq1)[:, 0, :]  # singleton output [n_pairs, d]
    diff = G0_2 - G0_1                    # [n_pairs, d]

    # Solve Eq. (35) per pair for p_h(x, y)
    probs = np.empty((n_pairs, H), dtype=np.float64)
    dx = X_p - Y_p  # [n_pairs, d]
    # M_OV_dx[p, :, h] = M_OV[h] @ dx[p]
    M_OV_dx = np.einsum("hij,pj->pih", M_OV, dx)  # [n_pairs, d, H]
    for p in range(n_pairs):
        ph, _, _, _ = np.linalg.lstsq(M_OV_dx[p], diff[p], rcond=None)
        probs[p] = np.clip(ph, 1e-15, 1.0 - 1e-15)

    # Build shared design matrix for Eq. (36): y^T M_1 x - y^T M_0^{(sym)} y
    tri_i, tri_j = np.triu_indices(d)
    A_qk = np.empty((n_pairs, n_unknowns), dtype=np.float64)
    A_qk[:, : d * d] = (Y_p[:, :, None] * X_p[:, None, :]).reshape(n_pairs, d * d)
    sym_mult = np.where(tri_i == tri_j, -1.0, -2.0)
    A_qk[:, d * d :] = sym_mult[None, :] * Y_p[:, tri_i] * Y_p[:, tri_j]

    # Solve all H heads simultaneously using single QR of A_qk
    log_odds = np.log(probs / (1.0 - probs))  # [n_pairs, H]
    sol_all, _, _, _ = np.linalg.lstsq(A_qk, log_odds, rcond=None)  # [n_unknowns, H]

    R_inv = build_rope_matrix(cfg.rope_theta, step=-1)
    WQ = np.empty((H, dh, d), dtype=np.float64)
    WK = np.empty((H, dh, d), dtype=np.float64)

    for h in range(H):
        M1 = sol_all[: d * d, h].reshape(d, d)
        M0_sym = np.zeros((d, d), dtype=np.float64)
        M0_sym[tri_i, tri_j] = sol_all[d * d :, h]
        M0_sym[tri_j, tri_i] = M0_sym[tri_i, tri_j]

        # Rank-dh SVD of M1 = U Sigma V^T
        U, _, Vt = np.linalg.svd(M1, full_matrices=False)
        U_h = U[:, :dh]      # [d, dh]
        V_h = Vt[:dh, :].T   # [d, dh]

        # Eq. (37): U_h C V_h^T + V_h C^T U_h^T = 2 M0_sym (upper-triangular entries)
        A_c = np.empty((D2, dh * dh), dtype=np.float64)
        rhs_c = 2.0 * M0_sym[tri_i, tri_j]
        for idx_u, (ii, jj) in enumerate(zip(tri_i, tri_j)):
            # (U_h C V_h^T)_{ii, jj} + (V_h C^T U_h^T)_{ii, jj}
            # = sum_{a,b} (U_h[ii,a]*V_h[jj,b] + V_h[ii,b]*U_h[jj,a]) C[a,b]
            block = np.outer(U_h[ii], V_h[jj]) + np.outer(U_h[jj], V_h[ii])
            A_c[idx_u] = block.reshape(-1)
        C_qk, _, _, _ = np.linalg.lstsq(A_c, rhs_c, rcond=None)
        C_qk = C_qk.reshape(dh, dh)

        # Eq. (38): T = U_h^T M1 V_h C_qk^{-1}
        L_Q = U_h
        L_K = C_qk @ V_h.T
        T = (U_h.T @ M1 @ V_h) @ np.linalg.inv(C_qk)

        # Solve T S^{(R)} = S^{(R)} R^{-1}
        S_R = _solve_similarity_to_Rinv(T, R_inv)
        scale_dh = dh ** 0.25
        WQ[h] = scale_dh * (L_Q @ S_R).T
        WK[h] = scale_dh * (np.linalg.inv(S_R) @ L_K)

    return RecoveredAttentionHeads(
        WQ=WQ, WK=WK, WV=WV, WO=WO, M_OV=M_OV,
        rope_theta=cfg.rope_theta.copy(),
        diagnostics={"n_pairs_qk": n_pairs, "ov_match_cost": float(np.sum(cost[np.arange(H), perm]))},
    )
