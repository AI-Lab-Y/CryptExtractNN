"""Pure IEEE-754 float64 Partial-RoPE Multi-Head Attention Recovery.

Two novel low-precision-stable primitives replace Phase-1's binary128/mp80 pipeline:
  1. HLITS (Hadamard-Length-Identity Tensor Separation) for OV matrices M_h:
     Uses ONLY short same-token sequences n in {2, 3, 4} on a common tangent
     subspace W (dim p - s), exploiting the exact algebraic identities:
       pi_{h,2}(1) - pi_{h,3}(1) = pi_{h,2}(1) * pi_{h,3}(2)
       pi_{h,3}(1) - pi_{h,4}(1) = pi_{h,3}(1) * pi_{h,4}(3)
       pi_{h,3}(2) - pi_{h,4}(2) = pi_{h,3}(2) * pi_{h,4}(3)
     Solved globally via symmetric tensor least squares + Jennrich eigendecomposition
     (random well-separated eigenvalues, completely eliminating Phase-1's narrow
     length-spectrum gap 1.34e-6 and cond~1e6 mixing matrix), followed by exact
     per-head decoupled Gauss-Newton manifold polish and direct complement solve.
     Works seamlessly for both H <= d and H > d, and for arbitrary multi-frequency RoPE.

  2. Q/K Extraction:
     - Branch A (H <= d): Zero-derivative Single-Source [x, y, ..., y] Multi-Scale
       Logit-WLS. Completely eliminates Phase-1's consecutive-odds subtraction
       (O^(m) - O^(m-1)) that caused seed143's 1.74e-9 outlier explosion, weights
       every observation by exact Fisher information (pi*(1-pi))^2 to suppress
       saturated points automatically, uses multi-scale lags for multi-frequency
       Partial RoPE, and recovers rotary key biases linearly from delta=1 alone.
     - Branch B (H > d): 2nd-Order Tangent Linear Gradient Readout on [x(t), y, ..., y]
       with Repeated-Eigenvalue Rank Gauge Fixing, breaking Phase-1's H <= d barrier.

Strictly IEEE-754 float64 / complex128. Zero Ground-Truth Leakage.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from oracle_fp64 import RadialOracle as RadialG0Oracle


class AttentionRecoveryError(RuntimeError):
    """Raised when public rank, separation, or consistency checks fail."""


def _random_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n)).astype(np.float64)
    q, r = np.linalg.qr(a)
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    assert q.dtype == np.float64
    return q


def _even_odd_stencil(step: float, m_pairs: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positive nodes t_j in (0, R] and weights w1, w2 such that:
       sum_j w1[j] * (f(t_j) - f(-t_j)) / 2 = [t^1] f(t)   (order 2*m_pairs)
       sum_j w2[j] * (f(t_j) + f(-t_j) - 2*f(0)) / 2 = [t^2] f(t)  (order 2*m_pairs)
    """
    nodes = np.array([step * (j + 1) for j in range(m_pairs)], dtype=np.float64)
    V_odd = np.column_stack([nodes ** (2 * k + 1) for k in range(m_pairs)])
    V_even = np.column_stack([nodes ** (2 * k + 2) for k in range(m_pairs)])
    w1 = np.linalg.inv(V_odd)[0].astype(np.float64)
    w2 = np.linalg.inv(V_even)[0].astype(np.float64)
    return nodes, w1, w2


def _same_token_tangent_derivs_batch(
    g0_oracle: RadialG0Oracle,
    anchors: np.ndarray,      # (K, p) on sphere ||y|| = sqrt(d)
    dirs: np.ndarray,         # (K, q, p) unit vectors orthogonal to anchors[k]
    seq_len: int,
    lag: int,
    d: int,
    step: float = 0.025,
    m_pairs: int = 2,
    eta0: float = 512.0,
    radial_points: int = 5,
) -> np.ndarray:
    """Compute exact 1st-order tangent derivatives D_{seq_len, lag}(anchors[k]) @ dirs[k, j]
    for all k in 0..K-1, j in 0..q-1 in a single vectorized FP64 batch.
    Returns shape (K, q, d) float64.
    """
    K, q, p = dirs.shape
    nodes, w1, _ = _even_odd_stencil(step, m_pairs)
    src = seq_len - 1 - lag
    assert 0 <= src < seq_len - 1

    # Build batch of shape (K, q, 2*m_pairs, seq_len, p)
    n_t = 2 * m_pairs
    ts = np.concatenate([nodes, -nodes])  # (2*m_pairs,)
    # Base sequences: repeat anchor along seq_len
    seqs = np.broadcast_to(anchors[:, None, None, None, :], (K, q, n_t, seq_len, p)).copy()
    qs = np.sqrt(1.0 - (ts * ts) / float(d))  # (n_t,)
    # Perturb source token on sphere
    perturbed = (qs[None, None, :, None] * anchors[:, None, None, :]
                 + ts[None, None, :, None] * dirs[:, :, None, :])
    seqs[:, :, :, src, :] = perturbed

    flat_in = seqs.reshape(-1, seq_len, p)
    # Chunk to keep peak RAM tiny (< 50 MB)
    chunk = 4096
    out_last = np.empty((flat_in.shape[0], d), dtype=np.float64)
    for start in range(0, flat_in.shape[0], chunk):
        end = min(start + chunk, flat_in.shape[0])
        res = g0_oracle.g0_batch(flat_in[start:end], eta0=eta0, points=radial_points)
        out_last[start:end] = res[:, -1, :]

    out_last = out_last.reshape(K, q, n_t, d)
    pos_vals = out_last[:, :, :m_pairs, :]
    neg_vals = out_last[:, :, m_pairs:, :]
    odd_half = 0.5 * (pos_vals - neg_vals)  # (K, q, m_pairs, d)
    deriv = np.tensordot(odd_half, w1, axes=([2], [0]))  # (K, q, d)
    assert deriv.dtype == np.float64
    return deriv


def _jennrich_separate(T_slices: np.ndarray, rng: np.random.Generator, n_trials: int = 40) -> tuple[np.ndarray, float]:
    """Jennrich eigendecomposition of symmetric-last-two-mode tensor T[i, j, k] = sum_h B[i,h] U[j,h] U[k,h].
    Returns (U_hat (H, H) unit-norm columns, best_min_eig_gap).
    """
    H = T_slices.shape[0]
    if H == 1:
        return np.ones((1, 1), dtype=np.float64), 1.0
    best_gap = -1.0
    best_U = None
    for _ in range(n_trials):
        a = rng.normal(size=H)
        b = rng.normal(size=H)
        Ma = np.tensordot(a, T_slices, axes=([0], [0]))  # (H, H)
        Mb = np.tensordot(b, T_slices, axes=([0], [0]))
        if np.linalg.cond(Mb) > 1e8:
            continue
        mat = Ma @ np.linalg.inv(Mb)
        evals, evecs = np.linalg.eig(mat)
        if np.max(np.abs(evals.imag)) > 1e-3 * max(1.0, float(np.max(np.abs(evals.real)))):
            continue
        re = np.sort(evals.real)
        # Scale-normalized gap
        span = max(float(re[-1] - re[0]), 1e-12)
        gap = float(np.min(np.diff(re))) / span
        if gap > best_gap:
            best_gap = gap
            U_cand = evecs.real.copy()
            U_cand /= np.linalg.norm(U_cand, axis=0, keepdims=True)
            best_U = U_cand
    if best_U is None:
        raise AttentionRecoveryError("HLITS Jennrich failed to find real well-separated spectrum")
    return best_U, best_gap


def _polish_hadamard_U(U_init: np.ndarray, A_obs: np.ndarray, E_obs: np.ndarray,
                       D_obs: np.ndarray, max_iter: int = 15) -> tuple[np.ndarray, float]:
    """Decoupled per-head Gauss-Newton polish on exact Hadamard equations:
       u_h^T D_m - (u_h^T A_m)(u_h^T E_m) = 0  for all m = 1..M.
    A_obs, E_obs, D_obs have shape (M, H). U_init has columns u_h (H, H).
    """
    H = U_init.shape[0]
    U = U_init.copy().astype(np.float64)
    # First fix exact scale per column in closed form
    for h in range(H):
        u = U[:, h]
        lhs = D_obs @ u
        rhs = (A_obs @ u) * (E_obs @ u)
        denom = float(np.dot(rhs, rhs))
        if denom < 1e-30:
            raise AttentionRecoveryError("Degenerate HLITS scale fix")
        scale = float(np.dot(lhs, rhs)) / denom
        U[:, h] = u * scale

    max_res = 0.0
    for h in range(H):
        u = U[:, h].copy()
        lam = 1e-12
        for _ in range(max_iter):
            au = A_obs @ u
            eu = E_obs @ u
            du = D_obs @ u
            res = du - au * eu
            cost = 0.5 * float(np.dot(res, res))
            J = D_obs - eu[:, None] * A_obs - au[:, None] * E_obs  # (M, H)
            JTJ = J.T @ J
            g = J.T @ res
            # Damped Gauss-Newton step
            try:
                step = np.linalg.solve(JTJ + lam * np.eye(H), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            u_new = u + step
            res_new = (D_obs @ u_new) - (A_obs @ u_new) * (E_obs @ u_new)
            cost_new = 0.5 * float(np.dot(res_new, res_new))
            if cost_new < cost:
                u = u_new
                lam = max(lam * 0.2, 1e-15)
                if np.linalg.norm(step) < 1e-14 * max(1.0, np.linalg.norm(u)):
                    break
            else:
                lam *= 10.0
                if lam > 1e6:
                    break
        U[:, h] = u
        final_res = (D_obs @ u) - (A_obs @ u) * (E_obs @ u)
        max_res = max(max_res, float(np.linalg.norm(final_res) / max(np.linalg.norm(D_obs @ u), 1e-30)))
    return U, max_res


def recover_ov_hlits(
    g0_oracle: RadialG0Oracle,
    d: int, p: int, H: int, r: int,
    *,
    seed: int = 0,
    deriv_step: float = 0.02,
    deriv_pairs: int = 3,
    eta0: float = 512.0,
    radial_points: int = 5,
    s_dim: int | None = None,
) -> tuple[list[np.ndarray], dict]:
    """Recover all H pooled OV matrices M_h (d x p) via HLITS (only n = 2, 3, 4)."""
    rng = np.random.default_rng(seed)
    radius = math.sqrt(d)
    Q_rot = _random_orthogonal(rng, p)  # columns are rotated basis in R^p

    # Choose anchor subspace dimension s_dim (W^perp) so W has dim p - s_dim with d*(p-s_dim) >= 2*H
    if s_dim is None:
        s_dim = min(4, max(3, p - 4))
        while s_dim > 2 and d * (p - s_dim) < max(H + 4, int(1.5 * H)):
            s_dim -= 1
    w_dim = p - s_dim
    if w_dim < 2 or d * w_dim < H:
        raise AttentionRecoveryError(f"Insufficient tangent dimension w_dim={w_dim} for H={H}")

    W_perp_basis = Q_rot[:, :s_dim]    # (p, s_dim)
    W_basis = Q_rot[:, s_dim:]         # (p, w_dim)

    def sample_anchors_in_Wperp(K: int) -> np.ndarray:
        v = rng.normal(size=(K, s_dim)).astype(np.float64)
        v *= radius / np.linalg.norm(v, axis=1, keepdims=True)
        return v @ W_perp_basis.T  # (K, p)

    # ---- Step 1: Discover H-dim subspace V_W = span{vec(M_h|_W)} using n=2 ONLY ----
    K_sub = max(H + 10, int(math.ceil(2.0 * H)))
    anchors_sub = sample_anchors_in_Wperp(K_sub)
    dirs_full = np.broadcast_to(W_basis.T[None, :, :], (K_sub, w_dim, p)).copy()
    D21_sub = _same_token_tangent_derivs_batch(
        g0_oracle, anchors_sub, dirs_full, seq_len=2, lag=1, d=d,
        step=deriv_step, m_pairs=deriv_pairs, eta0=eta0, radial_points=radial_points,
    )  # (K_sub, w_dim, d)
    # Transpose to (K_sub, d, w_dim) then flatten each matrix to (d*w_dim,)
    M_sub_mat = np.transpose(D21_sub, (0, 2, 1)).reshape(K_sub, d * w_dim).T  # (d*w_dim, K_sub)
    U_sub, sv_sub, _ = np.linalg.svd(M_sub_mat, full_matrices=False)
    if len(sv_sub) < H or sv_sub[H - 1] < 1e-8 * sv_sub[0]:
        raise AttentionRecoveryError(f"OV subspace rank deficient: sv[H-1]={sv_sub[min(H-1,len(sv_sub)-1)]:.3e}")
    subspace_drop = float(sv_sub[H] / sv_sub[H - 1]) if len(sv_sub) > H else 0.0
    Q_W = U_sub[:, :H]  # (d*w_dim, H), orthonormal basis of V_W

    # ---- Step 2: Select q_dir compact readout directions inside W ----
    q_dir = min(w_dim, max(2, int(math.ceil((H + 4) / d)) + 1))
    # Pick random orthonormal readout directions in W that maximize min singular value of Q_readout
    best_read_cond = math.inf
    best_R_W = None
    best_Q_read_pinv = None
    Q_W_3d = Q_W.reshape(d, w_dim, H)
    for _ in range(12):
        R_cand = _random_orthogonal(rng, w_dim)[:, :q_dir]  # (w_dim, q_dir)
        # Project Q_W along R_cand: shape (d, q_dir, H) -> (d*q_dir, H)
        Q_read = np.einsum("dwh,wq->dqh", Q_W_3d, R_cand).reshape(d * q_dir, H)
        sv_r = np.linalg.svd(Q_read, compute_uv=False)
        cond_r = float(sv_r[0] / max(sv_r[-1], 1e-30))
        if cond_r < best_read_cond:
            best_read_cond = cond_r
            best_R_W = R_cand
            best_Q_read_pinv = np.linalg.pinv(Q_read)
    if best_read_cond > 1e4:
        # Fall back to using all w_dim directions
        q_dir = w_dim
        best_R_W = np.eye(w_dim, dtype=np.float64)
        best_Q_read_pinv = Q_W.T
        best_read_cond = 1.0

    read_dirs_p = (W_basis @ best_R_W).T  # (q_dir, p)

    # ---- Step 3: Collect n=2, 3, 4 coordinate triples on K_hlits anchors in W^perp ----
    n_sym = H * (H + 1) // 2
    # 3 exact Hadamard identities per anchor -> 3*K_hlits equations for n_sym unknowns
    K_hlits = max(45, int(math.ceil(2.5 * n_sym / 3.0)) + 10)
    anchors_hl = sample_anchors_in_Wperp(K_hlits)
    dirs_hl = np.broadcast_to(read_dirs_p[None, :, :], (K_hlits, q_dir, p)).copy()

    def read_coords(seq_len: int, lag: int) -> np.ndarray:
        raw = _same_token_tangent_derivs_batch(
            g0_oracle, anchors_hl, dirs_hl, seq_len=seq_len, lag=lag, d=d,
            step=deriv_step, m_pairs=deriv_pairs, eta0=eta0, radial_points=radial_points,
        )  # (K_hlits, q_dir, d)
        flat = np.transpose(raw, (0, 2, 1)).reshape(K_hlits, d * q_dir)
        return flat @ best_Q_read_pinv.T  # (K_hlits, H)

    c21 = read_coords(2, 1)
    c31 = read_coords(3, 1)
    c32 = read_coords(3, 2)
    c41 = read_coords(4, 1)
    c42 = read_coords(4, 2)
    c43 = read_coords(4, 3)

    # Stack 3 exact Hadamard identities: D_m = B ((B^{-1} A_m) * (B^{-1} E_m))
    A_obs = np.vstack([c21, c31, c32])
    E_obs = np.vstack([c32, c43, c43])
    D_obs = np.vstack([c21 - c31, c31 - c41, c32 - c42])  # (3*K_hlits, H)
    M_eq = A_obs.shape[0]

    # Build symmetric quadratic feature matrix S in R^{M_eq x n_sym}
    idx_i, idx_j = np.triu_indices(H)
    Sym = np.empty((M_eq, n_sym), dtype=np.float64)
    for col, (i, j) in enumerate(zip(idx_i, idx_j)):
        if i == j:
            Sym[:, col] = A_obs[:, i] * E_obs[:, i]
        else:
            Sym[:, col] = A_obs[:, i] * E_obs[:, j] + A_obs[:, j] * E_obs[:, i]
    sv_sym = np.linalg.svd(Sym, compute_uv=False)
    sym_cond = float(sv_sym[0] / max(sv_sym[-1], 1e-30))
    if sv_sym[-1] < 1e-10 * sv_sym[0]:
        raise AttentionRecoveryError(f"HLITS symmetric tensor design ill-conditioned: cond={sym_cond:.3e}")

    # Solve linear least squares for tensor T_vec: (n_sym, H)
    T_vec, _, _, _ = np.linalg.lstsq(Sym, D_obs, rcond=None)
    tensor_fit_rel = float(np.linalg.norm(Sym @ T_vec - D_obs) / max(np.linalg.norm(D_obs), 1e-30))
    T_slices = np.zeros((H, H, H), dtype=np.float64)
    for col, (i, j) in enumerate(zip(idx_i, idx_j)):
        T_slices[:, i, j] = T_vec[col, :]
        T_slices[:, j, i] = T_vec[col, :]

    # ---- Step 4: Jennrich eigendecomposition + exact decoupled Gauss-Newton polish ----
    U_init, jennrich_gap = _jennrich_separate(T_slices, rng)
    U_pol, hadamard_polish_res = _polish_hadamard_U(U_init, A_obs, E_obs, D_obs)

    # Check non-degeneracy of U_pol and compute B = U_pol^{-T}
    U_cond = float(np.linalg.cond(U_pol))
    if U_cond > 1e6:
        raise AttentionRecoveryError(f"Recovered HLITS unmixing matrix ill-conditioned: cond={U_cond:.3e}")
    B_mat = np.linalg.inv(U_pol).T  # (H, H); columns are coordinates of M_h|_W in Q_W
    # Verify inferred probabilities lie strictly in (0, 1)
    pi21_check = c21 @ U_pol
    if np.min(pi21_check) <= -1e-2 or np.max(pi21_check) >= 1.0 + 1e-2:
        raise AttentionRecoveryError(
            f"HLITS unmixed probabilities out of (0,1): [{np.min(pi21_check):.4g}, {np.max(pi21_check):.4g}]")

    # Reconstruct M_h|_W (H, d, w_dim)
    M_W_flat = Q_W @ B_mat  # (d*w_dim, H)
    M_W = np.transpose(M_W_flat.reshape(d, w_dim, H), (2, 0, 1))  # (H, d, w_dim)

    # ---- Step 5: Complete remaining s_dim columns M_h|_{W^perp} via anchors in W (ZERO matching!) ----
    K_comp = max(2 * H + 8, 28)
    # Sample anchors strictly inside W (so W_perp_basis is orthogonal to every anchor!)
    v_w = rng.normal(size=(K_comp, w_dim)).astype(np.float64)
    v_w *= radius / np.linalg.norm(v_w, axis=1, keepdims=True)
    anchors_comp = v_w @ W_basis.T  # (K_comp, p)

    # For each anchor in W, pick q_comp orthonormal directions in W orthogonal to anchor, plus all s_dim dirs in W^perp
    q_comp = min(w_dim - 1, max(2, int(math.ceil((H + 4) / d)) + 1))
    dirs_in_W = np.empty((K_comp, q_comp, p), dtype=np.float64)
    dirs_in_W_coords = np.empty((K_comp, q_comp, w_dim), dtype=np.float64)
    for k in range(K_comp):
        u0 = v_w[k] / np.linalg.norm(v_w[k])
        # Orthogonal basis for u0^\perp inside R^{w_dim}
        A_tmp = rng.normal(size=(w_dim, q_comp + 2)).astype(np.float64)
        A_tmp -= np.outer(u0, u0 @ A_tmp)
        Q_tmp, _ = np.linalg.qr(A_tmp)
        Q_tmp = Q_tmp[:, :q_comp]  # (w_dim, q_comp)
        dirs_in_W_coords[k] = Q_tmp.T
        dirs_in_W[k] = Q_tmp.T @ W_basis.T

    # Measure D_{2,1}(y'_k) along dirs_in_W and along W_perp_basis in one batched pass
    dirs_comp_all = np.concatenate([
        dirs_in_W,
        np.broadcast_to(W_perp_basis.T[None, :, :], (K_comp, s_dim, p)),
    ], axis=1)  # (K_comp, q_comp + s_dim, p)

    D21_comp = _same_token_tangent_derivs_batch(
        g0_oracle, anchors_comp, dirs_comp_all, seq_len=2, lag=1, d=d,
        step=deriv_step, m_pairs=deriv_pairs, eta0=eta0, radial_points=radial_points,
    )  # (K_comp, q_comp + s_dim, d)

    # Read out pi_{h, 2}(y'_k) linearly using known M_W
    Pi_comp = np.empty((K_comp, H), dtype=np.float64)
    read_comp_res = []
    for k in range(K_comp):
        # Design matrix A_k: (q_comp * d, H) where col h is vec(M_W[h] @ dirs_in_W_coords[k].T)
        # M_W: (H, d, w_dim), dirs_in_W_coords[k]: (q_comp, w_dim) -> (H, q_comp, d)
        cols_h = np.einsum("hdw,qw->hqd", M_W, dirs_in_W_coords[k]).reshape(H, q_comp * d).T
        rhs_k = D21_comp[k, :q_comp, :].reshape(q_comp * d)
        pi_k, _, _, _ = np.linalg.lstsq(cols_h, rhs_k, rcond=None)
        Pi_comp[k] = pi_k
        read_comp_res.append(float(np.linalg.norm(cols_h @ pi_k - rhs_k) / max(np.linalg.norm(rhs_k), 1e-30)))

    sv_pi_comp = np.linalg.svd(Pi_comp, compute_uv=False)
    pi_comp_cond = float(sv_pi_comp[0] / max(sv_pi_comp[-1], 1e-30))
    if sv_pi_comp[-1] < 1e-10 * sv_pi_comp[0]:
        raise AttentionRecoveryError(f"Complement probability matrix ill-conditioned: cond={pi_comp_cond:.3e}")

    # Solve Pi_comp @ M_Wperp_flat = D21_comp[:, q_comp:, :] -> (H, s_dim * d)
    rhs_perp = D21_comp[:, q_comp:, :].reshape(K_comp, s_dim * d)
    M_perp_sol, _, _, _ = np.linalg.lstsq(Pi_comp, rhs_perp, rcond=None)
    comp_fit_rel = float(np.linalg.norm(Pi_comp @ M_perp_sol - rhs_perp) / max(np.linalg.norm(rhs_perp), 1e-30))
    M_Wperp = np.transpose(M_perp_sol.reshape(H, s_dim, d), (0, 2, 1))  # (H, d, s_dim)

    # Assemble full M_h in original centered coordinates (H, d, p)
    M_list = []
    ov_tails = []
    for h in range(H):
        M_rot = np.hstack([M_Wperp[h], M_W[h]])  # (d, p) in Q_rot basis
        M_full = M_rot @ Q_rot.T
        sv_m = np.linalg.svd(M_full, compute_uv=False)
        tail = float(np.linalg.norm(sv_m[r:]) / max(np.linalg.norm(sv_m), 1e-30))
        ov_tails.append(tail)
        # Project to exact public rank r (denoising)
        u_m, s_m, vt_m = np.linalg.svd(M_full, full_matrices=False)
        M_clean = (u_m[:, :r] * s_m[:r]) @ vt_m[:r, :]
        M_list.append(M_clean)

    diag = {
        "method": "HLITS (n=2,3,4 Hadamard-Length-Identity Tensor Separation)",
        "s_dim": s_dim,
        "w_dim": w_dim,
        "K_sub": K_sub,
        "K_hlits": K_hlits,
        "K_comp": K_comp,
        "subspace_sv_drop": subspace_drop,
        "readout_dir_count": q_dir,
        "readout_condition": best_read_cond,
        "sym_tensor_condition": sym_cond,
        "sym_tensor_fit_rel": tensor_fit_rel,
        "jennrich_normalized_gap": jennrich_gap,
        "hadamard_polish_max_rel_res": hadamard_polish_res,
        "unmixing_U_condition": U_cond,
        "complement_pi_condition": pi_comp_cond,
        "complement_readout_max_rel": float(max(read_comp_res)),
        "complement_fit_rel": comp_fit_rel,
        "max_ov_rank_r_tail": float(max(ov_tails)),
        "ov_rank_r_tails": ov_tails,
    }
    return M_list, diag


def select_multiscale_lags(angles: Sequence[float]) -> tuple[list[int], float]:
    """Choose M = 2*B + 1 lags starting at 1 so the 2B x 2B frequency difference matrix
    has minimal condition number (supports both single-frequency and multi-frequency RoPE).
    """
    unique_angles = []
    for a in angles:
        if not any(abs(a - u) < 1e-12 for u in unique_angles):
            unique_angles.append(float(a))
    B = len(unique_angles)
    if B == 0:
        return [1], 1.0
    if B == 1 and 0.4 <= unique_angles[0] <= math.pi - 0.4:
        lags = [1, 2, 3]
        F = _freq_diff_matrix(unique_angles, lags[1:])
        return lags, float(np.linalg.cond(F))

    # Candidate lags covering fast and slow frequency periods
    theta_min = min(unique_angles)
    max_cand = min(40, max(2 * B + 4, int(math.ceil(1.6 * math.pi / theta_min))))
    candidates = list(range(2, max_cand + 1))

    # Greedy Pivoted-QR / D-optimal selection of 2*B lags from candidates
    # Build full row bank (len(candidates), 2*B)
    bank = _freq_diff_matrix(unique_angles, candidates)
    chosen_idx = []
    remaining = list(range(len(candidates)))
    for _ in range(2 * B):
        best_i = None
        best_score = -1.0
        for idx in remaining:
            rows = bank[chosen_idx + [idx], :]
            sv = np.linalg.svd(rows, compute_uv=False)
            # Maximize smallest singular value (with slight preference for shorter sequences)
            score = float(sv[-1]) / (1.0 + 0.015 * candidates[idx])
            if score > best_score:
                best_score = score
                best_i = idx
        chosen_idx.append(best_i)
        remaining.remove(best_i)
    lags = [1] + sorted(candidates[i] for i in chosen_idx)
    F = _freq_diff_matrix(unique_angles, lags[1:])
    return lags, float(np.linalg.cond(F))


def _freq_diff_matrix(unique_angles: Sequence[float], lags_gt1: Sequence[int]) -> np.ndarray:
    rows = []
    for lag in lags_gt1:
        row = []
        for theta in unique_angles:
            row.append(math.cos(lag * theta) - math.cos(theta))
            row.append(math.sin(lag * theta) - math.sin(theta))
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def _group_angles(angles: Sequence[float]) -> list[tuple[float, list[int]]]:
    groups = []
    for pair, a in enumerate(angles):
        found = next((g for g in groups if abs(g[0] - a) < 1e-12), None)
        if found is None:
            groups.append((float(a), [pair]))
        else:
            found[1].append(pair)
    return groups


def _factor_head_from_coefficients(
    M: np.ndarray,
    C_p_list: list[np.ndarray],   # each (p+1, p)
    S_p_list: list[np.ndarray],   # each (p+1, p)
    N_stat: np.ndarray,           # (p+1, p)
    y_pts: np.ndarray,            # (Ny, p)
    d1_self_vals: np.ndarray,     # (Ny,) D_{h, 1}(y_i, y_i)
    d1_self_weights: np.ndarray,  # (Ny,)
    groups: list[tuple[float, list[int]]],
    r: int,
    qk_tail_tol: float,
) -> tuple[dict, dict]:
    """Assemble exact (Q, bq, K, bk, O, V, bv, M) from linear-in-x rotary blocks,
    delta=1 self-score rotary key-bias solve, and static N_stat.
    """
    p = M.shape[1]
    rotary_dim = sum(2 * len(pairs) for _, pairs in groups)
    static_dim = r - rotary_dim
    r_quarter = r ** 0.25

    Qaug = np.zeros((r, p + 1), dtype=np.float64)
    Kaug = np.zeros((r, p + 1), dtype=np.float64)
    rotary_tails = []

    # Step A: Complex SVD of (p+1) x p matrices C_{nu,:p} + i S_{nu,:p}
    #   C + i S = (q1 - i q2)(k1 + i k2)^T / sqrt(r)
    u_blocks = []  # list of (theta, pairs, u_list (each (p+1,) complex), v_lin_list (each (p,) complex))
    for b_idx, (theta, pairs) in enumerate(groups):
        F_mat = C_p_list[b_idx].astype(np.complex128) + 1j * S_p_list[b_idx].astype(np.complex128)
        uc, sv, vhc = np.linalg.svd(F_mat, full_matrices=False)
        cap = len(pairs)
        tail = float(np.linalg.norm(sv[cap:]) / max(np.linalg.norm(sv), 1e-30))
        if tail > qk_tail_tol:
            raise AttentionRecoveryError(
                f"Rotary block {b_idx} rank-{cap} tail {tail:.3e} exceeds {qk_tail_tol:.3e}")
        rotary_tails.append(tail)
        u_list, v_list = [], []
        for j, pair in enumerate(pairs):
            if j < len(sv):
                # numpy SVD gives F = uc @ diag(sv) @ vhc, so entry (a,c) = sum u[a]*sv*vhc[j,c],
                # matching C + i S = u_col * v_row^T directly with v_row = vhc[j, :] * sqrt(sv[j]).
                u_vec = uc[:, j] * math.sqrt(float(sv[j]))
                v_row = vhc[j, :] * math.sqrt(float(sv[j]))
            else:
                u_vec = np.zeros(p + 1, dtype=np.complex128)
                v_row = np.zeros(p, dtype=np.complex128)
            u_list.append(u_vec)
            v_list.append(v_row)
            Qaug[2 * pair, :] = r_quarter * u_vec.real
            Qaug[2 * pair + 1, :] = -r_quarter * u_vec.imag
            Kaug[2 * pair, :p] = r_quarter * v_row.real
            Kaug[2 * pair + 1, :p] = r_quarter * v_row.imag
        u_blocks.append((theta, pairs, u_list, v_list))

    # Step B: Recover rotary key biases z_{bk} = bk_1 + i bk_2 linearly from delta=1 self-scores:
    #   D_{h, 1}(y, y) = sum_{nu, j} Re( (u^T y_bar) * (v_lin^T y + z_bk) * (exp(-i*theta) - 1) )
    Ny = y_pts.shape[0]
    y_bar = np.column_stack([y_pts, np.ones(Ny, dtype=np.float64)])  # (Ny, p+1)
    known_self = np.zeros(Ny, dtype=np.float64)
    design_cols = []
    pair_order = []
    for theta, pairs, u_list, v_list in u_blocks:
        phase = complex(math.cos(theta) - 1.0, -math.sin(theta))  # exp(-i*theta) - 1
        for pair, u_vec, v_row in zip(pairs, u_list, v_list):
            uy = y_bar @ u_vec          # (Ny,) complex
            vy = y_pts @ v_row          # (Ny,) complex
            known_self += np.real(uy * vy * phase)
            coeff = uy * phase          # multiplying z_bk = a + i b gives a*Re(coeff) - b*Im(coeff)
            design_cols.append(coeff.real)
            design_cols.append(-coeff.imag)
            pair_order.append(pair)

    A_bk = np.column_stack(design_cols)  # (Ny, 2*n_pairs)
    rhs_bk = d1_self_vals - known_self
    sw = np.sqrt(np.maximum(d1_self_weights, 0.0))
    z_bk_sol, _, _, _ = np.linalg.lstsq(A_bk * sw[:, None], rhs_bk * sw, rcond=None)
    bk_fit_rel = float(np.linalg.norm((A_bk @ z_bk_sol - rhs_bk) * sw) /
                       max(np.linalg.norm(rhs_bk * sw), 1e-30))
    for idx_p, pair in enumerate(pair_order):
        Kaug[2 * pair, p] = r_quarter * z_bk_sol[2 * idx_p]
        Kaug[2 * pair + 1, p] = r_quarter * z_bk_sol[2 * idx_p + 1]

    # Step C: Static Q/K low-rank factorization
    if static_dim > 0:
        u_s, s_s, vt_s = np.linalg.svd(N_stat, full_matrices=False)
        static_tail = float(np.linalg.norm(s_s[static_dim:]) / max(np.linalg.norm(s_s), 1e-30))
        if static_tail > qk_tail_tol:
            raise AttentionRecoveryError(
                f"Static Q/K rank-{static_dim} tail {static_tail:.3e} exceeds {qk_tail_tol:.3e}")
        k_s = min(static_dim, len(s_s))
        left = np.zeros((p + 1, static_dim), dtype=np.float64)
        right = np.zeros((static_dim, p), dtype=np.float64)
        left[:, :k_s] = u_s[:, :k_s] * np.sqrt(s_s[:k_s])[None, :]
        right[:k_s, :] = np.sqrt(s_s[:k_s])[:, None] * vt_s[:k_s, :]
        Qaug[rotary_dim:, :] = r_quarter * left.T
        Kaug[rotary_dim:, :p] = r_quarter * right
    else:
        static_tail = float(np.linalg.norm(N_stat))

    # Step D: OV low-rank factorization
    u_o, s_o, vt_o = np.linalg.svd(M, full_matrices=False)
    ov_tail = float(np.linalg.norm(s_o[r:]) / max(np.linalg.norm(s_o), 1e-30))
    k_o = min(r, len(s_o))
    O_mat = np.zeros((M.shape[0], r), dtype=np.float64)
    V_mat = np.zeros((r, p), dtype=np.float64)
    O_mat[:, :k_o] = u_o[:, :k_o] * np.sqrt(s_o[:k_o])[None, :]
    V_mat[:k_o, :] = np.sqrt(s_o[:k_o])[:, None] * vt_o[:k_o, :]

    head_dict = {
        "Q": Qaug[:, :p],
        "K": Kaug[:, :p],
        "bq": Qaug[:, p],
        "bk": Kaug[:, p],
        "O": O_mat,
        "V": V_mat,
        "bv": np.zeros(r, dtype=np.float64),
        "M": O_mat @ V_mat,
    }
    info = {
        "ov_tail": ov_tail,
        "rotary_tails": rotary_tails,
        "static_tail": static_tail,
        "bk_self_fit_rel": bk_fit_rel,
    }
    return head_dict, info


def recover_qk_single_source_wls(
    g0_oracle: RadialG0Oracle,
    M_list: list[np.ndarray],
    d: int, p: int, r: int, angles: Sequence[float],
    *,
    seed: int = 0,
    eta0: float = 512.0,
    radial_points: int = 5,
    pi_margin: float = 1e-3,
    qk_tail_tol: float = 1e-4,
) -> tuple[list[dict], dict]:
    """Zero-derivative Single-Source [x, y, ..., y] Multi-Scale Logit-WLS Q/K recovery (H <= d)."""
    H = len(M_list)
    if H > d:
        raise AttentionRecoveryError("Single-source readout requires H <= d; use H > d gradient branch")
    rng = np.random.default_rng(seed)
    radius = math.sqrt(d)
    M_stack = np.stack(M_list, axis=0)  # (H, d, p)

    groups = _group_angles(angles)
    unique_angles = [g[0] for g in groups]
    B = len(groups)
    lags, freq_cond = select_multiscale_lags(angles)
    F_inv = np.linalg.inv(_freq_diff_matrix(unique_angles, lags[1:])) if B > 0 else None

    # Overdetermined sphere sample grids for x and y (2x oversampling makes saturated points harmless)
    Nx = max(2 * (p + 1), p + 14)
    Ny = max(2 * (p + 1), p + 14)

    def sample_sphere(N: int) -> np.ndarray:
        v = rng.normal(size=(N, p)).astype(np.float64)
        v *= radius / np.linalg.norm(v, axis=1, keepdims=True)
        return v

    xs = sample_sphere(Nx)  # (Nx, p)
    ys = sample_sphere(Ny)  # (Ny, p)
    X_bar = np.column_stack([xs, np.ones(Nx, dtype=np.float64)])  # (Nx, p+1)
    Y_bar = np.column_stack([ys, np.ones(Ny, dtype=np.float64)])  # (Ny, p+1)

    # Query G_{0,1}(y_i) once for all Ny anchors
    g0_single = g0_oracle.g0_batch(ys[:, None, :], eta0=eta0, points=radial_points)[:, 0, :]  # (Ny, d)

    # Precompute pseudo-inverses of readout matrix [M_h(x_j - y_i)] for all (i, j)
    # diffs: (Ny, Nx, p)
    diffs = xs[None, :, :] - ys[:, None, :]
    # R_mat[i, j, d, H] = M_h @ (x_j - y_i)
    R_mat = np.einsum("hdp,ijp->ijdh", M_stack, diffs)  # (Ny, Nx, d, H)
    # Solve normal/SVD pinv per (i, j) and flag ill-conditioned pairs
    R_pinv = np.empty((Ny, Nx, H, d), dtype=np.float64)
    pair_ok = np.ones((Ny, Nx), dtype=bool)
    worst_read_cond = 0.0
    for i in range(Ny):
        for j in range(Nx):
            u_r, s_r, vt_r = np.linalg.svd(R_mat[i, j], full_matrices=False)
            cnd = float(s_r[0] / max(s_r[-1], 1e-30))
            if cnd > 5e3 or s_r[-1] < 1e-6:
                pair_ok[i, j] = False
                R_pinv[i, j] = 0.0
            else:
                worst_read_cond = max(worst_read_cond, cnd)
                R_pinv[i, j] = (vt_r.T / s_r[None, :]) @ u_r.T

    # For each lag in lags, query [x_j, y_i, ..., y_i] (length lag+1) for all (i, j)
    M_lags = len(lags)
    pi_all = np.full((M_lags, H, Ny, Nx), np.nan, dtype=np.float64)
    for m_idx, lag in enumerate(lags):
        seq_len = lag + 1
        # Build all Ny*Nx sequences (Ny, Nx, seq_len, p)
        seqs = np.broadcast_to(ys[:, None, None, :], (Ny, Nx, seq_len, p)).copy()
        seqs[:, :, 0, :] = xs[None, :, :]
        flat_in = seqs.reshape(Ny * Nx, seq_len, p)
        out_last = np.empty((Ny * Nx, d), dtype=np.float64)
        chunk = 4096
        for start in range(0, Ny * Nx, chunk):
            end = min(start + chunk, Ny * Nx)
            res = g0_oracle.g0_batch(flat_in[start:end], eta0=eta0, points=radial_points)
            out_last[start:end] = res[:, -1, :]
        out_last = out_last.reshape(Ny, Nx, d)
        delta_y = out_last - g0_single[:, None, :]  # (Ny, Nx, d)
        pis = np.einsum("ijhd,ijd->hij", R_pinv, delta_y)  # (H, Ny, Nx)
        pis[:, ~pair_ok] = np.nan
        pi_all[m_idx] = pis

    # Per head, fit linear-in-x gradient g_{h, lag}(y_i) via Gauss-Markov Fisher-weighted WLS on logit(pi)
    # Row readout noise std scales as ||(R^+[i, j])_{h, :}||_2, critical at the square boundary H = d.
    row_noise = np.linalg.norm(R_pinv, axis=3)  # (Ny, Nx, H)
    heads = []
    factor_infos = []
    min_healthy_x_used = Nx
    min_healthy_y_used = Ny
    for h in range(H):
        G_grads = np.zeros((M_lags, Ny, p), dtype=np.float64)
        G_weights = np.zeros((M_lags, Ny), dtype=np.float64)
        d1_self = np.zeros(Ny, dtype=np.float64)
        d1_self_w = np.zeros(Ny, dtype=np.float64)

        for m_idx in range(M_lags):
            for i in range(Ny):
                row_pi = pi_all[m_idx, h, i, :]
                mask = np.isfinite(row_pi) & (row_pi > pi_margin) & (row_pi < 1.0 - pi_margin)
                if int(np.sum(mask)) < p + 2:
                    # Relax margin slightly ONLY for this row if needed (still weighted by Fisher/noise!)
                    mask = np.isfinite(row_pi) & (row_pi > 1e-6) & (row_pi < 1.0 - 1e-6)
                cnt = int(np.sum(mask))
                if cnt < p + 1:
                    G_weights[m_idx, i] = 0.0
                    continue
                min_healthy_x_used = min(min_healthy_x_used, cnt)
                p_sel = row_pi[mask]
                logits = np.log(p_sel / (1.0 - p_sel))
                # Exact Gauss-Markov Fisher std-weight = pi*(1-pi) / ||(R^+[i, j])_{h, :}||_2
                sw = (p_sel * (1.0 - p_sel)) / np.maximum(row_noise[i, mask, h], 1e-12)
                A_w = X_bar[mask] * sw[:, None]
                b_w = logits * sw
                sv_a = np.linalg.svd(A_w, compute_uv=False)
                if sv_a[-1] < 1e-10 * sv_a[0]:
                    G_weights[m_idx, i] = 0.0
                    continue
                sol, _, _, _ = np.linalg.lstsq(A_w, b_w, rcond=None)
                G_grads[m_idx, i, :] = sol[:p]
                # Row quality weight proportional to smallest weighted singular value squared
                G_weights[m_idx, i] = float(sv_a[-1] ** 2)
                if m_idx == 0:  # lag == 1 -> Z_h(y_i; 1) == 1 exact!
                    d1_self[i] = float(np.dot(sol[:p], ys[i]) + sol[p])
                    d1_self_w[i] = float(sv_a[-1] ** 2)

        # Combine across lags at each y_i where all lags are healthy
        row_w = np.min(G_weights, axis=0)
        good_y = row_w > 0.0
        min_healthy_y_used = min(min_healthy_y_used, int(np.sum(good_y)))
        if int(np.sum(good_y)) < p + 1:
            raise AttentionRecoveryError(f"Head {h} has only {int(np.sum(good_y))} healthy y-rows (< {p+1})")

        sw_y = np.sqrt(row_w[good_y])
        Y_w = Y_bar[good_y] * sw_y[:, None]  # (Ny_good, p+1)

        C_p_list, S_p_list = [], []
        if B > 0:
            # Diff against lag 1: shape (2*B, Ny_good, p)
            diffs_g = G_grads[1:, good_y, :] - G_grads[0:1, good_y, :]
            # Apply F_inv along lag axis -> (2*B, Ny_good, p)
            harm = np.einsum("ab,byp->ayp", F_inv, diffs_g)
            for b_idx in range(B):
                c_rhs = harm[2 * b_idx] * sw_y[:, None]     # (Ny_good, p)
                s_rhs = harm[2 * b_idx + 1] * sw_y[:, None]
                C_p, _, _, _ = np.linalg.lstsq(Y_w, c_rhs, rcond=None)  # (p+1, p)
                S_p, _, _, _ = np.linalg.lstsq(Y_w, s_rhs, rcond=None)
                C_p_list.append(C_p)
                S_p_list.append(S_p)

        # Subtract lag-1 rotary linear-in-x part from G_grads[0] to get static N_stat
        rot_g1 = np.zeros((Ny, p), dtype=np.float64)
        for b_idx, (theta, _) in enumerate(groups):
            rot_g1 += Y_bar @ (C_p_list[b_idx] * math.cos(theta) + S_p_list[b_idx] * math.sin(theta))
        stat_rhs = (G_grads[0, good_y, :] - rot_g1[good_y, :]) * sw_y[:, None]
        N_stat, _, _, _ = np.linalg.lstsq(Y_w, stat_rhs, rcond=None)  # (p+1, p)

        head_dict, info = _factor_head_from_coefficients(
            M_list[h], C_p_list, S_p_list, N_stat,
            ys[good_y], d1_self[good_y], d1_self_w[good_y],
            groups, r, qk_tail_tol,
        )
        heads.append(head_dict)
        factor_infos.append(info)

    diag = {
        "method": "Zero-Derivative Single-Source [x,y,...,y] Multi-Scale Logit-WLS",
        "lags": lags,
        "frequency_condition": freq_cond,
        "Nx": Nx, "Ny": Ny,
        "worst_readout_condition": worst_read_cond,
        "min_healthy_x_used": min_healthy_x_used,
        "min_healthy_y_used": min_healthy_y_used,
        "max_rotary_tail": float(max(max(f["rotary_tails"]) for f in factor_infos)) if B else 0.0,
        "max_static_tail": float(max(f["static_tail"] for f in factor_infos)),
        "max_bk_self_fit_rel": float(max(f["bk_self_fit_rel"] for f in factor_infos)),
        "per_head": factor_infos,
    }
    return heads, diag


def _strip_identity_gauge(mat_p_plus_1_by_p: np.ndarray, target_rank: int,
                          is_complex: bool = False) -> tuple[np.ndarray, complex | float, float]:
    """Given A_est = A_true + c * [I_p; 0] in R^{(p+1) x p} (or C^{(p+1) x p}) where
    rank(A_true) <= target_rank < p, recover the unique scalar c and return
    (A_est - c*[I_p; 0], c, diagnostic_spread).

    Two regimes (Theorem 2.2):
      - mult = p - target_rank >= 2: under generic distinctness/semisimplicity of the
        nonzero eigenvalues of A_true[:p, :p], c is the unique repeated eigenvalue of
        multiplicity >= mult; estimated by median (real) or mean (complex) of the
        tightest mult-eigenvalue cluster.
      - mult = p - target_rank == 1 (target_rank == p - 1): c is a simple eigenvalue
        of A_est[:p, :p]; disambiguated via the full (p+1) x p matrix (including the
        bottom bias row) by choosing the candidate eigenvalue c_k minimizing the
        smallest singular value sigma_p(A_est - c_k * [I_p; 0]).
    """
    p = mat_p_plus_1_by_p.shape[1]
    assert mat_p_plus_1_by_p.shape[0] == p + 1
    mult = p - target_rank
    if mult < 1:
        raise AttentionRecoveryError(f"Need target_rank < p to fix identity gauge (rank={target_rank}, p={p})")
    top = mat_p_plus_1_by_p[:p, :p]
    evals = np.linalg.eigvals(top)

    if mult == 1:
        if not is_complex:
            real_mask = np.abs(evals.imag) < 1e-2 * max(1.0, float(np.max(np.abs(evals))))
            cands = evals[real_mask].real
            if len(cands) == 0:
                cands = evals.real
        else:
            cands = evals
        eye_p = np.eye(p, dtype=mat_p_plus_1_by_p.dtype)
        smins = np.empty(len(cands), dtype=np.float64)
        for idx, ck in enumerate(cands):
            shifted = mat_p_plus_1_by_p.copy()
            shifted[:p, :p] -= ck * eye_p
            smins[idx] = float(np.linalg.svd(shifted, compute_uv=False)[-1])
        order = np.argsort(smins)
        best_idx = int(order[0])
        mat_scale = max(float(np.linalg.norm(mat_p_plus_1_by_p)), 1e-30)
        if len(smins) >= 2 and (smins[int(order[1])] <= 1e-10 * mat_scale
                                or smins[best_idx] > 0.5 * smins[int(order[1])]):
            raise AttentionRecoveryError(
                f"Ambiguous mult=1 identity gauge (degenerate/zero bias row): "
                f"smin={smins[best_idx]:.3e} vs next={smins[int(order[1])]:.3e}")
        c_val = complex(cands[best_idx]) if is_complex else float(cands[best_idx])
        spread = float(smins[best_idx])
    elif not is_complex:
        # mult >= 2, real: take eigenvalues near the real line
        real_mask = np.abs(evals.imag) < 1e-2 * max(1.0, float(np.max(np.abs(evals))))
        cand = evals[real_mask].real
        if len(cand) < mult:
            cand = evals.real
        cand_sorted = np.sort(cand)
        # Find tightest contiguous window of length mult
        best_i = int(np.argmin([cand_sorted[i + mult - 1] - cand_sorted[i]
                                for i in range(len(cand_sorted) - mult + 1)]))
        cluster = cand_sorted[best_i:best_i + mult]
        c_val = float(np.median(cluster))
        spread = float(cluster[-1] - cluster[0])
    else:
        # mult >= 2, complex: for each eigenvalue find distance to its (mult-1)-th nearest neighbor
        dists = np.abs(evals[:, None] - evals[None, :])
        dists.sort(axis=1)
        best_idx = int(np.argmin(dists[:, mult - 1]))
        nbrs = np.argsort(np.abs(evals - evals[best_idx]))[:mult]
        cluster = evals[nbrs]
        c_val = complex(np.mean(cluster))
        spread = float(np.max(np.abs(cluster - c_val)))

    cleaned = mat_p_plus_1_by_p.copy()
    cleaned[:p, :p] -= c_val * np.eye(p, dtype=cleaned.dtype)
    return cleaned, c_val, spread


def recover_qk_tangent_gradient_h_gt_d(
    g0_oracle: RadialG0Oracle,
    M_list: list[np.ndarray],
    d: int, p: int, r: int, angles: Sequence[float],
    *,
    seed: int = 0,
    step: float = 0.02,
    m_pairs: int = 3,
    eta0: float = 512.0,
    radial_points: int = 5,
    qk_tail_tol: float = 1e-3,
) -> tuple[list[dict], dict]:
    """2nd-Order Tangent Linear Gradient Readout for Q/K (works for H > d!).
    At each anchor y_k and lag delta, queries [x(t), y_k, ..., y_k] along D2 = p*(p-1)/2
    tangent directions v in T_{y_k}, reads both:
      [t^1] Delta = sum_h pi_h^(0) M_h v                      -> linear solve for pi_h^(0)
      [t^2] Delta = sum_h alpha_h (g_h^T v) M_h v - (1/2d) sum_h pi_h^(0) M_h y  -> linear solve for P_{T_y} g_h
    Then recovers C_nu, S_nu, N_stat modulo c*I_p and strips c*I_p via the exact
    repeated-eigenvalue rank gauge identity.
    """
    H = len(M_list)
    rng = np.random.default_rng(seed)
    radius = math.sqrt(d)
    M_stack = np.stack(M_list, axis=0)  # (H, d, p)

    groups = _group_angles(angles)
    unique_angles = [g[0] for g in groups]
    B = len(groups)
    lags, freq_cond = select_multiscale_lags(angles)
    F_inv = np.linalg.inv(_freq_diff_matrix(unique_angles, lags[1:])) if B > 0 else None

    nodes, w1, w2 = _even_odd_stencil(step, m_pairs)
    ts = np.concatenate([nodes, -nodes])
    qs = np.sqrt(1.0 - (ts * ts) / float(d))
    n_t = 2 * m_pairs

    # Number of anchors y_k: each gives p-1 linear constraints on (p+1)*p entries per head
    Ny = max(2 * p + 6, int(math.ceil(2.2 * (p + 1))))
    ys = rng.normal(size=(Ny, p)).astype(np.float64)
    ys *= radius / np.linalg.norm(ys, axis=1, keepdims=True)
    Y_bar = np.column_stack([ys, np.ones(Ny, dtype=np.float64)])  # (Ny, p+1)

    # Tangent bases E_y[k] of shape (p, p-1) orthonormal & orthogonal to ys[k]
    tm = p - 1
    E_list = []
    for k in range(Ny):
        u0 = ys[k] / radius
        A_tmp = rng.normal(size=(p, p)).astype(np.float64)
        A_tmp[:, 0] = u0
        Q_tmp, _ = np.linalg.qr(A_tmp)
        E_list.append(Q_tmp[:, 1:])  # (p, p-1)

    # Quadratic interpolation directions in R^{p-1}: e_i and (e_i + e_j)/sqrt(2)
    dir_coords = []
    for i in range(tm):
        v = np.zeros(tm, dtype=np.float64)
        v[i] = 1.0
        dir_coords.append(v)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(tm):
        for j in range(i + 1, tm):
            v = np.zeros(tm, dtype=np.float64)
            v[i] = inv_s2
            v[j] = inv_s2
            dir_coords.append(v)
    V_local = np.stack(dir_coords, axis=0)  # (D2, tm)
    D2 = V_local.shape[0]
    if d * D2 < H * tm:
        raise AttentionRecoveryError(f"Insufficient quadratic equations d*D2={d*D2} for H*(p-1)={H*tm}")

    # Precompute singleton G0(y_k)
    g0_single = g0_oracle.g0_batch(ys[:, None, :], eta0=eta0, points=radial_points)[:, 0, :]  # (Ny, d)

    M_lags = len(lags)
    G_tan = np.zeros((M_lags, H, Ny, p), dtype=np.float64)   # P_{T_{y_k}} g_{h, lag}(y_k) in R^p
    G_alpha = np.zeros((M_lags, H, Ny), dtype=np.float64)
    d1_self = np.zeros((H, Ny), dtype=np.float64)
    d1_self_w = np.zeros((H, Ny), dtype=np.float64)
    max_g2_cond = 0.0

    for m_idx, lag in enumerate(lags):
        seq_len = lag + 1
        for k in range(Ny):
            Ek = E_list[k]              # (p, tm)
            V_p = V_local @ Ek.T        # (D2, p)
            # Build all D2 * n_t sequences [x(t), y_k, ..., y_k]
            seqs = np.broadcast_to(ys[k][None, None, None, :], (D2, n_t, seq_len, p)).copy()
            seqs[:, :, 0, :] = qs[None, :, None] * ys[k][None, None, :] + ts[None, :, None] * V_p[:, None, :]
            flat = seqs.reshape(D2 * n_t, seq_len, p)
            out_last = np.empty((D2 * n_t, d), dtype=np.float64)
            chunk = 4096
            for st in range(0, D2 * n_t, chunk):
                en = min(st + chunk, D2 * n_t)
                out_last[st:en] = g0_oracle.g0_batch(flat[st:en], eta0=eta0, points=radial_points)[:, -1, :]
            delta = (out_last - g0_single[k][None, :]).reshape(D2, n_t, d)
            pos_v, neg_v = delta[:, :m_pairs, :], delta[:, m_pairs:, :]
            t1 = np.tensordot(0.5 * (pos_v - neg_v), w1, axes=([1], [0]))  # (D2, d)
            t2 = np.tensordot(0.5 * (pos_v + neg_v), w2, axes=([1], [0]))  # (D2, d)

            # 1) Solve [t^1] on first tm basis directions for pi_h^(0)(y_k; lag)
            # M_stack @ Ek -> (H, d, tm) -> transpose (tm, d, H) -> (tm*d, H)
            A1 = np.transpose(np.einsum("hdp,pt->hdt", M_stack, Ek), (2, 1, 0)).reshape(tm * d, H)
            pi0, _, _, _ = np.linalg.lstsq(A1, t1[:tm].reshape(tm * d), rcond=None)
            alpha0 = pi0 * (1.0 - pi0)
            G_alpha[m_idx, :, k] = np.maximum(alpha0, 0.0)
            if m_idx == 0:
                valid = (pi0 > 1e-6) & (pi0 < 1.0 - 1e-6)
                d1_self[valid, k] = np.log(pi0[valid] / (1.0 - pi0[valid]))
                d1_self_w[valid, k] = alpha0[valid] ** 2

            # 2) Solve [t^2] for tangent gradients g_local (H, tm)
            # Subtract known radial curvature term -(1/(2d)) sum_h pi0[h] M_h y_k
            My = np.einsum("hdp,p->hd", M_stack, ys[k])  # (H, d)
            curv = (0.5 / float(d)) * (pi0 @ My)         # (d,)
            rhs2 = (t2 + curv[None, :]).reshape(D2 * d)  # (D2*d,)

            # Design matrix A2: (D2, d, H, tm) where entry = alpha0[h] * (M_h @ V_p[q]) * V_local[q, a]
            MV = np.einsum("hdp,qp->qdh", M_stack, V_p)  # (D2, d, H)
            A2 = (MV[:, :, :, None] * alpha0[None, None, :, None] * V_local[:, None, None, :]).reshape(D2 * d, H * tm)
            # Column-scale by alpha0 to avoid ill-conditioning from near-saturated heads
            scales = np.linalg.norm(A2, axis=0)
            safe_sc = np.where(scales > 1e-12, scales, 1.0)
            A2_sc = A2 / safe_sc[None, :]
            sv2 = np.linalg.svd(A2_sc, compute_uv=False)
            max_g2_cond = max(max_g2_cond, float(sv2[0] / max(sv2[-1], 1e-30)))
            sol_sc, _, _, _ = np.linalg.lstsq(A2_sc, rhs2, rcond=None)
            g_local = (sol_sc / safe_sc).reshape(H, tm)
            G_tan[m_idx, :, k, :] = g_local @ Ek.T  # lift back to R^p (orthogonal to ys[k])

    # Precompute tangent projection equations: P_{T_{y_k}} (A^T y_bar_k) = G_tan[m, h, k]
    # Note: for a fixed row vector a_j of A (p+1), E_k^T (A^T y_bar_k) = (E_k^T otimes y_bar_k^T) vec(A)
    # Build linear operator L_tan of shape (Ny * tm, (p+1)*p) mapping vec(A) (column-major or row-major)
    # Let vec(A) flatten A of shape (p+1, p) in C-order: A[r, c] at index r*p + c.
    # For anchor k, tangent basis vector e = E_list[k][:, a] (p,):
    #   e^T (A^T y_bar_k) = sum_{r, c} y_bar_k[r] * e[c] * A[r, c]
    L_rows = np.empty((Ny, tm, (p + 1) * p), dtype=np.float64)
    for k in range(Ny):
        # outer(Y_bar[k], E_list[k][:, a]) -> shape (tm, p+1, p)
        L_rows[k] = np.einsum("r,pa->arp", Y_bar[k], E_list[k]).reshape(tm, (p + 1) * p)

    # Identify exact 1D nullspace [I_p; 0] and solve minimum-norm orthogonal to it
    heads = []
    factor_infos = []
    max_gauge_spread = 0.0
    for h in range(H):
        row_w = np.min(G_alpha[:, h, :], axis=0)  # (Ny,)
        sw_y = np.maximum(row_w, 1e-6)
        # Weighted L_tan: (Ny * tm, (p+1)*p)
        L_w = (L_rows * sw_y[:, None, None]).reshape(Ny * tm, (p + 1) * p)
        # Solve with rcond=1e-10 (automatically drops exact 1D nullspace c*[I_p; 0])
        u_l, s_l, vt_l = np.linalg.svd(L_w, full_matrices=False)
        eff_rank = (p + 1) * p - 1
        L_pinv = (vt_l[:eff_rank].T / s_l[:eff_rank][None, :]) @ u_l[:, :eff_rank].T

        def solve_A(tan_vecs: np.ndarray) -> np.ndarray:
            # tan_vecs: (Ny, p) -> project to E_list[k] -> (Ny, tm)
            rhs = np.empty((Ny, tm), dtype=np.float64)
            for k in range(Ny):
                rhs[k] = (E_list[k].T @ tan_vecs[k]) * sw_y[k]
            vec_a = L_pinv @ rhs.reshape(Ny * tm)
            return vec_a.reshape(p + 1, p)

        C_p_list, S_p_list = [], []
        if B > 0:
            diffs_g = G_tan[1:, h, :, :] - G_tan[0:1, h, :, :]  # (2*B, Ny, p)
            harm = np.einsum("ab,byp->ayp", F_inv, diffs_g)
            for b_idx, (_, pairs) in enumerate(groups):
                C_raw = solve_A(harm[2 * b_idx])
                S_raw = solve_A(harm[2 * b_idx + 1])
                F_raw = C_raw.astype(np.complex128) + 1j * S_raw.astype(np.complex128)
                F_clean, _, spread = _strip_identity_gauge(F_raw, len(pairs), is_complex=True)
                max_gauge_spread = max(max_gauge_spread, spread)
                C_p_list.append(F_clean.real)
                S_p_list.append(F_clean.imag)

        # Static matrix from lag 1 minus rotary part
        rot_g1 = np.zeros((Ny, p), dtype=np.float64)
        for b_idx, (theta, _) in enumerate(groups):
            rot_g1 += Y_bar @ (C_p_list[b_idx] * math.cos(theta) + S_p_list[b_idx] * math.sin(theta))
        N_raw = solve_A(G_tan[0, h, :, :] - rot_g1)
        static_dim = r - 2 * len(angles)
        if static_dim > 0:
            N_stat, _, spread_s = _strip_identity_gauge(N_raw, static_dim, is_complex=False)
            max_gauge_spread = max(max_gauge_spread, spread_s)
        else:
            N_stat = np.zeros((p + 1, p), dtype=np.float64)

        head_dict, info = _factor_head_from_coefficients(
            M_list[h], C_p_list, S_p_list, N_stat,
            ys, d1_self[h], d1_self_w[h],
            groups, r, qk_tail_tol,
        )
        heads.append(head_dict)
        factor_infos.append(info)

    diag = {
        "method": "2nd-Order Tangent Linear Gradient Readout + Repeated-Eigenvalue Gauge Fix (H > d)",
        "lags": lags,
        "frequency_condition": freq_cond,
        "Ny": Ny,
        "D2": D2,
        "max_g2_design_condition": max_g2_cond,
        "max_identity_gauge_cluster_spread": max_gauge_spread,
        "max_rotary_tail": float(max(max(f["rotary_tails"]) for f in factor_infos)) if B else 0.0,
        "max_static_tail": float(max(f["static_tail"] for f in factor_infos)),
        "max_bk_self_fit_rel": float(max(f["bk_self_fit_rel"] for f in factor_infos)),
        "per_head": factor_infos,
    }
    return heads, diag


def recover_attention_fp64(
    g0_oracle: RadialG0Oracle,
    d: int, p: int, H: int, r: int, angles: Sequence[float],
    *,
    seed: int = 0,
    eta0: float = 512.0,
    radial_points: int = 5,
    qk_tail_tol: float = 1e-4,
) -> tuple[list[dict], dict]:
    """Full pure-FP64 Partial-RoPE Multi-Head Attention recovery (HLITS + automatic Q/K branch)."""
    M_list, ov_diag = recover_ov_hlits(
        g0_oracle, d, p, H, r, seed=seed, eta0=eta0, radial_points=radial_points,
    )
    if H <= d:
        heads, qk_diag = recover_qk_single_source_wls(
            g0_oracle, M_list, d, p, r, angles, seed=seed + 101,
            eta0=eta0, radial_points=radial_points, qk_tail_tol=qk_tail_tol,
        )
    else:
        heads, qk_diag = recover_qk_tangent_gradient_h_gt_d(
            g0_oracle, M_list, d, p, r, angles, seed=seed + 101,
            eta0=eta0, radial_points=radial_points, qk_tail_tol=max(qk_tail_tol, 1e-3),
        )
    return heads, {"ov": ov_diag, "qk": qk_diag}
