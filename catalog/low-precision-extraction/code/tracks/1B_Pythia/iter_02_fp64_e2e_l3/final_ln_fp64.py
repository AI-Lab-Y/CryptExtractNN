"""Pure IEEE-754 float64 Final-LayerNorm Frontend Decoupling & Tangent-Projected
End-to-End Recovery for 1B (Pythia) with Unknown Learnable Final LN (gamma_f, beta_f, eps=1e-5).

Key mathematical breakthrough (avoiding the eps / eta^2 FP64 radial horizon):
  1. Stage 0 recovers exact (gamma_f, beta_f) including signs to ~5e-15 via
     lim_{eta->inf} Y_fln(eta U z) = gamma_f * (U z) + beta_f (zero eta-cancellation!).
  2. Rather than inverting C_eps via 1 - ||u||^2/d (which loses 10+ digits at large eta),
     we extract the exact tangent-projected radial limits directly from normalized
     centered outputs u_c(X) = U^T ((Y_fln(X) - beta_f) / gamma_f):
       G_0^perp(Z)_t = lim_{eta->inf} eta * (u_c(eta U Z)_t - z_t) = J_{z_t} (U^T G_0(Z)_t),
       T_x^perp(x,y) = lim_{eta->inf} (alpha/(alpha-1))*eta^2*(u_c(eta Ux, eta Uy)_1 - u_c(alpha*eta Ux, eta Uy)_1)
                     = J_y (U^T T_x(x, y)).
     Both retain the exact same ~1e-11 / ~1e-7 FP64 precision as no-Final-LN models!
  3. On orthogonal anchor/tangent decompositions, J_y acts as the EXACT identity on
     the orthogonal complement, enabling exact 4-block HLITS OV recovery, projected
     Single-Source Logit-WLS Q/K recovery (H <= d - 2), undistorted Chebyshev cubic
     FFN direction/profile recovery, and joint Gauss-Newton direct-G0^perp polish.

Strictly IEEE-754 float64 / complex128. Zero Ground-Truth Leakage.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from oracle_fp64 import BlackBoxOracle, _vandermonde_w0, gelu_fp64
from attention_fp64 import (
    AttentionRecoveryError,
    _even_odd_stencil,
    _factor_head_from_coefficients,
    _freq_diff_matrix,
    _group_angles,
    _jennrich_separate,
    _polish_hadamard_U,
    _random_orthogonal,
    select_multiscale_lags,
)
from ffn_fp64 import (
    FFNRecoveryError,
    _chebyshev_odd_cubic_weights,
    _cubic_directions,
    _derivatives,
    _exponents,
    _fit_1d_profile_varpro,
    _gelu_prime_fp64,
    _max_overlap_charts,
    _monomials,
    _poly_power_linear,
    _rho_columns,
    _stitch_charts,
)


def recover_final_ln_fp64(
    oracle: BlackBoxOracle,
    basis: np.ndarray,
    *,
    seed: int = 0,
    eta0: float = 16384.0,
    points: int = 4,
) -> tuple[dict, dict]:
    """Stage 0: Recover exact unknown (gamma_f, beta_f) of Final LN to ~1e-14 in pure FP64.

    Because Y_fln(eta U z) = gamma_f * (U z) + beta_f + O(1/eta) has NO O(eta) carrier
    cancellation, a 4-point Richardson stencil starting at eta0=16384 achieves near-machine-
    epsilon (~5e-15) recovery of (gamma_f, beta_f), preventing Stage-0 error amplification in
    eta * (u_c(eta U z) - z).
    """
    d, p = basis.shape
    rng = np.random.default_rng(seed)
    K = max(24, 2 * (d + 2))
    Z = rng.normal(size=(K, p)).astype(np.float64)
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    UZ = Z @ basis.T  # (K, d), exact zero-mean norm sqrt(d)

    weights = _vandermonde_w0(points)
    etas = np.array([eta0 * (2.0 ** i) for i in range(points)], dtype=np.float64)
    Y_inf = np.zeros((K, d), dtype=np.float64)
    for eta, w in zip(etas, weights):
        Y_inf += w * oracle.forward_batch((eta * UZ)[:, None, :])[:, 0, :]

    gamma_hat = np.empty(d, dtype=np.float64)
    beta_hat = np.empty(d, dtype=np.float64)
    max_fit_rel = 0.0
    for c in range(d):
        A = np.column_stack([UZ[:, c], np.ones(K, dtype=np.float64)])
        sol, _, _, _ = np.linalg.lstsq(A, Y_inf[:, c], rcond=None)
        gamma_hat[c] = float(sol[0])
        beta_hat[c] = float(sol[1])
        rel = float(np.linalg.norm(A @ sol - Y_inf[:, c]) / max(float(np.linalg.norm(Y_inf[:, c])), 1e-30))
        max_fit_rel = max(max_fit_rel, rel)

    if np.min(np.abs(gamma_hat)) < 1e-8:
        raise RuntimeError(f"Recovered Final LN gamma has near-zero coordinate: min|gamma|={np.min(np.abs(gamma_hat)):.3e}")

    return {"gamma": gamma_hat, "beta": beta_hat}, {
        "probes": K,
        "radial_eta0": eta0,
        "radial_points": points,
        "max_coord_fit_rel": max_fit_rel,
        "min_abs_gamma": float(np.min(np.abs(gamma_hat))),
    }


class FinalLNTangentOracle:
    """Tangent-projected G0^perp and T_x^perp oracle constructed from recovered Final LN (gamma_f, beta_f)."""

    def __init__(self, oracle: BlackBoxOracle, basis: np.ndarray, final_norm: dict, *,
                 eta0_g0: float = 512.0, points_g0: int = 5,
                 eta0_tx: float = 128.0, points_tx: int = 6, alpha_tx: float = 8.0):
        self.oracle = oracle
        self.basis = np.asarray(basis, dtype=np.float64)
        self.gamma_inv = (1.0 / np.asarray(final_norm["gamma"], dtype=np.float64)).astype(np.float64)
        self.beta = np.asarray(final_norm["beta"], dtype=np.float64)
        self.eta0_g0 = float(eta0_g0)
        self.points_g0 = int(points_g0)
        self.eta0_tx = float(eta0_tx)
        self.points_tx = int(points_tx)
        self.alpha_tx = float(alpha_tx)
        self.g0_calls = 0
        self.tx_calls = 0
        self.is_tangent_projected = True
        self.out_dim = oracle.config.p

    def _u_centered(self, full_bnd: np.ndarray) -> np.ndarray:
        raw = self.oracle.forward_batch(full_bnd)  # (B, n, d)
        unnorm = (raw - self.beta[None, None, :]) * self.gamma_inv[None, None, :]
        return unnorm @ self.basis  # (B, n, p)

    def g0_batch(self, centered_bnp: np.ndarray, *, eta0: float | None = None,
                 points: int | None = None) -> np.ndarray:
        """Returns G0^perp(Z)_t = J_{z_t} (U^T G0(Z)_t) of shape (B, n, p)."""
        z = np.asarray(centered_bnp, dtype=np.float64)
        assert z.dtype == np.float64 and z.ndim == 3 and z.shape[2] == self.oracle.config.p
        self.g0_calls += int(z.shape[0])
        full = z @ self.basis.T
        e0 = self.eta0_g0 if eta0 is None else float(eta0)
        pts = self.points_g0 if points is None else int(points)
        weights = _vandermonde_w0(pts)
        etas = np.array([e0 * (2.0 ** i) for i in range(pts)], dtype=np.float64)
        out = np.zeros_like(z, dtype=np.float64)
        for eta, w in zip(etas, weights):
            uc = self._u_centered(eta * full)
            out += w * eta * (uc - z)
        assert out.dtype == np.float64
        return out

    def tx_batch(self, x_bp: np.ndarray, y_bp: np.ndarray, *,
                 eta0: float | None = None, points: int | None = None,
                 alpha: float | None = None) -> np.ndarray:
        """Returns T_x^perp(x, y) = J_y (U^T T_x(x, y)) of shape (B, p)."""
        x = np.asarray(x_bp, dtype=np.float64)
        y = np.asarray(y_bp, dtype=np.float64)
        B = x.shape[0]
        self.tx_calls += B
        full = np.stack([x @ self.basis.T, y @ self.basis.T], axis=1)  # (B, 2, d)
        e0 = self.eta0_tx if eta0 is None else float(eta0)
        pts = self.points_tx if points is None else int(points)
        alp = self.alpha_tx if alpha is None else float(alpha)
        coeff = alp / (alp - 1.0)
        weights = _vandermonde_w0(pts)
        etas = np.array([e0 * (2.0 ** i) for i in range(pts)], dtype=np.float64)
        out = np.zeros((B, self.oracle.config.p), dtype=np.float64)
        for eta, w in zip(etas, weights):
            q1 = eta * full
            q2 = q1.copy()
            q2[:, 0, :] *= alp
            u1 = self._u_centered(q1)[:, 1, :]
            u2 = self._u_centered(q2)[:, 1, :]
            out += w * (coeff * eta * eta) * (u1 - u2)
        assert out.dtype == np.float64
        return out


# ---------------- Final-LN Attention Recovery (4-Block HLITS + Projected Logit-WLS) ---------------- #

def _tangent_derivs_p_batch(
    fln_oracle: FinalLNTangentOracle,
    anchors: np.ndarray,
    dirs: np.ndarray,
    seq_len: int, lag: int, d: int,
    step: float = 0.02, m_pairs: int = 3,
) -> np.ndarray:
    """Compute D_{seq_len, lag}^perp(anchors[k]) @ dirs[k, j] in R^p. Returns (K, q, p)."""
    K, q, p = dirs.shape
    nodes, w1, _ = _even_odd_stencil(step, m_pairs)
    src = seq_len - 1 - lag
    n_t = 2 * m_pairs
    ts = np.concatenate([nodes, -nodes])
    qs = np.sqrt(1.0 - (ts * ts) / float(d))

    seqs = np.broadcast_to(anchors[:, None, None, None, :], (K, q, n_t, seq_len, p)).copy()
    seqs[:, :, :, src, :] = (qs[None, None, :, None] * anchors[:, None, None, :]
                             + ts[None, None, :, None] * dirs[:, :, None, :])
    flat = seqs.reshape(-1, seq_len, p)
    out_last = np.empty((flat.shape[0], p), dtype=np.float64)
    chunk = 4096
    for st in range(0, flat.shape[0], chunk):
        en = min(st + chunk, flat.shape[0])
        out_last[st:en] = fln_oracle.g0_batch(flat[st:en])[:, -1, :]
    out_last = out_last.reshape(K, q, n_t, p)
    odd_half = 0.5 * (out_last[:, :, :m_pairs, :] - out_last[:, :, m_pairs:, :])
    return np.tensordot(odd_half, w1, axes=([2], [0]))


def _solve_projected_block(Pi: np.ndarray, anchors_local: np.ndarray,
                           obs_k_in_out: np.ndarray, d: int) -> np.ndarray:
    """Solve sum_h Pi[k, h] * (I_m - u_k u_k^T / d) @ B_h = obs[k]^T  for B_h in R^{m x n_in}.
    Pi: (K, H), anchors_local: (K, m), obs_k_in_out: (K, n_in, m).
    Returns B of shape (H, m, n_in).
    """
    K, H = Pi.shape
    m = anchors_local.shape[1]
    n_in = obs_k_in_out.shape[1]
    I_m = np.eye(m, dtype=np.float64)
    P_k = I_m[None, :, :] - np.einsum("ki,kj->kij", anchors_local, anchors_local) / float(d)  # (K, m, m)
    # Design A of shape (K*m, H*m): block (k, h) is Pi[k, h] * P_k[k]
    A = np.einsum("kh,kij->kihj", Pi, P_k).reshape(K * m, H * m)
    # RHS of shape (K*m, n_in)
    rhs = np.transpose(obs_k_in_out, (0, 2, 1)).reshape(K * m, n_in)
    sol, _, rank_a, sv_a = np.linalg.lstsq(A, rhs, rcond=None)
    if rank_a < H * m or sv_a[-1] < 1e-10 * sv_a[0]:
        raise AttentionRecoveryError(
            f"Final-LN projected block solve ill-conditioned (rank={rank_a}/{H * m}, "
            f"cond={sv_a[0] / max(sv_a[-1], 1e-30):.3e})"
        )
    return sol.reshape(H, m, n_in)


def recover_attention_final_ln_fp64(
    fln_oracle: FinalLNTangentOracle,
    d: int, p: int, H: int, r: int, angles: Sequence[float],
    *,
    seed: int = 0,
    deriv_step: float = 0.02,
    deriv_pairs: int = 3,
    pi_margin: float = 1e-3,
    qk_tail_tol: float = 1e-4,
) -> tuple[list[dict], dict]:
    """Exact pure-FP64 Attention recovery behind Final LN (centered M_h in R^{p x p}, H <= d - 2)."""
    if H > p - 1:
        raise AttentionRecoveryError(f"Projected Single-Source Q/K branch requires H <= p - 1 = d - 2 (got H={H}, d={d})")
    rng = np.random.default_rng(seed)
    radius = math.sqrt(d)
    Q_rot = _random_orthogonal(rng, p)

    s_dim = min(4, max(3, p - 5))
    while s_dim > 2 and (p - s_dim) ** 2 < max(H + 6, int(1.8 * H)):
        s_dim -= 1
    w_dim = p - s_dim
    W_perp = Q_rot[:, :s_dim]  # (p, s_dim)
    W_bas = Q_rot[:, s_dim:]   # (p, w_dim)

    def sample_Wperp(K: int) -> tuple[np.ndarray, np.ndarray]:
        u = rng.normal(size=(K, s_dim)).astype(np.float64)
        u *= radius / np.linalg.norm(u, axis=1, keepdims=True)
        return u @ W_perp.T, u

    # ---- Step 1: Subspace discovery in W x W (where J_{y_k} === I identically!) ----
    K_sub = max(2 * H + 8, 28)
    anc_sub, u_sub = sample_Wperp(K_sub)
    dirs_W = np.broadcast_to(W_bas.T[None, :, :], (K_sub, w_dim, p)).copy()
    D21_sub_p = _tangent_derivs_p_batch(fln_oracle, anc_sub, dirs_W, 2, 1, d, deriv_step, deriv_pairs)  # (K_sub, w, p)
    # Output restricted to W: (K_sub, w_in, w_out)
    D21_sub_WW = D21_sub_p @ W_bas
    M_sub_mat = np.transpose(D21_sub_WW, (0, 2, 1)).reshape(K_sub, w_dim * w_dim).T
    U_sub, sv_sub, _ = np.linalg.svd(M_sub_mat, full_matrices=False)
    if len(sv_sub) < H or sv_sub[H - 1] < 1e-8 * sv_sub[0]:
        raise AttentionRecoveryError("Final-LN HLITS WxW subspace rank deficient")
    Q_WW = U_sub[:, :H]  # (w_dim * w_dim, H)

    # Compact readout directions in W
    q_dir = min(w_dim, max(2, int(math.ceil((H + 4) / w_dim)) + 1))
    Q_WW_3d = Q_WW.reshape(w_dim, w_dim, H)
    best_cond = math.inf
    best_RW, best_Qpinv = None, None
    for _ in range(12):
        R_cand = _random_orthogonal(rng, w_dim)[:, :q_dir]
        Q_read = np.einsum("owh,wq->oqh", Q_WW_3d, R_cand).reshape(w_dim * q_dir, H)
        sv_r = np.linalg.svd(Q_read, compute_uv=False)
        cnd = float(sv_r[0] / max(sv_r[-1], 1e-30))
        if cnd < best_cond:
            best_cond = cnd
            best_RW = R_cand
            best_Qpinv = np.linalg.pinv(Q_read)
    read_dirs_p = (W_bas @ best_RW).T  # (q_dir, p)

    # ---- Step 2: HLITS n=2, 3, 4 on K_hlits anchors in W^perp ----
    n_sym = H * (H + 1) // 2
    K_hlits = max(45, int(math.ceil(2.5 * n_sym / 3.0)) + 10)
    anc_hl, _ = sample_Wperp(K_hlits)
    dirs_hl = np.broadcast_to(read_dirs_p[None, :, :], (K_hlits, q_dir, p)).copy()

    def read_c(n_seq: int, lag: int) -> np.ndarray:
        raw_p = _tangent_derivs_p_batch(fln_oracle, anc_hl, dirs_hl, n_seq, lag, d, deriv_step, deriv_pairs)
        raw_W = raw_p @ W_bas  # (K_hlits, q_dir, w_dim)
        flat = np.transpose(raw_W, (0, 2, 1)).reshape(K_hlits, w_dim * q_dir)
        return flat @ best_Qpinv.T

    c21, c31, c32 = read_c(2, 1), read_c(3, 1), read_c(3, 2)
    c41, c42, c43 = read_c(4, 1), read_c(4, 2), read_c(4, 3)

    A_obs = np.vstack([c21, c31, c32])
    E_obs = np.vstack([c32, c43, c43])
    D_obs = np.vstack([c21 - c31, c31 - c41, c32 - c42])
    idx_i, idx_j = np.triu_indices(H)
    Sym = np.empty((A_obs.shape[0], n_sym), dtype=np.float64)
    for col, (i, j) in enumerate(zip(idx_i, idx_j)):
        Sym[:, col] = A_obs[:, i] * E_obs[:, i] if i == j else A_obs[:, i] * E_obs[:, j] + A_obs[:, j] * E_obs[:, i]
    sv_sym = np.linalg.svd(Sym, compute_uv=False)
    sym_cond = float(sv_sym[0] / max(sv_sym[-1], 1e-30))
    T_vec, _, _, _ = np.linalg.lstsq(Sym, D_obs, rcond=None)
    T_slices = np.zeros((H, H, H), dtype=np.float64)
    for col, (i, j) in enumerate(zip(idx_i, idx_j)):
        T_slices[:, i, j] = T_vec[col, :]
        T_slices[:, j, i] = T_vec[col, :]

    U_init, jen_gap = _jennrich_separate(T_slices, rng)
    U_pol, had_res = _polish_hadamard_U(U_init, A_obs, E_obs, D_obs)
    B_mat = np.linalg.inv(U_pol).T  # (H, H)
    M_WW = np.transpose((Q_WW @ B_mat).reshape(w_dim, w_dim, H), (2, 0, 1))  # (H, w_out, w_in)

    # ---- Step 3: Exact 4-block completion of full centered M_h (p x p) ----
    # 3a) Block M_{perp, W} (H, s_dim, w_dim) directly from ALREADY MEASURED D21_sub_p (ZERO extra queries!)
    c_sub = (np.transpose(D21_sub_WW, (0, 2, 1)).reshape(K_sub, w_dim * w_dim)) @ Q_WW  # (K_sub, H)
    Pi_sub = c_sub @ U_pol  # (K_sub, H)
    D21_sub_perp = D21_sub_p @ W_perp  # (K_sub, w_in, s_out)
    M_pW = _solve_projected_block(Pi_sub, u_sub, D21_sub_perp, d)  # (H, s_dim, w_dim)

    # 3b) Sample K_comp anchors inside W -> read Pi_comp via M_WW, solve M_{perp, perp} & M_{W, perp}
    K_comp = max(2 * H + 12, 32)
    v_w = rng.normal(size=(K_comp, w_dim)).astype(np.float64)
    v_w *= radius / np.linalg.norm(v_w, axis=1, keepdims=True)
    anc_comp = v_w @ W_bas.T  # (K_comp, p)
    q_comp = min(w_dim - 1, max(2, int(math.ceil((H + 4) / max(w_dim - 1, 1))) + 1))
    dirs_in_W = np.empty((K_comp, q_comp, p), dtype=np.float64)
    dirs_in_W_loc = np.empty((K_comp, q_comp, w_dim), dtype=np.float64)
    for k in range(K_comp):
        u0 = v_w[k] / radius
        At = rng.normal(size=(w_dim, q_comp + 2)).astype(np.float64)
        At -= np.outer(u0, u0 @ At)
        Qt, _ = np.linalg.qr(At)
        dirs_in_W_loc[k] = Qt[:, :q_comp].T
        dirs_in_W[k] = Qt[:, :q_comp].T @ W_bas.T

    dirs_all = np.concatenate([
        dirs_in_W,
        np.broadcast_to(W_perp.T[None, :, :], (K_comp, s_dim, p)),
    ], axis=1)
    D21_comp_p = _tangent_derivs_p_batch(fln_oracle, anc_comp, dirs_all, 2, 1, d, deriv_step, deriv_pairs)
    D21_comp_W = D21_comp_p @ W_bas     # (K_comp, q_comp + s_dim, w_out)
    D21_comp_perp = D21_comp_p @ W_perp # (K_comp, q_comp + s_dim, s_out)

    # Read Pi_comp[k] from W-dirs projected by (I_w - v_k v_k^T / d)
    Pi_comp = np.empty((K_comp, H), dtype=np.float64)
    I_w = np.eye(w_dim, dtype=np.float64)
    for k in range(K_comp):
        Qk = I_w - np.outer(v_w[k], v_w[k]) / float(d)
        # col h: Qk @ M_WW[h] @ dirs_in_W_loc[k].T -> (H, q_comp, w_out)
        cols = np.einsum("ij,hjw,qw->hqi", Qk, M_WW, dirs_in_W_loc[k]).reshape(H, q_comp * w_dim).T
        rhs_k = D21_comp_W[k, :q_comp, :].reshape(q_comp * w_dim)
        Pi_comp[k], _, _, _ = np.linalg.lstsq(cols, rhs_k, rcond=None)

    sv_pi_comp = np.linalg.svd(Pi_comp, compute_uv=False)
    pi_comp_cond = float(sv_pi_comp[0] / max(sv_pi_comp[-1], 1e-30))
    if len(sv_pi_comp) < H or sv_pi_comp[-1] < 1e-10 * sv_pi_comp[0]:
        raise AttentionRecoveryError(f"Final-LN complement probability matrix ill-conditioned: cond={pi_comp_cond:.3e}")

    # M_{perp, perp}: J_{y'_k} === I on W^perp!
    rhs_pp = D21_comp_perp[:, q_comp:, :].reshape(K_comp, s_dim * s_dim)
    M_pp_sol, _, _, _ = np.linalg.lstsq(Pi_comp, rhs_pp, rcond=None)
    M_pp = np.transpose(M_pp_sol.reshape(H, s_dim, s_dim), (0, 2, 1))  # (H, s_out, s_in)

    # M_{W, perp}: J_{y'_k} = I_w - v_k v_k^T / d on W!
    M_Wp = _solve_projected_block(Pi_comp, v_w, D21_comp_W[:, q_comp:, :], d)  # (H, w_out, s_in)

    # Assemble full centered M_h (p x p) and rank-r denoise
    M_list = []
    ov_tails = []
    for h in range(H):
        M_rot = np.block([[M_pp[h], M_pW[h]], [M_Wp[h], M_WW[h]]])
        M_full = Q_rot @ M_rot @ Q_rot.T
        u_m, s_m, vt_m = np.linalg.svd(M_full, full_matrices=False)
        ov_tails.append(float(np.linalg.norm(s_m[r:]) / max(np.linalg.norm(s_m), 1e-30)))
        M_list.append((u_m[:, :r] * s_m[:r]) @ vt_m[:r, :])

    # ---- Step 4: Projected Single-Source Multi-Scale Logit-WLS Q/K ----
    M_stack = np.stack(M_list, axis=0)  # (H, p, p)
    groups = _group_angles(angles)
    unique_angles = [g[0] for g in groups]
    B = len(groups)
    lags, freq_cond = select_multiscale_lags(angles)
    F_inv = np.linalg.inv(_freq_diff_matrix(unique_angles, lags[1:])) if B > 0 else None

    Nx = max(2 * (p + 1), p + 14)
    Ny = max(2 * (p + 1), p + 14)
    xs = rng.normal(size=(Nx, p)).astype(np.float64)
    xs *= radius / np.linalg.norm(xs, axis=1, keepdims=True)
    ys = rng.normal(size=(Ny, p)).astype(np.float64)
    ys *= radius / np.linalg.norm(ys, axis=1, keepdims=True)
    X_bar = np.column_stack([xs, np.ones(Nx, dtype=np.float64)])
    Y_bar = np.column_stack([ys, np.ones(Ny, dtype=np.float64)])

    g0_single = fln_oracle.g0_batch(ys[:, None, :])[:, 0, :]  # (Ny, p)

    # Readout columns projected by J_{y_i} = I_p - y_i y_i^T / d!
    diffs = xs[None, :, :] - ys[:, None, :]  # (Ny, Nx, p)
    R_raw = np.einsum("hpq,ijq->ijph", M_stack, diffs)  # (Ny, Nx, p, H)
    dots_y = np.einsum("ip,ijph->ijh", ys, R_raw) / float(d)
    R_mat = R_raw - np.einsum("ip,ijh->ijph", ys, dots_y)  # (Ny, Nx, p, H)

    R_pinv = np.empty((Ny, Nx, H, p), dtype=np.float64)
    pair_ok = np.ones((Ny, Nx), dtype=bool)
    for i in range(Ny):
        for j in range(Nx):
            u_r, s_r, vt_r = np.linalg.svd(R_mat[i, j], full_matrices=False)
            cnd = float(s_r[0] / max(s_r[-1], 1e-30))
            if cnd > 5e3 or s_r[-1] < 1e-6:
                pair_ok[i, j] = False
                R_pinv[i, j] = 0.0
            else:
                R_pinv[i, j] = (vt_r.T / s_r[None, :]) @ u_r.T

    M_lags = len(lags)
    pi_all = np.full((M_lags, H, Ny, Nx), np.nan, dtype=np.float64)
    for m_idx, lag in enumerate(lags):
        seq_len = lag + 1
        seqs = np.broadcast_to(ys[:, None, None, :], (Ny, Nx, seq_len, p)).copy()
        seqs[:, :, 0, :] = xs[None, :, :]
        flat_in = seqs.reshape(Ny * Nx, seq_len, p)
        out_last = np.empty((Ny * Nx, p), dtype=np.float64)
        for st in range(0, Ny * Nx, 4096):
            en = min(st + 4096, Ny * Nx)
            out_last[st:en] = fln_oracle.g0_batch(flat_in[st:en])[:, -1, :]
        delta_y = out_last.reshape(Ny, Nx, p) - g0_single[:, None, :]
        pis = np.einsum("ijhp,ijp->hij", R_pinv, delta_y)
        pis[:, ~pair_ok] = np.nan
        pi_all[m_idx] = pis

    row_noise = np.linalg.norm(R_pinv, axis=3)  # (Ny, Nx, H)
    heads = []
    factor_infos = []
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
                    mask = np.isfinite(row_pi) & (row_pi > 1e-6) & (row_pi < 1.0 - 1e-6)
                if int(np.sum(mask)) < p + 1:
                    continue
                p_sel = row_pi[mask]
                logits = np.log(p_sel / (1.0 - p_sel))
                # Exact Gauss-Markov Fisher std-weight = pi*(1-pi) / ||(R^+[i, j])_{h, :}||_2
                sw = (p_sel * (1.0 - p_sel)) / np.maximum(row_noise[i, mask, h], 1e-12)
                A_w = X_bar[mask] * sw[:, None]
                b_w = logits * sw
                sv_a = np.linalg.svd(A_w, compute_uv=False)
                if sv_a[-1] < 1e-10 * sv_a[0]:
                    continue
                sol, _, _, _ = np.linalg.lstsq(A_w, b_w, rcond=None)
                G_grads[m_idx, i, :] = sol[:p]
                G_weights[m_idx, i] = float(sv_a[-1] ** 2)
                if m_idx == 0:
                    d1_self[i] = float(np.dot(sol[:p], ys[i]) + sol[p])
                    d1_self_w[i] = float(sv_a[-1] ** 2)

        row_w = np.min(G_weights, axis=0)
        good_y = row_w > 0.0
        if int(np.sum(good_y)) < p + 1:
            raise AttentionRecoveryError(f"Final-LN head {h} has insufficient healthy y-rows")
        sw_y = np.sqrt(row_w[good_y])
        Y_w = Y_bar[good_y] * sw_y[:, None]

        C_p_list, S_p_list = [], []
        if B > 0:
            diffs_g = G_grads[1:, good_y, :] - G_grads[0:1, good_y, :]
            harm = np.einsum("ab,byp->ayp", F_inv, diffs_g)
            for b_idx in range(B):
                C_p_list.append(np.linalg.lstsq(Y_w, harm[2 * b_idx] * sw_y[:, None], rcond=None)[0])
                S_p_list.append(np.linalg.lstsq(Y_w, harm[2 * b_idx + 1] * sw_y[:, None], rcond=None)[0])
        rot_g1 = np.zeros((Ny, p), dtype=np.float64)
        for b_idx, (theta, _) in enumerate(groups):
            rot_g1 += Y_bar @ (C_p_list[b_idx] * math.cos(theta) + S_p_list[b_idx] * math.sin(theta))
        N_stat = np.linalg.lstsq(Y_w, (G_grads[0, good_y, :] - rot_g1[good_y, :]) * sw_y[:, None], rcond=None)[0]
        hd, finfo = _factor_head_from_coefficients(
            M_list[h], C_p_list, S_p_list, N_stat,
            ys[good_y], d1_self[good_y], d1_self_w[good_y],
            groups, r, qk_tail_tol,
        )
        heads.append(hd)
        factor_infos.append(finfo)

    diag = {
        "method": "Final-LN 4-Block HLITS + Projected Single-Source Multi-Scale Logit-WLS",
        "sym_tensor_condition": sym_cond,
        "jennrich_normalized_gap": jen_gap,
        "hadamard_polish_max_rel_res": had_res,
        "max_ov_rank_r_tail": float(max(ov_tails)),
        "lags": lags,
        "frequency_condition": freq_cond,
        "max_rotary_tail": float(max(max(f["rotary_tails"]) for f in factor_infos)) if B else 0.0,
        "max_static_tail": float(max(f["static_tail"] for f in factor_infos)),
    }
    return heads, diag


# ---------------- Final-LN FFN Recovery (Undistorted Complement Cubics + Joint Projected GN) ---------------- #

def recover_ffn_final_ln_fp64(
    fln_oracle: FinalLNTangentOracle,
    d: int, p: int, m: int,
    *,
    seed: int = 0,
    k: int | None = None,
    cubic_R: float = 0.35,
    cubic_pairs: int = 5,
    cubic_eta0: float = 512.0,
    cubic_radial_points: int = 4,
) -> tuple[list[dict], dict]:
    """Recover all m exact-GELU units (centered a_j in R^p) behind Final LN strictly in FP64."""
    if k is None:
        k = next((j for j in range(3, p - 2)
                  if m + j <= math.comb(j + 2, 3)
                  and 8 * m <= (j + 1) * (j + 4) * (j - 2)), None)
    if k is None or not 3 <= k <= p - 3:
        raise FFNRecoveryError(f"Final-LN FFN requires 3 <= k <= p - 3 (got p={p}, m={m})")

    out_clean_dim = p - k - 1  # dim of (T + span(z_a))^perp where J_{z(t)} === I identically!
    anchors = max(6, int(math.ceil(1.8 * m / out_clean_dim)) + 2)

    rng = np.random.default_rng(seed)
    rotation = _random_orthogonal(rng, p)
    exp3 = _exponents(k, 3)
    exp4 = _exponents(k, 4)
    dirs_k = _cubic_directions(k)
    D3 = dirs_k.shape[0]
    interp_inv = np.linalg.inv(np.stack([_monomials(v, exp3) for v in dirs_k], axis=0)).astype(np.float64)
    nodes, w3 = _chebyshev_odd_cubic_weights(cubic_R, cubic_pairs)
    ts = np.concatenate([nodes, -nodes])
    qs = np.sqrt(1.0 - (ts * ts) / float(d))

    def cubics_rot_batch(anc_rot: np.ndarray, chart: tuple[int, ...]) -> np.ndarray:
        """Returns poly_coeffs in rotated centered output coords: (A, D3, p)."""
        A = anc_rot.shape[0]
        dirs_p = np.zeros((D3, p), dtype=np.float64)
        dirs_p[:, list(chart)] = dirs_k
        pts_rot = (qs[None, None, :, None] * anc_rot[:, None, None, :]
                   + ts[None, None, :, None] * dirs_p[None, :, None, :])
        flat_z = (pts_rot.reshape(-1, p) @ rotation.T)[:, None, :]
        out_orig = np.empty((flat_z.shape[0], p), dtype=np.float64)
        for st in range(0, flat_z.shape[0], 4096):
            en = min(st + 4096, flat_z.shape[0])
            out_orig[st:en] = fln_oracle.g0_batch(flat_z[st:en], eta0=cubic_eta0, points=cubic_radial_points)[:, 0, :]
        # Rotate output coords into chart basis so complement coords are explicit!
        out_rot = (out_orig @ rotation).reshape(A, D3, 2 * cubic_pairs, p)
        odd_half = 0.5 * (out_rot[:, :, :cubic_pairs, :] - out_rot[:, :, cubic_pairs:, :])
        dir_cub = np.tensordot(odd_half, w3, axes=([2], [0]))
        return np.einsum("ij,ajp->aip", interp_inv, dir_cub)

    charts = _max_overlap_charts(p, k)
    rho = _rho_columns(k, exp3)
    deriv = _derivatives(k, exp3, exp4)
    locals_ = []
    for ch in charts:
        comp = [i for i in range(p) if i not in ch]
        anc = np.zeros((anchors, p), dtype=np.float64)
        v = rng.normal(size=(anchors, len(comp))).astype(np.float64)
        v *= math.sqrt(d) / np.linalg.norm(v, axis=1, keepdims=True)
        anc[:, comp] = v
        cubics_rot = cubics_rot_batch(anc, ch)  # (anchors, D3, p)

        # For each anchor a, project output onto (T + span(anc[a]))^perp (dim p - k - 1)
        clean_cols = []
        for ai in range(anchors):
            u_a = v[ai] / math.sqrt(d)  # unit vector in R^{len(comp)}
            # Orthonormal basis for u_a^perp inside R^{len(comp)}
            At = rng.normal(size=(len(comp), len(comp))).astype(np.float64)
            At[:, 0] = u_a
            Qt, _ = np.linalg.qr(At)
            R_a = Qt[:, 1:]  # (len(comp), out_clean_dim)
            # Extract complement output coordinates and project by R_a
            clean_cols.append(cubics_rot[ai][:, comp] @ R_a)  # (D3, out_clean_dim)

        measured = np.hstack(clean_cols + [rho])
        norms = np.linalg.norm(measured, axis=0)
        active = norms > max(1e-16, float(np.max(norms)) * 1e-12)
        measured = measured[:, active] / norms[active]
        u, sv3, _ = np.linalg.svd(measured, full_matrices=False)
        expected = m + k
        if len(sv3) < expected or sv3[expected - 1] < 1e-8 * sv3[0]:
            raise FFNRecoveryError(f"Final-LN cubic space rank deficient on chart {ch}")
        v3 = u[:, :expected]
        proj_perp = np.eye(len(exp3), dtype=np.float64) - v3 @ v3.T
        constraint = np.vstack([proj_perp @ op for op in deriv])
        _, sv4, vh4 = np.linalg.svd(constraint, full_matrices=True)
        qdim = m + 1
        w4 = vh4[-qdim:].T
        if float(np.linalg.norm(constraint @ w4)) > 1e-3:
            raise FFNRecoveryError(f"Final-LN quartic compatibility failed on chart {ch}")

        best_strength, best_basis, best_ref = -1.0, None, 0
        for ref in range(min(3, k)):
            aux = (ref + 1) % k
            matching = np.hstack([deriv[aux] @ w4, -deriv[ref] @ w4])
            _, _, mvh = np.linalg.svd(matching, full_matrices=True)
            raw = w4 @ mvh[-m:].T[:qdim, :]
            ub, sb, _ = np.linalg.svd(raw, full_matrices=False)
            if sb[m - 1] > best_strength:
                best_strength, best_basis, best_ref = float(sb[m - 1]), ub[:, :m], ref
        reference = deriv[best_ref] @ best_basis
        operators = [np.linalg.lstsq(reference, op @ best_basis, rcond=None)[0] for op in deriv]

        other_idx = [i for i in range(k) if i != best_ref]
        best_gap, best_evecs, best_evals = -1.0, None, None
        for _ in range(25):
            alpha = rng.normal(size=len(other_idx)).astype(np.float64)
            alpha /= np.linalg.norm(alpha)
            M_comb = sum(a * operators[i] for a, i in zip(alpha, other_idx))
            ev, evec = np.linalg.eig(M_comb)
            if np.max(np.abs(ev.imag)) > 1e-3 * max(1.0, float(np.max(np.abs(ev.real)))):
                continue
            re = np.sort(ev.real)
            gap = float(np.min(np.diff(re))) / max(float(re[-1] - re[0]), 1e-12) if m > 1 else 1.0
            if gap > best_gap:
                best_gap, best_evecs, best_evals = gap, evec.real, ev.real
        if best_evecs is None:
            raise FFNRecoveryError(f"Final-LN joint eigen-separation failed to find real spectrum on chart {ch}")
        order = np.argsort(best_evals)
        local = np.empty((m, k), dtype=np.float64)
        for idx_out, j in enumerate(order):
            vj = best_evecs[:, j]
            ratios = np.array([float(vj @ op @ vj) / float(np.dot(vj, vj)) for op in operators], dtype=np.float64)
            ratios[best_ref] = 1.0
            local[idx_out] = ratios / np.linalg.norm(ratios)
        locals_.append(local)

    dirs_rot, stitch_costs = _stitch_charts(locals_, charts, p, m)
    dirs_orig = dirs_rot @ rotation.T
    dirs_orig /= np.linalg.norm(dirs_orig, axis=1, keepdims=True)

    # ---- Step 2: Undistorted 1D cubic profile init on chart 0 using fixed output complement R_fix ----
    chart0 = charts[0]
    comp0 = [i for i in range(p) if i not in chart0]
    c_dim = len(comp0)  # >= 3
    best_min_rad, best_Qc = -1.0, None
    for _ in range(50):
        Qc = _random_orthogonal(rng, c_dim)
        rad_j = np.linalg.norm(dirs_rot[:, comp0] @ Qc[:, :2], axis=1)
        if float(np.min(rad_j)) > best_min_rad:
            best_min_rad, best_Qc = float(np.min(rad_j)), Qc
    pl0, pl1 = best_Qc[:, 0], best_Qc[:, 1]
    R_fix = best_Qc[:, 2:]  # (c_dim, c_dim - 2) >= 1 fixed undistorted output dims!

    basis3 = np.column_stack(
        [_poly_power_linear(u[list(chart0)], 3, exp3) for u in dirs_rot] + [rho]
    )
    left_inv3 = np.linalg.pinv(basis3)
    n_prof = 20
    ang_c = 2.0 * math.pi * (np.arange(n_prof, dtype=np.float64) + 0.173) / n_prof
    anc_p = np.zeros((n_prof, p), dtype=np.float64)
    anc_p[:, comp0] = math.sqrt(d) * (np.cos(ang_c)[:, None] * pl0[None, :] + np.sin(ang_c)[:, None] * pl1[None, :])
    cubics_p = cubics_rot_batch(anc_p, chart0)  # (n_prof, D3, p)
    # Project output onto fixed R_fix inside comp0 (zero J_{z(t)} distortion for ALL circle anchors!)
    cubics_clean = np.einsum("adc,cr->adr", cubics_p[:, :, comp0], R_fix)  # (n_prof, D3, c_dim-2)
    pvals = np.einsum("md,adr->amr", left_inv3[:m, :], cubics_clean)

    w_init = np.empty((m, p), dtype=np.float64)
    b_init = np.empty(m, dtype=np.float64)
    prof_errs = []
    for j in range(m):
        t_j = anc_p @ dirs_rot[j]
        lam, bias, _, err = _fit_1d_profile_varpro(t_j, pvals[:, j, :], order=3)
        w_init[j] = lam * dirs_orig[j]
        b_init[j] = bias
        prof_errs.append(err)

    # ---- Step 3: Direct-G0^perp Linear Init of (a_j, A_traceless, c) + Joint Damped Gauss-Newton Polish ----
    # Total unknowns: m*(p+1) [w,b] + m*p [a] + (p^2 - 1) [A_traceless] + p [c]
    n_lin = m * p + (p * p - 1) + p
    n_nl = m * (p + 1)
    Nz = max(260, int(math.ceil(3.0 * (n_lin + n_nl) / max(p - 1, 1))) + 20)
    Z = rng.normal(size=(Nz, p)).astype(np.float64)
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    Z_bar = np.column_stack([Z, np.ones(Nz, dtype=np.float64)])  # (Nz, p+1)
    Y_obs = fln_oracle.g0_batch(Z[:, None, :])[:, 0, :]          # (Nz, p)
    Y_flat = Y_obs.reshape(Nz * p)
    Y_norm = max(float(np.linalg.norm(Y_flat)), 1e-20)

    I_p = np.eye(p, dtype=np.float64)
    J_Z = I_p[None, :, :] - np.einsum("ki,kj->kij", Z, Z) / float(d)  # (Nz, p, p)

    # Build static linear design blocks for A_traceless (p^2 - 1 cols) and c (p cols)
    # Parameterize A_flat (p^2): last diagonal entry A[p-1, p-1] = -sum_{i=0}^{p-2} A[i, i]
    # J_Z[k] @ (A z_k) = sum_{r, c} J_Z[k, :, r] * z_k[c] * A[r, c]
    A_full_cols = np.einsum("kir,kc->kirc", J_Z, Z).reshape(Nz * p, p * p)
    last_diag = (p - 1) * p + (p - 1)
    other_diags = [i * p + i for i in range(p - 1)]
    A_tl_cols = A_full_cols[:, :last_diag].copy()
    for od in other_diags:
        A_tl_cols[:, od] -= A_full_cols[:, last_diag]
    C_cols = J_Z.reshape(Nz * p, p)
    static_lin = np.hstack([A_tl_cols, C_cols])  # (Nz*p, p^2 + p - 1)

    def solve_linear_params(W_cur: np.ndarray, b_cur: np.ndarray):
        S = Z @ W_cur.T + b_cur[None, :]  # (Nz, m)
        G = gelu_fp64(S)                  # (Nz, m)
        # Design for A_out (m, p): J_Z[k, i, r] * G[k, j] -> (Nz*p, m*p)
        Aout_cols = np.einsum("kir,kj->kijr", J_Z, G).reshape(Nz * p, m * p)
        Design = np.hstack([Aout_cols, static_lin])
        sol, _, _, _ = np.linalg.lstsq(Design, Y_flat, rcond=None)
        A_out = sol[:m * p].reshape(m, p)
        lin_tail = sol[m * p:]
        res = Design @ sol - Y_flat
        return A_out, lin_tail, res, S, G, Aout_cols

    A_out, lin_tail, res, S, G, Aout_cols = solve_linear_params(w_init, b_init)
    W_cur, b_cur = w_init.copy(), b_init.copy()
    rel = float(np.linalg.norm(res) / Y_norm)
    init_rel = rel

    # Joint damped Gauss-Newton on [W, b, A_out, A_traceless, c]
    lam_gn = 1e-7
    n_tot = n_nl + n_lin
    iters = 0
    for it in range(10):
        iters = it + 1
        gp = _gelu_prime_fp64(S)  # (Nz, m)
        # d(J_Z a_j gelu(w_j^T z + b_j)) / d([w_j, b_j]) = (J_Z a_j) * gp * z_bar
        # J_a: (Nz, m, p)
        Ja = np.einsum("kir,jr->kji", J_Z, A_out)  # (Nz, m, p)
        J_nl = (Ja[:, :, :, None] * gp[:, :, None, None] * Z_bar[:, None, None, :])  # (Nz, m, p, p+1)
        J_nl = np.transpose(J_nl, (0, 2, 1, 3)).reshape(Nz * p, n_nl)
        J_full = np.hstack([J_nl, Aout_cols, static_lin])  # (Nz*p, n_tot)
        JTJ = J_full.T @ J_full
        g = J_full.T @ res
        diag_j = np.maximum(np.diag(JTJ), 1e-12)

        accepted = False
        for _ in range(8):
            H_d = JTJ.copy()
            H_d[np.arange(n_tot), np.arange(n_tot)] += lam_gn * diag_j
            try:
                step = np.linalg.solve(H_d, -g)
            except np.linalg.LinAlgError:
                lam_gn *= 10.0
                continue
            d_nl = step[:n_nl].reshape(m, p + 1)
            W_new = W_cur + d_nl[:, :p]
            b_new = b_cur + d_nl[:, p]
            A_new = A_out + step[n_nl:n_nl + m * p].reshape(m, p)
            tail_new = lin_tail + step[n_nl + m * p:]
            S_new = Z @ W_new.T + b_new[None, :]
            G_new = gelu_fp64(S_new)
            Aout_cols_new = np.einsum("kir,kj->kijr", J_Z, G_new).reshape(Nz * p, m * p)
            pred_new = Aout_cols_new @ A_new.reshape(m * p) + static_lin @ tail_new
            res_new = pred_new - Y_flat
            rel_new = float(np.linalg.norm(res_new) / Y_norm)
            if rel_new < rel:
                W_cur, b_cur, A_out, lin_tail = W_new, b_new, A_new, tail_new
                S, G, Aout_cols, res, rel = S_new, G_new, Aout_cols_new, res_new, rel_new
                lam_gn = max(lam_gn * 0.25, 1e-14)
                accepted = True
                break
            else:
                lam_gn *= 8.0
        if not accepted or rel < 5e-12:
            break

    units_final = [{"w": W_cur[j].copy(), "b": float(b_cur[j]), "a": A_out[j].copy()} for j in range(m)]
    diag = {
        "method": "Final-LN Complement-Projected Chebyshev Cubic + Joint Direct-G0^perp GN",
        "k": k,
        "charts": [list(c) for c in charts],
        "anchors_per_chart": anchors,
        "max_stitch_cost": float(max(stitch_costs)) if stitch_costs else 0.0,
        "max_profile_rel_err": float(max(prof_errs)),
        "init_g0_perp_rel": init_rel,
        "final_g0_perp_rel": rel,
        "polish_iterations": iters,
    }
    return units_final, diag
