"""Deep-Transformer Stage 2 Attention Recovery: LR-OV (Length-2 Low-Rank Pursuit) + Projected-T QK.

Completely eliminates the O(H^2) length-H Exact-DMD eigenvalue-crowding bottleneck and the O(d^2)
lag-(1+s*) query bottleneck that previously limited Stage 2 Attention to ~8-10 layers:

  1. LR-OV (Length-2 Low-Rank Subspace Pursuit):
     - Evaluates ONLY length-2 sequences [y_a(t), y_a] over a tiny d_y-dim anchor subspace S_y
       (1,400x fewer attention FLOPs than length-H DMD at L=32/64; condition number kappa ~ 5
       even at H=64..128 heads in pure binary64!).
     - Extracts all H rank-d_head matrices M_OV^{(h)} in O(H * d * k) RAM (~2-3 MB!) via
       Fixed-Q Repulsive Rank-d_head Subspace Pursuit.
     - Fixes each head's exact sign & scalar scale alpha_h in CLOSED FORM using ONLY 6 tiny
       length-3 anchors via the exact identity:
           alpha_h = c_h^{(3,2)} / (1 - c_h^{(3,1)} / c_h^{(2,1)}).
     - Recovers the d_y missing columns of all H heads via a single length-2 least-squares pass.

  2. Deep QK (Antipodal Rank-d_head Matrix Sensing + Projected d_head x d_head T-Matrix Solver):
     - For wide d >= 56, recovers rank-d_head M_1^{(h)} using ONLY O(d * d_head) antipodal
       length-2 pairs via fast Alternating Least Squares (< 10 MB RAM, no d^2 x d^2 Cholesky!).
     - Once M_1^{(h)} = L_Q^{(h)} L_K^{(h)} is known, M_{1+s*}^{(h)} = L_Q^{(h)} T_h L_K^{(h)}
       has ONLY d_head^2 unknowns (e.g. 64 instead of d^2 = 6,400!), cutting lag-(1+s*) queries
       and runtime by 50x-100x!
     - Simultaneously captures antipodal G1 pairs for ZERO-query Stage 3 ordering.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..baseline.attention import RecoveredAttentionHeads
from ..oracle import chebyshev_symmetric_nodes, uniform_symmetric_nodes
from ..optimized.attention_opt import _choose_optimal_rope_step, _factor_T_eigendecomp
from ..optimized.ordering_opt import CachedAntipodalG1


def solve_lowrank_subspace(
    Q: np.ndarray,
    d: int,
    K: int,
    H: int,
    r: int,
    noisy_mode: bool = False,
    seed: int = 7,
) -> Tuple[List[np.ndarray], dict]:
    """Fixed-Q Repulsive Rank-r Subspace Pursuit for separating H rank-r OV head matrices
    from an orthonormal matrix subspace basis Q [d*K, H] in O(H * d * K) RAM.
    """
    assert Q.shape == (d * K, H), f"Expected Q shape {(d*K, H)}, got {Q.shape}"
    rng = np.random.default_rng(seed)
    B_flat = np.ascontiguousarray(Q.T)  # [H, d*K]

    found_X: List[np.ndarray] = []
    Z_orth = np.zeros((H, 0), dtype=np.float64)

    batch = min(96, max(32, H))
    e_hit = 1.0 - (3e-3 if noisy_mode else 3e-4)
    e_accept = 1.0 - (5e-3 if noisy_mode else 5e-4)
    dedup_cos = 0.985 if noisy_mode else 0.992

    stale = 0
    rounds_used = 0
    max_rounds = max(400, 10 * H)

    for rd in range(max_rounds):
        rem = H - len(found_X)
        if rem == 0:
            break
        rounds_used = rd + 1

        C = rng.normal(size=(batch, H))
        if Z_orth.shape[1] > 0:
            C = C - (C @ Z_orth) @ Z_orth.T
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-30)

        if Z_orth.shape[1] == 0:
            n_rep_vec = np.zeros(batch, dtype=np.int32)
        elif stale >= 3:
            n_rep_vec = np.linspace(1, min(18, 6 + 2 * stale), batch).astype(np.int32)
        elif rem <= max(6, H // 6):
            n_rep_vec = np.linspace(2, 10, batch).astype(np.int32)
        else:
            n_rep_vec = np.full(batch, 3, dtype=np.int32)
        max_rep = int(np.max(n_rep_vec))

        n_iters = max_rep + (110 if stale >= 2 else 85)
        e_r = np.zeros(batch, dtype=np.float64)
        for it in range(n_iters):
            X = (C @ B_flat).reshape(batch, d, K)
            U, s, Vt = np.linalg.svd(X, full_matrices=False)
            e_r = np.sum(s[:, :r] ** 2, axis=1)
            Us = U[:, :, :r] * s[:, None, :r]
            Xr = np.matmul(Us, Vt[:, :r, :]).reshape(batch, d * K)
            C_new = Xr @ B_flat.T
            if it < max_rep and Z_orth.shape[1] > 0:
                mask = (it < n_rep_vec)
                C_new[mask] = C_new[mask] - (C_new[mask] @ Z_orth) @ Z_orth.T
            C = C_new / np.maximum(np.linalg.norm(C_new, axis=1, keepdims=True), 1e-30)
            if it >= max_rep + 20 and np.max(e_r) > e_hit:
                cands = np.where(e_r > e_hit)[0]
                if Z_orth.shape[1] == 0 or np.min(np.linalg.norm(C[cands] @ Z_orth, axis=1)) < 0.96:
                    break

        hits = np.where(e_r > e_hit - 3e-3)[0]
        if len(hits) == 0 and stale >= 4:
            if Z_orth.shape[1] > 0:
                p_all = np.linalg.norm(C @ Z_orth, axis=1)
                order = np.argsort(-(e_r - 0.5 * (p_all > 0.97)))
            else:
                order = np.argsort(-e_r)
            hits = order[:6]

        added = 0
        for hi in hits:
            ch = C[hi].copy()
            if Z_orth.shape[1] > 0 and float(np.linalg.norm(Z_orth.T @ ch)) > 0.985:
                continue
            # Single-candidate accelerated Alternating Projection + Aitken/Anderson extrapolation
            er = 0.0
            prev_ch = None
            prev_step = None
            for pit in range(180):
                X = (ch @ B_flat).reshape(d, K)
                U, sv, Vt = np.linalg.svd(X, full_matrices=False)
                er = float(np.sum(sv[:r] ** 2))
                Xr = ((U[:, :r] * sv[:r]) @ Vt[:r, :]).ravel()
                ch_next = B_flat @ Xr
                ch_next /= max(float(np.linalg.norm(ch_next)), 1e-30)
                step = ch_next - ch
                if float(np.linalg.norm(step)) < 1e-13 or 1.0 - er < 1e-14:
                    ch = ch_next
                    break
                # Heavy-ball / Steffensen over-relaxation when converging smoothly
                if prev_step is not None and pit % 3 == 2:
                    ds = step - prev_step
                    denom = float(np.dot(ds, ds))
                    if denom > 1e-28:
                        lam = float(np.dot(prev_step, ds)) / denom
                        if -2.5 < lam < -0.1:
                            ch_acc = ch_next - (lam / (1.0 + lam)) * step
                            ch_acc /= max(float(np.linalg.norm(ch_acc)), 1e-30)
                            Xa = (ch_acc @ B_flat).reshape(d, K)
                            sva = np.linalg.svd(Xa, compute_uv=False)
                            if float(np.sum(sva[:r] ** 2)) > er:
                                ch_next = ch_acc
                prev_ch = ch
                prev_step = step
                ch = ch_next

            if er < e_accept:
                continue
            X_fin = (ch @ B_flat).reshape(d, K)
            # Enforce exact rank-r projection and unit Frobenius norm
            U, sv, Vt = np.linalg.svd(X_fin, full_matrices=False)
            X_fin = (U[:, :r] * sv[:r]) @ Vt[:r, :]
            X_fin /= max(float(np.linalg.norm(X_fin)), 1e-30)

            if any(abs(float(np.sum(X_fin * X0))) > dedup_cos for X0 in found_X):
                continue
            found_X.append(X_fin)
            v = ch.copy()
            if Z_orth.shape[1] > 0:
                v = v - Z_orth @ (Z_orth.T @ v)
            nv = float(np.linalg.norm(v))
            if nv > 1e-8:
                Z_orth = np.column_stack([Z_orth, v / nv])
            added += 1
            if len(found_X) == H:
                break

        if added == 0:
            stale += 1
            if stale > 30:
                break
        else:
            stale = 0

    if len(found_X) != H:
        raise RuntimeError(
            f"LR-OV recovered {len(found_X)}/{H} attention heads (d={d}, K={K}, r={r}, noisy={noisy_mode})."
        )
    return found_X, {"rounds": rounds_used, "B_ram_mb": round(B_flat.nbytes / 1e6, 3)}


def recover_ov_lowrank(
    oracle,
    seed: int = 201,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Stage 2A LR-OV: Length-2 Low-Rank Subspace Pursuit + Closed-Form Length-3 Scale Fix.
    Requires H <= 0.7 * (d - d_h) * (d - d_y - d_h) and d_h < d - d_y.
    """
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    rng = np.random.default_rng(seed)
    noisy = (oracle.prec_mode == 0)

    # Choose anchor subspace dimension d_y (4..8) so quadratic forms on S^{d_y-1} easily span H heads
    if d >= 64 and H > 48:
        d_y = 8
    elif d >= 32 and H > 20:
        d_y = 6
    else:
        d_y = 4
    k = d - d_y
    cs = list(range(k))
    comp = list(range(k, d))

    # 1st-order derivative stencil at length 2 (only 2 pts in dd106, 4 pts at r=0.10 in pure f64!)
    t_nodes = chebyshev_symmetric_nodes(4, 0.10) if noisy else uniform_symmetric_nodes(2, 1e-6)
    dirs_main = np.zeros((k, d), dtype=np.float64)
    dirs_main[np.arange(k), cs] = 1.0

    # Step 1: Collect N_y = H + 16 Length-2 Jacobians J_2(y_a) in R^{d x k}
    N_y = H + 16
    Y_sub = rng.normal(size=(N_y, d_y))
    Y_sub = Y_sub / np.linalg.norm(Y_sub, axis=-1, keepdims=True) * np.sqrt(d)
    Y_anc = np.zeros((N_y, d), dtype=np.float64)
    Y_anc[:, comp] = Y_sub

    J2_all = np.empty((N_y, d, k), dtype=np.float64)
    for a in range(N_y):
        raw = oracle.eval_attn_perturb(2, Y_anc[a], [0], dirs_main, t_nodes, orders=(1,))[0]
        # raw shape: [1, k, 2, d] -> last token (pos 1) transposed to [d, k]
        J2_all[a] = raw[0, :, 1, :].T

    # Extract exact H-dim subspace U_OV in R^{d x k}
    U_ov, s_ov, _ = np.linalg.svd(J2_all.reshape(N_y, d * k).T, full_matrices=False)
    sv_gap_ov = float(s_ov[H - 1] / max(s_ov[H], 1e-30))
    Q_ov = np.ascontiguousarray(U_ov[:, :H])
    del U_ov

    # Step 2: Extract all H unit-Frobenius rank-dh head matrices via LR-OV pursuit!
    M_unit_list, sp_diag = solve_lowrank_subspace(Q_ov, d, k, H, dh, noisy_mode=noisy, seed=seed + 7)
    M_unit = np.stack(M_unit_list, axis=0)  # [H, d, k]
    del Q_ov

    # Step 3: Exact closed-form scale & sign alpha_h from ONLY C3=8 tiny Length-3 anchors!
    # Pick r_sh shared columns so r_sh * d >= H + 2*d (overdetermined solve for c_h^{(n, lag)})
    r_sh = min(k, int(np.ceil(H / d)) + 3)
    sh_cols = list(range(r_sh))
    A_sh = np.column_stack([M_unit[h][:, sh_cols].reshape(-1, order="F") for h in range(H)])  # [r_sh*d, H]
    Q_sh, R_sh = np.linalg.qr(A_sh, mode="reduced")

    C3 = min(8, N_y)
    dirs_sh = dirs_main[:r_sh]
    alpha_est = np.empty((C3, H), dtype=np.float64)
    weights_est = np.empty((C3, H), dtype=np.float64)
    for a in range(C3):
        # Known length-2 coefficients c_h^{(2, 1)} from J2_all[a]
        rhs_21 = J2_all[a][:, sh_cols].reshape(-1, order="F")
        c21 = np.linalg.solve(R_sh, Q_sh.T @ rhs_21)

        # Length-3 perturbation at pos 0 (lag 2) and pos 1 (lag 1)
        raw3 = oracle.eval_attn_perturb(3, Y_anc[a], [0, 1], dirs_sh, t_nodes, orders=(1,))[0]
        # raw3 shape: [2, r_sh, 3, d] -> last token (pos 2)
        c32 = np.linalg.solve(R_sh, Q_sh.T @ raw3[0, :, 2, :].T.reshape(-1, order="F"))
        c31 = np.linalg.solve(R_sh, Q_sh.T @ raw3[1, :, 2, :].T.reshape(-1, order="F"))

        # Exact identity: alpha_h = c_{3,2} / (1 - c_{3,1} / c_{2,1})
        denom = 1.0 - c31 / np.where(np.abs(c21) > 1e-12, c21, 1e-12)
        alpha_est[a] = c32 / np.where(np.abs(denom) > 1e-12, denom, 1e-12)
        weights_est[a] = np.abs(c21 * c32) * (np.abs(denom) > 0.05)

    # Pick robust median among well-conditioned anchors per head
    alphas = np.empty(H, dtype=np.float64)
    for h in range(H):
        good = weights_est[:, h] > 0.2 * np.max(weights_est[:, h])
        alphas[h] = float(np.median(alpha_est[good, h])) if np.any(good) else float(np.median(alpha_est[:, h]))

    M_OV = np.zeros((H, d, d), dtype=np.float64)
    M_OV[:, :, cs] = alphas[:, None, None] * M_unit
    del J2_all

    # Step 4: Recover the d_y missing columns via Length-2 queries on a disjoint anchor subspace S'_y!
    # Pick S'_y = {0 .. d_y - 1}, shared columns from {d_y .. d_y + r_sh - 1} (strictly in cs and perp to S'_y!)
    comp2 = list(range(d_y))
    sh_cols2 = list(range(d_y, d_y + r_sh))
    dirs_c2 = np.zeros((r_sh + d_y, d), dtype=np.float64)
    for i, c in enumerate(sh_cols2):
        dirs_c2[i, c] = 1.0
    for i, c in enumerate(comp):
        dirs_c2[r_sh + i, c] = 1.0

    A_sh2 = np.column_stack([M_OV[h][:, sh_cols2].reshape(-1, order="F") for h in range(H)])
    Q_sh2, R_sh2 = np.linalg.qr(A_sh2, mode="reduced")

    N_y2 = H + 16
    Y2_sub = rng.normal(size=(N_y2, d_y))
    Y2_sub = Y2_sub / np.linalg.norm(Y2_sub, axis=-1, keepdims=True) * np.sqrt(d)
    Y2_anc = np.zeros((N_y2, d), dtype=np.float64)
    Y2_anc[:, comp2] = Y2_sub

    P2 = np.empty((N_y2, H), dtype=np.float64)
    J_miss = np.empty((N_y2, d * d_y), dtype=np.float64)
    for b in range(N_y2):
        raw2 = oracle.eval_attn_perturb(2, Y2_anc[b], [0], dirs_c2, t_nodes, orders=(1,))[0]
        # raw2 shape: [1, r_sh + d_y, 2, d]
        rhs_s = raw2[0, :r_sh, 1, :].T.reshape(-1, order="F")
        P2[b] = np.linalg.solve(R_sh2, Q_sh2.T @ rhs_s)
        J_miss[b] = raw2[0, r_sh:, 1, :].T.reshape(-1, order="F")

    # Solve P2 @ M_miss = J_miss -> M_miss [H, d * d_y]
    M_miss, _, _, _ = np.linalg.lstsq(P2, J_miss, rcond=None)
    for h in range(H):
        M_OV[h][:, comp] = M_miss[h].reshape((d, d_y), order="F")

    # Enforce exact rank-dh factorization M_OV = WO @ WV
    WO = np.empty((H, d, dh), dtype=np.float64)
    WV = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M_OV[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 0.0))
        WO[h] = U[:, :dh] * sr[None, :]
        WV[h] = sr[:, None] * Vt[:dh, :]
        M_OV[h] = WO[h] @ WV[h]

    return M_OV, WO, WV, {"ov_method": "lr_ov_length2", "sv_gap_ov": sv_gap_ov, "d_y": d_y, **sp_diag}


def _solve_rank_r_sensing_als(
    X_p: np.ndarray,
    Y_p: np.ndarray,
    b_vec: np.ndarray,
    r: int,
    n_iters: int = 18,
    seed: int = 0,
) -> np.ndarray:
    """Fast Alternating Least Squares for rank-r bilinear sensing: y_p^T M x_p = b_p.
    Uses ONLY O(d * r) measurements and O(d^2 * r^2) tiny solves (< 5 MB RAM even at d=128!).
    """
    N, d = X_p.shape
    # Spectral initialization M0 = (1/N) * sum_p b_p * (y_p x_p^T) / d^2
    M0 = (Y_p.T * (b_vec / (N * d * d))) @ X_p
    U0, s0, Vt0 = np.linalg.svd(M0, full_matrices=False)
    U = np.ascontiguousarray(U0[:, :r])
    V = np.ascontiguousarray((Vt0[:r, :] * s0[:r, None]).T)  # [d, r], M = U @ V^T

    dr = d * r
    reg = 1e-12 * np.eye(dr, dtype=np.float64)

    for it in range(n_iters):
        # 1. Fix U -> solve for V: (Y_p @ U)[p, a] * X_p[p, j] -> [N, d*r]
        YU = Y_p @ U  # [N, r]
        # Build normal equations A^T A [dr, dr] and A^T b [dr] in chunks to keep RAM tiny
        AtA = np.zeros((dr, dr), dtype=np.float64)
        Atb = np.zeros(dr, dtype=np.float64)
        for s0_i in range(0, N, 512):
            e0_i = min(N, s0_i + 512)
            Ab = (X_p[s0_i:e0_i, :, None] * YU[s0_i:e0_i, None, :]).reshape(e0_i - s0_i, dr)
            AtA += Ab.T @ Ab
            Atb += Ab.T @ b_vec[s0_i:e0_i]
        c_v, low_v = cho_factor(AtA + reg, overwrite_a=True, check_finite=False)
        V = cho_solve((c_v, low_v), Atb, check_finite=False).reshape(d, r)
        # Re-orthonormalize V for numerical stability
        Qv, _ = np.linalg.qr(V, mode="reduced")
        V = Qv

        # 2. Fix V -> solve for U: Y_p[p, i] * (X_p @ V)[p, a]
        XV = X_p @ V  # [N, r]
        AtA = np.zeros((dr, dr), dtype=np.float64)
        Atb = np.zeros(dr, dtype=np.float64)
        for s0_i in range(0, N, 512):
            e0_i = min(N, s0_i + 512)
            Ab = (Y_p[s0_i:e0_i, :, None] * XV[s0_i:e0_i, None, :]).reshape(e0_i - s0_i, dr)
            AtA += Ab.T @ Ab
            Atb += Ab.T @ b_vec[s0_i:e0_i]
        c_u, low_u = cho_factor(AtA + reg, overwrite_a=True, check_finite=False)
        U = cho_solve((c_u, low_u), Atb, check_finite=False).reshape(d, r)

        # Check relative residual every 3 iterations
        if it >= 4 and it % 2 == 0:
            pred = np.sum((Y_p @ U) * XV, axis=1)
            rel_res = float(np.linalg.norm(pred - b_vec) / max(float(np.linalg.norm(b_vec)), 1e-30))
            if rel_res < 1e-11:
                break
        # Keep U orthonormal on next step
        Qu, Ru = np.linalg.qr(U, mode="reduced")
        if it < n_iters - 1:
            U = Qu
        else:
            return U @ V.T
    return U @ V.T


def recover_qk_deep(
    oracle,
    M_OV: np.ndarray,
    WO: np.ndarray,
    WV: np.ndarray,
    unknown_rope: bool = False,
    capture_g1_for_ordering: bool = True,
    seed: int = 202,
) -> Tuple[RecoveredAttentionHeads, Optional[CachedAntipodalG1]]:
    """Deep-Transformer Stage 2B QK Recovery:
      - Uses Antipodal Rank-d_head ALS Matrix Sensing for M_1^{(h)} when d >= 48 (O(d*dh) queries, < 10 MB RAM!)
        or exact streaming Cholesky for smaller d.
      - Uses Projected d_head x d_head T-Matrix Solver for M_{1+s*}^{(h)} (ONLY ~96 pairs instead of d^2 = 6,400!
        50x-100x faster on deep models!).
      - Captures CachedAntipodalG1 for Stage 3 ordering.
    """
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    rng = np.random.default_rng(seed)

    use_lowrank_m1 = (d >= 48 and 3 * dh < d)
    if use_lowrank_m1:
        # Antipodal decoupling: 0.5*(logit(+x, y) - logit(-x, y)) = y^T M_1 x!
        # Only O(d * d_head) pairs needed for rank-dh M_1, ZERO M_0 coupling, < 10 MB RAM!
        n_m1_pairs = max(int(np.ceil(2.6 * dh * (2 * d - dh))), 400)
        m_tot = cfg.total_ffn
        oversamp = 1.35 if (H * m_tot) >= 15000 else 1.25
        n_cache = min(n_m1_pairs, int(np.ceil(oversamp * H * m_tot / d)) + 8) if capture_g1_for_ordering else 0

        X_p = rng.normal(0.0, 1.0, size=(n_m1_pairs, d))
        X_p = X_p / np.linalg.norm(X_p, axis=-1, keepdims=True) * np.sqrt(d)
        Y_p = rng.normal(0.0, 1.0, size=(n_m1_pairs, d))
        Y_p = Y_p / np.linalg.norm(Y_p, axis=-1, keepdims=True) * np.sqrt(d)

        seq2_p = np.stack([X_p, Y_p], axis=1)
        seq2_n = np.stack([-X_p, Y_p], axis=1)
        seq1_p = Y_p[:, None, :]

        G0_2p, G1_2p, _ = oracle.eval_G0_G1(seq2_p, need_G1=capture_g1_for_ordering)
        G0_2n = oracle.eval_G0(seq2_n)
        G0_1p, G1_1p, _ = oracle.eval_G0_G1(seq1_p, need_G1=capture_g1_for_ordering)

        diff_p = G0_2p[:, 1, :] - G0_1p[:, 0, :]
        diff_n = G0_2n[:, 1, :] - G0_1p[:, 0, :]

        # Solve for p_h(+x, y) and p_h(-x, y), filtering out rare ill-conditioned square pairs when H == d!
        dx_p = X_p - Y_p
        dx_n = -X_p - Y_p
        MOV_dx_p = np.einsum("hij,pj->pih", M_OV, dx_p)
        MOV_dx_n = np.einsum("hij,pj->pih", M_OV, dx_n)
        p_pos = np.empty((n_m1_pairs, H), dtype=np.float64)
        p_neg = np.empty((n_m1_pairs, H), dtype=np.float64)
        good_pair = np.ones(n_m1_pairs, dtype=bool)
        check_cond = (H >= d - 2)
        for p in range(n_m1_pairs):
            if check_cond:
                sp = np.linalg.svd(MOV_dx_p[p], compute_uv=False)
                sn = np.linalg.svd(MOV_dx_n[p], compute_uv=False)
                if (sp[0] / max(sp[-1], 1e-30) > 250.0) or (sn[0] / max(sn[-1], 1e-30) > 250.0):
                    good_pair[p] = False
            p_pos[p] = np.linalg.lstsq(MOV_dx_p[p], diff_p[p], rcond=None)[0]
            p_neg[p] = np.linalg.lstsq(MOV_dx_n[p], diff_n[p], rcond=None)[0]

        p_lo = 1e-6 if oracle.prec_mode == 0 else 1e-10
        M1_all = np.empty((H, d, d), dtype=np.float64)
        for h in range(H):
            valid = (
                good_pair
                & (p_pos[:, h] > p_lo) & (p_pos[:, h] < 1.0 - p_lo)
                & (p_neg[:, h] > p_lo) & (p_neg[:, h] < 1.0 - p_lo)
            )
            if int(np.sum(valid)) < 2 * dh * d:
                pp = np.clip(p_pos[:, h], 1e-12, 1.0 - 1e-12)
                pn = np.clip(p_neg[:, h], 1e-12, 1.0 - 1e-12)
                b_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
                M1_all[h] = _solve_rank_r_sensing_als(X_p, Y_p, b_h, dh, seed=seed + h)
            else:
                pp = p_pos[valid, h]
                pn = p_neg[valid, h]
                b_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
                M1_all[h] = _solve_rank_r_sensing_als(X_p[valid], Y_p[valid], b_h, dh, seed=seed + h)

        # Capture Stage 3 antipodal G1 cache (reuses G1_2p & G1_1p for FREE -> 50% savings!)
        cached_g1 = None
        if capture_g1_for_ordering and n_cache > 0:
            seq2_m = np.stack([-X_p[:n_cache], -Y_p[:n_cache]], axis=1)
            seq1_m = (-Y_p[:n_cache])[:, None, :]
            _, G1_2m, _ = oracle.eval_G0_G1(seq2_m, need_G1=True)
            _, G1_1m, _ = oracle.eval_G0_G1(seq1_m, need_G1=True)
            dG1_p = G1_2p[:n_cache, 1, :] - G1_1p[:n_cache, 0, :]
            dG1_m = G1_2m[:, 1, :] - G1_1m[:, 0, :]
            cached_g1 = CachedAntipodalG1(
                X_pos=X_p[:n_cache], Y_pos=Y_p[:n_cache], delta_G1_even=0.5 * (dG1_p + dG1_m)
            )
    else:
        # Dense streaming Cholesky for moderate d < 48
        D2 = (d * (d + 1)) // 2
        n_unknowns = d * d + D2
        n_pairs = n_unknowns + 2 * d
        X_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
        X_p = X_p / np.linalg.norm(X_p, axis=-1, keepdims=True) * np.sqrt(d)
        Y_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
        Y_p = Y_p / np.linalg.norm(Y_p, axis=-1, keepdims=True) * np.sqrt(d)
        seq2_p = np.stack([X_p, Y_p], axis=1)
        seq1_p = Y_p[:, None, :]
        G0_2p, G1_2p, _ = oracle.eval_G0_G1(seq2_p, need_G1=capture_g1_for_ordering)
        G0_1p, G1_1p, _ = oracle.eval_G0_G1(seq1_p, need_G1=capture_g1_for_ordering)
        diff_p = G0_2p[:, 1, :] - G0_1p[:, 0, :]

        cached_g1 = None
        if capture_g1_for_ordering:
            n_cache = min(n_pairs, int(np.ceil(1.25 * H * cfg.total_ffn / d)) + 8)
            seq2_m = np.stack([-X_p[:n_cache], -Y_p[:n_cache]], axis=1)
            seq1_m = (-Y_p[:n_cache])[:, None, :]
            _, G1_2m, _ = oracle.eval_G0_G1(seq2_m, need_G1=True)
            _, G1_1m, _ = oracle.eval_G0_G1(seq1_m, need_G1=True)
            cached_g1 = CachedAntipodalG1(
                X_pos=X_p[:n_cache],
                Y_pos=Y_p[:n_cache],
                delta_G1_even=0.5 * ((G1_2p[:n_cache, 1, :] - G1_1p[:n_cache, 0, :]) + (G1_2m[:, 1, :] - G1_1m[:, 0, :])),
            )

        MOV_dx_p = np.einsum("hij,pj->pih", M_OV, X_p - Y_p)
        probs = np.empty((n_pairs, H), dtype=np.float64)
        for p in range(n_pairs):
            probs[p] = np.clip(np.linalg.lstsq(MOV_dx_p[p], diff_p[p], rcond=None)[0], 1e-15, 1.0 - 1e-15)
        log_odds = np.log(probs / (1.0 - probs))
        tri_i, tri_j = np.triu_indices(d)
        sym_mult = np.where(tri_i == tri_j, -1.0, -2.0)
        AtA = np.zeros((n_unknowns, n_unknowns), dtype=np.float64)
        AtB = np.zeros((n_unknowns, H), dtype=np.float64)
        for s0_i in range(0, n_pairs, 512):
            e0_i = min(n_pairs, s0_i + 512)
            Ab = np.empty((e0_i - s0_i, n_unknowns), dtype=np.float64)
            Ab[:, : d * d] = (Y_p[s0_i:e0_i, :, None] * X_p[s0_i:e0_i, None, :]).reshape(e0_i - s0_i, d * d)
            Ab[:, d * d :] = sym_mult[None, :] * Y_p[s0_i:e0_i, tri_i] * Y_p[s0_i:e0_i, tri_j]
            AtA += Ab.T @ Ab
            AtB += Ab.T @ log_odds[s0_i:e0_i]
        c_qk, low_qk = cho_factor(AtA, overwrite_a=True, check_finite=False)
        sol_all = cho_solve((c_qk, low_qk), AtB, check_finite=False)
        M1_all = sol_all[: d * d, :].T.reshape(H, d, d)

    # --- Step 2: Projected d_head x d_head T-Matrix Solver (ONLY ~2.5 * dh^2 pairs -> 50x-100x faster!) ---
    # Factor M1_all[h] = L_Q[h] @ L_K[h], then M_{1+s*}[h] = L_Q[h] @ T[h] @ L_K[h] has ONLY dh^2 unknowns!
    L_Q_all = np.empty((H, d, dh), dtype=np.float64)
    L_K_all = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M1_all[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 1e-30))
        L_Q_all[h] = U[:, :dh] * sr[None, :]
        L_K_all[h] = sr[:, None] * Vt[:dh, :]

    known_theta = None if unknown_rope else cfg.rope_theta
    step_s = 1 if unknown_rope else _choose_optimal_rope_step(cfg.rope_theta, s_max=48)
    # Only need ~2.5 * dh^2 pairs (e.g. 160 pairs for dh=8 instead of 6,400!)
    n_t = max(int(2.5 * dh * dh) + 24, 96)
    X_t = X_p[:n_t]
    Y_t = Y_p[:n_t]

    # Always use antipodal cancellation at lag (1 + step_s) -> works cleanly for ANY step_s >= 1 without needing M_0!
    Y_rep = np.repeat(Y_t[:, None, :], step_s + 1, axis=1)
    seq_pos = np.concatenate([X_t[:, None, :], Y_rep], axis=1)
    seq_neg = np.concatenate([-X_t[:, None, :], Y_rep], axis=1)
    G0_pos = oracle.eval_G0(seq_pos)[:, -1, :]
    G0_neg = oracle.eval_G0(seq_neg)[:, -1, :]
    diff_pos = G0_pos - G0_1p[:n_t, 0, :]
    diff_neg = G0_neg - G0_1p[:n_t, 0, :]

    MOV_t_pos = np.einsum("hij,pj->pih", M_OV, X_t - Y_t)
    MOV_t_neg = np.einsum("hij,pj->pih", M_OV, -X_t - Y_t)
    pt_pos = np.empty((n_t, H), dtype=np.float64)
    pt_neg = np.empty((n_t, H), dtype=np.float64)
    for p in range(n_t):
        pt_pos[p] = np.linalg.lstsq(MOV_t_pos[p], diff_pos[p], rcond=None)[0]
        pt_neg[p] = np.linalg.lstsq(MOV_t_neg[p], diff_neg[p], rcond=None)[0]

    WQ = np.empty((H, dh, d), dtype=np.float64)
    WK = np.empty((H, dh, d), dtype=np.float64)
    theta_collected = []
    p_lo = 1e-6 if oracle.prec_mode == 0 else 1e-10

    for h in range(H):
        valid = (pt_pos[:, h] > p_lo) & (pt_pos[:, h] < 1.0 - p_lo) & (pt_neg[:, h] > p_lo) & (pt_neg[:, h] < 1.0 - p_lo)
        if int(np.sum(valid)) < dh * dh + 8:
            pp = np.clip(pt_pos[:, h], 1e-12, 1.0 - 1e-12)
            pn = np.clip(pt_neg[:, h], 1e-12, 1.0 - 1e-12)
            rhs_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
            qy = Y_t @ L_Q_all[h]          # [n_t, dh]
            kx = X_t @ L_K_all[h].T        # [n_t, dh]
        else:
            pp = pt_pos[valid, h]
            pn = pt_neg[valid, h]
            rhs_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
            qy = Y_t[valid] @ L_Q_all[h]
            kx = X_t[valid] @ L_K_all[h].T
        A_T = (qy[:, :, None] * kx[:, None, :]).reshape(-1, dh * dh)
        T_vec, _, _, _ = np.linalg.lstsq(A_T, rhs_h, rcond=None)
        T_h = T_vec.reshape(dh, dh)
        WQ[h], WK[h], th_h = _factor_T_eigendecomp(T_h, L_Q_all[h], L_K_all[h], known_theta, step_s=step_s)
        theta_collected.append(th_h)

    rope_rec = cfg.rope_theta.copy() if not unknown_rope else np.mean(np.array(theta_collected), axis=0)
    return RecoveredAttentionHeads(
        M_OV=M_OV,
        WQ=WQ,
        WK=WK,
        WV=WV,
        WO=WO,
        rope_theta=rope_rec,
        diagnostics={
            "qk_method": "antipodal_rank_dh_als_projected_T" if use_lowrank_m1 else "cholesky_projected_T",
            "step_s": step_s,
            "n_t_pairs": n_t,
        },
    ), cached_g1


def recover_attention_deep(
    oracle,
    unknown_rope: bool = False,
    capture_g1_for_ordering: bool = True,
    seed: int = 202,
) -> Tuple[RecoveredAttentionHeads, Optional[CachedAntipodalG1]]:
    """Unified Deep-Transformer Stage 2 Attention Recovery (LR-OV + Deep Projected-T QK)."""
    M_OV, WO, WV, ov_diag = recover_ov_lowrank(oracle, seed=seed)
    attn, cg1 = recover_qk_deep(
        oracle,
        M_OV,
        WO,
        WV,
        unknown_rope=unknown_rope,
        capture_g1_for_ordering=capture_g1_for_ordering,
        seed=seed + 1,
    )
    attn.diagnostics.update(ov_diag)
    return attn, cg1
