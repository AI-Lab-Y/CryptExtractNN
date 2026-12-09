"""Deep-Transformer Stage 2 Attention Recovery:
  1. LR-OV + Rank-r Normal-Space Manifold Gauss-Newton (Length-2 Low-Rank Pursuit)
  2. Pre-Filtered Deep QK (Optimal ALS vs Dense Cholesky + Projected T-Matrix)
  3. Smallest-Lag-First Recursive Hierarchical Multi-Lag RoPE (HIML-RoPE) for ANY d_head (32, 64, 128...)
  4. Polarized-t^2 + Eigenvalue Trace-Fix Vandermonde-Free QK for H > d (eliminates Opt 2C Vandermonde blowup!)
"""

from __future__ import annotations

import gc
import time
from typing import Callable, List, Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import linear_sum_assignment, minimize_scalar

from ..baseline.attention import RecoveredAttentionHeads
from ..model import build_rope_matrix
from ..oracle import chebyshev_symmetric_nodes, uniform_symmetric_nodes
from ..optimized.attention_opt import (
    _choose_optimal_rope_step,
    _factor_T_eigendecomp,
    _min_rope_gap,
    _solve_tall_ls,
    recover_ov_optimized,
    recover_qk_complexified_rope,
    sample_conditioned_pairs,
)
from ..optimized.ordering_opt import CachedAntipodalG1


# =============================================================================
# Stage 2A: LR-OV + Exact Rank-r Normal-Space Manifold Gauss-Newton
# =============================================================================

def choose_lr_ov_dy(d: int, dh: int, H: int) -> Optional[int]:
    """Choose anchor-subspace dimension d_y for Length-2 LR-OV, or return None if LR-OV
    does not apply (e.g., dh == d or H too large for rank-dh subspace separation).
    """
    if H < 8 or d < 16 or dh >= d - 6:
        return None

    def _feasible(dy: int, load_cap: float) -> bool:
        k = d - dy
        if k < dh + 4:
            return False
        if H > load_cap * (d - dh) * (k - dh):
            return False
        r_sh2 = min(k - 4, int(np.ceil(H / d)) + 3)
        if k - r_sh2 < 4:
            return False
        return True

    max_dy = min(16, d - dh - 4)
    # Keep comfortable rank-r subspace load <= 0.48 when growing d_y so AP + Normal-Space GN
    # separates every head cleanly; only allow tighter load <= 0.65 at minimum d_y.
    feas_comfort = [dy for dy in range(4, max_dy + 1) if _feasible(dy, 0.48)]
    if feas_comfort:
        for dy in feas_comfort:
            if (dy * (dy + 1)) // 2 >= H + 4:
                return dy
        return feas_comfort[-1]

    feas_tight = [dy for dy in range(4, max_dy + 1) if _feasible(dy, 0.65)]
    if feas_tight:
        return feas_tight[0]
    return None


def can_use_lr_ov(cfg) -> bool:
    """Return True if Length-2 LR-OV applies cleanly to this architecture."""
    if cfg.has_final_norm or cfg.vocab_size > 0:
        return False
    return choose_lr_ov_dy(cfg.d, cfg.d_head, cfg.total_heads) is not None


def refine_rank_r_in_subspace_gn(
    B_flat: np.ndarray,
    ch0: np.ndarray,
    d: int,
    K: int,
    r: int,
    n_steps: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact Normal-Space Manifold Gauss-Newton for min_{||c||=1} || (I - P_r)(sum_h c_h B_h) ||_F^2.

    Directly implements Proposition 1's transversality Jacobian:
        R(c) = U_perp^T X(c) V_perp = 0   in R^{(d-r) x (K-r)},
        J[:, a] = vec(U_perp^T B_a V_perp),
    converging quadratically from ~1e-2 -> ~1e-14 in 4-6 tiny (H - 1)-dim solves.
    """
    H = B_flat.shape[0]
    B_mat = B_flat.reshape(H, d, K)
    c = ch0 / max(float(np.linalg.norm(ch0)), 1e-30)
    n_tan = H - 1
    I_tan = np.eye(n_tan, dtype=np.float64)

    for _ in range(n_steps):
        X = (c @ B_flat).reshape(d, K)
        U, s, Vt = np.linalg.svd(X, full_matrices=True)
        err = float(np.sqrt(np.sum(s[r:] ** 2)))
        if err < 1e-13:
            break
        Up = np.ascontiguousarray(U[:, r:])       # [d, d-r]
        Vp = np.ascontiguousarray(Vt[r:, :].T)    # [K, K-r]
        # Batched BLAS-3 normal projection: UB[h] = Up^T @ B_h, P_all[h] = vec(UB[h] @ Vp)
        UB = np.matmul(Up.T[None, :, :], B_mat)            # [H, d-r, K]
        P_all = np.matmul(UB, Vp[None, :, :]).reshape(H, -1)  # [H, (d-r)*(K-r)]
        res = P_all.T @ c

        _, _, Vtc = np.linalg.svd(c[None, :], full_matrices=True)
        T_c = Vtc[1:, :].T  # [H, H-1]
        J = P_all.T @ T_c   # [(d-r)*(K-r), H-1]

        if J.shape[0] >= 2 * n_tan and n_tan >= 16:
            JtJ = J.T @ J
            reg = 1e-13 * max(float(np.mean(np.diag(JtJ))), 1e-12)
            try:
                cf, lf = cho_factor(JtJ + reg * I_tan, overwrite_a=True, check_finite=False)
                dc_tan = cho_solve((cf, lf), -(J.T @ res), check_finite=False)
            except np.linalg.LinAlgError:
                dc_tan, _, _, _ = np.linalg.lstsq(J, -res, rcond=None)
        else:
            dc_tan, _, _, _ = np.linalg.lstsq(J, -res, rcond=None)

        sn = float(np.linalg.norm(dc_tan))
        if sn < 1e-13:
            break
        if sn > 0.40:
            dc_tan *= 0.40 / sn

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            c_new = c + alpha * (T_c @ dc_tan)
            c_new /= max(float(np.linalg.norm(c_new)), 1e-30)
            s_new = np.linalg.svd((c_new @ B_flat).reshape(d, K), compute_uv=False)
            if float(np.sqrt(np.sum(s_new[r:] ** 2))) < err:
                c = c_new
                accepted = True
                break
        if not accepted:
            break

    X = (c @ B_flat).reshape(d, K)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    er = float(np.sum(s[:r] ** 2))
    X_r = (U[:, :r] * s[:r]) @ Vt[:r, :]
    X_r /= max(float(np.linalg.norm(X_r)), 1e-30)
    return c, X_r, er


def solve_lowrank_subspace(
    Q: np.ndarray,
    d: int,
    K: int,
    H: int,
    r: int,
    noisy_mode: bool = False,
    seed: int = 7,
) -> Tuple[List[np.ndarray], dict]:
    """Fixed-Q Repulsive Rank-r Subspace Pursuit + Rank-r Normal-Space Manifold Gauss-Newton."""
    assert Q.shape == (d * K, H), f"Expected Q shape {(d*K, H)}, got {Q.shape}"
    rng = np.random.default_rng(seed)
    B_flat = np.ascontiguousarray(Q.T, dtype=np.float64)  # [H, d*K]

    found_X: List[np.ndarray] = []
    Z_orth = np.zeros((H, 0), dtype=np.float64)

    batch = min(96, max(32, H))
    # Strict acceptance after Normal-Space Manifold GN (true heads reach 1 - er ~ 1e-11 even in pure f64!)
    e_hit = 1.0 - (5e-4 if noisy_mode else 3e-4)
    e_accept = 1.0 - (2e-4 if noisy_mode else 1e-4)
    dedup_cos = 0.990 if noisy_mode else 0.995

    stale = 0
    rounds_used = 0
    max_rounds = max(400, 10 * H)
    min_er_accepted = 1.0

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
            # Accelerated AP warm-start before quadratically convergent Normal-Space Manifold GN
            er = 0.0
            prev_step = None
            for pit in range(120):
                X = (ch @ B_flat).reshape(d, K)
                U, sv, Vt = np.linalg.svd(X, full_matrices=False)
                er = float(np.sum(sv[:r] ** 2))
                Xr = ((U[:, :r] * sv[:r]) @ Vt[:r, :]).ravel()
                ch_next = B_flat @ Xr
                ch_next /= max(float(np.linalg.norm(ch_next)), 1e-30)
                step = ch_next - ch
                if float(np.linalg.norm(step)) < 1e-6 or 1.0 - er < 1e-8:
                    ch = ch_next
                    break
                if prev_step is not None and pit % 3 == 2:
                    ds = step - prev_step
                    denom = float(np.dot(ds, ds))
                    if denom > 1e-28:
                        lam_a = float(np.dot(prev_step, ds)) / denom
                        if -2.5 < lam_a < -0.1:
                            ch_acc = ch_next - (lam_a / (1.0 + lam_a)) * step
                            ch_acc /= max(float(np.linalg.norm(ch_acc)), 1e-30)
                            sva = np.linalg.svd((ch_acc @ B_flat).reshape(d, K), compute_uv=False)
                            if float(np.sum(sva[:r] ** 2)) > er:
                                ch_next = ch_acc
                prev_step = step
                ch = ch_next

            # Quadratically convergent Rank-r Normal-Space Manifold Gauss-Newton!
            ch_gn, X_fin, er = refine_rank_r_in_subspace_gn(B_flat, ch, d, K, r, n_steps=20)
            cur_accept = (1.0 - 1e-9) if stale < 12 else (1.0 - 1e-6)
            if er < max(e_accept, cur_accept):
                continue
            if any(abs(float(np.sum(X_fin * X0))) > dedup_cos for X0 in found_X):
                continue

            v = ch_gn.copy()
            if Z_orth.shape[1] > 0:
                v = v - Z_orth @ (Z_orth.T @ v)
                v = v - Z_orth @ (Z_orth.T @ v)
            nv = float(np.linalg.norm(v))
            if nv <= 1e-4:
                continue

            found_X.append(X_fin)
            Z_orth = np.column_stack([Z_orth, v / nv])
            min_er_accepted = min(min_er_accepted, er)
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
    return found_X, {
        "rounds": rounds_used,
        "min_er_accepted": min_er_accepted,
        "one_minus_min_er": float(1.0 - min_er_accepted),
        "B_ram_mb": round(B_flat.nbytes / 1e6, 3),
    }


def recover_ov_lowrank(
    oracle,
    seed: int = 201,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Stage 2A LR-OV: Length-2 Low-Rank Pursuit + Rank-r Normal-Space GN + Closed-Form Length-3 Scale Fix."""
    t0 = time.perf_counter()
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    rng = np.random.default_rng(seed)
    noisy = (oracle.prec_mode == 0)

    d_y = choose_lr_ov_dy(d, dh, H)
    assert d_y is not None, f"LR-OV not feasible for (d={d}, dh={dh}, H={H})"
    k = d - d_y
    cs = list(range(k))
    comp = list(range(k, d))

    # Dimension-invariant 1st-order stencil at length 2
    t_nodes = chebyshev_symmetric_nodes(4, 0.022 * np.sqrt(d)) if noisy else uniform_symmetric_nodes(2, 1e-6)
    dirs_main = np.zeros((k, d), dtype=np.float64)
    dirs_main[np.arange(k), cs] = 1.0

    # Step 1: Collect N_y Length-2 Jacobians J_2(y_a) in R^{d x k}
    N_y = H + max(24, H // 2)
    Y_sub = rng.normal(size=(N_y, d_y))
    Y_sub = Y_sub / np.linalg.norm(Y_sub, axis=-1, keepdims=True) * np.sqrt(d)
    Y_anc = np.zeros((N_y, d), dtype=np.float64)
    Y_anc[:, comp] = Y_sub

    J2_all = np.empty((N_y, d, k), dtype=np.float64)
    for a in range(N_y):
        raw = oracle.eval_attn_perturb(2, Y_anc[a], [0], dirs_main, t_nodes, orders=(1,))[0]
        J2_all[a] = raw[0, :, 1, :].T

    # Extract exact H-dim subspace U_OV in R^{d x k}
    U_ov, s_ov, _ = np.linalg.svd(J2_all.reshape(N_y, d * k).T, full_matrices=False)
    sv_gap_ov = float(s_ov[H - 1] / max(s_ov[H], 1e-30))
    Q_ov = np.ascontiguousarray(U_ov[:, :H])
    del U_ov

    # Step 2: Extract all H unit-Frobenius rank-dh head matrices via LR-OV + Normal-Space GN!
    M_unit_list, sp_diag = solve_lowrank_subspace(Q_ov, d, k, H, dh, noisy_mode=noisy, seed=seed + 7)
    M_unit = np.stack(M_unit_list, axis=0)  # [H, d, k]
    del Q_ov

    # Step 3: Exact closed-form scale & sign alpha_h from Length-3 anchors
    r_sh = min(k, int(np.ceil(H / d)) + 4)
    sh_cols = list(range(r_sh))
    A_sh = np.column_stack([M_unit[h][:, sh_cols].reshape(-1, order="F") for h in range(H)])
    Q_sh, R_sh = np.linalg.qr(A_sh, mode="reduced")

    C3 = min(16, N_y)
    dirs_sh = dirs_main[:r_sh]
    alpha_est = np.empty((C3, H), dtype=np.float64)
    weights_est = np.empty((C3, H), dtype=np.float64)
    for a in range(C3):
        rhs_21 = J2_all[a][:, sh_cols].reshape(-1, order="F")
        c21 = np.linalg.solve(R_sh, Q_sh.T @ rhs_21)

        raw3 = oracle.eval_attn_perturb(3, Y_anc[a], [0, 1], dirs_sh, t_nodes, orders=(1,))[0]
        c32 = np.linalg.solve(R_sh, Q_sh.T @ raw3[0, :, 2, :].T.reshape(-1, order="F"))
        c31 = np.linalg.solve(R_sh, Q_sh.T @ raw3[1, :, 2, :].T.reshape(-1, order="F"))

        denom = 1.0 - c31 / np.where(np.abs(c21) > 1e-12, c21, 1e-12)
        alpha_est[a] = c32 / np.where(np.abs(denom) > 1e-12, denom, 1e-12)
        weights_est[a] = np.abs(c21 * c32) * (np.abs(denom) > 0.08)

    alphas = np.empty(H, dtype=np.float64)
    for h in range(H):
        good = weights_est[:, h] > 0.2 * np.max(weights_est[:, h])
        alphas[h] = float(np.median(alpha_est[good, h])) if np.any(good) else float(np.median(alpha_est[:, h]))

    M_OV = np.zeros((H, d, d), dtype=np.float64)
    M_OV[:, :, cs] = alphas[:, None, None] * M_unit
    del J2_all

    # Step 4: Recover the d_y missing columns using the FULL orthogonal complement comp2 = d - d_y - r_sh2!
    r_sh2 = min(k - 4, int(np.ceil(H / d)) + 3)
    sh_cols2 = list(range(k - r_sh2, k))
    comp2 = list(range(0, k - r_sh2))
    dirs_c2 = np.zeros((r_sh2 + d_y, d), dtype=np.float64)
    for i, c in enumerate(sh_cols2):
        dirs_c2[i, c] = 1.0
    for i, c in enumerate(comp):
        dirs_c2[r_sh2 + i, c] = 1.0

    A_sh2 = np.column_stack([M_OV[h][:, sh_cols2].reshape(-1, order="F") for h in range(H)])
    Q_sh2, R_sh2 = np.linalg.qr(A_sh2, mode="reduced")

    N_y2 = max(2 * H + 16, H + 32)
    Y2_sub = rng.normal(size=(N_y2, len(comp2)))
    Y2_sub = Y2_sub / np.linalg.norm(Y2_sub, axis=-1, keepdims=True) * np.sqrt(d)
    Y2_anc = np.zeros((N_y2, d), dtype=np.float64)
    Y2_anc[:, comp2] = Y2_sub

    P2 = np.empty((N_y2, H), dtype=np.float64)
    J_miss = np.empty((N_y2, d * d_y), dtype=np.float64)
    for b in range(N_y2):
        raw2 = oracle.eval_attn_perturb(2, Y2_anc[b], [0], dirs_c2, t_nodes, orders=(1,))[0]
        rhs_s = raw2[0, :r_sh2, 1, :].T.reshape(-1, order="F")
        P2[b] = np.linalg.solve(R_sh2, Q_sh2.T @ rhs_s)
        J_miss[b] = raw2[0, r_sh2:, 1, :].T.reshape(-1, order="F")

    M_miss, _, _, _ = np.linalg.lstsq(P2, J_miss, rcond=None)
    for h in range(H):
        M_OV[h][:, comp] = M_miss[h].reshape((d, d_y), order="F")

    WO = np.empty((H, d, dh), dtype=np.float64)
    WV = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M_OV[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 0.0))
        WO[h] = U[:, :dh] * sr[None, :]
        WV[h] = sr[:, None] * Vt[:dh, :]
        M_OV[h] = WO[h] @ WV[h]

    return M_OV, WO, WV, {
        "ov_method": "lr_ov_length2_gn",
        "sv_gap_ov": sv_gap_ov,
        "d_y": d_y,
        "comp2_dim": len(comp2),
        "ov_time_s": round(time.perf_counter() - t0, 3),
        **sp_diag,
    }


# =============================================================================
# Stage 2B Helper: Smallest-Lag-First Recursive HIML-RoPE (ANY d_head = 32..128+)
# =============================================================================

def _factor_T_recursive_himl(
    eval_multilag_fn: Callable[[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    L_Q_all: np.ndarray,
    L_K_all: np.ndarray,
    rope_theta: np.ndarray,
    sep_thr: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray, list]:
    """Biorthogonal-Nullspace Recursive Hierarchical Multi-Lag RoPE Factorization (pure binary64).

    Resolves ALL RoPE frequencies for ANY head width (d_head = 32, 64, 128, ...) with
    ZERO artificial singular-value clamping!
    Key numerical safeguard:
      Computes the complementary unresolved invariant subspace U_lo as the nullspace of the
      LEFT eigenvectors of ONLY the well-separated resolved frequencies (gap >= sep_thr),
      never touching eigenvectors of tightly clustered low-frequency eigenvalues!
    """
    H, d, dh = L_Q_all.shape
    half = dh // 2

    def _ok_mask_for_lag(th_sub: np.ndarray, s: int) -> np.ndarray:
        ang = (s * th_sub) % (2.0 * np.pi)
        ang = np.minimum(ang, 2.0 * np.pi - ang)
        m_sub = len(th_sub)
        ok = np.ones(m_sub, dtype=bool)
        for i in range(m_sub):
            if ang[i] < sep_thr or (np.pi - ang[i]) < sep_thr:
                ok[i] = False
                continue
            for j in range(m_sub):
                if i != j and abs(ang[i] - ang[j]) < sep_thr:
                    ok[i] = False
                    break
        return ok

    def _choose_next_lag(th_sub: np.ndarray, s_cands: List[int]) -> Tuple[int, np.ndarray]:
        m_sub = len(th_sub)
        max_cnt = -1
        best_pair = (s_cands[0], np.zeros(m_sub, dtype=bool))
        for s in s_cands:
            ok = _ok_mask_for_lag(th_sub, s)
            cnt = int(np.sum(ok))
            if cnt > max_cnt:
                max_cnt = cnt
                best_pair = (s, ok)
            # If a moderate lag resolves ALL remaining frequencies cleanly, pick the smallest!
            if cnt == m_sub and (s <= 128 or m_sub <= 2):
                return s, ok
        # Otherwise pick the SMALLEST lag resolving >= 38% of remaining (bounds recursion depth to <= 4 stages
        # while keeping large d_rem at short sequence lengths!)
        target_cnt = min(max_cnt, max(1, int(np.ceil(0.38 * m_sub))))
        for s in s_cands:
            ok = _ok_mask_for_lag(th_sub, s)
            if int(np.sum(ok)) >= target_cnt:
                return s, ok
        return best_pair

    def _pair_complex_and_real(T: np.ndarray):
        m_dim = T.shape[0]
        evals, evecs = np.linalg.eig(T)
        used = np.zeros(m_dim, dtype=bool)
        pairs = []
        for i in range(m_dim):
            if used[i] or abs(evals[i].imag) <= 1e-10:
                continue
            cands = [j for j in range(i + 1, m_dim) if not used[j]]
            j = min(cands, key=lambda idx: abs(evals[idx] - np.conj(evals[i])))
            used[i] = used[j] = True
            v = evecs[:, i] if evals[i].imag > 0 else evecs[:, j]
            ev_p = evals[i] if evals[i].imag > 0 else evals[j]
            vn = max(float(np.linalg.norm(v)), 1e-30)
            pairs.append((abs(float(np.angle(ev_p))), np.real(v) / vn, np.imag(v) / vn))
        reals = sorted([i for i in range(m_dim) if not used[i]], key=lambda idx: float(evals[idx].real))
        for k_r in range(0, len(reals) - 1, 2):
            v1 = np.real(evecs[:, reals[k_r]])
            v1 /= max(float(np.linalg.norm(v1)), 1e-30)
            v2 = np.real(evecs[:, reals[k_r + 1]])
            v2 = v2 - float(np.dot(v1, v2)) * v1
            v2 /= max(float(np.linalg.norm(v2)), 1e-30)
            ang = 0.0 if float(evals[reals[k_r]].real + evals[reals[k_r + 1]].real) >= 0 else float(np.pi)
            pairs.append((ang, v1, v2))
        return pairs

    rem_freqs = np.arange(half, dtype=np.int64)
    P_rem = [np.eye(dh, dtype=np.float64) for _ in range(H)]
    Q_rem = [np.eye(dh, dtype=np.float64) for _ in range(H)]
    resolved_freqs: List[int] = []
    A_res: List[List[np.ndarray]] = [[] for _ in range(H)]
    Q_res: List[List[np.ndarray]] = [[] for _ in range(H)]
    lags_used = []

    lag_ladder = [1, 3, 5, 7, 11, 17, 23, 37, 47, 71, 97, 149, 199, 293, 397, 599, 797, 1193, 1597, 2399, 3191]

    while len(rem_freqs) > 0:
        d_rem = 2 * len(rem_freqs)
        th_rem = rope_theta[rem_freqs]
        s_med = max(1, int(round(1.5 / max(float(np.median(th_rem)), 1e-6))))
        s_min = max(1, int(round(1.5 / max(float(np.min(th_rem)), 1e-6))))
        cands = sorted(set(lag_ladder + [s_med, s_min]))
        s_use, ok_mask = _choose_next_lag(th_rem, cands)
        if not np.any(ok_mask):
            raise ValueError(f"HIML-RoPE could not separate remaining frequencies {th_rem}")
        lags_used.append((int(s_use), int(np.sum(ok_mask)), int(np.sum(~ok_mask))))

        n_t = max(int(2.6 * d_rem * d_rem) + 20, 32)
        X_t, Y_t, rhs_all, val_all, w_all = eval_multilag_fn(s_use, n_t)

        R_res_s = (
            build_rope_matrix(rope_theta[np.array(resolved_freqs)], step=-s_use)
            if len(resolved_freqs) > 0
            else None
        )

        hi_loc = np.where(ok_mask)[0]
        lo_loc = np.where(~ok_mask)[0]
        hi_freqs = rem_freqs[hi_loc]
        hi_angs = np.minimum(
            (s_use * rope_theta[hi_freqs]) % (2.0 * np.pi),
            2.0 * np.pi - ((s_use * rope_theta[hi_freqs]) % (2.0 * np.pi)),
        )

        n_cols_t = d_rem * d_rem
        for h in range(H):
            vh = val_all[h]
            if int(np.sum(vh)) < n_cols_t + 8:
                vh = np.ones(len(vh), dtype=bool)
            qy_full = Y_t[vh] @ L_Q_all[h]
            kx_full = X_t[vh] @ L_K_all[h].T
            rhs_h = rhs_all[h, vh].copy()
            wh = w_all[h, vh]
            if R_res_s is not None:
                A_cat = np.hstack(A_res[h])
                Q_cat = np.vstack(Q_res[h])
                rhs_h -= np.sum(((qy_full @ A_cat) @ R_res_s) * (kx_full @ Q_cat.T), axis=1)
            qy_r = qy_full @ P_rem[h]
            kx_r = kx_full @ Q_rem[h].T

            # Gauss-Markov inverse-variance weighted least squares!
            if n_cols_t >= 400:
                AtA = np.zeros((n_cols_t, n_cols_t), dtype=np.float64)
                Atb = np.zeros(n_cols_t, dtype=np.float64)
                n_v = qy_r.shape[0]
                for s0 in range(0, n_v, 1024):
                    e0 = min(n_v, s0 + 1024)
                    wb = wh[s0:e0]
                    Ab = (qy_r[s0:e0, :, None] * kx_r[s0:e0, None, :]).reshape(e0 - s0, n_cols_t) * wb[:, None]
                    AtA += Ab.T @ Ab
                    Atb += Ab.T @ (rhs_h[s0:e0] * wb)
                try:
                    cf, lf = cho_factor(AtA, overwrite_a=True, check_finite=False)
                    T_sub = cho_solve((cf, lf), Atb, check_finite=False).reshape(d_rem, d_rem)
                except np.linalg.LinAlgError:
                    A_T = (qy_r[:, :, None] * kx_r[:, None, :]).reshape(-1, n_cols_t) * wh[:, None]
                    T_sub = np.linalg.lstsq(A_T, rhs_h * wh, rcond=None)[0].reshape(d_rem, d_rem)
            else:
                A_T = (qy_r[:, :, None] * kx_r[:, None, :]).reshape(-1, n_cols_t) * wh[:, None]
                T_sub = np.linalg.lstsq(A_T, rhs_h * wh, rcond=None)[0].reshape(d_rem, d_rem)

            # Right eigenpairs for well-separated hi_freqs
            pairs_r = _pair_complex_and_real(T_sub)
            p_angs_r = np.array([p[0] for p in pairs_r])
            ri_r, ci_r = linear_sum_assignment(np.abs(hi_angs[:, None] - p_angs_r[None, :]))

            A_hi_sub = np.empty((d_rem, 2 * len(hi_loc)), dtype=np.float64)
            for k_p in range(len(hi_loc)):
                rf = hi_freqs[int(ri_r[k_p])]
                c0, c1 = pairs_r[int(ci_r[k_p])][1].copy(), pairs_r[int(ci_r[k_p])][2].copy()
                B2 = np.column_stack([c0, c1])
                M2 = np.linalg.lstsq(B2, T_sub @ B2, rcond=None)[0]
                if M2[1, 0] * (-np.sin(s_use * rope_theta[rf])) < 0.0:
                    c1 = -c1
                A_hi_sub[:, 2 * k_p] = c0
                A_hi_sub[:, 2 * k_p + 1] = c1

            if len(lo_loc) > 0:
                # Exact well-conditioned complementary invariant subspace U_lo = nullspace(L_hi)
                # using LEFT eigenvectors of ONLY the well-separated hi_freqs (avoids cluster ill-conditioning!)
                pairs_l = _pair_complex_and_real(T_sub.T)
                p_angs_l = np.array([p[0] for p in pairs_l])
                _, ci_l = linear_sum_assignment(np.abs(hi_angs[:, None] - p_angs_l[None, :]))
                L_hi = np.empty((2 * len(hi_loc), d_rem), dtype=np.float64)
                for k_p in range(len(hi_loc)):
                    L_hi[2 * k_p] = pairs_l[int(ci_l[k_p])][1]
                    L_hi[2 * k_p + 1] = pairs_l[int(ci_l[k_p])][2]
                _, _, Vt_null = np.linalg.svd(L_hi, full_matrices=True)
                P_lo_sub = Vt_null[2 * len(hi_loc) :, :].T
                P_tot_sub = np.hstack([A_hi_sub, P_lo_sub])
                P_inv_sub = np.linalg.inv(P_tot_sub)
                A_hi_full = P_rem[h] @ A_hi_sub
                Q_hi_full = P_inv_sub[: 2 * len(hi_loc), :] @ Q_rem[h]
                P_rem[h] = P_rem[h] @ P_lo_sub
                Q_rem[h] = P_inv_sub[2 * len(hi_loc) :, :] @ Q_rem[h]
            else:
                P_inv_sub = np.linalg.inv(A_hi_sub)
                A_hi_full = P_rem[h] @ A_hi_sub
                Q_hi_full = P_inv_sub @ Q_rem[h]
                P_rem[h] = np.zeros((dh, 0), dtype=np.float64)
                Q_rem[h] = np.zeros((0, dh), dtype=np.float64)

            for k_p in range(len(hi_loc)):
                A_res[h].append(A_hi_full[:, 2 * k_p : 2 * k_p + 2])
                Q_res[h].append(Q_hi_full[2 * k_p : 2 * k_p + 2, :])

        resolved_freqs.extend(hi_freqs.tolist())
        rem_freqs = rem_freqs[lo_loc]

    scale_dh = float(dh) ** 0.25
    WQ = np.empty((H, dh, d), dtype=np.float64)
    WK = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        for pos_i, rf in enumerate(resolved_freqs):
            R1_inv = build_rope_matrix(np.array([rope_theta[rf]]), step=-1)
            wq2 = scale_dh * (R1_inv @ (L_Q_all[h] @ A_res[h][pos_i]).T)
            wk2 = scale_dh * (Q_res[h][pos_i] @ L_K_all[h])
            nq, nk = float(np.linalg.norm(wq2)), float(np.linalg.norm(wk2))
            if nq > 1e-12 and nk > 1e-12:
                fac = np.sqrt(nk / nq)
                wq2 *= fac
                wk2 /= fac
            WQ[h, 2 * rf : 2 * rf + 2, :] = wq2
            WK[h, 2 * rf : 2 * rf + 2, :] = wk2
    return WQ, WK, lags_used


# =============================================================================
# Stage 2B (H <= d): Deep QK Recovery (Pre-Filtered Pairs + Optimal ALS/Dense + HIML-RoPE)
# =============================================================================

def _solve_rank_r_sensing_rgn(
    X_p: np.ndarray,
    Y_p: np.ndarray,
    b_vec: np.ndarray,
    r: int,
    weights: Optional[np.ndarray] = None,
    max_rgn: int = 12,
    seed: int = 0,
) -> np.ndarray:
    """Matrix-Free Gauss-Markov Weighted Riemannian Gauss-Newton (RGN) with exact O(d r^2)
    QR-SVD Retraction for rank-r bilinear sensing: y_p^T M x_p = b_p.

    Converges quadratically from spectral initialization directly to the statistical noise
    floor (~1e-9 in pure binary64) in 5-8 steps with ZERO [d*r, d*r] matrix allocation,
    scaling cleanly to d=256..512, d_head=64..128 where dense/ALS Cholesky is O(d^3 r^3).
    """
    N, d = X_p.shape
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_n = w / max(float(np.mean(w)), 1e-30)
    w2 = w_n * w_n
    b_norm = max(float(np.linalg.norm(b_vec * w_n)), 1e-30)

    # Unweighted outlier-clipped spectral initialization (avoids response-dependent w^2=(p(1-p))^2
    # attenuation; when |b|<15 retains all samples, E[(y^T M x) y x^T] = M; RGN refines to noise floor).
    b_ok = np.abs(b_vec) < 15.0
    if int(np.sum(b_ok)) >= max(d, 16):
        M0 = (Y_p[b_ok].T * (b_vec[b_ok] / float(np.sum(b_ok)))) @ X_p[b_ok]
    else:
        M0 = (Y_p.T * (b_vec / float(N))) @ X_p
    U0, s0, Vt0 = np.linalg.svd(M0, full_matrices=False)
    U = np.ascontiguousarray(U0[:, :r])
    S = np.diag(s0[:r])
    V = np.ascontiguousarray(Vt0[:r, :].T)

    YU = Y_p @ U
    XV = X_p @ V
    pred = np.sum((YU @ S) * XV, axis=1)
    res = b_vec - pred
    cur_loss = float(np.sum(w2 * (res * res)))
    I_r = np.eye(r, dtype=np.float64)

    def _retract(U_c, S_c, V_c, dS_c, dU_c, dV_c, alpha: float):
        Qu, Ru = np.linalg.qr(np.hstack([U_c, alpha * dU_c]), mode="reduced")
        Qv, Rv = np.linalg.qr(np.hstack([V_c, alpha * dV_c]), mode="reduced")
        k_u = Ru.shape[0]
        k_v = Rv.shape[0]
        K_mid = np.zeros((2 * r, 2 * r), dtype=np.float64)
        K_mid[:r, :r] = S_c + alpha * dS_c
        K_mid[:r, r:] = I_r
        K_mid[r:, :r] = I_r
        # Handle potential rank-deficient [U, dU] if dU == 0
        Uc, sc, Vtc = np.linalg.svd(Ru @ K_mid[: Ru.shape[1], : Rv.shape[1]] @ Rv.T, full_matrices=False)
        U_n = np.ascontiguousarray(Qu[:, :k_u] @ Uc[:, :r])
        S_n = np.diag(sc[:r])
        V_n = np.ascontiguousarray(Qv[:, :k_v] @ Vtc[:r, :].T)
        return U_n, S_n, V_n

    for it in range(max_rgn):
        rel_res = float(np.sqrt(cur_loss) / b_norm)
        if rel_res < 1e-12:
            break

        def _adj(z):
            wz = w2 * z
            gS = YU.T @ (wz[:, None] * XV)
            gU = Y_p.T @ (wz[:, None] * XV)
            gU -= U @ (U.T @ gU)
            gV = X_p.T @ (wz[:, None] * YU)
            gV -= V @ (V.T @ gV)
            return gS, gU, gV

        def _fwd(dS_c, dU_c, dV_c):
            return np.sum((YU @ dS_c + Y_p @ dU_c) * XV, axis=1) + np.sum((X_p @ dV_c) * YU, axis=1)

        rS, rU, rV = _adj(res)
        dS = np.zeros_like(rS)
        dU = np.zeros_like(rU)
        dV = np.zeros_like(rV)
        pS, pU, pV = rS.copy(), rU.copy(), rV.copy()
        rs_old = float(np.sum(rS * rS) + np.sum(rU * rU) + np.sum(rV * rV))
        rhs_n2 = max(rs_old, 1e-30)
        tol_it = max(1e-9, min(0.05, 0.2 * rel_res)) if it < 2 else 1e-8
        damp = 1e-12 if it >= 1 else 1e-9
        for _ in range(70):
            if rs_old <= (tol_it * tol_it) * rhs_n2:
                break
            AS, AU, AV = _adj(_fwd(pS, pU, pV))
            AS += damp * pS
            AU += damp * pU
            AV += damp * pV
            denom = float(np.sum(pS * AS) + np.sum(pU * AU) + np.sum(pV * AV))
            if denom <= 1e-30:
                break
            a_cg = rs_old / denom
            dS += a_cg * pS
            dU += a_cg * pU
            dV += a_cg * pV
            rS -= a_cg * AS
            rU -= a_cg * AU
            rV -= a_cg * AV
            rs_new = float(np.sum(rS * rS) + np.sum(rU * rU) + np.sum(rV * rV))
            beta = rs_new / rs_old
            pS = rS + beta * pS
            pU = rU + beta * pU
            pV = rV + beta * pV
            rs_old = rs_new

        step_rel = float(
            np.sqrt(np.sum(dS * dS) + np.sum(dU * dU) + np.sum(dV * dV))
            / max(float(np.linalg.norm(S)), 1e-30)
        )
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            U_c, S_c, V_c = _retract(U, S, V, dS, dU, dV, alpha)
            YU_c = Y_p @ U_c
            XV_c = X_p @ V_c
            res_c = b_vec - np.sum((YU_c @ S_c) * XV_c, axis=1)
            loss_c = float(np.sum(w2 * (res_c * res_c)))
            if loss_c <= cur_loss * (1.0 + 1e-12):
                U, S, V = U_c, S_c, V_c
                YU, XV, res, cur_loss = YU_c, XV_c, res_c, loss_c
                accepted = True
                break
        if (not accepted) or step_rel < 1e-10:
            break

    return (U @ S) @ V.T


_solve_rank_r_sensing_als = _solve_rank_r_sensing_rgn


def _solve_mov_probs_and_std(
    M_dx: np.ndarray, diff: np.ndarray, I_H: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve M_dx @ p = diff for p in R^H and return per-head diagonal inverse-variance noise factor
    s_h = || (M_dx^+)_{h, :} ||_2 via thin QR + triangular solve when full-column-rank, falling back
    to minimum-norm SVD pseudoinverse whenever R is numerically rank-deficient.
    """
    try:
        Q, R = np.linalg.qr(M_dx, mode="reduced")
        diag_r = np.abs(np.diag(R))
        r_max = float(np.max(diag_r)) if diag_r.size else 0.0
        if diag_r.size == 0 or (r_max > 0.0 and float(np.min(diag_r)) > 1e-12 * r_max):
            p = solve_triangular(R, Q.T @ diff, lower=False, check_finite=False)
            R_inv = solve_triangular(R, I_H, lower=False, check_finite=False)
            s = np.linalg.norm(R_inv, axis=1)
            if np.all(np.isfinite(p)) and np.all(np.isfinite(s)):
                return p, np.maximum(s, 1e-12)
    except np.linalg.LinAlgError:
        pass
    Mp_inv = np.linalg.pinv(M_dx)
    return Mp_inv @ diff, np.maximum(np.linalg.norm(Mp_inv, axis=1), 1e-12)


def recover_qk_deep(
    oracle,
    M_OV: np.ndarray,
    WO: np.ndarray,
    WV: np.ndarray,
    unknown_rope: bool = False,
    capture_g1_for_ordering: bool = True,
    seed: int = 202,
) -> Tuple[RecoveredAttentionHeads, Optional[CachedAntipodalG1]]:
    """Deep-Transformer Stage 2B QK Recovery for H <= d:
      - Pre-filters (X, Y) pairs BEFORE oracle queries whenever H >= d - 2.
      - Uses diagonal inverse-variance weights p(1-p) / ||(M_OV_dx)^+_{h,:}||_2 in the low-rank
        RGN, compact dense (n_unknowns <= 2048), and projected-T solvers (wide dense Cholesky
        uses unweighted normal equations with Woodbury extreme-tail downdating).
      - Auto-selects Antipodal Rank-d_head RGN vs Streaming Dense Cholesky based on query & memory efficiency.
      - Uses Precision-Aware Projected d_head x d_head T-Matrix Solver OR Recursive HIML-RoPE.
      - Captures CachedAntipodalG1 for Stage 3 ordering.
    """
    t0 = time.perf_counter()
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    rng = np.random.default_rng(seed)
    noisy = (oracle.prec_mode == 0)
    p_lo = 1e-6 if noisy else 1e-10
    I_H = np.eye(H, dtype=np.float64)
    # Near-square H >= d-2 amplifies G0 & M_OV noise by cond(M_OV_dx); tighten cap when cheap!
    cond_cap = 45.0 if (noisy and H >= d - 2 and H <= 64) else 200.0

    # Optimal RGN vs Dense Cholesky selector (strictly query- and memory-optimal!)
    use_lowrank_m1 = (d >= 48) and (
        (2.0 * 2.5 * dh * (2 * d - dh) < 1.5 * d * d) or (d >= 160 and dh < d // 2)
    )

    if use_lowrank_m1:
        n_m1_pairs = max(int(np.ceil(2.5 * dh * (2 * d - dh))), 400)
        m_tot = cfg.total_ffn
        oversamp = 1.35 if (H * m_tot) >= 15000 else 1.25
        n_cache = min(n_m1_pairs, int(np.ceil(oversamp * H * m_tot / d)) + 8) if capture_g1_for_ordering else 0

        X_p, Y_p, pair_diag = sample_conditioned_pairs(M_OV, n_m1_pairs, rng, cond_max=cond_cap, antipodal=True)

        seq2_p = np.stack([X_p, Y_p], axis=1)
        seq2_n = np.stack([-X_p, Y_p], axis=1)
        seq1_p = Y_p[:, None, :]

        G0_2p, G1_2p, _ = oracle.eval_G0_G1(seq2_p, need_G1=capture_g1_for_ordering)
        G0_2n = oracle.eval_G0(seq2_n)
        G0_1p, G1_1p, _ = oracle.eval_G0_G1(seq1_p, need_G1=capture_g1_for_ordering)

        diff_p = G0_2p[:, 1, :] - G0_1p[:, 0, :]
        diff_n = G0_2n[:, 1, :] - G0_1p[:, 0, :]

        # Chunked pair inversion: avoids allocating two [N, d, H] tensors (52.5 GiB at 48L -> 0.38 GiB!)
        p_pos = np.empty((n_m1_pairs, H), dtype=np.float64)
        p_neg = np.empty((n_m1_pairs, H), dtype=np.float64)
        s_pos = np.empty((n_m1_pairs, H), dtype=np.float64)
        s_neg = np.empty((n_m1_pairs, H), dtype=np.float64)
        dx_blk = 512
        for s0 in range(0, n_m1_pairs, dx_blk):
            e0 = min(n_m1_pairs, s0 + dx_blk)
            MOV_p = np.einsum("hij,pj->pih", M_OV, X_p[s0:e0] - Y_p[s0:e0])
            MOV_n = np.einsum("hij,pj->pih", M_OV, -X_p[s0:e0] - Y_p[s0:e0])
            for loc in range(e0 - s0):
                p_pos[s0 + loc], s_pos[s0 + loc] = _solve_mov_probs_and_std(MOV_p[loc], diff_p[s0 + loc], I_H)
                p_neg[s0 + loc], s_neg[s0 + loc] = _solve_mov_probs_and_std(MOV_n[loc], diff_n[s0 + loc], I_H)
            del MOV_p, MOV_n

        M1_all = np.empty((H, d, d), dtype=np.float64)
        for h in range(H):
            valid = (
                (p_pos[:, h] > p_lo) & (p_pos[:, h] < 1.0 - p_lo)
                & (p_neg[:, h] > p_lo) & (p_neg[:, h] < 1.0 - p_lo)
            )
            if int(np.sum(valid)) < 2 * dh * d:
                pp = np.clip(p_pos[:, h], 1e-12, 1.0 - 1e-12)
                pn = np.clip(p_neg[:, h], 1e-12, 1.0 - 1e-12)
                b_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
                w_h = 1.0 / np.sqrt(
                    (s_pos[:, h] / (pp * (1.0 - pp))) ** 2 + (s_neg[:, h] / (pn * (1.0 - pn))) ** 2
                )
                M1_all[h] = _solve_rank_r_sensing_als(X_p, Y_p, b_h, dh, weights=w_h, seed=seed + h)
            else:
                pp = p_pos[valid, h]
                pn = p_neg[valid, h]
                b_h = 0.5 * (np.log(pp / (1.0 - pp)) - np.log(pn / (1.0 - pn)))
                w_h = 1.0 / np.sqrt(
                    (s_pos[valid, h] / (pp * (1.0 - pp))) ** 2 + (s_neg[valid, h] / (pn * (1.0 - pn))) ** 2
                )
                M1_all[h] = _solve_rank_r_sensing_als(X_p[valid], Y_p[valid], b_h, dh, weights=w_h, seed=seed + h)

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
        D2 = (d * (d + 1)) // 2
        n_unknowns = d * d + D2
        # Give near-square H >= d-2 modest 1.5x overdetermination when n_unknowns <= 2048 so weighted LS averages down cond noise
        n_pairs = (int(1.5 * n_unknowns) + 2 * d) if (noisy and H >= d - 2 and n_unknowns <= 2048) else (n_unknowns + 2 * d)
        X_p, Y_p, pair_diag = sample_conditioned_pairs(M_OV, n_pairs, rng, cond_max=cond_cap, antipodal=True)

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

        probs_raw = np.empty((n_pairs, H), dtype=np.float64)
        s_raw = np.empty((n_pairs, H), dtype=np.float64)
        for s0 in range(0, n_pairs, 512):
            e0 = min(n_pairs, s0 + 512)
            MOV_b = np.einsum("hij,pj->pih", M_OV, X_p[s0:e0] - Y_p[s0:e0])
            for loc in range(e0 - s0):
                probs_raw[s0 + loc], s_raw[s0 + loc] = _solve_mov_probs_and_std(MOV_b[loc], diff_p[s0 + loc], I_H)
            del MOV_b
        tri_i, tri_j = np.triu_indices(d)
        sym_mult = np.where(tri_i == tri_j, -1.0, -2.0)

        if n_unknowns <= 2048:
            # Per-head exact Gauss-Markov inverse-std weighting w_{p,h} = p_h*(1 - p_h) / ||(M_OV_dx)^+_{h,:}||_2!
            A_full = np.empty((n_pairs, n_unknowns), dtype=np.float64)
            A_full[:, : d * d] = (Y_p[:, :, None] * X_p[:, None, :]).reshape(n_pairs, d * d)
            A_full[:, d * d :] = sym_mult[None, :] * Y_p[:, tri_i] * Y_p[:, tri_j]
            M1_all = np.empty((H, d, d), dtype=np.float64)
            for h in range(H):
                ph_raw = probs_raw[:, h]
                ph = np.clip(ph_raw, 1e-12, 1.0 - 1e-12)
                loh = np.log(ph / (1.0 - ph))
                gm_w = (ph * (1.0 - ph)) / s_raw[:, h]
                wh = np.where((ph_raw > p_lo) & (ph_raw < 1.0 - p_lo), gm_w, 0.0)
                if int(np.sum(wh > 0.0)) < n_unknowns + 4:
                    wh = gm_w
                sol_h = _solve_tall_ls(A_full * wh[:, None], loh * wh)
                M1_all[h] = sol_h[: d * d].reshape(d, d)
            del A_full
        else:
            # Wide dense streaming Cholesky with per-head outlier downdating for extreme-tail p_h!
            probs = np.clip(probs_raw, 1e-12, 1.0 - 1e-12)
            log_odds = np.log(probs / (1.0 - probs))
            AtA = np.zeros((n_unknowns, n_unknowns), dtype=np.float64)
            AtB = np.zeros((n_unknowns, H), dtype=np.float64)
            for s0_i in range(0, n_pairs, 512):
                e0_i = min(n_pairs, s0_i + 512)
                Ab = np.empty((e0_i - s0_i, n_unknowns), dtype=np.float64)
                Ab[:, : d * d] = (Y_p[s0_i:e0_i, :, None] * X_p[s0_i:e0_i, None, :]).reshape(e0_i - s0_i, d * d)
                Ab[:, d * d :] = sym_mult[None, :] * Y_p[s0_i:e0_i, tri_i] * Y_p[s0_i:e0_i, tri_j]
                AtA += Ab.T @ Ab
                AtB += Ab.T @ log_odds[s0_i:e0_i]
            # Exact Woodbury rank-k downdate for any extreme-tail pairs p < p_tail or p > 1 - p_tail
            # (zero copy of AtA and ~1000x faster than re-factoring AtA per head!)
            p_tail = 1e-4 if noisy else 1e-8
            c_qk, low_qk = cho_factor(AtA, overwrite_a=True, check_finite=False)
            sol_all = cho_solve((c_qk, low_qk), AtB, check_finite=False)
            M1_all = sol_all[: d * d, :].T.reshape(H, d, d)
            for h in range(H):
                bad = np.where((probs_raw[:, h] <= p_tail) | (probs_raw[:, h] >= 1.0 - p_tail))[0]
                if 0 < len(bad) <= min(256, n_pairs - n_unknowns - 4):
                    Ab_b = np.empty((len(bad), n_unknowns), dtype=np.float64)
                    Ab_b[:, : d * d] = (Y_p[bad, :, None] * X_p[bad, None, :]).reshape(len(bad), d * d)
                    Ab_b[:, d * d :] = sym_mult[None, :] * Y_p[bad, tri_i] * Y_p[bad, tri_j]
                    try:
                        Z_b = cho_solve((c_qk, low_qk), Ab_b.T, check_finite=False)
                        S_b = np.eye(len(bad), dtype=np.float64) - Ab_b @ Z_b
                        y_b = np.linalg.solve(S_b, Ab_b @ sol_all[:, h] - log_odds[bad, h])
                        sol_h = sol_all[:, h] + Z_b @ y_b
                        M1_all[h] = sol_h[: d * d].reshape(d, d)
                    except np.linalg.LinAlgError:
                        pass
            del AtA, AtB, c_qk
            if n_unknowns >= 4096:
                gc.collect()

    # Factor M1_all[h] = L_Q[h] @ L_K[h]
    L_Q_all = np.empty((H, d, dh), dtype=np.float64)
    L_K_all = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M1_all[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 1e-30))
        L_Q_all[h] = U[:, :dh] * sr[None, :]
        L_K_all[h] = sr[:, None] * Vt[:dh, :]

    known_theta = None if unknown_rope else cfg.rope_theta
    if unknown_rope:
        step_s = 1
        min_gap_s = 1.0
        use_himl = False
    elif not noisy:
        # In dd106/mpfr113 (~1e-28 G0), tiny lags (step_s=1..16) achieve ~1e-10+ accuracy 50-100x faster!
        step_s = _choose_optimal_rope_step(cfg.rope_theta, s_max=32, target_gap=1e-3)
        min_gap_s = _min_rope_gap(cfg.rope_theta, step_s)
        use_himl = (min_gap_s < 5e-4)
    else:
        step_s = _choose_optimal_rope_step(cfg.rope_theta, s_max=256, target_gap=0.20)
        min_gap_s = _min_rope_gap(cfg.rope_theta, step_s)
        use_himl = (min_gap_s < 0.05)

    def _eval_multilag_antipodal(s_lag: int, n_req: int):
        # Reuse already-conditioned (X_p, Y_p, G0_1p) prefix when n_req <= len(X_p)!
        if n_req <= X_p.shape[0]:
            Xt, Yt = X_p[:n_req], Y_p[:n_req]
            G0_1_use = G0_1p[:n_req, 0, :]
        else:
            extra = n_req - X_p.shape[0]
            Xe, Ye, _ = sample_conditioned_pairs(M_OV, extra, rng, cond_max=cond_cap, antipodal=True)
            G0_1e = oracle.eval_G0(Ye[:, None, :])[:, 0, :]
            Xt = np.vstack([X_p, Xe])
            Yt = np.vstack([Y_p, Ye])
            G0_1_use = np.vstack([G0_1p[:, 0, :], G0_1e])

        Y_rep = np.repeat(Yt[:, None, :], s_lag + 1, axis=1)
        seq_pos = np.concatenate([Xt[:, None, :], Y_rep], axis=1)
        seq_neg = np.concatenate([-Xt[:, None, :], Y_rep], axis=1)
        G0_pos = oracle.eval_G0(seq_pos)[:, -1, :]
        G0_neg = oracle.eval_G0(seq_neg)[:, -1, :]
        dp = G0_pos - G0_1_use
        dn = G0_neg - G0_1_use
        rhs = np.empty((H, n_req), dtype=np.float64)
        val = np.empty((H, n_req), dtype=bool)
        wts = np.empty((H, n_req), dtype=np.float64)
        for s0 in range(0, n_req, 512):
            e0 = min(n_req, s0 + 512)
            Mp = np.einsum("hij,pj->pih", M_OV, Xt[s0:e0] - Yt[s0:e0])
            Mn = np.einsum("hij,pj->pih", M_OV, -Xt[s0:e0] - Yt[s0:e0])
            for loc in range(e0 - s0):
                p = s0 + loc
                pp, sp = _solve_mov_probs_and_std(Mp[loc], dp[p], I_H)
                pn, sn = _solve_mov_probs_and_std(Mn[loc], dn[p], I_H)
                v = (pp > p_lo) & (pp < 1.0 - p_lo) & (pn > p_lo) & (pn < 1.0 - p_lo)
                ppc = np.clip(pp, 1e-12, 1.0 - 1e-12)
                pnc = np.clip(pn, 1e-12, 1.0 - 1e-12)
                rhs[:, p] = 0.5 * (np.log(ppc / (1.0 - ppc)) - np.log(pnc / (1.0 - pnc)))
                wts[:, p] = 1.0 / np.sqrt(
                    (sp / (ppc * (1.0 - ppc))) ** 2 + (sn / (pnc * (1.0 - pnc))) ** 2
                )
                val[:, p] = v
            del Mp, Mn
        return Xt, Yt, rhs, val, wts

    if use_himl:
        WQ, WK, lags_used = _factor_T_recursive_himl(
            _eval_multilag_antipodal, L_Q_all, L_K_all, cfg.rope_theta, sep_thr=0.06
        )
        rope_rec = cfg.rope_theta.copy()
        t_diag = {"rope_mode": "recursive_himl", "himl_lags": lags_used}
    else:
        # In pure binary64 at long single-lag s (where softmax p_h ~ 1/(s+1)), oversample T_h pairs
        # modestly (and 2x more at near-square H >= d-2 where M_OV_dx inversion amplifies variance)
        # so diagonal inverse-variance weighted LS averages noise cleanly below 1e-5!
        if noisy and step_s >= 80 and dh <= 16:
            t_mult = 16.0 if H >= d - 2 else 8.0
        else:
            t_mult = 4.0
        n_t = max(int(t_mult * dh * dh) + 48, 128)
        X_t, Y_t, rhs_all, val_all, w_all = _eval_multilag_antipodal(step_s, n_t)
        WQ = np.empty((H, dh, d), dtype=np.float64)
        WK = np.empty((H, dh, d), dtype=np.float64)
        theta_collected = []
        for h in range(H):
            vh = val_all[h]
            if int(np.sum(vh)) < dh * dh + 8:
                vh = np.ones(n_t, dtype=bool)
            qy = Y_t[vh] @ L_Q_all[h]
            kx = X_t[vh] @ L_K_all[h].T
            wh = w_all[h, vh]
            A_T = (qy[:, :, None] * kx[:, None, :]).reshape(-1, dh * dh) * wh[:, None]
            T_h = _solve_tall_ls(A_T, rhs_all[h, vh] * wh).reshape(dh, dh)
            WQ[h], WK[h], th_h = _factor_T_eigendecomp(T_h, L_Q_all[h], L_K_all[h], known_theta, step_s=step_s)
            theta_collected.append(th_h)
        rope_rec = cfg.rope_theta.copy() if not unknown_rope else np.mean(np.array(theta_collected), axis=0)
        t_diag = {"rope_mode": "single_lag_projected_T", "step_s": step_s, "n_t_pairs": n_t}

    return RecoveredAttentionHeads(
        M_OV=M_OV,
        WQ=WQ,
        WK=WK,
        WV=WV,
        WO=WO,
        rope_theta=rope_rec,
        diagnostics={
            "qk_method": "antipodal_rank_dh_rgn" if use_lowrank_m1 else "cholesky_dense",
            "qk_time_s": round(time.perf_counter() - t0, 3),
            **pair_diag,
            **t_diag,
        },
    ), cached_g1


# =============================================================================
# Stage 2B (H > d, dh < d): Polarized-t^2 + Eigenvalue Trace-Fix (ZERO Vandermonde!)
# =============================================================================

def _find_trace_candidates(
    M_tf: np.ndarray, rank_r: int, tail_thresh: float = 1e-2
) -> List[Tuple[float, np.ndarray, float]]:
    """Find ALL distinct real trace shifts `alpha` for which `M_tf + alpha*I` has numerical rank <= rank_r.

    Uses bounded 1D minimization (`method='bounded'`, immune to Brent 3-point bracket failures)
    and scale-relative eigenvalue deduplication (`tol_cluster = 1e-6 * max(1, ||M_tf||)`).
    """
    d = M_tf.shape[0]
    m_scale = max(1.0, float(np.linalg.norm(M_tf)))
    tol_cluster = 1e-6 * m_scale
    rad = 0.25 * m_scale

    evals = np.linalg.eigvals(M_tf)
    reals = np.real(evals[np.abs(np.imag(evals)) < 1e-2 * m_scale])
    if len(reals) == 0:
        reals = np.real(evals)
    I_d = np.eye(d, dtype=np.float64)

    seeds: List[float] = []
    for ev in np.sort(reals):
        a = -float(ev)
        if not any(abs(a - s) < tol_cluster for s in seeds):
            seeds.append(a)

    scored: List[Tuple[float, float, np.ndarray, float]] = []
    for si, a0 in enumerate(seeds):
        sv0 = np.linalg.svd(M_tf + a0 * I_d, compute_uv=False)
        tr0 = float(sv0[rank_r] / max(sv0[rank_r - 1], 1e-30))
        # Restrict local search radius to < 0.45 * nearest neighbor spacing so distinct minima never merge!
        local_rad = rad
        if len(seeds) > 1:
            dists = [abs(a0 - seeds[sj]) for sj in range(len(seeds)) if sj != si]
            local_rad = min(rad, 0.45 * min(dists))
        if (tr0 < max(tail_thresh * 5.0, 0.25) or len(seeds) <= 4) and local_rad > 1e-12:
            res = minimize_scalar(
                lambda a: float(np.sum(np.linalg.svd(M_tf + a * I_d, compute_uv=False)[rank_r:] ** 2)),
                bounds=(a0 - local_rad, a0 + local_rad),
                method="bounded",
                options={"xatol": 1e-13},
            )
            a_opt = float(res.x)
        else:
            a_opt = a0
        M_fix = M_tf + a_opt * I_d
        U, s, Vt = np.linalg.svd(M_fix, full_matrices=False)
        M_clean = (U[:, :rank_r] * s[:rank_r][None, :]) @ Vt[:rank_r, :]
        tail_ratio = float(s[rank_r] / max(s[rank_r - 1], 1e-30))
        if not any(abs(a_opt - prev[1]) < tol_cluster for prev in scored):
            scored.append((tail_ratio, a_opt, M_clean, tail_ratio))

    scored.sort(key=lambda x: x[0])
    best_tr = scored[0][0]
    cands = [(a_opt, Mc, tr) for (_, a_opt, Mc, tr) in scored if tr <= max(tail_thresh, 20.0 * best_tr)]
    return cands if cands else [(scored[0][1], scored[0][2], scored[0][3])]


def _fix_trace_from_rank(M_tf: np.ndarray, rank_r: int) -> Tuple[np.ndarray, float]:
    """Given M_tf = M - alpha * I where rank(M) = rank_r < d, recover alpha via the
    (d - rank_r)-fold repeated real eigenvalue -alpha of M_tf, refined by 1D tail minimization.
    """
    cands = _find_trace_candidates(M_tf, rank_r)
    return cands[0][1], cands[0][2]


def recover_qk_polarized_t2(
    oracle,
    M_OV: np.ndarray,
    WO: np.ndarray,
    WV: np.ndarray,
    seed: int = 202,
) -> RecoveredAttentionHeads:
    """Vandermonde-Free H > d Stage 2B QK Recovery via Polarized-t^2 + Eigenvalue Trace-Fix!

    For any H > d with d_head < d, the polarized 2nd-order spherical difference
        c_2((e_a + e_b)/sqrt(2)) - c_2((e_a - e_b)/sqrt(2))
        = sum_h p_h(1 - p_h) [ (y^T M_delta^{(h)} e_a) (M_OV^{(h)} e_b) + (y^T M_delta^{(h)} e_b) (M_OV^{(h)} e_a) ]
    decouples ALL H heads directly via linear least squares at ANY single lag delta, completely
    eliminating Opt 2C's ill-conditioned trigonometric Vandermonde matrix!
    Because e_a perp y leaves M_1 up to alpha*I, _fix_trace_from_rank recovers exact alpha from
    rank(M_1) = d_head < d, and then single-lag or recursive HIML-RoPE extracts exact (WQ, WK).
    """
    t0 = time.perf_counter()
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    assert dh < d, "Polarized-t^2 trace-fix requires d_head < d"
    rng = np.random.default_rng(seed)

    # Choose K_dir so (K_dir*(K_dir-1)/2)*d >= 1.3 * H * K_dir (overdetermined A2)
    K_dir = min(d - 1, max(6, int(np.ceil(2.6 * H / d)) + 2))
    assert (K_dir * (K_dir - 1) // 2) * d >= H * K_dir, f"Insufficient K_dir={K_dir} for H={H}, d={d}"
    pairs = [(a, b) for a in range(K_dir) for b in range(a + 1, K_dir)]
    n_pairs_k = len(pairs)
    inv_s2 = 1.0 / np.sqrt(2.0)

    noisy = (oracle.prec_mode == 0)
    t_n2 = chebyshev_symmetric_nodes(8, 0.045 * np.sqrt(d)) if noisy else chebyshev_symmetric_nodes(4, 1e-4)
    p_lo = 1e-4 if noisy else 1e-8

    def _probe_pol(Y_pts: np.ndarray, lag_delta: int):
        n_y = Y_pts.shape[0]
        n_seq = lag_delta + 1
        Y_o = np.empty((n_y * K_dir, d), dtype=np.float64)
        E_o = np.empty((n_y * K_dir, d), dtype=np.float64)
        V = np.empty((n_y * K_dir, H), dtype=np.float64)
        W = np.empty((n_y * K_dir, H), dtype=np.float64)
        val = np.ones((n_y * K_dir, H), dtype=bool)
        P_y_all = np.empty((n_y, H), dtype=np.float64)
        for yi in range(n_y):
            y = Y_pts[yi]
            Vr = rng.normal(size=(K_dir, d))
            Vr -= (Vr @ y)[:, None] * y[None, :] / d
            E = np.linalg.qr(Vr.T, mode="reduced")[0].T  # [K_dir, d]
            dirs = np.empty((2 * n_pairs_k, d), dtype=np.float64)
            for pi, (a, b) in enumerate(pairs):
                dirs[2 * pi] = (E[a] + E[b]) * inv_s2
                dirs[2 * pi + 1] = (E[a] - E[b]) * inv_s2
            out = oracle.eval_attn_perturb(n_seq, y, [0], dirs, t_n2, orders=(1, 2))
            J1 = out[0, 0, :, n_seq - 1, :]  # [2*n_pairs_k, d]
            J2 = out[1, 0, :, n_seq - 1, :]  # [2*n_pairs_k, d]

            A1 = np.einsum("hij,mj->mih", M_OV, dirs).reshape(2 * n_pairs_k * d, H)
            p_y = np.linalg.lstsq(A1, J1.reshape(-1), rcond=None)[0]
            P_y_all[yi] = p_y
            p1mp = p_y * (1.0 - p_y)

            ME = np.einsum("hij,aj->ahi", M_OV, E)  # [K_dir, H, d]
            A2 = np.zeros((n_pairs_k * d, H * K_dir), dtype=np.float64)
            rhs2 = np.empty((n_pairs_k, d), dtype=np.float64)
            for pi, (a, b) in enumerate(pairs):
                rhs2[pi] = J2[2 * pi] - J2[2 * pi + 1]
                rs = slice(pi * d, (pi + 1) * d)
                for h in range(H):
                    A2[rs, h * K_dir + b] = ME[a, h]
                    A2[rs, h * K_dir + a] = ME[b, h]
            C_hk = _solve_tall_ls(A2, rhs2.reshape(-1)).reshape(H, K_dir)

            sl = slice(yi * K_dir, (yi + 1) * K_dir)
            Y_o[sl] = y[None, :]
            E_o[sl] = E
            for h in range(H):
                if p_lo < p_y[h] < 1.0 - p_lo:
                    V[sl, h] = C_hk[h] / p1mp[h]
                    # Exact Gauss-Markov weight proportional to p_h*(1 - p_h)!
                    W[sl, h] = p1mp[h]
                else:
                    V[sl, h] = 0.0
                    W[sl, h] = 0.0
                    val[sl, h] = False
        return Y_o, E_o, V, val, W, P_y_all

    # Step 1: Recover M_1^{(h)} at lag delta = 1 via Polarized-t^2 + Eigenvalue Trace-Fix!
    n_y1 = int(np.ceil(1.5 * d * d / K_dir)) + 6
    Y1 = rng.normal(size=(n_y1, d))
    Y1 = Y1 / np.linalg.norm(Y1, axis=-1, keepdims=True) * np.sqrt(d)
    Y_o1, E_o1, V1, val1, W1, P_y1 = _probe_pol(Y1, lag_delta=1)

    M1_all = np.empty((H, d, d), dtype=np.float64)
    L_Q_all = np.empty((H, d, dh), dtype=np.float64)
    L_K_all = np.empty((H, dh, d), dtype=np.float64)
    cand_lists: List[List[Tuple[float, np.ndarray, float]]] = []
    max_tail_ratio = 0.0
    n_trace_ambiguous = 0

    # Gauss-Markov weighted M_tf solve per head (exact inverse noise std = p_h*(1 - p_h)!)
    if d * d >= 400:
        for h in range(H):
            vh = val1[:, h]
            idx_v = np.where(vh)[0]
            AtA_h = np.zeros((d * d, d * d), dtype=np.float64)
            Atb_h = np.zeros(d * d, dtype=np.float64)
            for s0 in range(0, len(idx_v), 512):
                ii = idx_v[s0 : s0 + 512]
                wb = W1[ii, h]
                Ab = (Y_o1[ii, :, None] * E_o1[ii, None, :]).reshape(len(ii), d * d) * wb[:, None]
                AtA_h += Ab.T @ Ab
                Atb_h += Ab.T @ (V1[ii, h] * wb)
            AtA_h[np.arange(d * d), np.arange(d * d)] += 1e-12
            cf, lf = cho_factor(AtA_h, overwrite_a=True, check_finite=False)
            M_tf = cho_solve((cf, lf), Atb_h, check_finite=False).reshape(d, d)
            cands = _find_trace_candidates(M_tf, dh)
            cand_lists.append(cands)
            if len(cands) > 1:
                n_trace_ambiguous += 1
            M1_all[h], tr = cands[0][1], cands[0][2]
            max_tail_ratio = max(max_tail_ratio, tr)
    else:
        A_m1 = (Y_o1[:, :, None] * E_o1[:, None, :]).reshape(-1, d * d)
        for h in range(H):
            vh = val1[:, h]
            wh = W1[vh, h]
            M_tf = np.linalg.lstsq(A_m1[vh] * wh[:, None], V1[vh, h] * wh, rcond=None)[0].reshape(d, d)
            cands = _find_trace_candidates(M_tf, dh)
            cand_lists.append(cands)
            if len(cands) > 1:
                n_trace_ambiguous += 1
            M1_all[h], tr = cands[0][1], cands[0][2]
            max_tail_ratio = max(max_tail_ratio, tr)

    for h in range(H):
        if len(cand_lists[h]) > 1:
            # Defer SVD of ambiguous heads to the protected per-candidate loop so a singular 1st candidate
            # can NEVER abort before competing trace candidates are scored!
            L_Q_all[h].fill(0.0)
            L_K_all[h].fill(0.0)
            continue
        U, s, Vt = np.linalg.svd(M1_all[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 1e-30))
        L_Q_all[h] = U[:, :dh] * sr[None, :]
        L_K_all[h] = sr[:, None] * Vt[:dh, :]

    # Step 2: Recover projected T_h via precision-aware single-lag OR Cost-Aware Recursive HIML-RoPE!
    if not noisy:
        step_s = _choose_optimal_rope_step(cfg.rope_theta, s_max=32, target_gap=1e-3)
        min_gap_s = _min_rope_gap(cfg.rope_theta, step_s)
        use_himl = (min_gap_s < 5e-4)
        himl_sep = 1e-3
    else:
        step_s = _choose_optimal_rope_step(cfg.rope_theta, s_max=256, target_gap=0.20)
        min_gap_s = _min_rope_gap(cfg.rope_theta, step_s)
        use_himl = (min_gap_s < 0.05)
        himl_sep = 0.06

    def _eval_multilag_pol(s_lag: int, n_req: int):
        n_yt = int(np.ceil(n_req / K_dir)) + 4
        Yt = rng.normal(size=(n_yt, d))
        Yt = Yt / np.linalg.norm(Yt, axis=-1, keepdims=True) * np.sqrt(d)
        Y_ot, E_ot, Vt_v, valt, Wt_v, _ = _probe_pol(Yt, lag_delta=1 + s_lag)
        return E_ot, Y_ot, Vt_v.T, valt.T, Wt_v.T

    if use_himl:
        # Cache lag evaluations so any trace-ambiguous head can evaluate all competing candidates with ZERO extra queries!
        lag_cache = {}
        def _eval_multilag_pol_cached(s_lag: int, n_req: int):
            if s_lag not in lag_cache or lag_cache[s_lag][0].shape[0] < n_req:
                lag_cache[s_lag] = _eval_multilag_pol(s_lag, n_req)
            return lag_cache[s_lag]

        WQ = np.empty((H, dh, d), dtype=np.float64)
        WK = np.empty((H, dh, d), dtype=np.float64)
        unambig = [h for h in range(H) if len(cand_lists[h]) <= 1]
        ambig = [h for h in range(H) if len(cand_lists[h]) > 1]
        lags_used = []

        # Batch-factor only unambiguous heads first so a singular 1st candidate on an ambiguous head
        # can NEVER abort before its competing trace candidates are evaluated!
        if unambig:
            idx_u = np.array(unambig, dtype=np.int64)
            def _eval_unambig(s_lag: int, n_req: int):
                Eo, Yo, rh, va, wt = _eval_multilag_pol_cached(s_lag, n_req)
                return Eo, Yo, rh[idx_u], va[idx_u], wt[idx_u]
            wq_u, wk_u, lags_used = _factor_T_recursive_himl(
                _eval_unambig, L_Q_all[idx_u], L_K_all[idx_u], cfg.rope_theta, sep_thr=himl_sep
            )
            WQ[idx_u] = wq_u
            WK[idx_u] = wk_u

        inv_sdh = 1.0 / np.sqrt(float(dh))
        for h in ambig:
            py_h = P_y1[:, h]
            vp_y = (py_h > p_lo) & (py_h < 1.0 - p_lo)
            lo_y = np.log(py_h[vp_y] / (1.0 - py_h[vp_y]))
            Y_chk = Y1[vp_y]
            best_err = np.inf
            best_pair = None
            def _eval_single_h(s_lag: int, n_req: int, hh=h):
                Eo, Yo, rh, va, wt = _eval_multilag_pol_cached(s_lag, n_req)
                return Eo, Yo, rh[hh : hh + 1], va[hh : hh + 1], wt[hh : hh + 1]
            for _, M1_c, _ in cand_lists[h]:
                try:
                    Uc, sc, Vtc = np.linalg.svd(M1_c, full_matrices=False)
                    src = np.sqrt(np.maximum(sc[:dh], 1e-30))
                    LQ_c = (Uc[:, :dh] * src[None, :])[None, :, :]
                    LK_c = (src[:, None] * Vtc[:dh, :])[None, :, :]
                    wq_c, wk_c, l_c = _factor_T_recursive_himl(
                        _eval_single_h, LQ_c, LK_c, cfg.rope_theta, sep_thr=himl_sep
                    )
                    if not lags_used:
                        lags_used = l_c
                    M0_c = (wq_c[0].T @ wk_c[0]) * inv_sdh
                    pred_lo = np.sum((Y_chk @ (M1_c - M0_c)) * Y_chk, axis=1)
                    err_c = float(np.linalg.norm(pred_lo - lo_y))
                    if np.isfinite(err_c) and err_c < best_err:
                        best_err = err_c
                        best_pair = (wq_c[0], wk_c[0])
                except np.linalg.LinAlgError:
                    continue
            if best_pair is None:
                raise np.linalg.LinAlgError(f"All trace candidates failed HIML factorization for head {h}")
            WQ[h], WK[h] = best_pair
        t_diag = {"rope_mode": "recursive_himl", "himl_lags": lags_used}
    else:
        t_mult_pol = 8.0 if (noisy and step_s >= 80 and dh <= 16) else 4.0
        n_req = max(int(t_mult_pol * dh * dh) + 48, 128)
        E_ot, Y_ot, rhs_T, val_T, w_T = _eval_multilag_pol(step_s, n_req)
        WQ = np.empty((H, dh, d), dtype=np.float64)
        WK = np.empty((H, dh, d), dtype=np.float64)
        for h in range(H):
            vh = val_T[h]
            wh = w_T[h, vh]
            cands_h = cand_lists[h]
            if len(cands_h) == 1:
                qy = Y_ot[vh] @ L_Q_all[h]
                kx = E_ot[vh] @ L_K_all[h].T
                A_T = (qy[:, :, None] * kx[:, None, :]).reshape(-1, dh * dh) * wh[:, None]
                T_h = _solve_tall_ls(A_T, rhs_T[h, vh] * wh).reshape(dh, dh)
                WQ[h], WK[h], _ = _factor_T_eigendecomp(T_h, L_Q_all[h], L_K_all[h], cfg.rope_theta, step_s=step_s)
            else:
                # Disambiguate competing rank-dh trace candidates using trace-sensitive logit(p_y) = y^T(M1 - M0)y!
                py_h = P_y1[:, h]
                vp_y = (py_h > p_lo) & (py_h < 1.0 - p_lo)
                lo_y = np.log(py_h[vp_y] / (1.0 - py_h[vp_y]))
                Y_chk = Y1[vp_y]
                best_err = np.inf
                best_pair = None
                inv_sdh = 1.0 / np.sqrt(float(dh))
                for _, M1_c, _ in cands_h:
                    try:
                        Uc, sc, Vtc = np.linalg.svd(M1_c, full_matrices=False)
                        src = np.sqrt(np.maximum(sc[:dh], 1e-30))
                        LQ_c = Uc[:, :dh] * src[None, :]
                        LK_c = src[:, None] * Vtc[:dh, :]
                        qy = Y_ot[vh] @ LQ_c
                        kx = E_ot[vh] @ LK_c.T
                        A_T = (qy[:, :, None] * kx[:, None, :]).reshape(-1, dh * dh) * wh[:, None]
                        T_c = _solve_tall_ls(A_T, rhs_T[h, vh] * wh).reshape(dh, dh)
                        wq_c, wk_c, _ = _factor_T_eigendecomp(T_c, LQ_c, LK_c, cfg.rope_theta, step_s=step_s)
                        M0_c = (wq_c.T @ wk_c) * inv_sdh
                        pred_lo = np.sum((Y_chk @ (M1_c - M0_c)) * Y_chk, axis=1)
                        err_c = float(np.linalg.norm(pred_lo - lo_y))
                        if np.isfinite(err_c) and err_c < best_err:
                            best_err = err_c
                            best_pair = (wq_c, wk_c)
                    except np.linalg.LinAlgError:
                        continue
                if best_pair is None:
                    raise np.linalg.LinAlgError(f"All trace candidates failed factorization for head {h}")
                WQ[h], WK[h] = best_pair
        t_diag = {"rope_mode": "single_lag_projected_T", "step_s": step_s}

    return RecoveredAttentionHeads(
        M_OV=M_OV,
        WQ=WQ,
        WK=WK,
        WV=WV,
        WO=WO,
        rope_theta=cfg.rope_theta.copy(),
        diagnostics={
            "qk_method": "polarized_t2_trace_fix",
            "K_dir": K_dir,
            "n_y1": n_y1,
            "max_M1_tail_ratio": max_tail_ratio,
            "n_trace_ambiguous": n_trace_ambiguous,
            "qk_time_s": round(time.perf_counter() - t0, 3),
            **t_diag,
        },
    )


def recover_attention_deep(
    oracle,
    unknown_rope: bool = False,
    capture_g1_for_ordering: bool = True,
    seed: int = 202,
) -> Tuple[RecoveredAttentionHeads, Optional[CachedAntipodalG1]]:
    """Unified Deep-Transformer Stage 2 Attention Recovery:
      - Stage 2A: LR-OV + Normal-Space GN (if feasible) else Opt 2A
      - Stage 2B: Pre-filtered Deep QK + HIML-RoPE (H <= d), Polarized-t^2 + Trace-Fix (H > d, dh < d),
                  or Opt 2C (H > d, dh == d).
    """
    cfg = oracle.config
    if can_use_lr_ov(cfg):
        M_OV, WO, WV, ov_diag = recover_ov_lowrank(oracle, seed=seed)
    else:
        M_OV, WO, WV = recover_ov_optimized(oracle)
        ov_diag = {"ov_method": "opt2A_dmd"}

    if cfg.total_heads <= cfg.d:
        attn, cg1 = recover_qk_deep(
            oracle,
            M_OV,
            WO,
            WV,
            unknown_rope=unknown_rope,
            capture_g1_for_ordering=capture_g1_for_ordering,
            seed=seed + 1,
        )
    elif cfg.d_head < cfg.d and not unknown_rope:
        attn = recover_qk_polarized_t2(oracle, M_OV, WO, WV, seed=seed + 1)
        cg1 = None
    else:
        assert not unknown_rope, "Complexified RoPE mode requires known RoPE frequencies"
        attn = recover_qk_complexified_rope(oracle, M_OV, WO, WV, seed=seed + 1)
        cg1 = None

    attn.diagnostics.update(ov_diag)
    return attn, cg1
