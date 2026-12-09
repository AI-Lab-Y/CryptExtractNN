"""Scalable Practical Stage 2 Attention + Stage 3 Ordering:
  1. Sub-Probe LR-OV (k_ov << d) + 3-Block ZCRI (Zero-Coordinate Residual Isolation):
     Extracts all H OV head matrices across ALL 6 precisions (binary64, float32,
     AMP-FP16/BF16, PURE-FP16/BF16) and scales to d=768, H=270, d_head=64!
  2. Exact Rank-d_head CUR / Nyström Bilinear Sensing (+ 3-Block ZCRI):
     Replaces O(d^2 d_h^2) Cholesky (19 GB at d=768) with exact O(d * d_h) CUR (< 50 MB RAM, ~0.1s)!
  3. HIML-RoPE (Hierarchical Invariant-Subspace Multi-Lag RoPE):
     Resolves all d_head=48..64 RoPE frequencies down to rope_theta=10000..100000
     (theta_min = 1.4e-5) via lag-5 full T_h + projected low-frequency lag-127/511 zoom-in!
  4. Zero-Extrapolation Single-Scale Antipodal ZCRI Stage 3 Ordering:
     Exploits exact parity cancellation Delta G_0(X,Y) + Delta G_0(-X,-Y) = 0 on zero
     coordinates to measure Delta G_1^even at ONE moderate scale eta_ord ~ 4*L with ZERO
     Lagrange amplification, working even in PURE-FP16 and AMP-BF16 / PURE-BF16!
"""

from __future__ import annotations

import gc
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve, schur

from ..baseline.attention import RecoveredAttentionHeads
from ..baseline.ffn import RecoveredFFNUnits
from ..baseline.ordering import assemble_layers_from_B
from ..model import TransformerModelPy, build_rope_matrix
from ..optimized.attention_opt import _choose_optimal_rope_step, _factor_T_eigendecomp
from ..oracle import chebyshev_symmetric_nodes, uniform_symmetric_nodes
from ..r1sp.ffn_r1sp import act_even
from .fast_oracle import (
    FastPracticalOracle,
    PREC_F64,
    PREC_F32,
    PREC_AMP_FP16,
    PREC_AMP_BF16,
    PREC_PURE_FP16,
    PREC_PURE_BF16,
    _lagrange_extrap_weights,
    _taylor_weights,
)
from .subprobe_r1sp import calibrate_oracle_scales, eval_g0_zcri_blocks


def solve_lowrank_subspace_practical(
    Q: np.ndarray,
    d: int,
    K: int,
    H: int,
    r: int,
    noise_level: float = 0.0,
    seed: int = 7,
) -> Tuple[List[np.ndarray], dict]:
    """Noise-calibrated Fixed-Q Repulsive Rank-r Subspace Pursuit for LR-OV.
    Handles binary64, float32, AMP-FP16, PURE-FP16, AMP-BF16, and PURE-BF16 cleanly!
    """
    assert Q.shape == (d * K, H), f"Expected Q shape {(d*K, H)}, got {Q.shape}"
    rng = np.random.default_rng(seed)
    B_flat = np.ascontiguousarray(Q.T)  # [H, d*K]

    found_X: List[np.ndarray] = []
    Z_orth = np.zeros((H, 0), dtype=np.float64)

    batch = min(128, max(32, 2 * H))
    if noise_level > 1e-2:
        e_hit, e_accept, dedup_cos = 0.94, 0.91, 0.96
    elif noise_level > 2e-3:
        e_hit, e_accept, dedup_cos = 0.980, 0.965, 0.975
    elif noise_level > 1e-4:
        e_hit, e_accept, dedup_cos = 0.995, 0.990, 0.985
    else:
        e_hit, e_accept, dedup_cos = 0.9995, 0.999, 0.992

    stale = 0
    rounds_used = 0
    max_rounds = max(400, 12 * H)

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
        elif rem <= max(6, H // 4):
            n_rep_vec = np.linspace(2, 12, batch).astype(np.int32)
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

        hits = np.where(e_r > e_hit - 0.015)[0]
        if len(hits) == 0 and stale >= 3:
            if Z_orth.shape[1] > 0:
                p_all = np.linalg.norm(C @ Z_orth, axis=1)
                order = np.argsort(-(e_r - 0.5 * (p_all > 0.96)))
            else:
                order = np.argsort(-e_r)
            hits = order[:8]

        added = 0
        for hi in hits:
            ch = C[hi].copy()
            if Z_orth.shape[1] > 0 and float(np.linalg.norm(Z_orth.T @ ch)) > 0.985:
                continue
            er = 0.0
            prev_step = None
            for pit in range(150):
                X = (ch @ B_flat).reshape(d, K)
                U, sv, Vt = np.linalg.svd(X, full_matrices=False)
                er = float(np.sum(sv[:r] ** 2))
                Xr = ((U[:, :r] * sv[:r]) @ Vt[:r, :]).ravel()
                ch_next = B_flat @ Xr
                ch_next /= max(float(np.linalg.norm(ch_next)), 1e-30)
                step = ch_next - ch
                if float(np.linalg.norm(step)) < 1e-12 or 1.0 - er < 1e-14:
                    ch = ch_next
                    break
                if prev_step is not None and pit % 3 == 2:
                    ds = step - prev_step
                    denom = float(np.dot(ds, ds))
                    if denom > 1e-28:
                        lam = float(np.dot(prev_step, ds)) / denom
                        if -2.5 < lam < -0.1:
                            ch_acc = ch_next - (lam / (1.0 + lam)) * step
                            ch_acc /= max(float(np.linalg.norm(ch_acc)), 1e-30)
                            sva = np.linalg.svd((ch_acc @ B_flat).reshape(d, K), compute_uv=False)
                            if float(np.sum(sva[:r] ** 2)) > er:
                                ch_next = ch_acc
                prev_step = step
                ch = ch_next

            if er < e_accept:
                continue
            X_fin = (ch @ B_flat).reshape(d, K)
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
            f"LR-OV recovered {len(found_X)}/{H} attention heads (d={d}, K={K}, r={r}, noise={noise_level:.2e})."
        )
    return found_X, {"rounds": rounds_used, "B_ram_mb": round(B_flat.nbytes / 1e6, 3)}


# =============================================================================
# Batched Attention Perturbation Evaluator (Standard & ZCRI Mode)
# =============================================================================

def eval_attn_perturb_batched(
    oracle: FastPracticalOracle,
    n: int,
    Y_ancs: np.ndarray,
    pos: int,
    dirs: np.ndarray,
    t_nodes: np.ndarray,
    etas: np.ndarray,
    obs_idx: Optional[np.ndarray] = None,
    out_token: int = -1,
    max_batch_tokens: int = 4096,
) -> np.ndarray:
    """Evaluate 1st-order spherical attention perturbation derivative at token `out_token`
    when perturbing token `pos` of sequence [y_a, ..., y_a] (length n) along `dirs`!

    Batches all N_y * n_dir sequences together into AMX BLAS blocks!
    Returns shape [N_y, n_dir, d_obs].
    """
    N_y, d = Y_ancs.shape
    n_dir = dirs.shape[0]
    d_obs = d if obs_idx is None else len(obs_idx)
    tok = (n + out_token) if out_token < 0 else out_token
    w0, _, _ = _lagrange_extrap_weights(etas)
    wt = _taylor_weights(t_nodes, (1,))[0]

    out = np.zeros((N_y, n_dir, d_obs), dtype=np.float64)
    # Chunk over anchors so each batch has <= max_batch_tokens tokens
    max_seqs = max(1, max_batch_tokens // max(1, n))
    anc_blk = max(1, max_seqs // max(1, n_dir))

    for a0 in range(0, N_y, anc_blk):
        a1 = min(N_y, a0 + anc_blk)
        ba = a1 - a0
        Y_b = Y_ancs[a0:a1]  # [ba, d]
        for ti, t in enumerate(t_nodes):
            if wt[ti] == 0.0:
                continue
            rad = float(np.sqrt(1.0 - (t * t) / float(d)))
            # Build [ba * n_dir, n, d]
            X_cur = np.broadcast_to(Y_b[:, None, None, :], (ba, n_dir, n, d)).copy()
            X_cur[:, :, pos, :] = rad * Y_b[:, None, :] + float(t) * dirs[None, :, :]
            X_flat = X_cur.reshape(ba * n_dir, n, d)

            # Evaluate G0 at token `tok`
            g0_blk = np.zeros((ba * n_dir, d_obs), dtype=np.float64)
            for b0 in range(0, ba * n_dir, max_seqs):
                b1 = min(ba * n_dir, b0 + max_seqs)
                Xb = X_flat[b0:b1]
                acc = np.zeros((b1 - b0, d_obs), dtype=np.float64)
                for s, eta in enumerate(etas):
                    if obs_idx is not None:
                        Y_raw = oracle._raw_forward(Xb, scale=float(eta))[:, tok, obs_idx]
                        R = Y_raw - float(eta) * Xb[:, tok, obs_idx]
                    else:
                        Y_raw = oracle._raw_forward(Xb, scale=float(eta))[:, tok, :]
                        R = Y_raw - float(eta) * Xb[:, tok, :]
                    acc += w0[s] * R
                g0_blk[b0:b1] = acc
            out[a0:a1] += wt[ti] * g0_blk.reshape(ba, n_dir, d_obs)
    return out


# =============================================================================
# Stage 2A: Sub-Probe LR-OV (k_ov << d) + 3-Block ZCRI
# =============================================================================

def recover_ov_subprobe(
    oracle: FastPracticalOracle,
    use_zcri: Optional[bool] = None,
    k_ov: Optional[int] = None,
    etas: Optional[np.ndarray] = None,
    seed: int = 201,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Sub-Probe LR-OV (+ 3-Block ZCRI for 16-bit & low-precision oracles!).

    Standard mode (binary64 / float32):
      - Runs rank-dh subspace pursuit on ONLY k_ov = min(d - d_y, max(dh + 28, 1.5*dh)) columns
        (4x-8x faster on wide LLMs d=288..768!).
      - Fixes exact scale & sign alpha_h from C3=10 length-3 anchors.
      - Recovers ALL remaining d - k_ov columns in ONE batched length-2 solve!

    3-Block ZCRI mode (float32 / AMP-FP16 / AMP-BF16 / PURE-FP16 / PURE-BF16):
      - Splits {0..d-1} = B1 | B2 | B3.
      - Phase 1: Inputs in B1 U B2, observe B3 (EXACT ZERO!) -> recovers all d columns of M_OV[:, B3, :]!
      - Phase 2: Inputs in B2 (B1 & B3 ZERO!) -> reads B3 for p_h, reads B1 for ALL d cols of M_OV[:, B1, :]!
      - Phase 3: Inputs in B1 (B2 & B3 ZERO!) -> reads B3 for p_h, reads B2 for ALL d cols of M_OV[:, B2, :]!
      -> ZERO eta-cancellation on EVERY SINGLE ENTRY of M_OV!
    """
    t0 = time.perf_counter()
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    pm = oracle.prec_mode
    rng = np.random.default_rng(seed)

    if use_zcri is None:
        use_zcri = pm in (PREC_AMP_FP16, PREC_AMP_BF16, PREC_PURE_FP16, PREC_PURE_BF16)

    if etas is None:
        if pm == PREC_F64:
            etas = calibrate_oracle_scales(oracle, q_scale=4, seed=seed)
        elif pm == PREC_F32:
            etas = calibrate_oracle_scales(oracle, q_scale=3, seed=seed)
        elif pm in (PREC_AMP_FP16, PREC_PURE_FP16):
            etas = calibrate_oracle_scales(oracle, q_scale=2, seed=seed)
        else:
            # Single large scale on zero-coordinates avoids BF16 Lagrange 2x blowup!
            e2 = calibrate_oracle_scales(oracle, q_scale=2, seed=seed)
            etas = np.array([float(e2[-1])], dtype=np.float64)

    # Dimension-invariant spherical derivative radius for attention perturbation!
    sq_d = float(np.sqrt(d))
    if pm == PREC_F64:
        t_nodes = chebyshev_symmetric_nodes(4, 0.04 * sq_d) if H <= 64 else uniform_symmetric_nodes(2, 0.008 * sq_d)
        noisy = False
    elif pm == PREC_F32:
        t_nodes = chebyshev_symmetric_nodes(4, 0.12 * sq_d)
        noisy = True
    elif pm in (PREC_AMP_FP16, PREC_PURE_FP16):
        t_nodes = uniform_symmetric_nodes(2, 0.14 * sq_d)
        noisy = True
    else:  # BF16
        t_nodes = uniform_symmetric_nodes(2, 0.20 * sq_d)
        noisy = True

    d_y = 8 if (d >= 64 and H > 20) else 6
    if d >= 256 and H >= 48:
        d_y = 10
    if d >= 512 and H >= 120:
        d_y = 14

    if not use_zcri:
        # ======================== STANDARD SUB-PROBE LR-OV ========================
        k_max = d - d_y
        if k_ov is None:
            k_ov_use = min(k_max, max(dh + 28, int(np.ceil(1.6 * dh))))
            # Ensure (d - dh) * (k_ov - dh) >= 2.5 * H
            while (d - dh) * (k_ov_use - dh) < max(3 * H, 128) and k_ov_use < k_max:
                k_ov_use = min(k_max, k_ov_use + 8)
        else:
            k_ov_use = min(k_max, int(k_ov))

        cs_ov = np.arange(0, k_ov_use, dtype=np.int64)
        cs_rem = np.arange(k_ov_use, d - d_y, dtype=np.int64)
        comp = np.arange(d - d_y, d, dtype=np.int64)

        N_y = max(H + 20, int(np.ceil(1.3 * H)) + 16)
        Y_sub = rng.normal(size=(N_y, d_y))
        Y_sub = Y_sub / np.linalg.norm(Y_sub, axis=-1, keepdims=True) * sq_d
        Y_anc = np.zeros((N_y, d), dtype=np.float64)
        Y_anc[:, comp] = Y_sub

        dirs_ov = np.zeros((k_ov_use, d), dtype=np.float64)
        dirs_ov[np.arange(k_ov_use), cs_ov] = 1.0

        # Step 1: Collect N_y length-2 Jacobians [N_y, k_ov, d] -> [N_y, d, k_ov]
        raw1 = eval_attn_perturb_batched(oracle, 2, Y_anc, 0, dirs_ov, t_nodes, etas, obs_idx=None)
        J2_all = np.transpose(raw1, (0, 2, 1))  # [N_y, d, k_ov]
        del raw1

        U_ov, s_ov, _ = np.linalg.svd(J2_all.reshape(N_y, d * k_ov_use).T, full_matrices=False)
        sv_gap_ov = float(s_ov[H - 1] / max(s_ov[H], 1e-30))
        Q_ov = np.ascontiguousarray(U_ov[:, :H])
        del U_ov

        if verbose:
            print(f"[SubProbe-LR-OV] d={d} H={H} dh={dh} k_ov={k_ov_use} N_y={N_y} sv_gap={sv_gap_ov:.2e}", flush=True)

        # Step 2: Rank-dh subspace pursuit on [d, k_ov]
        ov_noise = 0.0 if pm == PREC_F64 else (5e-4 if pm == PREC_F32 else (5e-3 if pm in (PREC_AMP_FP16, PREC_PURE_FP16) else 2e-2))
        M_unit_list, sp_diag = solve_lowrank_subspace_practical(Q_ov, d, k_ov_use, H, dh, noise_level=ov_noise, seed=seed + 7)
        M_unit = np.stack(M_unit_list, axis=0)  # [H, d, k_ov]
        del Q_ov

        # Step 3: Exact closed-form scale & sign alpha_h from C3=10 length-3 anchors!
        r_sh = min(k_ov_use, int(np.ceil(H / d)) + 4)
        sh_cols = np.arange(r_sh, dtype=np.int64)
        A_sh = np.column_stack([M_unit[h][:, sh_cols].reshape(-1, order="F") for h in range(H)])
        Q_sh, R_sh = np.linalg.qr(A_sh, mode="reduced")

        C3 = min(10, N_y)
        dirs_sh = dirs_ov[:r_sh]
        raw3_p0 = eval_attn_perturb_batched(oracle, 3, Y_anc[:C3], 0, dirs_sh, t_nodes, etas, obs_idx=None)
        raw3_p1 = eval_attn_perturb_batched(oracle, 3, Y_anc[:C3], 1, dirs_sh, t_nodes, etas, obs_idx=None)

        alpha_est = np.empty((C3, H), dtype=np.float64)
        weights_est = np.empty((C3, H), dtype=np.float64)
        for a in range(C3):
            c21 = np.linalg.solve(R_sh, Q_sh.T @ J2_all[a][:, sh_cols].reshape(-1, order="F"))
            c32 = np.linalg.solve(R_sh, Q_sh.T @ raw3_p0[a].T.reshape(-1, order="F"))
            c31 = np.linalg.solve(R_sh, Q_sh.T @ raw3_p1[a].T.reshape(-1, order="F"))
            denom = 1.0 - c31 / np.where(np.abs(c21) > 1e-12, c21, 1e-12)
            alpha_est[a] = c32 / np.where(np.abs(denom) > 1e-12, denom, 1e-12)
            weights_est[a] = np.abs(c21 * c32) * (np.abs(denom) > 0.05)

        alphas = np.empty(H, dtype=np.float64)
        for h in range(H):
            good = weights_est[:, h] > 0.2 * np.max(weights_est[:, h])
            alphas[h] = float(np.median(alpha_est[good, h])) if np.any(good) else float(np.median(alpha_est[:, h]))

        M_OV = np.zeros((H, d, d), dtype=np.float64)
        M_OV[:, :, cs_ov] = alphas[:, None, None] * M_unit

        # Compute exact P1 [N_y, H] = p_h(Y_anc) for FREE from J2_all!
        P1 = np.empty((N_y, H), dtype=np.float64)
        for a in range(N_y):
            c21 = np.linalg.solve(R_sh, Q_sh.T @ J2_all[a][:, sh_cols].reshape(-1, order="F"))
            P1[a] = c21 / np.where(np.abs(alphas) > 1e-12, alphas, 1e-12)
        del J2_all

        # Step 4A: Recover remaining in-cs columns cs_rem using SAME Y_anc & KNOWN P1!
        if len(cs_rem) > 0:
            dirs_rem = np.zeros((len(cs_rem), d), dtype=np.float64)
            dirs_rem[np.arange(len(cs_rem)), cs_rem] = 1.0
            raw_rem = eval_attn_perturb_batched(oracle, 2, Y_anc, 0, dirs_rem, t_nodes, etas, obs_idx=None)
            # raw_rem: [N_y, len(cs_rem), d] -> [N_y, d * len(cs_rem)]
            J_rem = np.transpose(raw_rem, (0, 2, 1)).reshape(N_y, d * len(cs_rem))
            M_rem, _, _, _ = np.linalg.lstsq(P1, J_rem, rcond=None)  # [H, d * len(cs_rem)]
            M_OV[:, :, cs_rem] = M_rem.reshape(H, d, len(cs_rem))
            del raw_rem, J_rem

        # Step 4B: Recover final d_y columns `comp` using disjoint Y2_anc on [0..d_y-1]
        comp2 = np.arange(0, d_y, dtype=np.int64)
        sh_cols2 = np.arange(d_y, d_y + r_sh, dtype=np.int64)
        dirs_c2 = np.zeros((r_sh + d_y, d), dtype=np.float64)
        dirs_c2[np.arange(r_sh), sh_cols2] = 1.0
        dirs_c2[r_sh + np.arange(d_y), comp] = 1.0

        A_sh2 = np.column_stack([M_OV[h][:, sh_cols2].reshape(-1, order="F") for h in range(H)])
        Q_sh2, R_sh2 = np.linalg.qr(A_sh2, mode="reduced")

        N_y2 = H + 20
        Y2_sub = rng.normal(size=(N_y2, d_y))
        Y2_sub = Y2_sub / np.linalg.norm(Y2_sub, axis=-1, keepdims=True) * sq_d
        Y2_anc = np.zeros((N_y2, d), dtype=np.float64)
        Y2_anc[:, comp2] = Y2_sub

        raw2 = eval_attn_perturb_batched(oracle, 2, Y2_anc, 0, dirs_c2, t_nodes, etas, obs_idx=None)
        P2 = np.empty((N_y2, H), dtype=np.float64)
        for b in range(N_y2):
            rhs_s = raw2[b, :r_sh, :].T.reshape(-1, order="F")
            P2[b] = np.linalg.solve(R_sh2, Q_sh2.T @ rhs_s)
        J_miss = np.transpose(raw2[:, r_sh:, :], (0, 2, 1)).reshape(N_y2, d * d_y)
        M_miss, _, _, _ = np.linalg.lstsq(P2, J_miss, rcond=None)
        M_OV[:, :, comp] = M_miss.reshape(H, d, d_y)

    else:
        # ======================== 3-BLOCK ZCRI LR-OV (ZERO eta-CANCELLATION!) ========================
        # Split {0..d-1} into 3 blocks B1, B2, B3 where |B3| > dh and |B1|, |B2| >= d_y + r_sh!
        # Choose |B3| ~ max(dh + 24, d // 3), and split remaining evenly into B1, B2.
        b3_sz = min(d // 2, max(d // 3, dh + 16))
        rem_sz = d - b3_sz
        b1_sz = rem_sz // 2
        b2_sz = rem_sz - b1_sz
        B1 = np.arange(0, b1_sz, dtype=np.int64)
        B2 = np.arange(b1_sz, b1_sz + b2_sz, dtype=np.int64)
        B3 = np.arange(b1_sz + b2_sz, d, dtype=np.int64)
        B12 = np.concatenate([B1, B2])

        # Phase 1: Observe B3 (EXACT ZERO!) with inputs in B1 U B2!
        k_max = len(B12) - d_y
        k_ov_use = min(k_max, max(dh + 20, int(np.ceil(1.6 * dh)))) if k_ov is None else min(k_max, int(k_ov))
        while (len(B3) - dh) * (k_ov_use - dh) < max(3 * H, 96) and k_ov_use < k_max:
            k_ov_use = min(k_max, k_ov_use + 4)

        cs_ov = B12[:k_ov_use]
        cs_rem12 = B12[k_ov_use : len(B12) - d_y]
        comp = B12[len(B12) - d_y :]

        # Oversample anchors in 16-bit modes to average out quantization noise in SVD!
        ov_y = 4.5 if pm in (PREC_AMP_BF16, PREC_PURE_BF16) else (2.2 if pm in (PREC_AMP_FP16, PREC_PURE_FP16) else 1.3)
        N_y = max(H + 28, int(np.ceil(ov_y * H)) + 24)
        Y_sub = rng.normal(size=(N_y, d_y))
        Y_sub = Y_sub / np.linalg.norm(Y_sub, axis=-1, keepdims=True) * sq_d
        Y_anc = np.zeros((N_y, d), dtype=np.float64)
        Y_anc[:, comp] = Y_sub

        dirs_ov = np.zeros((k_ov_use, d), dtype=np.float64)
        dirs_ov[np.arange(k_ov_use), cs_ov] = 1.0

        raw1 = eval_attn_perturb_batched(oracle, 2, Y_anc, 0, dirs_ov, t_nodes, etas, obs_idx=B3)
        J2_all = np.transpose(raw1, (0, 2, 1))  # [N_y, |B3|, k_ov]
        del raw1

        U_ov, s_ov, _ = np.linalg.svd(J2_all.reshape(N_y, len(B3) * k_ov_use).T, full_matrices=False)
        sv_gap_ov = float(s_ov[H - 1] / max(s_ov[H], 1e-30))
        Q_ov = np.ascontiguousarray(U_ov[:, :H])
        del U_ov

        if verbose:
            print(
                f"[ZCRI-LR-OV] d={d} H={H} dh={dh} |B1,B2,B3|=({len(B1)},{len(B2)},{len(B3)}) "
                f"k_ov={k_ov_use} N_y={N_y} sv_gap={sv_gap_ov:.2e}",
                flush=True,
            )

        ov_noise = 0.0 if pm == PREC_F64 else (5e-4 if pm == PREC_F32 else (5e-3 if pm in (PREC_AMP_FP16, PREC_PURE_FP16) else 2e-2))
        M_unit_list, sp_diag = solve_lowrank_subspace_practical(Q_ov, len(B3), k_ov_use, H, dh, noise_level=ov_noise, seed=seed + 7)
        M_unit_B3 = np.stack(M_unit_list, axis=0)  # [H, |B3|, k_ov]
        del Q_ov

        # Fix alpha_h via C3 length-3 anchors observing ONLY zero coords B3!
        r_sh = min(k_ov_use, max(12 if pm in (PREC_AMP_BF16, PREC_PURE_BF16) else 6, int(np.ceil(2.0 * H / len(B3))) + 6))
        sh_local = np.arange(r_sh, dtype=np.int64)
        A_sh = np.column_stack([M_unit_B3[h][:, sh_local].reshape(-1, order="F") for h in range(H)])
        Q_sh, R_sh = np.linalg.qr(A_sh, mode="reduced")

        C3 = min(24 if pm in (PREC_AMP_BF16, PREC_PURE_BF16) else 12, N_y)
        dirs_sh = dirs_ov[:r_sh]
        raw3_p0 = eval_attn_perturb_batched(oracle, 3, Y_anc[:C3], 0, dirs_sh, t_nodes, etas, obs_idx=B3)
        raw3_p1 = eval_attn_perturb_batched(oracle, 3, Y_anc[:C3], 1, dirs_sh, t_nodes, etas, obs_idx=B3)

        alpha_est = np.empty((C3, H), dtype=np.float64)
        weights_est = np.empty((C3, H), dtype=np.float64)
        for a in range(C3):
            c21 = np.linalg.solve(R_sh, Q_sh.T @ J2_all[a][:, sh_local].reshape(-1, order="F"))
            c32 = np.linalg.solve(R_sh, Q_sh.T @ raw3_p0[a].T.reshape(-1, order="F"))
            c31 = np.linalg.solve(R_sh, Q_sh.T @ raw3_p1[a].T.reshape(-1, order="F"))
            denom = 1.0 - c31 / np.where(np.abs(c21) > 1e-12, c21, 1e-12)
            alpha_est[a] = c32 / np.where(np.abs(denom) > 1e-12, denom, 1e-12)
            weights_est[a] = np.abs(c21 * c32) * (np.abs(denom) > 0.05)

        alphas = np.empty(H, dtype=np.float64)
        for h in range(H):
            good = weights_est[:, h] > 0.2 * np.max(weights_est[:, h])
            alphas[h] = float(np.median(alpha_est[good, h])) if np.any(good) else float(np.median(alpha_est[:, h]))

        M_OV = np.zeros((H, d, d), dtype=np.float64)
        M_OV[:, np.ix_(B3, cs_ov)[0], np.ix_(B3, cs_ov)[1]] = alphas[:, None, None] * M_unit_B3

        P1 = np.empty((N_y, H), dtype=np.float64)
        for a in range(N_y):
            c21 = np.linalg.solve(R_sh, Q_sh.T @ J2_all[a][:, sh_local].reshape(-1, order="F"))
            P1[a] = c21 / np.where(np.abs(alphas) > 1e-12, alphas, 1e-12)
        del J2_all

        # Complete remaining columns of M_OV[:, B3, :] (cs_rem12, comp, AND B3 itself!) with ZERO eta-cancellation!
        if len(cs_rem12) > 0:
            dirs_r = np.zeros((len(cs_rem12), d), dtype=np.float64)
            dirs_r[np.arange(len(cs_rem12)), cs_rem12] = 1.0
            raw_r = eval_attn_perturb_batched(oracle, 2, Y_anc, 0, dirs_r, t_nodes, etas, obs_idx=B3)
            J_r = np.transpose(raw_r, (0, 2, 1)).reshape(N_y, len(B3) * len(cs_rem12))
            M_r, _, _, _ = np.linalg.lstsq(P1, J_r, rcond=None)
            M_OV[:, np.ix_(B3, cs_rem12)[0], np.ix_(B3, cs_rem12)[1]] = M_r.reshape(H, len(B3), len(cs_rem12))

        # For columns in B3: token 1 is STILL Y_anc (which has B3 == 0 identically!!)!
        # Only token 0 is perturbed along e_c (c in B3), and we observe token 1 (where X[1, B3] == 0 ALWAYS)!
        # WAIT A SECOND! Look at that: on token 1, X[1, B3] == 0 EVEN WHEN token 0 is perturbed along e_c in B3!
        dirs_b3 = np.zeros((len(B3), d), dtype=np.float64)
        dirs_b3[np.arange(len(B3)), B3] = 1.0
        raw_b3 = eval_attn_perturb_batched(oracle, 2, Y_anc, 0, dirs_b3, t_nodes, etas, obs_idx=B3)
        J_b3 = np.transpose(raw_b3, (0, 2, 1)).reshape(N_y, len(B3) * len(B3))
        M_b3, _, _, _ = np.linalg.lstsq(P1, J_b3, rcond=None)
        M_OV[:, np.ix_(B3, B3)[0], np.ix_(B3, B3)[1]] = M_b3.reshape(H, len(B3), len(B3))

        # Recover columns `comp` of B3 using disjoint anchors in B1!
        N_y2 = max(H + 24, int(np.ceil(ov_y * H)) + 16)
        # Phase 2 & Phase 3:
        #   Phase 2: Y_anc_2 supported on d_y coords of B2 -> BOTH B1 and B3 are ZERO on token 1!!
        #            Read B3 on shared cols (in B2) -> gets EXACT P_b2!
        #            Perturb pos 0 along ALL d coords -> read B1 (ZERO on token 1!) -> gets ALL d cols of M_OV[:, B1, :]!
        #            AND on `comp` cols (which are in B2), also read B3 -> completes M_OV[:, B3, comp]!
        #   Phase 3: Y_anc_3 supported on d_y coords of B1 -> BOTH B2 and B3 are ZERO on token 1!!
        #            Read B3 on shared cols (in B1) -> gets EXACT P_b1!
        #            Perturb pos 0 along ALL d coords -> read B2 (ZERO on token 1!) -> gets ALL d cols of M_OV[:, B2, :]!
        # Note: make sure shared cols in B1/B2 are strictly inside cs_ov (already known in M_OV[:, B3, :])!
        all_dirs = np.eye(d, dtype=np.float64)

        # Phase 2: Anchors in B2 (last d_y coords of B2), shared cols in B1 (guaranteed inside cs_ov!)
        y2_idx = B2[-d_y:]
        sh2_cols = cs_ov[:r_sh]  # all inside cs_ov, and orthogonal to y2_idx if y2_idx == comp (wait: B2[-d_y:] IS comp!)
        A_sh2 = np.column_stack([M_OV[h][np.ix_(B3, sh2_cols)].reshape(-1, order="F") for h in range(H)])
        Q_sh2, R_sh2 = np.linalg.qr(A_sh2, mode="reduced")

        Y2_sub = rng.normal(size=(N_y2, d_y))
        Y2_sub = Y2_sub / np.linalg.norm(Y2_sub, axis=-1, keepdims=True) * sq_d
        Y2_anc = np.zeros((N_y2, d), dtype=np.float64)
        Y2_anc[:, y2_idx] = Y2_sub

        # Observe B1 U B3 together (BOTH are exact zero on token 1 of Y2_anc!)
        B13 = np.concatenate([B1, B3])
        # Wait: pos 0 perturbation along e_c for c in y2_idx would NOT be orthogonal to Y2_anc!
        # So solve all cols != y2_idx using Y2_anc, and solve cols in y2_idx using Y3_anc (supported on B1)!
        non_y2 = np.setdiff1d(np.arange(d, dtype=np.int64), y2_idx)
        raw_p2 = eval_attn_perturb_batched(oracle, 2, Y2_anc, 0, all_dirs[non_y2], t_nodes, etas, obs_idx=B13)
        # raw_p2: [N_y2, len(non_y2), |B1|+|B3|]
        sh2_pos = np.searchsorted(non_y2, sh2_cols)
        P_p2 = np.empty((N_y2, H), dtype=np.float64)
        for b in range(N_y2):
            rhs_s = raw_p2[b, sh2_pos, len(B1):].T.reshape(-1, order="F")
            P_p2[b] = np.linalg.solve(R_sh2, Q_sh2.T @ rhs_s)
        J_b1_non = np.transpose(raw_p2[:, :, :len(B1)], (0, 2, 1)).reshape(N_y2, len(B1) * len(non_y2))
        M_b1_non, _, _, _ = np.linalg.lstsq(P_p2, J_b1_non, rcond=None)
        M_OV[:, np.ix_(B1, non_y2)[0], np.ix_(B1, non_y2)[1]] = M_b1_non.reshape(H, len(B1), len(non_y2))
        del raw_p2, J_b1_non

        # Phase 3: Anchors in B1 (first d_y coords of B1), shared cols in B2 or cs_ov \ y3_idx!
        y3_idx = B1[:d_y]
        non_y3 = np.setdiff1d(np.arange(d, dtype=np.int64), y3_idx)
        # Pick r_sh shared cols from cs_ov that are NOT in y3_idx!
        sh3_cols = np.setdiff1d(cs_ov, y3_idx)[:r_sh]
        if len(sh3_cols) < r_sh:
            # Also include B3 cols (all known in M_OV[:, B3, :])!
            sh3_cols = np.concatenate([sh3_cols, B3[: r_sh - len(sh3_cols)]])
        A_sh3 = np.column_stack([M_OV[h][np.ix_(B3, sh3_cols)].reshape(-1, order="F") for h in range(H)])
        Q_sh3, R_sh3 = np.linalg.qr(A_sh3, mode="reduced")

        Y3_sub = rng.normal(size=(N_y2, d_y))
        Y3_sub = Y3_sub / np.linalg.norm(Y3_sub, axis=-1, keepdims=True) * sq_d
        Y3_anc = np.zeros((N_y2, d), dtype=np.float64)
        Y3_anc[:, y3_idx] = Y3_sub

        # Observe B2 U B3 together (BOTH exact zero on token 1 of Y3_anc!)
        B23 = np.concatenate([B2, B3])
        raw_p3 = eval_attn_perturb_batched(oracle, 2, Y3_anc, 0, all_dirs[non_y3], t_nodes, etas, obs_idx=B23)
        sh3_pos = np.searchsorted(non_y3, sh3_cols)
        P_p3 = np.empty((N_y2, H), dtype=np.float64)
        for b in range(N_y2):
            rhs_s = raw_p3[b, sh3_pos, len(B2):].T.reshape(-1, order="F")
            P_p3[b] = np.linalg.solve(R_sh3, Q_sh3.T @ rhs_s)
        # Fill M_OV[:, B2, non_y3]
        J_b2_non = np.transpose(raw_p3[:, :, :len(B2)], (0, 2, 1)).reshape(N_y2, len(B2) * len(non_y3))
        M_b2_non, _, _, _ = np.linalg.lstsq(P_p3, J_b2_non, rcond=None)
        M_OV[:, np.ix_(B2, non_y3)[0], np.ix_(B2, non_y3)[1]] = M_b2_non.reshape(H, len(B2), len(non_y3))
        # Also fill M_OV[:, B3, comp] (comp == y2_idx subset of non_y3!)
        comp_pos = np.searchsorted(non_y3, comp)
        J_b3_comp = np.transpose(raw_p3[:, comp_pos, len(B2):], (0, 2, 1)).reshape(N_y2, len(B3) * len(comp))
        M_b3_comp, _, _, _ = np.linalg.lstsq(P_p3, J_b3_comp, rcond=None)
        M_OV[:, np.ix_(B3, comp)[0], np.ix_(B3, comp)[1]] = M_b3_comp.reshape(H, len(B3), len(comp))
        del raw_p3, J_b2_non, J_b3_comp

        # Tiny fill for the d_y cols y2_idx in B1 (using anchors in B3, observing B1 & B2? No, Y3_anc has B1[0..d_y-1] nonzero,
        # wait: we need y2_idx cols of B1 AND y3_idx cols of B2!
        # Use ONE tiny anchor set Y4_anc supported on B3[:d_y] (so B1 AND B2 are BOTH exact ZERO on token 1!)
        # Read shared cols from B2 (using M_OV[:, B2, non_y3]) -> get P_p4 -> fill B1[:, y2_idx] AND B2[:, y3_idx]!
        y4_idx = B3[:d_y]
        sh4_cols = B2[:r_sh]
        A_sh4 = np.column_stack([M_OV[h][np.ix_(B2, sh4_cols)].reshape(-1, order="F") for h in range(H)])
        Q_sh4, R_sh4 = np.linalg.qr(A_sh4, mode="reduced")
        Y4_sub = rng.normal(size=(N_y2, d_y))
        Y4_sub = Y4_sub / np.linalg.norm(Y4_sub, axis=-1, keepdims=True) * sq_d
        Y4_anc = np.zeros((N_y2, d), dtype=np.float64)
        Y4_anc[:, y4_idx] = Y4_sub

        probe4_cols = np.unique(np.concatenate([sh4_cols, y2_idx, y3_idx]))
        raw_p4 = eval_attn_perturb_batched(oracle, 2, Y4_anc, 0, all_dirs[probe4_cols], t_nodes, etas, obs_idx=B12)
        sh4_pos = np.searchsorted(probe4_cols, sh4_cols)
        P_p4 = np.empty((N_y2, H), dtype=np.float64)
        for b in range(N_y2):
            rhs_s = raw_p4[b, sh4_pos, len(B1):].T.reshape(-1, order="F")
            P_p4[b] = np.linalg.solve(R_sh4, Q_sh4.T @ rhs_s)
        y2_pos = np.searchsorted(probe4_cols, y2_idx)
        J_b1_y2 = np.transpose(raw_p4[:, y2_pos, :len(B1)], (0, 2, 1)).reshape(N_y2, len(B1) * len(y2_idx))
        M_b1_y2, _, _, _ = np.linalg.lstsq(P_p4, J_b1_y2, rcond=None)
        M_OV[:, np.ix_(B1, y2_idx)[0], np.ix_(B1, y2_idx)[1]] = M_b1_y2.reshape(H, len(B1), len(y2_idx))
        y3_pos = np.searchsorted(probe4_cols, y3_idx)
        J_b2_y3 = np.transpose(raw_p4[:, y3_pos, len(B1):], (0, 2, 1)).reshape(N_y2, len(B2) * len(y3_idx))
        M_b2_y3, _, _, _ = np.linalg.lstsq(P_p4, J_b2_y3, rcond=None)
        M_OV[:, np.ix_(B2, y3_idx)[0], np.ix_(B2, y3_idx)[1]] = M_b2_y3.reshape(H, len(B2), len(y3_idx))

    # Enforce exact rank-dh factorization M_OV = WO @ WV
    WO = np.empty((H, d, dh), dtype=np.float64)
    WV = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M_OV[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 0.0))
        WO[h] = U[:, :dh] * sr[None, :]
        WV[h] = sr[:, None] * Vt[:dh, :]
        M_OV[h] = WO[h] @ WV[h]

    return M_OV, WO, WV, {
        "ov_method": "zcri_3block_lr_ov" if use_zcri else "subprobe_lr_ov",
        "sv_gap_ov": sv_gap_ov,
        "k_ov": k_ov_use,
        "d_y": d_y,
        "time_s": round(time.perf_counter() - t0, 3),
        **sp_diag,
    }


# =============================================================================
# Stage 2B: Exact Rank-d_head CUR Bilinear Sensing (+ 3-Block ZCRI) + HIML-RoPE
# =============================================================================

def _eval_antipodal_logits_grid(
    oracle: FastPracticalOracle,
    M_OV: np.ndarray,
    X_keys: np.ndarray,
    Y_queries: np.ndarray,
    etas: np.ndarray,
    obs_idx: Optional[np.ndarray] = None,
    p_lo: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate antipodal length-2 attention logits L[h, i, j] = y_i^T M_1^{(h)} x_j
    for all pairs (y_i, x_j) in Y_queries [ny, d] x X_keys [nx, d]!
    Reuses G0_1p(y_i) across all nx keys (ONLY ny 1-token evals instead of ny*nx!).
    Returns (L [H, ny, nx], valid [H, ny, nx]).
    """
    ny, d = Y_queries.shape
    nx = X_keys.shape[0]
    H = M_OV.shape[0]
    M_obs = M_OV[:, obs_idx, :] if obs_idx is not None else M_OV  # [H, d_obs, d]

    # Evaluate 1-token G0(Y_queries) ONCE!
    G0_1 = eval_g0_zcri_blocks(oracle, Y_queries[:, None, :], etas=etas, obs_idx=obs_idx)[:, 0, :]  # [ny, d_obs]

    L_out = np.zeros((H, ny, nx), dtype=np.float64)
    V_out = np.zeros((H, ny, nx), dtype=bool)

    # Process in chunks of queries to bound RAM!
    q_blk = max(1, min(ny, 2048 // max(1, nx)))
    for i0 in range(0, ny, q_blk):
        i1 = min(ny, i0 + q_blk)
        nb = i1 - i0
        # Build all nb * nx length-2 sequences [+X_j, Y_i] and [-X_j, Y_i]
        Y_rep = np.repeat(Y_queries[i0:i1], nx, axis=0)         # [nb*nx, d]
        X_til = np.tile(X_keys, (nb, 1))                        # [nb*nx, d]
        seq_p = np.stack([X_til, Y_rep], axis=1)                # [nb*nx, 2, d]
        seq_n = np.stack([-X_til, Y_rep], axis=1)

        G0_p = eval_g0_zcri_blocks(oracle, seq_p, etas=etas, obs_idx=obs_idx)[:, 1, :]  # [nb*nx, d_obs]
        G0_n = eval_g0_zcri_blocks(oracle, seq_n, etas=etas, obs_idx=obs_idx)[:, 1, :]
        G0_1_rep = np.repeat(G0_1[i0:i1], nx, axis=0)
        diff_p = G0_p - G0_1_rep
        diff_n = G0_n - G0_1_rep

        # Compute M_obs @ (X - Y) efficiently: M_obs @ X (only nx!) minus M_obs @ Y (only nb!)
        MX = np.einsum("hod,jd->joh", M_obs, X_keys)            # [nx, d_obs, H]
        MY = np.einsum("hod,id->ioh", M_obs, Y_queries[i0:i1])  # [nb, d_obs, H]

        for bi in range(nb):
            for j in range(nx):
                idx = bi * nx + j
                Ap = MX[j] - MY[bi]     # [d_obs, H]
                An = -MX[j] - MY[bi]    # [d_obs, H]
                pp = np.linalg.lstsq(Ap, diff_p[idx], rcond=None)[0]
                pn = np.linalg.lstsq(An, diff_n[idx], rcond=None)[0]
                val = (pp > p_lo) & (pp < 1.0 - p_lo) & (pn > p_lo) & (pn < 1.0 - p_lo)
                pp_c = np.clip(pp, 1e-12, 1.0 - 1e-12)
                pn_c = np.clip(pn, 1e-12, 1.0 - 1e-12)
                L_out[:, i0 + bi, j] = 0.5 * (np.log(pp_c / (1.0 - pp_c)) - np.log(pn_c / (1.0 - pn_c)))
                V_out[:, i0 + bi, j] = val
    return L_out, V_out


def _solve_cur_block(
    oracle: FastPracticalOracle,
    M_OV: np.ndarray,
    supp_idx: np.ndarray,
    obs_idx: Optional[np.ndarray],
    dh: int,
    etas: np.ndarray,
    p_lo: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact Rank-dh CUR / Nyström Bilinear Sensing on coordinate support `supp_idx`!
    Recovers M_1^{(h)}[supp_idx, supp_idx] for ALL H heads simultaneously in O(ds * dh) queries!
    """
    H, d, _ = M_OV.shape
    ds = len(supp_idx)
    sq_d = float(np.sqrt(d))
    r_cur = min(ds, dh + max(10, dh // 4))
    n_full = ds + max(24, ds // 6)

    def _sample_on_supp(n_vec: int) -> Tuple[np.ndarray, np.ndarray]:
        Z = rng.normal(size=(n_vec, ds))
        Z = Z / np.linalg.norm(Z, axis=-1, keepdims=True) * sq_d
        X = np.zeros((n_vec, d), dtype=np.float64)
        X[:, supp_idx] = Z
        return X, Z

    # 1. Row sketch R_h = Y_sub M_1_s [r_cur, ds] from Y_sub (r_cur) x X_full (n_full)
    Y_sub_full, Y_sub = _sample_on_supp(r_cur)
    X_all_full, X_all = _sample_on_supp(n_full)
    L_row, V_row = _eval_antipodal_logits_grid(oracle, M_OV, X_all_full, Y_sub_full, etas, obs_idx=obs_idx, p_lo=p_lo)

    # 2. Col sketch C_h = M_1_s X_sub^T [ds, r_cur] from Y_full (n_full) x X_sub (r_cur)
    X_sub_full, X_sub = _sample_on_supp(r_cur)
    Y_all_full, Y_all = _sample_on_supp(n_full)
    L_col, V_col = _eval_antipodal_logits_grid(oracle, M_OV, X_sub_full, Y_all_full, etas, obs_idx=obs_idx, p_lo=p_lo)

    # Pre-factor X_all and Y_all for fast all-valid solve
    X_pinv = np.linalg.pinv(X_all)  # [ds, n_full]
    Y_pinv = np.linalg.pinv(Y_all)  # [ds, n_full]

    M1_sub = np.empty((H, ds, ds), dtype=np.float64)
    for h in range(H):
        R_h = np.empty((r_cur, ds), dtype=np.float64)
        for i in range(r_cur):
            v = V_row[h, i]
            if np.all(v):
                R_h[i] = X_pinv @ L_row[h, i]
            elif int(np.sum(v)) >= ds:
                R_h[i], _, _, _ = np.linalg.lstsq(X_all[v], L_row[h, i, v], rcond=None)
            else:
                R_h[i] = X_pinv @ L_row[h, i]

        C_h = np.empty((ds, r_cur), dtype=np.float64)
        for j in range(r_cur):
            v = V_col[h, :, j]
            if np.all(v):
                C_h[:, j] = Y_pinv @ L_col[h, :, j]
            elif int(np.sum(v)) >= ds:
                C_h[:, j], _, _, _ = np.linalg.lstsq(Y_all[v], L_col[h, v, j], rcond=None)
            else:
                C_h[:, j] = Y_pinv @ L_col[h, :, j]

        # Exact CUR core W_h = 0.5 * (R_h @ X_sub^T + Y_sub @ C_h) -> Tikhonov-stabilized rank-dh pseudoinverse!
        W_h = 0.5 * (R_h @ X_sub.T + Y_sub @ C_h)  # [r_cur, r_cur]
        Uw, sw, Vtw = np.linalg.svd(W_h, full_matrices=False)
        # Regularize tiny singular values of W_h under 16-bit noise so CUR doesn't amplify noise 10x!
        lam_cur = 0.0 if oracle.prec_mode == PREC_F64 else (1e-4 * sw[0] if oracle.prec_mode == PREC_F32 else 0.02 * sw[0])
        inv_sw = np.where(sw[:dh] > 1e-12 * sw[0], sw[:dh] / (sw[:dh] ** 2 + lam_cur ** 2), 0.0)
        W_pinv = (Vtw[:dh, :].T * inv_sw[None, :]) @ Uw[:, :dh].T
        M_raw = C_h @ W_pinv @ R_h
        # Enforce exact rank dh
        Um, sm, Vtm = np.linalg.svd(M_raw, full_matrices=False)
        M1_sub[h] = (Um[:, :dh] * sm[:dh][None, :]) @ Vtm[:dh, :]
    return M1_sub


def _eval_multilag_antipodal_logits(
    oracle: FastPracticalOracle,
    M_OV: np.ndarray,
    X_t: np.ndarray,
    Y_t: np.ndarray,
    step_s: int,
    etas: np.ndarray,
    obs_idx: Optional[np.ndarray] = None,
    p_lo: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate antipodal logits at lag (1 + step_s): sequences [±X_t, Y_t, ..., Y_t] (length step_s + 2).
    Returns (rhs [H, n_t], valid [H, n_t]).
    """
    n_t, d = X_t.shape
    H = M_OV.shape[0]
    M_obs = M_OV[:, obs_idx, :] if obs_idx is not None else M_OV

    G0_1 = eval_g0_zcri_blocks(oracle, Y_t[:, None, :], etas=etas, obs_idx=obs_idx)[:, 0, :]
    Y_rep = np.repeat(Y_t[:, None, :], step_s + 1, axis=1)
    seq_p = np.concatenate([X_t[:, None, :], Y_rep], axis=1)
    seq_n = np.concatenate([-X_t[:, None, :], Y_rep], axis=1)

    G0_p = eval_g0_zcri_blocks(oracle, seq_p, etas=etas, obs_idx=obs_idx)[:, -1, :]
    G0_n = eval_g0_zcri_blocks(oracle, seq_n, etas=etas, obs_idx=obs_idx)[:, -1, :]
    diff_p = G0_p - G0_1
    diff_n = G0_n - G0_1

    MOV_p = np.einsum("hod,pd->poh", M_obs, X_t - Y_t)
    MOV_n = np.einsum("hod,pd->poh", M_obs, -X_t - Y_t)

    rhs = np.empty((H, n_t), dtype=np.float64)
    val = np.empty((H, n_t), dtype=bool)
    for p in range(n_t):
        pp = np.linalg.lstsq(MOV_p[p], diff_p[p], rcond=None)[0]
        pn = np.linalg.lstsq(MOV_n[p], diff_n[p], rcond=None)[0]
        v = (pp > p_lo) & (pp < 1.0 - p_lo) & (pn > p_lo) & (pn < 1.0 - p_lo)
        pp_c = np.clip(pp, 1e-12, 1.0 - 1e-12)
        pn_c = np.clip(pn, 1e-12, 1.0 - 1e-12)
        rhs[:, p] = 0.5 * (np.log(pp_c / (1.0 - pp_c)) - np.log(pn_c / (1.0 - pn_c)))
        val[:, p] = v
    return rhs, val


def _pair_eigenvectors_disjoint(T: np.ndarray) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    """Decompose real even-dim matrix T into dh/2 guaranteed DISJOINT real 2D invariant pairs
    (angle_abs, c0, c1), safely handling BOTH complex conjugate pairs AND noise-collapsed
    real eigenvalue pairs (so the resulting basis matrix is NEVER singular!).
    """
    m = T.shape[0]
    half = m // 2
    evals, evecs = np.linalg.eig(T)
    used = np.zeros(m, dtype=bool)
    pairs: List[Tuple[float, np.ndarray, np.ndarray]] = []
    # First pair all genuinely complex conjugate eigenvalues
    for i in range(m):
        if used[i] or abs(evals[i].imag) <= 1e-8:
            continue
        cands = [j for j in range(i + 1, m) if not used[j]]
        if not cands:
            continue
        j = min(cands, key=lambda idx: abs(evals[idx] - np.conj(evals[i])))
        used[i] = used[j] = True
        v = evecs[:, i] if evals[i].imag > 0 else evecs[:, j]
        ev_p = evals[i] if evals[i].imag > 0 else evals[j]
        ang = abs(float(np.angle(ev_p)))
        # T [Re(v), Im(v)] = [Re(v), Im(v)] [[c, s], [-s, c]] = [Re(v), Im(v)] R(-ang)!
        # CRITICAL: preserve the exact relative norm ratio ||Re(v)|| / ||Im(v)|| by scaling BOTH by ||v||!
        vn = max(float(np.linalg.norm(v)), 1e-30)
        c0 = np.real(v) / vn
        c1 = np.imag(v) / vn
        if float(np.linalg.norm(c1)) < 1e-10:
            c1 = np.random.default_rng(i + 17).normal(size=m)
            c1 /= max(float(np.linalg.norm(c1)), 1e-30)
        pairs.append((ang, c0, c1))

    # Pair any remaining real eigenvalues (sorted by real part!)
    reals = sorted([i for i in range(m) if not used[i]], key=lambda idx: float(evals[idx].real))
    for k in range(0, len(reals) - 1, 2):
        i1, i2 = reals[k], reals[k + 1]
        v1 = np.real(evecs[:, i1])
        v2 = np.real(evecs[:, i2])
        # Orthogonalize v2 against v1 if nearly collinear (noise-induced Jordan block!)
        v1 = v1 / max(float(np.linalg.norm(v1)), 1e-30)
        v2 = v2 - float(np.dot(v1, v2)) * v1
        nv2 = float(np.linalg.norm(v2))
        if nv2 < 1e-6:
            # Find an orthogonal direction in R^m
            u_tmp = np.zeros(m); u_tmp[(i1 + 1) % m] = 1.0
            v2 = u_tmp - float(np.dot(v1, u_tmp)) * v1
            nv2 = max(float(np.linalg.norm(v2)), 1e-30)
        v2 = v2 / nv2
        ang = 0.0 if float(evals[i1].real + evals[i2].real) >= 0.0 else float(np.pi)
        pairs.append((ang, v1, v2))
    assert len(pairs) == half, f"Expected {half} pairs, got {len(pairs)}"
    return pairs


def _factor_T_safe(
    T: np.ndarray,
    L_Q: np.ndarray,
    L_K: np.ndarray,
    theta_sub: np.ndarray,
    step_s: int,
    full_dh: int,
    min_sv_ratio: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """100% Non-Singular Exact R(-step_s) Factorization of T ~ S_R R(-step_s) S_R^{-1}!
    Satisfies: (1/sqrt(full_dh)) * WQ^T R(-1-s) WK = L_Q T L_K = M_{1+s} and
               (1/sqrt(full_dh)) * WQ^T R(-1) WK = L_Q L_K = M_1!
    """
    from scipy.optimize import linear_sum_assignment

    m_sub = T.shape[0]
    half_sub = m_sub // 2
    pairs = _pair_eigenvectors_disjoint(T)
    target_angs = np.minimum(
        (step_s * theta_sub) % (2.0 * np.pi),
        2.0 * np.pi - ((step_s * theta_sub) % (2.0 * np.pi)),
    )
    pair_angs = np.array([p[0] for p in pairs], dtype=np.float64)
    cost = np.abs(target_angs[:, None] - pair_angs[None, :])
    _, col_ind = linear_sum_assignment(cost)

    S_R = np.empty((m_sub, m_sub), dtype=np.float64)
    for r in range(half_sub):
        c0, c1 = pairs[int(col_ind[r])][1].copy(), pairs[int(col_ind[r])][2].copy()
        # Orient (c0, c1) so T [c0, c1] = [c0, c1] R(-step_s * theta_r), whose [1,0] entry is -sin(s*theta)!
        B2 = np.column_stack([c0, c1])
        M2 = np.linalg.lstsq(B2, T @ B2, rcond=None)[0]
        expected_10 = -np.sin(step_s * theta_sub[r])
        if abs(expected_10) > 1e-6 and M2[1, 0] * expected_10 < 0.0:
            c1 = -c1
        S_R[:, 2 * r] = c0
        S_R[:, 2 * r + 1] = c1

    # Condition-number clamp via SVD so noisy near-identity low-freq RoPE blocks NEVER blow up S_R^{-1}!
    # Note: S_R @ S_inv == I ALWAYS holds, so M_1 = L_Q L_K is preserved identically while keeping ||WQ||, ||WK|| bounded!
    Us, svs, Vts = np.linalg.svd(S_R, full_matrices=False)
    svs_clamped = np.maximum(svs, min_sv_ratio * svs[0])
    S_R = (Us * svs_clamped[None, :]) @ Vts
    S_inv = (Vts.T / svs_clamped[None, :]) @ Us.T

    R_inv = build_rope_matrix(theta_sub, step=-1)
    scale_dh = float(full_dh) ** 0.25
    WQ_sub = scale_dh * (R_inv @ (L_Q @ S_R).T)
    WK_sub = scale_dh * (S_inv @ L_K)
    # Balance per-pair norms ||WQ[2r:2r+2]|| == ||WK[2r:2r+2]|| for optimal Stage 4 conditioning!
    for r in range(half_sub):
        nq = float(np.linalg.norm(WQ_sub[2 * r : 2 * r + 2]))
        nk = float(np.linalg.norm(WK_sub[2 * r : 2 * r + 2]))
        if nq > 1e-12 and nk > 1e-12:
            fac = np.sqrt(nk / nq)
            WQ_sub[2 * r : 2 * r + 2] *= fac
            WK_sub[2 * r : 2 * r + 2] /= fac
    return WQ_sub, WK_sub


def _factor_T_himl_rope(
    oracle: FastPracticalOracle,
    M_OV: np.ndarray,
    L_Q_all: np.ndarray,
    L_K_all: np.ndarray,
    rope_theta: np.ndarray,
    etas: np.ndarray,
    obs_idx: Optional[np.ndarray],
    supp_idx: Optional[np.ndarray],
    p_lo: float,
    rng: np.random.Generator,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """HIML-RoPE (Hierarchical Invariant-Subspace Multi-Lag RoPE) Factorization!

    Handles BOTH small d_head (8..16) AND real pretrained LLM d_head (48..64) with
    rope_theta = 10,000 or 100,000 (theta_min = 1.4e-5) across ALL 6 precisions!
    """
    from scipy.optimize import linear_sum_assignment

    H, d, dh = L_Q_all.shape
    half = dh // 2
    pm = oracle.prec_mode
    sq_d = float(np.sqrt(d))

    # In 16-bit modes, keep sequence length short (s_max <= 7 for BF16 & FP16) so p_0 ~ 1/(s+1) ~ 0.15
    # stays 20x-100x above the 16-bit noise floor and directly matches realistic lags!
    s_cap = 5 if pm in (PREC_AMP_BF16, PREC_PURE_BF16) else (7 if pm in (PREC_AMP_FP16, PREC_PURE_FP16) else 32)
    s_best = _choose_optimal_rope_step(rope_theta, s_max=s_cap)
    if pm in (PREC_AMP_FP16, PREC_PURE_FP16, PREC_AMP_BF16, PREC_PURE_BF16):
        s_best = 5  # Direct lag 6 (seq len 7): huge p_0 ~ 0.14 and zero aliasing on high/mid freqs!
    ang_best = np.sort((s_best * rope_theta) % (2.0 * np.pi))
    ang_best = np.minimum(ang_best, 2.0 * np.pi - ang_best)
    ang_best = np.sort(ang_best)
    min_sep_single = float(min(
        np.min(ang_best),
        np.min(np.pi - ang_best),
        np.min(np.diff(ang_best)) if len(ang_best) > 1 else np.pi,
    ))

    def _sample_pairs(n_p: int) -> Tuple[np.ndarray, np.ndarray]:
        if supp_idx is None:
            X = rng.normal(size=(n_p, d)); X = X / np.linalg.norm(X, axis=-1, keepdims=True) * sq_d
            Y = rng.normal(size=(n_p, d)); Y = Y / np.linalg.norm(Y, axis=-1, keepdims=True) * sq_d
        else:
            ds = len(supp_idx)
            Zx = rng.normal(size=(n_p, ds)); Zx = Zx / np.linalg.norm(Zx, axis=-1, keepdims=True) * sq_d
            Zy = rng.normal(size=(n_p, ds)); Zy = Zy / np.linalg.norm(Zy, axis=-1, keepdims=True) * sq_d
            X = np.zeros((n_p, d)); X[:, supp_idx] = Zx
            Y = np.zeros((n_p, d)); Y[:, supp_idx] = Zy
        return X, Y

    sv_clamp = 1e-5 if pm == PREC_F64 else (0.08 if pm == PREC_F32 else 0.18)

    # Single-lag path when either dh <= 16 (or 16-bit where long lags lose SNR!) OR min_sep >= 0.045!
    use_single_lag = (min_sep_single >= 0.045) or (dh <= 16 and pm in (PREC_AMP_FP16, PREC_PURE_FP16, PREC_AMP_BF16, PREC_PURE_BF16))
    if use_single_lag:
        ov_t = 3.2 if pm in (PREC_AMP_BF16, PREC_PURE_BF16) else (2.6 if pm in (PREC_AMP_FP16, PREC_PURE_FP16) else 2.4)
        n_t = max(int(ov_t * dh * dh) + 32, 96)
        X_t, Y_t = _sample_pairs(n_t)
        rhs, val = _eval_multilag_antipodal_logits(oracle, M_OV, X_t, Y_t, s_best, etas, obs_idx=obs_idx, p_lo=p_lo)
        WQ = np.empty((H, dh, d), dtype=np.float64)
        WK = np.empty((H, dh, d), dtype=np.float64)
        for h in range(H):
            vh = val[h]
            use = vh if int(np.sum(vh)) >= dh * dh + 8 else np.ones(n_t, dtype=bool)
            qy = Y_t[use] @ L_Q_all[h]
            kx = X_t[use] @ L_K_all[h].T
            A_T = (qy[:, :, None] * kx[:, None, :]).reshape(-1, dh * dh)
            T_h = np.linalg.lstsq(A_T, rhs[h, use], rcond=None)[0].reshape(dh, dh)
            WQ[h], WK[h] = _factor_T_safe(T_h, L_Q_all[h], L_K_all[h], rope_theta, step_s=s_best, full_dh=dh, min_sv_ratio=sv_clamp)
        return WQ, WK, {"rope_method": "single_lag_safe_T", "step_s": s_best, "n_t": n_t}

    # ======================== HIERARCHICAL MULTI-LAG HIML-RoPE ========================
    th_min = float(np.min(rope_theta))
    if th_min >= 2.5e-4:
        lags = [5, 47]
    elif th_min >= 8e-5:
        lags = [5, 109]
    else:
        lags = [5, 79, 509]

    s1 = lags[0]
    n_t1 = max(int(2.3 * dh * dh) + 48, 200)
    X_t1, Y_t1 = _sample_pairs(n_t1)
    rhs1, val1 = _eval_multilag_antipodal_logits(oracle, M_OV, X_t1, Y_t1, s1, etas, obs_idx=obs_idx, p_lo=p_lo)

    T1_all = np.empty((H, dh, dh), dtype=np.float64)
    for h in range(H):
        vh = val1[h]
        use = vh if int(np.sum(vh)) >= dh * dh + 16 else np.ones(n_t1, dtype=bool)
        qy = Y_t1[use] @ L_Q_all[h]
        kx = X_t1[use] @ L_K_all[h].T
        A_T = (qy[:, :, None] * kx[:, None, :]).reshape(-1, dh * dh)
        T1_all[h] = np.linalg.lstsq(A_T, rhs1[h, use], rcond=None)[0].reshape(dh, dh)

    def _split_freq_mask(theta_sub: np.ndarray, lag_s: int, sep_thr: float = 0.04) -> np.ndarray:
        ang = (lag_s * theta_sub) % (2.0 * np.pi)
        ang = np.minimum(ang, 2.0 * np.pi - ang)
        ok = np.ones(len(theta_sub), dtype=bool)
        for i in range(len(theta_sub)):
            if ang[i] < sep_thr or (np.pi - ang[i]) < sep_thr:
                ok[i] = False
                continue
            for j in range(len(theta_sub)):
                if i != j and abs(ang[i] - ang[j]) < sep_thr:
                    ok[i] = False
                    break
        return ok

    resolved_s1 = _split_freq_mask(rope_theta, s1, sep_thr=0.04)
    hi_idx = np.where(resolved_s1)[0]
    rem_idx = np.where(~resolved_s1)[0]
    n_hi = len(hi_idx)
    n_rem = len(rem_idx)
    d_lo = 2 * n_rem

    if verbose:
        print(f"  [HIML-RoPE] Lag s1={s1} (n_t={n_t1}): resolved {n_hi}/{half} freqs, remaining={n_rem}", flush=True)

    WQ = np.empty((H, dh, d), dtype=np.float64)
    WK = np.empty((H, dh, d), dtype=np.float64)
    if n_rem == 0:
        for h in range(H):
            WQ[h], WK[h] = _factor_T_safe(T1_all[h], L_Q_all[h], L_K_all[h], rope_theta, step_s=s1, full_dh=dh)
        return WQ, WK, {"rope_method": "himl_rope_1stage", "lags": [s1], "n_t1": n_t1}

    # Split each T1_all[h] into A_hi [dh, 2*n_hi] (exact R(-s1) basis!) and P_lo [dh, d_lo] (orthonormal)!
    A_hi_list, P_lo_list, Q_hi_list, Q_lo_list = [], [], [], []
    hi_target_angs = np.minimum((s1 * rope_theta[hi_idx]) % (2.0 * np.pi),
                                2.0 * np.pi - ((s1 * rope_theta[hi_idx]) % (2.0 * np.pi)))

    for h in range(H):
        pairs = _pair_eigenvectors_disjoint(T1_all[h])
        pair_angs = np.array([p[0] for p in pairs], dtype=np.float64)
        cost = np.abs(hi_target_angs[:, None] - pair_angs[None, :])
        ri, ci = linear_sum_assignment(cost)
        matched_set = set(ci.tolist())

        A_hi = np.empty((dh, 2 * n_hi), dtype=np.float64)
        for k_pos in range(n_hi):
            r_freq = hi_idx[int(ri[k_pos])]
            p_idx = int(ci[k_pos])
            c0, c1 = pairs[p_idx][1].copy(), pairs[p_idx][2].copy()
            # Orient so T1 [c0, c1] = [c0, c1] R(-s1 * theta_r) -> [1, 0] entry = -sin(s1 * theta)!
            B2 = np.column_stack([c0, c1])
            M2 = np.linalg.lstsq(B2, T1_all[h] @ B2, rcond=None)[0]
            if M2[1, 0] * (-np.sin(s1 * rope_theta[r_freq])) < 0.0:
                c1 = -c1
            A_hi[:, 2 * k_pos] = c0
            A_hi[:, 2 * k_pos + 1] = c1

        lo_cols = []
        for pi_idx, pr in enumerate(pairs):
            if pi_idx not in matched_set:
                lo_cols.extend([pr[1], pr[2]])
        P_lo, _ = np.linalg.qr(np.column_stack(lo_cols), mode="reduced")
        P_full = np.hstack([A_hi, P_lo])
        try:
            P_inv = np.linalg.inv(P_full) if float(np.linalg.cond(P_full)) < 1e7 else np.linalg.pinv(P_full, rcond=1e-6)
        except np.linalg.LinAlgError:
            P_inv = np.linalg.pinv(P_full, rcond=1e-6)
        A_hi_list.append(A_hi)
        P_lo_list.append(P_lo)
        Q_hi_list.append(P_inv[: 2 * n_hi, :])
        Q_lo_list.append(P_inv[2 * n_hi :, :])

    # Lag 2 (s2): Solve ONLY the tiny d_lo x d_lo matrix T_low(s2) ~ R_low(-s2)!
    s2 = lags[1]
    n_t2 = max(int(2.8 * d_lo * d_lo) + 48, 160)
    X_t2, Y_t2 = _sample_pairs(n_t2)
    p_lo_long = min(p_lo, 1e-7) if pm == PREC_F64 else min(p_lo, 2e-5)
    rhs2, val2 = _eval_multilag_antipodal_logits(oracle, M_OV, X_t2, Y_t2, s2, etas, obs_idx=obs_idx, p_lo=p_lo_long)

    # Known exact high-frequency rotation R_hi(-s2) matching T(s2) = A R(-s2) A^{-1}!
    R_hi_s2 = build_rope_matrix(rope_theta[hi_idx], step=-s2)

    T2_lo_all = np.empty((H, d_lo, d_lo), dtype=np.float64)
    for h in range(H):
        vh = val2[h]
        use = vh if int(np.sum(vh)) >= d_lo * d_lo + 12 else np.ones(n_t2, dtype=bool)
        qy_full = Y_t2[use] @ L_Q_all[h]
        kx_full = X_t2[use] @ L_K_all[h].T
        contrib_hi = np.sum(((qy_full @ A_hi_list[h]) @ R_hi_s2) * (kx_full @ Q_hi_list[h].T), axis=1)
        rhs_lo = rhs2[h, use] - contrib_hi
        qy_lo = qy_full @ P_lo_list[h]
        kx_lo = kx_full @ Q_lo_list[h].T
        A_lo = (qy_lo[:, :, None] * kx_lo[:, None, :]).reshape(-1, d_lo * d_lo)
        T2_lo_all[h] = np.linalg.lstsq(A_lo, rhs_lo, rcond=None)[0].reshape(d_lo, d_lo)

    # Optional Lag 3 for rope_base = 100,000
    T3_lo_all = None
    if len(lags) >= 3:
        s3 = lags[2]
        n_t3 = max(int(2.6 * d_lo * d_lo) + 32, 128)
        X_t3, Y_t3 = _sample_pairs(n_t3)
        rhs3, val3 = _eval_multilag_antipodal_logits(oracle, M_OV, X_t3, Y_t3, s3, etas, obs_idx=obs_idx, p_lo=p_lo_long * 0.2)
        R_hi_s3 = build_rope_matrix(rope_theta[hi_idx], step=-s3)
        T3_lo_all = np.empty((H, d_lo, d_lo), dtype=np.float64)
        for h in range(H):
            vh = val3[h]
            use = vh if int(np.sum(vh)) >= d_lo * d_lo + 12 else np.ones(n_t3, dtype=bool)
            qy_full = Y_t3[use] @ L_Q_all[h]
            kx_full = X_t3[use] @ L_K_all[h].T
            contrib_hi = np.sum(((qy_full @ A_hi_list[h]) @ R_hi_s3) * (kx_full @ Q_hi_list[h].T), axis=1)
            rhs_lo = rhs3[h, use] - contrib_hi
            qy_lo = qy_full @ P_lo_list[h]
            kx_lo = kx_full @ Q_lo_list[h].T
            A_lo = (qy_lo[:, :, None] * kx_lo[:, None, :]).reshape(-1, d_lo * d_lo)
            T3_lo_all[h] = np.linalg.lstsq(A_lo, rhs_lo, rcond=None)[0].reshape(d_lo, d_lo)

    # Assemble full WQ[h], WK[h] with consistent scale_dh = dh**0.25 and exact R(-1) convention!
    scale_dh = float(dh) ** 0.25
    R_hi_inv = build_rope_matrix(rope_theta[hi_idx], step=-1)

    for h in range(H):
        LQ_lo = L_Q_all[h] @ P_lo_list[h]
        LK_lo = Q_lo_list[h] @ L_K_all[h]
        if T3_lo_all is None:
            WQ_lo, WK_lo = _factor_T_safe(T2_lo_all[h], LQ_lo, LK_lo, rope_theta[rem_idx], step_s=s2, full_dh=dh, min_sv_ratio=sv_clamp)
        else:
            T_comb = 0.53 * T2_lo_all[h] + 0.47 * T3_lo_all[h]
            pairs_c = _pair_eigenvectors_disjoint(T_comb)
            # Match by angle of 0.53*exp(i*s2*th) + 0.47*exp(i*s3*th)
            t_angs = np.abs(np.angle(0.53 * np.exp(1j * s2 * rope_theta[rem_idx]) + 0.47 * np.exp(1j * s3 * rope_theta[rem_idx])))
            cost_c = np.abs(t_angs[:, None] - np.array([p[0] for p in pairs_c])[None, :])
            _, ci_c = linear_sum_assignment(cost_c)
            S_lo = np.empty((d_lo, d_lo), dtype=np.float64)
            for idx_r, r_freq in enumerate(rem_idx):
                c0, c1 = pairs_c[int(ci_c[idx_r])][1].copy(), pairs_c[int(ci_c[idx_r])][2].copy()
                B2 = np.column_stack([c0, c1])
                M2 = np.linalg.lstsq(B2, T2_lo_all[h] @ B2, rcond=None)[0]
                if M2[1, 0] * (-np.sin(s2 * rope_theta[r_freq])) < 0.0:
                    c1 = -c1
                S_lo[:, 2 * idx_r] = c0
                S_lo[:, 2 * idx_r + 1] = c1
            S_lo_inv = np.linalg.inv(S_lo) if float(np.linalg.cond(S_lo)) < 1e7 else np.linalg.pinv(S_lo, rcond=1e-6)
            R_lo_inv = build_rope_matrix(rope_theta[rem_idx], step=-1)
            WQ_lo = scale_dh * (R_lo_inv @ (LQ_lo @ S_lo).T)
            WK_lo = scale_dh * (S_lo_inv @ LK_lo)

        WQ_hi = scale_dh * (R_hi_inv @ (L_Q_all[h] @ A_hi_list[h]).T)
        WK_hi = scale_dh * (Q_hi_list[h] @ L_K_all[h])

        for k_pos, r_freq in enumerate(hi_idx):
            WQ[h, 2 * r_freq : 2 * r_freq + 2, :] = WQ_hi[2 * k_pos : 2 * k_pos + 2, :]
            WK[h, 2 * r_freq : 2 * r_freq + 2, :] = WK_hi[2 * k_pos : 2 * k_pos + 2, :]
        for idx_r, r_freq in enumerate(rem_idx):
            WQ[h, 2 * r_freq : 2 * r_freq + 2, :] = WQ_lo[2 * idx_r : 2 * idx_r + 2, :]
            WK[h, 2 * r_freq : 2 * r_freq + 2, :] = WK_lo[2 * idx_r : 2 * idx_r + 2, :]

        # Re-balance per-pair norms ||WQ[2r:2r+2]|| == ||WK[2r:2r+2]||
        for r_freq in range(half):
            nq = float(np.linalg.norm(WQ[h, 2 * r_freq : 2 * r_freq + 2]))
            nk = float(np.linalg.norm(WK[h, 2 * r_freq : 2 * r_freq + 2]))
            if nq > 1e-12 and nk > 1e-12:
                fac = np.sqrt(nk / nq)
                WQ[h, 2 * r_freq : 2 * r_freq + 2] *= fac
                WK[h, 2 * r_freq : 2 * r_freq + 2] /= fac

    return WQ, WK, {
        "rope_method": "himl_rope_multilag",
        "lags": lags,
        "n_t1": n_t1,
        "n_t2": n_t2,
        "n_rem_after_s1": n_rem,
    }


def recover_qk_cur_himl(
    oracle: FastPracticalOracle,
    M_OV: np.ndarray,
    WO: np.ndarray,
    WV: np.ndarray,
    use_zcri: Optional[bool] = None,
    etas: Optional[np.ndarray] = None,
    seed: int = 202,
    verbose: bool = False,
) -> RecoveredAttentionHeads:
    """Stage 2B QK Recovery via Exact Rank-dh CUR Bilinear Sensing (+ 3-Block ZCRI) + HIML-RoPE!"""
    t0 = time.perf_counter()
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    pm = oracle.prec_mode
    rng = np.random.default_rng(seed)

    if use_zcri is None:
        use_zcri = pm in (PREC_AMP_FP16, PREC_AMP_BF16, PREC_PURE_FP16, PREC_PURE_BF16)

    if etas is None:
        if pm == PREC_F64:
            etas = calibrate_oracle_scales(oracle, q_scale=4, seed=seed)
        elif pm == PREC_F32:
            etas = calibrate_oracle_scales(oracle, q_scale=3, seed=seed)
        elif pm in (PREC_AMP_FP16, PREC_PURE_FP16):
            etas = calibrate_oracle_scales(oracle, q_scale=2, seed=seed)
        else:
            e2 = calibrate_oracle_scales(oracle, q_scale=2, seed=seed)
            etas = np.array([float(e2[-1])], dtype=np.float64)

    p_lo = 1e-7 if pm == PREC_F64 else (5e-5 if pm == PREC_F32 else 2e-3)

    if not use_zcri:
        all_idx = np.arange(d, dtype=np.int64)
        M1_all = _solve_cur_block(oracle, M_OV, all_idx, None, dh, etas, p_lo, rng)
        obs_t, supp_t = None, None
    else:
        # 3-Block Overlapping ZCRI CUR:
        #   (B1 U B2)^2 observing B3 (ZERO!),
        #   (B2 U B3)^2 observing B1 (ZERO!),
        #   (B3 U B1)^2 observing B2 (ZERO!) -> covers ALL d x d entries with ZERO eta-cancellation!
        b1 = d // 3
        b2 = (d - b1) // 2
        B1 = np.arange(0, b1, dtype=np.int64)
        B2 = np.arange(b1, b1 + b2, dtype=np.int64)
        B3 = np.arange(b1 + b2, d, dtype=np.int64)
        # Ensure each observed block has >= H + 4 rows for clean lstsq!
        # If H is larger than d//3, use slightly larger obs block when possible
        M1_sum = np.zeros((H, d, d), dtype=np.float64)
        M1_cnt = np.zeros((d, d), dtype=np.float64)
        for supp, obs in [
            (np.concatenate([B1, B2]), B3),
            (np.concatenate([B2, B3]), B1),
            (np.concatenate([B3, B1]), B2),
        ]:
            M_blk = _solve_cur_block(oracle, M_OV, supp, obs, dh, etas, p_lo, rng)
            grid = np.ix_(supp, supp)
            M1_sum[:, grid[0], grid[1]] += M_blk
            M1_cnt[grid] += 1.0
        M1_all = M1_sum / np.maximum(M1_cnt[None, :, :], 1.0)
        # Enforce exact rank dh
        for h in range(H):
            Um, sm, Vtm = np.linalg.svd(M1_all[h], full_matrices=False)
            M1_all[h] = (Um[:, :dh] * sm[:dh][None, :]) @ Vtm[:dh, :]
        # For T-matrix solver, use B1 U B2 observing B3 (ZERO eta-cancellation!)
        supp_t = np.concatenate([B1, B2])
        obs_t = B3

    # Factor M1_all[h] = L_Q[h] @ L_K[h]
    L_Q_all = np.empty((H, d, dh), dtype=np.float64)
    L_K_all = np.empty((H, dh, d), dtype=np.float64)
    for h in range(H):
        U, s, Vt = np.linalg.svd(M1_all[h], full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 1e-30))
        L_Q_all[h] = U[:, :dh] * sr[None, :]
        L_K_all[h] = sr[:, None] * Vt[:dh, :]

    WQ, WK, rope_diag = _factor_T_himl_rope(
        oracle, M_OV, L_Q_all, L_K_all, cfg.rope_theta,
        etas=etas, obs_idx=obs_t, supp_idx=supp_t, p_lo=p_lo, rng=rng, verbose=verbose,
    )

    if verbose:
        print(f"[CUR+HIML-RoPE] d={d} H={H} dh={dh} zcri={use_zcri} time={time.perf_counter()-t0:.2f}s {rope_diag}", flush=True)

    return RecoveredAttentionHeads(
        M_OV=M_OV,
        WQ=WQ,
        WK=WK,
        WV=WV,
        WO=WO,
        rope_theta=cfg.rope_theta.copy(),
        diagnostics={
            "qk_method": "zcri_3block_cur_himl" if use_zcri else "cur_himl",
            "time_s": round(time.perf_counter() - t0, 3),
            **rope_diag,
        },
    )


def recover_attention_practical(
    oracle: FastPracticalOracle,
    use_zcri: Optional[bool] = None,
    seed: int = 201,
    verbose: bool = False,
) -> RecoveredAttentionHeads:
    """Unified Practical Stage 2 Attention Extractor (Sub-Probe LR-OV + CUR + HIML-RoPE)."""
    M_OV, WO, WV, ov_diag = recover_ov_subprobe(oracle, use_zcri=use_zcri, seed=seed, verbose=verbose)
    attn = recover_qk_cur_himl(oracle, M_OV, WO, WV, use_zcri=use_zcri, seed=seed + 1, verbose=verbose)
    attn.diagnostics.update(ov_diag)
    return attn


# =============================================================================
# Stage 3: Zero-Extrapolation Single-Scale Antipodal ZCRI Ordering!
# =============================================================================

def recover_ordering_practical(
    oracle: FastPracticalOracle,
    ffn: RecoveredFFNUnits,
    attn: RecoveredAttentionHeads,
    use_zcri: Optional[bool] = None,
    eta_ord: Optional[float] = None,
    seed: int = 301,
    verbose: bool = False,
) -> Tuple[TransformerModelPy, np.ndarray, dict]:
    """Antipodal ZCRI Stage 3 Layer Ordering (2-scale Richardson in f64; single-scale in low precision).

    Exploits the exact parity identity:
        Delta G_0(X, Y) + Delta G_0(-X, -Y) = 0  (IDENTICALLY!)
    so on zero coordinates obs_idx (where eta * X_obs = 0 identically!):
        0.5 * eta * [ (F(eta [X, Y]) - F(eta [Y])) + (F(eta [-X, -Y]) - F(eta [-Y])) ]_obs
          = Delta G_{1, obs}^{even}(X, Y) + (1 / eta) * Delta G_{2, obs}^{even}(X, Y) + O(1 / eta^2).

    Note: The even part of Delta G_2 produces an O(1/eta) bias under single-scale differencing.
    In binary64 (`PREC_F64`), we eliminate that O(1/eta) bias via exact 2-scale Richardson
    extrapolation `(2 * S(2*eta) - S(eta)) = Delta G_1^{even} + O(1/eta^2)`. In low precisions
    (FP32/FP16/BF16), single-scale moderation trades the O(1/eta) bias against rounding noise.
    """
    t0 = time.perf_counter()
    cfg = oracle.config
    L = cfg.L
    d = cfg.d
    H = cfg.total_heads
    m = cfg.total_ffn
    pm = oracle.prec_mode
    activation = cfg.activation
    rng = np.random.default_rng(seed)

    if use_zcri is None:
        use_zcri = pm in (PREC_F32, PREC_AMP_FP16, PREC_AMP_BF16, PREC_PURE_FP16, PREC_PURE_BF16)

    if L == 1:
        B_triv = np.ones((H, m), dtype=np.float64)
        rec_model = assemble_layers_from_B(cfg, attn, ffn, B_triv)
        if any(hkv < h for h, hkv in zip(cfg.H, cfg.H_kv)):
            from ..optimized.extensions import compress_recovered_gqa
            rec_model, _ = compress_recovered_gqa(rec_model, cfg.H_kv)
        return rec_model, B_triv, {"method": "single_layer_trivial", "max_bin_dev": 0.0, "med_bin_dev": 0.0}

    # Calibrate ordering scale eta_ord cleanly from black-box ||G0||!
    if eta_ord is None:
        e_cal = calibrate_oracle_scales(oracle, q_scale=2, seed=seed)
        if pm == PREC_F64:
            eta_ord = float(max(60.0, 0.5 * e_cal[0]))
        elif pm == PREC_F32:
            eta_ord = float(max(18.0, 0.8 * e_cal[0]))
        elif pm in (PREC_AMP_FP16, PREC_PURE_FP16):
            eta_ord = float(max(12.0, 0.55 * e_cal[0]))
        else:  # BF16: keep 1/eta_ord * G1 large enough to dominate BF16 step!
            eta_ord = float(max(10.0, 0.45 * e_cal[0]))

    # Choose zero-coordinate observation block obs_idx (size d_obs ~ d//2 in ZCRI, or all d in standard)
    if use_zcri:
        d_obs = d // 2
        in_idx = np.arange(0, d - d_obs, dtype=np.int64)
        obs_idx = np.arange(d - d_obs, d, dtype=np.int64)
    else:
        d_obs = d
        in_idx = np.arange(0, d, dtype=np.int64)
        obs_idx = np.arange(0, d, dtype=np.int64)

    # Number of unknowns in B is H * m!
    # Wait: if H * m is huge (e.g. tinyllama-15M: 36 * 4,608 = 165,888 unknowns!),
    # DO NOT solve a giant (H*m) x (H*m) linear system!!
    # LOOK AT THE HUGE FACTORED SPEEDUP FOR LARGE H * m:
    #   Delta G_1^{even}(X, Y) = sum_{j=1}^m d^{(j)} * [ sum_{h=1}^H B_{h, j} * c_{h, j}(X, Y) ]
    #   where c_{h, j}(X, Y) = (grad_y phi_j^{even}(y)) . (p_h(X, Y) * M_OV^{(h)} (X - Y))  (SCALAR!)
    # Notice: B has ONLY m columns (one vector b_j in R^H per neuron j) — AND all m down vectors
    # d^{(j)} are ALREADY KNOWN!!
    # EVEN BETTER: For large m (e.g. m > 320), instead of a dense (H*m) x (H*m) system (220 GB!),
    # we solve via **1. Exact Linear Least Squares for H*m <= 4096**, OR
    # **2. Projected/Coordinate-Descent & Iterative Ridge (Conjugate Gradient on normal equations!)**
    # WAIT: Look at the structure of the matrix-vector product A @ b for B [H, m]:
    #   Given B [H, m], for each pair p = 1..N_p:
    #     s_{p, j} = sum_h B_{h, j} * c_{p, h, j}    (ONLY O(N_p * H * m)!)
    #     pred_p   = D_obs @ s_p                      (ONE DGEMM: [d_obs, m] @ [m, N_p]!)
    #   Adjoint A^T @ R for R [N_p, d_obs]:
    #     u_p      = D_obs^T @ R_p                    (ONE DGEMM: [m, d_obs] @ [d_obs, N_p]!)
    #     grad_{h,j} = sum_p u_{p, j} * c_{p, h, j}   (ONLY O(N_p * H * m)!)
    #   ZERO (H*m) x (H*m) MATRIX ALLOCATED! < 200 MB RAM EVEN AT H=64, m=11,008 (704,512 unknowns!)!!

    # Number of antipodal pairs needed: N_p * d_obs >= oversamp * H * m
    oversamp = 2.2 if pm in (PREC_AMP_BF16, PREC_PURE_BF16) else (1.6 if pm in (PREC_AMP_FP16, PREC_PURE_FP16) else 1.35)
    N_p = max(int(np.ceil(oversamp * H * m / d_obs)) + 16, 48)
    sq_d = float(np.sqrt(d))

    # Sample N_p random pairs (X_p, Y_p) strictly supported on in_idx (obs_idx == 0!)
    Zx = rng.normal(size=(N_p, len(in_idx)))
    Zx = Zx / np.linalg.norm(Zx, axis=-1, keepdims=True) * sq_d
    Zy = rng.normal(size=(N_p, len(in_idx)))
    Zy = Zy / np.linalg.norm(Zy, axis=-1, keepdims=True) * sq_d
    X_p = np.zeros((N_p, d), dtype=np.float64); X_p[:, in_idx] = Zx
    Y_p = np.zeros((N_p, d), dtype=np.float64); Y_p[:, in_idx] = Zy

    # Evaluate single-scale antipodal difference at eta_ord (ONLY 4*N_p forward passes total!)
    seq2_p = np.stack([X_p, Y_p], axis=1)
    seq2_m = np.stack([-X_p, -Y_p], axis=1)
    seq1_p = Y_p[:, None, :]
    seq1_m = (-Y_p)[:, None, :]

    F2_p = oracle._raw_forward(seq2_p, scale=eta_ord)[:, 1, obs_idx]
    F1_p = oracle._raw_forward(seq1_p, scale=eta_ord)[:, 0, obs_idx]
    F2_m = oracle._raw_forward(seq2_m, scale=eta_ord)[:, 1, obs_idx]
    F1_m = oracle._raw_forward(seq1_m, scale=eta_ord)[:, 0, obs_idx]
    S_eta = 0.5 * eta_ord * ((F2_p - F1_p) + (F2_m - F1_m))  # Delta G1^even + (1/eta)*Delta G2^even + O(1/eta^2)
    if pm == PREC_F64:
        # Exact 2-scale Richardson cancellation eliminates the O(1/eta) Delta G2^even bias -> O(1/eta^2)!
        eta2 = 2.0 * eta_ord
        F2_p2 = oracle._raw_forward(seq2_p, scale=eta2)[:, 1, obs_idx]
        F1_p2 = oracle._raw_forward(seq1_p, scale=eta2)[:, 0, obs_idx]
        F2_m2 = oracle._raw_forward(seq2_m, scale=eta2)[:, 1, obs_idx]
        F1_m2 = oracle._raw_forward(seq1_m, scale=eta2)[:, 0, obs_idx]
        S_eta2 = 0.5 * eta2 * ((F2_p2 - F1_p2) + (F2_m2 - F1_m2))
        dG1_ev = 2.0 * S_eta2 - S_eta
    else:
        dG1_ev = S_eta

    # Compute exact theoretical feature tensor c_{p, h, j} = p_h(X_p, Y_p) * <nabla_y phi_j^{even}(Y_p), M_OV^{(h)} (X_p - Y_p)>
    # Remember: tangent projection Pi_{Y^perp} v = v - (Y . v / d) Y!
    # First compute attention weights p_h(X_p, Y_p) analytically from recovered WQ, WK!
    dh = cfg.d_head
    inv_sqrt_dh = 1.0 / np.sqrt(float(dh))
    # Build R(-1) = R(1)^T block-diagonal rotation matrix [dh, dh] matching s(1,0) = (R(1) Q_y)^T (R(0) K_x) = Q_y^T R(-1) K_x!
    R1 = build_rope_matrix(cfg.rope_theta, step=-1)

    p_mat = np.empty((N_p, H), dtype=np.float64)
    # Also compute delta_h[p, h, :] = p_h * Pi_{Y_p^perp}(M_OV^{(h)} (X_p - Y_p))  [N_p, H, d]
    # Wait: even simpler! Keep v_ph = p_h * (M_OV^{(h)} (X_p - Y_p)) and tangent-project against Y_p!
    # And compute even-part gradient of neuron j at Y_p:
    #   phi_j^{even}(y) = 0.5 * (phi(g_j.y)(u_j.y) + phi(-g_j.y)(-u_j.y))
    #                   = (phi(g_j.y) - 0.5*(g_j.y)) * (u_j.y)   (NO! Check sign carefully!)
    #   Let's check:
    #     f_j(y)  = phi(g.y) * (u.y)
    #     f_j(-y) = phi(-g.y) * (-u.y) = -(phi(g.y) - g.y) * (u.y)
    #     0.5*(f_j(y) + f_j(-y)) = 0.5 * (g.y) * (u.y)  <-- QUADRATIC (EVEN)!
    #     0.5*(f_j(y) - f_j(-y)) = (phi(g.y) - 0.5*g.y) * (u.y) <-- ODD!
    #   WAIT A SECOND!! CHECK THAT!!
    #     f_j(y) = [0.5*(g.y) + act_even(g.y)] * (u.y)
    #            = 0.5*(g.y)*(u.y)  [EVEN in y!]  +  act_even(g.y)*(u.y)  [ODD in y!]!!
    #   Therefore, nabla f_j^{even}(y) = 0.5 * [ (u_j . y) g_j + (g_j . y) u_j ]!!
    #   Wait: what about the OTHER ordering (Attention AFTER FFN vs FFN AFTER Attention)?
    #   CHECK src/optimized/ordering_opt.py so we match the EXACT formula 100%!
    # Exact parity decomposition of Delta G_1^{even}(X, Y):
    # In G_1^{even}(X, Y) - G_1^{even}(Y):
    #   1. FFN j AFTER Attn h (B_{h,j} = 1): Attn h injects delta_h = p_h * Pi_{Y^perp}(M_OV^{(h)} (X - Y)) into Y BEFORE FFN j!
    #      Since delta_h(-X, -Y) = -delta_h(X, Y) (ODD!) and nabla f_j^{odd}(y) is EVEN in y, Wait:
    #      nabla f_j^{even}(y) is ODD in y, times ODD delta_h -> EVEN in (X, Y)!!
    #      nabla f_j^{even}(y) . delta_h = 0.5 * ( (u_j.y)(g_j.delta_h) + (g_j.y)(u_j.delta_h) )!!
    #   2. Attn h AFTER FFN j (B_{h,j} = 0): FFN j injects f_j(X) at token 0 and f_j(Y) at token 1 BEFORE Attn h!
    #      Look at the parity of f_j^{even}(Y) (EVEN!) inside Attn h:
    #        - Value perturbation: p_h(X, Y) * M_OV^{(h)} (Pi_{X^perp} f_j^{even}(X) - Pi_{Y^perp} f_j^{even}(Y)) -> EVEN!!
    #        - Logit perturbation: p_h(1-p_h) * [delta_s_{h,j}^{odd}] * M_OV^{(h)}(X - Y) -> EVEN!!
    #      Because we KNOW BOTH terms, let's check whether the total known sum (B_{h,j}=0 term = S_0)
    #      moves to the RHS cleanly:
    #        Delta G_1^{even} = S_0 + sum_{h, j} B_{h, j} * (T_{FFN_after_Attn}(h, j) - T_{Attn_after_FFN}(h, j))!!
    #      WAIT A SECOND! That's the EXACT formula in src/optimized/ordering_opt.py!
    # Let's compute the exact attention weights, S_0, and per-(h,j) basis using a clean vectorized routine!

    # Compute exact p_h(X_p, Y_p) for all N_p pairs
    for h in range(H):
        Qy = Y_p @ attn.WQ[h].T             # [N_p, dh]
        Kx = X_p @ attn.WK[h].T             # [N_p, dh]
        Ky = Y_p @ attn.WK[h].T             # [N_p, dh]
        s0 = np.sum((Qy @ R1) * Kx, axis=1) * inv_sqrt_dh
        s1 = np.sum(Qy * Ky, axis=1) * inv_sqrt_dh
        ds = np.clip(s0 - s1, -40.0, 40.0)
        p_mat[:, h] = 1.0 / (1.0 + np.exp(-ds))

    # Precompute Y projections of Wg, Wu for all m neurons!
    Wg = ffn.Wgate   # [m, d]
    Wu = ffn.Wup     # [m, d]
    Wd = ffn.Wdown   # [d, m]
    Wd_obs = Wd[obs_idx, :]  # [d_obs, m]

    gY = Y_p @ Wg.T  # [N_p, m]
    uY = Y_p @ Wu.T  # [N_p, m]
    gX = X_p @ Wg.T  # [N_p, m]
    uX = X_p @ Wu.T  # [N_p, m]

    # Exact even/odd parts of FFN neuron j:
    #   f_j^{even}(x) = 0.5 * (g_j.x) * (u_j.x)         (quadratic, EVEN!)
    #   f_j^{odd}(x)  = act_even(g_j.x) * (u_j.x)       (ODD!)
    #   nabla f_j^{even}(y) = 0.5 * ((u_j.y) g_j + (g_j.y) u_j)  (ODD in y!)
    f_ev_X = 0.5 * gX * uX  # [N_p, m]
    f_ev_Y = 0.5 * gY * uY  # [N_p, m]
    # Note: sum_j f_ev(X) * d_j = FFN_even(X) [N_p, d]!
    # Tangent projection Pi_{x^perp}(d_j) = d_j - ((x.d_j)/d) * x!
    Xd = X_p @ Wd           # [N_p, m]
    Yd = Y_p @ Wd           # [N_p, m]

    # Compute S_0 (the sum of ALL Attn-after-FFN even terms if B_{h,j} == 0 for all h, j):
    # Actually: let's separate the two contributions for every (h, j):
    #   Term_A(h, j) [FFN j after Attn h, vector in R^{d_obs}]:
    #     delta_h = p_h * Pi_{Y^perp}(M_OV^{(h)} (X - Y))
    #     c_{p, h, j} = 0.5 * (uY[p,j] * (g_j . delta_h) + gY[p,j] * (u_j . delta_h))
    #     Term_A(h, j) = c_{p, h, j} * Wd_obs[:, j]
    #   Term_B(h, j) [Attn h after FFN j, vector in R^{d_obs}]:
    #     1) Value injection: p_h * M_OV^{(h)}[obs] @ (f_ev_X[p,j] * Pi_{X^perp}(d_j) - f_ev_Y[p,j] * Pi_{Y^perp}(d_j))
    #     2) Logit injection (from FFN_odd at X and Y!):
    #        f_od_X[p,j] = act_even(gX[p,j]) * uX[p,j]
    #        f_od_Y[p,j] = act_even(gY[p,j]) * uY[p,j]
    #        ds_od(h, j) = (1/sqrt(dh)) * [ (Q_h Pi_{Y^perp}(f_od_Y d_j))^T (R1 K_h X - K_h Y)
    #                                      + (Q_h Y)^T (R1 K_h Pi_{X^perp}(f_od_X d_j) - K_h Pi_{Y^perp}(f_od_Y d_j)) ]
    #        logit_vec(h, j) = p_h * (1 - p_h) * ds_od(h, j) * M_OV^{(h)}[obs] (X - Y)
    #   LOOK AT THE MAGNITUDE & SIMPLICITY:
    #     - Notice Term_A(h, j) lives along Wd_obs[:, j] (m vectors),
    #     - Term_B(h, j) lives along M_OV^{(h)}[obs] (H rank-dh subspaces)!
    #     - Even better: we ONLY need to compute the EXACT operator action `pred = A(B)` and adjoint `A^T(R)`!
    #     - AND because S_0 + sum_{h,j} B_{h,j} (Term_A - Term_B) = dG1_ev - S_attn_attn - S_ffn_ffn:
    #       WAIT A SECOND!! DON'T FORGET S_attn_attn AND S_ffn_ffn!!
    #       Check parity of FFN-FFN and Attn-Attn in Delta G_1^{even}(X, Y) = 0.5*( (G_1(X,Y)-G_1(Y)) + (G_1(-X,-Y)-G_1(-Y)) )!
    #       1. FFN-FFN: depends ONLY on token 1 (Y), NOT on token 0 (X)!! So it CANCELS IDENTICALLY in G_1(X,Y) - G_1(Y)!!
    #       2. Attn-Attn: let's check parity of Attn_h2 after Attn_h1!
    #          Attn_h1 outputs delta_h1(X, Y) = p_h1(X,Y) M_OV^{(h1)}(X - Y), which is ODD in (X, Y)!!
    #          Injecting an ODD perturbation into Attn_h2's value gives ODD -> cancels in EVEN!
    #          Injecting an ODD perturbation into Attn_h2's logit gives EVEN logit * ODD (X - Y) = ODD -> cancels in EVEN!
    #          THEREFORE BOTH FFN-FFN AND ATTN-ATTN CANCEL IDENTICALLY TO ZERO IN Delta G_1^{even}(X, Y)!!
    #       That's literally Theorem 3 (Antipodal Even-Parity Isolation) of our paper!!

    # Precompute all per-head / per-neuron factored pieces in O(N_p * (H + m) * d) RAM!
    f_od_X = act_even(gX, activation) * uX  # [N_p, m]
    f_od_Y = act_even(gY, activation) * uY  # [N_p, m]

    M_OV_obs = attn.M_OV[:, obs_idx, :]     # [H, d_obs, d]
    # Precompute M_OV^{(h)} @ (X_p - Y_p) -> [N_p, H, d] and tangent-projected delta_h [N_p, H, d]
    dXY = X_p - Y_p                         # [N_p, d]
    raw_dh = np.einsum("hij,pj->phi", attn.M_OV, dXY)  # [N_p, H, d]
    # Pi_{Y^perp}(raw_dh): subtract ((raw_dh . Y_p) / d) * Y_p
    dot_rY = np.sum(raw_dh * Y_p[:, None, :], axis=2) / float(d)  # [N_p, H]
    delta_h = p_mat[:, :, None] * (raw_dh - dot_rY[:, :, None] * Y_p[:, None, :])  # [N_p, H, d]
    mov_dXY_obs = raw_dh[:, :, obs_idx]     # [N_p, H, d_obs]
    del raw_dh

    # Precompute per-head Q/K projections for logit-perturbation scalars!
    #   q_diff[p, h, :] = (1/sqrt(dh)) * (WQ_h^T @ (R1 @ WK_h @ X_p - WK_h @ Y_p))  [N_p, H, d]
    #   k_x[p, h, :]    = (1/sqrt(dh)) * (WK_h^T @ R1^T @ WQ_h @ Y_p)               [N_p, H, d]
    #   k_y[p, h, :]    = (1/sqrt(dh)) * (WK_h^T @ WQ_h @ Y_p)                      [N_p, H, d]
    q_diff = np.empty((N_p, H, d), dtype=np.float64)
    k_x = np.empty((N_p, H, d), dtype=np.float64)
    k_y = np.empty((N_p, H, d), dtype=np.float64)
    for h in range(H):
        Qy = Y_p @ attn.WQ[h].T             # [N_p, dh]
        Kx = X_p @ attn.WK[h].T
        Ky = Y_p @ attn.WK[h].T
        q_diff[:, h, :] = ((Kx @ R1.T - Ky) @ attn.WQ[h]) * inv_sqrt_dh
        k_x[:, h, :] = ((Qy @ R1) @ attn.WK[h]) * inv_sqrt_dh
        k_y[:, h, :] = (Qy @ attn.WK[h]) * inv_sqrt_dh

    # Tangent-project q_diff, k_y against Y_p, and k_x against X_p!
    # Wait: <q_diff, Pi_{Y^perp}(d_j)> = <Pi_{Y^perp}(q_diff), d_j>!
    q_diff -= (np.sum(q_diff * Y_p[:, None, :], axis=2, keepdims=True) / float(d)) * Y_p[:, None, :]
    k_y -= (np.sum(k_y * Y_p[:, None, :], axis=2, keepdims=True) / float(d)) * Y_p[:, None, :]
    k_x -= (np.sum(k_x * X_p[:, None, :], axis=2, keepdims=True) / float(d)) * X_p[:, None, :]
    # Combine Y-side logit vector: qk_y = q_diff - k_y!
    qk_y = q_diff - k_y  # [N_p, H, d]

    # Also precompute M_OV_obs[h] @ Wd [H, d_obs, m], and M_OV_obs[h] @ X_p / Y_p [N_p, H, d_obs]!
    MWd_obs = np.einsum("hod,dm->hom", M_OV_obs, Wd)    # [H, d_obs, m]
    MX_obs = np.einsum("hod,pd->pho", M_OV_obs, X_p)    # [N_p, H, d_obs]
    MY_obs = np.einsum("hod,pd->pho", M_OV_obs, Y_p)    # [N_p, H, d_obs]

    # Also precompute scalar projections of delta_h onto Wg, Wu:
    #   g_dh[p, h, j] = delta_h[p, h] . Wg[j] -> computed on the fly in blocks or via einsum!
    #   AND scalar projections of qk_y, k_x onto Wd!
    # Check RAM of [N_p, H, m]:
    #   - If N_p * H * m * 8 <= 256 MB (e.g. d=128, H=8, m=256 -> 6 MB; tinyllama-15M -> 3.6 GB):
    #     Wait: we NEVER need to allocate [N_p, H, m]! Compute everything chunked over p in [p0:p1]!!
    p_blk = max(1, min(N_p, (32 * 1024 * 1024) // max(1, H * m * 8)))

    def _compute_S0_and_apply(B_mat: np.ndarray, include_S0: bool = False) -> np.ndarray:
        """Apply linear operator A(B_mat) -> pred [N_p, d_obs] in O(N_p * H * m) with < 64 MB RAM!
        When include_S0=True and B_mat=0, returns S_0 = sum_{h,j} Term_B(h, j).
        Otherwise returns sum_{h,j} B_{h,j} * (Term_A(h,j) - Term_B(h,j)).
        """
        out = np.zeros((N_p, d_obs), dtype=np.float64)
        # Precompute M_OV_obs[h] @ (Wd @ B_h^T) for value term!
        B_eff = np.ones((H, m), dtype=np.float64) if include_S0 else B_mat
        sgn_B = 1.0 if include_S0 else -1.0

        for p0 in range(0, N_p, p_blk):
            p1 = min(N_p, p0 + p_blk)
            nb = p1 - p0
            # Term_A (FFN after Attn): only when not include_S0!
            if not include_S0:
                # delta_h_b: [nb, H, d]
                dh_b = delta_h[p0:p1]
                # g_dh = dh_b @ Wg.T -> [nb, H, m]
                g_dh = np.tensordot(dh_b, Wg, axes=([2], [1]))
                u_dh = np.tensordot(dh_b, Wu, axes=([2], [1]))
                # coef_A[p, j] = 0.5 * sum_h B[h, j] * (uY[p,j]*g_dh[p,h,j] + gY[p,j]*u_dh[p,h,j])
                s_g = np.einsum("hj,phj->pj", B_mat, g_dh)
                s_u = np.einsum("hj,phj->pj", B_mat, u_dh)
                coef_A = 0.5 * (uY[p0:p1] * s_g + gY[p0:p1] * s_u)  # [nb, m]
                out[p0:p1] += coef_A @ Wd_obs.T

            # Term_B (Attn after FFN):
            #   1) Value part: p_mat[p,h] * sum_j B_eff[h,j] * [ f_ev_X[p,j]*(MWd_obs[h,:,j] - (Xd[p,j]/d)*MX_obs[p,h,:])
            #                                                  - f_ev_Y[p,j]*(MWd_obs[h,:,j] - (Yd[p,j]/d)*MY_obs[p,h,:]) ]
            df_ev = f_ev_X[p0:p1] - f_ev_Y[p0:p1]          # [nb, m]
            fX_xd = f_ev_X[p0:p1] * Xd[p0:p1] / float(d)   # [nb, m]
            fY_yd = f_ev_Y[p0:p1] * Yd[p0:p1] / float(d)   # [nb, m]
            # Wait: for each h:
            #   sum_j (B_eff[h,j] * df_ev[p,j]) * MWd_obs[h,:,j] -> einsum!
            #   sum_j (B_eff[h,j] * fX_xd[p,j]) -> scalar[nb, H] * MX_obs[p,h,:]!
            cx_sc = fX_xd @ B_eff.T                         # [nb, H]
            cy_sc = fY_yd @ B_eff.T                         # [nb, H]
            val_part = np.einsum("ph,pho->po", -p_mat[p0:p1] * cx_sc, MX_obs[p0:p1])
            val_part += np.einsum("ph,pho->po", p_mat[p0:p1] * cy_sc, MY_obs[p0:p1])
            for h in range(H):
                # (df_ev * B_eff[h]) @ MWd_obs[h].T -> [nb, d_obs]
                w_hj = df_ev * (p_mat[p0:p1, h : h + 1] * B_eff[h : h + 1, :])
                val_part += w_hj @ MWd_obs[h].T
            out[p0:p1] += sgn_B * val_part

            #   2) Logit part: p*(1-p) * [ sum_j B_eff[h,j] * (f_ev_Y[p,j]*(qk_y[p,h].d_j) + f_ev_X[p,j]*(k_x[p,h].d_j)) ] * mov_dXY_obs[p,h,:]
            #      Parity check: ODD(qk_y) . EVEN(f_ev) * ODD(X - Y) = EVEN!
            p1mp = p_mat[p0:p1] * (1.0 - p_mat[p0:p1])     # [nb, H]
            ds_tot = np.empty((nb, H), dtype=np.float64)
            for h in range(H):
                Vy_h = (f_ev_Y[p0:p1] * B_eff[h : h + 1, :]) @ Wd.T  # [nb, d]
                Vx_h = (f_ev_X[p0:p1] * B_eff[h : h + 1, :]) @ Wd.T  # [nb, d]
                ds_tot[:, h] = np.sum(qk_y[p0:p1, h, :] * Vy_h + k_x[p0:p1, h, :] * Vx_h, axis=1)
            logit_part = np.einsum("ph,pho->po", p1mp * ds_tot, mov_dXY_obs[p0:p1])
            out[p0:p1] += sgn_B * logit_part
        return out

    def _apply_adjoint(R_mat: np.ndarray) -> np.ndarray:
        """Exact adjoint A^T(R_mat) -> grad_B [H, m] matching _compute_S0_and_apply to machine precision!"""
        grad = np.zeros((H, m), dtype=np.float64)
        for p0 in range(0, N_p, p_blk):
            p1 = min(N_p, p0 + p_blk)
            Rb = R_mat[p0:p1]                               # [nb, d_obs]
            # 1) Adjoint of Term_A: u_p = Rb @ Wd_obs [nb, m]
            u_p = Rb @ Wd_obs                               # [nb, m]
            dh_b = delta_h[p0:p1]                           # [nb, H, d]
            g_dh = np.tensordot(dh_b, Wg, axes=([2], [1]))  # [nb, H, m]
            u_dh = np.tensordot(dh_b, Wu, axes=([2], [1]))  # [nb, H, m]
            grad += 0.5 * np.einsum("pj,phj->hj", u_p * uY[p0:p1], g_dh)
            grad += 0.5 * np.einsum("pj,phj->hj", u_p * gY[p0:p1], u_dh)

            # 2) Adjoint of -Term_B (value part):
            df_ev = f_ev_X[p0:p1] - f_ev_Y[p0:p1]
            fX_xd = f_ev_X[p0:p1] * Xd[p0:p1] / float(d)
            fY_yd = f_ev_Y[p0:p1] * Yd[p0:p1] / float(d)
            r_MX = np.einsum("po,pho->ph", Rb, MX_obs[p0:p1])  # [nb, H]
            r_MY = np.einsum("po,pho->ph", Rb, MY_obs[p0:p1])  # [nb, H]
            # -(-p * cx_sc * MX) = +p * r_MX @ fX_xd; -(p * cy_sc * MY) = -p * r_MY @ fY_yd
            grad += (p_mat[p0:p1] * r_MX).T @ fX_xd
            grad -= (p_mat[p0:p1] * r_MY).T @ fY_yd
            for h in range(H):
                # -(p_h * df_ev * B[h]) @ MWd_obs[h].T
                r_MW = Rb @ MWd_obs[h]  # [nb, m]
                grad[h] -= np.sum((p_mat[p0:p1, h : h + 1] * df_ev) * r_MW, axis=0)

            # 3) Adjoint of -Term_B (logit part):
            p1mp = p_mat[p0:p1] * (1.0 - p_mat[p0:p1])
            r_mov = np.einsum("po,pho->ph", Rb, mov_dXY_obs[p0:p1]) * p1mp  # [nb, H]
            for h in range(H):
                wy = (r_mov[:, h : h + 1] * qk_y[p0:p1, h, :]) @ Wd  # [nb, m]
                wx = (r_mov[:, h : h + 1] * k_x[p0:p1, h, :]) @ Wd   # [nb, m]
                grad[h] -= np.sum(wy * f_ev_Y[p0:p1] + wx * f_ev_X[p0:p1], axis=0)
        return grad

    # Compute exact RHS = dG1_ev - S_0
    S_0 = _compute_S0_and_apply(np.zeros((H, m)), include_S0=True)
    RHS = dG1_ev - S_0

    # Solve min_B ||A(B) - RHS||_F^2 + lam * ||B - 0.5||_F^2 via Matrix-Free CG:
    # Normal equation: (A^T A + lam I) B = A^T RHS + 0.5 * lam
    lam_reg = 1e-8 if pm == PREC_F64 else (1e-5 if pm == PREC_F32 else 1e-3)
    b_rhs = _apply_adjoint(RHS) + 0.5 * lam_reg
    B = np.full((H, m), 0.5, dtype=np.float64)
    r = b_rhs - (_apply_adjoint(_compute_S0_and_apply(B)) + lam_reg * B)
    p_dir = r.copy()
    rs_old = float(np.sum(r * r))
    b_norm = max(float(np.linalg.norm(b_rhs)), 1e-30)

    max_cg = 120 if (H * m) <= 8192 else 70
    cg_tol = 1e-9 if pm == PREC_F64 else (1e-5 if pm == PREC_F32 else 1e-3)
    cg_iters = 0
    for it in range(max_cg):
        cg_iters = it + 1
        Ap = _apply_adjoint(_compute_S0_and_apply(p_dir)) + lam_reg * p_dir
        pAp = float(np.sum(p_dir * Ap))
        if pAp <= 1e-30:
            break
        alpha = rs_old / pAp
        B = B + alpha * p_dir
        r = r - alpha * Ap
        rs_new = float(np.sum(r * r))
        if np.sqrt(rs_new) / b_norm < cg_tol:
            break
        p_dir = r + (rs_new / max(rs_old, 1e-30)) * p_dir
        rs_old = rs_new

    if not np.all(np.isfinite(B)):
        raise RuntimeError("Practical Stage 3 CG produced non-finite precedence matrix B.")
    cg_rel_res = float(np.sqrt(rs_old) / b_norm)
    cg_converged = bool(cg_rel_res <= max(cg_tol, 1e-3 if pm != PREC_F64 else 1e-4))
    min_bit_margin = float(np.min(np.abs(B - 0.5)))
    if min_bit_margin <= 0.05:
        raise RuntimeError(
            f"Practical Stage 3 precedence matrix B has ambiguous bit margin {min_bit_margin:.3e} <= 0.05 (cg_rel_res={cg_rel_res:.2e})."
        )

    # Assemble exact ordered model from B [H, m] (use continuous clipped scores for maximum noise resilience!)
    B_bin = (B > 0.5).astype(np.int32)
    bin_dev = float(np.max(np.abs(B - B_bin)))
    med_dev = float(np.median(np.abs(B - B_bin)))
    # Use soft clipped B for ranking if noisy, else exact B_bin
    B_for_rank = np.clip(B, 0.0, 1.0) if bin_dev > 0.35 else B_bin.astype(np.float64)
    # Build ordered TransformerModelPy cleanly
    head_scores = np.sum(B_for_rank, axis=1)
    ffn_scores = np.sum(B_for_rank, axis=0)
    head_order = np.argsort(-head_scores)
    ffn_order = np.argsort(ffn_scores)
    from ..model import LayerWeights, TransformerConfig
    from ..optimized.extensions import compress_recovered_gqa
    layers_out = []
    hp, fp = 0, 0
    for l in range(L):
        hl = cfg.H[l]
        df = cfg.d_ffn[l]
        hi = head_order[hp : hp + hl]; hp += hl
        fi = ffn_order[fp : fp + df]; fp += df
        layers_out.append(
            LayerWeights(
                WQ=attn.WQ[hi].copy(),
                WK=attn.WK[hi].copy(),
                WV=attn.WV[hi].copy(),
                WO=attn.WO[hi].copy(),
                Wgate=ffn.Wgate[fi].copy(),
                Wup=ffn.Wup[fi].copy(),
                Wdown=ffn.Wdown[:, fi].copy(),
            )
        )
    rec_cfg = TransformerConfig(
        L=cfg.L, d=cfg.d, d_head=cfg.d_head,
        H=list(cfg.H), H_kv=list(cfg.H), d_ffn=list(cfg.d_ffn),
        eps_norm=cfg.eps_norm, eps_final=cfg.eps_final,
        rope_theta=attn.rope_theta.copy(),
        has_final_norm=cfg.has_final_norm, vocab_size=cfg.vocab_size,
        use_biases=False, use_rmsnorm_gains=False,
        activation=cfg.activation,
    )
    rec_model = TransformerModelPy(config=rec_cfg, layers=layers_out)
    if any(hkv < h for h, hkv in zip(cfg.H, cfg.H_kv)):
        rec_model, _ = compress_recovered_gqa(rec_model, cfg.H_kv)

    if verbose:
        print(
            f"[Stage3-Practical] L={L} H={H} m={m} zcri={use_zcri} eta_ord={eta_ord:.1f} N_p={N_p} "
            f"cg={cg_iters} cg_rel={cg_rel_res:.2e} max_bin_dev={bin_dev:.3e} med_dev={med_dev:.3e} t={time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    return rec_model, B, {
        "method": "zcri_2scale_richardson_cg" if (pm == PREC_F64) else ("zcri_single_scale_antipodal_cg" if use_zcri else "single_scale_antipodal_cg"),
        "eta_ord": eta_ord,
        "n_pairs": N_p,
        "cg_iters": cg_iters,
        "cg_rel_res": cg_rel_res,
        "max_bin_dev": bin_dev,
        "med_bin_dev": med_dev,
        "time_s": round(time.perf_counter() - t0, 3),
    }
