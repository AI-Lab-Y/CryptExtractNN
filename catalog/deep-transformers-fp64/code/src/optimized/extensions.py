"""Threat-Model & Architecture Extensions (Extensions 5A, 5B, 5C):
  - Ext 5A: Final RMSNorm + Learned Gain + Vocabulary Unembedding (Logits Penetration)
  - Ext 5B-i: Grouped-Query Attention (GQA) Automatic Group Discovery & Compression
  - Ext 5B-ii: Additive Biases Support (Q/K/V/O & Gate/Up/Down Biases)
  - Ext 5C: Unknown RoPE Frequency Extraction (handled seamlessly via Opt 2B)
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..alignment import _align_qk_block_2x2
from ..baseline.attention import RecoveredAttentionHeads
from ..baseline.ffn import RecoveredFFNUnits
from ..baseline.ordering import assemble_layers_from_B
from ..model import LayerWeights, TransformerConfig, TransformerModelPy, build_rope_matrix, rmsnorm, silu
from ..oracle import TransformerOracle
from .attention_opt import _factor_T_eigendecomp, recover_attention_optimized, recover_ov_optimized
from .ffn_opt import (
    _recover_down_directions_from_cubics,
    _solve_local_quartic_opt,
    recover_ffn_optimized,
    silu_d2,
)
from .ordering_opt import recover_order_optimized
from .polish import polish_model_gauss_newton


# =============================================================================
# Extension 5A: Final RMSNorm + Learned Gain + Unembedding (Logits Penetration)
# =============================================================================

def recover_unembedding_eff(oracle: TransformerOracle) -> Tuple[np.ndarray, np.ndarray]:
    """Ext 5A Step 1: Recover W_eff = W_unemb @ diag(gamma_final) in ONLY d*q_scale queries
    with ZERO orthogonal ambiguity!

    Uses lim_{eta -> inf} Z(eta * sqrt(d) * e_i) = sqrt(d) * (W_eff)_{:, i}.
    Returns (W_eff [out_dim, d], W_eff_pinv [d, out_dim]).
    """
    d = oracle.config.d
    # Query basis inputs sqrt(d) * e_i as [d, 1, d] batch
    X_basis = (np.sqrt(d) * np.eye(d, dtype=np.float64))[:, None, :]
    C0, _, _ = oracle.eval_G0_G1(X_basis, need_G1=False, subtract_residual=0)  # [d, 1, out_dim]
    # C0[i, 0, :] = sqrt(d) * W_eff[:, i]
    W_eff = C0[:, 0, :].T / np.sqrt(d)  # [out_dim, d]
    W_eff_pinv = np.linalg.pinv(W_eff)  # [d, out_dim]
    return W_eff, W_eff_pinv


def build_pooled_G0_fn(attn: RecoveredAttentionHeads, ffn: RecoveredFFNUnits):
    """Build exact G0(X) evaluator from recovered unordered heads & FFN units (for Ext 5A Stage 3)."""
    H = attn.WQ.shape[0]
    dh = attn.WQ.shape[1]
    inv_sqrt_dh = 1.0 / np.sqrt(dh)
    theta = attn.rope_theta

    def G0_fn(X_batch: np.ndarray) -> np.ndarray:
        B, n, d = X_batch.shape
        X0 = rmsnorm(X_batch, eps=0.0)
        pos = np.arange(1, n + 1, dtype=np.float64)[:, None]
        ang = pos * theta[None, :]
        rc, rs = np.cos(ang), np.sin(ang)
        mask = np.triu(np.full((n, n), -np.inf), k=1)

        Q = np.einsum("bnd,hkd->bhnk", X0, attn.WQ)
        K = np.einsum("bnd,hkd->bhnk", X0, attn.WK)
        V = np.einsum("bnd,hkd->bhnk", X0, attn.WV)
        Qr = np.empty_like(Q)
        Qr[..., 0::2] = rc * Q[..., 0::2] - rs * Q[..., 1::2]
        Qr[..., 1::2] = rs * Q[..., 0::2] + rc * Q[..., 1::2]
        Kr = np.empty_like(K)
        Kr[..., 0::2] = rc * K[..., 0::2] - rs * K[..., 1::2]
        Kr[..., 1::2] = rs * K[..., 0::2] + rc * K[..., 1::2]
        S = np.einsum("bhnk,bhsk->bhns", Qr, Kr) * inv_sqrt_dh + mask
        S -= np.max(S, axis=-1, keepdims=True)
        P = np.exp(S)
        P /= np.sum(P, axis=-1, keepdims=True)
        ctx = np.einsum("bhns,bhsk->bhnk", P, V)
        out = np.einsum("bhnk,hdk->bnd", ctx, attn.WO)

        # FFN sum
        hid = silu(np.einsum("bnd,md->bnm", X0, ffn.Wgate)) * np.einsum("bnd,md->bnm", X0, ffn.Wup)
        out += np.einsum("bnm,dm->bnd", hid, ffn.Wdown)
        return out

    return G0_fn


def extract_final_norm_logits(
    oracle: TransformerOracle,
    k: Optional[int] = None,
    polish: bool = True,
    seed: int = 100,
) -> Tuple[TransformerModelPy, dict]:
    """End-to-end extraction through Final-RMSNorm (+ learned gain) + Vocabulary Unembedding (Logits)!"""
    cfg = oracle.config
    assert cfg.has_final_norm or cfg.vocab_size > 0

    # 1. Strip W_eff = W_unemb @ diag(gamma_final) at order eta^0 (zero ambiguity!)
    if cfg.vocab_size > 0:
        W_eff, W_eff_pinv = recover_unembedding_eff(oracle)
    else:
        W_eff = np.eye(cfg.d, dtype=np.float64)
        W_eff_pinv = None

    # 2. Recover attention heads through Pi_{y^perp}
    attn, _ = recover_attention_optimized(
        oracle, unknown_rope=False, capture_g1_for_ordering=False,
        W_eff_pinv=W_eff_pinv, final_norm_mode=True, seed=seed + 2,
    )
    M_OV_sum = np.sum(attn.M_OV, axis=0)

    # 3. Recover FFN units via orthogonal uncontaminated output projections V_a
    ffn = recover_ffn_optimized(
        oracle, k=k, single_set_mode=False, M_OV_sum=M_OV_sum,
        W_eff_pinv=W_eff_pinv, final_norm_mode=True, seed=seed + 1,
    )

    # 4. Recover layer ordering from order eta^{-2} after subtracting known (-<x, G0>/d) Pi G0 term!
    G0_fn = build_pooled_G0_fn(attn, ffn)
    rec, B_af, diag_ord = recover_order_optimized(
        oracle, attn, ffn, cached_g1=None,
        project_tangent=True, W_eff_pinv=W_eff_pinv, G0_fn=G0_fn, seed=seed + 3,
    )
    if cfg.vocab_size > 0:
        rec.W_unemb = W_eff.copy()

    prep = None
    if polish:
        rec, prep = polish_model_gauss_newton(oracle, rec, seed=seed + 4)

    return rec, {"ord": diag_ord, "polish": prep}


# =============================================================================
# Extension 5B-i: Grouped-Query Attention (GQA) Auto-Grouping & Compression
# =============================================================================

def compress_recovered_gqa(
    model_mha: TransformerModelPy,
    H_kv_list: List[int],
) -> Tuple[TransformerModelPy, dict]:
    """Automatically discover GQA groups within each layer by clustering identical
    row spaces of W^{(V, h)} and W^{(K, h)}, then align all heads in each group to
    shared (W^{(K, g)}, W^{(V, g)})!
    """
    cfg = model_mha.config
    dh = cfg.d_head
    half = dh // 2
    new_layers: List[LayerWeights] = []
    group_info = []

    for l, lw in enumerate(model_mha.layers):
        hl = cfg.H[l]
        hkvl = H_kv_list[l]
        g_size = hl // hkvl
        if g_size == 1:
            new_layers.append(lw)
            group_info.append([[h] for h in range(hl)])
            continue

        # Compute orthonormal row-space projectors P_V[h] = V_h^T V_h for each head h
        projs = []
        for h in range(hl):
            _, _, Vt = np.linalg.svd(lw.WV[h], full_matrices=False)
            Q_row = Vt[:dh, :]  # [dh, d]
            projs.append(Q_row.T @ Q_row)

        # Pairwise subspace distance ||P_i - P_j||_F
        dist = np.zeros((hl, hl), dtype=np.float64)
        for i in range(hl):
            for j in range(hl):
                dist[i, j] = float(np.linalg.norm(projs[i] - projs[j], "fro"))

        # Greedy balanced clustering into hkvl groups of size g_size
        used = np.zeros(hl, dtype=bool)
        groups: List[List[int]] = []
        max_intra_dist = 0.0
        for h in range(hl):
            if used[h]:
                continue
            avail = [j for j in range(hl) if not used[j]]
            avail.sort(key=lambda j: dist[h, j])
            grp = avail[:g_size]
            for j in grp:
                used[j] = True
            max_intra_dist = max(max_intra_dist, max(dist[h, j] for j in grp))
            groups.append(grp)
        assert len(groups) == hkvl

        # Align every head in group g to representative head grp[0]'s (WK, WV)
        WQ_new = np.empty((hl, dh, cfg.d), dtype=np.float64)
        WO_new = np.empty((hl, cfg.d, dh), dtype=np.float64)
        WK_new = np.empty((hkvl, dh, cfg.d), dtype=np.float64)
        WV_new = np.empty((hkvl, dh, cfg.d), dtype=np.float64)

        out_h = 0
        for g_idx, grp in enumerate(groups):
            rep_h = grp[0]
            WK_shared = lw.WK[rep_h].copy()
            WV_shared = lw.WV[rep_h].copy()
            WK_new[g_idx] = WK_shared
            WV_new[g_idx] = WV_shared

            for h in grp:
                # Align WV[h] -> WV_shared via S_v @ WV[h] = WV_shared => WO[h] -> WO[h] @ S_v^{-1}
                S_v = WV_shared @ np.linalg.pinv(lw.WV[h])
                WO_new[out_h] = lw.WO[h] @ np.linalg.inv(S_v)

                # Align each 2D RoPE block r of WK[h] -> WK_shared via RoPE-commuting scaled rotation!
                WQ_h_al = np.empty((dh, cfg.d), dtype=np.float64)
                for r in range(half):
                    # Find C_k = [[a, -b], [b, a]] mapping WK[h, 2r:2r+2] -> WK_shared[2r:2r+2]
                    k0, k1 = lw.WK[h, 2 * r], lw.WK[h, 2 * r + 1]
                    t0, t1 = WK_shared[2 * r], WK_shared[2 * r + 1]
                    den = float(np.dot(k0, k0) + np.dot(k1, k1))
                    a = float(np.dot(k0, t0) + np.dot(k1, t1)) / max(den, 1e-30)
                    b = float(-np.dot(k1, t0) + np.dot(k0, t1)) / max(den, 1e-30)
                    C_k = np.array([[a, -b], [b, a]], dtype=np.float64)
                    # Since K -> C_k K, to preserve Q^T R^{-d} K we transform Q -> (C_k^T)^{-1} Q = (1/(a^2+b^2)) C_k Q!
                    r2 = a * a + b * b
                    WQ_h_al[2 * r : 2 * r + 2] = (C_k / max(r2, 1e-30)) @ lw.WQ[h, 2 * r : 2 * r + 2]
                WQ_new[out_h] = WQ_h_al
                out_h += 1

        new_layers.append(LayerWeights(
            WQ=WQ_new, WK=WK_new, WV=WV_new, WO=WO_new,
            Wgate=lw.Wgate.copy(), Wup=lw.Wup.copy(), Wdown=lw.Wdown.copy(),
        ))
        group_info.append({"groups": groups, "max_intra_subspace_dist": max_intra_dist})

    new_cfg = TransformerConfig(
        L=cfg.L, d=cfg.d, d_head=cfg.d_head,
        H=list(cfg.H), H_kv=list(H_kv_list), d_ffn=list(cfg.d_ffn),
        eps_norm=cfg.eps_norm, eps_final=cfg.eps_final,
        rope_theta=cfg.rope_theta.copy(),
        has_final_norm=cfg.has_final_norm, vocab_size=cfg.vocab_size,
        use_biases=cfg.use_biases, use_rmsnorm_gains=False,
        activation=cfg.activation,
    )
    return TransformerModelPy(config=new_cfg, layers=new_layers, W_unemb=model_mha.W_unemb), {"layers": group_info}


# =============================================================================
# Extension 5B-ii: Additive Biases Support (Q/K/V/O + Gate/Up/Down Biases)
# =============================================================================

def extract_biased_transformer(
    oracle: TransformerOracle,
    k: Optional[int] = None,
    polish: bool = True,
    seed: int = 100,
) -> Tuple[TransformerModelPy, dict]:
    """End-to-end extraction of a Transformer WITH additive biases on ALL projections
    (bQ, bK, bV, bO, bgate, bup, bdown)!

    Key algebraic facts:
      1) Attention OV (Section 5.1) differentiates w.r.t. earlier tokens -> all biases cancel identically!
      2) Attention QK (Eq. 35-36 + Lag-2): output diff cancels bV, bO; log-odds adds linear+const terms
         c_{1,x}^T x + c_{1,y}^T y + c_{1,0} (2d+1 unknowns) from which (bQ, bK) are recovered linearly!
      3) FFN cubic templates (g^{(j)})^3, (g^{(j)})^2 u^{(j)} are 100% invariant to (bgate, bup, bdown)!
         Fitting c_{a,j}^{(2)} = A_j phi''(alpha_j q_{aj} + b_{g,j}) across anchors recovers (alpha_j, b_{g,j})
         up to joint sign, and a single linear solve on G0(x) - M_OV_sum x resolves sign + (u_j, b_{u,j}, b_const)!
      4) Layer ordering from Delta G1 (causal difference cancels FFN->FFN even with biases!) +
         Gauss-Newton polishing pins all per-layer biases (bV, bO, bdown) to machine precision!
    """
    cfg = oracle.config
    d = cfg.d
    dh = cfg.d_head
    H = cfg.total_heads
    m = cfg.total_ffn
    rng = np.random.default_rng(seed)

    # --- 1. Attention OV (biases cancel identically in derivatives!) ---
    M_OV, WO, WV = recover_ov_optimized(oracle)
    M_OV_sum = np.sum(M_OV, axis=0)

    # --- 2. Attention Q/K + (bQ, bK) via augmented lag-1 & lag-2 log-odds ---
    D2 = (d * (d + 1)) // 2
    n_unk1 = d * d + D2 + 2 * d + 1
    n_pairs = n_unk1 + 3 * d
    X_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
    X_p = X_p / np.linalg.norm(X_p, axis=-1, keepdims=True) * np.sqrt(d)
    Y_p = rng.normal(0.0, 1.0, size=(n_pairs, d))
    Y_p = Y_p / np.linalg.norm(Y_p, axis=-1, keepdims=True) * np.sqrt(d)

    seq2 = np.stack([X_p, Y_p], axis=1)
    seq1 = Y_p[:, None, :]
    G0_2, G1_2, _ = oracle.eval_G0_G1(seq2, need_G1=True)
    G0_1, G1_1, _ = oracle.eval_G0_G1(seq1, need_G1=True)
    diff = G0_2[:, 1, :] - G0_1[:, 0, :]

    dx = X_p - Y_p
    M_OV_dx = np.einsum("hij,pj->pih", M_OV, dx)
    probs = np.empty((n_pairs, H), dtype=np.float64)
    for p in range(n_pairs):
        ph, _, _, _ = np.linalg.lstsq(M_OV_dx[p], diff[p], rcond=None)
        probs[p] = np.clip(ph, 1e-15, 1.0 - 1e-15)

    tri_i, tri_j = np.triu_indices(d)
    sym_mult = np.where(tri_i == tri_j, -1.0, -2.0)
    A1 = np.empty((n_pairs, n_unk1), dtype=np.float64)
    A1[:, : d * d] = (Y_p[:, :, None] * X_p[:, None, :]).reshape(n_pairs, d * d)
    A1[:, d * d : d * d + D2] = sym_mult[None, :] * Y_p[:, tri_i] * Y_p[:, tri_j]
    A1[:, d * d + D2 : d * d + D2 + d] = X_p
    A1[:, d * d + D2 + d : d * d + D2 + 2 * d] = Y_p
    A1[:, -1] = 1.0
    sol1, _, _, _ = np.linalg.lstsq(A1, np.log(probs / (1.0 - probs)), rcond=None)

    M1_all = np.empty((H, d, d), dtype=np.float64)
    M0_sym_all = np.empty((H, d, d), dtype=np.float64)
    c1x_all = np.empty((H, d), dtype=np.float64)
    c1y_all = np.empty((H, d), dtype=np.float64)
    c10_all = np.empty(H, dtype=np.float64)
    for h in range(H):
        M1_all[h] = sol1[: d * d, h].reshape(d, d)
        ms = np.zeros((d, d), dtype=np.float64)
        ms[tri_i, tri_j] = sol1[d * d : d * d + D2, h]
        ms[tri_j, tri_i] = ms[tri_i, tri_j]
        M0_sym_all[h] = ms
        c1x_all[h] = sol1[d * d + D2 : d * d + D2 + d, h]
        c1y_all[h] = sol1[d * d + D2 + d : d * d + D2 + 2 * d, h]
        c10_all[h] = sol1[-1, h]

    # Lag-2 [x, y, y] -> M2 + c2x, c2y, c20!
    n_m2 = min(n_pairs, d * d + 2 * d + 10)
    X_2, Y_2 = X_p[:n_m2], Y_p[:n_m2]
    seq3 = np.stack([X_2, Y_2, Y_2], axis=1)
    G0_3 = oracle.eval_G0(seq3)[:, 2, :]
    diff3 = G0_3 - G0_1[:n_m2, 0, :]
    probs2 = np.empty((n_m2, H), dtype=np.float64)
    for p in range(n_m2):
        ph, _, _, _ = np.linalg.lstsq(M_OV_dx[p], diff3[p], rcond=None)
        probs2[p] = np.clip(ph, 1e-15, 1.0 - 1e-15)

    # Note: score(y, y; lag 1) - score(y, y; lag 0) is ALREADY KNOWN from sol1!
    # Specifically: s_1(y, y) - s_0(y, y) = y^T (M1 - M0_sym) y + (c1x + c1y)^T y + c10!
    # Therefore: log(p2 / (1-p2)) = s_2(y, x) - s_0(y, y) - log(1 + exp(s_1(y, y) - s_0(y, y)))!
    # Wait: s_2(y, x) - s_0(y, y) = y^T M2 x - y^T M0_sym y + c2x^T x + c2y^T y + c20!
    ds10_yy = (
        np.einsum("pi,hij,pj->ph", Y_2, M1_all - M0_sym_all, Y_2)
        + np.einsum("pi,hi->ph", Y_2, c1x_all + c1y_all)
        + c10_all[None, :]
    )
    log_1_plus_e = np.logaddexp(0.0, ds10_yy)
    # Add back known y^T M0_sym y to isolate y^T M2 x + c2x^T x + c2y^T y + c20!
    y_M0_y = np.einsum("pi,hij,pj->ph", Y_2, M0_sym_all, Y_2)
    rhs2 = np.log(probs2 / (1.0 - probs2)) + log_1_plus_e + y_M0_y

    A2 = np.empty((n_m2, d * d + 2 * d + 1), dtype=np.float64)
    A2[:, : d * d] = (Y_2[:, :, None] * X_2[:, None, :]).reshape(n_m2, d * d)
    A2[:, d * d : d * d + d] = X_2
    A2[:, d * d + d : d * d + 2 * d] = Y_2
    A2[:, -1] = 1.0
    sol2, _, _, _ = np.linalg.lstsq(A2, rhs2, rcond=None)

    R_inv = build_rope_matrix(cfg.rope_theta, step=-1)
    R_inv2 = build_rope_matrix(cfg.rope_theta, step=-2)
    inv_sqrt_dh = 1.0 / np.sqrt(dh)

    WQ = np.empty((H, dh, d), dtype=np.float64)
    WK = np.empty((H, dh, d), dtype=np.float64)
    bQ = np.empty((H, dh), dtype=np.float64)
    bK = np.empty((H, dh), dtype=np.float64)
    for h in range(H):
        M1 = M1_all[h]
        M2 = sol2[: d * d, h].reshape(d, d)
        U, s, Vt = np.linalg.svd(M1, full_matrices=False)
        sr = np.sqrt(np.maximum(s[:dh], 1e-30))
        L_Q = U[:, :dh] * sr[None, :]
        L_K = sr[:, None] * Vt[:dh, :]
        T = ((U[:, :dh].T @ M2 @ Vt[:dh, :].T) / sr[:, None]) / sr[None, :]
        WQ[h], WK[h], _ = _factor_T_eigendecomp(T, L_Q, L_K, cfg.rope_theta)

        # Recover bQ from c1x = (WK^T R bQ) / sqrt(dh)  (since (R^{-1})^T = R!)
        # Verify: bQ^T R^{-1} WK x / sqrt(dh) = x^T (WK^T R bQ / sqrt(dh)) => c1x = (WK^T R / sqrt(dh)) bQ!
        bQ_h, _, _, _ = np.linalg.lstsq((WK[h].T @ R_inv.T) * inv_sqrt_dh, c1x_all[h], rcond=None)
        bQ[h] = bQ_h
        # Recover bK from c1y = WQ^T (R^{-1} - I) bK / sqrt(dh) - WK^T bQ / sqrt(dh)
        rhs_bk = c1y_all[h] + (WK[h].T @ bQ_h) * inv_sqrt_dh
        bK_h, _, _, _ = np.linalg.lstsq((WQ[h].T @ (R_inv - np.eye(dh))) * inv_sqrt_dh, rhs_bk, rcond=None)
        bK[h] = bK_h

    # --- 3. FFN Recovery with Gate/Up/Down Biases ---
    from ..baseline.poly_utils import min_admissible_k_cubic, overlapping_coord_sets
    if k is None:
        k = min_admissible_k_cubic(m, d)
    coord_sets = overlapping_coord_sets(d, k)
    q_c = 12 if oracle.prec_mode == 0 else 8
    r_c = 0.45 if oracle.prec_mode == 0 else 0.05

    set_results = []
    for cs in coord_sets:
        res = _solve_local_quartic_opt(oracle, cs, m, q_c, r_c, rng, oversample_anc=6)
        set_results.append((cs, res))

    cs0, (g0_orig, plane0_orig, Q0_loc, cubics0, space3, anchors0, _, _, _) = set_results[0]
    pos_in_0 = {c: i for i, c in enumerate(cs0)}
    a_full = np.zeros((m, d), dtype=np.float64)
    a_full[:, cs0] = g0_orig
    b_raw_full = np.zeros((m, d), dtype=np.float64)
    b_raw_full[:, cs0] = plane0_orig[:, 1, :]

    for cs, (g_s, plane_s, _, _, _, _, _, _, _) in set_results[1:]:
        shared = [c for c in cs if c in pos_in_0]
        idxs = [cs.index(c) for c in shared]
        from ..baseline.ffn import _projective_distance
        cost = np.array([[_projective_distance(a_full[j0, shared], g_s[js, idxs]) for js in range(m)] for j0 in range(m)])
        _, perm = linear_sum_assignment(cost)
        new_coords = [c for c in cs if c not in pos_in_0]
        new_idxs = [cs.index(c) for c in new_coords]
        for j0 in range(m):
            js = perm[j0]
            u0, us = a_full[j0, shared], g_s[js, idxs]
            scale_g = float(np.dot(u0, us) / max(np.dot(us, us), 1e-30))
            a_full[j0, new_coords] = scale_g * g_s[js, new_idxs]
            P_sh = plane_s[js][:, idxs].T
            coef, _, _, _ = np.linalg.lstsq(P_sh, b_raw_full[j0, shared], rcond=None)
            b_vec_s = coef[0] * plane_s[js, 0, :] + coef[1] * plane_s[js, 1, :]
            b_raw_full[j0, new_coords] = b_vec_s[new_idxs]
        for c in new_coords:
            pos_in_0[c] = -1

    a_full /= np.linalg.norm(a_full, axis=-1, keepdims=True)
    b_full = np.empty_like(a_full)
    for j in range(m):
        bj = b_raw_full[j] - np.dot(b_raw_full[j], a_full[j]) * a_full[j]
        bj /= max(np.linalg.norm(bj), 1e-30)
        b_full[j] = bj

    a0_loc = a_full[:, cs0] @ Q0_loc
    b0_loc = b_full[:, cs0] @ Q0_loc
    d_hat, _, c_a2b = _recover_down_directions_from_cubics(cubics0, a0_loc, b0_loc, space3, d, orth_bases=None)

    # Fit 1D shifted even curve c_a2b[a, j] = A_j * phi''(alpha_j * q_{aj} + b_{g, j}) (with alpha_j > 0)
    # -> recovers (alpha_j, b_{g, j}) up to joint sign flip +/- (alpha_j, b_{g, j})!
    q_mat = anchors0 @ a_full.T  # [n_anc0, m]
    alpha_cand = np.empty(m, dtype=np.float64)
    bg_cand = np.empty(m, dtype=np.float64)
    a_grid = np.geomspace(0.08, 4.0, 60)
    bg_grid = np.linspace(-1.5, 1.5, 61)
    AG, BG = np.meshgrid(a_grid, bg_grid, indexing="ij")
    af = AG.ravel()
    bf = BG.ravel()
    for j in range(m):
        qj = q_mat[:, j]
        yj = c_a2b[:, j]
        P_ab = silu_d2(af[:, None] * qj[None, :] + bf[:, None])
        A_opt = (P_ab @ yj) / (np.sum(P_ab * P_ab, axis=1) + 1e-30)
        errs = np.sum((A_opt[:, None] * P_ab - yj[None, :]) ** 2, axis=1)
        ib = int(np.argmin(errs))
        al, bg, Aj = float(af[ib]), float(bf[ib]), float(A_opt[ib])
        # Polish (al, bg, Aj) by damped Gauss-Newton
        from .ffn_opt import silu_d3
        cur_l = float(np.sum((yj - Aj * silu_d2(al * qj + bg)) ** 2))
        lam_f = 1e-6
        for _ in range(20):
            z = al * qj + bg
            d2, d3 = silu_d2(z), silu_d3(z)
            res = yj - Aj * d2
            J = np.column_stack([Aj * d3 * qj, Aj * d3, d2])
            step = np.linalg.solve(J.T @ J + lam_f * np.eye(3), J.T @ res)
            al_n, bg_n, Aj_n = al + np.clip(step[0], -0.3, 0.3), bg + np.clip(step[1], -0.3, 0.3), Aj + step[2]
            l_n = float(np.sum((yj - Aj_n * silu_d2(al_n * qj + bg_n)) ** 2))
            if l_n < cur_l:
                al, bg, Aj, cur_l = al_n, bg_n, Aj_n, l_n
                lam_f = max(lam_f * 0.3, 1e-12)
                if np.linalg.norm(step) < 1e-13:
                    break
            else:
                lam_f *= 5.0
                if lam_f > 1e6:
                    break
        alpha_cand[j], bg_cand[j] = al, bg

    # Single linear solve on G0(x) - M_OV_sum @ x including BOTH signs +(al, bg) and -(al, bg)
    # (6 linear params per neuron + d const bias -> 6m + d unknowns): true sign gets full weight, wrong gets ~0!
    n_fit = int(np.ceil(1.5 * (6 * m + d) / d)) + 8
    X_f = rng.normal(0.0, 1.0, size=(n_fit, d))
    X_f = X_f / np.linalg.norm(X_f, axis=-1, keepdims=True) * np.sqrt(d)
    G0_f = oracle.eval_G0(X_f[:, None, :])[:, 0, :]
    rhs_f = (G0_f - X_f @ M_OV_sum.T).reshape(-1)

    ax_f = X_f @ a_full.T  # [n_fit, m]
    bx_f = X_f @ b_full.T  # [n_fit, m]
    z_pos = ax_f * alpha_cand[None, :] + bg_cand[None, :]
    phi_p = silu(z_pos)
    phi_m = silu(-z_pos)

    A_fit = np.zeros((n_fit * d, 6 * m + d), dtype=np.float64)
    for j in range(m):
        dj = d_hat[:, j][None, :]
        feats = [
            phi_p[:, j] * ax_f[:, j], phi_p[:, j] * bx_f[:, j], phi_p[:, j],
            phi_m[:, j] * ax_f[:, j], phi_m[:, j] * bx_f[:, j], phi_m[:, j],
        ]
        for fi, fv in enumerate(feats):
            A_fit[:, 6 * j + fi] = (fv[:, None] * dj).reshape(-1)
    # Global constant bias vector b_const in R^d
    for out_i in range(d):
        A_fit[np.arange(n_fit) * d + out_i, 6 * m + out_i] = 1.0

    sol_f, _, _, _ = np.linalg.lstsq(A_fit, rhs_f, rcond=None)
    b_const_tot = sol_f[6 * m :]

    Wgate = np.empty((m, d), dtype=np.float64)
    Wup = np.empty((m, d), dtype=np.float64)
    bgate = np.empty(m, dtype=np.float64)
    bup = np.empty(m, dtype=np.float64)
    for j in range(m):
        c_p = sol_f[6 * j : 6 * j + 3]
        c_m = sol_f[6 * j + 3 : 6 * j + 6]
        if np.linalg.norm(c_p) >= np.linalg.norm(c_m):
            Wgate[j] = alpha_cand[j] * a_full[j]
            bgate[j] = bg_cand[j]
            Wup[j] = c_p[0] * a_full[j] + c_p[1] * b_full[j]
            bup[j] = c_p[2]
        else:
            Wgate[j] = -alpha_cand[j] * a_full[j]
            bgate[j] = -bg_cand[j]
            Wup[j] = c_m[0] * a_full[j] + c_m[1] * b_full[j]
            bup[j] = c_m[2]

    # --- 4. Layer Ordering from Causal Difference Delta G1(x, y) = G1([x,y])_last - G1([y]) ---
    # Even with additive biases, causal difference cancels ALL m(m-1) FFN->FFN terms identically!
    # Unknowns are H*(H-1) Attn->Attn + H*m cross (via b_{jh} = 1 - b_{hj}) = H*(H + m - 1)!
    # We reuse G1_2, G1_1 already measured above (ZERO extra queries!)
    n_ord = min(n_pairs, int(np.ceil(1.3 * H * (H + m - 1) / d)) + 8)
    dG1_obs = G1_2[:n_ord, 1, :] - G1_1[:n_ord, 0, :]  # [n_ord, d]

    # Compute exact biased component updates & directional derivatives for Attn->Attn, Attn->FFN, FFN->Attn
    from ..baseline.ordering import _d_rmsnorm0, _silu_and_deriv
    P_b = H * (H - 1) + H * m
    AtA = np.zeros((P_b, P_b), dtype=np.float64)
    Atb = np.zeros(P_b, dtype=np.float64)

    def _attn_update_biased(X_s, h):
        n_s = X_s.shape[0]
        X0 = rmsnorm(X_s, eps=0.0)
        Q = X0 @ WQ[h].T + bQ[h][None, :]
        K = X0 @ WK[h].T + bK[h][None, :]
        V = X0 @ WV[h].T  # bV cancels in difference; initialize bV=0 for ordering
        pos = np.arange(1, n_s + 1, dtype=np.float64)[:, None]
        ang = pos * cfg.rope_theta[None, :]
        rc, rs = np.cos(ang), np.sin(ang)
        Qr = np.empty_like(Q); Qr[:, 0::2] = rc*Q[:,0::2] - rs*Q[:,1::2]; Qr[:, 1::2] = rs*Q[:,0::2] + rc*Q[:,1::2]
        Kr = np.empty_like(K); Kr[:, 0::2] = rc*K[:,0::2] - rs*K[:,1::2]; Kr[:, 1::2] = rs*K[:,0::2] + rc*K[:,1::2]
        S = (Qr @ Kr.T) * inv_sqrt_dh + np.triu(np.full((n_s, n_s), -np.inf), k=1)
        S -= np.max(S, axis=-1, keepdims=True)
        P = np.exp(S); P /= np.sum(P, axis=-1, keepdims=True)
        return (P @ V) @ WO[h].T

    def _d_attn_biased(X_s, V_dir, h):
        n_s = X_s.shape[0]
        X0 = rmsnorm(X_s, eps=0.0)
        dX0 = _d_rmsnorm0(X_s, V_dir)
        Q = X0 @ WQ[h].T + bQ[h][None, :]
        K = X0 @ WK[h].T + bK[h][None, :]
        V = X0 @ WV[h].T
        dQ, dK, dV = dX0 @ WQ[h].T, dX0 @ WK[h].T, dX0 @ WV[h].T
        pos = np.arange(1, n_s + 1, dtype=np.float64)[:, None]
        ang = pos * cfg.rope_theta[None, :]
        rc, rs = np.cos(ang), np.sin(ang)
        def _rot(A):
            Ar = np.empty_like(A)
            Ar[:, 0::2] = rc*A[:,0::2] - rs*A[:,1::2]; Ar[:, 1::2] = rs*A[:,0::2] + rc*A[:,1::2]
            return Ar
        Qr, Kr, dQr, dKr = _rot(Q), _rot(K), _rot(dQ), _rot(dK)
        S = (Qr @ Kr.T) * inv_sqrt_dh + np.triu(np.full((n_s, n_s), -np.inf), k=1)
        S -= np.max(S, axis=-1, keepdims=True)
        P = np.exp(S); P /= np.sum(P, axis=-1, keepdims=True)
        dS = np.tril((dQr @ Kr.T + Qr @ dKr.T) * inv_sqrt_dh)
        dP = P * (dS - np.sum(P * dS, axis=-1, keepdims=True))
        return (dP @ V + P @ dV) @ WO[h].T

    # Note: unknown per-layer constant biases (bV, bO, bdown) also perturb downstream layers in G1!
    # Notice: for any fixed constant bias vector c_h (from earlier layers entering head h or FFN j),
    # in Delta G1([x, y])_last - G1([y]), any constant c entering FFN j cancels completely (position-wise!),
    # while a constant vector c_h entering head h adds a linear term DPsi^{(h)}[c_h, c_h]_last - DPsi^{(h)}[c_h]!
    # That's ONLY d extra unknowns per head (H*d unknowns total!), absorbed directly into the same linear solve!
    P_tot = P_b + H * d
    AtA = np.zeros((P_tot, P_tot), dtype=np.float64)
    Atb = np.zeros(P_tot, dtype=np.float64)
    I_d = np.eye(d, dtype=np.float64)

    for p in range(n_ord):
        X2 = seq2[p]
        X1 = seq1[p]
        psi2_h = np.array([_attn_update_biased(X2, h) for h in range(H)])
        psi1_h = np.array([_attn_update_biased(X1, h) for h in range(H)])
        X2_0 = rmsnorm(X2, eps=0.0)
        X1_0 = rmsnorm(X1, eps=0.0)
        act2 = silu(X2_0 @ Wgate.T + bgate[None, :]) * (X2_0 @ Wup.T + bup[None, :])
        act1 = silu(X1_0 @ Wgate.T + bgate[None, :]) * (X1_0 @ Wup.T + bup[None, :])
        psi2_f = act2.T[:, :, None] * d_hat.T[:, None, :]
        psi1_f = act1.T[:, :, None] * d_hat.T[:, None, :]

        A_p = np.zeros((d, P_tot), dtype=np.float64)
        rhs_p = dG1_obs[p].copy()

        # 1) Attn -> Attn: H*(H-1) columns
        col = 0
        for h1 in range(H):
            for h2 in range(H):
                if h1 == h2:
                    continue
                u = _d_attn_biased(X2, psi2_h[h1], h2)[1] - _d_attn_biased(X1, psi1_h[h1], h2)[0]
                A_p[:, col] = u
                col += 1

        # 2) Attn <-> FFN: H*m columns via b_{jh} = 1 - b_{hj}
        phi2_y, dphi2_y = _silu_and_deriv(X2_0[1] @ Wgate.T + bgate)
        up2_y = X2_0[1] @ Wup.T + bup
        for h in range(H):
            dv_h = psi2_h[h, 1] - psi1_h[h, 0]
            dv_perp = _d_rmsnorm0(X2[1], dv_h)
            dg_h = Wgate @ dv_perp
            du_h = Wup @ dv_perp
            dact_hj = dphi2_y * dg_h * up2_y + phi2_y * du_h  # [m]
            for j in range(m):
                u_hj = dact_hj[j] * d_hat[:, j]
                u_jh = _d_attn_biased(X2, psi2_f[j], h)[1] - _d_attn_biased(X1, psi1_f[j], h)[0]
                A_p[:, col] = u_hj - u_jh
                rhs_p -= u_jh
                col += 1

        # 3) Absorbed cumulative constant bias vector c_h entering head h: H*d columns
        for h in range(H):
            for ci in range(d):
                v2_c = np.vstack([I_d[ci], I_d[ci]])
                v1_c = I_d[ci : ci + 1]
                A_p[:, col] = _d_attn_biased(X2, v2_c, h)[1] - _d_attn_biased(X1, v1_c, h)[0]
                col += 1

        AtA += A_p.T @ A_p
        Atb += A_p.T @ rhs_p

    sol_ord = np.linalg.solve(AtA + 1e-11 * np.eye(P_tot), Atb)
    B_af = sol_ord[H * (H - 1) : H * (H - 1) + H * m].reshape(H, m)
    bin_dev = float(np.max(np.minimum(np.abs(B_af), np.abs(B_af - 1.0))))

    # Assemble biased layers (initialize bV=0, bO=0, bdown=b_const_tot/L -> Gauss-Newton pins exact per-layer biases!)
    B_bin = (B_af > 0.5).astype(np.int32)
    head_order = np.argsort(-np.sum(B_bin, axis=1))
    ffn_order = np.argsort(np.sum(B_bin, axis=0))
    layers = []
    hp = fp = 0
    for l in range(cfg.L):
        hl, df = cfg.H[l], cfg.d_ffn[l]
        hi = head_order[hp : hp + hl]; hp += hl
        fi = ffn_order[fp : fp + df]; fp += df
        layers.append(LayerWeights(
            WQ=WQ[hi].copy(), WK=WK[hi].copy(), WV=WV[hi].copy(), WO=WO[hi].copy(),
            Wgate=Wgate[fi].copy(), Wup=Wup[fi].copy(), Wdown=d_hat[:, fi].copy(),
            bQ=bQ[hi].copy(), bK=bK[hi].copy(),
            bV=np.zeros((hl, dh), dtype=np.float64),
            bO=np.zeros(d, dtype=np.float64),
            bgate=bgate[fi].copy(), bup=bup[fi].copy(),
            bdown=(b_const_tot / cfg.L).copy(),
        ))
    rec_cfg = TransformerConfig(
        L=cfg.L, d=d, d_head=dh, H=list(cfg.H), H_kv=list(cfg.H), d_ffn=list(cfg.d_ffn),
        eps_norm=cfg.eps_norm, eps_final=cfg.eps_final, rope_theta=cfg.rope_theta.copy(),
        use_biases=True, use_rmsnorm_gains=False,
    )
    rec = TransformerModelPy(config=rec_cfg, layers=layers)

    prep = None
    if polish:
        rec, prep = polish_model_gauss_newton(oracle, rec, max_iters=2400, cg_max_iters=140, seed=seed + 4)

    return rec, {"bin_dev": bin_dev, "polish": prep}
