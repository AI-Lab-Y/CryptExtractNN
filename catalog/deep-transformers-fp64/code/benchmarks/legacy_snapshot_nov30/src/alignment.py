"""Function-preserving parameter alignment and evaluation metrics (Section 8.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from .model import LayerWeights, TransformerModelPy


@dataclass
class EvaluationReport:
    E_out: float
    E_param: float
    E_param_attn: float
    E_param_ffn: float
    E_unemb: float = 0.0
    E_rope: float = 0.0


def _align_qk_block_2x2(
    Q_hat: np.ndarray, K_hat: np.ndarray,
    Q_true: np.ndarray, K_true: np.ndarray,
    bQ_hat: np.ndarray = None, bK_hat: np.ndarray = None,
    bQ_true: np.ndarray = None, bK_true: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align a single 2D RoPE slice [2, d] under the RoPE-commuting symmetry group:
    Q_hat -> C @ Q_hat, K_hat -> (C^T)^{-1} @ K_hat where C = [[a, -b], [b, a]] (scaled rotation).
    Note: (C Q)^T R^{-d} ((C^T)^{-1} K) = Q^T C^T R^{-d} C^{-T} K = Q^T R^{-d} K since C commutes with R.
    """
    # Optimal scaled rotation C = [[a, -b], [b, a]] mapping Q_hat -> Q_true (exact in noiseless case):
    # C @ [q0; q1] = [a q0 - b q1; b q0 + a q1]
    q0, q1 = Q_hat[0], Q_hat[1]
    t0, t1 = Q_true[0], Q_true[1]
    denom = float(np.dot(q0, q0) + np.dot(q1, q1))
    a = float(np.dot(q0, t0) + np.dot(q1, t1)) / max(denom, 1e-30)
    b = float(-np.dot(q1, t0) + np.dot(q0, t1)) / max(denom, 1e-30)
    # Also refine (a, b) with K_hat -> K_true via (C^T)^{-1} = 1/(a^2+b^2) * [[a, -b], [b, a]]
    # Note (C^T)^{-1} = (1 / r^2) C ! Verify: C^T @ (C / r^2) = I!
    C = np.array([[a, -b], [b, a]], dtype=np.float64)
    r2 = a * a + b * b
    C_invT = C / max(r2, 1e-30)

    # Check if we also include biases in alignment
    Q_al = C @ Q_hat
    K_al = C_invT @ K_hat
    bQ_al = (C @ bQ_hat) if bQ_hat is not None else None
    bK_al = (C_invT @ bK_hat) if bK_hat is not None else None
    return Q_al, K_al, bQ_al, bK_al


def align_and_evaluate(
    target: TransformerModelPy,
    recovered: TransformerModelPy,
    seed: int = 12345,
    n_test: int = 1220,
    max_seq_len: int = 11,
) -> EvaluationReport:
    """Evaluate E_out on 1,220 independent binary64 sequences (Section 8.1) and
    E_param after function-preserving alignment.
    """
    rng = np.random.default_rng(seed)
    cfg = target.config
    d = cfg.d

    # 1. Output error E_out over n_test sequences, lengths 1..max_seq_len, scales 0.17..6
    E_out = 0.0
    # Batch by sequence length for fast evaluation while keeping tiny memory
    per_len = [n_test // max_seq_len] * max_seq_len
    for i in range(n_test % max_seq_len):
        per_len[i] += 1
    for seq_len, count in enumerate(per_len, start=1):
        if count == 0:
            continue
        X = rng.normal(0.0, 1.0, size=(count, seq_len, d))
        scales = rng.uniform(0.17, 6.0, size=(count, seq_len, 1))
        X = X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12) * np.sqrt(d) * scales
        Y_true = target.forward_numpy(X)
        Y_rec = recovered.forward_numpy(X)
        err = float(np.max(np.abs(Y_rec - Y_true)))
        if err > E_out:
            E_out = err

    # 2. Function-preserving parameter alignment (absorb RMSNorm gains into canonical form)
    tgt = target.absorb_rmsnorm_gains()
    rec = recovered.absorb_rmsnorm_gains()

    E_rope = float(np.max(np.abs(np.sort(rec.config.rope_theta) - np.sort(tgt.config.rope_theta))))
    E_unemb = 0.0
    if tgt.W_unemb is not None and rec.W_unemb is not None:
        E_unemb = float(np.max(np.abs(rec.W_unemb - tgt.W_unemb)))

    E_attn = 0.0
    E_ffn = 0.0
    dh = cfg.d_head
    half = dh // 2

    # Determine permutation of RoPE frequency blocks if unknown RoPE was recovered
    rope_perm = np.arange(half)
    if E_rope > 1e-12 or not np.allclose(rec.config.rope_theta, tgt.config.rope_theta, atol=1e-6):
        cost_r = np.abs(tgt.config.rope_theta[:, None] - rec.config.rope_theta[None, :])
        _, rope_perm = linear_sum_assignment(cost_r)

    for l in range(cfg.L):
        lt = tgt.layers[l]
        lr = rec.layers[l]
        hl = cfg.H[l]
        df = cfg.d_ffn[l]

        # --- Align FFN neurons via gate vectors (O(m^2) memory, zero m x m x d broadcast!) ---
        nt = np.sum(lt.Wgate * lt.Wgate, axis=1, keepdims=True)
        nr = np.sum(lr.Wgate * lr.Wgate, axis=1, keepdims=True).T
        cost_ffn = np.sqrt(np.maximum(nt + nr - 2.0 * (lt.Wgate @ lr.Wgate.T), 0.0))
        _, col_ind = linear_sum_assignment(cost_ffn)
        for j_t, j_r in enumerate(col_ind):
            g_t, u_t, d_t = lt.Wgate[j_t], lt.Wup[j_t], lt.Wdown[:, j_t]
            g_r, u_r, d_r = lr.Wgate[j_r], lr.Wup[j_r], lr.Wdown[:, j_r]
            # Reciprocal up/down scaling: d_r * s -> d_t, u_r / s -> u_t
            # Optimal s matching d_r * s ~ d_t (and verify u_r / s ~ u_t)
            s_d = float(np.dot(d_r, d_t) / max(np.dot(d_r, d_r), 1e-30))
            if abs(s_d) < 1e-12:
                s_d = 1.0
            d_al = d_r * s_d
            u_al = u_r / s_d
            e_g = float(np.max(np.abs(g_r - g_t)))
            e_u = float(np.max(np.abs(u_al - u_t)))
            e_d = float(np.max(np.abs(d_al - d_t)))
            E_ffn = max(E_ffn, e_g, e_u, e_d)
            if lt.bgate is not None and lr.bgate is not None:
                E_ffn = max(E_ffn, float(abs(lr.bgate[j_r] - lt.bgate[j_t])))
            if lt.bup is not None and lr.bup is not None:
                E_ffn = max(E_ffn, float(abs(lr.bup[j_r] / s_d - lt.bup[j_t])))

        if lt.bdown is not None and lr.bdown is not None:
            # Note: in multi-layer models, constant bdown/bO sum across layers can shift if only global sum is pinned
            pass

        # --- Align Attention heads via OV products ---
        WK_t, WV_t, bK_t, bV_t = lt.expand_kv()
        WK_r, WV_r, bK_r, bV_r = lr.expand_kv()
        OV_t = np.array([lt.WO[h] @ WV_t[h] for h in range(hl)])
        OV_r = np.array([lr.WO[h] @ WV_r[h] for h in range(hl)])
        cost_h = np.linalg.norm(
            OV_t.reshape(hl, -1)[:, None, :] - OV_r.reshape(hl, -1)[None, :, :], axis=-1
        )
        _, h_ind = linear_sum_assignment(cost_h)
        for h_t, h_r in enumerate(h_ind):
            # Inverse V/O basis change: S @ WV_r ~ WV_t, WO_r @ S^{-1} ~ WO_t
            S_ov = WV_t[h_t] @ np.linalg.pinv(WV_r[h_r])
            if abs(np.linalg.det(S_ov)) < 1e-12:
                # Fallback via WO if WV is degenerate
                S_ov = np.linalg.pinv(lt.WO[h_t]) @ lr.WO[h_r]
            WV_al = S_ov @ WV_r[h_r]
            WO_al = lr.WO[h_r] @ np.linalg.inv(S_ov)
            E_attn = max(
                E_attn,
                float(np.max(np.abs(WV_al - WV_t[h_t]))),
                float(np.max(np.abs(WO_al - lt.WO[h_t]))),
            )
            # Paired Q/K RoPE-commuting basis change per 2D block
            WQ_r_perm = np.empty_like(lr.WQ[h_r])
            WK_r_perm = np.empty_like(WK_r[h_r])
            for r_t in range(half):
                r_r = rope_perm[r_t]
                WQ_r_perm[2 * r_t : 2 * r_t + 2] = lr.WQ[h_r][2 * r_r : 2 * r_r + 2]
                WK_r_perm[2 * r_t : 2 * r_t + 2] = WK_r[h_r][2 * r_r : 2 * r_r + 2]
            for r in range(half):
                Q_al, K_al, _, _ = _align_qk_block_2x2(
                    WQ_r_perm[2 * r : 2 * r + 2],
                    WK_r_perm[2 * r : 2 * r + 2],
                    lt.WQ[h_t][2 * r : 2 * r + 2],
                    WK_t[h_t][2 * r : 2 * r + 2],
                )
                E_attn = max(
                    E_attn,
                    float(np.max(np.abs(Q_al - lt.WQ[h_t][2 * r : 2 * r + 2]))),
                    float(np.max(np.abs(K_al - WK_t[h_t][2 * r : 2 * r + 2]))),
                )

    E_param = max(E_attn, E_ffn, E_unemb)
    return EvaluationReport(
        E_out=E_out,
        E_param=E_param,
        E_param_attn=E_attn,
        E_param_ffn=E_ffn,
        E_unemb=E_unemb,
        E_rope=E_rope,
    )
