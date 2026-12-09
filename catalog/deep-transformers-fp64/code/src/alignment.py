"""Function-preserving parameter alignment, rigorous held-out evaluation (Section 8.1),
and independent layer-agnostic global topology verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from .model import LayerWeights, TransformerConfig, TransformerModelPy


@dataclass
class EvaluationReport:
    E_out: float
    E_param: float
    E_param_attn: float
    E_param_ffn: float
    E_unemb: float = 0.0
    E_rope: float = 0.0
    E_final_norm: float = 0.0
    E_out_med: float = 0.0
    E_out_p99: float = 0.0
    n_test: int = 0
    E_out_by_len: Dict[int, float] = field(default_factory=dict)
    E_out_by_scale_bin: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class TopologyReport:
    topology_exact: bool
    wrong_head_layers: int
    wrong_ffn_layers: int
    wrong_B_bits: int
    total_B_bits: int
    bin_dev: float
    max_head_match_err: float
    max_ffn_match_err: float
    min_head_margin: float
    min_ffn_margin: float
    ambiguous: bool
    head_ties: int = 0
    ffn_ties: int = 0


def _assert_finite_array(name: str, arr: Optional[np.ndarray]) -> None:
    if arr is not None and not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in {name}")


def _validate_model_compatibility(target: TransformerModelPy, recovered: TransformerModelPy) -> None:
    tc, rc = target.config, recovered.config
    if (
        tc.L != rc.L
        or tc.d != rc.d
        or tc.d_head != rc.d_head
        or list(tc.H) != list(rc.H)
        or list(tc.H_kv) != list(rc.H_kv)
        or list(tc.d_ffn) != list(rc.d_ffn)
        or bool(tc.has_final_norm) != bool(rc.has_final_norm)
        or int(tc.vocab_size) != int(rc.vocab_size)
        or tc.activation != rc.activation
    ):
        raise ValueError(
            f"Incompatible model configs: target=(L={tc.L},d={tc.d},H={tc.H},H_kv={tc.H_kv},dh={tc.d_head},"
            f"dffn={tc.d_ffn},fn={tc.has_final_norm},V={tc.vocab_size},act={tc.activation}) vs "
            f"recovered=(L={rc.L},d={rc.d},H={rc.H},H_kv={rc.H_kv},dh={rc.d_head},"
            f"dffn={rc.d_ffn},fn={rc.has_final_norm},V={rc.vocab_size},act={rc.activation})"
        )
    if len(target.layers) != tc.L or len(recovered.layers) != rc.L:
        raise ValueError("Layer list length does not match config.L")
    if (target.W_unemb is None) != (recovered.W_unemb is None):
        raise ValueError("Mismatch in presence of W_unemb between target and recovered models")
    if target.W_unemb is not None and target.W_unemb.shape != recovered.W_unemb.shape:
        raise ValueError(f"W_unemb shape mismatch: {target.W_unemb.shape} vs {recovered.W_unemb.shape}")

    _assert_finite_array("target.rope_theta", tc.rope_theta)
    _assert_finite_array("recovered.rope_theta", rc.rope_theta)
    _assert_finite_array("target.gamma_final", target.gamma_final)
    _assert_finite_array("recovered.gamma_final", recovered.gamma_final)
    _assert_finite_array("target.W_unemb", target.W_unemb)
    _assert_finite_array("recovered.W_unemb", recovered.W_unemb)

    for l in range(tc.L):
        lt, lr = target.layers[l], recovered.layers[l]
        if (
            lt.WQ.shape != lr.WQ.shape
            or lt.WK.shape != lr.WK.shape
            or lt.WV.shape != lr.WV.shape
            or lt.WO.shape != lr.WO.shape
        ):
            raise ValueError(f"Layer {l} attention Q/K/V/O shape mismatch")
        if lt.Wgate.shape != lr.Wgate.shape or lt.Wup.shape != lr.Wup.shape or lt.Wdown.shape != lr.Wdown.shape:
            raise ValueError(f"Layer {l} FFN weight shape mismatch")
        for tag, lw in (("target", lt), ("recovered", lr)):
            for attr in (
                "WQ", "WK", "WV", "WO", "Wgate", "Wup", "Wdown",
                "gamma_attn", "gamma_ffn", "bQ", "bK", "bV", "bO", "bgate", "bup", "bdown",
            ):
                _assert_finite_array(f"{tag}.layers[{l}].{attr}", getattr(lw, attr))


def _pairwise_l2_dist(A: np.ndarray, B: np.ndarray, block: int = 1024) -> np.ndarray:
    """Memory-bounded exact pairwise Euclidean distance matrix [M, N] using BLAS DGEMM.
    Avoids allocating M x N x D broadcast temporaries (which would exceed 500 GiB at M=16384, D=256).
    """
    A2 = np.ascontiguousarray(A.reshape(A.shape[0], -1), dtype=np.float64)
    B2 = np.ascontiguousarray(B.reshape(B.shape[0], -1), dtype=np.float64)
    M, N = A2.shape[0], B2.shape[0]
    na = np.sum(A2 * A2, axis=1)
    nb = np.sum(B2 * B2, axis=1)
    D = np.empty((M, N), dtype=np.float64)
    for i0 in range(0, M, block):
        i1 = min(M, i0 + block)
        sq = na[i0:i1, None] + nb[None, :] - 2.0 * (A2[i0:i1] @ B2.T)
        D[i0:i1] = np.sqrt(np.maximum(sq, 0.0))
    return D


def generate_eval_corpus(
    d: int,
    seed: int = 12345,
    n_test: int = 1220,
    max_seq_len: int = 11,
) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Generate a sealed deterministic Section 8.1 evaluation corpus shared identically
    across paired methods and pre/post-polish checks.
    Returns list of (seq_len, X [count, seq_len, d], scales [count, seq_len]).
    """
    if n_test <= 0:
        raise ValueError(f"n_test must be positive, got {n_test}")
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    rng = np.random.default_rng(seed)
    per_len = [n_test // max_seq_len] * max_seq_len
    for i in range(n_test % max_seq_len):
        per_len[i] += 1
    corpus: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for seq_len, count in enumerate(per_len, start=1):
        if count == 0:
            continue
        X = rng.normal(0.0, 1.0, size=(count, seq_len, d))
        scales = rng.uniform(0.17, 6.0, size=(count, seq_len))
        X = X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12) * np.sqrt(d) * scales[:, :, None]
        corpus.append((seq_len, X, scales))
    return corpus


def _align_qk_block_2x2(
    Q_hat: np.ndarray, K_hat: np.ndarray,
    Q_true: np.ndarray, K_true: np.ndarray,
    bQ_hat: Optional[np.ndarray] = None, bK_hat: Optional[np.ndarray] = None,
    bQ_true: Optional[np.ndarray] = None, bK_true: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Align a single 2D RoPE slice [2, d] (and optional [2] biases) under the RoPE-commuting
    symmetry group: Q_hat -> C @ Q_hat, K_hat -> (C^T)^{-1} @ K_hat where C = [[a, -b], [b, a]].
    Overflow/underflow-safe via max-abs rescaling so arbitrary legal gauges (e.g. 1e+/-160) are exact.
    """
    has_b = (bQ_hat is not None and bQ_true is not None)
    q_stack = np.concatenate([Q_hat.ravel(), bQ_hat.ravel()]) if has_b else Q_hat.ravel()
    t_stack = np.concatenate([Q_true.ravel(), bQ_true.ravel()]) if has_b else Q_true.ravel()
    q_max = float(np.max(np.abs(q_stack))) if q_stack.size else 0.0
    t_max = float(np.max(np.abs(t_stack))) if t_stack.size else 0.0
    if q_max <= 0.0 or t_max <= 0.0:
        return Q_hat.copy(), K_hat.copy(), (None if bQ_hat is None else bQ_hat.copy()), (None if bK_hat is None else bK_hat.copy())
    # Overflow-safe Euclidean norms via pre-scaling by max-abs
    q_norm = q_max * float(np.linalg.norm(q_stack / q_max))
    t_norm = t_max * float(np.linalg.norm(t_stack / t_max))
    Q_u = (Q_hat / q_max) * (q_max / q_norm)
    T_u = (Q_true / t_max) * (t_max / t_norm)
    q0_u, q1_u = Q_u[0], Q_u[1]
    t0_u, t1_u = T_u[0], T_u[1]
    num_a = float(np.dot(q0_u, t0_u) + np.dot(q1_u, t1_u))
    num_b = float(-np.dot(q1_u, t0_u) + np.dot(q0_u, t1_u))
    if has_b:
        bQ_u = (bQ_hat / q_max) * (q_max / q_norm)
        bT_u = (bQ_true / t_max) * (t_max / t_norm)
        num_a += float(bQ_u[0] * bT_u[0] + bQ_u[1] * bT_u[1])
        num_b += float(-bQ_u[1] * bT_u[0] + bQ_u[0] * bT_u[1])
    r_u = float(np.hypot(num_a, num_b))
    if r_u <= 1e-15:
        return Q_hat.copy(), K_hat.copy(), (None if bQ_hat is None else bQ_hat.copy()), (None if bK_hat is None else bK_hat.copy())
    # Exact optimal C = (t_norm / q_norm) * C_dir and (C^T)^{-1} = (q_norm / (t_norm * r_u^2)) * C_dir.
    # Multiply unit-normalized arrays BEFORE rescaling so 1e+/-160 gauges never overflow/underflow!
    C_dir = np.array([[num_a, -num_b], [num_b, num_a]], dtype=np.float64)
    Q_al = (C_dir @ Q_u) * t_norm
    bQ_al = ((C_dir @ ((bQ_hat / q_max) * (q_max / q_norm))) * t_norm) if bQ_hat is not None else None

    k_max = float(np.max(np.abs(K_hat))) if K_hat.size else 0.0
    if k_max > 0.0:
        K_al = (C_dir @ (K_hat / k_max)) * ((k_max * q_norm) / (t_norm * r_u * r_u))
    else:
        K_al = K_hat.copy()
    if bK_hat is not None:
        bk_max = float(np.max(np.abs(bK_hat)))
        bK_al = (C_dir @ (bK_hat / bk_max)) * ((bk_max * q_norm) / (t_norm * r_u * r_u)) if bk_max > 0.0 else bK_hat.copy()
    else:
        bK_al = None
    return Q_al, K_al, bQ_al, bK_al


def align_and_evaluate(
    target: TransformerModelPy,
    recovered: TransformerModelPy,
    seed: int = 12345,
    n_test: int = 1220,
    max_seq_len: int = 11,
    eval_corpus: Optional[List[Tuple[int, np.ndarray, np.ndarray]]] = None,
) -> EvaluationReport:
    """Evaluate E_out on independent binary64 sequences (default 1,220 sequences, lengths 1..11,
    scales 0.17..6) and E_param across ALL identifiable parameters after legal gauge alignment.

    Strictly rejects nonfinite inputs/outputs/parameters, empty test sets, and config mismatches.
    """
    _validate_model_compatibility(target, recovered)

    cfg = target.config
    d = cfg.d
    if eval_corpus is None:
        corpus = generate_eval_corpus(d=d, seed=seed, n_test=n_test, max_seq_len=max_seq_len)
    else:
        corpus = eval_corpus
        if len(corpus) == 0:
            raise ValueError("eval_corpus must be non-empty")

    total_seqs = 0
    E_out = 0.0
    seq_max_errs: List[np.ndarray] = []
    E_out_by_len: Dict[int, float] = {}

    scale_edges = [
        ("0.17_to_1.0", 0.17, 1.0),
        ("1.0_to_3.0", 1.0, 3.0),
        ("3.0_to_6.0", 3.0, 6.0001),
    ]
    scale_bin_max: Dict[str, float] = {name: 0.0 for name, _, _ in scale_edges}
    scale_bin_cnt: Dict[str, int] = {name: 0 for name, _, _ in scale_edges}

    for seq_len, X, scales in corpus:
        if X.ndim != 3 or X.shape[1] != seq_len or X.shape[2] != d or X.shape[0] <= 0:
            raise ValueError(f"Invalid evaluation batch shape {X.shape} for seq_len={seq_len}, d={d}")
        _assert_finite_array(f"eval_X(len={seq_len})", X)
        Y_true = target.forward_numpy(X)
        Y_rec = recovered.forward_numpy(X)
        if Y_true.shape != Y_rec.shape:
            raise ValueError(f"Output shape mismatch: {Y_true.shape} vs {Y_rec.shape}")
        _assert_finite_array(f"Y_true(len={seq_len})", Y_true)
        _assert_finite_array(f"Y_rec(len={seq_len})", Y_rec)

        abs_diff = np.abs(Y_rec - Y_true)  # [count, seq_len, out_dim]
        tok_max = np.max(abs_diff, axis=-1)  # [count, seq_len]
        s_max = np.max(tok_max, axis=-1)     # [count]
        seq_max_errs.append(s_max)
        total_seqs += int(X.shape[0])

        len_max = float(np.max(s_max))
        E_out_by_len[int(seq_len)] = len_max
        if len_max > E_out:
            E_out = len_max

        for bname, lo, hi in scale_edges:
            mask = (scales >= lo) & (scales < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                scale_bin_cnt[bname] += cnt
                b_err = float(np.max(tok_max[mask]))
                if b_err > scale_bin_max[bname]:
                    scale_bin_max[bname] = b_err

    if total_seqs <= 0:
        raise ValueError("Evaluation ran on 0 sequences")
    all_seq_errs = np.concatenate(seq_max_errs)
    E_out_med = float(np.median(all_seq_errs))
    E_out_p99 = float(np.percentile(all_seq_errs, 99))
    E_out_by_scale_bin = {
        bname: {"max_err": scale_bin_max[bname], "token_count": scale_bin_cnt[bname]}
        for bname, _, _ in scale_edges
    }

    # 2. Function-preserving parameter alignment (canonical RMSNorm gain absorption)
    tgt = target.absorb_rmsnorm_gains()
    rec = recovered.absorb_rmsnorm_gains()

    E_rope = float(np.max(np.abs(np.sort(rec.config.rope_theta) - np.sort(tgt.config.rope_theta))))
    E_unemb = 0.0
    if tgt.W_unemb is not None and rec.W_unemb is not None:
        E_unemb = float(np.max(np.abs(rec.W_unemb - tgt.W_unemb)))

    E_final_norm = 0.0
    if cfg.has_final_norm and tgt.W_unemb is None:
        gf_t = np.ones(d, dtype=np.float64) if tgt.gamma_final is None else tgt.gamma_final
        gf_r = np.ones(d, dtype=np.float64) if rec.gamma_final is None else rec.gamma_final
        E_final_norm = float(np.max(np.abs(gf_r - gf_t)))

    E_attn = 0.0
    E_ffn = 0.0
    dh = cfg.d_head
    half = dh // 2

    rope_perm = np.arange(half)
    if E_rope > 1e-12 or not np.allclose(rec.config.rope_theta, tgt.config.rope_theta, atol=1e-6):
        cost_r = np.abs(tgt.config.rope_theta[:, None] - rec.config.rope_theta[None, :])
        _, rope_perm = linear_sum_assignment(cost_r)

    for l in range(cfg.L):
        lt = tgt.layers[l]
        lr = rec.layers[l]
        hl = cfg.H[l]

        # --- Align FFN neurons via gate vectors (memory-bounded pairwise distance) ---
        cost_ffn = _pairwise_l2_dist(lt.Wgate, lr.Wgate)
        _, col_ind = linear_sum_assignment(cost_ffn)
        for j_t, j_r in enumerate(col_ind):
            g_t, u_t, d_t = lt.Wgate[j_t], lt.Wup[j_t], lt.Wdown[:, j_t]
            g_r, u_r, d_r = lr.Wgate[j_r], lr.Wup[j_r], lr.Wdown[:, j_r]
            # Scale-invariant FFN gauge: d_al = s_d * d_r, u_al = u_r / s_d (exact even for 1e+/-100 scales!)
            norm_dr = float(np.linalg.norm(d_r))
            norm_dt = float(np.linalg.norm(d_t))
            if norm_dr > 0.0 and norm_dt > 0.0:
                cos_dt = float(np.dot(d_r / norm_dr, d_t / norm_dt))
                if abs(cos_dt) > 1e-15:
                    s_d = (cos_dt * norm_dt) / norm_dr
                else:
                    s_d = 1.0
            else:
                s_d = 1.0
            d_al = d_r * s_d
            u_al = u_r / s_d
            E_ffn = max(
                E_ffn,
                float(np.max(np.abs(g_r - g_t))),
                float(np.max(np.abs(u_al - u_t))),
                float(np.max(np.abs(d_al - d_t))),
            )
            if lt.bgate is not None or lr.bgate is not None:
                bg_t = 0.0 if lt.bgate is None else float(lt.bgate[j_t])
                bg_r = 0.0 if lr.bgate is None else float(lr.bgate[j_r])
                E_ffn = max(E_ffn, abs(bg_r - bg_t))
            if lt.bup is not None or lr.bup is not None:
                bu_t = 0.0 if lt.bup is None else float(lt.bup[j_t])
                bu_r = 0.0 if lr.bup is None else float(lr.bup[j_r] / s_d)
                E_ffn = max(E_ffn, abs(bu_r - bu_t))

        # Per-layer identifiable FFN residual offset bdown
        if lt.bdown is not None or lr.bdown is not None:
            bd_t = np.zeros(d, dtype=np.float64) if lt.bdown is None else lt.bdown
            bd_r = np.zeros(d, dtype=np.float64) if lr.bdown is None else lr.bdown
            E_ffn = max(E_ffn, float(np.max(np.abs(bd_r - bd_t))))

        # --- Align Attention heads via OV products ---
        WK_t, WV_t, bK_t, bV_t = lt.expand_kv()
        WK_r, WV_r, bK_r, bV_r = lr.expand_kv()
        OV_t = np.einsum("hdk,hkj->hdj", lt.WO, WV_t)
        OV_r = np.einsum("hdk,hkj->hdj", lr.WO, WV_r)
        cost_h = _pairwise_l2_dist(OV_t, OV_r)
        _, h_ind = linear_sum_assignment(cost_h)

        for h_t, h_r in enumerate(h_ind):
            # Row-equilibrated scale-invariant OV gauge: handles extreme diagonal scalings like diag(1e13, 1e-13)!
            wv_rn = np.linalg.norm(WV_r[h_r], axis=1)
            wv_scale = np.where(wv_rn > 0.0, wv_rn, 1.0)
            WV_eq = WV_r[h_r] / wv_scale[:, None]
            WO_eq = lr.WO[h_r] * wv_scale[None, :]
            if float(np.linalg.norm(WV_eq)) > 0.0:
                S_ov_u = WV_t[h_t] @ np.linalg.pinv(WV_eq)
                sv_ov = np.linalg.svd(S_ov_u, compute_uv=False)
                if sv_ov[0] > 0.0 and sv_ov[-1] > 1e-13 * sv_ov[0]:
                    WV_al = S_ov_u @ WV_eq
                    WO_al = WO_eq @ np.linalg.inv(S_ov_u)
                else:
                    wo_cn = np.linalg.norm(lr.WO[h_r], axis=0)
                    wo_scale = np.where(wo_cn > 0.0, wo_cn, 1.0)
                    WO_ceq = lr.WO[h_r] / wo_scale[None, :]
                    WV_ceq = WV_r[h_r] * wo_scale[:, None]
                    S_ov_u = np.linalg.pinv(lt.WO[h_t]) @ WO_ceq
                    WV_al = S_ov_u @ WV_ceq
                    WO_al = WO_ceq @ np.linalg.pinv(S_ov_u)
            else:
                WV_al = WV_r[h_r]
                WO_al = lr.WO[h_r]
            E_attn = max(
                E_attn,
                float(np.max(np.abs(WV_al - WV_t[h_t]))),
                float(np.max(np.abs(WO_al - lt.WO[h_t]))),
            )

            WQ_r_perm = np.empty_like(lr.WQ[h_r])
            WK_r_perm = np.empty_like(WK_r[h_r])
            has_bQ = (lt.bQ is not None) or (lr.bQ is not None)
            has_bK = (bK_t is not None) or (bK_r is not None)
            bQ_t_h = np.zeros(dh, dtype=np.float64) if lt.bQ is None else lt.bQ[h_t]
            bQ_r_raw = np.zeros(dh, dtype=np.float64) if lr.bQ is None else lr.bQ[h_r]
            bK_t_h = np.zeros(dh, dtype=np.float64) if bK_t is None else bK_t[h_t]
            bK_r_raw = np.zeros(dh, dtype=np.float64) if bK_r is None else bK_r[h_r]
            bQ_r_perm = np.empty(dh, dtype=np.float64)
            bK_r_perm = np.empty(dh, dtype=np.float64)

            for r_t in range(half):
                r_r = int(rope_perm[r_t])
                WQ_r_perm[2 * r_t : 2 * r_t + 2] = lr.WQ[h_r][2 * r_r : 2 * r_r + 2]
                WK_r_perm[2 * r_t : 2 * r_t + 2] = WK_r[h_r][2 * r_r : 2 * r_r + 2]
                bQ_r_perm[2 * r_t : 2 * r_t + 2] = bQ_r_raw[2 * r_r : 2 * r_r + 2]
                bK_r_perm[2 * r_t : 2 * r_t + 2] = bK_r_raw[2 * r_r : 2 * r_r + 2]

            for r in range(half):
                Q_al, K_al, bQ_al, bK_al = _align_qk_block_2x2(
                    WQ_r_perm[2 * r : 2 * r + 2],
                    WK_r_perm[2 * r : 2 * r + 2],
                    lt.WQ[h_t][2 * r : 2 * r + 2],
                    WK_t[h_t][2 * r : 2 * r + 2],
                    bQ_r_perm[2 * r : 2 * r + 2] if has_bQ else None,
                    bK_r_perm[2 * r : 2 * r + 2] if has_bK else None,
                    bQ_t_h[2 * r : 2 * r + 2] if has_bQ else None,
                    bK_t_h[2 * r : 2 * r + 2] if has_bK else None,
                )
                E_attn = max(
                    E_attn,
                    float(np.max(np.abs(Q_al - lt.WQ[h_t][2 * r : 2 * r + 2]))),
                    float(np.max(np.abs(K_al - WK_t[h_t][2 * r : 2 * r + 2]))),
                )
                if has_bQ and bQ_al is not None:
                    E_attn = max(E_attn, float(np.max(np.abs(bQ_al - bQ_t_h[2 * r : 2 * r + 2]))))
                if has_bK and bK_al is not None:
                    E_attn = max(E_attn, float(np.max(np.abs(bK_al - bK_t_h[2 * r : 2 * r + 2]))))

        # Per-layer identifiable effective attention residual offset: bO + sum_h WO[h] @ bV[h]
        has_vo_bias = (lt.bO is not None) or (lr.bO is not None) or (bV_t is not None) or (bV_r is not None)
        if has_vo_bias:
            eff_t = np.zeros(d, dtype=np.float64) if lt.bO is None else lt.bO.copy()
            if bV_t is not None:
                eff_t = eff_t + np.einsum("hdk,hk->d", lt.WO, bV_t)
            eff_r = np.zeros(d, dtype=np.float64) if lr.bO is None else lr.bO.copy()
            if bV_r is not None:
                eff_r = eff_r + np.einsum("hdk,hk->d", lr.WO, bV_r)
            E_attn = max(E_attn, float(np.max(np.abs(eff_r - eff_t))))

    E_param = max(E_attn, E_ffn, E_unemb, E_final_norm, E_rope)
    for nm, val in (
        ("E_out", E_out), ("E_param", E_param), ("E_attn", E_attn),
        ("E_ffn", E_ffn), ("E_unemb", E_unemb), ("E_final_norm", E_final_norm), ("E_rope", E_rope),
    ):
        if not np.isfinite(val):
            raise ValueError(f"Non-finite metric {nm}={val}")

    return EvaluationReport(
        E_out=E_out,
        E_param=E_param,
        E_param_attn=E_attn,
        E_param_ffn=E_ffn,
        E_unemb=E_unemb,
        E_rope=E_rope,
        E_final_norm=E_final_norm,
        E_out_med=E_out_med,
        E_out_p99=E_out_p99,
        n_test=total_seqs,
        E_out_by_len=E_out_by_len,
        E_out_by_scale_bin=E_out_by_scale_bin,
    )


def _row_margin_stats(cost: np.ndarray, ri: np.ndarray, ci: np.ndarray) -> Tuple[float, float, int]:
    """Return (max_matched_dist, min_second_best_margin, tie_count)."""
    n = cost.shape[0]
    if n <= 1:
        md = float(cost[ri[0], ci[0]]) if n == 1 else 0.0
        return md, float("inf"), 0
    matched = cost[ri, ci]
    max_matched = float(np.max(matched))
    min_margin = float("inf")
    ties = 0
    for idx in range(n):
        r, c = int(ri[idx]), int(ci[idx])
        row = cost[r]
        m_val = float(row[c])
        # Second-best distance excluding matched column c
        best_other = float(np.min(np.concatenate([row[:c], row[c + 1 :]])))
        gap = best_other - m_val
        if gap < min_margin:
            min_margin = gap
        if gap <= 1e-12:
            ties += 1
    return max_matched, min_margin, ties


def verify_topology_agnostic(
    target: TransformerModelPy,
    recovered: TransformerModelPy,
    B_af: np.ndarray,
    raw_M_OV: Optional[np.ndarray] = None,
    raw_Wgate: Optional[np.ndarray] = None,
) -> TopologyReport:
    """Independent Layer-Agnostic Global Topology Verifier.

    Matches ALL H attention heads globally (by canonical M_OV distance) and ALL m FFN neurons
    globally (by canonical Wgate distance) WITHOUT using layer labels in the matching cost.
    Checks:
      1. Every assembled head in `recovered` is in its exact true layer (`wrong_head_layers == 0`).
      2. Every assembled FFN neuron in `recovered` is in its exact true layer (`wrong_ffn_layers == 0`).
      3. Every single bit of `(B_af > 0.5)` matches `1[layer_true(h) <= layer_true(j)]`
         across all H * m pairs (`wrong_B_bits == 0`).
      4. Global assignments are strictly unambiguous (positive margin and absolute match quality).
    """
    _validate_model_compatibility(target, recovered)
    _assert_finite_array("B_af", B_af)
    cfg = target.config
    L = cfg.L
    H = cfg.total_heads
    m = cfg.total_ffn
    if B_af.shape != (H, m):
        raise ValueError(f"B_af shape {B_af.shape} does not match (H={H}, m={m})")

    tgt = target.absorb_rmsnorm_gains()
    rec = recovered.absorb_rmsnorm_gains()

    # Build true global OV [H, d, d] and Wgate [m, d] with true layer labels
    OV_true_list = []
    head_true_layer = []
    for l, lw in enumerate(tgt.layers):
        _, WV_t, _, _ = lw.expand_kv()
        ov_l = np.einsum("hdk,hkj->hdj", lw.WO, WV_t)
        OV_true_list.append(ov_l)
        head_true_layer.append(np.full(cfg.H[l], l, dtype=np.int64))
    OV_true = np.concatenate(OV_true_list, axis=0)
    head_true_layer = np.concatenate(head_true_layer, axis=0)

    Wg_true = np.vstack([lw.Wgate for lw in tgt.layers])
    ffn_true_layer = np.concatenate([np.full(cfg.d_ffn[l], l, dtype=np.int64) for l in range(L)])

    med_ov_norm = float(np.median(np.linalg.norm(OV_true.reshape(H, -1), axis=1)))
    med_wg_norm = float(np.median(np.linalg.norm(Wg_true, axis=1)))

    # 1. Verify assembled model head & FFN layer assignments (layer-agnostic global matching!)
    OV_asm_list = []
    head_asm_layer = []
    for l, lw in enumerate(rec.layers):
        _, WV_r, _, _ = lw.expand_kv()
        OV_asm_list.append(np.einsum("hdk,hkj->hdj", lw.WO, WV_r))
        head_asm_layer.append(np.full(cfg.H[l], l, dtype=np.int64))
    OV_asm = np.concatenate(OV_asm_list, axis=0)
    head_asm_layer = np.concatenate(head_asm_layer, axis=0)
    Wg_asm = np.vstack([lw.Wgate for lw in rec.layers])
    ffn_asm_layer = np.concatenate([np.full(cfg.d_ffn[l], l, dtype=np.int64) for l in range(L)])

    cost_ha = _pairwise_l2_dist(OV_true, OV_asm)
    rha, cha = linear_sum_assignment(cost_ha)
    max_h_err, min_h_margin, h_ties = _row_margin_stats(cost_ha, rha, cha)
    wrong_head_layers = int(np.sum(head_true_layer[rha] != head_asm_layer[cha]))

    cost_fa = _pairwise_l2_dist(Wg_true, Wg_asm)
    rfa, cfa = linear_sum_assignment(cost_fa)
    max_f_err, min_f_margin, f_ties = _row_margin_stats(cost_fa, rfa, cfa)
    wrong_ffn_layers = int(np.sum(ffn_true_layer[rfa] != ffn_asm_layer[cfa]))

    # 2. Verify every bit of B_af against exact ground-truth precedence in raw (pre-assembly) order!
    if raw_M_OV is not None and raw_Wgate is not None:
        _assert_finite_array("raw_M_OV", raw_M_OV)
        _assert_finite_array("raw_Wgate", raw_Wgate)
        if raw_M_OV.shape != (H, cfg.d, cfg.d) or raw_Wgate.shape != (m, cfg.d):
            raise ValueError("raw_M_OV or raw_Wgate shape mismatch")
        cost_hr = _pairwise_l2_dist(OV_true, raw_M_OV)
        rhr, chr_ = linear_sum_assignment(cost_hr)
        raw_h_err, raw_h_margin, raw_h_ties = _row_margin_stats(cost_hr, rhr, chr_)
        rec_h_true_layer = np.empty(H, dtype=np.int64)
        rec_h_true_layer[chr_] = head_true_layer[rhr]

        cost_fr = _pairwise_l2_dist(Wg_true, raw_Wgate)
        rfr, cfr = linear_sum_assignment(cost_fr)
        raw_f_err, raw_f_margin, raw_f_ties = _row_margin_stats(cost_fr, rfr, cfr)
        rec_f_true_layer = np.empty(m, dtype=np.int64)
        rec_f_true_layer[cfr] = ffn_true_layer[rfr]

        max_h_err = max(max_h_err, raw_h_err)
        max_f_err = max(max_f_err, raw_f_err)
        min_h_margin = min(min_h_margin, raw_h_margin)
        min_f_margin = min(min_f_margin, raw_f_margin)
        h_ties = max(h_ties, raw_h_ties)
        f_ties = max(f_ties, raw_f_ties)
    else:
        # When raw pre-assembly arrays are omitted, assume B_af is indexed in assembled order
        rec_h_true_layer = np.empty(H, dtype=np.int64)
        rec_h_true_layer[cha] = head_true_layer[rha]
        rec_f_true_layer = np.empty(m, dtype=np.int64)
        rec_f_true_layer[cfa] = ffn_true_layer[rfa]

    B_true = (rec_h_true_layer[:, None] <= rec_f_true_layer[None, :]).astype(np.int32)
    B_bin = (B_af > 0.5).astype(np.int32)
    wrong_B_bits = int(np.sum(B_bin != B_true))
    bin_dev = float(np.max(np.minimum(np.abs(B_af), np.abs(B_af - 1.0))))

    ambiguous = bool(
        h_ties > 0
        or f_ties > 0
        or min_h_margin <= 1e-6 * max(med_ov_norm, 1e-12)
        or min_f_margin <= 1e-6 * max(med_wg_norm, 1e-12)
        or max_h_err > 0.25 * max(med_ov_norm, 1e-12)
        or max_f_err > 0.25 * max(med_wg_norm, 1e-12)
    )
    topology_exact = bool(
        wrong_head_layers == 0 and wrong_ffn_layers == 0 and wrong_B_bits == 0 and not ambiguous
    )

    return TopologyReport(
        topology_exact=topology_exact,
        wrong_head_layers=wrong_head_layers,
        wrong_ffn_layers=wrong_ffn_layers,
        wrong_B_bits=wrong_B_bits,
        total_B_bits=H * m,
        bin_dev=bin_dev,
        max_head_match_err=max_h_err,
        max_ffn_match_err=max_f_err,
        min_head_margin=min_h_margin,
        min_ffn_margin=min_f_margin,
        ambiguous=ambiguous,
        head_ties=h_ties,
        ffn_ties=f_ties,
    )
