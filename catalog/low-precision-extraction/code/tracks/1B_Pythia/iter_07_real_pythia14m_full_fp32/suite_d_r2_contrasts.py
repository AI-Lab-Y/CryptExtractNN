"""Suite D (Real-Weight Controlled Contrasts) — strictly black-box online native FP32 recovery side.

Phase-3 Milestone R2 (`iter_07_real_pythia14m_full_fp32`).
Executes ONLY black-box baseline solvers (NEVER imports or loads ground-truth weights; all
post-hoc comparison metrics are computed strictly in `eval_real_pythia14m_r2_posthoc.py`):
  - D1: Single-Copy (K_x = 1, lags <= 160, R1 regime) vs Multi-Copy Prefix Amplification
        (K_x = 1, 32, 192, pos <= 1,343) online native FP32 B1-10 contrast on identical Stage-1C M_1.
  - D2: Naive dc=26 collinear A_S lift vs Full-Rank 101d T_out streaming A_S lift (computed
        directly on identical Stage-2C clean neurons).
  - D3: Unpreconditioned Streaming Stage-3 LSQR vs 12-Probe GH Column-Preconditioned LSQR
        (computed directly on identical Stage-3 operator & DG_1^perp observations).
  - D4: Random-Init P-42 Stage-4 L-BFGS vs Algebraic Gate-A1 + P-42 Stage-4 L-BFGS
        (computed directly on identical Stage-4 training dataset & GN-S preconditioner).

Strictly zero ground-truth leakage, pure-NumPy IEEE-754 FP64 offline arithmetic (zero SciPy).
"""

from __future__ import annotations

import math
import time
from typing import Dict

import numpy as np

from stage0_outer_logits_fp32 import ProjectedLogitsOracle
from stage1_real_attention_multicopy_fp32 import (
    eval_G0_perp_multicopy_pos,
    factor_rotate_half_canonical_head,
    fit_sequential_multicopy_lse_rope,
)


def run_suite_d1_single_copy_baseline(
    proj_oracle: ProjectedLogitsOracle,
    M_stack: np.ndarray,
    M1_all: np.ndarray,
    mc_S_data: Dict[str, np.ndarray],
    lag1_sub: Dict[str, np.ndarray],
    *,
    seed: int = 9101,
    verbose: bool = True,
) -> Dict[str, object]:
    """D1 Online Native FP32 Baseline: R1-style Single-Copy (K_x=1, pos=(1,2,3,5,10,20,50,160))
    RoPE recovery on the exact same Stage-1C M_1 and LSE solver (proving B1-10 causal dilution
    without Multi-Copy Prefix Amplification!)."""
    t0 = time.perf_counter()
    cfg = proj_oracle.oracle.config
    d, p, H, r = cfg.d, cfg.p, cfg.head_count, cfg.head_dim
    angles = (1.0, 0.1, 0.01, 0.001)
    etas_q2 = np.array([32.0, 64.0], dtype=np.float64)
    calls_start = proj_oracle.oracle.calls
    rng = np.random.default_rng(seed)

    # Query single-copy long lags K_x = 1, pos = (50, 160) (160 pairs: 80 ant + 80 chord a=0.20)
    pos_sc_long = (50, 160)
    N_sl = 160
    Yt = rng.standard_normal((N_sl, p))
    Yt *= math.sqrt(d) / np.linalg.norm(Yt, axis=1, keepdims=True)
    Ut = rng.standard_normal((N_sl, p))
    Ut[80:] -= (np.sum(Ut[80:] * Yt[80:], axis=1, keepdims=True) / float(d)) * Yt[80:]
    Ut *= math.sqrt(d) / np.linalg.norm(Ut, axis=1, keepdims=True)
    sc_c = 1.0 / math.sqrt(1.0 + 0.20 * 0.20)
    X1t = np.empty((N_sl, p), dtype=np.float64)
    X2t = np.empty((N_sl, p), dtype=np.float64)
    X1t[:80], X2t[:80] = Ut[:80], -Ut[:80]
    X1t[80:] = sc_c * (Yt[80:] + 0.20 * Ut[80:])
    X2t[80:] = sc_c * (Yt[80:] - 0.20 * Ut[80:])

    G1t = proj_oracle.eval_G0_perp_n1(Yt, etas_q2)
    G1_x = eval_G0_perp_multicopy_pos(proj_oracle, X1t, Yt, 1, pos_sc_long, etas_q2, chunk_seqs=2)
    G2_x = eval_G0_perp_multicopy_pos(proj_oracle, X2t, Yt, 1, pos_sc_long, etas_q2, chunk_seqs=2)

    Pi1_sl = np.empty((N_sl, len(pos_sc_long), H), dtype=np.float64)
    Pi2_sl = np.empty((N_sl, len(pos_sc_long), H), dtype=np.float64)
    Rn1_sl = np.empty((N_sl, H), dtype=np.float64)
    Rn2_sl = np.empty((N_sl, H), dtype=np.float64)
    R1 = np.einsum("hij,bj->bih", M_stack, X1t - Yt)
    R2 = np.einsum("hij,bj->bih", M_stack, X2t - Yt)
    R1 -= (np.sum(R1 * Yt[:, :, None], axis=1, keepdims=True) / float(d)) * Yt[:, :, None]
    R2 -= (np.sum(R2 * Yt[:, :, None], axis=1, keepdims=True) / float(d)) * Yt[:, :, None]
    for bi in range(N_sl):
        Q1, T1 = np.linalg.qr(R1[bi], mode="reduced")
        Rn1_sl[bi] = np.linalg.norm(np.linalg.inv(T1), axis=1)
        Q2, T2 = np.linalg.qr(R2[bi], mode="reduced")
        Rn2_sl[bi] = np.linalg.norm(np.linalg.inv(T2), axis=1)
        for li in range(len(pos_sc_long)):
            Pi1_sl[bi, li] = np.linalg.solve(T1, Q1.T @ (G1_x[bi, li] - G1t[bi]))
            Pi2_sl[bi, li] = np.linalg.solve(T2, Q2.T @ (G2_x[bi, li] - G1t[bi]))

    usable_160 = float(np.mean((Pi1_sl[:, -1, :] > 0.015) & (Pi1_sl[:, -1, :] < 0.985) & (Pi2_sl[:, -1, :] > 0.015) & (Pi2_sl[:, -1, :] < 0.985)))

    pos_S = (1, 2, 3, 5, 10, 20)
    trig_S = {}
    for pos in pos_S + pos_sc_long:
        lx = np.array([float(pos)], dtype=np.float64)
        ly = np.arange(0, pos, dtype=np.float64)
        trig_S[pos] = (
            np.cos(np.outer(lx, angles)), np.sin(np.outer(lx, angles)),
            np.cos(np.outer(ly, angles)), np.sin(np.outer(ly, angles)),
        )
    c1_x, s1_x = np.cos(np.outer([1.0], angles)), np.sin(np.outer([1.0], angles))
    c1_y, s1_y = np.cos(np.outer([0.0], angles)), np.sin(np.outer([0.0], angles))

    Y_sub1_aug = np.column_stack([lag1_sub["Y"], np.ones(len(lag1_sub["Y"]))])
    Q_sc = np.empty((H, r, p), dtype=np.float64)
    bq_sc = np.empty((H, r), dtype=np.float64)
    K_sc = np.empty((H, r, p), dtype=np.float64)
    bk_sc = np.empty((H, r), dtype=np.float64)
    s3_norms = np.empty(H, dtype=np.float64)

    for j in range(H):
        U32, s32, V32 = np.linalg.svd(M1_all[j], full_matrices=False)
        U32, s32, V32 = U32[:, :r], s32[:r], V32[:r, :]

        groups_by_tpl = {"S": [], "M": [], "L": []}
        single_by_tpl = {"lag1": [], "S": [], "M": [], "L": []}

        # Short single-copy S (pos <= 20) + Long single-copy (pos=50 -> M, pos=160 -> L so identical Stage A->B f3 init!)
        sc_long_md = {"Y": Yt, "X1": X1t, "X2": X2t, "Pi1": Pi1_sl, "Pi2": Pi2_sl, "Rn1": Rn1_sl, "Rn2": Rn2_sl}
        for md, plist in ((mc_S_data, pos_S), (sc_long_md, pos_sc_long)):
            U_iso = np.column_stack([md["Y"], np.ones(len(md["Y"]))]) @ U32
            V1_iso, V2_iso, Vy_iso = md["X1"] @ V32.T, md["X2"] @ V32.T, md["Y"] @ V32.T
            for li, pos in enumerate(plist):
                key_t = "S" if pos <= 20 else ("M" if pos <= 50 else "L")
                cx, sx, cy, sy = trig_S[pos]
                p1, p2, r1, r2 = md["Pi1"][:, li, j], md["Pi2"][:, li, j], md["Rn1"][:, j], md["Rn2"][:, j]
                iv = np.where((p1 > 0.015) & (p1 < 0.985) & (p2 > 0.015) & (p2 < 0.985))[0]
                if len(iv) > 0:
                    dl = np.log(p1[iv] / (1.0 - p1[iv])) - np.log(p2[iv] / (1.0 - p2[iv]))
                    var = (r1[iv] / (p1[iv] * (1.0 - p1[iv]))) ** 2 + (r2[iv] / (p2[iv] * (1.0 - p2[iv]))) ** 2
                    w2 = 1.0 / np.maximum(var, 1e-12)
                    w2 = np.minimum(w2, float(np.percentile(w2, 95)) if len(w2) > 5 else 1e6)
                    groups_by_tpl[key_t].append({
                        "U": U_iso[iv], "V1": V1_iso[iv], "V2": V2_iso[iv],
                        "target": dl, "w2": w2, "cos_tab": cx, "sin_tab": sx,
                    })
                for px_a, Vx_i, rx_a in ((p1, V1_iso, r1), (p2, V2_iso, r2)):
                    ivs = np.where((px_a > 0.015) & (px_a < 0.985))[0]
                    if len(ivs) > 0:
                        lg = np.log(px_a[ivs] / (1.0 - px_a[ivs]))
                        w2s = 1.0 / np.maximum((rx_a[ivs] / (px_a[ivs] * (1.0 - px_a[ivs]))) ** 2, 1e-12)
                        w2s = np.minimum(w2s, float(np.percentile(w2s, 95)) if len(w2s) > 5 else 1e6)
                        single_by_tpl[key_t].append({
                            "U": U_iso[ivs], "Vx": Vx_i[ivs], "Vy": Vy_iso[ivs],
                            "target": lg, "w2": w2s, "cos_x": cx, "sin_x": sx, "cos_y": cy, "sin_y": sy,
                        })

        U_s1 = Y_sub1_aug @ U32
        V1_s1, V2_s1, Vy_s1 = lag1_sub["Xp"] @ V32.T, lag1_sub["Xm"] @ V32.T, lag1_sub["Y"] @ V32.T
        for px_a, Vx_i, rx_a in ((lag1_sub["Pi_pos"][:, j], V1_s1, lag1_sub["Rn_pos"][:, j]),
                                 (lag1_sub["Pi_neg"][:, j], V2_s1, lag1_sub["Rn_neg"][:, j])):
            ivs = np.where((px_a > 0.02) & (px_a < 0.98))[0]
            if len(ivs) > 0:
                lg = np.log(px_a[ivs] / (1.0 - px_a[ivs]))
                w2s = 1.0 / np.maximum((rx_a[ivs] / (px_a[ivs] * (1.0 - px_a[ivs]))) ** 2, 1e-12)
                w2s = np.minimum(w2s, float(np.percentile(w2s, 95)) if len(w2s) > 5 else 1e6)
                single_by_tpl["lag1"].append({
                    "U": U_s1[ivs], "Vx": Vx_i[ivs], "Vy": Vy_s1[ivs],
                    "target": lg, "w2": w2s, "cos_x": c1_x, "sin_x": s1_x, "cos_y": c1_y, "sin_y": s1_y,
                })

        Qm, Km, bk, _, S_core, Nc, _ = fit_sequential_multicopy_lse_rope(
            U32, s32, V32, groups_by_tpl, single_by_tpl, angles, seed=seed + 500 + j,
        )
        s3_norms[j] = float(np.linalg.norm(S_core[3]))
        Q_sc[j], bq_sc[j], K_sc[j], bk_sc[j] = factor_rotate_half_canonical_head(U32, V32, Qm, Km, bk, Nc, r=r)

    non_zero_s3 = int(np.sum(s3_norms > 1e-12))
    if verbose:
        print(
            f"  [Suite D1 Single-Copy K_x=1] {time.perf_counter()-t0:.1f}s | "
            f"pos=160 usable={100*usable_160:.1f}% | non_zero_S3={non_zero_s3}/{H} "
            f"(min||S3||={float(np.min(s3_norms)):.3e}, med||S3||={float(np.median(s3_norms)):.3e})"
        )

    return {
        "Q_p": Q_sc,
        "bq": bq_sc,
        "K_p": K_sc,
        "bk": bk_sc,
        "pos160_usable_frac": usable_160,
        "non_zero_s3_heads": non_zero_s3,
        "min_s3_norm": float(np.min(s3_norms)),
        "med_s3_norm": float(np.median(s3_norms)),
        "elapsed_sec": float(time.perf_counter() - t0),
        "oracle_calls": int(proj_oracle.oracle.calls - calls_start),
    }
