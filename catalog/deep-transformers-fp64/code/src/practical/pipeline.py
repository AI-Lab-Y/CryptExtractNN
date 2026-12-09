"""Unified Practical Real-World Transformer Extraction Pipeline (Stages 1 -> 1.5 -> 2 -> 3 -> 4).

Combines:
  - Stage 2:   Sub-Probe LR-OV (k_ov << d) + 3-Block ZCRI + Exact Rank-dh CUR Bilinear Sensing + HIML-RoPE
  - Stage 1:   Sub-Probe Mode-1 R1SP + Quadratic-Capacity d_c + Batched BLAS-3 Schur-GN + ZCRI
  - Stage 1.5: Layer-Order-Invariant G_0-ZCRI Polisher (lifts 16-bit FFN accuracy 15x BEFORE ordering!)
  - Stage 3:   Zero-Extrapolation Single-Scale Antipodal ZCRI CG Layer Ordering
  - Stage 4:   Normal-Scale (eta = 1) Exact Analytical-Backprop L-BFGS Polishing + Hardware Weight Snapping!
"""

from __future__ import annotations

import time
from typing import Optional, Tuple
import numpy as np

from ..model import TransformerModelPy
from .fast_oracle import (
    FastPracticalOracle,
    PREC_F64,
    PREC_F32,
    PREC_AMP_FP16,
    PREC_AMP_BF16,
    PREC_PURE_FP16,
    PREC_PURE_BF16,
    PREC_NAMES,
)
from .subprobe_r1sp import recover_ffn_subprobe_r1sp
from .subprobe_attention import recover_attention_practical, recover_ordering_practical
from .polisher import polish_ffn_g0_zcri, polish_model_normal_scale


def extract_transformer_practical(
    oracle: FastPracticalOracle,
    use_zcri: Optional[bool] = None,
    enable_g0_polish: Optional[bool] = None,
    enable_stage4_polish: bool = True,
    polish_n_seqs: Optional[int] = None,
    polish_seq_len: int = 8,
    polish_max_iter: int = 350,
    snap_to_prec: Optional[bool] = None,
    seed: int = 100,
    verbose: bool = False,
) -> Tuple[TransformerModelPy, dict]:
    """Run the full practical end-to-end black-box extraction pipeline at ANY precision
    (binary64, float32, AMP-FP16, PURE-FP16, AMP-BF16, PURE-BF16) and up to real pretrained
    LLM parameter scales (6M-25M+ Transformer body parameters).
    """
    t0 = time.perf_counter()
    pm = oracle.prec_mode
    if use_zcri is None:
        use_zcri = pm in (PREC_F32, PREC_AMP_FP16, PREC_AMP_BF16, PREC_PURE_FP16, PREC_PURE_BF16)
    if enable_g0_polish is None:
        enable_g0_polish = pm in (PREC_AMP_FP16, PREC_AMP_BF16, PREC_PURE_FP16, PREC_PURE_BF16)
    if snap_to_prec is None:
        snap_to_prec = pm in (PREC_F32, PREC_AMP_FP16, PREC_AMP_BF16, PREC_PURE_FP16, PREC_PURE_BF16)

    q0 = oracle.query_count

    # --- Stage 2: Attention (Sub-Probe LR-OV + CUR + HIML-RoPE) ---
    t_s2 = time.perf_counter()
    attn = recover_attention_practical(oracle, use_zcri=use_zcri, seed=seed + 101, verbose=verbose)
    q_s2 = oracle.query_count - q0
    dt_s2 = time.perf_counter() - t_s2
    M_OV_sum = np.sum(attn.M_OV, axis=0)

    # --- Stage 1: FFN (Sub-Probe Mode-1 R1SP + Quad-d_c + Batched Schur-GN) ---
    t_s1 = time.perf_counter()
    q_before_s1 = oracle.query_count
    ffn = recover_ffn_subprobe_r1sp(oracle, M_OV_sum, use_zcri=use_zcri, seed=seed + 1, verbose=verbose)
    q_s1 = oracle.query_count - q_before_s1
    dt_s1 = time.perf_counter() - t_s1

    # --- Stage 1.5 (Optional for 16-bit): Layer-Order-Invariant G0-ZCRI FFN Polish ---
    q_s15 = 0
    dt_s15 = 0.0
    if enable_g0_polish:
        t_s15 = time.perf_counter()
        q_b15 = oracle.query_count
        ffn = polish_ffn_g0_zcri(oracle, ffn, M_OV_sum, use_zcri=use_zcri, max_iter=120, seed=seed + 51, verbose=verbose)
        q_s15 = oracle.query_count - q_b15
        dt_s15 = time.perf_counter() - t_s15

    # --- Stage 3: Zero-Extrapolation Single-Scale Antipodal ZCRI CG Ordering ---
    t_s3 = time.perf_counter()
    q_b3 = oracle.query_count
    rec_raw, B_mat, d3 = recover_ordering_practical(oracle, ffn, attn, use_zcri=use_zcri, seed=seed + 201, verbose=verbose)
    q_s3 = oracle.query_count - q_b3
    dt_s3 = time.perf_counter() - t_s3

    # --- Stage 4: Normal-Scale (eta = 1) Exact Backprop L-BFGS Polishing ---
    q_s4 = 0
    dt_s4 = 0.0
    d4 = {}
    if enable_stage4_polish and polish_max_iter > 0:
        t_s4 = time.perf_counter()
        q_b4 = oracle.query_count
        rec_model, d4 = polish_model_normal_scale(
            oracle,
            rec_raw,
            n_seqs=polish_n_seqs,
            seq_len=polish_seq_len,
            max_iter=polish_max_iter,
            snap_to_prec=snap_to_prec,
            seed=seed + 301,
            verbose=verbose,
        )
        q_s4 = oracle.query_count - q_b4
        dt_s4 = time.perf_counter() - t_s4
    else:
        rec_model = rec_raw

    meta = {
        "precision": PREC_NAMES[pm],
        "use_zcri": use_zcri,
        "total_queries": oracle.query_count - q0,
        "queries_stage1": q_s1,
        "queries_stage15": q_s15,
        "queries_stage2": q_s2,
        "queries_stage3": q_s3,
        "queries_stage4": q_s4,
        "time_total_s": round(time.perf_counter() - t0, 3),
        "time_stage1_s": round(dt_s1, 3),
        "time_stage15_s": round(dt_s15, 3),
        "time_stage2_s": round(dt_s2, 3),
        "time_stage3_s": round(dt_s3, 3),
        "time_stage4_s": round(dt_s4, 3),
        "stage1": ffn.diagnostics,
        "stage2": attn.diagnostics,
        "stage3": d3,
        "stage4": d4,
        "raw_model": rec_raw,
    }
    return rec_model, meta
