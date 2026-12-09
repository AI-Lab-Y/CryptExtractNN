"""Unified End-to-End R1SP (Rank-1 Differential Subspace Pursuit) Extraction Pipeline.

Replaces Lin et al.'s (2026) 3rd-order spherical cubic + D_4(k) polynomial prolongation +
coordinate-subset stitching with low-order R1SP:
  - Stage 2 (Attention): LR-OV + Rank-r Normal-Space GN (or Opt 2A) + Pre-Filtered Deep QK
                         + Recursive HIML-RoPE (any d_head) + Polarized-t^2 Trace-Fix (H > d)
  - Stage 1 (FFN):       R1SP Dual-Mode (Mean-Centered Mode 1 / Sub-Probe OR Mode 2 Hessian + Free J1)
                         + Stage 1.5 Layer-Order-Invariant 1-Token G0 Gauss-Newton-CG (SiLU & GELU)
  - Stage 3 (Ordering):  Delta-G1-even (direct lstsq / tight Matrix-Free LSQR, 0 extra queries when cached)
  - Stage 4 (Polish):    Chunked Exact Full-Objective Normal-Scale (eta=1) L-BFGS-B + Matrix-Free GN-CG
"""

from __future__ import annotations

import copy
import gc
import os
import time
from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..baseline.pipeline import ExtractionResult
from ..model import TransformerModelPy
from ..oracle import peak_rss_mb
from ..optimized.attention_opt import recover_attention_optimized
from ..optimized.extensions import compress_recovered_gqa
from ..optimized.ordering_opt import recover_order_optimized
from ..optimized.polish import PolishReport, polish_model_gauss_newton
from .deep_attention import recover_attention_deep
from .ffn_r1sp import recover_ffn_r1sp
from .joint_g0 import refine_joint_g0


@dataclass
class R1SPExtractionResult(ExtractionResult):
    ffn_mode: str = ""
    polish_report: Optional[PolishReport] = None
    extra_diagnostics: Optional[dict] = None
    pre_polish_model: Optional[TransformerModelPy] = None
    B_af: Optional[np.ndarray] = None
    raw_M_OV: Optional[np.ndarray] = None
    raw_Wgate: Optional[np.ndarray] = None


def run_r1sp_extraction(
    oracle,
    force_ffn_mode: Optional[int] = None,
    activation: Optional[str] = None,
    unknown_rope: bool = False,
    polish: bool = True,
    polish_max_iters: int = 2000,
    polish_cg_iters: int = 120,
    enable_stage15: bool = True,
    enable_stage25: Optional[bool] = None,
    seed: int = 100,
) -> R1SPExtractionResult:
    """Run the full end-to-end R1SP cryptanalytic Transformer extraction pipeline."""
    cfg = oracle.config
    if cfg.has_final_norm or cfg.vocab_size > 0 or cfg.use_biases:
        raise ValueError(
            "run_r1sp_extraction supports bias-free residual-body Transformers (with optional GQA); "
            "for Final-RMSNorm, unembedding/logits, or additive biases, use run_optimized_extraction."
        )
    act = cfg.activation if activation is None else activation
    q_start = oracle.query_count
    t_start = time.perf_counter()

    # --- Stage 2: Attention Recovery (FIRST -> supplies M_OV_sum & free Stage-3 G1 cache!) ---
    q0 = oracle.query_count
    t0 = time.perf_counter()
    attn, cached_g1 = recover_attention_deep(
        oracle,
        unknown_rope=unknown_rope,
        capture_g1_for_ordering=True,
        seed=seed + 2,
    )
    t_attn = time.perf_counter() - t0
    q_attn = oracle.query_count - q0
    M_OV_sum = np.sum(attn.M_OV, axis=0)
    raw_M_OV = attn.M_OV.copy()
    if cfg.L >= 16:
        gc.collect()

    # --- Stage 1 (+ Stage 1.5 G0-GN-CG): R1SP Dual-Mode FFN Recovery ---
    q1 = oracle.query_count
    t1 = time.perf_counter()
    ffn = recover_ffn_r1sp(
        oracle,
        M_OV_sum=M_OV_sum,
        force_mode=force_ffn_mode,
        activation=act,
        enable_stage15=enable_stage15,
        seed=seed + 1,
    )
    t_ffn = time.perf_counter() - t1
    q_ffn = oracle.query_count - q1
    raw_Wgate = ffn.Wgate.copy()
    if cfg.L >= 16:
        gc.collect()

    # --- Stage 2.5: joint, layer-free G0 refinement of all heads and neurons ---
    if enable_stage25 is None:
        enable_stage25 = os.environ.get("TX_STAGE25", "1") == "1"
    q25, t25, s25 = oracle.query_count, time.perf_counter(), None
    if enable_stage25 and not unknown_rope:
        attn, ffn, s25 = refine_joint_g0(oracle, attn, ffn, act, seed=seed + 60)
        raw_M_OV, raw_Wgate = attn.M_OV.copy(), ffn.Wgate.copy()
    t_s25, q_s25 = time.perf_counter() - t25, oracle.query_count - q25

    # --- Stage 3: Activation-Invariant Delta-G1-even Layer Ordering ---
    q2 = oracle.query_count
    t2 = time.perf_counter()
    rec, B_af, diag_ord = recover_order_optimized(
        oracle, attn, ffn, cached_g1=cached_g1, seed=seed + 3
    )
    t_ord = time.perf_counter() - t2
    q_ord = oracle.query_count - q2

    # Optional GQA compression
    gqa_info = None
    if any(hkv < h for h, hkv in zip(cfg.H, cfg.H_kv)):
        rec, gqa_info = compress_recovered_gqa(rec, cfg.H_kv)

    # Snapshot pre-polish model BEFORE Stage 4 for independent pre-polish & topology evaluation!
    pre_polish_model = copy.deepcopy(rec)

    # --- Stage 4: Chunked Exact Full-Objective Normal-Scale (eta=1) Polish ---
    t_pol = 0.0
    q_pol = 0
    prep = None
    if polish:
        q3 = oracle.query_count
        t3 = time.perf_counter()
        rec, prep = polish_model_gauss_newton(
            oracle,
            rec,
            max_iters=polish_max_iters,
            cg_max_iters=polish_cg_iters,
            optimize_rope=unknown_rope,
            seed=seed + 4,
        )
        t_pol = time.perf_counter() - t3
        q_pol = oracle.query_count - q3

    t_total = time.perf_counter() - t_start
    return R1SPExtractionResult(
        recovered=rec,
        total_time_s=t_total,
        stage_times_s={"attn": t_attn, "ffn": t_ffn, "s25": t_s25, "ord": t_ord, "polish": t_pol},
        total_queries=oracle.query_count - q_start,
        stage_queries={"attn": q_attn, "ffn": q_ffn, "s25": q_s25, "ord": q_ord, "polish": q_pol},
        peak_rss_mb=peak_rss_mb(),
        k_used=ffn.k_used,
        ffn_mode=str(ffn.diagnostics.get("mode", "")),
        polish_report=prep,
        extra_diagnostics={
            "attn": attn.diagnostics,
            "ffn": ffn.diagnostics,
            "ord": diag_ord,
            "s25": s25,
            "gqa": gqa_info,
        },
        pre_polish_model=pre_polish_model,
        B_af=B_af,
        raw_M_OV=raw_M_OV,
        raw_Wgate=raw_Wgate,
    )
