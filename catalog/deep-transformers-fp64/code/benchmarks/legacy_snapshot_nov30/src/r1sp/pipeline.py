"""Unified End-to-End R1SP (Rank-1 Differential Subspace Pursuit) Extraction Pipeline.

Replaces Lin et al.'s (2026) 3rd-order spherical cubic + D_4(k) polynomial prolongation +
coordinate-subset stitching with low-order R1SP:
  - Stage 2 (Attention): Opt 2A/2B/2C (captures antipodal G1 cache for Stage 3 -> 0 extra queries)
  - Stage 1 (FFN):       R1SP Dual-Mode (Mode 1 Pure 1st-Order Jacobian OR Mode 2 2nd-Order Hessian
                         + Free 1st-Order Linear Solve); supports BOTH SwiGLU (SiLU) and GeGLU (GELU)!
  - Stage 3 (Ordering):  Delta-G1-even (activation-invariant for SiLU & GELU, 0 extra queries!)
  - Stage 4 (Polish):    Opt 4C Matrix-Free Normal-Scale (eta=1) Damped Gauss-Newton (SiLU & GELU!)
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..baseline.pipeline import ExtractionResult
from ..oracle import peak_rss_mb
from ..optimized.attention_opt import recover_attention_optimized
from ..optimized.extensions import compress_recovered_gqa
from ..optimized.ordering_opt import recover_order_optimized
from ..optimized.polish import PolishReport, polish_model_gauss_newton
from .deep_attention import recover_attention_deep
from .ffn_r1sp import recover_ffn_r1sp


@dataclass
class R1SPExtractionResult(ExtractionResult):
    ffn_mode: str = ""
    polish_report: Optional[PolishReport] = None
    extra_diagnostics: Optional[dict] = None


def run_r1sp_extraction(
    oracle,
    force_ffn_mode: Optional[int] = None,
    activation: Optional[str] = None,
    unknown_rope: bool = False,
    polish: bool = True,
    polish_max_iters: int = 2000,
    polish_cg_iters: int = 120,
    seed: int = 100,
) -> R1SPExtractionResult:
    """Run the full end-to-end R1SP cryptanalytic Transformer extraction pipeline."""
    cfg = oracle.config
    act = cfg.activation if activation is None else activation
    oracle.reset_query_count()
    t_start = time.perf_counter()

    # --- Stage 2: Attention Recovery (FIRST -> supplies M_OV_sum & free Stage-3 G1 cache!) ---
    # Auto-select LR-OV + Projected-T Deep Attention when H >= 12 and rank-dh pursuit applies
    # (100x+ faster & kappa ~ 5 vs Exact-DMD eigenvalue crowding on L = 8..64+ deep models!).
    d_y_req = 8 if (cfg.d >= 64 and cfg.total_heads > 48) else (6 if (cfg.d >= 32 and cfg.total_heads > 20) else 4)
    use_deep_attn = (
        (not cfg.has_final_norm)
        and (cfg.vocab_size == 0)
        and (cfg.total_heads >= 12)
        and (cfg.total_heads <= cfg.d)
        and (cfg.d >= 24)
        and (cfg.d_head + d_y_req + 4 <= cfg.d)
        and (cfg.total_heads <= 0.65 * (cfg.d - cfg.d_head) * (cfg.d - d_y_req - cfg.d_head))
    )
    q0 = oracle.query_count
    t0 = time.perf_counter()
    if use_deep_attn:
        attn, cached_g1 = recover_attention_deep(
            oracle,
            unknown_rope=unknown_rope,
            capture_g1_for_ordering=True,
            seed=seed + 2,
        )
    else:
        attn, cached_g1 = recover_attention_optimized(
            oracle,
            unknown_rope=unknown_rope,
            capture_g1_for_ordering=True,
            seed=seed + 2,
        )
    t_attn = time.perf_counter() - t0
    q_attn = oracle.query_count - q0
    M_OV_sum = np.sum(attn.M_OV, axis=0)
    if cfg.L >= 16:
        gc.collect()

    # --- Stage 1: R1SP Low-Order FFN Recovery (Mode 1 1st-Order OR Mode 2 2nd-Order + Free J1) ---
    q1 = oracle.query_count
    t1 = time.perf_counter()
    ffn = recover_ffn_r1sp(
        oracle,
        M_OV_sum=M_OV_sum,
        force_mode=force_ffn_mode,
        activation=act,
        seed=seed + 1,
    )
    t_ffn = time.perf_counter() - t1
    q_ffn = oracle.query_count - q1
    if cfg.L >= 16:
        gc.collect()

    # --- Stage 3: Activation-Invariant Delta-G1-even Layer Ordering (0 extra queries!) ---
    q2 = oracle.query_count
    t2 = time.perf_counter()
    rec, _, diag_ord = recover_order_optimized(
        oracle, attn, ffn, cached_g1=cached_g1, seed=seed + 3
    )
    t_ord = time.perf_counter() - t2
    q_ord = oracle.query_count - q2

    # Optional GQA compression
    gqa_info = None
    if any(hkv < h for h, hkv in zip(cfg.H, cfg.H_kv)):
        rec, gqa_info = compress_recovered_gqa(rec, cfg.H_kv)

    # --- Stage 4: Matrix-Free Normal-Scale (eta=1) Damped Gauss-Newton Polishing ---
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
        stage_times_s={"attn": t_attn, "ffn": t_ffn, "ord": t_ord, "polish": t_pol},
        total_queries=oracle.query_count,
        stage_queries={"attn": q_attn, "ffn": q_ffn, "ord": q_ord, "polish": q_pol},
        peak_rss_mb=peak_rss_mb(),
        k_used=ffn.k_used,
        ffn_mode=str(ffn.diagnostics.get("mode", "")),
        polish_report=prep,
        extra_diagnostics={
            "attn": attn.diagnostics,
            "ffn": ffn.diagnostics,
            "ord": diag_ord,
            "gqa": gqa_info,
        },
    )
