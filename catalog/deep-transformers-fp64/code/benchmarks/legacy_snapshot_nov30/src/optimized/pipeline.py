"""Unified Optimized End-to-End Extraction Pipeline (Baseline + All Optimizations & Extensions)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..baseline.pipeline import ExtractionResult
from ..model import TransformerModelPy
from ..oracle import TransformerOracle, peak_rss_mb
from .attention_opt import recover_attention_optimized
from .extensions import compress_recovered_gqa, extract_biased_transformer, extract_final_norm_logits
from .ffn_opt import recover_ffn_optimized, recover_ffn_quintic
from .ordering_opt import recover_order_optimized
from .polish import PolishReport, polish_model_gauss_newton


@dataclass
class OptimizedExtractionResult(ExtractionResult):
    polish_report: Optional[PolishReport] = None
    extra_diagnostics: Optional[dict] = None


def run_optimized_extraction(
    oracle: TransformerOracle,
    k: Optional[int] = None,
    single_set_ffn: bool = True,
    use_quintic_ffn: bool = False,
    unknown_rope: bool = False,
    polish: bool = True,
    polish_max_iters: int = 2000,
    polish_cg_iters: int = 120,
    seed: int = 100,
) -> OptimizedExtractionResult:
    """Unified optimized pipeline that automatically handles:
      - Standard bias-free multilayer Transformers (in dd106 OR pure binary64!)
      - H > d (via Opt 2C Complexified RoPE-block rank-2 factorization)
      - 2*d_head > d+1 (via Opt 2B Lag-2 M_2 / Opt 2C)
      - m > m_max^{(3->4)} (via Opt 1D Quintic 5->6 prolongation)
      - Final RMSNorm + learned gain + Unembedding Logits (Ext 5A)
      - GQA automatic group discovery & compression (Ext 5B-i)
      - Additive biases on all projections (Ext 5B-ii)
      - Unknown RoPE frequencies (Ext 5C)
    """
    cfg = oracle.config
    oracle.reset_query_count()
    t_start = time.perf_counter()

    # Dispatch specialized extension paths if Final-RMSNorm/Logits or Biases
    if cfg.has_final_norm or cfg.vocab_size > 0:
        rec, info = extract_final_norm_logits(oracle, k=k, polish=polish, seed=seed)
        return OptimizedExtractionResult(
            recovered=rec,
            total_time_s=time.perf_counter() - t_start,
            stage_times_s={"all": time.perf_counter() - t_start},
            total_queries=oracle.query_count,
            stage_queries={"all": oracle.query_count},
            peak_rss_mb=peak_rss_mb(),
            k_used=k or 0,
            polish_report=info.get("polish"),
            extra_diagnostics=info,
        )

    if cfg.use_biases:
        rec, info = extract_biased_transformer(oracle, k=k, polish=polish, seed=seed)
        return OptimizedExtractionResult(
            recovered=rec,
            total_time_s=time.perf_counter() - t_start,
            stage_times_s={"all": time.perf_counter() - t_start},
            total_queries=oracle.query_count,
            stage_queries={"all": oracle.query_count},
            peak_rss_mb=peak_rss_mb(),
            k_used=k or 0,
            polish_report=info.get("polish"),
            extra_diagnostics=info,
        )

    # --- Standard / Beyond-Barrier / GQA / Unknown-RoPE Path ---
    # Run Stage 2 (Attention) FIRST so:
    #   (a) M_OV_sum is available for Opt 1A-ii tanh scale refinement in Stage 1 (zero extra queries!),
    #   (b) CachedAntipodalG1 is captured for Stage 3 (zero/minimal extra queries!).
    q0 = oracle.query_count
    t0 = time.perf_counter()
    attn, cached_g1 = recover_attention_optimized(
        oracle,
        unknown_rope=unknown_rope,
        capture_g1_for_ordering=True,
        seed=seed + 2,
    )
    t_attn = time.perf_counter() - t0
    q_attn = oracle.query_count - q0
    M_OV_sum = np.sum(attn.M_OV, axis=0)

    # Stage 1 (FFN): auto-switch to Opt 1D Quintic 5->6 if m exceeds cubic capacity!
    from ..baseline.poly_utils import max_m_cubic
    need_quintic = use_quintic_ffn or (cfg.total_ffn > max_m_cubic(cfg.d - 2))
    q1 = oracle.query_count
    t1 = time.perf_counter()
    if need_quintic:
        ffn = recover_ffn_quintic(
            oracle, k=k, M_OV_sum=(M_OV_sum if oracle.prec_mode > 0 else None), seed=seed + 1
        )
    else:
        ffn = recover_ffn_optimized(
            oracle,
            k=k,
            single_set_mode=single_set_ffn,
            M_OV_sum=(M_OV_sum if oracle.prec_mode > 0 else None),
            seed=seed + 1,
        )
    t_ffn = time.perf_counter() - t1
    q_ffn = oracle.query_count - q1

    # Stage 3 (Ordering via Delta-G1-even, reusing cached_g1 from Stage 2!)
    q2 = oracle.query_count
    t2 = time.perf_counter()
    rec, _, diag_ord = recover_order_optimized(
        oracle, attn, ffn, cached_g1=cached_g1, seed=seed + 3
    )
    t_ord = time.perf_counter() - t2
    q_ord = oracle.query_count - q2

    # Optional Ext 5B-i: GQA compression if H_kv < H
    gqa_info = None
    if any(hkv < h for h, hkv in zip(cfg.H, cfg.H_kv)):
        rec, gqa_info = compress_recovered_gqa(rec, cfg.H_kv)

    # Stage 4 (Opt 4C): Matrix-free normal-scale Gauss-Newton polishing!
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
    return OptimizedExtractionResult(
        recovered=rec,
        total_time_s=t_total,
        stage_times_s={"attn": t_attn, "ffn": t_ffn, "ord": t_ord, "polish": t_pol},
        total_queries=oracle.query_count,
        stage_queries={"attn": q_attn, "ffn": q_ffn, "ord": q_ord, "polish": q_pol},
        peak_rss_mb=peak_rss_mb(),
        k_used=ffn.k_used,
        polish_report=prep,
        extra_diagnostics={"attn": attn.diagnostics, "ffn": ffn.diagnostics, "ord": diag_ord, "gqa": gqa_info},
    )
