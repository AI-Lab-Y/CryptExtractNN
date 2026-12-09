"""Complete faithful baseline extraction pipeline (Lin et al., 2026)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from ..model import TransformerModelPy
from ..oracle import TransformerOracle, peak_rss_mb
from .attention import RecoveredAttentionHeads, recover_attention_baseline
from .ffn import RecoveredFFNUnits, recover_ffn_baseline
from .ordering import recover_order_baseline


@dataclass
class ExtractionResult:
    recovered: TransformerModelPy
    total_time_s: float
    stage_times_s: dict
    total_queries: int
    stage_queries: dict
    peak_rss_mb: float
    k_used: int


def run_baseline_extraction(
    oracle: TransformerOracle,
    k: Optional[int] = None,
    q_cubic: int = 8,
    tau_cubic: float = 1e-3,
    tau_jac: float = 1e-5,
    use_prefix_reuse: bool = False,
    seed: int = 100,
) -> ExtractionResult:
    """Run all three baseline stages (FFN, Attention, Layer Ordering)."""
    oracle.reset_query_count()
    t_start = time.perf_counter()

    # Stage 1: FFN
    q0 = oracle.query_count
    t0 = time.perf_counter()
    ffn = recover_ffn_baseline(oracle, k=k, q_cubic=q_cubic, tau_cubic=tau_cubic, seed=seed + 1)
    t_ffn = time.perf_counter() - t0
    q_ffn = oracle.query_count - q0

    # Stage 2: Attention
    q1 = oracle.query_count
    t1 = time.perf_counter()
    attn = recover_attention_baseline(
        oracle, tau_jac=tau_jac, seed=seed + 2, use_prefix_reuse=use_prefix_reuse
    )
    t_attn = time.perf_counter() - t1
    q_attn = oracle.query_count - q1

    # Stage 3: Layer ordering
    q2 = oracle.query_count
    t2 = time.perf_counter()
    recovered, _ = recover_order_baseline(oracle, attn, ffn, seed=seed + 3)
    t_ord = time.perf_counter() - t2
    q_ord = oracle.query_count - q2

    t_total = time.perf_counter() - t_start
    return ExtractionResult(
        recovered=recovered,
        total_time_s=t_total,
        stage_times_s={"ffn": t_ffn, "attn": t_attn, "ord": t_ord},
        total_queries=oracle.query_count,
        stage_queries={"ffn": q_ffn, "attn": q_attn, "ord": q_ord},
        peak_rss_mb=peak_rss_mb(),
        k_used=ffn.k_used,
    )
