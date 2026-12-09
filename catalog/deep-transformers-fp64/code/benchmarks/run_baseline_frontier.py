"""Part 1 Benchmark: Exact Normal-Architecture Depth Frontier of LITERAL Unmodified Previous Methods
under 64-bit (binary64) vs. 128-bit (dd106 & MPFR-113).

ZERO hand-reconstructed hybrids! Executes the LITERAL, UNTOUCHED pre-overhaul repository snapshot
at `/Users/jiamingliu/Desktop/tmp/practical-llm-extraction/` (Nov 30 05:39, untouched `src/` and
`csrc/libtransformer_oracle.dylib`) in a clean isolated extraction subprocess, saves extracted
pre-polish and post-polish weights plus `B_af`, `raw_M_OV`, `raw_Wgate` to a temporary archive,
and scores them with the CURRENT strict audited evaluator (`src/alignment.py`, `n_test=1,220`
sealed corpus lengths 1..11 scales 0.17..6, layer-agnostic `verify_topology_agnostic`).

Strictly enforces normal Transformer geometry on EVERY cell:
    H_1 * d_head == d   AND   d_ffn > d
(ZERO contracting bottlenecks!).

Strict Pass Gate (identical to Part 2 `benchmarks/run_deep_scaling.py`):
    topology_exact (pre & post) == True,  bin_dev <= 1e-2,  post E_out <= 1e-5,  post E_param <= 1e-5.
Timeouts are explicitly classified as `timeout` (accuracy UNMEASURED, NEVER counted as accuracy failure).

Saves immutable append-only attempt logs to:
  - benchmarks/results/baseline_frontier_attempts.jsonl
and strict current-provenance-only manifest summaries (NEVER publishing stale passes!) to:
  - benchmarks/results/baseline_frontier.{json,md}
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Dict, List, Optional, Tuple
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Immutable read-only byte-for-byte Nov 30 pre-overhaul snapshot (copied from
# /Users/jiamingliu/Desktop/tmp/practical-llm-extraction/{src/{__init__,model,oracle,baseline,optimized,r1sp},csrc/{transformer_oracle.c,libtransformer_oracle.dylib}})
# isolated from unrelated active workspaces so provenance never drifts mid-run.
LEGACY_REPO = os.path.join(REPO_ROOT, "benchmarks", "legacy_snapshot_nov30")


# =============================================================================
# Isolated Legacy Extraction Mode (runs ONLY with sys.path[0] == LEGACY_REPO!)
# =============================================================================

def _pack_model_arrays(mdl, prefix: str, out: dict) -> None:
    out[f"{prefix}_rope_theta"] = np.asarray(mdl.config.rope_theta, dtype=np.float64)
    for l, lw in enumerate(mdl.layers):
        out[f"{prefix}_L{l}_WQ"] = np.asarray(lw.WQ, dtype=np.float64)
        out[f"{prefix}_L{l}_WK"] = np.asarray(lw.WK, dtype=np.float64)
        out[f"{prefix}_L{l}_WV"] = np.asarray(lw.WV, dtype=np.float64)
        out[f"{prefix}_L{l}_WO"] = np.asarray(lw.WO, dtype=np.float64)
        out[f"{prefix}_L{l}_Wgate"] = np.asarray(lw.Wgate, dtype=np.float64)
        out[f"{prefix}_L{l}_Wup"] = np.asarray(lw.Wup, dtype=np.float64)
        out[f"{prefix}_L{l}_Wdown"] = np.asarray(lw.Wdown, dtype=np.float64)


def _run_legacy_extract_main(args_json: str, out_npz: str, out_meta: str) -> None:
    """Runs strictly inside LEGACY_REPO without importing any module from current REPO_ROOT."""
    spec = json.loads(args_json)
    method = spec["method"]
    L, d, H1, dh, df = spec["arch"]
    pm = int(spec["prec_mode"])
    target_seed = int(spec["target_seed"])
    solver_seed = int(spec["solver_seed"])
    pol_iters = int(spec["pol_iters"])
    cg_iters = int(spec["cg_iters"])

    # Strictly import ONLY from LEGACY_REPO
    sys.path = [LEGACY_REPO] + [p for p in sys.path if os.path.abspath(p) != os.path.abspath(REPO_ROOT)]
    from src.model import TransformerConfig, TransformerModelPy
    from src.oracle import TransformerOracle, chebyshev_scales, peak_rss_mb
    from src.baseline.ffn import recover_ffn_baseline
    from src.baseline.attention import recover_attention_baseline
    from src.baseline.ordering import recover_order_baseline
    from src.baseline.poly_utils import max_m_cubic
    from src.optimized.attention_opt import recover_attention_optimized
    from src.optimized.ffn_opt import recover_ffn_optimized, recover_ffn_quintic
    from src.optimized.ordering_opt import recover_order_optimized
    from src.optimized.polish import polish_model_gauss_newton
    from src.r1sp.deep_attention import recover_attention_deep
    from src.r1sp.ffn_r1sp import recover_ffn_r1sp

    cfg = TransformerConfig.uniform(L, d, H1, dh, df)
    mdl = TransformerModelPy.random(cfg, seed=target_seed)
    H_tot = cfg.total_heads
    m_tot = cfg.total_ffn

    # Match historical Lin-Opt f64 scale schedule for L <= 4 (benchmarks/run_comparison.py:92)
    etas_override = None
    if method == "lin_opt" and pm == 0 and L <= 4:
        etas_override = chebyshev_scales(6, 150.0, 1200.0)

    orc = TransformerOracle(mdl, prec_mode=pm, etas=etas_override, num_threads=12)
    try:
        orc.reset_query_count()
        t_all = time.perf_counter()

        if method == "lin_baseline":
            # Historical Lin et al. (2026) baseline settings (run_comparison.py:55)
            tau_jac = 1e-6 if pm >= 1 else 1e-5
            t0 = time.perf_counter(); q0 = orc.query_count
            ffn = recover_ffn_baseline(orc, q_cubic=8, tau_cubic=1e-3, seed=solver_seed + 1)
            t_ffn, q_ffn = time.perf_counter() - t0, orc.query_count - q0

            t1 = time.perf_counter(); q1 = orc.query_count
            attn = recover_attention_baseline(orc, tau_jac=tau_jac, seed=solver_seed + 2)
            t_attn, q_attn = time.perf_counter() - t1, orc.query_count - q1

            t2 = time.perf_counter(); q2 = orc.query_count
            pre_mdl, B_full = recover_order_baseline(orc, attn, ffn, seed=solver_seed + 3)
            t_ord, q_ord = time.perf_counter() - t2, orc.query_count - q2
            # Extract the exact head-to-FFN slice [H, m] from the (H+m) x (H+m) matrix!
            B_af = np.asarray(B_full[:H_tot, H_tot : H_tot + m_tot], dtype=np.float64)
            post_mdl = pre_mdl
            t_pol, q_pol = 0.0, 0
            ffn_mode = "lin_cubic_d3d4"
            qk_method = "lin_single_lag"

        elif method == "lin_opt":
            t0 = time.perf_counter(); q0 = orc.query_count
            attn, cached_g1 = recover_attention_optimized(
                orc, unknown_rope=False, capture_g1_for_ordering=True, seed=solver_seed + 2
            )
            t_attn, q_attn = time.perf_counter() - t0, orc.query_count - q0
            M_OV_sum = np.sum(attn.M_OV, axis=0)

            t1 = time.perf_counter(); q1 = orc.query_count
            if m_tot > max_m_cubic(d - 2):
                ffn = recover_ffn_quintic(orc, M_OV_sum=(M_OV_sum if pm > 0 else None), seed=solver_seed + 1)
                ffn_mode = "lin_opt_quintic_5to6"
            else:
                ffn = recover_ffn_optimized(
                    orc, single_set_mode=True, M_OV_sum=(M_OV_sum if pm > 0 else None), seed=solver_seed + 1
                )
                ffn_mode = "lin_opt_cubic_3to4"
            t_ffn, q_ffn = time.perf_counter() - t1, orc.query_count - q1

            t2 = time.perf_counter(); q2 = orc.query_count
            pre_mdl, B_af, _ = recover_order_optimized(orc, attn, ffn, cached_g1=cached_g1, seed=solver_seed + 3)
            t_ord, q_ord = time.perf_counter() - t2, orc.query_count - q2

            t3 = time.perf_counter(); q3 = orc.query_count
            post_mdl, _ = polish_model_gauss_newton(
                orc, pre_mdl, max_iters=pol_iters, cg_max_iters=cg_iters, seed=solver_seed + 4
            )
            t_pol, q_pol = time.perf_counter() - t3, orc.query_count - q3
            qk_method = str(attn.diagnostics.get("qk_method", "opt_qk"))

        elif method == "r1sp_v1":
            # Exact literal dispatch from LEGACY_REPO/src/r1sp/pipeline.py lines 52-115!
            d_y_req = 8 if (d >= 64 and H_tot > 48) else (6 if (d >= 32 and H_tot > 20) else 4)
            use_deep_attn = (
                (H_tot >= 12)
                and (H_tot <= d)
                and (d >= 24)
                and (dh + d_y_req + 4 <= d)
                and (H_tot <= 0.65 * (d - dh) * (d - d_y_req - dh))
            )
            t0 = time.perf_counter(); q0 = orc.query_count
            if use_deep_attn:
                attn, cached_g1 = recover_attention_deep(
                    orc, unknown_rope=False, capture_g1_for_ordering=True, seed=solver_seed + 2
                )
            else:
                attn, cached_g1 = recover_attention_optimized(
                    orc, unknown_rope=False, capture_g1_for_ordering=True, seed=solver_seed + 2
                )
            t_attn, q_attn = time.perf_counter() - t0, orc.query_count - q0
            M_OV_sum = np.sum(attn.M_OV, axis=0)
            if L >= 16:
                gc.collect()

            t1 = time.perf_counter(); q1 = orc.query_count
            ffn = recover_ffn_r1sp(orc, M_OV_sum=M_OV_sum, activation="silu", seed=solver_seed + 1)
            t_ffn, q_ffn = time.perf_counter() - t1, orc.query_count - q1
            if L >= 16:
                gc.collect()

            t2 = time.perf_counter(); q2 = orc.query_count
            pre_mdl, B_af, _ = recover_order_optimized(orc, attn, ffn, cached_g1=cached_g1, seed=solver_seed + 3)
            t_ord, q_ord = time.perf_counter() - t2, orc.query_count - q2

            t3 = time.perf_counter(); q3 = orc.query_count
            if pol_iters > 0:
                post_mdl, _ = polish_model_gauss_newton(
                    orc, pre_mdl, max_iters=pol_iters, cg_max_iters=cg_iters, seed=solver_seed + 4
                )
            else:
                post_mdl = pre_mdl
            t_pol, q_pol = time.perf_counter() - t3, orc.query_count - q3
            ffn_mode = str(ffn.diagnostics.get("mode", "r1sp_v1"))
            qk_method = str(attn.diagnostics.get("qk_method", "deep_attn" if use_deep_attn else "opt_qk"))
        else:
            raise ValueError(f"Unknown method: {method}")

        extraction_time_s = round(time.perf_counter() - t_all, 3)
        arrs = {
            "B_af": np.asarray(B_af, dtype=np.float64),
            "raw_M_OV": np.asarray(attn.M_OV, dtype=np.float64),
            "raw_Wgate": np.asarray(ffn.Wgate, dtype=np.float64),
        }
        _pack_model_arrays(pre_mdl, "pre", arrs)
        _pack_model_arrays(post_mdl, "post", arrs)
        np.savez(out_npz, **arrs)

        meta = {
            "status": "ok",
            "ffn_mode": ffn_mode,
            "qk_method": qk_method,
            "queries": int(orc.query_count),
            "stage_queries": {"attn": int(q_attn), "ffn": int(q_ffn), "ord": int(q_ord), "polish": int(q_pol)},
            "extraction_time_s": extraction_time_s,
            "stage_times_s": {
                "attn": round(t_attn, 3), "ffn": round(t_ffn, 3),
                "ord": round(t_ord, 3), "polish": round(t_pol, 3),
            },
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }
        with open(out_meta, "w") as f:
            json.dump(meta, f)
    finally:
        orc.close()


# Dispatch early if invoked as --legacy-extract BEFORE importing anything from REPO_ROOT!
if __name__ == "__main__" and len(sys.argv) >= 5 and sys.argv[1] == "--legacy-extract":
    _run_legacy_extract_main(sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0)


# =============================================================================
# Parent / Scorer Mode (uses CURRENT strict audited evaluator & provenance!)
# =============================================================================

sys.path.insert(0, REPO_ROOT)

from src.alignment import align_and_evaluate, generate_eval_corpus, verify_topology_agnostic
from src.baseline.poly_utils import max_m_cubic
from src.model import LayerWeights, TransformerConfig, TransformerModelPy


# =============================================================================
# Frozen Part 1 Normal-Architecture Baseline Frontier Matrix
# Format: (case_id, series, method, (L, d, H1, dh, df), prec_mode, pol_iters, cg_iters, seeds, timeout_s)
# Polish budgets match Part 2 (run_deep_scaling.py) apples-to-apples!
# Timeouts apply ONLY to extraction; evaluation runs untimed after extraction completes.
# =============================================================================

BASELINE_FRONTIER_CASES = [
    # --- Series 1: Table 5 Normal Mode 2 Continuation (L, 20, 2, 10, 40) [2.0x FFN, H1*dh==20==d] ---
    # 1A. Original Lin et al. (2026) baseline (cubic D3->D4, no polish; max_m_cubic(18)=418, H<=20 -> feasible through L=10, infeasible at L=12!)
    ("S1_linbase_2L_f64",     "S1", "lin_baseline", (2,  20, 2, 10, 40), 0,    0,   0, [42, 1000],  600),
    ("S1_linbase_4L_f64",     "S1", "lin_baseline", (4,  20, 2, 10, 40), 0,    0,   0, [42, 1000],  600),
    ("S1_linbase_6L_f64",     "S1", "lin_baseline", (6,  20, 2, 10, 40), 0,    0,   0, [42, 1000],  900),
    ("S1_linbase_4L_dd106",   "S1", "lin_baseline", (4,  20, 2, 10, 40), 1,    0,   0, [42, 1000],  900),
    ("S1_linbase_6L_dd106",   "S1", "lin_baseline", (6,  20, 2, 10, 40), 1,    0,   0, [42, 1000], 1200),
    ("S1_linbase_6L_mpfr113", "S1", "lin_baseline", (6,  20, 2, 10, 40), 2,    0,   0, [42],       1800),
    ("S1_linbase_8L_dd106",   "S1", "lin_baseline", (8,  20, 2, 10, 40), 1,    0,   0, [42],       1800),
    ("S1_linbase_10L_dd106",  "S1", "lin_baseline", (10, 20, 2, 10, 40), 1,    0,   0, [42],       1800),
    ("S1_linbase_12L_dd106",  "S1", "lin_baseline", (12, 20, 2, 10, 40), 1,    0,   0, [42],        600),

    # 1B. Unmodified Lin-Opt (common-budget polish matched to Part 2; 12L exercises quintic 5->6 since m=480>418 & Opt 2C since H=24>20!)
    ("S1_linopt_2L_f64",      "S1", "lin_opt",      (2,  20, 2, 10, 40), 0, 1200, 100, [42, 1000],  600),
    ("S1_linopt_4L_f64",      "S1", "lin_opt",      (4,  20, 2, 10, 40), 0, 1200, 100, [42, 1000],  900),
    ("S1_linopt_6L_f64",      "S1", "lin_opt",      (6,  20, 2, 10, 40), 0, 1200, 100, [42, 1000], 1200),
    ("S1_linopt_4L_dd106",    "S1", "lin_opt",      (4,  20, 2, 10, 40), 1,  400,  60, [42, 1000],  900),
    ("S1_linopt_6L_dd106",    "S1", "lin_opt",      (6,  20, 2, 10, 40), 1,  400,  60, [42, 1000], 1200),
    ("S1_linopt_6L_mpfr113",  "S1", "lin_opt",      (6,  20, 2, 10, 40), 2,  400,  60, [42],       1800),
    ("S1_linopt_8L_dd106",    "S1", "lin_opt",      (8,  20, 2, 10, 40), 1,  400,  60, [42],       1800),
    ("S1_linopt_10L_dd106",   "S1", "lin_opt",      (10, 20, 2, 10, 40), 1,  400,  60, [42],       1800),
    ("S1_linopt_12L_dd106",   "S1", "lin_opt",      (12, 20, 2, 10, 40), 1,  400,  60, [42],       1800),

    # 1C. Literal Unmodified Pre-Overhaul R1SP v1 (64-bit vs dd106 vs MPFR-113)
    ("S1_v1_4L_f64",          "S1", "r1sp_v1",      (4,  20, 2, 10, 40), 0, 1200, 100, [42, 1000],  900),
    ("S1_v1_6L_f64",          "S1", "r1sp_v1",      (6,  20, 2, 10, 40), 0, 1200, 100, [42, 1000],  900),
    ("S1_v1_8L_f64",          "S1", "r1sp_v1",      (8,  20, 2, 10, 40), 0, 1200, 100, [42, 1000],  900),
    ("S1_v1_10L_f64",         "S1", "r1sp_v1",      (10, 20, 2, 10, 40), 0, 1200, 100, [42, 1000],  900),
    ("S1_v1_12L_f64",         "S1", "r1sp_v1",      (12, 20, 2, 10, 40), 0, 1200, 100, [42, 1000], 1200),
    ("S1_v1_6L_dd106",        "S1", "r1sp_v1",      (6,  20, 2, 10, 40), 1,  400,  60, [42, 1000],  900),
    ("S1_v1_8L_dd106",        "S1", "r1sp_v1",      (8,  20, 2, 10, 40), 1,  400,  60, [42, 1000],  900),
    ("S1_v1_10L_dd106",       "S1", "r1sp_v1",      (10, 20, 2, 10, 40), 1,  400,  60, [42, 1000], 1200),
    ("S1_v1_12L_dd106",       "S1", "r1sp_v1",      (12, 20, 2, 10, 40), 1,  400,  60, [42, 1000], 1200),
    ("S1_v1_14L_dd106",       "S1", "r1sp_v1",      (14, 20, 2, 10, 40), 1,  400,  60, [42],       1800),
    ("S1_v1_10L_mpfr113",     "S1", "r1sp_v1",      (10, 20, 2, 10, 40), 2,  400,  60, [42],       1800),
    ("S1_v1_12L_mpfr113",     "S1", "r1sp_v1",      (12, 20, 2, 10, 40), 2,  400,  60, [42],       1800),

    # --- Series 2: Standard-Width Normal Mode 1 (L, 64, 4, 16, 96) [1.5x FFN, H1*dh==64==d] ---
    # Polish budget matches Part 2 B_*_d64_1p5x (800/80 in f64)!
    ("S2_v1_4L_d64_f64",      "S2", "r1sp_v1",      (4,  64, 4, 16,  96), 0, 800,  80, [1000, 1001],  900),
    ("S2_v1_8L_d64_f64",      "S2", "r1sp_v1",      (8,  64, 4, 16,  96), 0, 800,  80, [1000, 1001], 1200),
    ("S2_v1_10L_d64_f64",     "S2", "r1sp_v1",      (10, 64, 4, 16,  96), 0, 800,  80, [1000],       1200),
    ("S2_v1_12L_d64_f64",     "S2", "r1sp_v1",      (12, 64, 4, 16,  96), 0, 800,  80, [1000],       1500),
    ("S2_v1_4L_d64_dd106",    "S2", "r1sp_v1",      (4,  64, 4, 16,  96), 1, 300,  40, [1000],       1200),
    ("S2_v1_8L_d64_dd106",    "S2", "r1sp_v1",      (8,  64, 4, 16,  96), 1, 300,  40, [1000],       1800),
    ("S2_v1_12L_d64_dd106",   "S2", "r1sp_v1",      (12, 64, 4, 16,  96), 1, 300,  40, [1000],       1800),

    # --- Series 3: Realistic-Head Normal Mode 1 (L, 128, 4, 32, 256) [2.0x FFN, d_head=32 RoPE wall!] ---
    ("S3_v1_4L_dh32_f64",     "S3", "r1sp_v1",      (4, 128, 4, 32, 256), 0, 400,  50, [1000],       1200),
    ("S3_v1_8L_dh32_f64",     "S3", "r1sp_v1",      (8, 128, 4, 32, 256), 0, 400,  50, [1000],       1500),
    ("S3_v1_4L_dh32_dd106",   "S3", "r1sp_v1",      (4, 128, 4, 32, 256), 1, 250,  40, [1000],       1800),
    ("S3_v1_8L_dh32_dd106",   "S3", "r1sp_v1",      (8, 128, 4, 32, 256), 1, 250,  40, [1000],       2400),

    # --- Series 4: Wide Normal Mode 1 up to H == d (L, 128, 8, 16, 256) [2.0x FFN, H=d at L=16] ---
    ("S4_v1_8L_d128_f64",     "S4", "r1sp_v1",      (8,  128, 8, 16, 256), 0, 400, 50, [1000],       1500),
    ("S4_v1_12L_d128_f64",    "S4", "r1sp_v1",      (12, 128, 8, 16, 256), 0, 400, 50, [1000],       1800),
    ("S4_v1_16L_d128_f64",    "S4", "r1sp_v1",      (16, 128, 8, 16, 256), 0, 300, 40, [1000],       2400),
    ("S4_v1_8L_d128_dd106",   "S4", "r1sp_v1",      (8,  128, 8, 16, 256), 1, 250, 40, [1000],       2400),
]

for _cid, _ser, _mth, (_L, _d, _H1, _dh, _df), *_ in BASELINE_FRONTIER_CASES:
    if _H1 * _dh != _d:
        raise ValueError(f"Case {_cid} violates H1*dh == d: {_H1}*{_dh} != {_d}")
    if _df <= _d:
        raise ValueError(f"Case {_cid} violates d_ffn > d: {_df} <= {_d}")

CASE_MAP = {c[0]: c for c in BASELINE_FRONTIER_CASES}
SOLVER_SEED_FIXED = 777
PREC_LABELS = {0: "pure_f64", 1: "dd106", 2: "mpfr113"}


def _count_params(cfg: TransformerConfig) -> int:
    return sum(
        (cfg.H[l] + 2 * cfg.H_kv[l] + cfg.H[l]) * cfg.d_head * cfg.d + 3 * cfg.d_ffn[l] * cfg.d
        for l in range(cfg.L)
    )


def _hash_tree(root: str, patterns: List[str]) -> str:
    h = hashlib.sha256()
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(root, pat), recursive=True))
    for p in sorted(set(files)):
        if os.path.isfile(p):
            h.update(os.path.relpath(p, root).encode("utf-8"))
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def _compute_provenance() -> dict:
    if not os.path.isdir(LEGACY_REPO):
        raise FileNotFoundError(f"Untouched pre-overhaul snapshot missing at {LEGACY_REPO}")
    legacy_src_sha = _hash_tree(LEGACY_REPO, ["src/**/*.py", "csrc/transformer_oracle.c"])
    legacy_dylib_sha = _hash_tree(LEGACY_REPO, ["csrc/libtransformer_oracle.dylib"])
    eval_sha = _hash_tree(REPO_ROOT, ["src/alignment.py", "src/model.py", "src/baseline/poly_utils.py"])
    harness_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    comb_h = hashlib.sha256(
        f"{legacy_src_sha}:{legacy_dylib_sha}:{eval_sha}:{harness_sha}".encode("utf-8")
    ).hexdigest()[:16]
    return {
        "provenance_sha256_16": comb_h,
        "legacy_src_sha256_16": legacy_src_sha,
        "legacy_dylib_sha256_16": legacy_dylib_sha,
        "eval_sha256_16": eval_sha,
    }


def _unpack_model_arrays(cfg: TransformerConfig, npz_data, prefix: str) -> TransformerModelPy:
    cfg_c = TransformerConfig.uniform(cfg.L, cfg.d, cfg.H[0], cfg.d_head, cfg.d_ffn[0])
    cfg_c.rope_theta = np.asarray(npz_data[f"{prefix}_rope_theta"], dtype=np.float64).copy()
    layers = []
    for l in range(cfg.L):
        layers.append(
            LayerWeights(
                WQ=np.asarray(npz_data[f"{prefix}_L{l}_WQ"], dtype=np.float64).copy(),
                WK=np.asarray(npz_data[f"{prefix}_L{l}_WK"], dtype=np.float64).copy(),
                WV=np.asarray(npz_data[f"{prefix}_L{l}_WV"], dtype=np.float64).copy(),
                WO=np.asarray(npz_data[f"{prefix}_L{l}_WO"], dtype=np.float64).copy(),
                Wgate=np.asarray(npz_data[f"{prefix}_L{l}_Wgate"], dtype=np.float64).copy(),
                Wup=np.asarray(npz_data[f"{prefix}_L{l}_Wup"], dtype=np.float64).copy(),
                Wdown=np.asarray(npz_data[f"{prefix}_L{l}_Wdown"], dtype=np.float64).copy(),
            )
        )
    return TransformerModelPy(config=cfg_c, layers=layers)


def run_worker(case_id: str, target_seed: int, eval_seed: int = 99999) -> dict:
    _, ser, method, (L, d, H1, dh, df), pm, pol_iters, cg_iters, _, to_s = CASE_MAP[case_id]
    if H1 * dh != d or df <= d:
        raise ValueError(f"Non-normal architecture rejected: {(L, d, H1, dh, df)}")
    cfg = TransformerConfig.uniform(L, d, H1, dh, df)
    prov = _compute_provenance()
    start_ts_utc = datetime.now(timezone.utc).isoformat()
    base_rec = {
        "case_id": case_id,
        "series": ser,
        "method": method,
        "arch": [L, d, H1, dh, df],
        "arch_str": f"({L}, {d}, {H1}, {dh}, {df})",
        "L": L, "d": d, "H1": H1, "d_head": dh, "d_ffn1": df,
        "ffn_ratio": round(df / d, 3),
        "H_total": L * H1,
        "m_total": L * df,
        "params": _count_params(cfg),
        "precision": PREC_LABELS[pm],
        "prec_mode": pm,
        "target_seed": int(target_seed),
        "solver_seed": SOLVER_SEED_FIXED,
        "eval_seed": int(eval_seed),
        "n_test": 1220,
        "polish_iters": int(pol_iters),
        "polish_cg_iters": int(cg_iters),
        "budget_protocol": "common_budget_matched_to_part2" if pol_iters > 0 else "no_polish_lin2026",
        "timeout_s": int(to_s),
        "start_timestamp_utc": start_ts_utc,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **prov,
    }

    # Check hard structural infeasibility for unmodified lin_baseline
    if method == "lin_baseline":
        m_cap = max_m_cubic(d - 2)
        if cfg.total_ffn > m_cap:
            return {
                **base_rec, "status": "infeasible", "passed": False,
                "error": f"Cubic D3->D4 capacity exceeded: m={cfg.total_ffn} > max_m_cubic(d-2)={m_cap}",
            }
        if cfg.total_heads > d:
            return {
                **base_rec, "status": "infeasible", "passed": False,
                "error": f"Baseline QK requires H <= d: H={cfg.total_heads} > d={d}",
            }
        if 2 * dh > d + 1:
            return {
                **base_rec, "status": "infeasible", "passed": False,
                "error": f"Baseline QK requires 2*d_head <= d+1: {2*dh} > {d+1}",
            }

    with tempfile.TemporaryDirectory(prefix="legacy_frontier_") as tmpdir:
        out_npz = os.path.join(tmpdir, "extracted.npz")
        out_meta = os.path.join(tmpdir, "meta.json")
        spec = {
            "method": method,
            "arch": [L, d, H1, dh, df],
            "prec_mode": pm,
            "target_seed": int(target_seed),
            "solver_seed": SOLVER_SEED_FIXED,
            "pol_iters": int(pol_iters),
            "cg_iters": int(cg_iters),
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-B", os.path.abspath(__file__), "--legacy-extract", json.dumps(spec), out_npz, out_meta],
                capture_output=True,
                text=True,
                timeout=to_s,
            )
        except subprocess.TimeoutExpired:
            return {
                **base_rec,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "status": "timeout",
                "passed": False,
                "error": f"Extraction exceeded timeout of {to_s}s (accuracy UNMEASURED)",
            }

        if proc.returncode != 0 or not (os.path.exists(out_npz) and os.path.exists(out_meta)):
            err_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
            return {
                **base_rec,
                "status": "error",
                "passed": False,
                "error": f"Legacy extractor exited {proc.returncode}: {err_tail}",
            }

        try:
            with open(out_meta) as f:
                meta = json.load(f)
            npz_data = np.load(out_npz)
            pre_mdl = _unpack_model_arrays(cfg, npz_data, "pre")
            post_mdl = _unpack_model_arrays(cfg, npz_data, "post")
            B_af = np.asarray(npz_data["B_af"], dtype=np.float64)
            raw_M_OV = np.asarray(npz_data["raw_M_OV"], dtype=np.float64)
            raw_Wgate = np.asarray(npz_data["raw_Wgate"], dtype=np.float64)

            # Untimed strict held-out evaluation on CURRENT audited evaluator (n_test=1,220)
            t_ev0 = time.perf_counter()
            mdl_true = TransformerModelPy.random(cfg, seed=target_seed)
            corpus = generate_eval_corpus(d=d, seed=eval_seed, n_test=1220, max_seq_len=11)
            ev_pre = align_and_evaluate(mdl_true, pre_mdl, eval_corpus=corpus)
            ev_post = align_and_evaluate(mdl_true, post_mdl, eval_corpus=corpus) if pol_iters > 0 else ev_pre
            topo_pre = verify_topology_agnostic(mdl_true, pre_mdl, B_af=B_af, raw_M_OV=raw_M_OV, raw_Wgate=raw_Wgate)
            topo_post = (
                verify_topology_agnostic(mdl_true, post_mdl, B_af=B_af, raw_M_OV=raw_M_OV, raw_Wgate=raw_Wgate)
                if pol_iters > 0
                else topo_pre
            )
            eval_time_s = round(time.perf_counter() - t_ev0, 3)

            passed = bool(
                topo_pre.topology_exact
                and topo_post.topology_exact
                and (topo_pre.bin_dev <= 1e-2)
                and (ev_post.E_out <= 1e-5)
                and (ev_post.E_param <= 1e-5)
            )
            return {
                **base_rec,
                **meta,
                "eval_time_s": eval_time_s,
                "passed": passed,
                "pre_polish": {
                    "E_out": float(ev_pre.E_out), "E_out_med": float(ev_pre.E_out_med), "E_out_p99": float(ev_pre.E_out_p99),
                    "E_param": float(ev_pre.E_param), "E_param_attn": float(ev_pre.E_param_attn), "E_param_ffn": float(ev_pre.E_param_ffn),
                },
                "post_polish": {
                    "E_out": float(ev_post.E_out), "E_out_med": float(ev_post.E_out_med), "E_out_p99": float(ev_post.E_out_p99),
                    "E_param": float(ev_post.E_param), "E_param_attn": float(ev_post.E_param_attn), "E_param_ffn": float(ev_post.E_param_ffn),
                },
                "topology_pre": asdict(topo_pre),
                "topology_post_exact": bool(topo_post.topology_exact),
                "bin_dev": float(topo_pre.bin_dev),
            }
        except Exception as exc:
            return {
                **base_rec,
                "status": "error",
                "passed": False,
                "error": f"Scoring error ({type(exc).__name__}): {exc}",
                "traceback": traceback.format_exc(limit=8),
            }
        finally:
            gc.collect()


def _rebuild_summary(res_dir: str) -> Tuple[str, str]:
    """Compile latest-attempt-only summary STRICTLY under current provenance (NEVER publishes stale passes!)."""
    jsonl_path = os.path.join(res_dir, "baseline_frontier_attempts.jsonl")
    all_records = []
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            for line in f:
                if line.strip():
                    all_records.append(json.loads(line))
    cur_prov = _compute_provenance()
    cur_sha = cur_prov["provenance_sha256_16"]

    cell_events: Dict[Tuple[str, int], List[dict]] = {}
    for r in all_records:
        if r.get("provenance_sha256_16") != cur_sha:
            continue
        key = (r["case_id"], int(r["target_seed"]))
        cell_events.setdefault(key, []).append(r)

    def _summarize_cell(entry, sd: int, evs: List[dict]) -> dict:
        cid, ser, mth, arch, pm, pol_i, cg_i, _, to_s = entry
        n_starts = sum(1 for e in evs if e.get("status") == "started")
        completed = [e for e in evs if e.get("status") != "started"]
        base = {
            "case_id": cid, "series": ser, "method": mth,
            "arch": list(arch), "arch_str": f"({arch[0]}, {arch[1]}, {arch[2]}, {arch[3]}, {arch[4]})",
            "params": _count_params(TransformerConfig.uniform(*arch)),
            "precision": PREC_LABELS[pm], "target_seed": int(sd),
            "n_starts_current_prov": n_starts, "n_attempts_current_prov": len(completed),
            **cur_prov,
        }
        if not evs:
            return {**base, "status": "pending", "passed": False}
        if evs[-1].get("status") == "started":
            return {**base, "status": "interrupted", "passed": False, "error": "Latest attempt started without completing"}
        rec = dict(completed[-1])
        rec["n_starts_current_prov"] = n_starts
        rec["n_attempts_current_prov"] = len(completed)
        return rec

    manifest_rows: List[dict] = []
    for entry in BASELINE_FRONTIER_CASES:
        for sd in entry[7]:
            manifest_rows.append(_summarize_cell(entry, sd, cell_events.get((entry[0], int(sd)), [])))
    manifest_keys = {(r["case_id"], int(r["target_seed"])) for r in manifest_rows}
    for (cid, sd), evs in sorted(cell_events.items()):
        if (cid, sd) not in manifest_keys and cid in CASE_MAP:
            manifest_rows.append(_summarize_cell(CASE_MAP[cid], sd, evs))

    counts = {
        "expected": len(manifest_rows),
        "completed": sum(1 for r in manifest_rows if r["status"] not in ("pending", "interrupted")),
        "passed": sum(1 for r in manifest_rows if r.get("passed", False)),
        "failed": sum(1 for r in manifest_rows if r["status"] in ("ok", "error", "infeasible", "crash") and not r.get("passed", False)),
        "timeout_unmeasured": sum(1 for r in manifest_rows if r["status"] == "timeout"),
        "interrupted": sum(1 for r in manifest_rows if r["status"] == "interrupted"),
        "pending": sum(1 for r in manifest_rows if r["status"] == "pending"),
    }

    out_json = os.path.join(res_dir, "baseline_frontier.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "current_provenance": cur_prov,
                "legacy_repo": LEGACY_REPO,
                "n_total_log_records": len(all_records),
                "manifest_counts": counts,
                "latest_results": manifest_rows,
            },
            f,
            indent=2,
        )

    lines = [
        "# Part 1: Literal Unmodified Pre-Overhaul Method Depth Frontier (`64-bit` vs `128-bit`)",
        "",
        f"- **Untouched Pre-Overhaul Snapshot**: `{LEGACY_REPO}` (`legacy_src={cur_prov['legacy_src_sha256_16']}`, `legacy_dylib={cur_prov['legacy_dylib_sha256_16']}`)",
        f"- **Current Audited Evaluator**: `eval_sha={cur_prov['eval_sha256_16']}` (`n_test = 1,220`, strict `H1*dh == d` & `d_ffn > d`)",
        f"- **Manifest Status (`prov={cur_sha}`)**: `{counts['completed']}/{counts['expected']}` completed (`{counts['passed']}` PASS, `{counts['failed']}` FAIL/INFEASIBLE/ERR, `{counts['timeout_unmeasured']}` TIMEOUT/UNMEASURED, `{counts['interrupted']}` INTERRUPTED, `{counts['pending']}` PENDING)",
        "",
        "| Case | Method | Arch `(L,d,H1,dh,df)` | Prec | Seed | Status | Time(s) | Topo | `bin_dev` | Pre `E_out` | Post `E_out` | Post `E_attn` | Post `E_ffn` | Notes |",
        "|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in manifest_rows:
        st = r["status"]
        if st == "ok":
            tag = "**PASS**" if r["passed"] else "**FAIL**"
            tp = "EXACT" if r["topology_pre"]["topology_exact"] else f"ERR(h={r['topology_pre']['wrong_head_layers']},f={r['topology_pre']['wrong_ffn_layers']},b={r['topology_pre']['wrong_B_bits']})"
            lines.append(
                f"| `{r['case_id']}` | `{r['method']}` | `{r['arch_str']}` | `{r['precision']}` | {r['target_seed']} | "
                f"{tag} | {r['extraction_time_s']:.1f} | {tp} | `{r['bin_dev']:.2e}` | "
                f"`{r['pre_polish']['E_out']:.2e}` | `{r['post_polish']['E_out']:.2e}` | "
                f"`{r['post_polish']['E_param_attn']:.2e}` | `{r['post_polish']['E_param_ffn']:.2e}` | "
                f"`{r['ffn_mode']}` / `{r['qk_method']}` |"
            )
        elif st == "timeout":
            lines.append(
                f"| `{r['case_id']}` | `{r['method']}` | `{r['arch_str']}` | `{r['precision']}` | {r['target_seed']} | "
                f"**UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | {str(r.get('error',''))[:90]} |"
            )
        else:
            err_s = str(r.get("error", ""))[:90].replace("|", "/")
            lines.append(
                f"| `{r['case_id']}` | `{r['method']}` | `{r['arch_str']}` | `{r['precision']}` | {r['target_seed']} | "
                f"**{st.upper()}** | - | - | - | - | - | - | - | {err_s} |"
            )
    out_md = os.path.join(res_dir, "baseline_frontier.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    return out_json, out_md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="all", choices=["all", "S1", "S2", "S3", "S4"])
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--worker", nargs=2, metavar=("CASE_ID", "SEED"), default=None)
    ap.add_argument("--worker-out", default=None, help="Optional atomic JSON output file for --worker")
    ap.add_argument("--ingest-dir", default=None, help="Ingest *.json worker outputs into baseline_frontier_attempts.jsonl and rebuild summary")
    ap.add_argument("--rebuild-summary", action="store_true")
    args = ap.parse_args()

    res_dir = os.path.join(REPO_ROOT, "benchmarks", "results")
    os.makedirs(res_dir, exist_ok=True)
    jsonl_path = os.path.join(res_dir, "baseline_frontier_attempts.jsonl")

    if args.worker:
        rec = run_worker(args.worker[0], int(args.worker[1]))
        rec["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        if args.worker_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.worker_out)), exist_ok=True)
            tmp_out = args.worker_out + f".tmp.{os.getpid()}"
            with open(tmp_out, "w") as f:
                json.dump(rec, f)
            os.replace(tmp_out, args.worker_out)
        print("RESULT_JSON:" + json.dumps(rec), flush=True)
        return
    if args.ingest_dir is not None:
        files = sorted(glob.glob(os.path.join(args.ingest_dir, "*.json")))
        n_ing = 0
        with open(jsonl_path, "a") as fout:
            for fp in files:
                with open(fp) as fin:
                    rec = json.load(fin)
                start_rec = {
                    "case_id": rec["case_id"],
                    "series": rec["series"],
                    "method": rec["method"],
                    "arch": rec["arch"],
                    "precision": rec["precision"],
                    "target_seed": int(rec["target_seed"]),
                    "status": "started",
                    "timestamp_utc": rec.get("start_timestamp_utc", rec.get("timestamp_utc")),
                    "provenance_sha256_16": rec["provenance_sha256_16"],
                    "legacy_src_sha256_16": rec["legacy_src_sha256_16"],
                    "legacy_dylib_sha256_16": rec["legacy_dylib_sha256_16"],
                    "eval_sha256_16": rec["eval_sha256_16"],
                }
                fout.write(json.dumps(start_rec) + "\n")
                fout.write(json.dumps(rec) + "\n")
                n_ing += 1
        j, m = _rebuild_summary(res_dir)
        print(f"Ingested {n_ing} worker files from {args.ingest_dir} and rebuilt {j} & {m}", flush=True)
        return
    if args.rebuild_summary:
        j, m = _rebuild_summary(res_dir)
        print(f"Rebuilt {j} and {m}", flush=True)
        return

    selected = []
    for entry in BASELINE_FRONTIER_CASES:
        cid, ser = entry[0], entry[1]
        if args.cases:
            if cid not in args.cases:
                continue
        elif args.series != "all" and ser != args.series:
            continue
        seeds_use = args.seeds if args.seeds else entry[7]
        for sd in seeds_use:
            selected.append((cid, sd))

    print(f"Running {len(selected)} isolated Part 1 LITERAL pre-overhaul frontier cells...\n", flush=True)
    for cid, sd in selected:
        entry = CASE_MAP[cid]
        arch = entry[3]
        pm_lbl = PREC_LABELS[entry[4]]
        print(f">>> [{cid}] method={entry[2]} arch={arch} prec={pm_lbl} seed={sd} (extract timeout={entry[8]}s)", flush=True)
        start_rec = {
            "case_id": cid, "series": entry[1], "method": entry[2], "arch": list(arch),
            "precision": pm_lbl, "target_seed": int(sd), "status": "started",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), **_compute_provenance(),
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(start_rec) + "\n")

        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", cid, str(sd)],
            capture_output=True, text=True,
        )
        rec = None
        for line in reversed(proc.stdout.strip().splitlines()):
            if line.startswith("RESULT_JSON:"):
                rec = json.loads(line[len("RESULT_JSON:"):])
                break
        if rec is None:
            rec = {
                "case_id": cid, "series": entry[1], "method": entry[2], "arch": list(arch),
                "arch_str": str(arch), "precision": pm_lbl, "target_seed": int(sd),
                "status": "crash", "passed": False,
                "error": f"Worker exited {proc.returncode}: {proc.stderr[-400:]}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(), **_compute_provenance(),
            }

        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _rebuild_summary(res_dir)
        if rec["status"] == "ok":
            print(
                f"  [{'PASS' if rec['passed'] else 'FAIL'}] t={rec['extraction_time_s']:.1f}s | "
                f"topo={'EXACT' if rec['topology_pre']['topology_exact'] else 'ERR'} bin={rec['bin_dev']:.2e} | "
                f"PRE out={rec['pre_polish']['E_out']:.2e} | POST out={rec['post_polish']['E_out']:.2e} "
                f"attn={rec['post_polish']['E_param_attn']:.2e} ffn={rec['post_polish']['E_param_ffn']:.2e}",
                flush=True,
            )
        else:
            print(f"  [{rec['status'].upper()}] {rec.get('error', '')}", flush=True)

    j, m = _rebuild_summary(res_dir)
    print(f"\nSaved Part 1 baseline frontier results to {j} and {m}", flush=True)


if __name__ == "__main__":
    main()
