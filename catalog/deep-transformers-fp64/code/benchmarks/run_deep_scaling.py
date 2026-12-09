"""Strict Normal-Architecture Deep-Scaling Benchmark Harness (Blinded, Multi-Seed, Immutable Log).

Every single architecture cell in this suite obeys the STRICT NORMAL Transformer condition:
    H_1 * d_head == d    AND    d_ffn > d
matching Table 5 and real pretrained Transformers (ZERO contracting bottlenecks!).

Frontier Protocol:
  - Within each fixed-width series, passing the deepest scheduled cell establishes a verified
    lower bound on the attackable depth frontier; any skipped intermediate integer depth is
    bracketed only if explicitly run (bisection rule: when depth L_1 passes and L_2 > L_1 fails,
    bisect intervening even/integer depths to pinpoint the exact boundary).
  - Precision labels (`pure_f64`, `dd106`, `mpfr113`) denote oracle arithmetic mode: `pure_f64`
    uses IEEE binary64 forward/accumulation; `dd106` uses 106-bit double-double fused probes;
    `mpfr113` uses 113-bit MPFR fused probes (standard MPFR exponent range, returning f64 probes).

Verification & Anti-Cherry-Picking Guarantees:
  1. Blinded Oracle Proxy: solver receives `BlindedOracleProxy` (NO `.model` access).
  2. Sealed Held-Out Evaluation: BOTH pre-polish and post-polish models are evaluated on the
     EXACT SAME sealed corpus of `n_test = 1,220` sequences (lengths 1..11, scales 0.17..6).
  3. Independent Layer-Agnostic Exact Topology Verification: `verify_topology_agnostic` checks
     `wrong_head_layers == 0`, `wrong_ffn_layers == 0`, `wrong_B_bits == 0`, and margins/ties.
  4. Isolated Subprocess per (case, seed): exact Peak RSS (`ru_maxrss`) without cross-run carryover.
  5. Immutable Append-Only Attempt Log (`benchmarks/results/normal_deep_attempts.jsonl`) with full
     code/dylib SHA-256 provenance; summary files (`normal_deep_scaling.{json,md}`) are compiled
     strictly from the LATEST attempt per (case_id, target_seed) and NEVER retain stale passes.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import glob
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.alignment import align_and_evaluate, generate_eval_corpus, verify_topology_agnostic
from src.model import TransformerConfig, TransformerModelPy
from src.oracle import BlindedOracleProxy, TransformerOracle, peak_rss_mb
from src.r1sp import run_r1sp_extraction


# =============================================================================
# Frozen Normal-Architecture Benchmark Suite Specification
# Format: (case_id, group, (L, d, H1, dh, df), prec_mode, polish, polish_iters, cg_iters, default_seeds)
# Every case strictly asserts H1 * dh == d and df > d!
# =============================================================================

NORMAL_BENCHMARK_CASES = [
    # Group A: Table 5 Normal Mode 2 Continuation (L, 20, 2, 10, 40) [2.0x FFN, H1*dh=20==d]
    # Covers Mode 2 + Stage 1.5 G0-GN-CG, H < d (6L, 8L), H == d (10L), and H > d (12L)!
    ("A_6L_d20_f64",    "A", (6,  20, 2, 10, 40), 0, True,  1200, 100, [42, 1000, 1001]),
    ("A_8L_d20_f64",    "A", (8,  20, 2, 10, 40), 0, True,  1200, 100, [42, 1000, 1001]),
    ("A_10L_d20_f64",   "A", (10, 20, 2, 10, 40), 0, True,  1200, 100, [42, 1000, 1001]),
    ("A_12L_d20_f64",   "A", (12, 20, 2, 10, 40), 0, True,  1200, 100, [42, 1000, 1001]),
    ("A_14L_d20_f64",   "A", (14, 20, 2, 10, 40), 0, True,  1200, 100, [42, 1000]),
    ("A_6L_d20_dd106",  "A", (6,  20, 2, 10, 40), 1, True,   400,  60, [42, 1000]),
    ("A_8L_d20_dd106",  "A", (8,  20, 2, 10, 40), 1, True,   400,  60, [42, 1000]),
    ("A_10L_d20_dd106", "A", (10, 20, 2, 10, 40), 1, True,   400,  60, [42, 1000]),
    ("A_12L_d20_dd106", "A", (12, 20, 2, 10, 40), 1, True,   400,  60, [42, 1000]),
    ("A_14L_d20_dd106", "A", (14, 20, 2, 10, 40), 1, True,   400,  60, [42, 1000]),
    ("A_16L_d20_dd106", "A", (16, 20, 2, 10, 40), 1, True,   400,  60, [42, 1000]),
    ("A_18L_d20_dd106", "A", (18, 20, 2, 10, 40), 1, True,   400,  60, [42, 1000]),
    ("A_12L_d20_mpfr113", "A", (12, 20, 2, 10, 40), 2, True, 400,  60, [42, 1000]),
    ("A_16L_d20_mpfr113", "A", (16, 20, 2, 10, 40), 2, True, 400,  60, [42]),

    # Group B: Fixed-Width Normal-Architecture Depth Series (pure binary64 + paired dd106, fresh post-freeze seeds)
    # 1.5x FFN (d=64, H1=4, dh=16, df=96) — matches Part 1 Series S2!
    ("B_4L_d64_1p5x",        "B", (4,  64, 4, 16,  96), 0, True,  800, 80, [1000, 1001, 1002]),
    ("B_8L_d64_1p5x",        "B", (8,  64, 4, 16,  96), 0, True,  800, 80, [1000, 1001, 1002]),
    ("B_12L_d64_1p5x",       "B", (12, 64, 4, 16,  96), 0, True,  800, 80, [1000, 1001, 1002]),
    ("B_16L_d64_1p5x",       "B", (16, 64, 4, 16,  96), 0, True,  600, 60, [1000, 1001]),
    ("B_16L_d64_1p5x_dd106", "B", (16, 64, 4, 16,  96), 1, True,  300, 50, [1000]),
    # 2.0x FFN (d=96, H1=6, dh=16, df=192)
    ("B_4L_d96_2x",     "B", (4,  96, 6, 16, 192), 0, True,  600, 60, [1000, 1001]),
    ("B_8L_d96_2x",     "B", (8,  96, 6, 16, 192), 0, True,  600, 60, [1000, 1001]),
    ("B_12L_d96_2x",    "B", (12, 96, 6, 16, 192), 0, True,  600, 60, [1000, 1001]),
    # 8/3x Llama FFN (d=96, H1=6, dh=16, df=256)
    ("B_4L_d96_llama",  "B", (4,  96, 6, 16, 256), 0, True,  600, 60, [1000, 1001]),
    ("B_8L_d96_llama",  "B", (8,  96, 6, 16, 256), 0, True,  600, 60, [1000, 1001]),
    # 3.5x Llama-3 FFN (d=96, H1=6, dh=16, df=336)
    ("B_4L_d96_3p5x",   "B", (4,  96, 6, 16, 336), 0, True,  600, 60, [1000, 1001]),
    ("B_8L_d96_3p5x",   "B", (8,  96, 6, 16, 336), 0, True,  600, 60, [1000, 1001]),
    # 2.0x FFN dh=32 (d=128, H1=4, dh=32, df=256) — matches Part 1 Series S3!
    ("B_16L_d128_dh32_2x",  "B", (16, 128, 4, 32, 256), 0, True, 300, 40, [1000, 1001]),
    # 2.0x FFN crossing H == d at L=16 and H > d at L=20 (d=128, H1=8, dh=16, df=256) — matches Part 1 Series S4!
    ("B_8L_d128_2x",        "B", (8,  128, 8, 16, 256), 0, True, 400, 50, [1000, 1001]),
    ("B_12L_d128_2x",       "B", (12, 128, 8, 16, 256), 0, True, 400, 50, [1000, 1001]),
    ("B_16L_d128_2x",       "B", (16, 128, 8, 16, 256), 0, True, 300, 40, [1000, 1001]),
    ("B_20L_d128_2x",       "B", (20, 128, 8, 16, 256), 0, True, 300, 40, [1000]),
    ("B_8L_d128_2x_dd106",  "B", (8,  128, 8, 16, 256), 1, True, 250, 40, [1000]),
    ("B_12L_d128_2x_dd106", "B", (12, 128, 8, 16, 256), 1, True, 250, 40, [1000]),
    ("B_16L_d128_2x_dd106", "B", (16, 128, 8, 16, 256), 1, True, 200, 30, [1000]),
    ("B_20L_d128_2x_dd106", "B", (20, 128, 8, 16, 256), 1, True, 200, 30, [1000]),

    # Group C: High-Depth Normal-Architecture Scaling (16L..52L, dh=32/64; pure binary64 + dd106 check)
    # Every cell satisfies H1 * dh == d and d_ffn >= 1.5 * d (zero contracting bottlenecks!).
    ("C_16L_d192_dh32_1p5x",       "C", (16, 192, 6, 32, 288), 0, True, 120, 30, [1000, 1001]),
    ("C_16L_d192_dh32_1p5x_dd106", "C", (16, 192, 6, 32, 288), 1, True, 100, 20, [1000]),
    ("C_16L_d192_dh32_2x",   "C", (16, 192, 6, 32, 384), 0, True, 120, 20, [1000, 1001]),
    ("C_24L_d192_dh32_1p5x", "C", (24, 192, 6, 32, 288), 0, True, 120, 20, [1000, 1001]),
    ("C_32L_d192_dh32_1p5x", "C", (32, 192, 6, 32, 288), 0, True,  80, 15, [1000]),
    ("C_24L_d256_dh64_1p5x", "C", (24, 256, 4, 64, 384), 0, True,  80, 15, [1000]),
    ("C_32L_d256_dh64_1p5x", "C", (32, 256, 4, 64, 384), 0, True,  60, 10, [1000]),
    ("C_32L_d256_dh64_2x",   "C", (32, 256, 4, 64, 512), 0, True,  60, 10, [1000]),
    ("C_40L_d256_dh64_1p5x", "C", (40, 256, 4, 64, 384), 0, True,  50, 10, [1000]),
    ("C_48L_d256_dh64_1p5x", "C", (48, 256, 4, 64, 384), 0, True,  40, 10, [1000]),
    ("C_52L_d256_dh64_1p5x", "C", (52, 256, 4, 64, 384), 0, True,  40, 10, [1000]),

    # Group D: Matched Head-Width Control (fixed L=8, d=128, df=256, pure binary64)
    ("D_8L_d128_dh16",  "D", (8, 128, 8,  16, 256), 0, True, 400, 50, [1000, 1001]),
    ("D_8L_d128_dh32",  "D", (8, 128, 4,  32, 256), 0, True, 400, 50, [1000, 1001]),
    ("D_8L_d128_dh64",  "D", (8, 128, 2,  64, 256), 0, True, 400, 50, [1000, 1001]),
    ("D_8L_d128_dh128", "D", (8, 128, 1, 128, 256), 0, True, 400, 50, [1000, 1001]),
]

# Enforce strict normal architecture invariant at module load time (cannot be disabled by python -O!)
for _cid, _grp, (_L, _d, _H1, _dh, _df), *_ in NORMAL_BENCHMARK_CASES:
    if _H1 * _dh != _d:
        raise ValueError(f"Case {_cid} violates H1*dh == d: {_H1}*{_dh} != {_d}")
    if _df <= _d:
        raise ValueError(f"Case {_cid} violates d_ffn > d: {_df} <= {_d}")

CASE_MAP = {c[0]: c for c in NORMAL_BENCHMARK_CASES}
SOLVER_SEED_FIXED = 777  # Strictly independent of target_seed!
PREC_LABELS = {0: "pure_f64", 1: "dd106", 2: "mpfr113"}


def _count_params(cfg: TransformerConfig) -> int:
    tot = 0
    for l in range(cfg.L):
        hl, hkvl, df = cfg.H[l], cfg.H_kv[l], cfg.d_ffn[l]
        tot += (hl + 2 * hkvl + hl) * cfg.d_head * cfg.d + 3 * df * cfg.d
    return tot


def _compute_provenance() -> dict:
    h_src = hashlib.sha256()
    py_files = sorted(glob.glob(os.path.join(REPO_ROOT, "src", "**", "*.py"), recursive=True))
    for p in py_files:
        h_src.update(os.path.relpath(p, REPO_ROOT).encode("utf-8"))
        with open(p, "rb") as f:
            h_src.update(f.read())
    src_sha = h_src.hexdigest()[:16]

    h_all = hashlib.sha256()
    h_all.update(src_sha.encode("utf-8"))
    extra_files = sorted(
        glob.glob(os.path.join(REPO_ROOT, "csrc", "*.c"))
        + [
            os.path.join(REPO_ROOT, "csrc", "build.sh"),
            os.path.abspath(__file__),
        ]
    )
    for p in extra_files:
        if os.path.exists(p):
            h_all.update(os.path.relpath(p, REPO_ROOT).encode("utf-8"))
            with open(p, "rb") as f:
                h_all.update(f.read())
    lib_ext = "dylib" if sys.platform == "darwin" else "so"
    dylib_path = os.path.join(REPO_ROOT, "csrc", f"libtransformer_oracle.{lib_ext}")
    dylib_hash = ""
    if os.path.exists(dylib_path):
        hd = hashlib.sha256()
        with open(dylib_path, "rb") as f:
            hd.update(f.read())
        dylib_hash = hd.hexdigest()[:16]
        h_all.update(dylib_hash.encode("utf-8"))
    return {
        "provenance_sha256_16": h_all.hexdigest()[:16],
        "src_sha256_16": src_sha,
        "dylib_sha256_16": dylib_hash,
    }


def run_worker(case_id: str, target_seed: int, eval_seed: int = 99999) -> dict:
    _, grp, (L, d, H1, dh, df), pm, do_pol, pol_iters, cg_iters, _ = CASE_MAP[case_id]
    if H1 * dh != d or df <= d:
        raise ValueError(f"Non-normal architecture rejected: {(L, d, H1, dh, df)}")
    solver_seed = SOLVER_SEED_FIXED
    cfg = TransformerConfig.uniform(L, d, H1, dh, df)
    prov = _compute_provenance()
    ts_utc = datetime.now(timezone.utc).isoformat()

    base_rec = {
        "case_id": case_id,
        "group": grp,
        "arch": [L, d, H1, dh, df],
        "arch_str": f"({L}, {d}, {H1}, {dh}, {df})",
        "L": L,
        "d": d,
        "H1": H1,
        "d_head": dh,
        "d_ffn1": df,
        "ffn_ratio": round(df / d, 3),
        "H_total": L * H1,
        "m_total": L * df,
        "params": _count_params(cfg),
        "precision": PREC_LABELS[pm],
        "target_seed": int(target_seed),
        "solver_seed": int(solver_seed),
        "eval_seed": int(eval_seed),
        "n_test": 1220,
        "polish_enabled": bool(do_pol),
        "oracle_threads": int(os.environ.get("TX_ORACLE_THREADS", "12")),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "timestamp_utc": ts_utc,
        **prov,
    }

    orc = None
    try:
        mdl = TransformerModelPy.random(cfg, seed=target_seed)
        n_th = int(os.environ.get("TX_ORACLE_THREADS", "12"))
        orc = TransformerOracle(mdl, prec_mode=pm, num_threads=n_th)
        blinded = BlindedOracleProxy(orc)
        if hasattr(blinded, "model") or hasattr(blinded, "_oracle") or hasattr(blinded, "reset_query_count"):
            raise RuntimeError("BlindedOracleProxy integrity check failed!")

        res = run_r1sp_extraction(
            blinded,
            polish=do_pol,
            polish_max_iters=pol_iters,
            polish_cg_iters=cg_iters,
            seed=solver_seed,
        )

        # Shared sealed 1,220-sequence evaluation corpus (lengths 1..11, scales 0.17..6)
        t_ev0 = time.perf_counter()
        corpus = generate_eval_corpus(d=d, seed=eval_seed, n_test=1220, max_seq_len=11)
        ev_pre = align_and_evaluate(mdl, res.pre_polish_model, eval_corpus=corpus)
        ev_post = align_and_evaluate(mdl, res.recovered, eval_corpus=corpus) if do_pol else ev_pre
        topo_pre = verify_topology_agnostic(
            mdl,
            res.pre_polish_model,
            B_af=res.B_af,
            raw_M_OV=res.raw_M_OV,
            raw_Wgate=res.raw_Wgate,
        )
        topo_post = (
            verify_topology_agnostic(
                mdl,
                res.recovered,
                B_af=res.B_af,
                raw_M_OV=res.raw_M_OV,
                raw_Wgate=res.raw_Wgate,
            )
            if do_pol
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

        rec = {
            **base_rec,
            "status": "ok",
            "passed": passed,
            "ffn_mode": res.ffn_mode,
            "d_c": int(res.extra_diagnostics["ffn"]["d_c"]),
            "k_used": int(res.k_used),
            "sv_gap": float(res.extra_diagnostics["ffn"]["sv_gap"]),
            "s_cov_min": float(res.extra_diagnostics["ffn"].get("s_cov_min", 0.0)),
            "s15_triggered": bool(res.extra_diagnostics["ffn"].get("s15_triggered", False)),
            "ov_method": str(res.extra_diagnostics["attn"].get("ov_method", "unknown")),
            "qk_method": str(res.extra_diagnostics["attn"].get("qk_method", "unknown")),
            "rope_mode": str(res.extra_diagnostics["attn"].get("rope_mode", "unknown")),
            "ord_solver": str(res.extra_diagnostics["ord"].get("solver", "unknown")),
            "ord_lsqr_istop": res.extra_diagnostics["ord"].get("lsqr_istop"),
            "ord_lsqr_itn": res.extra_diagnostics["ord"].get("lsqr_itn"),
            "ord_lsqr_arnorm_ratio": res.extra_diagnostics["ord"].get("lsqr_arnorm_ratio"),
            "s25": res.extra_diagnostics.get("s25"),
            "min_bit_margin": res.extra_diagnostics["ord"].get("min_bit_margin"),
            "etas_used": [list(t) for t in blinded.eta_schedules_used],
            "queries": int(blinded.query_count),
            "tokens": int(blinded.token_count),
            "max_seq_len_queried": int(blinded.max_seq_len_queried),
            "stage_queries": {k: int(v) for k, v in res.stage_queries.items()},
            "extraction_time_s": round(res.total_time_s, 3),
            "eval_time_s": eval_time_s,
            "stage_times_s": {k: round(v, 3) for k, v in res.stage_times_s.items()},
            "peak_rss_extraction_mb": round(res.peak_rss_mb, 1),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "polish_report": None if res.polish_report is None else asdict(res.polish_report),
            "pre_polish": {
                "E_out": ev_pre.E_out,
                "E_out_med": ev_pre.E_out_med,
                "E_out_p99": ev_pre.E_out_p99,
                "E_param": ev_pre.E_param,
                "E_param_attn": ev_pre.E_param_attn,
                "E_param_ffn": ev_pre.E_param_ffn,
                "E_rope": ev_pre.E_rope,
                "E_out_by_scale_bin": ev_pre.E_out_by_scale_bin,
            },
            "post_polish": {
                "E_out": ev_post.E_out,
                "E_out_med": ev_post.E_out_med,
                "E_out_p99": ev_post.E_out_p99,
                "E_param": ev_post.E_param,
                "E_param_attn": ev_post.E_param_attn,
                "E_param_ffn": ev_post.E_param_ffn,
                "E_rope": ev_post.E_rope,
                "E_out_by_scale_bin": ev_post.E_out_by_scale_bin,
            },
            "topology_pre": asdict(topo_pre),
            "topology_post_exact": bool(topo_post.topology_exact),
            "bin_dev": float(topo_pre.bin_dev),
        }
        return rec
    except Exception as exc:
        return {
            **base_rec,
            "status": "error",
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    finally:
        if orc is not None:
            orc.close()


def _rebuild_summary(res_dir: str) -> Tuple[str, str]:
    jsonl_path = os.path.join(res_dir, "normal_deep_attempts.jsonl")
    cur_prov = _compute_provenance()
    cur_sha = cur_prov["provenance_sha256_16"]

    all_records: List[dict] = []
    # Strictly filter records to CURRENT provenance_sha256_16; preserve BOTH started and completed events!
    cell_events: Dict[Tuple[str, int], List[dict]] = {}
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                all_records.append(rec)
                if rec.get("provenance_sha256_16") != cur_sha:
                    continue
                key = (rec["case_id"], int(rec["target_seed"]))
                cell_events.setdefault(key, []).append(rec)

    def _summarize_cell(cid: str, grp: str, arch, pm: int, sd: int, evs: List[dict]) -> dict:
        n_starts = sum(1 for r in evs if r.get("status") == "started")
        completed = [r for r in evs if r.get("status") != "started"]
        if not evs:
            return {
                "case_id": cid,
                "group": grp,
                "arch": list(arch),
                "arch_str": str(arch),
                "params": _count_params(TransformerConfig.uniform(*arch)),
                "precision": PREC_LABELS[pm],
                "target_seed": int(sd),
                "status": "pending",
                "passed": False,
                "n_starts_current_prov": 0,
                "n_attempts_current_prov": 0,
                "prior_failures_current_prov": 0,
                **cur_prov,
            }
        # If the LATEST event under current provenance is 'started', flag as interrupted (never hide behind older PASS!)
        if evs[-1].get("status") == "started":
            return {
                "case_id": cid,
                "group": grp,
                "arch": list(arch),
                "arch_str": str(arch),
                "params": _count_params(TransformerConfig.uniform(*arch)),
                "precision": PREC_LABELS[pm],
                "target_seed": int(sd),
                "status": "interrupted",
                "passed": False,
                "error": "Latest attempt started without completing",
                "n_starts_current_prov": n_starts,
                "n_attempts_current_prov": len(completed),
                "prior_failures_current_prov": sum(1 for r in completed if not r.get("passed", False)),
                **cur_prov,
            }
        latest_rec = dict(completed[-1])
        latest_rec["n_starts_current_prov"] = n_starts
        latest_rec["n_attempts_current_prov"] = len(completed)
        latest_rec["prior_failures_current_prov"] = sum(1 for r in completed[:-1] if not r.get("passed", False))
        return latest_rec

    manifest_rows: List[dict] = []
    for entry in NORMAL_BENCHMARK_CASES:
        cid, grp, arch, pm, _, _, _, default_seeds = entry
        for sd in default_seeds:
            key = (cid, int(sd))
            manifest_rows.append(_summarize_cell(cid, grp, arch, pm, sd, cell_events.get(key, [])))

    # Include any extra non-default seeds run under current provenance
    manifest_keys = {(r["case_id"], int(r["target_seed"])) for r in manifest_rows}
    for key, evs in sorted(cell_events.items()):
        if key not in manifest_keys:
            cid, sd = key
            entry = CASE_MAP.get(cid)
            if entry is not None:
                manifest_rows.append(_summarize_cell(cid, entry[1], entry[2], entry[3], sd, evs))

    n_completed = sum(1 for r in manifest_rows if r["status"] not in ("pending", "interrupted"))
    n_interrupted = sum(1 for r in manifest_rows if r["status"] == "interrupted")
    n_pending = sum(1 for r in manifest_rows if r["status"] == "pending")
    n_passed = sum(1 for r in manifest_rows if r.get("passed", False))
    n_failed = sum(1 for r in manifest_rows if r["status"] not in ("pending", "interrupted") and not r.get("passed", False))

    out_json = os.path.join(res_dir, "normal_deep_scaling.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "current_provenance": cur_prov,
                "n_total_log_records": len(all_records),
                "manifest_counts": {
                    "expected": len(manifest_rows),
                    "completed": n_completed,
                    "passed": n_passed,
                    "failed": n_failed,
                    "interrupted": n_interrupted,
                    "pending": n_pending,
                },
                "latest_results": manifest_rows,
            },
            f,
            indent=2,
        )

    md = [
        f"# Verified Normal-Architecture Deep-Scaling Benchmark (`H1 * d_head == d`, `d_ffn > d`, `n_test = 1,220`)\n",
        f"- **Provenance SHA-256**: `{cur_sha}` (src=`{cur_prov['src_sha256_16']}`, dylib=`{cur_prov['dylib_sha256_16']}`)",
        f"- **Manifest Status**: {n_passed} PASS / {n_failed} FAIL / {n_interrupted} INTERRUPTED / {n_pending} PENDING (total {len(manifest_rows)} cells; note `D_8L_d128_dh16` shares the `(8,128,8,16,256)` control geometry with `B_8L_d128_2x`)\n",
        "| Case | Seed | Arch `(L,d,H1,dh,df)` | Params | Prec | Mode / QK | Time (s) | Queries | Topo | `bin_dev` | Pre `E_out` | Post `E_out` | Post `E_param` | RSS (MB) | Pass |",
        "|---|---:|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in manifest_rows:
        if r["status"] == "pending":
            md.append(
                f"| `{r['case_id']}` | {r['target_seed']} | `{r['arch_str']}` | {r['params']:,} | `{r['precision']}` | "
                f"— | — | — | — | — | — | — | — | — | PENDING |"
            )
            continue
        if r["status"] != "ok":
            md.append(
                f"| `{r['case_id']}` | {r['target_seed']} | `{r['arch_str']}` | {r['params']:,} | `{r['precision']}` | "
                f"ERROR | — | — | FAIL | — | — | — | — | — | **NO** ({r.get('error', '')[:40]}) |"
            )
            continue
        m_short = "M1" if "mode1" in r["ffn_mode"] else "M2"
        if r.get("s15_triggered"):
            m_short += "+S1.5"
        qk_short = (
            r["qk_method"]
            .replace("polarized_t2_trace_fix", "Pol-t2")
            .replace("antipodal_rank_dh_rgn", "RGN")
            .replace("antipodal_rank_dh_als", "ALS")
            .replace("cholesky_dense", "Chol")
        )
        if r.get("rope_mode") == "recursive_himl":
            qk_short += "+HIML"
        topo_str = "EXACT" if r["topology_pre"]["topology_exact"] and r.get("topology_post_exact", True) else f"ERR(H={r['topology_pre']['wrong_head_layers']},F={r['topology_pre']['wrong_ffn_layers']},B={r['topology_pre']['wrong_B_bits']})"
        md.append(
            f"| `{r['case_id']}` | {r['target_seed']} | `{r['arch_str']}` | {r['params']:,} | `{r['precision']}` | "
            f"{m_short} / {qk_short} | {r['extraction_time_s']:.1f} | {r['queries']:,} | {topo_str} | {r['bin_dev']:.2e} | "
            f"{r['pre_polish']['E_out']:.2e} | **{r['post_polish']['E_out']:.2e}** | **{r['post_polish']['E_param']:.2e}** | "
            f"{r['peak_rss_mb']:.1f} | {'**PASS**' if r['passed'] else '**FAIL**'} |"
        )
    out_md = os.path.join(res_dir, "normal_deep_scaling.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md) + "\n")
    return out_json, out_md


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("CASE_ID", "SEED"))
    parser.add_argument("--worker-out", default=None, help="Optional atomic JSON output file for --worker (SLURM-safe)")
    parser.add_argument("--ingest-dir", default=None, help="Ingest all *.json worker outputs from a directory into normal_deep_attempts.jsonl and rebuild summary")
    parser.add_argument("--group", choices=["A", "B", "C", "D", "all"], default="all")
    parser.add_argument("--cases", nargs="*", help="Specific case_ids to run")
    parser.add_argument("--seeds", type=int, nargs="*", help="Override target seeds")
    parser.add_argument("--rebuild-summary", action="store_true")
    args = parser.parse_args()

    res_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(res_dir, exist_ok=True)
    jsonl_path = os.path.join(res_dir, "normal_deep_attempts.jsonl")

    if args.worker is not None:
        rec = run_worker(args.worker[0], int(args.worker[1]))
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
                fout.write(json.dumps(rec) + "\n")
                n_ing += 1
        out_json, out_md = _rebuild_summary(res_dir)
        print(f"Ingested {n_ing} worker files from {args.ingest_dir} and rebuilt {out_json} & {out_md}", flush=True)
        return

    if args.rebuild_summary:
        out_json, out_md = _rebuild_summary(res_dir)
        print(f"Rebuilt {out_json} and {out_md}", flush=True)
        return

    selected = []
    for entry in NORMAL_BENCHMARK_CASES:
        cid, grp = entry[0], entry[1]
        if args.cases:
            if cid not in args.cases:
                continue
        elif args.group != "all" and grp != args.group:
            continue
        seeds_use = args.seeds if args.seeds else entry[7]
        for sd in seeds_use:
            selected.append((cid, sd))

    print(f"Running {len(selected)} isolated normal-architecture benchmark cells...\n", flush=True)
    for cid, sd in selected:
        arch = CASE_MAP[cid][2]
        pm_lbl = PREC_LABELS[CASE_MAP[cid][3]]
        print(f">>> [{cid}] seed={sd} arch={arch} prec={pm_lbl}", flush=True)
        # Immutable start record BEFORE spawning worker (preserves interrupted-run audit trail!)
        start_rec = {
            "case_id": cid,
            "group": CASE_MAP[cid][1],
            "arch": list(arch),
            "precision": pm_lbl,
            "target_seed": int(sd),
            "status": "started",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **_compute_provenance(),
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(start_rec) + "\n")
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", cid, str(sd)],
            capture_output=True,
            text=True,
        )
        rec = None
        for line in reversed(proc.stdout.strip().splitlines()):
            if line.startswith("RESULT_JSON:"):
                rec = json.loads(line[len("RESULT_JSON:"):])
                break
        if rec is None:
            rec = {
                "case_id": cid,
                "group": CASE_MAP[cid][1],
                "arch": list(arch),
                "arch_str": str(arch),
                "params": _count_params(TransformerConfig.uniform(*arch)),
                "precision": pm_lbl,
                "target_seed": sd,
                "status": "crash",
                "passed": False,
                "error": f"Worker exited with code {proc.returncode}: {proc.stderr[-500:]}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                **_compute_provenance(),
            }
        # Append-only immutable log!
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _rebuild_summary(res_dir)

        if rec["status"] == "ok":
            st = rec["stage_times_s"]
            tp = rec["topology_pre"]
            print(
                f"  [{'PASS' if rec['passed'] else 'FAIL'}] t={rec['extraction_time_s']:.1f}s "
                f"(a={st['attn']:.1f} f={st['ffn']:.1f} o={st['ord']:.1f} p={st['polish']:.1f}) | "
                f"q={rec['queries']:,} | topo={'EXACT' if tp['topology_exact'] else 'ERR'} bin={rec['bin_dev']:.2e} | "
                f"PRE E_out={rec['pre_polish']['E_out']:.2e} E_param={rec['pre_polish']['E_param']:.2e} | "
                f"POST E_out={rec['post_polish']['E_out']:.2e} E_param={rec['post_polish']['E_param']:.2e} | "
                f"RSS={rec['peak_rss_mb']:.1f}MB",
                flush=True,
            )
        else:
            print(f"  [ERROR] {rec.get('error', '')}", flush=True)

    out_json, out_md = _rebuild_summary(res_dir)
    print(f"\nSaved verified normal-architecture scaling results to {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
