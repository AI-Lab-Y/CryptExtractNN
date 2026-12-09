"""Head-to-head Benchmark: Baseline (Lin et al., Table 5) vs Optimized (dd106 & pure binary64).

Runs each (architecture, method) in an isolated subprocess so Peak RSS (ru_maxrss) is exact
and memory never accumulates across runs. Covers all seven Table 5 architectures up to
6 layers (6, 20, 2, 10, 40), tracking wall-clock time, query counts, E_out, E_param, and Peak RSS.
Saves structured results to benchmarks/results/comparison.json and comparison.md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.alignment import align_and_evaluate
from src.baseline.pipeline import run_baseline_extraction
from src.model import TransformerConfig, TransformerModelPy
from src.optimized.pipeline import run_optimized_extraction
from src.oracle import TransformerOracle, chebyshev_scales

# Exact 7 architectures from Table 5 of Lin et al. (2026)
TABLE5_ARCHS = [
    (2, 12, 3, 4, 16),
    (2, 16, 2, 8, 24),
    (3, 12, 2, 6, 18),
    (3, 12, 3, 4, 16),
    (4, 16, 2, 8, 24),
    (5, 20, 2, 10, 32),
    (6, 20, 2, 10, 40),
]

# Paper's reported Table 5 reference numbers (for direct side-by-side comparison)
PAPER_TABLE5_REF = {
    "(2, 12, 3, 4, 16)": {"k": 8, "time_s": 24.668, "queries": 668376, "E_out": 5.293e-9, "E_param": 3.508e-9},
    "(2, 16, 2, 8, 24)": {"k": 9, "time_s": 72.913, "queries": 1311552, "E_out": 4.521e-8, "E_param": 1.181e-8},
    "(3, 12, 2, 6, 18)": {"k": 9, "time_s": 51.002, "queries": 944376, "E_out": 1.941e-8, "E_param": 3.955e-9},
    "(3, 12, 3, 4, 16)": {"k": 9, "time_s": 52.306, "queries": 929112, "E_out": 4.356e-8, "E_param": 1.467e-8},
    "(4, 16, 2, 8, 24)": {"k": 11, "time_s": 188.887, "queries": 1645002, "E_out": 1.458e-8, "E_param": 1.556e-8},
    "(5, 20, 2, 10, 32)": {"k": 13, "time_s": 609.100, "queries": 2738850, "E_out": 5.513e-7, "E_param": 3.504e-7},
    "(6, 20, 2, 10, 40)": {"k": 15, "time_s": 1510.812, "queries": 4994322, "E_out": 2.392e-5, "E_param": 2.164e-4},
}


def run_worker(arch_idx: int, method: str) -> dict:
    L, d, H1, dh, df = TABLE5_ARCHS[arch_idx]
    cfg = TransformerConfig.uniform(L, d, H1, dh, df)
    model = TransformerModelPy.random(cfg, seed=42)

    if method == "baseline_repro":
        o = TransformerOracle(model, prec_mode=1, num_threads=12)
        rb = run_baseline_extraction(o, q_cubic=8, tau_cubic=1e-3, tau_jac=1e-6, seed=100)
        rep = align_and_evaluate(model, rb.recovered, n_test=1220)
        o.close()
        return {
            "k": rb.k_used,
            "time_s": round(rb.total_time_s, 3),
            "stage_times_s": {k_: round(v_, 3) for k_, v_ in rb.stage_times_s.items()},
            "queries": rb.total_queries,
            "stage_queries": rb.stage_queries,
            "E_out": rep.E_out,
            "E_param": rep.E_param,
            "peak_rss_mb": round(rb.peak_rss_mb, 1),
        }

    if method == "optimized_dd106":
        o = TransformerOracle(model, prec_mode=1, num_threads=12)
        pol_iters = 600 if L <= 3 else (300 if L <= 4 else 180)
        cg_iters = 60 if L <= 4 else 45
        ro = run_optimized_extraction(
            o, single_set_ffn=True, polish=True, polish_max_iters=pol_iters, polish_cg_iters=cg_iters, seed=100
        )
        rep = align_and_evaluate(model, ro.recovered, n_test=1220)
        o.close()
        return {
            "k": ro.k_used,
            "time_s": round(ro.total_time_s, 3),
            "stage_times_s": {k_: round(v_, 3) for k_, v_ in ro.stage_times_s.items()},
            "queries": ro.total_queries,
            "stage_queries": ro.stage_queries,
            "E_out": rep.E_out,
            "E_param": rep.E_param,
            "E_param_attn": rep.E_param_attn,
            "E_param_ffn": rep.E_param_ffn,
            "peak_rss_mb": round(ro.peak_rss_mb, 1),
        }

    if method == "optimized_f64":
        o = TransformerOracle(
            model, prec_mode=0, etas=chebyshev_scales(6, 150.0, 1200.0), num_threads=12
        )
        pol_iters = 1600 if L <= 3 else 1000
        cg_iters = 60 if L <= 3 else 40
        rf = run_optimized_extraction(
            o, single_set_ffn=True, polish=True, polish_max_iters=pol_iters, polish_cg_iters=cg_iters, seed=100
        )
        rep = align_and_evaluate(model, rf.recovered, n_test=1220)
        o.close()
        return {
            "k": rf.k_used,
            "time_s": round(rf.total_time_s, 3),
            "stage_times_s": {k_: round(v_, 3) for k_, v_ in rf.stage_times_s.items()},
            "queries": rf.total_queries,
            "stage_queries": rf.stage_queries,
            "E_out": rep.E_out,
            "E_param": rep.E_param,
            "peak_rss_mb": round(rf.peak_rss_mb, 1),
        }

    raise ValueError(f"Unknown method: {method}")


def invoke_isolated(arch_idx: int, method: str) -> dict:
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker", str(arch_idx), method],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError(f"Worker produced no RESULT_JSON:\n{proc.stdout}\n{proc.stderr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("ARCH_IDX", "METHOD"))
    args = parser.parse_args()

    if args.worker is not None:
        res = run_worker(int(args.worker[0]), args.worker[1])
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return

    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    rows = []

    for idx, arch in enumerate(TABLE5_ARCHS):
        L, d, H1, dh, df = arch
        arch_str = str(arch)
        print(f"\n==================== {arch_str} ====================", flush=True)
        entry = {"arch": arch_str, "paper_ref": PAPER_TABLE5_REF[arch_str]}

        if L <= 3:
            b = invoke_isolated(idx, "baseline_repro")
            entry["baseline_repro"] = b
            print(
                f"  [Baseline Repro dd106] time={b['time_s']:.2f}s, queries={b['queries']:,}, "
                f"E_out={b['E_out']:.2e}, E_param={b['E_param']:.2e}, RSS={b['peak_rss_mb']:.1f}MB",
                flush=True,
            )

        o = invoke_isolated(idx, "optimized_dd106")
        entry["optimized_dd106"] = o
        print(
            f"  [Optimized dd106]      time={o['time_s']:.2f}s, queries={o['queries']:,}, "
            f"E_out={o['E_out']:.2e}, E_param={o['E_param']:.2e}, RSS={o['peak_rss_mb']:.1f}MB",
            flush=True,
        )

        if L <= 4:
            f64 = invoke_isolated(idx, "optimized_f64")
            entry["optimized_f64"] = f64
            print(
                f"  [Optimized PURE f64]   time={f64['time_s']:.2f}s, queries={f64['queries']:,}, "
                f"E_out={f64['E_out']:.2e}, E_param={f64['E_param']:.2e}, RSS={f64['peak_rss_mb']:.1f}MB",
                flush=True,
            )

        rows.append(entry)

    out_json = os.path.join(os.path.dirname(__file__), "results", "comparison.json")
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)

    lines = [
        "# Benchmark Comparison: Baseline (Lin et al., Table 5) vs. Optimized Suite\n",
        "| Architecture | Method | k | Time (s) | Speedup vs Paper | Queries | Query Red. vs Paper | E_out | E_param | Isolated Peak RSS (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in rows:
        arch = e["arch"]
        ref = e["paper_ref"]
        lines.append(
            f"| `{arch}` | Paper Table 5 (bin128) | {ref['k']} | {ref['time_s']:.2f} | 1.0× | "
            f"{ref['queries']:,} | 1.0× | {ref['E_out']:.2e} | {ref['E_param']:.2e} | — |"
        )
        if "baseline_repro" in e:
            b = e["baseline_repro"]
            lines.append(
                f"| `{arch}` | Baseline Repro (dd106) | {b['k']} | {b['time_s']:.2f} | {ref['time_s']/b['time_s']:.1f}× | "
                f"{b['queries']:,} | {ref['queries']/b['queries']:.2f}× | {b['E_out']:.2e} | {b['E_param']:.2e} | {b['peak_rss_mb']:.1f} |"
            )
        o = e["optimized_dd106"]
        lines.append(
            f"| `{arch}` | **Optimized (dd106+Pol)** | {o['k']} | **{o['time_s']:.2f}** | **{ref['time_s']/o['time_s']:.1f}×** | "
            f"**{o['queries']:,}** | **{ref['queries']/o['queries']:.2f}×** | **{o['E_out']:.2e}** | **{o['E_param']:.2e}** | **{o['peak_rss_mb']:.1f}** |"
        )
        if "optimized_f64" in e:
            f64 = e["optimized_f64"]
            lines.append(
                f"| `{arch}` | **Optimized (PURE f64)** | {f64['k']} | **{f64['time_s']:.2f}** | **{ref['time_s']/f64['time_s']:.1f}×** | "
                f"**{f64['queries']:,}** | **{ref['queries']/f64['queries']:.2f}×** | **{f64['E_out']:.2e}** | **{f64['E_param']:.2e}** | **{f64['peak_rss_mb']:.1f}** |"
            )

    out_md = os.path.join(os.path.dirname(__file__), "results", "comparison.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved results to {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
