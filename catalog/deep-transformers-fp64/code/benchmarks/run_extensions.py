"""Benchmark Suite for All Beyond-Barrier Optimizations, Extensions, and Appendix C Rank Tests.

Each extension benchmark runs in an isolated subprocess for exact Peak RSS accounting.

Tests:
  1. Breaking 2*d_head <= d+1 (d_head = d = 8) + Unknown Custom RoPE (Ext 5C) + Learned Gains
  2. Breaking H <= d AND 2*d_head <= d+1 (L=2, d=8, H=10 > 8, d_head=6 -> 2dh=12 > 9) via Opt 2C
  3. Triple-Barrier Breaker: H=10 > d=7, 2*d_head=12 > d+1=8, m=24 > max_m_cubic(5)=10 (Opt 1D + 2C!)
  4. Final RMSNorm + Learned Gain + Vocabulary Unembedding Logits (vocab=24) (Ext 5A)
  5. Grouped-Query Attention (GQA: H=4, H_kv=2) with Automatic Group Discovery (Ext 5B-i)
  6. Additive Biases on ALL 7 projections (bQ, bK, bV, bO, bgate, bup, bdown) (Ext 5B-ii)
  7. Exact IEEE binary128 (MPFR 113-bit) Verification of Optimized Pipeline on (2, 12, 3, 4, 16)
  8. Appendix C Exact Finite-Field Boundary Rank Tests (3->4 for k=3..12 AND 5->6 for k=3..7)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.alignment import align_and_evaluate
from src.appendix_c import run_appendix_c_suite
from src.model import TransformerConfig, TransformerModelPy
from src.optimized.pipeline import run_optimized_extraction
from src.oracle import TransformerOracle


def get_cases():
    return [
        (
            "1. Full d_head=d + Unknown RoPE + Gains",
            TransformerConfig.uniform(
                2, 8, 2, 8, 12, rope_theta=np.array([1.37, 0.81, 0.29, 0.045]), use_rmsnorm_gains=True
            ),
            dict(unknown_rope=True, polish=True),
            1, 84,
        ),
        (
            "2. Beyond H<=d & 2*dh<=d+1 (L=2,d=8,H=10,dh=6)",
            TransformerConfig.uniform(2, 8, 5, 6, 12),
            dict(polish=True),
            1, 88,
        ),
        (
            "3. Triple-Barrier Breaker (d=7,H=10>7,2dh=12>8,m=24>10)",
            TransformerConfig.uniform(2, 7, 5, 6, 12),
            dict(polish=True),
            1, 99,
        ),
        (
            "4. Final RMSNorm + Gain + Logits (V=24)",
            TransformerConfig.uniform(2, 10, 2, 4, 10, has_final_norm=True, vocab_size=24, use_rmsnorm_gains=True),
            dict(polish=True),
            1, 51,
        ),
        (
            "5. GQA (H=4, H_kv=2) Auto-Discovery + Gains",
            TransformerConfig.uniform(2, 10, 4, 4, 12, H_kv1=2, use_rmsnorm_gains=True),
            dict(polish=True),
            1, 62,
        ),
        (
            "6. Full Additive Biases (all 7 proj biases)",
            TransformerConfig.uniform(2, 10, 2, 4, 10, use_biases=True),
            dict(polish=True),
            1, 73,
        ),
        (
            "7. Exact MPFR binary128 Verification (2,12,3,4,16)",
            TransformerConfig.uniform(2, 12, 3, 4, 16),
            dict(polish=True, polish_max_iters=800),
            2, 42,
        ),
    ]


def run_worker(case_idx: int) -> dict:
    name, cfg, kwargs, pmode, seed = get_cases()[case_idx]
    model = TransformerModelPy.random(cfg, seed=seed)
    oracle = TransformerOracle(model, prec_mode=pmode, num_threads=12)
    res = run_optimized_extraction(oracle, seed=100, **kwargs)
    rep = align_and_evaluate(model, res.recovered, n_test=1220)
    oracle.close()
    return {
        "case": name,
        "prec_mode": pmode,
        "time_s": round(res.total_time_s, 3),
        "queries": res.total_queries,
        "E_out": rep.E_out,
        "E_param": rep.E_param,
        "E_param_attn": rep.E_param_attn,
        "E_param_ffn": rep.E_param_ffn,
        "E_unemb": rep.E_unemb,
        "E_rope": rep.E_rope,
        "peak_rss_mb": round(res.peak_rss_mb, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=None)
    args = parser.parse_args()

    if args.worker is not None:
        rec = run_worker(args.worker)
        print("RESULT_JSON:" + json.dumps(rec), flush=True)
        return

    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    cases = get_cases()
    results = []

    for idx, (name, _, _, _, _) in enumerate(cases):
        print(f"\n--- Running: {name} ---", flush=True)
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", str(idx)],
            capture_output=True,
            text=True,
            check=True,
        )
        rec = None
        for line in reversed(proc.stdout.strip().splitlines()):
            if line.startswith("RESULT_JSON:"):
                rec = json.loads(line[len("RESULT_JSON:"):])
                break
        assert rec is not None, f"No RESULT_JSON:\n{proc.stdout}\n{proc.stderr}"
        results.append(rec)
        print(
            f"  time={rec['time_s']:.2f}s, queries={rec['queries']:,}, "
            f"E_out={rec['E_out']:.2e}, E_param={rec['E_param']:.2e}, "
            f"E_unemb={rec['E_unemb']:.2e}, E_rope={rec['E_rope']:.2e}, RSS={rec['peak_rss_mb']:.1f}MB",
            flush=True,
        )

    print("\n--- Running Appendix C Exact Finite-Field Boundary Rank Tests ---", flush=True)
    apx = run_appendix_c_suite(k_cubic_max=12, k_quintic_max=7)
    for r in apx["cubic_3_to_4"]:
        assert r["boundary_ok"] and r["control_gt"], f"Cubic failed at k={r['k']}"
    for r in apx["quintic_5_to_6"]:
        assert r["boundary_ok"] and r["control_gt"], f"Quintic failed at k={r['k']}"
    print("  ALL Appendix C 3->4 (k=3..12) AND 5->6 (k=3..7) exact GF(p) tests PASSED 100%!", flush=True)

    payload = {"extensions": results, "appendix_c": apx}
    out_json = os.path.join(os.path.dirname(__file__), "results", "extensions.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Beyond-Barrier Optimizations & Extensions Benchmark\n",
        "| Setting | Time (s) | Queries | E_out | E_param | Extra Metric | Isolated Peak RSS (MB) |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for r in results:
        extra = "—"
        if r["E_rope"] > 0 or "RoPE" in r["case"]:
            extra = f"E_rope={r['E_rope']:.2e}"
        elif r["E_unemb"] > 0 or "Logits" in r["case"]:
            extra = f"E_unemb={r['E_unemb']:.2e}"
        elif "GQA" in r["case"]:
            extra = "H_kv=[2,2] auto-grouped"
        elif "MPFR" in r["case"]:
            extra = "exact MPFR 113-bit"
        lines.append(
            f"| {r['case']} | {r['time_s']:.2f} | {r['queries']:,} | "
            f"{r['E_out']:.2e} | {r['E_param']:.2e} | {extra} | {r['peak_rss_mb']:.1f} |"
        )
    out_md = os.path.join(os.path.dirname(__file__), "results", "extensions.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved extension results to {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
