"""Multi-seed Pure-FP64 L3 End-to-End Multi-Token T5 Recovery Benchmark (Track 3A Iter 02).

Strictly IEEE-754 FP64 / FP64 (target forward / recovery solver) with zero ground-truth leakage,
AST + sys.modules + runtime dtype/finiteness auditing, canonical gauge invariant verification,
and independent unseen multi-length multi-scale end-to-end validation (including far-distance
logarithmic relative position buckets beyond recovery sequence lengths).
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# Silence known benign Apple Accelerate BLAS FPE RuntimeWarnings on finite float64 matmul
# (strict np.all(np.isfinite(...)) assertions remain active inside query_full and audit_fp64_runtime).
warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

from t5_l3_model_fp64 import (
    T5Config,
    audit_fp64_runtime,
    collect_recovered_l3_arrays,
    evaluate_recovered_l3,
    make_blackbox_oracle_full,
)
from recovery_l3_fp64 import recover_dual_stack_l3_fp64


SUITES = {
    "l3_2x2_d16": {
        "cfg": T5Config(
            d=16, heads=4, dkv=4, dff=32,
            enc_layers=2, dec_layers=2,
            buckets=16, max_distance=16, eps=1e-6,
        ),
        "seeds": [7, 13, 29],
    },
    "l3_asym_2x3_d12": {
        "cfg": T5Config(
            d=12, heads=3, dkv=4, dff=24,
            enc_layers=2, dec_layers=3,
            buckets=12, max_distance=16, eps=1e-6,
        ),
        "seeds": [42, 77, 101],
    },
    "l3_3x3_d16": {
        "cfg": T5Config(
            d=16, heads=4, dkv=4, dff=32,
            enc_layers=3, dec_layers=3,
            buckets=16, max_distance=16, eps=1e-6,
        ),
        "seeds": [7, 13, 29],
    },
}


def run_single(suite_name: str, cfg: T5Config, seed: int, verbose: bool = True):
    run_id = f"{suite_name}_s{seed}"
    print("=" * 84, flush=True)
    print(
        f"RUN {run_id}: {cfg.enc_layers}+{cfg.dec_layers}, d={cfg.d}, H={cfg.heads}, "
        f"r={cfg.dkv}, m={cfg.dff}, B={cfg.buckets}, D_max={cfg.max_distance}, seed={seed}",
        flush=True,
    )
    print("Precision policy: Target Forward = IEEE-754 FP64 | Recovery Solver = IEEE-754 FP64", flush=True)
    print("=" * 84, flush=True)

    oracle, hidden_model = make_blackbox_oracle_full(cfg, seed=seed, weight_scale="t5like")
    # Pass ONLY the closure-isolated black-box oracle (NEVER hidden_model!)
    rec_canon, diags = recover_dual_stack_l3_fp64(oracle, solver_seed=2026 + seed, verbose=verbose)

    # Runtime dtype & finiteness audit on ALL recovered tensors
    audit_fp64_runtime(
        collect_recovered_l3_arrays(rec_canon),
        label=f"{run_id}_post_recovery",
        check_source_dir=Path(__file__).resolve().parent,
    )

    # Independent post-hoc evaluation against hidden_model
    ev = evaluate_recovered_l3(hidden_model, rec_canon, eval_seed=99900 + seed)
    st = diags["oracle_stats"]
    print(
        f"RESULT {run_id}: l3_pass={ev['l3_pass']} | all_signs={ev['all_signs_correct']} | "
        f"g_dec={ev['g_dec_rel_err']:.2e}",
        flush=True,
    )
    print(
        f"  Dec Self: VO={ev['dec_self']['VO_max_rel']:.2e}, QK={ev['dec_self']['QK_max_rel']:.2e}, "
        f"bias_abs={ev['dec_self']['bias_max_abs']:.2e} ({ev['dec_self']['n_buckets_checked']} buckets)",
        flush=True,
    )
    print(
        f"  Cross   : VO={ev['cross']['VO_max_rel']:.2e}, QK={ev['cross']['QK_max_rel']:.2e}",
        flush=True,
    )
    print(
        f"  Enc Self: VO={ev['enc_self']['VO_max_rel']:.2e}, QK={ev['enc_self']['QK_max_rel']:.2e}, "
        f"bias_abs={ev['enc_self']['bias_max_abs']:.2e} ({ev['enc_self']['n_buckets_checked']} buckets)",
        flush=True,
    )
    print(
        f"  Worst canon param err: {ev['worst_canon_param_err']:.3e} | "
        f"Unseen multi-len ({ev['unseen_multilength']['total_seqs']} seqs): "
        f"max_abs={ev['unseen_multilength']['max_abs']:.3e}, max_rel={ev['unseen_multilength']['max_rel']:.3e}",
        flush=True,
    )
    print(
        f"  Unseen per-length max_abs: "
        + ", ".join(f"{k}:{v['max_abs']:.2e}" for k, v in ev["unseen_multilength"]["per_length"].items()),
        flush=True,
    )
    print(
        f"  Queries={st['queries']:,} | max_probe_norm=(Xe={st['max_xe_norm']:.2e}, Yd={st['max_yd_norm']:.2e}) | "
        f"max_len_seen=(ne={st['max_ne_seen']}, nd={st['max_nd_seen']}) | time={diags['total_elapsed_sec']:.1f}s",
        flush=True,
    )
    return {
        "run_id": run_id,
        "suite": suite_name,
        "seed": seed,
        "precision": {"target_forward": "IEEE-754 float64", "recovery_solver": "IEEE-754 float64"},
        "diagnostics": diags,
        "evaluation": ev,
    }


def main():
    parser = argparse.ArgumentParser(description="Track 3A Iter 02: Pure-FP64 L3 Multi-Token T5 Recovery")
    parser.add_argument("--suite", choices=list(SUITES.keys()) + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=None, help="Run a single custom seed for the selected suite")
    parser.add_argument("--out-json", type=str, default=None, help="Output JSON path (default: iter02_results.json)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    # Static AST + runtime precision policy audit BEFORE running anything
    audit_fp64_runtime(label="startup_ast_audit", check_source_dir=here)
    print("[AUDIT] Startup AST + sys.modules strict FP64 audit PASSED.", flush=True)

    suite_names = list(SUITES.keys()) if args.suite == "all" else [args.suite]
    results = []
    t_start = time.time()
    for sname in suite_names:
        cfg = SUITES[sname]["cfg"]
        seeds = [args.seed] if args.seed is not None else SUITES[sname]["seeds"]
        for seed in seeds:
            results.append(run_single(sname, cfg, seed, verbose=not args.quiet))

    audit_fp64_runtime(label="final_ast_audit", check_source_dir=here)
    n_pass = sum(1 for r in results if r["evaluation"]["l3_pass"])
    summary = {
        "precision": {"target_forward": "IEEE-754 float64", "recovery_solver": "IEEE-754 float64"},
        "n_runs": len(results),
        "n_l3_pass": n_pass,
        "all_passed": n_pass == len(results),
        "total_elapsed_sec": time.time() - t_start,
        "runs": results,
    }

    out_path = Path(args.out_json) if args.out_json else (here / "iter02_results.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 84, flush=True)
    print(
        f"SUMMARY: {n_pass}/{len(results)} L3 PASS | total_time={summary['total_elapsed_sec']:.1f}s | "
        f"saved -> {out_path}",
        flush=True,
    )
    print("=" * 84, flush=True)
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
