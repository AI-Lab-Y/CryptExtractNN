"""Full End-to-End Zero-Leakage Recovery Runner for Real EleutherAI/pythia-70m (Native IEEE-754 FP64).

Track 1B-70M (`iter_01_pythia70m_fp64_e2e_l3`).
Supports full end-to-end execution (`--seed 42`) as well as resuming from cached checkpoints
(`--resume-from stage1|stage2|stage3`). Strictly destroys the online oracle BEFORE loading
any ground-truth weights in `eval_posthoc_e2e.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_posthoc_e2e import evaluate_canonical_e2e_posthoc
from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    get_peak_rss_mb,
)
from stage1_attention_48h_fp64 import run_stage1_attention_48h
from stage2_ffn_12288_fp64 import run_stage2_ffn_12288
from stage3_algo_order_6l_fp64 import run_stage3_algo_order_6l
from stage4_multigrid_polish_fp64 import run_stage4_p42_polish
from target_real_pythia70m_fp64 import RealPythia70MFP64Oracle


def save_canon_npz(path: Path, canon: dict) -> None:
    d = {"mean_bias_sum": np.array([float(canon["mean_bias_sum"])], dtype=np.float64)}
    for l, ly in enumerate(canon["layers"]):
        for k, v in ly.items():
            d[f"l{l}_{k}"] = v
    np.savez(path, **d)


def load_canon_npz(path: Path) -> dict:
    z = np.load(path)
    keys = ("Q_eff", "bq_eff", "K_eff", "bk_rot", "V_eff", "O_eff", "W_eff", "b_eff", "A_eff", "c_U")
    layers = [{k: z[f"l{l}_{k}"].copy() for k in keys} for l in range(6)]
    return {
        "layers": layers,
        "mean_bias_sum": float(z["mean_bias_sum"][0]),
        "canon_param_count": 18872059,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-from", type=str, default="none", choices=["none", "stage1", "stage2", "stage3"])
    ap.add_argument("--oracle-backend", type=str, default="auto", choices=["auto", "torch_cpu", "torch_cuda", "numpy"])
    ap.add_argument("--iters-4a", type=int, default=7)
    ap.add_argument("--iters-4b", type=int, default=5)
    ap.add_argument("--skip-stage4", action="store_true")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    weights_dir = ROOT / "weights_pythia70m"
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    backend = ("torch_cuda" if torch.cuda.is_available() else "torch_cpu") if args.oracle_backend == "auto" else args.oracle_backend

    # 1. Strict compliance audit BEFORE instantiating online oracle
    rt_info = audit_ieee754_runtime("online_fp64_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)
    ast_model = audit_static_ast([ROOT / "target_real_pythia70m_fp64.py"], mode="fp64", forbid_scipy=True)
    ast_solver = audit_static_ast(
        [
            ROOT / "common_fp64.py",
            ROOT / "stage1_attention_48h_fp64.py",
            ROOT / "stage2_ffn_12288_fp64.py",
            ROOT / "stage3_algo_order_6l_fp64.py",
            ROOT / "stage4_multigrid_polish_fp64.py",
        ],
        mode="leak_only",
    )
    assert not ast_model["hp_violations"] and not ast_model["leak_violations"], ast_model
    assert not ast_solver["leak_violations"], ast_solver

    oracle = RealPythia70MFP64Oracle(weights_dir, backend=backend, audit_enabled=True, verify_sha256=True)
    zl_info = check_zero_leakage_oracle(
        oracle,
        allowed_attrs=("config", "auditor", "torch_auditor", "calls", "tokens_queried", "sha256", "load_stats", "_run_forward"),
    )

    s1_path = res_dir / f"stage1_seed{seed}.npz"
    s2_path = res_dir / f"stage2_seed{seed}.npz"
    s3_path = res_dir / f"stage3_seed{seed}.npz"
    s4_path = res_dir / f"stage4_seed{seed}.npz"

    timings = {}
    stage_diags = {}

    # ---- Stage 1 ----
    if args.resume_from in ("stage1", "stage2", "stage3") and s1_path.exists():
        print(f"[Resume] Loading Stage 1 from {s1_path}")
        z1 = np.load(s1_path)
        s1 = {k: z1[k].copy() for k in z1.files}
    else:
        s1 = run_stage1_attention_48h(oracle, seed=seed, verbose=True)
        np.savez(
            s1_path,
            M_ov_full=s1["M_ov_full"], O_eff=s1["O_eff"], V_eff=s1["V_eff"],
            Q_eff=s1["Q_eff"], bq_eff=s1["bq_eff"], K_eff=s1["K_eff"], bk_rot=s1["bk_rot"],
        )
        timings["stage1_sec"] = s1["total_sec"]
        stage_diags["stage1"] = {"1a": s1["diag_1a"], "1b": s1["diag_1b"], "1c": s1["diag_1c"]}
    gc.collect()

    # ---- Stage 2 ----
    if args.resume_from in ("stage2", "stage3") and s2_path.exists():
        print(f"[Resume] Loading Stage 2 from {s2_path}")
        z2 = np.load(s2_path)
        s2 = {k: z2[k].copy() for k in z2.files}
    else:
        M_ov_sum = np.sum(s1["M_ov_full"], axis=0)
        s2 = run_stage2_ffn_12288(oracle, M_ov_sum, seed=seed, verbose=True)
        np.savez(s2_path, W_eff=s2["W_eff"], b_eff=s2["b_eff"], A_eff=s2["A_eff"], c_tot=s2["c_tot"])
        timings["stage2_sec"] = s2["total_sec"]
        stage_diags["stage2"] = {"2a": s2["diag_2a"], "2b": s2["diag_2b"], "2c": s2["diag_2c"], "2d": s2["diag_2d"]}
    gc.collect()

    # ---- Stage 3 ----
    if args.resume_from == "stage3" and s3_path.exists():
        print(f"[Resume] Loading Stage 3 from {s3_path}")
        canon_s3 = load_canon_npz(s3_path)
    else:
        s3 = run_stage3_algo_order_6l(oracle, s1, s2, seed=seed, verbose=True)
        canon_s3 = s3["canon"]
        save_canon_npz(s3_path, canon_s3)
        timings["stage3_sec"] = s3["total_sec"]
        stage_diags["stage3"] = s3["diag"]
    del s1, s2
    gc.collect()

    # ---- Stage 4 ----
    if args.skip_stage4:
        canon_fin = canon_s3
    else:
        s4 = run_stage4_p42_polish(
            oracle, canon_s3, seed=seed, max_iters_4a=args.iters_4a, max_iters_4b=args.iters_4b, verbose=True
        )
        canon_fin = s4["canon"]
        save_canon_npz(s4_path, canon_fin)
        timings["stage4_sec"] = s4["total_sec"]
        stage_diags["stage4"] = {
            "metrics_pre": s4["metrics_pre"],
            "metrics_post": s4["metrics_post"],
            "train_tokens": s4["train_tokens"],
            "diag": s4["diag"],
        }

    # Record online oracle statistics and DESTROY online oracle strictly BEFORE post-hoc eval!
    oracle_stats = {
        "backend": backend,
        "calls": oracle.calls,
        "tokens_queried": oracle.tokens_queried,
        "numpy_checked_ops": oracle.auditor.checked_ops,
        "torch_fp64_checked_ops": oracle.torch_auditor.checked_ops,
        "sha256": oracle.sha256,
        "load_stats": oracle.load_stats,
    }
    del oracle
    gc.collect()

    # ---- Strictly Post-Hoc Evaluation ----
    ev_posthoc = evaluate_canonical_e2e_posthoc(canon_fin, weights_dir, eval_seed=20261203 + seed, verbose=True)

    summary = {
        "seed": seed,
        "resume_from": args.resume_from,
        "oracle_backend": backend,
        "precision_report": {
            "online_oracle_precision": "IEEE-754 FP64 (strict native float64, 52-bit mantissa)",
            "offline_solver_precision": "IEEE-754 FP64 (with strictly offline FP32-inner CG acceleration in 4B-1 P-71B and 4B-2 P-85 multigrid inner preconditioner, projected via exact FP64 H_vp^(64) Ritz-Galerkin normal equations, exact FP64 L_phi, and exact FP64 residuals)",
        },
        "total_sec": time.perf_counter() - t0_all,
        "peak_rss_mb": get_peak_rss_mb(),
        "compliance": {
            "runtime_ieee754": rt_info,
            "ast_model_fp64": ast_model,
            "ast_solver_leak_only": ast_solver,
            "zero_leakage": zl_info,
        },
        "oracle_stats": oracle_stats,
        "timings": timings,
        "stage_diags": stage_diags,
        "posthoc_eval": ev_posthoc,
    }
    out_json = res_dir / f"e2e_seed{seed}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} | Total={summary['total_sec']:.1f}s | Peak RSS={summary['peak_rss_mb']:.1f} MiB")


if __name__ == "__main__":
    main()
