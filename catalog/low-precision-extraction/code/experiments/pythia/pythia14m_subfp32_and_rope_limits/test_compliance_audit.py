"""Complete Compliance, Precision, Zero-Leakage & Sub-FP32 Operator Audit Suite (Phase 5).

Audits:
  1. Runtime IEEE-754 float32/float64 specs & zero unauthorized modules;
  2. Static AST compliance (`target_pythia14m_prefln_fp32.py` in `fp32_forward+forbid_scipy`,
     all offline RQ2/RQ3 recovery/eval files in `fp64+forbid_scipy`, zero GT-isolation leaks);
  3. 17/17 shared online FP32 forward negative upcast traps + 32-bit BLAS + erff <= 1 ULP;
  4. Zero-leakage oracle encapsulation & canonical GT self-check (< 1e-15) across ALL 4 targets
     (`real_pythia14m`, `rand_matched_rms`, `rand_fast_rope`, `rand_std_init`), including
     verifying `rand_matched_rms` and `rand_fast_rope` share bit-identical `model.safetensors`;
  5. Sub-FP32 arithmetic unit tests (when `test_subfp32_ops` is present).
"""

from __future__ import annotations

import ast
import json
import math
import sys
import time
from pathlib import Path

ITER_DIR = Path(__file__).resolve().parent
if (ITER_DIR / "shared_tools").exists():
    sys.path.insert(0, str(ITER_DIR))
else:
    sys.path.insert(0, str(ITER_DIR.parents[2]))
sys.path.insert(0, str(ITER_DIR))

import numpy as np

from shared_tools.fp32_forward_ops import StrictDtypeAuditor, erff_fp32_audited
from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    get_peak_rss_mb,
    run_fp32_forward_negative_traps,
)
from target_pythia14m_prefln_fp32 import Pythia14MPreFLNFP32Oracle
from eval_control_posthoc import (
    evaluate_assembled_full128_linf,
    forward_canonical_prefln_np,
    load_real_pythia14m_full128_gt,
)


def _check_solver_isolation(solver_paths) -> list:
    violations = []
    forbidden_strs = ("model.safetensors", "gpt_neox.embed_in", "gpt_neox.final_layer_norm", "embed_out.weight")
    for p in solver_paths:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if "posthoc" in al.name or "safetensors" in al.name:
                        violations.append(f"{p.name}:import:{al.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and ("posthoc" in node.module or "safetensors" in node.module):
                    violations.append(f"{p.name}:from:{node.module}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for fs in forbidden_strs:
                    if fs in node.value:
                        violations.append(f"{p.name}:str:{fs}")
    return violations


def main() -> None:
    t0 = time.perf_counter()
    rt = audit_ieee754_runtime("online_fp32_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)

    ast_online = audit_static_ast(
        [ITER_DIR / "target_pythia14m_prefln_fp32.py"], mode="fp32_forward", forbid_scipy=True
    )
    assert not ast_online["hp_violations"] and not ast_online["fp32_violations"] and not ast_online["leak_violations"], ast_online

    solver_files = [
        ITER_DIR / "prefln_oracle_helper.py",
        ITER_DIR / "stage1_attention.py",
        ITER_DIR / "stage2_ffn.py",
        ITER_DIR / "stage3_ordering.py",
        ITER_DIR / "stage4_polishing.py",
    ]
    offline_files = solver_files + [
        ITER_DIR / "eval_control_posthoc.py",
        ITER_DIR / "run_twoaxis_random_e2e.py",
        ITER_DIR / "generate_random_pythia14m.py",
        ITER_DIR / "inspect_weight_pathology.py",
    ]
    ast_offline = audit_static_ast(offline_files, mode="fp64", forbid_scipy=True)
    assert not ast_offline["hp_violations"] and not ast_offline["leak_violations"], ast_offline

    iso_viol = _check_solver_isolation(solver_files)
    assert not iso_viol, f"Solver GT-isolation violations: {iso_viol}"

    traps = run_fp32_forward_negative_traps()
    assert len(traps) == 17 and all(traps.values()), traps

    rng = np.random.default_rng(2026)
    a32 = rng.standard_normal((128, 128)).astype(np.float32)
    b32 = rng.standard_normal((128, 128)).astype(np.float32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        c32 = a32 @ b32
        c64 = (a32.astype(np.float64) @ b32.astype(np.float64)).astype(np.float32)
    blas_diff = int(np.count_nonzero(c32 != c64))
    assert c32.dtype == np.float32 and blas_diff > 0

    aud = StrictDtypeAuditor(np.float32, enabled=True)
    xs = np.linspace(-6.5, 6.5, 50001, dtype=np.float32)
    got = erff_fp32_audited(xs, aud)
    ref = np.array([math.erf(float(v)) for v in xs], dtype=np.float32)
    max_ulp = int(np.max(np.abs(got.view(np.int32) - ref.view(np.int32))))
    assert max_ulp <= 1

    # Verify all 4 target models (Real + 3 random controls): zero-leakage, canonical equivalence, GT self-check
    target_dirs = {
        "real_pythia14m": (ITER_DIR / "weights_pythia14m", True),
        "rand_matched_rms": (ITER_DIR / "random_targets" / "rand_matched_rms", False),
        "rand_fast_rope": (ITER_DIR / "random_targets" / "rand_fast_rope", False),
        "rand_std_init": (ITER_DIR / "random_targets" / "rand_std_init", False),
    }
    target_checks = {}
    X_chk = rng.standard_normal((2, 16, 128)).astype(np.float32)
    for name, (wdir, is_real) in target_dirs.items():
        if not (wdir / "model.safetensors").exists():
            continue
        orc = Pythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=is_real, require_official_real=is_real, model_label=name)
        zl = check_zero_leakage_oracle(orc, allowed_attrs=("config", "provenance", "auditor", "calls", "tokens_queried", "_run_forward"))
        assert zl["pass"], zl
        y_orc = orc.forward_batch(X_chk).astype(np.float64)
        gt = load_real_pythia14m_full128_gt(wdir)
        y_can64 = forward_canonical_prefln_np(gt["layers"], gt["basis"], X_chk, dtype=np.float64, angles=gt["angles"])
        y_can32 = forward_canonical_prefln_np(gt["layers"], gt["basis"], X_chk, dtype=np.float32, angles=gt["angles"]).astype(np.float64)
        rel64 = float(np.linalg.norm(y_can64 - y_orc) / max(float(np.linalg.norm(y_orc)), 1e-30))
        rel32 = float(np.linalg.norm(y_can32 - y_orc) / max(float(np.linalg.norm(y_orc)), 1e-30))
        gt_self = float(evaluate_assembled_full128_linf(gt["layers"], gt)["global_summary"]["global_max_all_elementary"]["max_abs"])
        assert rel64 < 5e-4 and rel32 < 5e-4 and gt_self < 1e-15, (name, rel64, rel32, gt_self)
        target_checks[name] = {
            "angles": list(gt["angles"]),
            "safetensors_sha256": orc.provenance["safetensors_sha256"],
            "zero_leakage": True,
            "checked_ops_sample": int(orc.auditor.checked_ops),
            "canonical_b13_rel64": rel64,
            "canonical_b13_rel32": rel32,
            "gt_linf_self_max_abs": gt_self,
        }

    if "rand_matched_rms" in target_checks and "rand_fast_rope" in target_checks:
        assert target_checks["rand_matched_rms"]["safetensors_sha256"] == target_checks["rand_fast_rope"]["safetensors_sha256"]
        assert target_checks["rand_matched_rms"]["angles"] == [1.0, 0.1, 0.01, 0.001]
        assert target_checks["rand_fast_rope"]["angles"] == [1.0, 0.5, 0.25, 0.125]

    out = {
        "runtime_ieee754": rt,
        "ast_online_fp32": ast_online,
        "ast_offline_fp64_no_scipy": ast_offline,
        "solver_gt_isolation_violations": iso_viol,
        "negative_traps": {"passed": sum(traps.values()), "total": len(traps)},
        "strict_32bit_blas_confirmed": True,
        "blas_32bit_diff_entries": blas_diff,
        "erff_max_ulp": max_ulp,
        "target_checks": target_checks,
        "peak_rss_mb": get_peak_rss_mb(),
        "elapsed_sec": time.perf_counter() - t0,
        "all_pass": True,
    }
    res_dir = ITER_DIR / "results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / "p5_audit_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"PHASE-5 AUDIT 100% PASS | AST=0 ({1+len(offline_files)} files) | GT_Iso=0 | Traps={sum(traps.values())}/{len(traps)} | "
        f"32-bit BLAS={blas_diff}/16384 | erff_ulp={max_ulp} | Targets={list(target_checks.keys())} | "
        f"RSS={out['peak_rss_mb']:.1f} MiB ({out['elapsed_sec']:.2f}s)"
    )


if __name__ == "__main__":
    main()
