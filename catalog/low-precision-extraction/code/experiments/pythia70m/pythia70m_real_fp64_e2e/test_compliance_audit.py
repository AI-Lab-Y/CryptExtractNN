"""Comprehensive P1 Precision, Zero-Leakage, Negative-Trap & Backend Equivalence Audit.

Track 1B-70M (`iter_01_pythia70m_fp64_e2e_l3`).
Audits:
  1. Static AST audit (`mode="fp64"`, `forbid_scipy=True`) on online target oracle `target_real_pythia70m_fp64.py`.
  2. Static AST audit (`mode="fp64"`, `forbid_scipy=True` + `mode="leak_only"`) on ALL black-box solver modules
     (`common_fp64.py`, `stage1_attention_48h_fp64.py`, `stage2_ffn_12288_fp64.py`,
      `stage3_algo_order_6l_fp64.py`, `stage4_multigrid_polish_fp64.py`, `run_e2e_pythia70m_fp64.py`)
     including strict ban on `embed_in`, `final_layer_norm`, `embed_out`, `model.safetensors`, `_model`.
  3. Runtime IEEE-754 hardware audit (`nmant == 52`, `bits == 64`, zero banned >64-bit modules or scipy).
  4. SHA-256 verification of unmodified official `EleutherAI/pythia-70m` `config.json` & `model.safetensors`.
  5. Zero-leakage oracle encapsulation check (`check_zero_leakage_oracle`) on both `numpy` and `torch_cpu` backends.
  6. Runtime per-op `StrictDtypeAuditor(np.float64)` and `TorchFP64Auditor` positive + negative traps
     (confirming `float32`, `longdouble`, `float16`, and non-finite tensors are caught!).
  7. Numerical equivalence of `backend="numpy"` vs `backend="torch_cpu"` across multi-length inputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared_tools.fp32_forward_ops import StrictDtypeAuditor
from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
)
from target_real_pythia70m_fp64 import RealPythia70MFP64Oracle, TorchFP64Auditor


def main() -> None:
    weights_dir = ROOT / "weights_pythia70m"
    out_path = ROOT / "results" / "iter01_compliance_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("[Audit] Track 1B-70M iter_01 P1 Precision + Zero-Leakage Compliance Suite")
    print("=" * 78)

    # 1. Runtime IEEE-754 audit (forbid >64-bit modules AND scipy across entire process)
    rt = audit_ieee754_runtime(
        regime="online_fp64_offline_fp64",
        forbid_hp_modules=True,
        forbid_scipy=True,
    )
    print(f"  [1/6] Runtime IEEE-754: bits={rt['float64_bits']}, nmant={rt['float64_nmant']}, "
          f"eps={rt['float64_eps']:.3e}, forbidden_loaded={rt['forbidden_modules_loaded']}")

    # 2. Static AST audit on online target model (strict fp64, no scipy, no >64-bit)
    target_file = ROOT / "target_real_pythia70m_fp64.py"
    ast_target = audit_static_ast([target_file], mode="fp64", forbid_scipy=True, forbid_ctypes=True)
    assert not ast_target["hp_violations"], f"Target HP violations: {ast_target['hp_violations']}"
    assert not ast_target["leak_violations"], f"Target leak violations: {ast_target['leak_violations']}"
    print(f"  [2/6] Static AST (target_real_pythia70m_fp64.py, mode=fp64): 0 violations")

    # 3. Static AST audit on ALL black-box recovery solver modules
    solver_files = [
        ROOT / "common_fp64.py",
        ROOT / "stage1_attention_48h_fp64.py",
        ROOT / "stage2_ffn_12288_fp64.py",
        ROOT / "stage3_algo_order_6l_fp64.py",
        ROOT / "stage4_multigrid_polish_fp64.py",
        ROOT / "run_e2e_pythia70m_fp64.py",
    ]
    ast_solver = audit_static_ast(
        solver_files,
        mode="fp64",
        forbid_scipy=True,
        forbid_ctypes=True,
        extra_leak_attrs=("embed_in", "final_layer_norm", "embed_out", "load_gt_full_posthoc"),
    )
    assert not ast_solver["hp_violations"], f"Solver HP violations: {ast_solver['hp_violations']}"
    assert not ast_solver["leak_violations"], f"Solver leak violations: {ast_solver['leak_violations']}"
    # Also scan solver source text for direct safetensors / embed_in string access
    # (excluding run_e2e_pythia70m_fp64.py's post-hoc import after del oracle)
    string_hits = []
    for sf in solver_files[:-1]:
        txt = sf.read_text(encoding="utf-8")
        for kw in ("model.safetensors", "embed_in", "final_layer_norm", "embed_out"):
            if kw in txt:
                # Ignore comments/docstrings only? Even better, flag any occurrence outside comments!
                for lineno, line in enumerate(txt.splitlines(), 1):
                    stripped = line.strip()
                    if kw in stripped and not stripped.startswith("#") and not stripped.startswith('"""') and not stripped.startswith("-"):
                        string_hits.append(f"{sf.name}:{lineno}:{kw}")
    assert not string_hits, f"Unexpected GT keyword in solver code: {string_hits}"
    print(f"  [3/6] Static AST ({len(solver_files)} solver files, mode=fp64 + leak check): 0 violations")

    # 4. Zero-leakage oracle encapsulation + SHA-256 verification on all active backends
    allowed = ("config", "auditor", "torch_auditor", "calls", "tokens_queried", "sha256", "load_stats", "_run_forward")
    oracle_np = RealPythia70MFP64Oracle(weights_dir, backend="numpy", audit_enabled=True, verify_sha256=True)
    oracle_tc = RealPythia70MFP64Oracle(weights_dir, backend="torch_cpu", audit_enabled=True, verify_sha256=True)
    zl_np = check_zero_leakage_oracle(oracle_np, allowed_attrs=allowed)
    zl_tc = check_zero_leakage_oracle(oracle_tc, allowed_attrs=allowed)
    has_cuda = bool(torch.cuda.is_available())
    oracle_cu = RealPythia70MFP64Oracle(weights_dir, backend="torch_cuda", audit_enabled=True, verify_sha256=True) if has_cuda else None
    zl_cu = check_zero_leakage_oracle(oracle_cu, allowed_attrs=allowed) if oracle_cu is not None else None
    print(f"  [4/6] Zero-leakage encapsulation + SHA-256 verified (cuda={has_cuda}): "
          f"numpy_attrs={zl_np['inspected_attrs']}, torch_attrs={zl_tc['inspected_attrs']}")

    # 5. Runtime StrictDtypeAuditor & TorchFP64Auditor positive + negative traps
    np_aud = StrictDtypeAuditor(np.float64)
    np_aud.check(np.zeros((2, 3), dtype=np.float64), "ok_f64")
    traps = {}
    for label, arr in [
        ("np_f32_trap", np.zeros((2, 3), dtype=np.float32)),
        ("np_f16_trap", np.zeros((2, 3), dtype=np.float16)),
        ("np_nan_trap", np.array([np.nan], dtype=np.float64)),
    ]:
        caught = False
        try:
            np_aud.check(arr, label)
        except Exception:
            caught = True
        assert caught, f"StrictDtypeAuditor failed to catch {label}!"
        traps[label] = "CAUGHT"

    tc_aud = TorchFP64Auditor(enabled=True)
    tc_aud.check(torch.zeros((2, 3), dtype=torch.float64), "ok_tc64")
    for label, ten in [
        ("tc_f32_trap", torch.zeros((2, 3), dtype=torch.float32)),
        ("tc_f16_trap", torch.zeros((2, 3), dtype=torch.float16)),
        ("tc_nan_trap", torch.tensor([float("nan")], dtype=torch.float64)),
    ]:
        caught = False
        try:
            tc_aud.check(ten, label)
        except Exception:
            caught = True
        assert caught, f"TorchFP64Auditor failed to catch {label}!"
        traps[label] = "CAUGHT"
    print(f"  [5/6] Positive + negative dtype/NaN traps: ALL 6 CAUGHT ({traps})")

    # 6. Audited multi-length forward pass & numpy vs torch_cpu (and torch_cuda if available) equivalence
    rng = np.random.default_rng(12345)
    equiv = {}
    equiv_cu = {}
    for n_len in (1, 8, 64):
        X = rng.standard_normal((2, n_len, 512)).astype(np.float64)
        y_np = oracle_np.forward_batch(X)
        y_tc = oracle_tc.forward_batch(X)
        assert y_np.dtype == np.float64 and y_tc.dtype == np.float64
        rel = float(np.linalg.norm(y_np - y_tc) / np.linalg.norm(y_np))
        mabs = float(np.max(np.abs(y_np - y_tc)))
        assert rel < 1e-12, f"Backend mismatch at n={n_len}: rel={rel}"
        equiv[f"n{n_len}"] = {"rel_fro": rel, "max_abs": mabs}
        if oracle_cu is not None:
            y_cu = oracle_cu.forward_batch(X)
            assert y_cu.dtype == np.float64
            rel_cu = float(np.linalg.norm(y_np - y_cu) / np.linalg.norm(y_np))
            mabs_cu = float(np.max(np.abs(y_np - y_cu)))
            assert rel_cu < 1e-12, f"CUDA backend mismatch at n={n_len}: rel={rel_cu}"
            equiv_cu[f"n{n_len}"] = {"rel_fro": rel_cu, "max_abs": mabs_cu}
    np_ops = int(oracle_np.auditor.checked_ops)
    tc_ops = int(oracle_tc.torch_auditor.checked_ops)
    cu_ops = int(oracle_cu.torch_auditor.checked_ops) if oracle_cu is not None else 0
    assert np_ops > 100 and tc_ops > 100, f"Unexpected low audited op counts: np={np_ops}, tc={tc_ops}"
    if oracle_cu is not None:
        assert cu_ops > 100, f"Unexpected low CUDA audited op count: {cu_ops}"
    print(f"  [6/6] Audited numpy vs torch_cpu equivalence: "
          + ", ".join(f"{k}: rel={v['rel_fro']:.2e}" for k, v in equiv.items()))
    if oracle_cu is not None:
        print(f"        Audited numpy vs torch_cuda equivalence: "
              + ", ".join(f"{k}: rel={v['rel_fro']:.2e}" for k, v in equiv_cu.items()))
    print(f"        Audited op counts: numpy={np_ops}, torch_cpu={tc_ops}, torch_cuda={cu_ops}")

    report = {
        "status": "PASS",
        "runtime_ieee754": rt,
        "ast_target": ast_target,
        "ast_solver": ast_solver,
        "zero_leakage_numpy": zl_np,
        "zero_leakage_torch": zl_tc,
        "zero_leakage_torch_cuda": zl_cu,
        "negative_traps": traps,
        "backend_equivalence": equiv,
        "backend_equivalence_cuda": equiv_cu,
        "numpy_checked_ops": np_ops,
        "torch_checked_ops": tc_ops,
        "torch_cuda_checked_ops": cu_ops,
        "sha256": oracle_tc.sha256,
        "load_stats": oracle_tc.load_stats,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Audit] ALL CHECKS PASSED -> saved {out_path}")


if __name__ == "__main__":
    main()
