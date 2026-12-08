"""
Cross-Track Static AST, Runtime IEEE-754 & Zero-Leakage Audit Utilities (`shared_tools`).

Aligned strictly with `AGENTS.md` §2–3:
  - **Online Model / Oracle Side (Hard Constraint P1)**: Model parameters, input quantization,
    all internal forward computations, and returned outputs MUST run strictly <= IEEE-754 FP64
    (pushing toward native FP32), enforced by `StrictDtypeAuditor` + `audit_static_ast(..., mode=
    'fp32_forward' | 'fp64')` + `run_fp32_forward_negative_traps()`.
  - **Offline Parameter Recovery Side (Unrestricted Precision)**: Once low-precision online
    input-output pairs are collected, the offline solver may freely use FP64 or higher precision
    and is audited strictly for zero ground-truth leakage (`mode='leak_only'` +
    `check_zero_leakage_oracle()`).
"""
from __future__ import annotations

import ast
import os
import resource
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .fp32_forward_ops import (
    StrictDtypeAuditor,
    erff_fp32_audited,
    gelu_exact_fp32_audited,
    gelu_tanh_fp32_audited,
    layer_norm_unit_fp32_audited,
    relu_fp32_audited,
    rms_norm_unit_fp32_audited,
    silu_fp32_audited,
    softmax_fp32_audited,
)


# ======================================================================================
# Environment & Resource Helpers
# ======================================================================================
def enforce_single_core() -> None:
    """Pin BLAS/OpenMP thread counts to 1 for deterministic floating-point reductions."""
    for var in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def get_peak_rss_mb() -> float:
    """Return process peak RSS in MiB (macOS reports bytes; Linux reports KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


# ======================================================================================
# Runtime IEEE-754 Spec & Optional Module Audit
# ======================================================================================
BANNED_HIGH_PRECISION_MODULES: Tuple[str, ...] = (
    "mpmath",
    "gmpy2",
    "decimal",
    "bigfloat",
    "sympy",
)

BANNED_HIGH_PRECISION_ATTRS: Tuple[str, ...] = (
    "longdouble",
    "float128",
    "complex256",
    "clongdouble",
)


def audit_ieee754_runtime(
    regime: str = "online_fp32_offline_fp64",
    *,
    forbid_hp_modules: bool = False,
    forbid_scipy: bool = False,
    extra_forbidden: Sequence[str] = (),
) -> Dict[str, object]:
    """Verify IEEE-754 float32/float64 hardware specs and optionally audit `sys.modules`.

    Note:
        Under the unrestricted-offline policy, an offline solver may legitimately import
        high-precision libraries (e.g., `mpmath`) in the same Python process, so
        `forbid_hp_modules` defaults to `False` here; online target model precision is
        enforced strictly per-file via `audit_static_ast(..., mode='fp32_forward' | 'fp64')`
        and per-op via `StrictDtypeAuditor`. Set `forbid_hp_modules=True` if the entire
        process (including offline solving) intentionally avoids >64-bit libraries.
    """
    banned: List[str] = []
    if forbid_hp_modules:
        banned.extend(BANNED_HIGH_PRECISION_MODULES)
    if forbid_scipy:
        banned.append("scipy")
    banned.extend(extra_forbidden)

    loaded = [m for m in dict.fromkeys(banned) if m in sys.modules]
    if loaded:
        raise RuntimeError(f"[PrecisionAudit] Forbidden module(s) loaded in sys.modules: {loaded}")

    fi32 = np.finfo(np.float32)
    fi64 = np.finfo(np.float64)
    if fi32.bits != 32 or fi32.nmant != 23:
        raise RuntimeError(f"[PrecisionAudit] Unexpected float32 spec: {fi32}")
    if fi64.bits != 64 or fi64.nmant != 52:
        raise RuntimeError(f"[PrecisionAudit] Unexpected float64 spec: {fi64}")

    return {
        "regime": regime,
        "float32_bits": int(fi32.bits),
        "float32_nmant": int(fi32.nmant),
        "float32_eps": float(fi32.eps),
        "float64_bits": int(fi64.bits),
        "float64_nmant": int(fi64.nmant),
        "float64_eps": float(fi64.eps),
        "forbidden_modules_checked": banned,
        "forbidden_modules_loaded": loaded,
    }


# ======================================================================================
# Static AST Audit (Online Target FP64 / FP32 + Offline Zero-Leakage)
# ======================================================================================
def audit_static_ast(
    paths: Iterable[Union[str, Path]],
    *,
    mode: str = "fp32_forward",
    forbid_scipy: bool = False,
    forbid_ctypes: bool = True,
    extra_leak_attrs: Sequence[str] = (),
) -> Dict[str, List[str]]:
    """Run static AST compliance audit over one or more Python source files.

    Modes:
      - 'fp32_forward' : [Online FP32 target/oracle files] Bans >64-bit modules/attrs AND
                         bans `float64`, `complex128`, `double`, `cdouble`, `math`, `float()`,
                         and `complex()` inside the online target model forward pass.
      - 'fp64'         : [Online FP64 target/oracle files] Bans >64-bit modules/attrs
                         (`mpmath`, `gmpy2`, `decimal`, `bigfloat`, `sympy`, `longdouble`,
                         `float128`, `complex256`, `clongdouble`, and optionally `scipy`/`ctypes`).
      - 'leak_only'    : [Offline solver files] Checks ONLY zero-leakage attribute access
                         (e.g., `_model` and `extra_leak_attrs`) with zero restriction on
                         offline solver precision (`FP64`, `mpmath`, `scipy`, etc. all allowed).

    Returns dict with keys:
      'files_scanned', 'hp_violations', 'fp32_violations', 'leak_violations'.
    """
    if mode not in ("fp64", "fp32_forward", "leak_only"):
        raise ValueError(f"Unknown AST audit mode '{mode}'; expected 'fp32_forward', 'fp64', or 'leak_only'")

    banned_hp_mods: Set[str] = set(BANNED_HIGH_PRECISION_MODULES)
    if forbid_scipy:
        banned_hp_mods.add("scipy")
    if forbid_ctypes:
        banned_hp_mods.add("ctypes")
    banned_hp_attrs: Set[str] = set(BANNED_HIGH_PRECISION_ATTRS)

    banned_fp32_mods: Set[str] = {"math"}
    banned_fp32_attrs: Set[str] = {"float64", "complex128", "double", "cdouble"}
    banned_fp32_calls: Set[str] = {"float", "complex"}
    leak_attrs: Set[str] = {"_model"} | set(extra_leak_attrs)

    hp_violations: List[str] = []
    fp32_violations: List[str] = []
    leak_violations: List[str] = []
    files_scanned: List[str] = []

    for raw_path in paths:
        p = Path(raw_path)
        files_scanned.append(p.name)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if mode == "leak_only":
                    continue
                for al in node.names:
                    top = al.name.split(".")[0].lower()
                    if top in banned_hp_mods or any(b in al.name.lower() for b in BANNED_HIGH_PRECISION_MODULES):
                        hp_violations.append(f"{p.name}:import:{al.name}")
                    if mode == "fp32_forward":
                        if any(al.name == b or al.name.startswith(b + ".") for b in banned_fp32_mods):
                            fp32_violations.append(f"{p.name}:import:{al.name}")
            elif isinstance(node, ast.ImportFrom):
                if mode == "leak_only":
                    continue
                if node.module:
                    top = node.module.split(".")[0].lower()
                    if top in banned_hp_mods or any(
                        b in node.module.lower() for b in BANNED_HIGH_PRECISION_MODULES
                    ):
                        hp_violations.append(f"{p.name}:from:{node.module}")
                    if mode == "fp32_forward":
                        if any(
                            node.module == b or node.module.startswith(b + ".") for b in banned_fp32_mods
                        ):
                            fp32_violations.append(f"{p.name}:from:{node.module}")
            elif isinstance(node, ast.Attribute):
                if mode != "leak_only" and node.attr.lower() in banned_hp_attrs:
                    hp_violations.append(f"{p.name}:attr:{node.attr}")
                if mode == "fp32_forward" and node.attr in banned_fp32_attrs:
                    fp32_violations.append(f"{p.name}:attr:{node.attr}")
                if node.attr in leak_attrs:
                    leak_violations.append(f"{p.name}:leak_attr:{node.attr}")
            elif isinstance(node, ast.Name):
                if mode != "leak_only" and node.id.lower() in banned_hp_attrs:
                    hp_violations.append(f"{p.name}:name:{node.id}")
                if mode == "fp32_forward" and node.id in ("float64", "complex128"):
                    fp32_violations.append(f"{p.name}:name:{node.id}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if mode == "fp32_forward" and node.func.id in banned_fp32_calls:
                    fp32_violations.append(f"{p.name}:call:{node.func.id}")

    return {
        "files_scanned": files_scanned,
        "hp_violations": hp_violations,
        "fp32_violations": fp32_violations,
        "leak_violations": leak_violations,
    }


# ======================================================================================
# Zero-Leakage Oracle Encapsulation Check & Online Forward Negative Traps
# ======================================================================================
def check_zero_leakage_oracle(
    oracle: object,
    allowed_attrs: Optional[Sequence[str]] = None,
    forbidden_attr_substrings: Sequence[str] = ("weight", "layer", "model", "gamma", "beta", "embed"),
) -> Dict[str, object]:
    """Verify a black-box oracle exposes no raw ground-truth weight tensors or model handles."""
    attrs = set(getattr(oracle, "__dict__", {}).keys())
    if allowed_attrs is not None:
        unexpected = sorted(attrs - set(allowed_attrs))
        if unexpected:
            raise AssertionError(
                f"[ZeroLeakage] Unexpected attributes on {type(oracle).__name__}: {unexpected}"
            )
    leaked_arrays: List[str] = []
    suspicious_names: List[str] = []
    for k, v in getattr(oracle, "__dict__", {}).items():
        if isinstance(v, np.ndarray):
            leaked_arrays.append(k)
        low = k.lower()
        if any(sub in low for sub in forbidden_attr_substrings):
            suspicious_names.append(k)
    if leaked_arrays or suspicious_names:
        raise AssertionError(
            f"[ZeroLeakage] Potential ground-truth exposure on {type(oracle).__name__}: "
            f"ndarrays={leaked_arrays}, suspicious_names={suspicious_names}"
        )
    return {
        "oracle_type": type(oracle).__name__,
        "inspected_attrs": sorted(attrs),
        "pass": True,
    }


def run_fp32_forward_negative_traps() -> Dict[str, bool]:
    """Verify StrictDtypeAuditor catches FP64 arrays, Python floats, NaN, +Inf, and op mismatches."""
    aud = StrictDtypeAuditor(np.float32, enabled=True)
    x32 = np.array([0.5, -0.5, 1.2], dtype=np.float32)
    x64 = np.array([0.5, -0.5, 1.2], dtype=np.float64)
    x_nan = np.array([0.5, np.nan, 1.2], dtype=np.float32)
    x_pinf = np.array([0.5, np.inf, 1.2], dtype=np.float32)
    x_ninf = np.array([0.5, -np.inf, 1.2], dtype=np.float32)
    traps: Dict[str, bool] = {}

    def _expect(name: str, exc_cls, fn) -> None:
        caught = False
        try:
            fn()
        except exc_cls:
            caught = True
        traps[name] = caught

    _expect("fp64_tensor", TypeError, lambda: aud.check(x64, "t"))
    _expect("py_float_scalar", TypeError, lambda: aud.check_scalar(1e-6, "s"))
    _expect("fp64_scalar", TypeError, lambda: aud.check_scalar(np.float64(1.0), "s"))
    _expect("nan_tensor", FloatingPointError, lambda: aud.check(x_nan, "t"))
    _expect("posinf_tensor", FloatingPointError, lambda: aud.check(x_pinf, "t"))
    _expect("neginf_disallowed", FloatingPointError, lambda: aud.check(x_ninf, "t", allow_neg_inf=False))
    _expect("posinf_even_when_neginf_allowed", FloatingPointError, lambda: aud.check(x_pinf, "t", allow_neg_inf=True))
    _expect("matmul_fp64_rhs", TypeError, lambda: aud.matmul(np.eye(2, dtype=np.float32), np.eye(2, dtype=np.float64), "m"))
    _expect("erff_fp64_in", TypeError, lambda: erff_fp32_audited(x64, aud))
    _expect("gelu_exact_fp64_in", TypeError, lambda: gelu_exact_fp32_audited(x64, aud))
    _expect("gelu_tanh_fp64_in", TypeError, lambda: gelu_tanh_fp32_audited(x64, aud))
    _expect("silu_fp64_in", TypeError, lambda: silu_fp32_audited(x64, aud))
    _expect("relu_fp64_in", TypeError, lambda: relu_fp32_audited(x64, aud))
    _expect("rms_py_eps", TypeError, lambda: rms_norm_unit_fp32_audited(x32, 1e-6, aud))  # type: ignore[arg-type]
    _expect("ln_py_eps", TypeError, lambda: layer_norm_unit_fp32_audited(x32, 1e-5, aud))  # type: ignore[arg-type]
    _expect("softmax_fp64_in", TypeError, lambda: softmax_fp32_audited(x64, aud))

    # Positive check: allow_neg_inf=True accepts -inf (e.g., causal attention masks) without raising
    aud.check(x_ninf, "mask_ok", allow_neg_inf=True)
    traps["neginf_allowed_positive"] = True
    return traps
