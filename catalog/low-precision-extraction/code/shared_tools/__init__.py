"""
Cross-Track Read-Only Shared Tools (`shared_tools/`).

Provides independently verified (`ACCEPT`) online-model precision compliance infrastructure
and pure native IEEE-754 FP32 forward operators distilled from Wave-1 (`1B_Pythia` & `1C_Qwen2.5`):
  - `fp32_forward_ops` : `StrictDtypeAuditor` + zero-FP64/zero-SciPy pure float32 Sun fdlibm
                         `erff` (<= 1 ULP), exact/tanh GELU, SiLU, ReLU, RMSNorm, LayerNorm,
                         softmax, and RoPE inverse frequencies.
  - `precision_audit`  : Static AST audit (`fp32_forward` / `fp64` for online models; `leak_only`
                         for unrestricted offline solvers), runtime IEEE-754 check, zero-leakage
                         oracle check, online forward negative traps, single-core & RSS helpers.
"""
from __future__ import annotations

from .fp32_forward_ops import (
    F32,
    HALF32,
    ONE32,
    StrictDtypeAuditor,
    TWO32,
    ZERO32,
    erff_fp32_audited,
    gelu_exact_fp32_audited,
    gelu_tanh_fp32_audited,
    layer_norm_unit_fp32_audited,
    relu_fp32_audited,
    rms_norm_unit_fp32_audited,
    rope_frequencies_fp32_audited,
    silu_fp32_audited,
    softmax_fp32_audited,
)
from .precision_audit import (
    BANNED_HIGH_PRECISION_ATTRS,
    BANNED_HIGH_PRECISION_MODULES,
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    enforce_single_core,
    get_peak_rss_mb,
    run_fp32_forward_negative_traps,
)

__all__ = [
    # Online FP32 forward ops & runtime auditor
    "F32",
    "ZERO32",
    "ONE32",
    "HALF32",
    "TWO32",
    "StrictDtypeAuditor",
    "erff_fp32_audited",
    "gelu_exact_fp32_audited",
    "gelu_tanh_fp32_audited",
    "silu_fp32_audited",
    "relu_fp32_audited",
    "rms_norm_unit_fp32_audited",
    "layer_norm_unit_fp32_audited",
    "softmax_fp32_audited",
    "rope_frequencies_fp32_audited",
    # Compliance audit utilities
    "BANNED_HIGH_PRECISION_MODULES",
    "BANNED_HIGH_PRECISION_ATTRS",
    "enforce_single_core",
    "get_peak_rss_mb",
    "audit_ieee754_runtime",
    "audit_static_ast",
    "check_zero_leakage_oracle",
    "run_fp32_forward_negative_traps",
]
