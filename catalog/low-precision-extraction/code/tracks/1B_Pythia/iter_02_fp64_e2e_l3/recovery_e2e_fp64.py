"""Unified Zero-Leakage Pure-FP64 End-to-End Recovery Pipeline for 1B (Pythia).

Supports both:
  - Standard residual-stream interface (X_0 -> X_L, matching Archive/Pythia);
  - Extended Final-LayerNorm interface (X_0 -> FinalLN(X_L) with unknown signed gamma_f, beta_f).

Strictly IEEE-754 float64 / complex128 throughout. Zero Ground-Truth Leakage.
"""

from __future__ import annotations

import time

import numpy as np

from attention_fp64 import recover_attention_fp64
from ffn_fp64 import recover_ffn_fp64
from final_ln_fp64 import (
    FinalLNTangentOracle,
    recover_attention_final_ln_fp64,
    recover_ffn_final_ln_fp64,
    recover_final_ln_fp64,
)
from oracle_fp64 import (
    BlackBoxOracle,
    RadialOracle,
    audit_fp64_runtime,
    export_recovered_layers,
    helmert_basis_fp64,
)
from order_fp64 import (
    OrderRecoveryError,
    recover_order_fp64,
    recover_signs_fp64,
    refine_layer_biases_n1_fp64,
)


def recover_pythia_e2e_fp64(
    oracle: BlackBoxOracle,
    *,
    probe_seed: int = 431,
) -> tuple[list[dict], dict | None, dict]:
    """End-to-end zero-leakage pure-FP64 recovery from BlackBoxOracle alone.

    Returns (exported_layers, recovered_final_norm, diagnostics).
    """
    audit_before = audit_fp64_runtime()
    cfg = oracle.config
    basis = helmert_basis_fp64(cfg.d)
    t_start = time.perf_counter()

    stage_queries: dict[str, int] = {}
    stage_seconds: dict[str, float] = {}
    recovered_final_norm: dict | None = None
    s0_diag: dict | None = None

    if cfg.use_final_ln:
        t0 = time.perf_counter()
        q_prev = oracle.calls
        recovered_final_norm, s0_diag = recover_final_ln_fp64(oracle, basis, seed=probe_seed)
        stage_queries["stage0_final_ln"] = oracle.calls - q_prev
        stage_seconds["stage0_final_ln"] = time.perf_counter() - t0

        rad = FinalLNTangentOracle(oracle, basis, recovered_final_norm)

        t1 = time.perf_counter()
        q_prev = oracle.calls
        heads, s1_diag = recover_attention_final_ln_fp64(
            rad, cfg.d, cfg.p, cfg.head_count, cfg.head_dim, cfg.angles, seed=probe_seed + 1,
        )
        stage_queries["stage1_attention"] = oracle.calls - q_prev
        stage_seconds["stage1_attention"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        q_prev = oracle.calls
        units, s2_diag = recover_ffn_final_ln_fp64(
            rad, cfg.d, cfg.p, cfg.unit_count, seed=probe_seed + 2,
        )
        stage_queries["stage2_ffn"] = oracle.calls - q_prev
        stage_seconds["stage2_ffn"] = time.perf_counter() - t2
    else:
        rad = RadialOracle(oracle, basis)

        t1 = time.perf_counter()
        q_prev = oracle.calls
        heads, s1_diag = recover_attention_fp64(
            rad, cfg.d, cfg.p, cfg.head_count, cfg.head_dim, cfg.angles, seed=probe_seed + 1,
        )
        stage_queries["stage1_attention"] = oracle.calls - q_prev
        stage_seconds["stage1_attention"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        q_prev = oracle.calls
        units, s2_diag, _ = recover_ffn_fp64(
            rad, cfg.d, cfg.p, cfg.unit_count, seed=probe_seed + 2,
        )
        stage_queries["stage2_ffn"] = oracle.calls - q_prev
        stage_seconds["stage2_ffn"] = time.perf_counter() - t2

    # Stage 3: FFN Sign Disambiguation & Total Combined Bias
    t3 = time.perf_counter()
    q_prev = oracle.calls
    signed_units, total_const, s3_diag = recover_signs_fp64(
        rad, heads, units, cfg.d, cfg.p, seed=probe_seed + 3,
    )
    stage_queries["stage3_signs"] = oracle.calls - q_prev
    stage_seconds["stage3_signs"] = time.perf_counter() - t3

    # Stage 4: Finite-Scale High-Ratio T_x Parallel Layer Grouping, Ordering, and Biases
    t4 = time.perf_counter()
    q_prev = oracle.calls
    rec_layers, s4_diag = recover_order_fp64(
        rad, heads, signed_units, total_const, basis, cfg.angles, seed=probe_seed + 4,
    )
    stage_queries["stage4_order"] = oracle.calls - q_prev
    stage_seconds["stage4_order"] = time.perf_counter() - t4

    # Validate public architecture shape (zero ground-truth leakage: uses only public config)
    if len(rec_layers) != cfg.layers:
        raise OrderRecoveryError(
            f"Recovered {len(rec_layers)} layers, expected public config layers={cfg.layers}"
        )
    for ell, ly in enumerate(rec_layers):
        if len(ly["heads"]) != cfg.heads_per_layer or len(ly["units"]) != cfg.units_per_layer:
            raise OrderRecoveryError(
                f"Layer {ell + 1} recovered ({len(ly['heads'])} heads, {len(ly['units'])} units), "
                f"expected ({cfg.heads_per_layer}, {cfg.units_per_layer})"
            )

    # Stage 5: Finite-Scale Single-Token (n=1) Black-Box Bias Refinement
    # Decouples per-layer biases from Stage 1 Q/K error propagation into Stage 4 T_x.
    t5 = time.perf_counter()
    q_prev = oracle.calls
    rec_layers, s5_diag = refine_layer_biases_n1_fp64(
        oracle, rec_layers, basis,
        recovered_final_norm=recovered_final_norm,
        seed=probe_seed + 5,
    )
    stage_queries["stage5_bias_refine"] = oracle.calls - q_prev
    stage_seconds["stage5_bias_refine"] = time.perf_counter() - t5

    exported = export_recovered_layers(rec_layers, basis)
    total_seconds = time.perf_counter() - t_start
    audit_after = audit_fp64_runtime()

    diag = {
        "precision": {
            "forward_precision": audit_after["forward_precision"],
            "solver_precision": audit_after["solver_precision"],
            "float64_nmant": audit_after["float64_nmant"],
            "forbidden_modules_before": audit_before["forbidden_modules_loaded"],
            "forbidden_modules_after": audit_after["forbidden_modules_loaded"],
        },
        "use_final_ln": bool(cfg.use_final_ln),
        "probe_seed": int(probe_seed),
        "total_queries": int(oracle.calls),
        "total_tokens_queried": int(oracle.tokens_queried),
        "total_seconds": float(total_seconds),
        "stage_queries": stage_queries,
        "stage_seconds": stage_seconds,
        "stage0_final_ln": s0_diag,
        "stage1_attention": s1_diag,
        "stage2_ffn": s2_diag,
        "stage3_signs": {k: v for k, v in s3_diag.items() if k != "bits"},
        "stage4_order": s4_diag,
        "stage5_bias_refine": s5_diag,
    }
    return exported, recovered_final_norm, diag
