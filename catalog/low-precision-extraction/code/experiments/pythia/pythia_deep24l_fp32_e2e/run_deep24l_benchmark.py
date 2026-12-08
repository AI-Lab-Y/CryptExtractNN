"""Frozen Milestone D2 Benchmark Suite for Track 1B Phase-2 (`iter_05_fp32_deep24_e2e`).

Runs strictly in single-core BLAS mode with native IEEE-754 float32 online target forward
passes (audited via read-only `shared_tools`) and pure NumPy IEEE-754 float64 offline recovery.

Suites (12 Frozen Targets + 4 Controlled Failure Contrasts + Phase-0 32L/48L Boundary Reference):
  - Compliance & Mathematical Unit Audit (`test_compliance_audit.run_all_audits`)
  - Suite A (3 targets): Core 24L Standard Interface, hardest depth-invariant S1
      (`24L, d=64, H=48 [Hl=2, r=8], B=2, m=384 [ml=16]`, 158,208 params; seeds 512, 513, 514)
  - Suite B (3 targets): Core 24L Unknown Signed Final LN, hardest depth-invariant S1
      (`24L, d=64, H=48 [Hl=2, r=8], B=2, m=384 [ml=16]`, 158,336 params; seeds 612, 613, 614)
  - Suite C (6 targets): 24L Realistic Pythia-1.4B S2 + Multi-Freq Partial RoPE Stress + 16L Continuity
      1. `24L_S2_pythia_std`: realistic Pythia-1.4B 1/sqrt(2L) scaling, Standard, seed=712
      2. `24L_S2_pythia_fln`: realistic Pythia-1.4B 1/sqrt(2L) scaling, Final LN, seed=713
      3. `24L_S1_slow_B2_std`: slow Partial RoPE angles=(1.0, 0.03), Standard, seed=812
      4. `24L_S1_B3_rot6_fln`: 3-freq Partial RoPE angles=(1.0, 0.25, 0.05), Final LN, seed=813
      5. `16L_d48_S1_std`: 16L depth continuity (`16L, d=48, H=32, m=256`, 79,360 params), Standard, seed=912
      6. `16L_d48_S1_fln`: 16L depth continuity (`16L, d=48, H=32, m=256`, 79,456 params), Final LN, seed=913
  - Suite D (4 contrasts): Controlled Failure Contrasts D1-D4 (`baseline_contrasts_deep24.py`)

Supports full sequential single-core execution (default) or deterministic per-shard execution
(`--shard suiteA|suiteB|suiteC_24L|suiteC_16L_D`, followed by `--merge`) so independent single-core
processes can run concurrently on separate CPU cores with bit-identical results.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared_tools import enforce_single_core, get_peak_rss_mb

from baseline_contrasts_deep24 import run_all_contrasts
from oracle_utils_fp64 import generate_deep_pythia_target, verify_fp32_e2e_deep
from recover_deep24_e2e import recover_1b_deep24_fp32
from target_fp32_model import NativeFP32PythiaOracle, PythiaDeepConfig
from test_compliance_audit import run_all_audits


def get_suites_spec() -> List[Tuple[str, List[Tuple[str, PythiaDeepConfig, int, str]]]]:
    return [
        (
            "suite_A_core_24L_std_S1",
            [
                (
                    f"24L_std_S1_s{sd}",
                    PythiaDeepConfig(
                        d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.2), use_final_ln=False,
                    ),
                    sd,
                    "S1",
                )
                for sd in (512, 513, 514)
            ],
        ),
        (
            "suite_B_core_24L_fln_S1",
            [
                (
                    f"24L_fln_S1_s{sd}",
                    PythiaDeepConfig(
                        d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.2), use_final_ln=True,
                    ),
                    sd,
                    "S1",
                )
                for sd in (612, 613, 614)
            ],
        ),
        (
            "suite_C_stress_24L_and_16L",
            [
                (
                    "24L_S2_pythia_std",
                    PythiaDeepConfig(
                        d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.2), use_final_ln=False,
                    ),
                    712,
                    "S2",
                ),
                (
                    "24L_S2_pythia_fln",
                    PythiaDeepConfig(
                        d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.2), use_final_ln=True,
                    ),
                    713,
                    "S2",
                ),
                (
                    "24L_S1_slow_B2_std",
                    PythiaDeepConfig(
                        d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.03), use_final_ln=False,
                    ),
                    812,
                    "S1",
                ),
                (
                    "24L_S1_B3_rot6_fln",
                    PythiaDeepConfig(
                        d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.25, 0.05), use_final_ln=True,
                    ),
                    813,
                    "S1",
                ),
                (
                    "16L_d48_S1_std",
                    PythiaDeepConfig(
                        d=48, layers=16, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.2), use_final_ln=False,
                    ),
                    912,
                    "S1",
                ),
                (
                    "16L_d48_S1_fln",
                    PythiaDeepConfig(
                        d=48, layers=16, heads_per_layer=2, head_dim=8, units_per_layer=16,
                        angles=(1.0, 0.2), use_final_ln=True,
                    ),
                    913,
                    "S1",
                ),
            ],
        ),
    ]


def _run_single_target(
    name: str,
    cfg: PythiaDeepConfig,
    seed: int,
    regime: str,
) -> Dict[str, object]:
    raw_ly, raw_fln = generate_deep_pythia_target(cfg, seed=seed, regime=regime)
    oracle = NativeFP32PythiaOracle(cfg, raw_ly, raw_fln)
    rec_ly, rec_fln, diag = recover_1b_deep24_fp32(
        oracle,
        solver_seed=seed,
        do_stage4_polish=True,
        max_iters_4b=2200,
        m_hist_4b=180,
        overdet_factor=3.5,
        return_pre_polish=True,
    )
    pre_ly = diag.pop("pre_polish_exported_layers")
    v_pre = verify_fp32_e2e_deep(
        cfg, raw_ly, pre_ly,
        target_final_norm_q=raw_fln, recovered_final_norm=rec_fln, seed=2871,
    )
    v_2871 = verify_fp32_e2e_deep(
        cfg, raw_ly, rec_ly,
        target_final_norm_q=raw_fln, recovered_final_norm=rec_fln, seed=2871,
    )
    v_99999 = verify_fp32_e2e_deep(
        cfg, raw_ly, rec_ly,
        target_final_norm_q=raw_fln, recovered_final_norm=rec_fln, seed=99999,
    )
    passed_both = bool(v_2871["all_passed"] and v_99999["all_passed"])
    record = {
        "name": name,
        "seed": seed,
        "regime": regime,
        "config": cfg.as_dict(),
        "passed_all_104": passed_both,
        "peak_rss_mb_process": float(get_peak_rss_mb()),
        "diagnostics": diag,
        "pre_polish_audit_s2871": {
            "max_head_param_error": v_pre["max_head_param_error"],
            "max_ffn_param_error": v_pre["max_ffn_param_error"],
            "max_centered_bias_error": v_pre["max_centered_bias_error"],
            "total_bias_error": v_pre["total_bias_error"],
            "random_max_rel": v_pre["random_max_rel"],
            "long_max_rel_error": v_pre["long_max_rel_error"],
        },
        "verify_s2871": v_2871,
        "verify_s99999": v_99999,
    }
    fn_str = "" if v_2871["final_norm_error"] is None else f" FLN={v_2871['final_norm_error']['max_abs_error']:.2e}"
    print(
        f"[{'PASS' if passed_both else 'FAIL'}] {name:20s} | "
        f"t={diag['total_elapsed_s']:6.1f}s calls={diag['total_raw_calls']:6d} asserts={diag['total_fp32_assertions']:7d} | "
        f"s2871={v_2871['cases_passed']}/{v_2871['cases_total']}+{v_2871['long_cases_passed']}/{v_2871['long_cases_total']} "
        f"s99999={v_99999['cases_passed']}/{v_99999['cases_total']}+{v_99999['long_cases_passed']}/{v_99999['long_cases_total']} | "
        f"rand={max(v_2871['random_max_rel'], v_99999['random_max_rel']):.2e} "
        f"msh={max(v_2871['mean_shift_max_rel'], v_99999['mean_shift_max_rel']):.2e} "
        f"sv={max(v_2871['small_variance_max_rel'], v_99999['small_variance_max_rel']):.2e} "
        f"({max(v_2871['ratio_to_floor']['small_variance'], v_99999['ratio_to_floor']['small_variance']):.2f}x) "
        f"long={max(v_2871['long_max_rel_error'], v_99999['long_max_rel_error']):.2e} | "
        f"H={v_2871['max_head_param_error']:.2e} F={v_2871['max_ffn_param_error']:.2e} "
        f"B={v_2871['max_centered_bias_error']:.2e} totB={v_2871['total_bias_error']:.2e}{fn_str}",
        flush=True,
    )
    return record


def _build_final_results(
    audits: Dict[str, object],
    suites_dict: Dict[str, List[Dict[str, object]]],
    contrasts: Dict[str, object],
    total_wall_s: float,
) -> Dict[str, object]:
    total_targets = 0
    passed_targets = 0
    total_seqs_passed = 0
    total_seqs = 0
    total_fp32_asserts = 0
    total_cpu_s = 0.0
    max_rss_mb = float(get_peak_rss_mb())
    exact_heads = 0
    total_heads = 0
    exact_units = 0
    total_units = 0
    all_raw_exact = True

    for suite_rows in suites_dict.values():
        for row in suite_rows:
            total_targets += 1
            if row["passed_all_104"]:
                passed_targets += 1
            for vk in ("verify_s2871", "verify_s99999"):
                total_seqs_passed += row[vk]["cases_passed"] + row[vk]["long_cases_passed"]
                total_seqs += row[vk]["cases_total"] + row[vk]["long_cases_total"]
            diag = row["diagnostics"]
            total_fp32_asserts += int(diag["total_fp32_assertions"])
            total_cpu_s += float(diag["total_elapsed_s"])
            max_rss_mb = max(max_rss_mb, float(row.get("peak_rss_mb_process", 0.0)))
            s3 = diag["stage3_ordering"]
            cfg_d = row["config"]
            H = int(cfg_d["layers"]) * int(cfg_d["heads_per_layer"])
            m = int(cfg_d["layers"]) * int(cfg_d["units_per_layer"])
            total_heads += H
            total_units += m
            if s3["raw_argmin_counts_exact"] and row["passed_all_104"]:
                exact_heads += H
                exact_units += m
            else:
                all_raw_exact = False

    d1_rows = contrasts["D1_lrov_spherical_law"]["rows"]
    d1_24 = [r for r in d1_rows if r["L"] == 24][0]
    d1_32 = [r for r in d1_rows if r["L"] == 32][0]
    d2 = contrasts["D2_parallel_vs_serial_lsqr"]
    d3 = contrasts["D3_dg1_blind4_vs_blind3_vs_2skg0"]
    d4 = contrasts["D4_stage4_deep24_ablations"]

    # Embed Phase-0 32L/48L boundary summary if present
    phase0_path = HERE.parent / "phase0_d2_deep24_32_diag" / "d2_diag_24_32_48_results.json"
    phase0_ref = None
    if phase0_path.exists():
        p0_data = json.loads(phase0_path.read_text(encoding="utf-8"))
        phase0_ref = {
            "source_file": "phase0_d2_deep24_32_diag/d2_diag_24_32_48_results.json",
            "rows": p0_data.get("rows", []),
        }

    return {
        "benchmark": "Track 1B Phase-2 Milestone D2 (iter_05_fp32_deep24_e2e)",
        "forward_precision": "IEEE-754 FP32 (native np.float32, 23-bit)",
        "solver_precision": "IEEE-754 FP64 / complex128 (pure NumPy, zero SciPy)",
        "compliance_and_unit_audits": audits,
        "suites": suites_dict,
        "suite_D_controlled_contrasts": contrasts,
        "phase0_32L_48L_boundary_probe": phase0_ref,
        "summary": {
            "targets_passed": passed_targets,
            "targets_total": total_targets,
            "held_out_sequences_passed": total_seqs_passed,
            "held_out_sequences_total": total_seqs,
            "exact_layer_assignment_heads": f"{exact_heads}/{total_heads}",
            "exact_layer_assignment_units": f"{exact_units}/{total_units}",
            "all_raw_argmin_exact": all_raw_exact,
            "cumulative_fp32_assertions_recovery": total_fp32_asserts,
            "peak_rss_mb": max_rss_mb,
            "cumulative_single_core_recovery_s": total_cpu_s,
            "total_wall_clock_s": float(total_wall_s),
            "all_recovery_targets_passed": bool(passed_targets == total_targets),
            "contrast_d1_24L_gap_improvement_x": float(d1_24["gap_improvement_x"]),
            "contrast_d1_32L_gap_improvement_x": float(d1_32["gap_improvement_x"]),
            "contrast_d2_parallel_units_exact": int(d2["parallel_2Hm_HH1_Hp"]["units_exact"]),
            "contrast_d2_serial_units_exact": int(d2["serial_theorem4_Bfa_eq_1_minus_Baf"]["best_units_exact_either_serial_order"]),
            "contrast_d2_res_ratio_serial_over_parallel": float(d2["res_ratio_serial_over_parallel"]),
            "contrast_d3_blind4_max_bin_dev": float(max(d3["blind4_chebyshev_with_step2d"]["max_bin_dev_af"], d3["blind4_chebyshev_with_step2d"]["max_bin_dev_fa"])),
            "contrast_d3_blind3_max_bin_dev": float(max(d3["blind3_chebyshev_with_step2d"]["max_bin_dev_af"], d3["blind3_chebyshev_with_step2d"]["max_bin_dev_fa"])),
            "contrast_d3_naive_2skg0_max_bin_dev": float(max(d3["two_scale_kG0_without_step2d_pre_refit_OV"]["max_bin_dev_af"], d3["two_scale_kG0_without_step2d_pre_refit_OV"]["max_bin_dev_fa"])),
            "contrast_d4_random_init_failed": bool(d4["random_init_three_pillar_stage4"]["failed_as_expected"]),
            "contrast_d4_legacy_n1_failed_holdout": bool(d4["legacy_iter04_n1_raw_c_per_seq_stage4"]["failed_full_holdout"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1B Phase-2 Milestone D2 (24L Native FP32) Benchmark")
    parser.add_argument(
        "--shard",
        choices=("all", "suiteA", "suiteB", "suiteC_24L", "suiteC_16L_D"),
        default="all",
        help="Run entire benchmark sequentially ('all') or one deterministic single-core shard.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge shard JSON files into canonical iter05_deep24_results.json and clean up shard files.",
    )
    args = parser.parse_args()

    enforce_single_core()
    t_start = time.perf_counter()
    out_path = HERE / "iter05_deep24_results.json"
    suites_spec = get_suites_spec()

    if args.merge:
        audits = run_all_audits()
        sA = json.loads((HERE / ".shard_suiteA.json").read_text(encoding="utf-8"))
        sB = json.loads((HERE / ".shard_suiteB.json").read_text(encoding="utf-8"))
        sC24 = json.loads((HERE / ".shard_suiteC_24L.json").read_text(encoding="utf-8"))
        sC16D = json.loads((HERE / ".shard_suiteC_16L_D.json").read_text(encoding="utf-8"))
        suites_dict = {
            "suite_A_core_24L_std_S1": sA["rows"],
            "suite_B_core_24L_fln_S1": sB["rows"],
            "suite_C_stress_24L_and_16L": sC24["rows"] + sC16D["rows"],
        }
        contrasts = sC16D["suite_D_controlled_contrasts"]
        wall_s = max(sA["elapsed_s"], sB["elapsed_s"], sC24["elapsed_s"], sC16D["elapsed_s"])
        results = _build_final_results(audits, suites_dict, contrasts, wall_s)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        for fn in (".shard_suiteA.json", ".shard_suiteB.json", ".shard_suiteC_24L.json", ".shard_suiteC_16L_D.json"):
            p_sh = HERE / fn
            if p_sh.exists():
                p_sh.unlink()
        print(f"=== MERGED CANONICAL {out_path.name} ===", flush=True)
        print(json.dumps(results["summary"], indent=2), flush=True)
        assert results["summary"]["all_recovery_targets_passed"], "Some recovery targets failed!"
        return

    if args.shard != "all":
        shard_path = HERE / f".shard_{args.shard}.json"
        if args.shard == "suiteA":
            targets = suites_spec[0][1]
            run_d = False
        elif args.shard == "suiteB":
            targets = suites_spec[1][1]
            run_d = False
        elif args.shard == "suiteC_24L":
            targets = suites_spec[2][1][:4]
            run_d = False
        else:  # suiteC_16L_D
            targets = suites_spec[2][1][4:]
            run_d = True

        print(f"=== Running deterministic single-core shard: {args.shard} ({len(targets)} targets, contrasts={run_d}) ===", flush=True)
        rows = []
        for t_name, cfg, sd, reg in targets:
            row = _run_single_target(t_name, cfg, sd, reg)
            rows.append(row)
            shard_path.write_text(json.dumps({
                "shard": args.shard, "rows": rows, "suite_D_controlled_contrasts": None,
                "elapsed_s": time.perf_counter() - t_start,
            }, indent=2), encoding="utf-8")
        contrasts_out = None
        if run_d:
            print("\n=== Running Suite D: Controlled Failure Contrasts (D1-D4) ===", flush=True)
            contrasts_out = run_all_contrasts(seed=512)
        shard_path.write_text(json.dumps({
            "shard": args.shard, "rows": rows, "suite_D_controlled_contrasts": contrasts_out,
            "elapsed_s": time.perf_counter() - t_start,
        }, indent=2), encoding="utf-8")
        print(f"=== SHARD {args.shard} COMPLETE in {time.perf_counter() - t_start:.1f}s ===", flush=True)
        return

    # Full sequential single-core mode
    print("=== Running Compliance & Mathematical Unit Audits ===", flush=True)
    audits = run_all_audits()
    print(
        f"Audits PASS: AST=0, traps={audits['negative_traps_passed']}/{audits['negative_traps_total']}, "
        f"32bit_blas={audits['blas_32bit']['strict_32bit_blas_confirmed']}, "
        f"erff_ulp={audits['erf_audit']['erff_fp32_max_ulp_200k']}",
        flush=True,
    )
    suites_dict: Dict[str, List[Dict[str, object]]] = {}
    for suite_name, targets in suites_spec:
        print(f"\n=== Running {suite_name} ({len(targets)} targets) ===", flush=True)
        suite_rows = []
        for t_name, cfg, sd, reg in targets:
            row = _run_single_target(t_name, cfg, sd, reg)
            suite_rows.append(row)
            suites_dict[suite_name] = suite_rows
            out_path.write_text(json.dumps({
                "benchmark": "Track 1B Phase-2 Milestone D2 (iter_05_fp32_deep24_e2e)",
                "compliance_and_unit_audits": audits,
                "suites": suites_dict,
            }, indent=2), encoding="utf-8")

    print("\n=== Running Suite D: Controlled Failure Contrasts (D1-D4) ===", flush=True)
    contrasts = run_all_contrasts(seed=512)
    total_elapsed = time.perf_counter() - t_start
    results = _build_final_results(audits, suites_dict, contrasts, total_elapsed)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== BENCHMARK COMPLETE in {total_elapsed:.1f}s ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)
    assert results["summary"]["all_recovery_targets_passed"], "Some recovery targets failed!"


if __name__ == "__main__":
    main()
