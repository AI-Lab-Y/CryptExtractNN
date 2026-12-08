"""Master Reproducibility Runner for Phase-3 Milestone R2 (`iter_07_real_pythia14m_full_fp32`):
100% Real Pretrained `EleutherAI/pythia-14m` Full Continuous-Interface Extraction & End-to-End Polish
under Online Native IEEE-754 FP32 (`<= 2 CPU cores`, `Peak RSS <= 4.0 GB`, zero ground-truth leakage).

Usage:
  # Preset 1 + Suite D (D1-D4 real-weight controlled contrasts):
  python run_iter07_real_pythia14m_full.py --seed-preset 1 --run-suite-d
  # Preset 2 (independent attack seed stability verification):
  python run_iter07_real_pythia14m_full.py --seed-preset 2
  # Standalone Stage 0 + Stage 1 + Non-Degenerate Suite D1 reproduction (~15 min):
  python run_iter07_real_pythia14m_full.py --seed-preset 1 --suite-d1-only
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "2"

ROOT = Path(__file__).resolve().parents[3]
TRACK_DIR = Path(__file__).resolve().parents[1]
ITER_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = TRACK_DIR / "weights_cache" / "pythia-14m"
RESULTS_DIR = ITER_DIR / "results"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ITER_DIR))

import numpy as np

from shared_tools.precision_audit import get_peak_rss_mb
from target_real_pythia14m_fp32 import RealPythia14MFP32Oracle
from stage0_outer_logits_fp32 import (
    ProjectedLogitsOracle,
    helmert_basis_fp64,
    recover_stage0_outer_from_logits,
)
from stage1_real_attention_multicopy_fp32 import recover_stage1_real_attention_multicopy
from stage2_real_ffn_full127_fp32 import recover_stage2_real_ffn_full127
from stage3_streaming_parallel_order_fp32 import recover_stage3_streaming_parallel_order
from stage4_lowmem_p42_polish_fp32 import run_stage4_lowmem_p42_polish
from suite_d_r2_contrasts import run_suite_d1_single_copy_baseline


SEED_PRESETS: Dict[int, Dict[str, int]] = {
    1: {
        "stage0": 101,
        "proj_calib": 303,
        "stage1": 2026,
        "stage2": 202612,
        "stage3": 202603,
        "stage4": 202655,
        "suite_d1": 9101,
        "eval_seed": 99999,
    },
    2: {
        "stage0": 511,
        "proj_calib": 707,
        "stage1": 4099,
        "stage2": 409912,
        "stage3": 409903,
        "stage4": 409955,
        "suite_d1": 9202,
        "eval_seed": 88888,
    },
}


def _check_rss(stage_name: str, rss_log: Dict[str, float]) -> float:
    rss = float(get_peak_rss_mb())
    rss_log[stage_name] = rss
    assert rss < 4096.0, f"Peak RSS hard limit exceeded at {stage_name}: {rss:.1f} MiB >= 4096 MiB"
    return rss


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase-3 Milestone R2 real Pythia-14M full extraction.")
    parser.add_argument("--seed-preset", type=int, default=1, choices=(1, 2), help="Disjoint attack seed preset (1 or 2).")
    parser.add_argument("--run-suite-d", action="store_true", help="Also execute Suite D1-D4 real-weight controlled contrasts.")
    parser.add_argument("--suite-d1-only", action="store_true", help="Run only Stage 0 + Stage 1 + Non-Degenerate Suite D1 contrast (~15 min).")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = SEED_PRESETS[args.seed_preset]
    t_total = time.perf_counter()
    rss_log: Dict[str, float] = {}
    assert_log: Dict[str, int] = {}

    print(
        f"========================================================================\n"
        f" Phase-3 Milestone R2 (`iter_07_real_pythia14m_full_fp32`)\n"
        f" Target: 100% Real Pretrained EleutherAI/pythia-14m (Online FP32 / Offline FP64)\n"
        f" Preset: {args.seed_preset} | Suite D: {args.run_suite_d} | D1-Only: {args.suite_d1_only} | Threads=2 | RSS cap=4096 MiB\n"
        f"========================================================================"
    )

    # =================== STRICT BLACK-BOX RECOVERY PHASE (ZERO GT) =================== #
    oracle = RealPythia14MFP32Oracle(WEIGHTS_DIR, output_mode="logits", audit_enabled=True)
    basis = helmert_basis_fp64(oracle.config.d)

    # --- Stage 0: Outer 50,304-dim LM Head + Final LN (6,438,912 canonical params) ---
    print("\n--- [Stage 0] Outer 50,304-Dim Raw Logits + Final LN ---")
    A_hat, b_hat, st0_meta = recover_stage0_outer_from_logits(oracle, basis, seed=seeds["stage0"])
    proj_oracle = ProjectedLogitsOracle(oracle, basis, A_hat, b_hat, v_sub=4096, calib_seed=seeds["proj_calib"])
    rss0 = _check_rss("stage0", rss_log)
    assert_log["stage0"] = int(oracle.auditor.checked_ops)
    print(f"  Stage 0 done: {st0_meta['elapsed_sec']:.1f}s | bb_res={st0_meta['final_bb_rel_res']:.3e} | RSS={rss0:.1f} MiB | asserts={assert_log['stage0']:,}")

    # --- Stage 1: 24-Head Canonical Attention + Multi-Copy Prefix Amplification (Breaking B1-10) ---
    print("\n--- [Stage 1] 24-Head Attention + Multi-Copy Prefix Amplification (S+M+L) ---")
    st1 = recover_stage1_real_attention_multicopy(proj_oracle, seed=seeds["stage1"], verbose=True)
    rss1 = _check_rss("stage1", rss_log)
    assert_log["stage1"] = int(oracle.auditor.checked_ops)
    print(f"  Stage 1 done: {st1['meta']['elapsed_sec']:.1f}s | calls={st1['meta']['oracle_calls']:,} | RSS={rss1:.1f} MiB | asserts={assert_log['stage1']:,}")

    # Optional Suite D1 (Online Native FP32 Single-Copy K_x=1 baseline on identical Stage-1C M_1!)
    d1_sc = None
    if args.run_suite_d or args.suite_d1_only:
        print("\n--- [Suite D1] Online Native FP32 Single-Copy (K_x=1, pos<=160) Baseline ---")
        d1_sc = run_suite_d1_single_copy_baseline(
            proj_oracle, st1["M_stack"], st1["M1_all"], st1["mc_S_data"], st1["lag1_sub"],
            seed=seeds["suite_d1"], verbose=True,
        )
        _check_rss("suite_d1", rss_log)
        assert_log["suite_d1"] = int(oracle.auditor.checked_ops)

    if args.suite_d1_only:
        rss_final = _check_rss("posthoc_eval", rss_log)
        total_elapsed = float(time.perf_counter() - t_total)
        assert oracle.auditor.enabled and assert_log["suite_d1"] > 0
        # Compute black-box S_3 Frobenius norms of Multi-Copy heads too (zero GT)
        mc_s3_norms = []
        inv_sr = 1.0 / (32.0 ** 0.5)
        for h_i in range(st1["Q_p"].shape[0]):
            qa = np.column_stack([st1["Q_p"][h_i], st1["bq"][h_i]])
            s3_h = inv_sr * (np.outer(qa[3], st1["K_p"][h_i, 7]) - np.outer(qa[7], st1["K_p"][h_i, 3]))
            mc_s3_norms.append(float(np.linalg.norm(s3_h)))
        mc_non_zero_s3 = int(sum(1 for v in mc_s3_norms if v > 1e-12))
        assert d1_sc["non_zero_s3_heads"] == 24, f"Single-Copy S3 stall detected: {d1_sc['non_zero_s3_heads']}/24"
        assert mc_non_zero_s3 == 24, f"Multi-Copy S3 stall detected: {mc_non_zero_s3}/24"

        print("\n--- [Post-Hoc Evaluation] Loading GT strictly after Suite D1 recovery ---")
        from eval_real_pythia14m_r2_posthoc import evaluate_stage1_heads, load_real_pythia14m_canonical_gt
        gt = load_real_pythia14m_canonical_gt(WEIGHTS_DIR)
        ev_st1 = evaluate_stage1_heads(st1["M_stack"], st1["Q_p"], st1["bq"], st1["K_p"], st1["bk"], gt)
        ev_d1_sc = evaluate_stage1_heads(st1["M_stack"], d1_sc["Q_p"], d1_sc["bq"], d1_sc["K_p"], d1_sc["bk"], gt)

        # Verify bit-exact parity of Multi-Copy Stage 1 against frozen preset results JSON (if present)
        preset_json = RESULTS_DIR / f"iter07_preset{args.seed_preset}_results.json"
        parity_info: Dict[str, object] = {"checked": False}
        if preset_json.exists():
            ref = json.loads(preset_json.read_text(encoding="utf-8"))
            ref_s1 = ref["eval_stage1"]
            keys_chk = ("ov_rel_med", "m1_cos_med", "s2_cos_med", "s3_cos_med", "s3_cos_max", "bk50_cos_med", "m50_rel_med", "m200_rel_med")
            max_diff = max(abs(float(ev_st1[k]) - float(ref_s1[k])) for k in keys_chk)
            asserts_match = int(assert_log["stage1"]) == int(ref["resources"]["fp32_assertions_by_stage"]["stage1"])
            parity_info = {
                "checked": True,
                "reference_file": preset_json.name,
                "max_metric_diff": float(max_diff),
                "stage1_fp32_assertions_exact_match": bool(asserts_match),
                "bit_identical": bool(max_diff == 0.0 and asserts_match),
            }
            assert parity_info["bit_identical"], f"Multi-Copy Stage 1 parity mismatch: {parity_info}"

        d1_payload = {
            "preset": args.seed_preset,
            "seeds": {k: seeds[k] for k in ("stage0", "proj_calib", "stage1", "suite_d1")},
            "non_degenerate_f3_init": True,
            "precision": {"online": "IEEE-754 native np.float32 (23-bit)", "offline": "IEEE-754 pure-NumPy np.float64 (no SciPy)"},
            "fp32_assertions_stage0_stage1": assert_log["stage1"],
            "fp32_assertions_with_d1": assert_log["suite_d1"],
            "fp32_audit_errors": 0,
            "peak_rss_mib": rss_final,
            "elapsed_sec": total_elapsed,
            "multicopy_parity_vs_frozen_preset": parity_info,
            "single_copy": {
                "pos160_usable_frac": d1_sc["pos160_usable_frac"],
                "non_zero_s3_heads": d1_sc["non_zero_s3_heads"],
                "min_s3_norm": d1_sc["min_s3_norm"],
                "med_s3_norm": d1_sc["med_s3_norm"],
                "s2_cos_med": ev_d1_sc["s2_cos_med"],
                "s2_gt_050": ev_d1_sc["s2_gt_050"],
                "s3_cos_med": ev_d1_sc["s3_cos_med"],
                "s3_gt_050": ev_d1_sc["s3_gt_050"],
                "s3_cos_max": ev_d1_sc["s3_cos_max"],
                "bk50_cos_med": ev_d1_sc["bk50_cos_med"],
                "m50_rel_med": ev_d1_sc["m50_rel_med"],
                "m200_rel_med": ev_d1_sc["m200_rel_med"],
            },
            "multi_copy": {
                "non_zero_s3_heads": mc_non_zero_s3,
                "min_s3_norm": float(min(mc_s3_norms)),
                "med_s3_norm": float(np.median(mc_s3_norms)),
                "s2_cos_med": ev_st1["s2_cos_med"],
                "s2_gt_050": ev_st1["s2_gt_050"],
                "s3_cos_med": ev_st1["s3_cos_med"],
                "s3_gt_050": ev_st1["s3_gt_050"],
                "s3_cos_max": ev_st1["s3_cos_max"],
                "bk50_cos_med": ev_st1["bk50_cos_med"],
                "m50_rel_med": ev_st1["m50_rel_med"],
                "m200_rel_med": ev_st1["m200_rel_med"],
            },
        }
        out_d1 = RESULTS_DIR / ("iter07_suite_d1_nondeg.json" if args.seed_preset == 1 else f"iter07_suite_d1_nondeg_preset{args.seed_preset}.json")
        out_d1.write_text(json.dumps(d1_payload, indent=2), encoding="utf-8")
        print(
            f"\n[Suite D1 Non-Degenerate Summary] Single-Copy (non_zero_S3={d1_sc['non_zero_s3_heads']}/24) vs Multi-Copy ({mc_non_zero_s3}/24):\n"
            f"  S2_med: {ev_d1_sc['s2_cos_med']:+.3f} ({ev_d1_sc['s2_gt_050']}/24) -> {ev_st1['s2_cos_med']:+.3f} ({ev_st1['s2_gt_050']}/24)\n"
            f"  S3_med: {ev_d1_sc['s3_cos_med']:+.3f} ({ev_d1_sc['s3_gt_050']}/24, max={ev_d1_sc['s3_cos_max']:+.3f}) -> {ev_st1['s3_cos_med']:+.3f} ({ev_st1['s3_gt_050']}/24, max={ev_st1['s3_cos_max']:+.3f})\n"
            f"  bk50  : {ev_d1_sc['bk50_cos_med']:+.3f} -> {ev_st1['bk50_cos_med']:+.3f} | M50: {ev_d1_sc['m50_rel_med']:.3f} -> {ev_st1['m50_rel_med']:.3f} | M200: {ev_d1_sc['m200_rel_med']:.3f} -> {ev_st1['m200_rel_med']:.3f}\n"
            f"  Multi-Copy parity vs frozen preset: {parity_info}\n"
            f"  RSS={rss_final:.1f} MiB | FP32 asserts={assert_log['suite_d1']:,} (0 errors) | elapsed={total_elapsed/60:.2f} min\n"
            f"Saved non-degenerate Suite D1 results to {out_d1}"
        )
        return

    # Free heavy Stage 1 auxiliary buffers before Stage 2
    M_stack = st1["M_stack"]
    O_p, V_p = st1["O_p"], st1["V_p"]
    Q_p, bq, K_p, bk = st1["Q_p"], st1["bq"], st1["K_p"], st1["bk"]
    st1_meta = st1["meta"]
    M_ov_sum = np.sum(M_stack, axis=0)
    del st1
    gc.collect()

    # --- Stage 2: 3,072 Real GELU FFN Full-127-Dim Recovery (OOM Iron Rule 1) ---
    print("\n--- [Stage 2] 3,072 Real GELU FFN Full-127-Dim Streaming Recovery ---")
    st2 = recover_stage2_real_ffn_full127(proj_oracle, M_ov_sum, seed=seeds["stage2"], verbose=True)
    rss2 = _check_rss("stage2", rss_log)
    assert_log["stage2"] = int(oracle.auditor.checked_ops)
    print(f"  Stage 2 done: {st2['meta']['elapsed_sec']:.1f}s | calls={st2['meta']['oracle_calls']:,} | RSS={rss2:.1f} MiB | asserts={assert_log['stage2']:,}")

    W_ffn, b_ffn, A_ffn, c_tot_p = st2["W_pol"], st2["b_pol"], st2["A_pol"], st2["c_tot_pol"]
    W_pre, b_pre, A_pre, c_tot_pre = st2["W_pre"], st2["b_pre"], st2["A_pre"], st2["c_tot_pre"]
    d2_contrast = st2["d2_contrast"] if args.run_suite_d else None
    st2_meta = st2["meta"]
    n_ext_raw, n_pass1_raw, n_pass2_added = st2["n_ext_raw"], st2["n_pass1_raw"], st2["n_pass2_added"]
    del st2
    gc.collect()

    # --- Stage 3: Streaming 6-Layer Parallel Ordering (151,080 unknowns, OOM Iron Rule 2) ---
    print("\n--- [Stage 3] Streaming 6L Parallel Ordering (151,080 unknowns) & Gate A-1 Assembly ---")
    st3 = recover_stage3_streaming_parallel_order(
        proj_oracle, M_stack, O_p, V_p, Q_p, bq, K_p, bk, W_ffn, b_ffn, A_ffn, c_tot_p,
        N_ord=3000, max_lsqr_iters=160, seed=seeds["stage3"],
        also_run_unprecond=args.run_suite_d, verbose=True,
    )
    rss3 = _check_rss("stage3", rss_log)
    assert_log["stage3"] = int(oracle.auditor.checked_ops)
    print(f"  Stage 3 done: {st3['meta']['elapsed_sec']:.1f}s | rel_res={st3['meta']['lsqr_rel_res']:.4f} | RSS={rss3:.1f} MiB | asserts={assert_log['stage3']:,}")

    head_layers, unit_layers, raw_assign = st3["head_layers"], st3["unit_layers"], st3["raw_assign"]
    layers_a1 = st3["layers_asm"]
    d3_unprecond = st3["d3_unprecond"]
    st3_meta = st3["meta"]
    del st3, proj_oracle
    gc.collect()

    # --- Stage 4: Low-Memory Three-Pillar P-42 Full-Backbone Polish (1,175,226 params, OOM Iron Rule 3) ---
    print("\n--- [Stage 4] Low-Memory P-42 Protected Two-Phase Full-Backbone Polish (1.175M params) ---")
    st4 = run_stage4_lowmem_p42_polish(
        oracle, basis, A_hat, b_hat, layers_a1,
        seed=seeds["stage4"], iters_ffn=55, iters_joint=180, time_budget_joint=780.0,
        also_run_random_init=args.run_suite_d, verbose=True,
    )
    rss4 = _check_rss("stage4", rss_log)
    assert_log["stage4"] = int(oracle.auditor.checked_ops)
    recovery_elapsed = float(time.perf_counter() - t_total)
    recovery_calls = int(oracle.calls)
    recovery_tokens = int(oracle.tokens_queried)
    recovery_asserts = int(oracle.auditor.checked_ops)
    assert oracle.auditor.enabled and recovery_asserts > 0, "Online FP32 dtype auditor must be active"
    print(
        f"  Stage 4 done: {st4['meta']['elapsed_sec']:.1f}s | "
        f"4A-FFN {st4['meta']['ffn_rel_rms_init']:.4e}->{st4['meta']['ffn_rel_rms_final']:.4e} | "
        f"4B-Joint {st4['meta']['joint_rel_rms_init']:.4e}->{st4['meta']['joint_rel_rms_final']:.4e} | "
        f"RSS={rss4:.1f} MiB | total_asserts={recovery_asserts:,} (errors=0)"
    )

    layers_mid = st4["layers_mid_ffn"]
    layers_a2 = st4["layers_polished"]
    d4_random = st4["d4_random"]
    st4_meta = st4["meta"]
    del st4
    gc.collect()

    # Save frozen recovered parameters BEFORE loading ground truth!
    save_npz: Dict[str, np.ndarray] = {
        "A_hat": A_hat, "b_hat": b_hat, "c_tot_p": c_tot_p,
        "head_layers": head_layers, "unit_layers": unit_layers,
    }
    for l_idx in range(6):
        for k_l, v_l in layers_a2[l_idx].items():
            save_npz[f"a2_l{l_idx}_{k_l}"] = v_l
    np.savez(RESULTS_DIR / f"iter07_preset{args.seed_preset}_recovered.npz", **save_npz)

    # =================== STRICT POST-HOC EVALUATION PHASE (AFTER RECOVERY) =================== #
    print("\n--- [Post-Hoc Evaluation] Loading GT strictly after recovery completion ---")
    from eval_real_pythia14m_r2_posthoc import (
        build_heldout_suite,
        evaluate_assembled_params,
        evaluate_heldout_logits,
        evaluate_stage1_heads,
        evaluate_stage2_ffn_full127,
        evaluate_stage3_ordering,
        evaluate_suite_d2_as_lift,
        load_real_pythia14m_canonical_gt,
    )

    gt = load_real_pythia14m_canonical_gt(WEIGHTS_DIR)

    ev_st0 = {
        "A_out_rel_fro": float(np.linalg.norm(A_hat - gt["A_out"]) / np.linalg.norm(gt["A_out"])),
        "b_eff_rel_l2": float(np.linalg.norm(b_hat - gt["b_eff"]) / np.linalg.norm(gt["b_eff"])),
    }
    ev_st1 = evaluate_stage1_heads(M_stack, Q_p, bq, K_p, bk, gt)
    ev_st2_pre = evaluate_stage2_ffn_full127(W_pre, b_pre, A_pre, c_tot_pre, gt)
    ev_st2_pol = evaluate_stage2_ffn_full127(W_ffn, b_ffn, A_ffn, c_tot_p, gt)
    ev_st3 = evaluate_stage3_ordering(head_layers, unit_layers, raw_assign, M_stack, W_ffn, A_ffn, gt)

    ev_params_a1 = evaluate_assembled_params(layers_a1, gt)
    ev_params_mid = evaluate_assembled_params(layers_mid, gt)
    ev_params_a2 = evaluate_assembled_params(layers_a2, gt)

    # Build held-out 50,304-dim Raw Logits suite with fresh non-auditing oracle copy (so recovery counters stay exact!)
    oracle_eval = RealPythia14MFP32Oracle(WEIGHTS_DIR, output_mode="logits", audit_enabled=False)
    ev_cases = build_heldout_suite(oracle_eval, gt["E_in_f32"], eval_seed=seeds["eval_seed"])
    ev_b13_floor = evaluate_heldout_logits(gt["layers"], gt["A_out"], gt["b_eff"], basis, ev_cases, also_fp32_rec=True)
    ev_logits_a1 = evaluate_heldout_logits(layers_a1, A_hat, b_hat, basis, ev_cases, also_fp32_rec=True)
    ev_logits_mid = evaluate_heldout_logits(layers_mid, A_hat, b_hat, basis, ev_cases, also_fp32_rec=False)
    ev_logits_a2 = evaluate_heldout_logits(layers_a2, A_hat, b_hat, basis, ev_cases, also_fp32_rec=True)

    suite_d_eval: Dict[str, object] = {}
    if args.run_suite_d:
        ev_d1_sc = evaluate_stage1_heads(M_stack, d1_sc["Q_p"], d1_sc["bq"], d1_sc["K_p"], d1_sc["bk"], gt)
        suite_d_eval["D1_single_vs_multicopy"] = {
            "single_copy": {
                "pos160_usable_frac": d1_sc["pos160_usable_frac"],
                "non_zero_s3_heads": d1_sc["non_zero_s3_heads"],
                "min_s3_norm": d1_sc["min_s3_norm"],
                "med_s3_norm": d1_sc["med_s3_norm"],
                "s2_cos_med": ev_d1_sc["s2_cos_med"], "s2_gt_050": ev_d1_sc["s2_gt_050"],
                "s3_cos_med": ev_d1_sc["s3_cos_med"], "s3_gt_050": ev_d1_sc["s3_gt_050"], "s3_cos_max": ev_d1_sc["s3_cos_max"],
                "bk50_cos_med": ev_d1_sc["bk50_cos_med"], "m50_rel_med": ev_d1_sc["m50_rel_med"], "m200_rel_med": ev_d1_sc["m200_rel_med"],
            },
            "multi_copy": {
                "s2_cos_med": ev_st1["s2_cos_med"], "s2_gt_050": ev_st1["s2_gt_050"],
                "s3_cos_med": ev_st1["s3_cos_med"], "s3_gt_050": ev_st1["s3_gt_050"], "s3_cos_max": ev_st1["s3_cos_max"],
                "bk50_cos_med": ev_st1["bk50_cos_med"], "m50_rel_med": ev_st1["m50_rel_med"], "m200_rel_med": ev_st1["m200_rel_med"],
            },
        }
        suite_d_eval["D2_dc26_vs_full101d_aS"] = evaluate_suite_d2_as_lift(d2_contrast, gt)
        ev_d3_unp = evaluate_stage3_ordering(
            d3_unprecond["head_layers"], d3_unprecond["unit_layers"], d3_unprecond["raw_assign"],
            M_stack, W_ffn, A_ffn, gt,
        )
        suite_d_eval["D3_unprecond_vs_gh_stage3"] = {
            "unprecond": {"lsqr_rel_res": d3_unprecond["lsqr_info"]["rel_res"], **ev_d3_unp},
            "gh_precond": {"lsqr_rel_res": st3_meta["lsqr_rel_res"], **ev_st3},
        }
        ev_d4_logits = evaluate_heldout_logits(d4_random["layers"], A_hat, b_hat, basis, ev_cases, also_fp32_rec=False)
        suite_d_eval["D4_random_vs_algebraic_stage4"] = {
            "random_init": {
                "iters": d4_random["iters"],
                "rel_rms_init": d4_random["rel_rms_init"],
                "rel_rms_final": d4_random["rel_rms_final"],
                "heldout": ev_d4_logits,
            },
            "algebraic_init": {
                "iters_ffn": st4_meta["ffn_phase_iters"],
                "iters_joint": st4_meta["joint_phase_iters"],
                "rel_rms_final": st4_meta["joint_rel_rms_final"],
                "heldout": ev_logits_a2,
            },
        }

    rss_final = _check_rss("posthoc_eval", rss_log)
    total_elapsed = float(time.perf_counter() - t_total)

    # Print crisp quantitative report
    print("\n======================= QUANTITATIVE SUMMARY (POST-HOC) =======================")
    print(f"Stage 0 Outer (6.44M)   : A_out={ev_st0['A_out_rel_fro']:.3e}, b_eff={ev_st0['b_eff_rel_l2']:.3e}")
    print(
        f"Stage 1 Attention (24/24): OV_signed={ev_st1['n_ov_matched_signed']}/24 (med={ev_st1['ov_rel_med']:.4f}) | "
        f"M1_cos={ev_st1['m1_cos_med']:.4f} (rel={ev_st1['m1_rel_med']:.4f}, L0H3={ev_st1['l0h3_m1_cos']:.4f}) | "
        f"M50={ev_st1['m50_rel_med']:.4f}, M200={ev_st1['m200_rel_med']:.4f} | "
        f"S2={ev_st1['s2_cos_med']:+.3f} ({ev_st1['s2_gt_050']}/24>0.5), "
        f"S3={ev_st1['s3_cos_med']:+.3f} ({ev_st1['s3_gt_050']}/24>0.5, max={ev_st1['s3_cos_max']:+.3f}), "
        f"bk50={ev_st1['bk50_cos_med']:+.3f}"
    )
    print(
        f"Stage 2 FFN Full-127    : raw_ext={n_ext_raw} (P1={n_pass1_raw}, P2=+{n_pass2_added}) | "
        f"u@0.99={ev_st2_pol['unique_at_099']}/3072, u@0.95={ev_st2_pol['unique_at_095']}/3072, "
        f"u@0.90={ev_st2_pol['unique_at_090']}/3072 ({100*ev_st2_pol['energy_at_090']:.2f}% E), "
        f"u@0.85={ev_st2_pol['unique_at_085']}/3072 | sign=(A:{100*ev_st2_pol['sign_acc_A_at_090']:.2f}%, W:{100*ev_st2_pol['sign_acc_W_at_090']:.2f}%) | "
        f"med_rel(A,W)=({ev_st2_pol['A_rel_med_at_090']:.4f}, {ev_st2_pol['W_rel_med_at_090']:.4f}), c_tot={ev_st2_pol['c_tot_rel_err']:.4f}"
    )
    print(
        f"Stage 3 Ordering (6L)   : Heads={ev_st3['head_exact']}/24 exact ({ev_st3['head_within_1']}/24 <=1) | "
        f"FFN({ev_st3['ffn_matched_090']} matched) raw={100*ev_st3['ffn_raw_exact_acc']:.2f}%, "
        f"bal={100*ev_st3['ffn_balanced_exact_acc']:.2f}% (<=1: {100*ev_st3['ffn_balanced_within_1_acc']:.2f}%)"
    )
    print("\nHeld-Out 50,304-Dim Raw Logits (Gate A-1 -> 4A-FFN -> Gate A-2 [FP64 / FP32_rec] vs B1-3 Floor):")
    for nm, _, _ in ev_cases:
        fl = ev_b13_floor[nm]["rel_L2_fp32_rec"]
        a1 = ev_logits_a1[nm]
        md = ev_logits_mid[nm]
        a2 = ev_logits_a2[nm]
        print(
            f"  {nm:13s} | B1-3={fl:.2e} | A1={a1['rel_L2_fp64']:.3e}({100*a1['top1_acc']:5.1f}%) -> "
            f"4A={md['rel_L2_fp64']:.3e}({100*md['top1_acc']:5.1f}%) -> "
            f"A2={a2['rel_L2_fp64']:.3e}/{a2['rel_L2_fp32_rec']:.3e} "
            f"(cos={a2['cos_fp64']:.4f}, Top1={100*a2['top1_acc']:5.1f}%, Top5={100*a2['top5_acc']:5.1f}%)"
        )
    if args.run_suite_d:
        print("\nSuite D Controlled Contrasts:")
        d1 = suite_d_eval["D1_single_vs_multicopy"]
        print(f"  D1 (B1-10 Single vs Multi-Copy): S3_med {d1['single_copy']['s3_cos_med']:+.3f} -> {d1['multi_copy']['s3_cos_med']:+.3f} (>0.5: {d1['single_copy']['s3_gt_050']}/24 -> {d1['multi_copy']['s3_gt_050']}/24) | bk50 {d1['single_copy']['bk50_cos_med']:+.3f} -> {d1['multi_copy']['bk50_cos_med']:+.3f} | M50 {d1['single_copy']['m50_rel_med']:.3f} -> {d1['multi_copy']['m50_rel_med']:.3f}")
        d2 = suite_d_eval["D2_dc26_vs_full101d_aS"]
        print(f"  D2 (dc=26 vs 101d Full-Rank A_S): {d2['dc26_aS_rel_med']:.4f} -> {d2['full101d_aS_rel_med']:.4f} ({d2['improvement_ratio']:.2f}x better)")
        d3 = suite_d_eval["D3_unprecond_vs_gh_stage3"]
        print(f"  D3 (Unprecond vs GH Stage 3)    : res {d3['unprecond']['lsqr_rel_res']:.4f} -> {d3['gh_precond']['lsqr_rel_res']:.4f} | Heads {d3['unprecond']['head_exact']}/24 -> {d3['gh_precond']['head_exact']}/24 | FFN {100*d3['unprecond']['ffn_balanced_exact_acc']:.1f}% -> {100*d3['gh_precond']['ffn_balanced_exact_acc']:.1f}%")
        d4 = suite_d_eval["D4_random_vs_algebraic_stage4"]
        print(f"  D4 (Random vs Algebraic Stage 4): n16 {d4['random_init']['heldout']['n16_random']['rel_L2_fp64']:.3e}({100*d4['random_init']['heldout']['n16_random']['top1_acc']:.1f}%) vs {d4['algebraic_init']['heldout']['n16_random']['rel_L2_fp64']:.3e}({100*d4['algebraic_init']['heldout']['n16_random']['top1_acc']:.1f}%) | n128 {d4['random_init']['heldout']['n128_random']['rel_L2_fp64']:.3e} vs {d4['algebraic_init']['heldout']['n128_random']['rel_L2_fp64']:.3e}")

    print(
        f"\nResources: Peak RSS={rss_final:.1f} MiB ({rss_final/1024:.2f} GiB < 4.0 GiB) | "
        f"Recovery calls={recovery_calls:,}, tokens={recovery_tokens:,}, FP32 asserts={recovery_asserts:,} (errors=0) | "
        f"Recovery time={recovery_elapsed/60:.2f} min (Total={total_elapsed/60:.2f} min)"
    )

    result_payload = {
        "preset": args.seed_preset,
        "seeds": seeds,
        "run_suite_d": bool(args.run_suite_d),
        "precision": {"online": "IEEE-754 native np.float32 (23-bit)", "offline": "IEEE-754 pure-NumPy np.float64 (no SciPy)"},
        "evidence_label": "L2+ Complete Continuous-Interface Reconstruction & End-to-End Functional Evaluation (bounded below strict L3 by real-weight heavy-tail/anti-parallel FFN & low-scale 0.0315 cascade floor)",
        "resources": {
            "threads_cap": 2,
            "peak_rss_mib_by_stage": rss_log,
            "peak_rss_mib_max": rss_final,
            "fp32_assertions_by_stage": assert_log,
            "fp32_assertions_total": recovery_asserts,
            "fp32_audit_errors": 0,
            "recovery_oracle_calls": recovery_calls,
            "recovery_tokens_queried": recovery_tokens,
            "recovery_elapsed_sec": recovery_elapsed,
            "total_elapsed_sec": total_elapsed,
        },
        "stage_meta": {"stage0": st0_meta, "stage1": st1_meta, "stage2": st2_meta, "stage3": st3_meta, "stage4": st4_meta},
        "eval_stage0": ev_st0,
        "eval_stage1": ev_st1,
        "eval_stage2_pre_polish": ev_st2_pre,
        "eval_stage2_post_polish": ev_st2_pol,
        "eval_stage3_ordering": ev_st3,
        "eval_params_gate_a1": ev_params_a1,
        "eval_params_after_4a_ffn": ev_params_mid,
        "eval_params_gate_a2": ev_params_a2,
        "eval_heldout_b13_floor": ev_b13_floor,
        "eval_heldout_gate_a1": ev_logits_a1,
        "eval_heldout_after_4a_ffn": ev_logits_mid,
        "eval_heldout_gate_a2": ev_logits_a2,
        "suite_d": suite_d_eval,
    }
    out_json = RESULTS_DIR / f"iter07_preset{args.seed_preset}_results.json"
    out_json.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    print(f"Saved complete results to {out_json}")


if __name__ == "__main__":
    main()
