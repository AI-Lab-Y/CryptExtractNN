"""Runner for Suite D Controlled Contrasts (Phase-4 Strict-L3, `iter_08_real_pythia14m_prefln_l3`).

Runs strictly black-box contrast baselines from `suite_d_p4_contrasts.py`, destroys the recovery oracle,
and evaluates all D1–D5 contrasts strictly post-hoc against frozen Preset-1 checkpoints.
Saves `results/suite_d_p4_results.json`.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ITER_DIR = Path(__file__).resolve().parent
if (ITER_DIR / "shared_tools").exists():
    sys.path.insert(0, str(ITER_DIR))
else:
    sys.path.insert(0, str(ITER_DIR.parents[2]))
sys.path.insert(0, str(ITER_DIR))

from prefln_oracle_helper import PreFLNOracleHelper
from stage4_gpu_multiscale_l3_polish import unpack_full128_canonical
from suite_d_p4_contrasts import (
    run_suite_d1_no_c3_penalty_baseline,
    run_suite_d2_stage2_no_psi_baseline,
    run_suite_d4_naive_l2_vs_cauchy,
)
from target_real_pythia14m_prefln_fp32 import RealPythia14MPreFLNFP32Oracle


def _resolve_weights_dir() -> Path:
    env_p = os.environ.get("PYTHIA14M_WEIGHTS_DIR")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in (
        ITER_DIR / "weights_pythia14m",
        ITER_DIR.parent / "weights_cache" / "pythia-14m",
        ITER_DIR.parent / "pythia14m_weights",
    ):
        if (cand / "model.safetensors").exists():
            return cand
    raise FileNotFoundError("Could not locate pythia-14m weights directory")


def main() -> None:
    t0 = time.perf_counter()
    wdir = _resolve_weights_dir()
    res_dir = ITER_DIR / "results"
    ckpt = res_dir / "ckpt_preset1"
    p1_json = json.loads((res_dir / "iter08_preset1_results.json").read_text(encoding="utf-8"))

    oracle = RealPythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=True)
    helper = PreFLNOracleHelper(oracle)
    basis = helper.basis.copy()

    d1_np = np.load(ckpt / "stage1.npz")
    d4_np = np.load(ckpt / "stage4_final.npz")
    layers_mid = unpack_full128_canonical(d4_np["theta_mid"], basis)

    print("=== RUNNING SUITE D CONTROLLED CONTRASTS (100% BLACK-BOX RECOVERY SIDE) ===")
    d1_res = run_suite_d1_no_c3_penalty_baseline(helper, d1_np["M_stack_full"], d1_np["M1_all"], seed=202601, verbose=True)
    M_ov_sum_full = np.sum(d1_np["M_stack_full"], axis=0)
    d2_base = run_suite_d2_stage2_no_psi_baseline(helper, M_ov_sum_full, seed=202612, verbose=True)
    d4_res = run_suite_d4_naive_l2_vs_cauchy(oracle, basis, layers_mid, seed=202699, verbose=True)

    bb_stats = {
        "oracle_calls": int(oracle.calls),
        "oracle_tokens": int(oracle.tokens_queried),
        "oracle_assertions": int(oracle.auditor.checked_ops),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    del helper, oracle
    gc.collect()

    # ---------------- STRICTLY POST-HOC EVALUATION ---------------- #
    from eval_real_pythia14m_p4_posthoc import (
        _head_csn_from_factors,
        build_heldout_suite_p4,
        evaluate_assembled_full128_params,
        evaluate_heldout_prefln,
        evaluate_stage1_heads_full128,
        evaluate_stage2_ffn_full128,
        load_real_pythia14m_full128_gt,
        match_heads_to_gt_full128,
    )

    gt = load_real_pythia14m_full128_gt(wdir)
    h2r = match_heads_to_gt_full128(d1_np["M_stack_full"], gt["heads"])

    def _c3_n_stats(q_pack):
        dc3, dn = [], []
        for gi, hg in enumerate(gt["heads"]):
            j = h2r[gi]
            Nr, Cr, _ = _head_csn_from_factors(q_pack["Q_p"][j], q_pack["bq"][j], q_pack["K_p"][j])
            dc3.append(float(np.linalg.norm(Cr[3] - hg["C_rot"][3]) / np.linalg.norm(hg["C_rot"][3])))
            dn.append(float(np.linalg.norm(Nr - hg["N_stat"]) / np.linalg.norm(hg["N_stat"])))
        return {
            "dC3_med": float(np.median(dc3)), "dC3_max": float(np.max(dc3)),
            "dN_med": float(np.median(dn)), "dN_max": float(np.max(dn)),
        }

    ev_d1_no = evaluate_stage1_heads_full128(
        d1_np["M_stack_full"], d1_res["baseline_no_c3"]["Q_p"], d1_res["baseline_no_c3"]["bq"],
        d1_res["baseline_no_c3"]["K_p"], d1_res["baseline_no_c3"]["bk"], gt,
    )
    ev_d1_p66 = evaluate_stage1_heads_full128(
        d1_np["M_stack_full"], d1_res["with_p66_c3"]["Q_p"], d1_res["with_p66_c3"]["bq"],
        d1_res["with_p66_c3"]["K_p"], d1_res["with_p66_c3"]["bk"], gt,
    )
    ev_d2_base = evaluate_stage2_ffn_full128(d2_base["W_pol"], d2_base["b_pol"], d2_base["A_pol"], d2_base["c_tot_pol"], gt)
    ev_d4_l2 = evaluate_assembled_full128_params(d4_res["layers_naive_l2"], gt)
    ev_d4_ca = evaluate_assembled_full128_params(d4_res["layers_cauchy"], gt)

    eval_oracle = RealPythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=False)
    cases = build_heldout_suite_p4(eval_oracle, gt["E_in_f32"], eval_seed=99999)
    ho_mid = evaluate_heldout_prefln(layers_mid, gt, cases, also_fp32_native=False, also_b13_floor=False)
    ho_l2 = evaluate_heldout_prefln(d4_res["layers_naive_l2"], gt, cases, also_fp32_native=False, also_b13_floor=False)
    ho_ca = evaluate_heldout_prefln(d4_res["layers_cauchy"], gt, cases, also_fp32_native=False, also_b13_floor=False)

    out = {
        "blackbox_stats": bb_stats,
        "D1_stage1_p66_and_refit": {
            "ov_init_rel_med": p1_json["eval_stage1_init_ov"]["ov_rel_med"],
            "ov_refit_rel_med": p1_json["eval_stage1"]["ov_rel_med"],
            "no_c3_penalty": {
                **_c3_n_stats(d1_res["baseline_no_c3"]),
                "s3_cos_med": ev_d1_no["s3_cos_med"],
                "s3_gt_050": ev_d1_no["s3_gt_050"],
                "m200_rel_med": ev_d1_no["m200_rel_med"],
            },
            "with_p66_c3_penalty": {
                **_c3_n_stats(d1_res["with_p66_c3"]),
                "s3_cos_med": ev_d1_p66["s3_cos_med"],
                "s3_gt_050": ev_d1_p66["s3_gt_050"],
                "m200_rel_med": ev_d1_p66["m200_rel_med"],
            },
        },
        "D2_stage2_p60_antiparallel": {
            "baseline_no_p60": ev_d2_base,
            "full_p60_preset1": p1_json["eval_stage2_pol"],
        },
        "D3_stage35_discrete_swaps": {
            "pre_swap_stage3": p1_json["eval_stage3"],
            "post_swap_final_u99": p1_json["eval_final_params"]["ffn_inlayer_1to1_u99"],
            "post_swap_by_layer": p1_json["eval_final_params"]["ffn_inlayer_u99_by_layer"],
            "swap_logs": p1_json["stage_metas"]["stage35_swaps"],
        },
        "D4_cauchy_vs_naive_l2_vs_zerocliff": {
            "zerocliff_mid_params": p1_json["eval_mid"],
            "naive_l2_params": {k: v for k, v in ev_d4_l2.items() if k != "per_head_final"},
            "cauchy_params": {k: v for k, v in ev_d4_ca.items() if k != "per_head_final"},
            "heldout_zerocliff_mid": ho_mid,
            "heldout_naive_l2": ho_l2,
            "heldout_cauchy": ho_ca,
        },
        "D5_algebraic_vs_random_init": {
            "heldout_algebraic_final": p1_json["heldout_final"],
            "heldout_random_init": p1_json["heldout_random_init"],
        },
    }
    out_p = res_dir / "suite_d_p4_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== SUITE D SUMMARY SAVED TO {out_p} ===")
    print(f"  D1 (P-66 C3 Ghost): dC3 max {out['D1_stage1_p66_and_refit']['no_c3_penalty']['dC3_max']:.2f} -> {out['D1_stage1_p66_and_refit']['with_p66_c3_penalty']['dC3_max']:.2f} | S3 med {ev_d1_no['s3_cos_med']:+.4f} -> {ev_d1_p66['s3_cos_med']:+.4f}")
    print(f"  D2 (P-60 FFN):      u99 {ev_d2_base['unique_at_099']}/3072 -> {p1_json['eval_stage2_pol']['unique_at_099']}/3072 | L3#324/357 {ev_d2_base['l3_324_recovered_099']}/{ev_d2_base['l3_357_recovered_099']} -> {p1_json['eval_stage2_pol']['l3_324_recovered_099']}/{p1_json['eval_stage2_pol']['l3_357_recovered_099']}")
    print(f"  D3 (P-61 Swaps):    Stage3 {p1_json['eval_stage3']['ffn_balanced_exact_count']}/3072 -> Post-Swap {p1_json['eval_final_params']['ffn_inlayer_1to1_u99']}/3072")
    print(f"  D4 (P-65 Cauchy):   NaiveL2 (OV={ev_d4_l2['ov_rel_med']:.2e}, M1={ev_d4_l2['m1_rel_med']:.2e}, rt128={ho_l2['n128_realtok']['rel_L2_fp64']:.2e}) vs Cauchy (OV={ev_d4_ca['ov_rel_med']:.2e}, M1={ev_d4_ca['m1_rel_med']:.2e}, rt128={ho_ca['n128_realtok']['rel_L2_fp64']:.2e})")
    if p1_json["heldout_random_init"]:
        print(f"  D5 (Alg vs Rand):   n16_random Alg={p1_json['heldout_final']['n16_random']['rel_L2_fp64']:.2e} vs Rand={p1_json['heldout_random_init']['n16_random']['rel_L2_fp64']:.2e}")


if __name__ == "__main__":
    main()
