"""Master Driver for Phase-3 `iter_05`: 100% Real Pretrained `openai-community/gpt2` Pre-`ln_f` (`X_0 -> X_12`)
Online Native IEEE-754 FP32 / Offline Pure-NumPy FP64 Coverage & Accuracy Upgrade.

Hard Guarantees:
  - 100% Local Execution (ZERO remote servers), locked to 1 CPU core (`<= 2` cap), Peak RSS `< 4.0 GiB`.
  - Online native IEEE-754 `np.float32` via `StrictDtypeAuditor(np.float32)`, offline 100% pure-NumPy `FP64` (ZERO SciPy).
  - Strict zero-leakage lifecycle: online oracle is deleted and garbage-collected BEFORE post-hoc GT evaluation.
  - Strictly labeled `L1 / L1+ / L2` Partial Parameter, Structural Property & Topological Recovery (NEVER `L3` E2E).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np

from shared_tools.precision_audit import audit_ieee754_runtime, get_peak_rss_mb

from target_real_gpt2_prefln_fp32 import DEFAULT_GPT2_CACHE_DIR, load_real_gpt2_prefln_oracle_fp32
from stage0_ape_cmzcp_fp32 import PreFLNOracle, block1_recover_all_ape_cmzcp, helmert_basis
from stage1_attn_prefln_fp32 import block2_prefln_stage2abcd
from stage2_ordering_prefln_fp32 import (
    collect_dg1_and_ftot_pairs,
    decode_12_layers_bounded,
    solve_12layer_ordering,
)
from stage3_ffn_mining_prefln_fp32 import (
    block4_deep_ffn_mining_prefln,
    recover_global_stein_operators_prefln,
)
from ablation_contrasts import (
    run_d1_naive_fullvec_ape,
    run_d2_raw_stage2a_contrast,
    run_d3_pure_baa_ordering_contrast,
    run_d4_isotropic_j1_ffn_contrast,
)
from test_compliance_audit import run_all_audits


def _check_rss(label: str, cap_mb: float = 4096.0) -> float:
    rss = get_peak_rss_mb()
    assert rss < cap_mb, f"Peak RSS ceiling violated at {label}: {rss:.1f} MB >= {cap_mb:.1f} MB"
    return round(rss, 1)


def run_single_seed(
    seed: int,
    *,
    run_suite_d: bool = False,
    fast_mode: bool = False,
    cache_dir: Path = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Execute complete pure black-box online FP32 extraction for one independent attack seed,
    delete the online oracle, then invoke isolated post-hoc GT evaluation."""
    t_seed0 = time.perf_counter()
    print("\n" + "=" * 82)
    print(f"[SEED {seed}] Starting Pure Black-Box Pre-`ln_f` FP32 Extraction (fast={fast_mode}, suite_d={run_suite_d})")
    print("=" * 82, flush=True)

    U_helm = helmert_basis(768)
    ora = load_real_gpt2_prefln_oracle_fp32(cache_dir, verify_manifest=True, audit_enabled=True)
    pf = PreFLNOracle(ora, U_helm, eta0=4096.0, pts=2)
    rss_trace: Dict[str, float] = {"after_oracle_load": _check_rss("oracle_load")}

    # ------------------------------------------------------------------
    # BLOCK 1 (L2): Full 768-D Zero-Truncation 1,023 APE via CM-ZCP
    # ------------------------------------------------------------------
    print(f"\n[Seed {seed} | Block 1] Full 768-D 1,023 APE via CM-ZCP...", flush=True)
    dp_hat, ape_diag = block1_recover_all_ape_cmzcp(
        ora, eta0=float(2 ** 26), K_per_half=4 if fast_mode else 8, seed=seed
    )
    rss_trace["after_block1_ape"] = _check_rss("block1_ape")
    print(
        f"    CM-ZCP done: queries={ape_diag['queries']}, bb_cons={ape_diag['bb_split_half_cons_all768']:.3e}, "
        f"t={ape_diag['time_s']}s | Peak RSS={rss_trace['after_block1_ape']} MB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # BLOCK 2 (L1+ / L2): Full 768-D 144-Head Attention Stack
    # ------------------------------------------------------------------
    print(f"\n[Seed {seed} | Block 2] Full 768-D Stage 2A -> 2B/2C -> 2D OV & 3-Band Uncentered CH-W BLUE QK...", flush=True)
    attn_kwargs = dict(
        n_chord_trials=2 if fast_mode else 4,
        A_anc=512,
        Ny_boot=160 if fast_mode else 384,
        Nx_boot=128,
        als_sweeps=3 if fast_mode else 4,
        N_y1=96 if fast_mode else 128,
        N_x1=1152 if fast_mode else 1408,
        N_y2=1152 if fast_mode else 1536,
        N_x2=160 if fast_mode else 192,
        eta0=4096.0,
        pts=2,
        qk_eta0=4096.0,
        qk_pts=2,
        seed=seed,
        keep_d2_cache=run_suite_d,
    )
    attn_out, attn_diag = block2_prefln_stage2abcd(pf, **attn_kwargs)
    rss_trace["after_block2_attn"] = _check_rss("block2_attn")
    print(f"    Block 2 complete | Peak RSS={rss_trace['after_block2_attn']} MB", flush=True)

    # ------------------------------------------------------------------
    # BLOCK 4a (L1): Full 768x767 Global Stein Operators + Zero-Query R_even-ICA (feeds Block 3 & 4b!)
    # ------------------------------------------------------------------
    print(f"\n[Seed {seed} | Block 4a] 1-Shot Zero-J_z Antithetic Full 768x767 L_tot^Stein, L_FFN^Stein & Zero-Query R_even-ICA...", flush=True)
    reven_ica_cands: List[Dict[str, object]] = []
    L_tot_hat, L_ffn_hat, stein_diag = recover_global_stein_operators_prefln(
        pf,
        attn_out["M_sum_full"],
        N_pairs=12288 if fast_mode else 24576,
        eta0=32768.0,
        pts=1,
        seed=seed + 202,
        out_reven_cands=reven_ica_cands,
    )
    rss_trace["after_block4a_stein"] = _check_rss("block4a_stein")
    print(
        f"    Stein OLS done: N_pairs={stein_diag['N_pairs']}, bb_cons={stein_diag['bb_split_half_cons_L_tot']}, "
        f"reven_ica_raw={stein_diag['n_reven_ica_cands']}, t={stein_diag['time_s']}s | Peak RSS={rss_trace['after_block4a_stein']} MB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # BLOCK 3 (L2 Topology): 12-Layer Head Ordering with Observed F_tot PCA
    # ------------------------------------------------------------------
    print(f"\n[Seed {seed} | Block 3] 12-Layer Head Ordering (Active-Angle DG_1 + Factored F_tot PCA + Exact 1+2-Opt Het Decoder)...", flush=True)
    ord_data = collect_dg1_and_ftot_pairs(
        pf,
        attn_out["M_sum_full"],
        N_ord=1800 if fast_mode else 3840,
        active_angle=True,
        eta0=1024.0,
        pts=3,
        seed=seed + 303,
    )
    ord_out, ord_diag = solve_12layer_ordering(
        attn_out["O_full"],
        attn_out["V_full"],
        attn_out["U_A"],
        attn_out["V_K"],
        attn_out["k_full"],
        U_helm,
        ord_data,
        L_ffn_stein=L_ffn_hat,
        use_ftot_pca=True,
        k_pca_nl=24 if fast_mode else 40,
        chunk_size=48,
        max_iters=35,
        damp_rel=0.30,
        b_hi=4.0,
        f_boost=4.0,
        n_gh_probes=8 if fast_mode else 10,
        decoder_mode="het_skew",
        sym_w=0.15,
        seed=seed + 303,
        verbose=True,
    )
    rss_trace["after_block3_ordering"] = _check_rss("block3_ordering")
    print(
        f"    Block 3 done: adj={ord_diag['adjoint_rel_err']:.2e}, l1_mae={ord_diag['template_l1_mae']}, "
        f"t_collect={ord_diag['time_collect_s']}s, t_solve={ord_diag['time_solve_s']}s | Peak RSS={rss_trace['after_block3_ordering']} MB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # BLOCK 4b (L2 Local): Deep Multi-Layer Individual FFN Neuron Mining
    # ------------------------------------------------------------------
    print(f"\n[Seed {seed} | Block 4b] Deep FFN Mining (Zero-Query R_even-ICA + Iso-J1 + 26 Tight-Cap Hv0 + 4-Corner KL-CHDL)...", flush=True)
    ffn_out, ffn_diag = block4_deep_ffn_mining_prefln(
        pf,
        L_ffn_hat,
        n_caps=8 if fast_mode else 26,
        include_iso_j1=True,
        reven_ica_cands=reven_ica_cands,
        cos_cap=0.975,
        eta0=32768.0,
        pts=1,
        seed=seed + 404,
    )
    rss_trace["after_block4b_ffn"] = _check_rss("block4b_ffn")

    # ------------------------------------------------------------------
    # SUITE D (Controlled Ablations D1-D4 on Primary Seed ONLY)
    # ------------------------------------------------------------------
    suite_d_raw: Optional[Dict[str, object]] = None
    if run_suite_d:
        print(f"\n[Seed {seed} | Suite D] Running Controlled Ablations D1-D4 (pure black-box)...", flush=True)
        d1_raw = run_d1_naive_fullvec_ape(pf, eta0=512.0, pts=3, K=4 if fast_mode else 8, seed=9101)
        d2_raw = run_d2_raw_stage2a_contrast(attn_out.pop("d2_cache"), sech2_gate=0.18)
        d3_raw = run_d3_pure_baa_ordering_contrast(
            attn_out, ord_data, U_helm, max_iters=30 if fast_mode else 35, seed=seed + 303
        )
        d4_raw = run_d4_isotropic_j1_ffn_contrast(pf, L_ffn_hat, seed=9401)
        suite_d_raw = {"D1": d1_raw, "D2": d2_raw, "D3": d3_raw, "D4": d4_raw}
        rss_trace["after_suite_d"] = _check_rss("suite_d")
        print(
            f"    Suite D black-box runs done: D1(t={d1_raw['time_s']}s), D2(H_raw={d2_raw['H_raw_kept']}, t={d2_raw['time_s']}s), "
            f"D3(t={d3_raw['diag']['time_solve_s']}s), D4(n_iso={d4_raw['diag']['n_gated_unique']}, t={d4_raw['diag']['time_total_s']}s)",
            flush=True,
        )

    # Free ord_data and STRICTLY DELETE online oracle BEFORE loading post-hoc GT evaluator!
    total_queries = int(ora.calls)
    total_audited_ops = int(ora.auditor_ops)
    del ord_data, pf, ora
    gc.collect()
    rt_post = audit_ieee754_runtime("online_fp32_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)
    assert not rt_post["forbidden_modules_loaded"], rt_post

    # ------------------------------------------------------------------
    # STRICTLY ISOLATED POST-HOC GROUND-TRUTH EVALUATION (L_inf max|theta_hat - theta|)
    # ------------------------------------------------------------------
    assert "eval_prefln_posthoc" not in sys.modules, "eval_prefln_posthoc must NEVER be loaded before deleting online oracle!"
    print(f"\n[Seed {seed} | Post-Hoc GT Evaluation (Strict L_inf max|theta_hat - theta|)] Online oracle deleted; loading isolated evaluator...", flush=True)
    from eval_prefln_posthoc import (
        compute_single_interface_dof_accounting,
        eval_ape_full768,
        eval_attention_full768,
        eval_ffn_global_and_individual,
        eval_ordering_12layer,
        eval_stage2a_only_full768,
    )

    ev_ape = eval_ape_full768(dp_hat, U_helm, cache_dir=cache_dir)
    ev_attn, rec_to_true = eval_attention_full768(attn_out, U_helm, cache_dir=cache_dir)
    ev_ord = eval_ordering_12layer(ord_out, rec_to_true)
    ev_ffn = eval_ffn_global_and_individual(
        attn_out["M_sum_full"], L_tot_hat, L_ffn_hat, ffn_out["neurons"], U_helm, cache_dir=cache_dir
    )
    dof_acct = compute_single_interface_dof_accounting(
        n_ape_pos=1023,
        n_heads_eval=int(ev_attn["ov_full768"]["n_eval"]),
        n_ov_ge095=int(ev_attn["ov_full768"]["ge_095"]),
        n_qk_ge090=int(ev_attn["qk_full767"]["A_ge_090"]),
        n_ffn_uniq_tp=int(ev_ffn["individual_neurons"]["uniq_tp"]),
    )

    suite_d_eval = None
    if suite_d_raw is not None:
        d1_ev = eval_ape_full768(suite_d_raw["D1"]["dp_naive"], U_helm, cache_dir=cache_dir)
        d1_gain_global = float(d1_ev["global_max_abs_err"]) / max(float(ev_ape["global_max_abs_err"]), 1e-30)
        d1_gain_med = float(d1_ev["per_pos_max_abs_med"]) / max(float(ev_ape["per_pos_max_abs_med"]), 1e-30)
        d1_gain_pos1 = float(d1_ev["pos1_max_abs_err"]) / max(float(ev_ape["pos1_max_abs_err"]), 1e-30)

        d2_ev_raw = eval_stage2a_only_full768(
            suite_d_raw["D2"]["U_hat_raw"], suite_d_raw["D2"]["delta_0"], U_helm, cache_dir=cache_dir
        )
        d2_gain = int(ev_attn["stage2a"]["tp90"]) - int(d2_ev_raw["tp90"])

        d3_ev_pure = eval_ordering_12layer(suite_d_raw["D3"]["out"], rec_to_true)
        # Zero-extra-query 2x2 factorial decomposition (separating F_tot PCA gain from Het-Decoder gain!)
        p_pure_het, s_pure_het, _ = decode_12_layers_bounded(
            suite_d_raw["D3"]["out"]["B_aa"], decoder_mode="het_skew", het_c=1.50, sym_w=0.15, n_restarts=60, seed=seed + 380
        )
        d3_ev_pure_het = eval_ordering_12layer(
            {"pred_layer": p_pure_het, "scores": s_pure_het, "B_aa": suite_d_raw["D3"]["out"]["B_aa"]}, rec_to_true
        )
        p_ftot_l1, s_ftot_l1, _ = decode_12_layers_bounded(
            ord_out["B_aa"], decoder_mode="p48_l1", seed=seed + 380
        )
        d3_ev_ftot_l1 = eval_ordering_12layer(
            {"pred_layer": p_ftot_l1, "scores": s_ftot_l1, "B_aa": ord_out["B_aa"]}, rec_to_true
        )
        d3_exact_gain = float(ev_ord["exact_pct"]) - float(d3_ev_pure["exact_pct"])
        d3_w1_gain = float(ev_ord["within1_pct"]) - float(d3_ev_pure["within1_pct"])

        d4_ev_iso = eval_ffn_global_and_individual(
            attn_out["M_sum_full"], L_tot_hat, L_ffn_hat, suite_d_raw["D4"]["out"]["neurons"], U_helm, cache_dir=cache_dir
        )["individual_neurons"]
        d4_ratio = float(ev_ffn["individual_neurons"]["uniq_tp"]) / max(float(d4_ev_iso["uniq_tp"]), 1.0)

        suite_d_eval = {
            "D1_ape_naive_vs_cmzcp": {
                "naive_global_max_abs_err": d1_ev["global_max_abs_err"],
                "naive_worst_pos_ch": [d1_ev["worst_pos"], d1_ev["worst_ch"]],
                "naive_pos1_max_abs_err": d1_ev["pos1_max_abs_err"],
                "naive_per_pos_max_abs_med": d1_ev["per_pos_max_abs_med"],
                "naive_ch447_max_abs_err": d1_ev["ch447_max_abs_err"],
                "naive_queries": suite_d_raw["D1"]["queries"],
                "cmzcp_global_max_abs_err": ev_ape["global_max_abs_err"],
                "cmzcp_worst_pos_ch": [ev_ape["worst_pos"], ev_ape["worst_ch"]],
                "cmzcp_pos1_max_abs_err": ev_ape["pos1_max_abs_err"],
                "cmzcp_per_pos_max_abs_med": ev_ape["per_pos_max_abs_med"],
                "cmzcp_ch447_max_abs_err": ev_ape["ch447_max_abs_err"],
                "cmzcp_queries": ape_diag["queries"],
                "improvement_factor_global_max_abs": round(d1_gain_global, 2),
                "improvement_factor_per_pos_med": round(d1_gain_med, 2),
                "improvement_factor_pos1": round(d1_gain_pos1, 2),
                "pass": bool(d1_gain_global >= 10.0),
            },
            "D2_stage2a_raw_vs_whitened_r2": {
                "raw_tp90": d2_ev_raw["tp90"],
                "raw_fp": d2_ev_raw["fp"],
                "upgraded_tp90": ev_attn["stage2a"]["tp90"],
                "upgraded_fp": ev_attn["stage2a"]["fp"],
                "delta_tp90": d2_gain,
                "pass": bool(d2_gain >= 5 and ev_attn["stage2a"]["fp"] == 0),
            },
            "D3_ordering_pure_baa_vs_ftot_pca": {
                "pure_baa_exact_pct": d3_ev_pure["exact_pct"],
                "pure_baa_within1_pct": d3_ev_pure["within1_pct"],
                "pure_baa_pearson": d3_ev_pure["pearson_asg"],
                "pure_baa_same_het_exact_pct": d3_ev_pure_het["exact_pct"],
                "pure_baa_same_het_within1_pct": d3_ev_pure_het["within1_pct"],
                "pure_baa_same_het_pearson": d3_ev_pure_het["pearson_asg"],
                "ftot_pca_p48_l1_exact_pct": d3_ev_ftot_l1["exact_pct"],
                "ftot_pca_p48_l1_within1_pct": d3_ev_ftot_l1["within1_pct"],
                "ftot_pca_p48_l1_pearson": d3_ev_ftot_l1["pearson_asg"],
                "ftot_pca_exact_pct": ev_ord["exact_pct"],
                "ftot_pca_within1_pct": ev_ord["within1_pct"],
                "ftot_pca_pearson": ev_ord["pearson_asg"],
                "delta_exact_pp": round(d3_exact_gain, 2),
                "delta_within1_pp": round(d3_w1_gain, 2),
                "delta_same_het_exact_pp": round(float(ev_ord["exact_pct"]) - float(d3_ev_pure_het["exact_pct"]), 2),
                "delta_same_het_within1_pp": round(float(ev_ord["within1_pct"]) - float(d3_ev_pure_het["within1_pct"]), 2),
                "pass": bool(d3_exact_gain >= 15.0 and d3_w1_gain >= 20.0),
            },
            "D4_ffn_iso_j1_vs_tight_cap_klchdl": {
                "iso_j1_uniq_tp": d4_ev_iso["uniq_tp"],
                "iso_j1_precision_pct": d4_ev_iso["precision_pct"],
                "iso_j1_a_max_abs_med": d4_ev_iso["a_max_abs_med"],
                "iso_j1_w_max_abs_med": d4_ev_iso["w_max_abs_med"],
                "iso_j1_b_abs_err_med": d4_ev_iso["b_abs_err_med"],
                "full_uniq_tp": ev_ffn["individual_neurons"]["uniq_tp"],
                "full_precision_pct": ev_ffn["individual_neurons"]["precision_pct"],
                "full_a_max_abs_med": ev_ffn["individual_neurons"]["a_max_abs_med"],
                "full_w_max_abs_med": ev_ffn["individual_neurons"]["w_max_abs_med"],
                "full_b_abs_err_med": ev_ffn["individual_neurons"]["b_abs_err_med"],
                "expansion_ratio": round(d4_ratio, 2),
                "pass": bool(d4_ratio >= 5.0 or (fast_mode and d4_ratio >= 2.5)),
            },
        }
        suite_d_eval["all_4_pass"] = all(
            suite_d_eval[k]["pass"]
            for k in (
                "D1_ape_naive_vs_cmzcp",
                "D2_stage2a_raw_vs_whitened_r2",
                "D3_ordering_pure_baa_vs_ftot_pca",
                "D4_ffn_iso_j1_vs_tight_cap_klchdl",
            )
        )

    rss_trace["after_posthoc_eval"] = _check_rss("posthoc_eval")

    # Frozen L_inf + Structural/Topological Gate Verification (ZERO relative Frobenius/L2!)
    gates = {
        "G1_ape_global_max_abs_le_2e3": bool(ev_ape["global_max_abs_err"] <= 2.0e-3),
        "G1_ape_pos1_max_abs_le_2e4": bool(ev_ape["pos1_max_abs_err"] <= 2.0e-4),
        "G1_ape_per_pos_med_le_3e4": bool(ev_ape["per_pos_max_abs_med"] <= 3.0e-4),
        "G1_ape_mean1d_proj_le_2e4": bool(ev_ape["mean_1d_proj_max_abs_err"] <= 2.0e-4),
        "G1_ape_ch447_max_abs_le_2e3": bool(ev_ape["ch447_max_abs_err"] <= 2.0e-3),
        "G2_s2a_ge_139_0fp_100sgn": bool(
            ev_attn["stage2a"]["tp95"] >= 139
            and ev_attn["stage2a"]["tp90"] >= 139
            and ev_attn["stage2a"]["fp"] == 0
            and ev_attn["stage2a"]["ov_energy_pct"] >= 99.7
            and ev_attn["stage2a"]["sign_exact_pct"] == 100.0
        ),
        "G2_ov_full768_linf": bool(
            ev_attn["ov_full768"]["cos_med"] >= 0.996
            and ev_attn["ov_full768"]["max_abs_med"] <= 0.15
            and ev_attn["ov_full768"]["ge_098"] >= 115
            and ev_attn["ov_full768"]["sign_exact_pct"] == 100.0
            and (ev_attn["ov_full768"]["l11h8_ov_full768_cos"] or 0.0) >= 0.995
        ),
        "G2_qk_full767_linf": bool(
            ev_attn["qk_full767"]["vk_cap_med"] >= 0.97
            and ev_attn["qk_full767"]["A_eb_cos_med"] >= 0.95
            and ev_attn["qk_full767"]["A_eb_max_abs_med"] <= 0.08
            and ev_attn["qk_full767"]["k_cos_med"] >= 0.985
            and ev_attn["qk_full767"]["k_max_abs_med"] <= 0.05
        ),
        "G3_ordering_12L": bool(
            ev_ord["exact_pct"] >= 55.0
            and ev_ord["within1_pct"] >= 85.0
            and ev_ord["pairwise_pct"] >= 90.0
            and ev_ord["pearson_asg"] >= 0.93
        ),
        "G4_global_ops_linf": bool(
            ev_ffn["global_ops"]["M_OV_sum"]["max_abs_err"] <= 0.60
            and ev_ffn["global_ops"]["L_tot_stein"]["max_abs_err"] <= 4.0
            and ev_ffn["global_ops"]["L_ffn_stein"]["max_abs_err"] <= 4.0
        ),
        "G4_indiv_ffn_linf": bool(
            ev_ffn["individual_neurons"]["uniq_tp"] >= (20 if fast_mode else 60)
            and ev_ffn["individual_neurons"]["precision_pct"] >= 95.0
            and ev_ffn["individual_neurons"]["cos_a768_med"] >= 0.990
            and ev_ffn["individual_neurons"]["cos_w767_med"] >= 0.950
            and ev_ffn["individual_neurons"]["a_max_abs_med"] <= 0.30
            and ev_ffn["individual_neurons"]["w_max_abs_med"] <= 0.50
            and ev_ffn["individual_neurons"]["b_abs_err_med"] <= 0.15
            and ev_ffn["individual_neurons"]["a_sign_exact_pct"] >= 98.0
            and ev_ffn["individual_neurons"]["w_sign_exact_pct"] >= 95.0
            and ev_ffn["individual_neurons"]["n_layers_covered"] >= 3
        ),
    }
    all_gates_pass = all(gates.values())

    # Pretty console summary (strictly L_inf max|theta_hat - theta| for parameter errors!)
    print(f"\n--- [SEED {seed} SUMMARY (L_inf max|theta_hat - theta|)] (t={time.perf_counter()-t_seed0:.1f}s, Peak RSS={rss_trace['after_posthoc_eval']} MB) ---")
    print(
        f"  Block 1 (APE 768-D): global_max={ev_ape['global_max_abs_err']:.3e} (pos={ev_ape['worst_pos']},ch={ev_ape['worst_ch']}) | "
        f"pos1_max={ev_ape['pos1_max_abs_err']:.3e} | per_pos med/p95={ev_ape['per_pos_max_abs_med']:.3e}/{ev_ape['per_pos_max_abs_p95']:.3e} | "
        f"mean1d_proj={ev_ape['mean_1d_proj_max_abs_err']:.3e} | ch447_max={ev_ape['ch447_max_abs_err']:.3e}"
    )
    print(
        f"  Block 2 (Attn 768-D): S2A={ev_attn['stage2a']['tp90']}/144 (FP={ev_attn['stage2a']['fp']}, E={ev_attn['stage2a']['ov_energy_pct']}%, sgn={ev_attn['stage2a']['sign_exact_pct']}%) | "
        f"OV768 max_abs med/p90/glob={ev_attn['ov_full768']['max_abs_med']:.5f}/{ev_attn['ov_full768']['max_abs_p90']:.5f}/{ev_attn['ov_full768']['global_max_abs_err']:.5f} ({ev_attn['ov_full768']['global_worst_head']}), "
        f"L11H8 max={ev_attn['ov_full768']['l11h8_ov_max_abs_err']:.5f} (ch447={ev_attn['ov_full768']['l11h8_ch447_max_abs_err']:.5f}) | "
        f"QK A_eb max_abs med/p90/glob={ev_attn['qk_full767']['A_eb_max_abs_med']:.5f}/{ev_attn['qk_full767']['A_eb_max_abs_p90']:.5f}/{ev_attn['qk_full767']['A_eb_global_max_abs_err']:.5f} ({ev_attn['qk_full767']['A_eb_worst_head']}), "
        f"k max_abs med/p90/glob={ev_attn['qk_full767']['k_max_abs_med']:.5f}/{ev_attn['qk_full767']['k_max_abs_p90']:.5f}/{ev_attn['qk_full767']['k_global_max_abs_err']:.5f} ({ev_attn['qk_full767']['k_worst_head']})"
    )
    print(
        f"  Block 3 (12L Order): Exact={ev_ord['exact_pct']}% ({ev_ord['exact_count']}/{ev_ord['H_eval']}) | "
        f"<=+-1={ev_ord['within1_pct']}% | MAE={ev_ord['mae_layers']}L | Pair={ev_ord['pairwise_pct']}% | r={ev_ord['pearson_asg']}"
    )
    go = ev_ffn["global_ops"]
    ind = ev_ffn["individual_neurons"]
    print(
        f"  Block 4 (FFN 768-D): M_sum_max={go['M_OV_sum']['max_abs_err']:.4f}, "
        f"L_tot_max={go['L_tot_stein']['max_abs_err']:.4f}, L_ffn_max={go['L_ffn_stein']['max_abs_err']:.4f} | "
        f"Indiv={ind['uniq_tp']} uniq TP (FP={ind['fp']}, prec={ind['precision_pct']}%), "
        f"a_max med/p95/glob={ind['a_max_abs_med']:.4f}/{ind['a_max_abs_p95']:.4f}/{ind['a_global_max_abs_err']:.4f} ({ind['a_worst_neuron']}), "
        f"w_max med/p95/glob={ind['w_max_abs_med']:.4f}/{ind['w_max_abs_p95']:.4f}/{ind['w_global_max_abs_err']:.4f} ({ind['w_worst_neuron']}), "
        f"b_err med/p95/glob={ind['b_abs_err_med']:.4f}/{ind['b_abs_err_p95']:.4f}/{ind['b_global_max_abs_err']:.4f} ({ind['b_worst_neuron']}), "
        f"sgn=({ind['a_sign_exact_pct']}%/{ind['w_sign_exact_pct']}%), layers={ind['layer_hist']}"
    )
    print(f"  All Frozen Gates Pass: {all_gates_pass} -> {gates}", flush=True)

    return {
        "seed": seed,
        "fast_mode": fast_mode,
        "precision_regime": "Online Native IEEE-754 FP32 / Offline Pure-NumPy IEEE-754 FP64 (Zero SciPy)",
        "error_metric": "Strict Element-Wise Max Absolute Error max_k |theta_hat_k - theta_k| (L_inf, ZERO relative Frobenius/L2)",
        "total_oracle_queries": total_queries,
        "total_audited_fp32_ops": total_audited_ops,
        "total_wall_time_s": round(time.perf_counter() - t_seed0, 2),
        "rss_trace_mb": rss_trace,
        "block1_ape": {"diag": ape_diag, "eval": ev_ape},
        "block2_attn": {"diag": attn_diag, "eval": ev_attn},
        "block3_ordering": {"diag": ord_diag, "eval": ev_ord},
        "block4_ffn": {"stein_diag": stein_diag, "mining_diag": ffn_diag, "eval": ev_ffn},
        "single_interface_dof_accounting": dof_acct,
        "suite_d": suite_d_eval,
        "frozen_gates": gates,
        "all_gates_passed": all_gates_pass,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase-3 iter_05 Real GPT-2 Pre-ln_f Online Native FP32 Driver")
    parser.add_argument("--seeds", type=int, nargs="+", default=[501, 809], help="Independent attack seeds")
    parser.add_argument("--unseen-seed", type=int, default=None, help="Run single unseen verifier seed (skips Suite D)")
    parser.add_argument("--skip-suite-d", action="store_true", help="Skip Suite D controlled ablations")
    parser.add_argument("--fast", action="store_true", help="Reduced-budget fast smoke mode for verification")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path (defaults to iter05_results.json, or /tmp/iter05_unseen_seed{S}.json for --unseen-seed)")
    parser.add_argument("--merge-jsons", type=str, nargs="+", default=None, help="Deterministically merge per-seed certified JSON runs into one unified iter05_results.json")
    parser.add_argument("--_worker-seed", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-suite-d", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    # Deterministic merger of independently executed single-seed certified JSON files
    if args.merge_jsons is not None:
        parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.merge_jsons]
        assert all(p["suite0_audit"]["all_audits_passed"] is True for p in parts), "All merged runs must pass Suite 0"
        seed_results = [r for p in parts for r in p["seed_results"]]
        global_peak_rss = round(max(float(p["compute_envelope"]["global_peak_rss_mb"]) for p in parts), 1)
        assert global_peak_rss < 4096.0, f"Peak RSS ceiling violated: {global_peak_rss:.1f} MB"
        total_wall = round(sum(float(p["compute_envelope"]["total_wall_time_s"]) for p in parts), 2)
        all_seeds_pass = all(bool(r["all_gates_passed"]) for r in seed_results)
        sd_flags = [bool(r["suite_d"]["all_4_pass"]) for r in seed_results if r.get("suite_d") is not None]
        suite_d_pass = all(sd_flags) if sd_flags else True
        payload = {
            "milestone": "iter_05_fp32_real_gpt2_prefln_upgrade",
            "evidence_grade": "L1 / L1+ / L2 Partial Parameter, Structural Property & Topological Recovery (NOT L3 E2E)",
            "precision_regime": "Online Native IEEE-754 FP32 / Offline Pure-NumPy IEEE-754 FP64 (Zero SciPy)",
            "error_metric": "Strict Element-Wise Max Absolute Error max_k |theta_hat_k - theta_k| (L_inf, ZERO relative Frobenius/L2)",
            "compute_envelope": {
                "execution_host": "Local Mac ONLY (1 CPU core locked, ZERO remote servers)",
                "global_peak_rss_mb": global_peak_rss,
                "rss_ceiling_mb": 4096.0,
                "total_wall_time_s": total_wall,
                "execution_mode": "sequential_per_seed_isolated_runs",
            },
            "suite0_audit": parts[0]["suite0_audit"],
            "seed_results": seed_results,
            "all_seeds_gates_passed": all_seeds_pass,
            "suite_d_passed": suite_d_pass,
            "overall_pass": bool(parts[0]["suite0_audit"]["all_audits_passed"] and all_seeds_pass and suite_d_pass),
        }
        out_path = Path(args.output) if args.output is not None else (_HERE / "iter05_results.json")
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"MERGED {len(seed_results)} SEEDS -> {out_path} | overall_pass={payload['overall_pass']} | "
            f"seeds_pass={all_seeds_pass} | suite_d_pass={suite_d_pass} | Peak RSS={global_peak_rss} MB | wall={total_wall}s"
        )
        return

    # Internal fresh-process worker for multi-seed runs (guarantees pristine heap, Peak RSS <= 2.8 GiB/seed, zero cross-seed state)
    if args._worker_seed is not None:
        assert args._worker_out is not None
        res_w = run_single_seed(int(args._worker_seed), run_suite_d=bool(args._worker_suite_d), fast_mode=bool(args.fast))
        res_w["worker_peak_rss_mb"] = _check_rss("worker_final_exit")
        Path(args._worker_out).write_text(json.dumps(res_w, indent=2), encoding="utf-8")
        return

    t0 = time.perf_counter()
    print("=" * 82)
    print("TRACK 1A PHASE-3 (iter_05): REAL `openai-community/gpt2` PRE-`ln_f` ONLINE NATIVE FP32")
    print("=" * 82, flush=True)

    print("\n[Suite 0] Running P1 Compliance, Provenance, AST, Traps, HF 0.0 Align & Math Audit...", flush=True)
    audit_res = run_all_audits()
    assert audit_res["all_audits_passed"] is True
    print(
        f"  Suite 0 PASSED | traps={audit_res['shared_negative_traps']}+{audit_res['local_negative_traps']} | "
        f"HF=0.0 | forbidden={audit_res['ieee754_runtime_main_process']['forbidden_modules_loaded']} | "
        f"RSS={audit_res['audit_peak_rss_mb']} MB",
        flush=True,
    )

    if args.unseen_seed is not None:
        seeds = [int(args.unseen_seed)]
        do_d = False
        default_out = Path(f"/tmp/iter05_unseen_seed{int(args.unseen_seed)}.json")
    else:
        seeds = [int(s) for s in args.seeds]
        do_d = not args.skip_suite_d
        default_out = _HERE / "iter05_results.json"
    out_path = Path(args.output) if args.output is not None else default_out

    seed_results: List[Dict[str, object]] = []
    peak_candidates = [float(audit_res["audit_peak_rss_mb"]), _check_rss("after_audit")]
    if len(seeds) == 1:
        res_s = run_single_seed(seeds[0], run_suite_d=do_d, fast_mode=args.fast)
        seed_results.append(res_s)
        peak_candidates.append(_check_rss("final_exit"))
        gc.collect()
    else:
        # Execute each seed sequentially in a clean single-core child process (zero cross-seed heap fragmentation)
        for idx, sd in enumerate(seeds):
            with tempfile.NamedTemporaryFile(prefix=f"iter05_s{sd}_", suffix=".json", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                cmd = [
                    sys.executable,
                    "-W",
                    "ignore",
                    "-u",
                    str(Path(__file__).resolve()),
                    "--_worker-seed",
                    str(sd),
                    "--_worker-out",
                    str(tmp_path),
                ]
                if do_d and idx == 0:
                    cmd.append("--_worker-suite-d")
                if args.fast:
                    cmd.append("--fast")
                subprocess.run(cmd, check=True)
                res_s = json.loads(tmp_path.read_text(encoding="utf-8"))
                peak_candidates.append(float(res_s.pop("worker_peak_rss_mb", 0.0)))
                seed_results.append(res_s)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    global_peak_rss = round(max(peak_candidates), 1)
    assert global_peak_rss < 4096.0, f"Peak RSS ceiling violated: {global_peak_rss:.1f} MB >= 4096.0 MB"
    all_seeds_pass = all(r["all_gates_passed"] for r in seed_results)
    suite_d_pass = True
    if do_d and seed_results and seed_results[0]["suite_d"] is not None:
        suite_d_pass = bool(seed_results[0]["suite_d"]["all_4_pass"])

    payload = {
        "milestone": "iter_05_fp32_real_gpt2_prefln_upgrade",
        "evidence_grade": "L1 / L1+ / L2 Partial Parameter, Structural Property & Topological Recovery (NOT L3 E2E)",
        "precision_regime": "Online Native IEEE-754 FP32 / Offline Pure-NumPy IEEE-754 FP64 (Zero SciPy)",
        "error_metric": "Strict Element-Wise Max Absolute Error max_k |theta_hat_k - theta_k| (L_inf, ZERO relative Frobenius/L2)",
        "compute_envelope": {
            "execution_host": "Local Mac ONLY (1 CPU core locked, ZERO remote servers)",
            "global_peak_rss_mb": global_peak_rss,
            "rss_ceiling_mb": 4096.0,
            "total_wall_time_s": round(time.perf_counter() - t0, 2),
        },
        "suite0_audit": audit_res,
        "seed_results": seed_results,
        "all_seeds_gates_passed": all_seeds_pass,
        "suite_d_passed": suite_d_pass,
        "overall_pass": bool(audit_res["all_audits_passed"] and all_seeds_pass and suite_d_pass),
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 82)
    print(
        f"ITER_05 COMPLETE | overall_pass={payload['overall_pass']} | "
        f"seeds_pass={all_seeds_pass} | suite_d_pass={suite_d_pass} | "
        f"Peak RSS={global_peak_rss:.1f} MB | wall={payload['compute_envelope']['total_wall_time_s']:.1f}s"
    )
    print(f"Results saved to: {out_path}")
    print("=" * 82, flush=True)


if __name__ == "__main__":
    main()
