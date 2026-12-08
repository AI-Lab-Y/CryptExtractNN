#!/usr/bin/env python3
"""Comprehensive 0-discrepancy verifier for Phase-5 DERIVATION_AND_REPORT.md against ALL 18 iter_09 + 4 iter_08 frozen JSONs."""
import json
import pathlib
import re
import sys

P5 = pathlib.Path(__file__).resolve().parent
R5 = P5 / "results"
R4 = P5.parent / "iter_08_real_pythia14m_prefln_l3" / "results"
REPORT = (P5 / "DERIVATION_AND_REPORT.md").read_text()

errors = []
checks = 0


def check_sub(desc, expected_str, text=None):
    global checks
    checks += 1
    hay = REPORT if text is None else text
    if expected_str not in hay:
        errors.append(f"[MISSING] {desc}: expected substring {expected_str!r}")


def check_val(desc, val, fmt=".3e", text=None):
    fmts = [fmt]
    if fmt == ".2e":
        fmts.append(".3e")
    cands = []
    for f in fmts:
        s = format(val, f)
        cands.append(s)
        cands.append(s.replace("e-0", "e-").replace("e+0", "e+"))
        if f == ".3f" and abs(val) < 1.0:
            if val >= 0:
                cands.append(s[1:])  # .997
            else:
                cands.append("-" + s[2:])  # -.012
                cands.append(f"{val:.2f}".replace("-0.", "-."))  # -.01
    global checks
    checks += 1
    hay = REPORT if text is None else text
    if not any(c in hay for c in cands):
        errors.append(f"[MISMATCH] {desc}: val={val} -> none of {cands} found")


def find_table_row(section_marker, row_key):
    idx = REPORT.find(section_marker)
    assert idx >= 0, f"Section marker not found: {section_marker}"
    sub = REPORT[idx:]
    for line in sub.splitlines():
        if line.startswith("|") and row_key in line:
            return line
    errors.append(f"[ROW MISSING] {section_marker} / {row_key}")
    return ""


def main():
    # 1. Verify all 18 local JSON files exist and are valid JSON
    expected_jsons = [
        "RANDOM_TARGETS_MANIFEST.json",
        "p5_audit_results.json",
        "rq1_subfp32_unit_tests.json",
        "rq1_s1_g0_and_b13.json",
        "rq1_s2_stage1_ov_rope.json",
        "rq1_s3_stage2_ffn.json",
        "rq1_s4_stage3_dg1_ordering.json",
        "rq1_s4_offline_200bit_proof.json",
        "rq1_s5_stage4_plateau.json",
        "rq2_rope_theory_verification.json",
        "rq3_7d_weight_pathology_profile.json",
        "p5_rand_matched_rms_p1_results.json",
        "p5_rand_matched_rms_p1_linf.json",
        "p5_rand_fast_rope_p1_results.json",
        "p5_rand_fast_rope_p1_linf.json",
        "p5_rand_std_init_diag.json",
        "p5_rand_std_init_t1_p1_results.json",
        "p5_rand_std_init_t1_p1_linf.json",
    ]
    data = {}
    for fn in expected_jsons:
        p = R5 / fn
        if not p.exists():
            errors.append(f"[FILE MISSING] {p}")
            continue
        data[fn] = json.loads(p.read_text())

    # 2. Audit & Sub-FP32 unit tests
    aud = data["p5_audit_results.json"]
    assert aud["all_pass"] is True
    assert aud["negative_traps"] == {"passed": 17, "total": 17}
    assert aud["strict_32bit_blas_confirmed"] is True
    assert aud["blas_32bit_diff_entries"] == 13995
    assert aud["erff_max_ulp"] == 1
    check_sub("audit traps 17/17", "17/17")
    check_sub("audit BLAS 13,995", "13,995/16,384")
    for t in ["real_pythia14m", "rand_matched_rms", "rand_fast_rope", "rand_std_init"]:
        assert aud["target_checks"][t]["zero_leakage"] is True
        check_val(f"audit B13 {t}", aud["target_checks"][t]["canonical_b13_rel64"], ".3e")

    ut = data["rq1_subfp32_unit_tests.json"]
    assert ut["all_pass"] is True

    # 3. RQ1 Slopes & 200-Bit Proof (§3.2A & §3.2B)
    s1 = data["rq1_s1_g0_and_b13.json"]
    s2 = data["rq1_s2_stage1_ov_rope.json"]
    s3 = data["rq1_s3_stage2_ffn.json"]
    s4 = data["rq1_s4_stage3_dg1_ordering.json"]
    s5 = data["rq1_s5_stage4_plateau.json"]
    off = data["rq1_s4_offline_200bit_proof.json"]

    check_val("Real G0 slope", s1["real_pythia14m"]["g0_scaling_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Real G0 R2", s1["real_pythia14m"]["g0_scaling_slope"]["r2"], ".4f")
    check_val("Rand G0 slope", s1["rand_matched_rms"]["g0_scaling_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Rand G0 R2", s1["rand_matched_rms"]["g0_scaling_slope"]["r2"], ".4f")
    check_val("Real M_OV slope", s2["real_pythia14m"]["m_ov_refit_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Rand M_OV slope", s2["rand_matched_rms"]["m_ov_refit_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Real J1 slope", s3["real_pythia14m"]["j1_scaling_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Real J1 R2", s3["real_pythia14m"]["j1_scaling_slope"]["r2"], ".4f")
    check_val("Rand J1 slope", s3["rand_matched_rms"]["j1_scaling_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Rand J1 R2", s3["rand_matched_rms"]["j1_scaling_slope"]["r2"], ".4f")
    check_val("Real DG1 slope", s4["real_pythia14m"]["dg1_scaling_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Real DG1 R2", s4["real_pythia14m"]["dg1_scaling_slope"]["r2"], ".4f")
    check_val("Rand DG1 slope", s4["rand_matched_rms"]["dg1_scaling_slope"]["slope_bits_per_mant_bit"], ".4f")
    check_val("Rand DG1 R2", s4["rand_matched_rms"]["dg1_scaling_slope"]["r2"], ".4f")

    # §3.2B 200-bit offline proof (every row)
    for key in ["mant_10_g0_q3", "fp16_pure_g0_q2", "mant_7_g0_q3", "slow_rope_N256_9col_tf32_noise"]:
        v = off[key]
        check_val(f"200bit {key} diff", v["max_diff_fp64_vs_200bit"], ".3e")
        check_val(f"200bit {key} online_err", v["max_err_fp64_vs_gt"], ".3e")
        check_val(f"200bit {key} ratio", v["ratio_offline_diff_over_online_err"], ".3e")

    # Forbidden stale text checks
    for bad in ["4.50e-2", "3,300", "4,269×", "6,505×", "16 × eps/4", "6\\sqrt{5}", "2\\sqrt{3}\\,\\sigma", "180\\,\\sigma"]:
        if bad in REPORT:
            errors.append(f"[STALE] Found forbidden/stale string {bad!r} in report")

    # 4. EVERY SINGLE CELL of Table 1 (Real Pythia-14M) & Table 2 (Rand-MatchedRMS)
    t1_modes = [
        ("mant_23", "**`mant_23`**"),
        ("mant_20", "**`mant_20`**"),
        ("mant_17", "**`mant_17`**"),
        ("mant_14", "**`mant_14`**"),
        ("mant_11", "**`mant_11`**"),
        ("mant_10", "**`mant_10`**"),
        ("mant_8", "**`mant_8`**"),
        ("mant_7", "**`mant_7`**"),
        ("fp16_pure", "**`fp16_pure`**"),
        ("fp16_pure_scaledln", "**`fp16_scaledln`**"),
        ("fp16_mixed", "**`fp16_mixed`**"),
        ("bf16_mixed", "**`bf16_mixed`**"),
    ]
    for m, row_key in t1_modes:
        row = find_table_row("#### Table 1:", row_key)
        p1 = s1["real_pythia14m"]["per_mode"][m]
        p2 = s2["real_pythia14m"]["per_mode"][m]
        p3 = s3["real_pythia14m"]["per_mode"][m]
        p4 = s4["real_pythia14m"]["per_mode"][m]
        check_val(f"T1 {m} G0", p1["best_q2_rel_L2"], ".2e", row)
        b16 = p1["b13_floor"]["n16_random"]["rel_L2"]
        if b16 is not None:
            check_val(f"T1 {m} B13_n16", b16, ".2e", row)
        if not p2["stage1a_adapted"].get("ovf"):
            check_val(f"T1 {m} S1A gap", p2["stage1a_adapted"]["s24_over_s25"], ".2f", row)
            check_val(f"T1 {m} OV med", p2["m_ov_refit_linf_med"], ".2e", row)
            check_val(f"T1 {m} OV max", p2["m_ov_refit_linf_max"], ".2e", row)
        if m != "fp16_pure":
            rl = p2["rope_4freq_ladder"]
            for fk in ("S_0", "S_1", "S_2", "S_3"):
                check_val(f"T1 {m} RoPE {fk}", rl["freq_cos_med"][fk], ".3f", row)
            check_val(f"T1 {m} RoPE bk50", rl["bk50_cos_med"], ".3f", row)
        check_sub(f"T1 {m} FFN u90", str(p3["u90"]), row)
        check_sub(f"T1 {m} S3 heads", f"`{p4['head_exact_of_24']}`", row)
        if m != "fp16_pure":
            check_val(f"T1 {m} S3 bal", p4["ffn_balanced_exact_acc"] * 100.0, ".2f", row)
        if m in s5["real_pythia14m"] and "heldout_vs_exact_fp64" in s5["real_pythia14m"][m]:
            h = s5["real_pythia14m"][m]["heldout_vs_exact_fp64"]["n16_random"]["rec_fp64_rel_L2"]
            if h is not None:
                check_val(f"T1 {m} S4 n16", h, ".2e", row)
                check_val(f"T1 {m} S4 OV", s5["real_pythia14m"][m]["key_blocks_linf"]["M_OV"], ".2e", row)

    t2_modes = [
        ("mant_23", "**`mant_23`**"),
        ("mant_20", "**`mant_20`**"),
        ("mant_17", "**`mant_17`**"),
        ("mant_14", "**`mant_14`**"),
        ("mant_11", "**`mant_11`**"),
        ("mant_10", "**`mant_10`**"),
        ("mant_7", "**`mant_7`**"),
        ("fp16_pure", "**`fp16_pure`**"),
        ("fp16_pure_scaledln", "**`fp16_scaledln`**"),
        ("fp16_mixed", "**`fp16_mixed`**"),
        ("bf16_mixed", "**`bf16_mixed`**"),
    ]
    for m, row_key in t2_modes:
        row = find_table_row("#### Table 2:", row_key)
        p1 = s1["rand_matched_rms"]["per_mode"].get(m)
        p2 = s2["rand_matched_rms"]["per_mode"].get(m)
        p3 = s3["rand_matched_rms"]["per_mode"].get(m)
        p4 = s4["rand_matched_rms"]["per_mode"].get(m)
        if p1:
            check_val(f"T2 {m} G0", p1["best_q2_rel_L2"], ".2e", row)
            check_val(f"T2 {m} B13_n16", p1["b13_floor"]["n16_random"]["rel_L2"], ".2e", row)
        if p2:
            check_val(f"T2 {m} S1A gap", p2["stage1a_adapted"]["s24_over_s25"], ".2f", row)
            check_val(f"T2 {m} OV med", p2["m_ov_refit_linf_med"], ".2e", row)
            check_val(f"T2 {m} OV max", p2["m_ov_refit_linf_max"], ".2e", row)
            rl = p2["rope_4freq_ladder"]
            for fk in ("S_0", "S_1", "S_2"):
                check_val(f"T2 {m} RoPE {fk}", rl["freq_cos_med"][fk], ".3f", row)
            check_val(f"T2 {m} RoPE bk50", rl["bk50_cos_med"], ".3f", row)
        if p3:
            check_sub(f"T2 {m} FFN u90", str(p3["u90"]), row)
        if p4:
            check_sub(f"T2 {m} S3 heads", f"`{p4['head_exact_of_24']}`", row)
            bal_pct = p4["ffn_balanced_exact_acc"] * 100.0
            if abs(bal_pct - 100.0) < 1e-6:
                check_sub(f"T2 {m} S3 bal 100%", "100.0%", row)
            else:
                check_val(f"T2 {m} S3 bal", bal_pct, ".2f", row)
        if m in s5["rand_matched_rms"] and "heldout_vs_exact_fp64" in s5["rand_matched_rms"][m]:
            h = s5["rand_matched_rms"][m]["heldout_vs_exact_fp64"]["n16_random"]["rec_fp64_rel_L2"]
            check_val(f"T2 {m} S4 n16", h, ".2e", row)
            check_val(f"T2 {m} S4 OV", s5["rand_matched_rms"][m]["key_blocks_linf"]["M_OV"], ".2e", row)

    # 5. RQ2 Exact Constants, Cross-Arch Table, Horizon Sweep Ratios & Proposition 3
    rq2 = data["rq2_rope_theory_verification.json"]
    for row in rq2["asymptotic_constant_verification"]:
        if row["Phi"] in (0.05, 0.1, 0.2, 0.5):
            check_val(f"RQ2 asymp unif Phi={row['Phi']}", row["sv_min_ratio_exact_over_asym"], ".4f")
            check_val(f"RQ2 asymp bk Phi={row['Phi']}", row["bk_sv_min_exact"] / row["bk_sv_min_asym"], ".4f")

    arch_map = {
        "Phase2_24L_fast": "Phase-2 24L Fast RoPE",
        "Rand_FastRoPE_1024": "Corner C (`Rand-FastRoPE`)",
        "Pythia14M_N256": "`Pythia-14M` (`N=256`)",
        "Pythia14M_N1024": "`Pythia-14M` (`N=1024`)",
        "Pythia14M_N2048_max": "`Pythia-14M` (`N=2048`)",
        "Pythia70M_N2048_max": "`Pythia-70M` (`N=2048`)",
        "Llama3_Qwen25_N4096": "`Llama-3 / Qwen2.5` (`N=4096`)",
        "Llama3_Qwen25_N32768": "`Llama-3 / Qwen2.5` (`N=32768`)",
    }
    for a in rq2["cross_architecture_universality"]:
        if a["arch"] not in arch_map:
            continue
        row = find_table_row("#### A. Asymptotic Constant", arch_map[a["arch"]])
        u = a["uniform_multicopy"]
        ce = a["single_copy_causal_equal_noise"]
        cp = a["single_copy_causal_prob_norm"]
        # Check ProbGain and EqGain
        for lbl, g in [("EqGain", ce["p52_gain_on_C"]), ("ProbGain", cp["p52_gain_on_C"])]:
            if g >= 1000:
                check_sub(f"RQ2 {a['arch']} {lbl}", f"{g:,.0f}×", row)
            elif g >= 100:
                check_val(f"RQ2 {a['arch']} {lbl}", g, ".1f", row)
            else:
                check_val(f"RQ2 {a['arch']} {lbl}", g, ".2f", row)

    # Horizon sweep exact ratio check
    hs = rq2["real_pythia14m_l0h0_horizon_sweep"]
    hs64 = next(r for r in hs if r["N_probe"] == 64)
    hs2048 = next(r for r in hs if r["N_probe"] == 2048)
    bk_ratio = hs64["err_bk_C3_linf"] / hs2048["err_bk_C3_linf"]
    c3_ratio = hs64["err_C3_linf"] / hs2048["err_C3_linf"]
    check_sub("Horizon sweep bk_C3 ratio", f"{bk_ratio:,.0f}×")
    check_sub("Horizon sweep C_3 ratio", f"{c3_ratio:,.0f}×")

    p3 = rq2["proposition3_silent_deletion_impossibility"]
    for reg in ["n16_random", "n256_random", "n1024_long", "n16_realtok", "n128_realtok", "n256_realtok"]:
        check_val(f"Prop3 {reg} del", p3[reg]["delete_nu3_rel_L2"], ".2e")
        check_val(f"Prop3 {reg} static", p3[reg]["static_approx_theta3_0_rel_L2"], ".2e")

    # 6. RQ3 4-target E2E L_inf & heldout against frozen iter_08 & iter_09 JSONs
    p4_p1_l = json.loads((R4 / "iter08_preset1_linf.json").read_text())
    p4_p2_l = json.loads((R4 / "iter08_preset2_linf.json").read_text())
    p4_p1_r = json.loads((R4 / "iter08_preset1_results.json").read_text())
    p4_p2_r = json.loads((R4 / "iter08_preset2_results.json").read_text())

    e2e_sets = [
        ("Real_P1", p4_p1_r, p4_p1_l),
        ("Real_P2", p4_p2_r, p4_p2_l),
        ("RandMRMS", data["p5_rand_matched_rms_p1_results.json"], data["p5_rand_matched_rms_p1_linf.json"]),
        ("RandFast", data["p5_rand_fast_rope_p1_results.json"], data["p5_rand_fast_rope_p1_linf.json"]),
        ("RandStd", data["p5_rand_std_init_t1_p1_results.json"], data["p5_rand_std_init_t1_p1_linf.json"]),
    ]
    key_blocks_3 = ["M_OV", "W_eff", "A_eff", "b_eff", "c_p", "c_mean_sum", "N_stat"]
    key_blocks_2 = ["C_0", "S_0", "C_1", "S_1", "M_0", "M_1", "M_200", "bk_1", "bk_200", "C_3", "S_3", "bk_C3", "bk_S3"]
    for name, rr, ll in e2e_sets:
        pb = ll["linf_canonical"]["per_block"]
        for b in key_blocks_3:
            check_val(f"{name} L_inf {b}", pb[b]["max_abs"], ".3e")
        for b in key_blocks_2:
            val = pb[b]["max_abs"]
            if val >= 1.0:
                check_val(f"{name} L_inf {b}", val, ".3f")
            else:
                check_val(f"{name} L_inf {b}", val, ".2e")
        for reg in ["n1_random", "n16_random", "n256_random", "n1024_long", "n16_sv002", "n16_realtok", "n128_realtok", "n256_realtok"]:
            check_val(f"{name} heldout {reg}", rr["heldout_final"][reg]["rel_L2_fp32_native"], ".2e")

    # 7. Rand-StdInit diag & 7D pathology values
    diag = data["p5_rand_std_init_diag.json"]
    check_val("StdInit diag gap unmod", diag["stage1a_unmodified_fp32"]["s24_over_s25"], ".3f")
    check_val("StdInit diag gap FP64", diag["stage1a_reference_fp64"]["s24_over_s25"], ".2f")
    check_val("StdInit diag DG1 ratio", diag["stage3_dg1_snr_fp32"]["DG1_signal_ratio_mrms_over_std"], ".1f")

    p7 = data["rq3_7d_weight_pathology_profile.json"]
    check_val("7D Real max_cos", p7["real_pythia14m"]["dim2_head_ov_r99"]["max_pair_ov_abs_cos"], ".3f")
    check_val("7D Real FFN tail", p7["real_pythia14m"]["dim4_ffn_heavy_tail_and_bias"]["strength_max_over_min"], ".2f")
    check_val("7D Real col span", p7["real_pythia14m"]["dim6_stage3_col_span_proxy"]["max_over_min"], ".1f")
    check_val("7D StdInit amp", p7["rand_std_init"]["dim7_lowscale_ln_cascade"]["amp_ratio_sc002_over_sc100"], ".2f")

    # 8. Check every file:// link exists on disk
    for m in re.finditer(r"\(file://(/[^)#]+)\)", REPORT):
        fpath = pathlib.Path(m.group(1))
        global checks
        checks += 1
        if not fpath.exists():
            errors.append(f"[BROKEN LINK] {fpath}")

    print(f"Ran {checks} comprehensive cell-by-cell numerical & link checks across ALL 18 iter_09 + 4 iter_08 frozen JSONs.")
    if errors:
        print(f"FAILED with {len(errors)} discrepancies:")
        for e in errors:
            print("  ", e)
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED: 0 DISCREPANCIES!")


if __name__ == "__main__":
    main()
