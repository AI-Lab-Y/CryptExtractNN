"""Comprehensive L3 End-to-End Benchmark Runner (Pure IEEE-754 FP64 / FP64) for 1B (Pythia).

Executes five suites strictly in IEEE-754 float64 (zero mpmath, zero binary128,
zero scipy, zero ground-truth leakage), verifying every target against BOTH the
exact Archive/Pythia 48-case held-out set (seed=2871) AND a second independent
unseen 48-case held-out set (seed=99999) — 96 held-out sequences per target:
  - Suite A (12 targets): Archive/Pythia ladder:
             multi (s143), depth3 (s143), depth4 (H=d=12, 4 seeds: 144, 145, 147, 2026),
             depth6 (5 seeds: 143, 145, 146, 147, 148), plus adversarial exact-zero-gap depth6.
  - Suite B (8 targets): End-to-end architectural generalizations beyond Phase-1:
             (B1) Multi-frequency Partial RoPE B=2 (angles=(1.0, 0.25), 3 seeds + n=16,32)
             (B2) Multi-frequency Partial RoPE B=3 (angles=(1.0, 0.3, 0.09), 1 seed + n=16,32)
             (B3) Exceeding H <= d end-to-end (L=5, d=12, H=15 > d=12, m=50, 4 seeds: 301-303, 777)
  - Suite C (11 targets): End-to-end recovery behind unknown signed learnable Final LayerNorm:
             (C1) depth3_fln (L=3, d=12, H=9, m=24, 3 seeds: 143, 145, 146)
             (C2) fln_H10_d12 (exact boundary H=d-2=10, L=5, d=12, m=30, 3 seeds: 777, 778, 779)
             (C3) depth4_B2_fln (L=4, d=20, H=8, m=48, B=2, 2 seeds: 201, 202 + n=16,32)
             (C4) depth6_fln (L=6, d=20, H=12, r=10, m=120, 3 seeds: 143, 145, 146)
  - Suite D: Controlled pure-FP64 failure contrasts:
             (D1) Phase-1 large-scale doubling T_x (8192, 6, alpha=2) vs our
                  finite-scale high-ratio T_x (128, 6, alpha=8) on depth6 seed143 & 145
             (D2) Exact naive Final-LN C_eps inversion (same-stencil + full Pareto sweep,
                  both recovered Stage-0 and oracle GT (gamma_f, beta_f)) vs direct tangent G0^perp
  - Suite E: Pre/post runtime FP64 precision & anti-upcasting audit.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import numpy as np

from baseline_phase1_order_fp64 import (
    contrast_final_ln_naive_vs_tangent_fp64,
    contrast_phase1_tx_and_order_fp64,
)
from oracle_fp64 import (
    BlackBoxOracle,
    PythiaConfig,
    audit_fp64_runtime,
    generate_pythia_target,
    helmert_basis_fp64,
    verify_end_to_end,
)
from recovery_e2e_fp64 import recover_pythia_e2e_fp64


def _same_token_lambda_at_axis(layers: list[dict], cfg: PythiaConfig,
                               basis: np.ndarray, axis: int) -> list[float]:
    """Diagnostic helper ONLY for constructing the Suite A exact-zero-gap stress target."""
    d, p, H, r = cfg.d, cfg.p, cfg.head_count, cfg.head_dim
    inv_sr = 1.0 / math.sqrt(r)
    y = np.zeros(p, dtype=np.float64)
    y[axis] = math.sqrt(d)
    n0, n1 = H + 1, H + 2
    lams = []
    for ly in layers:
        ag, ab = ly["attention_norm"]["gamma"], ly["attention_norm"]["beta"]
        for h in ly["heads"]:
            Qeff = (h["Q"] * ag) @ basis
            Keff = (h["K"] * ag) @ basis
            qv = Qeff @ y + h["Q"] @ ab + h["bq"]
            kv = Keff @ y + h["K"] @ ab + h["bk"]
            sc = np.empty(n1, dtype=np.float64)
            for lag in range(n1):
                kr = kv.copy()
                for i, th in enumerate(cfg.angles):
                    c, s = math.cos(-lag * th), math.sin(-lag * th)
                    kr[2 * i] = c * kv[2 * i] - s * kv[2 * i + 1]
                    kr[2 * i + 1] = s * kv[2 * i] + c * kv[2 * i + 1]
                sc[lag] = float(qv @ kr) * inv_sr
            ex = np.exp(sc - sc.max())
            lams.append(float(ex[:n0].sum() / ex[:n1].sum()))
    return lams


def make_adversarial_zero_gap_depth6(cfg: PythiaConfig, basis: np.ndarray) -> tuple[list[dict], dict]:
    """Exact-zero-gap length-spectrum collision on depth6 seed=143 axis=17 (gap = 0.0)."""
    base_layers, _ = generate_pythia_target(cfg, 143)
    layers = copy.deepcopy(base_layers)
    axis = cfg.p - 2
    lams0 = _same_token_lambda_at_axis(layers, cfg, basis, axis)
    order = np.argsort(lams0)
    gaps = [lams0[order[i + 1]] - lams0[order[i]] for i in range(len(lams0) - 1)]
    k_min = int(np.argmin(gaps))
    h1, h2 = int(order[k_min]), int(order[k_min + 1])
    target_lam = lams0[h1]

    ly_idx = h2 // cfg.heads_per_layer
    hd_idx = h2 % cfg.heads_per_layer
    orig_Q0 = layers[ly_idx]["heads"][hd_idx]["Q"][0].copy()
    orig_Q1 = layers[ly_idx]["heads"][hd_idx]["Q"][1].copy()

    def eval_diff(scale: float) -> float:
        layers[ly_idx]["heads"][hd_idx]["Q"][0] = scale * orig_Q0
        layers[ly_idx]["heads"][hd_idx]["Q"][1] = scale * orig_Q1
        return _same_token_lambda_at_axis(layers, cfg, basis, axis)[h2] - target_lam

    lo, hi = 0.95, 1.05
    f_lo, f_hi = eval_diff(lo), eval_diff(hi)
    if f_lo * f_hi > 0:
        lo, hi = 0.5, 1.5
        f_lo, f_hi = eval_diff(lo), eval_diff(hi)
    assert f_lo * f_hi <= 0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        f_mid = eval_diff(mid)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    final_scale = 0.5 * (lo + hi)
    eval_diff(final_scale)
    lams_after = sorted(_same_token_lambda_at_axis(layers, cfg, basis, axis))
    min_gap_after = float(min(lams_after[i + 1] - lams_after[i] for i in range(len(lams_after) - 1)))
    return layers, {
        "base_seed": 143,
        "axis": axis,
        "collided_heads": [h1, h2],
        "rotary_Q_scale_applied": final_scale,
        "min_gap_before": float(min(gaps)),
        "min_gap_after": min_gap_after,
    }


def _compact_ver(ver: dict) -> dict:
    out = {k: v for k, v in ver.items() if k not in ("cases", "long_cases")}
    out["worst_48_case"] = max(ver["cases"], key=lambda c: c["max_abs_error"])
    if ver["long_cases"]:
        out["worst_long_case"] = max(ver["long_cases"], key=lambda c: c["max_abs_error"])
    return out


def run_one_target(
    name: str,
    cfg: PythiaConfig,
    target_layers: list[dict],
    target_final_norm: dict | None,
    *,
    seed_label: int | str,
    probe_seed: int = 431,
    extra_long_lengths: tuple[int, ...] = (),
    extra_meta: dict | None = None,
) -> dict:
    oracle = BlackBoxOracle(cfg, target_layers, target_final_norm)
    exported, rec_fn, diag = recover_pythia_e2e_fp64(oracle, probe_seed=probe_seed)
    ver = verify_end_to_end(
        cfg, target_layers, exported,
        target_final_norm=target_final_norm,
        recovered_final_norm=rec_fn,
        seed=2871,
        extra_long_lengths=extra_long_lengths,
    )
    ver_alt = verify_end_to_end(
        cfg, target_layers, exported,
        target_final_norm=target_final_norm,
        recovered_final_norm=rec_fn,
        seed=99999,
        extra_long_lengths=extra_long_lengths,
    )
    both_pass = bool(ver["pass"] and ver_alt["pass"])

    s1 = diag["stage1_attention"]
    if "ov" in s1:
        s1_ov, s1_qk = s1["ov"], s1["qk"]
        stage1_summary = {
            "method": f"HLITS + {s1_qk['method']}",
            "sym_tensor_condition": s1_ov["sym_tensor_condition"],
            "hadamard_polish_max_rel_res": s1_ov["hadamard_polish_max_rel_res"],
            "max_ov_rank_r_tail": s1_ov["max_ov_rank_r_tail"],
            "lags": s1_qk["lags"],
            "frequency_condition": s1_qk["frequency_condition"],
            "max_rotary_tail": s1_qk["max_rotary_tail"],
            "max_static_tail": s1_qk["max_static_tail"],
        }
    else:
        stage1_summary = {
            "method": s1["method"],
            "sym_tensor_condition": s1["sym_tensor_condition"],
            "hadamard_polish_max_rel_res": s1["hadamard_polish_max_rel_res"],
            "max_ov_rank_r_tail": s1["max_ov_rank_r_tail"],
            "lags": s1["lags"],
            "frequency_condition": s1["frequency_condition"],
            "max_rotary_tail": s1["max_rotary_tail"],
            "max_static_tail": s1["max_static_tail"],
        }

    s2 = diag["stage2_ffn"]
    if "profile_init" in s2:
        stage2_summary = {
            "method": f"Chebyshev Cubic + {s2['profile_init']['profile_method']} + Direct-G0 VarPro",
            "k": s2["k"],
            "max_stitch_cost": s2["max_stitch_cost"],
            "max_profile_rel_err": s2["profile_init"]["max_profile_rel_err"],
            "final_g0_rel": s2["direct_g0_polish"]["final_g0_rel_residual"],
            "polish_iterations": s2["direct_g0_polish"]["iterations"],
        }
    else:
        stage2_summary = {
            "method": s2["method"],
            "k": s2["k"],
            "max_stitch_cost": s2["max_stitch_cost"],
            "max_profile_rel_err": s2["max_profile_rel_err"],
            "final_g0_rel": s2["final_g0_perp_rel"],
            "polish_iterations": s2["polish_iterations"],
        }

    res = {
        "name": name,
        "seed": seed_label,
        "config": cfg.as_dict(),
        "pass": both_pass,
        "total_queries": diag["total_queries"],
        "total_tokens_queried": diag["total_tokens_queried"],
        "total_seconds": diag["total_seconds"],
        "stage_queries": diag["stage_queries"],
        "stage_seconds": diag["stage_seconds"],
        "verification": _compact_ver(ver),
        "verification_alt_99999": {
            "pass": bool(ver_alt["pass"]),
            "held_out_48_passed": ver_alt["held_out_48_passed"],
            "held_out_48_total": ver_alt["held_out_48_total"],
            "max_abs_output_error_48": ver_alt["max_abs_output_error_48"],
            "long_seq_passed": ver_alt["long_seq_passed"],
            "long_seq_total": ver_alt["long_seq_total"],
            "max_abs_output_error_long": ver_alt["max_abs_output_error_long"],
        },
        "stage0_final_ln": diag["stage0_final_ln"],
        "stage1_summary": stage1_summary,
        "stage2_summary": stage2_summary,
        "stage3_summary": {
            "mode": diag["stage3_signs"]["mode"],
            "probes": diag["stage3_signs"]["probes"],
            "distance_to_boolean": diag["stage3_signs"]["distance_to_boolean"],
            "sign_relative_residual": diag["stage3_signs"]["sign_relative_residual"],
        },
        "stage4_summary": {
            "tangent_mode": diag["stage4_order"]["tangent_mode"],
            "probes": diag["stage4_order"]["probes"],
            "layers_recovered": diag["stage4_order"]["layers_recovered"],
            "projected_cond": diag["stage4_order"]["rounds"][-1]["projected_cond"],
            "distance_to_boolean": diag["stage4_order"]["rounds"][-1]["distance_to_boolean"],
            "projected_relative_residual": diag["stage4_order"]["rounds"][-1]["projected_relative_residual"],
            "prefix_constant_cond": diag["stage4_order"]["prefix_constant_cond"],
            "constant_relative_residual": diag["stage4_order"]["constant_relative_residual"],
        },
        "stage5_summary": diag["stage5_bias_refine"],
    }
    if extra_meta:
        res["extra_meta"] = extra_meta

    mh = max(x["head_max_abs_error"] for x in ver["per_layer"])
    mf = max(x["ffn_max_abs_error"] for x in ver["per_layer"])
    mb = max(x["centered_bias_max_abs_error"] for x in ver["per_layer"])
    long_str = (
        f" long={ver['long_seq_passed']}/{ver['long_seq_total']}({ver['max_abs_output_error_long']:.2e})"
        if ver["long_seq_total"] else ""
    )
    fln_str = f" fn={ver['final_norm_max_abs_error']:.2e}" if cfg.use_final_ln else ""
    print(
        f"[{name:22s}] pass={str(both_pass):5s} dt={res['total_seconds']:5.2f}s "
        f"q={res['total_queries']:7d} 48={ver['held_out_48_passed']:2d}/48({ver['max_abs_output_error_48']:.2e}) "
        f"alt={ver_alt['held_out_48_passed']:2d}/48({ver_alt['max_abs_output_error_48']:.2e})"
        f"{long_str} H={mh:.2e} F={mf:.2e} B={mb:.2e}{fln_str}",
        flush=True,
    )
    return res


def main() -> None:
    t_all = time.perf_counter()
    audit_pre = audit_fp64_runtime()
    print("=== Pure IEEE-754 FP64 / FP64 L3 End-to-End Benchmark Suite (31 Targets, 96 Held-Out Cases Each) ===", flush=True)
    print(f"Pre-run audit: {audit_pre}", flush=True)

    results = {
        "precision": {
            "forward_precision": audit_pre["forward_precision"],
            "solver_precision": audit_pre["solver_precision"],
            "float64_bits": audit_pre["float64_bits"],
            "float64_nmant": audit_pre["float64_nmant"],
            "float64_eps": audit_pre["float64_eps"],
        },
        "suite_A_archive_ladder": [],
        "suite_B_generalizations": [],
        "suite_C_final_ln": [],
        "suite_D_failure_contrasts": {},
    }

    # ---------------- Suite A: Archive/Pythia Ladder + Adversarial Zero-Gap (12 targets) ---------------- #
    print("\n--- Suite A: Archive/Pythia Ladder (No Final LN, Pure FP64) ---", flush=True)
    for name, cfg, seed in [
        ("multi_s143", PythiaConfig(d=12, layers=2, heads_per_layer=3, units_per_layer=8, head_dim=4, angles=(1.0,)), 143),
        ("depth3_s143", PythiaConfig(d=12, layers=3, heads_per_layer=3, units_per_layer=8, head_dim=4, angles=(1.0,)), 143),
    ]:
        layers, fn = generate_pythia_target(cfg, seed)
        results["suite_A_archive_ladder"].append(run_one_target(name, cfg, layers, fn, seed_label=seed, probe_seed=431))

    cfg_d4 = PythiaConfig(d=12, layers=4, heads_per_layer=3, units_per_layer=8, head_dim=4, angles=(1.0,))
    for seed in (144, 145, 147, 2026):
        layers, fn = generate_pythia_target(cfg_d4, seed)
        results["suite_A_archive_ladder"].append(run_one_target(f"depth4_s{seed}", cfg_d4, layers, fn, seed_label=seed, probe_seed=431))

    cfg_d6 = PythiaConfig(d=20, layers=6, heads_per_layer=2, units_per_layer=20, head_dim=10, angles=(1.0,))
    for seed in (143, 145, 146, 147, 148):
        layers, fn = generate_pythia_target(cfg_d6, seed)
        results["suite_A_archive_ladder"].append(run_one_target(f"depth6_s{seed}", cfg_d6, layers, fn, seed_label=seed, probe_seed=431))

    basis_d6 = helmert_basis_fp64(cfg_d6.d)
    zg_layers, zg_meta = make_adversarial_zero_gap_depth6(cfg_d6, basis_d6)
    results["suite_A_archive_ladder"].append(
        run_one_target("depth6_zero_gap_s143", cfg_d6, zg_layers, None,
                       seed_label="143_zero_gap", probe_seed=431, extra_meta=zg_meta)
    )

    # ---------------- Suite B: Multi-Frequency Partial RoPE & H > d End-to-End (8 targets) ---------------- #
    print("\n--- Suite B: Multi-Frequency Partial RoPE (B=2, B=3) & H > d End-to-End ---", flush=True)
    cfg_b2 = PythiaConfig(d=20, layers=3, heads_per_layer=2, units_per_layer=15, head_dim=10, angles=(1.0, 0.25))
    for seed in (201, 202, 203):
        layers, fn = generate_pythia_target(cfg_b2, seed)
        results["suite_B_generalizations"].append(
            run_one_target(f"multifreq_B2_s{seed}", cfg_b2, layers, fn,
                           seed_label=seed, probe_seed=431, extra_long_lengths=(16, 32))
        )

    cfg_b3 = PythiaConfig(d=20, layers=3, heads_per_layer=2, units_per_layer=15, head_dim=10, angles=(1.0, 0.3, 0.09))
    layers, fn = generate_pythia_target(cfg_b3, 211)
    results["suite_B_generalizations"].append(
        run_one_target("multifreq_B3_s211", cfg_b3, layers, fn,
                       seed_label=211, probe_seed=431, extra_long_lengths=(16, 32))
    )

    cfg_hgt = PythiaConfig(d=12, layers=5, heads_per_layer=3, units_per_layer=10, head_dim=4, angles=(1.0,))
    for seed in (301, 302, 303, 777):
        layers, fn = generate_pythia_target(cfg_hgt, seed)
        results["suite_B_generalizations"].append(
            run_one_target(f"H15_gt_d12_s{seed}", cfg_hgt, layers, fn, seed_label=seed, probe_seed=431)
        )

    # ---------------- Suite C: Unknown Signed Learnable Final LN End-to-End (11 targets) ---------------- #
    print("\n--- Suite C: Unknown Signed Final LayerNorm End-to-End (Pure FP64) ---", flush=True)
    cfg_d3_fln = PythiaConfig(d=12, layers=3, heads_per_layer=3, units_per_layer=8, head_dim=4,
                              angles=(1.0,), use_final_ln=True)
    for seed in (143, 145, 146):
        layers, fn = generate_pythia_target(cfg_d3_fln, seed)
        results["suite_C_final_ln"].append(
            run_one_target(f"depth3_fln_s{seed}", cfg_d3_fln, layers, fn, seed_label=seed, probe_seed=431)
        )

    cfg_fln_h10 = PythiaConfig(d=12, layers=5, heads_per_layer=2, units_per_layer=6, head_dim=4,
                               angles=(1.0,), use_final_ln=True)
    for seed in (777, 778, 779):
        layers, fn = generate_pythia_target(cfg_fln_h10, seed)
        results["suite_C_final_ln"].append(
            run_one_target(f"fln_H10_d12_s{seed}", cfg_fln_h10, layers, fn, seed_label=seed, probe_seed=431)
        )

    cfg_d4_b2_fln = PythiaConfig(d=20, layers=4, heads_per_layer=2, units_per_layer=12, head_dim=10,
                                 angles=(1.0, 0.25), use_final_ln=True)
    for seed in (201, 202):
        layers, fn = generate_pythia_target(cfg_d4_b2_fln, seed)
        results["suite_C_final_ln"].append(
            run_one_target(f"depth4_B2_fln_s{seed}", cfg_d4_b2_fln, layers, fn,
                           seed_label=seed, probe_seed=431, extra_long_lengths=(16, 32))
        )

    cfg_d6_fln = PythiaConfig(d=20, layers=6, heads_per_layer=2, units_per_layer=20, head_dim=10,
                              angles=(1.0,), use_final_ln=True)
    for seed in (143, 145, 146):
        layers, fn = generate_pythia_target(cfg_d6_fln, seed)
        results["suite_C_final_ln"].append(
            run_one_target(f"depth6_fln_s{seed}", cfg_d6_fln, layers, fn, seed_label=seed, probe_seed=431)
        )

    # ---------------- Suite D: Controlled Pure-FP64 Failure Contrasts ---------------- #
    print("\n--- Suite D: Controlled Pure-FP64 Failure Contrasts ---", flush=True)
    tx_c143 = contrast_phase1_tx_and_order_fp64(143)
    tx_c145 = contrast_phase1_tx_and_order_fp64(145)
    fln_c143 = contrast_final_ln_naive_vs_tangent_fp64(143)
    fln_c145 = contrast_final_ln_naive_vs_tangent_fp64(145)
    results["suite_D_failure_contrasts"] = {
        "phase1_tx_vs_ours_depth6_s143": tx_c143,
        "phase1_tx_vs_ours_depth6_s145": tx_c145,
        "final_ln_naive_vs_tangent_depth6_s143": fln_c143,
        "final_ln_naive_vs_tangent_depth6_s145": fln_c145,
    }
    for s_lbl, c in (("s143", tx_c143), ("s145", tx_c145)):
        m_p1 = c["tx_stencil_comparison"]["phase1_depth6_dbl_eta8192_pts6_a2"]["tx_rel_error"]
        m_ours = c["tx_stencil_comparison"]["ours_highratio_eta128_pts6_a8"]["tx_rel_error"]
        print(f"  T_x {s_lbl}: Phase-1 (8192,6,a=2) rel={m_p1:.2e} -> Stage4 pass={c['stage4_with_phase1_tx_8192_a2']['verify_pass']} | "
              f"Ours (128,6,a=8) rel={m_ours:.2e} -> Stage4 pass={c['stage4_with_ours_tx_128_a8']['verify_pass']}", flush=True)
    for s_lbl, c in (("s143", fln_c143), ("s145", fln_c145)):
        s512_r = c["naive_same_stencil_512_pts5_recovered_fn"]["g0_rel_error"]
        s512_g = c["naive_same_stencil_512_pts5_oracle_gt_fn"]["g0_rel_error"]
        pb_r = c["naive_pareto_best_recovered_fn"]
        pb_g = c["naive_pareto_best_oracle_gt_fn"]
        print(f"  Final-LN {s_lbl}: Naive same-stencil(512,5) rec={s512_r:.2e} / gt={s512_g:.2e} | "
              f"Pareto-best rec={pb_r['g0_rel_error']:.2e}(eta0={pb_r['eta0']:.0f},pts={pb_r['points']}) "
              f"/ gt={pb_g['g0_rel_error']:.2e}(eta0={pb_g['eta0']:.0f},pts={pb_g['points']}) | "
              f"Tangent G0^perp={c['tangent_g0_perp_rel_error']:.2e}", flush=True)

    # ---------------- Suite E: Final Audit & Save ---------------- #
    audit_post = audit_fp64_runtime()
    all_runs = (
        results["suite_A_archive_ladder"]
        + results["suite_B_generalizations"]
        + results["suite_C_final_ln"]
    )
    passed = sum(1 for r in all_runs if r["pass"])
    results["summary"] = {
        "total_targets": len(all_runs),
        "targets_passed": passed,
        "all_passed": bool(passed == len(all_runs)),
        "held_out_cases_per_target": 96,
        "total_wall_seconds": time.perf_counter() - t_all,
        "audit_post": audit_post,
    }
    out_path = Path(__file__).resolve().parent / "l3_benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== DONE: {passed}/{len(all_runs)} L3 targets PASSED (all 96/96 held-out cases) in {results['summary']['total_wall_seconds']:.2f}s ===", flush=True)
    print(f"Saved: {out_path}", flush=True)
    assert passed == len(all_runs), f"Some L3 targets failed ({passed}/{len(all_runs)})"


if __name__ == "__main__":
    main()
