"""Milestone R2 Master Runner: 100% Real Pretrained Official `openai-community/gpt2` (124.44M)
Partial Parameter & Structural Property Recovery (`L1 / L1+ / L2`) under Strict Online Native IEEE-754 FP32.

Hard Compliance & Resource Envelope:
  - Online model: 100% unmodified official `openai-community/gpt2` (`12L, d=768, H=144, r=64, M=36,864,
    N_max=1024, |V|=50,257`) strictly in Native IEEE-754 FP32 (`np.float32`) audited at runtime by
    `shared_tools.StrictDtypeAuditor(np.float32)` via Official 50,257-Dim Raw Logits (Interface B).
  - Offline solver: 100% Pure-NumPy Standard IEEE-754 FP64 (ZERO SciPy, ZERO `decimal`, ZERO `>64-bit`).
  - Zero Ground-Truth Leakage: recovery executes strictly against the closed black-box oracle, deletes
    the oracle (`del ora, tlo; gc.collect()`), and ONLY THEN invokes `eval_real_gpt2_posthoc` to score.
  - Resource Caps: strictly `<= 2 CPU cores` (locked to 1-core M4 AMX for peak throughput & stability)
    and asserts `Peak RSS < 4,096 MB` (4.0 GiB) after every stage (typical peak ~1.9–2.2 GiB).
  - Evidence Grading: strictly `L1 / L1+ / L2` Partial Parameter & Structural Property Recovery —
    NEVER conflated with `L3` end-to-end recovery!

Usage:
  Full Milestone R2 (Audit + 2 independent attack seeds + FLN Block-1 contrast + Suite D):
    python -W ignore::RuntimeWarning -u run_iter04_real_gpt2.py
  Live unseen verifier seed (fast single-seed check without overwriting frozen `iter04_results.json`):
    python -W ignore::RuntimeWarning -u run_iter04_real_gpt2.py --unseen-seed 20261209 --no-suite-d
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List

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

from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    check_zero_leakage_oracle,
    get_peak_rss_mb,
)
from target_real_gpt2_fp32 import (
    ALLOWED_ORACLE_ATTRS,
    DEFAULT_GPT2_CACHE_DIR,
    load_real_gpt2_oracle_fp32,
)
from stage0_outer_ape_real_fp32 import (
    SlimLogitsOracle,
    build_slim_projector_pure,
    fast_recover_dp1_n2,
    helmert_basis,
    stage0_and_ape_fln_contrast,
    stage0_in_place_logits,
    stage05_recover_all_ape_logits,
)
from stage1_attn_real_gpt2_fp32 import block2_real_gpt2_stage2abcd
from stage2_ffn_real_gpt2_fp32 import block3_real_ffn_global_and_bbp
from suite_d_real_contrasts import run_suite_d_online
from test_iter04_audit import run_all_audits


def _assert_rss_cap(stage_tag: str, cap_mb: float = 4096.0) -> float:
    rss = float(get_peak_rss_mb())
    assert rss < cap_mb, f"Peak RSS exceeded {cap_mb:.0f} MB cap at [{stage_tag}]: {rss:.1f} MB"
    return rss


def run_single_attack_seed(
    attack_seed: int,
    *,
    run_fln_contrast: bool = False,
    run_suite_d: bool = False,
    fast_mode: bool = False,
) -> Dict[str, object]:
    """Execute complete zero-leakage Blocks 1+2+3 (and optional FLN contrast & Suite D) for one attack seed."""
    t_seed0 = time.perf_counter()
    d = 768
    U = helmert_basis(d)

    # 1. Load STRICTLY BLACK-BOX Official Real `openai-community/gpt2` Online FP32 Oracle (Interface B)
    ora = load_real_gpt2_oracle_fp32(DEFAULT_GPT2_CACHE_DIR, interface="logits", verify_manifest=True, audit_enabled=True)
    zl = check_zero_leakage_oracle(ora, allowed_attrs=ALLOWED_ORACLE_ATTRS)
    assert zl["pass"], zl
    rss_init = _assert_rss_cap(f"seed{attack_seed}.load_oracle")
    print(f"\n================ [Seed {attack_seed}] Official Real `openai-community/gpt2` (50,257 Logits) ================", flush=True)
    print(f"  Oracle loaded | zero_leakage={zl['pass']} | RSS={rss_init:.1f} MB", flush=True)

    # 2. BLOCK 1 (L2): Stage 0 (50,257 x 767 W_head, b_head + Theorem 2) + Stage 0.5 (All 1,023 APE)
    W_head_hat, b_head_hat, s0_diag = stage0_in_place_logits(
        ora, U, tau=float(2 ** 26), n_frames=2, seed=attack_seed + 101
    )
    proj = build_slim_projector_pure(W_head_hat, b_head_hat, v_sub=8192, spectral_rel_floor=0.004)
    rss_s0 = _assert_rss_cap(f"seed{attack_seed}.stage0")
    print(
        f"  [Block 1 Stage 0] tau=2^26, bb_rel_res={s0_diag['bb_rel_res']:.3e}, "
        f"bb_orth_norm={proj['bb_orth_norm']:.4f}, cond_full={proj['cond_full']:.1f} -> "
        f"mid{proj['n_mid_clean']}={proj['cond_mid_clean']:.2f} | t={s0_diag['time_s']}s | RSS={rss_s0:.1f} MB",
        flush=True,
    )

    dp_hat_logits, ape_diag = stage05_recover_all_ape_logits(
        ora, U, W_head_hat, b_head_hat, proj, eta0=256.0, pts=3, K=8, seed=attack_seed + 202
    )
    # Spill W_head_hat (308 MB) to a private temporary file during Blocks 2-3 so Peak RSS stays <= 2.5 GiB!
    tmp_dir = tempfile.TemporaryDirectory(prefix=".tmp_s0_", dir=str(_HERE))
    tmp_w_path = Path(tmp_dir.name) / "stage0_head.npz"
    np.savez(tmp_w_path, W_head_hat=W_head_hat, b_head_hat=b_head_hat)
    del W_head_hat, b_head_hat
    gc.collect()
    rss_ape = _assert_rss_cap(f"seed{attack_seed}.stage05_ape")
    print(
        f"  [Block 1 Stage 0.5 APE] all 1,023 pos | q={ape_diag['queries']} | t={ape_diag['time_s']}s | "
        f"bb_cons_top={ape_diag['bb_split_half_cons_top_clean']:.3e} | RSS={rss_ape:.1f} MB",
        flush=True,
    )

    # Build fast SlimLogitsOracle (uses only v_sub=8192 leverage projector, keeping W_head_hat strictly for post-hoc eval)
    tlo = SlimLogitsOracle(ora, U, proj)
    dp1_hat = fast_recover_dp1_n2(tlo, eta0=512.0, pts=3, K=8, seed=attack_seed + 250)

    # 3. BLOCK 2 (L1+ / L2): Stage 2A -> 2B -> 2C -> 2D Factored Rank-64 OV & 2-Pass Multi-Scale QK
    b2_kwargs = (
        dict(n_chord_trials=2, Ny_boot=144, Nx_boot=128, als_sweeps=2, N_y1=72, N_x1=1280, N_y2=768, N_x2=128)
        if fast_mode
        else dict(n_chord_trials=4, Ny_boot=256, Nx_boot=128, als_sweeps=3, N_y1=88, N_x1=1536, N_y2=960, N_x2=192)
    )
    attn_res, attn_diag = block2_real_gpt2_stage2abcd(
        tlo,
        proj,
        dp1_hat,
        seed=attack_seed + 400,
        keep_d2_cache=run_suite_d,
        **b2_kwargs,
    )
    rss_b2 = _assert_rss_cap(f"seed{attack_seed}.block2")
    print(
        f"  [Block 2 Stage 2A-2D] H_rec={attn_diag['H_rec']}/144 | cond(U_out)={attn_diag['cond_U_out_raw']} -> "
        f"unit={attn_diag['cond_U_out_unit']} | cond(G_scale)={attn_diag['cond_G_scale_final']} "
        f"(flips={attn_diag['msum_auto_sign_flips']}) | V_K_gap_med={attn_diag['vk_sv_gap_med']}x | "
        f"t={attn_diag['time_total_s']}s | RSS={rss_b2:.1f} MB",
        flush=True,
    )

    # 4. BLOCK 3 (L1): Pure Black-Box Global Operators + Two-Band Natural 36,864 FFN BBP Outliers via Pi_{[1, Z_s]^perp}
    ffn_res, ffn_diag = block3_real_ffn_global_and_bbp(
        tlo,
        proj["Q_mid"],  # type: ignore
        Q_tail_damped=proj["Q_tail_damped"],  # type: ignore
        M_sum_precomputed=attn_res["M_sum_full"],  # type: ignore
        N_lin=4096,
        dc_s=24,
        k_s=16,
        de_s=512,
        A_s=768,
        t_f=0.04,
        eta0=1024.0,
        pts=2,
        seed=attack_seed + 700,
    )
    rss_b3 = _assert_rss_cap(f"seed{attack_seed}.block3")
    print(
        f"  [Block 3 FFN] raw_r1={ffn_diag['raw_top4_r1_purity'][0]} -> nl_r1={ffn_diag['nl_top12_r1_purity'][0]} | "
        f"band1_mid_outliers={ffn_diag['n_natural_outliers_extracted']} | "
        f"band2_tail_outliers={ffn_diag['n_tail_outliers_extracted']} | t={ffn_diag['time_total_s']}s | RSS={rss_b3:.1f} MB",
        flush=True,
    )

    # 5. Optional Suite D Real-Weight Contrasts (strictly black-box online probing)
    suite_d_raw = None
    if run_suite_d:
        suite_d_raw = run_suite_d_online(tlo, proj, attn_res_ref=attn_res, ffn_res_ref=ffn_res, seed=attack_seed + 9000)
        rss_d = _assert_rss_cap(f"seed{attack_seed}.suite_d")
        print(f"  [Suite D Online] q={suite_d_raw['queries_total']} | t={suite_d_raw['time_s']}s | RSS={rss_d:.1f} MB", flush=True)

    # Record exact online oracle counters & RELEASE ORACLE BEFORE ANY POST-HOC GT ACCESS!
    online_stats = {
        "interface": "logits (official 50,257-dim tied biasless lm_head)",
        "online_precision": "Native IEEE-754 FP32 (np.float32)",
        "offline_precision": "Pure-NumPy Standard IEEE-754 FP64 (zero SciPy)",
        "total_oracle_calls": int(ora.calls),
        "total_tokens_queried": int(ora.tokens_queried),
        "total_runtime_fp32_assertions": int(ora.auditor_ops),
    }
    del ora, tlo
    gc.collect()

    # Optional Interface A (`fln`) Block-1 contrast (separate oracle, deleted immediately before post-hoc eval!)
    fln_contrast_data = None
    fln_contrast_stats = None
    if run_fln_contrast:
        ora_fln = load_real_gpt2_oracle_fp32(DEFAULT_GPT2_CACHE_DIR, interface="fln", verify_manifest=False, audit_enabled=True)
        g_fln, b_fln, dp_fln, fln_diag = stage0_and_ape_fln_contrast(
            ora_fln, U, tau=float(2 ** 26), eta0=512.0, pts=3, K=8, seed=attack_seed + 556
        )
        fln_contrast_data = (g_fln, b_fln, dp_fln)
        fln_contrast_stats = {
            **fln_diag,
            "fln_runtime_fp32_assertions": int(ora_fln.auditor_ops),
            "fln_tokens_queried": int(ora_fln.tokens_queried),
        }
        del ora_fln
        gc.collect()

    # 6. STRICTLY ISOLATED POST-HOC EVALUATION (loaded ONLY after all online oracles are deleted!)
    from eval_real_gpt2_posthoc import eval_block1_posthoc, eval_block2_posthoc, eval_block3_posthoc, eval_suite_d_posthoc

    with np.load(tmp_w_path) as z_w:
        W_head_hat = z_w["W_head_hat"]
        b_head_hat = z_w["b_head_hat"]
    tmp_dir.cleanup()
    b1_eval = eval_block1_posthoc(
        W_head_hat, b_head_hat, dp_hat_logits, proj, fln_contrast=fln_contrast_data, cache_dir=DEFAULT_GPT2_CACHE_DIR
    )
    del W_head_hat, b_head_hat
    gc.collect()

    b2_eval = eval_block2_posthoc(attn_res, proj["Q_top"], cache_dir=DEFAULT_GPT2_CACHE_DIR)  # type: ignore
    b3_eval = eval_block3_posthoc(ffn_res, proj, cache_dir=DEFAULT_GPT2_CACHE_DIR)

    suite_d_eval = None
    if suite_d_raw is not None:
        suite_d_eval = eval_suite_d_posthoc(suite_d_raw, proj, cache_dir=DEFAULT_GPT2_CACHE_DIR)

    # Free heavy recovery dicts before returning JSON-serializable report
    del attn_res, ffn_res, proj, suite_d_raw
    gc.collect()

    peak_rss_mb = _assert_rss_cap(f"seed{attack_seed}.final")
    wall_s = round(time.perf_counter() - t_seed0, 2)

    # Exact Interface-B-only canonical DOF coverage (strictly zero Interface A borrowing, zero Block 3 double-count)
    total_params = 124439808
    dof_b1_head = 50257 * 768  # W_head (50,257 x 767) + b_head (50,257)
    dof_b1_ape_clean = 1023 * int(b1_eval["n_top_clean"])  # 1,023 APE in 757 clean modes
    dof_b2_all = int(b2_eval["block2_canonical_dof_all_rec"])
    dof_b2_gated = int(b2_eval["block2_canonical_dof_strict_gated_ov95_a90"])
    dof_summary = {
        "total_real_gpt2_params": total_params,
        "block1_head_dof": dof_b1_head,
        "block1_ape_top_clean_dof": dof_b1_ape_clean,
        "block2_all_rec_dof": dof_b2_all,
        "block2_strict_gated_ov95_a90_dof": dof_b2_gated,
        "combined_interface_b_all_rec_dof": dof_b1_head + dof_b1_ape_clean + dof_b2_all,
        "combined_interface_b_all_rec_frac": round((dof_b1_head + dof_b1_ape_clean + dof_b2_all) / float(total_params), 4),
        "combined_interface_b_strict_gated_dof": dof_b1_head + dof_b1_ape_clean + dof_b2_gated,
        "combined_interface_b_strict_gated_frac": round((dof_b1_head + dof_b1_ape_clean + dof_b2_gated) / float(total_params), 4),
    }

    print(f"\n  --- [Seed {attack_seed} Post-Hoc Summary | Wall={wall_s:.1f}s | Peak RSS={peak_rss_mb:.1f} MB] ---")
    print(
        f"    Block 1 (L2): W_head={b1_eval['W_head_rel']:.3e}, b_head={b1_eval['b_head_rel']:.3e}, "
        f"APE top757={b1_eval['ape_logits']['global_top_clean']:.3e} (all767={b1_eval['ape_logits']['global_all767']:.3e})",
        flush=True,
    )
    print(
        f"    Block 2 (L1+/L2): {b2_eval['H_recovered']}/144 ({b2_eval['recovered_ov_energy_frac']*100:.2f}% OV energy) | "
        f"signs={b2_eval['stage2d_signs_ok']} | OV757 rel med={b2_eval['ov_obs_rel_quantiles']['med']:.4f} "
        f"(cos med={b2_eval['ov_obs_cos_quantiles']['med']:.5f}, >=0.99={b2_eval['ov_obs_cos_pr']['>=0.99']['count']}, "
        f">=0.95={b2_eval['ov_obs_cos_pr']['>=0.95']['count']}) | "
        f"QK A_h cos med={b2_eval['A_cos_quantiles']['med']:.5f} (rel med={b2_eval['A_rel_quantiles']['med']:.4f}, "
        f">=0.95={b2_eval['A_cos_pr']['>=0.95']['count']}, >=0.90={b2_eval['A_cos_pr']['>=0.90']['count']})",
        flush=True,
    )
    print(
        f"    Block 3 (L1): M_sum top757={b3_eval['global_operators']['M_sum_rel_top_clean']:.3e}, "
        f"L_tot={b3_eval['global_operators']['L_tot_rel_top_clean']:.3e}, "
        f"L_FFN={b3_eval['global_operators']['L_FFN_rel_top_clean']:.3e} | "
        f"Natural BBP Band1(>0.95)={b3_eval['natural_bbp_outliers']['n_unique_both_gt_095']}/"
        f"{b3_eval['natural_bbp_outliers']['n_extracted']} | "
        f"Band2-Tail(>0.95)={b3_eval['natural_bbp_tail_outliers']['n_unique_both_gt_095']}/"
        f"{b3_eval['natural_bbp_tail_outliers']['n_extracted']}",
        flush=True,
    )

    return {
        "attack_seed": attack_seed,
        "wall_time_s": wall_s,
        "peak_rss_mb": round(peak_rss_mb, 1),
        "online_stats": online_stats,
        "fln_contrast_stats": fln_contrast_stats,
        "block1_diag": {"stage0": s0_diag, "stage05_ape": ape_diag},
        "block1_eval": b1_eval,
        "block2_diag": attn_diag,
        "block2_eval": b2_eval,
        "block3_diag": ffn_diag,
        "block3_eval": b3_eval,
        "dof_summary": dof_summary,
        "suite_d_eval": suite_d_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone R2: Real Pretrained `openai-community/gpt2` FP32 Partial Recovery")
    parser.add_argument("--seeds", type=int, nargs="+", default=[401, 709], help="Independent attack random seeds")
    parser.add_argument("--unseen-seed", type=int, default=None, help="Run a single unseen verifier seed (does not overwrite frozen results)")
    parser.add_argument("--no-suite-d", action="store_true", help="Skip Suite D controlled contrasts")
    parser.add_argument("--no-fln-contrast", action="store_true", help="Skip Interface A fln contrast")
    parser.add_argument("--fast", action="store_true", help="Smaller Stage 2D budgets for rapid verifier unseen check")
    parser.add_argument("--out", type=str, default=str(_HERE / "iter04_results.json"), help="Output JSON report path")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    rt_main = audit_ieee754_runtime("online_fp32_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)
    assert not rt_main["forbidden_modules_loaded"], rt_main

    print("=== [Suite 0] P1 Compliance, Provenance, Bit-Exact HF Alignment & Math Audit ===", flush=True)
    audit_summary = run_all_audits()
    print(
        f"  ALL AUDITS PASSED | SHA256 verified | 0 AST violations | "
        f"traps={audit_summary['shared_negative_traps']}+{audit_summary['local_negative_traps']} | "
        f"HF bit-exact=0.0 | RSS={audit_summary['audit_peak_rss_mb']} MB",
        flush=True,
    )

    if args.unseen_seed is not None:
        res = run_single_attack_seed(
            args.unseen_seed,
            run_fln_contrast=not args.no_fln_contrast,
            run_suite_d=not args.no_suite_d,
            fast_mode=args.fast,
        )
        print(json.dumps({"unseen_seed_result": res}, indent=2))
        return

    seed_results: List[Dict[str, object]] = []
    for idx, sd in enumerate(args.seeds):
        sr = run_single_attack_seed(
            sd,
            run_fln_contrast=(idx == 0 and not args.no_fln_contrast),
            run_suite_d=(idx == 0 and not args.no_suite_d),
            fast_mode=args.fast,
        )
        seed_results.append(sr)

    total_assertions = sum(int(s["online_stats"]["total_runtime_fp32_assertions"]) for s in seed_results)  # type: ignore
    for s in seed_results:
        if s.get("fln_contrast_stats"):
            total_assertions += int(s["fln_contrast_stats"]["fln_runtime_fp32_assertions"])  # type: ignore
    peak_rss_global = float(get_peak_rss_mb())
    assert peak_rss_global < 4096.0, f"Global Peak RSS {peak_rss_global:.1f} MB exceeded 4096 MB!"

    full_report = {
        "milestone": "iter_04_fp32_real_gpt2_partial (Track 1A Phase-2 Milestone R2)",
        "target_model": "openai-community/gpt2 (124,439,808 params; 12L, d=768, H=144, r=64, M=36,864, N_max=1024, |V|=50,257)",
        "evidence_grade": "Partial Parameter & Structural Property Recovery (L1 / L1+ / L2) — STRICTLY NOT L3 end-to-end",
        "precision_regime": "Online Native IEEE-754 FP32 / Offline Pure-NumPy Standard IEEE-754 FP64 (zero SciPy)",
        "cpu_thread_cap": 1,
        "peak_rss_mb": round(peak_rss_global, 1),
        "peak_rss_gib": round(peak_rss_global / 1024.0, 3),
        "total_wall_time_s": round(time.perf_counter() - t_global0, 2),
        "total_runtime_fp32_assertions": total_assertions,
        "audit_summary": audit_summary,
        "seed_results": seed_results,
    }
    Path(args.out).write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(
        f"\n================ MILESTONE R2 BENCHMARK COMPLETE ================\n"
        f"  Seeds: {args.seeds} | Total Assertions: {total_assertions:,} | "
        f"Peak RSS: {peak_rss_global:.1f} MB ({peak_rss_global/1024.0:.2f} GiB) | "
        f"Total Wall: {full_report['total_wall_time_s']:.1f}s\n"
        f"  Saved to: {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
