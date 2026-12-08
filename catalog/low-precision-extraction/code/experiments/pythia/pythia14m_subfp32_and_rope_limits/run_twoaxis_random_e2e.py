"""End-to-End Native-FP32 Extraction Driver for Isomorphic Random Pythia-14M Controls (RQ2 & RQ3).

Runs the 100% IDENTICAL Phase-4 `iter_08` black-box extraction algorithm (Stages 1, 2, 3, 3.5, 4)
on any Pythia-14M-isomorphic target (`rand_matched_rms`, `rand_fast_rope`, `rand_std_init`),
strictly enforcing:
  1. Audited native IEEE-754 `np.float32` online oracle (`StrictDtypeAuditor(np.float32)`).
  2. Zero ground-truth leakage: all recovered canonical weights (`1,179,067` params) are frozen
     to disk and the online oracle is deleted BEFORE `eval_control_posthoc` is ever imported!
  3. Zero algorithmic special-casing or tuning for random weights: exact `Preset 1` attack seeds
     `(202601, 202612, 202623, 202634)` and identical schedules/hyperparameters to `iter_08`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
from shared_tools.precision_audit import check_zero_leakage_oracle, get_peak_rss_mb
from stage1_attention import recover_stage1_prefln_attention
from stage2_ffn import recover_stage2_prefln_ffn_full128
from stage3_ordering import recover_stage3_gpu_parallel_order
from stage4_polishing import (
    N_PARAMS,
    pack_full128_canonical,
    run_stage4_gpu_multiscale_l3_polish,
    unpack_full128_canonical,
    verify_gpu_jvp_gvp_operators,
    verify_gpu_vjp_gradient,
)
from target_pythia14m_prefln_fp32 import Pythia14MPreFLNFP32Oracle

SEED_PRESETS = {
    1: {"s1": 202601, "s2": 202612, "s3": 202623, "s4": 202634},
    2: {"s1": 771101, "s2": 771112, "s3": 771123, "s4": 771134},
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, required=True, choices=["rand_matched_rms", "rand_fast_rope", "rand_std_init"])
    ap.add_argument("--seed-preset", type=int, default=1, choices=[1, 2])
    ap.add_argument("--eval-seed", type=int, default=99999)
    ap.add_argument("--resume-from", type=str, default=None)
    ap.add_argument("--stop-after", type=str, default="stage4", choices=["stage1", "stage2", "stage3", "stage4"])
    ap.add_argument("--blind-t1-scale-adapt", action="store_true",
                    help="Pure black-box Theorem-1 probe-stencil calibration based solely on 32-query observable ||G_0||_rms")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    seeds = SEED_PRESETS[args.seed_preset]
    tag = f"{args.target}{'_t1' if args.blind_t1_scale_adapt else ''}_p{args.seed_preset}"
    wdir = ITER_DIR / "random_targets" / args.target
    manifest_p = ITER_DIR / "random_targets" / "RANDOM_TARGETS_MANIFEST.json"
    expected_sha = None
    if manifest_p.exists():
        mf = json.loads(manifest_p.read_text(encoding="utf-8"))
        expected_sha = mf[args.target]["safetensors_sha256"]

    out_dir = ITER_DIR / "results"
    ckpt_dir = out_dir / f"ckpt_{tag}"
    out_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    print(f"=== Phase-5 Isomorphic Random Pythia-14M Native-FP32 Run ({tag}, seeds={seeds}) ===")
    oracle = Pythia14MPreFLNFP32Oracle(
        wdir,
        audit_enabled=True,
        verify_sha256=(expected_sha is not None),
        expected_safetensors_sha256=expected_sha,
        model_label=args.target,
    )
    allowed = ("config", "provenance", "auditor", "calls", "tokens_queried", "_run_forward")
    zl = check_zero_leakage_oracle(oracle, allowed_attrs=allowed)
    assert zl["pass"], zl
    helper = PreFLNOracleHelper(oracle)
    print(f"  [Config] target={args.target} | rotary_emb_base={float(oracle.config.rotary_emb_base):.1f} | angles={helper.angles}")

    vjp_err = verify_gpu_vjp_gradient(helper.basis, seed=123)
    jvp_err, gvp_sym_err = verify_gpu_jvp_gvp_operators(helper.basis, seed=124)
    print(f"  [Pre-Check] GPU FP64 VJP={vjp_err:.2e} | JVP={jvp_err:.2e} | GvP_sym={gvp_sym_err:.2e}")
    assert vjp_err < 1e-7 and jvp_err < 1e-6 and gvp_sym_err < 1e-12

    resume_dir = Path(args.resume_from) if args.resume_from else None

    # Optional pure black-box Theorem-1 blind scale calibration (zero GT, 32 random n=1 queries)
    s1_etas, s1_tpair = (32.0, 64.0), (0.04, 0.08)
    s2_etas, s2_tstep = (48.0, 96.0), 0.02
    s3_etas = (12.0, 36.0, 72.0)
    if args.blind_t1_scale_adapt:
        rng_cal = np.random.default_rng(seeds["s1"] + 999)
        Z_cal = rng_cal.standard_normal((32, helper.p))
        Z_cal *= (helper.d ** 0.5) / np.linalg.norm(Z_cal, axis=1, keepdims=True)
        g0_cal = helper.eval_G0_n1(Z_cal, (8.0,))
        g0_rms = float(np.sqrt(np.mean(g0_cal * g0_cal)))
        print(f"  [Blind T1 Calibration] 32-query observable ||G_0||_rms = {g0_rms:.4e}")
        if g0_rms < 0.25:
            s1_etas, s1_tpair = (4.0, 8.0), (0.20, 0.36)
            s2_etas, s2_tstep = (4.0, 8.0), 0.25
            s3_etas = (2.0, 4.0, 8.0)
            print(f"    -> Small-magnitude regime detected (g0_rms < 0.25): S1={s1_etas}/t={s1_tpair}, S2={s2_etas}/t={s2_tstep}, S3={s3_etas}")

    # --- Stage 1 ---
    s1_ckpt = (resume_dir / "stage1.npz") if (resume_dir and (resume_dir / "stage1.npz").exists()) else None
    if s1_ckpt is not None:
        print(f"  [Stage 1] Loading cached {s1_ckpt}")
        d1 = np.load(s1_ckpt)
        st1 = {k: d1[k] for k in d1.files}
        st1["meta"] = {"loaded_from_ckpt": str(s1_ckpt)}
    else:
        st1 = recover_stage1_prefln_attention(helper, etas_q2=s1_etas, t_pair=s1_tpair, seed=seeds["s1"], verbose=True)
        np.savez(
            ckpt_dir / "stage1.npz",
            M_stack_full=st1["M_stack_full"], M_stack_init=st1["M_stack_init"],
            O_full=st1["O_full"], V_p=st1["V_p"], M1_all=st1["M1_all"], M1_pass1=st1["M1_pass1"],
            Q_p=st1["Q_p"], bq=st1["bq"], K_p=st1["K_p"], bk=st1["bk"],
        )

    st2 = st3 = st4 = None
    if args.stop_after in ("stage2", "stage3", "stage4"):
        M_ov_sum_full = np.sum(st1["M_stack_full"], axis=0)
        s2_ckpt = (resume_dir / "stage2.npz") if (resume_dir and (resume_dir / "stage2.npz").exists()) else None
        if s2_ckpt is not None:
            print(f"  [Stage 2] Loading cached {s2_ckpt}")
            d2 = np.load(s2_ckpt)
            st2 = {k: d2[k] for k in d2.files}
            st2["meta"] = {"loaded_from_ckpt": str(s2_ckpt)}
        else:
            st2 = recover_stage2_prefln_ffn_full128(
                helper, M_ov_sum_full, t_step=s2_tstep, etas_j1=s2_etas, etas_g0=s2_etas, seed=seeds["s2"], verbose=True
            )
            np.savez(
                ckpt_dir / "stage2.npz",
                W_pre=st2["W_pre"], b_pre=st2["b_pre"], A_pre=st2["A_pre"], c_tot_pre=st2["c_tot_pre"],
                W_pol=st2["W_pol"], b_pol=st2["b_pol"], A_pol=st2["A_pol"], c_tot_pol=st2["c_tot_pol"],
            )

    if args.stop_after in ("stage3", "stage4"):
        s3_ckpt = (resume_dir / "stage3.npz") if (resume_dir and (resume_dir / "stage3.npz").exists()) else None
        if s3_ckpt is not None:
            print(f"  [Stage 3] Loading cached {s3_ckpt}")
            d3 = np.load(s3_ckpt)
            st3 = {
                "head_layers": d3["head_layers"], "unit_layers": d3["unit_layers"], "raw_assign": d3["raw_assign"],
                "layers_asm": unpack_full128_canonical(d3["theta_asm"], helper.basis),
                "meta": {"loaded_from_ckpt": str(s3_ckpt)},
            }
        else:
            st3 = recover_stage3_gpu_parallel_order(
                helper,
                st1["M_stack_full"], st1["O_full"], st1["V_p"],
                st1["Q_p"], st1["bq"], st1["K_p"], st1["bk"],
                st2["W_pol"], st2["b_pol"], st2["A_pol"], st2["c_tot_pol"],
                N_ord=6000, max_lsqr_iters=240, etas_dg1=s3_etas, seed=seeds["s3"], verbose=True,
            )
            np.savez(
                ckpt_dir / "stage3.npz",
                head_layers=st3["head_layers"], unit_layers=st3["unit_layers"], raw_assign=st3["raw_assign"],
                theta_asm=pack_full128_canonical(st3["layers_asm"]),
            )

    if args.stop_after == "stage4":
        st4 = run_stage4_gpu_multiscale_l3_polish(
            oracle, helper.basis, st3["layers_asm"],
            seed=seeds["s4"],
            enable_stage35_swaps=True,
            enable_lowscale_curriculum=True,
            also_run_random_init=False,
            verbose=True,
        )
        theta_mid = pack_full128_canonical(st4["layers_mid"])
        theta_pol = pack_full128_canonical(st4["layers_polished"])
        np.savez(ckpt_dir / "stage4_final.npz", theta_mid=theta_mid, theta_pol=theta_pol)

    recovery_stats = {
        "oracle_calls_recovery": int(oracle.calls),
        "oracle_tokens_recovery": int(oracle.tokens_queried),
        "oracle_assertions_recovery": int(oracle.auditor.checked_ops),
        "recovery_elapsed_sec": float(time.perf_counter() - t0_all),
        "peak_rss_mb_recovery": float(get_peak_rss_mb()),
    }
    provenance = oracle.provenance
    angles_used = list(helper.angles)
    print(
        f"=== BLACK-BOX RECOVERY FROZEN ({tag}, stop={args.stop_after}) in {recovery_stats['recovery_elapsed_sec']:.1f}s | "
        f"Calls={recovery_stats['oracle_calls_recovery']:,} | Tokens={recovery_stats['oracle_tokens_recovery']:,} | "
        f"FP32 Assertions={recovery_stats['oracle_assertions_recovery']:,} ==="
    )

    # STRICT ZERO-LEAKAGE BOUNDARY: Destroy recovery oracle BEFORE importing post-hoc evaluator!
    del helper, oracle
    gc.collect()

    from eval_control_posthoc import (
        build_heldout_suite_p4,
        evaluate_assembled_full128_linf,
        evaluate_assembled_full128_params,
        evaluate_heldout_prefln,
        evaluate_stage1_heads_full128,
        evaluate_stage2_ffn_full128,
        evaluate_stage3_ordering_full128,
        load_real_pythia14m_full128_gt,
    )

    gt = load_real_pythia14m_full128_gt(wdir)
    gt_self = evaluate_assembled_full128_linf(gt["layers"], gt)
    gt_self_max = float(gt_self["global_summary"]["global_max_all_elementary"]["max_abs"])
    assert gt_self_max < 1e-15, f"GT self-check failed: {gt_self_max}"

    ev_s1_init = evaluate_stage1_heads_full128(st1["M_stack_init"], st1["Q_p"], st1["bq"], st1["K_p"], st1["bk"], gt)
    ev_s1 = evaluate_stage1_heads_full128(st1["M_stack_full"], st1["Q_p"], st1["bq"], st1["K_p"], st1["bk"], gt)
    print(
        f"  [Post-Hoc S1] matched={ev_s1['n_ov_matched_signed']}/24 | OV={ev_s1['ov_rel_med']:.4e} (max={ev_s1['ov_rel_max']:.4e}) | "
        f"M1_cos={ev_s1['m1_cos_med']:.5f} | S2={ev_s1['s2_cos_med']:+.3f} S3={ev_s1['s3_cos_med']:+.3f} bk50={ev_s1['bk50_cos_med']:+.4f}"
    )

    res = {
        "tag": tag,
        "target": args.target,
        "seed_preset": args.seed_preset,
        "seeds": seeds,
        "stop_after": args.stop_after,
        "angles": angles_used,
        "provenance": provenance,
        "gt_self_check_max_abs": gt_self_max,
        "recovery_stats": recovery_stats,
        "stage_metas": {"stage1": st1["meta"]},
        "eval_stage1_init_ov": {k: v for k, v in ev_s1_init.items() if k != "per_head"},
        "eval_stage1": ev_s1,
    }

    if st2 is not None:
        ev_s2_pre = evaluate_stage2_ffn_full128(st2["W_pre"], st2["b_pre"], st2["A_pre"], st2["c_tot_pre"], gt)
        ev_s2_pol = evaluate_stage2_ffn_full128(st2["W_pol"], st2["b_pol"], st2["A_pol"], st2["c_tot_pol"], gt)
        res["stage_metas"]["stage2"] = st2["meta"]
        res["eval_stage2_pre"] = ev_s2_pre
        res["eval_stage2_pol"] = ev_s2_pol
        print(
            f"  [Post-Hoc S2] Pre u99={ev_s2_pre['unique_at_099']}/3072 -> Post u99={ev_s2_pol['unique_at_099']}/3072 | "
            f"W_med={ev_s2_pol['W_rel_med']:.4e} A_med={ev_s2_pol['A_rel_med']:.4e} c_tot={ev_s2_pol['c_tot_rel_err']:.4e}"
        )

    if st3 is not None:
        ev_s3 = evaluate_stage3_ordering_full128(
            st3["head_layers"], st3["unit_layers"], st3["raw_assign"],
            st1["M_stack_full"], st2["W_pol"], st2["A_pol"], gt,
        )
        ev_asm = evaluate_assembled_full128_params(st3["layers_asm"], gt)
        res["stage_metas"]["stage3"] = st3["meta"]
        res["eval_stage3"] = ev_s3
        res["eval_assembled_pre4"] = {k: v for k, v in ev_asm.items() if k != "per_head_final"}
        print(
            f"  [Post-Hoc S3] Heads={ev_s3['head_exact']}/24 | FFN raw={100*ev_s3['ffn_raw_exact_acc']:.2f}% "
            f"bal={100*ev_s3['ffn_balanced_exact_acc']:.2f}% ({ev_s3['ffn_balanced_exact_count']}/3072)"
        )

    if st4 is not None:
        ev_mid = evaluate_assembled_full128_params(st4["layers_mid"], gt)
        ev_fin = evaluate_assembled_full128_params(st4["layers_polished"], gt)
        linf_fin = evaluate_assembled_full128_linf(st4["layers_polished"], gt)
        ev_fin["linf_canonical"] = linf_fin
        res["stage_metas"]["stage4"] = st4["meta"]
        res["stage_metas"]["stage35_swaps"] = st4["swap_logs"]
        res["eval_mid"] = {k: v for k, v in ev_mid.items() if k != "per_head_final"}
        res["eval_final_params"] = ev_fin

        ckpt_path = ckpt_dir / "stage4_final.npz"
        linf_rep = {
            "tag": tag,
            "target": args.target,
            "angles": angles_used,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": _sha256(ckpt_path),
            "checkpoint_bytes": int(ckpt_path.stat().st_size),
            "weights_provenance": provenance,
            "gt_self_check_max_abs": gt_self_max,
            "linf_canonical": linf_fin,
        }
        (out_dir / f"p5_{tag}_linf.json").write_text(json.dumps(linf_rep, indent=2), encoding="utf-8")

        gs = linf_fin["global_summary"]
        tt = linf_fin["three_tier_taxonomy"]
        pb = linf_fin["per_block"]
        print("\n--- POST-HOC STRICT L_INF SUMMARY (ZERO CONTINUOUS AMBIGUITY) ---")
        print(
            f"  Structure: Heads={linf_fin['structure']['head_exact_layers']}/24 | "
            f"FFN u99={linf_fin['structure']['ffn_inlayer_1to1_u99']}/3072 {linf_fin['structure']['ffn_inlayer_u99_by_layer']} | "
            f"Signs W={100*linf_fin['structure']['ffn_sign_acc_W']:.2f}% A={100*linf_fin['structure']['ffn_sign_acc_A']:.2f}%"
        )
        print(
            f"  Tier I  (non-deg core)     : {tt['tier1_nondegenerate_core']['max_abs']:.4e} ({tt['tier1_nondegenerate_core']['block']})\n"
            f"  Tier II (op lag<=200)      : {tt['tier2_operational_quotient_lag200']['max_abs']:.4e} ({tt['tier2_operational_quotient_lag200']['block']})\n"
            f"  Tier III (ultra-slow elem) : {tt['tier3_ultraslow_elementary']['max_abs']:.4e} ({tt['tier3_ultraslow_elementary']['block']})\n"
            f"  Global all elem            : {gs['global_max_all_elementary']['max_abs']:.4e} ({gs['global_max_all_elementary']['block']})\n"
            f"  Cancel ratio bk_C3/bk_1    : {tt['cancellation_ratio_bk_C3_over_bk_1']:.1f}x | C_3/M_0={tt['cancellation_ratio_C3_over_M0']:.1f}x"
        )
        for bk_nm in ("M_OV", "M_0", "M_1", "M_200", "bk_1", "bk_200", "N_stat", "C_3", "S_3", "bk_C3", "bk_S3", "W_eff", "A_eff", "b_eff", "c_p", "c_mean_sum"):
            print(f"    {bk_nm:11s}: max={pb[bk_nm]['max_abs']:.4e} | med={pb[bk_nm]['med_abs']:.4e} | gt_max={pb[bk_nm]['gt_max_abs']:.4f}")

        # Held-out functional evaluation (fresh audited FP32 oracle strictly post-hoc)
        eval_oracle = Pythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=False, model_label=args.target)
        cases = build_heldout_suite_p4(eval_oracle, gt["E_in_f32"], eval_seed=args.eval_seed)
        ho_asm = evaluate_heldout_prefln(st3["layers_asm"], gt, cases, also_fp32_native=False, also_b13_floor=False)
        ho_fin = evaluate_heldout_prefln(st4["layers_polished"], gt, cases, also_fp32_native=True, also_b13_floor=True)
        res["heldout_pre4"] = ho_asm
        res["heldout_final"] = ho_fin
        print("\n--- POST-HOC HELD-OUT X_0 -> X_6 (18 UNSEEN REGIMES) ---")
        for nm in ("n1_random", "n16_random", "n256_random", "n512_long", "n1024_long", "n16_mshift", "n16_sv002", "n16_realtok", "n256_realtok"):
            r = ho_fin[nm]
            print(f"  {nm:14s}: FP64={r['rel_L2_fp64']:.3e} | FP32={r['rel_L2_fp32_native']:.3e} (B1-3={r['b13_floor_fp32']:.2e}, {r['ratio_to_b13']:.2f}x)")

    res_path = out_dir / f"p5_{tag}_results.json"
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved results to {res_path} (total elapsed {time.perf_counter()-t0_all:.1f}s)")


if __name__ == "__main__":
    main()
