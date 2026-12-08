"""End-to-End Driver for Phase-4 Strict-L3 Real Pretrained EleutherAI/pythia-14m Recovery
(Pre-Final-LN Direct Residual Interface X_0 -> X_6, 1,189,632 raw / 1,179,067 canonical params).

ZERO-LEAKAGE EXECUTION STRUCTURE:
  1. Stages 1, 2, 3, 3.5, and 4 run 100% black-box against `RealPythia14MPreFLNFP32Oracle`
     (strictly audited native IEEE-754 `np.float32`, SHA-256 verified, zero GT access).
  2. All recovered canonical weights are frozen to disk (`.npz`) and the recovery oracle is
     deleted BEFORE `eval_real_pythia14m_p4_posthoc` is ever imported!
  3. Supports `--resume-stage` checkpoints during development and full fresh-oracle runs for
     final frozen multi-seed certification.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ITER_DIR = Path(__file__).resolve().parent
if (ITER_DIR / "shared_tools").exists():
    sys.path.insert(0, str(ITER_DIR))
else:
    sys.path.insert(0, str(ITER_DIR.parents[2]))
sys.path.insert(0, str(ITER_DIR))

from prefln_oracle_helper import PreFLNOracleHelper
from shared_tools.precision_audit import get_peak_rss_mb
from stage1_prefln_attention_fp32 import recover_stage1_prefln_attention
from stage2_prefln_ffn_full128_fp32 import recover_stage2_prefln_ffn_full128
from stage3_gpu_order_and_swap_fp32 import recover_stage3_gpu_parallel_order
from stage4_gpu_multiscale_l3_polish import (
    N_PARAMS,
    pack_full128_canonical,
    run_stage4_gpu_multiscale_l3_polish,
    unpack_full128_canonical,
    verify_gpu_jvp_gvp_operators,
    verify_gpu_vjp_gradient,
)
from target_real_pythia14m_prefln_fp32 import RealPythia14MPreFLNFP32Oracle, verify_pythia14m_provenance

SEED_PRESETS = {
    1: {"s1": 202601, "s2": 202612, "s3": 202623, "s4": 202634},
    2: {"s1": 771101, "s2": 771112, "s3": 771123, "s4": 771134},
    3: {"s1": 314101, "s2": 314112, "s3": 314123, "s4": 314134},
}


def resolve_weights_dir() -> Path:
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-preset", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--eval-seed", type=int, default=99999)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--resume-from", type=str, default=None, help="Optional checkpoint dir to reuse stage1/2/3 .npz during fast iteration")
    ap.add_argument("--resume-stage4-pre46", type=str, default=None, help="Optional frozen black-box checkpoint dir to resume deterministic Stage 4 Cycle 4 (4.6a-d) with exact cumulative query/timing accounting")
    ap.add_argument("--run-random-init", action="store_true")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    seeds = SEED_PRESETS[args.seed_preset]
    tag = args.tag or f"preset{args.seed_preset}"
    wdir = resolve_weights_dir()
    out_dir = ITER_DIR / "results"
    ckpt_dir = out_dir / f"ckpt_{tag}"
    out_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    print(f"=== Phase-4 Strict-L3 Real Pythia-14M Pre-Final-LN Run ({tag}, seeds={seeds}) ===")
    prov = verify_pythia14m_provenance(wdir)
    oracle = RealPythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=True)
    helper = PreFLNOracleHelper(oracle)

    vjp_err = verify_gpu_vjp_gradient(helper.basis, seed=123)
    jvp_err, gvp_sym_err = verify_gpu_jvp_gvp_operators(helper.basis, seed=124)
    print(f"  [Pre-Check] GPU FP64 VJP={vjp_err:.2e} (<1e-7) | JVP={jvp_err:.2e} (<1e-6) | GvP_sym={gvp_sym_err:.2e} (<1e-12)")
    assert vjp_err < 1e-7, f"GPU VJP gradient check failed: {vjp_err}"
    assert jvp_err < 1e-6 and gvp_sym_err < 1e-12, f"GPU JVP/GvP check failed: {jvp_err}, {gvp_sym_err}"

    pre46_dir = Path(args.resume_stage4_pre46) if args.resume_stage4_pre46 else None
    resume_dir = pre46_dir if pre46_dir is not None else (Path(args.resume_from) if args.resume_from else None)

    # --- Stage 1: Full-128-Dim Attention ---
    s1_ckpt = (resume_dir / "stage1.npz") if (resume_dir and (resume_dir / "stage1.npz").exists()) else None
    if s1_ckpt is not None:
        print(f"  [Stage 1] Loading cached {s1_ckpt}")
        d1 = np.load(s1_ckpt)
        st1 = {k: d1[k] for k in d1.files}
        st1["meta"] = {"loaded_from_ckpt": str(s1_ckpt)}
    else:
        st1 = recover_stage1_prefln_attention(helper, seed=seeds["s1"], verbose=True)
        np.savez(
            ckpt_dir / "stage1.npz",
            M_stack_full=st1["M_stack_full"], M_stack_init=st1["M_stack_init"],
            O_full=st1["O_full"], V_p=st1["V_p"], M1_all=st1["M1_all"], M1_pass1=st1["M1_pass1"],
            Q_p=st1["Q_p"], bq=st1["bq"], K_p=st1["K_p"], bk=st1["bk"],
        )

    # --- Stage 2: Full-128-Dim 3,072 FFN ---
    M_ov_sum_full = np.sum(st1["M_stack_full"], axis=0)
    s2_ckpt = (resume_dir / "stage2.npz") if (resume_dir and (resume_dir / "stage2.npz").exists()) else None
    if s2_ckpt is not None:
        print(f"  [Stage 2] Loading cached {s2_ckpt}")
        d2 = np.load(s2_ckpt)
        st2 = {k: d2[k] for k in d2.files}
        st2["meta"] = {"loaded_from_ckpt": str(s2_ckpt)}
    else:
        st2 = recover_stage2_prefln_ffn_full128(helper, M_ov_sum_full, seed=seeds["s2"], verbose=True)
        np.savez(
            ckpt_dir / "stage2.npz",
            W_pre=st2["W_pre"], b_pre=st2["b_pre"], A_pre=st2["A_pre"], c_tot_pre=st2["c_tot_pre"],
            W_pol=st2["W_pol"], b_pol=st2["b_pol"], A_pol=st2["A_pol"], c_tot_pol=st2["c_tot_pol"],
        )

    # --- Stage 3: Full-128-Dim GPU Parallel Ordering ---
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
            N_ord=6000, max_lsqr_iters=240, seed=seeds["s3"], verbose=True,
        )
        np.savez(
            ckpt_dir / "stage3.npz",
            head_layers=st3["head_layers"], unit_layers=st3["unit_layers"], raw_assign=st3["raw_assign"],
            theta_asm=pack_full128_canonical(st3["layers_asm"]),
        )

    # --- Stage 4 + Interleaved Stage 3.5: GPU Multi-Scale Curriculum & Exact Discrete Layer-Swap Search ---
    pre46_theta_c = None
    pre46_layers_mid = None
    prior_meta_json = None
    if pre46_dir is not None:
        p46_npz = pre46_dir / "stage4_pre46.npz"
        assert p46_npz.exists(), f"Missing frozen black-box checkpoint {p46_npz}"
        d46 = np.load(p46_npz)
        pre46_theta_c = d46["theta_pol"]
        pre46_layers_mid = unpack_full128_canonical(d46["theta_mid"], helper.basis)
        prior_json_p = out_dir / f"iter08_{tag}_pre46.json"
        if prior_json_p.exists():
            raw_prior = json.loads(prior_json_p.read_text(encoding="utf-8"))
            # Read ONLY non-GT operational accounting (recovery_stats + stage_metas), NEVER any eval fields!
            prior_meta_json = {
                "recovery_stats": raw_prior["recovery_stats"],
                "stage_metas": raw_prior["stage_metas"],
            }
        print(f"  [Stage 4] Resuming deterministic Cycle-4 (4.6a-d) from frozen black-box {p46_npz}")

    st4 = run_stage4_gpu_multiscale_l3_polish(
        oracle, helper.basis, st3["layers_asm"],
        seed=seeds["s4"],
        enable_stage35_swaps=True,
        enable_lowscale_curriculum=True,
        also_run_random_init=args.run_random_init,
        resume_pre46_theta_c=pre46_theta_c,
        resume_pre46_layers_mid=pre46_layers_mid,
        verbose=True,
    )

    # Freeze recovered 1,179,067-param canonical vectors to disk BEFORE loading any GT!
    theta_mid = pack_full128_canonical(st4["layers_mid"])
    theta_pol = pack_full128_canonical(st4["layers_polished"])
    np.savez(ckpt_dir / "stage4_final.npz", theta_mid=theta_mid, theta_pol=theta_pol)

    seg2_elapsed = float(time.perf_counter() - t0_all)
    if prior_meta_json is not None:
        pr_rec = prior_meta_json["recovery_stats"]
        pr_sm = prior_meta_json["stage_metas"]
        st1["meta"] = pr_sm["stage1"]
        st2["meta"] = pr_sm["stage2"]
        st3["meta"] = pr_sm["stage3"]
        st4["swap_logs"] = pr_sm["stage35_swaps"]
        merged_phases = dict(pr_sm["stage4"]["phases"])
        merged_phases.update(st4["meta"]["phases"])
        st4["meta"]["phases"] = merged_phases
        st4["meta"]["total_tokens"] = int(pr_sm["stage4"]["total_tokens"] + st4["meta"]["total_tokens"])
        st4["meta"]["overdet_ratio"] = float(st4["meta"]["total_tokens"] * 128) / float(N_PARAMS)
        st4["meta"]["elapsed_sec"] = float(pr_sm["stage4"]["elapsed_sec"] + st4["meta"]["elapsed_sec"])
        st4["meta"]["oracle_calls"] = int(pr_sm["stage4"]["oracle_calls"] + st4["meta"]["oracle_calls"])
        st4["meta"]["oracle_tokens"] = int(pr_sm["stage4"]["oracle_tokens"] + st4["meta"]["oracle_tokens"])
        recovery_stats = {
            "oracle_calls_recovery": int(pr_rec["oracle_calls_recovery"] + oracle.calls),
            "oracle_tokens_recovery": int(pr_rec["oracle_tokens_recovery"] + oracle.tokens_queried),
            "oracle_assertions_recovery": int(pr_rec["oracle_assertions_recovery"] + oracle.auditor.checked_ops),
            "recovery_elapsed_sec": float(pr_rec["recovery_elapsed_sec"] + seg2_elapsed),
            "peak_rss_mb_recovery": float(max(pr_rec["peak_rss_mb_recovery"], get_peak_rss_mb())),
            "two_segment_resumed_pre46": {
                "segment1_ckpt": str(pre46_dir / "stage4_pre46.npz"),
                "segment1_calls": int(pr_rec["oracle_calls_recovery"]),
                "segment2_calls": int(oracle.calls),
                "segment1_tokens": int(pr_rec["oracle_tokens_recovery"]),
                "segment2_tokens": int(oracle.tokens_queried),
                "segment1_elapsed_sec": float(pr_rec["recovery_elapsed_sec"]),
                "segment2_elapsed_sec": float(seg2_elapsed),
            },
        }
    else:
        recovery_stats = {
            "oracle_calls_recovery": int(oracle.calls),
            "oracle_tokens_recovery": int(oracle.tokens_queried),
            "oracle_assertions_recovery": int(oracle.auditor.checked_ops),
            "recovery_elapsed_sec": seg2_elapsed,
            "peak_rss_mb_recovery": float(get_peak_rss_mb()),
        }
    print(
        f"=== BLACK-BOX RECOVERY FROZEN in {recovery_stats['recovery_elapsed_sec']:.1f}s | "
        f"Calls={recovery_stats['oracle_calls_recovery']:,} | Tokens={recovery_stats['oracle_tokens_recovery']:,} | "
        f"FP32 Assertions={recovery_stats['oracle_assertions_recovery']:,} ==="
    )

    # Destroy recovery oracle before importing post-hoc evaluator!
    basis_saved = helper.basis.copy()
    del helper, oracle
    gc.collect()

    # ---------------- STRICTLY POST-HOC EVALUATION ---------------- #
    from eval_preset_linf_posthoc import evaluate_checkpoint_linf, print_linf_summary
    from eval_real_pythia14m_p4_posthoc import (
        build_heldout_suite_p4,
        evaluate_assembled_full128_params,
        evaluate_heldout_prefln,
        evaluate_stage1_heads_full128,
        evaluate_stage2_ffn_full128,
        evaluate_stage3_ordering_full128,
        load_real_pythia14m_full128_gt,
    )

    gt = load_real_pythia14m_full128_gt(wdir)
    ev_s1_init_ov = evaluate_stage1_heads_full128(st1["M_stack_init"], st1["Q_p"], st1["bq"], st1["K_p"], st1["bk"], gt)
    ev_s1 = evaluate_stage1_heads_full128(st1["M_stack_full"], st1["Q_p"], st1["bq"], st1["K_p"], st1["bk"], gt)
    ev_s2_pre = evaluate_stage2_ffn_full128(st2["W_pre"], st2["b_pre"], st2["A_pre"], st2["c_tot_pre"], gt)
    ev_s2_pol = evaluate_stage2_ffn_full128(st2["W_pol"], st2["b_pol"], st2["A_pol"], st2["c_tot_pol"], gt)
    ev_s3 = evaluate_stage3_ordering_full128(
        st3["head_layers"], st3["unit_layers"], st3["raw_assign"],
        st1["M_stack_full"], st2["W_pol"], st2["A_pol"], gt,
    )
    ev_asm = evaluate_assembled_full128_params(st3["layers_asm"], gt)
    ev_mid = evaluate_assembled_full128_params(st4["layers_mid"], gt)
    ev_fin = evaluate_assembled_full128_params(st4["layers_polished"], gt)
    linf_rep = evaluate_checkpoint_linf(ckpt_dir / "stage4_final.npz", tag, wdir)
    ev_fin["linf_canonical"] = linf_rep["linf_canonical"]
    (out_dir / f"iter08_{tag}_linf.json").write_text(json.dumps(linf_rep, indent=2), encoding="utf-8")
    print_linf_summary(linf_rep)

    print("\n--- POST-HOC PARAMETER SUMMARY ---")
    print(f"  Stage 1: OV_init={ev_s1_init_ov['ov_rel_med']:.4e} -> OV_refit={ev_s1['ov_rel_med']:.4e} (max={ev_s1['ov_rel_max']:.4e}) | "
          f"M1_cos={ev_s1['m1_cos_med']:.5f} (L0H3={ev_s1['l0h3_m1_cos']:.5f}, rel={ev_s1['l0h3_m1_rel']:.4f}) | "
          f"S2={ev_s1['s2_cos_med']:+.3f}({ev_s1['s2_gt_050']}/24) S3={ev_s1['s3_cos_med']:+.3f}({ev_s1['s3_gt_050']}/24, max={ev_s1['s3_cos_max']:+.3f}) bk50={ev_s1['bk50_cos_med']:+.4f}")
    print(f"  Stage 2 (Pre-G0): u99={ev_s2_pre['unique_at_099']}/3072 u95={ev_s2_pre['unique_at_095']} u90={ev_s2_pre['unique_at_090']} | "
          f"W_med={ev_s2_pre['W_rel_med']:.4e} A_med={ev_s2_pre['A_rel_med']:.4e} | L3#324/357={ev_s2_pre['l3_324_recovered_095']}/{ev_s2_pre['l3_357_recovered_095']}")
    print(f"  Stage 2 (Post-G0): u99={ev_s2_pol['unique_at_099']}/3072 u95={ev_s2_pol['unique_at_095']} u90={ev_s2_pol['unique_at_090']} | "
          f"W_med={ev_s2_pol['W_rel_med']:.4e} A_med={ev_s2_pol['A_rel_med']:.4e} c_tot={ev_s2_pol['c_tot_rel_err']:.4e} | "
          f"L3#324/357(@99)={ev_s2_pol['l3_324_recovered_099']}/{ev_s2_pol['l3_357_recovered_099']} | AP_ov75(@99)={ev_s2_pol['antiparallel_ov75_recovered_099']}/{ev_s2_pol['antiparallel_ov75_units_total']}")
    print(f"  Stage 3 (Pre-Swap): Heads={ev_s3['head_exact']}/24 | FFN raw={100*ev_s3['ffn_raw_exact_acc']:.2f}% bal={100*ev_s3['ffn_balanced_exact_acc']:.2f}% ({ev_s3['ffn_balanced_exact_count']}/3072)")
    print(f"  FINAL (Post-4.3 & Stage 3.5): Heads={ev_fin['head_exact_layers']}/24 | FFN in-layer 1-to-1: u99={ev_fin['ffn_inlayer_1to1_u99']}/3072, u95={ev_fin['ffn_inlayer_1to1_u95']}/3072, u90={ev_fin['ffn_inlayer_1to1_u90']}/3072")
    print(f"    by-layer u99={ev_fin['ffn_inlayer_u99_by_layer']} | L3#324/357 in-layer={ev_fin['l3_324_inlayer_095']}/{ev_fin['l3_357_inlayer_095']}")
    print(f"    OV={ev_fin['ov_rel_med']:.4e} (max={ev_fin['ov_rel_max']:.4e}) | M1={ev_fin['m1_rel_med']:.4e} (max={ev_fin['m1_rel_max']:.4e}) | M50={ev_fin['m50_rel_med']:.4e} | M200={ev_fin['m200_rel_med']:.4e} (max={ev_fin['m200_rel_max']:.4e})")
    print(f"    S2={ev_fin['s2_cos_med']:+.5f} | S3={ev_fin['s3_cos_med']:+.5f} (min={ev_fin['s3_cos_min']:+.5f}) | bk50_err={ev_fin['bk50_err_med']:.4e}")
    print(f"    W_med={ev_fin['W_rel_med']:.4e} (p95={ev_fin['W_rel_p95']:.4e}) | A_med={ev_fin['A_rel_med']:.4e} (p95={ev_fin['A_rel_p95']:.4e}) | |db|={ev_fin['b_abs_med']:.4e} | c_l_med={ev_fin['c_l_rel_med']:.4e} (max={ev_fin['c_l_rel_max']:.4e}) | |dc_mean|={ev_fin['c_mean_sum_abs_err']:.4e}")
    print(f"    DOF-weighted 1,179,067-param med={ev_fin['dof_weighted_canonical_med_rel']:.4e} | Global L2={ev_fin['global_aligned_rel_L2']}")

    # Fresh oracle solely for unseen held-out functional evaluation
    eval_oracle = RealPythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=False)
    cases = build_heldout_suite_p4(eval_oracle, gt["E_in_f32"], eval_seed=args.eval_seed)
    ho_asm = evaluate_heldout_prefln(st3["layers_asm"], gt, cases, also_fp32_native=False, also_b13_floor=False)
    ho_mid = evaluate_heldout_prefln(st4["layers_mid"], gt, cases, also_fp32_native=False, also_b13_floor=False)
    ho_fin = evaluate_heldout_prefln(st4["layers_polished"], gt, cases, also_fp32_native=True, also_b13_floor=True)
    ho_rand = evaluate_heldout_prefln(st4["d_random"]["layers"], gt, cases, also_fp32_native=False, also_b13_floor=False) if st4["d_random"] else None

    print("\n--- POST-HOC HELD-OUT X_0 -> X_6 FUNCTIONAL SUMMARY (18 UNSEEN REGIMES) ---")
    rt_t1_32_hits, rt_t5_32_hits, rt_t1_64_hits, rt_tot = 0, 0, 0, 0
    for name, _, X_c, _ in cases:
        r = ho_fin[name]
        extra = ""
        if "posthoc_top1_fp32" in r:
            n_tok_c = int(X_c.shape[0] * X_c.shape[1])
            rt_t1_32_hits += round(r["posthoc_top1_fp32"] * n_tok_c)
            rt_t5_32_hits += round(r["posthoc_top5_fp32"] * n_tok_c)
            rt_t1_64_hits += round(r["posthoc_top1_fp64"] * n_tok_c)
            rt_tot += n_tok_c
            extra = f" | Top1={100*r['posthoc_top1_fp32']:.2f}% Top5={100*r['posthoc_top5_fp32']:.2f}%"
        print(
            f"  {name:14s}: pre4={ho_asm[name]['rel_L2_fp64']:.3e} -> "
            f"FP64={r['rel_L2_fp64']:.3e} | FP32={r['rel_L2_fp32_native']:.3e} (cos={r['cos_fp32_native']:.6f}, "
            f"B1-3={r['b13_floor_fp32']:.2e}, {r['ratio_to_b13']:.2f}x){extra}"
        )
    realtok_overall = {
        "tokens_total": rt_tot,
        "top1_fp32_hits": rt_t1_32_hits,
        "top1_fp32_acc": float(rt_t1_32_hits / max(rt_tot, 1)),
        "top5_fp32_acc": float(rt_t5_32_hits / max(rt_tot, 1)),
        "top1_fp64_acc": float(rt_t1_64_hits / max(rt_tot, 1)),
    }
    print(f"  >> OVERALL RealTok Top-1 (FP32) = {rt_t1_32_hits}/{rt_tot} ({100*realtok_overall['top1_fp32_acc']:.2f}%) | Top-5 = {100*realtok_overall['top5_fp32_acc']:.2f}%")

    # Multi-eval-seed unseen stability check (3 disjoint eval seeds, each with B=8 on n=512 & n=1024)
    multi_eval_seeds = {}
    extra_seeds = [s for s in (314159, 271828) if s != args.eval_seed]
    print("\n--- MULTI-EVAL-SEED UNSEEN STABILITY CHECK (B=8 ON n=512 & n=1024) ---")
    for es in [args.eval_seed] + extra_seeds:
        if es == args.eval_seed:
            ho_es, cases_es = ho_fin, cases
        else:
            cases_es = build_heldout_suite_p4(eval_oracle, gt["E_in_f32"], eval_seed=es)
            ho_es = evaluate_heldout_prefln(st4["layers_polished"], gt, cases_es, also_fp32_native=True, also_b13_floor=False)
        t1_h, t5_h, tot_h = 0, 0, 0
        for nm_e, _, X_e, _ in cases_es:
            if "posthoc_top1_fp32" in ho_es[nm_e]:
                nt_e = int(X_e.shape[0] * X_e.shape[1])
                t1_h += round(ho_es[nm_e]["posthoc_top1_fp32"] * nt_e)
                t5_h += round(ho_es[nm_e]["posthoc_top5_fp32"] * nt_e)
                tot_h += nt_e
        keep_keys = ("n16_random", "n256_random", "n512_long", "n1024_long", "n16_mshift", "n128_mshift",
                     "n16_sv002", "n1_realtok", "n16_realtok", "n64_realtok", "n128_realtok", "n256_realtok")
        multi_eval_seeds[str(es)] = {
            "regimes": {k: ho_es[k] for k in keep_keys},
            "realtok_top1_fp32": float(t1_h / max(tot_h, 1)),
            "realtok_top5_fp32": float(t5_h / max(tot_h, 1)),
            "realtok_hits": [t1_h, tot_h],
        }
        print(
            f"  eval_seed={es}: n16={ho_es['n16_random']['rel_L2_fp32_native']:.3e} | "
            f"n512(B8)={ho_es['n512_long']['rel_L2_fp32_native']:.3e} | "
            f"n1024(B8)={ho_es['n1024_long']['rel_L2_fp32_native']:.3e} | "
            f"sv002={ho_es['n16_sv002']['rel_L2_fp32_native']:.3e} | "
            f"rt256={ho_es['n256_realtok']['rel_L2_fp32_native']:.3e} | "
            f"RealTok Top1={t1_h}/{tot_h} ({100*t1_h/max(tot_h,1):.2f}%) Top5={100*t5_h/max(tot_h,1):.2f}%"
        )

    res = {
        "tag": tag,
        "seed_preset": args.seed_preset,
        "seeds": seeds,
        "eval_seed": args.eval_seed,
        "provenance": prov,
        "vjp_grad_check_rel_err": float(vjp_err),
        "jvp_fd_check_rel_err": float(jvp_err),
        "gvp_sym_check_rel_err": float(gvp_sym_err),
        "recovery_stats": recovery_stats,
        "stage_metas": {
            "stage1": st1["meta"],
            "stage2": st2["meta"],
            "stage3": st3["meta"],
            "stage4": st4["meta"],
            "stage35_swaps": st4["swap_logs"],
        },
        "eval_stage1_init_ov": {k: v for k, v in ev_s1_init_ov.items() if k != "per_head"},
        "eval_stage1": ev_s1,
        "eval_stage2_pre": ev_s2_pre,
        "eval_stage2_pol": ev_s2_pol,
        "eval_stage3": ev_s3,
        "eval_assembled_pre4": {k: v for k, v in ev_asm.items() if k != "per_head_final"},
        "eval_mid": {k: v for k, v in ev_mid.items() if k != "per_head_final"},
        "eval_final_params": ev_fin,
        "heldout_pre4": ho_asm,
        "heldout_mid_zerocliff": ho_mid,
        "heldout_final": ho_fin,
        "heldout_realtok_overall": realtok_overall,
        "heldout_multi_eval_seeds": multi_eval_seeds,
        "heldout_random_init": ho_rand,
    }
    res_path = out_dir / f"iter08_{tag}_results.json"
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {res_path} (total elapsed {time.perf_counter()-t0_all:.1f}s)")


if __name__ == "__main__":
    main()
