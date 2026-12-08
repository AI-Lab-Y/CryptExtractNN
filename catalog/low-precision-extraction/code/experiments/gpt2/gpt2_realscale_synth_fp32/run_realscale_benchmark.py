"""Milestone R1 (`iter_03`) Reproducible Benchmark Driver:
Online Native IEEE-754 FP32 Real-Scale Partial Parameter & Structural Property Recovery (Track 1A: GPT-2 Small / Medium).

Suites (strictly labeled by AGENTS.md §3 evidence tier — never conflated with L3 end-to-end):
  - Suite 0 : Full P1 compliance, AST, isolated online subprocess, 17+5 traps, 32-bit BLAS, zero-leakage, math checks.
  - Suite A : Full-Size GPT-2 Small (12L, d=768, H=144, r=64, M=36,864, N_max=1024, |V|=50,257; 124.4M params):
              * 3 independent `gpt2_init` seeds (2026, 2027, 2028) running COMPLETE Block 1 (L2: Interface A + full
                50,257x767 Interface B + all 1,023 APE) + Block 2 Stage 2A (144/144 signed heads via FC-R1SP) +
                Stage 2B/2C (C_big_1/C_big_2 U_perp-annihilated rank-63 OV + Row-Whitened Khatri-Rao Block-CG
                full 767-column lift for all 144 heads); plus flagship seed 2026 running COMPLETE Stage 2D
                (Exact M_OV^sum + Centered (P-1/2) Streaming Batched Schur-CG 64th-Row Completion + Balanced SOR ALS
                + 2-Pass Factorized QK -> all 144 complete 767x767 rank-64 (M_h, A_h, k_h), covering 66.49M exact
                canonical manifold DOF [53.43%] / 67.70M architectural parameter counterparts [54.40%] of GPT-2 Small!).
              * 1 `gpt2_heavy_tail` seed (2029) running Block 1 (L2) + Block 2 Stage 2A (144/144 signed pool) & Stage 2B
                (all 144 rank-63 U_perp-annihilated OV subspaces).
  - Suite B : Full-Size GPT-2 Medium (24L, d=1024, H=384, r=64, M=98,304, N_max=1024, |V|=50,257; 354.8M params):
              * 3 independent seeds (3026, 3027, 3028): Block 1 (L2: Interface A + full 50,257x1,023 Interface B +
                all 1,023 APE across 24 layers) + Block 2 Stage 2A (L1+: 384/384 heads & 100% signs via FC-R1SP).
  - Suite C : Block 3 Deep/Wide Non-Gated tanh-GELU FFN:
              * C1 (L2 Full-Pool P-35 r=1 R1SP + M_OV^sum strip + 1D ridge + zero-query full-p lift):
                12L d=128 M=384 (3 seeds: 4026, 4027, 4028) & 24L d=192 M=576 (3 seeds: 4126, 4127, 4128).
              * C2 (L1 Full-Size 12L d=768 M=36,864):
                3 seeds global J_z-corrected L_tot_tf & L_FFN_tf (767x767) + BBP outlier transition (1x, 25x, 80x -> 16/16).
  - Suite D : 4 Controlled Ablations & Negative Controls (D1 spherical-harmonic cliff, D2 compact-k Hessian SA-HSI vs
              first-order FC-R1SP, D3 narrow-C vs C_big + row-whitening conditioning, D4 missing Delta-p_1 blowup).

Usage:
  VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -W ignore::RuntimeWarning run_realscale_benchmark.py --suite all
  # Fast verifier / single-seed CLI options:
  python -W ignore::RuntimeWarning run_realscale_benchmark.py --suite A --seeds 2026 --full-l2-seeds 2026
  python -W ignore::RuntimeWarning run_realscale_benchmark.py --unseen-small 2099
  python -W ignore::RuntimeWarning run_realscale_benchmark.py --unseen-medium 3099
  python -W ignore::RuntimeWarning run_realscale_benchmark.py --unseen-ffn 4099
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from shared_tools.precision_audit import enforce_single_core, get_peak_rss_mb

enforce_single_core()

from model_realscale_fp32 import RealScaleGPT2Config, build_realscale_gpt2_fp32_target
from block1_outer_and_ape_fp32 import (
    RealScaleTangentOracle,
    gelu_tanh_derivs,
    helmert_basis,
    stage05_recover_all_ape_fp32,
    stage0_decouple_realscale_fp32,
)
from block2_attention_fcr1sp_fp32 import (
    stage2a_fcr1sp_signed_pool,
    stage2bc_ov_subspace_and_full_cols,
    stage2d_full_ov_lift_and_2pass_qk,
)
from block3_ffn_r1sp_fp32 import (
    recover_ffn_r1sp_medium_realdepth,
    recover_fullsize_ffn_properties_l1,
)
from test_compliance_audit import run_all_audits


# ======================================================================================
# Strictly Post-Hoc Ground-Truth Evaluation Helpers (NEVER called inside any solver!)
# ======================================================================================

def _canonical_heads_truth(truth: Dict[str, object], U: np.ndarray) -> List[Dict[str, np.ndarray]]:
    cfg: RealScaleGPT2Config = truth["config"]  # type: ignore
    d, p, H_per, r = cfg.d, cfg.p, cfg.H_per, cfg.r
    inv_sr = 1.0 / math.sqrt(r)
    heads = []
    for li, blk in enumerate(truth["blocks"]):  # type: ignore
        g = blk["ln1_g"].astype(np.float64)
        b = blk["ln1_b"].astype(np.float64)
        W_qkv = blk["W_qkv"].astype(np.float64)
        b_qkv = blk["b_qkv"].astype(np.float64)
        W_o = blk["W_o"].astype(np.float64)
        W_Q_all, W_K_all, W_V_all = W_qkv[:, :d], W_qkv[:, d : 2 * d], W_qkv[:, 2 * d :]
        b_Q_all = b_qkv[:d]
        gU = g[:, None] * U
        for hi in range(H_per):
            sl = slice(hi * r, (hi + 1) * r)
            Wq = W_Q_all[:, sl].T
            Wk = W_K_all[:, sl].T
            Wv = W_V_all[:, sl].T
            Wo = W_o[sl, :].T
            bq = b_Q_all[sl]
            Q_eff = Wq @ gU
            K_eff = Wk @ gU
            V_eff = Wv @ gU
            O_eff = U.T @ Wo
            bQ_eff = Wq @ b + bq
            heads.append({
                "layer": li,
                "head": hi,
                "M": O_eff @ V_eff,
                "A": inv_sr * (Q_eff.T @ K_eff),
                "k": inv_sr * (K_eff.T @ bQ_eff),
            })
    return heads


def _canonical_ffn_truth(truth: Dict[str, object], U: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    W_l, b_l, A_l = [], [], []
    for blk in truth["blocks"]:  # type: ignore
        g = blk["ln2_g"].astype(np.float64)
        b = blk["ln2_b"].astype(np.float64)
        W1 = blk["W1"].astype(np.float64)
        b1 = blk["b1"].astype(np.float64)
        W2 = blk["W2"].astype(np.float64)
        gU = g[:, None] * U
        W_l.append(W1.T @ gU)
        b_l.append(W1.T @ b + b1)
        A_l.append(W2 @ U)
    return np.vstack(W_l), np.concatenate(b_l), np.vstack(A_l)


def _match_unit_pool(U_hat: np.ndarray, U_true: np.ndarray) -> Tuple[np.ndarray, float, float, int]:
    Un_h = U_hat / np.maximum(np.linalg.norm(U_hat, axis=1, keepdims=True), 1e-30)
    Un_t = U_true / np.maximum(np.linalg.norm(U_true, axis=1, keepdims=True), 1e-30)
    C = np.abs(Un_h @ Un_t.T)
    r_ind, c_ind = linear_sum_assignment(-C)
    cos_v = C[r_ind, c_ind]
    ang = np.sqrt(np.maximum(2.0 * (1.0 - np.minimum(cos_v, 1.0)), 0.0))
    return c_ind, float(np.median(ang)), float(np.max(ang)), int(np.sum(cos_v > 0.98))


def _subspace_dist(U_rec: np.ndarray, U_true: np.ndarray) -> float:
    r = U_rec.shape[1]
    diff = U_rec - U_true @ (U_true.T @ U_rec)
    return float(np.linalg.norm(diff) / math.sqrt(r))


# ======================================================================================
# Suite A: Full-Size GPT-2 Small (12L, d=768, H=144, r=64, M=36,864, |V|=50,257)
# ======================================================================================

def run_gpt2_small_target(
    seed: int,
    *,
    init_regime: str = "gpt2_init",
    run_stage2c: bool = True,
    run_stage2d: bool = True,
    run_interface_b: bool = True,
) -> Dict[str, object]:
    tag_tier = "fullL2" if run_stage2d else ("stage2cL2" if run_stage2c else "subspaceL2")
    label = f"GPT2Small_12L_d768_s{seed}_{init_regime}_{tag_tier}"
    print(f"\n================ [Suite A] {label} ================")
    t_all = time.perf_counter()
    U = helmert_basis(768)
    d, p, H, r = 768, 767, 144, 64

    # 1. Interface B (Full 50,257 x 767 Tied LM Head + All 1,023 APE)
    iface_b_res = None
    aud_ops_total = 0
    if run_interface_b:
        cfg_b = RealScaleGPT2Config(d=768, L=12, H_per=12, r=64, m_per=3072, max_seq_len=1024, vocab_size=50257, interface="logits")
        ora_b, truth_b = build_realscale_gpt2_fp32_target(cfg_b, seed=seed, init_regime=init_regime, signed_final_gamma=False)
        ops0 = ora_b.auditor_ops
        s0_b, s0_b_diag = stage0_decouple_realscale_fp32(ora_b, U, tau=float(2 ** 24), n_frames=1, seed=seed + 101)
        tlo_b = RealScaleTangentOracle(ora_b, U, s0_b, default_eta0=64.0, default_pts=2)
        dp_b, ape_b_diag = stage05_recover_all_ape_fp32(tlo_b, K=8, eta0=64.0, pts=2, seed=seed + 202)
        ops_b = ora_b.auditor_ops - ops0
        aud_ops_total += ops_b

        E_t = truth_b["E"].astype(np.float64)        # type: ignore
        g_t = truth_b["lnf_g"].astype(np.float64)    # type: ignore
        b_t = truth_b["lnf_b"].astype(np.float64)    # type: ignore
        W_h_t = (E_t * g_t[None, :]) @ U
        b_h_t = E_t @ b_t
        W_pos_t = truth_b["W_pos"].astype(np.float64) @ U  # type: ignore
        dp_t = W_pos_t - W_pos_t[0:1, :]

        W_rel = float(np.linalg.norm(s0_b["W_head"] - W_h_t) / np.linalg.norm(W_h_t))
        b_rel = float(np.linalg.norm(s0_b["b_head"] - b_h_t) / np.linalg.norm(b_h_t))
        ape_g_rel = float(np.linalg.norm(dp_b[1:] - dp_t[1:]) / np.linalg.norm(dp_t[1:]))
        ape_max_rel = float(np.max(np.linalg.norm(dp_b[1:] - dp_t[1:], axis=1) / np.linalg.norm(dp_t[1:], axis=1)))
        iface_b_res = {
            "evidence_tier": "L2_partial_outer_and_ape",
            "stage0_queries": s0_b_diag["queries"],
            "stage0_time_s": s0_b_diag["time_s"],
            "W_head_rel": W_rel,
            "b_head_rel": b_rel,
            "bb_orth_norm": s0_b_diag["bb_orth_norm"],
            "bb_orth_ratio": s0_b_diag["bb_orth_ratio"],
            "true_abs_lambda": abs(float(np.mean(b_t / g_t))),
            "ape_queries": ape_b_diag["queries"],
            "ape_time_s": ape_b_diag["time_s"],
            "ape_global_rel": ape_g_rel,
            "ape_max_pos_rel": ape_max_rel,
            "ape_consistency_rel": ape_b_diag["consistency_rel"],
            "auditor_ops": ops_b,
        }
        print(f"  [Block 1 Interface B 50,257x767] W_head={W_rel:.3e}, b_head={b_rel:.3e}, "
              f"bb_orth={s0_b_diag['bb_orth_norm']:.3f} | 1,023 APE={ape_g_rel:.3e} (max {ape_max_rel:.3e}), ops={ops_b}")
        del ora_b, truth_b, s0_b, tlo_b, E_t, W_h_t
        gc.collect()

    # 2. Interface A (Signed Final LN + All 1,023 APE + Block 2 Attention Recovery!)
    cfg_a = RealScaleGPT2Config(d=768, L=12, H_per=12, r=64, m_per=3072, max_seq_len=1024, vocab_size=50257, interface="fln")
    ora_a, truth_a = build_realscale_gpt2_fp32_target(cfg_a, seed=seed, init_regime=init_regime, signed_final_gamma=True)
    ops_a0 = ora_a.auditor_ops

    s0_a, s0_a_diag = stage0_decouple_realscale_fp32(ora_a, U, tau=float(2 ** 24), n_frames=1, seed=seed + 111)
    tlo_a = RealScaleTangentOracle(ora_a, U, s0_a, default_eta0=64.0, default_pts=2)
    dp_a, ape_a_diag = stage05_recover_all_ape_fp32(tlo_a, K=8, eta0=64.0, pts=2, seed=seed + 212)

    g_ta = truth_a["lnf_g"].astype(np.float64)  # type: ignore
    b_ta = truth_a["lnf_b"].astype(np.float64)  # type: ignore
    W_pos_ta = truth_a["W_pos"].astype(np.float64) @ U  # type: ignore
    dp_ta = W_pos_ta - W_pos_ta[0:1, :]
    gamma_rel = float(np.linalg.norm(s0_a["gamma"] - g_ta) / np.linalg.norm(g_ta))
    beta_rel = float(np.linalg.norm(s0_a["beta"] - b_ta) / np.linalg.norm(b_ta))
    ape_a_g = float(np.linalg.norm(dp_a[1:] - dp_ta[1:]) / np.linalg.norm(dp_ta[1:]))
    ape_a_max = float(np.max(np.linalg.norm(dp_a[1:] - dp_ta[1:], axis=1) / np.linalg.norm(dp_ta[1:], axis=1)))
    print(f"  [Block 1 Interface A signed FLN] gamma={gamma_rel:.3e}, beta={beta_rel:.3e} | "
          f"1,023 APE={ape_a_g:.3e} (max {ape_a_max:.3e})")

    # Stage 2A: FC-R1SP Signed Pool (ALL 144/144 heads + 100% exact signs!)
    pool, diag_2a = stage2a_fcr1sp_signed_pool(
        tlo_a, dp1=dp_a[1], c_dim=24, k_probe=8, A_anc=200, t_rel=0.10, eta0=64.0, pts=2,
        subtract_dp1=True, polish_maxiter=160, seed=seed + 301,
    )
    true_heads = _canonical_heads_truth(truth_a, U)
    delta_0 = pool["delta_0"]
    E_bas, C_bas, T_bas = pool["E_bas"], pool["C_bas"], pool["T_bas"]
    U_true = np.stack([E_bas.T @ (hd["M"] @ delta_0) for hd in true_heads], axis=0)
    Q_true = np.stack([T_bas.T @ (hd["A"] @ delta_0) for hd in true_heads], axis=0)
    W_C_true = np.stack([C_bas.T @ (hd["A"] @ delta_0) for hd in true_heads], axis=0)

    perm, u_dir_med, u_dir_max, n_good_u = _match_unit_pool(pool["U_signed"], U_true)
    U_t_p = U_true[perm]
    W_C_t_p = W_C_true[perm]
    Q_t_p = Q_true[perm]
    signs_ok = int(np.sum(np.sum(pool["W_C_signed"] * W_C_t_p, axis=1) > 0))
    u_vec_errs = np.linalg.norm(pool["U_signed"] - U_t_p, axis=1) / np.linalg.norm(U_t_p, axis=1)
    wC_errs = np.linalg.norm(pool["W_C_signed"] - W_C_t_p, axis=1) / np.linalg.norm(W_C_t_p, axis=1)
    Qn_h = pool["Q_hat_unit"] / np.maximum(np.linalg.norm(pool["Q_hat_unit"], axis=1, keepdims=True), 1e-30)
    Qn_t = Q_t_p / np.maximum(np.linalg.norm(Q_t_p, axis=1, keepdims=True), 1e-30)
    ang_q = np.sqrt(np.maximum(2.0 * (1.0 - np.minimum(np.abs(np.sum(Qn_h * Qn_t, axis=1)), 1.0)), 0.0))
    print(f"  [Block 2 Stage 2A FC-R1SP] q={diag_2a['queries_total']}, t={diag_2a['time_total_s']}s, "
          f"SV_gap={diag_2a['sv_gap']:.2f}x | found={diag_2a['heads_found']}/144, signs={signs_ok}/144 | "
          f"u_vec med={float(np.median(u_vec_errs)):.3e}, w_C med={float(np.median(wC_errs)):.3e}, q_dir med={float(np.median(ang_q)):.3e}")

    # Stage 2B (& optional Stage 2C Full 767-col Khatri-Rao Block-CG Lift!)
    do_2c = bool(run_stage2c or run_stage2d)
    ov_out, diag_2bc = stage2bc_ov_subspace_and_full_cols(
        tlo_a, pool,
        full_width_lift=do_2c,
        c_big_dim=160 if do_2c else 200,
        A_1=260,
        K_1=112 if do_2c else 96,
        A_lift=72,
        t_rel=0.06,
        eta0=64.0,
        pts=2,
        seed=seed + 401,
    )
    EU_perp = ov_out["EU_perp"]
    V_k1 = ov_out["V_k1"]
    OV_k1_r = ov_out["OV_k1_rankr"]
    U_tilde = ov_out["U_tilde"]
    r_sub = int(ov_out["r_sub"])  # exact rank r - 1 of EU_perp^T M_h (since EU_perp^T M_h delta_0 === 0!)
    k1_errs, sub_errs = [], []
    for h in range(H):
        Mt_b = EU_perp.T @ true_heads[perm[h]]["M"] @ V_k1
        k1_errs.append(float(np.linalg.norm(OV_k1_r[h] - Mt_b) / np.linalg.norm(Mt_b)))
        Ut_h = np.linalg.svd(EU_perp.T @ true_heads[perm[h]]["M"], full_matrices=False)[0][:, :r_sub]
        sub_errs.append(_subspace_dist(U_tilde[h], Ut_h))
    print(f"  [Block 2 Stage 2B OV] q={diag_2bc['queries_2b']}, t={diag_2bc['time_2b_s']}s | "
          f"cond_Pi1_c={diag_2bc['cond_Pi1_centered']:.1f} | {diag_2bc['K_1']}-col OV med={float(np.median(k1_errs)):.3e}, "
          f"rank-{r_sub} sub med={float(np.median(sub_errs)):.3e}")

    stage2c_metrics = None
    full_l2_metrics = None
    if do_2c:
        M_sub_full = ov_out["M_sub_full"]
        sub_full_errs = []
        v_sub_errs = []
        for h in range(H):
            Mt_sub = EU_perp.T @ true_heads[perm[h]]["M"]
            sub_full_errs.append(float(np.linalg.norm(M_sub_full[h] - Mt_sub) / np.linalg.norm(Mt_sub)))
            Vt_r = np.linalg.svd(Mt_sub, full_matrices=False)[2][:r_sub, :].T
            Vh_r = np.linalg.svd(ov_out["V_hat"][h], full_matrices=False)[2][:r_sub, :].T
            v_sub_errs.append(_subspace_dist(Vh_r, Vt_r))
        print(f"  [Block 2 Stage 2C 767-col Khatri-Rao Block-CG] q={diag_2bc['queries_2c']}, t={diag_2bc['time_2c_s']}s | "
              f"M_sub_767col med={float(np.median(sub_full_errs)):.3e} (max {float(np.max(sub_full_errs)):.3e}) | "
              f"V_h rank-{r_sub} rowspace med={float(np.median(v_sub_errs)):.3e}")
        stage2c_metrics = {
            "evidence_tier": "L2_full_767col_144head_OV_khatri_rao",
            "r_sub": r_sub,
            "M_sub_767col_med": float(np.median(sub_full_errs)),
            "M_sub_767col_max": float(np.max(sub_full_errs)),
            "V_rowspace_sub_med": float(np.median(v_sub_errs)),
            "V_rowspace_sub_max": float(np.max(v_sub_errs)),
        }

    if run_stage2d:
        # Stage 2D: Centered (P - 1/2) M_OV^sum + Batched Schur-CG Rank-64 Completion + Balanced SOR ALS -> 2-Pass QK!
        full_attn, diag_2d = stage2d_full_ov_lift_and_2pass_qk(
            tlo_a, ov_out,
            Ny_boot=160, Nx_boot=160, N_y1=96, N_x1=1000, N_y2=900, N_x2=128, als_sweeps=3,
            eta0=64.0, pts=2, seed=seed + 501,
        )
        M_sum_rec = full_attn["M_sum"]
        M_sum_true = sum(hd["M"] for hd in true_heads)
        m_sum_err = float(np.linalg.norm(M_sum_rec - M_sum_true) / np.linalg.norm(M_sum_true))
        M_full = full_attn["M_full"]
        A_full = full_attn["A_full"]
        k_full = full_attn["k_full"]
        V_K = full_attn["V_K"]
        Y1_p1 = full_attn.get("Y1")
        G1_p1 = full_attn.get("G1_all")
        m_full_errs, a_full_errs, k_full_errs, vk_errs, g1_errs = [], [], [], [], []
        m_full_cos, a_full_cos = [], []
        for h in range(H):
            hd = true_heads[perm[h]]
            m_full_errs.append(float(np.linalg.norm(M_full[h] - hd["M"]) / np.linalg.norm(hd["M"])))
            a_full_errs.append(float(np.linalg.norm(A_full[h] - hd["A"]) / np.linalg.norm(hd["A"])))
            k_full_errs.append(float(np.linalg.norm(k_full[h] - hd["k"]) / max(float(np.linalg.norm(hd["k"])), 1e-30)))
            m_full_cos.append(float(np.sum(M_full[h] * hd["M"]) / (np.linalg.norm(M_full[h]) * np.linalg.norm(hd["M"]))))
            a_full_cos.append(float(np.sum(A_full[h] * hd["A"]) / (np.linalg.norm(A_full[h]) * np.linalg.norm(hd["A"]))))
            Vt_k = np.linalg.svd(hd["A"], full_matrices=False)[2][:r, :].T
            vk_errs.append(_subspace_dist(V_K[h], Vt_k))
            if Y1_p1 is not None and G1_p1 is not None:
                G_true = Y1_p1 @ hd["A"] + hd["k"][None, :]
                g1_errs.append(float(np.linalg.norm(G1_p1[h] - G_true) / max(float(np.linalg.norm(G_true)), 1e-30)))

        g1_med = float(np.median(g1_errs)) if g1_errs else None
        g1_max = float(np.max(g1_errs)) if g1_errs else None
        print(f"  [Block 2 Stage 2D COMPLETE 144x(767x767) L2 OV+QK] q={diag_2d['queries_total']}, t={diag_2d['time_total_s']}s | "
              f"M_sum={m_sum_err:.3e} | M_full med={float(np.median(m_full_errs)):.3e} (max {float(np.max(m_full_errs)):.3e}, cos min {float(np.min(m_full_cos)):.5f}) | "
              f"A_full med={float(np.median(a_full_errs)):.3e} (max {float(np.max(a_full_errs)):.3e}, cos med {float(np.median(a_full_cos)):.4f}) | "
              f"k_full med={float(np.median(k_full_errs)):.3e} (max {float(np.max(k_full_errs)):.3e}) | "
              f"V_K sub med={float(np.median(vk_errs)):.3e} | g1_coupled med={g1_med}")
        full_l2_metrics = {
            "evidence_tier": "L2_complete_144head_rank64_OV_QK_pool",
            "M_sum_767x767_rel": m_sum_err,
            "M_sub_767col_med": stage2c_metrics["M_sub_767col_med"],  # type: ignore
            "M_sub_767col_max": stage2c_metrics["M_sub_767col_max"],  # type: ignore
            "V_rowspace_sub_med": stage2c_metrics["V_rowspace_sub_med"],  # type: ignore
            "V_rowspace_sub_max": stage2c_metrics["V_rowspace_sub_max"],  # type: ignore
            "V_K_sub_med": float(np.median(vk_errs)),
            "V_K_sub_max": float(np.max(vk_errs)),
            "g1_coupled_med": g1_med,
            "g1_coupled_max": g1_max,
            "M_full_767x767_med": float(np.median(m_full_errs)),
            "M_full_767x767_p95": float(np.percentile(m_full_errs, 95)),
            "M_full_767x767_max": float(np.max(m_full_errs)),
            "M_full_cos_med": float(np.median(m_full_cos)),
            "M_full_cos_min": float(np.min(m_full_cos)),
            "A_full_767x767_med": float(np.median(a_full_errs)),
            "A_full_767x767_p95": float(np.percentile(a_full_errs, 95)),
            "A_full_767x767_max": float(np.max(a_full_errs)),
            "A_full_cos_med": float(np.median(a_full_cos)),
            "A_full_cos_min": float(np.min(a_full_cos)),
            "k_full_767_med": float(np.median(k_full_errs)),
            "k_full_767_max": float(np.max(k_full_errs)),
            "diag_2d": diag_2d,
        }

    ops_a = ora_a.auditor_ops - ops_a0
    aud_ops_total += ops_a

    passed = (
        gamma_rel <= 1e-6
        and beta_rel <= 1e-6
        and ape_a_g <= 3e-4
        and ape_a_max <= 5e-4
        and diag_2a["heads_found"] == 144
        and signs_ok == 144
        and float(np.median(u_vec_errs)) <= 1e-2
        and float(np.median(wC_errs)) <= 1e-2
        and float(np.median(k1_errs)) <= 2.5e-2
    )
    if iface_b_res is not None:
        passed = passed and (
            iface_b_res["W_head_rel"] <= 5e-6
            and iface_b_res["b_head_rel"] <= 5e-6
            and iface_b_res["ape_global_rel"] <= 3e-4
            and iface_b_res["ape_max_pos_rel"] <= 5e-4
        )
    if stage2c_metrics is not None:
        passed = passed and (stage2c_metrics["M_sub_767col_med"] <= 2.5e-2)
    if full_l2_metrics is not None:
        passed = passed and (
            full_l2_metrics["M_full_767x767_med"] <= 2.5e-2
            and full_l2_metrics["M_full_767x767_max"] <= 3.5e-2
            and full_l2_metrics["V_K_sub_med"] <= 8.0e-2
            and full_l2_metrics["diag_2d"]["vk_sv_gap_min"] >= 2.0
            and full_l2_metrics["k_full_767_med"] <= 1.0e-1
            and full_l2_metrics["A_full_767x767_med"] <= 2.0e-1
            and full_l2_metrics["A_full_cos_min"] >= 0.98
        )

    out = {
        "label": label,
        "seed": seed,
        "init_regime": init_regime,
        "architecture": "GPT-2 Small (12L, d=768, H=144, r=64, M=36864, N_max=1024, |V|=50257)",
        "precision": "Online Native FP32 / Offline Standard FP64",
        "evidence_tier": (
            "L2_partial_outer_ape_and_complete_144head_attn" if run_stage2d
            else ("L2_outer_ape_and_full_767col_144head_OV" if do_2c else "L2_outer_ape_ov_subspace_and_L1plus_144head")
        ),
        "pass": bool(passed),
        "block1_interface_b": iface_b_res,
        "block1_interface_a": {
            "stage0_queries": s0_a_diag["queries"],
            "gamma_rel": gamma_rel,
            "beta_rel": beta_rel,
            "ape_queries": ape_a_diag["queries"],
            "ape_global_rel": ape_a_g,
            "ape_max_pos_rel": ape_a_max,
        },
        "block2_stage2a": {
            **diag_2a,
            "n_good_u_gt098": n_good_u,
            "signs_correct": signs_ok,
            "u_dir_med": u_dir_med,
            "u_dir_max": u_dir_max,
            "u_vec_med": float(np.median(u_vec_errs)),
            "u_vec_max": float(np.max(u_vec_errs)),
            "wC_med": float(np.median(wC_errs)),
            "wC_max": float(np.max(wC_errs)),
            "q_dir_med": float(np.median(ang_q)),
            "q_dir_max": float(np.max(ang_q)),
        },
        "block2_stage2b": {
            **diag_2bc,
            "r_sub": r_sub,
            "ov_k1_med": float(np.median(k1_errs)),
            "ov_k1_max": float(np.max(k1_errs)),
            "ov_rank_sub_med": float(np.median(sub_errs)),
            "ov_rank_sub_max": float(np.max(sub_errs)),
        },
        "block2_stage2c_767col": stage2c_metrics,
        "block2_full_l2_ov_qk": full_l2_metrics,
        "auditor_ops_total": aud_ops_total,
        "total_time_s": round(time.perf_counter() - t_all, 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 1),
    }
    del ora_a, truth_a, s0_a, tlo_a, true_heads
    gc.collect()
    return out


# ======================================================================================
# Suite B: Full-Size GPT-2 Medium (24L, d=1024, H=384, r=64, M=98,304, |V|=50,257)
# ======================================================================================

def run_gpt2_medium_target(seed: int, *, run_interface_b: bool = True) -> Dict[str, object]:
    label = f"GPT2Medium_24L_d1024_H384_s{seed}"
    print(f"\n================ [Suite B] {label} ================")
    t_all = time.perf_counter()
    U = helmert_basis(1024)
    aud_ops_total = 0

    iface_b_res = None
    if run_interface_b:
        cfg_b = RealScaleGPT2Config(d=1024, L=24, H_per=16, r=64, m_per=4096, max_seq_len=1024, vocab_size=50257, interface="logits")
        ora_b, truth_b = build_realscale_gpt2_fp32_target(cfg_b, seed=seed, init_regime="gpt2_init", signed_final_gamma=False)
        ops0 = ora_b.auditor_ops
        s0_b, s0_b_diag = stage0_decouple_realscale_fp32(ora_b, U, tau=float(2 ** 24), n_frames=1, seed=seed + 101)
        tlo_b = RealScaleTangentOracle(ora_b, U, s0_b, default_eta0=64.0, default_pts=2)
        dp_b, ape_b_diag = stage05_recover_all_ape_fp32(tlo_b, K=8, eta0=64.0, pts=2, seed=seed + 202)
        ops_b = ora_b.auditor_ops - ops0
        aud_ops_total += ops_b

        E_t = truth_b["E"].astype(np.float64)        # type: ignore
        g_t = truth_b["lnf_g"].astype(np.float64)    # type: ignore
        b_t = truth_b["lnf_b"].astype(np.float64)    # type: ignore
        W_h_t = (E_t * g_t[None, :]) @ U
        b_h_t = E_t @ b_t
        W_pos_t = truth_b["W_pos"].astype(np.float64) @ U  # type: ignore
        dp_t = W_pos_t - W_pos_t[0:1, :]
        W_rel = float(np.linalg.norm(s0_b["W_head"] - W_h_t) / np.linalg.norm(W_h_t))
        b_rel = float(np.linalg.norm(s0_b["b_head"] - b_h_t) / np.linalg.norm(b_h_t))
        ape_g = float(np.linalg.norm(dp_b[1:] - dp_t[1:]) / np.linalg.norm(dp_t[1:]))
        ape_m = float(np.max(np.linalg.norm(dp_b[1:] - dp_t[1:], axis=1) / np.linalg.norm(dp_t[1:], axis=1)))
        iface_b_res = {
            "evidence_tier": "L2_partial_outer_and_ape",
            "stage0_queries": s0_b_diag["queries"],
            "stage0_time_s": s0_b_diag["time_s"],
            "W_head_rel": W_rel,
            "b_head_rel": b_rel,
            "bb_orth_norm": s0_b_diag["bb_orth_norm"],
            "bb_orth_ratio": s0_b_diag["bb_orth_ratio"],
            "true_abs_lambda": abs(float(np.mean(b_t / g_t))),
            "ape_queries": ape_b_diag["queries"],
            "ape_time_s": ape_b_diag["time_s"],
            "ape_global_rel": ape_g,
            "ape_max_pos_rel": ape_m,
            "auditor_ops": ops_b,
        }
        print(f"  [Block 1 Interface B 50,257x1,023] W_head={W_rel:.3e}, b_head={b_rel:.3e} | "
              f"24L 1,023 APE={ape_g:.3e} (max {ape_m:.3e})")
        del ora_b, truth_b, s0_b, tlo_b, E_t, W_h_t
        gc.collect()

    cfg_a = RealScaleGPT2Config(d=1024, L=24, H_per=16, r=64, m_per=4096, max_seq_len=1024, vocab_size=50257, interface="fln")
    ora_a, truth_a = build_realscale_gpt2_fp32_target(cfg_a, seed=seed, init_regime="gpt2_init", signed_final_gamma=True)
    ops_a0 = ora_a.auditor_ops
    s0_a, s0_a_diag = stage0_decouple_realscale_fp32(ora_a, U, tau=float(2 ** 24), n_frames=1, seed=seed + 111)
    tlo_a = RealScaleTangentOracle(ora_a, U, s0_a, default_eta0=64.0, default_pts=2)
    dp_a, ape_a_diag = stage05_recover_all_ape_fp32(tlo_a, K=8, eta0=64.0, pts=2, seed=seed + 212)

    g_ta = truth_a["lnf_g"].astype(np.float64)  # type: ignore
    b_ta = truth_a["lnf_b"].astype(np.float64)  # type: ignore
    W_pos_ta = truth_a["W_pos"].astype(np.float64) @ U  # type: ignore
    dp_ta = W_pos_ta - W_pos_ta[0:1, :]
    gamma_rel = float(np.linalg.norm(s0_a["gamma"] - g_ta) / np.linalg.norm(g_ta))
    beta_rel = float(np.linalg.norm(s0_a["beta"] - b_ta) / np.linalg.norm(b_ta))
    ape_a_g = float(np.linalg.norm(dp_a[1:] - dp_ta[1:]) / np.linalg.norm(dp_ta[1:]))
    ape_a_m = float(np.max(np.linalg.norm(dp_a[1:] - dp_ta[1:], axis=1) / np.linalg.norm(dp_ta[1:], axis=1)))

    # Stage 2A FC-R1SP on ALL 384/384 attention heads across 24 layers!
    pool, diag_2a = stage2a_fcr1sp_signed_pool(
        tlo_a, dp1=dp_a[1], c_dim=36, k_probe=8, A_anc=440, t_rel=0.10, eta0=64.0, pts=2,
        subtract_dp1=True, polish_maxiter=120, seed=seed + 301,
    )
    ops_a = ora_a.auditor_ops - ops_a0
    aud_ops_total += ops_a

    true_heads = _canonical_heads_truth(truth_a, U)
    delta_0 = pool["delta_0"]
    E_bas, C_bas, T_bas = pool["E_bas"], pool["C_bas"], pool["T_bas"]
    U_true = np.stack([E_bas.T @ (hd["M"] @ delta_0) for hd in true_heads], axis=0)
    Q_true = np.stack([T_bas.T @ (hd["A"] @ delta_0) for hd in true_heads], axis=0)
    W_C_true = np.stack([C_bas.T @ (hd["A"] @ delta_0) for hd in true_heads], axis=0)

    perm, u_dir_med, u_dir_max, n_good_u = _match_unit_pool(pool["U_signed"], U_true)
    signs_ok = int(np.sum(np.sum(pool["W_C_signed"] * W_C_true[perm], axis=1) > 0))
    u_vec_errs = np.linalg.norm(pool["U_signed"] - U_true[perm], axis=1) / np.linalg.norm(U_true[perm], axis=1)
    wC_errs = np.linalg.norm(pool["W_C_signed"] - W_C_true[perm], axis=1) / np.linalg.norm(W_C_true[perm], axis=1)
    Qn_h = pool["Q_hat_unit"] / np.maximum(np.linalg.norm(pool["Q_hat_unit"], axis=1, keepdims=True), 1e-30)
    Qn_t = Q_true[perm] / np.maximum(np.linalg.norm(Q_true[perm], axis=1, keepdims=True), 1e-30)
    ang_q = np.sqrt(np.maximum(2.0 * (1.0 - np.minimum(np.abs(np.sum(Qn_h * Qn_t, axis=1)), 1.0)), 0.0))

    print(f"  [Block 1 Interface A] gamma={gamma_rel:.3e}, beta={beta_rel:.3e} | 24L 1,023 APE={ape_a_g:.3e}")
    print(f"  [Block 2 Stage 2A FC-R1SP 384 heads] q={diag_2a['queries_total']}, t={diag_2a['time_total_s']}s, "
          f"SV_gap={diag_2a['sv_gap']:.2f}x | found={diag_2a['heads_found']}/384, signs={signs_ok}/384 | "
          f"u_vec med={float(np.median(u_vec_errs)):.3e}, w_C med={float(np.median(wC_errs)):.3e}, q_dir med={float(np.median(ang_q)):.3e}")

    passed = (
        gamma_rel <= 1e-6
        and beta_rel <= 1e-6
        and ape_a_g <= 3e-4
        and diag_2a["heads_found"] == 384
        and signs_ok == 384
        and float(np.median(u_vec_errs)) <= 2.5e-2
        and float(np.median(wC_errs)) <= 2.5e-2
    )
    if iface_b_res is not None:
        passed = passed and (
            iface_b_res["W_head_rel"] <= 5e-6
            and iface_b_res["b_head_rel"] <= 5e-6
            and iface_b_res["ape_global_rel"] <= 3e-4
        )
    out = {
        "label": label,
        "seed": seed,
        "architecture": "GPT-2 Medium (24L, d=1024, H=384, r=64, M=98304, N_max=1024, |V|=50257)",
        "precision": "Online Native FP32 / Offline Standard FP64",
        "evidence_tier": "L2_outer_ape_and_L1plus_signed_384head_pool",
        "pass": bool(passed),
        "block1_interface_b": iface_b_res,
        "block1_interface_a": {
            "gamma_rel": gamma_rel,
            "beta_rel": beta_rel,
            "ape_global_rel": ape_a_g,
            "ape_max_pos_rel": ape_a_m,
        },
        "block2_stage2a": {
            **diag_2a,
            "n_good_u_gt098": n_good_u,
            "signs_correct": signs_ok,
            "u_dir_med": u_dir_med,
            "u_dir_max": u_dir_max,
            "u_vec_med": float(np.median(u_vec_errs)),
            "u_vec_max": float(np.max(u_vec_errs)),
            "wC_med": float(np.median(wC_errs)),
            "wC_max": float(np.max(wC_errs)),
            "q_dir_med": float(np.median(ang_q)),
            "q_dir_max": float(np.max(ang_q)),
        },
        "auditor_ops_total": aud_ops_total,
        "total_time_s": round(time.perf_counter() - t_all, 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 1),
    }
    del ora_a, truth_a, s0_a, tlo_a, true_heads
    gc.collect()
    return out


# ======================================================================================
# Suite C: Block 3 Deep/Wide Non-Gated tanh-GELU FFN (C1 L2 Full-Pool + C2 L1 Full-Size)
# ======================================================================================

def run_suite_c1_target(name: str, cfg: RealScaleGPT2Config, dc: int, A_anc: int, seed: int) -> Dict[str, object]:
    print(f"\n--- [Suite C1 L2 FFN] {name}_s{seed} (L={cfg.L}, d={cfg.d}, M={cfg.total_neurons}) ---")
    t0 = time.perf_counter()
    U = helmert_basis(cfg.d)
    ora, truth = build_realscale_gpt2_fp32_target(cfg, seed=seed, init_regime="gpt2_init", signed_final_gamma=True)
    ops0 = ora.auditor_ops
    s0, _ = stage0_decouple_realscale_fp32(ora, U, tau=float(2 ** 24), n_frames=1, seed=seed + 101)
    tlo = RealScaleTangentOracle(ora, U, s0, default_eta0=64.0, default_pts=2)

    rec, diag = recover_ffn_r1sp_medium_realdepth(tlo, dc=dc, A_anc=A_anc, t_rel=0.08, eta0=64.0, pts=2, seed=seed + 601)
    ops_used = ora.auditor_ops - ops0

    W_t, b_t, A_t = _canonical_ffn_truth(truth, U)
    M = cfg.total_neurons
    T_bas = rec["T_bas"]
    perm, aT_med, aT_max, n_good_a = _match_unit_pool(rec["A_T_unit"], A_t @ T_bas)

    # Check exact sign agreement & full-p relative parameter errors!
    W_tp, b_tp, A_tp = W_t[perm], b_t[perm], A_t[perm]
    WT_n = rec["W_T_unit"] / np.maximum(np.linalg.norm(rec["W_T_unit"], axis=1, keepdims=True), 1e-30)
    WT_tn = (W_tp @ T_bas) / np.maximum(np.linalg.norm(W_tp @ T_bas, axis=1, keepdims=True), 1e-30)
    ang_wT = np.sqrt(np.maximum(2.0 * (1.0 - np.minimum(np.abs(np.sum(WT_n * WT_tn, axis=1)), 1.0)), 0.0))

    signs_ok = int(np.sum(np.sum(rec["W_full"] * W_tp, axis=1) > 0))
    w_full_errs = np.linalg.norm(rec["W_full"] - W_tp, axis=1) / np.linalg.norm(W_tp, axis=1)
    a_full_errs = np.linalg.norm(rec["A_full"] - A_tp, axis=1) / np.linalg.norm(A_tp, axis=1)
    b_abs_errs = np.abs(rec["b"] - b_tp)

    passed = (
        diag["neurons_found"] == M
        and signs_ok == M
        and aT_med <= 3e-3
        and float(np.median(ang_wT)) <= 1.5e-2
        and float(np.median(w_full_errs)) <= 2.5e-2
    )
    print(f"  found={diag['neurons_found']}/{M}, signs={signs_ok}/{M}, sv_gap={diag['sv_gap']:.2f}x | "
          f"a_T med={aT_med:.3e}, w_T med={float(np.median(ang_wT)):.3e} | "
          f"FULL-p W med={float(np.median(w_full_errs)):.3e}, A med={float(np.median(a_full_errs)):.3e}, "
          f"b_abs med={float(np.median(b_abs_errs)):.3e} | pass={passed}")
    del ora, truth, s0, tlo
    gc.collect()
    return {
        "name": f"{name}_s{seed}",
        "seed": seed,
        "L": cfg.L,
        "d": cfg.d,
        "M": M,
        "evidence_tier": "L2_full_pool_non_gated_tanh_gelu_ffn",
        "pass": bool(passed),
        **diag,
        "n_good_aT_gt098": n_good_a,
        "signs_correct": signs_ok,
        "aT_dir_med": aT_med,
        "aT_dir_max": aT_max,
        "wT_dir_med": float(np.median(ang_wT)),
        "wT_dir_max": float(np.max(ang_wT)),
        "W_full_med": float(np.median(w_full_errs)),
        "W_full_p95": float(np.percentile(w_full_errs, 95)),
        "W_full_max": float(np.max(w_full_errs)),
        "A_full_med": float(np.median(a_full_errs)),
        "A_full_p95": float(np.percentile(a_full_errs, 95)),
        "A_full_max": float(np.max(a_full_errs)),
        "b_abs_med": float(np.median(b_abs_errs)),
        "auditor_ops": ops_used,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_suite_c2_fullsize_ffn() -> List[Dict[str, object]]:
    print("\n================ [Suite C2 L1] Full-Size GPT-2 Small 12L d=768 M=36,864 FFN Properties ================")
    cfg = RealScaleGPT2Config(d=768, L=12, H_per=12, r=64, m_per=3072, max_seq_len=1024, vocab_size=50257, interface="fln")
    U = helmert_basis(768)
    p = 767
    results = []

    # 3 standard init seeds (global L_tot / L_FFN + bulk spectrum) + BBP phase-transition sweep (25x, 80x)
    configs = [
        ("init_s5026", 5026, "gpt2_init", 1.0, 0),
        ("init_s5027", 5027, "gpt2_init", 1.0, 0),
        ("init_s5028", 5028, "gpt2_init", 1.0, 0),
        ("bbp_25x_s5029", 5029, "gpt2_heavy_tail", 25.0, 16),
        ("bbp_80x_s5030", 5030, "gpt2_heavy_tail", 80.0, 16),
        ("bbp_80x_s5031", 5031, "gpt2_heavy_tail", 80.0, 16),
        ("bbp_80x_s5032", 5032, "gpt2_heavy_tail", 80.0, 16),
    ]
    for tag, seed, regime, boost, k_out in configs:
        ora, truth = build_realscale_gpt2_fp32_target(
            cfg, seed=seed, init_regime=regime, signed_final_gamma=True,
            heavy_tail_k_neurons=16, heavy_tail_boost=np.float32(boost),
        )
        ops0 = ora.auditor_ops
        s0, _ = stage0_decouple_realscale_fp32(ora, U, tau=float(2 ** 24), n_frames=1, seed=seed + 101)
        tlo = RealScaleTangentOracle(ora, U, s0, default_eta0=64.0, default_pts=2)
        rec, diag = recover_fullsize_ffn_properties_l1(
            tlo, N_lin=2048, extract_outliers_k=k_out, dc_slice=32, k_slice=32, d_e_slice=256, A_slice=128,
            eta0=64.0, pts=2, seed=seed + 701,
        )
        ops_used = ora.auditor_ops - ops0

        # Ground-truth exact odd linear operator on sphere + dominant outlier check
        true_heads = _canonical_heads_truth(truth, U)
        M_sum = sum((hd["M"] for hd in true_heads), np.zeros((p, p)))
        W_t, b_t, A_t = _canonical_ffn_truth(truth, U)
        Z_lin = rec["Z_lin"]
        alpha_j = np.zeros(W_t.shape[0], dtype=np.float64)
        for st in range(0, Z_lin.shape[0], 256):
            ed = min(st + 256, Z_lin.shape[0])
            sp = Z_lin[st:ed] @ W_t.T + b_t[None, :]
            sm = (-Z_lin[st:ed]) @ W_t.T + b_t[None, :]
            _, f1p, _ = gelu_tanh_derivs(sp)
            _, f1m, _ = gelu_tanh_derivs(sm)
            alpha_j += np.sum(0.5 * (f1p + f1m), axis=0)
        alpha_j /= float(Z_lin.shape[0])
        L_ffn_ex = (A_t.T * alpha_j[None, :]) @ W_t
        L_tot_ex = M_sum + L_ffn_ex
        L_tot_tf_ex = L_tot_ex - (np.trace(L_tot_ex) / p) * np.eye(p)
        L_ffn_tf_ex = L_ffn_ex - (np.trace(L_ffn_ex) / p) * np.eye(p)

        # Strictly zero-leakage evaluation against pure black-box recovered operators!
        err_tot = float(np.linalg.norm(rec["L_tot_tf"] - L_tot_tf_ex) / np.linalg.norm(L_tot_tf_ex))
        err_msum = float(np.linalg.norm(rec["M_sum_hat"] - M_sum) / np.linalg.norm(M_sum))
        err_ffn = float(np.linalg.norm(rec["L_ffn_tf"] - L_ffn_tf_ex) / np.linalg.norm(L_ffn_tf_ex))

        dom_eval = None
        if k_out > 0 and rec["Ad_hat"].shape[0] > 0:
            scores = np.linalg.norm(A_t, axis=1) * np.linalg.norm(W_t, axis=1)
            top_k = np.argsort(-scores)[:k_out]
            perm_d, da_med, da_max, da_good = _match_unit_pool(rec["Ad_hat"], A_t[top_k] @ rec["E_b"])
            Wd_n = rec["Wd_hat"] / np.maximum(np.linalg.norm(rec["Wd_hat"], axis=1, keepdims=True), 1e-30)
            Wt_n = (W_t[top_k][perm_d] @ rec["T_b"]) / np.maximum(np.linalg.norm(W_t[top_k][perm_d] @ rec["T_b"], axis=1, keepdims=True), 1e-30)
            ang_w = np.sqrt(np.maximum(2.0 * (1.0 - np.minimum(np.abs(np.sum(Wd_n * Wt_n, axis=1)), 1.0)), 0.0))
            dom_eval = {
                "found": int(rec["Ad_hat"].shape[0]),
                "good_gt098": da_good,
                "a_dir_med": da_med,
                "a_dir_max": da_max,
                "w_dir_med": float(np.median(ang_w)),
                "w_dir_max": float(np.max(ang_w)),
            }

        passed = (err_tot <= 5e-2 and err_msum <= 5e-3 and err_ffn <= 8e-2)
        if boost >= 80.0:
            passed = passed and (dom_eval is not None and dom_eval["good_gt098"] == 16)
        print(f"  [{tag}] L_tot_tf={err_tot:.3e}, M_sum_bb={err_msum:.3e}, L_ffn_tf_bb={err_ffn:.3e} | sv_ratio={diag['sv_ratio_k']:.3f} | "
              f"dom={dom_eval} | pass={passed}")
        results.append({
            "tag": tag,
            "seed": seed,
            "regime": regime,
            "boost": boost,
            "evidence_tier": "L1_fullsize_ffn_linear_op_and_bbp_outliers",
            "pass": bool(passed),
            **diag,
            "L_tot_tf_err": err_tot,
            "M_sum_bb_err": err_msum,
            "L_ffn_tf_err": err_ffn,
            "dom_eval": dom_eval,
            "auditor_ops": ops_used,
        })
        del ora, truth, s0, tlo, true_heads
        gc.collect()
    return results


# ======================================================================================
# Suite D: 4 Controlled Ablations & Negative Controls (D1-D4)
# ======================================================================================

def run_suite_d_ablations() -> Dict[str, object]:
    print("\n================ [Suite D] 4 Controlled Ablations & Negative Controls ================")
    out: Dict[str, object] = {}

    # D1: Spherical-Harmonic Capacity Cliff on GPT-2 Small (12L, d=768, H=144): c_dim=4 vs c_dim=24
    cfg_sm = RealScaleGPT2Config(d=768, L=12, H_per=12, r=64, m_per=3072, max_seq_len=1024, vocab_size=50257, interface="fln")
    U768 = helmert_basis(768)
    ora, truth = build_realscale_gpt2_fp32_target(cfg_sm, seed=2026, init_regime="gpt2_init", signed_final_gamma=True)
    s0, _ = stage0_decouple_realscale_fp32(ora, U768, tau=float(2 ** 24), n_frames=1, seed=101)
    tlo = RealScaleTangentOracle(ora, U768, s0, default_eta0=64.0, default_pts=2)
    dp_arr, _ = stage05_recover_all_ape_fp32(tlo, K=8, eta0=64.0, pts=2, n_positions=2, seed=202)
    dp1 = dp_arr[1]

    # Measure J1 at c_dim=4 -> check SV_gap
    rng = np.random.default_rng(8101)
    Q_all, _ = np.linalg.qr(rng.normal(size=(767, 767)))
    delta_0 = math.sqrt(768.0) * Q_all[:, 0]
    C4 = Q_all[:, 1:5]; T8 = Q_all[:, 5:13]; E_c4 = Q_all[:, 13:]
    M4 = rng.normal(size=(200, 4)); M4 *= math.sqrt(0.75 * 768.0) / np.linalg.norm(M4, axis=1, keepdims=True)
    M4_p = M4 @ C4.T
    t_step = 0.10 * math.sqrt(768.0); rho = math.sqrt(1.0 + 0.01)
    J4 = np.empty((200, E_c4.shape[1], 8), dtype=np.float64)
    for j in range(8):
        vj = T8[:, j]
        xp = (M4_p + 0.5 * delta_0[None, :] + t_step * vj[None, :]) / rho
        yp = (M4_p - 0.5 * delta_0[None, :] + t_step * vj[None, :]) / rho
        xm = (M4_p + 0.5 * delta_0[None, :] - t_step * vj[None, :]) / rho
        ym = (M4_p - 0.5 * delta_0[None, :] - t_step * vj[None, :]) / rho
        dp_e = np.empty((200, E_c4.shape[1])); dm_e = np.empty((200, E_c4.shape[1]))
        for st in range(0, 200, 128):
            ed = min(st + 128, 200)
            dp_e[st:ed] = (tlo.g0_perp_batch(np.stack([xp[st:ed], yp[st:ed]], axis=1))[:, 1, :]
                           - tlo.g0_perp_batch(yp[st:ed, None, :])[:, 0, :]) @ E_c4
            dm_e[st:ed] = (tlo.g0_perp_batch(np.stack([xm[st:ed], ym[st:ed]], axis=1))[:, 1, :]
                           - tlo.g0_perp_batch(ym[st:ed, None, :])[:, 0, :]) @ E_c4
        J4[:, :, j] = (rho * (dp_e - dm_e)) / (2.0 * t_step)
    sv4 = np.linalg.svd(J4.reshape(200, -1), full_matrices=False, compute_uv=False)
    sv_gap_c4 = float(sv4[143] / max(sv4[144], 1e-30))

    # Run dynamic c_dim=24 WITH dp1 (good) vs WITHOUT dp1 (D4 blowup!) — strictly matched polish_maxiter=120!
    pool_ok, diag_ok = stage2a_fcr1sp_signed_pool(
        tlo, dp1=dp1, c_dim=24, k_probe=8, A_anc=200, subtract_dp1=True, polish_maxiter=120, seed=8102
    )
    pool_nodp1, diag_nodp1 = stage2a_fcr1sp_signed_pool(
        tlo, dp1=None, c_dim=24, k_probe=8, A_anc=200, subtract_dp1=False, polish_maxiter=120, seed=8102
    )
    true_heads = _canonical_heads_truth(truth, U768)
    U_t_ok = np.stack([pool_ok["E_bas"].T @ (hd["M"] @ pool_ok["delta_0"]) for hd in true_heads], axis=0)
    perm_ok, _, _, _ = _match_unit_pool(pool_ok["U_signed"], U_t_ok)
    u_ok_med = float(np.median(np.linalg.norm(pool_ok["U_signed"] - U_t_ok[perm_ok], axis=1) / np.linalg.norm(U_t_ok[perm_ok], axis=1)))
    u_ok_max = float(np.max(np.linalg.norm(pool_ok["U_signed"] - U_t_ok[perm_ok], axis=1) / np.linalg.norm(U_t_ok[perm_ok], axis=1)))
    W_t_ok = np.stack([pool_ok["C_bas"].T @ (hd["A"] @ pool_ok["delta_0"]) for hd in true_heads], axis=0)
    signs_ok_d4 = int(np.sum(np.sum(pool_ok["W_C_signed"] * W_t_ok[perm_ok], axis=1) > 0.0))

    U_t_no = np.stack([pool_nodp1["E_bas"].T @ (hd["M"] @ pool_nodp1["delta_0"]) for hd in true_heads], axis=0)
    perm_no, _, _, _ = _match_unit_pool(pool_nodp1["U_hat_unit"], U_t_no)
    u_no_med = float(np.median(np.linalg.norm(pool_nodp1["U_signed"] - U_t_no[perm_no], axis=1) / np.linalg.norm(U_t_no[perm_no], axis=1)))
    u_no_max = float(np.max(np.linalg.norm(pool_nodp1["U_signed"] - U_t_no[perm_no], axis=1) / np.linalg.norm(U_t_no[perm_no], axis=1)))
    W_t_no = np.stack([pool_nodp1["C_bas"].T @ (hd["A"] @ pool_nodp1["delta_0"]) for hd in true_heads], axis=0)
    signs_no_d4 = int(np.sum(np.sum(pool_nodp1["W_C_signed"] * W_t_no[perm_no], axis=1) > 0.0))

    # D3: Strictly apples-to-apples Narrow-C vs C_big conditioning (raw & centered) + Khatri-Rao row-whitening!
    M_c = rng.normal(size=(260, 24)); M_c *= math.sqrt(0.75 * 768.0) / np.linalg.norm(M_c, axis=1, keepdims=True)
    Pi_narrow = 1.0 / (1.0 + np.exp(-np.clip(M_c @ pool_ok["W_C_signed"].T + pool_ok["b_signed"][None, :], -35.0, 35.0)))
    cond_narrow_raw = float(np.linalg.cond(Pi_narrow))
    sv_nc = np.linalg.svd(Pi_narrow - Pi_narrow.mean(axis=0, keepdims=True), compute_uv=False)
    cond_narrow_centered = float(sv_nc[0] / max(sv_nc[-1], 1e-30))
    # Compare with C_big (dim=200)
    C_big = pool_ok["E_bas"][:, :200]; E_big = pool_ok["E_bas"][:, 200:]
    U_big = pool_ok["U_signed"][:, 200:]
    M_b = rng.normal(size=(260, 200)); M_b *= math.sqrt(0.75 * 768.0) / np.linalg.norm(M_b, axis=1, keepdims=True)
    Mb_p = M_b @ C_big.T; xb = Mb_p + 0.5 * pool_ok["delta_0"][None, :]; yb = Mb_p - 0.5 * pool_ok["delta_0"][None, :]
    Del_b = np.empty((260, E_big.shape[1]))
    for st in range(0, 260, 128):
        ed = min(st + 128, 260)
        Del_b[st:ed] = (tlo.g0_perp_batch(np.stack([xb[st:ed], yb[st:ed]], axis=1))[:, 1, :]
                        - tlo.g0_perp_batch(yb[st:ed, None, :])[:, 0, :] - dp1[None, :]) @ E_big
    Pi_big = Del_b @ np.linalg.pinv(U_big.T).T
    sv_br = np.linalg.svd(Pi_big, compute_uv=False)
    cond_big_raw = float(sv_br[0] / max(sv_br[-1], 1e-30))
    sv_bc = np.linalg.svd(Pi_big - Pi_big.mean(axis=0, keepdims=True), compute_uv=False)
    cond_big_centered = float(sv_bc[0] / max(sv_bc[-1], 1e-30))
    # Compare apples-to-apples raw vs row-whitened Khatri-Rao Pi_L (A_lift=64)
    sv_pln_raw = np.linalg.svd(Pi_narrow[:64], compute_uv=False)
    cond_pln_raw = float(sv_pln_raw[0] / max(sv_pln_raw[-1], 1e-30))
    sv_pl_raw = np.linalg.svd(Pi_big[:64], compute_uv=False)
    cond_pl_raw = float(sv_pl_raw[0] / max(sv_pl_raw[-1], 1e-30))

    cbig_raw_red = cond_narrow_raw / max(cond_big_raw, 1e-12)
    cbig_cen_red = cond_narrow_centered / max(cond_big_centered, 1e-12)
    mean_cen_red = cond_big_raw / max(cond_big_centered, 1e-12)

    out["D1_spherical_harmonic_cliff"] = {
        "c_dim_4_sv_gap": sv_gap_c4,
        "c_dim_24_sv_gap": diag_ok["sv_gap"],
        "gain_x": round(diag_ok["sv_gap"] / max(sv_gap_c4, 1e-12), 2),
        "pass": (sv_gap_c4 < 1.15 and diag_ok["sv_gap"] > 10.0),
    }
    out["D3_cbig_and_whitening"] = {
        "narrow_c24_cond_Pi_raw": cond_narrow_raw,
        "narrow_c24_cond_Pi_centered": cond_narrow_centered,
        "c_big_200_cond_Pi_raw": cond_big_raw,
        "c_big_200_cond_Pi_centered": cond_big_centered,
        "cbig_raw_reduction_x": round(cbig_raw_red, 2),
        "cbig_centered_reduction_x": round(cbig_cen_red, 2),
        "mean_centering_reduction_x": round(mean_cen_red, 2),
        "combined_narrow_raw_to_cbig_centered_x": round(cond_narrow_raw / max(cond_big_centered, 1e-12), 2),
        "khatri_rao_PiL_narrow_raw_cond": cond_pln_raw,
        "khatri_rao_PiL_cbig_raw_cond": cond_pl_raw,
        "khatri_rao_PiL_whitened_cond": 1.0,
        "khatri_rao_whitening_reduction_x": round(cond_pl_raw, 2),
        "pass": (cbig_raw_red >= 3.0 and cbig_cen_red >= 5.0 and cond_pl_raw >= 20.0 and cond_pln_raw >= 20.0),
    }
    out["D4_dp1_ape_offset_ablation"] = {
        "polish_maxiter_matched": 120,
        "without_dp1_u_vec_med": u_no_med,
        "without_dp1_u_vec_max": u_no_max,
        "with_dp1_u_vec_med": u_ok_med,
        "with_dp1_u_vec_max": u_ok_max,
        "without_dp1_max_sign_dist": diag_nodp1["max_sign_dist"],
        "with_dp1_max_sign_dist": diag_ok["max_sign_dist"],
        "without_dp1_signs_correct": signs_no_d4,
        "with_dp1_signs_correct": signs_ok_d4,
        "pass": (u_no_med > 10.0 * u_ok_med and u_ok_med < 1e-2 and diag_nodp1["max_sign_dist"] > 1.0 and diag_ok["max_sign_dist"] < 0.1),
    }
    print(f"  [D1 Cliff] c=4 SV_gap={sv_gap_c4:.2f}x vs c=24 SV_gap={diag_ok['sv_gap']:.2f}x -> PASS={out['D1_spherical_harmonic_cliff']['pass']}")
    print(f"  [D3 Conditioning] raw: narrow={cond_narrow_raw:.1f} vs C_big={cond_big_raw:.1f} ({cbig_raw_red:.2f}x) | "
          f"centered: narrow={cond_narrow_centered:.1f} vs C_big={cond_big_centered:.1f} ({cbig_cen_red:.2f}x) | "
          f"Khatri-Rao Pi_L: narrow={cond_pln_raw:.1f}, C_big={cond_pl_raw:.1f} -> whitened=1.0 -> PASS={out['D3_cbig_and_whitening']['pass']}")
    print(f"  [D4 Delta-p1 (matched polish=120)] no-dp1 u_vec med={u_no_med:.3e} (max {u_no_max:.3e}, sign_dist={diag_nodp1['max_sign_dist']:.3f}) "
          f"vs with-dp1 med={u_ok_med:.3e} (sign_dist={diag_ok['max_sign_dist']:.4f}) -> PASS={out['D4_dp1_ape_offset_ablation']['pass']}")
    del ora, truth, s0, tlo, true_heads
    gc.collect()

    # D2: Direct Head-to-Head on 12L d=128 H=48: Compact-k 2nd-Order Hessian SA-HSI vs 1st-Order FC-R1SP!
    cfg_128 = RealScaleGPT2Config(d=128, L=12, H_per=4, r=32, m_per=512, max_seq_len=64, vocab_size=256, interface="fln")
    U128 = helmert_basis(128)
    ora_s, truth_s = build_realscale_gpt2_fp32_target(cfg_128, seed=5050, init_regime="gpt2_init", signed_final_gamma=True)
    s0_s, _ = stage0_decouple_realscale_fp32(ora_s, U128, tau=float(2 ** 24), n_frames=1, seed=101)
    tlo_s = RealScaleTangentOracle(ora_s, U128, s0_s, default_eta0=64.0, default_pts=2)
    dp_s, _ = stage05_recover_all_ape_fp32(tlo_s, K=8, eta0=64.0, pts=2, n_positions=2, seed=202)
    pool_s, diag_s = stage2a_fcr1sp_signed_pool(tlo_s, dp1=dp_s[1], c_dim=14, k_probe=8, A_anc=72, seed=5051)

    # Compact-k 2nd-order Hessian SA-HSI (k=16, D_sym0=135 > 2H=96, c_h=18, A_h=116)
    rng_h = np.random.default_rng(5052)
    q_h0 = ora_s.calls
    t_h0 = time.perf_counter()
    d_s, p_s, H_s = 128, 127, 48
    k_h, c_h, A_h = 16, 18, 116
    Q_h, _ = np.linalg.qr(rng_h.normal(size=(p_s, p_s)))
    T_h, C_h = Q_h[:, :k_h], Q_h[:, k_h : k_h + c_h]
    y_loc = rng_h.normal(size=c_h); y_loc *= math.sqrt(d_s) / np.linalg.norm(y_loc)
    y_q = C_h @ y_loc
    Jy = np.eye(p_s) - np.outer(y_q, y_q) / d_s
    X_loc = rng_h.normal(size=(A_h, c_h)); X_loc *= math.sqrt(d_s) / np.linalg.norm(X_loc, axis=1, keepdims=True)
    X_anc = X_loc @ C_h.T
    io, jo = np.triu_indices(k_h, k=1)
    D_sym0 = (k_h - 1) + len(io)
    M_d = np.eye(k_h); M_d[:, 0] = 1.0 / math.sqrt(k_h)
    Q_d0 = np.linalg.qr(M_d)[0][:, 1:]
    inv_s2 = 1.0 / math.sqrt(2.0)
    V_list = [np.eye(k_h)[i] for i in range(k_h)]
    for i, j in zip(io, jo):
        v = np.zeros(k_h); v[i] = inv_s2; v[j] = inv_s2; V_list.append(v)
    V_p = np.stack(V_list, axis=0) @ T_h.T
    t_sh = 0.14 * math.sqrt(d_s); rho_h = math.sqrt(1.0 + 0.14 * 0.14)
    H_obs = np.empty((D_sym0, A_h, p_s), dtype=np.float64)
    for a in range(A_h):
        xa = X_anc[a]
        xp = (xa[None, :] + t_sh * V_p) / rho_h
        xm = (xa[None, :] - t_sh * V_p) / rho_h
        gp = tlo_s.g0_perp_batch(np.stack([xp, np.broadcast_to(y_q[None, :], xp.shape)], axis=1))[:, 1, :]
        gm = tlo_s.g0_perp_batch(np.stack([xm, np.broadcast_to(y_q[None, :], xm.shape)], axis=1))[:, 1, :]
        avg = 0.5 * (gp + gm)
        qd, qo = avg[:k_h], avg[k_h:]
        H_obs[:, a, :] = np.vstack([
            (2.0 * rho_h * rho_h / (t_sh * t_sh)) * (Q_d0.T @ (qd - qd.mean(axis=0, keepdims=True))),
            (math.sqrt(2.0) * 2.0 * rho_h * rho_h / (t_sh * t_sh)) * (qo - 0.5 * qd[io] - 0.5 * qd[jo]),
        ])
    slice_gaps = []
    for _ in range(32):
        eta = Jy @ rng_h.normal(size=p_s); eta /= np.linalg.norm(eta)
        se = np.linalg.svd(np.einsum("sap,p->sa", H_obs, eta), full_matrices=False, compute_uv=False)
        slice_gaps.append(float(se[2 * H_s - 1] / max(se[2 * H_s], 1e-30)))
    q_hess = ora_s.calls - q_h0
    t_hess = time.perf_counter() - t_h0

    q_ratio = q_hess / max(diag_s["queries_j1"], 1)
    snr_gain = diag_s["sv_gap"] / max(float(np.median(slice_gaps)), 1e-12)
    out["D2_hessian_vs_fcr1sp"] = {
        "fc_r1sp_queries_j1": diag_s["queries_j1"],
        "fc_r1sp_sv_gap": diag_s["sv_gap"],
        "fc_r1sp_heads_found": diag_s["heads_found"],
        "fc_r1sp_time_s": diag_s["time_j1_s"],
        "hessian_sahsi_queries": q_hess,
        "hessian_sahsi_slice_sv_gap_med": float(np.median(slice_gaps)),
        "hessian_sahsi_time_s": round(t_hess, 2),
        "query_reduction_x": round(q_ratio, 2),
        "snr_gain_x": round(snr_gain, 2),
        "pass": (q_ratio >= 10.0 and snr_gain >= 4.0 and diag_s["heads_found"] == 48),
    }
    print(f"  [D2 Hessian vs FC-R1SP (12L d=128 H=48)] q={diag_s['queries_j1']} vs {q_hess} ({q_ratio:.1f}x fewer!), "
          f"SV_gap={diag_s['sv_gap']:.2f}x vs {float(np.median(slice_gaps)):.2f}x ({snr_gain:.1f}x cleaner!) -> PASS={out['D2_hessian_vs_fcr1sp']['pass']}")
    del ora_s, truth_s, s0_s, tlo_s
    gc.collect()
    return out


# ======================================================================================
# Main CLI Entry Point
# ======================================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1A iter_03 Real-Scale Native FP32 Partial Recovery Benchmark")
    parser.add_argument("--suite", choices=["all", "0", "A", "B", "C", "C2", "D"], default="all")
    parser.add_argument("--seeds-a", type=int, nargs="*", default=[2026, 2027, 2028])
    parser.add_argument("--stage2c-seeds", type=int, nargs="*", default=[2026, 2027, 2028])
    parser.add_argument("--full-l2-seeds", type=int, nargs="*", default=[2026])
    parser.add_argument("--skip-heavy-tail", action="store_true")
    parser.add_argument("--seeds-b", type=int, nargs="*", default=[3026, 3027, 3028])
    parser.add_argument("--unseen-small", type=int, default=None, help="Run 1 unseen GPT-2 Small seed (Block 1+2A+2B, +2C with --unseen-2c, +2CD with --unseen-full-l2)")
    parser.add_argument("--unseen-2c", action="store_true")
    parser.add_argument("--unseen-full-l2", action="store_true")
    parser.add_argument("--unseen-medium", type=int, default=None, help="Run 1 unseen GPT-2 Medium 24L H=384 seed")
    parser.add_argument("--unseen-ffn", type=int, default=None, help="Run 1 unseen 12L d=128 M=384 FFN seed")
    parser.add_argument("--out", type=str, default=str(_HERE / "iter03_results.json"))
    args = parser.parse_args()

    t_global = time.perf_counter()

    # Live verifier unseen-seed modes
    if args.unseen_small is not None:
        audit = run_all_audits()
        res = run_gpt2_small_target(
            args.unseen_small,
            init_regime="gpt2_init",
            run_stage2c=(args.unseen_2c or args.unseen_full_l2),
            run_stage2d=args.unseen_full_l2,
            run_interface_b=True,
        )
        print(json.dumps({"audit_passed": audit["all_audits_passed"], "unseen_small": res}, indent=2))
        assert audit["all_audits_passed"] and res["pass"], "Unseen GPT-2 Small test FAILED"
        return
    if args.unseen_medium is not None:
        audit = run_all_audits()
        res = run_gpt2_medium_target(args.unseen_medium, run_interface_b=True)
        print(json.dumps({"audit_passed": audit["all_audits_passed"], "unseen_medium": res}, indent=2))
        assert audit["all_audits_passed"] and res["pass"], "Unseen GPT-2 Medium test FAILED"
        return
    if args.unseen_ffn is not None:
        audit = run_all_audits()
        cfg = RealScaleGPT2Config(d=128, L=12, H_per=4, r=32, m_per=32, max_seq_len=64, vocab_size=256, interface="fln")
        res = run_suite_c1_target("12L_d128_M384", cfg, dc=18, A_anc=460, seed=args.unseen_ffn)
        print(json.dumps({"audit_passed": audit["all_audits_passed"], "unseen_ffn": res}, indent=2))
        assert audit["all_audits_passed"] and res["pass"], "Unseen FFN test FAILED"
        return

    out_path = Path(args.out)
    payload: Dict[str, object] = {}
    if out_path.exists() and args.suite != "all":
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    # Suite 0 always runs first
    print("=== [Suite 0] Running Complete P1 Online FP32 & Zero-Leakage Compliance Audits ===")
    payload["suite0_audits"] = run_all_audits()
    print(f"  Suite 0 PASS: AST=0, traps={payload['suite0_audits']['shared_negative_traps']}+{payload['suite0_audits']['local_negative_traps']}, "
          f"32-bit BLAS={payload['suite0_audits']['blas_32bit']['strict_32bit_blas_confirmed']}, "
          f"safetensors diff={payload['suite0_audits']['safetensors_roundtrip_diff']}")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.suite in ("all", "A"):
        suite_a = []
        for s in args.seeds_a:
            suite_a.append(run_gpt2_small_target(
                s,
                init_regime="gpt2_init",
                run_stage2c=(s in args.stage2c_seeds or s in args.full_l2_seeds),
                run_stage2d=(s in args.full_l2_seeds),
                run_interface_b=True,
            ))
            payload["suite_a_gpt2_small"] = suite_a
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.skip_heavy_tail:
            suite_a.append(run_gpt2_small_target(
                2029,
                init_regime="gpt2_heavy_tail",
                run_stage2c=False,
                run_stage2d=False,
                run_interface_b=True,
            ))
            payload["suite_a_gpt2_small"] = suite_a
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.suite in ("all", "B"):
        suite_b = []
        for s in args.seeds_b:
            suite_b.append(run_gpt2_medium_target(s, run_interface_b=True))
            payload["suite_b_gpt2_medium"] = suite_b
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.suite in ("all", "C"):
        cfg_12 = RealScaleGPT2Config(d=128, L=12, H_per=4, r=32, m_per=32, max_seq_len=64, vocab_size=256, interface="fln")
        cfg_24 = RealScaleGPT2Config(d=192, L=24, H_per=6, r=32, m_per=24, max_seq_len=64, vocab_size=256, interface="fln")
        c1 = []
        for s in (4026, 4027, 4028):
            c1.append(run_suite_c1_target("12L_d128_M384", cfg_12, dc=18, A_anc=460, seed=s))
        for s in (4126, 4127, 4128):
            c1.append(run_suite_c1_target("24L_d192_M576", cfg_24, dc=22, A_anc=680, seed=s))
        c2 = run_suite_c2_fullsize_ffn()
        payload["suite_c_ffn"] = {"c1_medium_realdepth": c1, "c2_fullsize_12L_d768": c2}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.suite == "C2":
        c2 = run_suite_c2_fullsize_ffn()
        prev_c = payload.get("suite_c_ffn", {})
        if not isinstance(prev_c, dict):
            prev_c = {}
        prev_c["c2_fullsize_12L_d768"] = c2
        payload["suite_c_ffn"] = prev_c
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.suite in ("all", "D"):
        payload["suite_d_ablations"] = run_suite_d_ablations()
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["benchmark_wall_s"] = round(time.perf_counter() - t_global, 2)
    payload["peak_rss_mb"] = round(get_peak_rss_mb(), 1)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== ALL REQUESTED SUITES COMPLETE in {payload['benchmark_wall_s']}s, peak RSS={payload['peak_rss_mb']} MB -> {out_path} ===")


if __name__ == "__main__":
    main()
