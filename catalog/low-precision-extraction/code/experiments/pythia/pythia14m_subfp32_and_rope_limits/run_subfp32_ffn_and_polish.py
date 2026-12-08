"""RQ1 Part 2: Module 3 (3,072 GELU FFN R1SP, Deciles D1..D10, Anti-Parallel Pairs, Sign Acc & L_inf)
and Module 5 (Stage 4 End-to-End Multi-Scale Polish Plateau vs. B1-3 Floor under Sub-FP32 Online Oracles).

Runs on Real `EleutherAI/pythia-14m` and `Rand-MatchedRMS` across the sub-FP32 precision ladder
(pure mantissa `mant_23..mant_7`, native `fp16_pure` & `fp16_pure_scaledln`, realistic GPU AMP
`fp16_mixed` & `bf16_mixed`). Offline solving runs in FP64 on GPU; all online queries pass strictly
through `Pythia14MSubFP32Oracle` with exact quantized-input carrier accounting.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ITER_DIR = Path(__file__).resolve().parent
if (ITER_DIR / "shared_tools").exists():
    sys.path.insert(0, str(ITER_DIR))
else:
    sys.path.insert(0, str(ITER_DIR.parents[2]))
sys.path.insert(0, str(ITER_DIR))

import numpy as np
import torch

from eval_control_posthoc import (
    _cos,
    build_heldout_suite_p4,
    evaluate_assembled_full128_linf,
    evaluate_heldout_prefln,
    evaluate_stage2_ffn_full128,
    forward_canonical_prefln_np,
    load_real_pythia14m_full128_gt,
)
from prefln_oracle_helper import (
    D_FULL,
    M_TOT,
    P_CENT,
    PreFLNOracleHelper,
    extrapolator_weights,
    gelu_and_prime_fp64,
    gelu_even_psi_fp64,
    gelu_prime_and_d2_fp64,
)
from stage2_ffn import (
    _fit_1d_gelu_ridge_parallel,
    _schur_gn_r1_gpu,
    fixed_q_r1sp_gpu,
)
from stage4_polishing import (
    N_PARAMS,
    block_slices_per_head_169,
    c_to_S_t,
    make_gpu_chunks,
    pack_full128_canonical,
    run_gpu_nys_lm_gncg,
    run_gpu_perrow_lbfgs,
    S_to_c_t,
    unpack_full128_canonical,
)
from target_pythia14m_subfp32 import Pythia14MSubFP32Oracle

MODES_FFN_REAL = [
    ("mant_23",            "mant_23",    False),
    ("mant_20",            "mant_20",    False),
    ("mant_17",            "mant_17",    False),
    ("mant_14",            "mant_14",    False),
    ("mant_11",            "mant_11",    False),
    ("mant_10",            "mant_10",    False),
    ("mant_8",             "mant_8",     False),
    ("mant_7",             "mant_7",     False),
    ("fp16_pure",          "fp16_pure",  False),
    ("fp16_pure_scaledln", "fp16_pure",  True),
    ("fp16_mixed",         "fp16_mixed", False),
    ("bf16_mixed",         "bf16_mixed", False),
]

MODES_FFN_RAND = [
    ("mant_23",            "mant_23",    False),
    ("mant_20",            "mant_20",    False),
    ("mant_17",            "mant_17",    False),
    ("mant_14",            "mant_14",    False),
    ("mant_11",            "mant_11",    False),
    ("mant_10",            "mant_10",    False),
    ("mant_7",             "mant_7",     False),
    ("fp16_pure",          "fp16_pure",  False),
    ("fp16_pure_scaledln", "fp16_pure",  True),
    ("fp16_mixed",         "fp16_mixed", False),
    ("bf16_mixed",         "bf16_mixed", False),
]

MODES_S4_REAL = [
    ("mant_23",            "mant_23",    False),
    ("mant_17",            "mant_17",    False),
    ("mant_14",            "mant_14",    False),
    ("mant_10",            "mant_10",    False),
    ("fp16_pure",          "fp16_pure",  False),
    ("fp16_pure_scaledln", "fp16_pure",  True),
    ("fp16_mixed",         "fp16_mixed", False),
    ("mant_7",             "mant_7",     False),
    ("bf16_mixed",         "bf16_mixed", False),
]

MODES_S4_RAND = [
    ("mant_23",            "mant_23",    False),
    ("mant_14",            "mant_14",    False),
    ("mant_10",            "mant_10",    False),
    ("fp16_mixed",         "fp16_mixed", False),
    ("mant_7",             "mant_7",     False),
    ("bf16_mixed",         "bf16_mixed", False),
]


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _fit_log2_slope(ts: List[int], errs: List[float]) -> dict:
    xs = np.array(ts, dtype=np.float64)
    ys = np.log2(np.maximum(np.array(errs, dtype=np.float64), 1e-30))
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    r2 = 1.0 - float(np.sum((ys - pred) ** 2) / max(float(np.sum((ys - np.mean(ys)) ** 2)), 1e-30))
    return {"slope_bits_per_mant_bit": float(slope), "intercept": float(intercept), "r2": float(r2)}


def _choose_stage2_params(t_mant: int, exp_bits: int, pure_accum: bool, scaled_ln: bool):
    """Black-box Theorem-1 optimal (etas_j1, t_step) for 1st-order central-diff J_1 R1SP:
    e_G0 ~ u^{2/3} -> t* ~ e_G0^{1/3} ~ u^{2/9}, optimal J_1 error ~ u^{4/9}.
    """
    if exp_bits == 5 and pure_accum and not scaled_ln:
        etas = (8.0, 16.0)
    elif exp_bits == 5 and pure_accum and scaled_ln:
        etas = (16.0, 32.0)
    else:
        eta_hi = max(12.0, min(96.0, round(96.0 * (2.0 ** ((t_mant - 23.0) / 3.0)))))
        eta_lo = max(6.0, round(eta_hi / 2.0))
        etas = (float(eta_lo), float(eta_hi))
    t_scale = 2.0 ** (2.0 * (23.0 - t_mant) / 9.0)
    if not pure_accum:
        t_scale *= 0.65
    t_step = float(min(0.28, max(0.02, 0.02 * t_scale)))
    return etas, t_step


def _eval_j1_batched(orc: Pythia14MSubFP32Oracle, basis_T: np.ndarray, Z_anc: np.ndarray, T_in: np.ndarray, etas: Sequence[float], t_step: float) -> np.ndarray:
    """Exact Stage-2A J_1 finite difference with large GPU batching (bs=80 -> 8320 tokens/call)."""
    N_a, p = Z_anc.shape
    k_in = T_in.shape[1]
    d = basis_T.shape[1]
    w_ex = extrapolator_weights(etas, order=0)
    sc = 1.0 / math.sqrt(1.0 + t_step * t_step)
    den = 2.0 * t_step * sc * math.sqrt(d)
    delta_in = (t_step * math.sqrt(d)) * T_in.T  # (k_in, p)
    Y = np.zeros((d * k_in, N_a), dtype=np.float64)
    bs_max = 80
    for wi, eta in zip(w_ex, etas):
        for s in range(0, N_a, bs_max):
            e = min(N_a, s + bs_max)
            bs = e - s
            za_blk = Z_anc[s:e]
            Zp = sc * (za_blk[:, None, :] + delta_in[None, :, :])
            Zm = sc * (za_blk[:, None, :] - delta_in[None, :, :])
            Zb = np.concatenate([Zp.reshape(bs * k_in, p), Zm.reshape(bs * k_in, p)], axis=0)
            q_in = orc.quantize_input((float(eta) * (Zb @ basis_T))[:, None, :])
            y_out = orc.forward_batch(q_in)[:, 0, :].astype(np.float64)
            ge = y_out - q_in[:, 0, :].astype(np.float64)
            D_full = (ge[: bs * k_in].reshape(bs, k_in, d) - ge[bs * k_in :].reshape(bs, k_in, d)) / den
            Y[:, s:e] += wi * D_full.transpose(0, 2, 1).reshape(bs, d * k_in).T
    return Y


def _exact_j1_gt(Z_anc: np.ndarray, T_in: np.ndarray, gt: dict) -> np.ndarray:
    """Exact analytic FP64 Jacobian J_1(z) = M_OV^sum T_in + sum_j GELU'(w_j^T z + b_j) a_j (w_j^T T_in)."""
    N_a = len(Z_anc)
    d, k_in = D_FULL, T_in.shape[1]
    W_all, b_all, A_all = gt["W_all"], gt["b_all"], gt["A_full_all"]
    WT = W_all @ T_in  # (3072, k_in)
    gp = gelu_prime_and_d2_fp64(Z_anc @ W_all.T + b_all[None, :])[0]  # (N_a, 3072)
    # Build Y_exact: (d*k_in, N_a) via B_gt @ gp.T + M_sum_T
    dev = torch.device("cuda")
    with torch.no_grad():
        A_t = torch.from_numpy(A_all).to(dev, dtype=torch.float64)      # (3072, 128)
        WT_t = torch.from_numpy(WT).to(dev, dtype=torch.float64)        # (3072, 52)
        gp_t = torch.from_numpy(gp).to(dev, dtype=torch.float64)        # (N_a, 3072)
        # Y_ffn[:, a] = vec(A^T diag(gp[a]) WT)
        B_t = (A_t.unsqueeze(2) * WT_t.unsqueeze(1)).reshape(M_TOT, d * k_in)  # (3072, 6656)
        Y_ffn = (B_t.T @ gp_t.T).cpu().numpy()
    M_sum = sum(h["M_ov_full"] for h in gt["heads"]) @ T_in  # (128, 52)
    return Y_ffn + M_sum.ravel()[:, None]


def run_module3_ffn_atlas(wdir: Path, gt: dict, modes, label: str, existing_per_mode: dict | None = None, only_keys: set | None = None) -> dict:
    dev = torch.device("cuda")
    rng = np.random.default_rng(202612)
    d, p, m = D_FULL, P_CENT, M_TOT
    dc, k_in, N_a = 26, 52, 4400
    Q_sp, _ = np.linalg.qr(rng.standard_normal((p, p)))
    S_bas = Q_sp[:, :dc]
    T_in = Q_sp[:, dc : dc + k_in]
    T_rest = Q_sp[:, dc + k_in :]
    ST_in = Q_sp[:, : dc + k_in]
    k_rest = T_rest.shape[1]

    U_a = rng.standard_normal((N_a, dc))
    U_a *= math.sqrt(d) / np.linalg.norm(U_a, axis=1, keepdims=True)
    Z_anc = U_a @ S_bas.T

    # Exact FP64 J_1 reference (on first 160 anchors for fast SNR check + centered full reference)
    Y_gt_sub = _exact_j1_gt(Z_anc[:160], T_in, gt)
    Y_gt_sub_c = Y_gt_sub - Y_gt_sub.mean(axis=1, keepdims=True)
    y_sub_norm = float(np.linalg.norm(Y_gt_sub_c))
    M_ov_sum_gt = sum(h["M_ov_full"] for h in gt["heads"])

    # Strength deciles for GT neurons (D1 = strongest 10%, D10 = weakest 10%)
    gt_strength = np.linalg.norm(gt["A_full_all"], axis=1) * np.linalg.norm(gt["W_all"], axis=1)
    dec_order = np.argsort(-gt_strength)
    dec_bins = np.array_split(dec_order, 10)
    # Layer-3 anti-parallel pairs (cos <= -0.75)
    W3 = gt["layers"][3]["W2"]
    W3n = W3 / np.linalg.norm(W3, axis=1, keepdims=True)
    G3 = W3n @ W3n.T
    iu3, ju3 = np.where(np.triu(G3, k=1) <= -0.75)
    ap3_global = sorted({3 * 512 + int(x) for x in iu3} | {3 * 512 + int(x) for x in ju3})

    per_mode = dict(existing_per_mode) if existing_per_mode else {}

    for key, m_name, sc_ln in modes:
        if only_keys is not None and key not in only_keys and key in per_mode:
            continue
        t0 = time.perf_counter()
        orc = Pythia14MSubFP32Oracle(wdir, m_name, device="cuda", scaled_var_for_fp16=sc_ln, model_label=label)
        basis_T = gt["basis"].T.copy()

        # 1. Compare J_1 relative error on 160 anchors: fixed iter_08 (48,96, t=0.02) vs Theorem-1 adapted (etas*, t*)
        Y_fix_sub = _eval_j1_batched(orc, basis_T, Z_anc[:160], T_in, (48.0, 96.0), 0.02)
        if np.all(np.isfinite(Y_fix_sub)):
            j1_rel_fixed = float(np.linalg.norm((Y_fix_sub - Y_fix_sub.mean(axis=1, keepdims=True)) - Y_gt_sub_c) / y_sub_norm)
        else:
            j1_rel_fixed = float("inf")

        etas_ad, t_ad = _choose_stage2_params(orc.mode.t_mant, orc.mode.exp_bits, orc.mode.pure_accum, sc_ln)
        Y_ad_sub = _eval_j1_batched(orc, basis_T, Z_anc[:160], T_in, etas_ad, t_ad)
        if np.all(np.isfinite(Y_ad_sub)):
            j1_rel_adapt = float(np.linalg.norm((Y_ad_sub - Y_ad_sub.mean(axis=1, keepdims=True)) - Y_gt_sub_c) / y_sub_norm)
        else:
            j1_rel_adapt = float("inf")

        # 2. Full N_a=3840 Stage 2A + 2B (Pass 1 + Functional Deflation Pass 2) + 2C + 2D!
        Y = _eval_j1_batched(orc, basis_T, Z_anc, T_in, etas_ad, t_ad)
        if not np.all(np.isfinite(Y)) or float(np.linalg.norm(Y)) < 1e-12:
            per_mode[key] = {
                "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
                "etas_adapt": list(etas_ad), "t_adapt": t_ad,
                "j1_rel_fixed_iter08": j1_rel_fixed, "j1_rel_adapted": j1_rel_adapt,
                "s3072_over_noise": 0.0, "u95": 0, "u90": 0, "u80": 0,
                "deciles_u90": [0.0] * 10, "ap_l3_u90": 0, "ap_l3_total": len(ap3_global),
                "sign_acc_W": 0.0, "sign_acc_A": 0.0, "elapsed_sec": float(time.perf_counter() - t0),
            }
            del orc
            torch.cuda.empty_cache()
            continue

        Y_mean = Y.mean(axis=1).copy()
        Y -= Y_mean[:, None]
        Y_t = torch.from_numpy(Y).to(dev, dtype=torch.float64)
        evals_t, evecs_t = torch.linalg.eigh(Y_t.T @ Y_t)
        evals_t, evecs_t = evals_t.flip(0), evecs_t.flip(1)
        s_vals = torch.sqrt(torch.clamp(evals_t, min=0.0)).cpu().numpy()
        noise_med = float(np.median(s_vals[m + 20 : N_a - 50]))
        s3072_ratio = float(s_vals[m - 1] / max(noise_med, 1e-30))
        # Count how many singular values sit above 1.5x noise floor (effective spectral rank!)
        eff_rank_above_1p5 = int(np.sum(s_vals[:m] > 1.5 * noise_med))

        Q_full_t = Y_t @ (evecs_t[:, :m] / torch.clamp(torch.sqrt(torch.clamp(evals_t[:m], min=0.0)), min=1e-30).unsqueeze(0))
        Q_full_t, _ = torch.linalg.qr(Q_full_t, mode="reduced")
        Q_full = Q_full_t.cpu().numpy()
        del Q_full_t, evals_t, evecs_t, Y_t
        torch.cuda.empty_cache()

        # Pass 1 R1SP: match stage2_ffn.py batch_size=192 with ample wall-clock cap (900s) so R1SP stops
        # ONLY on natural convergence or 3,072/3,072 (never truncated by GPU contention!)
        tau_acc = 0.980 if s3072_ratio >= 1.45 else (0.940 if eff_rank_above_1p5 >= 400 else 0.900)
        tb_r1sp = 900.0 if eff_rank_above_1p5 >= 400 else (120.0 if eff_rank_above_1p5 >= 50 else 30.0)
        mr_r1sp = 400 if eff_rank_above_1p5 >= 400 else 80
        u1, w1, s1 = fixed_q_r1sp_gpu(
            Q_full, d, k_in, max_units=m, max_rounds=mr_r1sp, batch_size=192,
            tau_accept=tau_acc, tau_dedup=0.965, seed=202654, time_budget_sec=tb_r1sp, verbose=False,
        )
        n_ext = len(u1)
        if n_ext == 0:
            per_mode[key] = {
                "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
                "etas_adapt": list(etas_ad), "t_adapt": t_ad,
                "j1_rel_fixed_iter08": j1_rel_fixed, "j1_rel_adapted": j1_rel_adapt,
                "s3072_over_noise": s3072_ratio, "eff_rank_above_1p5": eff_rank_above_1p5,
                "n_extracted": n_ext, "u95": 0, "u90": 0, "u80": 0, "u90_pct": 0.0,
                "deciles_u90": [0.0] * 10, "ap_l3_u90": 0, "ap_l3_total": len(ap3_global),
                "sign_acc_W": 0.0, "sign_acc_A": 0.0, "elapsed_sec": float(time.perf_counter() - t0),
            }
            print(
                f"  [FFN {label:8s} {key:18s}] J1_fix={j1_rel_fixed:.2e} ad={j1_rel_adapt:.2e} | "
                f"s3072/n={s3072_ratio:5.2f}x (r>1.5={eff_rank_above_1p5:4d}) | u90=   0/3072 (  0.0%) n_ext=0 ({per_mode[key]['elapsed_sec']:.1f}s)"
            )
            del orc, Q_full, Y
            torch.cuda.empty_cache()
            continue

        # 1D GELU' ridge & exact sign/scale closure (Step 2C) on recovered units
        B_ext = np.empty((d * k_in, n_ext), dtype=np.float64)
        for j in range(n_ext):
            B_ext[:, j] = np.outer(u1[j], w1[j]).ravel()
        B_t = torch.from_numpy(B_ext).to(dev, dtype=torch.float64)
        Y_t = torch.from_numpy(Y).to(dev, dtype=torch.float64)
        G_bb = B_t.T @ B_t + 1e-6 * torch.eye(n_ext, dtype=torch.float64, device=dev)
        C_act = torch.linalg.solve(G_bb, B_t.T @ Y_t).cpu().numpy()
        ym_t = torch.from_numpy(Y_mean - (M_ov_sum_gt @ T_in).ravel()).to(dev, dtype=torch.float64)
        c_mean = torch.linalg.solve(G_bb, B_t.T @ ym_t).cpu().numpy()
        del B_t, G_bb, Y_t, ym_t, B_ext, Y, Q_full
        torch.cuda.empty_cache()

        wS_raw, b_raw, al_raw, r2_rec = _fit_1d_gelu_ridge_parallel(U_a, C_act, max_workers=4)
        del C_act

        # G_0(Z_anc) for even-part Hadamard scale & exact sign closure
        G0_full = np.zeros((N_a, d), dtype=np.float64)
        w_ex = extrapolator_weights(etas_ad, order=0)
        Zf = Z_anc @ basis_T
        for wi, eta in zip(w_ex, etas_ad):
            q_in = orc.quantize_input((float(eta) * Zf)[:, None, :])
            y_out = orc.forward_batch(q_in)[:, 0, :].astype(np.float64)
            G0_full += wi * (y_out - q_in[:, 0, :].astype(np.float64))

        Q_lin_a, _ = np.linalg.qr(np.column_stack([np.ones(N_a), U_a]), mode="reduced")
        G0_nl = G0_full - Q_lin_a @ (Q_lin_a.T @ G0_full)
        Psi_nl = gelu_even_psi_fp64(U_a @ wS_raw.T + b_raw[None, :])
        Psi_nl -= Q_lin_a @ (Q_lin_a.T @ Psi_nl)

        clean_b = (s1 >= 0.90) & (r2_rec >= 0.60)
        idx_c = np.where(clean_b)[0]
        beta_rec = np.zeros(n_ext, dtype=np.float64)
        if len(idx_c) > 0:
            Psi_c_t = torch.from_numpy(Psi_nl[:, idx_c]).to(dev, dtype=torch.float64)
            u_c_t = torch.from_numpy(u1[idx_c]).to(dev, dtype=torch.float64)
            G0_nl_t = torch.from_numpy(G0_nl).to(dev, dtype=torch.float64)
            H_beta = (Psi_c_t.T @ Psi_c_t) * (u_c_t @ u_c_t.T)
            g_beta = torch.sum(Psi_c_t * (G0_nl_t @ u_c_t.T), dim=0)
            H_beta = H_beta + torch.diag(torch.clamp(1e-5 * torch.diag(H_beta), min=1e-6))
            beta_rec[idx_c] = torch.linalg.solve(H_beta, g_beta).cpu().numpy()
            del Psi_c_t, u_c_t, G0_nl_t, H_beta, g_beta
        idx_t = np.where(~clean_b)[0]
        if len(idx_t) > 0:
            G0_res = G0_nl - (Psi_nl[:, idx_c] * beta_rec[idx_c][None, :]) @ u1[idx_c] if len(idx_c) > 0 else G0_nl
            Psi_t = Psi_nl[:, idx_t]
            beta_rec[idx_t] = np.sum(Psi_t * (G0_res @ u1[idx_t].T), axis=0) / np.maximum(np.sum(Psi_t * Psi_t, axis=0), 1e-12)
        del Psi_nl, G0_nl, G0_full
        torch.cuda.empty_cache()

        e_plus = np.mean(gelu_prime_and_d2_fp64(U_a @ wS_raw.T + b_raw[None, :])[0], axis=0)
        s_flip = np.where(np.abs(c_mean - al_raw * e_plus) <= np.abs(c_mean + al_raw * (1.0 - e_plus)), 1.0, -1.0)
        wS_signed = s_flip[:, None] * wS_raw
        b_signed = s_flip * b_raw
        A_signed = beta_rec[:, None] * u1
        safe_beta = np.where(np.abs(beta_rec) > 1e-4, beta_rec, np.where(beta_rec >= 0.0, 1e-4, -1e-4))
        wT_signed = ((s_flip * al_raw) / safe_beta)[:, None] * w1

        # Match recovered (u1, w1) in (R^128, R^52) against GT (A_full, W_all @ T_in) -> exact recall, deciles, AP, signs, L_inf!
        At_u = gt["A_full_all"] / np.linalg.norm(gt["A_full_all"], axis=1, keepdims=True)
        WT_gt = gt["W_all"] @ T_in
        WT_u = WT_gt / np.linalg.norm(WT_gt, axis=1, keepdims=True)
        WS_gt = gt["W_all"] @ S_bas
        ov_mat = np.abs(u1 @ At_u.T) * np.abs(w1 @ WT_u.T)  # (n_ext, 3072)
        # 1-to-1 greedy matching
        order_f = np.argsort(-ov_mat.ravel())
        used_r, used_t = set(), set()
        gt_best_ov = np.zeros(m, dtype=np.float64)
        gt_match_r = np.full(m, -1, dtype=np.int64)
        for fi in order_f:
            ri, ti = int(fi // m), int(fi % m)
            if ri in used_r or ti in used_t:
                continue
            used_r.add(ri); used_t.add(ti)
            gt_best_ov[ti] = float(ov_mat[ri, ti])
            gt_match_r[ti] = ri
            if len(used_r) == min(n_ext, m):
                break

        u95 = int(np.sum(gt_best_ov >= 0.95))
        u90 = int(np.sum(gt_best_ov >= 0.90))
        u80 = int(np.sum(gt_best_ov >= 0.80))
        dec_u90 = [float(np.mean(gt_best_ov[b] >= 0.90)) for b in dec_bins]
        ap_u90 = int(sum(1 for ti in ap3_global if gt_best_ov[ti] >= 0.90))

        # Signs & L_inf on matched (>=0.90) units
        m90_t = np.where(gt_best_ov >= 0.90)[0]
        if len(m90_t) > 0:
            m90_r = gt_match_r[m90_t]
            sgn_A = float(np.mean(np.sum(A_signed[m90_r] * gt["A_full_all"][m90_t], axis=1) > 0.0))
            sgn_W = float(np.mean(np.sum(wT_signed[m90_r] * WT_gt[m90_t], axis=1) > 0.0))
            A_linf_med = float(np.median(np.max(np.abs(A_signed[m90_r] - gt["A_full_all"][m90_t]), axis=1)))
            b_linf_med = float(np.median(np.abs(b_signed[m90_r] - gt["b_all"][m90_t])))
            w78_rec = np.hstack([wS_signed[m90_r], wT_signed[m90_r]])
            w78_gt = np.hstack([WS_gt[m90_t], WT_gt[m90_t]])
            W78_linf_med = float(np.median(np.max(np.abs(w78_rec - w78_gt), axis=1)))
        else:
            sgn_A = sgn_W = 0.0
            A_linf_med = b_linf_med = W78_linf_med = float("inf")

        per_mode[key] = {
            "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
            "etas_adapt": list(etas_ad), "t_adapt": t_ad,
            "j1_rel_fixed_iter08": j1_rel_fixed,
            "j1_rel_adapted": j1_rel_adapt,
            "s3072_over_noise": s3072_ratio,
            "eff_rank_above_1p5": eff_rank_above_1p5,
            "n_extracted": n_ext,
            "u95": u95, "u90": u90, "u80": u80,
            "u90_pct": float(100.0 * u90 / m),
            "deciles_u90": dec_u90,
            "ap_l3_u90": ap_u90, "ap_l3_total": len(ap3_global),
            "sign_acc_W": sgn_W, "sign_acc_A": sgn_A,
            "A_linf_med_matched90": A_linf_med,
            "W78_linf_med_matched90": W78_linf_med,
            "b_linf_med_matched90": b_linf_med,
            "elapsed_sec": float(time.perf_counter() - t0),
        }
        print(
            f"  [FFN {label:8s} {key:18s}] J1_fix={j1_rel_fixed:.2e} ad={j1_rel_adapt:.2e} | "
            f"s3072/n={s3072_ratio:5.2f}x (r>1.5={eff_rank_above_1p5:4d}) | u90={u90:4d}/3072 ({100*u90/m:5.1f}%) "
            f"D1={100*dec_u90[0]:4.0f}% D5={100*dec_u90[4]:4.0f}% D10={100*dec_u90[9]:4.0f}% | "
            f"AP={ap_u90:2d}/{len(ap3_global)} | sgnW/A={100*sgn_W:4.1f}%/{100*sgn_A:4.1f}% ({per_mode[key]['elapsed_sec']:.1f}s)"
        )
        del orc
        torch.cuda.empty_cache()

    # Order per_mode canonically according to `modes` and fit log2 slope over all mant_* entries
    ordered = {k: per_mode[k] for k, _, _ in modes if k in per_mode}
    mant_ts = [ordered[k]["t_mant"] for k in ordered if k.startswith("mant_") and ordered[k].get("j1_rel_adapted") is not None and math.isfinite(ordered[k]["j1_rel_adapted"])]
    mant_j1_errs = [ordered[k]["j1_rel_adapted"] for k in ordered if k.startswith("mant_") and ordered[k].get("j1_rel_adapted") is not None and math.isfinite(ordered[k]["j1_rel_adapted"])]
    slope_j1 = _fit_log2_slope(mant_ts, mant_j1_errs) if len(mant_ts) >= 3 else {}
    print(f"  >> [{label}] J_1 R1SP Empirical log2 slope = {slope_j1.get('slope_bits_per_mant_bit', 0):.4f} (Theorem 1 predicts -0.4444, R^2={slope_j1.get('r2', 0):.5f})")
    return {"per_mode": ordered, "j1_scaling_slope": slope_j1}


def _build_subfp32_stage4_pool(orc: Pythia14MSubFP32Oracle, specs, angles, seed: int, dev: torch.device):
    rng = np.random.default_rng(seed)
    raw = []
    w_sum = 0.0
    for n_len, cnt, modes_s in specs:
        Xb = np.empty((cnt, n_len, D_FULL), dtype=np.float32)
        for i in range(cnt):
            sc, sh = modes_s[i % len(modes_s)]
            Xb[i] = (rng.standard_normal((n_len, D_FULL)) * sc + sh).astype(np.float32)
        # Exact online quantized inputs!
        Xq = orc.quantize_input(Xb)
        Yb = np.empty((cnt, n_len, D_FULL), dtype=np.float64)
        step = max(1, 4096 // n_len)
        for s in range(0, cnt, step):
            e = min(cnt, s + step)
            Yb[s:e] = orc.forward_batch(Xq[s:e]).astype(np.float64)
        inv_y2 = 1.0 / np.maximum(np.sum(Yb * Yb, axis=(1, 2)), 1e-6)
        wb_raw = float(n_len) * inv_y2
        w_sum += float(cnt * n_len)
        raw.append((Xq, Yb, wb_raw, cnt, n_len))
    chunks, probes = [], []
    for Xq, Yb, wb_raw, cnt, n_len in raw:
        wb = wb_raw / w_sum
        mtc = 4096 if n_len <= 128 else (1024 if n_len >= 1024 else 2048)
        chunks.extend(make_gpu_chunks(Xq, Yb, wb, dev, max_tokens_per_chunk=mtc, angles=angles))
        kp = max(2, min(cnt, max(4, cnt // 6)))
        probes.extend(make_gpu_chunks(Xq[:kp], Yb[:kp], wb[:kp] * (float(cnt) / float(kp)), dev, max_tokens_per_chunk=mtc, angles=angles))
    return chunks, probes


def run_module5_stage4_plateau(wdir: Path, gt: dict, modes, label: str, init_pert: float = 0.005) -> dict:
    """Measure true online-precision-limited Stage 4 polish plateau from a standardized 0.5% local-basin
    warm start against each strict sub-FP32 online oracle (with unrestricted offline GPU FP64 solving).
    Shows both downward convergence toward the B1-3 floor at high/medium precision and upward structural
    rounding-bias drift at ultra-low precision (mant_10 / mant_7 / bf16_mixed).
    """
    dev = torch.device("cuda")
    basis = gt["basis"]
    angles = gt["angles"]
    U_t = torch.from_numpy(basis).to(dev, dtype=torch.float64)
    U_T = U_t.T.contiguous()
    slices, c_slices = block_slices_per_head_169()

    theta_gt = pack_full128_canonical(gt["layers"])
    # Standardized local-basin blockwise isotropic Gaussian warm start (identical across all precision modes!)
    rng_init = np.random.default_rng(202655)
    theta_init = theta_gt.copy()
    for s0, s1, _, _ in slices:
        blk = theta_gt[s0:s1]
        rms_b = max(float(np.sqrt(np.mean(blk * blk))), 1e-4)
        theta_init[s0:s1] += rng_init.standard_normal(s1 - s0) * (init_pert * rms_b)

    # Compact multi-scale synthetic Stage 4 pool (~48K tokens covering n=1..1024 & low/high scales)
    modes_hi = ((0.60, 0.0), (1.0, 0.0), (1.5, 0.0))
    modes_mix = ((0.03, 0.0), (0.15, 0.0), (0.60, 0.0), (1.0, 0.0))
    specs_tr = [
        (1,    8000, modes_mix),
        (2,    3000, modes_hi),
        (16,   600,  modes_mix),
        (64,   120,  modes_hi),
        (256,  32,   modes_hi),
        (1024, 12,   modes_hi),
    ]
    specs_val_hi = [(16, 32, ((1.0, 0.0),))]
    specs_val_long = [(1024, 4, ((1.0, 0.0),))]

    # Fixed unseen test cases (evaluated against exact FP64 GT so we compare apples-to-apples!)
    rng_ho = np.random.default_rng(99999)
    ho_specs = [
        ("n16_random",  16,   4, 1.00, "random"),
        ("n256_random", 256,  2, 1.00, "random"),
        ("n1024_long",  1024, 4, 1.00, "random"),
        ("n16_sv002",   16,   4, 0.02, "random"),
        ("n16_realtok", 16,   4, 0.00, "realtok"),
    ]
    cases_fp64 = []
    for nm, n_l, bs, sc, md in ho_specs:
        if md == "random":
            X = (rng_ho.standard_normal((bs, n_l, D_FULL)) * sc).astype(np.float32)
        else:
            ids = rng_ho.integers(0, len(gt["E_in_f32"]), size=(bs, n_l))
            X = gt["E_in_f32"][ids].copy()
        Y64 = forward_canonical_prefln_np(gt["layers"], basis, X, dtype=np.float64, angles=angles)
        cases_fp64.append((nm, md, X, Y64))

    # Measure initial warm-start baseline against exact FP64 GT
    layers_init = unpack_full128_canonical(theta_init, basis)
    linf_init = evaluate_assembled_full128_linf(layers_init, gt)
    ho_init = evaluate_heldout_prefln(layers_init, gt, cases_fp64, also_fp32_native=False, also_b13_floor=False)
    init_baseline = {
        "init_pert": init_pert,
        "key_blocks_linf": {k: linf_init["per_block"][k]["max_abs"] for k in ("M_OV", "M_1", "M_200", "W_eff", "A_eff", "b_eff", "c_p", "bk_C3")},
        "heldout_vs_exact_fp64": {
            nm: {"rec_fp64_rel_L2": ho_init[nm]["rel_L2_fp64"], "top1": ho_init[nm].get("posthoc_top1_fp64")}
            for nm, _, _, _ in cases_fp64
        },
    }
    print(
        f"  [S4 {label:8s} INIT ({100*init_pert:.1f}%)] "
        f"OV={init_baseline['key_blocks_linf']['M_OV']:.2e} W={init_baseline['key_blocks_linf']['W_eff']:.2e} "
        f"n16={init_baseline['heldout_vs_exact_fp64']['n16_random']['rec_fp64_rel_L2']:.2e} "
        f"n1024={init_baseline['heldout_vs_exact_fp64']['n1024_long']['rec_fp64_rel_L2']:.2e} "
        f"sv002={init_baseline['heldout_vs_exact_fp64']['n16_sv002']['rec_fp64_rel_L2']:.2e}"
    )

    out = {"_init_baseline": init_baseline}
    for key, m_name, sc_ln in modes:
        t0 = time.perf_counter()
        orc = Pythia14MSubFP32Oracle(wdir, m_name, device="cuda", scaled_var_for_fp16=sc_ln, model_label=label)
        ch_tr, pr_tr = _build_subfp32_stage4_pool(orc, specs_tr, angles, seed=202670, dev=dev)
        val_hi, _ = _build_subfp32_stage4_pool(orc, specs_val_hi, angles, seed=202671, dev=dev)
        val_long, _ = _build_subfp32_stage4_pool(orc, specs_val_long, angles, seed=202672, dev=dev)
        # Measure B1-3 floor on the exact unseen test cases under this oracle
        b13_u = {}
        for nm, _, X, Y64 in cases_fp64:
            Yq = orc.forward_batch(orc.quantize_input(X)).astype(np.float64)
            b13_u[nm] = float(np.linalg.norm(Yq - Y64) / max(float(np.linalg.norm(Y64)), 1e-30)) if np.all(np.isfinite(Yq)) else float("inf")

        all_finite = all(bool(torch.isfinite(ch["Y"]).all().item()) for ch in ch_tr)
        if not all_finite:
            out[key] = {
                "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
                "nonfinite_training_pool": True,
                "internal_overflow_events": orc.internal_overflow_events,
                "silent_zero_ln_events": orc.silent_zero_ln_events,
                "heldout_vs_exact_fp64": {
                    nm: {"rec_fp64_rel_L2": float("inf"), "online_b13_rel_L2": b13_u[nm], "top1": None}
                    for nm, _, _, _ in cases_fp64
                },
                "elapsed_sec": float(time.perf_counter() - t0),
            }
            print(
                f"  [S4 {label:8s} {key:18s}] NON-FINITE OVERFLOW IN TRAINING POOL "
                f"(ovf={orc.internal_overflow_events}, sz={orc.silent_zero_ln_events}, "
                f"B13 n16={b13_u['n16_random']:.2e}, n1024={b13_u['n1024_long']:.2e})"
            )
            del orc, ch_tr, pr_tr, val_hi, val_long
            torch.cuda.empty_cache()
            gc.collect()
            continue

        th_S = c_to_S_t(torch.from_numpy(theta_init.copy()).to(dev, dtype=torch.float64), c_slices)
        # Phase A: Per-row GN-scaled L-BFGS (140 iters, 120s cap on uncontested GPU)
        th_S, f0, f1, it1 = run_gpu_perrow_lbfgs(
            th_S, U_t, U_T, ch_tr, pr_tr, val_hi, val_hi, val_long, c_slices,
            active_idx_np=None, use_cauchy=False, max_iters=140, m_hist=120, n_probes=16,
            time_budget_sec=120.0, log_every=70, seed=202673, verbose=False, label=f"S4-{key}",
        )
        # Phase B: 2nd-order Nystrom-PCG polish (3 outer steps, r_nys=160, 120s cap)
        th_S, _, f2 = run_gpu_nys_lm_gncg(
            th_S, U_t, U_T, ch_tr, pr_tr, val_hi, val_hi, val_long, c_slices,
            active_idx_np=None, r_nys=160, max_outer=3, cg_schedule=(60, 80, 100),
            cg_rel_tol=0.01, lam_init=1e-4, lam_min=1e-6, refresh_nys_every=0, time_budget_sec=120.0,
            seed=202674, verbose=False, label=f"S4Nys-{key}",
        )
        layers_pol = unpack_full128_canonical(S_to_c_t(th_S, c_slices).cpu().numpy(), basis)
        linf = evaluate_assembled_full128_linf(layers_pol, gt)
        ho_eval = evaluate_heldout_prefln(layers_pol, gt, cases_fp64, also_fp32_native=False, also_b13_floor=False)

        pb = linf["per_block"]
        tt = linf["three_tier_taxonomy"]
        out[key] = {
            "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
            "train_rms_init": float(math.sqrt(max(2.0 * f0, 0.0))),
            "train_rms_final": float(math.sqrt(max(2.0 * f2, 0.0))),
            "tier1_max": tt["tier1_nondegenerate_core"]["max_abs"],
            "tier1_block": tt["tier1_nondegenerate_core"]["block"],
            "tier2_max": tt["tier2_operational_quotient_lag200"]["max_abs"],
            "tier2_block": tt["tier2_operational_quotient_lag200"]["block"],
            "tier3_max": tt["tier3_ultraslow_elementary"]["max_abs"],
            "tier3_block": tt["tier3_ultraslow_elementary"]["block"],
            "key_blocks_linf": {
                k: pb[k]["max_abs"] for k in ("M_OV", "M_1", "M_200", "W_eff", "A_eff", "b_eff", "c_p", "bk_C3")
            },
            "heldout_vs_exact_fp64": {
                nm: {"rec_fp64_rel_L2": ho_eval[nm]["rel_L2_fp64"], "online_b13_rel_L2": b13_u[nm],
                     "top1": ho_eval[nm].get("posthoc_top1_fp64")}
                for nm, _, _, _ in cases_fp64
            },
            "elapsed_sec": float(time.perf_counter() - t0),
        }
        print(
            f"  [S4 {label:8s} {key:18s}] T1={tt['tier1_nondegenerate_core']['max_abs']:.2e} "
            f"T2={tt['tier2_operational_quotient_lag200']['max_abs']:.2e} T3={tt['tier3_ultraslow_elementary']['max_abs']:.2e} | "
            f"OV={pb['M_OV']['max_abs']:.2e} W={pb['W_eff']['max_abs']:.2e} b={pb['b_eff']['max_abs']:.2e} | "
            f"n16={ho_eval['n16_random']['rel_L2_fp64']:.2e}(B13={b13_u['n16_random']:.2e}) "
            f"n1024={ho_eval['n1024_long']['rel_L2_fp64']:.2e} rtT1={100*(ho_eval['n16_realtok'].get('posthoc_top1_fp64') or 0):.1f}% ({out[key]['elapsed_sec']:.1f}s)"
        )
        del orc, ch_tr, pr_tr, val_hi, val_long, th_S
        torch.cuda.empty_cache()
        gc.collect()

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-m3", action="store_true")
    ap.add_argument("--skip-m5", action="store_true")
    ap.add_argument("--m3-resume", action="store_true", help="Load existing rq1_s3_stage2_ffn.json and rerun only --m3-rerun-* keys plus missing keys")
    ap.add_argument("--m3-rerun-real", type=str, default="", help="Comma-separated Real14M keys to rerun when --m3-resume is set")
    ap.add_argument("--m3-rerun-rand", type=str, default="", help="Comma-separated RandMRMS keys to rerun when --m3-resume is set")
    ap.add_argument("--m5-init-pert", type=float, default=0.005)
    args = ap.parse_args()

    t0 = time.perf_counter()
    res_dir = ITER_DIR / "results"
    res_dir.mkdir(exist_ok=True)
    real_dir = ITER_DIR / "weights_pythia14m"
    rand_dir = ITER_DIR / "random_targets" / "rand_matched_rms"
    gt_real = load_real_pythia14m_full128_gt(real_dir)
    gt_rand = load_real_pythia14m_full128_gt(rand_dir)

    if not args.skip_m3:
        print("=== RQ1 MODULE 3: STAGE 2 (3,072 GELU FFN R1SP, DECILES, ANTI-PARALLEL, SIGNS) ===")
        s3_path = res_dir / "rq1_s3_stage2_ffn.json"
        prev = json.loads(s3_path.read_text(encoding="utf-8")) if (args.m3_resume and s3_path.exists()) else {}
        prev_real = prev.get("real_pythia14m", {}).get("per_mode") if args.m3_resume else None
        prev_rand = prev.get("rand_matched_rms", {}).get("per_mode") if args.m3_resume else None
        rk_real = {k.strip() for k in args.m3_rerun_real.split(",") if k.strip()} if args.m3_resume else None
        rk_rand = {k.strip() for k in args.m3_rerun_rand.split(",") if k.strip()} if args.m3_resume else None

        ffn_real = run_module3_ffn_atlas(real_dir, gt_real, MODES_FFN_REAL, "Real14M", existing_per_mode=prev_real, only_keys=rk_real)
        s3_path.write_text(
            json.dumps(_sanitize_json({"real_pythia14m": ffn_real, **({"rand_matched_rms": prev["rand_matched_rms"]} if "rand_matched_rms" in prev else {})}), indent=2),
            encoding="utf-8",
        )
        ffn_rand = run_module3_ffn_atlas(rand_dir, gt_rand, MODES_FFN_RAND, "RandMRMS", existing_per_mode=prev_rand, only_keys=rk_rand)
        s3_path.write_text(
            json.dumps(_sanitize_json({"real_pythia14m": ffn_real, "rand_matched_rms": ffn_rand}), indent=2), encoding="utf-8"
        )

    if not args.skip_m5:
        print(f"\n=== RQ1 MODULE 5: STAGE 4 END-TO-END POLISH PLATEAU VS B1-3 FLOOR (init_pert={args.m5_init_pert}) ===")
        s4_real = run_module5_stage4_plateau(real_dir, gt_real, MODES_S4_REAL, "Real14M", init_pert=args.m5_init_pert)
        (res_dir / "rq1_s5_stage4_plateau.json").write_text(
            json.dumps(_sanitize_json({"real_pythia14m": s4_real}), indent=2), encoding="utf-8"
        )
        s4_rand = run_module5_stage4_plateau(rand_dir, gt_rand, MODES_S4_RAND, "RandMRMS", init_pert=args.m5_init_pert)
        (res_dir / "rq1_s5_stage4_plateau.json").write_text(
            json.dumps(_sanitize_json({"real_pythia14m": s4_real, "rand_matched_rms": s4_rand}), indent=2), encoding="utf-8"
        )

    print(f"\nRQ1 PART 2 COMPLETE in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
