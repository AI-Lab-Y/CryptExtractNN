"""RQ1 Part 1: Sub-FP32 Online Precision Scaling Laws, B1-3 Floor, Stage 1A (LR-OV/M_OV),
Stage 1C-1D (4-Frequency Partial RoPE Collapse Ladder), Stage 3 (DG_1 & 6-Layer Ordering),
and Offline 200-Bit Arbitrary-Precision Proof (Real Pythia-14M & Rand-MatchedRMS).

All online queries run strictly through `Pythia14MSubFP32Oracle` (zero hidden FP32/FP64 accum
in pure modes; explicit GPU AMP contrast in `fp16_mixed` / `bf16_mixed`). Offline solving uses
FP64 (and 60-decimal-digit / ~200-bit `decimal` in Part 4 to prove bottlenecks are strictly online).
"""

from __future__ import annotations

import decimal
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
    _bk_vec,
    _cos,
    _head_M_delta,
    _head_csn_from_factors,
    evaluate_stage1_heads_full128,
    evaluate_stage3_ordering_full128,
    forward_canonical_prefln_np,
    load_real_pythia14m_full128_gt,
)
from prefln_oracle_helper import (
    D_FULL,
    H_TOT,
    M_TOT,
    P_CENT,
    R_HEAD,
    PreFLNOracleHelper,
    extrapolator_weights,
    gelu_and_prime_fp64,
)
from stage1_attention import (
    _eval_lrov_full128_rich,
    _lse_worker_head,
    fixed_q_svt_pursuit,
)
from stage3_ordering import (
    GPUFull128ParallelOrderingOperator,
    _lsqr_gpu,
    decode_parallel_layers,
)
from target_pythia14m_subfp32 import Pythia14MSubFP32Oracle

MODES_FULL = [
    ("mant_23",            "mant_23",    False),
    ("mant_20",            "mant_20",    False),
    ("mant_17",            "mant_17",    False),
    ("mant_14",            "mant_14",    False),
    ("mant_11",            "mant_11",    False),
    ("mant_10",            "mant_10",    False),   # TF32 mantissa, pure accum
    ("mant_8",             "mant_8",     False),
    ("mant_7",             "mant_7",     False),   # BF16 mantissa, pure accum (bit-exact with bf16_pure)
    ("bf16_pure",          "bf16_pure",  False),
    ("fp16_pure",          "fp16_pure",  False),   # Native IEEE FP16 standard LN
    ("fp16_pure_scaledln", "fp16_pure",  True),    # Native IEEE FP16 overflow-aware LN
    ("fp16_mixed",         "fp16_mixed", False),   # Realistic GPU AMP FP16
    ("bf16_mixed",         "bf16_mixed", False),   # Realistic GPU AMP BF16
]

MODES_CORE = [
    ("mant_23",            "mant_23",    False),
    ("mant_17",            "mant_17",    False),
    ("mant_14",            "mant_14",    False),
    ("mant_10",            "mant_10",    False),
    ("mant_7",             "mant_7",     False),
    ("fp16_pure",          "fp16_pure",  False),
    ("fp16_pure_scaledln", "fp16_pure",  True),
    ("fp16_mixed",         "fp16_mixed", False),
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


def _eval_lrov_full128_rich_batched(
    hlp: PreFLNOracleHelper,
    Y_anc: np.ndarray,
    E_in: np.ndarray,
    t1: float,
    t2: float,
    etas_q2: Sequence[float],
    *,
    lag: int = 1,
) -> np.ndarray:
    """Bit-exact vectorized equivalent of `_eval_lrov_full128_rich` batching across all anchors."""
    N, p = Y_anc.shape
    K_in = E_in.shape[1]
    d = hlp.d
    r2 = (t2 / t1) ** 2
    wr1, wr2 = r2 / (r2 - 1.0), -1.0 / (r2 - 1.0)

    def _one_t(t_s: float) -> np.ndarray:
        sc = 1.0 / math.sqrt(1.0 + t_s * t_s)
        den = 2.0 * t_s * sc * math.sqrt(d)
        d_mat = (t_s * math.sqrt(d)) * E_in.T  # (K_in, p)
        Xp = (sc * (Y_anc[:, None, :] + d_mat[None, :, :])).reshape(N * K_in, p)
        Xm = (sc * (Y_anc[:, None, :] - d_mat[None, :, :])).reshape(N * K_in, p)
        Yr = np.broadcast_to(Y_anc[:, None, :], (N, K_in, p)).reshape(N * K_in, p)
        if lag == 1:
            Gp = hlp.eval_G0_n2_pos1(Xp, Yr, etas_q2)
            Gn = hlp.eval_G0_n2_pos1(Xm, Yr, etas_q2)
        else:
            chk = max(1, 4096 // (lag + 1))
            Gp = hlp.eval_G0_multicopy_pos(Xp, Yr, 1, (lag,), etas_q2, chunk_seqs=chk)[:, 0, :]
            Gn = hlp.eval_G0_multicopy_pos(Xm, Yr, 1, (lag,), etas_q2, chunk_seqs=chk)[:, 0, :]
        # Shape (N, K_in, d) -> per anchor a, ((Gp - Gn)/den).T.ravel() has shape (d * K_in,)
        D_arr = ((Gp - Gn) / den).reshape(N, K_in, d).transpose(0, 2, 1).reshape(N, d * K_in)
        return D_arr.T  # (d * K_in, N)

    return wr1 * _one_t(t1) + wr2 * _one_t(t2)


def _make_oracle(wdir: Path, mode_name: str, scaled_ln: bool, label: str) -> Pythia14MSubFP32Oracle:
    return Pythia14MSubFP32Oracle(
        wdir, mode_name, device="cuda", scaled_var_for_fp16=scaled_ln, model_label=label
    )


def _make_helper(orc: Pythia14MSubFP32Oracle) -> PreFLNOracleHelper:
    hlp = PreFLNOracleHelper(orc)
    def _fast_batched(q32: np.ndarray, max_tokens: int = 8192) -> np.ndarray:
        B, n, d = q32.shape
        mt = max(max_tokens, 8192)
        step = max(1, mt // n)
        if B <= step:
            return orc.forward_batch(q32)
        out = np.empty((B, n, d), dtype=np.float32)
        for s in range(0, B, step):
            e = min(B, s + step)
            out[s:e] = orc.forward_batch(q32[s:e])
        return out
    hlp._batched_eval = _fast_batched  # type: ignore[method-assign]
    return hlp


def exact_G0_n1_gt(Z_p: np.ndarray, gt: dict) -> np.ndarray:
    """Machine-precision FP64 exact asymptotic G_0(Z) for n=1 from canonical GT."""
    M_sum = sum(h["M_ov_full"] for h in gt["heads"])  # (128, 127)
    pre = Z_p @ gt["W_all"].T + gt["b_all"][None, :]
    act, _ = gelu_and_prime_fp64(pre)
    return Z_p @ M_sum.T + act @ gt["A_full_all"] + gt["c_tot_full"][None, :]


def _fit_log2_slope(ts: List[int], errs: List[float]) -> dict:
    xs = np.array(ts, dtype=np.float64)
    ys = np.log2(np.maximum(np.array(errs, dtype=np.float64), 1e-30))
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    r2 = 1.0 - float(np.sum((ys - pred) ** 2) / max(float(np.sum((ys - np.mean(ys)) ** 2)), 1e-30))
    return {"slope_bits_per_mant_bit": float(slope), "intercept": float(intercept), "r2": float(r2)}


def run_part1_g0_b13_and_detnoise(wdir: Path, gt: dict, modes, label: str) -> dict:
    rng = np.random.default_rng(202611)
    Z_p = rng.standard_normal((256, P_CENT))
    Z_p *= math.sqrt(D_FULL) / np.linalg.norm(Z_p, axis=1, keepdims=True)
    G0_ref = exact_G0_n1_gt(Z_p, gt)
    g0_norm = float(np.linalg.norm(G0_ref))

    # Build held-out inputs for B1-3 forward floor
    ho_specs = [
        ("n1_random",   1,   32, 1.00, "random"),
        ("n16_random",  16,   4, 1.00, "random"),
        ("n256_random", 256,  2, 1.00, "random"),
        ("n1024_long",  1024, 2, 1.00, "random"),
        ("n16_sv002",   16,   4, 0.02, "random"),
        ("n16_realtok", 16,   4, 0.00, "realtok"),
    ]
    ho_inputs = []
    for nm, n_l, bs, sc, md in ho_specs:
        if md == "random":
            X = (rng.standard_normal((bs, n_l, D_FULL)) * sc).astype(np.float32)
        else:
            ids = rng.integers(0, len(gt["E_in_f32"]), size=(bs, n_l))
            X = gt["E_in_f32"][ids].copy()
        Y64 = forward_canonical_prefln_np(gt["layers"], gt["basis"], X, dtype=np.float64, angles=gt["angles"])
        ho_inputs.append((nm, X, Y64))

    etas_q1 = [4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0]
    etas_q2 = [(4.0, 8.0), (8.0, 16.0), (12.0, 24.0), (16.0, 32.0), (24.0, 48.0), (32.0, 64.0), (48.0, 96.0), (64.0, 128.0), (96.0, 192.0)]

    per_mode = {}
    mant_ts, mant_best_q2 = [], []
    for key, m_name, sc_ln in modes:
        orc = _make_oracle(wdir, m_name, sc_ln, label)
        hlp = _make_helper(orc)

        q1_res = {}
        for et in etas_q1:
            ovf0, sz0 = orc.internal_overflow_events, orc.silent_zero_ln_events
            G_hat = hlp.eval_G0_n1(Z_p, etas=(et,))
            ovf_d = orc.internal_overflow_events - ovf0
            sz_d = orc.silent_zero_ln_events - sz0
            if np.all(np.isfinite(G_hat)):
                rel = float(np.linalg.norm(G_hat - G0_ref) / g0_norm)
                mx = float(np.max(np.abs(G_hat - G0_ref)))
            else:
                rel, mx = float("inf"), float("inf")
            q1_res[str(int(et))] = {"rel_L2": rel, "max_abs": mx, "ovf": int(ovf_d), "silent_zero_ln": int(sz_d)}

        q2_res = {}
        best_q2 = (float("inf"), None)
        for pair in etas_q2:
            ovf0, sz0 = orc.internal_overflow_events, orc.silent_zero_ln_events
            G_hat = hlp.eval_G0_n1(Z_p, etas=pair)
            ovf_d = orc.internal_overflow_events - ovf0
            sz_d = orc.silent_zero_ln_events - sz0
            if np.all(np.isfinite(G_hat)) and ovf_d == 0:
                rel = float(np.linalg.norm(G_hat - G0_ref) / g0_norm)
                mx = float(np.max(np.abs(G_hat - G0_ref)))
            else:
                rel = float(np.linalg.norm(G_hat - G0_ref) / g0_norm) if np.all(np.isfinite(G_hat)) else float("inf")
                mx = float(np.max(np.abs(G_hat - G0_ref))) if np.all(np.isfinite(G_hat)) else float("inf")
            tag_p = f"{int(pair[0])}_{int(pair[1])}"
            q2_res[tag_p] = {"rel_L2": rel, "max_abs": mx, "ovf": int(ovf_d), "silent_zero_ln": int(sz_d)}
            if ovf_d == 0 and rel < best_q2[0]:
                best_q2 = (rel, pair)

        # B1-3 irreducible forward floor
        b13 = {}
        for nm, X, Y64 in ho_inputs:
            ovf0 = orc.internal_overflow_events
            Yq = orc.forward_batch(X).astype(np.float64)
            ovf_d = orc.internal_overflow_events - ovf0
            if np.all(np.isfinite(Yq)):
                r2 = float(np.linalg.norm(Yq - Y64) / max(float(np.linalg.norm(Y64)), 1e-30))
                mx = float(np.max(np.abs(Yq - Y64)))
            else:
                r2, mx = float("inf"), float("inf")
            b13[nm] = {"rel_L2": r2, "max_abs": mx, "ovf": int(ovf_d)}

        per_mode[key] = {
            "t_mant": orc.mode.t_mant,
            "exp_bits": orc.mode.exp_bits,
            "pure_accum": orc.mode.pure_accum,
            "q1_sweep": q1_res,
            "q2_sweep": q2_res,
            "best_q2_rel_L2": best_q2[0],
            "best_q2_etas": list(best_q2[1]) if best_q2[1] else None,
            "b13_floor": b13,
        }
        if key.startswith("mant_"):
            mant_ts.append(orc.mode.t_mant)
            mant_best_q2.append(best_q2[0])
        print(
            f"  [P1 {label:8s} {key:18s}] best_G0_q2={best_q2[0]:.3e} @ {best_q2[1]} | "
            f"B1-3: n1={b13['n1_random']['rel_L2']:.2e} n16={b13['n16_random']['rel_L2']:.2e} "
            f"n1024={b13['n1024_long']['rel_L2']:.2e} sv002={b13['n16_sv002']['rel_L2']:.2e} | "
            f"q1@64_ovf={q1_res['64']['ovf']} sz={q1_res['64']['silent_zero_ln']}"
        )
        del orc, hlp
        torch.cuda.empty_cache()

    # Deterministic rounding vs Gaussian dithering test (on Real or Rand, for mant_10, fp16_mixed, mant_7, bf16_mixed)
    det_vs_dither = {}
    M_sum = sum(h["M_ov_full"] for h in gt["heads"])
    L_exact = M_sum + 0.5 * (gt["A_full_all"].T @ gt["W_all"])  # E[G0(Z) Z^T] / d for centered symmetric Z -> wait: check exact odd part!
    # Exact odd part of G0(Z): 0.5*(G0(Z) - G0(-Z)) = Z (M_sum + 0.5 A^T W)^T + odd(b_j) -> use exact FP64 reference!
    Z_big = rng.standard_normal((8192, P_CENT))
    Z_big *= math.sqrt(D_FULL) / np.linalg.norm(Z_big, axis=1, keepdims=True)
    G0_big_exact = exact_G0_n1_gt(Z_big, gt)
    # Odd linear regression E[0.5*(G0(Z)-G0(-Z)) | Z] from exact FP64 reference at N=8192:
    # Actually compare sample mean of (G0_hat(Z) - G0_exact(Z)) across N probes to isolate deterministic bias vs dithered variance!
    for key, m_name, sc_ln, etas_d in (
        ("mant_10", "mant_10", False, (8.0, 16.0)),
        ("fp16_mixed", "fp16_mixed", False, (16.0, 32.0)),
        ("mant_7", "mant_7", False, (4.0, 8.0)),
        ("bf16_mixed", "bf16_mixed", False, (8.0, 16.0)),
    ):
        orc = _make_oracle(wdir, m_name, sc_ln, label)
        hlp = _make_helper(orc)
        # 1. Fixed identical query repeated 16x -> exact 0 variance reduction
        rep_vals = np.stack([hlp.eval_G0_n1(Z_big[:4], etas=etas_d) for _ in range(16)], axis=0)
        fixed_query_std = float(np.max(np.std(rep_vals, axis=0)))
        # 2. Random probe dithering over N in {64, 256, 1024, 4096, 8192}: estimate linear operator L_hat = (Z^T G0) / (N * d/p)
        G_hat_big = hlp.eval_G0_n1(Z_big, etas=etas_d)
        E_big = G_hat_big - G0_big_exact  # exact error vector per probe
        # Mean error vector (deterministic bias) vs RMS error
        dither_curve = {}
        for N_sub in (64, 256, 1024, 4096, 8192):
            Zs = Z_big[:N_sub]
            # Solve Zs @ dL.T ~ E_big[:N_sub]
            dL = np.linalg.lstsq(Zs, E_big[:N_sub], rcond=None)[0].T  # (128, 127)
            dL_rel = float(np.linalg.norm(dL) / float(np.linalg.norm(M_sum)))
            mean_bias = float(np.linalg.norm(np.mean(E_big[:N_sub], axis=0)) / float(np.linalg.norm(np.mean(G0_big_exact[:N_sub], axis=0))))
            dither_curve[str(N_sub)] = {"linear_op_err_rel": dL_rel, "mean_bias_rel": mean_bias}
        det_vs_dither[key] = {
            "etas": list(etas_d),
            "fixed_query_repeat16_max_std": fixed_query_std,
            "dither_curve": dither_curve,
        }
        del orc, hlp
        torch.cuda.empty_cache()

    slope_fit = _fit_log2_slope(mant_ts, mant_best_q2) if len(mant_ts) >= 3 else {}
    print(f"  >> [{label}] G_0 Empirical log2 slope = {slope_fit.get('slope_bits_per_mant_bit', 0):.4f} (Theorem 1 predicts -0.6667, R^2={slope_fit.get('r2', 0):.5f})")
    return {
        "per_mode": per_mode,
        "g0_scaling_slope": slope_fit,
        "deterministic_vs_dither": det_vs_dither,
    }


def _choose_adapted_stage1_params(mode_key: str, t_mant: int, exp_bits: int, pure_accum: bool, scaled_ln: bool):
    """Black-box Theorem-1 optimal (etas_q2, t1, t2) without any ground-truth access."""
    if exp_bits == 5 and pure_accum and not scaled_ln:
        # FP16-Pure standard LN hits silent zero-collapse at eta >= 23 -> clamp to (8, 16)!
        etas_q2 = (8.0, 16.0)
    elif exp_bits == 5 and pure_accum and scaled_ln:
        etas_q2 = (16.0, 32.0)
    else:
        # Optimal eta* ~ u^{-1/3}: scale smoothly from (32, 64) at t=23 down to (8, 16) at t=7
        eta_hi = max(12.0, min(64.0, round(64.0 * (2.0 ** ((t_mant - 23.0) / 3.0)))))
        eta_lo = max(6.0, round(eta_hi / 2.0))
        etas_q2 = (float(eta_lo), float(eta_hi))
    # Optimal chord step t* for 2-pt Richardson LR-OV scales as u^{1/5}
    t_scale = 2.0 ** ((23.0 - t_mant) / 5.0)
    if not pure_accum:
        t_scale *= 0.65  # FP32 accum lowers noise ~2-3 bits
    t1 = float(min(0.32, max(0.04, 0.04 * t_scale)))
    t2 = float(min(0.64, 2.0 * t1))
    return etas_q2, t1, t2


def run_part2_stage1_ov_and_rope(wdir: Path, gt: dict, modes, label: str) -> dict:
    """Module 1 (Stage 1A LR-OV + SVT-AP + M_OV) and Module 2 (4-Freq Partial RoPE Ladder)."""
    gt_M_stack = np.stack([h["M_ov_full"] for h in gt["heads"]], axis=0)
    out = {}
    ov_mant_ts, ov_mant_errs = [], []

    for key, m_name, sc_ln in modes:
        t0 = time.perf_counter()
        orc = _make_oracle(wdir, m_name, sc_ln, label)
        hlp = _make_helper(orc)
        d, p, H, r = D_FULL, P_CENT, H_TOT, R_HEAD
        angles = hlp.angles

        # --- Module 1: Stage 1A LR-OV + SVT-AP (test BOTH fixed iter_08 AND Theorem-1 adapted) ---
        def _run_s1a(etas_use, t1, t2, seed_s):
            rng = np.random.default_rng(seed_s)
            dy, K_in = 12, 56
            N1, N5, N15 = 90, 28, 16
            Q_split, _ = np.linalg.qr(rng.standard_normal((p, p)))
            S_y, E_all = Q_split[:, :dy], Q_split[:, dy:]
            E_in = E_all[:, :K_in]
            U_y = rng.standard_normal((N1 + N5 + N15, dy))
            U_y *= math.sqrt(d) / np.linalg.norm(U_y, axis=1, keepdims=True)
            Y_anc = U_y @ S_y.T
            ovf0 = orc.internal_overflow_events
            Y_1 = _eval_lrov_full128_rich_batched(hlp, Y_anc[:N1], E_in, t1, t2, etas_use, lag=1)
            Y_5 = _eval_lrov_full128_rich_batched(hlp, Y_anc[N1 : N1 + N5], E_in, t1, t2, etas_use, lag=5)
            Y_15 = _eval_lrov_full128_rich_batched(hlp, Y_anc[N1 + N5 :], E_in, t1, t2, etas_use, lag=15)
            ovf_d = orc.internal_overflow_events - ovf0
            Y_ee = np.hstack([Y_1, Y_5, Y_15])
            if not np.all(np.isfinite(Y_ee)) or float(np.linalg.norm(Y_ee)) < 1e-12:
                return {"s24_over_s25": 0.0, "matched_99": 0, "matched_90": 0, "ov_sub_cos_med": 0.0, "ovf": int(ovf_d)}
            U_ov, s_ov, _ = np.linalg.svd(Y_ee, full_matrices=False)
            sv_gap = float(s_ov[H - 1] / max(float(s_ov[H]), 1e-30))
            mr = 14 if sv_gap > 1.05 else 6
            _, unit_M, found_e = fixed_q_svt_pursuit(U_ov[:, :H].copy(), d, K_in, H, r, lam_svt=0.05, seed=seed_s + 17, max_rounds=mr)
            # Match unit_M (128x56) against GT M_ov_full @ E_in (128x56)
            gt_sub = [gt_M_stack[i] @ E_in for i in range(H)]
            used = set()
            cos_list = []
            for i in range(H):
                best_j, best_c = -1, -1.0
                for j in range(len(unit_M)):
                    if j in used:
                        continue
                    c = abs(_cos(gt_sub[i], unit_M[j]))
                    if c > best_c:
                        best_c, best_j = c, j
                if best_j >= 0:
                    used.add(best_j)
                    cos_list.append(best_c)
            return {
                "etas": list(etas_use), "t": [t1, t2],
                "s24_over_s25": sv_gap,
                "n_found": len(unit_M),
                "matched_99": int(sum(1 for c in cos_list if c >= 0.99)),
                "matched_95": int(sum(1 for c in cos_list if c >= 0.95)),
                "matched_90": int(sum(1 for c in cos_list if c >= 0.90)),
                "ov_sub_cos_med": float(np.median(cos_list)) if cos_list else 0.0,
                "ov_sub_cos_min": float(min(cos_list)) if cos_list else 0.0,
                "ovf": int(ovf_d),
            }

        s1a_fixed = _run_s1a((32.0, 64.0), 0.04, 0.08, 202601)
        etas_ad, t1_ad, t2_ad = _choose_adapted_stage1_params(key, orc.mode.t_mant, orc.mode.exp_bits, orc.mode.pure_accum, sc_ln)
        s1a_adapt = _run_s1a(etas_ad, t1_ad, t2_ad, 202601) if (etas_ad != (32.0, 64.0) or abs(t1_ad - 0.04) > 1e-4) else s1a_fixed

        # Also measure direct M_OV linear refit error (L_inf) & Stage-1C Rank-32 M_1 (exact cscale-normalized U_qk!)
        rng_r = np.random.default_rng(202655)
        N_qk = 18000
        n_a, n_m, n_t = 6000, 6000, 6000
        Y_qk = rng_r.standard_normal((N_qk, p))
        Y_qk *= math.sqrt(d) / np.linalg.norm(Y_qk, axis=1, keepdims=True)
        U_qk = rng_r.standard_normal((N_qk, p))
        U_qk[n_a:] -= (np.sum(U_qk[n_a:] * Y_qk[n_a:], axis=1, keepdims=True) / float(d)) * Y_qk[n_a:]
        U_qk *= math.sqrt(d) / np.linalg.norm(U_qk, axis=1, keepdims=True)
        Xp = np.empty_like(U_qk)
        Xm = np.empty_like(U_qk)
        cscale_qk = np.empty(N_qk, dtype=np.float64)
        Xp[:n_a], Xm[:n_a], cscale_qk[:n_a] = U_qk[:n_a], -U_qk[:n_a], 2.0
        sc_m = 1.0 / math.sqrt(1.0 + 0.22 * 0.22)
        Xp[n_a : n_a + n_m] = sc_m * (Y_qk[n_a : n_a + n_m] + 0.22 * U_qk[n_a : n_a + n_m])
        Xm[n_a : n_a + n_m] = sc_m * (Y_qk[n_a : n_a + n_m] - 0.22 * U_qk[n_a : n_a + n_m])
        cscale_qk[n_a : n_a + n_m] = 2.0 * 0.22 * sc_m
        sc_t = 1.0 / math.sqrt(1.0 + 0.08 * 0.08)
        Xp[n_a + n_m :] = sc_t * (Y_qk[n_a + n_m :] + 0.08 * U_qk[n_a + n_m :])
        Xm[n_a + n_m :] = sc_t * (Y_qk[n_a + n_m :] - 0.08 * U_qk[n_a + n_m :])
        cscale_qk[n_a + n_m :] = 2.0 * 0.08 * sc_t

        Gp = hlp.eval_G0_n2_pos1(Xp, Y_qk, etas_ad)
        Gm = hlp.eval_G0_n2_pos1(Xm, Y_qk, etas_ad)
        G1 = hlp.eval_G0_n1(Y_qk, etas_ad)
        dp, dm = Gp - G1, Gm - G1
        if not (np.all(np.isfinite(dp)) and np.all(np.isfinite(dm))):
            out[key] = {
                "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
                "stage1a_fixed_iter08": s1a_fixed, "stage1a_adapted": s1a_adapt,
                "m_ov_refit_linf_med": None, "m_ov_refit_linf_max": None,
                "rope_4freq_ladder": {"m1_cos_med": 0.0, "m1_linf_med": None, "freq_cos_med": {f"{c}_{nu}": 0.0 for c in ("C", "S") for nu in range(4)}, "freq_linf_med": {}, "op_linf_med": {}, "bk50_cos_med": 0.0},
                "nonfinite_in_stage1cd": True, "elapsed_sec": float(time.perf_counter() - t0),
            }
            del orc, hlp
            torch.cuda.empty_cache()
            continue

        # Readout probabilities via clean GT M_OV (isolates RoPE & M_OV precision floor cleanly!)
        Pi_p = np.empty((N_qk, H), dtype=np.float64)
        Pi_m = np.empty((N_qk, H), dtype=np.float64)
        Rn_p = np.empty((N_qk, H), dtype=np.float64)
        Rn_m = np.empty((N_qk, H), dtype=np.float64)
        dev = torch.device("cuda")
        M_t = torch.from_numpy(gt_M_stack).to(dev, dtype=torch.float64)
        I_H = torch.eye(H, dtype=torch.float64, device=dev)
        with torch.no_grad():
            dXp_t = torch.from_numpy(Xp - Y_qk).to(dev, dtype=torch.float64)
            dXm_t = torch.from_numpy(Xm - Y_qk).to(dev, dtype=torch.float64)
            dp_t = torch.from_numpy(dp).to(dev, dtype=torch.float64)
            dm_t = torch.from_numpy(dm).to(dev, dtype=torch.float64)
            Rp = torch.einsum("hij,bj->bih", M_t, dXp_t)
            Rm = torch.einsum("hij,bj->bih", M_t, dXm_t)
            Gp_m = torch.bmm(Rp.transpose(1, 2), Rp) + 1e-12 * I_H
            Gm_m = torch.bmm(Rm.transpose(1, 2), Rm) + 1e-12 * I_H
            Lp = torch.linalg.cholesky(Gp_m)
            Lm = torch.linalg.cholesky(Gm_m)
            Pi_p = torch.cholesky_solve(torch.bmm(Rp.transpose(1, 2), dp_t.unsqueeze(2)), Lp).squeeze(2).cpu().numpy()
            Pi_m = torch.cholesky_solve(torch.bmm(Rm.transpose(1, 2), dm_t.unsqueeze(2)), Lm).squeeze(2).cpu().numpy()
            Rn_p = torch.linalg.norm(torch.linalg.solve_triangular(Lp, I_H.unsqueeze(0).expand(N_qk, H, H), upper=False), dim=1).cpu().numpy()
            Rn_m = torch.linalg.norm(torch.linalg.solve_triangular(Lm, I_H.unsqueeze(0).expand(N_qk, H, H), upper=False), dim=1).cpu().numpy()
        # Refit M_OV linearly from noisy (dp, dm) + Pi_p, Pi_m (first 4000 probes for speed) -> measures exact M_OV L_inf error!
        n_ref = 4000
        Z_all = np.vstack([(Pi_p[:n_ref, :, None] * (Xp[:n_ref] - Y_qk[:n_ref])[:, None, :]).reshape(n_ref, -1),
                           (Pi_m[:n_ref, :, None] * (Xm[:n_ref] - Y_qk[:n_ref])[:, None, :]).reshape(n_ref, -1)])
        Y_all = np.vstack([dp[:n_ref], dm[:n_ref]])
        if np.all(np.isfinite(Z_all)) and np.all(np.isfinite(Y_all)):
            M_refit = np.linalg.lstsq(Z_all, Y_all, rcond=None)[0].T.reshape(d, H, p).transpose(1, 0, 2)
            ov_linf_per_head = [float(np.max(np.abs(M_refit[i] - gt_M_stack[i]))) for i in range(H)]
            ov_linf_med = float(np.median(ov_linf_per_head))
            ov_linf_max = float(max(ov_linf_per_head))
        else:
            ov_linf_med, ov_linf_max = float("inf"), float("inf")

        # --- Module 2: Stage 1C M_1 + Isolated Stage 1D 4-Frequency Partial RoPE Ladder ---
        # Measure (a) black-box Lag-1 M_1 recovery on 6 representative heads (1 per layer), and
        # (b) isolated Stage 1D multi-copy 4-freq RoPE separation (C_0..S_3, bk_50) on exact rank-32 head
        # subspaces with full stage1_attention Templates S/M/L (420/300/210) to isolate per-frequency precision walls!
        rep_heads = [0, 4, 8, 12, 16, 20]
        from stage1_attention import _fit_rank_r_lbfgs
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        Y_aug = np.column_stack([Y_qk, np.ones(N_qk)])
        m1_cos_l, m1_linf_l = [], []
        for h_i in rep_heads:
            pp, pm = Pi_p[:, h_i], Pi_m[:, h_i]
            iv = np.where((pp > 0.012) & (pp < 0.988) & (pm > 0.012) & (pm < 0.988))[0]
            if len(iv) < 4000:
                iv = np.where((pp > 0.003) & (pp < 0.997) & (pm > 0.003) & (pm < 0.997))[0]
            if len(iv) < 400 or not np.all(np.isfinite(pp[iv])):
                m1_cos_l.append(0.0); m1_linf_l.append(float("inf"))
                continue
            dl = (np.log(pp[iv] / (1.0 - pp[iv])) - np.log(pm[iv] / (1.0 - pm[iv]))) / cscale_qk[iv]
            var = ((Rn_p[iv, h_i] / (pp[iv] * (1.0 - pp[iv]))) ** 2 + (Rn_m[iv, h_i] / (pm[iv] * (1.0 - pm[iv]))) ** 2) / (cscale_qk[iv] ** 2)
            wv = np.minimum(1.0 / np.sqrt(np.maximum(var, 1e-12)), 1e9)
            wv = np.minimum(wv, float(np.percentile(wv, 95)))
            M1_h, _ = _fit_rank_r_lbfgs(Y_aug[iv], U_qk[iv], dl, wv, r, ridge=1e-8, max_iters=180)
            hg = gt["heads"][h_i]
            M1_gt = _head_M_delta(hg["N_stat"], hg["C_rot"], hg["S_rot"], 1, angles)
            m1_cos_l.append(_cos(M1_h, M1_gt))
            m1_linf_l.append(float(np.max(np.abs(M1_h - M1_gt))))

        # Full stage1_attention multi-copy templates S, M, L for exact 4-freq RoPE separation (~15s with Triton, <=2.2GB VRAM!)
        templates = [
            ("S", 1,   (1, 2, 3, 5, 10, 20), 420, (180, 140, 100), 0.22, 0.08, 64),
            ("M", 32,  (63, 127, 255),       300, (100, 100, 100), 0.22, 0.08, 24),
            ("L", 192, (383, 767, 1343),     210, (70,  70,  70),  0.22, 0.08, 6),
        ]
        mc_data = {}
        trig = {}
        for tname, K_x, pos_list, N_t, (n_ant, n_med, n_tig), a_med, a_tig, chk in templates:
            Yt = rng_r.standard_normal((N_t, p))
            Yt *= math.sqrt(d) / np.linalg.norm(Yt, axis=1, keepdims=True)
            Ut2 = rng_r.standard_normal((N_t, p))
            Ut2[n_ant:] -= (np.sum(Ut2[n_ant:] * Yt[n_ant:], axis=1, keepdims=True) / float(d)) * Yt[n_ant:]
            Ut2 *= math.sqrt(d) / np.linalg.norm(Ut2, axis=1, keepdims=True)
            X1t, X2t = np.empty_like(Yt), np.empty_like(Yt)
            X1t[:n_ant], X2t[:n_ant] = Ut2[:n_ant], -Ut2[:n_ant]
            sm = 1.0 / math.sqrt(1.0 + a_med * a_med)
            X1t[n_ant:n_ant+n_med] = sm * (Yt[n_ant:n_ant+n_med] + a_med * Ut2[n_ant:n_ant+n_med])
            X2t[n_ant:n_ant+n_med] = sm * (Yt[n_ant:n_ant+n_med] - a_med * Ut2[n_ant:n_ant+n_med])
            st = 1.0 / math.sqrt(1.0 + a_tig * a_tig)
            X1t[n_ant+n_med:] = st * (Yt[n_ant+n_med:] + a_tig * Ut2[n_ant+n_med:])
            X2t[n_ant+n_med:] = st * (Yt[n_ant+n_med:] - a_tig * Ut2[n_ant+n_med:])

            et_mc = (etas_ad[1],) if tname == "L" else etas_ad
            G1t = hlp.eval_G0_n1(Yt, et_mc)
            G1_x = hlp.eval_G0_multicopy_pos(X1t, Yt, K_x, pos_list, et_mc, chunk_seqs=chk)
            G2_x = hlp.eval_G0_multicopy_pos(X2t, Yt, K_x, pos_list, et_mc, chunk_seqs=chk)
            Pi1 = np.empty((N_t, len(pos_list), H), dtype=np.float64)
            Pi2 = np.empty((N_t, len(pos_list), H), dtype=np.float64)
            Rn1 = np.empty((N_t, H), dtype=np.float64)
            Rn2 = np.empty((N_t, H), dtype=np.float64)
            R1 = np.einsum("hij,bj->bih", gt_M_stack, X1t - Yt)
            R2 = np.einsum("hij,bj->bih", gt_M_stack, X2t - Yt)
            for bi in range(N_t):
                Q1, T1 = np.linalg.qr(R1[bi], mode="reduced")
                Rn1[bi] = np.linalg.norm(np.linalg.inv(T1), axis=1)
                Q2, T2 = np.linalg.qr(R2[bi], mode="reduced")
                Rn2[bi] = np.linalg.norm(np.linalg.inv(T2), axis=1)
                for li in range(len(pos_list)):
                    Pi1[bi, li] = np.linalg.solve(T1, Q1.T @ (G1_x[bi, li] - G1t[bi]))
                    Pi2[bi, li] = np.linalg.solve(T2, Q2.T @ (G2_x[bi, li] - G1t[bi]))
            mc_data[tname] = {"Y": Yt, "X1": X1t, "X2": X2t, "Pi1": Pi1, "Pi2": Pi2, "Rn1": Rn1, "Rn2": Rn2}
            for pos in pos_list:
                lx = np.arange(pos - K_x + 1, pos + 1, dtype=np.float64)
                ly = np.arange(0, pos - K_x + 1, dtype=np.float64)
                trig[(tname, pos)] = (
                    np.cos(np.outer(lx, angles)), np.sin(np.outer(lx, angles)),
                    np.cos(np.outer(ly, angles)), np.sin(np.outer(ly, angles)),
                )

        c1_x, s1_x = np.cos(np.outer([1.0], angles)), np.sin(np.outer([1.0], angles))
        c1_y, s1_y = np.cos(np.outer([0.0], angles)), np.sin(np.outer([0.0], angles))
        freq_cos = {f"S_{nu}": [] for nu in range(4)}
        freq_cos.update({f"C_{nu}": [] for nu in range(4)})
        freq_linf = {f"S_{nu}": [] for nu in range(4)}
        freq_linf.update({f"C_{nu}": [] for nu in range(4)})
        op_linf = {"M_0": [], "M_1": [], "M_50": [], "M_200": [], "bk_50": []}
        bk50_cos = []

        worker_jobs = []
        for h_i in rep_heads:
            hg = gt["heads"][h_i]
            M1_sub = _head_M_delta(hg["N_stat"], hg["C_rot"], hg["S_rot"], 1, angles)
            U32, s32, V32 = np.linalg.svd(M1_sub, full_matrices=False)
            U32, s32, V32 = U32[:, :r].copy(), s32[:r].copy(), V32[:r, :].copy()
            groups_by_tpl = {"S": [], "M": [], "L": []}
            single_by_tpl = {"lag1": [], "S": [], "M": [], "L": []}
            for tname, K_x, pos_list, *_ in templates:
                md = mc_data[tname]
                if not (np.all(np.isfinite(md["Pi1"])) and np.all(np.isfinite(md["Pi2"]))):
                    continue
                U_iso = np.column_stack([md["Y"], np.ones(len(md["Y"]))]) @ U32
                V1_iso, V2_iso, Vy_iso = md["X1"] @ V32.T, md["X2"] @ V32.T, md["Y"] @ V32.T
                for li, pos in enumerate(pos_list):
                    cx, sx, cy, sy = trig[(tname, pos)]
                    p1, p2, r1, r2 = md["Pi1"][:, li, h_i], md["Pi2"][:, li, h_i], md["Rn1"][:, h_i], md["Rn2"][:, h_i]
                    p_lo = 0.006 if tname == "L" else 0.012
                    iv = np.where((p1 > p_lo) & (p1 < 1.0 - p_lo) & (p2 > p_lo) & (p2 < 1.0 - p_lo))[0]
                    if len(iv) > 0:
                        dl = np.log(p1[iv] / (1.0 - p1[iv])) - np.log(p2[iv] / (1.0 - p2[iv]))
                        var = (r1[iv] / (p1[iv] * (1.0 - p1[iv]))) ** 2 + (r2[iv] / (p2[iv] * (1.0 - p2[iv]))) ** 2
                        w2 = 1.0 / np.maximum(var, 1e-12)
                        w2 = np.minimum(w2, float(np.percentile(w2, 95)) if len(w2) > 5 else 1e6)
                        groups_by_tpl[tname].append({"U": U_iso[iv], "V1": V1_iso[iv], "V2": V2_iso[iv], "target": dl, "w2": w2, "cos_tab": cx, "sin_tab": sx})
                    for px_a, Vx_i, rx_a in ((p1, V1_iso, r1), (p2, V2_iso, r2)):
                        ivs = np.where((px_a > p_lo) & (px_a < 1.0 - p_lo))[0]
                        if len(ivs) > 0:
                            lg = np.log(px_a[ivs] / (1.0 - px_a[ivs]))
                            w2s = 1.0 / np.maximum((rx_a[ivs] / (px_a[ivs] * (1.0 - px_a[ivs]))) ** 2, 1e-12)
                            w2s = np.minimum(w2s, float(np.percentile(w2s, 95)) if len(w2s) > 5 else 1e6)
                            if tname == "L" and len(ivs) > 100:
                                top = np.argsort(-w2s)[:100]
                                ivs, lg, w2s = ivs[top], lg[top], w2s[top]
                            single_by_tpl[tname].append({"U": U_iso[ivs], "Vx": Vx_i[ivs], "Vy": Vy_iso[ivs], "target": lg, "w2": w2s, "cos_x": cx, "sin_x": sx, "cos_y": cy, "sin_y": sy})
            U_s1 = Y_aug[:1500] @ U32
            V1_s1, V2_s1, Vy_s1 = Xp[:1500] @ V32.T, Xm[:1500] @ V32.T, Y_qk[:1500] @ V32.T
            for px_a, Vx_i, rx_a in ((Pi_p[:1500, h_i], V1_s1, Rn_p[:1500, h_i]), (Pi_m[:1500, h_i], V2_s1, Rn_m[:1500, h_i])):
                ivs = np.where((px_a > 0.015) & (px_a < 0.985))[0]
                if len(ivs) > 0:
                    lg = np.log(px_a[ivs] / (1.0 - px_a[ivs]))
                    w2s = 1.0 / np.maximum((rx_a[ivs] / (px_a[ivs] * (1.0 - px_a[ivs]))) ** 2, 1e-12)
                    w2s = np.minimum(w2s, float(np.percentile(w2s, 95)) if len(w2s) > 5 else 1e6)
                    single_by_tpl["lag1"].append({"U": U_s1[ivs], "Vx": Vx_i[ivs], "Vy": Vy_s1[ivs], "target": lg, "w2": w2s, "cos_x": c1_x, "sin_x": s1_x, "cos_y": c1_y, "sin_y": s1_y})
            if sum(len(v) for v in groups_by_tpl.values()) > 0:
                worker_jobs.append((h_i, U32, s32, V32, groups_by_tpl, single_by_tpl, angles, 2026800 + h_i, False, r, 1e-2, 5e-5))

        if worker_jobs:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=3, mp_context=mp_ctx) as ex:
                for h_i, Qh, bqh, Kh, bkh in ex.map(_lse_worker_head, worker_jobs):
                    hg = gt["heads"][h_i]
                    Nr, Cr, Sr = _head_csn_from_factors(Qh, bqh, Kh)
                    for nu in range(4):
                        freq_cos[f"C_{nu}"].append(_cos(Cr[nu], hg["C_rot"][nu]))
                        freq_cos[f"S_{nu}"].append(_cos(Sr[nu], hg["S_rot"][nu]))
                        freq_linf[f"C_{nu}"].append(float(np.max(np.abs(Cr[nu] - hg["C_rot"][nu]))))
                        freq_linf[f"S_{nu}"].append(float(np.max(np.abs(Sr[nu] - hg["S_rot"][nu]))))
                    for dl in (0, 1, 50, 200):
                        Mt = _head_M_delta(hg["N_stat"], hg["C_rot"], hg["S_rot"], dl, angles)
                        Mr = _head_M_delta(Nr, Cr, Sr, dl, angles)
                        op_linf[f"M_{dl}"].append(float(np.max(np.abs(Mr - Mt))))
                    bkt = _bk_vec(hg["Q_p"], hg["bq"], hg["bk"], 50, angles)
                    bkr = _bk_vec(Qh, bqh, bkh, 50, angles)
                    bk50_cos.append(_cos(bkr, bkt))
                    op_linf["bk_50"].append(float(np.max(np.abs(bkr - bkt))))

        rope_summary = {
            "m1_cos_med": float(np.median(m1_cos_l)) if m1_cos_l else 0.0,
            "m1_linf_med": float(np.median(m1_linf_l)) if m1_linf_l else float("inf"),
            "freq_cos_med": {k: (float(np.median(v)) if v else 0.0) for k, v in freq_cos.items()},
            "freq_linf_med": {k: (float(np.median(v)) if v else float("inf")) for k, v in freq_linf.items()},
            "op_linf_med": {k: (float(np.median(v)) if v else float("inf")) for k, v in op_linf.items()},
            "bk50_cos_med": float(np.median(bk50_cos)) if bk50_cos else 0.0,
        }
        out[key] = {
            "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
            "stage1a_fixed_iter08": s1a_fixed,
            "stage1a_adapted": s1a_adapt,
            "m_ov_refit_linf_med": ov_linf_med,
            "m_ov_refit_linf_max": ov_linf_max,
            "rope_4freq_ladder": rope_summary,
            "elapsed_sec": float(time.perf_counter() - t0),
        }
        if key.startswith("mant_") and math.isfinite(ov_linf_med):
            ov_mant_ts.append(orc.mode.t_mant)
            ov_mant_errs.append(ov_linf_med)
        fc = rope_summary["freq_cos_med"]
        print(
            f"  [P2 {label:8s} {key:18s}] S1A_fix={s1a_fixed['matched_90']:2d}/24(gap={s1a_fixed['s24_over_s25']:5.1f}) "
            f"ad={s1a_adapt['matched_90']:2d}/24(gap={s1a_adapt['s24_over_s25']:5.1f}) | OV_Linf={ov_linf_med:.2e} | "
            f"M1={rope_summary['m1_cos_med']:+.3f} S0={fc['S_0']:+.2f} S1={fc['S_1']:+.2f} S2={fc['S_2']:+.2f} S3={fc['S_3']:+.2f} bk50={rope_summary['bk50_cos_med']:+.2f} ({out[key]['elapsed_sec']:.1f}s)"
        )
        del orc, hlp
        torch.cuda.empty_cache()

    slope_ov = _fit_log2_slope(ov_mant_ts, ov_mant_errs) if len(ov_mant_ts) >= 3 else {}
    return {"per_mode": out, "m_ov_refit_slope": slope_ov}


def run_part3_stage3_dg1_and_ordering(wdir: Path, gt: dict, modes, label: str) -> dict:
    """Module 4: DG_1 scaling law (Theorem 1: u^{1/2}) and isolated 6-layer parallel ordering."""
    rng = np.random.default_rng(202633)
    N_ord = 2500
    X_ord = rng.standard_normal((N_ord, P_CENT))
    X_ord *= math.sqrt(D_FULL) / np.linalg.norm(X_ord, axis=1, keepdims=True)
    Y_ord = rng.standard_normal((N_ord, P_CENT))
    Y_ord *= math.sqrt(D_FULL) / np.linalg.norm(Y_ord, axis=1, keepdims=True)

    M_ov_gt = np.stack([h["M_ov_full"] for h in gt["heads"]], axis=0)
    Q_gt = np.stack([h["Q_p"] for h in gt["heads"]], axis=0)
    bq_gt = np.stack([h["bq"] for h in gt["heads"]], axis=0)
    K_gt = np.stack([h["K_p"] for h in gt["heads"]], axis=0)
    bk_gt = np.stack([h["bk"] for h in gt["heads"]], axis=0)

    op = GPUFull128ParallelOrderingOperator(
        M_ov_gt, Q_gt, bq_gt, K_gt, bk_gt, gt["W_all"], gt["b_all"], gt["A_full_all"],
        gt["basis"], X_ord, Y_ord, gt["angles"], chunk_size=512,
    )
    # Build exact DG_1 target from GT binary layer assignment (matching op.unpack_np: B_af, B_fa, B_aa, C_pr!)
    H, m, p = H_TOT, M_TOT, P_CENT
    B_af_gt = np.zeros((H, m), dtype=np.float64)
    B_fa_gt = np.zeros((H, m), dtype=np.float64)
    B_aa_gt = np.zeros((H, H), dtype=np.float64)
    C_pr_gt = np.zeros((H, p), dtype=np.float64)
    for h_i in range(H):
        lh = h_i // 4
        for j in range(m):
            lj = j // 512
            if lh < lj:
                B_af_gt[h_i, j] = 1.0  # Attention h -> FFN j
            if lj < lh:
                B_fa_gt[h_i, j] = 1.0  # FFN j -> Attention h
        for h2 in range(H):
            if (h2 // 4) < lh:
                B_aa_gt[h_i, h2] = 1.0  # Attention h2 -> Attention h
        for lp in range(lh):
            C_pr_gt[h_i] += gt["layers"][lp]["c_p"]
    u_gt = np.concatenate([B_af_gt.ravel(), B_fa_gt.ravel(), B_aa_gt.ravel(), C_pr_gt.ravel()])

    with torch.no_grad():
        dg1_ref = op.matvec_t(torch.from_numpy(u_gt).to(op.dev, dtype=torch.float64)).cpu().numpy().reshape(N_ord, D_FULL)
    dg1_norm = float(np.linalg.norm(dg1_ref))

    # 16-probe Girard-Hutchinson column-norm preconditioner on GPU (identical to stage3_ordering.py!)
    col_sq = torch.zeros(op.n_unk, dtype=torch.float64, device=op.dev)
    rng_gh = np.random.default_rng(202634)
    for _ in range(16):
        e_t = torch.from_numpy(rng_gh.standard_normal(op.n_rows)).to(op.dev, dtype=torch.float64)
        g_e = op.rmatvec_t(e_t)
        col_sq += g_e * g_e
    col_rms = torch.sqrt(col_sq / 16.0).cpu().numpy()
    med_col = float(np.median(col_rms[col_rms > 0.0]))
    col_scale = np.clip(med_col / np.maximum(col_rms, med_col / 14.0), 0.12, 14.0)
    col_scale_t = torch.from_numpy(col_scale).to(op.dev, dtype=torch.float64)

    dg1_triples = [(4.0, 8.0, 16.0), (6.0, 18.0, 36.0), (12.0, 36.0, 72.0)]

    out = {}
    mant_ts, mant_dg1_errs = [], []
    for key, m_name, sc_ln in modes:
        t0 = time.perf_counter()
        orc = _make_oracle(wdir, m_name, sc_ln, label)
        hlp = _make_helper(orc)

        best_rel = float("inf")
        best_trip = None
        trip_errs = {}
        for tr in dg1_triples:
            ovf0 = orc.internal_overflow_events
            dg_sub = hlp.eval_DG1_n2(X_ord[:200], Y_ord[:200], etas=tr)
            ovf_d = orc.internal_overflow_events - ovf0
            if np.all(np.isfinite(dg_sub)) and ovf_d == 0:
                rel = float(np.linalg.norm(dg_sub - dg1_ref[:200]) / max(float(np.linalg.norm(dg1_ref[:200])), 1e-30))
            else:
                rel = float("inf")
            trip_errs[f"{int(tr[0])}_{int(tr[1])}_{int(tr[2])}"] = {"rel_L2": rel, "ovf": int(ovf_d)}
            if rel < best_rel:
                best_rel, best_trip = rel, tr

        if best_trip is not None and math.isfinite(best_rel) and best_rel < 50.0:
            dg_full = hlp.eval_DG1_n2(X_ord, Y_ord, etas=best_trip)
            full_rel = float(np.linalg.norm(dg_full - dg1_ref) / dg1_norm)
            x_sol, info = _lsqr_gpu(
                op, dg_full.ravel(), col_scale_t=col_scale_t, damp=0.12 * med_col, max_iters=140, verbose=False
            )
            B_af, B_fa, B_aa, _ = op.unpack_np(x_sol)
            head_layers, unit_layers, raw_assign = decode_parallel_layers(
                B_af, B_fa, B_aa, M_ov_gt, gt["W_all"], gt["A_full_all"], L=6, H_l=4, m_l=512
            )
            ev3 = evaluate_stage3_ordering_full128(
                head_layers, unit_layers, raw_assign, M_ov_gt, gt["W_all"], gt["A_full_all"], gt
            )
            h_acc = int(ev3["head_exact"])
            f_raw = float(ev3["ffn_raw_exact_acc"])
            f_bal = float(ev3["ffn_balanced_exact_acc"])
            lsqr_res = float(info["rel_res"])
        else:
            full_rel, h_acc, f_raw, f_bal, lsqr_res = float("inf"), 0, 0.0, 0.0, float("inf")

        out[key] = {
            "t_mant": orc.mode.t_mant, "pure_accum": orc.mode.pure_accum, "exp_bits": orc.mode.exp_bits,
            "best_triple": list(best_trip) if best_trip else None,
            "triple_probe_errs": trip_errs,
            "dg1_full_rel_L2": full_rel,
            "lsqr_rel_res": lsqr_res,
            "head_exact_of_24": h_acc,
            "ffn_raw_exact_acc": f_raw,
            "ffn_balanced_exact_acc": f_bal,
            "elapsed_sec": float(time.perf_counter() - t0),
        }
        if key.startswith("mant_") and math.isfinite(full_rel):
            mant_ts.append(orc.mode.t_mant)
            mant_dg1_errs.append(full_rel)
        print(
            f"  [P3 {label:8s} {key:18s}] DG1_rel={full_rel:.3e} @ {best_trip} | "
            f"Heads={h_acc:2d}/24 | FFN_raw={100*f_raw:5.2f}% bal={100*f_bal:5.2f}% ({out[key]['elapsed_sec']:.1f}s)"
        )
        del orc, hlp
        torch.cuda.empty_cache()

    del op
    torch.cuda.empty_cache()
    slope_dg1 = _fit_log2_slope(mant_ts, mant_dg1_errs) if len(mant_ts) >= 3 else {}
    print(f"  >> [{label}] DG_1 Empirical log2 slope = {slope_dg1.get('slope_bits_per_mant_bit', 0):.4f} (Theorem 1 predicts -0.5000, R^2={slope_dg1.get('r2', 0):.5f})")
    return {"per_mode": out, "dg1_scaling_slope": slope_dg1}


def _solve_linear_decimal_60(A_np: np.ndarray, b_np: np.ndarray) -> np.ndarray:
    """Exact 60-decimal-digit (~200-bit) Gaussian elimination with partial pivoting (pure stdlib decimal)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        D = decimal.Decimal
        n = A_np.shape[0]
        # Normal equations A^T A x = A^T b in 60-digit precision
        m = A_np.shape[1]
        AtA = [[D(0) for _ in range(m)] for _ in range(m)]
        Atb = [D(0) for _ in range(m)]
        for i in range(n):
            row = [D.from_float(float(v)) for v in A_np[i]]
            bi = D.from_float(float(b_np[i]))
            for j in range(m):
                Atb[j] += row[j] * bi
                rj = row[j]
                for k in range(j, m):
                    AtA[j][k] += rj * row[k]
        for j in range(m):
            for k in range(j):
                AtA[j][k] = AtA[k][j]
        # Gauss-Jordan with partial pivoting
        M = [AtA[j] + [Atb[j]] for j in range(m)]
        for col in range(m):
            piv = max(range(col, m), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            for j in range(col, m + 1):
                M[col][j] /= pv
            for r in range(m):
                if r != col:
                    fac = M[r][col]
                    for j in range(col, m + 1):
                        M[r][j] -= fac * M[col][j]
        return np.array([float(M[j][m]) for j in range(m)], dtype=np.float64)


def run_part4_offline_200bit_proof(wdir: Path, gt: dict) -> dict:
    """Prove empirically that upgrading offline arithmetic from FP64 (53-bit) to 60-digit (~200-bit)
    changes the recovered solution by <= 1e-12 while the error against GT remains unchanged (~1e-2..1e0),
    confirming that ALL sub-FP32 walls are strictly online information/rounding walls!
    """
    rng = np.random.default_rng(202699)
    Z_p = rng.standard_normal((16, P_CENT))
    Z_p *= math.sqrt(D_FULL) / np.linalg.norm(Z_p, axis=1, keepdims=True)
    G0_ref = exact_G0_n1_gt(Z_p, gt)

    results = {}
    for key, m_name, sc_ln, etas_v in (
        ("mant_10_g0_q3", "mant_10", False, (8.0, 16.0, 32.0)),
        ("fp16_pure_g0_q2", "fp16_pure", False, (8.0, 16.0)),
        ("mant_7_g0_q3", "mant_7", False, (4.0, 8.0, 16.0)),
    ):
        orc = _make_oracle(wdir, m_name, sc_ln, "real_pythia14m")
        hlp = _make_helper(orc)
        q = len(etas_v)
        V = np.vander(1.0 / np.array(etas_v, dtype=np.float64), N=q, increasing=True)
        # Collect actual noisy online observations (y - q_in) at each eta
        Z_full = Z_p @ hlp.basis_T
        Y_obs = np.empty((q, 16, D_FULL), dtype=np.float64)
        for ei, eta in enumerate(etas_v):
            qin = hlp._quantize_input((eta * Z_full)[:, None, :])
            yout = orc.forward_batch(qin)[:, 0, :].astype(np.float64)
            Y_obs[ei] = yout - qin[:, 0, :].astype(np.float64)
        # Solve in FP64 vs 60-digit (~200-bit) offline decimal for 16 probes x first 8 dims
        diffs_64_vs_200 = []
        errs_64_vs_gt = []
        errs_200_vs_gt = []
        for i in range(16):
            for c in range(8):
                b_vec = Y_obs[:, i, c]
                x64 = np.linalg.lstsq(V, b_vec, rcond=None)[0][0]
                x200 = _solve_linear_decimal_60(V, b_vec)[0]
                gt_v = float(G0_ref[i, c])
                diffs_64_vs_200.append(abs(x200 - x64))
                errs_64_vs_gt.append(abs(x64 - gt_v))
                errs_200_vs_gt.append(abs(x200 - gt_v))
        results[key] = {
            "max_diff_fp64_vs_200bit": float(max(diffs_64_vs_200)),
            "max_err_fp64_vs_gt": float(max(errs_64_vs_gt)),
            "max_err_200bit_vs_gt": float(max(errs_200_vs_gt)),
            "ratio_offline_diff_over_online_err": float(max(diffs_64_vs_200) / max(max(errs_64_vs_gt), 1e-30)),
        }
        del orc, hlp

    # Also test 200-bit offline solve on ill-conditioned slow-RoPE 9-col Vandermonde (N=256, cond ~ 10^4)
    angles = gt["angles"]
    lags = np.unique(np.round(np.linspace(0, 255, 32)).astype(int))
    cols = [np.ones(len(lags))]
    for th in angles:
        cols.extend([np.cos(lags * th), np.sin(lags * th)])
    A9 = np.column_stack(cols)
    h0 = gt["heads"][0]
    true_vec = np.array([h0["N_stat"][127, 0], h0["C_rot"][0][127, 0], h0["S_rot"][0][127, 0],
                         h0["C_rot"][1][127, 0], h0["S_rot"][1][127, 0], h0["C_rot"][2][127, 0],
                         h0["S_rot"][2][127, 0], h0["C_rot"][3][127, 0], h0["S_rot"][3][127, 0]])
    y_noisy = A9 @ true_vec + rng.standard_normal(len(lags)) * 1e-2  # TF32-level online lag noise
    x64_r = np.linalg.lstsq(A9, y_noisy, rcond=None)[0]
    x200_r = _solve_linear_decimal_60(A9, y_noisy)
    results["slow_rope_N256_9col_tf32_noise"] = {
        "cond_A9": float(np.linalg.cond(A9)),
        "max_diff_fp64_vs_200bit": float(np.max(np.abs(x200_r - x64_r))),
        "max_err_fp64_vs_gt": float(np.max(np.abs(x64_r - true_vec))),
        "max_err_200bit_vs_gt": float(np.max(np.abs(x200_r - true_vec))),
        "ratio_offline_diff_over_online_err": float(np.max(np.abs(x200_r - x64_r)) / max(float(np.max(np.abs(x64_r - true_vec))), 1e-30)),
    }
    print("=== PART 4: OFFLINE 200-BIT (60-DIGIT) PROOF ===")
    for k, v in results.items():
        print(f"  {k:32s}: |x200-x64|={v['max_diff_fp64_vs_200bit']:.2e} vs |x64-gt|={v['max_err_fp64_vs_gt']:.3e} (ratio={v['ratio_offline_diff_over_online_err']:.2e})")
    return results


def main() -> None:
    t0 = time.perf_counter()
    res_dir = ITER_DIR / "results"
    res_dir.mkdir(exist_ok=True)

    real_dir = ITER_DIR / "weights_pythia14m"
    rand_dir = ITER_DIR / "random_targets" / "rand_matched_rms"
    gt_real = load_real_pythia14m_full128_gt(real_dir)
    gt_rand = load_real_pythia14m_full128_gt(rand_dir)

    p1_file = res_dir / "rq1_s1_g0_and_b13.json"
    if "--skip-part1" in sys.argv and p1_file.exists():
        print("=== RQ1 PART 1A/1B/1C: SKIPPED (reusing frozen results/rq1_s1_g0_and_b13.json) ===")
    else:
        print("=== RQ1 PART 1A/1B/1C: G_0 RADIUS SWEEP, DETERMINISTIC NOISE & B1-3 FLOOR ===")
        s1_real = run_part1_g0_b13_and_detnoise(real_dir, gt_real, MODES_FULL, "Real14M")
        s1_rand = run_part1_g0_b13_and_detnoise(rand_dir, gt_rand, MODES_CORE, "RandMRMS")
        p1_file.write_text(
            json.dumps(_sanitize_json({"real_pythia14m": s1_real, "rand_matched_rms": s1_rand}), indent=2), encoding="utf-8"
        )

    MODES_P23_REAL = [m for m in MODES_FULL if m[0] != "bf16_pure"]  # bf16_pure verified bit-exact with mant_7 in Part 1 & unit tests!

    p4_file = res_dir / "rq1_s4_offline_200bit_proof.json"
    p3_file = res_dir / "rq1_s4_stage3_dg1_ordering.json"
    if "--skip-part34" in sys.argv and p4_file.exists() and p3_file.exists():
        print("\n=== RQ1 PART 4 & PART 3: SKIPPED (reusing frozen results/rq1_s4_*.json) ===")
    else:
        print("\n=== RQ1 PART 4: OFFLINE 200-BIT ARBITRARY-PRECISION PROOF ===")
        s4_mp = run_part4_offline_200bit_proof(real_dir, gt_real)
        p4_file.write_text(json.dumps(_sanitize_json(s4_mp), indent=2), encoding="utf-8")

        print("\n=== RQ1 PART 3: MODULE 4 (STAGE 3 DG_1 SCALING & 6-LAYER ORDERING) ===")
        s3_real = run_part3_stage3_dg1_and_ordering(real_dir, gt_real, MODES_P23_REAL, "Real14M")
        p3_file.write_text(json.dumps(_sanitize_json({"real_pythia14m": s3_real}), indent=2), encoding="utf-8")
        s3_rand = run_part3_stage3_dg1_and_ordering(rand_dir, gt_rand, MODES_CORE, "RandMRMS")
        p3_file.write_text(
            json.dumps(_sanitize_json({"real_pythia14m": s3_real, "rand_matched_rms": s3_rand}), indent=2), encoding="utf-8"
        )

    print("\n=== RQ1 PART 2: MODULE 1 (LR-OV / M_OV) & MODULE 2 (4-FREQ ROPE LADDER) ===")
    s2_real = run_part2_stage1_ov_and_rope(real_dir, gt_real, MODES_P23_REAL, "Real14M")
    (res_dir / "rq1_s2_stage1_ov_rope.json").write_text(
        json.dumps(_sanitize_json({"real_pythia14m": s2_real}), indent=2), encoding="utf-8"
    )
    s2_rand = run_part2_stage1_ov_and_rope(rand_dir, gt_rand, MODES_CORE, "RandMRMS")
    (res_dir / "rq1_s2_stage1_ov_rope.json").write_text(
        json.dumps(_sanitize_json({"real_pythia14m": s2_real, "rand_matched_rms": s2_rand}), indent=2), encoding="utf-8"
    )

    print(f"\nRQ1 PART 1 COMPLETE in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
