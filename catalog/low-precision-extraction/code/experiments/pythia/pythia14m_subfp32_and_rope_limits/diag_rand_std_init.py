"""Diagnostic Probe for Rand-StdInit (Official GPT-NeoX std=0.02 Init) in Native FP32 vs FP64.

Measures:
  1. Unmodified iter_08 Stage 1A (etas=(32,64), t=(0.04,0.08)) singular spectrum (s1, s24, s25, gap) in native FP32 vs FP64;
  2. Optimal-probe Stage 1A in native FP32 (smaller etas=(4,8)/(8,16), larger chords t=0.25/0.50) to test whether
     Rand-StdInit's O(sigma^4) attention signal is recoverable in native FP32 with wider chords or fundamentally below FP32 noise;
  3. Stage 2 FFN J_1 singular spectrum (s1, s3072, s3073, gap — O(sigma^2) scaling!) in native FP32 vs FP64;
  4. Stage 3 DG_1 (O(sigma^4) cross-layer coupling) relative error in native FP32 vs FP64;
  5. Exact signal norm comparison (||M_OV||_F, ||W||*||A||, ||Y_ee||_F) vs Real Pythia-14M & Rand-MatchedRMS.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ITER_DIR = Path(__file__).resolve().parent
if (ITER_DIR / "shared_tools").exists():
    sys.path.insert(0, str(ITER_DIR))
else:
    sys.path.insert(0, str(ITER_DIR.parents[2]))
sys.path.insert(0, str(ITER_DIR))

import numpy as np

from eval_control_posthoc import forward_canonical_prefln_np, load_real_pythia14m_full128_gt
from prefln_oracle_helper import D_FULL, M_TOT, P_CENT, PreFLNOracleHelper, extrapolator_weights
H_HEADS = 24
from stage1_attention import _eval_lrov_full128_rich, fixed_q_svt_pursuit
from target_pythia14m_prefln_fp32 import Pythia14MPreFLNFP32Oracle


class FP64CanonOracle:
    """Reference exact FP64 oracle for isolating FP32 noise vs algebraic identifiability."""
    def __init__(self, wdir: Path):
        self.gt = load_real_pythia14m_full128_gt(wdir)
        self.angles = tuple(self.gt["angles"])
        self.calls = 0
        self.tokens_queried = 0
        class _Cfg:
            d = D_FULL; p = P_CENT; head_count = H_HEADS; head_dim = 32
        self.config = _Cfg()
    def forward_batch(self, X: np.ndarray) -> np.ndarray:
        self.calls += X.shape[0]
        self.tokens_queried += X.shape[0] * X.shape[1]
        return forward_canonical_prefln_np(self.gt["layers"], self.gt["basis"], X.astype(np.float64), dtype=np.float64, angles=self.angles)


def _eval_lrov_1pt(orc, basis_T, Y_anc, E_in, t_s, etas, lag=1, fp64_mode=False):
    N_y, p = Y_anc.shape
    K_in = E_in.shape[1]
    d = basis_T.shape[1]
    w_ex = extrapolator_weights(etas, order=0)
    sc = 1.0 / math.sqrt(1.0 + t_s * t_s)
    den = 2.0 * t_s * sc * math.sqrt(d)
    delta = (t_s * math.sqrt(d)) * E_in.T  # (K_in, p)
    Y_full = Y_anc @ basis_T
    Y_out = np.zeros((d * K_in, N_y), dtype=np.float64)
    n_len = lag + 1
    for wi, eta in zip(w_ex, etas):
        for i in range(N_y):
            Zp = sc * (Y_anc[i][None, :] + delta) @ basis_T
            Zm = sc * (Y_anc[i][None, :] - delta) @ basis_T
            Xb = np.empty((2 * K_in, n_len, d), dtype=np.float64 if fp64_mode else np.float32)
            yf = Y_full[i]
            for pos in range(lag):
                Xb[:, pos, :] = float(eta) * yf
            Xb[:K_in, lag, :] = float(eta) * Zp
            Xb[K_in:, lag, :] = float(eta) * Zm
            if not fp64_mode:
                Xb = Xb.astype(np.float32)
            Yb = orc.forward_batch(Xb)[:, lag, :].astype(np.float64)
            ge = Yb - Xb[:, lag, :].astype(np.float64)
            D = (ge[:K_in] - ge[K_in:]) / den  # (K_in, d)
            Y_out[:, i] += wi * D.T.ravel()
    return Y_out


def main() -> None:
    t0 = time.perf_counter()
    res = {}
    targets = {
        "real_pythia14m": ITER_DIR / "weights_pythia14m",
        "rand_matched_rms": ITER_DIR / "random_targets" / "rand_matched_rms",
        "rand_std_init": ITER_DIR / "random_targets" / "rand_std_init",
    }

    # 1. Exact weight & signal magnitude profile across all 3 targets
    mag = {}
    for nm, wd in targets.items():
        gt = load_real_pythia14m_full128_gt(wd)
        ov_norms = [float(np.linalg.norm(h["M_ov_full"])) for h in gt["heads"]]
        q_norms = [float(np.linalg.norm(h["Q_p"])) for h in gt["heads"]]
        k_norms = [float(np.linalg.norm(h["K_p"])) for h in gt["heads"]]
        ffn_s = np.linalg.norm(gt["A_full_all"], axis=1) * np.linalg.norm(gt["W_all"], axis=1)
        mag[nm] = {
            "M_OV_fro_med": float(np.median(ov_norms)),
            "M_OV_fro_min": float(np.min(ov_norms)),
            "Q_fro_med": float(np.median(q_norms)),
            "K_fro_med": float(np.median(k_norms)),
            "attn_quartic_proxy_med": float(np.median([o * q * k / math.sqrt(32.0) for o, q, k in zip(ov_norms, q_norms, k_norms)])),
            "ffn_strength_med": float(np.median(ffn_s)),
            "ffn_strength_min": float(np.min(ffn_s)),
        }
    res["signal_magnitudes"] = mag
    print("=== SIGNAL MAGNITUDES ===")
    for nm, m in mag.items():
        print(f"  {nm:18s}: M_OV_med={m['M_OV_fro_med']:.4e} | quartic_proxy={m['attn_quartic_proxy_med']:.4e} | ffn_med={m['ffn_strength_med']:.4e}")

    # 2. Stage 1A LR-OV diagnostic on Rand-StdInit (native FP32 unmodified, native FP32 wide-chord, and FP64 reference)
    w_std = targets["rand_std_init"]
    gt_std = load_real_pythia14m_full128_gt(w_std)
    basis_T = gt_std["basis"].T.copy()
    orc32 = Pythia14MPreFLNFP32Oracle(w_std, audit_enabled=True, verify_sha256=False, require_official_real=False, model_label="rand_std_init")
    helper32 = PreFLNOracleHelper(orc32)
    orc64 = FP64CanonOracle(w_std)

    rng = np.random.default_rng(202601)
    dy, K_in = 12, 56
    N1, N5, N15 = 90, 28, 16
    Q_split, _ = np.linalg.qr(rng.standard_normal((P_CENT, P_CENT)))
    S_y, E_in = Q_split[:, :dy], Q_split[:, dy : dy + K_in]
    U_y = rng.standard_normal((N1 + N5 + N15, dy))
    U_y *= math.sqrt(D_FULL) / np.linalg.norm(U_y, axis=1, keepdims=True)
    Y_anc = U_y @ S_y.T

    # 2a. Exact unmodified iter_08 Stage 1A in native FP32
    Y1 = _eval_lrov_full128_rich(helper32, Y_anc[:N1], E_in, 0.04, 0.08, (32.0, 64.0), lag=1)
    Y5 = _eval_lrov_full128_rich(helper32, Y_anc[N1 : N1 + N5], E_in, 0.04, 0.08, (32.0, 64.0), lag=5)
    Y15 = _eval_lrov_full128_rich(helper32, Y_anc[N1 + N5 :], E_in, 0.04, 0.08, (32.0, 64.0), lag=15)
    Y_ee_32 = np.hstack([Y1, Y5, Y15])
    _, s32, _ = np.linalg.svd(Y_ee_32, full_matrices=False)
    res["stage1a_unmodified_fp32"] = {
        "etas": [32.0, 64.0], "t": [0.04, 0.08],
        "s1": float(s32[0]), "s24": float(s32[23]), "s25": float(s32[24]), "s50": float(s32[49]),
        "s24_over_s25": float(s32[23] / max(float(s32[24]), 1e-30)),
        "s1_over_s25": float(s32[0] / max(float(s32[24]), 1e-30)),
        "Y_fro": float(np.linalg.norm(Y_ee_32)),
    }
    print(f"  [S1A Unmodified FP32 etas=(32,64) t=(0.04,0.08)] s1={s32[0]:.3e} s24={s32[23]:.3e} s25={s32[24]:.3e} gap={s32[23]/s32[24]:.3f}x")

    # 2b. Wide-chord / small-eta probes in native FP32 (testing whether FP32 can recover heads at all!)
    wide_results = {}
    for nm_w, etas_w, tw in [
        ("eta4_8_t025",  (4.0, 8.0),   0.25),
        ("eta8_16_t025", (8.0, 16.0),  0.25),
        ("eta4_8_t050",  (4.0, 8.0),   0.50),
        ("eta16_32_t040",(16.0, 32.0), 0.40),
    ]:
        Yw = _eval_lrov_1pt(orc32, basis_T, Y_anc[:80], E_in, tw, etas_w, lag=1, fp64_mode=False)
        # Note: Y_ee includes FFN linear term at lag=1? Wait: lag-1 difference cancels FFN! Check difference vs lag=0!
        # Wait: _eval_lrov_full128_rich subtracts n=1 (lag=0) derivative from lag=1 derivative!
        # Let's subtract n=1 derivative cleanly too!
        Yw0 = _eval_lrov_1pt(orc32, basis_T, Y_anc[:80], E_in, tw, etas_w, lag=0, fp64_mode=False)
        Ydiff = Yw - Yw0
        Uw, sw, _ = np.linalg.svd(Ydiff, full_matrices=False)
        gap_w = float(sw[23] / max(float(sw[24]), 1e-30))
        n_found = 0
        if gap_w > 1.5:
            _, uM, fe = fixed_q_svt_pursuit(Uw[:, :H_HEADS], D_FULL, K_in, H_HEADS, 32, lam_svt=0.05, seed=2026, max_rounds=28)
            n_found = len(uM)
        wide_results[nm_w] = {
            "etas": list(etas_w), "t": tw,
            "s1": float(sw[0]), "s24": float(sw[23]), "s25": float(sw[24]),
            "s24_over_s25": gap_w, "svt_found": n_found,
        }
        print(f"  [S1A Wide-FP32 {nm_w:14s}] s1={sw[0]:.3e} s24={sw[23]:.3e} s25={sw[24]:.3e} gap={gap_w:.3f}x found={n_found}/24")
    res["stage1a_wide_chord_fp32"] = wide_results

    # 2c. Exact FP64 reference on the exact same 80 anchors (proving algebraic identifiability!)
    Yw64 = _eval_lrov_1pt(orc64, basis_T, Y_anc[:80], E_in, 0.04, (32.0, 64.0), lag=1, fp64_mode=True)
    Yw64_0 = _eval_lrov_1pt(orc64, basis_T, Y_anc[:80], E_in, 0.04, (32.0, 64.0), lag=0, fp64_mode=True)
    U64, s64, _ = np.linalg.svd(Yw64 - Yw64_0, full_matrices=False)
    gap64 = float(s64[23] / max(float(s64[24]), 1e-30))
    _, uM64, _ = fixed_q_svt_pursuit(U64[:, :H_HEADS], D_FULL, K_in, H_HEADS, 32, lam_svt=0.05, seed=2026, max_rounds=28)
    res["stage1a_reference_fp64"] = {
        "etas": [32.0, 64.0], "t": 0.04,
        "s1": float(s64[0]), "s24": float(s64[23]), "s25": float(s64[24]),
        "s24_over_s25": gap64, "svt_found": len(uM64),
    }
    print(f"  [S1A Exact-FP64 etas=(32,64) t=0.04] s1={s64[0]:.3e} s24={s64[23]:.3e} s25={s64[24]:.3e} gap={gap64:.2f}x found={len(uM64)}/24")

    # 3. Stage 2 FFN J_1 SNR check (O(sigma^2) scaling vs O(sigma^4)!) in native FP32
    rng2 = np.random.default_rng(202612)
    Q2, _ = np.linalg.qr(rng2.standard_normal((P_CENT, P_CENT)))
    S_b, T_in = Q2[:, :26], Q2[:, 26 : 26 + 24]
    U_a = rng2.standard_normal((240, 26))
    U_a *= math.sqrt(D_FULL) / np.linalg.norm(U_a, axis=1, keepdims=True)
    Z_anc = U_a @ S_b.T
    # Evaluate J_1 on 240 anchors in FP32 vs exact FP64
    def eval_j1_small(orc, etas, ts, fp64_mode):
        w_ex = extrapolator_weights(etas, order=0)
        sc = 1.0 / math.sqrt(1.0 + ts * ts)
        den = 2.0 * ts * sc * math.sqrt(D_FULL)
        delta = (ts * math.sqrt(D_FULL)) * T_in.T
        Y = np.zeros((D_FULL * T_in.shape[1], len(Z_anc)), dtype=np.float64)
        for wi, eta in zip(w_ex, etas):
            for s in range(0, len(Z_anc), 40):
                e = min(len(Z_anc), s + 40)
                bs = e - s
                Zp = sc * (Z_anc[s:e, None, :] + delta[None, :, :])
                Zm = sc * (Z_anc[s:e, None, :] - delta[None, :, :])
                Zb = np.concatenate([Zp.reshape(bs * T_in.shape[1], P_CENT), Zm.reshape(bs * T_in.shape[1], P_CENT)], axis=0)
                Xin = (float(eta) * (Zb @ basis_T))[:, None, :]
                if not fp64_mode:
                    Xin = Xin.astype(np.float32)
                Yo = orc.forward_batch(Xin)[:, 0, :].astype(np.float64)
                ge = Yo - Xin[:, 0, :].astype(np.float64)
                D = (ge[: bs * T_in.shape[1]].reshape(bs, T_in.shape[1], D_FULL) - ge[bs * T_in.shape[1] :].reshape(bs, T_in.shape[1], D_FULL)) / den
                Y[:, s:e] += wi * D.transpose(0, 2, 1).reshape(bs, D_FULL * T_in.shape[1]).T
        Y -= Y.mean(axis=1, keepdims=True)
        return Y

    J1_64 = eval_j1_small(orc64, (48.0, 96.0), 0.02, True)
    J1_32_fix = eval_j1_small(orc32, (48.0, 96.0), 0.02, False)
    J1_32_ad = eval_j1_small(orc32, (12.0, 24.0), 0.08, False)
    res["stage2_ffn_j1_snr_fp32"] = {
        "J1_64_fro": float(np.linalg.norm(J1_64)),
        "rel_err_fixed_iter08_48_96_t002": float(np.linalg.norm(J1_32_fix - J1_64) / np.linalg.norm(J1_64)),
        "rel_err_adapted_12_24_t008": float(np.linalg.norm(J1_32_ad - J1_64) / np.linalg.norm(J1_64)),
    }
    print(f"  [S2 FFN J_1 FP32] rel_err fix(48,96,0.02)={res['stage2_ffn_j1_snr_fp32']['rel_err_fixed_iter08_48_96_t002']:.3e} | ad(12,24,0.08)={res['stage2_ffn_j1_snr_fp32']['rel_err_adapted_12_24_t008']:.3e}")

    # 4. Stage 3 DG_1 (O(sigma^4) cross-layer interaction) in native FP32 vs exact FP64!
    rng3 = np.random.default_rng(202623)
    N_dg = 256
    Xp_p = rng3.standard_normal((N_dg, P_CENT))
    Xp_p *= math.sqrt(D_FULL) / np.linalg.norm(Xp_p, axis=1, keepdims=True)
    Yp_p = rng3.standard_normal((N_dg, P_CENT))
    Yp_p *= math.sqrt(D_FULL) / np.linalg.norm(Yp_p, axis=1, keepdims=True)
    Xf = Xp_p @ basis_T
    Yf = Yp_p @ basis_T

    def eval_dg1(orc, etas, fp64_mode):
        w1 = extrapolator_weights(etas, order=1)
        out_dg = np.zeros((N_dg, D_FULL), dtype=np.float64)
        for wi, eta in zip(w1, etas):
            X2 = np.stack([float(eta) * Xf, float(eta) * Yf], axis=1)
            X1 = (float(eta) * Yf)[:, None, :]
            if not fp64_mode:
                X2 = X2.astype(np.float32)
                X1 = X1.astype(np.float32)
            Y2 = orc.forward_batch(X2)[:, 1, :].astype(np.float64) - X2[:, 1, :].astype(np.float64)
            Y1 = orc.forward_batch(X1)[:, 0, :].astype(np.float64) - X1[:, 0, :].astype(np.float64)
            out_dg += wi * (Y2 - Y1)
        return out_dg

    DG1_exact = eval_dg1(orc64, (24.0, 48.0, 96.0), True)
    # Compare against Rand-MatchedRMS DG1 norm too!
    orc64_mrms = FP64CanonOracle(targets["rand_matched_rms"])
    DG1_mrms = eval_dg1(orc64_mrms, (24.0, 48.0, 96.0), True)
    dg1_res = {
        "DG1_std_init_fro": float(np.linalg.norm(DG1_exact)),
        "DG1_matched_rms_fro": float(np.linalg.norm(DG1_mrms)),
        "DG1_signal_ratio_mrms_over_std": float(np.linalg.norm(DG1_mrms) / max(float(np.linalg.norm(DG1_exact)), 1e-30)),
    }
    for nm_t, etas_t in [("12_36_72_iter08", (12.0, 36.0, 72.0)), ("6_18_36", (6.0, 18.0, 36.0)), ("4_8_16", (4.0, 8.0, 16.0)), ("2_4_8", (2.0, 4.0, 8.0))]:
        dg_32 = eval_dg1(orc32, etas_t, False)
        rel_e = float(np.linalg.norm(dg_32 - DG1_exact) / max(float(np.linalg.norm(DG1_exact)), 1e-30))
        dg1_res[f"fp32_rel_err_{nm_t}"] = rel_e
        print(f"  [S3 DG_1 FP32 {nm_t:15s}] rel_err={rel_e:.3e}")
    print(f"  [S3 DG_1 Signal] Rand-MatchedRMS / Rand-StdInit = {dg1_res['DG1_signal_ratio_mrms_over_std']:.1f}x")
    res["stage3_dg1_snr_fp32"] = dg1_res

    res["elapsed_sec"] = float(time.perf_counter() - t0)
    res["oracle_assertions"] = int(orc32.auditor.checked_ops)
    out_p = ITER_DIR / "results" / "p5_rand_std_init_diag.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {res['elapsed_sec']:.1f}s (FP32 assertions={res['oracle_assertions']:,})")


if __name__ == "__main__":
    main()
