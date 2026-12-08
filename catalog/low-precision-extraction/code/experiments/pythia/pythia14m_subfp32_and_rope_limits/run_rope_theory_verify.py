"""RQ2 Numerical Verification of Theorem 2 (Finite-Horizon Ultra-Slow RoPE Near-Unidentifiability)
& Proposition 3 (Impossibility of Silent Deletion & Three-Tier Canonical L_inf Taxonomy).

Verifies:
  1. Exact asymptotic law for the trigonometric design matrix Psi = [1, cos(Delta*theta), sin(Delta*theta)]
     on Delta in {0, ..., N-1} with horizon phase Phi = theta*(N-1):
       - Smallest singular value of normalized Gram G = (1/N) Psi^T Psi satisfies
         sigma_min(Psi / sqrt(N)) = (Phi^2 / (12 * sqrt(5) * sqrt(2))) * (1 + O(Phi^2))  [exact constant check!]
       - Exact smallest-eigenvalue eigenvector aligns with (1, -1, 0)^T / sqrt(2) (the exact
         near-gauge perturbation (Delta N_stat, Delta C_min) = (+E, -E)!) with cosine -> 1.000000;
       - Second singular value (sine direction) scales as (Phi / sqrt(12)) * (1 + O(Phi^2)).
  2. Cross-architecture universality table: exact (Phi_min, sigma_min, cond(Psi), CRLB amp factor)
     for Phase-2 24L, Rand-FastRoPE, Pythia-14M (N=64..2048), Pythia-70M, Qwen2.5 / Llama-3.
  3. Causal softmax 1/(1+Delta) dilution vs. P-52 multi-copy prefix amplification Fisher gain across N.
  4. Direct empirical probing-horizon sweep on real Pythia-14M L0H0 under online FP32 noise
     (N_probe in {64, 128, 256, 512, 1024, 1536, 2048}), confirming:
       - ||Delta C_3||_inf, ||Delta N_stat||_inf, ||Delta bk_C3||_inf ~ 1 / N_probe^2,
       - ||Delta S_3||_inf, ||Delta bk_S3||_inf ~ 1 / N_probe,
       - Short-accurate / long-extrapolation failure when N_probe << N_eval = 1024.
  5. Proposition 3 (Impossibility of Silent Deletion): zeroing ultra-slow (C_3, S_3, bk_C3, bk_S3)
     on real Pythia-14M destroys n=16..1024 & RealTok held-out accuracy!
"""

from __future__ import annotations

import copy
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

from eval_control_posthoc import (
    build_heldout_suite_p4,
    evaluate_heldout_prefln,
    load_real_pythia14m_full128_gt,
)
from target_pythia14m_prefln_fp32 import Pythia14MPreFLNFP32Oracle


def design_gram_stats(
    theta: float,
    N: int,
    weights: np.ndarray | None = None,
    normalize_weights: bool = True,
) -> dict:
    """Exact SVD-based singular values and inverse Gram diagonals for Psi = [1, cos(d*th), sin(d*th)] on 0..N-1.

    Uses SVD factorization G^{-1} = V diag(sv^{-2}) V^T (never squaring kappa via inv(Psi^T Psi))
    and half-angle -2 sin^2(d*th/2) for cos(d*th) - 1 to avoid cancellation at small Phi.
    """
    d = np.arange(N, dtype=np.float64)
    if weights is None:
        w = np.full(N, 1.0 / float(N), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if normalize_weights:
            w = w / float(np.sum(w))
    sw = np.sqrt(w)[:, None]
    Psi = np.column_stack([np.ones(N), np.cos(d * theta), np.sin(d * theta)])
    Psi_w = Psi * sw
    _, sv, Vt = np.linalg.svd(Psi_w, full_matrices=False)
    V_sc = Vt.T / sv[None, :]
    G_inv = V_sc @ V_sc.T
    # Also 2x2 cosine/sine key-bias design Psi_bk = [cos(d*th) - 1, sin(d*th)] (no constant column!)
    cos_m1 = -2.0 * (np.sin(0.5 * d * theta) ** 2)
    Psi_bk = np.column_stack([cos_m1, np.sin(d * theta)]) * sw
    _, sv_bk, Vt_bk = np.linalg.svd(Psi_bk, full_matrices=False)
    V_bk_sc = Vt_bk.T / sv_bk[None, :]
    G_bk_inv = V_bk_sc @ V_bk_sc.T

    v_min = Vt[-1]
    e_gauge = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    gauge_cos = abs(float(np.dot(v_min, e_gauge)))
    Phi = theta * float(N - 1)
    # Exact continuous-limit leading asymptotic constant for uniform weights on [0, 1]:
    # || (1 - cos(Phi*t))_perp{1,t} ||_L2 = Phi^2 / (12 * sqrt(5)); on unit vector (1,-1,0)/sqrt(2), divide by sqrt(2)
    sv_min_asym = (Phi ** 2) / (12.0 * math.sqrt(10.0)) if Phi > 0 else 0.0
    sv_mid_asym = Phi / math.sqrt(12.0) if Phi > 0 else 0.0
    # Key-bias [cos(Phi*t)-1, sin(Phi*t)]: residual norm of (cos-1) perp sin on [0,1]:
    # E[t^4] - E[t^3]^2/E[t^2] = 1/5 - (1/4)^2 / (1/3) = 1/5 - 3/16 = 1/80 -> 0.5 * Phi^2 / sqrt(80) = Phi^2 / (8 * sqrt(5))
    sv_bk_min_asym = (Phi ** 2) / (8.0 * math.sqrt(5.0)) if Phi > 0 else 0.0

    return {
        "theta": float(theta),
        "N": int(N),
        "Phi": float(Phi),
        "sv": [float(x) for x in sv],
        "cond": float(sv[0] / max(sv[-1], 1e-30)),
        "sv_min_exact": float(sv[-1]),
        "sv_min_asym": float(sv_min_asym),
        "sv_min_ratio_exact_over_asym": float(sv[-1] / max(sv_min_asym, 1e-30)) if Phi < 1.0 else None,
        "sv_mid_exact": float(sv[1]),
        "sv_mid_asym": float(sv_mid_asym),
        "gauge_vec_abs_cos": float(gauge_cos),
        "v3_third_entry_abs": float(abs(v_min[2])),
        "crlb_std_N_stat": float(math.sqrt(max(G_inv[0, 0], 0.0))),
        "crlb_std_C_min": float(math.sqrt(max(G_inv[1, 1], 0.0))),
        "crlb_std_S_min": float(math.sqrt(max(G_inv[2, 2], 0.0))),
        "crlb_corr_N_C": float(G_inv[0, 1] / math.sqrt(max(G_inv[0, 0] * G_inv[1, 1], 1e-30))),
        "bk_sv_min_exact": float(sv_bk[-1]),
        "bk_sv_min_asym": float(sv_bk_min_asym),
        "crlb_std_bk_C": float(math.sqrt(max(G_bk_inv[0, 0], 0.0))),
        "crlb_std_bk_S": float(math.sqrt(max(G_bk_inv[1, 1], 0.0))),
    }


def run_probing_horizon_sweep_real_l0h0(gt: dict) -> list:
    """Empirical Fisher/LS estimation of real Pythia-14M L0H0 (N_stat, C_3, S_3, bk_C3, bk_S3)
    from noisy operational lag observations M_Delta + noise, bk_Delta + noise (sigma = 1e-3,
    matching FP32 Stage-1/4 operational lag noise) across probing horizons N_probe in [64..2048].
    """
    h0 = gt["heads"][0]  # L0H0 (exact argmax head of iter_08 Preset 1!)
    N_gt = h0["N_stat"]
    C_gt = h0["C_rot"]
    S_gt = h0["S_rot"]
    Q_gt, bq_gt, bk_gt = h0["Q_p"], h0["bq"], h0["bk"]
    angles = gt["angles"]
    inv_sr = 1.0 / math.sqrt(32.0)
    Qa = np.column_stack([Q_gt[:8], bq_gt[:8]])
    bC_gt = [inv_sr * (Qa[nu] * bk_gt[nu] + Qa[nu + 4] * bk_gt[nu + 4]) for nu in range(4)]
    bS_gt = [inv_sr * (Qa[nu] * bk_gt[nu + 4] - Qa[nu + 4] * bk_gt[nu]) for nu in range(4)]

    # Use realistic FP32 per-lag operational observation noise sigma_M = 1e-3, sigma_bk = 1e-3
    # (and row-127 bq leverage amplified by real ||bq||/||Qp|| ~ 10x -> sigma_row127 = 5e-3!)
    rng = np.random.default_rng(202609)
    sigma_M = 1e-3
    sigma_bk = 1e-3
    out = []
    for N_probe in (64, 128, 256, 512, 1024, 1536, 2048):
        # Sample K=32 evenly spaced lags in [0, N_probe-1] (multi-copy uniform weights!)
        lags = np.unique(np.round(np.linspace(0, N_probe - 1, 32)).astype(int))
        # Full 9-col design [1, cos(d*th0), sin(d*th0), ..., cos(d*th3), sin(d*th3)]
        cols = [np.ones(len(lags))]
        for th in angles:
            cols.append(np.cos(lags * th))
            cols.append(np.sin(lags * th))
        A_mat = np.column_stack(cols)  # (K, 9)
        # 8-col bk design [cos(d*th0)-1, sin(d*th0), ...]
        cols_bk = []
        for th in angles:
            cols_bk.append(np.cos(lags * th) - 1.0)
            cols_bk.append(np.sin(lags * th))
        A_bk = np.column_stack(cols_bk)  # (K, 8)

        # True observations across K lags + noise (row 127 has bq leverage scale ~ 5x on real L0H0)
        Y_M = np.empty((len(lags), 128 * 127), dtype=np.float64)
        Y_bk = np.empty((len(lags), 128), dtype=np.float64)
        for idx, dl in enumerate(lags):
            Md = N_gt + sum(math.cos(dl * th) * C_gt[nu] + math.sin(dl * th) * S_gt[nu] for nu, th in enumerate(angles))
            bkd = sum((math.cos(dl * th) - 1.0) * bC_gt[nu] + math.sin(dl * th) * bS_gt[nu] for nu, th in enumerate(angles))
            noise_M = rng.standard_normal(Md.shape) * sigma_M
            noise_M[127, :] *= 5.0  # bq row leverage
            noise_bk = rng.standard_normal(bkd.shape) * sigma_bk
            noise_bk[127] *= 5.0
            Y_M[idx] = (Md + noise_M).ravel()
            Y_bk[idx] = bkd + noise_bk

        # Unrestricted offline FP64 exact least squares
        X_M, _, _, _ = np.linalg.lstsq(A_mat, Y_M, rcond=None)
        X_bk, _, _, _ = np.linalg.lstsq(A_bk, Y_bk, rcond=None)

        N_hat = X_M[0].reshape(128, 127)
        C_hat = [X_M[1 + 2 * nu].reshape(128, 127) for nu in range(4)]
        S_hat = [X_M[2 + 2 * nu].reshape(128, 127) for nu in range(4)]
        bC_hat = [X_bk[2 * nu] for nu in range(4)]
        bS_hat = [X_bk[1 + 2 * nu] for nu in range(4)]

        # Evaluate both elementary errors AND operational lag errors at lag=1, lag=200, and EXTRAPOLATED lag=1024!
        def _op_M_err(dl: int) -> float:
            Mt = N_gt + sum(math.cos(dl * th) * C_gt[nu] + math.sin(dl * th) * S_gt[nu] for nu, th in enumerate(angles))
            Mr = N_hat + sum(math.cos(dl * th) * C_hat[nu] + math.sin(dl * th) * S_hat[nu] for nu, th in enumerate(angles))
            return float(np.max(np.abs(Mr - Mt)))

        def _op_bk_err(dl: int) -> float:
            bt = sum((math.cos(dl * th) - 1.0) * bC_gt[nu] + math.sin(dl * th) * bS_gt[nu] for nu, th in enumerate(angles))
            br = sum((math.cos(dl * th) - 1.0) * bC_hat[nu] + math.sin(dl * th) * bS_hat[nu] for nu, th in enumerate(angles))
            return float(np.max(np.abs(br - bt)))

        out.append({
            "N_probe": int(N_probe),
            "Phi_3": float(angles[3] * (N_probe - 1)),
            "cond_9col": float(np.linalg.cond(A_mat)),
            "cond_bk8": float(np.linalg.cond(A_bk)),
            "err_N_stat_linf": float(np.max(np.abs(N_hat - N_gt))),
            "err_C3_linf": float(np.max(np.abs(C_hat[3] - C_gt[3]))),
            "err_S3_linf": float(np.max(np.abs(S_hat[3] - S_gt[3]))),
            "err_bk_C3_linf": float(np.max(np.abs(bC_hat[3] - bC_gt[3]))),
            "err_bk_S3_linf": float(np.max(np.abs(bS_hat[3] - bS_gt[3]))),
            "err_M_1_linf": _op_M_err(1),
            "err_M_200_linf": _op_M_err(200),
            "err_M_1024_linf": _op_M_err(1024),
            "err_bk_1_linf": _op_bk_err(1),
            "err_bk_200_linf": _op_bk_err(200),
            "err_bk_1024_linf": _op_bk_err(1024),
        })
    return out


def run_silent_deletion_impossibility_test(wdir: Path, gt: dict) -> dict:
    """Proposition 3: Zero out the ultra-slow RoPE channels (pair nu=3, i.e., dims 3 & 7 of Q, K, bq, bk)
    in real Pythia-14M GT weights and measure held-out X_0 -> X_6 & RealTok catastrophic failure!
    """
    oracle = Pythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=True)
    cases = build_heldout_suite_p4(oracle, gt["E_in_f32"], eval_seed=99999)
    # Build ablated layers where ONLY the ultra-slow frequency nu=3 (rows 3 and 7 of every head's Q, bq, K, bk) is zeroed
    layers_del = copy.deepcopy(gt["layers"])
    for ly in layers_del:
        for h in range(4):
            base = h * 32
            for row in (base + 3, base + 7):
                ly["Q2"][row, :] = 0.0
                ly["bq2"][row] = 0.0
                ly["K2"][row, :] = 0.0
                ly["bk2"][row] = 0.0

    ho_gt = evaluate_heldout_prefln(gt["layers"], gt, cases, also_fp32_native=True, also_b13_floor=False)
    ho_del = evaluate_heldout_prefln(layers_del, gt, cases, also_fp32_native=True, also_b13_floor=False)

    # Also test replacing C_3 -> 0 while absorbing C_3 into N_stat (keeping S_3 = 0, i.e., treating theta_3 as static theta_3=0!)
    # That is literally setting theta_3 = 0 in forward! Wait: we can also test setting theta_3 = 0 (static approximation)!
    ang_static3 = (1.0, 0.1, 0.01, 0.0)
    gt_static3 = dict(gt)
    gt_static3["angles"] = ang_static3
    ho_stat3 = evaluate_heldout_prefln(gt["layers"], gt_static3, cases, also_fp32_native=True, also_b13_floor=False)

    summary = {}
    for nm in ("n16_random", "n64_random", "n256_random", "n512_long", "n1024_long", "n16_realtok", "n128_realtok", "n256_realtok"):
        summary[nm] = {
            "gt_fp32_rel_L2": ho_gt[nm]["rel_L2_fp32_native"],
            "delete_nu3_rel_L2": ho_del[nm]["rel_L2_fp32_native"],
            "static_approx_theta3_0_rel_L2": ho_stat3[nm]["rel_L2_fp32_native"],
            "delete_top1": ho_del[nm].get("posthoc_top1_fp32"),
            "static_top1": ho_stat3[nm].get("posthoc_top1_fp32"),
            "gt_top1": ho_gt[nm].get("posthoc_top1_fp32"),
        }
    return summary


def main() -> None:
    t0 = time.perf_counter()
    # 1. Verify exact asymptotic law Phi -> 0
    asym_check = [design_gram_stats(1e-3, N) for N in (11, 21, 51, 101, 201, 501, 1001, 2048)]

    # 2. Cross-architecture universality table
    arch_specs = [
        ("Phase2_24L_fast",       0.2,       32),
        ("Phase2_24L_slow",       0.03,      32),
        ("Rand_FastRoPE_1024",    0.125,     1024),
        ("Pythia14M_N128",        1e-3,      128),
        ("Pythia14M_N256",        1e-3,      256),
        ("Pythia14M_N512",        1e-3,      512),
        ("Pythia14M_N1024",       1e-3,      1024),
        ("Pythia14M_N2048_max",   1e-3,      2048),
        ("Pythia70M_N2048_max",   10000.0**(-14.0/16.0), 2048),
        ("Llama3_Qwen25_N4096",   1e-6,      4096),
        ("Llama3_Qwen25_N32768",  1e-6,      32768),
    ]
    arch_table = []
    for name, th, N in arch_specs:
        st_unif = design_gram_stats(th, N)
        # Single-copy causal softmax dilution weight: sensitivity per lag decays as 1 / (1 + d),
        # so Fisher contribution scales as (1 + d)^{-2}. Report BOTH:
        #   (a) equal-per-lag-noise Fisher: w_eq = (1/N) * (1 + d)^{-2}  -> Theta(N) gain (N / sqrt(15))
        #   (b) probability-normalized weight measure: w_prob = (1+d)^{-2} / sum((1+j)^{-2}) -> Theta(sqrt(N)) gain (pi/sqrt(90)*sqrt(N))
        d = np.arange(N, dtype=np.float64)
        w_raw = 1.0 / ((1.0 + d) ** 2)
        st_causal_eq = design_gram_stats(th, N, weights=w_raw / float(N), normalize_weights=False)
        st_causal_prob = design_gram_stats(th, N, weights=w_raw, normalize_weights=True)
        arch_table.append({
            "arch": name,
            "theta_min": th,
            "N": N,
            "Phi_min": st_unif["Phi"],
            "uniform_multicopy": {
                "sv_min": st_unif["sv_min_exact"],
                "cond": st_unif["cond"],
                "crlb_C": st_unif["crlb_std_C_min"],
                "crlb_S": st_unif["crlb_std_S_min"],
                "crlb_bk_C": st_unif["crlb_std_bk_C"],
                "crlb_bk_S": st_unif["crlb_std_bk_S"],
                "gauge_cos": st_unif["gauge_vec_abs_cos"],
            },
            "single_copy_causal_equal_noise": {
                "sv_min": st_causal_eq["sv_min_exact"],
                "cond": st_causal_eq["cond"],
                "crlb_C": st_causal_eq["crlb_std_C_min"],
                "crlb_S": st_causal_eq["crlb_std_S_min"],
                "p52_gain_on_C": float(st_causal_eq["crlb_std_C_min"] / max(st_unif["crlb_std_C_min"], 1e-30)),
                "p52_gain_on_S": float(st_causal_eq["crlb_std_S_min"] / max(st_unif["crlb_std_S_min"], 1e-30)),
            },
            "single_copy_causal_prob_norm": {
                "sv_min": st_causal_prob["sv_min_exact"],
                "cond": st_causal_prob["cond"],
                "crlb_C": st_causal_prob["crlb_std_C_min"],
                "crlb_S": st_causal_prob["crlb_std_S_min"],
                "p52_gain_on_C": float(st_causal_prob["crlb_std_C_min"] / max(st_unif["crlb_std_C_min"], 1e-30)),
                "p52_gain_on_S": float(st_causal_prob["crlb_std_S_min"] / max(st_unif["crlb_std_S_min"], 1e-30)),
            },
        })

    # 3. Real Pythia-14M empirical probing horizon sweep & silent deletion impossibility test
    wdir = ITER_DIR / "weights_pythia14m"
    gt = load_real_pythia14m_full128_gt(wdir)
    horizon_sweep = run_probing_horizon_sweep_real_l0h0(gt)
    deletion_test = run_silent_deletion_impossibility_test(wdir, gt)

    out = {
        "asymptotic_constant_verification": asym_check,
        "cross_architecture_universality": arch_table,
        "real_pythia14m_l0h0_horizon_sweep": horizon_sweep,
        "proposition3_silent_deletion_impossibility": deletion_test,
        "elapsed_sec": time.perf_counter() - t0,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/rq2_rope_theory_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== RQ2 THEOREM 2 ASYMPTOTIC CONSTANT VERIFICATION (exact / [Phi^2 / (12*sqrt(10))]) ===")
    for r in asym_check:
        rat = f"{r['sv_min_ratio_exact_over_asym']:.6f}" if r["sv_min_ratio_exact_over_asym"] is not None else "n/a"
        print(f"  N={r['N']:4d} Phi={r['Phi']:.4f} | sv_min={r['sv_min_exact']:.4e} ratio={rat} | gauge_cos={r['gauge_vec_abs_cos']:.6f} | CRLB(C)={r['crlb_std_C_min']:.2e} CRLB(S)={r['crlb_std_S_min']:.2e} corr(N,C)={r['crlb_corr_N_C']:+.6f}")

    print("\n=== RQ2 CROSS-ARCHITECTURE UNIVERSALITY & P-52 GAIN ===")
    for a in arch_table:
        u = a["uniform_multicopy"]
        ce = a["single_copy_causal_equal_noise"]
        cp = a["single_copy_causal_prob_norm"]
        print(f"  {a['arch']:22s} Phi={a['Phi_min']:7.4f} | Unif cond={u['cond']:9.2e} CRLB_C={u['crlb_C']:8.2e} | EqGain={ce['p52_gain_on_C']:7.1f}x | ProbGain={cp['p52_gain_on_C']:5.1f}x")

    print("\n=== RQ2 REAL PYTHIA-14M L0H0 PROBING HORIZON SWEEP ===")
    for h in horizon_sweep:
        print(f"  N_probe={h['N_probe']:4d} (Phi={h['Phi_3']:.3f}) | bk_C3={h['err_bk_C3_linf']:7.3f} C3={h['err_C3_linf']:7.4f} S3={h['err_S3_linf']:7.4f} | M_1={h['err_M_1_linf']:.3e} M_200={h['err_M_200_linf']:.3e} M_1024={h['err_M_1024_linf']:.3e} | bk_1024={h['err_bk_1024_linf']:.3e}")

    print("\n=== RQ2 PROPOSITION 3 SILENT DELETION / STATIC APPROX IMPOSSIBILITY ===")
    for nm, v in deletion_test.items():
        t1_s = f" | Top1: GT={100*v['gt_top1']:.1f}% Del={100*v['delete_top1']:.1f}% Stat={100*v['static_top1']:.1f}%" if v["delete_top1"] is not None else ""
        print(f"  {nm:14s}: GT_FP32={v['gt_fp32_rel_L2']:.3e} | Delete_nu3={v['delete_nu3_rel_L2']:.3e} | Static_th3=0={v['static_approx_theta3_0_rel_L2']:.3e}{t1_s}")


if __name__ == "__main__":
    main()
