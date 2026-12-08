"""Multi-seed Online-FP32 / Offline-FP64 L3 End-to-End Multi-Token T5 Recovery Benchmark
(Track 3A Iteration 03).

Separated Precision Policy (AGENTS.md §2-3, TRACK_SPEC.md §5):
  - Online Model Access (HARD CONSTRAINT): STRICT native IEEE-754 np.float32 for all
    target parameters, oracle input quantization (rejects non-float32 inputs), internal
    forward operators (StrictDtypeAuditor + 32-bit BLAS accumulation verified), and outputs.
  - Offline Recovery Solver (UNRESTRICTED): Clean IEEE-754 np.float64 solver (zero >64-bit
    libraries, zero ground-truth leakage, bit-identical FP32-quantized query evaluation).

Includes:
  1. Startup & final static AST (shared_tools fp32_forward + forbid_scipy + leak_only),
     runtime IEEE-754, 17+16 negative silent-upcasting traps, and 32-bit BLAS canary audits;
  2. Controlled native-FP32 failure contrast showing Iter 02's FP64 probes collapsing under
     native FP32 vs Iter 03's FP32-native primitives;
  3. 3 non-hardcoded architectures x 3 seeds = 9 frozen runs (plus CLI --suite / --seed for
     independent unseen-seed verification).
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# Silence known benign Apple Accelerate BLAS FPE RuntimeWarnings on finite matmul
# (strict np.all(np.isfinite(...)) assertions remain active inside StrictDtypeAuditor & oracle).
warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from shared_tools import precision_audit as pa

from t5_fp32_online_model import (
    T5Config,
    T5ModelFP32,
    make_blackbox_oracle_fp32,
    verify_fp32_32bit_accumulation,
)
from t5_fp32_model_l3 import (
    audit_fp64_solver_runtime,
    canon_fwd,
    collect_recovered_l3_arrays,
    evaluate_recovered_l3_fp32,
    rms_norm,
    run_negative_audit_traps,
)
from recovery_l3_fp32 import recover_dual_stack_l3_fp32


SUITES = {
    "l3_fp32_2x2_d16": {
        "cfg": T5Config(
            enc_layers=2, dec_layers=2, d=16, heads=4, dkv=4, dff=32,
            buckets=16, max_distance=16, eps=np.float32(1e-6),
        ),
        "seeds": [7, 13, 29],
    },
    "l3_fp32_asym_2x3_d12": {
        "cfg": T5Config(
            enc_layers=2, dec_layers=3, d=12, heads=3, dkv=4, dff=24,
            buckets=12, max_distance=16, eps=np.float32(1e-6),
        ),
        "seeds": [42, 77, 101],
    },
    "l3_fp32_3x3_d16": {
        "cfg": T5Config(
            enc_layers=3, dec_layers=3, d=16, heads=4, dkv=4, dff=32,
            buckets=16, max_distance=16, eps=np.float32(1e-6),
        ),
        "seeds": [7, 13, 29],
    },
}


def run_precision_audits(stage_label: str) -> dict:
    """Run all static AST, negative trap, and 32-bit BLAS audits."""
    online_file = str(HERE / "t5_fp32_online_model.py")
    solver_files = [
        str(HERE / "t5_fp32_model_l3.py"),
        str(HERE / "recovery_n1_fp32.py"),
        str(HERE / "recovery_l3_fp32.py"),
    ]

    ast_online = pa.audit_static_ast([online_file], mode="fp32_forward", forbid_scipy=True)
    ast_solver = pa.audit_static_ast(solver_files, mode="leak_only")
    audit_fp64_solver_runtime(label=stage_label, scan_dir=str(HERE))

    if ast_online["hp_violations"] or ast_online["fp32_violations"] or ast_online["leak_violations"]:
        raise RuntimeError(f"[{stage_label}] Online FP32 AST audit failed: {ast_online}")
    if ast_solver["leak_violations"]:
        raise RuntimeError(f"[{stage_label}] Solver leak AST audit failed: {ast_solver}")

    pa_traps = pa.run_fp32_forward_negative_traps()
    ml_traps = run_negative_audit_traps(scan_dir=str(HERE))
    blas_32 = verify_fp32_32bit_accumulation()

    if not all(pa_traps.values()):
        raise RuntimeError(f"[{stage_label}] shared_tools FP32 negative traps failed: {pa_traps}")
    if not all(ml_traps.values()):
        raise RuntimeError(f"[{stage_label}] Iter 03 negative traps failed: {ml_traps}")
    if not blas_32["strict_32bit_blas_confirmed"]:
        raise RuntimeError(f"[{stage_label}] 32-bit BLAS accumulation canary failed: {blas_32}")

    return {
        "ast_online_zero_violations": True,
        "ast_solver_zero_leak_violations": True,
        "shared_tools_negative_traps": f"{sum(pa_traps.values())}/{len(pa_traps)}",
        "local_negative_traps": f"{sum(ml_traps.values())}/{len(ml_traps)}",
        "strict_32bit_blas_confirmed": bool(blas_32["strict_32bit_blas_confirmed"]),
        "blas_canary": blas_32,
    }


def _exact_fp64_canon_from_fp32_model(model: T5ModelFP32) -> dict:
    """Diagnostic-only helper (NEVER used in recovery): cast the target FP32 model's exact
    weights into canonical FP64 form so controlled failure contrasts compare FP32 probes
    against true exact FP64 derivatives instead of self-referential FP32 baselines."""
    cfg = model.cfg
    g_enc = model.enc_g.astype(np.float64)
    p = {
        "dec_g": model.dec_g.astype(np.float64).copy(),
        "enc_bias": model.enc_bias.astype(np.float64).copy(),
        "dec_bias": model.dec_bias.astype(np.float64).copy(),
        "enc": [],
        "dec": [],
    }
    p["enc_bias"] -= p["enc_bias"][:, 0:1]
    p["dec_bias"] -= p["dec_bias"][:, 0:1]
    for blk in model.enc_blocks:
        g1 = blk["g1"].astype(np.float64)
        g2 = blk["g2"].astype(np.float64)
        p["enc"].append({
            "q": g1[None, :, None] * blk["self"]["q"].astype(np.float64),
            "k": g1[None, :, None] * blk["self"]["k"].astype(np.float64),
            "v": g1[None, :, None] * blk["self"]["v"].astype(np.float64),
            "o": blk["self"]["o"].astype(np.float64).copy(),
            "wi": g2[:, None] * blk["wi"].astype(np.float64),
            "wo": blk["wo"].astype(np.float64).copy(),
        })
    for blk in model.dec_blocks:
        g1 = blk["g1"].astype(np.float64)
        g2 = blk["g2"].astype(np.float64)
        g3 = blk["g3"].astype(np.float64)
        p["dec"].append({
            "sq": g1[None, :, None] * blk["self"]["q"].astype(np.float64),
            "sk": g1[None, :, None] * blk["self"]["k"].astype(np.float64),
            "sv": g1[None, :, None] * blk["self"]["v"].astype(np.float64),
            "so": blk["self"]["o"].astype(np.float64).copy(),
            "cq": g2[None, :, None] * blk["cross"]["q"].astype(np.float64),
            "ck": g_enc[None, :, None] * blk["cross"]["k"].astype(np.float64),
            "cv": g_enc[None, :, None] * blk["cross"]["v"].astype(np.float64),
            "co": blk["cross"]["o"].astype(np.float64).copy(),
            "wi": g3[:, None] * blk["wi"].astype(np.float64),
            "wo": blk["wo"].astype(np.float64).copy(),
        })
    return p


def run_fp32_failure_contrast(seed: int = 7) -> dict:
    """Controlled native-FP32 failure contrast comparing Iter 02's FP64 probe regimes against
    Iter 03's FP32-native primitives on the exact same native-FP32 2+2 d=16 target model,
    evaluated strictly against TRUE exact FP64 references from canon_fwd on exact target weights."""
    cfg = SUITES["l3_fp32_2x2_d16"]["cfg"]
    d = cfg.d
    sqd = float(np.sqrt(d))
    eps = float(cfg.eps)
    model = T5ModelFP32(cfg, seed=seed, strict_audit=True)
    p_true64 = _exact_fp64_canon_from_fp32_model(model)
    qf, _ = make_blackbox_oracle_fp32(model)
    rng = np.random.default_rng(777)

    # 1. Stage A0/A1: S_tan 4th-difference noise floor along a smooth great circle
    # (Iter 02 t=4e4 raw/qu vs Iter 03 t=320 qu; exact FP64 smooth floor for comparison)
    g_true = model.dec_g.astype(np.float64)
    a = rng.standard_normal(d); a /= np.linalg.norm(a)
    b = rng.standard_normal(d); b -= float(np.dot(b, a)) * a; b /= np.linalg.norm(b)
    th_grid = np.linspace(0.0, 0.25, 81)
    U_arc = np.cos(th_grid)[:, None] * a[None, :] + np.sin(th_grid)[:, None] * b[None, :]

    def arc_d4_med(t_val, quantized_unit: bool, use_fp64_ref: bool = False):
        if use_fp64_ref:
            Y64 = t_val * U_arc
            rq = np.linalg.norm(Y64, axis=1, keepdims=True)
            U_ref = U_arc
            z = canon_fwd(p_true64, cfg, np.zeros((len(U_arc), 1, d)), Y64[:, None, :])[0][:, 0, :] / g_true[None, :]
        else:
            Y32 = (t_val * U_arc).astype(np.float32)
            Y64 = Y32.astype(np.float64)
            rq = np.linalg.norm(Y64, axis=1, keepdims=True)
            U_ref = (Y64 / rq) if quantized_unit else U_arc
            z = qf(np.zeros((len(U_arc), 1, d), dtype=np.float32), Y32[:, None, :])[:, 0, :].astype(np.float64) / g_true[None, :]
        w = z / sqd
        S = rq * (w - np.sum(w * U_ref, axis=1, keepdims=True) * U_ref)
        d4 = np.linalg.norm(S[:-4] - 4.0 * S[1:-3] + 6.0 * S[2:-2] - 4.0 * S[3:-1] + S[4:], axis=1)
        return float(np.median(d4))

    d4_iter02_t4e4_raw = arc_d4_med(4e4, quantized_unit=False)
    d4_iter02_t4e4_qu = arc_d4_med(4e4, quantized_unit=True)
    d4_iter03_t320_qu = arc_d4_med(320.0, quantized_unit=True)
    d4_exact_fp64_t320 = arc_d4_med(320.0, quantized_unit=True, use_fp64_ref=True)

    # 2 & 3. Screen 16 smooth Decoder points (matching Stage B screening) so multi-point medians
    # measure pure FP32 roundoff vs truncation without accidental single-point ReLU grazing
    B_dec_t = [sum(blk["so"][h].T @ blk["sv"][h].T for h in range(cfg.heads)) for blk in p_true64["dec"]]
    C_dec_t = [sum(blk["co"][h].T @ blk["cv"][h].T for h in range(cfg.heads)) for blk in p_true64["dec"]]
    W_dec_t = [blk["wi"].T for blk in p_true64["dec"]]
    V_dec_t = [blk["wo"].T for blk in p_true64["dec"]]

    def _screen_smooth(m_vec, n_keep=16):
        cand = (rng.standard_normal((2000, d)) * 1.6).astype(np.float32).astype(np.float64)
        y = cand.copy()
        margins = np.full(2000, np.inf, dtype=np.float64)
        for l in range(cfg.dec_layers):
            y = y + rms_norm(y, eps) @ B_dec_t[l].T
            if m_vec is not None:
                y = y + (C_dec_t[l] @ m_vec)[None, :]
            z = rms_norm(y, eps) @ W_dec_t[l].T
            margins = np.minimum(margins, np.min(np.abs(z), axis=1))
            y = y + np.maximum(z, 0.0) @ V_dec_t[l].T
        return cand[np.argsort(margins)[-n_keep:]]

    Y_sm_b = _screen_smooth(None, n_keep=16)
    eye = np.eye(d, dtype=np.float64)

    def fd_jac_2tok_fp32(yb64, h_val):
        Y_p = np.broadcast_to(yb64[None, None, :], (d, 2, d)).copy()
        Y_m = Y_p.copy()
        Y_p[:, 0, :] += h_val * eye
        Y_m[:, 0, :] -= h_val * eye
        Yp32, Ym32 = Y_p.astype(np.float32), Y_m.astype(np.float32)
        h_eff = Yp32[:, 0, :].astype(np.float64) - Ym32[:, 0, :].astype(np.float64)
        Xe0 = np.zeros((d, 1, d), dtype=np.float32)
        Fp = qf(Xe0, Yp32)[:, 1, :].astype(np.float64)
        Fm = qf(Xe0, Ym32)[:, 1, :].astype(np.float64)
        return ((Fp - Fm) / np.diag(h_eff)[:, None]).T

    def fd_jac_2tok_exact_fp64(yb64, h_val: float = 1e-7):
        Y_p = np.broadcast_to(yb64[None, None, :], (d, 2, d)).copy()
        Y_m = Y_p.copy()
        Y_p[:, 0, :] += h_val * eye
        Y_m[:, 0, :] -= h_val * eye
        Xe0 = np.zeros((d, 1, d), dtype=np.float64)
        Fp = canon_fwd(p_true64, cfg, Xe0, Y_p)[0][:, 1, :]
        Fm = canon_fwd(p_true64, cfg, Xe0, Y_m)[0][:, 1, :]
        return ((Fp - Fm) / (2.0 * h_val)).T

    e_fd_02, e_fd_03 = [], []
    for yb64 in Y_sm_b:
        J_ex = fd_jac_2tok_exact_fp64(yb64, 1e-7)
        jn = max(float(np.linalg.norm(J_ex)), 1e-12)
        e_fd_02.append(float(np.linalg.norm(fd_jac_2tok_fp32(yb64, 1e-5) - J_ex) / jn))
        e_fd_03.append(float(np.linalg.norm(fd_jac_2tok_fp32(yb64, 2.0e-2) - J_ex) / jn))
    fd_err_h1e5 = float(np.median(e_fd_02))
    fd_err_h2e2 = float(np.median(e_fd_03))

    # 3. Stage B: 3-token mixed derivative vs TRUE exact FP64 mixed derivative (16 smooth points)
    wA = rng.standard_normal(d); wA /= np.linalg.norm(wA)
    wB = rng.standard_normal(d); wB /= np.linalg.norm(wB)

    def mixed_3tok_fp32(yb64, th):
        arr = np.array([
            [yb64 + th * wA, yb64 + th * wB, yb64],
            [yb64 + th * wA, yb64 - th * wB, yb64],
            [yb64 - th * wA, yb64 + th * wB, yb64],
            [yb64 - th * wA, yb64 - th * wB, yb64],
        ], dtype=np.float32)
        F = qf(np.zeros((4, 1, d), dtype=np.float32), arr)[:, 2, :].astype(np.float64)
        return (F[0] - F[1] - F[2] + F[3]) / (4.0 * th * th)

    def mixed_3tok_fp64(yb64, th):
        arr = np.array([
            [yb64 + th * wA, yb64 + th * wB, yb64],
            [yb64 + th * wA, yb64 - th * wB, yb64],
            [yb64 - th * wA, yb64 + th * wB, yb64],
            [yb64 - th * wA, yb64 - th * wB, yb64],
        ], dtype=np.float64)
        F = canon_fwd(p_true64, cfg, np.zeros((4, 1, d), dtype=np.float64), arr)[0][:, 2, :]
        return (F[0] - F[1] - F[2] + F[3]) / (4.0 * th * th)

    e_mix_02, e_mix_03 = [], []
    for yb64 in Y_sm_b:
        m_ex = (4.0 * mixed_3tok_fp64(yb64, 5e-4) - mixed_3tok_fp64(yb64, 1e-3)) / 3.0
        mn = max(float(np.linalg.norm(m_ex)), 1e-12)
        e_mix_02.append(float(np.linalg.norm(mixed_3tok_fp32(yb64, 5e-3) - m_ex) / mn))
        e_mix_03.append(float(np.linalg.norm(mixed_3tok_fp32(yb64, 0.040) - m_ex) / mn))
    mix_err_5e3 = float(np.median(e_mix_02))
    mix_err_040 = float(np.median(e_mix_03))

    # 4. Stage C: Actual Stage C Cross-Attn quartic R_s4 primitive (sin/cos + live s^2 subtraction)
    # evaluated across 16 smooth-screened Decoder points vs TRUE exact FP64 R_s4 from canon_fwd!
    u0 = rng.standard_normal(d); u0 /= np.linalg.norm(u0)
    v0 = rng.standard_normal(d); v0 -= float(np.dot(v0, u0)) * u0; v0 /= np.linalg.norm(v0)
    Y_sm_c = _screen_smooth(sqd * u0, n_keep=16)
    M_live_true = []
    for blk in p_true64["dec"]:
        Ml = np.zeros((d, d), dtype=np.float64)
        for h in range(cfg.heads):
            vo_h = blk["co"][h].T @ blk["cv"][h].T
            qk_h = blk["cq"][h] @ blk["ck"][h].T
            Ml += np.outer(vo_h @ v0, qk_h @ (sqd * v0))
        M_live_true.append(sqd * Ml)

    def dec_fwd_live_batch(m_vec, Y_pts, s2_val):
        y = Y_pts.copy()
        for l in range(cfg.dec_layers):
            y = y + rms_norm(y, eps) @ B_dec_t[l].T
            qn = rms_norm(y, eps)
            y = y + (C_dec_t[l] @ m_vec)[None, :] + s2_val * (qn @ M_live_true[l].T)
            y = y + np.maximum(rms_norm(y, eps) @ W_dec_t[l].T, 0.0) @ V_dec_t[l].T
        return rms_norm(y, eps) * g_true[None, :]

    def eval_stageC_R_s4_batch(t3, t4, use_fp32_oracle: bool):
        s_enc = 2.0e7
        s3, c3 = float(np.sin(t3)), float(np.cos(t3))
        s4, c4 = float(np.sin(t4)), float(np.cos(t4))
        kp3, km3 = c3 * u0 + s3 * v0, c3 * u0 - s3 * v0
        kp4, km4 = c4 * u0 + s4 * v0, c4 * u0 - s4 * v0
        K = len(Y_sm_c)
        if use_fp32_oracle:
            Xe3 = np.broadcast_to((s_enc * np.stack([kp3, km3], axis=0))[None, :, :], (K, 2, d)).astype(np.float32)
            Xe4 = np.broadcast_to((s_enc * np.stack([kp4, km4], axis=0))[None, :, :], (K, 2, d)).astype(np.float32)
            yd32 = Y_sm_c[:, None, :].astype(np.float32)
            y3 = qf(Xe3, yd32)[:, 0, :].astype(np.float64)
            y4 = qf(Xe4, yd32)[:, 0, :].astype(np.float64)
        else:
            M3 = np.broadcast_to((sqd * np.stack([kp3, km3], axis=0))[None, :, :], (K, 2, d))
            M4 = np.broadcast_to((sqd * np.stack([kp4, km4], axis=0))[None, :, :], (K, 2, d))
            y3 = canon_fwd(p_true64, cfg, np.zeros((K, 2, d)), Y_sm_c[:, None, :], fixed_M=M3)[0][:, 0, :]
            y4 = canon_fwd(p_true64, cfg, np.zeros((K, 2, d)), Y_sm_c[:, None, :], fixed_M=M4)[0][:, 0, :]
        yl3 = dec_fwd_live_batch(sqd * c3 * u0, Y_sm_c, s3 * s3)
        yl4 = dec_fwd_live_batch(sqd * c4 * u0, Y_sm_c, s4 * s4)
        return (s4 * s4 * ((y3 - yl3) / (s3 ** 4)) - s3 * s3 * ((y4 - yl4) / (s4 ** 4))) / (s4 * s4 - s3 * s3)

    q_exact_fp64 = eval_stageC_R_s4_batch(3e-3, 6e-3, use_fp32_oracle=False)
    q_iter02 = eval_stageC_R_s4_batch(0.025, 0.050, use_fp32_oracle=True)
    q_iter03 = eval_stageC_R_s4_batch(0.12, 0.20, use_fp32_oracle=True)
    qn_ref = np.maximum(np.linalg.norm(q_exact_fp64, axis=1), 1e-12)
    quart_err_iter02 = float(np.median(np.linalg.norm(q_iter02 - q_exact_fp64, axis=1) / qn_ref))
    quart_err_iter03 = float(np.median(np.linalg.norm(q_iter03 - q_exact_fp64, axis=1) / qn_ref))

    contrast = {
        "target_model": "2+2, d=16, H=4, m=32, seed=7 (strictly native FP32 vs exact FP64 canon_fwd reference)",
        "stage_A_Stan_d4_noise_floor": {
            "exact_fp64_t320_smooth_floor": d4_exact_fp64_t320,
            "iter02_t4e4_unquantized_unit": d4_iter02_t4e4_raw,
            "iter02_t4e4_quantized_unit": d4_iter02_t4e4_qu,
            "iter03_t320_quantized_unit": d4_iter03_t320_qu,
            "noise_reduction_factor": float(d4_iter02_t4e4_raw / max(d4_iter03_t320_qu, 1e-30)),
        },
        "stage_B_2tok_fd_jacobian_rel_err": {
            "reference": "median over 16 smooth Decoder states vs exact FP64 canon_fwd central FD (h=1e-7)",
            "iter02_h_1e-5": fd_err_h1e5,
            "iter03_h_2e-2": fd_err_h2e2,
            "improvement_factor": float(fd_err_h1e5 / max(fd_err_h2e2, 1e-30)),
        },
        "stage_B_3tok_mixed_deriv_rel_err": {
            "reference": "median over 16 smooth Decoder states vs exact FP64 canon_fwd Richardson mixed derivative (th=5e-4, 1e-3)",
            "iter02_th_5e-3": mix_err_5e3,
            "iter03_th_4e-2": mix_err_040,
            "improvement_factor": float(mix_err_5e3 / max(mix_err_040, 1e-30)),
        },
        "stage_C_cross_quartic_s4_rel_err": {
            "reference": "median over 16 smooth Decoder states vs exact FP64 canon_fwd Stage-C R_s4 (sin/cos + live s^2 subtraction, th=3e-3, 6e-3)",
            "iter02_th_0.025_0.050": quart_err_iter02,
            "iter03_th_0.12_0.20": quart_err_iter03,
            "improvement_factor": float(quart_err_iter02 / max(quart_err_iter03, 1e-30)),
        },
    }
    return contrast


def run_single(suite_name: str, cfg: T5Config, seed: int, verbose: bool = True) -> dict:
    run_id = f"{suite_name}_s{seed}"
    print("=" * 88, flush=True)
    print(
        f"RUN {run_id}: {cfg.enc_layers}+{cfg.dec_layers}, d={cfg.d}, H={cfg.heads}, "
        f"r={cfg.dkv}, m={cfg.dff}, B={cfg.buckets}, D_max={cfg.max_distance}, seed={seed}",
        flush=True,
    )
    print(
        "Precision policy: Online Target Model = STRICT native IEEE-754 FP32 | "
        "Offline Recovery Solver = IEEE-754 FP64",
        flush=True,
    )
    print("=" * 88, flush=True)

    hidden_model = T5ModelFP32(cfg, seed=seed, strict_audit=True)
    query_full, get_stats = make_blackbox_oracle_fp32(hidden_model)
    oracle = {"cfg": cfg, "query_full": query_full, "get_stats": get_stats}

    # Pass ONLY the closure-isolated black-box native-FP32 oracle (NEVER hidden_model!)
    rec_canon, diags = recover_dual_stack_l3_fp32(oracle, solver_seed=2026 + seed, verbose=verbose)

    # Audit ALL recovered tensors for clean FP64 finiteness
    audit_fp64_solver_runtime(
        collect_recovered_l3_arrays(rec_canon),
        label=f"{run_id}_post_recovery",
    )

    # Independent post-hoc evaluation against hidden_model (native FP32 replica + FP64 canon)
    ev = evaluate_recovered_l3_fp32(hidden_model, rec_canon, eval_seed=99900 + seed)
    st = diags["oracle_stats"]
    print(
        f"RESULT {run_id}: l3_pass={ev['l3_pass']} | signs={ev['signs_correct']}/{ev['signs_total']} | "
        f"g_dec={ev['g_dec_rel_err']:.2e}",
        flush=True,
    )
    print(
        f"  Dec Self: VO={ev['dec_self']['vo_max_rel']:.2e}, QK={ev['dec_self']['qk_max_rel']:.2e}, "
        f"bias_abs={ev['dec_self']['bias_max_abs']:.2e} ({ev['dec_self']['n_buckets']} buckets)",
        flush=True,
    )
    print(
        f"  Cross   : VO={ev['dec_cross']['vo_max_rel']:.2e}, QK={ev['dec_cross']['qk_max_rel']:.2e}",
        flush=True,
    )
    print(
        f"  Enc Self: VO={ev['enc_self']['vo_max_rel']:.2e}, QK={ev['enc_self']['qk_max_rel']:.2e}, "
        f"bias_abs={ev['enc_self']['bias_max_abs']:.2e} ({ev['enc_self']['n_buckets']} buckets)",
        flush=True,
    )
    print(
        f"  Worst canon param err: {ev['worst_canon_param_err']:.3e} | "
        f"Unseen FP32 replica (400 seqs): max_abs={ev['unseen_fp32_replica_max_abs']:.3e}, "
        f"max_rel={ev['unseen_fp32_replica_max_rel']:.3e}",
        flush=True,
    )
    print(
        f"  Unseen per-length FP32 max_abs: "
        + ", ".join(f"{k}:{v['max_abs']:.2e}" for k, v in ev["unseen_per_length_fp32"].items()),
        flush=True,
    )
    print(
        f"  Queries={st['queries']:,} (B+C+D+E={diags['stage_B_dec_self']['queries'] + diags['stage_C_cross']['queries'] + diags['stage_D_enc_self']['queries'] + diags['stage_E_joint']['queries']:,}) | "
        f"checked_fp32_ops={st['checked_fp32_ops']:,} | time={diags['total_elapsed_sec']:.1f}s",
        flush=True,
    )
    return {
        "run_id": run_id,
        "suite": suite_name,
        "seed": seed,
        "precision": {
            "online_target_forward": "STRICT native IEEE-754 float32",
            "offline_recovery_solver": "IEEE-754 float64",
        },
        "diagnostics": diags,
        "evaluation": ev,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Track 3A Iter 03: Online-FP32 / Offline-FP64 L3 Multi-Token T5 Recovery"
    )
    parser.add_argument("--suite", choices=list(SUITES.keys()) + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=None, help="Run a single custom seed for the selected suite")
    parser.add_argument("--skip-contrast", action="store_true", help="Skip the controlled FP32 failure contrast")
    parser.add_argument("--out-json", type=str, default=None, help="Output JSON path (default: iter03_fp32_results.json)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    startup_audit = run_precision_audits("startup_audit")
    print(
        f"[AUDIT] Startup PASSED: online_AST=0_viol, solver_leak_AST=0_viol, "
        f"shared_traps={startup_audit['shared_tools_negative_traps']}, "
        f"local_traps={startup_audit['local_negative_traps']}, "
        f"32bit_BLAS={startup_audit['strict_32bit_blas_confirmed']}",
        flush=True,
    )

    contrast = None
    if not args.skip_contrast:
        contrast = run_fp32_failure_contrast(seed=7)
        print("[CONTRAST] Controlled Native-FP32 Failure Contrast (Iter 02 FP64 probes vs Iter 03 FP32-native):", flush=True)
        print(
            f"  Stage A S_tan d4 floor : Iter02 t=4e4 raw={contrast['stage_A_Stan_d4_noise_floor']['iter02_t4e4_unquantized_unit']:.2e} "
            f"vs Iter03 t=320 qu={contrast['stage_A_Stan_d4_noise_floor']['iter03_t320_quantized_unit']:.2e} "
            f"({contrast['stage_A_Stan_d4_noise_floor']['noise_reduction_factor']:.1f}x reduction)",
            flush=True,
        )
        print(
            f"  Stage B 2-tok FD Jac   : Iter02 h=1e-5 err={contrast['stage_B_2tok_fd_jacobian_rel_err']['iter02_h_1e-5']:.2e} "
            f"vs Iter03 h=2e-2 err={contrast['stage_B_2tok_fd_jacobian_rel_err']['iter03_h_2e-2']:.2e}",
            flush=True,
        )
        print(
            f"  Stage B 3-tok MixDeriv : Iter02 th=5e-3 err={contrast['stage_B_3tok_mixed_deriv_rel_err']['iter02_th_5e-3']:.2e} "
            f"vs Iter03 th=0.04 err={contrast['stage_B_3tok_mixed_deriv_rel_err']['iter03_th_4e-2']:.2e}",
            flush=True,
        )
        print(
            f"  Stage C Cross Quartic  : Iter02 (0.025,0.05) err={contrast['stage_C_cross_quartic_s4_rel_err']['iter02_th_0.025_0.050']:.2e} "
            f"vs Iter03 (0.12,0.20) err={contrast['stage_C_cross_quartic_s4_rel_err']['iter03_th_0.12_0.20']:.2e}",
            flush=True,
        )

    suite_names = list(SUITES.keys()) if args.suite == "all" else [args.suite]
    results = []
    t_start = time.time()
    for sname in suite_names:
        cfg = SUITES[sname]["cfg"]
        seeds = [args.seed] if args.seed is not None else SUITES[sname]["seeds"]
        for seed in seeds:
            results.append(run_single(sname, cfg, seed, verbose=not args.quiet))

    final_audit = run_precision_audits("final_audit")
    n_pass = sum(1 for r in results if r["evaluation"]["l3_pass"])
    summary = {
        "precision": {
            "online_target_forward": "STRICT native IEEE-754 float32",
            "offline_recovery_solver": "IEEE-754 float64",
        },
        "startup_audit": startup_audit,
        "final_audit": final_audit,
        "fp32_failure_contrast": contrast,
        "n_runs": len(results),
        "n_l3_pass": n_pass,
        "all_passed": n_pass == len(results),
        "total_elapsed_sec": time.time() - t_start,
        "runs": results,
    }

    out_path = Path(args.out_json) if args.out_json else (HERE / "iter03_fp32_results.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 88, flush=True)
    print(
        f"SUMMARY: {n_pass}/{len(results)} Online-FP32 / Offline-FP64 L3 PASS | "
        f"total_time={summary['total_elapsed_sec']:.1f}s | saved -> {out_path}",
        flush=True,
    )
    print("=" * 88, flush=True)
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
