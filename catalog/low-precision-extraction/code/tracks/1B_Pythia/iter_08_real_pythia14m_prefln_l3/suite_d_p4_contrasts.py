"""Suite D (Phase-4 Controlled Contrasts) — 100% Black-Box Recovery Baselines (ZERO Ground-Truth Access!).

NEVER imports `eval_real_pythia14m_p4_posthoc`, `safetensors`, or `embed_in`.
All post-hoc evaluations occur strictly in `run_suite_d_p4.py` AFTER freezing parameters and
destroying the online oracle.

Controlled contrasts:
  - D1 (`P-66`): Stage 1D without Ghost-Free C_3 Frobenius penalty (`ridge_c3=0.0, ridge_bq_f3=1e-6`)
    vs full `P-66` (`ridge_c3=1e-2, ridge_bq_f3=5e-5`) on identical Stage 1C `M_stack_full` & `M1_all`.
  - D2 (`P-60`): Stage 2 without `psi`-Decoupled LM-GNCG / Ghost-Pair Detector / Residual Birth
    (`use_psi_gncg=False, use_functional_deflation=False, use_residual_birth=False`) vs full `P-60`.
  - D4 (`P-65`): Stage 4 low-scale polish from identical pure Zero-Cliff `layers_mid` using naive
    unweighted mixed-scale L2 (`use_cauchy=False`) vs exact per-token Cauchy-L-BFGS (`use_cauchy=True`)
    on identical 367K synthetic tokens.
"""

from __future__ import annotations

import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import torch

from prefln_oracle_helper import ANGLES, D_FULL, H_L, L_LAYERS, P_CENT, R_HEAD, PreFLNOracleHelper
from stage1_prefln_attention_fp32 import _lse_worker_head
from stage2_prefln_ffn_full128_fp32 import recover_stage2_prefln_ffn_full128
from stage4_gpu_multiscale_l3_polish import (
    S_to_c_t,
    block_slices_per_head_169,
    build_irls_multiscale_pool,
    build_pool_with_rich_probes,
    c_to_S_t,
    calibrate_cauchy_thresholds,
    pack_full128_canonical,
    run_gpu_perrow_lbfgs,
    unpack_full128_canonical,
)
from target_real_pythia14m_prefln_fp32 import RealPythia14MPreFLNFP32Oracle


def run_suite_d1_no_c3_penalty_baseline(
    helper: PreFLNOracleHelper,
    M_stack_full: np.ndarray,
    M1_all: np.ndarray,
    *,
    seed: int = 202601,
    verbose: bool = True,
) -> Dict[str, object]:
    """D1 Baseline: Stage 1D Multi-Copy LSE RoPE WITHOUT Ghost-Free C_3 Frobenius penalty (ridge_c3=0, rbq=1e-6)."""
    t0 = time.perf_counter()
    d, p, H, r = D_FULL, P_CENT, H_L * L_LAYERS, R_HEAD
    rng = np.random.default_rng(seed + 911)
    etas_q2 = (32.0, 64.0)
    templates = [
        ("S", 1,   (1, 2, 3, 5, 10, 20), 420, (180, 140, 100), 0.22, 0.08, 16),
        ("M", 32,  (63, 127, 255),       300, (100, 100, 100), 0.22, 0.08, 8),
        ("L", 192, (383, 767, 1343),     210, (70,  70,  70),  0.22, 0.08, 2),
    ]
    mc_data = {}
    for name, K_x, pos_list, N_t, (n_ant, n_med, n_tig), a_med, a_tig, chk in templates:
        Yt = rng.standard_normal((N_t, p))
        Yt *= math.sqrt(d) / np.linalg.norm(Yt, axis=1, keepdims=True)
        Ut = rng.standard_normal((N_t, p))
        Ut[n_ant:] -= (np.sum(Ut[n_ant:] * Yt[n_ant:], axis=1, keepdims=True) / float(d)) * Yt[n_ant:]
        Ut *= math.sqrt(d) / np.linalg.norm(Ut, axis=1, keepdims=True)
        X1t, X2t = np.empty((N_t, p)), np.empty((N_t, p))
        X1t[:n_ant], X2t[:n_ant] = Ut[:n_ant], -Ut[:n_ant]
        sc_m = 1.0 / math.sqrt(1.0 + a_med * a_med); slm = slice(n_ant, n_ant + n_med)
        X1t[slm], X2t[slm] = sc_m * (Yt[slm] + a_med * Ut[slm]), sc_m * (Yt[slm] - a_med * Ut[slm])
        sc_t = 1.0 / math.sqrt(1.0 + a_tig * a_tig); slt = slice(n_ant + n_med, N_t)
        X1t[slt], X2t[slt] = sc_t * (Yt[slt] + a_tig * Ut[slt]), sc_t * (Yt[slt] - a_tig * Ut[slt])
        etas_use = (64.0,) if name == "L" else etas_q2
        G1t = helper.eval_G0_n1(Yt, etas_use)
        G1_x = helper.eval_G0_multicopy_pos(X1t, Yt, K_x, pos_list, etas_use, chunk_seqs=chk)
        G2_x = helper.eval_G0_multicopy_pos(X2t, Yt, K_x, pos_list, etas_use, chunk_seqs=chk)
        Pi1 = np.empty((N_t, len(pos_list), H)); Pi2 = np.empty((N_t, len(pos_list), H))
        Rn1 = np.empty((N_t, H)); Rn2 = np.empty((N_t, H))
        R1 = np.einsum("hij,bj->bih", M_stack_full, X1t - Yt)
        R2 = np.einsum("hij,bj->bih", M_stack_full, X2t - Yt)
        for bi in range(N_t):
            Q1, T1 = np.linalg.qr(R1[bi], mode="reduced"); Rn1[bi] = np.linalg.norm(np.linalg.inv(T1), axis=1)
            Q2, T2 = np.linalg.qr(R2[bi], mode="reduced"); Rn2[bi] = np.linalg.norm(np.linalg.inv(T2), axis=1)
            for li in range(len(pos_list)):
                Pi1[bi, li] = np.linalg.solve(T1, Q1.T @ (G1_x[bi, li] - G1t[bi]))
                Pi2[bi, li] = np.linalg.solve(T2, Q2.T @ (G2_x[bi, li] - G1t[bi]))
        mc_data[name] = {"Y": Yt, "X1": X1t, "X2": X2t, "Pi1": Pi1, "Pi2": Pi2, "Rn1": Rn1, "Rn2": Rn2}

    trig = {}
    for name, K_x, pos_list, *_ in templates:
        for pos in pos_list:
            lx = np.arange(pos - K_x + 1, pos + 1, dtype=np.float64)
            ly = np.arange(0, pos - K_x + 1, dtype=np.float64)
            trig[(name, pos)] = (
                np.cos(np.outer(lx, ANGLES)), np.sin(np.outer(lx, ANGLES)),
                np.cos(np.outer(ly, ANGLES)), np.sin(np.outer(ly, ANGLES)),
            )

    def _run_lse_sweep(rc3: float, rbq: float):
        jobs = []
        for j in range(H):
            U32, s32, V32 = np.linalg.svd(M1_all[j], full_matrices=False)
            U32, s32, V32 = U32[:, :r].copy(), s32[:r].copy(), V32[:r, :].copy()
            g_tpl = {"S": [], "M": [], "L": []}
            s_tpl = {"lag1": [], "S": [], "M": [], "L": []}
            for nm, K_x, pos_list, *_ in templates:
                md = mc_data[nm]
                U_iso = np.column_stack([md["Y"], np.ones(len(md["Y"]))]) @ U32
                V1_iso, V2_iso, Vy_iso = md["X1"] @ V32.T, md["X2"] @ V32.T, md["Y"] @ V32.T
                for li, pos in enumerate(pos_list):
                    cx, sx, cy, sy = trig[(nm, pos)]
                    p1, p2, r1, r2 = md["Pi1"][:, li, j], md["Pi2"][:, li, j], md["Rn1"][:, j], md["Rn2"][:, j]
                    p_lo = 0.006 if nm == "L" else 0.012
                    iv = np.where((p1 > p_lo) & (p1 < 1.0 - p_lo) & (p2 > p_lo) & (p2 < 1.0 - p_lo))[0]
                    if len(iv) > 0:
                        dl = np.log(p1[iv] / (1.0 - p1[iv])) - np.log(p2[iv] / (1.0 - p2[iv]))
                        var = (r1[iv] / (p1[iv] * (1.0 - p1[iv]))) ** 2 + (r2[iv] / (p2[iv] * (1.0 - p2[iv]))) ** 2
                        w2 = 1.0 / np.maximum(var, 1e-12)
                        w2 = np.minimum(w2, float(np.percentile(w2, 95)) if len(w2) > 5 else 1e6)
                        g_tpl[nm].append({"U": U_iso[iv], "V1": V1_iso[iv], "V2": V2_iso[iv], "target": dl, "w2": w2, "cos_tab": cx, "sin_tab": sx})
                    for px_a, Vx_i, rx_a in ((p1, V1_iso, r1), (p2, V2_iso, r2)):
                        ivs = np.where((px_a > p_lo) & (px_a < 1.0 - p_lo))[0]
                        if len(ivs) > 0:
                            lg = np.log(px_a[ivs] / (1.0 - px_a[ivs]))
                            w2s = 1.0 / np.maximum((rx_a[ivs] / (px_a[ivs] * (1.0 - px_a[ivs]))) ** 2, 1e-12)
                            w2s = np.minimum(w2s, float(np.percentile(w2s, 95)) if len(w2s) > 5 else 1e6)
                            if nm == "L" and len(ivs) > 100:
                                top = np.argsort(-w2s)[:100]
                                ivs, lg, w2s = ivs[top], lg[top], w2s[top]
                            s_tpl[nm].append({"U": U_iso[ivs], "Vx": Vx_i[ivs], "Vy": Vy_iso[ivs], "target": lg, "w2": w2s, "cos_x": cx, "sin_x": sx, "cos_y": cy, "sin_y": sy})
            jobs.append((j, U32, s32, V32, g_tpl, s_tpl, ANGLES, seed + 800 + j, False, r, rc3, rbq))
        Q_f, bq_f, K_f, bk_f = np.empty((H, r, p)), np.empty((H, r)), np.empty((H, r, p)), np.empty((H, r))
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=12, mp_context=mp_ctx) as ex:
            for j, Qh, bqh, Kh, bkh in ex.map(_lse_worker_head, jobs):
                Q_f[j], bq_f[j], K_f[j], bk_f[j] = Qh, bqh, Kh, bkh
        return {"Q_p": Q_f, "bq": bq_f, "K_p": K_f, "bk": bk_f}

    base_no_c3 = _run_lse_sweep(0.0, 1e-6)
    with_p66 = _run_lse_sweep(1e-2, 5e-5)
    if verbose:
        print(f"  [Suite D1] Completed identical-obs Stage 1D contrast (no-C3 vs P-66) in {time.perf_counter()-t0:.1f}s")
    return {"baseline_no_c3": base_no_c3, "with_p66_c3": with_p66, "elapsed_sec": time.perf_counter() - t0}


def run_suite_d2_stage2_no_psi_baseline(
    helper: PreFLNOracleHelper,
    M_ov_sum_full: np.ndarray,
    *,
    seed: int = 202612,
    verbose: bool = True,
) -> Dict[str, object]:
    """D2 Baseline: Phase-3-style Stage 2 WITHOUT P-60 (`psi`-GNCG / Ghost-Pair / Functional Deflation / Birth)."""
    return recover_stage2_prefln_ffn_full128(
        helper,
        M_ov_sum_full,
        seed=seed,
        use_functional_deflation=False,
        use_residual_birth=False,
        use_psi_gncg=False,
        verbose=verbose,
    )


def run_suite_d4_naive_l2_vs_cauchy(
    oracle: RealPythia14MPreFLNFP32Oracle,
    basis: np.ndarray,
    layers_mid: List[Dict[str, np.ndarray]],
    *,
    seed: int = 202699,
    verbose: bool = True,
) -> Dict[str, object]:
    """D4 Contrast: From identical Zero-Cliff `layers_mid`, compare Naive Unweighted L2 vs Exact Cauchy-L-BFGS
    on the EXACT SAME 367K multi-scale synthetic pool."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    U_t = torch.from_numpy(basis).to(dev, dtype=torch.float64)
    U_T = U_t.T.contiguous()
    slices, c_slices = block_slices_per_head_169()

    th_mid_S = c_to_S_t(torch.from_numpy(pack_full128_canonical(layers_mid)).to(dev, dtype=torch.float64), c_slices)
    val_hi, _, _, _ = build_pool_with_rich_probes(oracle, [(16, 128, ((1.0, 0.0),)), (128, 32, ((1.0, 0.0),))], seed=seed + 1, dev=dev, probe_div=4)
    val_lo_c, val_lo_pr, _, _ = build_irls_multiscale_pool(oracle, [(1, 600, ((0.02, 0.0),)), (16, 128, ((0.02, 0.0),)), (128, 32, ((0.02, 0.0),))], seed=seed + 2, dev=dev, probe_div=4)
    calibrate_cauchy_thresholds(th_mid_S, U_t, U_T, c_slices, val_lo_c, val_lo_pr, c_mult=2.2, bal_clip=(1.0, 1.0))
    val_long, _, _, _ = build_pool_with_rich_probes(oracle, [(512, 8, ((1.0, 0.0),)), (1024, 6, ((1.0, 0.0),))], seed=seed + 3, dev=dev, probe_div=4)

    modes_lo = ((0.020, 0.0), (0.035, 0.0))
    modes_mh = ((0.080, 0.0), (0.30, 0.0), (1.0, 0.0))
    modes_lg = ((0.80, 0.0), (1.20, 0.0))
    specs_ms = [
        (1,    24000, ((0.02, 0.0), (0.06, 0.0), (0.25, 0.0), (1.0, 0.0))),
        (16,   2400,  modes_lo),
        (32,   1200,  modes_lo),
        (64,   450,   modes_lo),
        (128,  250,   modes_lo),
        (256,  160,   modes_lo),
        (32,   1500,  modes_mh),
        (128,  300,   modes_mh),
        (512,  48,    modes_lg),
        (1024, 52,    modes_lg),
    ]
    ch_ms, pr_ms, tok_ms, _ = build_irls_multiscale_pool(oracle, specs_ms, seed=seed + 10, dev=dev, probe_div=10)

    # Naive unweighted L2 baseline (use_cauchy=False) on exact same 367K pool
    th_l2 = th_mid_S.clone()
    th_l2, _, _, it_l2_f = run_gpu_perrow_lbfgs(
        th_l2, U_t, U_T, ch_ms, pr_ms, val_hi, val_lo_c, val_long, c_slices,
        active_idx_np=None, use_cauchy=False, max_iters=160, m_hist=160, n_probes=24,
        time_budget_sec=560.0, log_every=25, seed=seed + 21, verbose=verbose, label="D4-NaiveL2-Full",
    )
    layers_naive_l2 = unpack_full128_canonical(S_to_c_t(th_l2, c_slices).cpu().numpy(), basis)

    # Exact Per-Token Cauchy-L-BFGS (use_cauchy=True) on exact same 367K pool
    th_c = th_mid_S.clone()
    th_c, _, _, it_c_f = run_gpu_perrow_lbfgs(
        th_c, U_t, U_T, ch_ms, pr_ms, val_hi, val_lo_c, val_long, c_slices,
        active_idx_np=None, use_cauchy=True, c_mult=2.2, bal_clip=(0.50, 2.0),
        max_iters=160, m_hist=160, n_probes=24, time_budget_sec=560.0, log_every=25,
        seed=seed + 21, verbose=verbose, label="D4-Cauchy-Full",
    )
    layers_cauchy = unpack_full128_canonical(S_to_c_t(th_c, c_slices).cpu().numpy(), basis)

    del ch_ms, pr_ms, val_hi, val_lo_c, val_lo_pr, val_long, U_t, U_T
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "layers_naive_l2": layers_naive_l2,
        "layers_cauchy": layers_cauchy,
        "tokens": tok_ms,
        "iters_naive_l2": [it_l2_f],
        "iters_cauchy": [it_c_f],
        "elapsed_sec": time.perf_counter() - t0,
    }
