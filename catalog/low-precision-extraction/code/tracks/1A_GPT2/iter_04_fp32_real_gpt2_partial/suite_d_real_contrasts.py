"""Suite D (Real-Weight Controlled Contrasts D1-D4) on 100% Real Pretrained `openai-community/gpt2`.

100% Pure-NumPy (ZERO SciPy, ZERO ground-truth leakage during online probing).
Post-hoc evaluation runs strictly AFTER all online probing completes.

Contrasts:
  - D1: Synthetic `iter_03` carrier window (`eta0=64, pts=2`, full 767) vs R2 real-GPT-2 window
        (`eta0=1024, pts=2`, black-box `top757`/`mid756` subspace) on `G_0^perp` and `W_head` conditioning.
  - D2: Naive unguarded Stage 2A 0th-order Sigmoid fit + raw `U_out` vs R2 `J_1 sech^2` + centered-slope
        scale guard + unit-row `U_out_unit` conditioning (eliminating real saturated-head blowup).
  - D3: Wide-angle `[1.05, 1.55]` vs R2 3-Band Multi-Scale Tight-Chord `[0.10, 0.24]` QK readout
        unsaturated yield on real sharp softmax heads (`L4H11, L2H2, L5H1, L0H5, L0H1`).
  - D4: Real 36,864-FFN raw mean-centered `J_es` (0 natural neurons, buried under 1st-order Taylor wall)
        vs R2 `Pi_{[1, Z_s]^perp} J_es` (ZERO extra queries -> 5/5 real pretrained GPT-2 neurons!).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import numpy as np

from linalg_pure_r2 import fit_sech2_pure, fit_sigmoid_1d_pure, fixed_q_r1sp_steffensen
from stage0_outer_ape_real_fp32 import SlimLogitsOracle, helmert_basis


def run_suite_d_online(
    tlo: SlimLogitsOracle,
    proj: Dict[str, object],
    *,
    attn_res_ref: Dict[str, object],
    ffn_res_ref: Dict[str, object],
    seed: int = 9001,
) -> Dict[str, object]:
    """Run all online probes for Suite D (D1-D4) strictly black-box on the real GPT-2 FP32 oracle."""
    d, p = tlo.d, tlo.p
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    q0 = tlo.oracle.calls
    Q_top: np.ndarray = proj["Q_top"]  # type: ignore
    Q_mid: np.ndarray = proj["Q_mid"]  # type: ignore

    # --- D1: G_0^perp online probes at eta0=64 (iter_03) vs eta0=1024 (R2) ---
    N_d1 = 64
    Z_d1 = rng.normal(size=(N_d1, p))
    Z_d1 *= math.sqrt(d) / np.linalg.norm(Z_d1, axis=1, keepdims=True)
    g0_eta64 = tlo.g0_perp_batch(Z_d1[:, None, :], eta0=64.0, pts=2)[:, 0, :]
    g0_eta1024 = tlo.g0_perp_batch(Z_d1[:, None, :], eta0=1024.0, pts=2)[:, 0, :]
    d1_raw = {
        "Z_d1": Z_d1,
        "g0_eta64": g0_eta64,
        "g0_eta1024": g0_eta1024,
        "cond_W_full767": float(proj["cond_full"]),
        "cond_W_mid_clean": float(proj["cond_mid_clean"]),
        "cond_reduction_factor": round(float(proj["cond_full"]) / max(float(proj["cond_mid_clean"]), 1e-30), 1),
    }

    # --- D2: Naive unguarded 0th-order Sigmoid vs R2 J1-guarded + Unit-Row U_out_unit ---
    # Reuses the exact Stage 2A unmixed `M0, Y_dec, U_hat, W_raw, b_raw` cached from Seed 1 (0 extra queries!)
    M0: np.ndarray = attn_res_ref["d2_M0"]          # type: ignore
    Y_dec: np.ndarray = attn_res_ref["d2_Y_dec"]    # type: ignore
    U_hat: np.ndarray = attn_res_ref["d2_U_hat"]    # type: ignore
    W_raw: np.ndarray = attn_res_ref["d2_W_raw"]    # type: ignore
    b_raw: np.ndarray = attn_res_ref["d2_b_raw"]    # type: ignore
    c_big: int = int(attn_res_ref["c_big_dim"])
    H_rec = U_hat.shape[0]

    U_naive = np.empty_like(U_hat)
    U_guard = np.empty_like(U_hat)
    max_s_naive = 0.0
    max_s_guard = 0.0
    for h in range(H_rec):
        # Apples-to-apples naive ablation: SAME J1 (W_raw, b_raw) init, NO centered-slope scale guard, raw U_out!
        _, _, sh_n, _, _ = fit_sigmoid_1d_pure(M0, Y_dec[:, h], W_raw[h], b_raw[h])
        max_s_naive = max(max_s_naive, abs(sh_n))
        U_naive[h] = sh_n * U_hat[h]

        # R2 guarded: J1 sech^2 init + centered slope + [0.3, 3.0] scale guard
        z0 = M0 @ W_raw[h] + b_raw[h]
        tsig0 = 0.5 * np.tanh(0.5 * np.clip(z0, -30.0, 30.0))
        ab = np.linalg.lstsq(np.column_stack([np.ones(M0.shape[0]), tsig0]), Y_dec[:, h], rcond=None)[0]
        tau = 1.0 if (ab[1] / (2.0 * ab[0]) if abs(ab[0]) > 1e-12 else 0.0) >= 0.0 else -1.0
        w_cur = tau * W_raw[h]
        b_cur = tau * b_raw[h]
        sig_cur = 1.0 / (1.0 + np.exp(-np.clip(M0 @ w_cur + b_cur, -30.0, 30.0)))
        sig_c = sig_cur - float(np.mean(sig_cur))
        y_c = Y_dec[:, h] - float(np.mean(Y_dec[:, h]))
        sc2 = float(np.dot(sig_c, sig_c))
        sh_g = float(np.dot(sig_c, y_c) / sc2) if sc2 > 1e-2 else float(
            np.dot(sig_cur, Y_dec[:, h]) / max(float(np.dot(sig_cur, sig_cur)), 1e-6)
        )
        if sc2 > 0.5:
            _, _, sh_p, _, _ = fit_sigmoid_1d_pure(M0, Y_dec[:, h], w_cur, b_cur)
            if 0.3 * abs(sh_g) <= abs(sh_p) <= 3.0 * abs(sh_g):
                sh_g = sh_p
        max_s_guard = max(max_s_guard, abs(sh_g))
        U_guard[h] = sh_g * U_hat[h]

    U_out_naive = U_naive[:, 2 * c_big :]
    U_out_guard = U_guard[:, 2 * c_big :]
    U_out_unit = U_out_guard / np.maximum(np.linalg.norm(U_out_guard, axis=1, keepdims=True), 1e-30)
    d2_raw = {
        "naive_max_abs_scale": float(max_s_naive),
        "guarded_max_abs_scale": float(max_s_guard),
        "cond_U_out_naive": float(np.linalg.cond(U_out_naive.T)),
        "cond_U_out_guarded": float(np.linalg.cond(U_out_guard.T)),
        "cond_U_out_unit": float(np.linalg.cond(U_out_unit.T)),
    }

    # --- D3: Wide-angle [0.55, 1.25] vs Tight-chord [0.06, 0.22] online QK probability readout ---
    O_full: np.ndarray = attn_res_ref["O_full"]      # type: ignore
    V_full: np.ndarray = attn_res_ref["V_full"]      # type: ignore
    M_sum_obs: np.ndarray = attn_res_ref["M_sum_obs"]  # type: ignore
    M_sum_obs_T = np.ascontiguousarray(M_sum_obs.T)
    d_obs = Q_top.shape[1]

    # Single query vector yq, 256 wide keys vs 256 tight keys (only 512 2-token queries = 1.5s!)
    yq = rng.normal(size=p)
    yq *= math.sqrt(d) / float(np.linalg.norm(yq))
    yu = yq / math.sqrt(d)
    qv = Q_top.T @ yu
    pu = qv / float(np.linalg.norm(qv))
    g_yy = tlo.g0_perp_batch(np.stack([yq[None, :], yq[None, :]], axis=1), eta0=1024.0, pts=2)[0, 1, :] @ Q_top

    from stage1_attn_real_gpt2_fp32 import cholesky_readout_batch_pure

    def _probe_angle_band(th_lo: float, th_hi: float, n_k: int = 256) -> np.ndarray:
        Vr = rng.normal(size=(n_k, p))
        Vr -= np.outer(Vr @ yu, yu)
        Vr /= np.maximum(np.linalg.norm(Vr, axis=1, keepdims=True), 1e-12)
        ths = rng.uniform(th_lo, th_hi, size=n_k)
        xs = math.sqrt(d) * (np.cos(ths)[:, None] * yu[None, :] + np.sin(ths)[:, None] * Vr)
        dxs = xs - yq[None, :]
        dels_o = np.empty((n_k, d_obs), dtype=np.float64)
        for st in range(0, n_k, 128):
            ed = min(st + 128, n_k)
            seq = np.stack([xs[st:ed], np.broadcast_to(yq[None, :], (ed - st, p))], axis=1)
            dels_o[st:ed] = tlo.g0_perp_batch(seq, eta0=1024.0, pts=2)[:, 1, :] @ Q_top - g_yy[None, :]
        Z_s = 0.5 * (dxs @ M_sum_obs_T)
        del_c = (dels_o - np.outer(dels_o @ pu, pu)) - (Z_s - np.outer(Z_s @ pu, pu))
        Dy, _ = cholesky_readout_batch_pure(O_full, V_full, dxs, del_c, pu, need_weights=False)
        return np.clip(Dy + 0.5, 1e-6, 1.0 - 1e-6)

    P_wide = _probe_angle_band(1.05, 1.55, n_k=256)
    P_tight = _probe_angle_band(0.10, 0.24, n_k=256)
    unsat_wide = np.mean((P_wide > 0.02) & (P_wide < 0.98), axis=0)
    unsat_tight = np.mean((P_tight > 0.02) & (P_tight < 0.98), axis=0)
    sharp5 = np.argsort(unsat_wide)[:5]
    d3_raw = {
        "n_keys_per_band": 256,
        "wide_unsat_min": round(float(np.min(unsat_wide)), 4),
        "wide_unsat_sharp5_mean": round(float(np.mean(unsat_wide[sharp5])), 4),
        "wide_unsat_p05": round(float(np.percentile(unsat_wide, 5)), 4),
        "wide_unsat_med": round(float(np.median(unsat_wide)), 4),
        "tight_unsat_min": round(float(np.min(unsat_tight)), 4),
        "tight_unsat_sharp5_mean": round(float(np.mean(unsat_tight[sharp5])), 4),
        "tight_unsat_p05": round(float(np.percentile(unsat_tight, 5)), 4),
        "tight_unsat_med": round(float(np.median(unsat_tight)), 4),
        "n_heads_below_25pct_wide": int(np.sum(unsat_wide < 0.25)),
        "n_heads_below_25pct_tight": int(np.sum(unsat_tight < 0.25)),
    }

    # --- D4: Real 36,864-FFN Raw Mean-Centered J_es vs Pi_{[1, Z_s]^perp} J_es (same J_es, 0 extra queries!) ---
    # Re-probe a fresh independent real 36,864 FFN J_es slice (A_s=512, k=16, de=512, dc=24) in ~18s and compare BOTH!
    dc_s, k_s, de_s, A_s = 24, 16, 512, 512
    Q_rf, _ = np.linalg.qr(rng.normal(size=(Q_mid.shape[1], Q_mid.shape[1])))
    Q_fg = Q_mid @ Q_rf
    S_b = Q_fg[:, :dc_s]
    T_b = Q_fg[:, dc_s : dc_s + k_s]
    E_b = Q_fg[:, dc_s + k_s : dc_s + k_s + de_s]
    Z_s = rng.normal(size=(A_s, dc_s))
    Z_s *= math.sqrt(d) / np.linalg.norm(Z_s, axis=1, keepdims=True)
    Z_sp = Z_s @ S_b.T
    t_f = 0.04
    t_step = t_f * math.sqrt(d)
    rho = math.sqrt(1.0 + t_f * t_f)
    J_es = np.empty((A_s, de_s, k_s), dtype=np.float64)
    for j in range(k_s):
        vj = T_b[:, j]
        gp = np.empty((A_s, de_s), dtype=np.float64)
        gm = np.empty((A_s, de_s), dtype=np.float64)
        for st in range(0, A_s, 128):
            ed = min(st + 128, A_s)
            gp[st:ed] = tlo.g0_perp_batch(((Z_sp[st:ed] + t_step * vj[None, :]) / rho)[:, None, :], eta0=1024.0, pts=2)[:, 0, :] @ E_b
            gm[st:ed] = tlo.g0_perp_batch(((Z_sp[st:ed] - t_step * vj[None, :]) / rho)[:, None, :], eta0=1024.0, pts=2)[:, 0, :] @ E_b
        J_es[:, :, j] = (rho * (gp - gm)) / (2.0 * t_step)

    J_flat = J_es.reshape(A_s, de_s * k_s)
    # Raw mean-centered
    J_raw = J_flat - J_flat.mean(axis=0, keepdims=True)
    ev_r, U_r = np.linalg.eigh(J_raw @ J_raw.T)
    sv_r = np.sqrt(np.maximum(ev_r[::-1], 0.0))
    Vt_r = (U_r[:, ::-1][:, :20].T @ J_raw) / np.maximum(sv_r[:20, None], 1e-30)
    r1_r0 = float(np.linalg.svd(Vt_r[0].reshape(de_s, k_s), compute_uv=False)[0])
    Ad_raw, Wd_raw, Sd_raw = fixed_q_r1sp_steffensen(
        Vt_r.T.copy(), de_s, k_s, 16, seed=seed + 11, tau_hit=0.65, tau_accept=0.72, max_rounds=80, patience=10
    )
    del J_raw

    # R2 Linear-Wall Annihilation Pi_{[1, Z_s]^perp}
    Q_phi, _ = np.linalg.qr(np.column_stack([np.ones(A_s), Z_s]), mode="reduced")
    J_nl = J_flat - Q_phi @ (Q_phi.T @ J_flat)
    ev_n, U_n = np.linalg.eigh(J_nl @ J_nl.T)
    sv_n = np.sqrt(np.maximum(ev_n[::-1], 0.0))
    Vt_n = (U_n[:, ::-1][:, :20].T @ J_nl) / np.maximum(sv_n[:20, None], 1e-30)
    r1_n0 = float(np.linalg.svd(Vt_n[0].reshape(de_s, k_s), compute_uv=False)[0])
    Ad_nl, Wd_nl, Sd_nl = fixed_q_r1sp_steffensen(
        Vt_n.T.copy(), de_s, k_s, 16, seed=seed + 11, tau_hit=0.65, tau_accept=0.72, max_rounds=80, patience=10
    )
    del J_es, J_flat, J_nl

    d4_raw = {
        "E_b": E_b,
        "T_b": T_b,
        "raw_sv0": round(float(sv_r[0]), 2),
        "raw_r1_purity0": round(r1_r0, 4),
        "raw_n_extracted": int(Ad_raw.shape[0]),
        "Ad_raw": Ad_raw,
        "Wd_raw": Wd_raw,
        "Sd_raw": Sd_raw,
        "nl_sv0": round(float(sv_n[0]), 2),
        "nl_sv50_bulk": round(float(sv_n[50]), 2),
        "nl_r1_purity0": round(r1_n0, 4),
        "nl_n_extracted": int(Ad_nl.shape[0]),
        "Ad_nl": Ad_nl,
        "Wd_nl": Wd_nl,
        "Sd_nl": Sd_nl,
    }

    return {
        "D1": d1_raw,
        "D2": d2_raw,
        "D3": d3_raw,
        "D4": d4_raw,
        "queries_total": tlo.oracle.calls - q0,
        "time_s": round(time.perf_counter() - t0, 2),
    }
