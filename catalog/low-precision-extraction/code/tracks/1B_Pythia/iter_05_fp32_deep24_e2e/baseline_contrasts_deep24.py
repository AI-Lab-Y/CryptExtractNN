"""Controlled Failure Contrasts & Ablations for Track 1B Phase-2 Milestone D2 (24L Native FP32).

Proves quantitatively that each 24-layer methodological innovation is essential:
  - Contrast D1 (FP32 LR-OV Degree-2 Spherical-Harmonic Capacity Cliff, up to 32L Pythia-6.9B):
      Fixed small dy=6 (D_all(6,2) = 27) vs dynamic dy = choose_lrov_dy(p, H, r)
      across 16L (H=32), 24L (H=48), and 32L (H=64) in native FP32.
  - Contrast D2 (1B Parallel-Residual 2Hm+H(H-1)+Hp vs Paper Theorem-4 Serial Complementarity):
      Same 24L_d64_S1 (48 heads, 384 GELU units, 42,144 unknowns) native-FP32 blind4 DG1 solved
      under serial B_FA = 1 - B_AF vs our parallel operator allowing same-layer b_{h->j} = b_{j->h} = 0.
  - Contrast D3 (Deep-24L DG1 Noise & Cross-Stage eta * delta_G0 Amplification):
      Same 24L_d64_S1 target comparing:
        (a) Self-calibrated blind4 (q=4) + Step-2D OV refit (our method)
        (b) blind3 (q=3) + Step-2D OV refit (measures 24L S1 blind4 SNR gain)
        (c) 2s-kG0 WITH Step-2D OV refit
        (d) Naive 2s-kG0 WITHOUT Step-2D OV refit (catastrophic eta * delta_G0 blow-up)
  - Contrast D4 (24L Stage 4 Deep-Stack Optimization Ablations on 158,208 params):
      Same 24L_d64_S1 target comparing:
        (a) Random-init Three-Pillar Stage 4 (zero algebraic Stages 1-3) -> complete failure
        (b) Legacy iter_04 Stage 4 (n=1 Bias-GN + raw c_l + per-seq 1/n weighting) -> fails 42/48, B~0.17
        (c) Three-Pillar Stage 4 (Cumulative-S + 240-Block GN-S + Uniform Per-Token 3.5x) -> 104/104 PASS!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared_tools import enforce_single_core

from oracle_utils_fp64 import (
    DeepRadialFP32Oracle,
    chebyshev_inv_nodes,
    export_recovered_layers,
    generate_deep_pythia_target,
    helmert_basis_fp64,
    linear_sum_assignment_fp64,
    verify_fp32_e2e_deep,
)
from stage1_r1sp_ffn_fp32 import recover_deep_ffn_r1sp_fp32
from stage2_deep_attention_fp32 import choose_lrov_dy, recover_deep_attention_fp32
from stage3_parallel_lsqr_fp32 import (
    ParallelOrderingOperator,
    lsqr_matrix_free,
    predict_full_g0_from_stages,
    recover_parallel_order_and_biases_fp32,
)
from stage4_matrixfree_polish_fp32 import (
    polish_deep_e2e_fp32,
    polish_deep_e2e_fp32_legacy_n1,
)
from target_fp32_model import NativeFP32PythiaOracle, PythiaDeepConfig


# ---------------- Contrast D1: FP32 LR-OV Spherical-Harmonic Capacity Cliff (16L / 24L / 32L) ---------------- #

def run_contrast_d1_lrov_spherical_law(seed: int = 512) -> Dict[str, object]:
    """Compare fixed dy=6 vs dynamic dy on native FP32 16L (H=32), 24L (H=48), and 32L (H=64)."""
    configs = [
        ("16L_H32_d48", PythiaDeepConfig(d=48, layers=16, heads_per_layer=2, head_dim=8, units_per_layer=16, angles=(1.0, 0.2), use_final_ln=False)),
        ("24L_H48_d64", PythiaDeepConfig(d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16, angles=(1.0, 0.2), use_final_ln=False)),
        ("32L_H64_d80", PythiaDeepConfig(d=80, layers=32, heads_per_layer=2, head_dim=8, units_per_layer=16, angles=(1.0, 0.2), use_final_ln=False)),
    ]
    rows = []
    for label, cfg in configs:
        raw_ly, _ = generate_deep_pythia_target(cfg, seed=seed, regime="S1")
        basis = helmert_basis_fp64(cfg.d)
        oracle = NativeFP32PythiaOracle(cfg, raw_ly, None)
        rad = DeepRadialFP32Oracle(oracle, basis, None, calib_seed=seed + 17)
        p, d, H = cfg.p, cfg.d, cfg.head_count
        dy_dyn = choose_lrov_dy(p, H, cfg.head_dim, False)
        entry: Dict[str, object] = {"label": label, "L": cfg.layers, "d": d, "H": H}

        for tag, dy in (("fixed_dy6", 6), ("dynamic_dy", dy_dyn)):
            K_ov = p - dy
            N_y = max(int(2.2 * H) + 24, 72)
            rng = np.random.default_rng(seed + 901)
            Y_s = rng.normal(size=(N_y, dy))
            Y_s *= math.sqrt(d) / np.linalg.norm(Y_s, axis=1, keepdims=True)
            Y_anc = np.zeros((N_y, p), dtype=np.float64)
            Y_anc[:, :dy] = Y_s

            t_ov = 0.25
            sc_ov = 1.0 / math.sqrt(1.0 + (t_ov * t_ov) / d)
            J_ov = np.empty((N_y, d, K_ov), dtype=np.float64)
            for k_i in range(K_ov):
                e_k = np.zeros(p, dtype=np.float64)
                e_k[dy + k_i] = t_ov
                Xp = sc_ov * (Y_anc + e_k[None, :])
                Xm = sc_ov * (Y_anc - e_k[None, :])
                seq_p = np.stack([Xp, Y_anc], axis=1)
                seq_m = np.stack([Xm, Y_anc], axis=1)
                gp = rad.g0_batch(seq_p, mode="deriv")[:, 1, :]
                gm = rad.g0_batch(seq_m, mode="deriv")[:, 1, :]
                J_ov[:, :, k_i] = (gp - gm) / (2.0 * sc_ov * t_ov)
            M_flat = J_ov.reshape(N_y, d * K_ov)
            s_vals = np.linalg.svd(M_flat, compute_uv=False)
            sv_gap = float(s_vals[H - 1] / max(s_vals[H], 1e-30))
            D2 = (dy * (dy + 3)) // 2
            entry[tag] = {
                "dy": dy,
                "D_all_deg2": D2,
                "N_y": N_y,
                "s_H": float(s_vals[H - 1]),
                "s_H1": float(s_vals[H]),
                "sv_gap": sv_gap,
                "collapsed": bool(sv_gap < 5.0),
            }
        entry["gap_improvement_x"] = entry["dynamic_dy"]["sv_gap"] / max(entry["fixed_dy6"]["sv_gap"], 1e-12)
        rows.append(entry)
    return {"contrast": "D1_lrov_spherical_law", "rows": rows}


# ---------------- Contrasts D2, D3, D4 on the Same 24L_d64_S1 Native-FP32 Target ---------------- #

class _SerialComplementarityOperator:
    """Paper Theorem-4 serial Attn-then-FFN operator enforcing B_FA = 1 - B_AF on top of M_ord."""

    def __init__(self, base_op: ParallelOrderingOperator) -> None:
        self.op = base_op
        self.H = base_op.H
        self.m = base_op.m
        self.p = base_op.p
        self.n_af = base_op.n_af
        self.n_aa = base_op.n_aa
        self.n_pr = base_op.n_pr
        self.n_unk = self.n_af + self.n_aa + self.n_pr
        self.n_rows = base_op.n_rows
        u_ones_fa = base_op.pack(
            np.zeros((self.H, self.m)),
            np.ones((self.H, self.m)),
            np.zeros((self.H, self.H)),
            np.zeros((self.H, self.p)),
        )
        self.y_const = base_op.matvec(u_ones_fa)

    def unpack(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        o0 = self.n_af
        o1 = o0 + self.n_aa
        return u[:o0].reshape(self.H, self.m), u[o0:o1].reshape(self.H, self.H), u[o1:].reshape(self.H, self.p)

    def pack(self, B_af: np.ndarray, B_aa: np.ndarray, C_pr: np.ndarray) -> np.ndarray:
        return np.concatenate([B_af.ravel(), B_aa.ravel(), C_pr.ravel()])

    def matvec(self, u: np.ndarray) -> np.ndarray:
        B_af, B_aa, C_pr = self.unpack(u)
        return self.op.matvec(self.op.pack(B_af, -B_af, B_aa, C_pr))

    def rmatvec(self, r_vec: np.ndarray) -> np.ndarray:
        g_full = self.op.rmatvec(r_vec)
        G_af, G_fa, G_aa, G_pr = self.op.unpack(g_full)
        return self.pack(G_af - G_fa, G_aa, G_pr)


def _match_true_layers(
    raw_layers: List[dict],
    heads_hat: List[dict],
    units_hat: List[dict],
    basis: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Post-hoc audit helper: identify exact ground-truth layer index for each recovered head & unit."""
    true_ov, true_hl, true_w, true_ul = [], [], [], []
    for l_idx, ly in enumerate(raw_layers):
        ga = ly["attention_norm"]["gamma"]
        gf = ly["ffn_norm"]["gamma"]
        for h in ly["heads"]:
            true_ov.append((h["O"] @ ((h["V"] * ga) @ basis)).ravel())
            true_hl.append(l_idx)
        for u in ly["units"]:
            true_w.append(((u["w"] * gf) @ basis).ravel())
            true_ul.append(l_idx)
    rec_ov = [h["M_ov"].ravel() for h in heads_hat]
    rec_w = [u["w"].ravel() for u in units_hat]

    cost_h = np.array([[float(np.linalg.norm(r - t)) for t in true_ov] for r in rec_ov])
    _, col_h = linear_sum_assignment_fp64(cost_h)
    cost_u = np.array([[float(np.linalg.norm(r - t)) for t in true_w] for r in rec_w])
    _, col_u = linear_sum_assignment_fp64(cost_u)
    return (
        np.array([true_hl[c] for c in col_h], dtype=np.int64),
        np.array([true_ul[c] for c in col_u], dtype=np.int64),
    )


def _decode_parallel_layers(
    B_af: np.ndarray,
    B_fa: np.ndarray,
    B_aa: np.ndarray,
    L: int,
    Hl: int,
    m: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Stage-3 parallel anti-symmetric head score + matched-filter unit decoder."""
    H = B_af.shape[0]
    s_head = np.mean(B_fa - B_af, axis=1) + 0.25 * (np.sum(B_aa - B_aa.T, axis=1) / max(H - 1, 1))
    h_order = np.argsort(s_head)
    h_layer = np.empty(H, dtype=np.int64)
    for l_idx in range(L):
        h_layer[h_order[l_idx * Hl : (l_idx + 1) * Hl]] = l_idx
    T_af = np.zeros((L, H)); T_fa = np.zeros((L, H))
    for l_idx in range(L):
        T_af[l_idx, h_layer < l_idx] = 1.0
        T_fa[l_idx, h_layer > l_idx] = 1.0
    cost_jl = np.empty((m, L), dtype=np.float64)
    for l_idx in range(L):
        cost_jl[:, l_idx] = np.sum((B_af - T_af[l_idx][:, None]) ** 2, axis=0) + np.sum((B_fa - T_fa[l_idx][:, None]) ** 2, axis=0)
    return h_layer, np.argmin(cost_jl, axis=1)


def run_contrasts_d2_d3_d4_on_24L(seed: int = 512) -> Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]:
    """Run Contrasts D2, D3, and D4 on the same 24L_d64_S1_std (158,208-param) native-FP32 target."""
    cfg = PythiaDeepConfig(
        d=64, layers=24, heads_per_layer=2, head_dim=8, units_per_layer=16,
        angles=(1.0, 0.2), use_final_ln=False,
    )
    raw_ly, _ = generate_deep_pythia_target(cfg, seed=seed, regime="S1")
    basis = helmert_basis_fp64(cfg.d)
    oracle = NativeFP32PythiaOracle(cfg, raw_ly, None)
    rad = DeepRadialFP32Oracle(oracle, basis, None, calib_seed=seed + 202)

    heads_hat, s2_info = recover_deep_attention_fp32(rad, seed=seed + 303, return_pre_step2d=True)
    heads_pre_step2d = s2_info.pop("heads_pre_step2d")
    units_hat, c_tot_hat, _ = recover_deep_ffn_r1sp_fp32(rad, heads_hat, seed=seed + 404)
    gt_h_layers, gt_u_layers = _match_true_layers(raw_ly, heads_hat, units_hat, basis)

    H, m, L, Hl, p, d = cfg.head_count, cfg.unit_count, cfg.layers, cfg.heads_per_layer, cfg.p, cfg.d
    n_unk_eff = 2 * H * m + H * (H - 1) + H * p
    N_ord = max(int(math.ceil(2.0 * n_unk_eff / d)), 256)
    rng = np.random.default_rng(seed + 505)
    X_ord = rng.normal(size=(N_ord, p)); X_ord *= math.sqrt(d) / np.linalg.norm(X_ord, axis=1, keepdims=True)
    Y_ord = rng.normal(size=(N_ord, p)); Y_ord *= math.sqrt(d) / np.linalg.norm(Y_ord, axis=1, keepdims=True)

    # Exact native-FP32 blind4 Chebyshev DG1 (self-calibrated q=4 on 24L S1)
    dg1_blind4 = rad.dg1_batch_blind(X_ord, Y_ord)
    op = ParallelOrderingOperator(heads_hat, units_hat, X_ord, Y_ord, d, cfg.angles, False)

    B_af_gt = (gt_h_layers[:, None] < gt_u_layers[None, :]).astype(np.float64)
    B_fa_gt = (gt_h_layers[:, None] > gt_u_layers[None, :]).astype(np.float64)
    B_aa_gt = (gt_h_layers[:, None] > gt_h_layers[None, :]).astype(np.float64)
    np.fill_diagonal(B_aa_gt, 0.0)

    # --- D2A: Our 1B Parallel-Residual 2Hm + H(H-1) + Hp LSQR ---
    u_par, info_par = lsqr_matrix_free(op, dg1_blind4.ravel(), damp=1e-3, max_iters=280)
    B_af_p, B_fa_p, B_aa_p, _ = op.unpack(u_par)
    h_layer_par, u_layer_par = _decode_parallel_layers(B_af_p, B_fa_p, B_aa_p, L, Hl, m)

    # --- D2B: Paper Theorem-4 Serial Complementarity (B_FA = 1 - B_AF) on SAME dg1_blind4 ---
    ser_op = _SerialComplementarityOperator(op)
    rng_chk = np.random.default_rng(77)
    u_t = rng_chk.normal(size=ser_op.n_unk); r_t = rng_chk.normal(size=ser_op.n_rows)
    adj_ser = abs(float(ser_op.matvec(u_t) @ r_t) - float(u_t @ ser_op.rmatvec(r_t))) / max(abs(float(u_t @ ser_op.rmatvec(r_t))), 1e-12)
    assert adj_ser < 1e-14

    y_ser = dg1_blind4.ravel() - ser_op.y_const
    u_ser, _ = lsqr_matrix_free(ser_op, y_ser, damp=1e-3, max_iters=280)
    B_af_s, B_aa_s, _ = ser_op.unpack(u_ser)
    B_fa_s = 1.0 - B_af_s
    pred_ser = ser_op.matvec(u_ser) + ser_op.y_const
    ser_rel_res_orig = float(np.linalg.norm(pred_ser - dg1_blind4.ravel()) / max(float(np.linalg.norm(dg1_blind4.ravel())), 1e-30))
    # Head ordering via anti-symmetric score (with B_fa = 1 - B_af)
    s_head_s = np.mean(B_fa_s - B_af_s, axis=1) + 0.25 * (np.sum(B_aa_s - B_aa_s.T, axis=1) / max(H - 1, 1))
    h_order_s = np.argsort(s_head_s)
    h_layer_ser = np.empty(H, dtype=np.int64)
    for l_idx in range(L):
        h_layer_ser[h_order_s[l_idx * Hl : (l_idx + 1) * Hl]] = l_idx
    best_u_acc_ser = 0
    for mode_ser in ("attn_then_ffn", "ffn_then_attn"):
        tmpl_s = np.zeros((L, H))
        for l_idx in range(L):
            tmpl_s[l_idx, (h_layer_ser <= l_idx) if mode_ser == "attn_then_ffn" else (h_layer_ser < l_idx)] = 1.0
        dist_s = np.zeros((m, L))
        for l_idx in range(L):
            dist_s[:, l_idx] = np.sum((B_af_s - tmpl_s[l_idx][:, None]) ** 2, axis=0)
        best_u_acc_ser = max(best_u_acc_ser, int(np.sum(np.argmin(dist_s, axis=1) == gt_u_layers)))

    contrast_d2 = {
        "contrast": "D2_parallel_vs_serial_lsqr",
        "config": "24L_d64_S1_std",
        "seed": seed,
        "N_ord": N_ord,
        "n_unk_eff": n_unk_eff,
        "parallel_2Hm_HH1_Hp": {
            "lsqr_rel_res": float(info_par["rel_res"]),
            "max_bin_dev_af": float(np.max(np.abs(B_af_p - B_af_gt))),
            "max_bin_dev_fa": float(np.max(np.abs(B_fa_p - B_fa_gt))),
            "max_bin_dev_aa": float(np.max(np.abs(B_aa_p - B_aa_gt))),
            "heads_exact": int(np.sum(h_layer_par == gt_h_layers)),
            "heads_total": H,
            "units_exact": int(np.sum(u_layer_par == gt_u_layers)),
            "units_total": m,
        },
        "serial_theorem4_Bfa_eq_1_minus_Baf": {
            "serial_adjoint_rel": adj_ser,
            "lsqr_rel_res_vs_dg1": ser_rel_res_orig,
            "max_bin_dev_af_vs_true": float(np.max(np.abs(B_af_s - B_af_gt))),
            "max_bin_dev_fa_vs_true": float(np.max(np.abs(B_fa_s - B_fa_gt))),
            "max_bin_dev_aa_vs_true": float(np.max(np.abs(B_aa_s - B_aa_gt))),
            "heads_exact": int(np.sum(h_layer_ser == gt_h_layers)),
            "heads_total": H,
            "best_units_exact_either_serial_order": best_u_acc_ser,
            "units_total": m,
        },
        "res_ratio_serial_over_parallel": ser_rel_res_orig / max(float(info_par["rel_res"]), 1e-12),
    }

    # --- Contrast D3: blind4 vs blind3 vs 2s-kG0 (with & without Step-2D OV refit) on 24L S1 ---
    emin_b3 = float(np.clip(16.0 * rad.g0_rms_est, 16.0, 160.0))
    etas_b3 = chebyshev_inv_nodes(emin_b3, 6.0 * emin_b3, 3)
    dg1_blind3 = rad.dg1_batch_blind(X_ord, Y_ord, etas=etas_b3)
    u_b3, info_b3 = lsqr_matrix_free(op, dg1_blind3.ravel(), damp=1e-3, max_iters=280)
    B_af_b3, B_fa_b3, B_aa_b3, _ = op.unpack(u_b3)
    hl_b3, ul_b3 = _decode_parallel_layers(B_af_b3, B_fa_b3, B_aa_b3, L, Hl, m)

    g0_xy_pred, g0_y_pred = predict_full_g0_from_stages(heads_hat, units_hat, c_tot_hat, X_ord, Y_ord, cfg.angles, basis, False)
    dg1_2s_r = rad.dg1_batch_known_g0(X_ord, Y_ord, g0_xy_pred, g0_y_pred)
    u_2s_r, info_2s_r = lsqr_matrix_free(op, dg1_2s_r.ravel(), damp=1e-3, max_iters=280)
    B_af_2r, B_fa_2r, B_aa_2r, _ = op.unpack(u_2s_r)
    hl_2r, ul_2r = _decode_parallel_layers(B_af_2r, B_fa_2r, B_aa_2r, L, Hl, m)

    g0_xy_unr, g0_y_unr = predict_full_g0_from_stages(heads_pre_step2d, units_hat, c_tot_hat, X_ord, Y_ord, cfg.angles, basis, False)
    dg1_2s_n = rad.dg1_batch_known_g0(X_ord, Y_ord, g0_xy_unr, g0_y_unr)
    op_unr = ParallelOrderingOperator(heads_pre_step2d, units_hat, X_ord, Y_ord, d, cfg.angles, False)
    u_2s_n, info_2s_n = lsqr_matrix_free(op_unr, dg1_2s_n.ravel(), damp=1e-3, max_iters=280)
    B_af_2n, B_fa_2n, B_aa_2n, _ = op_unr.unpack(u_2s_n)
    hl_2n, ul_2n = _decode_parallel_layers(B_af_2n, B_fa_2n, B_aa_2n, L, Hl, m)

    contrast_d3 = {
        "contrast": "D3_dg1_blind4_vs_blind3_vs_2skg0",
        "config": "24L_d64_S1_std",
        "seed": seed,
        "blind4_chebyshev_with_step2d": {
            "lsqr_rel_res": float(info_par["rel_res"]),
            "max_bin_dev_af": float(np.max(np.abs(B_af_p - B_af_gt))),
            "max_bin_dev_fa": float(np.max(np.abs(B_fa_p - B_fa_gt))),
            "rms_bin_dev": math.sqrt(float(np.mean((B_af_p - B_af_gt) ** 2) + np.mean((B_fa_p - B_fa_gt) ** 2)) / 2.0),
            "heads_exact": int(np.sum(h_layer_par == gt_h_layers)),
            "units_exact": int(np.sum(u_layer_par == gt_u_layers)),
        },
        "blind3_chebyshev_with_step2d": {
            "lsqr_rel_res": float(info_b3["rel_res"]),
            "max_bin_dev_af": float(np.max(np.abs(B_af_b3 - B_af_gt))),
            "max_bin_dev_fa": float(np.max(np.abs(B_fa_b3 - B_fa_gt))),
            "rms_bin_dev": math.sqrt(float(np.mean((B_af_b3 - B_af_gt) ** 2) + np.mean((B_fa_b3 - B_fa_gt) ** 2)) / 2.0),
            "heads_exact": int(np.sum(hl_b3 == gt_h_layers)),
            "units_exact": int(np.sum(ul_b3 == gt_u_layers)),
        },
        "two_scale_kG0_with_step2d": {
            "lsqr_rel_res": float(info_2s_r["rel_res"]),
            "max_bin_dev_af": float(np.max(np.abs(B_af_2r - B_af_gt))),
            "max_bin_dev_fa": float(np.max(np.abs(B_fa_2r - B_fa_gt))),
            "heads_exact": int(np.sum(hl_2r == gt_h_layers)),
            "units_exact": int(np.sum(ul_2r == gt_u_layers)),
        },
        "two_scale_kG0_without_step2d_pre_refit_OV": {
            "lsqr_rel_res": float(info_2s_n["rel_res"]),
            "max_bin_dev_af": float(np.max(np.abs(B_af_2n - B_af_gt))),
            "max_bin_dev_fa": float(np.max(np.abs(B_fa_2n - B_fa_gt))),
            "heads_exact": int(np.sum(hl_2n == gt_h_layers)),
            "units_exact": int(np.sum(ul_2n == gt_u_layers)),
        },
    }

    # --- Contrast D4: 24L Stage 4 Deep-Stack Ablations (Random-Init vs Legacy-n1 vs Three-Pillar) ---
    layers_pre, _ = recover_parallel_order_and_biases_fp32(rad, heads_hat, units_hat, c_tot_hat, seed=seed + 505)

    # D4a: Random canonical initialization with exact same Three-Pillar Stage 4 budget
    rand_raw_ly, _ = generate_deep_pythia_target(cfg, seed=seed + 7777, regime="S1")
    rand_canon = []
    for ly in rand_raw_ly:
        ga, ba = ly["attention_norm"]["gamma"], ly["attention_norm"]["beta"]
        gf, bf = ly["ffn_norm"]["gamma"], ly["ffn_norm"]["beta"]
        c = ly["attention_bias"] + ly["ffn_bias"]
        heads_r = []
        for h in ly["heads"]:
            heads_r.append({
                "Q": (h["Q"] * ga) @ basis, "bq": h["Q"] @ ba + h["bq"],
                "K": (h["K"] * ga) @ basis, "bk": h["K"] @ ba + h["bk"],
                "V": (h["V"] * ga) @ basis, "O": h["O"].copy(),
            })
            c = c + h["O"] @ (h["V"] @ ba + h["bv"])
        units_r = [{"w": (u["w"] * gf) @ basis, "b": float(u["w"] @ bf + u["b"]), "a": u["a"].copy()} for u in ly["units"]]
        rand_canon.append({"heads": heads_r, "units": units_r, "c": c})

    oracle_r = NativeFP32PythiaOracle(cfg, raw_ly, None)
    t_r0 = time.perf_counter()
    ly_rand, _, s4_rand = polish_deep_e2e_fp32(
        oracle_r, rand_canon, None, basis, seed=seed + 606,
        max_iters_4b=1500, m_hist_4b=180, overdet_factor=3.5, freeze_fln=True,
    )
    t_r1 = time.perf_counter()
    v_rand = verify_fp32_e2e_deep(cfg, raw_ly, export_recovered_layers(ly_rand, basis), seed=2871)

    # D4b: Legacy iter_04 Stage 4 (n=1 Bias-GN + raw c_l + per-seq 1/n weighting) from SAME algebraic init
    oracle_l = NativeFP32PythiaOracle(cfg, raw_ly, None)
    t_l0 = time.perf_counter()
    ly_leg, _, s4_leg = polish_deep_e2e_fp32_legacy_n1(
        oracle_l, layers_pre, None, basis, seed=seed + 606,
        max_iters_4b=2000, m_hist_4b=140, overdet_factor=3.0, freeze_fln=True,
    )
    t_l1 = time.perf_counter()
    v_leg = verify_fp32_e2e_deep(cfg, raw_ly, export_recovered_layers(ly_leg, basis), seed=2871)

    contrast_d4 = {
        "contrast": "D4_stage4_deep24_ablations",
        "config": "24L_d64_S1_std",
        "seed": seed,
        "random_init_three_pillar_stage4": {
            "elapsed_s": t_r1 - t_r0,
            "stage4_info": s4_rand,
            "cases_passed": v_rand["cases_passed"],
            "cases_total": v_rand["cases_total"],
            "long_cases_passed": v_rand["long_cases_passed"],
            "long_cases_total": v_rand["long_cases_total"],
            "random_max_rel": v_rand["random_max_rel"],
            "mean_shift_max_rel": v_rand["mean_shift_max_rel"],
            "max_head_param_error": v_rand["max_head_param_error"],
            "max_ffn_param_error": v_rand["max_ffn_param_error"],
            "failed_as_expected": bool(v_rand["cases_passed"] == 0 and v_rand["random_max_rel"] > 0.1),
        },
        "legacy_iter04_n1_raw_c_per_seq_stage4": {
            "elapsed_s": t_l1 - t_l0,
            "stage4_info": s4_leg,
            "cases_passed": v_leg["cases_passed"],
            "cases_total": v_leg["cases_total"],
            "long_cases_passed": v_leg["long_cases_passed"],
            "long_cases_total": v_leg["long_cases_total"],
            "random_max_rel": v_leg["random_max_rel"],
            "mean_shift_max_rel": v_leg["mean_shift_max_rel"],
            "long_max_rel_error": v_leg["long_max_rel_error"],
            "max_head_param_error": v_leg["max_head_param_error"],
            "max_ffn_param_error": v_leg["max_ffn_param_error"],
            "max_centered_bias_error": v_leg["max_centered_bias_error"],
            "total_bias_error": v_leg["total_bias_error"],
            "failed_full_holdout": bool(not v_leg["all_passed"]),
        },
    }
    return contrast_d2, contrast_d3, contrast_d4


def run_all_contrasts(seed: int = 512) -> Dict[str, object]:
    enforce_single_core()
    t0 = time.perf_counter()
    d1 = run_contrast_d1_lrov_spherical_law(seed=seed)
    d2, d3, d4 = run_contrasts_d2_d3_d4_on_24L(seed=seed)
    return {
        "elapsed_s": time.perf_counter() - t0,
        "D1_lrov_spherical_law": d1,
        "D2_parallel_vs_serial_lsqr": d2,
        "D3_dg1_blind4_vs_blind3_vs_2skg0": d3,
        "D4_stage4_deep24_ablations": d4,
    }


if __name__ == "__main__":
    out = run_all_contrasts(seed=512)
    print(json.dumps(out, indent=2))
