"""Strictly Post-Hoc Ground-Truth Evaluation Module for Phase-4 Strict-L3
(`iter_08_real_pythia14m_prefln_l3`).

ZERO-LEAKAGE CONTRACT (TRACK_SPEC.md §7.2):
  - NEVER imported by any recovery module (`prefln_oracle_helper`, `stage1..stage4`, `suite_d_*`).
  - Loaded ONLY inside `run_iter08_prefln_l3.py` AFTER all black-box recovery stages finish,
    recovered weights are frozen, and the online oracle is destroyed (or freshly instantiated
    strictly for unseen held-out functional evaluation).
  - Enforced by automated static AST GT-isolation audit in `test_iter08_audit.py`.

Pure-NumPy IEEE-754 FP64 + audited native `np.float32` forward verification (zero SciPy).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from prefln_oracle_helper_p5 import (
    angles_from_rotary_base,
    ANGLES,
    B_ROT,
    D_FULL,
    EPS_LN,
    H_L,
    H_TOT,
    L_LAYERS,
    M_L,
    M_TOT,
    P_CENT,
    R_HEAD,
    gelu_and_prime_fp64,
    helmert_basis_fp64,
)
from shared_tools.fp32_forward_ops import StrictDtypeAuditor, erff_fp32_audited
from target_pythia14m_prefln_fp32_p5 import Pythia14MPreFLNFP32Oracle


def _read_safetensors_fp64(path: Path) -> Dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        out: Dict[str, np.ndarray] = {}
        for k, info in header.items():
            if k == "__metadata__":
                continue
            dt_map = {"F16": np.float16, "F32": np.float32, "F64": np.float64}
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = np.frombuffer(f.read(off1 - off0), dtype=dt_map[info["dtype"]]).reshape(info["shape"])
            # Mirror exact online FP32 model weight conversion (F16 -> FP32 -> FP64 for post-hoc eval)
            out[k] = raw.astype(np.float32).astype(np.float64)
    return out


def load_real_pythia14m_full128_gt(weights_dir: Path) -> Dict[str, object]:
    """Load exact 1,179,067-parameter full-128d canonical GT of EleutherAI/pythia-14m (X_0 -> X_6)."""
    cfg_j = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    angles_gt = angles_from_rotary_base(float(cfg_j["rotary_emb_base"]), int(round(float(cfg_j["rotary_pct"]) * (int(cfg_j["hidden_size"]) // int(cfg_j["num_attention_heads"])))))
    w = _read_safetensors_fp64(weights_dir / "model.safetensors")
    basis = helmert_basis_fp64(D_FULL)
    inv_sr = 1.0 / math.sqrt(R_HEAD)

    layers_gt: List[Dict[str, np.ndarray]] = []
    heads_gt: List[Dict[str, object]] = []
    W_all_l, b_all_l, A_full_l = [], [], []
    c_tot_full = np.zeros(D_FULL, dtype=np.float64)
    c_mean_sum = 0.0

    for l_idx in range(L_LAYERS):
        pfx = f"gpt_neox.layers.{l_idx}"
        ga = w[f"{pfx}.input_layernorm.weight"]
        ba = w[f"{pfx}.input_layernorm.bias"]
        gm = w[f"{pfx}.post_attention_layernorm.weight"]
        bm = w[f"{pfx}.post_attention_layernorm.bias"]

        Wqkv = w[f"{pfx}.attention.query_key_value.weight"].reshape(H_L, 3 * R_HEAD, D_FULL)
        bqkv = w[f"{pfx}.attention.query_key_value.bias"].reshape(H_L, 3 * R_HEAD)
        Wo = w[f"{pfx}.attention.dense.weight"]
        bo = w[f"{pfx}.attention.dense.bias"]
        W1 = w[f"{pfx}.mlp.dense_h_to_4h.weight"]
        b1 = w[f"{pfx}.mlp.dense_h_to_4h.bias"]
        W2 = w[f"{pfx}.mlp.dense_4h_to_h.weight"]
        b2 = w[f"{pfx}.mlp.dense_4h_to_h.bias"]

        Q2 = np.empty((H_L * R_HEAD, P_CENT), dtype=np.float64)
        bq2 = np.empty(H_L * R_HEAD, dtype=np.float64)
        K2 = np.empty((H_L * R_HEAD, P_CENT), dtype=np.float64)
        bk2 = np.zeros((H_L, R_HEAD), dtype=np.float64)
        V2 = np.empty((H_L * R_HEAD, P_CENT), dtype=np.float64)
        O_full = np.empty((H_L * R_HEAD, D_FULL), dtype=np.float64)
        c_att_full = bo.copy()

        for h in range(H_L):
            sl = slice(h * R_HEAD, (h + 1) * R_HEAD)
            Wq, Wk, Wv = Wqkv[h, :R_HEAD, :], Wqkv[h, R_HEAD : 2 * R_HEAD, :], Wqkv[h, 2 * R_HEAD : 3 * R_HEAD, :]
            bq_h = bqkv[h, :R_HEAD] + Wq @ ba
            bk_h = bqkv[h, R_HEAD : 2 * R_HEAD] + Wk @ ba
            bv_h = bqkv[h, 2 * R_HEAD : 3 * R_HEAD] + Wv @ ba
            Wo_h = Wo[:, sl]
            c_att_full += Wo_h @ bv_h

            Q_p = (Wq * ga[None, :]) @ basis
            K_p = (Wk * ga[None, :]) @ basis
            V_p = (Wv * ga[None, :]) @ basis
            O_h_full = Wo_h.T.copy()  # (32, 128)
            Q2[sl], bq2[sl], K2[sl], V2[sl], O_full[sl] = Q_p, bq_h, K_p, V_p, O_h_full
            bk2[h, : 2 * B_ROT] = bk_h[: 2 * B_ROT]

            Qa = np.column_stack([Q_p, bq_h])
            C_rot = [inv_sr * (np.outer(Qa[nu], K_p[nu]) + np.outer(Qa[nu + B_ROT], K_p[nu + B_ROT])) for nu in range(B_ROT)]
            S_rot = [inv_sr * (np.outer(Qa[nu], K_p[nu + B_ROT]) - np.outer(Qa[nu + B_ROT], K_p[nu])) for nu in range(B_ROT)]
            N_stat = inv_sr * (Qa[2 * B_ROT :].T @ K_p[2 * B_ROT :])
            heads_gt.append({
                "layer": l_idx, "head_in_layer": h, "global_idx": l_idx * H_L + h,
                "M_ov_full": O_h_full.T @ V_p,  # (128, 127)
                "Q_p": Q_p, "bq": bq_h, "K_p": K_p, "bk": bk2[h].copy(),
                "N_stat": N_stat, "C_rot": C_rot, "S_rot": S_rot,
            })

        W_p = (W1 * gm[None, :]) @ basis
        b_eff = b1 + W1 @ bm
        A_full = W2.T.copy()  # (512, 128)
        c_full = c_att_full + b2
        c_p = c_full @ basis
        c_mean_sum += float(np.mean(c_full))
        c_tot_full += c_full

        W_all_l.append(W_p)
        b_all_l.append(b_eff)
        A_full_l.append(A_full)
        layers_gt.append({
            "Q2": Q2, "bq2": bq2, "K2": K2, "bk2": bk2.ravel(), "V2": V2, "O_full": O_full,
            "W2": W_p, "b2": b_eff, "A_full": A_full, "c_p": c_p,
        })

    for l_idx in range(L_LAYERS):
        cf = layers_gt[l_idx]["c_p"] @ basis.T
        if l_idx == L_LAYERS - 1:
            cf = cf + c_mean_sum
        layers_gt[l_idx]["c_canon_full"] = cf

    return {
        "basis": basis,
        "angles": angles_gt,
        "layers": layers_gt,
        "heads": heads_gt,
        "W_all": np.vstack(W_all_l),
        "b_all": np.concatenate(b_all_l),
        "A_full_all": np.vstack(A_full_l),
        "c_tot_full": c_tot_full,
        "c_mean_sum": float(c_mean_sum),
        # Strictly post-hoc evaluation weights (NEVER passed to any solver!)
        "E_in_f32": w["gpt_neox.embed_in.weight"].astype(np.float32),
        "fn_g": w["gpt_neox.final_layer_norm.weight"],
        "fn_b": w["gpt_neox.final_layer_norm.bias"],
        "W_out": w["embed_out.weight"],
    }


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b) / max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-30))


def _head_M_delta(N: np.ndarray, C: List[np.ndarray], S: List[np.ndarray], delta: int, angles: Sequence[float] = ANGLES) -> np.ndarray:
    return N + sum(math.cos(delta * th) * C[nu] + math.sin(delta * th) * S[nu] for nu, th in enumerate(angles))


def _head_csn_from_factors(Q: np.ndarray, bq: np.ndarray, K: np.ndarray):
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    Qa = np.column_stack([Q, bq])
    C = [inv_sr * (np.outer(Qa[nu], K[nu]) + np.outer(Qa[nu + 4], K[nu + 4])) for nu in range(4)]
    S = [inv_sr * (np.outer(Qa[nu], K[nu + 4]) - np.outer(Qa[nu + 4], K[nu])) for nu in range(4)]
    N = inv_sr * (Qa[8:].T @ K[8:])
    return N, C, S


def _bk_vec(Q: np.ndarray, bq: np.ndarray, bk: np.ndarray, delta: int, angles: Sequence[float] = ANGLES) -> np.ndarray:
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    Qa = np.column_stack([Q[:8], bq[:8]])
    out = np.zeros(128, dtype=np.float64)
    for nu, th in enumerate(angles):
        c, s = math.cos(delta * th) - 1.0, math.sin(delta * th)
        v0 = c * bk[nu] + s * bk[nu + 4]
        v1 = -s * bk[nu] + c * bk[nu + 4]
        out += inv_sr * (Qa[nu] * v0 + Qa[nu + 4] * v1)
    return out


def _bk_cs_nu(Q: np.ndarray, bq: np.ndarray, bk: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Exact gauge-invariant per-frequency cosine/sine rotated key-bias vectors in R^128.

    For each rotary plane nu in {0..3}, under any legal rotary similarity gauge
    Q_{a,(nu,nu+4)} -> G^{-T} Q_a and (K, b_k)_{(nu,nu+4)} -> G (K, b_k) with G = alpha R_2(phi):
      beta_{C,nu} = (1/sqrt(r)) (Q_{a,nu} bk_nu + Q_{a,nu+4} bk_{nu+4}) in R^128
      beta_{S,nu} = (1/sqrt(r)) (Q_{a,nu} bk_{nu+4} - Q_{a,nu+4} bk_nu) in R^128
    are strictly invariant (zero continuous ambiguity) and satisfy
      _bk_vec(Q, bq, bk, delta) == sum_nu ((cos(delta*theta_nu) - 1) beta_{C,nu} + sin(delta*theta_nu) beta_{S,nu}).
    """
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    Qa = np.column_stack([Q[:8], bq[:8]])
    bC = [inv_sr * (Qa[nu] * bk[nu] + Qa[nu + 4] * bk[nu + 4]) for nu in range(B_ROT)]
    bS = [inv_sr * (Qa[nu] * bk[nu + 4] - Qa[nu + 4] * bk[nu]) for nu in range(B_ROT)]
    return bC, bS


def match_heads_to_gt_full128(M_stack_full: np.ndarray, gt_heads: List[Dict[str, object]]) -> Dict[int, int]:
    H = len(gt_heads)
    cos_m = np.array([[_cos(gt_heads[i]["M_ov_full"], M_stack_full[j]) for j in range(H)] for i in range(H)])
    gt_to_rec, used = {}, set()
    for _ in range(H):
        bv, bi, bj = -1.0, -1, -1
        for i in range(H):
            if i in gt_to_rec:
                continue
            for j in range(H):
                if j in used:
                    continue
                if abs(cos_m[i, j]) > bv:
                    bv, bi, bj = abs(cos_m[i, j]), i, j
        gt_to_rec[bi] = bj
        used.add(bj)
    return gt_to_rec


def evaluate_stage1_heads_full128(
    M_stack_full: np.ndarray, Q_p: np.ndarray, bq: np.ndarray, K_p: np.ndarray, bk: np.ndarray, gt: Dict[str, object]
) -> Dict[str, object]:
    gt_heads = gt["heads"]
    ang_gt = gt.get("angles", ANGLES)
    gt_to_rec = match_heads_to_gt_full128(M_stack_full, gt_heads)
    per_head = []
    for i, hg in enumerate(gt_heads):
        j = gt_to_rec[i]
        ov_cos = _cos(hg["M_ov_full"], M_stack_full[j])
        ov_rel = float(np.linalg.norm(M_stack_full[j] - hg["M_ov_full"]) / np.linalg.norm(hg["M_ov_full"]))
        Nr, Cr, Sr = _head_csn_from_factors(Q_p[j], bq[j], K_p[j])
        M0t, M1t, M15t, M50t, M200t = [_head_M_delta(hg["N_stat"], hg["C_rot"], hg["S_rot"], dl, ang_gt) for dl in (0, 1, 15, 50, 200)]
        M0r, M1r, M15r, M50r, M200r = [_head_M_delta(Nr, Cr, Sr, dl, ang_gt) for dl in (0, 1, 15, 50, 200)]
        bk50_t = _bk_vec(hg["Q_p"], hg["bq"], hg["bk"], 50, ang_gt)
        bk50_r = _bk_vec(Q_p[j], bq[j], bk[j], 50, ang_gt)
        per_head.append({
            "name": f"L{hg['layer']}H{hg['head_in_layer']}",
            "ov_cos": ov_cos, "ov_rel": ov_rel,
            "m1_cos": _cos(M1r, M1t),
            "m1_rel": float(np.linalg.norm(M1r - M1t) / np.linalg.norm(M1t)),
            "m0_rel": float(np.linalg.norm(M0r - M0t) / np.linalg.norm(M0t)),
            "m15_rel": float(np.linalg.norm(M15r - M15t) / np.linalg.norm(M15t)),
            "m50_rel": float(np.linalg.norm(M50r - M50t) / np.linalg.norm(M50t)),
            "m200_rel": float(np.linalg.norm(M200r - M200t) / np.linalg.norm(M200t)),
            "s2_cos": _cos(hg["S_rot"][2], Sr[2]),
            "s3_cos": _cos(hg["S_rot"][3], Sr[3]),
            "bk50_cos": _cos(bk50_t, bk50_r),
            "bk50_err": float(np.linalg.norm(bk50_r - bk50_t) / max(float(np.linalg.norm(bk50_t)), 1e-12)),
        })
    return {
        "n_ov_matched_signed": int(sum(1 for h in per_head if h["ov_cos"] > 0.99)),
        "ov_rel_med": float(np.median([h["ov_rel"] for h in per_head])),
        "ov_rel_max": float(max(h["ov_rel"] for h in per_head)),
        "m1_cos_med": float(np.median([h["m1_cos"] for h in per_head])),
        "m1_cos_min": float(min(h["m1_cos"] for h in per_head)),
        "m1_rel_med": float(np.median([h["m1_rel"] for h in per_head])),
        "m0_rel_med": float(np.median([h["m0_rel"] for h in per_head])),
        "m50_rel_med": float(np.median([h["m50_rel"] for h in per_head])),
        "m200_rel_med": float(np.median([h["m200_rel"] for h in per_head])),
        "s2_cos_med": float(np.median([h["s2_cos"] for h in per_head])),
        "s2_gt_050": int(sum(1 for h in per_head if h["s2_cos"] > 0.50)),
        "s3_cos_med": float(np.median([h["s3_cos"] for h in per_head])),
        "s3_gt_050": int(sum(1 for h in per_head if h["s3_cos"] > 0.50)),
        "s3_cos_max": float(max(h["s3_cos"] for h in per_head)),
        "bk50_cos_med": float(np.median([h["bk50_cos"] for h in per_head])),
        "bk50_err_med": float(np.median([h["bk50_err"] for h in per_head])),
        "l0h3_m1_cos": float(per_head[3]["m1_cos"]),
        "l0h3_m1_rel": float(per_head[3]["m1_rel"]),
        "per_head": per_head,
    }


def evaluate_stage2_ffn_full128(
    W_rec: np.ndarray, b_rec: np.ndarray, A_rec: np.ndarray, c_tot_rec: np.ndarray, gt: Dict[str, object]
) -> Dict[str, object]:
    Wt, At, bt = gt["W_all"], gt["A_full_all"], gt["b_all"]
    m = len(Wt)
    Au = At / np.linalg.norm(At, axis=1, keepdims=True)
    Wu = Wt / np.linalg.norm(Wt, axis=1, keepdims=True)
    Ae = A_rec / np.maximum(np.linalg.norm(A_rec, axis=1, keepdims=True), 1e-30)
    We = W_rec / np.maximum(np.linalg.norm(W_rec, axis=1, keepdims=True), 1e-30)
    ov = np.abs(Ae @ Au.T) * np.abs(We @ Wu.T)
    bj = np.argmax(ov, axis=1)
    bc = ov[np.arange(len(W_rec)), bj]

    u99 = set(bj[bc >= 0.99].tolist())
    u95 = set(bj[bc >= 0.95].tolist())
    u90 = set(bj[bc >= 0.90].tolist())
    m90 = bc >= 0.90
    a_rel = np.linalg.norm(A_rec[m90] - At[bj[m90]], axis=1) / np.linalg.norm(At[bj[m90]], axis=1)
    w_rel = np.linalg.norm(W_rec[m90] - Wt[bj[m90]], axis=1) / np.linalg.norm(Wt[bj[m90]], axis=1)
    b_abs = np.abs(b_rec[m90] - bt[bj[m90]])
    a_sgn = float(np.mean(np.sum(A_rec[m90] * At[bj[m90]], axis=1) > 0.0))
    w_sgn = float(np.mean(np.sum(W_rec[m90] * Wt[bj[m90]], axis=1) > 0.0))

    # Explicit anti-parallel pair check: L3#324 (idx 3*512+324=1860) and L3#357 (idx 3*512+357=1893)
    # plus all 18 pairs with true ov128 >= 0.75!
    l3_324_idx = 3 * 512 + 324
    l3_357_idx = 3 * 512 + 357
    true_ov = np.abs(Au @ Au.T) * np.abs(Wu @ Wu.T)
    np.fill_diagonal(true_ov, 0.0)
    iu, ju = np.where(np.triu(true_ov, k=1) >= 0.75)
    ap_units = sorted(set(iu.tolist()) | set(ju.tolist()))
    ap_rec_90 = sum(1 for u in ap_units if u in u90)
    ap_rec_99 = sum(1 for u in ap_units if u in u99)

    return {
        "unique_at_099": len(u99),
        "unique_at_095": len(u95),
        "unique_at_090": len(u90),
        "layers_at_099": [sum(1 for x in u99 if x // 512 == l) for l in range(6)],
        "layers_at_090": [sum(1 for x in u90 if x // 512 == l) for l in range(6)],
        "sign_acc_A_at_090": a_sgn,
        "sign_acc_W_at_090": w_sgn,
        "A_rel_med": float(np.median(a_rel)),
        "A_rel_p95": float(np.percentile(a_rel, 95)),
        "W_rel_med": float(np.median(w_rel)),
        "W_rel_p95": float(np.percentile(w_rel, 95)),
        "b_abs_med": float(np.median(b_abs)),
        "c_tot_rel_err": float(np.linalg.norm(c_tot_rec - gt["c_tot_full"]) / np.linalg.norm(gt["c_tot_full"])),
        "l3_324_recovered_095": bool(l3_324_idx in u95),
        "l3_357_recovered_095": bool(l3_357_idx in u95),
        "l3_324_recovered_099": bool(l3_324_idx in u99),
        "l3_357_recovered_099": bool(l3_357_idx in u99),
        "antiparallel_ov75_units_total": len(ap_units),
        "antiparallel_ov75_recovered_090": int(ap_rec_90),
        "antiparallel_ov75_recovered_099": int(ap_rec_99),
    }


def evaluate_stage3_ordering_full128(
    head_layers: np.ndarray, unit_layers: np.ndarray, raw_assign: np.ndarray,
    M_stack_full: np.ndarray, W_ffn: np.ndarray, A_full: np.ndarray, gt: Dict[str, object],
) -> Dict[str, object]:
    gt_heads = gt["heads"]
    gt_h2r = match_heads_to_gt_full128(M_stack_full, gt_heads)
    H = len(gt_heads)
    h_exact = sum(1 for i in range(H) if int(head_layers[gt_h2r[i]]) == int(gt_heads[i]["layer"]))
    Wt, At = gt["W_all"], gt["A_full_all"]
    m = len(Wt)
    Au = At / np.linalg.norm(At, axis=1, keepdims=True)
    Wu = Wt / np.linalg.norm(Wt, axis=1, keepdims=True)
    Ae = A_full / np.maximum(np.linalg.norm(A_full, axis=1, keepdims=True), 1e-30)
    We = W_ffn / np.maximum(np.linalg.norm(W_ffn, axis=1, keepdims=True), 1e-30)
    ov = np.abs(Ae @ Au.T) * np.abs(We @ Wu.T)
    bj = np.argmax(ov, axis=1)
    bc = ov[np.arange(m), bj]
    matched = bc >= 0.90
    true_ly = bj // 512
    return {
        "head_exact": int(h_exact),
        "ffn_matched_090": int(np.sum(matched)),
        "ffn_raw_exact_acc": float(np.mean(raw_assign[matched] == true_ly[matched])),
        "ffn_balanced_exact_acc": float(np.mean(unit_layers[matched] == true_ly[matched])),
        "ffn_balanced_exact_count": int(np.sum(unit_layers[matched] == true_ly[matched])),
        "ffn_balanced_within_1_acc": float(np.mean(np.abs(unit_layers[matched] - true_ly[matched]) <= 1)),
    }


def evaluate_assembled_full128_params(layers: List[Dict[str, np.ndarray]], gt: Dict[str, object]) -> Dict[str, object]:
    """Full gauge-aligned evaluation of all 1,179,067 canonical parameters across all 6 layers."""
    gt_ly = gt["layers"]
    c_errs = [float(np.linalg.norm(layers[l]["c_p"] - gt_ly[l]["c_p"]) / np.linalg.norm(gt_ly[l]["c_p"])) for l in range(6)]
    c_mean_rec = float(np.mean(layers[-1]["c_canon_full"]))
    c_mean_gt = float(gt["c_mean_sum"])
    c_mean_abs = abs(c_mean_rec - c_mean_gt)

    ov_e, m0_e, m1_e, m15_e, m50_e, m200_e, s2_c, s3_c, bk50_c, bk50_e = [], [], [], [], [], [], [], [], [], []
    head_layer_exact = 0
    # Also check head global layer match
    all_M_rec = np.stack([layers[l]["O_full"][h*32:(h+1)*32].T @ layers[l]["V2"][h*32:(h+1)*32] for l in range(6) for h in range(4)], axis=0)
    h2r = match_heads_to_gt_full128(all_M_rec, gt["heads"])
    for gi, hg in enumerate(gt["heads"]):
        if (h2r[gi] // 4) == hg["layer"]:
            head_layer_exact += 1

    per_head_final = []
    ang_gt = gt.get("angles", ANGLES)
    ov_sq_num, ov_sq_den = 0.0, 0.0
    m1_sq_num, m1_sq_den = 0.0, 0.0
    per_layer_head = []
    for l in range(6):
        Mt = [gt_ly[l]["O_full"][h*32:(h+1)*32].T @ gt_ly[l]["V2"][h*32:(h+1)*32] for h in range(4)]
        Mr = [layers[l]["O_full"][h*32:(h+1)*32].T @ layers[l]["V2"][h*32:(h+1)*32] for h in range(4)]
        used = set()
        ov_l, m1_l, m200_l = [], [], []
        for h in range(4):
            bj = max((j for j in range(4) if j not in used), key=lambda j: _cos(Mt[h], Mr[j]))
            used.add(bj)
            ov_sq_num += float(np.sum((Mr[bj] - Mt[h]) ** 2))
            ov_sq_den += float(np.sum(Mt[h] ** 2))
            ove = float(np.linalg.norm(Mr[bj] - Mt[h]) / np.linalg.norm(Mt[h]))
            ov_e.append(ove); ov_l.append(ove)
            Nt, Ct, St = _head_csn_from_factors(gt_ly[l]["Q2"][h*32:(h+1)*32], gt_ly[l]["bq2"][h*32:(h+1)*32], gt_ly[l]["K2"][h*32:(h+1)*32])
            Nr, Cr, Sr = _head_csn_from_factors(layers[l]["Q2"][bj*32:(bj+1)*32], layers[l]["bq2"][bj*32:(bj+1)*32], layers[l]["K2"][bj*32:(bj+1)*32])
            M1t_h = _head_M_delta(Nt, Ct, St, 1, ang_gt)
            M1r_h = _head_M_delta(Nr, Cr, Sr, 1, ang_gt)
            m1_sq_num += float(np.sum((M1r_h - M1t_h) ** 2))
            m1_sq_den += float(np.sum(M1t_h ** 2))
            e0 = float(np.linalg.norm(_head_M_delta(Nr, Cr, Sr, 0, ang_gt) - _head_M_delta(Nt, Ct, St, 0, ang_gt)) / np.linalg.norm(_head_M_delta(Nt, Ct, St, 0, ang_gt)))
            e1 = float(np.linalg.norm(M1r_h - M1t_h) / np.linalg.norm(M1t_h))
            e15 = float(np.linalg.norm(_head_M_delta(Nr, Cr, Sr, 15, ang_gt) - _head_M_delta(Nt, Ct, St, 15, ang_gt)) / np.linalg.norm(_head_M_delta(Nt, Ct, St, 15, ang_gt)))
            e50 = float(np.linalg.norm(_head_M_delta(Nr, Cr, Sr, 50, ang_gt) - _head_M_delta(Nt, Ct, St, 50, ang_gt)) / np.linalg.norm(_head_M_delta(Nt, Ct, St, 50, ang_gt)))
            e200 = float(np.linalg.norm(_head_M_delta(Nr, Cr, Sr, 200, ang_gt) - _head_M_delta(Nt, Ct, St, 200, ang_gt)) / np.linalg.norm(_head_M_delta(Nt, Ct, St, 200, ang_gt)))
            bkt = _bk_vec(gt_ly[l]["Q2"][h*32:(h+1)*32], gt_ly[l]["bq2"][h*32:(h+1)*32], gt_ly[l]["bk2"][h*32:(h+1)*32], 50, ang_gt)
            bkr = _bk_vec(layers[l]["Q2"][bj*32:(bj+1)*32], layers[l]["bq2"][bj*32:(bj+1)*32], layers[l]["bk2"][bj*32:(bj+1)*32], 50, ang_gt)
            bke = float(np.linalg.norm(bkr - bkt) / max(float(np.linalg.norm(bkt)), 1e-12))
            bkc = _cos(bkr, bkt)
            m0_e.append(e0); m1_e.append(e1); m15_e.append(e15); m50_e.append(e50); m200_e.append(e200)
            m1_l.append(e1); m200_l.append(e200)
            s2_c.append(_cos(Sr[2], St[2])); s3_c.append(_cos(Sr[3], St[3]))
            bk50_c.append(bkc); bk50_e.append(bke)
            per_head_final.append({"name": f"L{l}H{h}", "ov_rel": ove, "m1_rel": e1, "m50_rel": e50, "m200_rel": e200, "s3_cos": _cos(Sr[3], St[3]), "bk50_err": bke})
        per_layer_head.append({"ov_rel_med": float(np.median(ov_l)), "ov_rel_max": float(max(ov_l)),
                               "m1_rel_med": float(np.median(m1_l)), "m1_rel_max": float(max(m1_l)),
                               "m200_rel_med": float(np.median(m200_l)), "m200_rel_max": float(max(m200_l))})

    # In-layer exact FFN 1-to-1 greedy matching per layer
    u99_ly, u95_ly, u90_ly = [], [], []
    w_e, a_e, b_e, b_rel_e = [], [], [], []
    w_sq_num, w_sq_den, a_sq_num, a_sq_den, b_sq_num, b_sq_den = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    per_layer_summary = []
    w_sgn_ok, a_sgn_ok = 0, 0
    l3_324_in, l3_357_in = False, False
    for l in range(6):
        Wt, At, bt = gt_ly[l]["W2"], gt_ly[l]["A_full"], gt_ly[l]["b2"]
        Wr, Ar, br = layers[l]["W2"], layers[l]["A_full"], layers[l]["b2"]
        b_rms_l = float(np.sqrt(np.mean(bt * bt)))
        Au = At / np.linalg.norm(At, axis=1, keepdims=True)
        Wu = Wt / np.linalg.norm(Wt, axis=1, keepdims=True)
        Ae = Ar / np.maximum(np.linalg.norm(Ar, axis=1, keepdims=True), 1e-30)
        We = Wr / np.maximum(np.linalg.norm(Wr, axis=1, keepdims=True), 1e-30)
        ov = np.abs(Ae @ Au.T) * np.abs(We @ Wu.T)
        # Strict 1-to-1 greedy assignment in layer l
        order_flat = np.argsort(-ov.ravel())
        used_r, used_t = set(), set()
        matches_l = []
        for flat_i in order_flat:
            ri, ti = int(flat_i // 512), int(flat_i % 512)
            if ri in used_r or ti in used_t:
                continue
            used_r.add(ri); used_t.add(ti)
            matches_l.append((ri, ti, float(ov[ri, ti])))
            if len(matches_l) == 512:
                break
        c99 = sum(1 for _, _, sc in matches_l if sc >= 0.99)
        c95 = sum(1 for _, _, sc in matches_l if sc >= 0.95)
        c90 = sum(1 for _, _, sc in matches_l if sc >= 0.90)
        u99_ly.append(c99); u95_ly.append(c95); u90_ly.append(c90)
        w_l, a_l, b_l = [], [], []
        for ri, ti, sc in matches_l:
            w_sq_num += float(np.sum((Wr[ri] - Wt[ti]) ** 2)); w_sq_den += float(np.sum(Wt[ti] ** 2))
            a_sq_num += float(np.sum((Ar[ri] - At[ti]) ** 2)); a_sq_den += float(np.sum(At[ti] ** 2))
            b_sq_num += float((br[ri] - bt[ti]) ** 2); b_sq_den += float(bt[ti] ** 2)
            if sc >= 0.90:
                if float(np.dot(Wr[ri], Wt[ti])) > 0.0:
                    w_sgn_ok += 1
                if float(np.dot(Ar[ri], At[ti])) > 0.0:
                    a_sgn_ok += 1
                we_i = float(np.linalg.norm(Wr[ri] - Wt[ti]) / np.linalg.norm(Wt[ti]))
                ae_i = float(np.linalg.norm(Ar[ri] - At[ti]) / np.linalg.norm(At[ti]))
                be_i = float(abs(br[ri] - bt[ti]))
                w_e.append(we_i); a_e.append(ae_i); b_e.append(be_i)
                b_rel_e.append(be_i / max(abs(float(bt[ti])), b_rms_l))
                w_l.append(we_i); a_l.append(ae_i); b_l.append(be_i)
            if l == 3 and ti == 324 and sc >= 0.95:
                l3_324_in = True
            if l == 3 and ti == 357 and sc >= 0.95:
                l3_357_in = True
        per_layer_summary.append({
            "layer": l,
            **per_layer_head[l],
            "ffn_u99": c99,
            "W_rel_med": float(np.median(w_l)) if w_l else 1.0,
            "W_rel_p95": float(np.percentile(w_l, 95)) if w_l else 1.0,
            "A_rel_med": float(np.median(a_l)) if a_l else 1.0,
            "A_rel_p95": float(np.percentile(a_l, 95)) if a_l else 1.0,
            "b_abs_med": float(np.median(b_l)) if b_l else 1.0,
            "c_l_rel": c_errs[l],
        })

    # Exact DOF-weighted median across ALL 1,179,067 identifiable canonical parameters
    dof_vals, dof_wts = [], []
    for v in w_e: dof_vals.append(v); dof_wts.append(127)
    for v in a_e: dof_vals.append(v); dof_wts.append(128)
    for v in b_rel_e: dof_vals.append(v); dof_wts.append(1)
    for v in ov_e: dof_vals.append(v); dof_wts.append(32 * 127 + 32 * 128)
    for v in m1_e: dof_vals.append(v); dof_wts.append(32 * 127 + 32 + 32 * 127 + 8)
    for v in c_errs: dof_vals.append(v); dof_wts.append(127)
    dof_vals.append(c_mean_abs / max(abs(c_mean_gt), 1e-12)); dof_wts.append(1)
    dv = np.asarray(dof_vals, dtype=np.float64)
    dw = np.asarray(dof_wts, dtype=np.float64)
    ord_d = np.argsort(dv)
    cdf_d = np.cumsum(dw[ord_d]) / max(float(np.sum(dw)), 1.0)
    dof_med = float(dv[ord_d[int(np.searchsorted(cdf_d, 0.50))]])
    c_p_sq_num = sum(float(np.sum((layers[l]["c_p"] - gt_ly[l]["c_p"]) ** 2)) for l in range(6))
    c_p_sq_den = sum(float(np.sum(gt_ly[l]["c_p"] ** 2)) for l in range(6))

    n_m90 = sum(u90_ly)
    return {
        "head_exact_layers": int(head_layer_exact),
        "ov_rel_med": float(np.median(ov_e)),
        "ov_rel_max": float(max(ov_e)),
        "m0_rel_med": float(np.median(m0_e)),
        "m1_rel_med": float(np.median(m1_e)),
        "m1_rel_max": float(max(m1_e)),
        "m15_rel_med": float(np.median(m15_e)),
        "m50_rel_med": float(np.median(m50_e)),
        "m200_rel_med": float(np.median(m200_e)),
        "m200_rel_max": float(max(m200_e)),
        "s2_cos_med": float(np.median(s2_c)),
        "s3_cos_med": float(np.median(s3_c)),
        "s3_cos_min": float(min(s3_c)),
        "bk50_cos_med": float(np.median(bk50_c)),
        "bk50_err_med": float(np.median(bk50_e)),
        "ffn_inlayer_1to1_u99": int(sum(u99_ly)),
        "ffn_inlayer_1to1_u95": int(sum(u95_ly)),
        "ffn_inlayer_1to1_u90": int(n_m90),
        "ffn_inlayer_u99_by_layer": u99_ly,
        "ffn_inlayer_u90_by_layer": u90_ly,
        "ffn_sign_acc_W": float(w_sgn_ok / max(n_m90, 1)),
        "ffn_sign_acc_A": float(a_sgn_ok / max(n_m90, 1)),
        "W_rel_med": float(np.median(w_e)) if w_e else 1.0,
        "W_rel_p95": float(np.percentile(w_e, 95)) if w_e else 1.0,
        "A_rel_med": float(np.median(a_e)) if a_e else 1.0,
        "A_rel_p95": float(np.percentile(a_e, 95)) if a_e else 1.0,
        "b_abs_med": float(np.median(b_e)) if b_e else 1.0,
        "c_l_rel_errs": c_errs,
        "c_l_rel_med": float(np.median(c_errs)),
        "c_l_rel_max": float(max(c_errs)),
        "c_mean_sum_abs_err": float(c_mean_abs),
        "dof_weighted_canonical_med_rel": dof_med,
        "global_aligned_rel_L2": {
            "OV": float(math.sqrt(ov_sq_num / max(ov_sq_den, 1e-30))),
            "M1": float(math.sqrt(m1_sq_num / max(m1_sq_den, 1e-30))),
            "W": float(math.sqrt(w_sq_num / max(w_sq_den, 1e-30))),
            "A": float(math.sqrt(a_sq_num / max(a_sq_den, 1e-30))),
            "b": float(math.sqrt(b_sq_num / max(b_sq_den, 1e-30))),
            "c_p": float(math.sqrt(c_p_sq_num / max(c_p_sq_den, 1e-30))),
        },
        "per_layer_summary": per_layer_summary,
        "l3_324_inlayer_095": bool(l3_324_in),
        "l3_357_inlayer_095": bool(l3_357_in),
        "per_head_final": per_head_final,
    }


def evaluate_assembled_full128_linf(layers: List[Dict[str, np.ndarray]], gt: Dict[str, object]) -> Dict[str, object]:
    """Strict zero-continuous-ambiguity element-wise L_inf (max |theta_hat - theta|) evaluation
    across all gauge-aligned canonical invariants of EleutherAI/pythia-14m (X_0 -> X_6).

    Alignment uses ONLY legal discrete symmetries:
      - Within each layer l in {0..5}: 1-to-1 permutation alignment of the 4 attention heads (by M_OV cosine);
      - Within each layer l in {0..5}: 1-to-1 permutation alignment of the 512 FFN neurons (by |cos A|*|cos W|);
      - Zero sign-flipping or rescaling on FFN (exact GELU has no continuous scale or sign symmetry);
      - All continuous GL(r) / SO(2) attention symmetries are eliminated via exact canonical invariants:
          M_OV (128x127), N_stat (128x127), C_rot[0..3] & S_rot[0..3] (128x127),
          M_0/M_1/M_15/M_50/M_200 (128x127), bk_C[0..3] & bk_S[0..3] (128), bk_1/bk_15/bk_50/bk_200 (128),
          W_eff (512x127), b_eff (512), A_eff (512x128), c_p (127/layer), and c_mean_sum (1).
    """
    gt_ly = gt["layers"]

    all_block_names = [
        "M_OV",
        "N_stat", "C_0", "C_1", "C_2", "C_3", "S_0", "S_1", "S_2", "S_3",
        "M_0", "M_1", "M_15", "M_50", "M_200",
        "bk_C0", "bk_C1", "bk_C2", "bk_C3", "bk_S0", "bk_S1", "bk_S2", "bk_S3",
        "bk_1", "bk_15", "bk_50", "bk_200",
        "W_eff", "b_eff", "A_eff", "c_p",
    ]
    qk_row_blocks = [
        "N_stat", "C_0", "C_1", "C_2", "C_3", "S_0", "S_1", "S_2", "S_3",
        "M_0", "M_1", "M_15", "M_50", "M_200",
        "bk_C0", "bk_C1", "bk_C2", "bk_C3", "bk_S0", "bk_S1", "bk_S2", "bk_S3",
        "bk_1", "bk_15", "bk_50", "bk_200",
    ]

    entries: Dict[str, List[Tuple[np.ndarray, np.ndarray, int, str]]] = {k: [] for k in all_block_names}
    per_layer_max: List[Dict[str, object]] = []
    per_head_linf: List[Dict[str, object]] = []

    head_exact_layers = 0
    ang_gt = gt.get("angles", ANGLES)
    all_M_rec = np.stack(
        [layers[l]["O_full"][h * 32 : (h + 1) * 32].T @ layers[l]["V2"][h * 32 : (h + 1) * 32]
         for l in range(L_LAYERS) for h in range(H_L)],
        axis=0,
    )
    h2r = match_heads_to_gt_full128(all_M_rec, gt["heads"])
    for gi, hg in enumerate(gt["heads"]):
        if (h2r[gi] // H_L) == hg["layer"]:
            head_exact_layers += 1

    ffn_u99_by_layer: List[int] = []
    ffn_sign_ok_W, ffn_sign_ok_A = 0, 0
    l3_324_in, l3_357_in = False, False

    def _argmax_info(diff: np.ndarray, gt_arr: np.ndarray, layer_i: int, unit_lbl: str) -> Dict[str, object]:
        ad = np.abs(diff)
        idx = tuple(int(v) for v in np.unravel_index(int(np.argmax(ad)), ad.shape))
        gv = float(gt_arr[idx])
        rv = float((gt_arr + diff)[idx])
        return {
            "max_abs": float(ad[idx]),
            "layer": int(layer_i),
            "unit": unit_lbl,
            "index": list(idx),
            "gt_val": gv,
            "rec_val": rv,
        }

    for l in range(L_LAYERS):
        ly_rec: Dict[str, object] = {"layer": int(l)}
        ly_blocks: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]] = {k: [] for k in all_block_names}

        Mt = [gt_ly[l]["O_full"][h * 32 : (h + 1) * 32].T @ gt_ly[l]["V2"][h * 32 : (h + 1) * 32] for h in range(H_L)]
        Mr = [layers[l]["O_full"][h * 32 : (h + 1) * 32].T @ layers[l]["V2"][h * 32 : (h + 1) * 32] for h in range(H_L)]
        used_h = set()
        for h in range(H_L):
            bj = max((j for j in range(H_L) if j not in used_h), key=lambda j: _cos(Mt[h], Mr[j]))
            used_h.add(bj)
            lbl = f"L{l}H{h}"
            sl_t = slice(h * 32, (h + 1) * 32)
            sl_r = slice(bj * 32, (bj + 1) * 32)

            Nt, Ct, St = _head_csn_from_factors(gt_ly[l]["Q2"][sl_t], gt_ly[l]["bq2"][sl_t], gt_ly[l]["K2"][sl_t])
            Nr, Cr, Sr = _head_csn_from_factors(layers[l]["Q2"][sl_r], layers[l]["bq2"][sl_r], layers[l]["K2"][sl_r])
            bCt, bSt = _bk_cs_nu(gt_ly[l]["Q2"][sl_t], gt_ly[l]["bq2"][sl_t], gt_ly[l]["bk2"][sl_t])
            bCr, bSr = _bk_cs_nu(layers[l]["Q2"][sl_r], layers[l]["bq2"][sl_r], layers[l]["bk2"][sl_r])

            head_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                "M_OV": (Mr[bj] - Mt[h], Mt[h]),
                "N_stat": (Nr - Nt, Nt),
            }
            for nu in range(B_ROT):
                head_map[f"C_{nu}"] = (Cr[nu] - Ct[nu], Ct[nu])
                head_map[f"S_{nu}"] = (Sr[nu] - St[nu], St[nu])
                head_map[f"bk_C{nu}"] = (bCr[nu] - bCt[nu], bCt[nu])
                head_map[f"bk_S{nu}"] = (bSr[nu] - bSt[nu], bSt[nu])
            for dl in (0, 1, 15, 50, 200):
                Mdt = _head_M_delta(Nt, Ct, St, dl, ang_gt)
                Mdr = _head_M_delta(Nr, Cr, Sr, dl, ang_gt)
                head_map[f"M_{dl}"] = (Mdr - Mdt, Mdt)
            for dl in (1, 15, 50, 200):
                bvt = _bk_vec(gt_ly[l]["Q2"][sl_t], gt_ly[l]["bq2"][sl_t], gt_ly[l]["bk2"][sl_t], dl, ang_gt)
                bvr = _bk_vec(layers[l]["Q2"][sl_r], layers[l]["bq2"][sl_r], layers[l]["bk2"][sl_r], dl, ang_gt)
                head_map[f"bk_{dl}"] = (bvr - bvt, bvt)

            h_entry: Dict[str, object] = {"name": lbl, "matched_rec_head": int(bj), "ov_cos": float(_cos(Mt[h], Mr[bj]))}
            for k, (df, gv) in head_map.items():
                entries[k].append((df, gv, l, lbl))
                ly_blocks[k].append((df, gv, lbl))
                h_entry[f"{k}_max_abs"] = float(np.max(np.abs(df)))
            per_head_linf.append(h_entry)

        # In-layer exact 1-to-1 greedy permutation alignment for all 512 FFN neurons (zero sign/scale adjustment)
        Wt, At, bt = gt_ly[l]["W2"], gt_ly[l]["A_full"], gt_ly[l]["b2"]
        Wr, Ar, br = layers[l]["W2"], layers[l]["A_full"], layers[l]["b2"]
        Au = At / np.linalg.norm(At, axis=1, keepdims=True)
        Wu = Wt / np.linalg.norm(Wt, axis=1, keepdims=True)
        Ae = Ar / np.maximum(np.linalg.norm(Ar, axis=1, keepdims=True), 1e-30)
        We = Wr / np.maximum(np.linalg.norm(Wr, axis=1, keepdims=True), 1e-30)
        ov = np.abs(Ae @ Au.T) * np.abs(We @ Wu.T)
        order_flat = np.argsort(-ov.ravel())
        used_r, used_t = set(), set()
        perm_r = np.empty(M_L, dtype=np.int64)
        c99 = 0
        for fi in order_flat:
            ri, ti = int(fi // M_L), int(fi % M_L)
            if ri in used_r or ti in used_t:
                continue
            used_r.add(ri)
            used_t.add(ti)
            perm_r[ti] = ri
            sc = float(ov[ri, ti])
            if sc >= 0.99:
                c99 += 1
            if float(np.dot(Wr[ri], Wt[ti])) > 0.0:
                ffn_sign_ok_W += 1
            if float(np.dot(Ar[ri], At[ti])) > 0.0:
                ffn_sign_ok_A += 1
            if l == 3 and ti == 324 and sc >= 0.95:
                l3_324_in = True
            if l == 3 and ti == 357 and sc >= 0.95:
                l3_357_in = True
            if len(used_t) == M_L:
                break
        ffn_u99_by_layer.append(int(c99))

        for k, df, gv, lbl in (
            ("W_eff", Wr[perm_r] - Wt, Wt, f"L{l}"),
            ("b_eff", br[perm_r] - bt, bt, f"L{l}"),
            ("A_eff", Ar[perm_r] - At, At, f"L{l}"),
            ("c_p", layers[l]["c_p"] - gt_ly[l]["c_p"], gt_ly[l]["c_p"], f"L{l}"),
        ):
            entries[k].append((df, gv, l, lbl))
            ly_blocks[k].append((df, gv, lbl))

        ly_rec["ffn_u99"] = int(c99)
        for k in all_block_names:
            best_ly = None
            for df, gv, lbl in ly_blocks[k]:
                info = _argmax_info(df, gv, l, lbl)
                if best_ly is None or info["max_abs"] > best_ly["max_abs"]:
                    best_ly = info
            ly_rec[k] = best_ly["max_abs"]
            ly_rec[f"{k}_argmax"] = {"unit": best_ly["unit"], "index": best_ly["index"]}
        per_layer_max.append(ly_rec)

    # Aggregate per-block global L_inf + secondary absolute error distribution (med / p95 / p99)
    per_block: Dict[str, Dict[str, object]] = {}
    for k in all_block_names:
        all_ad = np.concatenate([np.abs(df).ravel() for df, _, _, _ in entries[k]])
        all_gt = np.concatenate([np.abs(gv).ravel() for _, gv, _, _ in entries[k]])
        best = None
        for df, gv, l_i, lbl in entries[k]:
            info = _argmax_info(df, gv, l_i, lbl)
            if best is None or info["max_abs"] > best["max_abs"]:
                best = info
        rec_b: Dict[str, object] = {
            "max_abs": float(best["max_abs"]),
            "med_abs": float(np.median(all_ad)),
            "p95_abs": float(np.percentile(all_ad, 95)),
            "p99_abs": float(np.percentile(all_ad, 99)),
            "gt_max_abs": float(np.max(all_gt)),
            "n_entries": int(all_ad.size),
            "argmax": {
                "layer": best["layer"],
                "unit": best["unit"],
                "index": best["index"],
                "gt_val": best["gt_val"],
                "rec_val": best["rec_val"],
            },
        }
        if k in qk_row_blocks:
            qp_best, bq_best = None, None
            for df, gv, l_i, lbl in entries[k]:
                i_qp = _argmax_info(df[:P_CENT], gv[:P_CENT], l_i, lbl)
                i_bq = _argmax_info(df[P_CENT:], gv[P_CENT:], l_i, lbl)
                if qp_best is None or i_qp["max_abs"] > qp_best["max_abs"]:
                    qp_best = i_qp
                if bq_best is None or i_bq["max_abs"] > bq_best["max_abs"]:
                    bq_best = i_bq
            rec_b["max_abs_Qp_rows"] = float(qp_best["max_abs"])
            rec_b["argmax_Qp_unit"] = qp_best["unit"]
            rec_b["max_abs_bq_row"] = float(bq_best["max_abs"])
            rec_b["argmax_bq_unit"] = bq_best["unit"]
        per_block[k] = rec_b

    c_mean_rec = float(np.mean(layers[-1]["c_canon_full"]))
    c_mean_gt = float(gt["c_mean_sum"])
    c_mean_err = float(abs(c_mean_rec - c_mean_gt))
    per_block["c_mean_sum"] = {
        "max_abs": c_mean_err,
        "med_abs": c_mean_err,
        "p95_abs": c_mean_err,
        "p99_abs": c_mean_err,
        "gt_max_abs": float(abs(c_mean_gt)),
        "n_entries": 1,
        "argmax": {
            "layer": 5,
            "unit": "global_mean_sum",
            "index": [0],
            "gt_val": c_mean_gt,
            "rec_val": c_mean_rec,
        },
    }

    def _subset_global_max(keys: Sequence[str]) -> Dict[str, object]:
        best_k = max(keys, key=lambda kk: per_block[kk]["max_abs"])
        b = per_block[best_k]
        return {
            "max_abs": float(b["max_abs"]),
            "block": best_k,
            "argmax": b["argmax"],
            "blocks_included": list(keys),
        }

    elementary_all = [
        "M_OV", "N_stat", "C_0", "C_1", "C_2", "C_3", "S_0", "S_1", "S_2", "S_3",
        "bk_C0", "bk_C1", "bk_C2", "bk_C3", "bk_S0", "bk_S1", "bk_S2", "bk_S3",
        "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum",
    ]
    elementary_matrices_ffn = [
        "M_OV", "N_stat", "C_0", "C_1", "C_2", "C_3", "S_0", "S_1", "S_2", "S_3",
        "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum",
    ]
    operational_lag1 = ["M_OV", "M_0", "M_1", "bk_1", "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum"]
    operational_lag200 = [
        "M_OV", "M_0", "M_1", "M_15", "M_50", "M_200", "bk_1", "bk_15", "bk_50", "bk_200",
        "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum",
    ]
    ffn_ov_bias = ["M_OV", "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum"]

    return {
        "metric": "elementwise_max_abs_error_L_inf",
        "structure": {
            "head_exact_layers": int(head_exact_layers),
            "ffn_inlayer_1to1_u99": int(sum(ffn_u99_by_layer)),
            "ffn_inlayer_u99_by_layer": ffn_u99_by_layer,
            "ffn_sign_acc_W": float(ffn_sign_ok_W / float(M_TOT)),
            "ffn_sign_acc_A": float(ffn_sign_ok_A / float(M_TOT)),
            "l3_324_inlayer_095": bool(l3_324_in),
            "l3_357_inlayer_095": bool(l3_357_in),
        },
        "global_summary": {
            "global_max_all_elementary": _subset_global_max(elementary_all),
            "global_max_all_matrices_and_ffn": _subset_global_max(elementary_matrices_ffn),
            "global_max_operational_lag1": _subset_global_max(operational_lag1),
            "global_max_operational_lag200": _subset_global_max(operational_lag200),
            "global_max_ffn_ov_and_bias": _subset_global_max(ffn_ov_bias),
        },
        "three_tier_taxonomy": {
            "tier1_nondegenerate_core": _subset_global_max(
                ["M_OV", "W_eff", "A_eff", "b_eff", "c_p", "c_mean_sum", "C_0", "S_0", "C_1", "S_1", "bk_C0", "bk_S0", "bk_C1", "bk_S1"]
            ),
            "tier2_operational_quotient_lag200": _subset_global_max(
                ["M_0", "M_1", "M_15", "M_50", "M_200", "bk_1", "bk_15", "bk_50", "bk_200"]
            ),
            "tier3_ultraslow_elementary": _subset_global_max(
                ["N_stat", "C_2", "S_2", "C_3", "S_3", "bk_C2", "bk_S2", "bk_C3", "bk_S3"]
            ),
            "cancellation_ratio_bk_C3_over_bk_1": float(
                per_block["bk_C3"]["max_abs"] / max(per_block["bk_1"]["max_abs"], 1e-30)
            ),
            "cancellation_ratio_C3_over_M0": float(
                per_block["C_3"]["max_abs"] / max(per_block["M_0"]["max_abs"], 1e-30)
            ),
        },
        "per_block": per_block,
        "per_layer_max": per_layer_max,
        "per_head_linf": per_head_linf,
    }


def forward_canonical_prefln_np(
    layers: List[Dict[str, np.ndarray]],
    basis: np.ndarray,
    X_bnd: np.ndarray,
    *,
    dtype=np.float64,
    angles: Sequence[float] = ANGLES,
) -> np.ndarray:
    """Exact full-128-dim canonical forward (supports both FP64 and audited native np.float32)."""
    dt = np.dtype(dtype)
    U = basis.astype(dt)
    B, n, d = X_bnd.shape
    Bn = B * n
    H_full = X_bnd.astype(dt, copy=True)
    eps = dt.type(EPS_LN)
    inv_sr = dt.type(1.0) / np.sqrt(dt.type(R_HEAD), dtype=dt)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
    cos_sin = []
    if n > 1:
        pos = np.arange(n, dtype=dt)
        for th in angles:
            ang = pos * dt.type(th)
            cos_sin.append((np.cos(ang, dtype=dt)[None, None, :], np.sin(ang, dtype=dt)[None, None, :]))
    aud_32 = StrictDtypeAuditor(np.float32, enabled=(dt == np.float32))

    for ly in layers:
        Q2 = ly["Q2"].astype(dt)
        bq2 = ly["bq2"].astype(dt)
        K2 = ly["K2"].astype(dt)
        bk2 = ly["bk2"].astype(dt)
        V2 = ly["V2"].astype(dt)
        O_full = ly["O_full"].astype(dt)
        W2 = ly["W2"].astype(dt)
        b2 = ly["b2"].astype(dt)
        A_full = ly["A_full"].astype(dt)
        c_full = ly["c_canon_full"].astype(dt)

        if dt == np.float32:
            mu = aud_32.check(np.mean(H_full, axis=2, keepdims=True, dtype=dt), "eval_ln_mu")
            hc = aud_32.check(H_full - mu, "eval_ln_hc")
            var = aud_32.check(np.mean(hc * hc, axis=2, keepdims=True, dtype=dt), "eval_ln_var")
            Z2 = aud_32.check((hc / np.sqrt(var + eps, dtype=dt)).reshape(Bn, d) @ U, "eval_ln_Z2")
        else:
            S = (H_full.reshape(Bn, d) @ U).reshape(B, n, P_CENT)
            var = np.sum(S * S, axis=2, keepdims=True) / dt.type(d)
            Z2 = (S / np.sqrt(var + eps)).reshape(Bn, P_CENT)

        if n == 1:
            att = (Z2 @ V2.T) @ O_full
            if dt == np.float32:
                aud_32.check(att, "eval_attn_out")
        else:
            q = (Z2 @ Q2.T + bq2[None, :]).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3).copy()
            k = (Z2 @ K2.T + bk2[None, :]).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3).copy()
            v = (Z2 @ V2.T).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3)
            for nu, (co, si) in enumerate(cos_sin):
                qa, qb = q[:, :, :, nu].copy(), q[:, :, :, nu + B_ROT].copy()
                q[:, :, :, nu] = co * qa - si * qb
                q[:, :, :, nu + B_ROT] = si * qa + co * qb
                ka, kb = k[:, :, :, nu].copy(), k[:, :, :, nu + B_ROT].copy()
                k[:, :, :, nu] = co * ka - si * kb
                k[:, :, :, nu + B_ROT] = si * ka + co * kb
            scores = (q @ k.swapaxes(-1, -2)) * inv_sr
            if dt == np.float32:
                aud_32.check(scores, "eval_attn_scores")
            scores[:, :, mask] = dt.type(-np.inf)
            ex = np.exp(scores - np.max(scores, axis=3, keepdims=True), dtype=dt)
            P = ex / np.sum(ex, axis=3, keepdims=True, dtype=dt)
            att = (P @ v).transpose(0, 2, 1, 3).reshape(Bn, H_L * R_HEAD) @ O_full
            if dt == np.float32:
                aud_32.check(P, "eval_attn_P"); aud_32.check(att, "eval_attn_out")

        pre = Z2 @ W2.T + b2[None, :]
        if dt == np.float32:
            aud_32.check(pre, "eval_ffn_pre")
            inv_s2 = np.float32(1.0) / np.sqrt(np.float32(2.0), dtype=np.float32)
            act = aud_32.check(np.float32(0.5) * pre * (np.float32(1.0) + erff_fp32_audited(pre * inv_s2, aud_32)), "eval_ffn_act")
        else:
            act, _ = gelu_and_prime_fp64(pre)
        ffn = act @ A_full
        H_full = H_full + (ffn + att).reshape(B, n, d) + c_full[None, None, :]
        if dt == np.float32:
            aud_32.check(ffn, "eval_ffn_out"); aud_32.check(H_full, "eval_layer_out")
    return H_full


def _posthoc_logits(X6: np.ndarray, gt: Dict[str, object]) -> np.ndarray:
    x = X6.astype(np.float64)
    xc = x - np.mean(x, axis=-1, keepdims=True)
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    h_fln = (xc / np.sqrt(var + EPS_LN)) * gt["fn_g"] + gt["fn_b"]
    return h_fln @ gt["W_out"].T


def build_heldout_suite_p4(
    oracle: Pythia14MPreFLNFP32Oracle,
    E_in_f32: np.ndarray,
    *,
    eval_seed: int = 99999,
) -> List[Tuple[str, str, np.ndarray, np.ndarray]]:
    """Disjoint 18-case held-out X_0 -> X_6 suite covering all Phase-4 strict-L3 regimes (B=8 on n=512/1024)."""
    rng = np.random.default_rng(eval_seed)
    specs = [
        ("n1_random",     1,    8, 1.00, "random"),
        ("n2_random",     2,    8, 1.00, "random"),
        ("n16_random",    16,   4, 1.00, "random"),
        ("n64_random",    64,   2, 1.00, "random"),
        ("n128_random",   128,  2, 1.00, "random"),
        ("n256_random",   256,  4, 1.00, "random"),
        ("n512_long",     512,  8, 1.00, "random"),
        ("n1024_long",    1024, 8, 1.00, "random"),
        ("n16_mshift",    16,   4, 1.00, "mean_shift"),
        ("n128_mshift",   128,  2, 1.00, "mean_shift"),
        ("n16_nat025",    16,   4, 0.25, "random"),
        ("n16_sc005",     16,   4, 0.05, "random"),
        ("n16_sv002",     16,   4, 0.02, "random"),
        ("n1_realtok",    1,   32, 0.00, "realtok"),
        ("n16_realtok",   16,   4, 0.00, "realtok"),
        ("n64_realtok",   64,   2, 0.00, "realtok"),
        ("n128_realtok",  128,  2, 0.00, "realtok"),
        ("n256_realtok",  256,  1, 0.00, "realtok"),
    ]
    cases = []
    for name, n_len, B_sz, sc, mode in specs:
        if mode == "random":
            X = (rng.standard_normal((B_sz, n_len, D_FULL)) * sc).astype(np.float32)
        elif mode == "mean_shift":
            X = (rng.standard_normal((B_sz, n_len, D_FULL)) * sc + 3.0).astype(np.float32)
        else:
            ids = rng.integers(0, len(E_in_f32), size=(B_sz, n_len))
            X = E_in_f32[ids].copy()
        Y = oracle.forward_batch(X).astype(np.float64)
        cases.append((name, mode, X, Y))
    return cases


def evaluate_heldout_prefln(
    layers: List[Dict[str, np.ndarray]],
    gt: Dict[str, object],
    cases: List[Tuple[str, str, np.ndarray, np.ndarray]],
    *,
    also_fp32_native: bool = True,
    also_b13_floor: bool = False,
) -> Dict[str, Dict[str, float]]:
    basis = gt["basis"]
    ang_gt = gt.get("angles", ANGLES)
    out: Dict[str, Dict[str, float]] = {}
    for name, mode, X, Y in cases:
        Yp64 = forward_canonical_prefln_np(layers, basis, X, dtype=np.float64, angles=ang_gt)
        rel64 = float(np.linalg.norm(Yp64 - Y) / max(float(np.linalg.norm(Y)), 1e-30))
        cos64 = _cos(Yp64, Y)
        max64 = float(np.max(np.abs(Yp64 - Y)))
        rec: Dict[str, float] = {"rel_L2_fp64": rel64, "cos_fp64": cos64, "max_abs_fp64": max64}
        if also_fp32_native:
            Yp32 = forward_canonical_prefln_np(layers, basis, X, dtype=np.float32, angles=ang_gt).astype(np.float64)
            rec["rel_L2_fp32_native"] = float(np.linalg.norm(Yp32 - Y) / max(float(np.linalg.norm(Y)), 1e-30))
            rec["cos_fp32_native"] = _cos(Yp32, Y)
            rec["max_abs_fp32_native"] = float(np.max(np.abs(Yp32 - Y)))
        if also_b13_floor:
            Ygt32 = forward_canonical_prefln_np(gt["layers"], basis, X, dtype=np.float32, angles=ang_gt).astype(np.float64)
            b13 = float(np.linalg.norm(Ygt32 - Y) / max(float(np.linalg.norm(Y)), 1e-30))
            rec["b13_floor_fp32"] = b13
            rec["ratio_to_b13"] = float(rec.get("rel_L2_fp32_native", rel64) / max(b13, 1e-30))
        if mode == "realtok":
            Lt = _posthoc_logits(Y, gt)
            Lp = _posthoc_logits(Yp64, gt)
            t1 = np.argmax(Lt, axis=-1)
            rec["posthoc_top1_fp64"] = float(np.mean(np.argmax(Lp, axis=-1) == t1))
            top5 = np.argpartition(Lp, -5, axis=-1)[..., -5:]
            rec["posthoc_top5_fp64"] = float(np.mean(np.any(top5 == t1[..., None], axis=-1)))
            if also_fp32_native:
                Lp32 = _posthoc_logits(Yp32, gt)
                rec["posthoc_top1_fp32"] = float(np.mean(np.argmax(Lp32, axis=-1) == t1))
                top5_32 = np.argpartition(Lp32, -5, axis=-1)[..., -5:]
                rec["posthoc_top5_fp32"] = float(np.mean(np.any(top5_32 == t1[..., None], axis=-1)))
        out[name] = rec
    return out
