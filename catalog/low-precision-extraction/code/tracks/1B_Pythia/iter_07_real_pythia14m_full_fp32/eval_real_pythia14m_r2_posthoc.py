"""Strictly Post-Hoc Ground-Truth Evaluation Module for Phase-3 Milestone R2
(`iter_07_real_pythia14m_full_fp32`).

ZERO-LEAKAGE CONTRACT:
  - This module is NEVER imported by any recovery module (`stage0..stage4`, `suite_d_r2_contrasts`).
  - It is loaded ONLY inside `run_iter07_real_pythia14m_full.py` AFTER all black-box recovery
    stages have finished and frozen their recovered canonical parameters.
  - Enforced by automated static AST GT-isolation audit in `test_iter07_audit.py`.

Pure-NumPy IEEE-754 FP64 arithmetic (zero SciPy).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from stage0_outer_logits_fp32 import helmert_basis_fp64
from stage3_streaming_parallel_order_fp32 import forward_assembled_canonical_logits
from target_real_pythia14m_fp32 import RealPythia14MFP32Oracle

ANGLES = (1.0, 0.1, 0.01, 0.001)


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
            # Losslessly mirror online FP32 model weight conversion (F16 -> FP32 -> FP64 for post-hoc eval)
            out[k] = raw.astype(np.float32).astype(np.float64)
    return out


def load_real_pythia14m_canonical_gt(weights_dir: Path) -> Dict[str, object]:
    """Load exact canonical centered 6-layer GT representation of real EleutherAI/pythia-14m."""
    w = _read_safetensors_fp64(weights_dir / "model.safetensors")
    d, p, L, H_l, r, B_rot, m_l = 128, 127, 6, 4, 32, 4, 512
    basis = helmert_basis_fp64(d)
    inv_sr = 1.0 / math.sqrt(r)

    W_out = w["embed_out.weight"]
    g_f = w["gpt_neox.final_layer_norm.weight"]
    b_f = w["gpt_neox.final_layer_norm.bias"]
    A_out_gt = (W_out * g_f[None, :]) @ basis
    b_eff_gt = W_out @ b_f
    E_in_f32 = w["gpt_neox.embed_in.weight"].astype(np.float32)

    layers_gt: List[Dict[str, np.ndarray]] = []
    heads_gt: List[Dict[str, object]] = []
    W_all_list, b_all_list, A_all_list = [], [], []
    c_tot_gt = np.zeros(p, dtype=np.float64)

    for l_idx in range(L):
        pfx = f"gpt_neox.layers.{l_idx}"
        ga = w[f"{pfx}.input_layernorm.weight"]
        ba = w[f"{pfx}.input_layernorm.bias"]
        gm = w[f"{pfx}.post_attention_layernorm.weight"]
        bm = w[f"{pfx}.post_attention_layernorm.bias"]

        Wqkv = w[f"{pfx}.attention.query_key_value.weight"].reshape(H_l, 3 * r, d)
        bqkv = w[f"{pfx}.attention.query_key_value.bias"].reshape(H_l, 3 * r)
        Wo = w[f"{pfx}.attention.dense.weight"]
        bo = w[f"{pfx}.attention.dense.bias"]

        W1 = w[f"{pfx}.mlp.dense_h_to_4h.weight"]
        b1 = w[f"{pfx}.mlp.dense_h_to_4h.bias"]
        W2 = w[f"{pfx}.mlp.dense_4h_to_h.weight"]
        b2 = w[f"{pfx}.mlp.dense_4h_to_h.bias"]

        Q2 = np.empty((H_l * r, p), dtype=np.float64)
        bq2 = np.empty(H_l * r, dtype=np.float64)
        K2 = np.empty((H_l * r, p), dtype=np.float64)
        bk2 = np.empty(H_l * r, dtype=np.float64)
        V2 = np.empty((H_l * r, p), dtype=np.float64)
        O2 = np.empty((H_l * r, p), dtype=np.float64)
        c_att_full = bo.copy()

        for h in range(H_l):
            sl = slice(h * r, (h + 1) * r)
            Wq = Wqkv[h, :r, :]
            Wk = Wqkv[h, r : 2 * r, :]
            Wv = Wqkv[h, 2 * r : 3 * r, :]
            bq_h = bqkv[h, :r] + Wq @ ba
            bk_h = bqkv[h, r : 2 * r] + Wk @ ba
            bv_h = bqkv[h, 2 * r : 3 * r] + Wv @ ba
            Wo_h = Wo[:, sl]  # (d, r)
            c_att_full += Wo_h @ bv_h

            Q_p = (Wq * ga[None, :]) @ basis
            K_p = (Wk * ga[None, :]) @ basis
            V_p = (Wv * ga[None, :]) @ basis
            O_p = Wo_h.T @ basis  # (r, p), so O_p.T @ V_p = U^T Wo_h Wv diag(ga) U
            Q2[sl], bq2[sl], K2[sl], bk2[sl], V2[sl], O2[sl] = Q_p, bq_h, K_p, bk_h, V_p, O_p

            Qa = np.column_stack([Q_p, bq_h])
            C_rot = [inv_sr * (np.outer(Qa[nu], K_p[nu]) + np.outer(Qa[nu + B_rot], K_p[nu + B_rot])) for nu in range(B_rot)]
            S_rot = [inv_sr * (np.outer(Qa[nu], K_p[nu + B_rot]) - np.outer(Qa[nu + B_rot], K_p[nu])) for nu in range(B_rot)]
            N_stat = inv_sr * (Qa[2 * B_rot :].T @ K_p[2 * B_rot :])
            heads_gt.append({
                "layer": l_idx, "head_in_layer": h, "global_idx": l_idx * H_l + h,
                "M_ov_p": O_p.T @ V_p,
                "Q_p": Q_p, "bq": bq_h, "K_p": K_p, "bk": bk_h,
                "N_stat": N_stat, "C_rot": C_rot, "S_rot": S_rot,
            })

        W_p = (W1 * gm[None, :]) @ basis
        b_eff_m = b1 + W1 @ bm
        A_p = W2.T @ basis  # (512, 127)
        c_p = (c_att_full + b2) @ basis
        c_tot_gt += c_p

        W_all_list.append(W_p)
        b_all_list.append(b_eff_m)
        A_all_list.append(A_p)
        layers_gt.append({
            "Q2": Q2, "bq2": bq2, "K2": K2, "bk2": bk2, "V2": V2, "O2": O2,
            "W2": W_p, "b2": b_eff_m, "A2": A_p, "c_p": c_p,
        })

    return {
        "basis": basis,
        "A_out": A_out_gt,
        "b_eff": b_eff_gt,
        "E_in_f32": E_in_f32,
        "layers": layers_gt,
        "heads": heads_gt,
        "W_all": np.vstack(W_all_list),
        "b_all": np.concatenate(b_all_list),
        "A_p_all": np.vstack(A_all_list),
        "c_tot_p": c_tot_gt,
    }


def _head_M_delta(N: np.ndarray, C: List[np.ndarray], S: List[np.ndarray], delta: int) -> np.ndarray:
    return N + sum(math.cos(delta * th) * C[nu] + math.sin(delta * th) * S[nu] for nu, th in enumerate(ANGLES))


def _head_csn_from_factors(Q: np.ndarray, bq: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    inv_sr = 1.0 / math.sqrt(32.0)
    Qa = np.column_stack([Q, bq])
    C = [inv_sr * (np.outer(Qa[nu], K[nu]) + np.outer(Qa[nu + 4], K[nu + 4])) for nu in range(4)]
    S = [inv_sr * (np.outer(Qa[nu], K[nu + 4]) - np.outer(Qa[nu + 4], K[nu])) for nu in range(4)]
    N = inv_sr * (Qa[8:].T @ K[8:])
    return N, C, S


def _bk_vec(Q: np.ndarray, bq: np.ndarray, bk: np.ndarray, delta: int) -> np.ndarray:
    inv_sr = 1.0 / math.sqrt(32.0)
    Qa = np.column_stack([Q[:8], bq[:8]])
    out = np.zeros(128, dtype=np.float64)
    for nu, th in enumerate(ANGLES):
        c, s = math.cos(delta * th) - 1.0, math.sin(delta * th)
        v0 = c * bk[nu] + s * bk[nu + 4]
        v1 = -s * bk[nu] + c * bk[nu + 4]
        out += inv_sr * (Qa[nu] * v0 + Qa[nu + 4] * v1)
    return out


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b) / max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-30))


def match_heads_to_gt(M_stack: np.ndarray, gt_heads: List[Dict[str, object]]) -> Dict[int, int]:
    H = len(gt_heads)
    cos_m = np.array([[_cos(gt_heads[i]["M_ov_p"], M_stack[j]) for j in range(H)] for i in range(H)])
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


def evaluate_stage1_heads(
    M_stack: np.ndarray, Q_p: np.ndarray, bq: np.ndarray, K_p: np.ndarray, bk: np.ndarray, gt: Dict[str, object]
) -> Dict[str, object]:
    gt_heads = gt["heads"]
    gt_to_rec = match_heads_to_gt(M_stack, gt_heads)
    per_head = []
    for i, hg in enumerate(gt_heads):
        j = gt_to_rec[i]
        ov_cos = _cos(hg["M_ov_p"], M_stack[j])
        ov_rel = float(np.linalg.norm(M_stack[j] - hg["M_ov_p"]) / np.linalg.norm(hg["M_ov_p"]))
        Nr, Cr, Sr = _head_csn_from_factors(Q_p[j], bq[j], K_p[j])
        M0t, M1t, M15t, M50t, M200t = [_head_M_delta(hg["N_stat"], hg["C_rot"], hg["S_rot"], dl) for dl in (0, 1, 15, 50, 200)]
        M0r, M1r, M15r, M50r, M200r = [_head_M_delta(Nr, Cr, Sr, dl) for dl in (0, 1, 15, 50, 200)]
        bk1_c = _cos(_bk_vec(hg["Q_p"], hg["bq"], hg["bk"], 1), _bk_vec(Q_p[j], bq[j], bk[j], 1))
        bk50_t = _bk_vec(hg["Q_p"], hg["bq"], hg["bk"], 50)
        bk50_r = _bk_vec(Q_p[j], bq[j], bk[j], 50)
        bk50_c = _cos(bk50_t, bk50_r)
        bk50_e = float(np.linalg.norm(bk50_r - bk50_t) / max(float(np.linalg.norm(bk50_t)), 1e-12))
        per_head.append({
            "name": f"L{hg['layer']}H{hg['head_in_layer']}",
            "ov_cos": ov_cos, "ov_rel": ov_rel,
            "m1_cos": _cos(M1r, M1t),
            "m1_rel": float(np.linalg.norm(M1r - M1t) / np.linalg.norm(M1t)),
            "m0_rel": float(np.linalg.norm(M0r - M0t) / np.linalg.norm(M0t)),
            "m15_rel": float(np.linalg.norm(M15r - M15t) / np.linalg.norm(M15t)),
            "m50_rel": float(np.linalg.norm(M50r - M50t) / np.linalg.norm(M50t)),
            "m200_rel": float(np.linalg.norm(M200r - M200t) / np.linalg.norm(M200t)),
            "f0_cos": _cos(np.r_[hg["C_rot"][0].ravel(), hg["S_rot"][0].ravel()], np.r_[Cr[0].ravel(), Sr[0].ravel()]),
            "f1_cos": _cos(np.r_[hg["C_rot"][1].ravel(), hg["S_rot"][1].ravel()], np.r_[Cr[1].ravel(), Sr[1].ravel()]),
            "s2_cos": _cos(hg["S_rot"][2], Sr[2]),
            "s3_cos": _cos(hg["S_rot"][3], Sr[3]),
            "f3_cos": _cos(np.r_[hg["C_rot"][3].ravel(), hg["S_rot"][3].ravel()], np.r_[Cr[3].ravel(), Sr[3].ravel()]),
            "bk1_cos": bk1_c, "bk50_cos": bk50_c, "bk50_err": bk50_e,
        })
    return {
        "n_ov_matched_signed": int(sum(1 for h in per_head if h["ov_cos"] > 0.99)),
        "ov_rel_med": float(np.median([h["ov_rel"] for h in per_head])),
        "ov_rel_max": float(max(h["ov_rel"] for h in per_head)),
        "m1_cos_med": float(np.median([h["m1_cos"] for h in per_head])),
        "m1_rel_med": float(np.median([h["m1_rel"] for h in per_head])),
        "m0_rel_med": float(np.median([h["m0_rel"] for h in per_head])),
        "m15_rel_med": float(np.median([h["m15_rel"] for h in per_head])),
        "m50_rel_med": float(np.median([h["m50_rel"] for h in per_head])),
        "m200_rel_med": float(np.median([h["m200_rel"] for h in per_head])),
        "f0_cos_med": float(np.median([h["f0_cos"] for h in per_head])),
        "f1_cos_med": float(np.median([h["f1_cos"] for h in per_head])),
        "s2_cos_med": float(np.median([h["s2_cos"] for h in per_head])),
        "s2_gt_050": int(sum(1 for h in per_head if h["s2_cos"] > 0.50)),
        "s3_cos_med": float(np.median([h["s3_cos"] for h in per_head])),
        "s3_gt_050": int(sum(1 for h in per_head if h["s3_cos"] > 0.50)),
        "s3_cos_max": float(max(h["s3_cos"] for h in per_head)),
        "bk50_cos_med": float(np.median([h["bk50_cos"] for h in per_head])),
        "bk50_err_med": float(np.median([h["bk50_err"] for h in per_head])),
        "l0h3_m1_cos": float(per_head[3]["m1_cos"]),
        "per_head": per_head,
    }


def evaluate_stage2_ffn_full127(
    W_rec: np.ndarray, b_rec: np.ndarray, A_rec: np.ndarray, c_tot_rec: np.ndarray, gt: Dict[str, object]
) -> Dict[str, object]:
    Wt, At, bt = gt["W_all"], gt["A_p_all"], gt["b_all"]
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
    u85 = set(bj[bc >= 0.85].tolist())
    m90 = bc >= 0.90
    a_rel = np.linalg.norm(A_rec[m90] - At[bj[m90]], axis=1) / np.linalg.norm(At[bj[m90]], axis=1)
    w_rel = np.linalg.norm(W_rec[m90] - Wt[bj[m90]], axis=1) / np.linalg.norm(Wt[bj[m90]], axis=1)
    b_abs = np.abs(b_rec[m90] - bt[bj[m90]])
    a_sgn = float(np.mean(np.sum(A_rec[m90] * At[bj[m90]], axis=1) > 0.0))
    w_sgn = float(np.mean(np.sum(W_rec[m90] * Wt[bj[m90]], axis=1) > 0.0))

    gt_str = np.linalg.norm(At, axis=1) * np.linalg.norm(Wt, axis=1)
    e_tot = float(np.sum(gt_str * gt_str))
    e90 = float(np.sum(gt_str[list(u90)] ** 2)) / e_tot
    e85 = float(np.sum(gt_str[list(u85)] ** 2)) / e_tot

    order_dec = np.argsort(-gt_str)
    dec_rank = np.empty(m, dtype=np.int64)
    dec_rank[order_dec] = np.arange(m)
    dec_u90 = {}
    for dec in range(10):
        lo, hi = (dec * m) // 10, ((dec + 1) * m) // 10
        idx_d = set(order_dec[lo:hi].tolist())
        dec_u90[f"D{dec+1}"] = float(len(idx_d & u90) / max(len(idx_d), 1))

    return {
        "unique_at_099": len(u99),
        "unique_at_095": len(u95),
        "unique_at_090": len(u90),
        "unique_at_085": len(u85),
        "energy_at_090": e90,
        "energy_at_085": e85,
        "layers_at_095": [sum(1 for x in u95 if x // 512 == l) for l in range(6)],
        "layers_at_090": [sum(1 for x in u90 if x // 512 == l) for l in range(6)],
        "sign_acc_A_at_090": a_sgn,
        "sign_acc_W_at_090": w_sgn,
        "A_rel_med_at_090": float(np.median(a_rel)),
        "W_rel_med_at_090": float(np.median(w_rel)),
        "b_abs_med_at_090": float(np.median(b_abs)),
        "c_tot_rel_err": float(np.linalg.norm(c_tot_rec - gt["c_tot_p"]) / np.linalg.norm(gt["c_tot_p"])),
        "decile_recall_090": dec_u90,
    }


def evaluate_stage3_ordering(
    head_layers: np.ndarray, unit_layers: np.ndarray, raw_assign: np.ndarray,
    M_stack: np.ndarray, W_ffn: np.ndarray, A_p: np.ndarray, gt: Dict[str, object],
) -> Dict[str, object]:
    gt_heads = gt["heads"]
    gt_h2r = match_heads_to_gt(M_stack, gt_heads)
    H = len(gt_heads)
    h_exact = sum(1 for i in range(H) if int(head_layers[gt_h2r[i]]) == int(gt_heads[i]["layer"]))
    h_w1 = sum(1 for i in range(H) if abs(int(head_layers[gt_h2r[i]]) - int(gt_heads[i]["layer"])) <= 1)

    Wt, At = gt["W_all"], gt["A_p_all"]
    m = len(Wt)
    Au = At / np.linalg.norm(At, axis=1, keepdims=True)
    Wu = Wt / np.linalg.norm(Wt, axis=1, keepdims=True)
    Ae = A_p / np.maximum(np.linalg.norm(A_p, axis=1, keepdims=True), 1e-30)
    We = W_ffn / np.maximum(np.linalg.norm(W_ffn, axis=1, keepdims=True), 1e-30)
    ov = np.abs(Ae @ Au.T) * np.abs(We @ Wu.T)
    bj = np.argmax(ov, axis=1)
    bc = ov[np.arange(m), bj]
    matched = bc >= 0.90
    true_ly = bj // 512

    gt_str = np.linalg.norm(At, axis=1) * np.linalg.norm(Wt, axis=1)
    order_dec = np.argsort(-gt_str)
    dec_rank = np.empty(m, dtype=np.int64)
    dec_rank[order_dec] = np.arange(m)
    dec_acc = {}
    for dec in range(10):
        lo, hi = (dec * m) // 10, ((dec + 1) * m) // 10
        mk = matched & (dec_rank[bj] >= lo) & (dec_rank[bj] < hi)
        dec_acc[f"D{dec+1}"] = float(np.mean(unit_layers[mk] == true_ly[mk])) if np.any(mk) else 0.0

    return {
        "head_exact": int(h_exact),
        "head_within_1": int(h_w1),
        "ffn_matched_090": int(np.sum(matched)),
        "ffn_raw_exact_acc": float(np.mean(raw_assign[matched] == true_ly[matched])),
        "ffn_balanced_exact_acc": float(np.mean(unit_layers[matched] == true_ly[matched])),
        "ffn_balanced_within_1_acc": float(np.mean(np.abs(unit_layers[matched] - true_ly[matched]) <= 1)),
        "ffn_decile_exact_acc": dec_acc,
    }


def evaluate_assembled_params(layers: List[Dict[str, np.ndarray]], gt: Dict[str, object]) -> Dict[str, object]:
    """Evaluate gauge-aligned internal parameters of an assembled/polished 6-layer model."""
    gt_ly = gt["layers"]
    c_errs = [float(np.linalg.norm(layers[l]["c_p"] - gt_ly[l]["c_p"]) / np.linalg.norm(gt_ly[l]["c_p"])) for l in range(6)]
    ov_e, m1_e, m50_e, s3_c, bk50_c = [], [], [], [], []
    for l in range(6):
        Mt = [gt_ly[l]["O2"][h*32:(h+1)*32].T @ gt_ly[l]["V2"][h*32:(h+1)*32] for h in range(4)]
        Mr = [layers[l]["O2"][h*32:(h+1)*32].T @ layers[l]["V2"][h*32:(h+1)*32] for h in range(4)]
        used = set()
        for h in range(4):
            bj = max((j for j in range(4) if j not in used), key=lambda j: _cos(Mt[h], Mr[j]))
            used.add(bj)
            ov_e.append(float(np.linalg.norm(Mr[bj] - Mt[h]) / np.linalg.norm(Mt[h])))
            Nt, Ct, St = _head_csn_from_factors(gt_ly[l]["Q2"][h*32:(h+1)*32], gt_ly[l]["bq2"][h*32:(h+1)*32], gt_ly[l]["K2"][h*32:(h+1)*32])
            Nr, Cr, Sr = _head_csn_from_factors(layers[l]["Q2"][bj*32:(bj+1)*32], layers[l]["bq2"][bj*32:(bj+1)*32], layers[l]["K2"][bj*32:(bj+1)*32])
            m1_e.append(float(np.linalg.norm(_head_M_delta(Nr, Cr, Sr, 1) - _head_M_delta(Nt, Ct, St, 1)) / np.linalg.norm(_head_M_delta(Nt, Ct, St, 1))))
            m50_e.append(float(np.linalg.norm(_head_M_delta(Nr, Cr, Sr, 50) - _head_M_delta(Nt, Ct, St, 50)) / np.linalg.norm(_head_M_delta(Nt, Ct, St, 50))))
            s3_c.append(_cos(Sr[3], St[3]))
            bk50_c.append(_cos(
                _bk_vec(gt_ly[l]["Q2"][h*32:(h+1)*32], gt_ly[l]["bq2"][h*32:(h+1)*32], gt_ly[l]["bk2"][h*32:(h+1)*32], 50),
                _bk_vec(layers[l]["Q2"][bj*32:(bj+1)*32], layers[l]["bq2"][bj*32:(bj+1)*32], layers[l]["bk2"][bj*32:(bj+1)*32], 50),
            ))
    u95, u90, w_e, a_e = 0, 0, [], []
    for l in range(6):
        Wt, At = gt_ly[l]["W2"], gt_ly[l]["A2"]
        Wr, Ar = layers[l]["W2"], layers[l]["A2"]
        Au = At / np.linalg.norm(At, axis=1, keepdims=True)
        Wu = Wt / np.linalg.norm(Wt, axis=1, keepdims=True)
        Ae = Ar / np.maximum(np.linalg.norm(Ar, axis=1, keepdims=True), 1e-30)
        We = Wr / np.maximum(np.linalg.norm(Wr, axis=1, keepdims=True), 1e-30)
        ov = np.abs(Ae @ Au.T) * np.abs(We @ Wu.T)
        bj = np.argmax(ov, axis=1); bc = ov[np.arange(512), bj]
        u95 += len(set(bj[bc >= 0.95].tolist()))
        u90 += len(set(bj[bc >= 0.90].tolist()))
        mk = bc >= 0.90
        if np.any(mk):
            w_e.extend((np.linalg.norm(Wr[mk] - Wt[bj[mk]], axis=1) / np.linalg.norm(Wt[bj[mk]], axis=1)).tolist())
            a_e.extend((np.linalg.norm(Ar[mk] - At[bj[mk]], axis=1) / np.linalg.norm(At[bj[mk]], axis=1)).tolist())
    return {
        "ov_rel_med": float(np.median(ov_e)),
        "m1_rel_med": float(np.median(m1_e)),
        "m50_rel_med": float(np.median(m50_e)),
        "s3_cos_med": float(np.median(s3_c)),
        "bk50_cos_med": float(np.median(bk50_c)),
        "ffn_inlayer_u95": int(u95),
        "ffn_inlayer_u90": int(u90),
        "W_rel_med": float(np.median(w_e)) if w_e else 1.0,
        "A_rel_med": float(np.median(a_e)) if a_e else 1.0,
        "c_l_rel_errs": c_errs,
    }


def build_heldout_suite(
    oracle: RealPythia14MFP32Oracle,
    E_in_f32: np.ndarray,
    *,
    eval_seed: int = 99999,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Disjoint held-out 50,304-dim Raw Logits suite covering continuous & real-token regimes."""
    rng = np.random.default_rng(eval_seed)
    cases: List[Tuple[str, np.ndarray, np.ndarray]] = []
    specs = [
        ("n1_random",    1,   8, 1.00, "random"),
        ("n2_random",    2,   8, 1.00, "random"),
        ("n5_random",    5,   6, 1.00, "random"),
        ("n16_random",   16,  4, 1.00, "random"),
        ("n32_random",   32,  4, 1.00, "random"),
        ("n128_random",  128, 2, 1.00, "random"),
        ("n256_random",  256, 1, 1.00, "random"),
        ("n16_mshift",   16,  4, 1.00, "mean_shift"),
        ("n16_nat025",   16,  4, 0.25, "random"),
        ("n16_sv002",    16,  4, 0.02, "random"),
        ("n16_realtok",  16,  4, 0.00, "realtok"),
        ("n128_realtok", 128, 2, 0.00, "realtok"),
    ]
    for name, n_len, B, sc, mode in specs:
        if mode == "random":
            X = (rng.standard_normal((B, n_len, 128)) * sc).astype(np.float32)
        elif mode == "mean_shift":
            X = (rng.standard_normal((B, n_len, 128)) * sc + 3.0).astype(np.float32)
        else:
            ids = rng.integers(0, len(E_in_f32), size=(B, n_len))
            X = E_in_f32[ids].copy()
        Y = oracle.forward_batch(X).astype(np.float64)
        cases.append((name, X, Y))
    return cases


def evaluate_heldout_logits(
    layers: List[Dict[str, np.ndarray]],
    A_hat: np.ndarray,
    b_hat: np.ndarray,
    basis: np.ndarray,
    cases: List[Tuple[str, np.ndarray, np.ndarray]],
    *,
    also_fp32_rec: bool = True,
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    ly32 = [{k: v.astype(np.float32).astype(np.float64) for k, v in ld.items()} for ld in layers] if also_fp32_rec else None
    A32 = A_hat.astype(np.float32).astype(np.float64) if also_fp32_rec else None
    b32 = b_hat.astype(np.float32).astype(np.float64) if also_fp32_rec else None

    for name, X, Y in cases:
        Yp = forward_assembled_canonical_logits(layers, A_hat, b_hat, basis, X, ANGLES)
        rel = float(np.linalg.norm(Yp - Y) / max(float(np.linalg.norm(Y)), 1e-30))
        cos = _cos(Yp, Y)
        max_abs = float(np.max(np.abs(Yp - Y)))
        t1_t = np.argmax(Y, axis=-1)
        t1_acc = float(np.mean(np.argmax(Yp, axis=-1) == t1_t))
        top5_p = np.argpartition(Yp, -5, axis=-1)[..., -5:]
        t5_acc = float(np.mean(np.any(top5_p == t1_t[..., None], axis=-1)))
        rec = {"rel_L2_fp64": rel, "cos_fp64": cos, "max_abs_fp64": max_abs, "top1_acc": t1_acc, "top5_acc": t5_acc}
        if also_fp32_rec:
            Yp32 = forward_assembled_canonical_logits(ly32, A32, b32, basis, X, ANGLES)
            rec["rel_L2_fp32_rec"] = float(np.linalg.norm(Yp32 - Y) / max(float(np.linalg.norm(Y)), 1e-30))
            rec["top1_acc_fp32_rec"] = float(np.mean(np.argmax(Yp32, axis=-1) == t1_t))
        out[name] = rec
    return out


def evaluate_suite_d2_as_lift(d2_data: Dict[str, np.ndarray], gt: Dict[str, object]) -> Dict[str, object]:
    """Post-hoc comparison of dc=26 collinear A_S lift vs Full-Rank 101d T_out streaming A_S lift."""
    S_bas = d2_data["S_bas"]
    W_cl = d2_data["W_clean_127"]
    A_cl_pre = d2_data["A_clean_pre"]
    aS_101d = d2_data["aS_101d"]
    aS_dc26 = d2_data["aS_dc26"]

    Wt, At = gt["W_all"], gt["A_p_all"]
    Au = At / np.linalg.norm(At, axis=1, keepdims=True)
    Wu = Wt / np.linalg.norm(Wt, axis=1, keepdims=True)
    Ae = A_cl_pre / np.maximum(np.linalg.norm(A_cl_pre, axis=1, keepdims=True), 1e-30)
    We = W_cl / np.maximum(np.linalg.norm(W_cl, axis=1, keepdims=True), 1e-30)
    ov = np.abs(Ae @ Au.T) * np.abs(We @ Wu.T)
    bj = np.argmax(ov, axis=1); bc = ov[np.arange(len(W_cl)), bj]
    mk = bc >= 0.90
    aS_gt = At[bj[mk]] @ S_bas
    # Align sign with GT a_T
    sgn = np.where(np.sum(A_cl_pre[mk] * At[bj[mk]], axis=1) >= 0.0, 1.0, -1.0)[:, None]
    e_101 = np.linalg.norm(sgn * aS_101d[mk] - aS_gt, axis=1) / np.linalg.norm(aS_gt, axis=1)
    e_26 = np.linalg.norm(sgn * aS_dc26[mk] - aS_gt, axis=1) / np.linalg.norm(aS_gt, axis=1)
    ly = bj[mk] // 512
    return {
        "n_evaluated": int(np.sum(mk)),
        "dc26_aS_rel_med": float(np.median(e_26)),
        "full101d_aS_rel_med": float(np.median(e_101)),
        "improvement_ratio": float(np.median(e_26) / max(float(np.median(e_101)), 1e-12)),
        "dc26_by_layer": [float(np.median(e_26[ly == l])) for l in range(6)],
        "full101d_by_layer": [float(np.median(e_101[ly == l])) for l in range(6)],
    }
