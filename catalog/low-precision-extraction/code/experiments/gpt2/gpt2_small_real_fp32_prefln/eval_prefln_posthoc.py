"""Strictly Isolated Post-Hoc Ground-Truth Evaluator for Phase-3 `iter_05` Real Pretrained `openai-community/gpt2` Pre-`ln_f`.

CRITICAL ZERO-LEAKAGE BOUNDARY:
  - NEVER imported by any recovery solver (`stage0`, `stage1`, `stage2`, `stage3`, `suite_d`) or by `test_compliance_audit.py`.
  - Only imported and invoked AFTER the online oracle is deleted (`del ord_data, pf, ora; gc.collect()`) and all recovery arrays are frozen.
  - 100% Pure-NumPy (ZERO SciPy, streaming `.safetensors` reader).
  - PRIMARY PARAMETER RECOVERY ERROR METRIC: Strict element-wise max absolute error `max_k |theta_hat_k - theta_k|` (`L_inf`)
    on canonical gauge-invariant parameters, strictly signed direct subtraction (ZERO post-hoc GT sign flips, ZERO relative Frobenius/L2!).
  - Cosine similarity is retained STRICTLY for 1-to-1 matching / detection criteria & strict-gated DOF counting.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

from linalg_pure import hungarian_maximize_pure, tanh_gelu_and_prime
from target_real_gpt2_prefln_fp32 import DEFAULT_GPT2_CACHE_DIR


class SafetensorsStreamReader:
    """Memory-slim streaming reader for official `model.safetensors` (loads only one tensor at a time)."""

    def __init__(self, cache_dir: Path = DEFAULT_GPT2_CACHE_DIR):
        self.path = Path(cache_dir) / "model.safetensors"
        self._f = None
        self._hdr: Dict[str, dict] = {}
        self._d0 = 0

    def __enter__(self) -> "SafetensorsStreamReader":
        self._f = self.path.open("rb")
        hlen = struct.unpack("<Q", self._f.read(8))[0]
        self._hdr = json.loads(self._f.read(hlen).decode("utf-8"))
        self._d0 = 8 + hlen
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None

    def read_f64(self, name: str) -> np.ndarray:
        assert self._f is not None
        meta = self._hdr[name]
        o0, o1 = meta["data_offsets"]
        self._f.seek(self._d0 + o0)
        arr32 = np.frombuffer(self._f.read(o1 - o0), dtype=np.float32).reshape(tuple(meta["shape"]))
        return arr32.astype(np.float64, copy=True)


def _mat_linf_stats(H_hat: np.ndarray, H_gt: np.ndarray, ch_special: int = 447) -> Dict[str, object]:
    """Exact element-wise L_inf error breakdown for a `(768, 767)` full-output operator."""
    diff = np.abs(H_hat - H_gt)
    p = diff.shape[1]
    fi = int(np.argmax(diff))
    wr, wc = int(fi // p), int(fi % p)
    g_max = float(diff[wr, wc])

    c_col = int(np.argmax(diff[ch_special]))
    c_max = float(diff[ch_special, c_col])

    # Non-ch447 max abs error (supplementary breakdown showing bulk vs Channel 447 outlier scale)
    mask = np.ones(diff.shape[0], dtype=bool)
    mask[ch_special] = False
    sub = diff[mask]
    sfi = int(np.argmax(sub))
    sr_raw, sc = int(sfi // p), int(sfi % p)
    sr = sr_raw if sr_raw < ch_special else sr_raw + 1
    non_c_max = float(sub[sr_raw, sc])

    return {
        "max_abs_err": g_max,
        "worst_rc": [wr, wc],
        "ch447_max_abs_err": c_max,
        "ch447_worst_col": c_col,
        "non_ch447_max_abs_err": non_c_max,
        "non_ch447_worst_rc": [sr, sc],
        "gt_max_abs": float(np.max(np.abs(H_gt))),
        "gt_ch447_max_abs": float(np.max(np.abs(H_gt[ch_special]))),
    }


def eval_ape_full768(
    dp_hat: np.ndarray,
    U_helm: np.ndarray,
    cache_dir: Path = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Evaluate full 768-D zero-truncation recovery of ALL 1,023 relative APE vectors using strict L_inf (`max|theta_hat - theta|`)."""
    with SafetensorsStreamReader(cache_dir) as rd:
        wpe = rd.read_f64("wpe.weight")  # (1024, 768)
    dp_gt = wpe - wpe[0:1, :]
    diff = dp_hat[1:] - dp_gt[1:]        # (1023, 768)
    abs_diff = np.abs(diff)

    flat_idx = int(np.argmax(abs_diff))
    worst_pos = int(flat_idx // 768) + 1
    worst_ch = int(flat_idx % 768)
    global_max_abs = float(abs_diff[worst_pos - 1, worst_ch])

    pos1_worst_ch = int(np.argmax(abs_diff[0]))
    pos1_max_abs = float(abs_diff[0, pos1_worst_ch])

    per_pos_max = np.max(abs_diff, axis=1)
    per_pos_med = float(np.median(per_pos_max))
    per_pos_p95 = float(np.percentile(per_pos_max, 95))
    per_pos_max_val = float(np.max(per_pos_max))

    ones_u = np.ones(768, dtype=np.float64) / math.sqrt(768.0)
    mean_1d_proj_max_abs = float(np.max(np.abs(diff @ ones_u)))
    mean_1d_coord_max_abs = float(np.max(np.abs(np.mean(diff, axis=1))))
    nrm767_max_abs = float(np.max(np.abs(diff @ U_helm)))

    ch447_worst_pos = int(np.argmax(abs_diff[:, 447])) + 1
    ch447_max_abs = float(abs_diff[ch447_worst_pos - 1, 447])

    return {
        "global_max_abs_err": global_max_abs,
        "worst_pos": worst_pos,
        "worst_ch": worst_ch,
        "pos1_max_abs_err": pos1_max_abs,
        "pos1_worst_ch": pos1_worst_ch,
        "per_pos_max_abs_med": per_pos_med,
        "per_pos_max_abs_p95": per_pos_p95,
        "per_pos_max_abs_max": per_pos_max_val,
        "mean_1d_proj_max_abs_err": mean_1d_proj_max_abs,
        "mean_1d_coord_max_abs_err": mean_1d_coord_max_abs,
        "nrm767_max_abs_err": nrm767_max_abs,
        "ch447_max_abs_err": ch447_max_abs,
        "ch447_worst_pos": ch447_worst_pos,
        "gt_max_abs": float(np.max(np.abs(dp_gt[1:]))),
        "gt_ch447_max_abs": float(np.max(np.abs(dp_gt[1:, 447]))),
    }


def eval_stage2a_only_full768(
    U_hat: np.ndarray,
    delta_0: np.ndarray,
    U_helm: np.ndarray,
    cache_dir: Path = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Post-hoc Stage 2A detection evaluation for Suite D2 contrast on full 768-D U_hat."""
    d, r, H = 768, 64, 144
    U_t = np.empty((H, d), dtype=np.float64)
    m_fro = np.empty(H, dtype=np.float64)
    ids = []
    with SafetensorsStreamReader(cache_dir) as rd:
        hg = 0
        for li in range(12):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            gU = g1[:, None] * U_helm
            for hi in range(12):
                sl = slice(hi * r, (hi + 1) * r)
                Mh = Wo[sl, :].T @ (Wqkv[:, 2 * d :][:, sl].T @ gU)
                U_t[hg] = Mh @ delta_0
                m_fro[hg] = float(np.linalg.norm(Mh))
                ids.append(f"L{li}H{hi}")
                hg += 1
    Uhn = U_hat / np.maximum(np.linalg.norm(U_hat, axis=1, keepdims=True), 1e-30)
    Utn = U_t / np.maximum(np.linalg.norm(U_t, axis=1, keepdims=True), 1e-30)
    cos_m = np.abs(Uhn @ Utn.T)
    ri, ci = hungarian_maximize_pure(cos_m)
    c_vals = cos_m[ri, ci]
    rec_set = set(int(c) for r_i, c in zip(ri, ci) if cos_m[r_i, c] >= 0.90)
    return {
        "H_rec": int(U_hat.shape[0]),
        "tp99": int(np.sum(c_vals >= 0.99)),
        "tp95": int(np.sum(c_vals >= 0.95)),
        "tp90": int(np.sum(c_vals >= 0.90)),
        "fp": int(U_hat.shape[0] - int(np.sum(c_vals >= 0.90))),
        "min_cos": float(np.min(c_vals)) if len(c_vals) else 0.0,
        "med_cos": float(np.median(c_vals)) if len(c_vals) else 0.0,
        "ov_energy_pct": round(100.0 * float(np.sum(m_fro[list(rec_set)] ** 2) / np.sum(m_fro ** 2)), 3),
        "missed_heads": [ids[i] for i in range(H) if i not in rec_set],
    }


def eval_attention_full768(
    attn_out: Dict[str, object],
    U_helm: np.ndarray,
    cache_dir: Path = DEFAULT_GPT2_CACHE_DIR,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Complete post-hoc evaluation of Stage 2A + Full `768 x 767` Rank-64 OV + Full `767 x 767` Rank-64 QK.

    All parameter recovery errors are strict element-wise max absolute errors (`L_inf`, zero GT sign flip,
    zero relative Frobenius/L2). Cosine similarity is retained strictly for 1-to-1 matching & detection/DOF gates.
    """
    d, p, H, r = 768, 767, 144, 64
    U_hat: np.ndarray = attn_out["U_hat"]        # type: ignore
    U_signed: np.ndarray = attn_out["U_signed"]  # type: ignore
    delta_0: np.ndarray = attn_out["delta_0"]    # type: ignore
    O_full: np.ndarray = attn_out["O_full"]      # type: ignore
    V_full: np.ndarray = attn_out["V_full"]      # type: ignore
    U_A: np.ndarray = attn_out["U_A"]            # type: ignore
    U_A_ols: np.ndarray = attn_out["U_A_ols"]    # type: ignore
    V_K: np.ndarray = attn_out["V_K"]            # type: ignore
    k_full: np.ndarray = attn_out["k_full"]      # type: ignore
    H_s2a = int(U_hat.shape[0])
    H_s2d = int(O_full.shape[0])

    # Pass 1: Stage 2A matching via exact Hungarian assignment strictly on U_hat vs true M_h^{full} delta_0
    U_t = np.empty((H, d), dtype=np.float64)
    m_fro = np.empty(H, dtype=np.float64)
    a_fro = np.empty(H, dtype=np.float64)
    ids = []
    with SafetensorsStreamReader(cache_dir) as rd:
        hg = 0
        for li in range(12):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            gU = g1[:, None] * U_helm
            for hi in range(12):
                sl = slice(hi * r, (hi + 1) * r)
                Qe = Wqkv[:, :d][:, sl].T @ gU
                Ke = Wqkv[:, d : 2 * d][:, sl].T @ gU
                Ve = Wqkv[:, 2 * d :][:, sl].T @ gU
                Mh = Wo[sl, :].T @ Ve
                Ah = (Qe.T @ Ke) / math.sqrt(r)
                U_t[hg] = Mh @ delta_0
                m_fro[hg] = float(np.linalg.norm(Mh))
                a_fro[hg] = float(np.linalg.norm(Ah))
                ids.append(f"L{li}H{hi}")
                hg += 1

    Uhn = U_hat / np.maximum(np.linalg.norm(U_hat, axis=1, keepdims=True), 1e-30)
    Utn = U_t / np.maximum(np.linalg.norm(U_t, axis=1, keepdims=True), 1e-30)
    cos_m = np.abs(Uhn @ Utn.T)
    ri, ci = hungarian_maximize_pure(cos_m)
    rec_to_true = np.full(H_s2d, -1, dtype=np.int64)
    s2a_cos = np.zeros(H_s2a, dtype=np.float64)
    s2a_sgn_ok = 0
    for r_i, c_i in zip(ri, ci):
        s2a_cos[r_i] = float(cos_m[r_i, c_i])
        if cos_m[r_i, c_i] >= 0.90:
            rec_to_true[r_i] = int(c_i)
            if float(np.dot(U_signed[r_i], U_t[c_i])) > 0.0:
                s2a_sgn_ok += 1
    n_tp90 = int(np.sum(rec_to_true[:H_s2a] >= 0))
    n_tp95 = int(np.sum(s2a_cos >= 0.95))
    n_tp99 = int(np.sum(s2a_cos >= 0.99))
    n_fp = H_s2a - n_tp90
    rec_true_s2a = set(int(c) for c in rec_to_true[:H_s2a] if c >= 0)
    ov_energy_pct = 100.0 * float(np.sum(m_fro[list(rec_true_s2a)] ** 2) / np.sum(m_fro ** 2))
    missed = [ids[i] for i in range(H) if i not in rec_true_s2a]

    mres_completed_id = None
    if H_s2d == H_s2a + 1 and len(rec_true_s2a) == H - 1:
        unmatched = [i for i in range(H) if i not in rec_true_s2a]
        if len(unmatched) == 1:
            rec_to_true[H_s2a] = unmatched[0]
            mres_completed_id = ids[unmatched[0]]

    # Pass 2: Full `768 x 767` OV and Full `767 x 767` QK strict L_inf evaluation (streaming layer-by-layer)
    ov_cos_list, ov_max_list, ov_sgn_list = [], [], []
    vk_cos_list, a_cos_list, a_ols_cos_list = [], [], []
    a_max_list, a_ols_max_list, k_cos_list, k_max_list = [], [], [], []
    head_records: Dict[str, Dict[str, object]] = {}
    true_to_rec = {int(t): int(i) for i, t in enumerate(rec_to_true) if t >= 0}
    spotlights = {"L11H8", "L5H1", "L0H1", "L0H5", "L4H11", "L2H2", "L0H3", "L1H2", "L1H3", "L1H10", "L2H7"}

    ov_glob_max = -1.0
    ov_glob_worst = ("", -1, -1)
    a_glob_max = -1.0
    a_glob_worst = ("", -1, -1)
    k_glob_max = -1.0
    k_glob_worst = ("", -1)
    l11h8_ov_max = None
    l11h8_ch447_max = None
    l11h8_ch447_col = None
    l11h8_non_ch447_max = None

    with SafetensorsStreamReader(cache_dir) as rd:
        hg = 0
        for li in range(12):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            b1 = rd.read_f64(f"h.{li}.ln_1.bias")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            bqkv = rd.read_f64(f"h.{li}.attn.c_attn.bias")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            gU = g1[:, None] * U_helm
            for hi in range(12):
                hid = f"L{li}H{hi}"
                if hg in true_to_rec:
                    idx = true_to_rec[hg]
                    sl = slice(hi * r, (hi + 1) * r)
                    Qe = Wqkv[:, :d][:, sl].T @ gU
                    Ke = Wqkv[:, d : 2 * d][:, sl].T @ gU
                    Ve = Wqkv[:, 2 * d :][:, sl].T @ gU
                    Mh_gt = Wo[sl, :].T @ Ve                  # FULL 768 x 767
                    Ah_gt = (Qe.T @ Ke) / math.sqrt(r)        # FULL 767 x 767
                    kh_gt = (Ke.T @ (Wqkv[:, :d][:, sl].T @ b1 + bqkv[:d][sl])) / math.sqrt(r)

                    Mh_hat = O_full[idx] @ V_full[idx]        # FULL 768 x 767 (strictly signed, NO GT flip)
                    nm_g = float(np.linalg.norm(Mh_gt))
                    nm_h = max(float(np.linalg.norm(Mh_hat)), 1e-30)
                    dot_m = float(np.sum(Mh_hat * Mh_gt))
                    ov_sgn = 1.0 if dot_m >= 0.0 else -1.0
                    ov_cos = dot_m / (nm_h * nm_g)
                    diff_m = np.abs(Mh_hat - Mh_gt)
                    fm = int(np.argmax(diff_m))
                    mr, mc = int(fm // p), int(fm % p)
                    ov_max = float(diff_m[mr, mc])
                    if ov_max > ov_glob_max:
                        ov_glob_max = ov_max
                        ov_glob_worst = (hid, mr, mc)

                    vk_cap = float(np.linalg.norm(Ah_gt @ V_K[idx]) / max(float(np.linalg.norm(Ah_gt)), 1e-30))
                    Ah_eb = U_A[idx] @ V_K[idx].T
                    Ah_ols = U_A_ols[idx] @ V_K[idx].T
                    na_g = float(np.linalg.norm(Ah_gt))
                    a_cos = float(np.sum(Ah_eb * Ah_gt) / (max(float(np.linalg.norm(Ah_eb)), 1e-30) * na_g))
                    a_ols_cos = float(np.sum(Ah_ols * Ah_gt) / (max(float(np.linalg.norm(Ah_ols)), 1e-30) * na_g))
                    diff_a = np.abs(Ah_eb - Ah_gt)
                    fa = int(np.argmax(diff_a))
                    ar, ac = int(fa // p), int(fa % p)
                    a_max = float(diff_a[ar, ac])
                    a_ols_max = float(np.max(np.abs(Ah_ols - Ah_gt)))
                    if a_max > a_glob_max:
                        a_glob_max = a_max
                        a_glob_worst = (hid, ar, ac)

                    nk_g = float(np.linalg.norm(kh_gt))
                    k_cos = float(np.dot(k_full[idx], kh_gt) / (max(float(np.linalg.norm(k_full[idx])), 1e-30) * nk_g))
                    diff_k = np.abs(k_full[idx] - kh_gt)
                    ki = int(np.argmax(diff_k))
                    k_max = float(diff_k[ki])
                    if k_max > k_glob_max:
                        k_glob_max = k_max
                        k_glob_worst = (hid, ki)

                    ov_cos_list.append(ov_cos)
                    ov_max_list.append(ov_max)
                    ov_sgn_list.append(1 if ov_sgn > 0 else 0)
                    vk_cos_list.append(vk_cap)
                    a_cos_list.append(a_cos)
                    a_ols_cos_list.append(a_ols_cos)
                    a_max_list.append(a_max)
                    a_ols_max_list.append(a_ols_max)
                    k_cos_list.append(k_cos)
                    k_max_list.append(k_max)

                    rec_entry: Dict[str, object] = {
                        "M_fro": nm_g,
                        "A_fro": na_g,
                        "M_gt_max_abs": round(float(np.max(np.abs(Mh_gt))), 5),
                        "A_gt_max_abs": round(float(np.max(np.abs(Ah_gt))), 5),
                        "k_gt_max_abs": round(float(np.max(np.abs(kh_gt))), 5),
                        "ov_max_abs_err": round(ov_max, 6),
                        "ov_worst_rc": [mr, mc],
                        "ov_full768_cos": round(ov_cos, 5),
                        "vk_cap": round(vk_cap, 4),
                        "A_eb_max_abs_err": round(a_max, 6),
                        "A_eb_worst_rc": [ar, ac],
                        "A_eb_cos": round(a_cos, 4),
                        "k_max_abs_err": round(k_max, 6),
                        "k_worst_idx": ki,
                        "k_cos": round(k_cos, 4),
                    }
                    if hid == "L11H8":
                        l11h8_ov_max = ov_max
                        l11h8_ch447_col = int(np.argmax(diff_m[447]))
                        l11h8_ch447_max = float(diff_m[447, l11h8_ch447_col])
                        msk447 = np.ones(d, dtype=bool)
                        msk447[447] = False
                        l11h8_non_ch447_max = float(np.max(diff_m[msk447]))
                        rec_entry["ch447_max_abs_err"] = round(l11h8_ch447_max, 6)
                        rec_entry["ch447_worst_col"] = l11h8_ch447_col
                        rec_entry["non_ch447_max_abs_err"] = round(l11h8_non_ch447_max, 6)
                    head_records[hid] = rec_entry
                hg += 1

    ov_cos_a = np.array(ov_cos_list)
    ov_max_a = np.array(ov_max_list)
    vk_a = np.array(vk_cos_list)
    ac_a = np.array(a_cos_list)
    am_a = np.array(a_max_list)
    am_ols_a = np.array(a_ols_max_list)
    kc_a = np.array(k_cos_list)
    km_a = np.array(k_max_list)

    # Stratified quartiles by true signal strength ||M_h||_F * ||A_h||_F
    all_h_sorted = sorted(head_records.items(), key=lambda kv: float(kv[1]["M_fro"]) * float(kv[1]["A_fro"]))
    quartiles = {}
    q_sz = max(len(all_h_sorted) // 4, 1)
    for qi, qname in enumerate(("Q1_weakest", "Q2", "Q3", "Q4_strongest")):
        sub = all_h_sorted[qi * q_sz : (qi + 1) * q_sz if qi < 3 else len(all_h_sorted)]
        ov_q = np.array([float(x[1]["ov_max_abs_err"]) for x in sub])
        a_q = np.array([float(x[1]["A_eb_max_abs_err"]) for x in sub])
        k_q = np.array([float(x[1]["k_max_abs_err"]) for x in sub])
        quartiles[qname] = {
            "count": len(sub),
            "ov_max_abs_med": round(float(np.median(ov_q)), 6),
            "ov_max_abs_p90": round(float(np.percentile(ov_q, 90)), 6),
            "ov_max_abs_max": round(float(np.max(ov_q)), 6),
            "A_eb_max_abs_med": round(float(np.median(a_q)), 6),
            "A_eb_max_abs_p90": round(float(np.percentile(a_q, 90)), 6),
            "A_eb_max_abs_max": round(float(np.max(a_q)), 6),
            "k_max_abs_med": round(float(np.median(k_q)), 6),
            "k_max_abs_p90": round(float(np.percentile(k_q, 90)), 6),
            "k_max_abs_max": round(float(np.max(k_q)), 6),
            "ov_full768_cos_med": round(float(np.median([float(x[1]["ov_full768_cos"]) for x in sub])), 5),
            "A_eb_cos_med": round(float(np.median([float(x[1]["A_eb_cos"]) for x in sub])), 4),
            "k_cos_med": round(float(np.median([float(x[1]["k_cos"]) for x in sub])), 4),
        }

    # Always include global worst heads in spotlights for full transparency
    spot_keys = set(spotlights) | {ov_glob_worst[0], a_glob_worst[0], k_glob_worst[0]}
    spotlight_out = {
        k: {kk: vv for kk, vv in head_records[k].items() if kk not in ("M_fro", "A_fro")}
        for k in sorted(spot_keys)
        if k in head_records
    }
    metrics = {
        "stage2a": {
            "H_rec": H_s2a,
            "tp99": n_tp99,
            "tp95": n_tp95,
            "tp90": n_tp90,
            "fp": n_fp,
            "min_cos": round(float(np.min(s2a_cos)), 5) if H_s2a else 0.0,
            "med_cos": round(float(np.median(s2a_cos)), 5) if H_s2a else 0.0,
            "sign_exact_pct": round(100.0 * s2a_sgn_ok / max(n_tp90, 1), 2),
            "ov_energy_pct": round(ov_energy_pct, 3),
            "missed_heads": missed,
            "mres_completed_head_stage2d": mres_completed_id,
        },
        "ov_full768": {
            "n_eval": len(ov_max_a),
            "global_max_abs_err": round(float(ov_glob_max), 6),
            "global_worst_head": ov_glob_worst[0],
            "global_worst_row": ov_glob_worst[1],
            "global_worst_col": ov_glob_worst[2],
            "max_abs_med": round(float(np.median(ov_max_a)), 6),
            "max_abs_p25": round(float(np.percentile(ov_max_a, 25)), 6),
            "max_abs_p75": round(float(np.percentile(ov_max_a, 75)), 6),
            "max_abs_p90": round(float(np.percentile(ov_max_a, 90)), 6),
            "max_abs_max": round(float(np.max(ov_max_a)), 6),
            "l11h8_ov_max_abs_err": round(float(l11h8_ov_max), 6) if l11h8_ov_max is not None else None,
            "l11h8_ch447_max_abs_err": round(float(l11h8_ch447_max), 6) if l11h8_ch447_max is not None else None,
            "l11h8_ch447_worst_col": l11h8_ch447_col,
            "l11h8_non_ch447_max_abs_err": round(float(l11h8_non_ch447_max), 6) if l11h8_non_ch447_max is not None else None,
            "cos_med": round(float(np.median(ov_cos_a)), 5),
            "cos_min": round(float(np.min(ov_cos_a)), 5),
            "ge_099": int(np.sum(ov_cos_a >= 0.99)),
            "ge_098": int(np.sum(ov_cos_a >= 0.98)),
            "ge_095": int(np.sum(ov_cos_a >= 0.95)),
            "ge_090": int(np.sum(ov_cos_a >= 0.90)),
            "sign_exact_pct": round(100.0 * float(np.mean(ov_sgn_list)), 2),
            "l11h8_ov_full768_cos": head_records["L11H8"]["ov_full768_cos"] if "L11H8" in head_records else None,
        },
        "qk_full767": {
            "A_eb_global_max_abs_err": round(float(a_glob_max), 6),
            "A_eb_worst_head": a_glob_worst[0],
            "A_eb_worst_rc": [a_glob_worst[1], a_glob_worst[2]],
            "A_eb_max_abs_med": round(float(np.median(am_a)), 6),
            "A_eb_max_abs_p25": round(float(np.percentile(am_a, 25)), 6),
            "A_eb_max_abs_p75": round(float(np.percentile(am_a, 75)), 6),
            "A_eb_max_abs_p90": round(float(np.percentile(am_a, 90)), 6),
            "A_eb_max_abs_max": round(float(np.max(am_a)), 6),
            "A_ols_max_abs_med": round(float(np.median(am_ols_a)), 6),
            "A_ols_global_max_abs_err": round(float(np.max(am_ols_a)), 6),
            "k_global_max_abs_err": round(float(k_glob_max), 6),
            "k_worst_head": k_glob_worst[0],
            "k_worst_idx": k_glob_worst[1],
            "k_max_abs_med": round(float(np.median(km_a)), 6),
            "k_max_abs_p25": round(float(np.percentile(km_a, 25)), 6),
            "k_max_abs_p75": round(float(np.percentile(km_a, 75)), 6),
            "k_max_abs_p90": round(float(np.percentile(km_a, 90)), 6),
            "k_max_abs_max": round(float(np.max(km_a)), 6),
            "vk_cap_med": round(float(np.median(vk_a)), 4),
            "vk_cap_p10": round(float(np.percentile(vk_a, 10)), 4),
            "A_eb_cos_med": round(float(np.median(ac_a)), 4),
            "A_ols_cos_med": round(float(np.median(a_ols_cos_list)), 4),
            "A_ge_095": int(np.sum(ac_a >= 0.95)),
            "A_ge_090": int(np.sum(ac_a >= 0.90)),
            "k_cos_med": round(float(np.median(kc_a)), 4),
            "k_cos_p90": round(float(np.percentile(kc_a, 90)), 4),
        },
        "quartiles": quartiles,
        "spotlights": spotlight_out,
    }
    return metrics, rec_to_true


def eval_ordering_12layer(
    ord_out: Dict[str, object],
    rec_to_true: np.ndarray,
) -> Dict[str, object]:
    """Post-hoc 12-layer topological ordering evaluation on the matched recovered head pool."""
    pred_all: np.ndarray = ord_out["pred_layer"]  # type: ignore
    scores_all: np.ndarray = ord_out["scores"]    # type: ignore
    B_aa: np.ndarray = ord_out["B_aa"]            # type: ignore
    g_af = ord_out.get("g_af")
    G_fa = ord_out.get("G_fa")

    valid = np.where(rec_to_true >= 0)[0]
    pred = pred_all[valid]
    scores = scores_all[valid]
    true_l = rec_to_true[valid] // 12
    H_v = len(valid)

    exact_cnt = int(np.sum(pred == true_l))
    within1_cnt = int(np.sum(np.abs(pred - true_l) <= 1))
    within2_cnt = int(np.sum(np.abs(pred - true_l) <= 2))
    mae = float(np.mean(np.abs(pred - true_l)))

    pair_ok, pair_tot = 0, 0
    for i in range(H_v):
        for j in range(H_v):
            if true_l[i] < true_l[j]:
                pair_tot += 1
                if pred[i] < pred[j]:
                    pair_ok += 1

    r_asg = float(np.corrcoef(pred, true_l)[0, 1])
    r_sc = float(np.corrcoef(-scores, true_l)[0, 1])

    B_sub = B_aa[np.ix_(valid, valid)]
    T_gt = (true_l[:, None] < true_l[None, :]).astype(np.float64)
    off = ~np.eye(H_v, dtype=bool)
    b_corr = float(np.corrcoef(np.clip(B_sub[off], -0.5, 1.5), T_gt[off])[0, 1])
    per_layer_exact = {}
    for li in range(12):
        msk = true_l == li
        if np.any(msk):
            per_layer_exact[f"L{li}"] = f"{int(np.sum(pred[msk] == li))}/{int(np.sum(msk))}"
        else:
            per_layer_exact[f"L{li}"] = "0/0"

    res: Dict[str, object] = {
        "H_eval": H_v,
        "exact_count": exact_cnt,
        "exact_pct": round(100.0 * exact_cnt / max(H_v, 1), 2),
        "within1_count": within1_cnt,
        "within1_pct": round(100.0 * within1_cnt / max(H_v, 1), 2),
        "within2_pct": round(100.0 * within2_cnt / max(H_v, 1), 2),
        "mae_layers": round(mae, 3),
        "pairwise_pct": round(100.0 * pair_ok / max(pair_tot, 1), 2),
        "pearson_asg": round(r_asg, 4),
        "pearson_score": round(r_sc, 4),
        "B_aa_corr_vs_gt": round(b_corr, 4),
        "per_layer_exact": per_layer_exact,
    }
    if g_af is not None and G_fa is not None:
        res["corr_neg_g_af_layer"] = round(float(np.corrcoef(-g_af[valid], true_l)[0, 1]), 4)
        res["corr_g_fa_lin_layer"] = round(float(np.corrcoef(G_fa[valid, 0], true_l)[0, 1]), 4)
    return res


def eval_ffn_global_and_individual(
    M_sum_hat: np.ndarray,
    L_tot_hat: np.ndarray,
    L_ffn_hat: np.ndarray,
    neurons: List[Dict[str, object]],
    U_helm: np.ndarray,
    cache_dir: Path = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Full `768 x 767` strict L_inf (`max|theta_hat - theta|`) evaluation of `M_OV^sum`, `L_tot^Stein`,
    `L_FFN^Stein`, and all recovered individual FFN neurons (STRICTLY signed direct subtraction, ZERO GT sign flip!).
    """
    d, p, L, m_per = 768, 767, 12, 3072
    M_tot = L * m_per

    M_sum_gt = np.zeros((d, p), dtype=np.float64)
    L_ffn_gt = np.zeros((d, p), dtype=np.float64)
    # Unit-normalized float32 search bank for matching against all 36,864 neurons (~220 MB total)
    W_gt_u = np.empty((M_tot, p), dtype=np.float32)
    A_gt_u = np.empty((M_tot, d), dtype=np.float32)
    layer_id = np.empty(M_tot, dtype=np.int64)
    strength2 = np.empty(M_tot, dtype=np.float64)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
    gh_z = math.sqrt(2.0) * gh_x
    gh_p = gh_w / math.sqrt(math.pi)

    with SafetensorsStreamReader(cache_dir) as rd:
        for li in range(L):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            gU1 = g1[:, None] * U_helm
            for hi in range(12):
                sl = slice(hi * 64, (hi + 1) * 64)
                M_sum_gt += Wo[sl, :].T @ (Wqkv[:, 2 * d :][:, sl].T @ gU1)

            g2 = rd.read_f64(f"h.{li}.ln_2.weight")
            b2 = rd.read_f64(f"h.{li}.ln_2.bias")
            W1 = rd.read_f64(f"h.{li}.mlp.c_fc.weight")
            bf1 = rd.read_f64(f"h.{li}.mlp.c_fc.bias")
            W2 = rd.read_f64(f"h.{li}.mlp.c_proj.weight")
            W1e = W1.T @ (g2[:, None] * U_helm)
            b1e = W1.T @ b2 + bf1
            sl_m = slice(li * m_per, (li + 1) * m_per)
            wn = np.linalg.norm(W1e, axis=1)
            an = np.linalg.norm(W2, axis=1)
            W_gt_u[sl_m] = (W1e / np.maximum(wn[:, None], 1e-12)).astype(np.float32)
            A_gt_u[sl_m] = (W2 / np.maximum(an[:, None], 1e-12)).astype(np.float32)
            layer_id[sl_m] = li
            strength2[sl_m] = (an * an) * (wn * wn)

            _, sp_gh = tanh_gelu_and_prime(wn[:, None] * gh_z[None, :] + b1e[:, None])
            L_ffn_gt += (W2.T * (sp_gh @ gh_p)[None, :]) @ W1e

    L_tot_gt = M_sum_gt + L_ffn_gt
    ones_u = np.ones(d, dtype=np.float64) / math.sqrt(float(d))
    ms_stats = _mat_linf_stats(M_sum_hat, M_sum_gt)
    ms_stats["mean1d_proj_max_abs_err"] = float(np.max(np.abs(ones_u @ (M_sum_hat - M_sum_gt))))
    ms_stats["mean1d_coord_max_abs_err"] = float(np.max(np.abs(np.mean(M_sum_hat - M_sum_gt, axis=0))))
    global_ops = {
        "M_OV_sum": ms_stats,
        "L_tot_stein": _mat_linf_stats(L_tot_hat, L_tot_gt),
        "L_ffn_stein": _mat_linf_stats(L_ffn_hat, L_ffn_gt),
    }

    # Step 1: Match individual neurons against all 36,864 true neurons via cosine detection gate
    prelim_matches: Dict[int, Tuple[Dict[str, object], float, float]] = {}
    n_dup = 0
    n_fp = 0
    for x in neurons:
        a_s: np.ndarray = x["a_signed"]  # type: ignore
        w_s: np.ndarray = x["w_signed"]  # type: ignore
        au = (a_s / max(float(np.linalg.norm(a_s)), 1e-30)).astype(np.float32)
        wu = (w_s / max(float(np.linalg.norm(w_s)), 1e-30)).astype(np.float32)
        ca = np.abs(A_gt_u @ au)
        cw = np.abs(W_gt_u @ wu)
        bj = int(np.argmax(ca * cw))
        if float(ca[bj]) >= 0.95 and float(cw[bj]) >= 0.90:
            if bj in prelim_matches:
                n_dup += 1
                continue
            prelim_matches[bj] = (x, float(ca[bj]), float(cw[bj]))
        else:
            n_fp += 1

    # Step 2: Recompute EXACT float64 ground truth (a_t, w_t, b_t) strictly for matched layers (< 10 ms, 0 rounding!)
    # and evaluate STRICTLY SIGNED DIRECT SUBTRACTION (ZERO post-hoc GT sign flip!)
    matched_layers = sorted(set(int(layer_id[bj]) for bj in prelim_matches))
    exact_gt_by_bj: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
    with SafetensorsStreamReader(cache_dir) as rd:
        for li in matched_layers:
            g2 = rd.read_f64(f"h.{li}.ln_2.weight")
            b2 = rd.read_f64(f"h.{li}.ln_2.bias")
            W1 = rd.read_f64(f"h.{li}.mlp.c_fc.weight")
            bf1 = rd.read_f64(f"h.{li}.mlp.c_fc.bias")
            W2 = rd.read_f64(f"h.{li}.mlp.c_proj.weight")
            W1e = W1.T @ (g2[:, None] * U_helm)
            b1e = W1.T @ b2 + bf1
            for bj in prelim_matches:
                if int(layer_id[bj]) == li:
                    ni = int(bj % m_per)
                    exact_gt_by_bj[bj] = (W2[ni].copy(), W1e[ni].copy(), float(b1e[ni]))

    matched_unique: Dict[int, Dict[str, object]] = {}
    for bj, (x, c_a, c_w) in prelim_matches.items():
        a_s: np.ndarray = np.asarray(x["a_signed"], dtype=np.float64)  # type: ignore
        w_s: np.ndarray = np.asarray(x["w_signed"], dtype=np.float64)  # type: ignore
        b_s = float(x["b_signed"])
        a_t, w_t, b_t = exact_gt_by_bj[bj]
        ok_a = float(np.dot(a_s, a_t)) > 0.0
        ok_w = float(np.dot(w_s, w_t)) > 0.0
        # STRICTLY SIGNED DIRECT SUBTRACTION (NEVER multiply by sgn_a or sgn_w!)
        a_diff = np.abs(a_s - a_t)
        w_diff = np.abs(w_s - w_t)
        a_max_abs = float(np.max(a_diff))
        w_max_abs = float(np.max(w_diff))
        b_abs = float(abs(b_s - b_t))
        li = int(layer_id[bj])
        ni = int(bj % m_per)
        sgn_str = f"{'+' if ok_a else '-'}/{'+' if ok_w else '-'}"
        matched_unique[bj] = {
            "id": f"L{li}N{ni}",
            "layer": li,
            "source": x["source"],
            "cos_a768": c_a,
            "cos_w767": c_w,
            "a_max_abs_err": a_max_abs,
            "a_worst_idx": int(np.argmax(a_diff)),
            "w_max_abs_err": w_max_abs,
            "w_worst_idx": int(np.argmax(w_diff)),
            "b_abs_err": b_abs,
            "a_gt_max_abs": float(np.max(np.abs(a_t))),
            "w_gt_max_abs": float(np.max(np.abs(w_t))),
            "b_gt": b_t,
            "ok_a_sign": ok_a,
            "ok_w_sign": ok_w,
            "sgn": sgn_str,
            "strength2": float(strength2[bj]),
        }

    vals = list(matched_unique.values())
    n_tot = len(neurons)
    n_tp = len(vals)
    layer_hist = {f"L{li}": sum(1 for v in vals if v["layer"] == li) for li in range(L)}
    layers_covered = [f"L{li}" for li in range(L) if layer_hist[f"L{li}"] > 0]
    ffn_energy_pct = 100.0 * sum(float(v["strength2"]) for v in vals) / float(np.sum(strength2))

    # Global worst neurons & distributions (med / p95 / max)
    if vals:
        a_arr = np.array([float(v["a_max_abs_err"]) for v in vals])
        w_arr = np.array([float(v["w_max_abs_err"]) for v in vals])
        b_arr = np.array([float(v["b_abs_err"]) for v in vals])
        wa_v = vals[int(np.argmax(a_arr))]
        ww_v = vals[int(np.argmax(w_arr))]
        wb_v = vals[int(np.argmax(b_arr))]
    else:
        a_arr = w_arr = b_arr = np.array([0.0])
        wa_v = ww_v = wb_v = {"id": "", "sgn": "", "layer": -1}

    # Per-layer L_inf breakdown (`L0`, `L2`, `L11`, ...)
    per_layer_linf: Dict[str, Dict[str, object]] = {}
    for lname in layers_covered:
        li = int(lname[1:])
        sub = [v for v in vals if v["layer"] == li]
        sa = np.array([float(v["a_max_abs_err"]) for v in sub])
        sw = np.array([float(v["w_max_abs_err"]) for v in sub])
        sb = np.array([float(v["b_abs_err"]) for v in sub])
        per_layer_linf[lname] = {
            "count": len(sub),
            "both_sign_exact_pct": round(100.0 * sum(1 for v in sub if v["ok_a_sign"] and v["ok_w_sign"]) / len(sub), 2),
            "a_max_abs_med": round(float(np.median(sa)), 6),
            "a_max_abs_p95": round(float(np.percentile(sa, 95)), 6),
            "a_max_abs_max": round(float(np.max(sa)), 6),
            "a_worst_id": str(sub[int(np.argmax(sa))]["id"]),
            "w_max_abs_med": round(float(np.median(sw)), 6),
            "w_max_abs_p95": round(float(np.percentile(sw, 95)), 6),
            "w_max_abs_max": round(float(np.max(sw)), 6),
            "w_worst_id": str(sub[int(np.argmax(sw))]["id"]),
            "b_abs_err_med": round(float(np.median(sb)), 6),
            "b_abs_err_p95": round(float(np.percentile(sb, 95)), 6),
            "b_abs_err_max": round(float(np.max(sb)), 6),
            "b_worst_id": str(sub[int(np.argmax(sb))]["id"]),
        }

    # Notable sample: top non-L0 + top L0 + always include global worst & any sign-flipped neurons
    notable_base = sorted(vals, key=lambda v: (-int(v["layer"]), -float(v["strength2"])))[:12]
    must_ids = {str(wa_v["id"]), str(ww_v["id"]), str(wb_v["id"])} | {
        str(v["id"]) for v in vals if not (bool(v["ok_a_sign"]) and bool(v["ok_w_sign"]))
    }
    seen_ids = set()
    notable = []
    for v in notable_base + [vv for vv in vals if str(vv["id"]) in must_ids]:
        vid = str(v["id"])
        if vid not in seen_ids:
            seen_ids.add(vid)
            notable.append(v)

    indiv = {
        "n_submitted": n_tot,
        "uniq_tp": n_tp,
        "dup": n_dup,
        "fp": n_fp,
        "precision_pct": round(100.0 * n_tp / max(n_tot, 1), 2),
        "a_global_max_abs_err": round(float(np.max(a_arr)), 6) if vals else 0.0,
        "a_worst_neuron": str(wa_v["id"]),
        "a_worst_sgn": str(wa_v["sgn"]),
        "a_max_abs_med": round(float(np.median(a_arr)), 6) if vals else 0.0,
        "a_max_abs_p95": round(float(np.percentile(a_arr, 95)), 6) if vals else 0.0,
        "a_max_abs_max": round(float(np.max(a_arr)), 6) if vals else 0.0,
        "w_global_max_abs_err": round(float(np.max(w_arr)), 6) if vals else 0.0,
        "w_worst_neuron": str(ww_v["id"]),
        "w_worst_sgn": str(ww_v["sgn"]),
        "w_max_abs_med": round(float(np.median(w_arr)), 6) if vals else 0.0,
        "w_max_abs_p95": round(float(np.percentile(w_arr, 95)), 6) if vals else 0.0,
        "w_max_abs_max": round(float(np.max(w_arr)), 6) if vals else 0.0,
        "b_global_max_abs_err": round(float(np.max(b_arr)), 6) if vals else 0.0,
        "b_worst_neuron": str(wb_v["id"]),
        "b_worst_sgn": str(wb_v["sgn"]),
        "b_abs_err_med": round(float(np.median(b_arr)), 6) if vals else 0.0,
        "b_abs_err_p95": round(float(np.percentile(b_arr, 95)), 6) if vals else 0.0,
        "b_abs_err_max": round(float(np.max(b_arr)), 6) if vals else 0.0,
        "per_layer_max_abs_err": per_layer_linf,
        "cos_a768_med": round(float(np.median([float(v["cos_a768"]) for v in vals])), 5) if vals else 0.0,
        "cos_w767_med": round(float(np.median([float(v["cos_w767"]) for v in vals])), 5) if vals else 0.0,
        "a_sign_exact_pct": round(100.0 * sum(1 for v in vals if v["ok_a_sign"]) / max(n_tp, 1), 2),
        "w_sign_exact_pct": round(100.0 * sum(1 for v in vals if v["ok_w_sign"]) / max(n_tp, 1), 2),
        "both_sign_exact_pct": round(100.0 * sum(1 for v in vals if v["ok_a_sign"] and v["ok_w_sign"]) / max(n_tp, 1), 2),
        "n_layers_covered": len(layers_covered),
        "layers_covered": layers_covered,
        "layer_hist": {k: v for k, v in layer_hist.items() if v > 0},
        "ffn_energy_pct": round(ffn_energy_pct, 3),
        "has_L2N3034": any(v["id"] == "L2N3034" for v in vals),
        "has_L11": any(v["layer"] == 11 for v in vals),
        "notable_sample": [
            {
                "id": v["id"],
                "layer": v["layer"],
                "source": v["source"],
                "cos_a": round(float(v["cos_a768"]), 4),
                "cos_w": round(float(v["cos_w767"]), 4),
                "a_max_abs_err": round(float(v["a_max_abs_err"]), 6),
                "w_max_abs_err": round(float(v["w_max_abs_err"]), 6),
                "b_abs_err": round(float(v["b_abs_err"]), 6),
                "sgn": v["sgn"],
            }
            for v in notable
        ],
    }
    return {"global_ops": global_ops, "individual_neurons": indiv}


def compute_single_interface_dof_accounting(
    n_ape_pos: int,
    n_heads_eval: int,
    n_ov_ge095: int,
    n_qk_ge090: int,
    n_ffn_uniq_tp: int,
) -> Dict[str, object]:
    """Exact single-interface pre-`ln_f` (`X_0 -> X_12`) visible DOF accounting (`85,840,896` denominator).

    Strictly aligned with `TRACK_SPEC.md` Appendix C.1 (NEVER mixed with Phase-2 `124.44M` Interface-B!).
    Reports BOTH full-pool recovered DOF and strict separate-gate DOF (`OV >= 0.95` & `QK A >= 0.90`).
    """
    visible_total = 85_840_896   # wpe (786,432) + 12 blocks (85,054,464)
    ape_dof = n_ape_pos * 768    # 1,023 * 768 = 785,664
    ov_dof_each = 64 * (768 + 767 - 64)   # 94,144 full-768 rank-64 OV
    qk_dof_each = 64 * (767 + 767 - 64) + 64  # exact [A_h; k_h^T] rank-64 QK = 94,144
    attn_pool_dof = n_heads_eval * (ov_dof_each + qk_dof_each)
    attn_strict_ov_dof = n_ov_ge095 * ov_dof_each
    attn_strict_qk_dof = n_qk_ge090 * qk_dof_each
    attn_strict_dof = attn_strict_ov_dof + attn_strict_qk_dof
    ffn_dof = n_ffn_uniq_tp * 1536  # w_j (767) + b_j (1) + a_j (768)
    total_pool = ape_dof + attn_pool_dof + ffn_dof
    total_strict = ape_dof + attn_strict_dof + ffn_dof
    return {
        "interface": "pre-ln_f (X_0 -> X_12, excludes wte/lm_head 38,597,376 & ln_f 1,536)",
        "visible_total_params": visible_total,
        "ape_full768_dof": ape_dof,
        "ape_pct_of_visible": round(100.0 * ape_dof / visible_total, 2),
        "attn_pool_heads": n_heads_eval,
        "attn_full_pool_dof": attn_pool_dof,
        "attn_full_pool_pct": round(100.0 * attn_pool_dof / visible_total, 2),
        "attn_strict_ov_ge095_heads": n_ov_ge095,
        "attn_strict_qk_ge090_heads": n_qk_ge090,
        "attn_strict_gated_dof": attn_strict_dof,
        "attn_strict_gated_pct": round(100.0 * attn_strict_dof / visible_total, 2),
        "ffn_individual_full_dof": ffn_dof,
        "ffn_pct_of_visible": round(100.0 * ffn_dof / visible_total, 3),
        "total_full_pool_dof": total_pool,
        "total_full_pool_pct_of_visible": round(100.0 * total_pool / visible_total, 2),
        "total_strict_gated_dof": total_strict,
        "total_strict_gated_pct_of_visible": round(100.0 * total_strict / visible_total, 2),
        "note": (
            "Explicit L2 full-dim parameter DOF only (excludes global FFN Stein operator L_FFN^Stein "
            "and 12-layer topological head-ordering graph). Strict-gated DOF counts OV >= 0.95 (94,144/head) "
            "and QK A_h >= 0.90 (94,144/head) separately."
        ),
    }
