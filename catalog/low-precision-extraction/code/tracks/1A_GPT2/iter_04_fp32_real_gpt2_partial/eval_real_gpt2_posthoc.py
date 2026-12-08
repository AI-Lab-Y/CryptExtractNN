"""Strictly Isolated Post-Hoc Ground-Truth Evaluator for Real Pretrained `openai-community/gpt2`.

ZERO GROUND-TRUTH LEAKAGE GUARANTEE:
  - This module is NEVER imported by any recovery solver (`stage0`, `stage1`, `stage2`, `suite_d`).
  - It is called ONLY after black-box recovery has completely finished and the online oracle
    has been deleted (`del ora, tlo; gc.collect()`).
  - Memory-Slim Design (Memory Slimming #1 & #4):
      NEVER allocates dense `144 x 767 x 767` ground-truth tensors (`1.36 GB`)!
      Reads `.safetensors` layer-by-layer and evaluates all 144 heads one head at a time
      (`< 5 MB` scratch), reporting full honest Precision-Recall, quantiles, norm/effective-rank
      stratification, hard-head spotlights, and explicit list of any unrecovered heads.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from stage0_outer_ape_real_fp32 import helmert_basis
from target_real_gpt2_fp32 import DEFAULT_GPT2_CACHE_DIR


def hungarian_maximize_pure(score_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 100% pure-NumPy Jonker-Volgenant / Kuhn-Munkres linear assignment maximizing sum(score_mat[r, c]).

    Handles rectangular matrices (n_rows x n_cols) cleanly with O(n^3) cost (< 5 ms for 144x144).
    """
    M = np.asarray(score_mat, dtype=np.float64)
    n_rows, n_cols = M.shape
    transposed = False
    if n_rows > n_cols:
        M = M.T
        n_rows, n_cols = M.shape
        transposed = True
    # Convert maximization to nonnegative minimization cost matrix
    cost = float(np.max(M)) - M
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=np.bool_)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_c = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_c[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[int(p[j]) - 1] = int(p[j]) - 1
            col_ind[int(p[j]) - 1] = j - 1
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


class _SafetensorsStreamReader:
    """Zero-bloat seeking reader for post-hoc evaluation of `model.safetensors`."""

    def __init__(self, cache_dir: Union[str, Path] = DEFAULT_GPT2_CACHE_DIR):
        self.path = Path(cache_dir) / "model.safetensors"
        self._f = self.path.open("rb")
        hlen = struct.unpack("<Q", self._f.read(8))[0]
        self.header = json.loads(self._f.read(hlen).decode("utf-8"))
        self.data_start = 8 + hlen
        self.prefix = "transformer." if "transformer.wte.weight" in self.header else ""

    def read_f64(self, key: str) -> np.ndarray:
        meta = self.header[self.prefix + key]
        o0, o1 = meta["data_offsets"]
        self._f.seek(self.data_start + o0)
        return np.frombuffer(self._f.read(o1 - o0), dtype=np.float32).reshape(tuple(meta["shape"])).astype(np.float64)

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "_SafetensorsStreamReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _quantiles(arr: Union[List[float], np.ndarray]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {}
    return {
        "min": round(float(np.min(a)), 6),
        "p10": round(float(np.percentile(a, 10)), 6),
        "p25": round(float(np.percentile(a, 25)), 6),
        "med": round(float(np.median(a)), 6),
        "p75": round(float(np.percentile(a, 75)), 6),
        "p90": round(float(np.percentile(a, 90)), 6),
        "max": round(float(np.max(a)), 6),
    }


def eval_block1_posthoc(
    W_head_hat: np.ndarray,
    b_head_hat: np.ndarray,
    dp_hat_logits: np.ndarray,
    proj: Dict[str, object],
    *,
    fln_contrast: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    cache_dir: Union[str, Path] = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Post-hoc GT evaluation of Block 1 (`L2`: 50,257-vocab output head + all 1,023 APE)."""
    d = 768
    U = helmert_basis(d)
    V_full: np.ndarray = proj["V_full"]  # type: ignore
    n_top = int(proj["n_top_clean"])
    Q_top = V_full[:, :n_top]
    Q_760 = V_full[:, :760]

    with _SafetensorsStreamReader(cache_dir) as rd:
        lnf_g = rd.read_f64("ln_f.weight")
        lnf_b = rd.read_f64("ln_f.bias")
        W_pos = rd.read_f64("wpe.weight")
        E = rd.read_f64("wte.weight")  # (50257, 768)

        # Chunked exact comparison of W_head (50,257 x 767) & b_head (50,257) without extra 308 MB copy!
        gU = lnf_g[:, None] * U  # (768, 767)
        num_w, den_w = 0.0, 0.0
        for st in range(0, E.shape[0], 8192):
            ed = min(st + 8192, E.shape[0])
            Wt_c = E[st:ed] @ gU
            diff_c = W_head_hat[st:ed] - Wt_c
            num_w += float(np.sum(diff_c * diff_c))
            den_w += float(np.sum(Wt_c * Wt_c))
        W_head_rel = math.sqrt(num_w / max(den_w, 1e-30))
        b_true = E @ lnf_b
        b_head_rel = float(np.linalg.norm(b_head_hat - b_true) / max(float(np.linalg.norm(b_true)), 1e-30))
        true_lambda = float(np.mean(lnf_b / lnf_g))
        del E, b_true

    dp_gt = (W_pos - W_pos[0:1, :]) @ U  # (1024, 767)

    def _ape_metrics(dp_h: np.ndarray) -> Dict[str, object]:
        diff = dp_h[1:] - dp_gt[1:]
        gt = dp_gt[1:]
        e_all = float(np.linalg.norm(diff) / np.linalg.norm(gt))
        e_760 = float(np.linalg.norm(diff @ Q_760) / np.linalg.norm(gt @ Q_760))
        e_top = float(np.linalg.norm(diff @ Q_top) / np.linalg.norm(gt @ Q_top))
        per_pos_top = np.linalg.norm(diff @ Q_top, axis=1) / np.linalg.norm(gt @ Q_top, axis=1)
        per_pos_all = np.linalg.norm(diff, axis=1) / np.linalg.norm(gt, axis=1)
        return {
            "global_all767": e_all,
            "global_top760": e_760,
            "global_top_clean": e_top,
            "pos1_top_clean": float(per_pos_top[0]),
            "pos1_all767": float(per_pos_all[0]),
            "pos1_511_med_top_clean": float(np.median(per_pos_top[:511])),
            "pos512_1023_med_top_clean": float(np.median(per_pos_top[511:])),
            "pos1023_top_clean": float(per_pos_top[-1]),
            "max_pos_top_clean": float(np.max(per_pos_top)),
            "max_pos_all767": float(np.max(per_pos_all)),
        }

    out: Dict[str, object] = {
        "W_head_rel": W_head_rel,
        "b_head_rel": b_head_rel,
        "bb_orth_norm": float(proj["bb_orth_norm"]),
        "bb_orth_ratio": float(proj["bb_orth_ratio"]),
        "true_lambda_mean_b_over_g": true_lambda,
        "n_top_clean": n_top,
        "cond_full": float(proj["cond_full"]),
        "cond_mid_clean": float(proj["cond_mid_clean"]),
        "ape_logits": _ape_metrics(dp_hat_logits),
    }

    if fln_contrast is not None:
        g_h, b_h, dp_fln = fln_contrast
        out["fln_contrast"] = {
            "gamma_rel": float(np.linalg.norm(g_h - lnf_g) / np.linalg.norm(lnf_g)),
            "beta_rel": float(np.linalg.norm(b_h - lnf_b) / np.linalg.norm(lnf_b)),
            "ape_fln": _ape_metrics(dp_fln),
        }
    return out


def eval_block2_posthoc(
    attn_res: Dict[str, object],
    Q_obs: np.ndarray,
    *,
    cache_dir: Union[str, Path] = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Head-by-head (< 5 MB) exact Hungarian post-hoc evaluation of Block 2 (Stage 2A-2D) across ALL 144 real heads."""
    d, p, H, r = 768, 767, 144, 64
    inv_sr = 1.0 / math.sqrt(r)
    U = helmert_basis(d)

    E_bas: np.ndarray = attn_res["E_bas"]          # type: ignore
    C_bas: np.ndarray = attn_res["C_bas"]          # type: ignore
    delta_0: np.ndarray = attn_res["delta_0"]      # type: ignore
    U_signed: np.ndarray = attn_res["U_signed"]    # type: ignore
    W_signed: np.ndarray = attn_res["W_C_signed"]  # type: ignore
    O_full: np.ndarray = attn_res["O_full"]        # type: ignore  (H_rec, d_obs, r)
    V_full: np.ndarray = attn_res["V_full"]        # type: ignore  (H_rec, r, p)
    U_A: np.ndarray = attn_res["U_A"]              # type: ignore  (H_rec, p, r)
    U_A_ols: Optional[np.ndarray] = attn_res.get("U_A_ols")  # type: ignore
    V_K: np.ndarray = attn_res["V_K"]              # type: ignore  (H_rec, p, r)
    k_full: np.ndarray = attn_res["k_full"]        # type: ignore  (H_rec, p)
    M_sum_obs_hat: np.ndarray = attn_res["M_sum_obs"]  # type: ignore

    H_rec = int(U_signed.shape[0])
    d_out = E_bas.shape[1]
    c_dim = C_bas.shape[1]

    # Pass 1 over safetensors: build Stage 2A signatures U_t (144, d_out) & W_t (144, c_dim) + head anatomy
    U_t = np.empty((H, d_out), dtype=np.float64)
    W_t = np.empty((H, c_dim), dtype=np.float64)
    M_sum_true_obs = np.zeros_like(M_sum_obs_hat)
    head_meta: List[Dict[str, object]] = []

    with _SafetensorsStreamReader(cache_dir) as rd:
        hi_g = 0
        for li in range(12):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            gU = g1[:, None] * U
            for hi in range(12):
                sl = slice(hi * r, (hi + 1) * r)
                Qe = Wqkv[:, :d][:, sl].T @ gU
                Ke = Wqkv[:, d : 2 * d][:, sl].T @ gU
                Ve = Wqkv[:, 2 * d :][:, sl].T @ gU
                Oe = U.T @ Wo[sl, :].T
                Mh = Oe @ Ve
                Ah = inv_sr * (Qe.T @ Ke)
                U_t[hi_g] = E_bas.T @ (Mh @ delta_0)
                W_t[hi_g] = C_bas.T @ (Ah @ delta_0)
                M_sum_true_obs += Q_obs.T @ Mh
                sv_m = np.linalg.svd(Mh, compute_uv=False)
                en_m = np.cumsum(sv_m ** 2) / max(float(np.sum(sv_m ** 2)), 1e-30)
                r99 = int(np.searchsorted(en_m, 0.99) + 1)
                head_meta.append({
                    "idx": hi_g,
                    "id": f"L{li}H{hi}",
                    "layer": li,
                    "head": hi,
                    "M_fro": float(np.linalg.norm(Mh)),
                    "A_fro": float(np.linalg.norm(Ah)),
                    "M_x_A": float(np.linalg.norm(Mh) * np.linalg.norm(Ah)),
                    "M_r99": r99,
                })
                hi_g += 1

        # Globally optimal 1-to-1 matching via exact Hungarian algorithm on |cos(U_signed, U_t)|
        Uhn = U_signed / np.maximum(np.linalg.norm(U_signed, axis=1, keepdims=True), 1e-30)
        Utn = U_t / np.maximum(np.linalg.norm(U_t, axis=1, keepdims=True), 1e-30)
        cos_mat = np.abs(Uhn @ Utn.T)
        ri, ci = hungarian_maximize_pure(cos_mat)
        u_cos = cos_mat[ri, ci]
        rec_for_true: Dict[int, int] = {}
        u_cos_for_true: Dict[int, float] = {}
        for r_i, c_i, cv in zip(ri, ci, u_cos):
            rec_for_true[int(c_i)] = int(r_i)
            u_cos_for_true[int(c_i)] = float(cv)

        # Stage 2A signs & relative errors
        s2a_signs_ok = 0
        u_rels, w_rels = [], []
        for r_i, c_i in zip(ri, ci):
            # Signed cosine against U_t & W_t (note Stage 2D may have auto-flipped O_full sign; check both!)
            if float(np.dot(W_signed[r_i], W_t[c_i])) > 0.0:
                s2a_signs_ok += 1
            u_rels.append(float(np.linalg.norm(U_signed[r_i] - U_t[c_i]) / max(float(np.linalg.norm(U_t[c_i])), 1e-30)))
            w_rels.append(float(np.linalg.norm(W_signed[r_i] - W_t[c_i]) / max(float(np.linalg.norm(W_t[c_i])), 1e-30)))

        # Pass 2 over safetensors: HEAD-BY-HEAD Stage 2D OV + QK evaluation (< 5 MB!)
        per_head_records: List[Dict[str, object]] = []
        ov_obs_errs, ov_obs_coss, ov_full_errs, ov_full_coss = [], [], [], []
        vk_ens, ak_errs, ak_coss, ak_ols_errs, ak_ols_coss, k_errs, k_coss = [], [], [], [], [], [], []
        s2d_signs_ok = 0
        total_true_ov_e2 = 0.0
        rec_true_ov_e2 = 0.0
        rec_true_ov_e2_gt95 = 0.0

        hi_g = 0
        for li in range(12):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            b1 = rd.read_f64(f"h.{li}.ln_1.bias")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            bqkv = rd.read_f64(f"h.{li}.attn.c_attn.bias")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            gU = g1[:, None] * U
            for hi in range(12):
                sl = slice(hi * r, (hi + 1) * r)
                Qe = Wqkv[:, :d][:, sl].T @ gU
                Ke = Wqkv[:, d : 2 * d][:, sl].T @ gU
                Ve = Wqkv[:, 2 * d :][:, sl].T @ gU
                Oe = U.T @ Wo[sl, :].T
                Mh_t = Oe @ Ve
                total_true_ov_e2 += float(np.sum(Mh_t * Mh_t))
                meta = dict(head_meta[hi_g])
                if hi_g in rec_for_true:
                    r_i = rec_for_true[hi_g]
                    rec_true_ov_e2 += float(np.sum(Mh_t * Mh_t))
                    Mh_t_obs = Q_obs.T @ Mh_t
                    Ah_t = inv_sr * (Qe.T @ Ke)
                    kh_t = inv_sr * (Ke.T @ (Wqkv[:, :d][:, sl].T @ b1 + bqkv[:d][sl]))

                    Mh_r_obs = O_full[r_i] @ V_full[r_i]
                    Mh_r_full = Q_obs @ Mh_r_obs
                    Ah_r = U_A[r_i] @ V_K[r_i].T
                    kh_r = k_full[r_i]

                    n_mt_obs = max(float(np.linalg.norm(Mh_t_obs)), 1e-30)
                    n_mr_obs = max(float(np.linalg.norm(Mh_r_obs)), 1e-30)
                    n_mt = max(float(np.linalg.norm(Mh_t)), 1e-30)
                    n_mr = max(float(np.linalg.norm(Mh_r_full)), 1e-30)
                    n_at = max(float(np.linalg.norm(Ah_t)), 1e-30)
                    n_ar = max(float(np.linalg.norm(Ah_r)), 1e-30)
                    n_kt = max(float(np.linalg.norm(kh_t)), 1e-30)
                    n_kr = max(float(np.linalg.norm(kh_r)), 1e-30)

                    c_ov = float(np.sum(Mh_r_obs * Mh_t_obs) / (n_mr_obs * n_mt_obs))
                    e_ov = float(np.linalg.norm(Mh_r_obs - Mh_t_obs) / n_mt_obs)
                    c_ov_f = float(np.sum(Mh_r_full * Mh_t) / (n_mr * n_mt))
                    e_ov_f = float(np.linalg.norm(Mh_r_full - Mh_t) / n_mt)
                    c_a = float(np.sum(Ah_r * Ah_t) / (n_ar * n_at))
                    e_a = float(np.linalg.norm(Ah_r - Ah_t) / n_at)
                    c_k = float(np.sum(kh_r * kh_t) / (n_kr * n_kt))
                    e_k = float(np.linalg.norm(kh_r - kh_t) / n_kt)
                    en_vk = float(np.linalg.norm(Ah_t @ V_K[r_i]) / n_at)

                    if c_ov > 0.0 and c_a > 0.0:
                        s2d_signs_ok += 1
                    if c_ov >= 0.95:
                        rec_true_ov_e2_gt95 += float(np.sum(Mh_t * Mh_t))

                    ov_obs_errs.append(e_ov); ov_obs_coss.append(c_ov)
                    ov_full_errs.append(e_ov_f); ov_full_coss.append(c_ov_f)
                    vk_ens.append(en_vk); ak_errs.append(e_a); ak_coss.append(c_a)
                    if U_A_ols is not None:
                        Ah_ols = U_A_ols[r_i] @ V_K[r_i].T
                        n_ao = max(float(np.linalg.norm(Ah_ols)), 1e-30)
                        ak_ols_coss.append(float(np.sum(Ah_ols * Ah_t) / (n_ao * n_at)))
                        ak_ols_errs.append(float(np.linalg.norm(Ah_ols - Ah_t) / n_at))
                    k_errs.append(e_k); k_coss.append(c_k)

                    meta.update({
                        "recovered": True,
                        "s2a_u_cos": round(u_cos_for_true[hi_g], 6),
                        "ov_obs_rel": round(e_ov, 5),
                        "ov_obs_cos": round(c_ov, 6),
                        "ov_full767_rel": round(e_ov_f, 5),
                        "ov_full767_cos": round(c_ov_f, 6),
                        "vk_energy": round(en_vk, 5),
                        "A_rel": round(e_a, 5),
                        "A_cos": round(c_a, 6),
                        "k_rel": round(e_k, 5),
                        "k_cos": round(c_k, 6),
                    })
                else:
                    meta["recovered"] = False
                per_head_records.append(meta)
                hi_g += 1

    # Precision-Recall across ALL 144 real heads (strict honest accounting!)
    def _pr_curve(vals: List[float], thrs: List[float]) -> Dict[str, Dict[str, object]]:
        res = {}
        for th in thrs:
            tp = int(sum(1 for x in vals if x >= th))
            res[f">={th:.2f}"] = {
                "count": tp,
                "precision": round(tp / max(H_rec, 1), 4),
                "recall_of_144": round(tp / float(H), 4),
            }
        return res

    # Quartile stratification by signal strength M_fro * A_fro across ALL 144 heads
    sorted_by_ma = sorted(per_head_records, key=lambda d_: float(d_["M_x_A"]))
    strat_ma = []
    for qi in range(4):
        grp = sorted_by_ma[qi * 36 : (qi + 1) * 36]
        rec_g = [g for g in grp if g["recovered"]]
        strat_ma.append({
            "quartile": f"Q{qi + 1} (rank {qi * 36 + 1}..{(qi + 1) * 36} by ||M||*||A||)",
            "M_x_A_range": [round(float(grp[0]["M_x_A"]), 2), round(float(grp[-1]["M_x_A"]), 2)],
            "recalled": f"{len(rec_g)}/36",
            "ov_obs_cos_med": round(float(np.median([g["ov_obs_cos"] for g in rec_g])), 5) if rec_g else None,
            "ov_obs_rel_med": round(float(np.median([g["ov_obs_rel"] for g in rec_g])), 5) if rec_g else None,
            "A_cos_med": round(float(np.median([g["A_cos"] for g in rec_g])), 5) if rec_g else None,
            "A_rel_med": round(float(np.median([g["A_rel"] for g in rec_g])), 5) if rec_g else None,
        })

    # Effective-rank buckets (M_r99 <= 55 vs 56..60 vs 61..63)
    strat_rank = []
    for lbl, lo, hi_b in [("low_eff_rank (r99<=55)", 1, 55), ("mid_eff_rank (56<=r99<=60)", 56, 60), ("high_eff_rank (r99>=61)", 61, 64)]:
        grp = [g for g in per_head_records if lo <= int(g["M_r99"]) <= hi_b]
        rec_g = [g for g in grp if g["recovered"]]
        strat_rank.append({
            "bucket": lbl,
            "total": len(grp),
            "recalled": len(rec_g),
            "ov_obs_cos_med": round(float(np.median([g["ov_obs_cos"] for g in rec_g])), 5) if rec_g else None,
            "A_cos_med": round(float(np.median([g["A_cos"] for g in rec_g])), 5) if rec_g else None,
        })

    spotlights = [
        g for g in per_head_records
        if g["id"] in ("L11H8", "L5H1", "L4H11", "L2H2", "L0H3", "L0H5", "L0H1")
    ]
    missing_heads = [
        {k: g[k] for k in ("id", "M_fro", "A_fro", "M_x_A", "M_r99")}
        for g in sorted_by_ma if not g["recovered"]
    ]

    m_sum_obs_rel = float(np.linalg.norm(M_sum_obs_hat - M_sum_true_obs) / np.linalg.norm(M_sum_true_obs))

    d_obs = int(Q_obs.shape[1])
    ov_dof_per_head = r * (d_obs + p - r)
    qk_dof_per_head = r * ((p + 1) + p - r)
    n_ov95 = int(sum(1 for x in ov_obs_coss if x >= 0.95))
    n_a90 = int(sum(1 for x in ak_coss if x >= 0.90))
    dof_block2_all_rec = H_rec * (ov_dof_per_head + qk_dof_per_head)
    dof_block2_strict_gated = n_ov95 * ov_dof_per_head + n_a90 * qk_dof_per_head

    return {
        "H_total": H,
        "H_recovered": H_rec,
        "recall_frac": round(H_rec / float(H), 4),
        "recovered_ov_energy_frac": round(rec_true_ov_e2 / max(total_true_ov_e2, 1e-30), 5),
        "recovered_ov_energy_gt95_frac": round(rec_true_ov_e2_gt95 / max(total_true_ov_e2, 1e-30), 5),
        "block2_canonical_dof_all_rec": dof_block2_all_rec,
        "block2_canonical_dof_strict_gated_ov95_a90": dof_block2_strict_gated,
        "M_sum_obs_rel": m_sum_obs_rel,
        "stage2a_u_cos_min": round(float(np.min(u_cos)), 6),
        "stage2a_u_cos_med": round(float(np.median(u_cos)), 6),
        "stage2a_u_cos_gt_099": int(np.sum(u_cos >= 0.99)),
        "stage2a_u_cos_gt_095": int(np.sum(u_cos >= 0.95)),
        "stage2a_signs_ok": f"{s2a_signs_ok}/{H_rec}",
        "stage2d_signs_ok": f"{s2d_signs_ok}/{H_rec}",
        "stage2a_u_rel_quantiles": _quantiles(u_rels),
        "stage2a_w_rel_quantiles": _quantiles(w_rels),
        "ov_obs_rel_quantiles": _quantiles(ov_obs_errs),
        "ov_obs_cos_quantiles": _quantiles(ov_obs_coss),
        "ov_obs_cos_pr": _pr_curve(ov_obs_coss, [0.99, 0.98, 0.95, 0.90]),
        "ov_full767_rel_quantiles": _quantiles(ov_full_errs),
        "ov_full767_cos_quantiles": _quantiles(ov_full_coss),
        "ov_full767_cos_pr": _pr_curve(ov_full_coss, [0.99, 0.98, 0.95, 0.90]),
        "vk_energy_quantiles": _quantiles(vk_ens),
        "A_rel_quantiles": _quantiles(ak_errs),
        "A_cos_quantiles": _quantiles(ak_coss),
        "A_cos_pr": _pr_curve(ak_coss, [0.98, 0.95, 0.90, 0.85]),
        "A_ols_rel_quantiles": _quantiles(ak_ols_errs) if ak_ols_errs else None,
        "A_ols_cos_quantiles": _quantiles(ak_ols_coss) if ak_ols_coss else None,
        "A_ols_cos_pr": _pr_curve(ak_ols_coss, [0.98, 0.95, 0.90, 0.85]) if ak_ols_coss else None,
        "k_rel_quantiles": _quantiles(k_errs),
        "k_cos_quantiles": _quantiles(k_coss),
        "stratified_by_M_x_A": strat_ma,
        "stratified_by_M_r99": strat_rank,
        "hard_head_spotlights": spotlights,
        "unrecovered_heads": missing_heads,
    }


def eval_block3_posthoc(
    ffn_res: Dict[str, object],
    proj: Dict[str, object],
    *,
    cache_dir: Union[str, Path] = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Post-hoc GT evaluation of Block 3 (`L1`: global linear operators + natural 36,864 BBP outliers)."""
    d, p = 768, 767
    U = helmert_basis(d)
    Q_top: np.ndarray = proj["Q_top"]  # type: ignore
    Q_mid: np.ndarray = proj["Q_mid"]  # type: ignore

    L_tot_hat: np.ndarray = ffn_res["L_tot_tf"]    # type: ignore
    M_sum_hat: np.ndarray = ffn_res["M_sum_full"]  # type: ignore
    L_ffn_hat: np.ndarray = ffn_res["L_FFN_tf"]    # type: ignore
    E_b: np.ndarray = ffn_res["E_b"]               # type: ignore
    E_tail: np.ndarray = ffn_res["E_tail"]         # type: ignore
    T_b: np.ndarray = ffn_res["T_b"]               # type: ignore
    Ad: np.ndarray = ffn_res["Ad_outliers"]        # type: ignore
    Wd: np.ndarray = ffn_res["Wd_outliers"]        # type: ignore
    Sd: np.ndarray = ffn_res["Sd_outliers"]        # type: ignore
    Ad_t: np.ndarray = ffn_res["Ad_tail_outliers"]  # type: ignore
    Wd_t: np.ndarray = ffn_res["Wd_tail_outliers"]  # type: ignore
    Sd_t: np.ndarray = ffn_res["Sd_tail_outliers"]  # type: ignore

    c_gelu = math.sqrt(2.0 / math.pi)
    b_gelu = 0.044715

    def gelu_tanh_f1(x: np.ndarray) -> np.ndarray:
        g = c_gelu * (x + b_gelu * (x ** 3))
        th = np.tanh(g)
        sech2 = 1.0 - th * th
        gp = c_gelu * (1.0 + 3.0 * b_gelu * (x ** 2))
        return 0.5 * (1.0 + th) + 0.5 * x * sech2 * gp

    M_sum_true = np.zeros((p, p), dtype=np.float64)
    L_ffn_true_z0 = np.zeros((p, p), dtype=np.float64)
    L_ffn_true_stein = np.zeros((p, p), dtype=np.float64)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
    gh_x = gh_x * math.sqrt(2.0)
    gh_w = gh_w / math.sqrt(math.pi)
    W_all_l, A_all_l, A_tail_l, str_l, bias_l, ids_f = [], [], [], [], [], []
    has_tail = (E_tail.shape[1] >= 2) and (Ad_t.shape[0] > 0)

    with _SafetensorsStreamReader(cache_dir) as rd:
        for li in range(12):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            g1U = g1[:, None] * U
            V_all = Wqkv[:, 2 * d :].T @ g1U  # (768, 767)
            O_all = U.T @ Wo.T                # (767, 768)
            M_sum_true += O_all @ V_all

            g2 = rd.read_f64(f"h.{li}.ln_2.weight")
            b2 = rd.read_f64(f"h.{li}.ln_2.bias")
            W1 = rd.read_f64(f"h.{li}.mlp.c_fc.weight")
            b1 = rd.read_f64(f"h.{li}.mlp.c_fc.bias")
            W2 = rd.read_f64(f"h.{li}.mlp.c_proj.weight")
            g2U = g2[:, None] * U
            We = W1.T @ g2U           # (3072, 767)
            be = W1.T @ b2 + b1       # (3072,)
            Ae = W2 @ U               # (3072, 767)
            s1_0 = gelu_tanh_f1(be)
            L_ffn_true_z0 += (Ae.T * s1_0[None, :]) @ We
            # Exact spherical Stein's Lemma slope: E_{u ~ N(0, ||w_j||^2 * d/p)}[sigma'(u + b_j)]
            sig_w = np.linalg.norm(We, axis=1) * math.sqrt(float(d) / float(p))
            s1_stein = gelu_tanh_f1(be[:, None] + sig_w[:, None] * gh_x[None, :]) @ gh_w
            L_ffn_true_stein += (Ae.T * s1_stein[None, :]) @ We

            W_all_l.append(We @ T_b)
            A_all_l.append(Ae @ E_b)
            if has_tail:
                A_tail_l.append(Ae @ E_tail)
            str_l.append(np.linalg.norm(We, axis=1) * np.linalg.norm(Ae, axis=1))
            bias_l.append(be)
            ids_f.extend([f"L{li}N{ni}" for ni in range(3072)])

    L_tot_z0_tf = (M_sum_true + L_ffn_true_z0) - (float(np.trace(M_sum_true + L_ffn_true_z0)) / float(p)) * np.eye(p)
    L_tot_stein = M_sum_true + L_ffn_true_stein
    L_tot_stein_tf = L_tot_stein - (float(np.trace(L_tot_stein)) / float(p)) * np.eye(p)
    L_ffn_stein_tf = L_ffn_true_stein - (float(np.trace(L_ffn_true_stein)) / float(p)) * np.eye(p)

    def _op_rel(A_h: np.ndarray, A_t: np.ndarray, Q: Optional[np.ndarray] = None) -> float:
        if Q is not None:
            return float(np.linalg.norm(Q.T @ (A_h - A_t)) / max(float(np.linalg.norm(Q.T @ A_t)), 1e-30))
        return float(np.linalg.norm(A_h - A_t) / max(float(np.linalg.norm(A_t)), 1e-30))

    # Match extracted natural BBP outliers uniquely against ALL 36,864 real neurons
    An = np.vstack(A_all_l)
    An /= np.maximum(np.linalg.norm(An, axis=1, keepdims=True), 1e-30)
    Wn = np.vstack(W_all_l)
    Wn /= np.maximum(np.linalg.norm(Wn, axis=1, keepdims=True), 1e-30)
    str_all = np.concatenate(str_l)
    bias_all = np.concatenate(bias_l)

    matched_outliers: List[Dict[str, object]] = []
    seen_ids = set()
    n_gt95, n_gt90 = 0, 0
    for i in range(Ad.shape[0]):
        ca = np.abs(An @ Ad[i])
        cw = np.abs(Wn @ Wd[i])
        pr = ca * cw
        bi = int(np.argmax(pr))
        is_uniq = ids_f[bi] not in seen_ids
        seen_ids.add(ids_f[bi])
        if is_uniq and ca[bi] >= 0.95 and cw[bi] >= 0.95:
            n_gt95 += 1
        if is_uniq and ca[bi] >= 0.90 and cw[bi] >= 0.90:
            n_gt90 += 1
        matched_outliers.append({
            "cand_idx": i,
            "r1sp_s": round(float(Sd[i]), 4),
            "neuron_id": ids_f[bi],
            "unique": is_uniq,
            "cos_a_512d": round(float(ca[bi]), 5),
            "cos_w_16d": round(float(cw[bi]), 5),
            "prod": round(float(pr[bi]), 5),
            "true_strength": round(float(str_all[bi]), 2),
            "true_bias": round(float(bias_all[bi]), 3),
        })

    # Band 2 (ZERO extra queries!): Early-layer residual-highway outliers on Q_tail_damped (e.g., L2N3034, L1N242)
    tail_matches: List[Dict[str, object]] = []
    nt_gt95, nt_gt90 = 0, 0
    if has_tail:
        An_t = np.vstack(A_tail_l)
        An_t /= np.maximum(np.linalg.norm(An_t, axis=1, keepdims=True), 1e-30)
        seen_t = set()
        for i in range(Ad_t.shape[0]):
            ca = np.abs(An_t @ Ad_t[i])
            cw = np.abs(Wn @ Wd_t[i])
            pr = ca * cw
            bi = int(np.argmax(pr))
            is_uniq = ids_f[bi] not in seen_t
            seen_t.add(ids_f[bi])
            if is_uniq and ca[bi] >= 0.95 and cw[bi] >= 0.95:
                nt_gt95 += 1
            if is_uniq and ca[bi] >= 0.90 and cw[bi] >= 0.90:
                nt_gt90 += 1
            tail_matches.append({
                "cand_idx": i,
                "r1sp_s": round(float(Sd_t[i]), 4),
                "neuron_id": ids_f[bi],
                "unique": is_uniq,
                "cos_a_tail": round(float(ca[bi]), 5),
                "cos_w_16d": round(float(cw[bi]), 5),
                "prod": round(float(pr[bi]), 5),
                "true_strength": round(float(str_all[bi]), 2),
                "true_bias": round(float(bias_all[bi]), 3),
            })

    return {
        "global_operators": {
            "M_sum_rel_top_clean": _op_rel(M_sum_hat, M_sum_true, Q_top),
            "M_sum_rel_mid_clean": _op_rel(M_sum_hat, M_sum_true, Q_mid),
            "M_sum_rel_all767": _op_rel(M_sum_hat, M_sum_true, None),
            "L_tot_rel_top_clean": _op_rel(L_tot_hat, L_tot_stein_tf, Q_top),
            "L_tot_rel_all767": _op_rel(L_tot_hat, L_tot_stein_tf, None),
            "L_FFN_rel_top_clean": _op_rel(L_ffn_hat, L_ffn_stein_tf, Q_top),
            "L_FFN_rel_all767": _op_rel(L_ffn_hat, L_ffn_stein_tf, None),
            "L_tot_rel_z0_naive_top_clean": _op_rel(L_tot_hat, L_tot_z0_tf, Q_top),
        },
        "natural_bbp_outliers": {
            "n_extracted": int(Ad.shape[0]),
            "n_unique_both_gt_095": n_gt95,
            "n_unique_both_gt_090": n_gt90,
            "precision_gt_095": round(n_gt95 / max(int(Ad.shape[0]), 1), 4),
            "precision_gt_090": round(n_gt90 / max(int(Ad.shape[0]), 1), 4),
            "matches": matched_outliers,
        },
        "natural_bbp_tail_outliers": {
            "n_extracted": int(Ad_t.shape[0]),
            "n_unique_both_gt_095": nt_gt95,
            "n_unique_both_gt_090": nt_gt90,
            "precision_gt_095": round(nt_gt95 / max(int(Ad_t.shape[0]), 1), 4),
            "precision_gt_090": round(nt_gt90 / max(int(Ad_t.shape[0]), 1), 4),
            "matches": tail_matches,
        },
    }


def eval_suite_d_posthoc(
    suite_d_raw: Dict[str, object],
    proj: Dict[str, object],
    *,
    cache_dir: Union[str, Path] = DEFAULT_GPT2_CACHE_DIR,
) -> Dict[str, object]:
    """Strictly isolated post-hoc evaluation for Suite D (D1-D4)."""
    d, p = 768, 767
    U = helmert_basis(d)
    Q_top: np.ndarray = proj["Q_top"]  # type: ignore

    d1 = suite_d_raw["D1"]  # type: ignore
    Z_d1: np.ndarray = d1["Z_d1"]
    g0_64: np.ndarray = d1["g0_eta64"]
    g0_1024: np.ndarray = d1["g0_eta1024"]

    c_gelu = math.sqrt(2.0 / math.pi)
    b_gelu = 0.044715

    def gelu_tanh_val(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(c_gelu * (x + b_gelu * (x ** 3))))

    G0_true = np.zeros_like(Z_d1)
    with _SafetensorsStreamReader(cache_dir) as rd:
        wpe0_p = rd.read_f64("wpe.weight")[0] @ U
        G0_true += wpe0_p[None, :]
        X_d = Z_d1 @ U.T
        for li in range(12):
            g1 = rd.read_f64(f"h.{li}.ln_1.weight")
            b1 = rd.read_f64(f"h.{li}.ln_1.bias")
            Wqkv = rd.read_f64(f"h.{li}.attn.c_attn.weight")
            bqkv = rd.read_f64(f"h.{li}.attn.c_attn.bias")
            Wo = rd.read_f64(f"h.{li}.attn.c_proj.weight")
            bo = rd.read_f64(f"h.{li}.attn.c_proj.bias")
            x1 = X_d * g1[None, :] + b1[None, :]
            v1 = x1 @ Wqkv[:, 2 * d :] + bqkv[None, 2 * d :]
            G0_true += (v1 @ Wo + bo[None, :]) @ U

            g2 = rd.read_f64(f"h.{li}.ln_2.weight")
            b2 = rd.read_f64(f"h.{li}.ln_2.bias")
            W1 = rd.read_f64(f"h.{li}.mlp.c_fc.weight")
            bf1 = rd.read_f64(f"h.{li}.mlp.c_fc.bias")
            W2 = rd.read_f64(f"h.{li}.mlp.c_proj.weight")
            bf2 = rd.read_f64(f"h.{li}.mlp.c_proj.bias")
            x2 = X_d * g2[None, :] + b2[None, :]
            G0_true += (gelu_tanh_val(x2 @ W1 + bf1[None, :]) @ W2 + bf2[None, :]) @ U

        G0_true = G0_true - (np.sum(G0_true * Z_d1, axis=1, keepdims=True) / float(d)) * Z_d1

        d4 = suite_d_raw["D4"]  # type: ignore
        E_b: np.ndarray = d4["E_b"]
        T_b: np.ndarray = d4["T_b"]
        W_all_l, A_all_l, str_l, ids_f = [], [], [], []
        for li in range(12):
            g2 = rd.read_f64(f"h.{li}.ln_2.weight")
            W1 = rd.read_f64(f"h.{li}.mlp.c_fc.weight")
            W2 = rd.read_f64(f"h.{li}.mlp.c_proj.weight")
            We = W1.T @ (g2[:, None] * U)
            Ae = W2 @ U
            W_all_l.append(We @ T_b)
            A_all_l.append(Ae @ E_b)
            str_l.append(np.linalg.norm(We, axis=1) * np.linalg.norm(Ae, axis=1))
            ids_f.extend([f"L{li}N{ni}" for ni in range(3072)])

    e64_all = float(np.linalg.norm(g0_64 - G0_true) / np.linalg.norm(G0_true))
    e1024_all = float(np.linalg.norm(g0_1024 - G0_true) / np.linalg.norm(G0_true))
    e1024_top = float(np.linalg.norm((g0_1024 - G0_true) @ Q_top) / np.linalg.norm(G0_true @ Q_top))

    An = np.vstack(A_all_l)
    An /= np.maximum(np.linalg.norm(An, axis=1, keepdims=True), 1e-30)
    Wn = np.vstack(W_all_l)
    Wn /= np.maximum(np.linalg.norm(Wn, axis=1, keepdims=True), 1e-30)
    str_all = np.concatenate(str_l)

    def _score_bbp(Ad: np.ndarray, Wd: np.ndarray) -> Tuple[int, List[Dict[str, object]]]:
        seen = set()
        hits = 0
        ms = []
        for i in range(Ad.shape[0]):
            ca = np.abs(An @ Ad[i])
            cw = np.abs(Wn @ Wd[i])
            pr = ca * cw
            bi = int(np.argmax(pr))
            uniq = ids_f[bi] not in seen
            seen.add(ids_f[bi])
            if uniq and ca[bi] >= 0.95 and cw[bi] >= 0.95:
                hits += 1
            ms.append({
                "id": ids_f[bi],
                "cos_a": round(float(ca[bi]), 4),
                "cos_w": round(float(cw[bi]), 4),
                "str": round(float(str_all[bi]), 1),
            })
        return hits, ms

    raw_hits, _ = _score_bbp(d4["Ad_raw"], d4["Wd_raw"])
    nl_hits, nl_ms = _score_bbp(d4["Ad_nl"], d4["Wd_nl"])

    d2 = suite_d_raw["D2"]  # type: ignore
    d3 = suite_d_raw["D3"]  # type: ignore

    return {
        "D1_real_carrier_and_subspace": {
            "iter03_eta64_all767_rel": e64_all,
            "r2_eta1024_all767_rel": e1024_all,
            "r2_eta1024_top_clean_rel": e1024_top,
            "snr_gain_factor": round(e64_all / max(e1024_top, 1e-30), 1),
            "cond_W_full767": d1["cond_W_full767"],
            "cond_W_mid_clean": d1["cond_W_mid_clean"],
            "cond_reduction_factor": d1["cond_reduction_factor"],
            "pass": (e64_all > 0.10) and (e1024_top < 5e-3) and (d1["cond_reduction_factor"] > 1000.0),
        },
        "D2_stage2a_scale_guard_and_unit_uout": {
            "naive_max_abs_scale": d2["naive_max_abs_scale"],
            "guarded_max_abs_scale": d2["guarded_max_abs_scale"],
            "cond_U_out_naive": d2["cond_U_out_naive"],
            "cond_U_out_guarded": d2["cond_U_out_guarded"],
            "cond_U_out_unit": d2["cond_U_out_unit"],
            "cond_reduction_naive_to_unit": round(d2["cond_U_out_naive"] / max(d2["cond_U_out_unit"], 1e-30), 1),
            "pass": (d2["cond_U_out_unit"] < 15.0) and (d2["cond_U_out_naive"] > 5.0 * d2["cond_U_out_unit"]),
        },
        "D3_tight_chord_sharp_heads": {
            "wide_unsat_min": d3["wide_unsat_min"],
            "wide_unsat_sharp5_mean": d3["wide_unsat_sharp5_mean"],
            "wide_unsat_p05": d3["wide_unsat_p05"],
            "wide_unsat_med": d3["wide_unsat_med"],
            "tight_unsat_min": d3["tight_unsat_min"],
            "tight_unsat_sharp5_mean": d3["tight_unsat_sharp5_mean"],
            "tight_unsat_p05": d3["tight_unsat_p05"],
            "tight_unsat_med": d3["tight_unsat_med"],
            "n_heads_below_25pct_wide": d3["n_heads_below_25pct_wide"],
            "n_heads_below_25pct_tight": d3["n_heads_below_25pct_tight"],
            "pass": (d3["tight_unsat_sharp5_mean"] > 0.75) and (d3["tight_unsat_sharp5_mean"] > 2.5 * max(d3["wide_unsat_sharp5_mean"], 1e-4)),
        },
        "D4_ffn_linear_wall_annihilation": {
            "raw_sv0": d4["raw_sv0"],
            "raw_r1_purity0": d4["raw_r1_purity0"],
            "raw_n_extracted": d4["raw_n_extracted"],
            "raw_unique_gt095": raw_hits,
            "nl_sv0": d4["nl_sv0"],
            "nl_sv50_bulk": d4["nl_sv50_bulk"],
            "nl_r1_purity0": d4["nl_r1_purity0"],
            "nl_n_extracted": d4["nl_n_extracted"],
            "nl_unique_gt095": nl_hits,
            "nl_matches": nl_ms,
            "pass": (raw_hits == 0) and (nl_hits >= 3) and (d4["nl_r1_purity0"] > 2.0 * d4["raw_r1_purity0"]),
        },
        "queries_total": suite_d_raw["queries_total"],
        "time_s": suite_d_raw["time_s"],
    }
