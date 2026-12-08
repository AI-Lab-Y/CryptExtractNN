"""Strictly Post-Hoc Zero-Continuous-Ambiguity P-72 Three-Tier L_inf Evaluator for Track 1B-70M.

Operates strictly read-only on already-frozen checkpoints (`results/stage4_seed42.npz` and
`results/stage4_seed2026.npz`) and official `weights_pythia70m/model.safetensors`, without
re-running any online extraction or modifying any frozen Iter-01 artifacts.

Compliance:
  - Pure Python stdlib + NumPy IEEE-754 FP64 ONLY (zero `>64-bit` libraries, zero `scipy`,
    zero `ctypes`, AST `0` violations).
  - Enforces strict zero-continuous-ambiguity alignment:
      * Within-layer 1-to-1 discrete permutation only (8 heads/layer, 2,048 FFN neurons/layer);
      * ZERO post-hoc sign flipping or rescaling on FFN or attention;
      * All continuous attention symmetries (GL(64) OV, 8-freq rotary similarity G_nu = alpha_nu R_2(phi_nu),
        GL(48) static Q/K, static b_k shift, and early-layer 1_512 bias split) are quotiented exactly
        via gauge-invariant canonical tensors.
  - Organizes all 50 canonical invariant blocks into the P-72 Three-Tier L_inf Taxonomy (and computes
    B1-17 ultra-slow RoPE cancellation ratios at theta_7 = 3.16228e-4).
  - Runs 3 mandatory mathematical self-tests before saving results:
      1. GT vs GT self-check (< 1e-14) + algebraic lag identity check (< 1e-14);
      2. Full valid gauge group invariance (< 1e-12) including static b_k & 1_512 forward checks;
      3. Single FFN neuron sign-flip negative trap (exact 2*max|w_0| trigger, zero sign-flipping).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    get_peak_rss_mb,
)

# Exact EleutherAI/pythia-70m architecture constants
L_LAYERS = 6
D_FULL = 512
P_CENT = 511
H_L = 8
H_TOT = 48
R_HEAD = 64
B_ROT = 8
ROT_NDIMS = 16
R_STAT = 48
M_L = 2048
M_TOT = 12288
EPS_LN = 1e-5
CANON_PARAM_COUNT = 18872059

EXPECTED_WEIGHT_SHA256 = {
    "config.json": "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43",
    "model.safetensors": "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15",
}

EXPECTED_FROZEN_CODE_SHA256 = {
    "common_fp64.py": "263f1c5c449dabd19d8c4fb262a8a8192d4c5d097ef733e5f4bfc077e76b3f47",
    "eval_posthoc_e2e.py": "abda952a95d158e5caa35ac7afa7f34420fdd5e772c401ab824b53465453a7a1",
    "run_e2e_pythia70m_fp64.py": "4498045a19e4c13fd7392f3ef5fceededc9b051b8deec709ecc5b98ed4d78075",
    "stage1_attention_48h_fp64.py": "27246da2176a99c83e8a012f8c63bd65629b0bbe5a4f7d543c51fc12191afc3d",
    "stage2_ffn_12288_fp64.py": "69b3d5fe420017bd37423eac1aaa9b80ebe2088800bbc9a1eadbfaf5731d0632",
    "stage3_algo_order_6l_fp64.py": "46602ce4a041e8418740e7989bd89a6925ba30db6344442026ee3e3632060a0f",
    "stage4_multigrid_polish_fp64.py": "13cf70e71b8f3aed8f0df9ba7b0dd22c88b5dd5f96b44586c3b3d5e0ca9460eb",
    "ablation_contrasts_70m.py": "049838bf10b9fbfe72d2464a958b2fc23ff6d732236b95ff8b2944910272e4b9",
    "target_real_pythia70m_fp64.py": "a512831b52bbecf34d1d0a4f4c7a09bcb6f2283c9dfe86e8bb9ccf2303578bc1",
    "test_compliance_audit.py": "c028132984cc2a7a642ee481c9bc4d87f7ce73893b8224a87d857d3872088164",
}

OPS_M_LAGS = (0, 1, 15, 50, 200, 1024)
OPS_BK_LAGS = (1, 15, 50, 200, 1024)

ALL_BLOCK_NAMES: Tuple[str, ...] = (
    "M_OV",
    "N_stat",
    *(f"C_{nu}" for nu in range(B_ROT)),
    *(f"S_{nu}" for nu in range(B_ROT)),
    *(f"M_{dl}" for dl in OPS_M_LAGS),
    *(f"bk_C{nu}" for nu in range(B_ROT)),
    *(f"bk_S{nu}" for nu in range(B_ROT)),
    *(f"bk_{dl}" for dl in OPS_BK_LAGS),
    "W_eff",
    "b_eff",
    "A_eff",
    "c_p",
    "c_mean_sum",
)

QK_ROW_BLOCKS = frozenset(
    [
        "N_stat",
        *(f"C_{nu}" for nu in range(B_ROT)),
        *(f"S_{nu}" for nu in range(B_ROT)),
        *(f"M_{dl}" for dl in OPS_M_LAGS),
        *(f"bk_C{nu}" for nu in range(B_ROT)),
        *(f"bk_S{nu}" for nu in range(B_ROT)),
        *(f"bk_{dl}" for dl in OPS_BK_LAGS),
    ]
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def helmert_basis_fp64(d: int = D_FULL) -> np.ndarray:
    p = d - 1
    U = np.zeros((d, p), dtype=np.float64)
    for j in range(p):
        k = j + 1
        inv = 1.0 / math.sqrt(k * (k + 1))
        U[:k, j] = inv
        U[k, j] = -k * inv
    return U


def rope_inv_freq_fp64(rotary_ndims: int = ROT_NDIMS, base: float = 10000.0) -> np.ndarray:
    return 1.0 / (base ** (np.arange(0, rotary_ndims, 2, dtype=np.float64) / float(rotary_ndims)))


def rope_rotate_half_rel_mat(r: int, angles: Sequence[float], delta: int) -> np.ndarray:
    B = len(angles)
    R = np.eye(r, dtype=np.float64)
    for nu, th in enumerate(angles):
        c, s = math.cos(delta * th), math.sin(delta * th)
        R[nu, nu] = c
        R[nu + B, nu + B] = c
        R[nu, nu + B] = s
        R[nu + B, nu] = -s
    return R


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b) / max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-30))


def verify_and_load_canon_npz(path: Path) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Verify byte size, SHA-256, exact 18,872,059 finite FP64 parameters, and unpack canonical dict."""
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen checkpoint: {path}")
    size_bytes = int(path.stat().st_size)
    digest = sha256_file(path)
    z = np.load(path)
    keys_expected_shapes = {
        "Q_eff": (D_FULL, P_CENT),
        "bq_eff": (D_FULL,),
        "K_eff": (D_FULL, P_CENT),
        "bk_rot": (H_L, ROT_NDIMS),
        "V_eff": (D_FULL, P_CENT),
        "O_eff": (D_FULL, D_FULL),
        "W_eff": (M_L, P_CENT),
        "b_eff": (M_L,),
        "A_eff": (D_FULL, M_L),
        "c_U": (P_CENT,),
    }
    layers: List[Dict[str, np.ndarray]] = []
    total_params = 0
    for l in range(L_LAYERS):
        ly: Dict[str, np.ndarray] = {}
        for k, shp in keys_expected_shapes.items():
            arr = z[f"l{l}_{k}"].copy()
            if arr.dtype != np.float64:
                raise AssertionError(f"{path.name} l{l}_{k} dtype={arr.dtype}, expected float64")
            if tuple(arr.shape) != shp:
                raise AssertionError(f"{path.name} l{l}_{k} shape={arr.shape}, expected {shp}")
            if not np.all(np.isfinite(arr)):
                raise AssertionError(f"{path.name} l{l}_{k} contains non-finite values")
            ly[k] = arr
            total_params += int(arr.size)
        layers.append(ly)
    mbs_arr = z["mean_bias_sum"]
    if mbs_arr.dtype != np.float64 or mbs_arr.size != 1 or not np.all(np.isfinite(mbs_arr)):
        raise AssertionError(f"{path.name} invalid mean_bias_sum")
    total_params += 1
    if total_params != CANON_PARAM_COUNT:
        raise AssertionError(f"{path.name} param count={total_params}, expected {CANON_PARAM_COUNT}")
    canon = {
        "layers": layers,
        "mean_bias_sum": float(mbs_arr.ravel()[0]),
        "canon_param_count": total_params,
    }
    meta = {
        "path": str(path),
        "filename": path.name,
        "size_bytes": size_bytes,
        "sha256": digest,
        "param_count": total_params,
        "all_finite_float64": True,
    }
    return canon, meta


def load_gt_canonical_fp64(weights_dir: Path, U: np.ndarray) -> Tuple[Dict[str, object], Dict[str, str]]:
    """Load exact 18,872,059-param canonical GT from official Pythia-70M safetensors (verified SHA-256)."""
    cfg_path = weights_dir / "config.json"
    st_path = weights_dir / "model.safetensors"
    sha_cfg = sha256_file(cfg_path)
    sha_st = sha256_file(st_path)
    if sha_cfg != EXPECTED_WEIGHT_SHA256["config.json"]:
        raise AssertionError(f"config.json SHA-256 mismatch: {sha_cfg}")
    if sha_st != EXPECTED_WEIGHT_SHA256["model.safetensors"]:
        raise AssertionError(f"model.safetensors SHA-256 mismatch: {sha_st}")

    with st_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        raw = f.read()

    def get_t(name: str) -> np.ndarray:
        info = header[name]
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        dt = info["dtype"]
        shp = tuple(int(x) for x in info["shape"])
        buf = memoryview(raw)[s:e]
        if dt == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(shp).astype(np.float64, copy=True)
        return np.frombuffer(buf, dtype=np.float32).reshape(shp).astype(np.float64, copy=True)

    layers: List[Dict[str, np.ndarray]] = []
    mean_bias_sum = 0.0
    for l in range(L_LAYERS):
        pfx = f"gpt_neox.layers.{l}"
        ag = get_t(f"{pfx}.input_layernorm.weight")
        ab = get_t(f"{pfx}.input_layernorm.bias")
        fg = get_t(f"{pfx}.post_attention_layernorm.weight")
        fb = get_t(f"{pfx}.post_attention_layernorm.bias")
        qkv_w = get_t(f"{pfx}.attention.query_key_value.weight").reshape(H_L, 3, R_HEAD, D_FULL)
        qkv_b = get_t(f"{pfx}.attention.query_key_value.bias").reshape(H_L, 3, R_HEAD)
        dense_w = get_t(f"{pfx}.attention.dense.weight")
        dense_b = get_t(f"{pfx}.attention.dense.bias")
        fc_in_w = get_t(f"{pfx}.mlp.dense_h_to_4h.weight")
        fc_in_b = get_t(f"{pfx}.mlp.dense_h_to_4h.bias")
        fc_out_w = get_t(f"{pfx}.mlp.dense_4h_to_h.weight")
        fc_out_b = get_t(f"{pfx}.mlp.dense_4h_to_h.bias")

        DaU = ag[:, None] * U
        DfU = fg[:, None] * U
        W_Q = qkv_w[:, 0, :, :].reshape(D_FULL, D_FULL)
        W_K = qkv_w[:, 1, :, :].reshape(D_FULL, D_FULL)
        W_V = qkv_w[:, 2, :, :].reshape(D_FULL, D_FULL)
        b_Q = qkv_b[:, 0, :].reshape(D_FULL)
        b_K = qkv_b[:, 1, :].reshape(D_FULL)
        b_V = qkv_b[:, 2, :].reshape(D_FULL)

        bv_eff = W_V @ ab + b_V
        c_full = dense_w @ bv_eff + dense_b + fc_out_b
        mean_bias_sum += float(np.mean(c_full))

        layers.append({
            "Q_eff": W_Q @ DaU,
            "bq_eff": W_Q @ ab + b_Q,
            "K_eff": W_K @ DaU,
            "bk_rot": (W_K @ ab + b_K).reshape(H_L, R_HEAD)[:, :ROT_NDIMS].copy(),
            "V_eff": W_V @ DaU,
            "O_eff": dense_w.copy(),
            "W_eff": fc_in_w @ DfU,
            "b_eff": fc_in_w @ fb + fc_in_b,
            "A_eff": fc_out_w.copy(),
            "c_U": U.T @ c_full,
        })

    canon = {"layers": layers, "mean_bias_sum": mean_bias_sum, "canon_param_count": CANON_PARAM_COUNT}
    return canon, {"config.json": sha_cfg, "model.safetensors": sha_st}


def _extract_head_factors(canon: Dict[str, object]) -> List[List[Dict[str, np.ndarray]]]:
    """Return nested [layer][head] dicts with M_ov, Qa (64x512), K (64x511), bk_rot (16)."""
    out: List[List[Dict[str, np.ndarray]]] = []
    for l in range(L_LAYERS):
        ly = canon["layers"][l]
        Ql = ly["Q_eff"].reshape(H_L, R_HEAD, P_CENT)
        bql = ly["bq_eff"].reshape(H_L, R_HEAD)
        Kl = ly["K_eff"].reshape(H_L, R_HEAD, P_CENT)
        bkl = ly["bk_rot"]
        Vl = ly["V_eff"].reshape(H_L, R_HEAD, P_CENT)
        Ol = ly["O_eff"].reshape(D_FULL, H_L, R_HEAD).transpose(1, 0, 2)  # (H_L, 512, 64)
        ly_heads = []
        for h in range(H_L):
            Qa = np.column_stack([Ql[h], bql[h]])  # (64, 512)
            ly_heads.append({
                "M_OV": Ol[h] @ Vl[h],  # (512, 511)
                "Qa": Qa,
                "K": Kl[h],
                "bk_rot": bkl[h],
            })
        out.append(ly_heads)
    return out


def _compute_head_block(hf: Dict[str, np.ndarray], block_name: str, angles: np.ndarray) -> np.ndarray:
    """Compute a single gauge-invariant attention tensor for one head in exact FP64."""
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    if block_name == "M_OV":
        return hf["M_OV"]
    Qa = hf["Qa"]
    K = hf["K"]
    bk = hf["bk_rot"]
    if block_name == "N_stat":
        return inv_sr * (Qa[ROT_NDIMS:].T @ K[ROT_NDIMS:])  # (512, 511)
    if block_name.startswith("C_"):
        nu = int(block_name[2:])
        return inv_sr * (np.outer(Qa[nu], K[nu]) + np.outer(Qa[nu + B_ROT], K[nu + B_ROT]))
    if block_name.startswith("S_"):
        nu = int(block_name[2:])
        return inv_sr * (np.outer(Qa[nu], K[nu + B_ROT]) - np.outer(Qa[nu + B_ROT], K[nu]))
    if block_name.startswith("M_"):
        dl = int(block_name[2:])
        R = rope_rotate_half_rel_mat(R_HEAD, angles, dl)
        return inv_sr * (Qa.T @ (R @ K))
    if block_name.startswith("bk_C"):
        nu = int(block_name[4:])
        return inv_sr * (Qa[nu] * bk[nu] + Qa[nu + B_ROT] * bk[nu + B_ROT])
    if block_name.startswith("bk_S"):
        nu = int(block_name[4:])
        return inv_sr * (Qa[nu] * bk[nu + B_ROT] - Qa[nu + B_ROT] * bk[nu])
    if block_name.startswith("bk_"):
        dl = int(block_name[3:])
        # Exact softmax-observable lag-delta key-bias shift: sum_nu [(cos(dl*th)-1)*bk_C + sin(dl*th)*bk_S]
        R16 = rope_rotate_half_rel_mat(ROT_NDIMS, angles, dl) - np.eye(ROT_NDIMS, dtype=np.float64)
        return inv_sr * (Qa[:ROT_NDIMS].T @ (R16 @ bk))
    raise ValueError(f"Unknown attention block: {block_name}")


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


def _match_inlayer_1to1_ffn(
    Wt: np.ndarray, At: np.ndarray, Wr: np.ndarray, Ar: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact within-layer 1-to-1 discrete permutation alignment (ZERO sign flipping or rescaling).

    Matches by |cos(A)| * |cos(W)| (exact mirror of `evaluate_assembled_full128_linf`), so any
    sign-flipped neuron still aligns to its true partner and is exposed with ~2*|theta| L_inf error.
    """
    m_l = Wt.shape[0]
    Au = At / np.maximum(np.linalg.norm(At, axis=1, keepdims=True), 1e-30)
    Wu = Wt / np.maximum(np.linalg.norm(Wt, axis=1, keepdims=True), 1e-30)
    Ae = Ar / np.maximum(np.linalg.norm(Ar, axis=1, keepdims=True), 1e-30)
    We = Wr / np.maximum(np.linalg.norm(Wr, axis=1, keepdims=True), 1e-30)

    S_a = Ae @ Au.T  # (rec, gt)
    S_w = We @ Wu.T  # (rec, gt)
    ov = np.abs(S_a) * np.abs(S_w)

    # Fast provably optimal check: if every GT column has a unique argmax rec row, it is exact 1-to-1!
    best_r = np.argmax(ov, axis=0)
    if len(set(best_r.tolist())) == m_l:
        perm_r = best_r.astype(np.int64)
    else:
        order_flat = np.argsort(-ov.ravel())
        used_r = np.zeros(m_l, dtype=bool)
        used_t = np.zeros(m_l, dtype=bool)
        perm_r = np.empty(m_l, dtype=np.int64)
        matched = 0
        for fi in order_flat:
            ri = int(fi // m_l)
            ti = int(fi % m_l)
            if used_r[ri] or used_t[ti]:
                continue
            used_r[ri] = True
            used_t[ti] = True
            perm_r[ti] = ri
            matched += 1
            if matched == m_l:
                break

    idx_t = np.arange(m_l)
    return perm_r, S_w[perm_r, idx_t], S_a[perm_r, idx_t], ov[perm_r, idx_t]


def evaluate_pythia70m_linf_p72(
    canon_rec: Dict[str, object],
    canon_gt: Dict[str, object],
    *,
    include_per_head: bool = True,
) -> Dict[str, object]:
    """Strict zero-continuous-ambiguity P-72 three-tier elementwise L_inf evaluation."""
    angles = rope_inv_freq_fp64(ROT_NDIMS, 10000.0)
    heads_gt = _extract_head_factors(canon_gt)
    heads_rec = _extract_head_factors(canon_rec)

    # ---- 1. Verify global 6-layer head assignment (48x48 signed M_OV cosine) ----
    flat_Mg = [heads_gt[l][h]["M_OV"] for l in range(L_LAYERS) for h in range(H_L)]
    flat_Mr = [heads_rec[l][h]["M_OV"] for l in range(L_LAYERS) for h in range(H_L)]
    cos_h_glob = np.array([[_cos(flat_Mg[i], flat_Mr[j]) for j in range(H_TOT)] for i in range(H_TOT)])
    used_hg = set()
    glob_h_exact = 0
    for _ in range(H_TOT):
        bv, bi, bj = -2.0, -1, -1
        for i in range(H_TOT):
            if cos_h_glob[i, 0] < -10.0:
                continue
            for j in range(H_TOT):
                if j in used_hg:
                    continue
                if cos_h_glob[i, j] > bv:
                    bv, bi, bj = cos_h_glob[i, j], i, j
        cos_h_glob[bi, :] = -20.0
        used_hg.add(bj)
        if (bi // H_L) == (bj // H_L):
            glob_h_exact += 1

    # ---- 2. Within-layer 1-to-1 head permutation (signed M_OV cosine, zero sign flip) ----
    head_perm: List[List[int]] = []
    head_ov_cos: List[List[float]] = []
    for l in range(L_LAYERS):
        used = set()
        perm_l = []
        cos_l = []
        for h in range(H_L):
            bj = max(
                (j for j in range(H_L) if j not in used),
                key=lambda j: _cos(heads_gt[l][h]["M_OV"], heads_rec[l][j]["M_OV"]),
            )
            used.add(bj)
            perm_l.append(int(bj))
            cos_l.append(float(_cos(heads_gt[l][h]["M_OV"], heads_rec[l][bj]["M_OV"])))
        head_perm.append(perm_l)
        head_ov_cos.append(cos_l)

    # ---- 3. Streaming per-block evaluation across all 45 attention invariant blocks ----
    attn_blocks = [k for k in ALL_BLOCK_NAMES if k not in ("W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum")]
    per_block: Dict[str, Dict[str, object]] = {}
    per_layer_max: List[Dict[str, object]] = [{"layer": int(l)} for l in range(L_LAYERS)]
    per_head_linf: List[Dict[str, object]] = []
    for l in range(L_LAYERS):
        for h in range(H_L):
            per_head_linf.append({
                "name": f"L{l}H{h}",
                "layer": int(l),
                "head_in_layer": int(h),
                "matched_rec_head": int(head_perm[l][h]),
                "ov_cos": float(head_ov_cos[l][h]),
            })

    # Cache worst-head N_stat & C_7 / bk_C7 diffs on the fly for B1-17 anti-correlation diagnostics
    err_N_by_head: List[np.ndarray] = []
    err_C7_by_head: List[np.ndarray] = []

    for bname in attn_blocks:
        ad_chunks: List[np.ndarray] = []
        gt_max_abs = 0.0
        best_glob = None
        qp_best = None
        bq_best = None
        is_qk_row = bname in QK_ROW_BLOCKS

        for l in range(L_LAYERS):
            best_ly = None
            for h in range(H_L):
                bj = head_perm[l][h]
                lbl = f"L{l}H{h}"
                gv = _compute_head_block(heads_gt[l][h], bname, angles)
                rv = _compute_head_block(heads_rec[l][bj], bname, angles)
                df = rv - gv
                if bname == "N_stat":
                    err_N_by_head.append(df)
                elif bname == "C_7":
                    err_C7_by_head.append(df)

                ad = np.abs(df)
                ad_chunks.append(ad.ravel())
                gt_max_abs = max(gt_max_abs, float(np.max(np.abs(gv))))
                info = _argmax_info(df, gv, l, lbl)
                per_head_linf[l * H_L + h][f"{bname}_max_abs"] = float(info["max_abs"])
                if best_ly is None or info["max_abs"] > best_ly["max_abs"]:
                    best_ly = info
                if best_glob is None or info["max_abs"] > best_glob["max_abs"]:
                    best_glob = info
                if is_qk_row:
                    i_qp = _argmax_info(df[:P_CENT], gv[:P_CENT], l, lbl)
                    i_bq = _argmax_info(df[P_CENT:], gv[P_CENT:], l, lbl)
                    if qp_best is None or i_qp["max_abs"] > qp_best["max_abs"]:
                        qp_best = i_qp
                    if bq_best is None or i_bq["max_abs"] > bq_best["max_abs"]:
                        bq_best = i_bq

            per_layer_max[l][bname] = float(best_ly["max_abs"])
            per_layer_max[l][f"{bname}_argmax"] = {"unit": best_ly["unit"], "index": best_ly["index"]}

        all_ad = np.concatenate(ad_chunks)
        rec_b: Dict[str, object] = {
            "max_abs": float(best_glob["max_abs"]),
            "med_abs": float(np.median(all_ad)),
            "p95_abs": float(np.percentile(all_ad, 95)),
            "p99_abs": float(np.percentile(all_ad, 99)),
            "gt_max_abs": float(gt_max_abs),
            "n_entries": int(all_ad.size),
            "argmax": {
                "layer": best_glob["layer"],
                "unit": best_glob["unit"],
                "index": best_glob["index"],
                "gt_val": best_glob["gt_val"],
                "rec_val": best_glob["rec_val"],
            },
        }
        if is_qk_row:
            rec_b["max_abs_Qp_rows"] = float(qp_best["max_abs"])
            rec_b["argmax_Qp_unit"] = qp_best["unit"]
            rec_b["max_abs_bq_row"] = float(bq_best["max_abs"])
            rec_b["argmax_bq_unit"] = bq_best["unit"]
        per_block[bname] = rec_b

    # ---- 4. Within-layer 1-to-1 FFN & Layer Bias Evaluation (ZERO sign flip or rescale!) ----
    ffn_u99_by_layer: List[int] = []
    ffn_u999_by_layer: List[int] = []
    ffn_sign_ok_W = 0
    ffn_sign_ok_A = 0
    min_cos_w = 1.0
    min_cos_a = 1.0

    ffn_chunks: Dict[str, List[Tuple[np.ndarray, np.ndarray, int, str]]] = {
        "W_eff": [],
        "b_eff": [],
        "A_eff": [],
        "c_p": [],
    }

    for l in range(L_LAYERS):
        ly_g = canon_gt["layers"][l]
        ly_r = canon_rec["layers"][l]
        Wt = ly_g["W_eff"]       # (2048, 511)
        At = ly_g["A_eff"].T     # (2048, 512)
        bt = ly_g["b_eff"]       # (2048,)
        Wr = ly_r["W_eff"]
        Ar = ly_r["A_eff"].T
        br = ly_r["b_eff"]

        perm_r, cw, ca, ov = _match_inlayer_1to1_ffn(Wt, At, Wr, Ar)
        c99 = int(np.sum(ov >= 0.99))
        c999 = int(np.sum(ov >= 0.999))
        ffn_u99_by_layer.append(c99)
        ffn_u999_by_layer.append(c999)
        ffn_sign_ok_W += int(np.sum(cw > 0.0))
        ffn_sign_ok_A += int(np.sum(ca > 0.0))
        min_cos_w = min(min_cos_w, float(np.min(cw)))
        min_cos_a = min(min_cos_a, float(np.min(ca)))

        per_layer_max[l]["ffn_u99"] = c99
        per_layer_max[l]["ffn_u999"] = c999

        lbl = f"L{l}"
        for k, df, gv in (
            ("W_eff", Wr[perm_r] - Wt, Wt),
            ("b_eff", br[perm_r] - bt, bt),
            ("A_eff", Ar[perm_r] - At, At),
            ("c_p", ly_r["c_U"] - ly_g["c_U"], ly_g["c_U"]),
        ):
            ffn_chunks[k].append((df, gv, l, lbl))
            info_l = _argmax_info(df, gv, l, lbl)
            per_layer_max[l][k] = float(info_l["max_abs"])
            per_layer_max[l][f"{k}_argmax"] = {"unit": info_l["unit"], "index": info_l["index"]}

    for k in ("W_eff", "b_eff", "A_eff", "c_p"):
        all_ad = np.concatenate([np.abs(df).ravel() for df, _, _, _ in ffn_chunks[k]])
        gt_max_abs = max(float(np.max(np.abs(gv))) for _, gv, _, _ in ffn_chunks[k])
        best_glob = None
        for df, gv, l_i, lbl in ffn_chunks[k]:
            info = _argmax_info(df, gv, l_i, lbl)
            if best_glob is None or info["max_abs"] > best_glob["max_abs"]:
                best_glob = info
        per_block[k] = {
            "max_abs": float(best_glob["max_abs"]),
            "med_abs": float(np.median(all_ad)),
            "p95_abs": float(np.percentile(all_ad, 95)),
            "p99_abs": float(np.percentile(all_ad, 99)),
            "gt_max_abs": float(gt_max_abs),
            "n_entries": int(all_ad.size),
            "argmax": {
                "layer": best_glob["layer"],
                "unit": best_glob["unit"],
                "index": best_glob["index"],
                "gt_val": best_glob["gt_val"],
                "rec_val": best_glob["rec_val"],
            },
        }

    # Global mean bias sum (1 scalar)
    cm_g = float(canon_gt["mean_bias_sum"])
    cm_r = float(canon_rec["mean_bias_sum"])
    cm_err = float(abs(cm_r - cm_g))
    per_block["c_mean_sum"] = {
        "max_abs": cm_err,
        "med_abs": cm_err,
        "p95_abs": cm_err,
        "p99_abs": cm_err,
        "gt_max_abs": float(abs(cm_g)),
        "n_entries": 1,
        "argmax": {
            "layer": 5,
            "unit": "global_mean_sum",
            "index": [0],
            "gt_val": cm_g,
            "rec_val": cm_r,
        },
    }

    # ---- 5. P-72 Three-Tier Canonical L_inf Summary + B1-17 Slow-RoPE Cancellation ----
    def _subset_max(keys: Sequence[str]) -> Dict[str, object]:
        bk = max(keys, key=lambda kk: float(per_block[kk]["max_abs"]))
        b = per_block[bk]
        return {
            "max_abs": float(b["max_abs"]),
            "block": bk,
            "argmax": b["argmax"],
            "blocks_included": list(keys),
        }

    tier1_core = [
        "M_OV", "W_eff", "A_eff", "b_eff", "c_p", "c_mean_sum",
        *(f"C_{nu}" for nu in range(6)),
        *(f"S_{nu}" for nu in range(6)),
    ]
    tier1_with_fast_bk = tier1_core + [*(f"bk_C{nu}" for nu in range(6)), *(f"bk_S{nu}" for nu in range(6))]
    tier2_operational = [*(f"M_{dl}" for dl in OPS_M_LAGS), *(f"bk_{dl}" for dl in OPS_BK_LAGS)]
    tier3_slow_rope = ["N_stat", "C_6", "S_6", "C_7", "S_7", "bk_C6", "bk_S6", "bk_C7", "bk_S7"]
    elementary_all = [
        "M_OV", "N_stat",
        *(f"C_{nu}" for nu in range(B_ROT)),
        *(f"S_{nu}" for nu in range(B_ROT)),
        *(f"bk_C{nu}" for nu in range(B_ROT)),
        *(f"bk_S{nu}" for nu in range(B_ROT)),
        "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum",
    ]
    operational_lag1 = ["M_OV", "M_0", "M_1", "bk_1", "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum"]
    operational_lag1024 = [
        "M_OV", *(f"M_{dl}" for dl in OPS_M_LAGS), *(f"bk_{dl}" for dl in OPS_BK_LAGS),
        "W_eff", "b_eff", "A_eff", "c_p", "c_mean_sum",
    ]

    # Exact B1-17 cancellation ratios (global & worst-head anti-correlation)
    def _safe_ratio(a: float, b: float) -> float:
        return float(a / max(b, 1e-30))

    worst_c7_hi = int(np.argmax([float(np.max(np.abs(e))) for e in err_C7_by_head]))
    eN_w = err_N_by_head[worst_c7_hi]
    eC7_w = err_C7_by_head[worst_c7_hi]
    eN_flat = eN_w.ravel()
    eC7_flat = eC7_w.ravel()
    n_std = float(np.linalg.norm(eN_flat)) * float(np.linalg.norm(eC7_flat))
    corr_N_C7_worst_head = float(np.dot(eN_flat, eC7_flat) / n_std) if n_std > 1e-30 else 0.0
    max_N_plus_C7 = float(np.max(np.abs(eN_w + eC7_w)))
    max_N_or_C7 = max(float(np.max(np.abs(eN_w))), float(np.max(np.abs(eC7_w))))

    b17_diag = {
        "theta_6": float(angles[6]),
        "theta_7": float(angles[7]),
        "Phi_7_at_N1024": float(angles[7] * 1023.0),
        "Phi_7_at_N2048": float(angles[7] * 2047.0),
        "Phi_6_at_N2048": float(angles[6] * 2047.0),
        "global_cancellation_ratios": {
            "C_7_over_M_0": _safe_ratio(per_block["C_7"]["max_abs"], per_block["M_0"]["max_abs"]),
            "C_7_over_M_1": _safe_ratio(per_block["C_7"]["max_abs"], per_block["M_1"]["max_abs"]),
            "C_7_over_M_1024": _safe_ratio(per_block["C_7"]["max_abs"], per_block["M_1024"]["max_abs"]),
            "S_7_over_M_1": _safe_ratio(per_block["S_7"]["max_abs"], per_block["M_1"]["max_abs"]),
            "S_7_over_M_1024": _safe_ratio(per_block["S_7"]["max_abs"], per_block["M_1024"]["max_abs"]),
            "N_stat_over_M_0": _safe_ratio(per_block["N_stat"]["max_abs"], per_block["M_0"]["max_abs"]),
            "N_stat_over_M_1": _safe_ratio(per_block["N_stat"]["max_abs"], per_block["M_1"]["max_abs"]),
            "bk_C7_over_bk_1": _safe_ratio(per_block["bk_C7"]["max_abs"], per_block["bk_1"]["max_abs"]),
            "bk_C7_over_bk_50": _safe_ratio(per_block["bk_C7"]["max_abs"], per_block["bk_50"]["max_abs"]),
            "bk_C7_over_bk_200": _safe_ratio(per_block["bk_C7"]["max_abs"], per_block["bk_200"]["max_abs"]),
            "bk_C7_over_bk_1024": _safe_ratio(per_block["bk_C7"]["max_abs"], per_block["bk_1024"]["max_abs"]),
            "bk_S7_over_bk_1": _safe_ratio(per_block["bk_S7"]["max_abs"], per_block["bk_1"]["max_abs"]),
            "bk_S7_over_bk_1024": _safe_ratio(per_block["bk_S7"]["max_abs"], per_block["bk_1024"]["max_abs"]),
        },
        "worst_C7_head_anticorrelation": {
            "head": f"L{worst_c7_hi // H_L}H{worst_c7_hi % H_L}",
            "head_max_abs_N_stat": float(np.max(np.abs(eN_w))),
            "head_max_abs_C_7": float(np.max(np.abs(eC7_w))),
            "head_max_abs_N_plus_C7": max_N_plus_C7,
            "sum_cancellation_factor": _safe_ratio(max_N_or_C7, max_N_plus_C7),
            "corr_err_N_stat_vs_C_7": corr_N_C7_worst_head,
        },
    }

    out = {
        "metric": "elementwise_max_abs_error_L_inf_P72_three_tier",
        "structure": {
            "head_exact_layers_global": int(glob_h_exact),
            "head_min_ov_cos": float(min(min(r) for r in head_ov_cos)),
            "ffn_total": M_TOT,
            "ffn_inlayer_1to1_u99": int(sum(ffn_u99_by_layer)),
            "ffn_inlayer_1to1_u999": int(sum(ffn_u999_by_layer)),
            "ffn_inlayer_u99_by_layer": ffn_u99_by_layer,
            "ffn_inlayer_u999_by_layer": ffn_u999_by_layer,
            "ffn_sign_acc_W": float(ffn_sign_ok_W / float(M_TOT)),
            "ffn_sign_acc_A": float(ffn_sign_ok_A / float(M_TOT)),
            "ffn_min_cos_W": float(min_cos_w),
            "ffn_min_cos_A": float(min_cos_a),
        },
        "p72_three_tier_summary": {
            "tier1_non_degenerate_core": _subset_max(tier1_core),
            "tier1_core_with_fast_bk": _subset_max(tier1_with_fast_bk),
            "tier2_operational_lag_quotient": _subset_max(tier2_operational),
            "tier3_slow_rope_diagnostics": _subset_max(tier3_slow_rope),
            "global_max_operational_lag1": _subset_max(operational_lag1),
            "global_max_operational_lag1024": _subset_max(operational_lag1024),
            "global_max_all_elementary": _subset_max(elementary_all),
            "global_max_all_50_blocks": _subset_max(ALL_BLOCK_NAMES),
        },
        "b17_slow_rope_cancellation": b17_diag,
        "per_block": per_block,
        "per_layer_max": per_layer_max,
    }
    if include_per_head:
        out["per_head_linf"] = per_head_linf
    return out


def _pure_np_forward_with_shifts(
    canon: Dict[str, object],
    U: np.ndarray,
    X0: np.ndarray,
    bk_stat_shifts: Sequence[np.ndarray],
    mean_bias_splits: Sequence[float],
) -> np.ndarray:
    """Pure-NumPy FP64 forward pass verifying static b_k shift & 1_512 bias split invariance."""
    B_sz, n, _ = X0.shape
    angles = rope_inv_freq_fp64(ROT_NDIMS, 10000.0)
    pos = np.arange(n, dtype=np.float64)
    freqs = np.outer(pos, angles)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos_n = np.cos(emb)[None, None, :, :]
    sin_n = np.sin(emb)[None, None, :, :]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    inv_s2 = 1.0 / math.sqrt(2.0)
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])

    states = np.array(X0, dtype=np.float64, copy=True)
    for l, ly in enumerate(canon["layers"]):
        xU = states @ U
        var = np.sum(xU * xU, axis=2, keepdims=True) / float(D_FULL)
        zU = xU / np.sqrt(var + EPS_LN)

        q = (zU @ ly["Q_eff"].T + ly["bq_eff"]).reshape(B_sz, n, H_L, R_HEAD).transpose(0, 2, 1, 3)
        k = (zU @ ly["K_eff"].T).reshape(B_sz, n, H_L, R_HEAD).transpose(0, 2, 1, 3)
        k[:, :, :, :ROT_NDIMS] += ly["bk_rot"][None, :, None, :]
        k[:, :, :, ROT_NDIMS:] += bk_stat_shifts[l][None, :, None, :]
        v = (zU @ ly["V_eff"].T).reshape(B_sz, n, H_L, R_HEAD).transpose(0, 2, 1, 3)

        q_rot, q_pass = q[:, :, :, :ROT_NDIMS], q[:, :, :, ROT_NDIMS:]
        k_rot, k_pass = k[:, :, :, :ROT_NDIMS], k[:, :, :, ROT_NDIMS:]
        q_half = np.concatenate([-q_rot[:, :, :, B_ROT:], q_rot[:, :, :, :B_ROT]], axis=-1)
        k_half = np.concatenate([-k_rot[:, :, :, B_ROT:], k_rot[:, :, :, :B_ROT]], axis=-1)
        q_full = np.concatenate([q_rot * cos_n + q_half * sin_n, q_pass], axis=-1)
        k_full = np.concatenate([k_rot * cos_n + k_half * sin_n, k_pass], axis=-1)

        scores = (q_full @ k_full.transpose(0, 1, 3, 2)) * inv_sr
        if mask is not None:
            scores[:, :, mask] = -np.inf
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores)
        w = ex / np.sum(ex, axis=-1, keepdims=True)
        ctx = (w @ v).transpose(0, 2, 1, 3).reshape(B_sz, n, D_FULL)
        att = ctx @ ly["O_eff"].T

        pre = zU @ ly["W_eff"].T + ly["b_eff"]
        act = 0.5 * pre * (1.0 + vec_erf(pre * inv_s2))
        ffn = act @ ly["A_eff"].T
        c_vec = U @ ly["c_U"] + float(mean_bias_splits[l])
        states = states + ffn + att + c_vec
    return states


def _apply_full_legal_gauge(canon_gt: Dict[str, object], seed: int = 20261207) -> Dict[str, object]:
    """Apply a random element of the full valid Transformer symmetry group to canonical GT:
      - Within-layer head permutation (S_8) & FFN neuron permutation (S_2048);
      - Per-head GL(64) OV change of basis;
      - Per-head 8-freq rotary similarity G_nu = alpha_nu * R_2(phi_nu) on (Q, bq, K, bk_rot);
      - Per-head GL(48) static Q/K change of basis on dims [16:64].
    """
    rng = np.random.default_rng(seed)

    def _rand_gl(dim: int) -> np.ndarray:
        A = rng.standard_normal((dim, dim))
        U_s, s_v, Vt_s = np.linalg.svd(A)
        # Keep condition number well-bounded (~4) so FP64 round-trip stays clean
        s_clean = rng.uniform(0.5, 2.0, size=dim)
        return (U_s * s_clean[None, :]) @ Vt_s

    new_layers: List[Dict[str, np.ndarray]] = []
    for l in range(L_LAYERS):
        ly = canon_gt["layers"][l]
        Ql = ly["Q_eff"].reshape(H_L, R_HEAD, P_CENT).copy()
        bql = ly["bq_eff"].reshape(H_L, R_HEAD).copy()
        Kl = ly["K_eff"].reshape(H_L, R_HEAD, P_CENT).copy()
        bkl = ly["bk_rot"].copy()
        Vl = ly["V_eff"].reshape(H_L, R_HEAD, P_CENT).copy()
        Ol = ly["O_eff"].reshape(D_FULL, H_L, R_HEAD).transpose(1, 0, 2).copy()  # (8, 512, 64)

        for h in range(H_L):
            # 1. GL(64) on (O_h, V_h)
            G_ov = _rand_gl(R_HEAD)
            Vl[h] = G_ov @ Vl[h]
            Ol[h] = Ol[h] @ np.linalg.inv(G_ov)

            # 2. 8-frequency rotary similarity G_nu = alpha_nu * R_2(phi_nu)
            for nu in range(B_ROT):
                alpha = float(rng.uniform(0.4, 2.5))
                phi = float(rng.uniform(0.0, 2.0 * math.pi))
                c, s = math.cos(phi), math.sin(phi)
                G2 = alpha * np.array([[c, -s], [s, c]], dtype=np.float64)
                G2_invT = (1.0 / alpha) * np.array([[c, -s], [s, c]], dtype=np.float64)
                idx = [nu, nu + B_ROT]
                Kl[h, idx, :] = G2 @ Kl[h, idx, :]
                bkl[h, idx] = G2 @ bkl[h, idx]
                Ql[h, idx, :] = G2_invT @ Ql[h, idx, :]
                bql[h, idx] = G2_invT @ bql[h, idx]

            # 3. GL(48) on static block [16:64]
            G_st = _rand_gl(R_STAT)
            G_st_invT = np.linalg.inv(G_st).T
            Kl[h, ROT_NDIMS:, :] = G_st @ Kl[h, ROT_NDIMS:, :]
            Ql[h, ROT_NDIMS:, :] = G_st_invT @ Ql[h, ROT_NDIMS:, :]
            bql[h, ROT_NDIMS:] = G_st_invT @ bql[h, ROT_NDIMS:]

        # 4. Within-layer head permutation S_8
        hp = rng.permutation(H_L)
        Ql, bql, Kl, bkl, Vl, Ol = Ql[hp], bql[hp], Kl[hp], bkl[hp], Vl[hp], Ol[hp]

        # 5. Within-layer FFN neuron permutation S_2048 (ZERO sign flip or scaling!)
        fp = rng.permutation(M_L)
        new_layers.append({
            "Q_eff": Ql.reshape(D_FULL, P_CENT),
            "bq_eff": bql.reshape(D_FULL),
            "K_eff": Kl.reshape(D_FULL, P_CENT),
            "bk_rot": bkl,
            "V_eff": Vl.reshape(D_FULL, P_CENT),
            "O_eff": Ol.transpose(1, 0, 2).reshape(D_FULL, D_FULL),
            "W_eff": ly["W_eff"][fp].copy(),
            "b_eff": ly["b_eff"][fp].copy(),
            "A_eff": ly["A_eff"][:, fp].copy(),
            "c_U": ly["c_U"].copy(),
        })

    return {
        "layers": new_layers,
        "mean_bias_sum": float(canon_gt["mean_bias_sum"]),
        "canon_param_count": CANON_PARAM_COUNT,
    }


def run_mandatory_selftests(canon_gt: Dict[str, object], U: np.ndarray) -> Dict[str, object]:
    """Run and strictly assert all 3 mandatory mathematical self-tests."""
    angles = rope_inv_freq_fp64(ROT_NDIMS, 10000.0)

    # Self-Test 1a: Exact algebraic lag identity across all 48 heads (M_delta & bk_delta)
    heads_gt = _extract_head_factors(canon_gt)
    alg_m_err = 0.0
    alg_bk_err = 0.0
    for l in range(L_LAYERS):
        for h in range(H_L):
            hf = heads_gt[l][h]
            Nt = _compute_head_block(hf, "N_stat", angles)
            Cs = [_compute_head_block(hf, f"C_{nu}", angles) for nu in range(B_ROT)]
            Ss = [_compute_head_block(hf, f"S_{nu}", angles) for nu in range(B_ROT)]
            bCs = [_compute_head_block(hf, f"bk_C{nu}", angles) for nu in range(B_ROT)]
            bSs = [_compute_head_block(hf, f"bk_S{nu}", angles) for nu in range(B_ROT)]
            for dl in (1, 50, 1024):
                M_dir = _compute_head_block(hf, f"M_{dl}", angles)
                M_sum = Nt + sum(math.cos(dl * th) * Cs[nu] + math.sin(dl * th) * Ss[nu] for nu, th in enumerate(angles))
                alg_m_err = max(alg_m_err, float(np.max(np.abs(M_dir - M_sum))))
                bk_dir = _compute_head_block(hf, f"bk_{dl}", angles)
                bk_sum = sum((math.cos(dl * th) - 1.0) * bCs[nu] + math.sin(dl * th) * bSs[nu] for nu, th in enumerate(angles))
                alg_bk_err = max(alg_bk_err, float(np.max(np.abs(bk_dir - bk_sum))))
    assert alg_m_err < 1e-14 and alg_bk_err < 1e-14, (alg_m_err, alg_bk_err)

    # Self-Test 1b: GT vs GT < 1e-14
    ev_gt = evaluate_pythia70m_linf_p72(canon_gt, canon_gt, include_per_head=False)
    gt_vs_gt_max = float(ev_gt["p72_three_tier_summary"]["global_max_all_50_blocks"]["max_abs"])
    assert gt_vs_gt_max < 1e-14, f"GT vs GT failed: {gt_vs_gt_max}"

    # Self-Test 2: Full legal gauge group invariance < 1e-12 (+ static b_k & 1_512 forward check)
    canon_gauged = _apply_full_legal_gauge(canon_gt, seed=20261207)
    ev_gauge = evaluate_pythia70m_linf_p72(canon_gauged, canon_gt, include_per_head=False)
    gauge_max = float(ev_gauge["p72_three_tier_summary"]["global_max_all_50_blocks"]["max_abs"])
    assert gauge_max < 1e-12, f"Gauge invariance failed: {gauge_max}"

    rng_f = np.random.default_rng(20261208)
    X_chk = rng_f.standard_normal((1, 8, D_FULL))
    zeros_bk = [np.zeros((H_L, R_STAT), dtype=np.float64) for _ in range(L_LAYERS)]
    orig_splits = [0.0] * (L_LAYERS - 1) + [float(canon_gt["mean_bias_sum"])]
    rand_bk = [rng_f.standard_normal((H_L, R_STAT)) * 5.0 for _ in range(L_LAYERS)]
    d_mean = rng_f.standard_normal(L_LAYERS - 1) * 3.0
    shifted_splits = list(d_mean) + [float(canon_gt["mean_bias_sum"]) - float(np.sum(d_mean))]
    y_ref = _pure_np_forward_with_shifts(canon_gt, U, X_chk, zeros_bk, orig_splits)
    y_gauged_shifted = _pure_np_forward_with_shifts(canon_gauged, U, X_chk, rand_bk, shifted_splits)
    fwd_gauge_shift_max = float(np.max(np.abs(y_gauged_shifted - y_ref)))
    assert fwd_gauge_shift_max < 1e-12, f"Static b_k / 1_512 / full gauge forward invariance failed: {fwd_gauge_shift_max}"

    # Self-Test 3: Single FFN neuron sign-flip negative trap (ZERO sign-flipping / rescaling!)
    canon_flip = {
        "layers": [{k: v.copy() for k, v in ly.items()} for ly in canon_gt["layers"]],
        "mean_bias_sum": float(canon_gt["mean_bias_sum"]),
        "canon_param_count": CANON_PARAM_COUNT,
    }
    expected_flip_linf = float(2.0 * np.max(np.abs(canon_gt["layers"][0]["W_eff"][0])))
    canon_flip["layers"][0]["W_eff"][0] *= -1.0
    ev_flip = evaluate_pythia70m_linf_p72(canon_flip, canon_gt, include_per_head=False)
    flip_w_max = float(ev_flip["per_block"]["W_eff"]["max_abs"])
    flip_sgn_w = float(ev_flip["structure"]["ffn_sign_acc_W"])
    assert abs(flip_w_max - expected_flip_linf) < 1e-14, (flip_w_max, expected_flip_linf)
    assert flip_w_max > 0.1 and flip_sgn_w < 1.0, (flip_w_max, flip_sgn_w)

    return {
        "pass": True,
        "test1_gt_vs_gt": {
            "global_max_all_50_blocks": gt_vs_gt_max,
            "alg_identity_M_delta_max_abs": alg_m_err,
            "alg_identity_bk_delta_max_abs": alg_bk_err,
            "threshold": 1e-14,
            "pass": True,
        },
        "test2_full_valid_gauge_group_invariance": {
            "global_max_all_50_blocks": gauge_max,
            "full_gauge_plus_static_bk_plus_1_512_forward_max_abs": fwd_gauge_shift_max,
            "threshold": 1e-12,
            "symmetries_applied": [
                "within_layer_S8_head_perm",
                "within_layer_S2048_ffn_perm",
                "per_head_GL64_OV",
                "per_head_8freq_rotary_similarity_alpha_R2",
                "per_head_GL48_static_QK",
                "static_bk_shift_forward_check",
                "early_layer_1_512_bias_split_forward_check",
            ],
            "pass": True,
        },
        "test3_single_ffn_sign_flip_trap": {
            "flipped_unit": "L0N0 (W_eff row negated)",
            "expected_2x_max_abs": expected_flip_linf,
            "observed_W_eff_max_abs": flip_w_max,
            "exact_match_diff": float(abs(flip_w_max - expected_flip_linf)),
            "observed_ffn_sign_acc_W": flip_sgn_w,
            "pass": True,
        },
    }


def verify_frozen_code_unchanged() -> Dict[str, str]:
    actual = {}
    for fname, exp_sha in EXPECTED_FROZEN_CODE_SHA256.items():
        p = ROOT / fname
        got = sha256_file(p)
        if got != exp_sha:
            raise AssertionError(f"Frozen file {fname} SHA-256 mismatch: {got} != {exp_sha}")
        actual[fname] = got
    return actual


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    args = ap.parse_args()

    t0 = time.perf_counter()
    # 1. Compliance & AST self-audit (zero >64-bit, zero scipy, 0 AST violations)
    rt_info = audit_ieee754_runtime("online_fp64_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)
    ast_self = audit_static_ast([Path(__file__)], mode="fp64", forbid_scipy=True, forbid_ctypes=True)
    assert not ast_self["hp_violations"] and not ast_self["fp32_violations"] and not ast_self["leak_violations"], ast_self
    frozen_code_sha = verify_frozen_code_unchanged()

    weights_dir = ROOT / "weights_pythia70m"
    res_dir = ROOT / "results"
    U = helmert_basis_fp64(D_FULL)
    canon_gt, weight_sha = load_gt_canonical_fp64(weights_dir, U)

    print("[P-72 L_inf] Running 3 mandatory mathematical self-tests...")
    t_st = time.perf_counter()
    selftests = run_mandatory_selftests(canon_gt, U)
    print(
        f"  [Self-Tests PASS in {time.perf_counter() - t_st:.2f}s] "
        f"GT_vs_GT={selftests['test1_gt_vs_gt']['global_max_all_50_blocks']:.3e}, "
        f"Gauge={selftests['test2_full_valid_gauge_group_invariance']['global_max_all_50_blocks']:.3e} "
        f"(fwd+bk+1_512={selftests['test2_full_valid_gauge_group_invariance']['full_gauge_plus_static_bk_plus_1_512_forward_max_abs']:.3e}), "
        f"SignFlipTrap={selftests['test3_single_ffn_sign_flip_trap']['observed_W_eff_max_abs']:.6f}"
    )

    for seed in args.seeds:
        t_s = time.perf_counter()
        ckpt_path = res_dir / f"stage4_seed{seed}.npz"
        canon_rec, ckpt_meta = verify_and_load_canon_npz(ckpt_path)
        ev = evaluate_pythia70m_linf_p72(canon_rec, canon_gt, include_per_head=True)
        elapsed_s = time.perf_counter() - t_s

        payload = {
            "seed": int(seed),
            "evaluator": "eval_posthoc_three_tier_linf.py",
            "evaluator_sha256": sha256_file(Path(__file__)),
            "taxonomy": "P-72 Three-Tier Canonical L_inf (strict zero-continuous-ambiguity, zero sign-flipping)",
            "elapsed_sec": elapsed_s,
            "peak_rss_mb": get_peak_rss_mb(),
            "compliance": {
                "runtime_ieee754": rt_info,
                "ast_self_fp64": ast_self,
                "frozen_10_files_verified": True,
                "frozen_10_files_sha256": frozen_code_sha,
                "weights_sha256": weight_sha,
            },
            "checkpoint_integrity": ckpt_meta,
            "mandatory_selftests": selftests,
            **ev,
        }
        out_path = res_dir / f"e2e_seed{seed}_linf.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        s3 = ev["p72_three_tier_summary"]
        b17 = ev["b17_slow_rope_cancellation"]
        pb = ev["per_block"]
        print(f"\n=== [Seed {seed}] Strict P-72 L_inf Saved -> {out_path.name} ({elapsed_s:.2f}s) ===")
        print(f"  Ckpt: {ckpt_meta['size_bytes']} B | SHA-256: {ckpt_meta['sha256'][:16]}... | Params: {ckpt_meta['param_count']}")
        print(
            f"  Structure: Heads={ev['structure']['head_exact_layers_global']}/48 (min_ov_cos={ev['structure']['head_min_ov_cos']:.10f}) | "
            f"FFN u999={ev['structure']['ffn_inlayer_1to1_u999']}/12288 | "
            f"Signs W/A={ev['structure']['ffn_sign_acc_W']*100:.2f}%/{ev['structure']['ffn_sign_acc_A']*100:.2f}%"
        )
        print(f"  Tier I  (Core)       : max={s3['tier1_non_degenerate_core']['max_abs']:.3e} ({s3['tier1_non_degenerate_core']['block']} @ {s3['tier1_non_degenerate_core']['argmax']['unit']})")
        print(f"  Tier I+ (+fast bk)   : max={s3['tier1_core_with_fast_bk']['max_abs']:.3e} ({s3['tier1_core_with_fast_bk']['block']} @ {s3['tier1_core_with_fast_bk']['argmax']['unit']})")
        print(f"  Tier II (Op Lag)     : max={s3['tier2_operational_lag_quotient']['max_abs']:.3e} ({s3['tier2_operational_lag_quotient']['block']} @ {s3['tier2_operational_lag_quotient']['argmax']['unit']})")
        print(f"  Tier III(Slow RoPE)  : max={s3['tier3_slow_rope_diagnostics']['max_abs']:.3e} ({s3['tier3_slow_rope_diagnostics']['block']} @ {s3['tier3_slow_rope_diagnostics']['argmax']['unit']})")
        print(
            f"  Key Blocks max_abs   : M_OV={pb['M_OV']['max_abs']:.3e}, W={pb['W_eff']['max_abs']:.3e}, "
            f"A={pb['A_eff']['max_abs']:.3e}, b={pb['b_eff']['max_abs']:.3e}, "
            f"c_p={pb['c_p']['max_abs']:.3e}, c_mean={pb['c_mean_sum']['max_abs']:.3e}"
        )
        print(
            f"  Op Lags max_abs      : M_0={pb['M_0']['max_abs']:.3e}, M_1={pb['M_1']['max_abs']:.3e}, "
            f"M_50={pb['M_50']['max_abs']:.3e}, M_1024={pb['M_1024']['max_abs']:.3e} | "
            f"bk_1={pb['bk_1']['max_abs']:.3e}, bk_50={pb['bk_50']['max_abs']:.3e}, bk_1024={pb['bk_1024']['max_abs']:.3e}"
        )
        print(
            f"  Slow RoPE & B1-17    : N_stat={pb['N_stat']['max_abs']:.3e}, C_7={pb['C_7']['max_abs']:.3e}, "
            f"S_7={pb['S_7']['max_abs']:.3e}, bk_C7={pb['bk_C7']['max_abs']:.3e}, bk_S7={pb['bk_S7']['max_abs']:.3e} | "
            f"C_7/M_1={b17['global_cancellation_ratios']['C_7_over_M_1']:.2f}x, "
            f"bk_C7/bk_1={b17['global_cancellation_ratios']['bk_C7_over_bk_1']:.2f}x, "
            f"corr(N,C7)={b17['worst_C7_head_anticorrelation']['corr_err_N_stat_vs_C_7']:.4f}"
        )

    print(f"\n[All Done] Total={time.perf_counter() - t0:.2f}s | Peak RSS={get_peak_rss_mb():.1f} MiB")


if __name__ == "__main__":
    main()
