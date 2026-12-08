"""7-Dimensional Structural Weight Pathology Analyzer (RQ3: Real vs. Isomorphic Random Pythia-14M).

Strictly post-hoc / diagnostic tool measuring all 7 structural dimensions identically across:
  - Real `EleutherAI/pythia-14m` (Corner A)
  - `Rand-MatchedRMS` (Corner B, slow RoPE base=10000, per-logical-tensor RMS matched)
  - `Rand-FastRoPE` (Corner C, identical weights to Corner B, fast RoPE base=16)
  - `Rand-StdInit` (Official GPT-NeoX std=0.02, res=0.02/sqrt(12), slow RoPE base=10000)
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

D_FULL = 128
P_CENT = 127
L_LAYERS = 6
H_L = 4
H_TOT = 24
R_HEAD = 32
B_ROT = 4
M_L = 512
M_TOT = 3072
EPS_LN = 1e-5


def helmert_basis_fp64(d: int = D_FULL) -> np.ndarray:
    p = d - 1
    U = np.zeros((d, p), dtype=np.float64)
    for j in range(p):
        k = j + 1
        U[:k, j] = 1.0 / math.sqrt(k * (k + 1))
        U[k, j] = -k / math.sqrt(k * (k + 1))
    return U


def read_safetensors_fp64(path: Path) -> Dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        out: Dict[str, np.ndarray] = {}
        dt_map = {"F16": np.float16, "F32": np.float32, "F64": np.float64}
        for k, info in header.items():
            if k == "__metadata__":
                continue
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = np.frombuffer(f.read(off1 - off0), dtype=dt_map[info["dtype"]]).reshape(info["shape"])
            out[k] = raw.astype(np.float32).astype(np.float64)
    return out


def _forward_fp64(w: Dict[str, np.ndarray], angles: tuple, X_bnd: np.ndarray, pert_scale: float = 0.0, pert_seed: int = 0) -> np.ndarray:
    """Clean FP64 forward pass (optional isotropic weight perturbation for Dim-7 low-scale amplification)."""
    rng_p = np.random.default_rng(pert_seed) if pert_scale > 0.0 else None
    B, n, d = X_bnd.shape
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
    pos = np.arange(n, dtype=np.float64)
    cs = [(np.cos(pos * th)[None, None, :], np.sin(pos * th)[None, None, :]) for th in angles]
    erf_v = np.vectorize(math.erf)
    h = X_bnd.astype(np.float64, copy=True)

    def _get(key: str) -> np.ndarray:
        arr = w[key]
        if rng_p is None:
            return arr
        return arr + rng_p.standard_normal(arr.shape) * (pert_scale * max(float(np.sqrt(np.mean(arr * arr))), 1e-6))

    for l_idx in range(L_LAYERS):
        pfx = f"gpt_neox.layers.{l_idx}"
        mu = np.mean(h, axis=-1, keepdims=True)
        hc = h - mu
        base = hc / np.sqrt(np.mean(hc * hc, axis=-1, keepdims=True) + EPS_LN)

        za = base * _get(f"{pfx}.input_layernorm.weight") + _get(f"{pfx}.input_layernorm.bias")
        qkv = za @ _get(f"{pfx}.attention.query_key_value.weight").T + _get(f"{pfx}.attention.query_key_value.bias")
        qkv_h = qkv.reshape(B, n, H_L, 3 * R_HEAD)
        if n == 1:
            ctx = qkv_h[..., 2 * R_HEAD :].reshape(B, n, d)
        else:
            q = qkv_h[..., :R_HEAD].transpose(0, 2, 1, 3).copy()
            k = qkv_h[..., R_HEAD : 2 * R_HEAD].transpose(0, 2, 1, 3).copy()
            v = qkv_h[..., 2 * R_HEAD :].transpose(0, 2, 1, 3)
            for nu, (co, si) in enumerate(cs):
                qa, qb = q[..., nu].copy(), q[..., nu + 4].copy()
                q[..., nu], q[..., nu + 4] = co * qa - si * qb, si * qa + co * qb
                ka, kb = k[..., nu].copy(), k[..., nu + 4].copy()
                k[..., nu], k[..., nu + 4] = co * ka - si * kb, si * ka + co * kb
            sc = (q @ k.swapaxes(-1, -2)) * inv_sr
            sc[:, :, mask] = -np.inf
            ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
            att_w = ex / np.sum(ex, axis=-1, keepdims=True)
            ctx = (att_w @ v).transpose(0, 2, 1, 3).reshape(B, n, d)
        att = ctx @ _get(f"{pfx}.attention.dense.weight").T + _get(f"{pfx}.attention.dense.bias")

        zf = base * _get(f"{pfx}.post_attention_layernorm.weight") + _get(f"{pfx}.post_attention_layernorm.bias")
        pre = zf @ _get(f"{pfx}.mlp.dense_h_to_4h.weight").T + _get(f"{pfx}.mlp.dense_h_to_4h.bias")
        act = 0.5 * pre * (1.0 + erf_v(pre / math.sqrt(2.0)))
        ffn = act @ _get(f"{pfx}.mlp.dense_4h_to_h.weight").T + _get(f"{pfx}.mlp.dense_4h_to_h.bias")
        h = h + att + ffn
    return h


def analyze_backbone_pathology(weights_dir: Path, seed: int = 2026) -> Dict[str, object]:
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    w = read_safetensors_fp64(weights_dir / "model.safetensors")
    U = helmert_basis_fp64(D_FULL)
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    rot_base = float(cfg["rotary_emb_base"])
    angles = tuple(1.0 / (rot_base ** (2.0 * i / 8.0)) for i in range(4))

    rng = np.random.default_rng(seed)
    Z_q = rng.standard_normal((2000, P_CENT))
    Z_q *= math.sqrt(D_FULL) / np.linalg.norm(Z_q, axis=1, keepdims=True)
    Z_k1 = rng.standard_normal((2000, P_CENT))
    Z_k1 *= math.sqrt(D_FULL) / np.linalg.norm(Z_k1, axis=1, keepdims=True)
    Z_k2 = rng.standard_normal((2000, P_CENT))
    Z_k2 *= math.sqrt(D_FULL) / np.linalg.norm(Z_k2, axis=1, keepdims=True)

    head_logit_diff_stds = []
    head_r99 = []
    head_s3_share = []
    head_s3_sv_ratio = []
    head_bq_over_qp_rot3 = []
    head_bq_over_qp_all = []
    head_names = []
    M_ov_list = []
    W_all, b_all, A_all = [], [], []
    layer_ap_pairs = []
    ap_units_total = 0

    for l_idx in range(L_LAYERS):
        pfx = f"gpt_neox.layers.{l_idx}"
        ga, ba = w[f"{pfx}.input_layernorm.weight"], w[f"{pfx}.input_layernorm.bias"]
        gm, bm = w[f"{pfx}.post_attention_layernorm.weight"], w[f"{pfx}.post_attention_layernorm.bias"]
        Wqkv = w[f"{pfx}.attention.query_key_value.weight"].reshape(H_L, 3 * R_HEAD, D_FULL)
        bqkv = w[f"{pfx}.attention.query_key_value.bias"].reshape(H_L, 3 * R_HEAD)
        Wo = w[f"{pfx}.attention.dense.weight"]
        W1, b1 = w[f"{pfx}.mlp.dense_h_to_4h.weight"], w[f"{pfx}.mlp.dense_h_to_4h.bias"]
        W2 = w[f"{pfx}.mlp.dense_4h_to_h.weight"]

        for h in range(H_L):
            sl = slice(h * R_HEAD, (h + 1) * R_HEAD)
            Wq, Wk, Wv = Wqkv[h, :R_HEAD], Wqkv[h, R_HEAD:2*R_HEAD], Wqkv[h, 2*R_HEAD:]
            bq_h = bqkv[h, :R_HEAD] + Wq @ ba
            bk_h = bqkv[h, R_HEAD:2*R_HEAD] + Wk @ ba
            Q_p = (Wq * ga[None, :]) @ U
            K_p = (Wk * ga[None, :]) @ U
            V_p = (Wv * ga[None, :]) @ U
            O_h = Wo[:, sl].T
            M_ov = O_h.T @ V_p
            M_ov_list.append(M_ov)

            # Dim 1: True softmax logit difference l(q, k1; lag=1) - l(q, k2; lag=0) (bk_stat cancels!)
            q_v = Z_q @ Q_p.T + bq_h[None, :]
            k1_v = Z_k1 @ K_p.T + bk_h[None, :]
            k2_v = Z_k2 @ K_p.T + bk_h[None, :]
            k1_rot = k1_v.copy()
            for nu, th in enumerate(angles):
                c, s = math.cos(th), math.sin(th)
                ka, kb = k1_v[:, nu], k1_v[:, nu + 4]
                k1_rot[:, nu] = c * ka - s * kb
                k1_rot[:, nu + 4] = s * ka + c * kb
            diff_l = np.sum(q_v * (k1_rot - k2_v), axis=1) * inv_sr
            head_logit_diff_stds.append(float(np.std(diff_l)))

            # Dim 2: M_OV effective rank r99
            sv = np.linalg.svd(M_ov, compute_uv=False)
            cum_e = np.cumsum(sv * sv) / max(float(np.sum(sv * sv)), 1e-30)
            head_r99.append(int(np.searchsorted(cum_e, 0.99) + 1))

            # Dim 3: Slow-RoPE energy, rank-1 ratio, ||bq||/||Q_p||
            Qa = np.column_stack([Q_p, bq_h])
            S3 = inv_sr * (np.outer(Qa[3], K_p[7]) - np.outer(Qa[7], K_p[3]))
            Nst = inv_sr * (Qa[8:].T @ K_p[8:])
            M0 = Nst + sum(
                inv_sr * (np.outer(Qa[nu], K_p[nu]) + np.outer(Qa[nu + 4], K_p[nu + 4]))
                for nu in range(4)
            )
            head_s3_share.append(float(np.linalg.norm(S3) / max(float(np.linalg.norm(M0)), 1e-30)))
            sv_s3 = np.linalg.svd(S3, compute_uv=False)
            head_s3_sv_ratio.append(float(sv_s3[0] / max(sv_s3[1], 1e-30)))
            head_bq_over_qp_rot3.append(float(np.linalg.norm(bq_h[[3, 7]]) / max(float(np.linalg.norm(Q_p[[3, 7]])), 1e-30)))
            head_bq_over_qp_all.append(float(np.linalg.norm(bq_h) / max(float(np.linalg.norm(Q_p)), 1e-30)))
            head_names.append(f"L{l_idx}H{h}")

        W_p = (W1 * gm[None, :]) @ U
        b_eff = b1 + W1 @ bm
        A_full = W2.T
        W_all.append(W_p)
        b_all.append(b_eff)
        A_all.append(A_full)

        # Dim 5: Anti-parallel FFN pairs (cos(w_i, w_j) <= -0.75)
        wn = W_p / np.maximum(np.linalg.norm(W_p, axis=1, keepdims=True), 1e-30)
        G_cos = wn @ wn.T
        iu, ju = np.where(np.triu(G_cos, k=1) <= -0.75)
        ap_set = set(iu.tolist()) | set(ju.tolist())
        ap_units_total += len(ap_set)
        layer_ap_pairs.append({"layer": l_idx, "n_pairs_ov75": int(len(iu)), "n_units_ov75": int(len(ap_set))})

    # Also measure max pairwise |cos(M_OV_i, M_OV_j)| across all 24 heads
    max_ov_pair_cos = 0.0
    max_ov_pair = ""
    for i in range(H_TOT):
        for j in range(i + 1, H_TOT):
            c_ij = abs(float(np.sum(M_ov_list[i] * M_ov_list[j]) / (np.linalg.norm(M_ov_list[i]) * np.linalg.norm(M_ov_list[j]))))
            if c_ij > max_ov_pair_cos:
                max_ov_pair_cos = c_ij
                max_ov_pair = f"{head_names[i]}-{head_names[j]}"

    W_all_m = np.vstack(W_all)
    b_all_v = np.concatenate(b_all)
    A_all_m = np.vstack(A_all)
    ffn_strength = np.linalg.norm(A_all_m, axis=1) * np.linalg.norm(W_all_m, axis=1)
    ffn_ratio_max_min = float(np.max(ffn_strength) / max(float(np.min(ffn_strength)), 1e-30))
    ffn_ratio_p99_p01 = float(np.percentile(ffn_strength, 99) / max(float(np.percentile(ffn_strength, 1)), 1e-30))

    pre_p = Z_q[:400] @ W_all_m.T + b_all_v[None, :]
    erf_v = np.vectorize(math.erf)
    cdf = 0.5 * (1.0 + erf_v(pre_p / math.sqrt(2.0)))
    pdf = np.exp(-0.5 * pre_p * pre_p) / math.sqrt(2.0 * math.pi)
    gp_rms = np.sqrt(np.mean((cdf + pre_p * pdf) ** 2, axis=0))
    s3_proxy = ffn_strength * gp_rms

    # Dim 7: Low-scale LayerNorm cascade amplification (sc=0.02 vs sc=1.0 under 1e-3 relative param noise)
    X_hi = rng.standard_normal((4, 16, D_FULL)) * 1.0
    X_lo = rng.standard_normal((4, 16, D_FULL)) * 0.02
    Y_hi = _forward_fp64(w, angles, X_hi, pert_scale=0.0)
    Y_hi_p = _forward_fp64(w, angles, X_hi, pert_scale=1e-3, pert_seed=seed + 77)
    Y_lo = _forward_fp64(w, angles, X_lo, pert_scale=0.0)
    Y_lo_p = _forward_fp64(w, angles, X_lo, pert_scale=1e-3, pert_seed=seed + 77)
    rel_hi = float(np.linalg.norm(Y_hi_p - Y_hi) / max(float(np.linalg.norm(Y_hi)), 1e-30))
    rel_lo = float(np.linalg.norm(Y_lo_p - Y_lo) / max(float(np.linalg.norm(Y_lo)), 1e-30))

    return {
        "config": {"rotary_emb_base": rot_base, "angles": list(angles)},
        "dim1_softmax_logit_diff_std": {
            "min": float(min(head_logit_diff_stds)),
            "med": float(np.median(head_logit_diff_stds)),
            "max": float(max(head_logit_diff_stds)),
            "argmax": head_names[int(np.argmax(head_logit_diff_stds))],
        },
        "dim2_head_ov_r99": {
            "min": int(min(head_r99)),
            "med": float(np.median(head_r99)),
            "max": int(max(head_r99)),
            "argmin": head_names[int(np.argmin(head_r99))],
            "n_low_rank_lt25": int(sum(1 for x in head_r99 if x < 25)),
            "max_pair_ov_abs_cos": max_ov_pair_cos,
            "max_pair_ov_names": max_ov_pair,
        },
        "dim3_slow_rope_and_bq_anomaly": {
            "s3_share_med": float(np.median(head_s3_share)),
            "s3_share_max": float(max(head_s3_share)),
            "s3_sv1_over_sv2_med": float(np.median(head_s3_sv_ratio)),
            "s3_sv1_over_sv2_max": float(max(head_s3_sv_ratio)),
            "bq_over_qp_rot3_med": float(np.median(head_bq_over_qp_rot3)),
            "bq_over_qp_rot3_max": float(max(head_bq_over_qp_rot3)),
            "bq_over_qp_rot3_argmax": head_names[int(np.argmax(head_bq_over_qp_rot3))],
            "bq_over_qp_all_max": float(max(head_bq_over_qp_all)),
        },
        "dim4_ffn_heavy_tail_and_bias": {
            "strength_max_over_min": ffn_ratio_max_min,
            "strength_p99_over_p01": ffn_ratio_p99_p01,
            "b_eff_min": float(np.min(b_all_v)),
            "b_eff_p05": float(np.percentile(b_all_v, 5)),
            "b_eff_med": float(np.median(b_all_v)),
            "b_eff_max": float(np.max(b_all_v)),
        },
        "dim5_antiparallel_ffn_ov75": {
            "total_pairs": int(sum(x["n_pairs_ov75"] for x in layer_ap_pairs)),
            "total_units": int(ap_units_total),
            "per_layer": layer_ap_pairs,
        },
        "dim6_stage3_col_span_proxy": {
            "max_over_min": float(np.max(s3_proxy) / max(float(np.min(s3_proxy)), 1e-30)),
            "p99_over_p01": float(np.percentile(s3_proxy, 99) / max(float(np.percentile(s3_proxy, 1)), 1e-30)),
        },
        "dim7_lowscale_ln_cascade": {
            "rel_err_sc100_at_1e3_pert": rel_hi,
            "rel_err_sc002_at_1e3_pert": rel_lo,
            "amp_ratio_sc002_over_sc100": float(rel_lo / max(rel_hi, 1e-30)),
        },
    }


def main() -> None:
    targets = {
        "real_pythia14m": Path("weights_pythia14m"),
        "rand_matched_rms": Path("random_targets/rand_matched_rms"),
        "rand_fast_rope": Path("random_targets/rand_fast_rope"),
        "rand_std_init": Path("random_targets/rand_std_init"),
    }
    out = {}
    for name, wdir in targets.items():
        if (wdir / "model.safetensors").exists():
            out[name] = analyze_backbone_pathology(wdir)
            s = out[name]
            print(
                f"[{name:16s}] d1_logit_med/max={s['dim1_softmax_logit_diff_std']['med']:.2f}/{s['dim1_softmax_logit_diff_std']['max']:.2f} | "
                f"d2_r99_min={s['dim2_head_ov_r99']['min']} (pair={s['dim2_head_ov_r99']['max_pair_ov_abs_cos']:.3f}) | "
                f"d3_s3_med/max={s['dim3_slow_rope_and_bq_anomaly']['s3_share_med']:.2f}/{s['dim3_slow_rope_and_bq_anomaly']['s3_share_max']:.2f} "
                f"sv1/2={s['dim3_slow_rope_and_bq_anomaly']['s3_sv1_over_sv2_med']:.1f} bq/qp3_max={s['dim3_slow_rope_and_bq_anomaly']['bq_over_qp_rot3_max']:.2f} | "
                f"d4_tail={s['dim4_ffn_heavy_tail_and_bias']['strength_max_over_min']:.1f}x b_min={s['dim4_ffn_heavy_tail_and_bias']['b_eff_min']:+.2f} | "
                f"d5_ap={s['dim5_antiparallel_ffn_ov75']['total_pairs']}p/{s['dim5_antiparallel_ffn_ov75']['total_units']}u | "
                f"d6_span={s['dim6_stage3_col_span_proxy']['max_over_min']:.1f}x | "
                f"d7_amp={s['dim7_lowscale_ln_cascade']['amp_ratio_sc002_over_sc100']:.2f}x"
            )
    Path("results").mkdir(exist_ok=True)
    Path("results/rq3_7d_weight_pathology_profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
