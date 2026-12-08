"""Strictly Isolated Post-Hoc End-to-End Evaluator for Real EleutherAI/pythia-70m (L3 Acceptance).

Track 1B-70M (`iter_01_pythia70m_fp64_e2e_l3`).
Called ONLY AFTER all black-box recovery stages have completed, parameters are frozen, and
the recovery oracle has been destroyed.

Evaluates ALL `TRACK_SPEC.md` §3.2 Strict L3 metrics:
  1. Complete 18,872,059 canonical parameter equivalence across all 6 layers:
     - 48/48 heads (exact layer accuracy, M_OV, M_0/1/50/200/1024, 8-freq C_0..7 & S_0..7,
       bk_1/50/1024, 48D N_stat)
     - 12,288/12,288 FFN neurons (exact recall, exact signs, exact 6-layer accuracy, W_eff, b_eff, A_eff)
     - All layer biases U^T c_0..4 + global mean bias sum
     - Overall & median canonical parameter relative error
  2. Independent unseen multi-length, multi-distribution functional equivalence (X_6 in FP64):
     - sc=1.0 (n in {1, 2, 16, 64, 128, 256})
     - mean_shift (n in {1, 16, 64, 128, 256})
     - long RoPE (n in {512, 1024})
     - small_var sc=0.02 (n in {1, 16, 64, 128, 256})
  3. Strictly post-hoc RealTok (`embed_in`, n in {1, 16, 64, 128, 256}) X_6 relative error
     AND post-hoc `Final LN + embed_out` Top-1 / Top-5 exact match!
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from common_fp64 import (
    forward_canonical_pythia70m,
    helmert_basis,
    rope_inv_freq,
    rope_rotate_half_rel_mat,
)
from target_real_pythia70m_fp64 import RealPythia70MFP64Oracle


def load_gt_full_posthoc(weights_dir: Path, U: np.ndarray) -> Dict[str, object]:
    st_path = weights_dir / "model.safetensors"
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

    L, d, p, H_l, r = 6, 512, 511, 8, 64
    layers = []
    mean_bias_sum = 0.0
    for l in range(L):
        pfx = f"gpt_neox.layers.{l}"
        ag = get_t(f"{pfx}.input_layernorm.weight")
        ab = get_t(f"{pfx}.input_layernorm.bias")
        fg = get_t(f"{pfx}.post_attention_layernorm.weight")
        fb = get_t(f"{pfx}.post_attention_layernorm.bias")
        qkv_w = get_t(f"{pfx}.attention.query_key_value.weight").reshape(H_l, 3, r, d)
        qkv_b = get_t(f"{pfx}.attention.query_key_value.bias").reshape(H_l, 3, r)
        dense_w = get_t(f"{pfx}.attention.dense.weight")
        dense_b = get_t(f"{pfx}.attention.dense.bias")
        fc_in_w = get_t(f"{pfx}.mlp.dense_h_to_4h.weight")
        fc_in_b = get_t(f"{pfx}.mlp.dense_h_to_4h.bias")
        fc_out_w = get_t(f"{pfx}.mlp.dense_4h_to_h.weight")
        fc_out_b = get_t(f"{pfx}.mlp.dense_4h_to_h.bias")

        DaU = ag[:, None] * U
        DfU = fg[:, None] * U
        W_Q = qkv_w[:, 0, :, :].reshape(d, d)
        W_K = qkv_w[:, 1, :, :].reshape(d, d)
        W_V = qkv_w[:, 2, :, :].reshape(d, d)
        b_Q = qkv_b[:, 0, :].reshape(d)
        b_K = qkv_b[:, 1, :].reshape(d)
        b_V = qkv_b[:, 2, :].reshape(d)

        bv_eff = W_V @ ab + b_V
        c_full = dense_w @ bv_eff + dense_b + fc_out_b
        mean_bias_sum += float(np.mean(c_full))

        layers.append({
            "Q_eff": W_Q @ DaU,
            "bq_eff": W_Q @ ab + b_Q,
            "K_eff": W_K @ DaU,
            "bk_rot": (W_K @ ab + b_K).reshape(H_l, r)[:, :16].copy(),
            "V_eff": W_V @ DaU,
            "O_eff": dense_w.copy(),
            "W_eff": fc_in_w @ DfU,
            "b_eff": fc_in_w @ fb + fc_in_b,
            "A_eff": fc_out_w.copy(),
            "c_U": U.T @ c_full,
        })

    return {
        "canon": {"layers": layers, "mean_bias_sum": mean_bias_sum, "canon_param_count": 18872059},
        "embed_in": get_t("gpt_neox.embed_in.weight"),
        "fln_g": get_t("gpt_neox.final_layer_norm.weight"),
        "fln_b": get_t("gpt_neox.final_layer_norm.bias"),
        "embed_out": get_t("embed_out.weight"),
    }


def evaluate_canonical_e2e_posthoc(
    canon_rec: Dict[str, object],
    weights_dir: Path,
    *,
    eval_seed: int = 20261203,
    verbose: bool = True,
) -> Dict[str, object]:
    U = helmert_basis(512)
    gt_bundle = load_gt_full_posthoc(weights_dir, U)
    gt = gt_bundle["canon"]
    angles = rope_inv_freq(16, 10000.0)
    L, d, p, H_l, r, m_l = 6, 512, 511, 8, 64, 2048
    inv_sr = 1.0 / math.sqrt(r)

    # ---- 1. Canonical Parameter Equivalence (all 6 layers, gauge-aligned!) ----
    # Also compute global head & FFN layer assignment accuracy across all 6 layers!
    def extract_all_heads(c_dict):
        M_list, Q_list, bq_list, K_list, bk_list, lay_list = [], [], [], [], [], []
        for l, ly in enumerate(c_dict["layers"]):
            Ql = ly["Q_eff"].reshape(H_l, r, p)
            bql = ly["bq_eff"].reshape(H_l, r)
            Kl = ly["K_eff"].reshape(H_l, r, p)
            bkl = ly["bk_rot"]
            Vl = ly["V_eff"].reshape(H_l, r, p)
            Ol = ly["O_eff"].reshape(d, H_l, r).transpose(1, 0, 2)
            for h in range(H_l):
                M_list.append(Ol[h] @ Vl[h])
                Q_list.append(Ql[h])
                bq_list.append(bql[h])
                K_list.append(Kl[h])
                bk_list.append(bkl[h])
                lay_list.append(l)
        return (
            np.stack(M_list), np.stack(Q_list), np.stack(bq_list),
            np.stack(K_list), np.stack(bk_list), np.array(lay_list),
        )

    Mg, Qg, bqg, Kg, bkg, hlay_g = extract_all_heads(gt)
    Mr, Qr, bqr, Kr, bkr, hlay_r = extract_all_heads(canon_rec)

    # Match 48 heads globally by M_OV
    H = 48
    dist_h = np.zeros((H, H))
    for i in range(H):
        ng = max(float(np.linalg.norm(Mg[i])), 1e-30)
        for j in range(H):
            dist_h[i, j] = float(np.linalg.norm(Mr[j] - Mg[i]) / ng)
    perm_h = [-1] * H
    used_h = set()
    for _ in range(H):
        best = None
        for i in range(H):
            if perm_h[i] != -1:
                continue
            for j in range(H):
                if j in used_h:
                    continue
                if best is None or dist_h[i, j] < best[0]:
                    best = (dist_h[i, j], i, j)
        perm_h[best[1]] = best[2]
        used_h.add(best[2])

    head_exact_layers = int(sum(1 for i in range(H) if hlay_r[perm_h[i]] == hlay_g[i]))
    ov_errs = [dist_h[i, perm_h[i]] for i in range(H)]
    m_lag_errs = {lag: [] for lag in (0, 1, 50, 200, 1024)}
    bk_lag_errs = {lag: [] for lag in (1, 50, 1024)}
    freq_C = [[] for _ in range(8)]
    freq_S = [[] for _ in range(8)]
    stat_errs = []

    for i in range(H):
        j = perm_h[i]
        Qag = np.hstack([Qg[i], bqg[i][:, None]])
        Qar = np.hstack([Qr[j], bqr[j][:, None]])
        for lag in (0, 1, 50, 200, 1024):
            Rl = rope_rotate_half_rel_mat(r, angles, lag)
            Mlg = inv_sr * (Qag.T @ Rl @ Kg[i])
            Mlr = inv_sr * (Qar.T @ Rl @ Kr[j])
            m_lag_errs[lag].append(float(np.linalg.norm(Mlr - Mlg) / max(np.linalg.norm(Mlg), 1e-30)))
        for lag in (1, 50, 1024):
            R16 = rope_rotate_half_rel_mat(16, angles, lag)
            vg = inv_sr * (Qag[:16].T @ (R16 @ bkg[i]))
            vr = inv_sr * (Qar[:16].T @ (R16 @ bkr[j]))
            bk_lag_errs[lag].append(float(np.linalg.norm(vr - vg) / max(np.linalg.norm(vg), 1e-30)))
        for nu in range(8):
            Cg = inv_sr * (np.outer(Qag[nu], Kg[i, nu]) + np.outer(Qag[nu + 8], Kg[i, nu + 8]))
            Cr = inv_sr * (np.outer(Qar[nu], Kr[j, nu]) + np.outer(Qar[nu + 8], Kr[j, nu + 8]))
            Sg = inv_sr * (np.outer(Qag[nu], Kg[i, nu + 8]) - np.outer(Qag[nu + 8], Kg[i, nu]))
            Sr = inv_sr * (np.outer(Qar[nu], Kr[j, nu + 8]) - np.outer(Qar[nu + 8], Kr[j, nu]))
            freq_C[nu].append(float(np.linalg.norm(Cr - Cg) / max(np.linalg.norm(Cg), 1e-30)))
            freq_S[nu].append(float(np.linalg.norm(Sr - Sg) / max(np.linalg.norm(Sg), 1e-30)))
        Ng = inv_sr * (Qag[16:].T @ Kg[i, 16:])
        Nr = inv_sr * (Qar[16:].T @ Kr[j, 16:])
        stat_errs.append(float(np.linalg.norm(Nr - Ng) / max(np.linalg.norm(Ng), 1e-30)))

    # Global FFN matching across all 12,288 neurons
    Wg = np.vstack([ly["W_eff"] for ly in gt["layers"]])
    bg = np.concatenate([ly["b_eff"] for ly in gt["layers"]])
    Ag = np.hstack([ly["A_eff"] for ly in gt["layers"]])
    flay_g = np.repeat(np.arange(L), m_l)

    Wr = np.vstack([ly["W_eff"] for ly in canon_rec["layers"]])
    br = np.concatenate([ly["b_eff"] for ly in canon_rec["layers"]])
    Ar = np.hstack([ly["A_eff"] for ly in canon_rec["layers"]])
    flay_r = np.repeat(np.arange(L), m_l)

    Wn_g = Wg / np.maximum(np.linalg.norm(Wg, axis=1, keepdims=True), 1e-30)
    Wn_r = Wr / np.maximum(np.linalg.norm(Wr, axis=1, keepdims=True), 1e-30)
    An_g = Ag.T / np.maximum(np.linalg.norm(Ag.T, axis=1, keepdims=True), 1e-30)
    An_r = Ar.T / np.maximum(np.linalg.norm(Ar.T, axis=1, keepdims=True), 1e-30)

    S_w = torch.mm(torch.from_numpy(Wn_g), torch.from_numpy(Wn_r.T)).numpy()
    S_a = torch.mm(torch.from_numpy(An_g), torch.from_numpy(An_r.T)).numpy()
    S_c = 0.5 * (S_w + S_a)

    m = Wg.shape[0]
    best_r = np.argmax(S_c, axis=1)
    order = np.argsort(-S_c[np.arange(m), best_r])
    gt_to_rc = np.full(m, -1, dtype=np.int64)
    used_f = np.zeros(m, dtype=bool)
    for gi in order:
        rj = int(best_r[gi])
        if not used_f[rj]:
            gt_to_rc[gi] = rj
            used_f[rj] = True
        else:
            row = S_c[gi].copy()
            row[used_f] = -2.0
            rj2 = int(np.argmax(row))
            gt_to_rc[gi] = rj2
            used_f[rj2] = True

    cos_w = S_w[np.arange(m), gt_to_rc]
    cos_a = S_a[np.arange(m), gt_to_rc]
    ffn_exact_layers = int(np.sum(flay_r[gt_to_rc] == flay_g))
    ffn_recall_99 = int(np.sum((cos_w > 0.99) & (cos_a > 0.99)))
    ffn_recall_999 = int(np.sum((cos_w > 0.999) & (cos_a > 0.999)))
    ffn_sign_ok = int(np.sum((cos_w > 0.0) & (cos_a > 0.0)))

    W_rel_glob = float(np.linalg.norm(Wr[gt_to_rc] - Wg) / np.linalg.norm(Wg))
    b_rel_glob = float(np.linalg.norm(br[gt_to_rc] - bg) / np.linalg.norm(bg))
    A_rel_glob = float(np.linalg.norm(Ar[:, gt_to_rc] - Ag) / np.linalg.norm(Ag))

    # Layer biases U^T c_0..5 + global mean bias sum
    c_U_errs = []
    for l in range(L):
        cg = gt["layers"][l]["c_U"]
        cr = canon_rec["layers"][l]["c_U"]
        c_U_errs.append(float(np.linalg.norm(cr - cg) / max(np.linalg.norm(cg), 1e-30)))
    c_tot_g = sum(U @ ly["c_U"] for ly in gt["layers"]) + float(gt["mean_bias_sum"])
    c_tot_r = sum(U @ ly["c_U"] for ly in canon_rec["layers"]) + float(canon_rec["mean_bias_sum"])
    c_tot_rel = float(np.linalg.norm(c_tot_r - c_tot_g) / np.linalg.norm(c_tot_g))
    mean_bias_rel = abs(float(canon_rec["mean_bias_sum"]) - float(gt["mean_bias_sum"])) / max(abs(float(gt["mean_bias_sum"])), 1e-30)

    # Aggregate canonical parameter block medians & DOF-weighted overall relative error (all 18,872,059 canon params!)
    block_rels = ov_errs + m_lag_errs[1] + m_lag_errs[50] + m_lag_errs[1024] + bk_lag_errs[50] + [W_rel_glob, b_rel_glob, A_rel_glob] + c_U_errs + [mean_bias_rel]
    canon_med_rel = float(np.median(block_rels))
    # Exact canonical DOF weights: 48 * 61376 (M_OV) + 48 * 65552 (QK+bk) + 6279168 (W) + 12288 (b) + 6291456 (A) + 3066 (c_U) + 1 (mean_bias) = 18,872,059
    qk_head_rms = [math.sqrt((m_lag_errs[0][i]**2 + m_lag_errs[1][i]**2 + m_lag_errs[50][i]**2 + m_lag_errs[1024][i]**2 + bk_lag_errs[50][i]**2) / 5.0) for i in range(H)]
    dof_num = (
        61376.0 * float(np.sum(ov_errs))
        + 65552.0 * float(np.sum(qk_head_rms))
        + 6279168.0 * W_rel_glob
        + 12288.0 * b_rel_glob
        + 6291456.0 * A_rel_glob
        + 511.0 * float(np.sum(c_U_errs))
        + 1.0 * mean_bias_rel
    )
    canon_overall_weighted_rel = dof_num / 18872059.0

    # ---- 2. Independent Unseen Multi-Length / Multi-Distribution X_6 & Post-Hoc RealTok ----
    oracle_eval = RealPythia70MFP64Oracle(weights_dir, backend="torch_cpu", audit_enabled=False, verify_sha256=False)
    rng = np.random.default_rng(eval_seed)
    embed_in = gt_bundle["embed_in"]
    fln_g = gt_bundle["fln_g"]
    fln_b = gt_bundle["fln_b"]
    embed_out = gt_bundle["embed_out"]

    def eval_x6(X_in: np.ndarray, *, check_logits: bool = False) -> Dict[str, float]:
        y_ref = oracle_eval.forward_batch(X_in)
        y_rec = forward_canonical_pythia70m(canon_rec, X_in, U)
        rel = float(np.linalg.norm(y_rec - y_ref) / np.linalg.norm(y_ref))
        mabs = float(np.max(np.abs(y_rec - y_ref)))
        out = {"rel_fro": rel, "max_abs": mabs}
        if check_logits:
            def to_lg(h):
                mu = np.mean(h, axis=2, keepdims=True)
                c = h - mu
                var = np.mean(c * c, axis=2, keepdims=True)
                return ((c / np.sqrt(var + 1e-5)) * fln_g + fln_b) @ embed_out.T
            lg_ref = to_lg(y_ref)
            lg_rec = to_lg(y_rec)
            out["logits_rel"] = float(np.linalg.norm(lg_rec - lg_ref) / np.linalg.norm(lg_ref))
            top1 = float(np.mean(np.argmax(lg_ref, axis=-1) == np.argmax(lg_rec, axis=-1)))
            t5_ref = np.argsort(-lg_ref, axis=-1)[..., :5]
            t5_rec = np.argsort(-lg_rec, axis=-1)[..., :5]
            # Exact Top-5 set match per token (ordered or set)
            t5_match = []
            for b_i in range(t5_ref.shape[0]):
                for t_i in range(t5_ref.shape[1]):
                    t5_match.append(set(t5_ref[b_i, t_i].tolist()) == set(t5_rec[b_i, t_i].tolist()))
            out["top1_acc"] = top1
            out["top5_set_acc"] = float(np.mean(t5_match))
        return out

    unseen = {}
    for n_len, B_sz in [(1, 32), (2, 16), (16, 8), (64, 4), (128, 2), (256, 2)]:
        unseen[f"sc1.0_n{n_len}"] = eval_x6(rng.standard_normal((B_sz, n_len, d)))
    for n_len, B_sz in [(1, 32), (16, 8), (64, 4), (128, 2), (256, 2)]:
        unseen[f"mean_shift_n{n_len}"] = eval_x6(rng.standard_normal((B_sz, n_len, d)) + 4.0)
    for n_len, B_sz in [(512, 2), (1024, 1)]:
        unseen[f"long_n{n_len}"] = eval_x6(rng.standard_normal((B_sz, n_len, d)))
    for n_len, B_sz in [(1, 32), (16, 8), (64, 4), (128, 2), (256, 2)]:
        unseen[f"small_var_0.02_n{n_len}"] = eval_x6(0.02 * rng.standard_normal((B_sz, n_len, d)) + 0.5)

    realtok = {}
    tok_ids = rng.integers(0, 50304, size=(4, 256))
    X_rt_full = embed_in[tok_ids]
    for n_len in (1, 16, 64, 128, 256):
        realtok[f"realtok_n{n_len}"] = eval_x6(X_rt_full[:, :n_len, :], check_logits=True)

    del oracle_eval

    if verbose:
        print("\n" + "=" * 78)
        print("[POST-HOC FULL E2E L3 EVALUATION] Real EleutherAI/pythia-70m (18,872,059 Canon Params)")
        print("=" * 78)
        print(f"  Heads: 48/48 | Exact 6-Layer = {head_exact_layers}/48 ({head_exact_layers/48*100:.2f}%)")
        print(f"    M_OV med={np.median(ov_errs):.3e} (max={np.max(ov_errs):.3e})")
        print(f"    M_1  med={np.median(m_lag_errs[1]):.3e} (max={np.max(m_lag_errs[1]):.3e}) | "
              f"M_50 med={np.median(m_lag_errs[50]):.3e} | M_1024 med={np.median(m_lag_errs[1024]):.3e} (max={np.max(m_lag_errs[1024]):.3e})")
        print(f"    bk_50 med={np.median(bk_lag_errs[50]):.3e} | N_stat med={np.median(stat_errs):.3e}")
        print(f"  FFN: {ffn_recall_99}/12288 ({ffn_recall_99/m*100:.3f}%) @0.99 | {ffn_recall_999}/12288 ({ffn_recall_999/m*100:.3f}%) @0.999 | Signs={ffn_sign_ok}/12288 | "
              f"Exact 6-Layer={ffn_exact_layers}/12288 ({ffn_exact_layers/m*100:.3f}%)")
        print(f"    W_glob={W_rel_glob:.3e}, b_glob={b_rel_glob:.3e}, A_glob={A_rel_glob:.3e}")
        print(f"  Biases: c_U[0..5]={[f'{x:.2e}' for x in c_U_errs]}, c_tot={c_tot_rel:.3e}, mean_sum={mean_bias_rel:.3e}")
        print(f"  Canonical params (18,872,059): block_med={canon_med_rel:.3e}, DOF_overall={canon_overall_weighted_rel:.3e}")
        print("  Unseen Continuous X_6:")
        for k, v in unseen.items():
            print(f"    {k:20s}: rel={v['rel_fro']:.3e}, max_abs={v['max_abs']:.3e}")
        print("  Post-Hoc RealTok X_6 + Final LN + embed_out:")
        for k, v in realtok.items():
            print(f"    {k:20s}: X6_rel={v['rel_fro']:.3e}, logits_rel={v['logits_rel']:.3e}, "
                  f"Top-1={v['top1_acc']*100:.2f}%, Top-5={v['top5_set_acc']*100:.2f}%")

    return {
        "structure": {
            "heads_total": H,
            "heads_exact_layer": head_exact_layers,
            "ffn_total": m,
            "ffn_recall_099": ffn_recall_99,
            "ffn_recall_0999": ffn_recall_999,
            "ffn_exact_signs": ffn_sign_ok,
            "ffn_exact_layer": ffn_exact_layers,
        },
        "canonical_params": {
            "canon_block_med_rel": canon_med_rel,
            "canon_overall_weighted_rel": canon_overall_weighted_rel,
            "M_ov_med": float(np.median(ov_errs)),
            "M_ov_max": float(np.max(ov_errs)),
            "M_lag_med": {str(k): float(np.median(v)) for k, v in m_lag_errs.items()},
            "M_lag_max": {str(k): float(np.max(v)) for k, v in m_lag_errs.items()},
            "bk_lag_med": {str(k): float(np.median(v)) for k, v in bk_lag_errs.items()},
            "bk_lag_max": {str(k): float(np.max(v)) for k, v in bk_lag_errs.items()},
            "N_stat_med": float(np.median(stat_errs)),
            "freq_C_med": [float(np.median(x)) for x in freq_C],
            "freq_S_med": [float(np.median(x)) for x in freq_S],
            "W_glob_rel": W_rel_glob,
            "b_glob_rel": b_rel_glob,
            "A_glob_rel": A_rel_glob,
            "c_U_rels": c_U_errs,
            "c_tot_rel": c_tot_rel,
            "mean_bias_sum_rel": mean_bias_rel,
        },
        "unseen_continuous": unseen,
        "posthoc_realtok": realtok,
    }
