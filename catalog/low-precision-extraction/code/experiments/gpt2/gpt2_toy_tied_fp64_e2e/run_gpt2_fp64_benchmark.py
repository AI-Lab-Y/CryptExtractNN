"""End-to-End Multi-Seed Benchmark & Controlled Failure Contrasts for Track 1A iter_01_fp64_e2e_l3.

Precision Regime:
  - Online Model Precision : Strictly IEEE-754 FP64 (audited via shared_tools.StrictDtypeAuditor(np.float64))
  - Offline Solver Precision: IEEE-754 FP64 (zero >64-bit libraries anywhere in process)
  - Zero Ground-Truth Leakage: Solver receives ONLY BlackBoxGPT2FP64Oracle; `truth` is used
    exclusively in post-hoc evaluation after recovery finishes.

Suites:
  - Suite A (Phase-1 Archive/GPT-2 Rescue, 0 MPFR, 3 seeds each):
      P1_M2_d24_L4_H16 (Phase-1 FAILED), P1_M3_d28_L2_H14 (Phase-1 FAILED), P1_6L_d16_H12
  - Suite B (Full Official 1A Interface A: APE + tanh-GELU + Overcomplete FFN + Signed Final LN, 3 seeds each):
      1A_1L_4x_APE (exact GPT-2 4x FFN width M=80), 1A_4L_wide_APE (M=64, o_dim=1 edge), 1A_deep6L_APE (6L M=96)
  - Suite C (Full Official 1A Interface B: Zero-Simplification Tied LM Head + Unseen Tokens, 3 seeds each):
      1A_full_tied_2L (2L M=80, |V|=64, 40 unseen tokens), 1A_full_tied_3L_H9 (3L H=9 M=108, |V|=64, 36 unseen tokens)
  - Suite D (Controlled Failure & Ablation Contrasts in Online FP64):
      D1 (Phase-1 invert_final_ln B1-1 cliff), D2 (Phase-1 1D Block-Loewner Cauchy collapse),
      D3 (Same-budget random-init Stage 5B L-BFGS-B failure), D4 (P1_M2 Stage 5A L-BFGS-B vs Gauss-Newton TRF)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
for p_str in (str(_HERE), str(_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from shared_tools.precision_audit import enforce_single_core, get_peak_rss_mb

from attention_gpt2_fp64 import stage1_recover_attention_fp64
from ffn_gpt2_fp64 import stage2_and_3_recover_ffn_fp64
from model_gpt2_fp64 import GPT2Config, build_gpt2_fp64_target
from oracle_tangent_fp64 import (
    TangentLimitFP64Oracle,
    helmert_basis,
    stage05_recover_relative_ape_fp64,
    stage0_decouple_fp64,
)
from order_and_refine_gpt2_fp64 import (
    _copy_model,
    assemble_canonical_model,
    canonical_forward_batch,
    canonical_loss_and_grads,
    stage4_order_serial_layers_fp64,
    stage5a_recover_biases_and_p0_fp64,
    stage5b_multitoken_refine_fp64,
    stage6_decouple_tied_vocab_fp64,
)
from test_compliance_audit import _truth_to_canonical, run_all_audits


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def evaluate_canonical_alignment(
    model_rec: Dict[str, object],
    truth: Dict[str, object],
    cfg: GPT2Config,
    U: np.ndarray,
    d6: Dict[str, object],
) -> Dict[str, object]:
    """Post-hoc canonical parameter alignment respecting Theorem 1 & Theorem 2 gauge invariances."""
    m_true = _truth_to_canonical(cfg, truth, U)
    L, H_per, m_per = int(cfg.L), int(cfg.H_per), int(cfg.m_per)

    # 1. Centered APE
    ape_err = _rel_err(model_rec["W_pos_c"], m_true["W_pos_c"]) if cfg.use_ape else 0.0

    # 2. Top interface & Tied Vocabulary
    if cfg.interface == "fln":
        head_metrics = {
            "gamma_f_rel_err": _rel_err(model_rec["gamma_f"], m_true["gamma_f"]),
            "beta_f_rel_err": _rel_err(model_rec["beta_f"], m_true["beta_f"]),
        }
    else:
        n_q = len(d6["queried_token_ids"])
        head_metrics = {
            "W_head_rel_err": _rel_err(model_rec["W_head"], m_true["W_head"]),
            "b_head_rel_err": _rel_err(model_rec["b_head"], m_true["b_head"]),
            "gamma_f_rel_err": _rel_err(model_rec["gamma_f"], m_true["gamma_f"]),
            "beta_f_rel_err": _rel_err(model_rec["beta_f"], m_true["beta_f"]),
            "E_all_rel_err": _rel_err(model_rec["E"], m_true["E"]),
            "E_unseen_rel_err": _rel_err(model_rec["E"][n_q:], m_true["E"][n_q:]),
        }

    # 3. Per-layer Attention (optimal Hungarian matching within each layer)
    max_M_err = 0.0
    max_A_err = 0.0
    max_k_err = 0.0
    max_cA_err = 0.0
    max_cF_err = 0.0
    max_W1_err = 0.0
    max_b1_err = 0.0
    max_W2_err = 0.0
    ffn_sign_ok = 0

    for li in range(L):
        lyr_r = model_rec["layers"][li]
        lyr_t = m_true["layers"][li]
        max_cA_err = max(max_cA_err, _rel_err(lyr_r["c_A"], lyr_t["c_A"]))
        max_cF_err = max(max_cF_err, _rel_err(lyr_r["c_F"], lyr_t["c_F"]))

        # Attention Hungarian matching on M_h
        cost_h = np.zeros((H_per, H_per), dtype=np.float64)
        for i in range(H_per):
            for j in range(H_per):
                cost_h[i, j] = _rel_err(lyr_r["heads"][i]["M"], lyr_t["heads"][j]["M"])
        ri, cj = linear_sum_assignment(cost_h)
        for i, j in zip(ri, cj):
            hr, ht = lyr_r["heads"][int(i)], lyr_t["heads"][int(j)]
            max_M_err = max(max_M_err, _rel_err(hr["M"], ht["M"]))
            max_A_err = max(max_A_err, _rel_err(hr["A"], ht["A"]))
            max_k_err = max(max_k_err, _rel_err(hr["k"], ht["k"]))

        # FFN Hungarian matching on (w_j, b_j, a_j)
        W1_r, b1_r, W2_r = lyr_r["W1_eff"], lyr_r["b1_eff"], lyr_r["W2_eff"]
        W1_t, b1_t, W2_t = lyr_t["W1_eff"], lyr_t["b1_eff"], lyr_t["W2_eff"]
        cost_u = np.zeros((m_per, m_per), dtype=np.float64)
        for i in range(m_per):
            for j in range(m_per):
                cost_u[i, j] = _rel_err(W1_r[i], W1_t[j]) + _rel_err(W2_r[:, i], W2_t[:, j])
        ui, vj = linear_sum_assignment(cost_u)
        for i, j in zip(ui, vj):
            i, j = int(i), int(j)
            max_W1_err = max(max_W1_err, _rel_err(W1_r[i], W1_t[j]))
            max_b1_err = max(max_b1_err, abs(float(b1_r[i] - b1_t[j])))
            max_W2_err = max(max_W2_err, _rel_err(W2_r[:, i], W2_t[:, j]))
            if float(np.dot(W1_r[i], W1_t[j])) > 0.0:
                ffn_sign_ok += 1

    out_pa = {
        "W_pos_c_rel_err": ape_err,
        **head_metrics,
        "attn_max_M_rel_err": max_M_err,
        "attn_max_A_rel_err": max_A_err,
        "attn_max_k_rel_err": max_k_err,
        "ffn_max_W1_rel_err": max_W1_err,
        "ffn_max_b1_abs_err": max_b1_err,
        "ffn_max_W2_rel_err": max_W2_err,
        "ffn_sign_acc": float(ffn_sign_ok) / float(L * m_per),
        "bias_max_cA_rel_err": max_cA_err,
        "bias_max_cF_rel_err": max_cF_err,
    }
    err_keys = [k for k in out_pa if k != "ffn_sign_acc"]
    worst_k = max(err_keys, key=lambda k: float(out_pa[k]))
    out_pa["worst_param_name"] = worst_k
    out_pa["worst_param_err"] = float(out_pa[worst_k])
    return out_pa


def run_single_e2e(
    name: str,
    cfg: GPT2Config,
    seed: int,
    *,
    phase1_init_scale: bool = False,
    signed_final_gamma: bool = True,
) -> Dict[str, object]:
    """Run zero-leakage end-to-end Online FP64 / Offline FP64 extraction and post-hoc evaluation."""
    t0 = time.time()
    ora, truth = build_gpt2_fp64_target(
        cfg,
        seed=seed,
        phase1_init_scale=phase1_init_scale,
        signed_final_gamma=signed_final_gamma,
        audit_enabled=True,
    )
    U = helmert_basis(cfg.d)

    # Zero-leakage pipeline (strictly black-box oracle `ora`)
    s0, d0 = stage0_decouple_fp64(ora, U)
    tlo = TangentLimitFP64Oracle(ora, U, s0)
    dp, d05 = stage05_recover_relative_ape_fp64(tlo, seed=seed + 11)
    t1 = time.time()
    heads, d1 = stage1_recover_attention_fp64(tlo, seed=seed + 23)
    t2 = time.time()
    units, d2 = stage2_and_3_recover_ffn_fp64(tlo, heads, seed=seed + 37)
    t3 = time.time()
    hl, ul, p0_init, d4 = stage4_order_serial_layers_fp64(tlo, heads, units, seed=seed + 53)
    t4 = time.time()
    m_alg = assemble_canonical_model(
        cfg, U, s0, dp, p0_init, heads, units, hl, ul,
        c_layer_est=d4.get("C_layer_est"),
        c_total_est=d2.get("c_total_est"),
    )
    m5a, d5a = stage5a_recover_biases_and_p0_fp64(tlo, m_alg, seed=seed + 71)
    m5b, d5b = stage5b_multitoken_refine_fp64(tlo, m5a, seed=seed + 89)
    m_fin, d6 = stage6_decouple_tied_vocab_fp64(tlo, m5b, seed=seed + 101)
    t5 = time.time()

    total_cont_q = int(ora.calls)
    total_disc_q = int(ora.discrete_calls)
    total_tokens_q = int(ora.tokens_queried)
    auditor_ops = int(ora.auditor_ops)

    # Independent unseen multi-length, multi-scale continuous evaluation
    rng_e = np.random.default_rng(seed + 99991)
    eval_lengths = sorted(set([1, 2, 5, min(12, cfg.max_seq_len), cfg.max_seq_len]))
    eval_scales = (0.1, 1.0, 3.0)
    cont_by_len: Dict[str, float] = {}
    worst_cont = 0.0
    for slen in eval_lengths:
        worst_l = 0.0
        for sc in eval_scales:
            Xe = rng_e.normal(scale=sc, size=(6, slen, cfg.d))
            Yt = ora.forward_batch(Xe)
            Yp = canonical_forward_batch(m_fin, Xe)
            rel = float(np.max(np.linalg.norm(Yt - Yp, axis=-1) / np.maximum(np.linalg.norm(Yt, axis=-1), 1e-12)))
            worst_l = max(worst_l, rel)
        cont_by_len[f"n={slen}"] = worst_l
        worst_cont = max(worst_cont, worst_l)

    # Independent unseen-token discrete evaluation (Interface B only)
    unseen_tok_worst = None
    unseen_tok_by_len = None
    if cfg.interface == "logits":
        n_q = len(d6["queried_token_ids"])
        unseen_ids = np.arange(n_q, cfg.vocab_size, dtype=np.int64)
        unseen_tok_by_len = {}
        unseen_tok_worst = 0.0
        for slen in eval_lengths:
            toks_u = rng_e.choice(unseen_ids, size=(12, slen), replace=True)
            Yt_u = ora.forward_tokens(toks_u)
            Yp_u = canonical_forward_batch(m_fin, m_fin["E"][toks_u])
            rel_u = float(np.max(np.linalg.norm(Yt_u - Yp_u, axis=-1) / np.maximum(np.linalg.norm(Yt_u, axis=-1), 1e-12)))
            unseen_tok_by_len[f"n={slen}"] = rel_u
            unseen_tok_worst = max(unseen_tok_worst, rel_u)

    # Post-hoc canonical parameter alignment
    param_align = evaluate_canonical_alignment(m_fin, truth, cfg, U, d6)

    # Strip numpy arrays from diagnostics for clean JSON serialization
    d2_clean = {k: v for k, v in d2.items() if not isinstance(v, np.ndarray)}
    d4_clean = {k: v for k, v in d4.items() if not isinstance(v, np.ndarray)}

    res = {
        "name": name,
        "seed": seed,
        "precision": "Online FP64 / Offline FP64",
        "config": {
            "d": cfg.d, "L": cfg.L, "H_per": cfg.H_per, "H_total": cfg.total_heads,
            "r": cfg.r, "m_per": cfg.m_per, "M_total": cfg.total_neurons,
            "max_seq_len": cfg.max_seq_len, "vocab_size": cfg.vocab_size,
            "use_ape": cfg.use_ape, "activation": cfg.activation,
            "interface": cfg.interface, "use_inv_sqrt_r": cfg.use_inv_sqrt_r,
            "phase1_init_scale": phase1_init_scale, "signed_final_gamma": signed_final_gamma,
        },
        "runtime_s": {
            "total": round(t5 - t0, 2),
            "stage0_05": round(t1 - t0, 2),
            "stage1_attn": round(t2 - t1, 2),
            "stage2_3_ffn": round(t3 - t2, 2),
            "stage4_order": round(t4 - t3, 2),
            "stage5_6_refine": round(t5 - t4, 2),
        },
        "queries": {
            "continuous_calls": total_cont_q,
            "discrete_calls": total_disc_q,
            "tokens_queried": total_tokens_q,
            "auditor_ops": auditor_ops,
        },
        "stages": {
            "stage0": d0,
            "stage05": d05,
            "stage1": d1,
            "stage2_3": d2_clean,
            "stage4": d4_clean,
            "stage5a": d5a,
            "stage5b": d5b,
            "stage6": d6,
        },
        "evaluation": {
            "unseen_cont_worst_rel_err": worst_cont,
            "unseen_cont_by_len": cont_by_len,
            "unseen_tok_worst_rel_err": unseen_tok_worst,
            "unseen_tok_by_len": unseen_tok_by_len,
            "param_alignment": param_align,
        },
    }
    return res


def run_suite_d_contrasts() -> Dict[str, object]:
    """Suite D: Four controlled failure & ablation contrasts strictly in Online FP64."""
    out: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # D1: Phase-1 direct Final-LN inversion (invert_final_ln) B1-1 cliff vs U2 G0^perp
    # ------------------------------------------------------------------
    cfg1 = GPT2Config(
        d=20, L=2, H_per=2, r=10, m_per=40, max_seq_len=24, vocab_size=0,
        use_ape=True, activation="gelu_tanh", interface="fln",
    )
    ora1, truth1 = build_gpt2_fp64_target(cfg1, seed=5001, signed_final_gamma=True)
    U1 = helmert_basis(cfg1.d)
    s0_1, _ = stage0_decouple_fp64(ora1, U1)
    tlo1 = TangentLimitFP64Oracle(ora1, U1, s0_1)
    rng = np.random.default_rng(5002)
    z_test = rng.normal(size=(16, cfg1.p))
    z_test *= math.sqrt(cfg1.d) / np.linalg.norm(z_test, axis=1, keepdims=True)
    # Ground-truth G0(z) = p_tilde_0 + sum_l (sum_h M_h z + c_A + W2 gelu(W1 z + b1) + c_F)
    m1_true = _truth_to_canonical(cfg1, truth1, U1)
    from oracle_tangent_fp64 import gelu_derivs
    G0_true = np.broadcast_to(m1_true["W_pos_c"][0:1], z_test.shape).copy()
    for lyr in m1_true["layers"]:
        for hd in lyr["heads"]:
            G0_true += z_test @ hd["M"].T
        G0_true += lyr["c_A"][None, :]
        act, _, _, _ = gelu_derivs(z_test @ lyr["W1_eff"].T + lyr["b1_eff"][None, :], cfg1.activation)
        G0_true += act @ lyr["W2_eff"].T + lyr["c_F"][None, :]
    G0_perp_true = G0_true - (np.sum(G0_true * z_test, axis=1, keepdims=True) / float(cfg1.d)) * z_test
    g0_full_norm = float(np.linalg.norm(G0_true))
    g0_perp_norm = float(np.linalg.norm(G0_perp_true))

    inv_fln_errs = {}
    for eta in (100.0, 1000.0, 10000.0, 50000.0, 100000.0):
        # Naive Phase-1 invert_final_ln: u = (y - beta)/gamma, sigma = sqrt(eps / (1 - ||u||^2/d)), x_hat = sigma * u
        X_in = (eta * (z_test @ U1.T))[:, None, :]
        Y_out = ora1.forward_batch(X_in)[:, 0, :]
        u_hat = (Y_out - s0_1["beta"][None, :]) / s0_1["gamma"][None, :]
        u_norm2_d = np.sum(u_hat * u_hat, axis=1) / float(cfg1.d)
        denom = np.maximum(1.0 - u_norm2_d, 1e-30)
        sigma_hat = np.sqrt(cfg1.eps / denom)
        x_hat_p = (u_hat * sigma_hat[:, None]) @ U1
        g0_hat = x_hat_p - eta * z_test
        g0_perp_hat = g0_hat - (np.sum(g0_hat * z_test, axis=1, keepdims=True) / float(cfg1.d)) * z_test
        inv_fln_errs[f"eta={int(eta)}"] = {
            "full_g0_rel_err": float(np.linalg.norm(g0_hat - G0_true) / g0_full_norm),
            "tangential_g0_perp_rel_err": float(np.linalg.norm(g0_perp_hat - G0_perp_true) / g0_perp_norm),
            "frac_clamped_denom": float(np.mean(1.0 - u_norm2_d <= 1e-16)),
        }
    g0_u2 = tlo1.g0_perp_batch(z_test[:, None, :], eta0=1024.0, pts=4)[:, 0, :]
    u2_err = float(np.linalg.norm(g0_u2 - G0_perp_true) / g0_perp_norm)
    out["D1_phase1_invert_fln_vs_U2"] = {
        "phase1_invert_fln_fp64": inv_fln_errs,
        "our_U2_g0_perp_fp64_rel_err": u2_err,
    }

    # ------------------------------------------------------------------
    # D2: Genuine Phase-1 Repeated-Token 1D Block-Loewner Cauchy Collapse on M2 (H=16) and M3 (H=14)
    # ------------------------------------------------------------------
    d2_res = {}
    for label, d_l, L_l, Hp_l, r_l, mp_l, seed_l in [
        ("P1_M2_H16", 24, 4, 4, 6, 4, 3042),
        ("P1_M3_H14", 28, 2, 7, 4, 8, 3043),
    ]:
        H_tot = L_l * Hp_l
        ns = H_tot + 4
        cfg_l = GPT2Config(
            d=d_l, L=L_l, H_per=Hp_l, r=r_l, m_per=mp_l,
            max_seq_len=2 * ns + 1, vocab_size=0,
            use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False,
        )
        ora_l, tr_l = build_gpt2_fp64_target(cfg_l, seed=seed_l, phase1_init_scale=True)
        Ul = helmert_basis(cfg_l.d)
        ml = _truth_to_canonical(cfg_l, tr_l, Ul)
        all_heads = [hd for lyr in ml["layers"] for hd in lyr["heads"]]
        ss = np.arange(1, 2 * ns + 1, dtype=np.float64)
        rng_l = np.random.default_rng(seed_l + 7)
        zc = rng_l.normal(size=cfg_l.p); zc *= math.sqrt(cfg_l.d) / np.linalg.norm(zc)
        ac = rng_l.normal(size=cfg_l.p); ac -= (float(np.dot(ac, zc)) / float(cfg_l.d)) * zc
        uc = zc + 0.08 * ac; uc *= math.sqrt(cfg_l.d) / np.linalg.norm(uc)

        # (a) Noise-free analytical Phase-1 rational curve B(s) = sum_h (r_h / (s + r_h)) M_h (u - z)
        poles = np.array([math.exp(float(zc @ hd["A"] @ (uc - zc) + hd["k"] @ (uc - zc))) for hd in all_heads])
        vals = np.array([hd["M"] @ (uc - zc) for hd in all_heads])  # (H, p)
        Bs_exact = (poles[None, :] / (ss[:, None] + poles[None, :])) @ vals  # (2*ns, p)
        sx, sy = ss[0::2], ss[1::2]
        fx, fy = Bs_exact[0::2], Bs_exact[1::2]
        den = sx[:, None] - sy[None, :]
        L_exact = np.vstack([(fx[:, o : o + 1] - fy[:, o : o + 1].T) / den for o in range(cfg_l.p)])
        sv_exact = np.linalg.svd(L_exact, compute_uv=False)

        # (b) Live Online IEEE-754 FP64 tangential oracle Block-Loewner matrix
        s0_l, _ = stage0_decouple_fp64(ora_l, Ul)
        tlo_l = TangentLimitFP64Oracle(ora_l, Ul, s0_l)
        g_single = tlo_l.g0_perp_batch(zc[None, None, :], eta0=512.0, pts=5)[0, 0, :]
        Bs_fp64 = []
        for s_int in range(1, 2 * ns + 1):
            seq = np.vstack([uc[None, :], np.tile(zc, (s_int, 1))])
            g_seq = tlo_l.g0_perp_batch(seq[None, :, :], eta0=512.0, pts=5)[0, -1, :]
            Bs_fp64.append(g_seq - g_single)
        Bs_fp64_arr = np.asarray(Bs_fp64, dtype=np.float64)
        fx64, fy64 = Bs_fp64_arr[0::2], Bs_fp64_arr[1::2]
        L_fp64 = np.vstack([(fx64[:, o : o + 1] - fy64[:, o : o + 1].T) / den for o in range(cfg_l.p)])
        sv_fp64 = np.linalg.svd(L_fp64, compute_uv=False)

        d2_res[label] = {
            "H_total": H_tot,
            "max_seq_len_loewner": 2 * ns + 1,
            "noiseless_loewner_sv_ratio_sigmaH_over_sigma1": float(sv_exact[H_tot - 1] / sv_exact[0]),
            "below_fp64_eps": bool(sv_exact[H_tot - 1] / sv_exact[0] < np.finfo(np.float64).eps),
            "online_fp64_loewner_sv_gap_H_over_Hplus1": float(sv_fp64[H_tot - 1] / max(sv_fp64[H_tot], 1e-30)),
            "online_fp64_loewner_sv_ratio_sigmaH_over_sigma1": float(sv_fp64[H_tot - 1] / sv_fp64[0]),
        }
    out["D2_phase1_loewner_cauchy_collapse"] = d2_res

    # ------------------------------------------------------------------
    # D3: Exact Same-Budget Random-Init Stage 5B Contrast (identical maxiter, TRF snaps, & eval scales!)
    # ------------------------------------------------------------------
    d3_res = {}
    for label, cfg_r, seed_r in [
        ("1A_4L_wide_APE", GPT2Config(d=16, L=4, H_per=2, r=8, m_per=16, max_seq_len=24, vocab_size=0, use_ape=True, activation="gelu_tanh", interface="fln"), 4101),
        ("1A_full_tied_2L", GPT2Config(d=20, L=2, H_per=2, r=10, m_per=40, max_seq_len=24, vocab_size=64, use_ape=True, activation="gelu_tanh", interface="logits"), 4001),
    ]:
        ora_r, _ = build_gpt2_fp64_target(cfg_r, seed=seed_r, signed_final_gamma=True)
        Ur = helmert_basis(cfg_r.d)
        s0_r, _ = stage0_decouple_fp64(ora_r, Ur)
        tlo_r = TangentLimitFP64Oracle(ora_r, Ur, s0_r)
        # Build random canonical init with exact same Stage 0 top head!
        _, tr_rand = build_gpt2_fp64_target(cfg_r, seed=seed_r + 77777, signed_final_gamma=True)
        m_rand = _truth_to_canonical(cfg_r, tr_rand, Ur)
        if cfg_r.interface == "fln":
            m_rand["gamma_f"] = s0_r["gamma"].copy()
            m_rand["beta_f"] = s0_r["beta"].copy()
        else:
            m_rand["W_head"] = s0_r["W_head"].copy()
            m_rand["b_head"] = s0_r["b_head"].copy()
        # Use EXACT same default maxiter & TRF snaps as our full pipeline!
        m_r5b, d_r5b = stage5b_multitoken_refine_fp64(tlo_r, m_rand, seed=seed_r + 89)
        rng_e = np.random.default_rng(seed_r + 99991)
        eval_lengths = sorted(set([1, 2, 5, min(12, cfg_r.max_seq_len), cfg_r.max_seq_len]))
        worst_r = 0.0
        for slen in eval_lengths:
            for sc in (0.1, 1.0, 3.0):
                Xe = rng_e.normal(scale=sc, size=(6, slen, cfg_r.d))
                Yt = ora_r.forward_batch(Xe)
                Yp = canonical_forward_batch(m_r5b, Xe)
                worst_r = max(worst_r, float(np.max(np.linalg.norm(Yt - Yp, axis=-1) / np.maximum(np.linalg.norm(Yt, axis=-1), 1e-12))))
        d3_res[label] = {
            "stage5b_queries": d_r5b["queries"],
            "stage5b_maxiter_budget": d_r5b["maxiter_budget"],
            "stage5b_nit": d_r5b["nit"],
            "stage5b_init_rms_rel": d_r5b["init_rms_rel"],
            "stage5b_final_rms_rel": d_r5b["final_rms_rel"],
            "unseen_cont_worst_rel_err": worst_r,
            "failed_as_expected": bool(worst_r > 0.1),
        }
    out["D3_random_init_stage5b_contrast"] = d3_res

    # ------------------------------------------------------------------
    # D4: P1_M2 Stage 5A ablation (L-BFGS-B stalled in ker(W1) vs Gauss-Newton TRF)
    # ------------------------------------------------------------------
    cfg_m2 = GPT2Config(
        d=24, L=4, H_per=4, r=6, m_per=4, max_seq_len=16, vocab_size=0,
        use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False,
    )
    ora_m2, tr_m2 = build_gpt2_fp64_target(cfg_m2, seed=3042, phase1_init_scale=True)
    U_m2 = helmert_basis(cfg_m2.d)
    s0_m2, _ = stage0_decouple_fp64(ora_m2, U_m2)
    tlo_m2 = TangentLimitFP64Oracle(ora_m2, U_m2, s0_m2)
    m_m2_true = _truth_to_canonical(cfg_m2, tr_m2, U_m2)
    m_zero = _copy_model(m_m2_true)
    for lyr in m_zero["layers"]:
        lyr["c_A"] = np.zeros(cfg_m2.p)
        lyr["c_F"] = np.zeros(cfg_m2.p)

    # TRF Stage 5A
    m_trf, d_trf = stage5a_recover_biases_and_p0_fp64(tlo_m2, m_zero, seed=601)
    trf_bias_err = max(
        max(float(np.linalg.norm(m_trf["layers"][li]["c_A"] - m_m2_true["layers"][li]["c_A"])),
            float(np.linalg.norm(m_trf["layers"][li]["c_F"] - m_m2_true["layers"][li]["c_F"])))
        for li in range(cfg_m2.L)
    )

    # Naive L-BFGS-B Stage 5A on same zero-bias init & same query budget
    rng_b = np.random.default_rng(601)
    scales_b = (0.02, 0.08, 0.3, 1.0, 2.5)
    X1_b = np.concatenate([rng_b.normal(scale=sc, size=(12, 1, cfg_m2.d)) for sc in scales_b], axis=0)
    Y1_b = tlo_m2.uc(X1_b)
    X2_b = np.concatenate([rng_b.normal(scale=sc, size=(5, 2, cfg_m2.d)) for sc in scales_b], axis=0)
    Y2_b = tlo_m2.uc(X2_b)
    m_lb = _copy_model(m_zero)

    def _lb_lg(th):
        pos = 0
        for lyr in m_lb["layers"]:
            lyr["c_A"] = th[pos : pos + cfg_m2.p].copy(); pos += cfg_m2.p
            lyr["c_F"] = th[pos : pos + cfg_m2.p].copy(); pos += cfg_m2.p
        l1, g1, _ = canonical_loss_and_grads(m_lb, X1_b, Y1_b, target_is_uc=True)
        l2, g2, _ = canonical_loss_and_grads(m_lb, X2_b, Y2_b, target_is_uc=True)
        gp = []
        for li in range(cfg_m2.L):
            gp.append(g1["layers"][li]["c_A"] + g2["layers"][li]["c_A"])
            gp.append(g1["layers"][li]["c_F"] + g2["layers"][li]["c_F"])
        return l1 + l2, np.concatenate(gp)

    res_lb = minimize(_lb_lg, np.zeros(2 * cfg_m2.L * cfg_m2.p), method="L-BFGS-B", jac=True,
                      options={"maxiter": 350, "ftol": 1e-29, "gtol": 1e-13})
    pos = 0
    for lyr in m_lb["layers"]:
        lyr["c_A"] = res_lb.x[pos : pos + cfg_m2.p].copy(); pos += cfg_m2.p
        lyr["c_F"] = res_lb.x[pos : pos + cfg_m2.p].copy(); pos += cfg_m2.p
    lb_norm_y = math.sqrt(float(np.sum(Y1_b ** 2) + np.sum(Y2_b ** 2)))
    lb_rel = math.sqrt(2.0 * res_lb.fun) / max(lb_norm_y, 1e-30)
    lb_bias_err = max(
        max(float(np.linalg.norm(m_lb["layers"][li]["c_A"] - m_m2_true["layers"][li]["c_A"])),
            float(np.linalg.norm(m_lb["layers"][li]["c_F"] - m_m2_true["layers"][li]["c_F"])))
        for li in range(cfg_m2.L)
    )
    out["D4_stage5a_lbfgs_vs_trf_ablation"] = {
        "lbfgs_maxiter350_rel_res": lb_rel,
        "lbfgs_max_bias_l2_err": lb_bias_err,
        "trf_gauss_newton_rel_res": d_trf["final_rel"],
        "trf_gauss_newton_nfev": d_trf["nfev"],
        "trf_max_bias_l2_err": trf_bias_err,
        "bias_error_reduction_factor": float(lb_bias_err / max(trf_bias_err, 1e-30)),
    }

    return out


def main() -> None:
    enforce_single_core()
    t_start = time.time()
    out_path = _HERE / "iter01_results.json"

    print("=== Step 1: Running Static AST, Runtime IEEE-754 FP64, Zero-Leakage & Gradient Audits ===", flush=True)
    audit_rep = run_all_audits()
    assert audit_rep["all_audits_passed"]
    print("  ALL AUDITS PASSED!", flush=True)

    suites_spec: List[Tuple[str, str, GPT2Config, List[int], bool, bool]] = [
        # Suite A: Phase-1 Archive/GPT-2 Rescue (zero MPFR!)
        ("suite_A_phase1_rescue", "P1_M2_d24_L4_H16",
         GPT2Config(d=24, L=4, H_per=4, r=6, m_per=4, max_seq_len=16, vocab_size=0,
                    use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False),
         [3042, 3044, 3045], True, False),
        ("suite_A_phase1_rescue", "P1_M3_d28_L2_H14",
         GPT2Config(d=28, L=2, H_per=7, r=4, m_per=8, max_seq_len=16, vocab_size=0,
                    use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False),
         [3043, 3046, 3047], True, False),
        ("suite_A_phase1_rescue", "P1_6L_d16_H12",
         GPT2Config(d=16, L=6, H_per=2, r=8, m_per=4, max_seq_len=16, vocab_size=0,
                    use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False),
         [2040, 2041, 2042], True, False),

        # Suite B: Full Official 1A Interface A (APE + tanh-GELU + Overcomplete FFN + Signed Final LN)
        ("suite_B_official_fln", "1A_1L_4x_APE",
         GPT2Config(d=20, L=1, H_per=2, r=10, m_per=80, max_seq_len=24, vocab_size=0,
                    use_ape=True, activation="gelu_tanh", interface="fln", use_inv_sqrt_r=True),
         [4051, 4052, 4053], False, True),
        ("suite_B_official_fln", "1A_4L_wide_APE",
         GPT2Config(d=16, L=4, H_per=2, r=8, m_per=16, max_seq_len=24, vocab_size=0,
                    use_ape=True, activation="gelu_tanh", interface="fln", use_inv_sqrt_r=True),
         [4101, 4102, 4103], False, True),
        ("suite_B_official_fln", "1A_deep6L_APE",
         GPT2Config(d=20, L=6, H_per=2, r=10, m_per=16, max_seq_len=24, vocab_size=0,
                    use_ape=True, activation="gelu_tanh", interface="fln", use_inv_sqrt_r=True),
         [4201, 4202, 4203], False, True),

        # Suite C: Full Official 1A Interface B (Zero-Simplification Tied Vocabulary LM Head)
        ("suite_C_official_tied_logits", "1A_full_tied_2L",
         GPT2Config(d=20, L=2, H_per=2, r=10, m_per=40, max_seq_len=24, vocab_size=64,
                    use_ape=True, activation="gelu_tanh", interface="logits", use_inv_sqrt_r=True),
         [4001, 4002, 4003], False, True),
        ("suite_C_official_tied_logits", "1A_full_tied_3L_H9",
         GPT2Config(d=24, L=3, H_per=3, r=8, m_per=36, max_seq_len=24, vocab_size=64,
                    use_ape=True, activation="gelu_tanh", interface="logits", use_inv_sqrt_r=True),
         [4301, 4302, 4303], False, True),
    ]

    results: Dict[str, object] = {
        "iteration": "iter_01_fp64_e2e_l3",
        "precision_regime": "Online IEEE-754 FP64 / Offline IEEE-754 FP64",
        "audit": audit_rep,
        "suites": {
            "suite_A_phase1_rescue": [],
            "suite_B_official_fln": [],
            "suite_C_official_tied_logits": [],
        },
        "suite_D_contrasts": {},
    }

    for suite_key, name, cfg, seeds, p1_sc, sgn_g in suites_spec:
        for seed in seeds:
            print(f"\n[{suite_key}] Running {name} (seed={seed}) ...", flush=True)
            rec = run_single_e2e(
                name, cfg, seed,
                phase1_init_scale=p1_sc,
                signed_final_gamma=sgn_g,
            )
            results["suites"][suite_key].append(rec)
            ev = rec["evaluation"]
            pa = ev["param_alignment"]
            uc = ev["unseen_cont_worst_rel_err"]
            ut = ev["unseen_tok_worst_rel_err"]
            rt = rec["runtime_s"]["total"]
            q_c = rec["queries"]["continuous_calls"]
            q_d = rec["queries"]["discrete_calls"]
            ut_str = f" | unseen_tok={ut:.2e} E_unseen={pa['E_unseen_rel_err']:.2e}" if ut is not None else ""
            wp_n, wp_v = pa["worst_param_name"], pa["worst_param_err"]
            print(
                f"  -> {name} seed={seed}: {rt:.1f}s | Q={q_c}+{q_d}d | unseen_cont={uc:.2e}{ut_str} "
                f"| worst_param={wp_v:.2e} ({wp_n})",
                flush=True,
            )
            # Save incremental checkpoint
            results["peak_rss_mb"] = round(get_peak_rss_mb(), 2)
            results["total_wall_s"] = round(time.time() - t_start, 2)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Running Suite D: Controlled Failure & Ablation Contrasts ===", flush=True)
    results["suite_D_contrasts"] = run_suite_d_contrasts()
    results["peak_rss_mb"] = round(get_peak_rss_mb(), 2)
    results["total_wall_s"] = round(time.time() - t_start, 2)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL BENCHMARKS COMPLETE in {results['total_wall_s']:.1f}s | Peak RSS: {results['peak_rss_mb']:.1f} MiB", flush=True)
    print(f"Saved frozen results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
