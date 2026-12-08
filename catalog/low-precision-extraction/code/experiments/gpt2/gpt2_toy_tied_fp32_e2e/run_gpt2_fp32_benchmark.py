"""End-to-End Multi-Seed Benchmark & Controlled Failure Contrasts for Track 1A iter_02_fp32_e2e_l3.

Precision Regime:
  - Online Model Precision : Strictly native IEEE-754 FP32 (audited via shared_tools.StrictDtypeAuditor(np.float32)
                             + static AST audit + 17/17 negative anti-upcasting traps)
  - Offline Solver Precision: Standard IEEE-754 FP64 (zero >64-bit libraries anywhere in process)
  - Zero Ground-Truth Leakage: Solver receives ONLY BlackBoxGPT2FP32Oracle; `truth` is used
    exclusively in post-hoc evaluation after recovery finishes.

Suites (3 independent seeds each = 24 E2E runs + 5 controlled FP32 contrasts):
  - Suite A (Phase-1 Archive/GPT-2 Rescue in Online Native FP32):
      P1_M2_d24_L4_H16, P1_M3_d28_L2_H14, P1_6L_d16_H12
  - Suite B (Full Official 1A Interface A: APE + tanh-GELU + Overcomplete FFN + Signed Final LN):
      1A_1L_4x_APE (M=80, exact 4x width), 1A_4L_wide_APE (d=20, 4L, M=80), 1A_deep6L_APE (d=20, 6L, H=12, M=96)
  - Suite C (Full Official 1A Interface B: Zero-Simplification Tied LM Head + Strictly Unseen Tokens):
      1A_full_tied_2L (2L, M=80, |V|=64, 40 unseen tokens), 1A_full_tied_3L_H9 (3L, H=9, M=108, |V|=64, 36 unseen tokens)
  - Suite D (Controlled FP32 Failure & Boundary Contrasts):
      D1: Phase-1 invert_final_ln B1-1 FP32 crash vs U2 G0^perp
      D2: Phase-1 FFN tau=0.003 FP32 Hessian blowup vs macroscopic equal-norm t=0.50
      D3: Genuine Phase-1 repeated-token 1D Block-Loewner FP32 collapse vs SA-HSI
      D4: Exact same-budget random-init Stage 5B L-BFGS-B failure in Online Native FP32
      D5: Explicit R1-NMH FP32 null-overdetermination capacity boundary (d=16 L=4 M=64 vs d=20 L=4 M=80)

Strict B1-3 Reporting:
  Every run in Suites A, B, C reports multi-length unseen holdout errors stratified by
  (1) `random`, (2) `mean_shift`, and (3) `small_variance` (plus `unseen_tokens` for Suite C),
  alongside the calibrated zero-error canonical-copy FP32 rounding floor on the exact same batches.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
for p_str in (str(_HERE), str(_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from shared_tools.fp32_forward_ops import (
    StrictDtypeAuditor,
    gelu_exact_fp32_audited,
    gelu_tanh_fp32_audited,
)
from shared_tools.precision_audit import enforce_single_core, get_peak_rss_mb

from attention_gpt2_fp32 import stage1_recover_attention_fp32
from ffn_gpt2_fp32 import select_ffn_hyperparams_fp32, stage2_and_3_recover_ffn_fp32
from model_gpt2_fp32 import GPT2Config, build_gpt2_fp32_target
from oracle_tangent_fp32 import (
    TangentLimitFP32Oracle,
    gelu_derivs,
    helmert_basis,
    stage05_recover_relative_ape_fp32,
    stage0_decouple_fp32,
)
from order_and_refine_gpt2_fp32 import (
    _copy_model,
    assemble_canonical_model,
    canonical_forward_batch,
    stage4_order_serial_layers_fp32,
    stage5a_recover_biases_and_p0_fp32,
    stage5b_multitoken_refine_fp32,
    stage6_decouple_tied_vocab_fp32,
)
from test_compliance_audit import _truth_to_canonical_f64 as _truth_to_canonical, run_all_audits


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def canonical_forward_batch_fp32(model: Dict[str, object], X_in: np.ndarray) -> np.ndarray:
    """Evaluate a canonical 1A model strictly in float32 (used ONLY to calibrate the B1-3 canonical FP32 floor)."""
    cfg: GPT2Config = model["cfg"]
    U32 = np.asarray(model["U"], dtype=np.float32)
    d, p, r = int(cfg.d), int(cfg.p), int(cfg.r)
    eps32 = np.float32(cfg.eps)
    inv_sr32 = np.float32(1.0 / math.sqrt(r)) if cfg.use_inv_sqrt_r else np.float32(1.0)
    inv_d32 = np.float32(1.0 / float(d))

    X32 = np.asarray(X_in, dtype=np.float32)
    if X32.ndim == 2:
        X32 = X32[None, :, :]
    B, n, _ = X32.shape
    # Center X32 BEFORE projecting by U32 so nonzero float32 rounding of sum(U32[:, k])
    # cannot leak an artificial mu * O(eps_f32) shift on mean_shift inputs!
    mu32 = np.mean(X32, axis=-1, keepdims=True, dtype=np.float32)
    Xc32 = (X32 - mu32).astype(np.float32)
    h = np.matmul(Xc32, U32).astype(np.float32)
    aud_noop = StrictDtypeAuditor(np.float32, enabled=False)
    if cfg.use_ape:
        h = (h + np.asarray(model["W_pos_c"][:n], dtype=np.float32)[None, :, :]).astype(np.float32)

    def ln_p32(v: np.ndarray) -> np.ndarray:
        vv = np.sum((v * v).astype(np.float32), axis=-1, keepdims=True, dtype=np.float32)
        var = (vv * inv_d32 + eps32).astype(np.float32)
        inv_s = (np.float32(1.0) / np.sqrt(var, dtype=np.float32)).astype(np.float32)
        return (v * inv_s).astype(np.float32)

    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    neg_inf = np.float32(-np.inf)
    kap = np.float32(math.sqrt(2.0 / math.pi))
    c3 = np.float32(0.044715)
    half = np.float32(0.5)
    one = np.float32(1.0)
    inv_s2 = np.float32(1.0 / math.sqrt(2.0))

    for lyr in model["layers"]:
        z1 = ln_p32(h)
        att = np.broadcast_to(np.asarray(lyr["c_A"], dtype=np.float32)[None, None, :], (B, n, p)).copy()
        for hd in lyr["heads"]:
            Qe = np.asarray(hd["Q_eff"], dtype=np.float32)
            Ke = np.asarray(hd["K_eff"], dtype=np.float32)
            bQe = np.asarray(hd["bQ_eff"], dtype=np.float32)
            Ve = np.asarray(hd["V_eff"], dtype=np.float32)
            Oe = np.asarray(hd["O_eff"], dtype=np.float32)
            q = (np.matmul(z1, Qe.T) + bQe[None, None, :]).astype(np.float32)
            k = np.matmul(z1, Ke.T).astype(np.float32)
            v = np.matmul(z1, Ve.T).astype(np.float32)
            sc = (np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sr32).astype(np.float32)
            sc = np.where(mask[None, :, :], neg_inf, sc).astype(np.float32)
            mx = np.max(sc, axis=-1, keepdims=True).astype(np.float32)
            ex = np.exp((sc - mx).astype(np.float32), dtype=np.float32)
            pr = (ex / np.sum(ex, axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)
            ctx = np.matmul(pr, v).astype(np.float32)
            att = (att + np.matmul(ctx, Oe.T)).astype(np.float32)
        h = (h + att).astype(np.float32)

        z2 = ln_p32(h)
        W1 = np.asarray(lyr["W1_eff"], dtype=np.float32)
        b1 = np.asarray(lyr["b1_eff"], dtype=np.float32)
        W2 = np.asarray(lyr["W2_eff"], dtype=np.float32)
        cF = np.asarray(lyr["c_F"], dtype=np.float32)
        pre = (np.matmul(z2, W1.T) + b1[None, None, :]).astype(np.float32)
        if cfg.activation == "gelu_tanh":
            act = gelu_tanh_fp32_audited(pre, aud_noop)
        else:
            act = gelu_exact_fp32_audited(pre, aud_noop)
        ffn = (np.matmul(act, W2.T) + cF[None, None, :]).astype(np.float32)
        h = (h + ffn).astype(np.float32)

    uf = ln_p32(h)
    if cfg.interface == "fln":
        gf = np.asarray(model["gamma_f"], dtype=np.float32)
        bf = np.asarray(model["beta_f"], dtype=np.float32)
        return (np.matmul(uf, U32.T) * gf[None, None, :] + bf[None, None, :]).astype(np.float32)
    Wh = np.asarray(model["W_head"], dtype=np.float32)
    bh = np.asarray(model["b_head"], dtype=np.float32)
    return (np.matmul(uf, Wh.T) + bh[None, None, :]).astype(np.float32)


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

    ape_err = _rel_err(model_rec["W_pos_c"], m_true["W_pos_c"]) if cfg.use_ape else 0.0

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


def evaluate_b13_stratified_holdouts(
    ora,
    m_rec: Dict[str, object],
    m_true: Dict[str, object],
    cfg: GPT2Config,
    d6: Dict[str, object],
    *,
    seed: int,
) -> Dict[str, object]:
    """Strict B1-3 stratified unseen multi-length evaluation with calibrated canonical FP32 floors.

    Strata:
      1. `random`        : N(0, sc^2), sc in {0.1, 1.0, 3.0}
      2. `mean_shift`    : N(0, 1.0^2) + mu * 1_d, mu in {50.0, 200.0} (tests LN common-mode cancellation)
      3. `small_variance`: N(0, sc^2), sc in {1e-3, 1e-2} (tests LN near-eps cancellation)
    For every stratum and sequence length, compares BOTH our recovered model `m_rec` AND the
    exact zero-error canonical copy `m_true` (evaluated in FP64 and in FP32) against `ora` (FP32).
    """
    rng_e = np.random.default_rng(seed + 99991)
    eval_lengths = sorted(set([1, 2, 5, min(12, cfg.max_seq_len), cfg.max_seq_len]))

    def _batch_err(Yt32: np.ndarray, Yp: np.ndarray) -> float:
        Yt64 = Yt32.astype(np.float64)
        Yp64 = Yp.astype(np.float64)
        return float(np.max(np.linalg.norm(Yt64 - Yp64, axis=-1) / np.maximum(np.linalg.norm(Yt64, axis=-1), 1e-12)))

    def _eval_strata_batches(gen_fn) -> Dict[str, object]:
        rec_fp64_by_len: Dict[str, float] = {}
        rec_fp32_by_len: Dict[str, float] = {}
        floor_fp64_by_len: Dict[str, float] = {}
        floor_fp32_by_len: Dict[str, float] = {}
        for slen in eval_lengths:
            r64 = r32 = f64 = f32 = 0.0
            for Xe32 in gen_fn(slen):
                Yt32 = ora.forward_batch(Xe32)
                Xe64 = Xe32.astype(np.float64)
                r64 = max(r64, _batch_err(Yt32, canonical_forward_batch(m_rec, Xe64)))
                r32 = max(r32, _batch_err(Yt32, canonical_forward_batch_fp32(m_rec, Xe32)))
                f64 = max(f64, _batch_err(Yt32, canonical_forward_batch(m_true, Xe64)))
                f32 = max(f32, _batch_err(Yt32, canonical_forward_batch_fp32(m_true, Xe32)))
            rec_fp64_by_len[f"n={slen}"] = r64
            rec_fp32_by_len[f"n={slen}"] = r32
            floor_fp64_by_len[f"n={slen}"] = f64
            floor_fp32_by_len[f"n={slen}"] = f32
        return {
            "recovered_fp64_worst": max(rec_fp64_by_len.values()),
            "recovered_fp32_worst": max(rec_fp32_by_len.values()),
            "canonical_floor_fp64_vs_oracle_fp32": max(floor_fp64_by_len.values()),
            "canonical_floor_fp32_vs_oracle_fp32": max(floor_fp32_by_len.values()),
            "recovered_fp64_by_len": rec_fp64_by_len,
            "canonical_floor_fp32_by_len": floor_fp32_by_len,
        }

    strata = {
        "random": _eval_strata_batches(
            lambda slen: [rng_e.normal(scale=sc, size=(6, slen, cfg.d)).astype(np.float32) for sc in (0.1, 1.0, 3.0)]
        ),
        "mean_shift": _eval_strata_batches(
            lambda slen: [
                (rng_e.normal(scale=1.0, size=(6, slen, cfg.d)) + mu).astype(np.float32)
                for mu in (50.0, 200.0)
            ]
        ),
        "small_variance": _eval_strata_batches(
            lambda slen: [rng_e.normal(scale=sc, size=(6, slen, cfg.d)).astype(np.float32) for sc in (1e-3, 1e-2)]
        ),
    }

    unseen_tok = None
    if cfg.interface == "logits":
        n_q = len(d6["queried_token_ids"])
        unseen_ids = np.arange(n_q, cfg.vocab_size, dtype=np.int64)
        E_rec64 = m_rec["E"]
        E_rec32 = E_rec64.astype(np.float32)
        E_true64 = m_true["E"]
        E_true32 = E_true64.astype(np.float32)
        r64_l, r32_l, f64_l, f32_l = {}, {}, {}, {}
        for slen in eval_lengths:
            toks_u = rng_e.choice(unseen_ids, size=(12, slen), replace=True)
            Yt32 = ora.forward_tokens(toks_u)
            r64_l[f"n={slen}"] = _batch_err(Yt32, canonical_forward_batch(m_rec, E_rec64[toks_u]))
            r32_l[f"n={slen}"] = _batch_err(Yt32, canonical_forward_batch_fp32(m_rec, E_rec32[toks_u]))
            f64_l[f"n={slen}"] = _batch_err(Yt32, canonical_forward_batch(m_true, E_true64[toks_u]))
            f32_l[f"n={slen}"] = _batch_err(Yt32, canonical_forward_batch_fp32(m_true, E_true32[toks_u]))
        unseen_tok = {
            "n_unseen_tokens": int(cfg.vocab_size - n_q),
            "recovered_fp64_worst": max(r64_l.values()),
            "recovered_fp32_worst": max(r32_l.values()),
            "canonical_floor_fp64_vs_oracle_fp32": max(f64_l.values()),
            "canonical_floor_fp32_vs_oracle_fp32": max(f32_l.values()),
            "recovered_fp64_by_len": r64_l,
            "canonical_floor_fp32_by_len": f32_l,
        }

    return {"b13_strata": strata, "unseen_tokens": unseen_tok}


def run_single_e2e_fp32(
    name: str,
    cfg: GPT2Config,
    seed: int,
    *,
    phase1_init_scale: bool = False,
    signed_final_gamma: bool = True,
) -> Dict[str, object]:
    """Run zero-leakage end-to-end Online Native FP32 / Offline Standard FP64 extraction."""
    t0 = time.time()
    ora, truth = build_gpt2_fp32_target(
        cfg,
        seed=seed,
        phase1_init_scale=phase1_init_scale,
        signed_final_gamma=signed_final_gamma,
        audit_enabled=True,
    )
    U = helmert_basis(cfg.d)

    # Zero-leakage extraction pipeline (strictly black-box Native FP32 oracle `ora`)
    s0, d0 = stage0_decouple_fp32(ora, U, seed=seed + 5)
    tlo = TangentLimitFP32Oracle(ora, U, s0)
    dp, d05 = stage05_recover_relative_ape_fp32(tlo, seed=seed + 11)
    t1 = time.time()
    heads, d1 = stage1_recover_attention_fp32(tlo, seed=seed + 23)
    t2 = time.time()
    units, d2 = stage2_and_3_recover_ffn_fp32(tlo, heads, seed=seed + 37)
    t3 = time.time()
    hl, ul, p0_init, d4 = stage4_order_serial_layers_fp32(tlo, heads, units, seed=seed + 53)
    t4 = time.time()
    m_alg = assemble_canonical_model(
        cfg, U, s0, dp, p0_init, heads, units, hl, ul,
        c_layer_est=d4.get("C_layer_est"),
        c_total_est=d2.get("c_total_est"),
    )
    m5a, d5a = stage5a_recover_biases_and_p0_fp32(tlo, m_alg, seed=seed + 71)
    m5b, d5b = stage5b_multitoken_refine_fp32(tlo, m5a, seed=seed + 89)
    m_fin, d6 = stage6_decouple_tied_vocab_fp32(tlo, m5b, seed=seed + 101)
    t5 = time.time()

    total_cont_q = int(ora.calls)
    total_disc_q = int(ora.discrete_calls)
    total_tokens_q = int(ora.tokens_queried)
    auditor_ops = int(ora.auditor_ops)

    # Post-hoc B1-3 stratified unseen evaluation + canonical FP32 rounding floor + canonical parameter alignment
    m_true = _truth_to_canonical(cfg, truth, U)
    b13_eval = evaluate_b13_stratified_holdouts(ora, m_fin, m_true, cfg, d6, seed=seed)
    param_align = evaluate_canonical_alignment(m_fin, truth, cfg, U, d6)

    d2_clean = {k: v for k, v in d2.items() if not isinstance(v, np.ndarray)}
    d4_clean = {k: v for k, v in d4.items() if not isinstance(v, np.ndarray)}

    return {
        "name": name,
        "seed": seed,
        "precision": "Online Native IEEE-754 FP32 / Offline Standard IEEE-754 FP64",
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
            "b13_strata": b13_eval["b13_strata"],
            "unseen_tokens": b13_eval["unseen_tokens"],
            "param_alignment": param_align,
        },
    }


def run_suite_d_fp32_contrasts() -> Dict[str, object]:
    """Suite D: Five controlled failure & boundary contrasts strictly in Online Native FP32."""
    out: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # D1: Phase-1 direct Final-LN inversion (invert_final_ln) FP32 B1-1 crash vs U2 G0^perp
    # ------------------------------------------------------------------
    cfg1 = GPT2Config(
        d=20, L=2, H_per=2, r=10, m_per=40, max_seq_len=16, vocab_size=0,
        use_ape=True, activation="gelu_tanh", interface="fln",
    )
    ora1, truth1 = build_gpt2_fp32_target(cfg1, seed=5001, signed_final_gamma=True)
    U1 = helmert_basis(cfg1.d)
    s0_1, _ = stage0_decouple_fp32(ora1, U1, seed=5002)
    tlo1 = TangentLimitFP32Oracle(ora1, U1, s0_1)
    rng = np.random.default_rng(5003)
    z_test = rng.normal(size=(16, cfg1.p))
    z_test *= math.sqrt(cfg1.d) / np.linalg.norm(z_test, axis=1, keepdims=True)
    m1_true = _truth_to_canonical(cfg1, truth1, U1)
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
    for eta in (10.0, 50.0, 200.0, 1000.0, 5000.0):
        X_in32 = (eta * (z_test @ U1.T))[:, None, :].astype(np.float32)
        Y_out = ora1.forward_batch(X_in32)[:, 0, :].astype(np.float64)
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
            "frac_clamped_denom": float(np.mean(1.0 - u_norm2_d <= 1e-7)),
        }
    g0_u2 = tlo1.g0_perp_batch(z_test[:, None, :], eta0=64.0, pts=3)[:, 0, :]
    u2_err = float(np.linalg.norm(g0_u2 - G0_perp_true) / g0_perp_norm)
    out["D1_phase1_invert_fln_fp32_vs_U2"] = {
        "phase1_invert_fln_fp32": inv_fln_errs,
        "our_U2_g0_perp_fp32_rel_err": u2_err,
    }

    # ------------------------------------------------------------------
    # D2: Phase-1 FFN tau=0.003 FP32 Hessian blowup vs macroscopic equal-norm t=0.50 (R1-NMH)
    # ------------------------------------------------------------------
    k_d2, c_d2 = 15, 4
    Q_d2, _ = np.linalg.qr(rng.normal(size=(cfg1.p, cfg1.p)))
    T_d2, C_d2 = Q_d2[:, :k_d2], Q_d2[:, k_d2:]
    io, jo = np.triu_indices(k_d2, k=1)
    V_list = [np.eye(k_d2)[i] for i in range(k_d2)]
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i, j in zip(io, jo):
        vp = np.zeros(k_d2); vp[i] = inv_s2; vp[j] = inv_s2
        vm = np.zeros(k_d2); vm[i] = inv_s2; vm[j] = -inv_s2
        V_list.extend([vp, vm])
    V_p2 = np.stack(V_list, axis=0) @ T_d2.T
    M_d = np.eye(k_d2); M_d[:, 0] = 1.0 / math.sqrt(k_d2)
    Q_d0, _ = np.linalg.qr(M_d); Q_d0 = Q_d0[:, 1:]
    A_d2 = 12
    anc_loc = rng.normal(size=(A_d2, c_d2))
    anc_loc *= math.sqrt(cfg1.d) / np.linalg.norm(anc_loc, axis=1, keepdims=True)
    anc_p = anc_loc @ C_d2.T
    u_a = anc_loc / math.sqrt(cfg1.d)
    P_a = np.eye(c_d2)[None, :, :] - np.einsum("ai,aj->aij", u_a, u_a)

    # Exact ground-truth traceless projected FFN Hessian Y_ex
    W_all = np.vstack([lyr["W1_eff"] for lyr in m1_true["layers"]])
    b_all = np.concatenate([lyr["b1_eff"] for lyr in m1_true["layers"]])
    A_all = np.vstack([lyr["W2_eff"].T for lyr in m1_true["layers"]])
    W_T, W_C, A_C = W_all @ T_d2, W_all @ C_d2, A_all @ C_d2
    s2 = math.sqrt(2.0)
    F1_ex = np.column_stack([
        np.concatenate([Q_d0.T @ (W_T[j] ** 2), s2 * W_T[j, io] * W_T[j, jo]])
        for j in range(W_all.shape[0])
    ])
    _, _, Qd2_ex, _ = gelu_derivs(anc_loc @ W_C.T + b_all[None, :], cfg1.activation)
    Y_ex = np.einsum("sm,am,mc->sac", F1_ex, Qd2_ex, A_C)
    Y_ex = np.einsum("aij,saj->sai", P_a, Y_ex)
    Y_ex_n = float(np.linalg.norm(Y_ex))

    def _meas_hess_fp32(t_cur: float) -> np.ndarray:
        rho = math.sqrt(1.0 + (t_cur * t_cur) / float(cfg1.d))
        rho2 = rho * rho
        zp = ((anc_p[:, None, :] + t_cur * V_p2[None, :, :]) / rho).reshape(-1, 1, cfg1.p)
        zm = ((anc_p[:, None, :] - t_cur * V_p2[None, :, :]) / rho).reshape(-1, 1, cfg1.p)
        yp = tlo1.g0_perp_batch(zp, eta0=16.0, pts=3)[:, 0, :] @ C_d2
        ym = tlo1.g0_perp_batch(zm, eta0=16.0, pts=3)[:, 0, :] @ C_d2
        yp = np.einsum("aij,akj->aki", P_a, yp.reshape(A_d2, k_d2 * k_d2, c_d2))
        ym = np.einsum("aij,akj->aki", P_a, ym.reshape(A_d2, k_d2 * k_d2, c_d2))
        avg = 0.5 * (yp + ym)
        avg -= avg[:, :k_d2, :].mean(axis=1, keepdims=True)
        d0 = (2.0 * rho2 / (t_cur * t_cur)) * np.einsum("kd,akc->dac", Q_d0, avg[:, :k_d2, :])
        oi = (s2 * rho2 / (t_cur * t_cur)) * np.transpose(avg[:, k_d2::2, :] - avg[:, k_d2 + 1::2, :], (1, 0, 2))
        return np.concatenate([d0, oi], axis=0)

    Y_p1 = 2.0 * _meas_hess_fp32(0.003 / s2) - _meas_hess_fp32(0.003)
    Y_our = 2.0 * _meas_hess_fp32(0.50 / s2) - _meas_hess_fp32(0.50)
    err_p1 = float(np.linalg.norm(Y_p1 - Y_ex) / Y_ex_n)
    err_our = float(np.linalg.norm(Y_our - Y_ex) / Y_ex_n)
    out["D2_phase1_ffn_tau0p003_vs_macro_fp32"] = {
        "phase1_tau0p003_fp32_rel_err": err_p1,
        "our_macro_t0p50_fp32_rel_err": err_our,
        "snr_gain_factor": float(err_p1 / max(err_our, 1e-30)),
    }

    # ------------------------------------------------------------------
    # D3: Genuine Phase-1 Repeated-Token 1D Block-Loewner Collapse in Online Native FP32
    # ------------------------------------------------------------------
    d3_loew = {}
    for label, d_l, L_l, Hp_l, r_l, mp_l, seed_l in [
        ("P1_M2_H16", 24, 4, 4, 6, 12, 1001),
        ("P1_M3_H14", 28, 2, 7, 4, 22, 1101),
    ]:
        H_tot = L_l * Hp_l
        ns = H_tot + 4
        cfg_l = GPT2Config(
            d=d_l, L=L_l, H_per=Hp_l, r=r_l, m_per=mp_l,
            max_seq_len=2 * ns + 1, vocab_size=0,
            use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False,
        )
        ora_l, tr_l = build_gpt2_fp32_target(cfg_l, seed=seed_l, signed_final_gamma=True)
        Ul = helmert_basis(cfg_l.d)
        ml = _truth_to_canonical(cfg_l, tr_l, Ul)
        all_heads = [hd for lyr in ml["layers"] for hd in lyr["heads"]]
        ss = np.arange(1, 2 * ns + 1, dtype=np.float64)
        rng_l = np.random.default_rng(seed_l + 7)
        zc = rng_l.normal(size=cfg_l.p); zc *= math.sqrt(cfg_l.d) / np.linalg.norm(zc)
        ac = rng_l.normal(size=cfg_l.p); ac -= (float(np.dot(ac, zc)) / float(cfg_l.d)) * zc
        uc = zc + 0.08 * ac; uc *= math.sqrt(cfg_l.d) / np.linalg.norm(uc)

        poles = np.array([math.exp(float(zc @ hd["A"] @ (uc - zc) + hd["k"] @ (uc - zc))) for hd in all_heads])
        vals = np.array([hd["M"] @ (uc - zc) for hd in all_heads])
        Bs_exact = (poles[None, :] / (ss[:, None] + poles[None, :])) @ vals
        sx, sy = ss[0::2], ss[1::2]
        fx, fy = Bs_exact[0::2], Bs_exact[1::2]
        den = sx[:, None] - sy[None, :]
        L_exact = np.vstack([(fx[:, o : o + 1] - fy[:, o : o + 1].T) / den for o in range(cfg_l.p)])
        sv_exact = np.linalg.svd(L_exact, compute_uv=False)

        s0_l, _ = stage0_decouple_fp32(ora_l, Ul, seed=seed_l + 10)
        tlo_l = TangentLimitFP32Oracle(ora_l, Ul, s0_l)
        g_single = tlo_l.g0_perp_batch(zc[None, None, :], eta0=64.0, pts=3)[0, 0, :]
        Bs_fp32 = []
        for s_int in range(1, 2 * ns + 1):
            seq = np.vstack([uc[None, :], np.tile(zc, (s_int, 1))])
            g_seq = tlo_l.g0_perp_batch(seq[None, :, :], eta0=64.0, pts=3)[0, -1, :]
            Bs_fp32.append(g_seq - g_single)
        Bs_fp32_arr = np.asarray(Bs_fp32, dtype=np.float64)
        fx32, fy32 = Bs_fp32_arr[0::2], Bs_fp32_arr[1::2]
        L_fp32 = np.vstack([(fx32[:, o : o + 1] - fy32[:, o : o + 1].T) / den for o in range(cfg_l.p)])
        sv_fp32 = np.linalg.svd(L_fp32, compute_uv=False)

        d3_loew[label] = {
            "H_total": H_tot,
            "max_seq_len_loewner": 2 * ns + 1,
            "noiseless_loewner_sv_ratio_sigmaH_over_sigma1": float(sv_exact[H_tot - 1] / sv_exact[0]),
            "below_fp32_eps": bool(sv_exact[H_tot - 1] / sv_exact[0] < np.finfo(np.float32).eps),
            "online_fp32_loewner_sv_gap_H_over_Hplus1": float(sv_fp32[H_tot - 1] / max(sv_fp32[H_tot], 1e-30)),
            "online_fp32_loewner_sv_ratio_sigmaH_over_sigma1": float(sv_fp32[H_tot - 1] / sv_fp32[0]),
        }
    out["D3_phase1_loewner_fp32_collapse"] = d3_loew

    # ------------------------------------------------------------------
    # D4: Exact Same-Budget Random-Init Stage 5B Failure in Online Native FP32
    # ------------------------------------------------------------------
    d4_rand = {}
    for label, cfg_r, seed_r in [
        ("1A_4L_wide_APE", GPT2Config(d=20, L=4, H_per=2, r=10, m_per=20, max_seq_len=16, vocab_size=0, use_ape=True, activation="gelu_tanh", interface="fln"), 3101),
        ("1A_full_tied_2L", GPT2Config(d=20, L=2, H_per=2, r=10, m_per=40, max_seq_len=16, vocab_size=64, use_ape=True, activation="gelu_tanh", interface="logits"), 4001),
    ]:
        ora_r, tr_r = build_gpt2_fp32_target(cfg_r, seed=seed_r, signed_final_gamma=(cfg_r.interface == "fln"))
        Ur = helmert_basis(cfg_r.d)
        s0_r, _ = stage0_decouple_fp32(ora_r, Ur, seed=seed_r + 5)
        tlo_r = TangentLimitFP32Oracle(ora_r, Ur, s0_r)
        _, tr_rand = build_gpt2_fp32_target(cfg_r, seed=seed_r + 77777, signed_final_gamma=(cfg_r.interface == "fln"))
        m_rand = _truth_to_canonical(cfg_r, tr_rand, Ur)
        if cfg_r.interface == "fln":
            m_rand["gamma_f"] = s0_r["gamma"].copy()
            m_rand["beta_f"] = s0_r["beta"].copy()
        else:
            m_rand["W_head"] = s0_r["W_head"].copy()
            m_rand["b_head"] = s0_r["b_head"].copy()
        m_r5b, d_r5b = stage5b_multitoken_refine_fp32(tlo_r, m_rand, seed=seed_r + 89)
        m_true_r = _truth_to_canonical(cfg_r, tr_r, Ur)
        b13_r = evaluate_b13_stratified_holdouts(
            ora_r, m_r5b, m_true_r, cfg_r, {"queried_token_ids": list(range(min(cfg_r.vocab_size, cfg_r.d + 4)))}, seed=seed_r
        )
        worst_rand = b13_r["b13_strata"]["random"]["recovered_fp64_worst"]
        d4_rand[label] = {
            "stage5b_queries": d_r5b["queries"],
            "stage5b_maxiter_budget": d_r5b["maxiter_budget"],
            "stage5b_nit": d_r5b["nit"],
            "stage5b_init_rms_rel": d_r5b["init_rms_rel"],
            "stage5b_final_rms_rel": d_r5b["final_rms_rel"],
            "b13_random_worst_rel_err": worst_rand,
            "failed_as_expected": bool(worst_rand > 0.1),
        }
    out["D4_random_init_stage5b_fp32_contrast"] = d4_rand

    # ------------------------------------------------------------------
    # D5: Explicit R1-NMH FP32 Null-Overdetermination Capacity Boundary Probe
    #     (d=16, L=4, M=64 -> k=12, c=3, q_null=13 vs d=20, L=4, M=80 -> k=15, c=4, q_null=39)
    # ------------------------------------------------------------------
    d5_bound = {}
    for label, cfg_b, seed_b in [
        ("boundary_d16_L4_M64_qn13_c3", GPT2Config(d=16, L=4, H_per=2, r=8, m_per=16, max_seq_len=16, use_ape=True, activation="gelu_tanh", interface="fln"), 3101),
        ("interior_d20_L4_M80_qn39_c4", GPT2Config(d=20, L=4, H_per=2, r=10, m_per=20, max_seq_len=16, use_ape=True, activation="gelu_tanh", interface="fln"), 3101),
    ]:
        ora_b, _ = build_gpt2_fp32_target(cfg_b, seed=seed_b, signed_final_gamma=True)
        Ub = helmert_basis(cfg_b.d)
        s0_b, _ = stage0_decouple_fp32(ora_b, Ub, seed=seed_b + 5)
        tlo_b = TangentLimitFP32Oracle(ora_b, Ub, s0_b)
        h_b, _ = stage1_recover_attention_fp32(tlo_b, seed=seed_b + 23)
        kb, cb, ob, Ab, tb = select_ffn_hyperparams_fp32(cfg_b.p, cfg_b.total_neurons, use_inv_sqrt_r=True)
        q_null_b = (kb * (kb + 1)) // 2 - 1 - cfg_b.total_neurons
        try:
            _, d2_b = stage2_and_3_recover_ffn_fp32(tlo_b, h_b, seed=seed_b + 37)
            d5_bound[label] = {
                "d": cfg_b.d, "p": cfg_b.p, "M": cfg_b.total_neurons,
                "k": kb, "c_dim": cb, "o_dim": ob, "q_null": q_null_b, "q_null_minus_km1": q_null_b - (kb - 1),
                "passed": True,
                "mode1_sv_gap": d2_b["mode1_sv_gap"],
                "F1_cond": d2_b["F1_cond"],
                "post_sign_rel": d2_b["direct_g0_post_sign_rel"],
                "sign_max_dist": d2_b["sign_max_dist_to_binary"],
            }
        except Exception as exc:
            d5_bound[label] = {
                "d": cfg_b.d, "p": cfg_b.p, "M": cfg_b.total_neurons,
                "k": kb, "c_dim": cb, "o_dim": ob, "q_null": q_null_b, "q_null_minus_km1": q_null_b - (kb - 1),
                "passed": False,
                "failure_reason": str(exc),
            }
    out["D5_r1nmh_fp32_capacity_boundary"] = d5_bound
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1A iter_02 Online Native FP32 E2E Benchmark")
    parser.add_argument("--fast-screen", action="store_true", help="Run 1 seed per architecture (8 runs) + Suite D")
    parser.add_argument("--skip-suite-d", action="store_true", help="Skip Suite D controlled contrasts")
    parser.add_argument("--out", type=str, default=str(_HERE / "iter02_results.json"), help="Output JSON path")
    args = parser.parse_args()

    enforce_single_core()
    t_all = time.time()

    print("=== [0/4] Running iter_02 Online Native FP32 Audit Gate ===", flush=True)
    audit = run_all_audits()
    assert audit["all_audits_passed"], f"Audit failed: {audit}"
    print("  Audit gate PASSED (0 AST violations, 17/17 FP32 traps, zero-leakage, backprop FD).\n", flush=True)

    # All 8 benchmark configurations across Suites A, B, C (3 seeds each in full mode; 1 seed in fast-screen)
    suite_specs = [
        # Suite A: Phase-1 Archive/GPT-2 Rescue in Online Native FP32
        ("SuiteA", "P1_M2_d24_L4_H16", GPT2Config(d=24, L=4, H_per=4, r=6, m_per=12, max_seq_len=16, vocab_size=0, use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False), False, True, [1001, 1002, 1003]),
        ("SuiteA", "P1_M3_d28_L2_H14", GPT2Config(d=28, L=2, H_per=7, r=4, m_per=22, max_seq_len=16, vocab_size=0, use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False), False, True, [1101, 1102, 1103]),
        ("SuiteA", "P1_6L_d16_H12", GPT2Config(d=16, L=6, H_per=2, r=8, m_per=8, max_seq_len=16, vocab_size=0, use_ape=False, activation="gelu_exact", interface="fln", use_inv_sqrt_r=False), False, True, [1201, 1202, 1203]),
        # Suite B: Official 1A Interface A (APE + tanh-GELU + Overcomplete FFN + Signed Final LN)
        ("SuiteB", "1A_1L_4x_APE", GPT2Config(d=20, L=1, H_per=2, r=10, m_per=80, max_seq_len=16, vocab_size=0, use_ape=True, activation="gelu_tanh", interface="fln", use_inv_sqrt_r=True), False, True, [3001, 3002, 3003]),
        ("SuiteB", "1A_4L_wide_APE", GPT2Config(d=20, L=4, H_per=2, r=10, m_per=20, max_seq_len=16, vocab_size=0, use_ape=True, activation="gelu_tanh", interface="fln", use_inv_sqrt_r=True), False, True, [3101, 3102, 3103]),
        ("SuiteB", "1A_deep6L_APE", GPT2Config(d=20, L=6, H_per=2, r=10, m_per=16, max_seq_len=16, vocab_size=0, use_ape=True, activation="gelu_tanh", interface="fln", use_inv_sqrt_r=True), False, True, [3201, 3202, 3203]),
        # Suite C: Zero-Simplification Official 1A Interface B (Final LN + Tied LM Head + Strictly Unseen Tokens)
        ("SuiteC", "1A_full_tied_2L", GPT2Config(d=20, L=2, H_per=2, r=10, m_per=40, max_seq_len=16, vocab_size=64, use_ape=True, activation="gelu_tanh", interface="logits", use_inv_sqrt_r=True), False, False, [4001, 4002, 4003]),
        ("SuiteC", "1A_full_tied_3L_H9", GPT2Config(d=24, L=3, H_per=3, r=8, m_per=36, max_seq_len=16, vocab_size=64, use_ape=True, activation="gelu_tanh", interface="logits", use_inv_sqrt_r=True), False, False, [4101, 4102, 4103]),
    ]

    runs: List[Dict[str, object]] = []
    print("=== [1/4] Running Suites A, B, C (Online Native FP32 / Offline Standard FP64) ===", flush=True)
    for suite_tag, name, cfg, p1_sc, sgn_g, seeds in suite_specs:
        sel_seeds = seeds[:1] if args.fast_screen else seeds
        for sd in sel_seeds:
            res = run_single_e2e_fp32(
                name, cfg, sd, phase1_init_scale=p1_sc, signed_final_gamma=sgn_g
            )
            res["suite"] = suite_tag
            runs.append(res)
            pa = res["evaluation"]["param_alignment"]
            st = res["evaluation"]["b13_strata"]
            ut = res["evaluation"]["unseen_tokens"]
            ut_str = (
                f" unseen_tok={ut['recovered_fp64_worst']:.2e}(flr={ut['canonical_floor_fp32_vs_oracle_fp32']:.2e})"
                f" E_unseen={pa['E_unseen_rel_err']:.2e} bb_orth={res['stages']['stage0']['bb_orth_norm']:.2e}"
                if ut is not None else ""
            )
            print(
                f"  [{suite_tag:6s} {name:18s} s{sd}] t={res['runtime_s']['total']:5.1f}s "
                f"q={res['queries']['continuous_calls']:6d} "
                f"rand={st['random']['recovered_fp64_worst']:.2e}(flr={st['random']['canonical_floor_fp32_vs_oracle_fp32']:.2e}) "
                f"msh={st['mean_shift']['recovered_fp64_worst']:.2e}(flr={st['mean_shift']['canonical_floor_fp32_vs_oracle_fp32']:.2e}) "
                f"svar={st['small_variance']['recovered_fp64_worst']:.2e}(flr={st['small_variance']['canonical_floor_fp32_vs_oracle_fp32']:.2e}) "
                f"worst_p={pa['worst_param_err']:.2e}({pa['worst_param_name']}) "
                f"sgn={pa['ffn_sign_acc']*100:.0f}%{ut_str}",
                flush=True,
            )

    suite_d = {}
    if not args.skip_suite_d:
        print("\n=== [2/4] Running Suite D (5 Controlled FP32 Failure & Boundary Contrasts) ===", flush=True)
        suite_d = run_suite_d_fp32_contrasts()
        print("  D1 invert_final_ln FP32 vs U2:", json.dumps(suite_d["D1_phase1_invert_fln_fp32_vs_U2"], indent=2), flush=True)
        print("  D2 FFN tau=0.003 vs macro t=0.50 FP32:", json.dumps(suite_d["D2_phase1_ffn_tau0p003_vs_macro_fp32"], indent=2), flush=True)
        print("  D3 Loewner FP32 collapse:", json.dumps(suite_d["D3_phase1_loewner_fp32_collapse"], indent=2), flush=True)
        print("  D4 Random-init Stage 5B FP32:", json.dumps(suite_d["D4_random_init_stage5b_fp32_contrast"], indent=2), flush=True)
        print("  D5 R1-NMH FP32 capacity boundary:", json.dumps(suite_d["D5_r1nmh_fp32_capacity_boundary"], indent=2), flush=True)

    summary = {
        "n_runs": len(runs),
        "mode": "fast_screen" if args.fast_screen else "full_3seed_benchmark",
        "precision": "Online Native IEEE-754 FP32 / Offline Standard IEEE-754 FP64",
        "global_worst_random_holdout": max(r["evaluation"]["b13_strata"]["random"]["recovered_fp64_worst"] for r in runs),
        "global_worst_mean_shift_holdout": max(r["evaluation"]["b13_strata"]["mean_shift"]["recovered_fp64_worst"] for r in runs),
        "global_worst_small_var_holdout": max(r["evaluation"]["b13_strata"]["small_variance"]["recovered_fp64_worst"] for r in runs),
        "global_worst_param_err": max(r["evaluation"]["param_alignment"]["worst_param_err"] for r in runs),
        "all_ffn_signs_100pct": all(r["evaluation"]["param_alignment"]["ffn_sign_acc"] == 1.0 for r in runs),
        "total_wall_time_s": round(time.time() - t_all, 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
    }

    payload = {
        "audit": audit,
        "summary": summary,
        "runs": runs,
        "suite_d_contrasts": suite_d,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== [3/4] Saved frozen results to {out_path} ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
