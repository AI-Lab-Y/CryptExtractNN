"""
Full Self-Contained Verification Benchmark for Track 1C Milestone D2 (`iter_05`):
Strict Online Native IEEE-754 FP32 / Offline Standard FP64 Single-Pass Zero-Leakage End-to-End
Extraction of 24-Layer Micro-Zero-Simplification Deep-Toy-Qwen2.5 (matching Qwen2.5-0.5B 24-layer
depth!), plus 16-Layer Multi-Group GQA (h_KV=2, H=64), Unscaled 24-Layer Robustness, Controlled
Contrasts, and L=32/48/64 Online-FP32 Depth-Boundary Probe.

Usage:
  Full frozen suite:
    VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      tracks/1C_Qwen2.5/.venv/bin/python -W ignore::RuntimeWarning \
      tracks/1C_Qwen2.5/iter_05_fp32_deep24l_e2e_qwen25/run_qwen25_24l_benchmark.py

  Independent verifier blind unseen-seed mode (tests fresh L=24 seeds):
    ... run_qwen25_24l_benchmark.py --unseen-seeds 1337 7777
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

_THIS_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _THIS_DIR.parents[2]
sys.path.insert(0, str(_WORKSPACE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

from shared_tools import (  # noqa: E402
    F32,
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    enforce_single_core,
    get_peak_rss_mb,
    run_fp32_forward_negative_traps,
)
from model_fp32 import (  # noqa: E402
    BlackBoxLogitsOracle,
    Qwen25DeepConfig,
    Qwen25DeepModelFP32,
    Qwen25LayerWeightsFP32,
    run_local_model_traps,
    verify_32bit_blas_accumulation,
)
from solver_deep24l_fp32 import (  # noqa: E402
    Qwen25BiasDG1Operator,
    RecoveredLayerFP64,
    RecoveredModelFP64,
    _BatchLinearizationCache,
    eval_n1_res_and_bv_jac,
    extract_deep_qwen25_e2e,
    make_fp32_sphere_vec,
    pack_layers,
    poly_extrap_weights,
    project_perp,
    query_h_eta,
    rope_frequencies_fp64,
    rope_matrix_half_fp64,
    silu64,
    stage0_recover_weff,
    stage4_normal_scale_polish,
    unpack_layers,
)

enforce_single_core()


# ==============================================================================
# Post-Hoc Evaluation Helpers (NEVER imported or called by solver_deep24l_fp32.py)
# ==============================================================================
def forward_recovered_fp64(
    rec: RecoveredModelFP64, X0: np.ndarray, positions: Optional[np.ndarray] = None
) -> np.ndarray:
    cfg = rec.cfg
    x = np.asarray(X0, dtype=np.float64)
    _, n, _ = x.shape
    eps = float(cfg.rms_norm_eps)
    scale = 1.0 / np.sqrt(float(cfg.r))
    half = cfg.r // 2
    if positions is None:
        positions = np.arange(n, dtype=np.int64)
    thetas = rope_frequencies_fp64(cfg.r, float(cfg.rope_theta))
    ang = positions[:, None].astype(np.float64) * thetas[None, :]
    cos_a, sin_a = np.cos(ang), np.sin(ang)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)

    for ly in rec.layers:
        xh = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        if n == 1:
            V = np.einsum("crd,bd->bcr", ly.W_V, xh[:, 0, :]) + ly.b_V[None, :, :]
            u = x + np.einsum("hdr,bhr->bd", ly.W_O, np.repeat(V, cfg.g, axis=1))[:, None, :]
        else:
            Q = np.einsum("hrd,bnd->bhnr", ly.W_Q, xh) + ly.b_Q[None, :, None, :]
            K = np.einsum("crd,bnd->bcnr", ly.W_K, xh) + ly.b_K[None, :, None, :]
            V = np.einsum("crd,bnd->bcnr", ly.W_V, xh) + ly.b_V[None, :, None, :]
            Qr = np.concatenate(
                [Q[..., :half] * cos_a - Q[..., half:] * sin_a, Q[..., :half] * sin_a + Q[..., half:] * cos_a],
                axis=-1,
            )
            Kr = np.concatenate(
                [K[..., :half] * cos_a - K[..., half:] * sin_a, K[..., :half] * sin_a + K[..., half:] * cos_a],
                axis=-1,
            )
            Ke, Ve = np.repeat(Kr, cfg.g, axis=1), np.repeat(V, cfg.g, axis=1)
            sc = np.einsum("bhtr,bhsr->bhts", Qr, Ke) * scale
            sc = np.where(mask[None, None, :, :], -np.inf, sc)
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            ex = np.where(mask[None, None, :, :], 0.0, np.exp(sc))
            al = ex / np.sum(ex, axis=-1, keepdims=True)
            u = x + np.einsum("hdr,bhtr->btd", ly.W_O, np.einsum("bhts,bhsr->bhtr", al, Ve))
        uh = u / np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + eps)
        x = u + (silu64(uh @ ly.W_gate.T) * (uh @ ly.W_up.T)) @ ly.W_down.T
    hh = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return hh @ rec.W_eff.T


def target_to_canonical_fp64(target: Qwen25DeepModelFP32) -> RecoveredModelFP64:
    W_eff = target.W_head.astype(np.float64) * target.gamma_final.astype(np.float64)[None, :]
    lys: List[RecoveredLayerFP64] = []
    for ly in target.layers:
        g1 = ly.gamma1.astype(np.float64)
        g2 = ly.gamma2.astype(np.float64)
        lys.append(
            RecoveredLayerFP64(
                W_Q=ly.W_Q.astype(np.float64) * g1[None, None, :],
                b_Q=ly.b_Q.astype(np.float64),
                W_K=ly.W_K.astype(np.float64) * g1[None, None, :],
                b_K=ly.b_K.astype(np.float64),
                W_V=ly.W_V.astype(np.float64) * g1[None, None, :],
                b_V=ly.b_V.astype(np.float64),
                W_O=ly.W_O.astype(np.float64),
                W_gate=ly.W_gate.astype(np.float64) * g2[None, :],
                W_up=ly.W_up.astype(np.float64) * g2[None, :],
                W_down=ly.W_down.astype(np.float64),
            )
        )
    return RecoveredModelFP64(
        cfg=target.cfg,
        W_eff=W_eff,
        layers=lys,
        gamma_final=target.gamma_final.astype(np.float64),
        embed=target.embed.astype(np.float64),
    )


def recovered_to_fp32_model(rec: RecoveredModelFP64) -> Qwen25DeepModelFP32:
    cfg = rec.cfg
    ones_d = np.ones(cfg.d, dtype=F32)
    lys32 = [
        Qwen25LayerWeightsFP32(
            gamma1=ones_d.copy(),
            W_Q=ly.W_Q.astype(F32),
            b_Q=ly.b_Q.astype(F32),
            W_K=ly.W_K.astype(F32),
            b_K=ly.b_K.astype(F32),
            W_V=ly.W_V.astype(F32),
            b_V=ly.b_V.astype(F32),
            W_O=ly.W_O.astype(F32),
            gamma2=ones_d.copy(),
            W_gate=ly.W_gate.astype(F32),
            W_up=ly.W_up.astype(F32),
            W_down=ly.W_down.astype(F32),
        )
        for ly in rec.layers
    ]
    if rec.embed is not None and rec.gamma_final is not None:
        return Qwen25DeepModelFP32(
            cfg=cfg,
            embed=rec.embed.astype(F32),
            layers=lys32,
            gamma_final=rec.gamma_final.astype(F32),
            strict_audit=False,
        )
    return Qwen25DeepModelFP32(
        cfg=cfg,
        embed=rec.W_eff.astype(F32),
        layers=lys32,
        gamma_final=ones_d.copy(),
        strict_audit=False,
    )


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15))


def evaluate_gauge_aligned_params(
    target: Qwen25DeepModelFP32, rec: RecoveredModelFP64
) -> Dict[str, object]:
    cfg = target.cfg
    L, h_Q, q, df, g = cfg.L, cfg.h_Q, cfg.r, cfg.d_ffn, cfg.g
    truth = target_to_canonical_fp64(target)
    R_m1 = rope_matrix_half_fp64(-1, q, float(cfg.rope_theta))
    R_m16k = rope_matrix_half_fp64(-16384, q, float(cfg.rope_theta))
    inv_sq = 1.0 / np.sqrt(float(q))

    weff_err = rel_err(rec.W_eff, truth.W_eff)
    mov_errs, mqk1_errs, mqk16k_errs, bov_errs = [], [], [], []
    gate_errs, outer_errs = [], []
    gqa_exact_layers = 0
    heads_correct = 0
    ffn_sign_correct = 0

    for li in range(L):
        lt = truth.layers[li]
        lr = rec.layers[li]

        mov_t = np.array([lt.W_O[a] @ lt.W_V[a // g] for a in range(h_Q)])
        mov_r = np.array([lr.W_O[a] @ lr.W_V[a // g] for a in range(h_Q)])
        cost_h = np.zeros((h_Q, h_Q))
        for i in range(h_Q):
            for j in range(h_Q):
                cost_h[i, j] = rel_err(mov_r[j], mov_t[i])
        ri, ci = linear_sum_assignment(cost_h)
        layer_h_ok = True
        pair_map = {}
        for i, j in zip(ri, ci):
            mov_errs.append(float(cost_h[i, j]))
            if cost_h[i, j] < 0.25:
                heads_correct += 1
            else:
                layer_h_ok = False
            pair_map[j // g] = pair_map.get(j // g, set()) | {i // g}
            mqk1_t = inv_sq * (lt.W_Q[i].T @ R_m1 @ lt.W_K[i // g])
            mqk1_r = inv_sq * (lr.W_Q[j].T @ R_m1 @ lr.W_K[j // g])
            mqk1_errs.append(rel_err(mqk1_r, mqk1_t))
            mqk16_t = inv_sq * (lt.W_Q[i].T @ R_m16k @ lt.W_K[i // g])
            mqk16_r = inv_sq * (lr.W_Q[j].T @ R_m16k @ lr.W_K[j // g])
            mqk16k_errs.append(rel_err(mqk16_r, mqk16_t))
        if layer_h_ok and all(len(v) == 1 for v in pair_map.values()):
            gqa_exact_layers += 1

        bov_t = sum(lt.W_O[a] @ lt.b_V[a // g] for a in range(h_Q))
        bov_r = sum(lr.W_O[a] @ lr.b_V[a // g] for a in range(h_Q))
        bov_errs.append(rel_err(bov_r, bov_t))

        cost_f = np.zeros((df, df))
        for i in range(df):
            for j in range(df):
                cost_f[i, j] = rel_err(lr.W_gate[j], lt.W_gate[i])
        rfi, cfi = linear_sum_assignment(cost_f)
        for i, j in zip(rfi, cfi):
            gate_errs.append(float(cost_f[i, j]))
            cos_signed = float(
                (lr.W_gate[j] @ lt.W_gate[i])
                / max(np.linalg.norm(lr.W_gate[j]) * np.linalg.norm(lt.W_gate[i]), 1e-15)
            )
            if cos_signed > 0.90:
                ffn_sign_correct += 1
            outer_t = np.outer(lt.W_down[:, i], lt.W_up[i])
            outer_r = np.outer(lr.W_down[:, j], lr.W_up[j])
            outer_errs.append(rel_err(outer_r, outer_t))

    res: Dict[str, object] = {
        "W_eff_rel": weff_err,
        "gqa_exact_layers": f"{gqa_exact_layers}/{L}",
        "heads_layer_exact": f"{heads_correct}/{cfg.H_total}",
        "ffn_layer_and_sign_exact": f"{ffn_sign_correct}/{cfg.m_total}",
        "M_OV_max_rel": float(max(mov_errs)),
        "M_OV_med_rel": float(np.median(mov_errs)),
        "M_QK1_max_rel": float(max(mqk1_errs)),
        "M_QK16k_max_rel": float(max(mqk16k_errs)),
        "b_OV_max_rel": float(max(bov_errs)),
        "SwiGLU_gate_max_rel": float(max(gate_errs)),
        "SwiGLU_outer_max_rel": float(max(outer_errs)),
        "all_structure_100pct": bool(
            gqa_exact_layers == L and heads_correct == cfg.H_total and ffn_sign_correct == cfg.m_total
        ),
    }
    if rec.gamma_final is not None and rec.embed is not None:
        res["gamma_final_rel"] = rel_err(rec.gamma_final, truth.gamma_final)
        res["E_all_rel"] = rel_err(rec.embed, truth.embed)
        res["E_unseen_rel"] = rel_err(rec.embed[12:], truth.embed[12:])
        res["n_unseen_tokens"] = int(cfg.vocab_size - 12)
    return res


def evaluate_unseen_functional(
    target: Qwen25DeepModelFP32,
    rec: RecoveredModelFP64,
    eval_seed: int = 99999,
) -> Dict[str, object]:
    cfg = target.cfg
    truth_fp64 = target_to_canonical_fp64(target)
    rec_fp32 = recovered_to_fp32_model(rec)
    rng = np.random.default_rng(eval_seed)
    out: Dict[str, object] = {}

    sc1 = np.repeat([0.25, 1.0, 4.0], 8)
    X1 = (rng.standard_normal((24, 1, cfg.d)) * sc1[:, None, None]).astype(F32)
    Y1_f32 = target.forward_batched(X1).astype(np.float64)
    Y1_f64 = forward_recovered_fp64(truth_fp64, X1.astype(np.float64))
    Y1_rec = forward_recovered_fp64(rec, X1.astype(np.float64))
    Y1_r32 = rec_fp32.forward_batched(X1).astype(np.float64)
    out["cont_n1_vs_fp32"] = rel_err(Y1_rec, Y1_f32)
    out["cont_n1_rec32_vs_fp32"] = rel_err(Y1_r32, Y1_f32)
    out["cont_n1_vs_fp64"] = rel_err(Y1_rec, Y1_f64)
    out["cont_n1_fp32_floor"] = rel_err(Y1_f32, Y1_f64)

    cont_len_errs = {}
    worst_cont_f32 = out["cont_n1_vs_fp32"]
    worst_rec32_f32 = out["cont_n1_rec32_vs_fp32"]
    for n_len, b_cnt in [(2, 16), (8, 12), (16, 8), (32, 6), (64, 4)]:
        sc_l = np.repeat([0.25, 1.0, 4.0], 4)[:, None, None] if n_len == 8 else 1.0
        Xb = (rng.standard_normal((b_cnt, n_len, cfg.d)) * sc_l).astype(F32)
        Yb_f32 = target.forward_batched(Xb).astype(np.float64)
        Yb_f64 = forward_recovered_fp64(truth_fp64, Xb.astype(np.float64))
        Yb_rec = forward_recovered_fp64(rec, Xb.astype(np.float64))
        Yb_r32 = rec_fp32.forward_batched(Xb).astype(np.float64)
        e32 = rel_err(Yb_rec, Yb_f32)
        er32 = rel_err(Yb_r32, Yb_f32)
        e64 = rel_err(Yb_rec, Yb_f64)
        fl = rel_err(Yb_f32, Yb_f64)
        cont_len_errs[f"n{n_len}"] = {"vs_fp32": e32, "rec32_vs_fp32": er32, "vs_fp64": e64, "fp32_floor": fl}
        worst_cont_f32 = max(worst_cont_f32, e32)
        worst_rec32_f32 = max(worst_rec32_f32, er32)
    out["cont_lengths"] = cont_len_errs
    out["cont_worst_vs_fp32"] = float(worst_cont_f32)

    pos_rope = np.array([0, 137, 4096, 16384], dtype=np.int64)
    Xr = rng.standard_normal((12, 4, cfg.d)).astype(F32)
    Yr_f32 = target.forward_batched(Xr, positions=pos_rope).astype(np.float64)
    Yr_f64 = forward_recovered_fp64(truth_fp64, Xr.astype(np.float64), positions=pos_rope)
    Yr_rec = forward_recovered_fp64(rec, Xr.astype(np.float64), positions=pos_rope)
    Yr_r32 = rec_fp32.forward_batched(Xr, positions=pos_rope).astype(np.float64)
    out["rope_16k_vs_fp32"] = rel_err(Yr_rec, Yr_f32)
    out["rope_16k_rec32_vs_fp32"] = rel_err(Yr_r32, Yr_f32)
    out["rope_16k_vs_fp64"] = rel_err(Yr_rec, Yr_f64)
    out["rope_16k_fp32_floor"] = rel_err(Yr_f32, Yr_f64)
    worst_rec32_f32 = max(worst_rec32_f32, out["rope_16k_rec32_vs_fp32"])

    if rec.embed is not None:
        tok_all = rng.integers(0, cfg.vocab_size, size=(8, 16))
        Ya_f32 = np.stack([target.forward_token_ids(t).astype(np.float64) for t in tok_all], axis=0)
        Ya_f64 = forward_recovered_fp64(truth_fp64, truth_fp64.embed[tok_all])
        Ya_rec = forward_recovered_fp64(rec, rec.embed[tok_all])
        Ya_r32 = np.stack([rec_fp32.forward_token_ids(t).astype(np.float64) for t in tok_all], axis=0)
        out["disc_all_n16_vs_fp32"] = rel_err(Ya_rec, Ya_f32)
        out["disc_all_rec32_vs_fp32"] = rel_err(Ya_r32, Ya_f32)
        out["disc_all_n16_vs_fp64"] = rel_err(Ya_rec, Ya_f64)
        out["disc_all_fp32_floor"] = rel_err(Ya_f32, Ya_f64)

        tok_unseen = rng.integers(12, cfg.vocab_size, size=(8, 16))
        Yu_f32 = np.stack([target.forward_token_ids(t).astype(np.float64) for t in tok_unseen], axis=0)
        Yu_f64 = forward_recovered_fp64(truth_fp64, truth_fp64.embed[tok_unseen])
        Yu_rec = forward_recovered_fp64(rec, rec.embed[tok_unseen])
        Yu_r32 = np.stack([rec_fp32.forward_token_ids(t).astype(np.float64) for t in tok_unseen], axis=0)
        out["disc_unseen_n16_vs_fp32"] = rel_err(Yu_rec, Yu_f32)
        out["disc_unseen_rec32_vs_fp32"] = rel_err(Yu_r32, Yu_f32)
        out["disc_unseen_n16_vs_fp64"] = rel_err(Yu_rec, Yu_f64)
        out["disc_unseen_fp32_floor"] = rel_err(Yu_f32, Yu_f64)

        worst_rec32_f32 = max(worst_rec32_f32, out["disc_all_rec32_vs_fp32"], out["disc_unseen_rec32_vs_fp32"])
        out["overall_worst_unseen_vs_fp32"] = float(
            max(
                out["cont_worst_vs_fp32"],
                out["rope_16k_vs_fp32"],
                out["disc_all_n16_vs_fp32"],
                out["disc_unseen_n16_vs_fp32"],
            )
        )
        out["overall_worst_rec32_vs_fp32"] = float(worst_rec32_f32)
    else:
        out["overall_worst_unseen_vs_fp32"] = float(max(out["cont_worst_vs_fp32"], out["rope_16k_vs_fp32"]))
        out["overall_worst_rec32_vs_fp32"] = float(worst_rec32_f32)

    return out


# ==============================================================================
# Suite 0: Compliance, AST, Traps, 32-bit BLAS, Zero-Leakage, Adjointness Checks
# ==============================================================================
def run_suite0_compliance() -> Dict[str, object]:
    print("=" * 84)
    print("SUITE 0: Hard P1 Online-FP32 Compliance, Zero-Leakage & Adjointness Gate (D2)")
    print("=" * 84)
    rt = audit_ieee754_runtime(
        "online_fp32_offline_fp64",
        forbid_hp_modules=False,
        extra_forbidden=("mpmath", "gmpy2", "bigfloat", "sympy"),
    )
    ast_mod = audit_static_ast([_THIS_DIR / "model_fp32.py"], mode="fp32_forward", forbid_scipy=True)
    ast_sol = audit_static_ast([_THIS_DIR / "solver_deep24l_fp32.py"], mode="fp64", forbid_scipy=False)
    assert not ast_mod["hp_violations"] and not ast_mod["fp32_violations"] and not ast_mod["leak_violations"]
    assert not ast_sol["hp_violations"] and not ast_sol["leak_violations"]

    shared_traps = run_fp32_forward_negative_traps()
    local_traps = run_local_model_traps()
    blas_info = verify_32bit_blas_accumulation()
    assert all(shared_traps.values()) and all(local_traps.values()) and blas_info["strict_32bit_blas_confirmed"]

    # Adjointness & 1-sweep b_V Jacobian exactness unit test
    cfg_u = Qwen25DeepConfig(L=4, d=16, h_Q=2, h_KV=1, r=4, d_ffn=8, vocab_size=24)
    m_u = Qwen25DeepModelFP32.random_init(cfg_u, seed=9)
    o_u = BlackBoxLogitsOracle(m_u)
    zl_u = check_zero_leakage_oracle(
        o_u,
        allowed_attrs=("config", "calls", "tokens_queried", "discrete_calls", "_forward_impl", "_token_impl", "_ops_impl"),
    )
    truth_u = target_to_canonical_fp64(m_u)
    rng = np.random.default_rng(19)
    X_u = rng.standard_normal((2, 4, cfg_u.d))
    Y_u = rng.standard_normal((2, 4, cfg_u.vocab_size))
    pos_u = np.array([0, 3, 19, 137], dtype=np.int64)
    cb = _BatchLinearizationCache(truth_u.layers, truth_u.W_eff, X_u, Y_u, pos_u, cfg_u)
    th = pack_layers(truth_u.layers)
    v_r = rng.standard_normal(len(th))
    u_r = rng.standard_normal(Y_u.shape)
    jvp_vjp_adj = abs(float(np.sum(cb.jvp(unpack_layers(v_r, cfg_u)) * u_r)) - float(v_r @ pack_layers(cb.vjp(u_r)))) / max(
        abs(float(np.sum(cb.jvp(unpack_layers(v_r, cfg_u)) * u_r))), 1e-12
    )
    assert jvp_vjp_adj < 1e-13

    # 1-sweep SVD-compressed b_V Jacobian check vs exact JVP
    X1_u = rng.standard_normal((4, 1, cfg_u.d))
    Y1_u = rng.standard_normal((4, 1, cfg_u.vocab_size))
    U_w, s_w, Vt_w = np.linalg.svd(truth_u.W_eff, full_matrices=False)
    _, J_bv = eval_n1_res_and_bv_jac(truth_u.layers, s_w[:, None] * Vt_w, X1_u[:, 0, :], Y1_u[:, 0, :] @ U_w, cfg_u)
    cb1 = _BatchLinearizationCache(truth_u.layers, truth_u.W_eff, X1_u, Y1_u, np.array([0], dtype=np.int64), cfg_u)
    z_lys = unpack_layers(np.zeros_like(th), cfg_u)
    v_bv = rng.standard_normal(cfg_u.L * cfg_u.h_KV * cfg_u.r)
    idx = 0
    for li in range(cfg_u.L):
        sz = cfg_u.h_KV * cfg_u.r
        z_lys[li].b_V = v_bv[idx : idx + sz].reshape(cfg_u.h_KV, cfg_u.r).copy()
        idx += sz
    jvp_proj = (cb1.jvp(z_lys)[:, 0, :] @ U_w).ravel()
    bv_jac_err = float(np.linalg.norm(J_bv @ v_bv - jvp_proj) / np.linalg.norm(jvp_proj))
    assert bv_jac_err < 1e-13

    # Stage 3 zero-4D operator adjoint check
    H_u, d_u = cfg_u.H_total, cfg_u.d
    R_m1 = rope_matrix_half_fp64(-1, cfg_u.r, float(cfg_u.rope_theta))
    inv_sq = 1.0 / np.sqrt(float(cfg_u.r))
    M_OV_u, M0_u, M1_u = np.zeros((H_u, d_u, d_u)), np.zeros((H_u, d_u, d_u)), np.zeros((H_u, d_u, d_u))
    a0_u, b0_u, g0_u = np.zeros((H_u, d_u)), np.zeros((H_u, d_u)), np.zeros(H_u)
    a1_u, b1_u, g1_u = np.zeros((H_u, d_u)), np.zeros((H_u, d_u)), np.zeros(H_u)
    Wg_u, Wu_u, Wd_u = [], [], []
    for li, ly in enumerate(truth_u.layers):
        for a in range(cfg_u.h_Q):
            h = li * cfg_u.h_Q + a
            c = a // cfg_u.g
            M_OV_u[h] = ly.W_O[a] @ ly.W_V[c]
            M0_u[h] = inv_sq * (ly.W_Q[a].T @ ly.W_K[c])
            M1_u[h] = inv_sq * (ly.W_Q[a].T @ R_m1 @ ly.W_K[c])
            a0_u[h] = inv_sq * (ly.W_Q[a].T @ ly.b_K[c])
            b0_u[h] = inv_sq * (ly.W_K[c].T @ ly.b_Q[a])
            g0_u[h] = inv_sq * float(ly.b_Q[a] @ ly.b_K[c])
            a1_u[h] = inv_sq * (ly.W_Q[a].T @ (R_m1 @ ly.b_K[c]))
            b1_u[h] = inv_sq * (ly.W_K[c].T @ (R_m1.T @ ly.b_Q[a]))
            g1_u[h] = inv_sq * float(ly.b_Q[a] @ (R_m1 @ ly.b_K[c]))
        Wg_u.append(ly.W_gate)
        Wu_u.append(ly.W_up)
        Wd_u.append(ly.W_down)
    _, U_pu = make_fp32_sphere_vec(rng.standard_normal((12, 2, d_u)))
    op_u = Qwen25BiasDG1Operator(
        M_OV_u, M0_u, M1_u, a0_u, b0_u, g0_u, a1_u, b1_u, g1_u,
        np.vstack(Wg_u), np.vstack(Wu_u), np.hstack(Wd_u), U_pu,
    )
    vt, rt_v = rng.standard_normal(op_u.n_unk), rng.standard_normal(12 * d_u)
    dg1_adj = abs(float(op_u.matvec(vt) @ rt_v) - float(vt @ op_u.rmatvec(rt_v))) / max(abs(float(op_u.matvec(vt) @ rt_v)), 1e-12)
    assert dg1_adj < 1e-13

    print(
        f"  PASS | AST 0 violations | shared traps {sum(shared_traps.values())}/{len(shared_traps)} | "
        f"local traps {sum(local_traps.values())}/{len(local_traps)} | 32-bit BLAS={blas_info['strict_32bit_blas_confirmed']} | "
        f"JVP/VJP adj={jvp_vjp_adj:.2e} | 1-sweep bV jac={bv_jac_err:.2e} | DG1 adj={dg1_adj:.2e}"
    )
    return {
        "runtime": rt,
        "ast_model_fp32": ast_mod,
        "ast_solver_fp64": ast_sol,
        "shared_traps": f"{sum(shared_traps.values())}/{len(shared_traps)}",
        "local_traps": local_traps,
        "blas_32bit": blas_info,
        "zero_leakage": zl_u,
        "jvp_vjp_adjoint_err": float(jvp_vjp_adj),
        "bv_1sweep_jac_err": float(bv_jac_err),
        "dg1_zero4d_adjoint_err": float(dg1_adj),
    }


# ==============================================================================
# Single Target End-to-End Runner
# ==============================================================================
def run_single_target(
    label: str,
    cfg: Qwen25DeepConfig,
    seed: int,
    depth_residual_scale: bool = True,
    polish_maxiter: int = 1600,
    gn_steps: int = 4,
) -> Dict[str, object]:
    print(f"\n--- Target {label} (L={cfg.L}, d={cfg.d}, hQ={cfg.h_Q}, hKV={cfg.h_KV}, r={cfg.r}, df={cfg.d_ffn}, V={cfg.vocab_size}, seed={seed}, res_scaled={depth_residual_scale}) ---")
    target = Qwen25DeepModelFP32.random_init(
        cfg, seed=seed, depth_residual_scale=depth_residual_scale, strict_audit=True
    )
    oracle = BlackBoxLogitsOracle(target)
    check_zero_leakage_oracle(
        oracle,
        allowed_attrs=("config", "calls", "tokens_queried", "discrete_calls", "_forward_impl", "_token_impl", "_ops_impl"),
    )

    ops_before = target.auditor.checked_ops
    pre_rec, fin_rec, stats = extract_deep_qwen25_e2e(
        oracle, solver_seed=1000 + seed, polish_maxiter=polish_maxiter, gn_steps=gn_steps, verbose=True
    )
    extraction_audit_ops = int(target.auditor.checked_ops - ops_before)

    pre_params = evaluate_gauge_aligned_params(target, pre_rec)
    fin_params = evaluate_gauge_aligned_params(target, fin_rec)
    pre_func = evaluate_unseen_functional(target, pre_rec, eval_seed=90000 + seed)
    fin_func = evaluate_unseen_functional(target, fin_rec, eval_seed=95000 + seed)

    passed = bool(
        pre_params["all_structure_100pct"]
        and fin_params["all_structure_100pct"]
        and fin_func["overall_worst_unseen_vs_fp32"] <= 1e-4
        and fin_func["overall_worst_rec32_vs_fp32"] <= 1e-4
    )
    print(
        f"  [PRE-POLISH] struct={pre_params['all_structure_100pct']} "
        f"(GQA={pre_params['gqa_exact_layers']}, H={pre_params['heads_layer_exact']}, FFN={pre_params['ffn_layer_and_sign_exact']}) | "
        f"unseen worst={pre_func['overall_worst_unseen_vs_fp32']:.2e}"
    )
    print(
        f"  [FINAL]      PASS={passed} | cont_worst={fin_func['cont_worst_vs_fp32']:.2e} | "
        f"RoPE16k={fin_func['rope_16k_vs_fp32']:.2e} (floor={fin_func['rope_16k_fp32_floor']:.2e}) | "
        f"disc_u{fin_params['n_unseen_tokens']}={fin_func['disc_unseen_n16_vs_fp32']:.2e} (floor={fin_func['disc_unseen_fp32_floor']:.2e}) | "
        f"rec32_worst={fin_func['overall_worst_rec32_vs_fp32']:.2e} | "
        f"E_unseen={fin_params['E_unseen_rel']:.2e} | gf={fin_params['gamma_final_rel']:.2e} | "
        f"ops={extraction_audit_ops:,}"
    )
    return {
        "label": label,
        "seed": seed,
        "L": cfg.L,
        "d": cfg.d,
        "h_Q": cfg.h_Q,
        "h_KV": cfg.h_KV,
        "r": cfg.r,
        "d_ffn": cfg.d_ffn,
        "vocab_size": cfg.vocab_size,
        "depth_residual_scale": depth_residual_scale,
        "extraction_audit_ops": extraction_audit_ops,
        "solver_stats": stats,
        "pre_polish_params": pre_params,
        "final_params": fin_params,
        "pre_polish_unseen": pre_func,
        "final_unseen": fin_func,
        "pass": passed,
    }


# ==============================================================================
# Suite C: Controlled Contrasts (L=24) & Online-FP32 Depth-Boundary Probe (L=32/48/64)
# ==============================================================================
def run_suiteC_contrasts_and_boundary() -> Dict[str, object]:
    print("\n" + "=" * 84)
    print("SUITE C: Controlled Contrasts on 24-Layer Qwen2.5 + L=32/48/64 Depth-Boundary Probe")
    print("=" * 84)
    cfg24 = Qwen25DeepConfig(L=24, d=72, h_Q=2, h_KV=1, r=12, d_ffn=12, vocab_size=88)
    target = Qwen25DeepModelFP32.random_init(cfg24, seed=2026, depth_residual_scale=True, strict_audit=True)
    oracle = BlackBoxLogitsOracle(target)
    truth = target_to_canonical_fp64(target)
    W_eff, W_pinv, _, _ = stage0_recover_weff(oracle, seed=7001)
    rng = np.random.default_rng(7070)

    # Helper to construct exact reference DG1 on any config
    def eval_dg1_schedules(cfg_c: Qwen25DeepConfig, m_c: Qwen25DeepModelFP32, o_c: BlackBoxLogitsOracle, Wp: np.ndarray):
        tr = target_to_canonical_fp64(m_c)
        H, d, L, q, g = cfg_c.H_total, cfg_c.d, cfg_c.L, cfg_c.r, cfg_c.g
        R_m1 = rope_matrix_half_fp64(-1, q, float(cfg_c.rope_theta))
        inv_sq = 1.0 / np.sqrt(float(q))
        M_OV, M0, M1 = np.zeros((H, d, d)), np.zeros((H, d, d)), np.zeros((H, d, d))
        a0, b0, g0 = np.zeros((H, d)), np.zeros((H, d)), np.zeros(H)
        a1, b1, g1 = np.zeros((H, d)), np.zeros((H, d)), np.zeros(H)
        b_OV_l = np.zeros((L, d))
        h_lay = np.zeros(H, dtype=np.int64)
        Wg_l, Wu_l, Wd_l, f_lay = [], [], [], []
        for li, ly in enumerate(tr.layers):
            for a in range(cfg_c.h_Q):
                h = li * cfg_c.h_Q + a; c = a // g
                h_lay[h] = li
                M_OV[h] = ly.W_O[a] @ ly.W_V[c]
                b_OV_l[li] += ly.W_O[a] @ ly.b_V[c]
                M0[h] = inv_sq * (ly.W_Q[a].T @ ly.W_K[c])
                M1[h] = inv_sq * (ly.W_Q[a].T @ R_m1 @ ly.W_K[c])
                a0[h] = inv_sq * (ly.W_Q[a].T @ ly.b_K[c])
                b0[h] = inv_sq * (ly.W_K[c].T @ ly.b_Q[a])
                g0[h] = inv_sq * float(ly.b_Q[a] @ ly.b_K[c])
                a1[h] = inv_sq * (ly.W_Q[a].T @ (R_m1 @ ly.b_K[c]))
                b1[h] = inv_sq * (ly.W_K[c].T @ (R_m1.T @ ly.b_Q[a]))
                g1[h] = inv_sq * float(ly.b_Q[a] @ (R_m1 @ ly.b_K[c]))
            Wg_l.append(ly.W_gate); Wu_l.append(ly.W_up); Wd_l.append(ly.W_down)
            f_lay.extend([li] * cfg_c.d_ffn)
        f_lay = np.array(f_lay, dtype=np.int64)
        X32, U64 = make_fp32_sphere_vec(rng.standard_normal((12, 2, d)))
        Y32_s, y64 = X32[:, 1, :], U64[:, 1, :]
        op_t = Qwen25BiasDG1Operator(M_OV, M0, M1, a0, b0, g0, a1, b1, g1, np.vstack(Wg_l), np.vstack(Wu_l), np.hstack(Wd_l), U64)
        B_t = (h_lay[:, None] <= f_lay[None, :]).astype(np.float64)
        A_t = (h_lay[:, None] < h_lay[None, :]).astype(np.float64)
        C_t = np.array([np.sum(b_OV_l[: h_lay[h]], axis=0) if h_lay[h] > 0 else np.zeros(d) for h in range(H)])
        dg1_true = op_t.matvec(np.concatenate([B_t.ravel(), A_t[op_t.hh_mask], C_t.ravel()])).reshape(12, d) + op_t.v_base
        G0_y = y64 @ np.sum(M_OV, axis=0).T + np.sum(b_OV_l, axis=0)[None, :] + (silu64(y64 @ np.vstack(Wg_l).T) * (y64 @ np.vstack(Wu_l).T)) @ np.hstack(Wd_l).T
        DG0_true = np.sum(op_t.p[:, :, None] * op_t.MOV_dx, axis=1)
        G0_xy = G0_y + DG0_true
        Pi_DG0_true = project_perp(DG0_true, y64)
        rad_c = (
            (np.sum(y64 * G0_xy, axis=-1, keepdims=True) / float(d)) * project_perp(G0_xy, y64)
            - (np.sum(y64 * G0_y, axis=-1, keepdims=True) / float(d)) * project_perp(G0_y, y64)
        )
        # Paper q=6 Chebyshev
        sc_L = max(L, 8) / 8.0
        z_min, z_max = 1.0 / (1600.0 * sc_L), 1.0 / (200.0 * sc_L)
        k_c = np.arange(6, dtype=np.float64)
        etas_ch = 1.0 / (0.5 * (z_min + z_max) + 0.5 * (z_max - z_min) * np.cos((2.0 * k_c + 1.0) * np.pi / 12.0))
        _, w1_ch = poly_extrap_weights(1.0 / etas_ch)
        dh_ch = np.zeros((6, 12, d))
        for ie, eta in enumerate(etas_ch):
            hx, _ = query_h_eta(o_c, Wp, X32, eta)
            hy, _ = query_h_eta(o_c, Wp, Y32_s, eta)
            dh_ch[ie] = project_perp(hx[:, 1, :] - hy, y64)
        cheb_err = rel_err(np.tensordot(w1_ch, dh_ch, axes=1) + rad_c, dg1_true)
        # Dyadic (8,16,32) and (16,32,64)
        dy_res = {}
        for sched in [(8.0, 16.0, 32.0), (16.0, 32.0, 64.0)]:
            w0_s, w1_s = poly_extrap_weights(np.array([1.0 / e for e in sched]))
            dh_s = np.zeros((3, 12, d))
            for ie, eta in enumerate(sched):
                hx, _ = query_h_eta(o_c, Wp, X32, eta)
                hy, _ = query_h_eta(o_c, Wp, Y32_s, eta)
                dh_s[ie] = project_perp(hx[:, 1, :] - hy, y64)
            dy_res[sched] = (
                rel_err(np.tensordot(w0_s, dh_s, axes=1), Pi_DG0_true),
                rel_err(np.tensordot(w1_s, dh_s, axes=1) + rad_c, dg1_true),
            )
        return cheb_err, dy_res, (M_OV, M0, M1, a0, b0, g0, a1, b1, g1, Wg_l, Wu_l, Wd_l, U64, op_t, B_t, A_t, C_t)

    # C1: Paper q=6 Chebyshev blowup vs non-adapted (16,32,64) vs dimensionless optimal (8,16,32) on L=24
    c1_cheb, dy24, aux24 = eval_dg1_schedules(cfg24, target, oracle, W_pinv)
    c1_dy16_g0, c1_dy16_dg1 = dy24[(16.0, 32.0, 64.0)]
    c1_dy8_g0, c1_dy8_dg1 = dy24[(8.0, 16.0, 32.0)]
    print(f"  [C1 L=24] Paper Cheb6 DG1={c1_cheb:.2e} | Dyadic[16,32,64]={c1_dy16_dg1:.2e} | Dimensionless Dyadic[8,16,32]={c1_dy8_dg1:.2e} ({c1_cheb/c1_dy8_dg1:.0f}x vs Cheb6, {c1_dy16_dg1/c1_dy8_dg1:.2f}x vs [16,32,64])")

    # C2: GQA Prop. 1 rank-12 degeneracy on L=24
    M_OV, M0, M1, a0, b0, g0, a1, b1, g1, Wg_l, Wu_l, Wd_l, U64, op_t, B_t, A_t, C_t = aux24
    d_y = 11
    M0_g, M1_g = M_OV[0, d_y:, d_y:], M_OV[1, d_y:, d_y:]
    mix = 0.7071 * (M0_g / np.linalg.norm(M0_g)) + 0.7071 * (M1_g / np.linalg.norm(M1_g))
    s_mix = np.linalg.svd(mix, compute_uv=False)
    c2_en = float(np.sum(s_mix[: cfg24.r] ** 2) / np.sum(s_mix**2))
    c2_ori = min(
        float(np.linalg.norm(mix / np.linalg.norm(mix) - M0_g / np.linalg.norm(M0_g))),
        float(np.linalg.norm(mix / np.linalg.norm(mix) - M1_g / np.linalg.norm(M1_g))),
    )
    print(f"  [C2 L=24] GQA Prop.1 degeneracy: top-12 energy={c2_en:.16f} at ori_err={c2_ori:.3f}")

    # C3: Theorem 4 even-averaging QKV-bias leak on L=24
    op_neg = Qwen25BiasDG1Operator(M_OV, M0, M1, a0, b0, g0, a1, b1, g1, np.vstack(Wg_l), np.vstack(Wu_l), np.hstack(Wd_l), -U64)
    th_aa = np.concatenate([np.zeros(op_t.n_hm), A_t[op_t.hh_mask], np.zeros(op_t.n_hd)])
    th_bov = np.concatenate([np.zeros(op_t.n_hm), np.zeros(op_t.n_hh), C_t.ravel()])
    th_all = np.concatenate([B_t.ravel(), A_t[op_t.hh_mask], C_t.ravel()])
    aa_ev = 0.5 * (op_t.matvec(th_aa) + op_neg.matvec(th_aa))
    bov_ev = 0.5 * (op_t.matvec(th_bov) + op_neg.matvec(th_bov))
    tot_ev = 0.5 * ((op_t.matvec(th_all) + op_t.v_base.ravel()) + (op_neg.matvec(th_all) + op_neg.v_base.ravel()))
    c3_aa = float(np.linalg.norm(aa_ev) / np.linalg.norm(tot_ev))
    c3_bov = float(np.linalg.norm(bov_ev) / np.linalg.norm(tot_ev))
    print(f"  [C3 L=24] Thm 4 even-avg QKV-bias leak: Attn->Attn={c3_aa:.3e}, b_OV->Attn={c3_bov:.3e}")

    # C4: Random-initialized Stage 4 L-BFGS-B on L=24 -> trapped in local minimum
    rand_m = Qwen25DeepModelFP32.random_init(cfg24, seed=8888, depth_residual_scale=True, strict_audit=False)
    s4_rand = stage4_normal_scale_polish(oracle, W_eff, target_to_canonical_fp64(rand_m).layers, seed=7071, maxiter=80, gn_steps=0, overdet=2.0)
    rand_rec = RecoveredModelFP64(cfg=cfg24, W_eff=W_eff, layers=s4_rand["layers"])
    c4_ev = evaluate_unseen_functional(target, rand_rec, eval_seed=91111)
    print(f"  [C4 L=24] Random-init Stage 4 (80 it): rel_rms={s4_rand['final_rel_rms']:.2e} | unseen_worst={c4_ev['overall_worst_unseen_vs_fp32']:.2e} (FAIL)")

    # C5: Lightweight Online-FP32 Depth-Boundary Probe across L in {32, 48, 64}
    boundary = []
    for L_b, d_b, V_b, dy_b in [(32, 80, 96, 13), (48, 112, 128, 17), (64, 144, 160, 20)]:
        cfg_b = Qwen25DeepConfig(L=L_b, d=d_b, h_Q=2, h_KV=1, r=12, d_ffn=12, vocab_size=V_b)
        m_b = Qwen25DeepModelFP32.random_init(cfg_b, seed=2026, depth_residual_scale=True, strict_audit=False)
        o_b = BlackBoxLogitsOracle(m_b)
        We_b, Wp_b, _, _ = stage0_recover_weff(o_b, seed=7100 + L_b)
        ch_b, dy_b_res, _ = eval_dg1_schedules(cfg_b, m_b, o_b, Wp_b)
        # Measure LR-OV SV gap on optimal (8, 16, 32)
        H_b = cfg_b.H_total
        K_b = d_b - dy_b
        N_yb = H_b + 32
        t_fd = 0.80
        Yr = np.zeros((N_yb, d_b)); Yr[:, :dy_b] = rng.standard_normal((N_yb, dy_b))
        Y32_b, Uy64_b = make_fp32_sphere_vec(Yr)
        E_b = np.eye(d_b)[dy_b:]
        w_d, _ = poly_extrap_weights(np.array([1.0 / 8.0, 1.0 / 16.0, 1.0 / 32.0]))
        J_b = np.zeros((N_yb, K_b, K_b))
        for a in range(N_yb):
            seqs = [np.stack([make_fp32_sphere_vec(Uy64_b[a][None, :] + (mult * t_fd) * E_b)[0], np.broadcast_to(Y32_b[a], (K_b, d_b))], axis=1) for mult in (1.0, -1.0, 2.0, -2.0)]
            X_all = np.concatenate(seqs, axis=0)
            g0_a = np.zeros((4 * K_b, K_b))
            for we, e in zip(w_d, (8.0, 16.0, 32.0)):
                he, _ = query_h_eta(o_b, Wp_b, X_all, e)
                g0_a += we * he[:, 1, dy_b:]
            dv = (8.0 * (g0_a[0:K_b] - g0_a[K_b : 2 * K_b]) - (g0_a[2 * K_b : 3 * K_b] - g0_a[3 * K_b : 4 * K_b])) / (12.0 * t_fd)
            J_b[a] = dv.T
        sv_b = np.linalg.svd(J_b.reshape(N_yb, K_b * K_b).T, compute_uv=False)
        gap_b = float(sv_b[H_b - 1] / sv_b[H_b])
        b_entry = {
            "L": L_b, "d": d_b, "H_total": H_b, "d_y": dy_b,
            "W_eff_rel": rel_err(We_b, target_to_canonical_fp64(m_b).W_eff),
            "G0_dyadic_8_16_32": dy_b_res[(8.0, 16.0, 32.0)][0],
            "DG1_dyadic_8_16_32": dy_b_res[(8.0, 16.0, 32.0)][1],
            "DG1_paper_cheb6": ch_b,
            "lrov_sv_gap": gap_b,
        }
        boundary.append(b_entry)
        print(f"  [C5 Boundary L={L_b}] G0={b_entry['G0_dyadic_8_16_32']:.2e} | DG1={b_entry['DG1_dyadic_8_16_32']:.2e} (Cheb6={ch_b:.2e}) | LR-OV SV gap={gap_b:.2f}")

    return {
        "C1_paper_cheb6_DG1_err": c1_cheb,
        "C1_dyadic_16_32_64_DG1_err": c1_dy16_dg1,
        "C1_dimensionless_dyadic_8_16_32_DG1_err": c1_dy8_dg1,
        "C1_improvement_vs_cheb6": c1_cheb / max(c1_dy8_dg1, 1e-15),
        "C1_improvement_vs_nonadapted_dyadic": c1_dy16_dg1 / max(c1_dy8_dg1, 1e-15),
        "C2_gqa_mix_top_r_energy": c2_en,
        "C2_gqa_mix_ori_err": c2_ori,
        "C3_thm4_attn_attn_even_leak": c3_aa,
        "C3_thm4_bov_attn_even_leak": c3_bov,
        "C4_random_init_final_rel_rms": s4_rand["final_rel_rms"],
        "C4_random_init_unseen_worst": c4_ev["overall_worst_unseen_vs_fp32"],
        "C5_depth_boundary_probe_L32_48_64": boundary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unseen-seeds", type=int, nargs="*", default=None, help="Run verifier blind L=24 unseen seeds only")
    args = parser.parse_args()

    t_all = time.perf_counter()
    suite0 = run_suite0_compliance()
    cfg24 = Qwen25DeepConfig(L=24, d=72, h_Q=2, h_KV=1, r=12, d_ffn=12, vocab_size=88)

    if args.unseen_seeds:
        print("\n" + "=" * 84)
        print(f"VERIFIER UNSEEN-SEED MODE (L=24 Deep-Toy-Qwen2.5-24L): seeds={args.unseen_seeds}")
        print("=" * 84)
        runs = [run_single_target(f"L24_unseen_seed{s}", cfg24, seed=s, depth_residual_scale=True) for s in args.unseen_seeds]
        all_pass = all(r["pass"] for r in runs)
        print(f"\nUNSEEN SEEDS SUMMARY: {sum(r['pass'] for r in runs)}/{len(runs)} PASS | time={time.perf_counter()-t_all:.1f}s | RSS={get_peak_rss_mb():.1f} MiB")
        assert all_pass
        return

    print("\n" + "=" * 84)
    print("SUITE A: Main Milestone D2 Benchmark — 24-Layer Deep-Toy-Qwen2.5-24L (3 Frozen Seeds)")
    print("=" * 84)
    suiteA = [
        run_single_target(f"L24_d72_seed{s}", cfg24, seed=s, depth_residual_scale=True)
        for s in (2026, 2027, 2028)
    ]

    print("\n" + "=" * 84)
    print("SUITE B: Multi-Group GQA L=16 (h_KV=2, H=64) & Unscaled L=24 Robustness Suite")
    print("=" * 84)
    cfg16 = Qwen25DeepConfig(L=16, d=80, h_Q=4, h_KV=2, r=12, d_ffn=12, vocab_size=96)
    suiteB = [
        run_single_target("L16_d80_hKV2_seed3031", cfg16, seed=3031, depth_residual_scale=True),
        run_single_target("L24_d72_unscaled_seed3032", cfg24, seed=3032, depth_residual_scale=False),
    ]

    suiteC = run_suiteC_contrasts_and_boundary()

    all_targets = suiteA + suiteB
    total_audit_ops = sum(r["extraction_audit_ops"] for r in all_targets)
    all_pass = all(r["pass"] for r in all_targets)
    total_time = round(time.perf_counter() - t_all, 2)
    peak_rss = round(get_peak_rss_mb(), 1)

    report = {
        "suite0_compliance": suite0,
        "suiteA_L24_3seeds": suiteA,
        "suiteB_L16_and_unscaled_L24": suiteB,
        "suiteC_contrasts_and_boundary": suiteC,
        "summary": {
            "targets_passed": f"{sum(r['pass'] for r in all_targets)}/{len(all_targets)}",
            "all_pass": all_pass,
            "suiteA_worst_unseen_vs_fp32": max(r["final_unseen"]["overall_worst_unseen_vs_fp32"] for r in suiteA),
            "suiteA_worst_rec32_vs_fp32": max(r["final_unseen"]["overall_worst_rec32_vs_fp32"] for r in suiteA),
            "suiteA_worst_cont_vs_fp32": max(r["final_unseen"]["cont_worst_vs_fp32"] for r in suiteA),
            "suiteA_worst_rope16k_vs_fp32": max(r["final_unseen"]["rope_16k_vs_fp32"] for r in suiteA),
            "suiteA_worst_disc_unseen_vs_fp32": max(r["final_unseen"]["disc_unseen_n16_vs_fp32"] for r in suiteA),
            "total_non_overlapping_extraction_audit_ops": total_audit_ops,
            "total_time_s": total_time,
            "peak_rss_mb": peak_rss,
        },
    }
    out_path = _THIS_DIR / "iter05_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 84)
    print(
        f"ITER 05 COMPLETE: {report['summary']['targets_passed']} PASS | "
        f"Suite A L=24 worst unseen={report['summary']['suiteA_worst_unseen_vs_fp32']:.2e} | "
        f"rec32={report['summary']['suiteA_worst_rec32_vs_fp32']:.2e} | "
        f"non-overlapping extraction audit ops={total_audit_ops:,} | "
        f"time={total_time}s | RSS={peak_rss} MiB"
    )
    print(f"Saved results to {out_path}")
    print("=" * 84)
    assert all_pass


if __name__ == "__main__":
    main()
