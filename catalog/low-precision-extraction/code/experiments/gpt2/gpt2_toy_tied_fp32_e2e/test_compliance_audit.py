"""Comprehensive Static AST, Runtime Native-FP32 Anti-Upcasting, Zero-Leakage, B1-3 Floor & Gradient Audit
for Track 1A iter_02_fp32_e2e_l3.

Online Model Precision  : Strictly Native IEEE-754 FP32 (StrictDtypeAuditor(np.float32) + mode="fp32_forward").
Offline Solver Precision: Standard IEEE-754 FP64 (zero >64-bit libraries anywhere in process).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
for p_str in (str(_HERE), str(_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    enforce_single_core,
    run_fp32_forward_negative_traps,
)

from model_gpt2_fp32 import GPT2Config, build_gpt2_fp32_target
from oracle_tangent_fp32 import gelu_derivs, helmert_basis
from order_and_refine_gpt2_fp32 import (
    _pack_all_canonical,
    _pack_grads_canonical,
    _unpack_all_canonical,
    canonical_forward_batch,
    canonical_loss_and_grads,
)


def _truth_to_canonical_f64(cfg: GPT2Config, truth: dict, U: np.ndarray) -> dict:
    """Convert FP32 ground-truth parameters to exact offline FP64 canonical R^p coordinates (audit-only)."""
    inv_sr = 1.0 / math.sqrt(cfg.r) if cfg.use_inv_sqrt_r else 1.0
    layers = []
    for blk in truth["blocks"]:
        g1 = blk["ln1_g"].astype(np.float64); b1 = blk["ln1_b"].astype(np.float64)
        g2 = blk["ln2_g"].astype(np.float64); b2 = blk["ln2_b"].astype(np.float64)
        GU1 = g1[:, None] * U
        GU2 = g2[:, None] * U
        heads = []
        c_A_d = blk["b_O"].astype(np.float64).copy()
        for h in range(cfg.H_per):
            WQ = blk["W_Q"][h].astype(np.float64); WK = blk["W_K"][h].astype(np.float64)
            WV = blk["W_V"][h].astype(np.float64); WO = blk["W_O"][h].astype(np.float64)
            Q_eff = WQ.T @ GU1
            K_eff = WK.T @ GU1
            bQ_eff = WQ.T @ b1 + blk["b_Q"][h].astype(np.float64)
            V_eff = WV.T @ GU1
            O_eff = U.T @ WO.T
            heads.append({
                "Q_eff": Q_eff, "K_eff": K_eff, "bQ_eff": bQ_eff,
                "O_eff": O_eff, "V_eff": V_eff,
                "M": O_eff @ V_eff,
                "A": inv_sr * (Q_eff.T @ K_eff),
                "k": inv_sr * (K_eff.T @ bQ_eff),
            })
            c_A_d = c_A_d + WO.T @ (WV.T @ b1 + blk["b_V"][h].astype(np.float64))
        W1 = blk["W1"].astype(np.float64)
        W2 = blk["W2"].astype(np.float64)
        layers.append({
            "heads": heads,
            "c_A": U.T @ c_A_d,
            "W1_eff": W1.T @ GU2,
            "b1_eff": W1.T @ b2 + blk["b1"].astype(np.float64),
            "W2_eff": U.T @ W2.T,
            "c_F": U.T @ blk["b2"].astype(np.float64),
        })

    W_pos_c = (
        truth["W_pos"].astype(np.float64) @ U
        if cfg.use_ape
        else np.zeros((cfg.max_seq_len, cfg.p), dtype=np.float64)
    )
    model = {"cfg": cfg, "U": U.copy(), "W_pos_c": W_pos_c, "layers": layers}
    lnf_g = truth["lnf_g"].astype(np.float64)
    lnf_b = truth["lnf_b"].astype(np.float64)
    if cfg.interface == "fln":
        model["gamma_f"] = lnf_g
        model["beta_f"] = lnf_b
    else:
        E64 = truth["E"].astype(np.float64)
        model["W_head"] = E64 @ (lnf_g[:, None] * U)
        model["b_head"] = E64 @ lnf_b
        model["E"] = E64
        model["gamma_f"] = lnf_g
        model["beta_f"] = lnf_b
    return model


def run_all_audits() -> dict:
    enforce_single_core()
    report = {}

    # 1. Runtime IEEE-754 & zero >64-bit modules check
    sub_code = (
        f"import sys, json; sys.path.insert(0, {str(_HERE)!r}); sys.path.insert(0, {str(_ROOT)!r}); "
        "import model_gpt2_fp32; "
        "from shared_tools.precision_audit import audit_ieee754_runtime; "
        "print(json.dumps(audit_ieee754_runtime(regime='online_fp32_only', forbid_hp_modules=True, forbid_scipy=True)))"
    )
    sub_out = subprocess.check_output([sys.executable, "-c", sub_code], text=True)
    rt_online = json.loads(sub_out.strip())
    rt_full = audit_ieee754_runtime(
        regime="online_fp32_offline_fp64",
        forbid_hp_modules=False,
        forbid_scipy=False,
        extra_forbidden=("mpmath", "gmpy2", "bigfloat", "sympy"),
    )
    report["ieee754_runtime"] = {"online_isolated": rt_online, "full_process": rt_full}

    # 2. Static AST compliance audit:
    #    - Online target strictly `mode="fp32_forward", forbid_scipy=True, forbid_ctypes=True`!
    online_ast = audit_static_ast(
        [_HERE / "model_gpt2_fp32.py"],
        mode="fp32_forward",
        forbid_scipy=True,
        forbid_ctypes=True,
        extra_leak_attrs=("_blocks", "_W_pos", "_E", "_lnf_g", "_lnf_b", "truth"),
    )
    assert not online_ast["hp_violations"], f"Online AST HP violations: {online_ast['hp_violations']}"
    assert not online_ast["fp32_violations"], f"Online AST FP32 violations: {online_ast['fp32_violations']}"
    assert not online_ast["leak_violations"], f"Online AST leak violations: {online_ast['leak_violations']}"

    solver_files = [
        _HERE / "oracle_tangent_fp32.py",
        _HERE / "attention_gpt2_fp32.py",
        _HERE / "ffn_gpt2_fp32.py",
        _HERE / "order_and_refine_gpt2_fp32.py",
    ]
    solver_ast = audit_static_ast(
        solver_files,
        mode="fp64",
        forbid_scipy=False,
        forbid_ctypes=True,
        extra_leak_attrs=("_blocks", "_W_pos", "_E", "_lnf_g", "_lnf_b", "truth"),
    )
    assert not solver_ast["hp_violations"], f"Solver AST HP violations: {solver_ast['hp_violations']}"
    assert not solver_ast["leak_violations"], f"Solver AST leak violations: {solver_ast['leak_violations']}"
    bench_file = _HERE / "run_gpt2_fp32_benchmark.py"
    bench_ast = None
    if bench_file.exists():
        bench_ast = audit_static_ast([bench_file], mode="fp64", forbid_scipy=False, forbid_ctypes=True)
        assert not bench_ast["hp_violations"], f"Benchmark AST HP violations: {bench_ast['hp_violations']}"
    report["static_ast"] = {
        "online_fp32_forward": online_ast,
        "offline_fp64_solver": solver_ast,
        "benchmark_runner_hp": bench_ast,
    }

    # 3. 17/17 shared_tools negative FP32 anti-upcasting traps
    traps32 = run_fp32_forward_negative_traps()
    assert all(traps32.values()), f"FP32 negative trap failed: {traps32}"
    report["negative_traps"] = {
        "fp32_shared_passed": sum(traps32.values()),
        "fp32_shared_total": len(traps32),
    }

    # 4. Zero-leakage oracle encapsulation, native float32 output check, B1-3 canonical floor & Theorem 2
    gauge_res = {}
    grad_res = {}
    for iface in ("fln", "logits"):
        cfg = GPT2Config(
            d=12, L=2, H_per=2, r=6, m_per=16, max_seq_len=10,
            vocab_size=24 if iface == "logits" else 0,
            use_ape=True, activation="gelu_tanh", interface=iface,
        )
        ora, truth = build_gpt2_fp32_target(cfg, seed=101 if iface == "fln" else 102, signed_final_gamma=True)
        zl = check_zero_leakage_oracle(ora)
        assert zl["pass"]

        rng = np.random.default_rng(202)
        X32 = rng.normal(size=(3, 5, cfg.d)).astype(np.float32)
        Y_ora = ora.forward_batch(X32)
        assert Y_ora.dtype == np.float32, f"Expected float32 online output, got {Y_ora.dtype}"
        assert ora.auditor_ops > 0

        U = helmert_basis(cfg.d)
        m_true = _truth_to_canonical_f64(cfg, truth, U)
        Y_can = canonical_forward_batch(m_true, X32.astype(np.float64))
        b13_floor = float(
            np.max(
                np.linalg.norm(Y_ora.astype(np.float64) - Y_can, axis=-1)
                / np.maximum(np.linalg.norm(Y_ora.astype(np.float64), axis=-1), 1e-12)
            )
        )
        assert b13_floor < 1e-5, f"Unexpectedly high B1-3 FP32 canonical copy floor ({iface}): {b13_floor}"

        thm2_err = None
        if iface == "logits":
            lnf_g = truth["lnf_g"].astype(np.float64)
            lnf_b = truth["lnf_b"].astype(np.float64)
            s_t = 1.0 / lnf_g
            r_t = lnf_b / lnf_g
            W_h = m_true["W_head"]
            b_h = m_true["b_head"]
            a_t = (float(cfg.d) / float(np.sum(r_t))) * (b_h - W_h @ (U.T @ r_t))
            E_rec = (W_h @ U.T + np.outer(a_t, np.ones(cfg.d)) / float(cfg.d)) * s_t[None, :]
            thm2_err = float(np.linalg.norm(E_rec - m_true["E"]) / np.linalg.norm(m_true["E"]))
            assert thm2_err < 1e-13, f"Theorem 2 identity error: {thm2_err}"

        gauge_res[iface] = {
            "zero_leak_pass": True,
            "online_output_dtype": str(Y_ora.dtype),
            "auditor_ops": int(ora.auditor_ops),
            "b13_canonical_fp32_floor": b13_floor,
            "theorem2_E_identity_err": thm2_err,
        }

        # 5. Exact offline FP64 analytic backprop gradient check vs central FD
        X64 = X32.astype(np.float64)
        include_head = (iface == "fln")
        target_is_uc = (iface == "logits")
        Y_use = (
            canonical_forward_batch(m_true, X64, return_uc=True) + 0.1 * rng.normal(size=(3, 5, cfg.p))
            if target_is_uc
            else Y_ora.astype(np.float64) + 0.1 * rng.normal(size=Y_ora.shape)
        )
        w_seq = np.array([0.7, 1.3, 0.9], dtype=np.float64)
        _, g_an_d, dX_an = canonical_loss_and_grads(
            m_true, X64, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq, need_input_grad=True
        )
        g_an = _pack_grads_canonical(g_an_d, cfg, include_head=include_head)
        th = _pack_all_canonical(m_true, include_head=include_head)
        idx_chk = rng.choice(len(th), size=min(40, len(th)), replace=False)
        eps_fd = 1e-6
        g_scale = max(float(np.linalg.norm(g_an)) / math.sqrt(len(g_an)), 1e-6)
        max_p_rel = 0.0
        for idx in idx_chk:
            th_p = th.copy(); th_p[idx] += eps_fd
            th_m = th.copy(); th_m[idx] -= eps_fd
            _unpack_all_canonical(m_true, th_p, include_head=include_head)
            lp, _, _ = canonical_loss_and_grads(m_true, X64, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            _unpack_all_canonical(m_true, th_m, include_head=include_head)
            lm, _, _ = canonical_loss_and_grads(m_true, X64, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            fd = (lp - lm) / (2.0 * eps_fd)
            rel = abs(fd - g_an[idx]) / max(abs(fd), abs(g_an[idx]), g_scale)
            max_p_rel = max(max_p_rel, float(rel))
        _unpack_all_canonical(m_true, th, include_head=include_head)

        max_x_rel = 0.0
        for _ in range(15):
            bi = int(rng.integers(0, X64.shape[0]))
            ti = int(rng.integers(0, X64.shape[1]))
            di = int(rng.integers(0, X64.shape[2]))
            Xp = X64.copy(); Xp[bi, ti, di] += eps_fd
            Xm = X64.copy(); Xm[bi, ti, di] -= eps_fd
            lp, _, _ = canonical_loss_and_grads(m_true, Xp, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            lm, _, _ = canonical_loss_and_grads(m_true, Xm, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            fd = (lp - lm) / (2.0 * eps_fd)
            rel = abs(fd - dX_an[bi, ti, di]) / max(abs(fd), abs(dX_an[bi, ti, di]), 1e-8)
            max_x_rel = max(max_x_rel, float(rel))
        assert max_p_rel < 1e-6 and max_x_rel < 1e-6, f"Grad check failed ({iface}): p={max_p_rel}, x={max_x_rel}"
        grad_res[iface] = {"param_grad_max_rel_err": max_p_rel, "dX_grad_max_rel_err": max_x_rel}

    # 6. Analytic gelu_tanh & gelu_exact derivatives
    xs_g = np.linspace(-3.5, 3.5, 51)
    gelu_res = {}
    for act in ("gelu_tanh", "gelu_exact"):
        f0, f1, f2, f3 = gelu_derivs(xs_g, act)
        h = 1e-5
        fp, fp1, fp2, _ = gelu_derivs(xs_g + h, act)
        fm, fm1, fm2, _ = gelu_derivs(xs_g - h, act)
        e1 = float(np.max(np.abs((fp - fm) / (2 * h) - f1)))
        e2 = float(np.max(np.abs((fp1 - fm1) / (2 * h) - f2)))
        e3 = float(np.max(np.abs((fp2 - fm2) / (2 * h) - f3)))
        assert max(e1, e2, e3) < 1e-7
        gelu_res[act] = {"d1_err": e1, "d2_err": e2, "d3_err": e3}

    report["gauge_and_oracle"] = gauge_res
    report["backprop_grad_check"] = grad_res
    report["gelu_deriv_check"] = gelu_res
    report["all_audits_passed"] = True
    return report


if __name__ == "__main__":
    rep = run_all_audits()
    print(json.dumps(rep, indent=2))
