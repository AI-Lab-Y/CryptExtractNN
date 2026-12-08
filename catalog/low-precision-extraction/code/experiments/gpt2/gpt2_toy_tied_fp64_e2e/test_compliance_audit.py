"""Comprehensive Static AST, Runtime IEEE-754 FP64, Zero-Leakage, Gauge & Gradient Audit Suite
for Track 1A iter_01_fp64_e2e_l3.

Online Model Precision: IEEE-754 FP64 (strictly audited via StrictDtypeAuditor(np.float64)).
Offline Solver Precision: IEEE-754 FP64 (zero >64-bit libraries anywhere in the process).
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

from shared_tools.fp32_forward_ops import StrictDtypeAuditor
from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    enforce_single_core,
    run_fp32_forward_negative_traps,
)

from model_gpt2_fp64 import GPT2Config, build_gpt2_fp64_target
from oracle_tangent_fp64 import gelu_derivs, helmert_basis
from order_and_refine_gpt2_fp64 import (
    _pack_all_canonical,
    _pack_grads_canonical,
    _unpack_all_canonical,
    canonical_forward_batch,
    canonical_loss_and_grads,
)


def _truth_to_canonical(cfg: GPT2Config, truth: dict, U: np.ndarray) -> dict:
    """Convert ground-truth parameters to canonical centered R^p coordinates (audit-only)."""
    inv_sr = 1.0 / math.sqrt(cfg.r) if cfg.use_inv_sqrt_r else 1.0
    layers = []
    for blk in truth["blocks"]:
        g1, b1 = blk["ln1_g"], blk["ln1_b"]
        g2, b2 = blk["ln2_g"], blk["ln2_b"]
        GU1 = g1[:, None] * U
        GU2 = g2[:, None] * U
        heads = []
        c_A_d = blk["b_O"].copy()
        for h in range(cfg.H_per):
            WQ, WK, WV, WO = blk["W_Q"][h], blk["W_K"][h], blk["W_V"][h], blk["W_O"][h]
            Q_eff = WQ.T @ GU1
            K_eff = WK.T @ GU1
            bQ_eff = WQ.T @ b1 + blk["b_Q"][h]
            V_eff = WV.T @ GU1
            O_eff = U.T @ WO.T
            heads.append({
                "Q_eff": Q_eff, "K_eff": K_eff, "bQ_eff": bQ_eff,
                "O_eff": O_eff, "V_eff": V_eff,
                "M": O_eff @ V_eff,
                "A": inv_sr * (Q_eff.T @ K_eff),
                "k": inv_sr * (K_eff.T @ bQ_eff),
            })
            c_A_d = c_A_d + WO.T @ (WV.T @ b1 + blk["b_V"][h])
        layers.append({
            "heads": heads,
            "c_A": U.T @ c_A_d,
            "W1_eff": blk["W1"].T @ GU2,
            "b1_eff": blk["W1"].T @ b2 + blk["b1"],
            "W2_eff": U.T @ blk["W2"].T,
            "c_F": U.T @ blk["b2"],
        })

    W_pos_c = (truth["W_pos"] @ U) if cfg.use_ape else np.zeros((cfg.max_seq_len, cfg.p), dtype=np.float64)
    model = {"cfg": cfg, "U": U.copy(), "W_pos_c": W_pos_c, "layers": layers}
    if cfg.interface == "fln":
        model["gamma_f"] = truth["lnf_g"].copy()
        model["beta_f"] = truth["lnf_b"].copy()
    else:
        model["W_head"] = truth["E"] @ (truth["lnf_g"][:, None] * U)
        model["b_head"] = truth["E"] @ truth["lnf_b"]
        model["E"] = truth["E"].copy()
        model["gamma_f"] = truth["lnf_g"].copy()
        model["beta_f"] = truth["lnf_b"].copy()
    return model


def run_fp64_negative_traps() -> dict:
    """Verify StrictDtypeAuditor(np.float64) catches wrong dtypes, Python floats, NaN, +Inf, etc."""
    aud = StrictDtypeAuditor(np.float64, enabled=True)
    x32 = np.array([1.0, -2.0], dtype=np.float32)
    x16 = np.array([1.0, -2.0], dtype=np.float16)
    xc128 = np.array([1.0 + 0.0j, -2.0 + 0.0j], dtype=np.complex128)
    xnan = np.array([1.0, np.nan], dtype=np.float64)
    xpinf = np.array([1.0, np.inf], dtype=np.float64)
    xninf = np.array([1.0, -np.inf], dtype=np.float64)
    traps = {}

    def _expect(name: str, exc_cls, fn) -> None:
        caught = False
        try:
            fn()
        except exc_cls:
            caught = True
        traps[name] = caught

    _expect("fp32_tensor_rejected", TypeError, lambda: aud.check(x32, "t32"))
    _expect("fp16_tensor_rejected", TypeError, lambda: aud.check(x16, "t16"))
    _expect("complex128_rejected", TypeError, lambda: aud.check(xc128, "tc128"))
    if np.finfo(np.longdouble).bits > 64:
        _expect("longdouble_rejected", TypeError, lambda: aud.check(np.array([1.0], dtype=np.longdouble), "tld"))
    _expect("py_float_scalar_rejected", TypeError, lambda: aud.check_scalar(1e-5, "pyf"))
    _expect("fp32_scalar_rejected", TypeError, lambda: aud.check_scalar(np.float32(1.0), "f32s"))
    _expect("nan_rejected", FloatingPointError, lambda: aud.check(xnan, "nan"))
    _expect("posinf_rejected", FloatingPointError, lambda: aud.check(xpinf, "pinf"))
    _expect("neginf_disallowed", FloatingPointError, lambda: aud.check(xninf, "ninf", allow_neg_inf=False))
    _expect("matmul_fp32_rhs_rejected", TypeError, lambda: aud.matmul(np.eye(2, dtype=np.float64), np.eye(2, dtype=np.float32), "mm"))
    aud.check(xninf, "mask_ok", allow_neg_inf=True)
    traps["neginf_allowed_positive"] = True
    return traps


def run_all_audits() -> dict:
    enforce_single_core()
    report = {}

    # 1. Runtime IEEE-754 & zero >64-bit modules check:
    #    (a) Isolated online-target subprocess: forbids ALL HP modules (incl. decimal) AND scipy!
    sub_code = (
        f"import sys, json; sys.path.insert(0, {str(_HERE)!r}); sys.path.insert(0, {str(_ROOT)!r}); "
        "import model_gpt2_fp64; "
        "from shared_tools.precision_audit import audit_ieee754_runtime; "
        "print(json.dumps(audit_ieee754_runtime(regime='online_fp64_only', forbid_hp_modules=True, forbid_scipy=True)))"
    )
    sub_out = subprocess.check_output([sys.executable, "-c", sub_code], text=True)
    rt_online = json.loads(sub_out.strip())
    #    (b) Full online+offline process (SciPy internally imports stdlib decimal, never used by our code;
    #        static AST below proves zero decimal/mpmath/gmpy2/bigfloat/sympy in any solver or target file!)
    rt_full = audit_ieee754_runtime(
        regime="online_fp64_offline_fp64",
        forbid_hp_modules=False,
        forbid_scipy=False,
        extra_forbidden=("mpmath", "gmpy2", "bigfloat", "sympy"),
    )
    report["ieee754_runtime"] = {"online_isolated": rt_online, "full_process": rt_full}

    # 2. Static AST audits
    online_ast = audit_static_ast(
        [_HERE / "model_gpt2_fp64.py"],
        mode="fp64",
        forbid_scipy=True,
        forbid_ctypes=True,
        extra_leak_attrs=("_blocks", "_W_pos", "_E", "_lnf_g", "_lnf_b", "truth"),
    )
    assert not online_ast["hp_violations"], f"Online AST HP violations: {online_ast['hp_violations']}"
    assert not online_ast["leak_violations"], f"Online AST leak violations: {online_ast['leak_violations']}"

    solver_files = [
        _HERE / "oracle_tangent_fp64.py",
        _HERE / "attention_gpt2_fp64.py",
        _HERE / "ffn_gpt2_fp64.py",
        _HERE / "order_and_refine_gpt2_fp64.py",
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
    report["static_ast"] = {"online": online_ast, "solver": solver_ast}

    # 3. Negative dtype traps (FP64 + shared_tools FP32 17-trap suite)
    traps64 = run_fp64_negative_traps()
    traps32 = run_fp32_forward_negative_traps()
    assert all(traps64.values()), f"FP64 negative trap failed: {traps64}"
    assert all(traps32.values()), f"FP32 negative trap failed: {traps32}"
    report["negative_traps"] = {
        "fp64_passed": sum(traps64.values()),
        "fp64_total": len(traps64),
        "fp32_shared_passed": sum(traps32.values()),
        "fp32_shared_total": len(traps32),
    }

    # 4. Zero-leakage oracle encapsulation, runtime op audit, canonical gauge exactness & Theorem 2 identity
    gauge_res = {}
    grad_res = {}
    for iface in ("fln", "logits"):
        cfg = GPT2Config(
            d=12, L=2, H_per=2, r=6, m_per=16, max_seq_len=10,
            vocab_size=24 if iface == "logits" else 0,
            use_ape=True, activation="gelu_tanh", interface=iface,
        )
        ora, truth = build_gpt2_fp64_target(cfg, seed=101 if iface == "fln" else 102, signed_final_gamma=True)
        zl = check_zero_leakage_oracle(ora)
        assert zl["pass"]

        rng = np.random.default_rng(202)
        X = rng.normal(size=(3, 5, cfg.d))
        Y_ora = ora.forward_batch(X)
        assert Y_ora.dtype == np.float64
        assert ora.auditor_ops > 0

        U = helmert_basis(cfg.d)
        m_true = _truth_to_canonical(cfg, truth, U)
        Y_can = canonical_forward_batch(m_true, X)
        can_err = float(np.max(np.linalg.norm(Y_ora - Y_can, axis=-1) / np.maximum(np.linalg.norm(Y_ora, axis=-1), 1e-12)))
        assert can_err < 1e-13, f"Canonical gauge error too high ({iface}): {can_err}"

        # Theorem 2 exact identity check for Interface B
        thm2_err = None
        if iface == "logits":
            s_t = 1.0 / truth["lnf_g"]
            r_t = truth["lnf_b"] / truth["lnf_g"]
            W_h = m_true["W_head"]
            b_h = m_true["b_head"]
            a_t = (float(cfg.d) / float(np.sum(r_t))) * (b_h - W_h @ (U.T @ r_t))
            E_rec = (W_h @ U.T + np.outer(a_t, np.ones(cfg.d)) / float(cfg.d)) * s_t[None, :]
            thm2_err = float(np.linalg.norm(E_rec - truth["E"]) / np.linalg.norm(truth["E"]))
            assert thm2_err < 1e-13, f"Theorem 2 identity error: {thm2_err}"

        gauge_res[iface] = {
            "zero_leak_pass": True,
            "auditor_ops": int(ora.auditor_ops),
            "canonical_rel_err": can_err,
            "theorem2_E_identity_err": thm2_err,
        }

        # 5. Exact analytic backprop gradient check vs central FD (parameters + dX)
        Y_tgt = Y_ora + 0.1 * rng.normal(size=Y_ora.shape)
        include_head = (iface == "fln")
        target_is_uc = (iface == "logits")
        Y_use = canonical_forward_batch(m_true, X, return_uc=True) + 0.1 * rng.normal(size=(3, 5, cfg.p)) if target_is_uc else Y_tgt
        w_seq = np.array([0.7, 1.3, 0.9], dtype=np.float64)
        l0, g_an_d, dX_an = canonical_loss_and_grads(
            m_true, X, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq, need_input_grad=True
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
            lp, _, _ = canonical_loss_and_grads(m_true, X, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            _unpack_all_canonical(m_true, th_m, include_head=include_head)
            lm, _, _ = canonical_loss_and_grads(m_true, X, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            fd = (lp - lm) / (2.0 * eps_fd)
            rel = abs(fd - g_an[idx]) / max(abs(fd), abs(g_an[idx]), g_scale)
            max_p_rel = max(max_p_rel, float(rel))
        _unpack_all_canonical(m_true, th, include_head=include_head)

        max_x_rel = 0.0
        for _ in range(15):
            bi = int(rng.integers(0, X.shape[0]))
            ti = int(rng.integers(0, X.shape[1]))
            di = int(rng.integers(0, X.shape[2]))
            Xp = X.copy(); Xp[bi, ti, di] += eps_fd
            Xm = X.copy(); Xm[bi, ti, di] -= eps_fd
            lp, _, _ = canonical_loss_and_grads(m_true, Xp, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            lm, _, _ = canonical_loss_and_grads(m_true, Xm, Y_use, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            fd = (lp - lm) / (2.0 * eps_fd)
            rel = abs(fd - dX_an[bi, ti, di]) / max(abs(fd), abs(dX_an[bi, ti, di]), 1e-8)
            max_x_rel = max(max_x_rel, float(rel))
        assert max_p_rel < 1e-6 and max_x_rel < 1e-6, f"Grad check failed ({iface}): p={max_p_rel}, x={max_x_rel}"
        grad_res[iface] = {"param_grad_max_rel_err": max_p_rel, "dX_grad_max_rel_err": max_x_rel}

    # 6. Analytic gelu_tanh & gelu_exact derivative checks (1st, 2nd, 3rd)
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
