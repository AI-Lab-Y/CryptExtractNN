"""Independent Precision, Static AST, Zero-Leakage, Forward-Equivalence,
and Gauge/Validator Audit Suite for iter_02_fp64_e2e_l3.

Checks:
  1. Static AST scan over ALL .py files in iter_02_fp64_e2e_l3/ banning ctypes,
     scipy, mpmath, gmpy2, decimal, bigfloat, longdouble, float128, complex256.
  2. Runtime IEEE-754 float64 audit (nmant == 52, zero forbidden modules loaded).
  3. Zero-leakage encapsulation check on BlackBoxOracle (no weight attributes).
  4. Textbook plain-Python/NumPy reference forward check matching BlackBoxOracle
     both with and without Final LayerNorm (to ~1e-15).
  5. Exact algebraic Final-LN mean-direction gauge invariance check.
  6. Negative validator checks confirming verify_end_to_end rejects perturbed
     weights, swapped layers, flipped FFN signs, and wrong Final-LN signs.
  7. Unit tests of _strip_identity_gauge (mult=1, mult=2, zero-bias guard) and
     linear_sum_assignment_fp64.
"""

from __future__ import annotations

import ast
import copy
import math
from pathlib import Path

import numpy as np

from attention_fp64 import AttentionRecoveryError, _strip_identity_gauge
from oracle_fp64 import (
    BlackBoxOracle,
    PythiaConfig,
    audit_fp64_runtime,
    generate_pythia_target,
    helmert_basis_fp64,
    linear_sum_assignment_fp64,
    verify_end_to_end,
)
from order_fp64 import _single_token_forward_and_bias_jac


def _textbook_forward(config: PythiaConfig, layers: list[dict],
                      final_norm: dict | None, x_dn: np.ndarray) -> np.ndarray:
    """Independent textbook forward implementation matching Archive/Pythia::forward_numpy."""
    d, n = x_dn.shape
    r = config.head_dim
    eps = config.epsilon
    states = x_dn.astype(np.float64).copy()

    def apply_ln(mat: np.ndarray, norm: dict) -> np.ndarray:
        c = mat - mat.mean(axis=0, keepdims=True)
        inv = 1.0 / np.sqrt((c * c).mean(axis=0, keepdims=True) + eps)
        return (c * inv) * norm["gamma"][:, None] + norm["beta"][:, None]

    def apply_rope(vec: np.ndarray, pos: int) -> np.ndarray:
        out = vec.copy()
        for i, th in enumerate(config.angles):
            c, s = math.cos(pos * th), math.sin(pos * th)
            a, b = out[2 * i], out[2 * i + 1]
            out[2 * i] = c * a - s * b
            out[2 * i + 1] = s * a + c * b
        return out

    for ly in layers:
        za = apply_ln(states, ly["attention_norm"])
        att = np.repeat(ly["attention_bias"][:, None], n, axis=1).copy()
        for h in ly["heads"]:
            Q = h["Q"] @ za + h["bq"][:, None]
            K = h["K"] @ za + h["bk"][:, None]
            V = h["V"] @ za + h["bv"][:, None]
            Qr = np.column_stack([apply_rope(Q[:, t], t) for t in range(n)])
            Kr = np.column_stack([apply_rope(K[:, t], t) for t in range(n)])
            ctx = np.zeros((r, n), dtype=np.float64)
            for t in range(n):
                sc = (Qr[:, t] @ Kr[:, :t + 1]) / math.sqrt(r)
                sc -= np.max(sc)
                w = np.exp(sc)
                w /= np.sum(w)
                ctx[:, t] = V[:, :t + 1] @ w
            att += h["O"] @ ctx
        zf = apply_ln(states, ly["ffn_norm"])
        ffn = np.repeat(ly["ffn_bias"][:, None], n, axis=1).copy()
        for u in ly["units"]:
            s = u["w"] @ zf + u["b"]
            act = np.array([0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in s], dtype=np.float64)
            ffn += np.outer(u["a"], act)
        states = states + att + ffn

    if config.use_final_ln:
        states = apply_ln(states, final_norm)
    return states


def test_static_ast_audit() -> None:
    folder = Path(__file__).resolve().parent
    banned_imports = {"mpmath", "gmpy2", "decimal", "bigfloat", "ctypes", "scipy", "sympy"}
    banned_attrs = {"longdouble", "float128", "complex256", "clongdouble"}
    files = sorted(folder.glob("*.py"))
    assert len(files) >= 7, f"Expected >=7 source files, found {[f.name for f in files]}"
    for pyf in files:
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in banned_imports, f"{pyf.name} imports banned module '{top}'"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    assert top not in banned_imports, f"{pyf.name} imports from banned module '{top}'"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in banned_attrs, f"{pyf.name} accesses banned attr '{node.attr}'"
            elif isinstance(node, ast.Name):
                assert node.id not in banned_attrs, f"{pyf.name} references banned name '{node.id}'"
    print(f"[PASS] Static AST audit passed on {len(files)} files: {[f.name for f in files]}")


def test_runtime_and_zero_leakage() -> None:
    info = audit_fp64_runtime()
    assert info["float64_bits"] == 64 and info["float64_nmant"] == 52
    cfg = PythiaConfig(d=12, layers=2, heads_per_layer=2, units_per_layer=6, head_dim=4, angles=(1.0,), use_final_ln=True)
    layers, fn = generate_pythia_target(cfg, 143)
    oracle = BlackBoxOracle(cfg, layers, fn)
    allowed_attrs = {"config", "calls", "tokens_queried", "_forward_batch_impl"}
    assert set(oracle.__dict__.keys()) == allowed_attrs, f"Unexpected oracle attrs: {oracle.__dict__.keys()}"
    print("[PASS] Runtime FP64 audit & BlackBoxOracle zero-leakage encapsulation verified")


def test_textbook_forward_equivalence() -> None:
    rng = np.random.default_rng(12345)
    for use_fln in (False, True):
        cfg = PythiaConfig(d=12, layers=3, heads_per_layer=2, units_per_layer=6, head_dim=6,
                           angles=(1.0, 0.25), use_final_ln=use_fln)
        layers, fn = generate_pythia_target(cfg, 143)
        oracle = BlackBoxOracle(cfg, layers, fn)
        for n in (1, 2, 7):
            x = rng.normal(size=(cfg.d, n)).astype(np.float64)
            y_oracle = oracle.forward(x)
            y_ref = _textbook_forward(cfg, layers, fn, x)
            err = float(np.max(np.abs(y_oracle - y_ref)))
            assert err < 1e-13, f"Forward mismatch (use_final_ln={use_fln}, n={n}): {err:.3e}"
    print("[PASS] BlackBoxOracle matches textbook forward to < 1e-13 (both with & without Final LN)")


def test_final_ln_mean_gauge_invariance() -> None:
    rng = np.random.default_rng(99)
    cfg = PythiaConfig(d=12, layers=3, heads_per_layer=2, units_per_layer=6, head_dim=4,
                       angles=(1.0,), use_final_ln=True)
    layers, fn = generate_pythia_target(cfg, 143)
    shifted = copy.deepcopy(layers)
    ones = np.ones(cfg.d, dtype=np.float64)
    for ly in shifted:
        for h in ly["heads"]:
            h["O"] = h["O"] + np.outer(ones, rng.normal(size=cfg.head_dim))
        for u in ly["units"]:
            u["a"] = u["a"] + rng.normal() * ones
        ly["attention_bias"] = ly["attention_bias"] + rng.normal() * ones
        ly["ffn_bias"] = ly["ffn_bias"] + rng.normal() * ones
    o1 = BlackBoxOracle(cfg, layers, fn)
    o2 = BlackBoxOracle(cfg, shifted, fn)
    x = rng.normal(size=(cfg.d, 9)).astype(np.float64)
    diff = float(np.max(np.abs(o1.forward(x) - o2.forward(x))))
    assert diff < 1e-13, f"Final-LN mean gauge invariance violated: {diff:.3e}"
    ver = verify_end_to_end(cfg, layers, shifted, target_final_norm=fn, recovered_final_norm=fn)
    assert ver["pass"] and ver["max_abs_effective_parameter_error"] < 1e-13
    print(f"[PASS] Final-LN mean-direction gauge invariance verified (diff={diff:.2e})")


def test_negative_validator_checks() -> None:
    cfg = PythiaConfig(d=12, layers=2, heads_per_layer=2, units_per_layer=6, head_dim=4,
                       angles=(1.0,), use_final_ln=True)
    layers, fn = generate_pythia_target(cfg, 143)

    # 1. Exact copy passes
    assert verify_end_to_end(cfg, layers, copy.deepcopy(layers), target_final_norm=fn, recovered_final_norm=copy.deepcopy(fn))["pass"]

    # 2. Swapping layer order MUST fail
    swapped = [copy.deepcopy(layers[1]), copy.deepcopy(layers[0])]
    assert not verify_end_to_end(cfg, layers, swapped, target_final_norm=fn, recovered_final_norm=fn)["pass"]

    # 3. Flipping one FFN unit sign MUST fail
    bad_sign = copy.deepcopy(layers)
    bad_sign[0]["units"][0]["w"] *= -1.0
    bad_sign[0]["units"][0]["b"] *= -1.0
    assert not verify_end_to_end(cfg, layers, bad_sign, target_final_norm=fn, recovered_final_norm=fn)["pass"]

    # 4. Perturbing a weight by 1e-4 MUST fail
    bad_w = copy.deepcopy(layers)
    bad_w[1]["heads"][0]["Q"][0, 0] += 1e-4
    assert not verify_end_to_end(cfg, layers, bad_w, target_final_norm=fn, recovered_final_norm=fn)["pass"]

    # 5. Flipping one Final-LN gamma sign MUST fail
    bad_fn = copy.deepcopy(fn)
    bad_fn["gamma"][0] *= -1.0
    assert not verify_end_to_end(cfg, layers, layers, target_final_norm=fn, recovered_final_norm=bad_fn)["pass"]

    print("[PASS] Negative validator checks all properly rejected (layer swap, FFN sign flip, 1e-4 weight perturbation, Final-LN sign flip)")


def test_strip_identity_gauge_and_hungarian() -> None:
    rng = np.random.default_rng(7)
    p = 11
    # mult = 2 (r0 = 9)
    Q9 = rng.normal(size=(p + 1, 9))
    K9 = rng.normal(size=(9, p))
    c_true = 0.73
    A9 = Q9 @ K9
    A9[:p, :] += c_true * np.eye(p)
    _, c_est, _ = _strip_identity_gauge(A9, target_rank=9, is_complex=False)
    assert abs(c_est - c_true) < 1e-12, f"mult=2 gauge err={abs(c_est - c_true)}"

    # mult = 1 (r0 = 10) with nonzero bias row
    Q10 = rng.normal(size=(p + 1, 10))
    K10 = rng.normal(size=(10, p))
    A10 = Q10 @ K10
    A10[:p, :] += c_true * np.eye(p)
    _, c_est1, _ = _strip_identity_gauge(A10, target_rank=10, is_complex=False)
    assert abs(c_est1 - c_true) < 1e-12, f"mult=1 gauge err={abs(c_est1 - c_true)}"

    # mult = 1 with ZERO bias row MUST raise AttentionRecoveryError (degeneracy guard)
    Q10_zero = Q10.copy()
    Q10_zero[-1, :] = 0.0
    A10_zero = Q10_zero @ K10
    A10_zero[:p, :] += c_true * np.eye(p)
    raised = False
    try:
        _strip_identity_gauge(A10_zero, target_rank=10, is_complex=False)
    except AttentionRecoveryError:
        raised = True
    assert raised, "Expected AttentionRecoveryError on zero-bias mult=1 degeneracy"

    # Hungarian sanity test
    cost = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]], dtype=np.float64)
    ri, ci = linear_sum_assignment_fp64(cost)
    assert abs(float(cost[ri, ci].sum()) - 5.0) < 1e-14
    print("[PASS] _strip_identity_gauge (mult=2, mult=1, zero-bias guard) & Hungarian solver verified")


def test_stage5_analytic_bias_jacobian() -> None:
    rng = np.random.default_rng(11)
    h = 1e-5
    for use_fln in (False, True):
        cfg = PythiaConfig(d=8, layers=3, heads_per_layer=2, units_per_layer=5,
                           head_dim=4, angles=(1.0,), use_final_ln=use_fln)
        basis = helmert_basis_fp64(cfg.d)
        d, p = cfg.d, cfg.p
        packed = [{
            "M_sum": rng.normal(size=(d, p)).astype(np.float64),
            "W": rng.normal(size=(5, p)).astype(np.float64),
            "b": rng.normal(size=5).astype(np.float64),
            "A": rng.normal(size=(5, d)).astype(np.float64),
        } for _ in range(3)]
        fn = ({
            "gamma": (rng.uniform(0.7, 1.3, size=d) * rng.choice([-1.0, 1.0], size=d)).astype(np.float64),
            "beta": rng.normal(size=d).astype(np.float64),
        } if use_fln else None)
        n_p = 3 * p if use_fln else 2 * p + d
        theta = (rng.normal(size=n_p) * 0.2).astype(np.float64)
        X = (rng.normal(size=(4, d)) * 0.5).astype(np.float64)
        _, J_ana = _single_token_forward_and_bias_jac(X, packed, basis, theta, cfg.epsilon, fn)
        J_fd = np.empty_like(J_ana)
        for j in range(n_p):
            tp = theta.copy(); tp[j] += h
            tm = theta.copy(); tm[j] -= h
            Yp, _ = _single_token_forward_and_bias_jac(X, packed, basis, tp, cfg.epsilon, fn)
            Ym, _ = _single_token_forward_and_bias_jac(X, packed, basis, tm, cfg.epsilon, fn)
            J_fd[:, j] = ((Yp - Ym) / (2.0 * h)).reshape(-1)
        rel = float(np.max(np.abs(J_ana - J_fd)) / np.max(np.abs(J_fd)))
        assert rel < 1e-9, f"Stage 5 Jacobian FD mismatch (use_final_ln={use_fln}): {rel:.3e}"
    print("[PASS] Stage 5 analytic single-token bias Jacobian matches central FD to < 1e-9 (with & without Final LN)")


def main() -> None:
    test_static_ast_audit()
    test_runtime_and_zero_leakage()
    test_textbook_forward_equivalence()
    test_final_ln_mean_gauge_invariance()
    test_negative_validator_checks()
    test_strip_identity_gauge_and_hungarian()
    test_stage5_analytic_bias_jacobian()
    print("\nALL E2E AUDITS AND UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
