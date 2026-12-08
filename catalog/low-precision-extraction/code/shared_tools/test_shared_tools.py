"""
Self-Contained Verification Suite for `shared_tools/`.

Verifies:
  1. Static AST audit on `fp32_forward_ops.py` (mode='fp32_forward', forbid_scipy=True),
     `precision_audit.py` (mode='fp64'), and `leak_only` mode (allowing unrestricted offline
     precision while still catching `_model` leaks).
  2. Runtime IEEE-754 hardware spec check.
  3. All 17 online target-forward negative traps (`StrictDtypeAuditor` + activations/norms).
  4. Accuracy of pure float32 `erff_fp32_audited` (max_ulp <= 1 vs math.erf over 200k points
     spanning [-7.0, 7.0] and all 4 fdlibm branches), plus exact/tanh GELU, SiLU, ReLU,
     RMSNorm, LayerNorm, softmax, and RoPE frequencies.
  5. Positive & negative tests for `check_zero_leakage_oracle`.
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared_tools import (  # noqa: E402
    F32,
    StrictDtypeAuditor,
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    enforce_single_core,
    erff_fp32_audited,
    gelu_exact_fp32_audited,
    gelu_tanh_fp32_audited,
    get_peak_rss_mb,
    layer_norm_unit_fp32_audited,
    relu_fp32_audited,
    rms_norm_unit_fp32_audited,
    rope_frequencies_fp32_audited,
    run_fp32_forward_negative_traps,
    silu_fp32_audited,
    softmax_fp32_audited,
)

enforce_single_core()


def test_static_ast_audits() -> None:
    tools_dir = Path(__file__).resolve().parent
    res_fwd = audit_static_ast([tools_dir / "fp32_forward_ops.py"], mode="fp32_forward", forbid_scipy=True)
    assert res_fwd["hp_violations"] == [], f"fp32_forward_ops HP violations: {res_fwd}"
    assert res_fwd["fp32_violations"] == [], f"fp32_forward_ops FP32 violations: {res_fwd}"
    assert res_fwd["leak_violations"] == [], f"fp32_forward_ops leak violations: {res_fwd}"

    res_pa = audit_static_ast([tools_dir / "precision_audit.py"], mode="fp64", forbid_scipy=True)
    assert res_pa["hp_violations"] == [], f"precision_audit HP violations: {res_pa}"

    # Verify 'leak_only' mode allows unrestricted offline precision while catching _model leaks
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write("import mpmath\ndef solve(oracle):\n    return oracle._model\n")
        tmp_path = Path(tf.name)
    try:
        res_leak = audit_static_ast([tmp_path], mode="leak_only")
        assert res_leak["hp_violations"] == [] and res_leak["fp32_violations"] == []
        assert len(res_leak["leak_violations"]) == 1
    finally:
        tmp_path.unlink(missing_ok=True)

    # Verify 'fp32_forward' catches float64 / Python float() in an online model file
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write("import numpy as np\ndef bad_fwd(x):\n    return x.astype(np.float64) + float(1.0)\n")
        tmp_bad = Path(tf.name)
    try:
        res_bad = audit_static_ast([tmp_bad], mode="fp32_forward")
        assert len(res_bad["fp32_violations"]) >= 2
    finally:
        tmp_bad.unlink(missing_ok=True)

    print("[PASS] Static AST audits: 0 violations on fp32_forward_ops.py & precision_audit.py; leak_only & fp32_forward traps verified")


def test_runtime_ieee754() -> None:
    info = audit_ieee754_runtime("online_fp32_offline_unrestricted", forbid_hp_modules=True, forbid_scipy=True)
    assert info["float32_bits"] == 32 and info["float32_nmant"] == 23
    assert info["float64_bits"] == 64 and info["float64_nmant"] == 52
    assert info["forbidden_modules_loaded"] == []
    print(f"[PASS] Runtime IEEE-754 audit passed (zero SciPy needed, RSS={get_peak_rss_mb():.1f} MiB)")


def test_forward_ops_and_traps() -> None:
    traps = run_fp32_forward_negative_traps()
    assert all(traps.values()), f"Forward negative trap failed: {traps}"

    aud = StrictDtypeAuditor(np.float32, enabled=True)
    xs = np.concatenate([
        np.linspace(-7.0, 7.0, 200_001, dtype=np.float32),
        np.array([-6.0, -2.857143, -1.25, -0.84375, -1e-6, 0.0, 1e-6, 0.84375, 1.25, 2.857143, 6.0], dtype=np.float32),
    ])
    y32 = erff_fp32_audited(xs, aud)
    y_ref = np.array([math.erf(float(v)) for v in xs], dtype=np.float32)
    u_a = y32.view(np.int32).astype(np.int64)
    u_b = y_ref.view(np.int32).astype(np.int64)
    u_a = np.where(u_a < 0, np.int64(0x80000000) - u_a, u_a)
    u_b = np.where(u_b < 0, np.int64(0x80000000) - u_b, u_b)
    max_ulp = int(np.max(np.abs(u_a - u_b)))
    assert max_ulp <= 1, f"erff_fp32_audited max_ulp={max_ulp} > 1"

    z = np.linspace(-5.0, 5.0, 101, dtype=np.float32)
    g_ex = gelu_exact_fp32_audited(z, aud)
    g_ex_ref = np.array([0.5 * float(v) * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in z])
    assert float(np.max(np.abs(g_ex.astype(np.float64) - g_ex_ref))) < 1e-6

    g_th = gelu_tanh_fp32_audited(z, aud)
    g_th_ref = np.array([
        0.5 * float(v) * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (float(v) + 0.044715 * float(v) ** 3)))
        for v in z
    ])
    assert float(np.max(np.abs(g_th.astype(np.float64) - g_th_ref))) < 2e-6

    si = silu_fp32_audited(z, aud)
    si_ref = np.array([float(v) / (1.0 + math.exp(-float(v))) for v in z])
    assert float(np.max(np.abs(si.astype(np.float64) - si_ref))) < 1e-6

    rl = relu_fp32_audited(z, aud)
    assert np.array_equal(rl, np.maximum(z, np.float32(0.0)))

    X = np.random.default_rng(7).standard_normal((4, 16), dtype=np.float32)
    xr = rms_norm_unit_fp32_audited(X, F32(1e-6), aud)
    assert float(np.max(np.abs(np.mean(xr.astype(np.float64) ** 2, axis=-1) - 1.0))) < 1e-5
    xl = layer_norm_unit_fp32_audited(X, F32(1e-5), aud)
    assert float(np.max(np.abs(np.mean(xl.astype(np.float64), axis=-1)))) < 1e-6
    assert float(np.max(np.abs(np.var(xl.astype(np.float64), axis=-1) - 1.0))) < 1e-4

    logits = np.array([[1.0, 2.0, -np.inf], [0.0, -1.0, 3.0]], dtype=np.float32)
    sm = softmax_fp32_audited(logits, aud)
    assert sm[0, 2] == 0.0 and float(np.max(np.abs(np.sum(sm, axis=-1) - 1.0))) < 1e-6

    rf = rope_frequencies_fp32_audited(10, F32(1_000_000.0), aud)
    assert rf.shape == (5,) and rf.dtype == np.float32
    print(f"[PASS] Online FP32 forward ops & {len(traps)}/{len(traps)} traps passed (erff max_ulp={max_ulp}, audited_ops={aud.checked_ops})")


def test_zero_leakage_helper() -> None:
    class CleanOracle:
        def __init__(self):
            self.config = {"d": 8}
            self.calls = 0

    class LeakyOracle:
        def __init__(self):
            self._model = object()

    assert check_zero_leakage_oracle(CleanOracle(), allowed_attrs=("config", "calls"))["pass"]
    caught_leak = False
    try:
        check_zero_leakage_oracle(LeakyOracle())
    except AssertionError:
        caught_leak = True
    assert caught_leak, "check_zero_leakage_oracle failed to catch _model!"
    print("[PASS] Zero-leakage oracle encapsulation helper verified (positive & negative)")


def main() -> None:
    test_static_ast_audits()
    test_runtime_ieee754()
    test_forward_ops_and_traps()
    test_zero_leakage_helper()
    print("\nALL shared_tools SELF-TESTS PASSED.")


if __name__ == "__main__":
    main()
