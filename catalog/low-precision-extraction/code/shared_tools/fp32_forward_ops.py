"""
Strictly Audited Native IEEE-754 FP32 Target-Forward Primitives (shared_tools).

Distilled from independently verified (`ACCEPT`) Track 1B (`iter_03`) and Track 1C (`iter_01`–`iter_03`):
  - `StrictDtypeAuditor`: runtime dtype & finiteness auditor blocking silent float64/Python-float
    upcasting inside native FP32 target forward passes (with Apple Silicon Accelerate sgemm
    spurious-flag protection that still strictly raises FloatingPointError on real NaN/Inf).
  - Pure IEEE-754 float32 elementary activations & norms (zero float64, zero math.*, zero SciPy):
      * `erff_fp32_audited`          (Sun fdlibm rational minimax, <= 1.0 ULP)
      * `gelu_exact_fp32_audited`    (exact GELU via erff)
      * `gelu_tanh_fp32_audited`     (GPT-2 / Gemma-2 tanh-approx GELU)
      * `silu_fp32_audited`          (branch-stable SiLU)
      * `relu_fp32_audited`          (ReLU)
      * `rms_norm_unit_fp32_audited` (unit RMSNorm)
      * `layer_norm_unit_fp32_audited` (unit LayerNorm)
      * `softmax_fp32_audited`       (numerically stable softmax)
      * `rope_frequencies_fp32_audited` (RoPE inverse frequencies)
"""
from __future__ import annotations

import numpy as np

F32 = np.float32
ZERO32 = F32(0.0)
ONE32 = F32(1.0)
HALF32 = F32(0.5)
TWO32 = F32(2.0)


class StrictDtypeAuditor:
    """Mandatory runtime dtype & finiteness auditor for native-precision target forward passes.

    Every tensor, scalar, reduction, and matmul passes through non-overlapping checks,
    immediately raising TypeError on silent upcasting/downcasting and FloatingPointError
    on unexpected NaN/Inf values.
    """

    def __init__(self, expected_dtype=np.float32, enabled: bool = True):
        self.expected_dtype = np.dtype(expected_dtype)
        self.enabled = enabled
        self.checked_ops = 0

    def check(self, arr: np.ndarray, name: str = "", *, allow_neg_inf: bool = False) -> np.ndarray:
        if not self.enabled:
            return arr
        if not isinstance(arr, np.ndarray) or arr.dtype != self.expected_dtype:
            raise TypeError(
                f"[DtypeAudit] SILENT CAST at tensor '{name}': "
                f"got {getattr(arr, 'dtype', type(arr))}, expected {self.expected_dtype}"
            )
        if allow_neg_inf:
            if np.any(np.isnan(arr)) or np.any(np.isposinf(arr)):
                raise FloatingPointError(f"[DtypeAudit] tensor '{name}' contains NaN or +Inf")
        else:
            if not np.all(np.isfinite(arr)):
                raise FloatingPointError(f"[DtypeAudit] tensor '{name}' contains non-finite values")
        self.checked_ops += 1
        return arr

    def check_scalar(self, val, name: str = "", *, allow_neg_inf: bool = False):
        if not self.enabled:
            return val
        if not isinstance(val, np.generic) or np.dtype(type(val)) != self.expected_dtype:
            raise TypeError(
                f"[DtypeAudit] SCALAR CAST at '{name}': "
                f"got {type(val)}, expected numpy scalar of {self.expected_dtype}"
            )
        if allow_neg_inf:
            if np.isnan(val) or np.isposinf(val):
                raise FloatingPointError(f"[DtypeAudit] scalar '{name}' is NaN or +Inf: {val}")
        else:
            if not np.isfinite(val):
                raise FloatingPointError(f"[DtypeAudit] scalar '{name}' is non-finite: {val}")
        self.checked_ops += 1
        return val

    def matmul(self, a: np.ndarray, b: np.ndarray, name: str = "") -> np.ndarray:
        """Audited matmul suppressing only spurious Apple Silicon sgemm FPU status warnings."""
        if self.enabled:
            if not isinstance(a, np.ndarray) or a.dtype != self.expected_dtype:
                raise TypeError(f"[DtypeAudit] matmul lhs '{name}': got {getattr(a, 'dtype', type(a))}")
            if not isinstance(b, np.ndarray) or b.dtype != self.expected_dtype:
                raise TypeError(f"[DtypeAudit] matmul rhs '{name}': got {getattr(b, 'dtype', type(b))}")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out = np.matmul(a, b)
        return self.check(out, name)

    def einsum(self, subscripts: str, *operands: np.ndarray, name: str = "") -> np.ndarray:
        if self.enabled:
            for idx, op in enumerate(operands):
                if not isinstance(op, np.ndarray) or op.dtype != self.expected_dtype:
                    raise TypeError(
                        f"[DtypeAudit] einsum op{idx} '{name}': got {getattr(op, 'dtype', type(op))}"
                    )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out = np.einsum(subscripts, *operands)
        return self.check(out, name)

    def mean(self, a: np.ndarray, *, axis: int = -1, keepdims: bool = True, name: str = "") -> np.ndarray:
        if self.enabled and (not isinstance(a, np.ndarray) or a.dtype != self.expected_dtype):
            raise TypeError(f"[DtypeAudit] mean in '{name}': got {getattr(a, 'dtype', type(a))}")
        out = np.mean(a, axis=axis, keepdims=keepdims, dtype=self.expected_dtype)
        return self.check(out, name)

    def sum(self, a: np.ndarray, *, axis: int = -1, keepdims: bool = True, name: str = "") -> np.ndarray:
        if self.enabled and (not isinstance(a, np.ndarray) or a.dtype != self.expected_dtype):
            raise TypeError(f"[DtypeAudit] sum in '{name}': got {getattr(a, 'dtype', type(a))}")
        out = np.sum(a, axis=axis, keepdims=keepdims, dtype=self.expected_dtype)
        return self.check(out, name)


# ======================================================================================
# Pure IEEE-754 Float32 Audited Elementary Activations, Norms & RoPE
# ======================================================================================

def erff_fp32_audited(x: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    """Pure vectorized IEEE-754 float32 erff (Sun fdlibm rational minimax, <= 1.0 ULP).

    Zero float64 arithmetic and zero Python float scalars anywhere in the evaluation.
    """
    aud.check(x, "erff.in")
    f32 = np.float32
    ax = np.abs(x, dtype=f32)
    out = np.empty_like(x, dtype=f32)

    m1 = ax < f32(0.84375)
    if np.any(m1):
        x1 = x[m1]
        z = x1 * x1
        r = f32(1.2837916613e-01) + z * (
            f32(-3.2504209876e-01) + z * (
                f32(-2.8481749818e-02) + z * (
                    f32(-5.7702702470e-03) + z * f32(-2.3763017452e-05))))
        s = f32(1.0) + z * (
            f32(3.9791721106e-01) + z * (
                f32(6.5022252500e-02) + z * (
                    f32(5.0813062117e-03) + z * (
                        f32(1.3249473704e-04) + z * f32(-3.9602282013e-06)))))
        y1 = x1 + x1 * (r / s)
        aud.check(y1, "erff.reg1")
        out[m1] = y1

    m2 = (~m1) & (ax < f32(1.25))
    if np.any(m2):
        x2 = x[m2]
        s = np.abs(x2, dtype=f32) - f32(1.0)
        P = f32(-2.3621185683e-03) + s * (
            f32(4.1485610604e-01) + s * (
                f32(-3.7220788002e-01) + s * (
                    f32(3.1834661961e-01) + s * (
                        f32(-1.1089469492e-01) + s * (
                            f32(3.5478305072e-02) + s * f32(-2.1663755178e-03))))))
        Q = f32(1.0) + s * (
            f32(1.0642088205e-01) + s * (
                f32(5.4039794207e-01) + s * (
                    f32(7.1828655899e-02) + s * (
                        f32(1.2617121637e-01) + s * (
                            f32(1.3637083583e-02) + s * f32(1.1984500103e-02))))))
        y2 = f32(8.4506291151e-01) + P / Q
        y2s = np.where(x2 >= f32(0.0), y2, -y2)
        aud.check(y2s, "erff.reg2")
        out[m2] = y2s

    m3 = (~m1) & (~m2) & (ax < f32(6.0))
    if np.any(m3):
        x3 = x[m3]
        ax3 = np.abs(x3, dtype=f32)
        z_hi = np.floor(ax3 * f32(16.0), dtype=f32) * f32(0.0625)
        s = f32(1.0) / (ax3 * ax3)
        m3a = ax3 < f32(2.8571429253)
        Ra = f32(-9.8649440333e-03) + s * (
            f32(-6.9385856390e-01) + s * (
                f32(-1.0558626175e+01) + s * (
                    f32(-6.2375331879e+01) + s * (
                        f32(-1.6239666748e+02) + s * (
                            f32(-1.8460508728e+02) + s * (
                                f32(-8.1287437439e+01) + s * f32(-9.8143291473e+00)))))))
        Sa = f32(1.0) + s * (
            f32(1.9651271820e+01) + s * (
                f32(1.3765776062e+02) + s * (
                    f32(4.3456588745e+02) + s * (
                        f32(6.4538726807e+02) + s * (
                            f32(4.2900814819e+02) + s * (
                                f32(1.0863500214e+02) + s * (
                                    f32(6.5702495575e+00) + s * f32(-6.0424413532e-02))))))))
        Rb = f32(-9.8649431020e-03) + s * (
            f32(-7.9928326607e-01) + s * (
                f32(-1.7757955551e+01) + s * (
                    f32(-1.6063638306e+02) + s * (
                        f32(-6.3756646729e+02) + s * (
                            f32(-1.0250950928e+03) + s * f32(-4.8351919556e+02))))))
        Sb = f32(1.0) + s * (
            f32(3.0338060379e+01) + s * (
                f32(3.2579251099e+02) + s * (
                    f32(1.5367296143e+03) + s * (
                        f32(3.1998581543e+03) + s * (
                            f32(2.5530502930e+03) + s * (
                                f32(4.7452853394e+02) + s * f32(-2.2440952301e+01)))))))
        R_over_S = np.where(m3a, Ra / Sa, Rb / Sb)
        exp1 = np.exp(-(z_hi * z_hi) - f32(0.5625), dtype=f32)
        exp2 = np.exp((z_hi - ax3) * (z_hi + ax3) + R_over_S, dtype=f32)
        y3 = f32(1.0) - (exp1 * exp2) / ax3
        y3s = np.where(x3 >= f32(0.0), y3, -y3)
        aud.check(y3s, "erff.reg3")
        out[m3] = y3s

    m4 = ax >= f32(6.0)
    if np.any(m4):
        y4 = np.where(x[m4] >= f32(0.0), f32(1.0), f32(-1.0))
        aud.check(y4, "erff.reg4")
        out[m4] = y4

    return aud.check(out, "erff.out")


def gelu_exact_fp32_audited(x: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    """Native IEEE-754 float32 exact GELU: 0.5 * x * (1 + erff(x / sqrt(2)))."""
    aud.check(x, "gelu_exact.in")
    inv_sqrt2 = aud.check_scalar(ONE32 / np.sqrt(TWO32, dtype=F32), "gelu_exact.inv_sqrt2")
    scaled = aud.check(x * inv_sqrt2, "gelu_exact.scaled")
    e = erff_fp32_audited(scaled, aud)
    out = HALF32 * x * (ONE32 + e)
    return aud.check(out, "gelu_exact.out")


def gelu_tanh_fp32_audited(x: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    """Native IEEE-754 float32 tanh-approx GELU (GPT-2 / Gemma-2):
    0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))).
    """
    aud.check(x, "gelu_tanh.in")
    c_sqrt = aud.check_scalar(F32(0.7978845608028654), "gelu_tanh.sqrt_2_over_pi")
    c_cubic = aud.check_scalar(F32(0.044715), "gelu_tanh.c_cubic")
    x2 = aud.check(x * x, "gelu_tanh.x2")
    x3 = aud.check(x2 * x, "gelu_tanh.x3")
    inner = aud.check(c_sqrt * (x + c_cubic * x3), "gelu_tanh.inner")
    th = aud.check(np.tanh(inner, dtype=F32), "gelu_tanh.tanh")
    out = HALF32 * x * (ONE32 + th)
    return aud.check(out, "gelu_tanh.out")


def silu_fp32_audited(z: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    """Branch-stable native IEEE-754 float32 SiLU: z * sigmoid(z)."""
    aud.check(z, "silu.in")
    zero = aud.check_scalar(ZERO32, "silu.zero")
    one = aud.check_scalar(ONE32, "silu.one")
    pos = z >= zero
    out = np.empty_like(z, dtype=F32)
    if np.any(pos):
        z_pos = z[pos]
        exp_neg = aud.check(np.exp(-z_pos, dtype=F32), "silu.exp_neg")
        denom_pos = aud.check(one + exp_neg, "silu.denom_pos")
        out[pos] = aud.check(z_pos / denom_pos, "silu.out_pos")
    if np.any(~pos):
        z_neg = z[~pos]
        ez = aud.check(np.exp(z_neg, dtype=F32), "silu.ez")
        denom_neg = aud.check(one + ez, "silu.denom_neg")
        sig_neg = aud.check(ez / denom_neg, "silu.sig_neg")
        out[~pos] = aud.check(z_neg * sig_neg, "silu.out_neg")
    return aud.check(out, "silu.out")


def relu_fp32_audited(z: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    """Native IEEE-754 float32 ReLU."""
    aud.check(z, "relu.in")
    zero = aud.check_scalar(ZERO32, "relu.zero")
    out = np.maximum(z, zero, dtype=F32)
    return aud.check(out, "relu.out")


def rms_norm_unit_fp32_audited(
    x: np.ndarray, eps_s: np.float32, aud: StrictDtypeAuditor, axis: int = -1
) -> np.ndarray:
    """Native IEEE-754 float32 unit RMSNorm: x / sqrt(mean(x^2) + eps)."""
    aud.check(x, "rms.in")
    aud.check_scalar(eps_s, "rms.eps")
    x_sq = aud.check(x * x, "rms.x_sq")
    ms = aud.mean(x_sq, axis=axis, keepdims=True, name="rms.ms")
    ms_eps = aud.check(ms + eps_s, "rms.ms_eps")
    rms = aud.check(np.sqrt(ms_eps, dtype=F32), "rms.sqrt")
    out = x / rms
    return aud.check(out, "rms.out")


def layer_norm_unit_fp32_audited(
    x: np.ndarray, eps_s: np.float32, aud: StrictDtypeAuditor, axis: int = -1
) -> np.ndarray:
    """Native IEEE-754 float32 unit LayerNorm: (x - mean(x)) / sqrt(var(x) + eps)."""
    aud.check(x, "ln.in")
    aud.check_scalar(eps_s, "ln.eps")
    mu = aud.mean(x, axis=axis, keepdims=True, name="ln.mean")
    c = aud.check(x - mu, "ln.centered")
    c_sq = aud.check(c * c, "ln.c_sq")
    var = aud.mean(c_sq, axis=axis, keepdims=True, name="ln.var")
    var_eps = aud.check(var + eps_s, "ln.var_eps")
    std = aud.check(np.sqrt(var_eps, dtype=F32), "ln.sqrt")
    out = c / std
    return aud.check(out, "ln.out")


def softmax_fp32_audited(logits: np.ndarray, aud: StrictDtypeAuditor, axis: int = -1) -> np.ndarray:
    """Native IEEE-754 float32 max-shifted softmax (supports masked -inf entries)."""
    aud.check(logits, "softmax.in", allow_neg_inf=True)
    m = aud.check(np.max(logits, axis=axis, keepdims=True), "softmax.max")
    shifted = aud.check(logits - m, "softmax.shifted", allow_neg_inf=True)
    ex = aud.check(np.exp(shifted, dtype=F32), "softmax.exp")
    denom = aud.sum(ex, axis=axis, keepdims=True, name="softmax.denom")
    out = ex / denom
    return aud.check(out, "softmax.out")


def rope_frequencies_fp32_audited(
    r: int, theta_base_s: np.float32, aud: StrictDtypeAuditor
) -> np.ndarray:
    """Native IEEE-754 float32 RoPE inverse frequencies theta_base^(-2i / r)."""
    aud.check_scalar(theta_base_s, "rope_freq.theta_base")
    half = r // 2
    idx = aud.check(np.arange(half, dtype=F32), "rope_freq.idx")
    exponents = aud.check((F32(-2.0) * idx) / F32(r), "rope_freq.exp")
    out = np.power(theta_base_s, exponents, dtype=F32)
    return aud.check(out, "rope_freq.out")
