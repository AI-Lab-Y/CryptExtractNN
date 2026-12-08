"""Strict Sub-FP32 Online Arithmetic Engine for RQ1 (Zero Hidden Upcasting).

Implements mathematically exact IEEE-754 low-precision arithmetic modes on PyTorch (CPU or CUDA,
with GPU TF32 explicitly disabled) to rigorously separate:
  1. Mantissa precision loss (`t_mant in {23, 20, 17, 14, 11, 10 (TF32), 8, 7 (BF16)}` with E=8);
  2. Exponent dynamic-range overflow/underflow (`fp16_pure`: E=5, t=10, max=65,504);
  3. Pure low-precision sequential accumulation vs. realistic GPU mixed precision (`fp16_mixed`,
     `bf16_mixed`: low-precision weights & inter-op/output activations + FP32 accumulation).

Every pure low-precision matmul and reduction executes strictly sequential low-precision
multiply-then-round and add-then-round loops with ZERO hidden FP32/FP64 accumulation, verified
by adversarial accumulation traps in `test_subfp32_ops.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None      # type: ignore[assignment]
    _HAS_TRITON = False

# Toggleable flag so unit tests can assert 0-bit-difference equivalence vs pure-PyTorch reference loops!
USE_TRITON_PURE = True

# Strictly disable GPU TensorFloat-32 so torch.float32 always has full 23-bit IEEE-754 mantissa
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("highest")


if _HAS_TRITON:
    @triton.jit
    def _rne_f32_tl(x, k: tl.constexpr):
        bits = x.to(tl.int32, bitcast=True)
        sign = bits & (-2147483648)
        mag = bits & 0x7FFFFFFF
        is_spec = (mag & 0x7F800000) == 0x7F800000
        lsb = (mag >> k) & 1
        bias = ((1 << (k - 1)) - 1) + lsb
        mask = (~((1 << k) - 1)) & 0x7FFFFFFF
        mag_r = (mag + bias) & mask
        out_bits = sign | tl.where(is_spec, mag, mag_r)
        return out_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _seq_mm_mant_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        s_ab, s_am, s_ak,
        s_bb, s_bk, s_bn,
        s_cb, s_cm, s_cn,
        k_shift: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2)
        om = pid_m * BM + tl.arange(0, BM)
        on = pid_n * BN + tl.arange(0, BN)
        mm = om < M
        mn = on < N
        a_base = A_ptr + pid_b * s_ab + om * s_am
        b_base = B_ptr + pid_b * s_bb + on * s_bn
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K):
            ak = tl.load(a_base + k * s_ak, mask=mm, other=0.0)
            bk = tl.load(b_base + k * s_bk, mask=mn, other=0.0)
            a2 = tl.broadcast_to(ak[:, None], (BM, BN))
            b2 = tl.broadcast_to(bk[None, :], (BM, BN))
            prod = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;", "=f,f,f",
                args=[a2, b2], dtype=tl.float32, is_pure=True, pack=1,
            )
            if k_shift > 0:
                prod = _rne_f32_tl(prod, k_shift)
            acc = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=f,f,f",
                args=[acc, prod], dtype=tl.float32, is_pure=True, pack=1,
            )
            if k_shift > 0:
                acc = _rne_f32_tl(acc, k_shift)
        c_ptrs = C_ptr + pid_b * s_cb + om[:, None] * s_cm + on[None, :] * s_cn
        tl.store(c_ptrs, acc, mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _seq_mm_fp16_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        s_ab, s_am, s_ak,
        s_bb, s_bk, s_bn,
        s_cb, s_cm, s_cn,
        BM: tl.constexpr, BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2)
        om = pid_m * BM + tl.arange(0, BM)
        on = pid_n * BN + tl.arange(0, BN)
        mm = om < M
        mn = on < N
        a_base = A_ptr + pid_b * s_ab + om * s_am
        b_base = B_ptr + pid_b * s_bb + on * s_bn
        acc = tl.zeros((BM, BN), dtype=tl.float16)
        zero16 = tl.zeros((), dtype=tl.float16)
        for k in range(0, K):
            ak = tl.load(a_base + k * s_ak, mask=mm, other=zero16)
            bk = tl.load(b_base + k * s_bk, mask=mn, other=zero16)
            a2 = tl.broadcast_to(ak[:, None], (BM, BN))
            b2 = tl.broadcast_to(bk[None, :], (BM, BN))
            prod = tl.inline_asm_elementwise(
                "mul.rn.f16 $0, $1, $2;", "=h,h,h",
                args=[a2, b2], dtype=tl.float16, is_pure=True, pack=1,
            )
            acc = tl.inline_asm_elementwise(
                "add.rn.f16 $0, $1, $2;", "=h,h,h",
                args=[acc, prod], dtype=tl.float16, is_pure=True, pack=1,
            )
        c_ptrs = C_ptr + pid_b * s_cb + om[:, None] * s_cm + on[None, :] * s_cn
        tl.store(c_ptrs, acc, mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _seq_sum_mant_kernel(
        X_ptr, O_ptr,
        M, K, s_xm, s_xk,
        k_shift: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        om = pid_m * BM + tl.arange(0, BM)
        mm = om < M
        x_base = X_ptr + om * s_xm
        acc = tl.load(x_base, mask=mm, other=0.0)
        for k in range(1, K):
            xk = tl.load(x_base + k * s_xk, mask=mm, other=0.0)
            acc = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=f,f,f",
                args=[acc, xk], dtype=tl.float32, is_pure=True, pack=1,
            )
            if k_shift > 0:
                acc = _rne_f32_tl(acc, k_shift)
        tl.store(O_ptr + om, acc, mask=mm)

    @triton.jit
    def _seq_sum_fp16_kernel(
        X_ptr, O_ptr,
        M, K, s_xm, s_xk,
        BM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        om = pid_m * BM + tl.arange(0, BM)
        mm = om < M
        x_base = X_ptr + om * s_xm
        zero16 = tl.zeros((), dtype=tl.float16)
        acc = tl.load(x_base, mask=mm, other=zero16)
        for k in range(1, K):
            xk = tl.load(x_base + k * s_xk, mask=mm, other=zero16)
            acc = tl.inline_asm_elementwise(
                "add.rn.f16 $0, $1, $2;", "=h,h,h",
                args=[acc, xk], dtype=tl.float16, is_pure=True, pack=1,
            )
        tl.store(O_ptr + om, acc, mask=mm)


@dataclass(frozen=True)
class SubFP32Mode:
    name: str
    kind: str          # "mant", "fp16_pure", "bf16_pure", "fp16_mixed", "bf16_mixed"
    t_mant: int        # mantissa fraction bits (23, 20, ..., 10, 8, 7)
    exp_bits: int      # exponent bits (8 for E8/BF16/FP32, 5 for FP16)
    pure_accum: bool   # True = strictly sequential low-precision accum; False = FP32 accum
    max_finite: float  # max representable finite magnitude

    @property
    def eps_online(self) -> float:
        return 2.0 ** (-self.t_mant)

    @property
    def unit_roundoff(self) -> float:
        return 2.0 ** (-(self.t_mant + 1))


ALL_MODES = {
    "mant_23":    SubFP32Mode("mant_23",    "mant",       23, 8, True,  3.4028235e38),
    "mant_20":    SubFP32Mode("mant_20",    "mant",       20, 8, True,  3.4028235e38),
    "mant_17":    SubFP32Mode("mant_17",    "mant",       17, 8, True,  3.4028235e38),
    "mant_14":    SubFP32Mode("mant_14",    "mant",       14, 8, True,  3.4028235e38),
    "mant_11":    SubFP32Mode("mant_11",    "mant",       11, 8, True,  3.4028235e38),
    "mant_10":    SubFP32Mode("mant_10",    "mant",       10, 8, True,  3.4028235e38),  # TF32 mantissa
    "mant_8":     SubFP32Mode("mant_8",     "mant",        8, 8, True,  3.4028235e38),
    "mant_7":     SubFP32Mode("mant_7",     "mant",        7, 8, True,  3.4028235e38),  # BF16 mantissa
    "fp16_pure":  SubFP32Mode("fp16_pure",  "fp16_pure",  10, 5, True,  65504.0),
    "bf16_pure":  SubFP32Mode("bf16_pure",  "bf16_pure",   7, 8, True,  3.3895314e38),
    "fp16_mixed": SubFP32Mode("fp16_mixed", "fp16_mixed", 10, 5, False, 65504.0),
    "bf16_mixed": SubFP32Mode("bf16_mixed", "bf16_mixed",  7, 8, False, 3.3895314e38),
}


def round_mantissa_rne_f32(x: torch.Tensor, t_mant: int) -> torch.Tensor:
    """Bit-exact IEEE-754 round-to-nearest-ties-to-even (RNE) mantissa truncation on float32.

    Preserves 8-bit exponent, sign (including -0.0), subnormals, carry-into-exponent, overflow to
    +/-Inf, and special Inf/NaN bit patterns. At t_mant=7, bit-exact with `torch.bfloat16`.
    """
    if x.dtype != torch.float32:
        raise TypeError(f"round_mantissa_rne_f32 expects torch.float32, got {x.dtype}")
    if t_mant == 23:
        return x
    if not (1 <= t_mant <= 22):
        raise ValueError(f"t_mant must be in [1, 23], got {t_mant}")

    k = 23 - t_mant
    bits = x.contiguous().view(torch.int32)
    sign = bits & (-2147483648)   # 0x80000000
    mag = bits & 0x7FFFFFFF       # strictly non-negative [0, 0x7FFFFFFF]
    is_special = (mag & 0x7F800000) == 0x7F800000

    lsb = (mag >> k) & 1
    bias = ((1 << (k - 1)) - 1) + lsb
    mask = (~((1 << k) - 1)) & 0x7FFFFFFF
    mag_r = (mag + bias) & mask

    out_bits = sign | torch.where(is_special, mag, mag_r)
    return out_bits.view(torch.float32)


def q_mode(x: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    """Quantize tensor to the exact representation of `mode`."""
    if mode.kind == "mant":
        return round_mantissa_rne_f32(x.to(torch.float32), mode.t_mant)
    if mode.kind in ("fp16_pure", "fp16_mixed"):
        return x.to(torch.float16)
    if mode.kind in ("bf16_pure", "bf16_mixed"):
        return x.to(torch.bfloat16)
    raise ValueError(f"Unknown mode kind: {mode.kind}")


def q_scalar(val: float, mode: SubFP32Mode, device: torch.device) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(torch.tensor(val, dtype=torch.float32, device=device), mode.t_mant)
    if mode.kind in ("fp16_pure", "fp16_mixed"):
        return torch.tensor(val, dtype=torch.float16, device=device)
    if mode.kind in ("bf16_pure", "bf16_mixed"):
        return torch.tensor(val, dtype=torch.bfloat16, device=device)
    raise ValueError(f"Unknown mode kind: {mode.kind}")


def add_op(a: torch.Tensor, b: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(a + b, mode.t_mant)
    if mode.kind in ("fp16_pure", "bf16_pure"):
        return a + b
    # Mixed precision: add in FP32 then cast to low-prec boundary
    return q_mode(a.to(torch.float32) + b.to(torch.float32), mode)


def sub_op(a: torch.Tensor, b: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(a - b, mode.t_mant)
    if mode.kind in ("fp16_pure", "bf16_pure"):
        return a - b
    return q_mode(a.to(torch.float32) - b.to(torch.float32), mode)


def mul_op(a: torch.Tensor, b: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(a * b, mode.t_mant)
    if mode.kind in ("fp16_pure", "bf16_pure"):
        return a * b
    return q_mode(a.to(torch.float32) * b.to(torch.float32), mode)


def div_op(a: torch.Tensor, b: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(a / b, mode.t_mant)
    if mode.kind in ("fp16_pure", "bf16_pure"):
        return a / b
    return q_mode(a.to(torch.float32) / b.to(torch.float32), mode)


def sqrt_op(a: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(torch.sqrt(a), mode.t_mant)
    if mode.kind in ("fp16_pure", "bf16_pure"):
        return torch.sqrt(a)
    return q_mode(torch.sqrt(a.to(torch.float32)), mode)


def exp_op(a: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(torch.exp(a), mode.t_mant)
    if mode.kind in ("fp16_pure", "bf16_pure"):
        return torch.exp(a)
    return q_mode(torch.exp(a.to(torch.float32)), mode)


def erf_op(a: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if mode.kind == "mant":
        return round_mantissa_rne_f32(torch.erf(a), mode.t_mant)
    if mode.kind in ("fp16_pure", "bf16_pure"):
        return torch.erf(a)
    return q_mode(torch.erf(a.to(torch.float32)), mode)


def _sum_last_pure_ref(x: torch.Tensor, mode: SubFP32Mode, keepdim: bool = True) -> torch.Tensor:
    """Reference pure-PyTorch strictly sequential low-precision reduction along last axis."""
    K = x.shape[-1]
    if not mode.pure_accum:
        return q_mode(torch.sum(x.to(torch.float32), dim=-1, keepdim=keepdim), mode)
    acc = x[..., 0].clone()
    if mode.kind == "mant":
        t = mode.t_mant
        for k in range(1, K):
            acc = round_mantissa_rne_f32(acc + x[..., k], t)
    else:
        for k in range(1, K):
            acc = acc + x[..., k]
    return acc.unsqueeze(-1) if keepdim else acc


def sum_last_pure(x: torch.Tensor, mode: SubFP32Mode, keepdim: bool = True) -> torch.Tensor:
    """Strictly sequential low-precision reduction along last axis (zero hidden FP32 accum)."""
    if not mode.pure_accum:
        return q_mode(torch.sum(x.to(torch.float32), dim=-1, keepdim=keepdim), mode)
    if USE_TRITON_PURE and _HAS_TRITON and x.is_cuda:
        orig_lead = x.shape[:-1]
        K = x.shape[-1]
        M = int(math.prod(orig_lead)) if orig_lead else 1
        x2 = x.contiguous().view(M, K)
        BM = 64
        grid = (triton.cdiv(M, BM),)
        if mode.kind == "mant":
            out = torch.empty((M,), dtype=torch.float32, device=x.device)
            _seq_sum_mant_kernel[grid](x2, out, M, K, x2.stride(0), x2.stride(1), 23 - mode.t_mant, BM)
        elif mode.kind == "bf16_pure":
            xf = x2.to(torch.float32).contiguous()
            out32 = torch.empty((M,), dtype=torch.float32, device=x.device)
            _seq_sum_mant_kernel[grid](xf, out32, M, K, xf.stride(0), xf.stride(1), 16, BM)
            out = out32.to(torch.bfloat16)
        elif mode.kind == "fp16_pure":
            out = torch.empty((M,), dtype=torch.float16, device=x.device)
            _seq_sum_fp16_kernel[grid](x2, out, M, K, x2.stride(0), x2.stride(1), BM)
        else:
            return _sum_last_pure_ref(x, mode, keepdim=keepdim)
        out = out.view(orig_lead) if orig_lead else out.squeeze(0)
        return out.unsqueeze(-1) if keepdim else out
    return _sum_last_pure_ref(x, mode, keepdim=keepdim)


def mean_last_pure(x: torch.Tensor, mode: SubFP32Mode, keepdim: bool = True) -> torch.Tensor:
    if not mode.pure_accum:
        return q_mode(torch.mean(x.to(torch.float32), dim=-1, keepdim=keepdim), mode)
    s = sum_last_pure(x, mode, keepdim=keepdim)
    inv_k = q_scalar(1.0 / float(x.shape[-1]), mode, x.device)
    return mul_op(s, inv_k, mode)


def _matmul_op_ref(A: torch.Tensor, B: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    """Reference pure-PyTorch strictly sequential low-precision matmul."""
    if not mode.pure_accum:
        out32 = torch.matmul(A.to(torch.float32), B.to(torch.float32))
        return q_mode(out32, mode)
    K = A.shape[-1]
    out_shape = A.shape[:-1] + (B.shape[-1],)
    if mode.kind == "mant":
        t = mode.t_mant
        if t == 23:
            acc = torch.zeros(out_shape, dtype=torch.float32, device=A.device)
            for k in range(K):
                acc = acc + (A[..., k : k + 1] * B[..., k : k + 1, :])
            return acc
        acc = torch.zeros(out_shape, dtype=torch.float32, device=A.device)
        for k in range(K):
            prod = round_mantissa_rne_f32(A[..., k : k + 1] * B[..., k : k + 1, :], t)
            acc = round_mantissa_rne_f32(acc + prod, t)
        return acc
    dt = torch.float16 if mode.kind == "fp16_pure" else torch.bfloat16
    assert A.dtype == dt and B.dtype == dt, f"Expected {dt}, got {A.dtype}, {B.dtype}"
    acc = torch.zeros(out_shape, dtype=dt, device=A.device)
    for k in range(K):
        prod = A[..., k : k + 1] * B[..., k : k + 1, :]
        acc = acc + prod
    return acc


def matmul_op(A: torch.Tensor, B: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    """Exact matmul under `mode`:
      - Pure modes: strictly sequential `for k in range(K): acc = fl(acc + fl(A[...,k:k+1]*B[...,k:k+1,:]))`
        with ZERO hidden FP32/FP64 accumulation (bit-exact Triton CUDA kernel when available)!
      - Mixed modes (`fp16_mixed`, `bf16_mixed`): FP32 GEMM accumulation (TF32 disabled) -> low-prec output.
    """
    if not mode.pure_accum:
        out32 = torch.matmul(A.to(torch.float32), B.to(torch.float32))
        return q_mode(out32, mode)

    if USE_TRITON_PURE and _HAS_TRITON and A.is_cuda and B.is_cuda:
        K = A.shape[-1]
        N = B.shape[-1]
        out_shape = A.shape[:-1] + (N,)
        if B.ndim == 2:
            # Broadcast 2D weight matrix across all leading dims of A in one flat batch!
            M_flat = int(math.prod(A.shape[:-1]))
            A3 = A.contiguous().view(1, M_flat, K)
            B3 = B.contiguous().view(1, K, N)
            B_grid, M_eff = 1, M_flat
        else:
            M_eff = A.shape[-2]
            B_grid = int(math.prod(A.shape[:-2]))
            A3 = A.contiguous().view(B_grid, M_eff, K)
            B3 = B.contiguous().view(B_grid, K, N)

        BM, BN = 32, 32
        grid = (triton.cdiv(M_eff, BM), triton.cdiv(N, BN), B_grid)
        if mode.kind == "mant":
            C3 = torch.empty((B_grid, M_eff, N), dtype=torch.float32, device=A.device)
            _seq_mm_mant_kernel[grid](
                A3, B3, C3, M_eff, N, K,
                A3.stride(0), A3.stride(1), A3.stride(2),
                B3.stride(0), B3.stride(1), B3.stride(2),
                C3.stride(0), C3.stride(1), C3.stride(2),
                23 - mode.t_mant, BM, BN,
            )
            return C3.view(out_shape)
        if mode.kind == "bf16_pure":
            assert A.dtype == torch.bfloat16 and B.dtype == torch.bfloat16
            A3f = A3.to(torch.float32).contiguous()
            B3f = B3.to(torch.float32).contiguous()
            C3f = torch.empty((B_grid, M_eff, N), dtype=torch.float32, device=A.device)
            _seq_mm_mant_kernel[grid](
                A3f, B3f, C3f, M_eff, N, K,
                A3f.stride(0), A3f.stride(1), A3f.stride(2),
                B3f.stride(0), B3f.stride(1), B3f.stride(2),
                C3f.stride(0), C3f.stride(1), C3f.stride(2),
                16, BM, BN,
            )
            return C3f.to(torch.bfloat16).view(out_shape)
        if mode.kind == "fp16_pure":
            assert A.dtype == torch.float16 and B.dtype == torch.float16
            C3 = torch.empty((B_grid, M_eff, N), dtype=torch.float16, device=A.device)
            _seq_mm_fp16_kernel[grid](
                A3, B3, C3, M_eff, N, K,
                A3.stride(0), A3.stride(1), A3.stride(2),
                B3.stride(0), B3.stride(1), B3.stride(2),
                C3.stride(0), C3.stride(1), C3.stride(2),
                BM, BN,
            )
            return C3.view(out_shape)

    return _matmul_op_ref(A, B, mode)


def layer_norm_unit_op(
    x: torch.Tensor,
    eps_t: torch.Tensor,
    mode: SubFP32Mode,
    *,
    scaled_var_for_fp16: bool = False,
) -> torch.Tensor:
    """LayerNorm unit normalization under `mode`.
      - Pure modes: strictly pure low-precision mean, variance, sqrt, div.
      - Mixed modes (PyTorch AMP): FP32 internal LayerNorm statistics, low-precision output.
    """
    if not mode.pure_accum:
        xf = x.to(torch.float32)
        mu = torch.mean(xf, dim=-1, keepdim=True)
        c = xf - mu
        var = torch.mean(c * c, dim=-1, keepdim=True)
        out = c / torch.sqrt(var + eps_t.to(torch.float32))
        return q_mode(out, mode)

    mu = mean_last_pure(x, mode, keepdim=True)
    c = sub_op(x, mu, mode)
    if scaled_var_for_fp16:
        # Overflow-aware variance: mean(c^2) = sum((c / sqrt(d))^2) avoiding sum(c^2) > 65504
        inv_sd = q_scalar(1.0 / math.sqrt(float(x.shape[-1])), mode, x.device)
        cs = mul_op(c, inv_sd, mode)
        var = sum_last_pure(mul_op(cs, cs, mode), mode, keepdim=True)
    else:
        c2 = mul_op(c, c, mode)
        var = mean_last_pure(c2, mode, keepdim=True)
    std = sqrt_op(add_op(var, eps_t, mode), mode)
    return div_op(c, std, mode)


def softmax_last_op(logits: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if not mode.pure_accum:
        lf = logits.to(torch.float32)
        m = torch.max(lf, dim=-1, keepdim=True).values
        ex = torch.exp(lf - m)
        out = ex / torch.sum(ex, dim=-1, keepdim=True)
        return q_mode(out, mode)
    m = torch.max(logits, dim=-1, keepdim=True).values
    shifted = sub_op(logits, m, mode)
    ex = exp_op(shifted, mode)
    denom = sum_last_pure(ex, mode, keepdim=True)
    return div_op(ex, denom, mode)


def gelu_exact_op(x: torch.Tensor, mode: SubFP32Mode) -> torch.Tensor:
    if not mode.pure_accum:
        xf = x.to(torch.float32)
        inv_s2 = 1.0 / math.sqrt(2.0)
        out = 0.5 * xf * (1.0 + torch.erf(xf * inv_s2))
        return q_mode(out, mode)
    inv_s2 = q_scalar(1.0 / math.sqrt(2.0), mode, x.device)
    half = q_scalar(0.5, mode, x.device)
    one = q_scalar(1.0, mode, x.device)
    e = erf_op(mul_op(x, inv_s2, mode), mode)
    return mul_op(mul_op(half, x, mode), add_op(one, e, mode), mode)
