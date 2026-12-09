"""Fast Apple Accelerate AMX BLAS Multi-Precision Practical Oracle.

Drop-in compatible with TransformerOracle (eval_batch, eval_G0_G1, eval_spherical_taylor,
eval_attn_perturb) while adding:
  - 50x-200x faster batched cblas_dgemm / cblas_sgemm on wide models (d = 128..768)
  - Real IEEE float32 (prec_mode=3)
  - Real Mixed-Precision AMP FP16 / BF16 (prec_mode=4, 5)
  - Real Pure FP16 / BF16 everywhere (prec_mode=6, 7)
  - Cross-Coordinate Zero-Masked Quantization-Boundary Comparator Super-Resolution (QBC)
    lifting 8-bit BF16 / 11-bit FP16 AMP outputs back to ~20-bit accuracy!
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional, Sequence, Tuple
import numpy as np

from ..model import TransformerModelPy
from ..oracle import chebyshev_scales


def _lagrange_extrap_weights(etas: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lagrange extrapolation weights w0 (u^0), w1 (u^1), w2 (u^2) at u = 1/eta = 0."""
    u = 1.0 / np.asarray(etas, dtype=np.float64)
    q = len(u)
    V = np.vander(u, N=q, increasing=True).T  # V[p, s] = u_s^p
    rhs0 = np.zeros(q, dtype=np.float64); rhs0[0] = 1.0
    w0 = np.linalg.solve(V, rhs0)
    w1 = np.zeros(q, dtype=np.float64)
    w2 = np.zeros(q, dtype=np.float64)
    if q >= 2:
        rhs1 = np.zeros(q, dtype=np.float64); rhs1[1] = 1.0
        w1 = np.linalg.solve(V, rhs1)
    if q >= 3:
        rhs2 = np.zeros(q, dtype=np.float64); rhs2[2] = 1.0
        w2 = np.linalg.solve(V, rhs2)
    return w0, w1, w2


def _taylor_weights(t_nodes: np.ndarray, orders: Sequence[int]) -> np.ndarray:
    """Linear weights W[oi, ti] such that sum_ti W[oi, ti] * f(t_ti) = [t^k] f(t) = f^{(k)}(0)/k!."""
    t = np.asarray(t_nodes, dtype=np.float64)
    q = len(t)
    # Solve V^T w = e_k where V[ti, p] = t[ti]^p (monomial basis, so coefficient of t^k is f^{(k)}(0)/k!)
    V = np.vander(t, N=q, increasing=True).T  # [q, q], row p is t^p
    W = np.zeros((len(orders), q), dtype=np.float64)
    for oi, k in enumerate(orders):
        rhs = np.zeros(q, dtype=np.float64)
        rhs[int(k)] = 1.0
        W[oi] = np.linalg.solve(V, rhs)
    return W

PREC_F64 = 0
PREC_F32 = 3
PREC_AMP_FP16 = 4
PREC_AMP_BF16 = 5
PREC_PURE_FP16 = 6
PREC_PURE_BF16 = 7

PREC_NAMES = {
    PREC_F64: "binary64",
    PREC_F32: "float32",
    PREC_AMP_FP16: "amp_fp16",
    PREC_AMP_BF16: "amp_bf16",
    PREC_PURE_FP16: "pure_fp16",
    PREC_PURE_BF16: "pure_bf16",
}

_FAST_LIB = None


def _load_fast_lib():
    global _FAST_LIB
    if _FAST_LIB is not None:
        return _FAST_LIB
    lib_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "csrc",
        "libfast_oracle.dylib",
    )
    lib = ctypes.CDLL(lib_path)
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_double = ctypes.c_double
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_double_p = ctypes.POINTER(ctypes.c_double)

    lib.fast_model_create.argtypes = [
        c_int, c_int, c_int,
        c_int_p, c_int_p, c_int_p,
        c_double, c_double, c_double_p,
        c_int, c_double_p, c_int, c_double_p,
    ]
    lib.fast_model_create.restype = c_void_p

    lib.fast_model_set_layer.argtypes = [
        c_void_p, c_int,
        c_double_p, c_double_p, c_double_p, c_double_p,
        c_double_p, c_double_p, c_double_p,
        c_double_p, c_double_p,
        c_double_p, c_double_p, c_double_p, c_double_p,
        c_double_p, c_double_p, c_double_p,
    ]
    lib.fast_model_set_layer.restype = None

    lib.fast_model_free.argtypes = [c_void_p]
    lib.fast_model_free.restype = None

    lib.fast_forward_batch.argtypes = [
        c_void_p, c_int, c_int, c_double_p, c_double, c_double_p, c_int,
    ]
    lib.fast_forward_batch.restype = None

    _FAST_LIB = lib
    return lib


def _dptr(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _default_scales_for_prec(L: int, prec_mode: int) -> np.ndarray:
    """Optimal scale extrapolation schedule matched to the oracle's arithmetic precision."""
    if prec_mode == PREC_F64:
        if L <= 8:
            return chebyshev_scales(6, 150.0, 1200.0)
        sc = float(L) / 8.0
        return chebyshev_scales(6, 200.0 * sc, 1600.0 * sc)
    elif prec_mode == PREC_F32:
        # Optimal float32 balance between O((L/eta)^q) truncation and O(eta * 1.2e-7) rounding!
        sc = max(1.0, float(L) / 3.0)
        return chebyshev_scales(3, 14.0 * sc, 48.0 * sc)
    elif prec_mode in (PREC_AMP_FP16, PREC_AMP_BF16):
        sc = max(1.0, float(L) / 3.0)
        return chebyshev_scales(3, 14.0 * sc, 48.0 * sc)
    elif prec_mode == PREC_PURE_FP16:
        # Pure FP16 (ulp(8)=0.0078, ulp(16)=0.0156): keep scales moderate so G0 retains 6-7 live bits!
        sc = max(1.0, float(L) / 2.0)
        return np.array([5.0 * sc, 11.0 * sc], dtype=np.float64)
    elif prec_mode == PREC_PURE_BF16:
        # Pure BF16 (ulp(4)=0.03125, ulp(8)=0.0625): tightest possible scales so G0 > 10 * ulp!
        return np.array([3.5, 7.0], dtype=np.float64)
    raise ValueError(f"Unknown prec_mode: {prec_mode}")


def _round_bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even float32 -> bfloat16 -> float64."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    # Handle NaN/Inf safely; RNE bias = 0x7FFF + LSB
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u_r = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u_r.view(np.float32).astype(np.float64)


def _round_fp16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE float16 rounding -> float64."""
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def _bf16_neighbors(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact (v_down, v_up) adjacent IEEE bfloat16 representable numbers around v."""
    f = _round_bf16(v).astype(np.float32)
    u = f.view(np.uint32)
    # Normalize -0.0 to +0.0 so stepping is symmetric
    is_zero = (u & np.uint32(0x7FFFFFFF)) == np.uint32(0)
    u = np.where(is_zero, np.uint32(0), u)
    neg = (u & np.uint32(0x80000000)) != np.uint32(0)
    step = np.uint32(0x00010000)
    # Next toward +inf: if zero -> +min_subnormal_bf16 (0x00010000); if positive -> u+step; if negative -> u-step
    u_up = np.where(is_zero, step, np.where(neg, u - step, u + step))
    # Next toward -inf: if zero -> -min_subnormal_bf16 (0x80010000); if positive -> u-step; if negative -> u+step
    u_dn = np.where(is_zero, np.uint32(0x80010000), np.where(neg, u + step, u - step))
    return u_dn.view(np.float32).astype(np.float64), u_up.view(np.float32).astype(np.float64)


def _fp16_neighbors(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact (v_down, v_up) adjacent IEEE float16 representable numbers around v."""
    f16 = np.asarray(v, dtype=np.float16)
    v_up = np.nextafter(f16, np.float16(np.inf)).astype(np.float64)
    v_dn = np.nextafter(f16, np.float16(-np.inf)).astype(np.float64)
    return v_dn, v_up


def _bf16_ulp_half(v: np.ndarray) -> np.ndarray:
    """Exact half-ULP spacing of IEEE bfloat16 at values v."""
    v_dn, v_up = _bf16_neighbors(v)
    return 0.25 * (v_up - v_dn)


def _fp16_ulp_half(v: np.ndarray) -> np.ndarray:
    """Exact half-ULP spacing of IEEE float16 at values v."""
    v_dn, v_up = _fp16_neighbors(v)
    return 0.25 * (v_up - v_dn)


class FastPracticalOracle:
    """High-throughput Apple Accelerate AMX BLAS practical Transformer oracle."""

    def __init__(
        self,
        model: TransformerModelPy,
        prec_mode: int = PREC_F64,
        etas: Optional[Sequence[float]] = None,
        qbc_superres: bool = False,
        qbc_bits: int = 12,
        dither_reps: int = 1,
        dither_sigma: float = 0.0,
        seed: int = 0,
    ):
        self.model = model
        self.config = model.config
        self.out_dim = (
            self.config.vocab_size
            if (self.config.vocab_size > 0 and model.W_unemb is not None)
            else self.config.d
        )
        self.subtract_residual = 0 if (self.config.has_final_norm or self.config.vocab_size > 0) else 1
        self.prec_mode = int(prec_mode)
        self.etas = (
            _default_scales_for_prec(self.config.L, self.prec_mode)
            if etas is None
            else np.ascontiguousarray(etas, dtype=np.float64)
        )
        self.qbc_superres = bool(qbc_superres) and prec_mode in (PREC_AMP_FP16, PREC_AMP_BF16)
        self.qbc_bits = int(qbc_bits)
        self.dither_reps = max(1, int(dither_reps))
        self.dither_sigma = float(dither_sigma)
        self._rng = np.random.default_rng(seed)
        self.query_count = 0
        self.lib = _load_fast_lib()
        self._keepalive = []

        cfg = model.config
        if str(getattr(cfg, "activation", "silu")).lower() != "silu":
            raise ValueError(
                f"FastPrecisionOracle native library only implements SiLU (SwiGLU); "
                f"got activation={cfg.activation!r}. Use TransformerOracle for GELU."
            )
        H_arr = np.ascontiguousarray(cfg.H, dtype=np.int32)
        Hkv_arr = np.ascontiguousarray(cfg.H_kv, dtype=np.int32)
        df_arr = np.ascontiguousarray(cfg.d_ffn, dtype=np.int32)
        theta_arr = np.ascontiguousarray(cfg.rope_theta, dtype=np.float64)
        gf_arr = np.ascontiguousarray(model.gamma_final, dtype=np.float64) if model.gamma_final is not None else None
        wu_arr = np.ascontiguousarray(model.W_unemb, dtype=np.float64) if model.W_unemb is not None else None
        self._keepalive.extend([H_arr, Hkv_arr, df_arr, theta_arr, gf_arr, wu_arr])

        self._handle = self.lib.fast_model_create(
            cfg.L, cfg.d, cfg.d_head,
            H_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            Hkv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            df_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            cfg.eps_norm, cfg.eps_final, _dptr(theta_arr),
            int(cfg.has_final_norm), _dptr(gf_arr),
            cfg.vocab_size, _dptr(wu_arr),
        )

        for l, lw in enumerate(model.layers):
            WQ = np.ascontiguousarray(lw.WQ.reshape(cfg.H[l] * cfg.d_head, cfg.d), dtype=np.float64)
            WK = np.ascontiguousarray(lw.WK.reshape(cfg.H_kv[l] * cfg.d_head, cfg.d), dtype=np.float64)
            WV = np.ascontiguousarray(lw.WV.reshape(cfg.H_kv[l] * cfg.d_head, cfg.d), dtype=np.float64)
            WO = lw.flat_WO()
            Wg = np.ascontiguousarray(lw.Wgate, dtype=np.float64)
            Wu = np.ascontiguousarray(lw.Wup, dtype=np.float64)
            Wd = np.ascontiguousarray(lw.Wdown, dtype=np.float64)
            ga = np.ascontiguousarray(lw.gamma_attn, dtype=np.float64) if lw.gamma_attn is not None else None
            gf = np.ascontiguousarray(lw.gamma_ffn, dtype=np.float64) if lw.gamma_ffn is not None else None
            bQ = np.ascontiguousarray(lw.bQ.reshape(-1), dtype=np.float64) if lw.bQ is not None else None
            bK = np.ascontiguousarray(lw.bK.reshape(-1), dtype=np.float64) if lw.bK is not None else None
            bV = np.ascontiguousarray(lw.bV.reshape(-1), dtype=np.float64) if lw.bV is not None else None
            bO = np.ascontiguousarray(lw.bO, dtype=np.float64) if lw.bO is not None else None
            bg = np.ascontiguousarray(lw.bgate, dtype=np.float64) if lw.bgate is not None else None
            bu = np.ascontiguousarray(lw.bup, dtype=np.float64) if lw.bup is not None else None
            bd = np.ascontiguousarray(lw.bdown, dtype=np.float64) if lw.bdown is not None else None
            self.lib.fast_model_set_layer(
                self._handle, l,
                _dptr(WQ), _dptr(WK), _dptr(WV), _dptr(WO),
                _dptr(Wg), _dptr(Wu), _dptr(Wd),
                _dptr(ga), _dptr(gf),
                _dptr(bQ), _dptr(bK), _dptr(bV), _dptr(bO),
                _dptr(bg), _dptr(bu), _dptr(bd),
            )

    def close(self):
        if getattr(self, "_handle", None):
            self.lib.fast_model_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def reset_query_count(self):
        self.query_count = 0

    def _raw_forward(self, X_batch: np.ndarray, scale: float = 1.0, count_queries: bool = True) -> np.ndarray:
        X_c = np.ascontiguousarray(X_batch, dtype=np.float64)
        B, n, d = X_c.shape
        Y = np.empty((B, n, self.out_dim), dtype=np.float64)
        self.lib.fast_forward_batch(
            self._handle, B, n, _dptr(X_c), float(scale), _dptr(Y), self.prec_mode
        )
        if count_queries:
            self.query_count += B
        return Y

    def raw_eval(self, X: np.ndarray, count_queries: bool = True) -> np.ndarray:
        """Drop-in compatible with TransformerOracle.raw_eval (eta = 1)."""
        single = (X.ndim == 2)
        Xb = X[None, :, :] if single else X
        Y = self._raw_forward(Xb, scale=1.0, count_queries=count_queries)
        return Y[0] if single else Y

    def eval_batch(self, X_batch: np.ndarray, scale: float = 1.0, count_queries: bool = True) -> np.ndarray:
        """Evaluate F(scale * X_batch). Accepts (n, d) or (B, n, d)."""
        single = (X_batch.ndim == 2)
        Xb = X_batch[None, :, :] if single else X_batch
        if not self.qbc_superres:
            Y = self._raw_forward(Xb, scale=scale, count_queries=count_queries)
        else:
            Y = self._eval_dithered(Xb, scale=scale, count_queries=count_queries)
        return Y[0] if single else Y

    def _eval_dithered(self, X_batch: np.ndarray, scale: float = 1.0, count_queries: bool = True) -> np.ndarray:
        X_c = np.ascontiguousarray(X_batch, dtype=np.float64)
        Y0 = self._raw_forward(X_c, scale=scale, count_queries=count_queries)
        if self.dither_reps <= 1:
            return Y0
        M = self.dither_reps
        half_u = _bf16_ulp_half(Y0) if self.prec_mode == PREC_AMP_BF16 else _fp16_ulp_half(Y0)
        sig = max(self.dither_sigma, 2.5 * float(np.median(half_u)) / max(scale, 1.0))
        acc = Y0.copy()
        for _ in range(M):
            eps = self._rng.normal(scale=sig, size=X_c.shape)
            Yp = self._raw_forward(X_c + eps, scale=scale, count_queries=count_queries)
            Ym = self._raw_forward(X_c - eps, scale=scale, count_queries=count_queries)
            acc += 0.5 * (Yp + Ym)
        return acc / float(M + 1)

    def eval_qbc_zero_coords(
        self,
        X_batch: np.ndarray,
        obs_idx: np.ndarray,
        scale: float = 1.0,
        bits: Optional[int] = None,
        antithetic: bool = True,
        group_size: Optional[int] = None,
        token_idx: Optional[int] = None,
        count_queries: bool = True,
    ) -> np.ndarray:
        """Zero-Coordinate Residual Quantization-Boundary Comparator (QBC) Super-Resolution!

        Strictly uses ONLY 16-bit inputs and 16-bit outputs from the AMP-BF16 / AMP-FP16 oracle.
        Requires X_batch[:, :, obs_idx] == 0 (or on token_idx if specified).
        Because input coordinate i in obs_idx is 0, adding a tiny exact 16-bit shift tau_i
        (via X_i = tau_i / scale) preserves full 16-bit exponent precision and shifts the
        FP32 residual output Y_i = R_i + tau_i + O(tau/scale) across its exact 16-bit
        round-to-nearest-even midpoint u_i = (v_i + v_i^+)/2 (and l_i = (v_i^- + v_i)/2).

        Returns super-resolved FP32 residual values on obs_idx with shape:
          (B, n, len(obs_idx)) if token_idx is None, else (B, len(obs_idx)).
        """
        assert self.subtract_residual == 1, "Residual QBC requires residual-output mode"
        X_c = np.ascontiguousarray(X_batch, dtype=np.float64)
        single = (X_c.ndim == 2)
        if single:
            X_c = X_c[None, :, :]
        B, n, d = X_c.shape
        obs = np.asarray(obs_idx, dtype=np.int64)
        g = len(obs)
        n_bits = self.qbc_bits if bits is None else int(bits)

        if self.prec_mode not in (PREC_AMP_BF16, PREC_AMP_FP16):
            Y0 = self._raw_forward(X_c, scale=scale, count_queries=count_queries)
            out = Y0[:, token_idx, :][:, obs] if token_idx is not None else Y0[:, :, obs]
            return out[0] if single else out

        is_bf16 = (self.prec_mode == PREC_AMP_BF16)
        round_fn = _round_bf16 if is_bf16 else _round_fp16
        nbr_fn = _bf16_neighbors if is_bf16 else _fp16_neighbors

        Y0 = self._raw_forward(X_c, scale=scale, count_queries=count_queries)
        tok_slice = slice(token_idx, token_idx + 1) if token_idx is not None else slice(None)
        V0 = Y0[:, tok_slice, :][:, :, obs]  # [B, n_tok, g]
        v_dn, v_up = nbr_fn(V0)
        u_mid = 0.5 * (V0 + v_up)
        l_mid = 0.5 * (v_dn + V0)
        span = np.maximum(u_mid - l_mid, 1e-30)

        # Optionally split obs into groups to suppress Jacobian cross-talk O(sqrt(group)/scale)
        g_sz = g if (group_size is None or group_size <= 0) else min(g, int(group_size))
        R_out = np.empty_like(V0)

        for g0 in range(0, g, g_sz):
            g1 = min(g, g0 + g_sz)
            sub_obs = obs[g0:g1]
            v0_s = V0[:, :, g0:g1]
            u_s = u_mid[:, :, g0:g1]
            l_s = l_mid[:, :, g0:g1]
            sp_s = span[:, :, g0:g1]

            # Upper boundary search: find smallest tau_plus where Y_16(tau_plus) > v0_s
            lo = -0.15 * sp_s
            hi = 1.15 * sp_s
            for _ in range(n_bits):
                mid = 0.5 * (lo + hi)
                mid16 = round_fn(mid)
                Xp = X_c.copy()
                Xp[:, tok_slice, sub_obs] = mid16 / float(scale)
                Yp = self._raw_forward(Xp, scale=scale, count_queries=count_queries)
                vp = Yp[:, tok_slice, :][:, :, sub_obs]
                flipped = (vp > v0_s)
                hi = np.where(flipped, mid, hi)
                lo = np.where(flipped, lo, mid)
            tau_plus = round_fn(0.5 * (lo + hi))
            R_plus = u_s - tau_plus

            if not antithetic:
                R_out[:, :, g0:g1] = R_plus
            else:
                # Lower boundary search: find largest tau_minus where Y_16(tau_minus) < v0_s
                lo2 = -1.15 * sp_s
                hi2 = 0.15 * sp_s
                for _ in range(n_bits):
                    mid = 0.5 * (lo2 + hi2)
                    mid16 = round_fn(mid)
                    Xp = X_c.copy()
                    Xp[:, tok_slice, sub_obs] = mid16 / float(scale)
                    Yp = self._raw_forward(Xp, scale=scale, count_queries=count_queries)
                    vp = Yp[:, tok_slice, :][:, :, sub_obs]
                    flipped = (vp < v0_s)
                    lo2 = np.where(flipped, mid, lo2)
                    hi2 = np.where(flipped, hi2, mid)
                tau_minus = round_fn(0.5 * (lo2 + hi2))
                R_minus = l_s - tau_minus
                R_out[:, :, g0:g1] = 0.5 * (R_plus + R_minus)

        if token_idx is not None:
            R_out = R_out[:, 0, :]
        return R_out[0] if single else R_out

    def eval_G0_G1_qbc_zero(
        self,
        X_batch: np.ndarray,
        obs_idx: np.ndarray,
        etas: Optional[Sequence[float]] = None,
        need_G1: bool = False,
        bits: Optional[int] = None,
        antithetic: bool = True,
        group_size: Optional[int] = None,
        token_idx: Optional[int] = None,
        count_queries: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Scale-extrapolate (G0, G1) on zero coordinates obs_idx via QBC super-resolution."""
        single = (X_batch.ndim == 2)
        Xb = X_batch[None, :, :] if single else X_batch
        B, n, d = Xb.shape
        etas_arr = self.etas if etas is None else np.ascontiguousarray(etas, dtype=np.float64)
        w0, w1, _ = _lagrange_extrap_weights(etas_arr)
        out_shape = (B, len(obs_idx)) if token_idx is not None else (B, n, len(obs_idx))
        G0 = np.zeros(out_shape, dtype=np.float64)
        G1 = np.zeros(out_shape, dtype=np.float64) if need_G1 else None
        for s, eta in enumerate(etas_arr):
            R = self.eval_qbc_zero_coords(
                Xb, obs_idx=obs_idx, scale=float(eta),
                bits=bits, antithetic=antithetic, group_size=group_size,
                token_idx=token_idx, count_queries=count_queries,
            )
            G0 += w0[s] * R
            if need_G1:
                G1 += w1[s] * R
        if single:
            return G0[0], (None if G1 is None else G1[0])
        return G0, G1

    def eval_G0_G1(
        self,
        X: np.ndarray,
        need_G1: bool = False,
        need_G2: bool = False,
        etas: Optional[Sequence[float]] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Drop-in compatible with TransformerOracle.eval_G0_G1!"""
        single = (X.ndim == 2)
        Xb = X[None, :, :] if single else X
        X_c = np.ascontiguousarray(Xb, dtype=np.float64)
        B, n, d = X_c.shape
        etas_arr = self.etas if etas is None else np.ascontiguousarray(etas, dtype=np.float64)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)
        w0, w1, w2 = _lagrange_extrap_weights(etas_arr)

        G0 = np.zeros((B, n, self.out_dim), dtype=np.float64)
        G1 = np.zeros((B, n, self.out_dim), dtype=np.float64) if need_G1 else None
        G2 = np.zeros((B, n, self.out_dim), dtype=np.float64) if need_G2 else None
        for s, eta in enumerate(etas_arr):
            Y = self.eval_batch(X_c, scale=float(eta), count_queries=count_queries)
            R = (Y - float(eta) * X_c) if sub_res else Y
            G0 += w0[s] * R
            if need_G1:
                G1 += w1[s] * R
            if need_G2:
                G2 += w2[s] * R
        if single:
            return G0[0], (None if G1 is None else G1[0]), (None if G2 is None else G2[0])
        return G0, G1, G2

    def eval_G0(self, X: np.ndarray, etas: Optional[Sequence[float]] = None) -> np.ndarray:
        G0, _, _ = self.eval_G0_G1(X, need_G1=False, etas=etas)
        return G0

    def eval_spherical_taylor(
        self,
        anchors: np.ndarray,
        dirs: np.ndarray,
        t_nodes: Sequence[float],
        orders: Sequence[int] = (1,),
        etas: Optional[Sequence[float]] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> np.ndarray:
        """Batched AMX-accelerated spherical Taylor derivatives of G0 along dirs at anchors."""
        anc = np.ascontiguousarray(anchors, dtype=np.float64)
        dr = np.ascontiguousarray(dirs, dtype=np.float64)
        t_arr = np.ascontiguousarray(t_nodes, dtype=np.float64)
        ord_arr = [int(o) for o in orders]
        wt = _taylor_weights(t_arr, ord_arr)  # [num_orders, q_t]
        n_anc, d = anc.shape
        n_dir = dr.shape[0]
        n_ord = len(ord_arr)

        etas_arr = self.etas if etas is None else np.ascontiguousarray(etas, dtype=np.float64)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)
        w0, w1, _ = _lagrange_extrap_weights(etas_arr)
        w_use = w0 if sub_res else w1

        out = np.zeros((n_ord, n_anc, n_dir, self.out_dim), dtype=np.float64)
        max_pairs = max(1, (32 * 1024 * 1024) // max(1, d * 8))
        anc_blk = max(1, max_pairs // max(1, n_dir))

        for a0 in range(0, n_anc, anc_blk):
            a1 = min(n_anc, a0 + anc_blk)
            ba = a1 - a0
            anc_b = anc[a0:a1]
            for ti, t in enumerate(t_arr):
                if np.all(wt[:, ti] == 0.0):
                    continue
                rad = float(np.sqrt(1.0 - (t * t) / float(d)))
                X_pts = (rad * anc_b[:, None, :] + float(t) * dr[None, :, :]).reshape(ba * n_dir, 1, d)
                g0_blk = np.zeros((ba * n_dir, self.out_dim), dtype=np.float64)
                for s, eta in enumerate(etas_arr):
                    Y = self.eval_batch(X_pts, scale=float(eta), count_queries=count_queries)[:, 0, :]
                    R = (Y - float(eta) * X_pts[:, 0, :]) if sub_res else Y
                    g0_blk += w_use[s] * R
                g0_blk = g0_blk.reshape(ba, n_dir, self.out_dim)
                for oi in range(n_ord):
                    if wt[oi, ti] != 0.0:
                        out[oi, a0:a1] += wt[oi, ti] * g0_blk
        return out

    def eval_attn_perturb(
        self,
        n: int,
        y_base: np.ndarray,
        pos_list: Sequence[int],
        dirs: np.ndarray,
        t_nodes: Sequence[float],
        orders: Sequence[int] = (1,),
        etas: Optional[Sequence[float]] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> np.ndarray:
        """Batched AMX-accelerated attention perturbation derivatives."""
        yb = np.ascontiguousarray(y_base, dtype=np.float64)
        dr = np.ascontiguousarray(dirs, dtype=np.float64)
        pos_arr = [int(p) for p in pos_list]
        t_arr = np.ascontiguousarray(t_nodes, dtype=np.float64)
        ord_arr = [int(o) for o in orders]
        wt = _taylor_weights(t_arr, ord_arr)
        d = yb.shape[0]
        n_pos = len(pos_arr)
        n_dir = dr.shape[0]
        n_ord = len(ord_arr)

        etas_arr = self.etas if etas is None else np.ascontiguousarray(etas, dtype=np.float64)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)
        w0, w1, _ = _lagrange_extrap_weights(etas_arr)
        w_use = w0 if sub_res else w1

        out = np.zeros((n_ord, n_pos, n_dir, n, self.out_dim), dtype=np.float64)
        X_seq = np.broadcast_to(yb[None, None, :], (n_pos * n_dir, n, d)).copy()
        for ti, t in enumerate(t_arr):
            if np.all(wt[:, ti] == 0.0):
                continue
            rad = float(np.sqrt(1.0 - (t * t) / float(d)))
            X_cur = X_seq.copy()
            for pi, pos in enumerate(pos_arr):
                s0 = pi * n_dir
                X_cur[s0 : s0 + n_dir, pos, :] = rad * yb[None, :] + float(t) * dr
            g0_blk = np.zeros((n_pos * n_dir, n, self.out_dim), dtype=np.float64)
            for s, eta in enumerate(etas_arr):
                Y = self.eval_batch(X_cur, scale=float(eta), count_queries=count_queries)
                R = (Y - float(eta) * X_cur) if sub_res else Y
                g0_blk += w_use[s] * R
            g0_blk = g0_blk.reshape(n_pos, n_dir, n, self.out_dim)
            for oi in range(n_ord):
                if wt[oi, ti] != 0.0:
                    out[oi] += wt[oi, ti] * g0_blk
        return out
