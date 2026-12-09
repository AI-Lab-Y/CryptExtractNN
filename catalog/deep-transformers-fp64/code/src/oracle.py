"""High-precision multi-threaded ctypes wrapper for the C Transformer oracle engine."""

from __future__ import annotations

import ctypes
import os
import resource
import sys
import threading
from typing import Optional, Sequence, Tuple
import numpy as np

from .model import TransformerModelPy

_LIB_EXT = "dylib" if sys.platform == "darwin" else "so"
_LIB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "csrc",
    f"libtransformer_oracle.{_LIB_EXT}",
)

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int_p = ctypes.POINTER(ctypes.c_int)
_c_void_p = ctypes.c_void_p


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(_LIB_PATH)
    lib.model_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _c_int_p, _c_int_p, _c_int_p,
        ctypes.c_double, ctypes.c_double,
        _c_double_p,
        ctypes.c_int, _c_double_p,
        ctypes.c_int, _c_double_p,
    ]
    lib.model_create.restype = _c_void_p

    lib.model_set_layer.argtypes = [
        _c_void_p, ctypes.c_int,
        _c_double_p, _c_double_p, _c_double_p, _c_double_p,
        _c_double_p, _c_double_p, _c_double_p,
        _c_double_p, _c_double_p,
        _c_double_p, _c_double_p, _c_double_p, _c_double_p,
        _c_double_p, _c_double_p, _c_double_p,
    ]
    lib.model_set_layer.restype = None

    lib.model_set_activation.argtypes = [_c_void_p, ctypes.c_int]
    lib.model_set_activation.restype = None

    lib.model_free.argtypes = [_c_void_p]
    lib.model_free.restype = None

    lib.eval_raw_batch.argtypes = [
        _c_void_p, ctypes.c_int, ctypes.c_int,
        _c_double_p, _c_double_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.eval_raw_batch.restype = None

    lib.eval_scale_extrap_batch.argtypes = [
        _c_void_p, ctypes.c_int, ctypes.c_int, _c_double_p,
        ctypes.c_int, _c_double_p, ctypes.c_int,
        _c_double_p, _c_double_p, _c_double_p,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.eval_scale_extrap_batch.restype = None

    lib.eval_spherical_taylor_batch.argtypes = [
        _c_void_p, ctypes.c_int, ctypes.c_int,
        _c_double_p, _c_double_p,
        ctypes.c_int, _c_double_p, ctypes.c_int,
        ctypes.c_int, _c_double_p, ctypes.c_int, _c_int_p,
        _c_double_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.eval_spherical_taylor_batch.restype = None

    lib.eval_attn_perturb_batch.argtypes = [
        _c_void_p, ctypes.c_int, _c_double_p,
        ctypes.c_int, _c_int_p, ctypes.c_int, _c_double_p,
        ctypes.c_int, _c_double_p, ctypes.c_int,
        ctypes.c_int, _c_double_p, ctypes.c_int, _c_int_p,
        _c_double_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.eval_attn_perturb_batch.restype = None
    return lib


_LIB = _load_lib()


def _as_ptr(arr: Optional[np.ndarray]) -> _c_double_p:
    if arr is None:
        return ctypes.cast(0, _c_double_p)
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr.ctypes.data_as(_c_double_p)


def peak_rss_mb() -> float:
    """Return peak resident set size in MiB (macOS reports bytes; Linux reports KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru / 1024.0)


def paper_scales(q_scale: int = 6, eta_min: float = 1e4, eta_max: float = 1e6) -> np.ndarray:
    """Geometric scales used for binary128 / dd106 extrapolation."""
    return np.geomspace(eta_min, eta_max, q_scale, dtype=np.float64)


def chebyshev_scales(q_scale: int = 6, eta_min: float = 150.0, eta_max: float = 1500.0) -> np.ndarray:
    """Minimax Chebyshev-shifted nodes in u = 1/eta on [1/eta_max, 1/eta_min] (Opt 4A)."""
    u_min = 1.0 / eta_max
    u_max = 1.0 / eta_min
    k = np.arange(q_scale, dtype=np.float64)
    # Chebyshev nodes of the first kind mapped to [u_min, u_max]
    t = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * q_scale))
    u = 0.5 * (u_min + u_max) + 0.5 * (u_max - u_min) * t
    return 1.0 / u


def uniform_symmetric_nodes(q_t: int, tau: float) -> np.ndarray:
    """Symmetric uniform nodes {-m*tau, ..., -tau, +tau, ..., +m*tau} (q_t even)."""
    assert q_t % 2 == 0 and q_t >= 2
    half = q_t // 2
    pos = np.arange(1, half + 1, dtype=np.float64) * tau
    return np.concatenate([-pos[::-1], pos])


def chebyshev_symmetric_nodes(q_t: int, radius: float) -> np.ndarray:
    """Symmetric Chebyshev nodes on [-radius, +radius] avoiding t=0 (q_t even) (Opt 4B)."""
    assert q_t % 2 == 0 and q_t >= 2
    k = np.arange(q_t, dtype=np.float64)
    return radius * np.cos((2.0 * k + 1.0) * np.pi / (2.0 * q_t))


class TransformerOracle:
    """Black-box query oracle around a target TransformerModelPy with exact query accounting.

    prec_mode:
        0 -> IEEE binary64
        1 -> Double-double (~106-bit, ~32 digits, fast hardware FMA)
        2 -> Exact IEEE binary128 via MPFR (113-bit, ~34 digits)
    """

    def __init__(
        self,
        model: TransformerModelPy,
        prec_mode: int = 1,
        etas: Optional[np.ndarray] = None,
        num_threads: int = 12,
        chunk_size: int = 2048,
    ):
        self.model = model
        self.config = model.config
        self.prec_mode = int(prec_mode)
        self.num_threads = int(num_threads)
        self.chunk_size = int(chunk_size)
        self.query_count: int = 0
        self.token_count: int = 0
        self.max_seq_len_queried: int = 0
        self.eta_schedules_used: list[tuple[float, float, int]] = []
        self.out_dim = (
            self.config.vocab_size
            if (self.config.vocab_size > 0 and model.W_unemb is not None)
            else self.config.d
        )
        self.subtract_residual = 0 if (self.config.has_final_norm or self.config.vocab_size > 0) else 1

        if etas is None:
            scale_L = max(1.0, self.config.L / 8.0)
            if prec_mode == 0:
                self.etas = chebyshev_scales(
                    q_scale=6,
                    eta_min=200.0 * scale_L,
                    eta_max=1600.0 * scale_L,
                )
            else:
                self.etas = chebyshev_scales(
                    q_scale=6,
                    eta_min=2e4 * scale_L,
                    eta_max=2e5 * scale_L,
                )
        else:
            et_arr = np.ascontiguousarray(etas, dtype=np.float64)
            if et_arr.ndim != 1 or et_arr.size == 0:
                raise ValueError(f"etas must be a non-empty 1D array, got shape {et_arr.shape}")
            self.etas = et_arr

        self._lock = threading.RLock()
        self._handle = self._build_c_model(model)

    def _validate_etas(self, etas: Optional[np.ndarray]) -> np.ndarray:
        et = self.etas if etas is None else np.ascontiguousarray(etas, dtype=np.float64)
        if et.ndim != 1 or et.size == 0 or not np.all(np.isfinite(et)):
            raise ValueError(f"etas must be a finite non-empty 1D array, got shape {et.shape}")
        return et

    def _record_etas(self, et: np.ndarray) -> None:
        key = tuple(round(float(v), 12) for v in et.ravel())
        if key not in self.eta_schedules_used:
            self.eta_schedules_used.append(key)

    def _check_alive(self) -> None:
        if not getattr(self, "_handle", None):
            raise RuntimeError("TransformerOracle handle has been closed.")

    def _build_c_model(self, model: TransformerModelPy) -> _c_void_p:
        cfg = model.config
        act_name = str(getattr(cfg, "activation", "silu")).lower()
        if act_name == "silu":
            act_mode = 0
        elif act_name == "gelu":
            act_mode = 1
        else:
            raise ValueError(f"Unsupported activation {cfg.activation!r}; expected 'silu' or 'gelu'")
        H_arr = np.ascontiguousarray(cfg.H, dtype=np.int32)
        Hkv_arr = np.ascontiguousarray(cfg.H_kv, dtype=np.int32)
        dffn_arr = np.ascontiguousarray(cfg.d_ffn, dtype=np.int32)
        theta_arr = np.ascontiguousarray(cfg.rope_theta, dtype=np.float64)
        gf_arr = None if model.gamma_final is None else np.ascontiguousarray(model.gamma_final, dtype=np.float64)
        wu_arr = None if model.W_unemb is None else np.ascontiguousarray(model.W_unemb, dtype=np.float64)

        handle = _LIB.model_create(
            cfg.L, cfg.d, cfg.d_head,
            H_arr.ctypes.data_as(_c_int_p),
            Hkv_arr.ctypes.data_as(_c_int_p),
            dffn_arr.ctypes.data_as(_c_int_p),
            float(cfg.eps_norm), float(cfg.eps_final),
            _as_ptr(theta_arr),
            1 if cfg.has_final_norm else 0,
            _as_ptr(gf_arr),
            int(cfg.vocab_size),
            _as_ptr(wu_arr),
        )
        _LIB.model_set_activation(handle, act_mode)
        for l, lw in enumerate(model.layers):
            WQ = np.ascontiguousarray(lw.WQ, dtype=np.float64)
            WK = np.ascontiguousarray(lw.WK, dtype=np.float64)
            WV = np.ascontiguousarray(lw.WV, dtype=np.float64)
            WO = lw.flat_WO()
            Wgate = np.ascontiguousarray(lw.Wgate, dtype=np.float64)
            Wup = np.ascontiguousarray(lw.Wup, dtype=np.float64)
            Wdown = np.ascontiguousarray(lw.Wdown, dtype=np.float64)
            ga = None if lw.gamma_attn is None else np.ascontiguousarray(lw.gamma_attn, dtype=np.float64)
            gf = None if lw.gamma_ffn is None else np.ascontiguousarray(lw.gamma_ffn, dtype=np.float64)
            bQ = None if lw.bQ is None else np.ascontiguousarray(lw.bQ, dtype=np.float64)
            bK = None if lw.bK is None else np.ascontiguousarray(lw.bK, dtype=np.float64)
            bV = None if lw.bV is None else np.ascontiguousarray(lw.bV, dtype=np.float64)
            bO = None if lw.bO is None else np.ascontiguousarray(lw.bO, dtype=np.float64)
            bg = None if lw.bgate is None else np.ascontiguousarray(lw.bgate, dtype=np.float64)
            bu = None if lw.bup is None else np.ascontiguousarray(lw.bup, dtype=np.float64)
            bd = None if lw.bdown is None else np.ascontiguousarray(lw.bdown, dtype=np.float64)
            _LIB.model_set_layer(
                handle, l,
                _as_ptr(WQ), _as_ptr(WK), _as_ptr(WV), _as_ptr(WO),
                _as_ptr(Wgate), _as_ptr(Wup), _as_ptr(Wdown),
                _as_ptr(ga), _as_ptr(gf),
                _as_ptr(bQ), _as_ptr(bK), _as_ptr(bV), _as_ptr(bO),
                _as_ptr(bg), _as_ptr(bu), _as_ptr(bd),
            )
        return handle

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                if getattr(self, "_handle", None):
                    _LIB.model_free(self._handle)
                    self._handle = None
        elif getattr(self, "_handle", None):
            _LIB.model_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def reset_query_count(self) -> None:
        self.query_count = 0
        self.token_count = 0
        self.max_seq_len_queried = 0
        self.eta_schedules_used = []

    def raw_eval(self, X: np.ndarray, count_queries: bool = True) -> np.ndarray:
        """Evaluate F_n(X) directly (eta = 1). X shape (n, d) or (B, n, d)."""
        self._check_alive()
        single = (X.ndim == 2)
        if X.ndim not in (2, 3):
            raise ValueError(f"Expected X with ndim 2 or 3, got shape {X.shape}")
        Xb = X[None, :, :] if single else X
        Xb = np.ascontiguousarray(Xb, dtype=np.float64)
        B, n, d = Xb.shape
        if d != self.config.d or n <= 0 or B <= 0:
            raise ValueError(f"Invalid X shape {Xb.shape} for model d={self.config.d}")
        Y = np.empty((B, n, self.out_dim), dtype=np.float64)
        with self._lock:
            self._check_alive()
            for s in range(0, B, self.chunk_size):
                e = min(B, s + self.chunk_size)
                _LIB.eval_raw_batch(
                    self._handle, e - s, n,
                    _as_ptr(Xb[s:e]), _as_ptr(Y[s:e]),
                    self.prec_mode, self.num_threads,
                )
        if count_queries:
            self.query_count += B
            self.token_count += B * n
            if n > self.max_seq_len_queried:
                self.max_seq_len_queried = int(n)
        return Y[0] if single else Y

    def eval_G0_G1(
        self,
        X: np.ndarray,
        need_G1: bool = False,
        need_G2: bool = False,
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate scale-extrapolated coefficients (G0, G1, G2).
        X shape (n, d) or (B, n, d).
        """
        self._check_alive()
        single = (X.ndim == 2)
        if X.ndim not in (2, 3):
            raise ValueError(f"Expected X with ndim 2 or 3, got shape {X.shape}")
        Xb = X[None, :, :] if single else X
        Xb = np.ascontiguousarray(Xb, dtype=np.float64)
        B, n, d = Xb.shape
        if d != self.config.d or n <= 0 or B <= 0:
            raise ValueError(f"Invalid X shape {Xb.shape} for model d={self.config.d}")
        et = self._validate_etas(etas)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)
        if sub_res and self.out_dim != self.config.d:
            raise ValueError(f"subtract_residual=1 invalid when out_dim={self.out_dim} != d={self.config.d}")

        G0 = np.empty((B, n, self.out_dim), dtype=np.float64)
        G1 = np.empty((B, n, self.out_dim), dtype=np.float64) if need_G1 else None
        G2 = np.empty((B, n, self.out_dim), dtype=np.float64) if need_G2 else None

        with self._lock:
            self._check_alive()
            for s in range(0, B, self.chunk_size):
                e = min(B, s + self.chunk_size)
                _LIB.eval_scale_extrap_batch(
                    self._handle, e - s, n, _as_ptr(Xb[s:e]),
                    len(et), _as_ptr(et), sub_res,
                    _as_ptr(G0[s:e]),
                    _as_ptr(G1[s:e]) if G1 is not None else ctypes.cast(0, _c_double_p),
                    _as_ptr(G2[s:e]) if G2 is not None else ctypes.cast(0, _c_double_p),
                    self.prec_mode, self.num_threads,
                )
        if count_queries:
            q = B * len(et)
            self.query_count += q
            self.token_count += q * n
            if n > self.max_seq_len_queried:
                self.max_seq_len_queried = int(n)
            self._record_etas(et)
        if single:
            return G0[0], (None if G1 is None else G1[0]), (None if G2 is None else G2[0])
        return G0, G1, G2

    def eval_G0(self, X: np.ndarray, etas: Optional[np.ndarray] = None) -> np.ndarray:
        G0, _, _ = self.eval_G0_G1(X, need_G1=False, etas=etas)
        return G0

    def eval_spherical_taylor(
        self,
        anchors: np.ndarray,
        dirs: np.ndarray,
        t_nodes: np.ndarray,
        orders: Sequence[int] = (3,),
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> np.ndarray:
        """Compute spherical Taylor coefficients [num_orders, n_anc, n_dir, out_dim]."""
        self._check_alive()
        anc = np.ascontiguousarray(anchors, dtype=np.float64)
        dz = np.ascontiguousarray(dirs, dtype=np.float64)
        tn = np.ascontiguousarray(t_nodes, dtype=np.float64)
        ord_arr = np.ascontiguousarray(orders, dtype=np.int32)
        if anc.ndim != 2 or anc.shape[1] != self.config.d or dz.ndim != 2 or dz.shape[1] != self.config.d:
            raise ValueError(f"Invalid anchors/dirs shapes {anc.shape}, {dz.shape} for d={self.config.d}")
        et = self._validate_etas(etas)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)
        if sub_res and self.out_dim != self.config.d:
            raise ValueError(f"subtract_residual=1 invalid when out_dim={self.out_dim} != d={self.config.d}")

        n_anc, n_dir = anc.shape[0], dz.shape[0]
        n_ord = len(ord_arr)
        out = np.empty((n_ord, n_anc, n_dir, self.out_dim), dtype=np.float64)

        # Chunk over anchors to keep intermediate batch buffers moderate while saturating threads
        pair_budget = max(self.chunk_size, 16384 if self.prec_mode == 0 else self.chunk_size)
        anc_chunk = max(1, pair_budget // max(1, n_dir))
        with self._lock:
            self._check_alive()
            for s in range(0, n_anc, anc_chunk):
                e = min(n_anc, s + anc_chunk)
                sub_out = np.empty((n_ord, e - s, n_dir, self.out_dim), dtype=np.float64)
                _LIB.eval_spherical_taylor_batch(
                    self._handle, e - s, n_dir,
                    _as_ptr(anc[s:e]), _as_ptr(dz),
                    len(et), _as_ptr(et), sub_res,
                    len(tn), _as_ptr(tn), n_ord, ord_arr.ctypes.data_as(_c_int_p),
                    _as_ptr(sub_out), self.prec_mode, self.num_threads,
                )
                out[:, s:e, :, :] = sub_out

        if count_queries:
            q = n_anc * n_dir * len(tn) * len(et)
            self.query_count += q
            self.token_count += q
            if 1 > self.max_seq_len_queried:
                self.max_seq_len_queried = 1
            self._record_etas(et)
        return out

    def eval_attn_perturb(
        self,
        n: int,
        y_base: np.ndarray,
        pos_list: Sequence[int],
        dirs: np.ndarray,
        t_nodes: np.ndarray,
        orders: Sequence[int] = (1,),
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> np.ndarray:
        """Compute attention spherical perturbation Taylor coefficients.
        Returns shape [num_orders, n_pos, n_dir, n, out_dim].
        """
        self._check_alive()
        yb = np.ascontiguousarray(y_base, dtype=np.float64)
        pl = np.ascontiguousarray(pos_list, dtype=np.int32)
        dz = np.ascontiguousarray(dirs, dtype=np.float64)
        tn = np.ascontiguousarray(t_nodes, dtype=np.float64)
        ord_arr = np.ascontiguousarray(orders, dtype=np.int32)
        if yb.ndim != 1 or yb.shape[0] != self.config.d or dz.ndim != 2 or dz.shape[1] != self.config.d:
            raise ValueError(f"Invalid y_base/dirs shapes {yb.shape}, {dz.shape} for d={self.config.d}")
        if n <= 0 or len(pl) == 0 or int(np.min(pl)) < 0 or int(np.max(pl)) >= int(n):
            raise ValueError(f"Invalid pos_list {pl.tolist()} for sequence length n={n}")
        et = self._validate_etas(etas)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)
        if sub_res and self.out_dim != self.config.d:
            raise ValueError(f"subtract_residual=1 invalid when out_dim={self.out_dim} != d={self.config.d}")

        n_pos, n_dir, n_ord = len(pl), dz.shape[0], len(ord_arr)
        out = np.empty((n_ord, n_pos, n_dir, n, self.out_dim), dtype=np.float64)
        with self._lock:
            self._check_alive()
            _LIB.eval_attn_perturb_batch(
                self._handle, int(n), _as_ptr(yb),
                n_pos, pl.ctypes.data_as(_c_int_p), n_dir, _as_ptr(dz),
                len(et), _as_ptr(et), sub_res,
                len(tn), _as_ptr(tn), n_ord, ord_arr.ctypes.data_as(_c_int_p),
                _as_ptr(out), self.prec_mode, self.num_threads,
            )
        if count_queries:
            q = n_pos * n_dir * len(tn) * len(et)
            self.query_count += q
            self.token_count += q * int(n)
            if int(n) > self.max_seq_len_queried:
                self.max_seq_len_queried = int(n)
            self._record_etas(et)
        return out


class BlindedOracleProxy:
    """Strictly black-box architectural proxy wrapping a TransformerOracle.

    Uses closure-only delegation (NO `_oracle`, NO `.model`, NO `_handle` attributes),
    returns fresh defensive copies of `config` and `etas`, forbids `reset_query_count`,
    and unconditionally forces `count_queries=True` on every query method so solvers
    cannot access target weights or suppress/reset query accounting.
    """

    __slots__ = (
        "_get_meta",
        "_raw_eval_fn",
        "_eval_g0_g1_fn",
        "_eval_g0_fn",
        "_eval_st_fn",
        "_eval_ap_fn",
    )

    def __init__(self, oracle: TransformerOracle):
        from copy import deepcopy

        cfg_template = deepcopy(oracle.config)
        etas_ro = oracle.etas.copy()
        etas_ro.setflags(write=False)

        def _get_meta(key: str):
            if key == "config":
                return deepcopy(cfg_template)
            if key == "etas":
                return etas_ro.copy()
            if key == "prec_mode":
                return int(oracle.prec_mode)
            if key == "out_dim":
                return int(oracle.out_dim)
            if key == "subtract_residual":
                return int(oracle.subtract_residual)
            if key == "num_threads":
                return int(oracle.num_threads)
            if key == "chunk_size":
                return int(oracle.chunk_size)
            if key == "query_count":
                return int(oracle.query_count)
            if key == "token_count":
                return int(oracle.token_count)
            if key == "max_seq_len_queried":
                return int(oracle.max_seq_len_queried)
            if key == "eta_schedules_used":
                return list(oracle.eta_schedules_used)
            raise KeyError(key)

        def _raw_eval(X: np.ndarray) -> np.ndarray:
            return oracle.raw_eval(X, count_queries=True)

        def _eval_g0_g1(
            X: np.ndarray,
            need_G1: bool = False,
            need_G2: bool = False,
            etas: Optional[np.ndarray] = None,
            subtract_residual: Optional[int] = None,
        ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
            return oracle.eval_G0_G1(
                X,
                need_G1=need_G1,
                need_G2=need_G2,
                etas=etas,
                subtract_residual=subtract_residual,
                count_queries=True,
            )

        def _eval_g0(X: np.ndarray, etas: Optional[np.ndarray] = None) -> np.ndarray:
            return oracle.eval_G0(X, etas=etas)

        def _eval_st(
            anchors: np.ndarray,
            dirs: np.ndarray,
            t_nodes: np.ndarray,
            orders: Sequence[int] = (3,),
            etas: Optional[np.ndarray] = None,
            subtract_residual: Optional[int] = None,
        ) -> np.ndarray:
            return oracle.eval_spherical_taylor(
                anchors,
                dirs,
                t_nodes,
                orders=orders,
                etas=etas,
                subtract_residual=subtract_residual,
                count_queries=True,
            )

        def _eval_ap(
            n: int,
            y_base: np.ndarray,
            pos_list: Sequence[int],
            dirs: np.ndarray,
            t_nodes: np.ndarray,
            orders: Sequence[int] = (1,),
            etas: Optional[np.ndarray] = None,
            subtract_residual: Optional[int] = None,
        ) -> np.ndarray:
            return oracle.eval_attn_perturb(
                n,
                y_base,
                pos_list,
                dirs,
                t_nodes,
                orders=orders,
                etas=etas,
                subtract_residual=subtract_residual,
                count_queries=True,
            )

        self._get_meta = _get_meta
        self._raw_eval_fn = _raw_eval
        self._eval_g0_g1_fn = _eval_g0_g1
        self._eval_g0_fn = _eval_g0
        self._eval_st_fn = _eval_st
        self._eval_ap_fn = _eval_ap

    @property
    def config(self):
        return self._get_meta("config")

    @property
    def prec_mode(self) -> int:
        return self._get_meta("prec_mode")

    @property
    def out_dim(self) -> int:
        return self._get_meta("out_dim")

    @property
    def subtract_residual(self) -> int:
        return self._get_meta("subtract_residual")

    @property
    def etas(self) -> np.ndarray:
        return self._get_meta("etas")

    @property
    def num_threads(self) -> int:
        return self._get_meta("num_threads")

    @property
    def chunk_size(self) -> int:
        return self._get_meta("chunk_size")

    @property
    def query_count(self) -> int:
        return self._get_meta("query_count")

    @property
    def token_count(self) -> int:
        return self._get_meta("token_count")

    @property
    def max_seq_len_queried(self) -> int:
        return self._get_meta("max_seq_len_queried")

    @property
    def eta_schedules_used(self) -> list[tuple[float, ...]]:
        return self._get_meta("eta_schedules_used")

    def raw_eval(self, X: np.ndarray) -> np.ndarray:
        return self._raw_eval_fn(X)

    def eval_G0_G1(
        self,
        X: np.ndarray,
        need_G1: bool = False,
        need_G2: bool = False,
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        return self._eval_g0_g1_fn(
            X, need_G1=need_G1, need_G2=need_G2, etas=etas, subtract_residual=subtract_residual
        )

    def eval_G0(self, X: np.ndarray, etas: Optional[np.ndarray] = None) -> np.ndarray:
        return self._eval_g0_fn(X, etas=etas)

    def eval_spherical_taylor(
        self,
        anchors: np.ndarray,
        dirs: np.ndarray,
        t_nodes: np.ndarray,
        orders: Sequence[int] = (3,),
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
    ) -> np.ndarray:
        return self._eval_st_fn(
            anchors, dirs, t_nodes, orders=orders, etas=etas, subtract_residual=subtract_residual
        )

    def eval_attn_perturb(
        self,
        n: int,
        y_base: np.ndarray,
        pos_list: Sequence[int],
        dirs: np.ndarray,
        t_nodes: np.ndarray,
        orders: Sequence[int] = (1,),
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
    ) -> np.ndarray:
        return self._eval_ap_fn(
            n, y_base, pos_list, dirs, t_nodes, orders=orders, etas=etas, subtract_residual=subtract_residual
        )
