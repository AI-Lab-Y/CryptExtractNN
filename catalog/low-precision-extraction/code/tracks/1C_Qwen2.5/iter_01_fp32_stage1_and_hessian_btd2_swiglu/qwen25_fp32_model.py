"""
Self-contained Strict IEEE-754 FP32/FP64 Audited Qwen2.5 (1C) Reference Model & Zero-Leakage Oracle.
(Frozen inside iter_01_fp32_stage1_and_hessian_btd2_swiglu/ for standalone verification.)
"""
from __future__ import annotations

import os
import resource
import sys
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


def enforce_single_core() -> None:
    for var in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def get_peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


class StrictDtypeAuditor:
    """Mandatory runtime dtype auditor that catches any silent upcasting/downcasting."""

    def __init__(self, expected_dtype: type, enabled: bool = True):
        self.expected_dtype = np.dtype(expected_dtype)
        self.enabled = enabled
        self.checked_ops = 0

    def check(self, arr: np.ndarray, name: str = "") -> np.ndarray:
        if not self.enabled:
            return arr
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"[DtypeAudit] '{name}' is {type(arr)}, expected np.ndarray({self.expected_dtype})")
        if arr.dtype != self.expected_dtype:
            raise TypeError(
                f"[DtypeAudit] SILENT CAST DETECTED at '{name}': "
                f"got dtype={arr.dtype}, expected {self.expected_dtype}"
            )
        self.checked_ops += 1
        return arr

    def check_scalar(self, val, name: str = ""):
        if not self.enabled:
            return val
        if not isinstance(val, np.generic) or np.dtype(type(val)) != self.expected_dtype:
            raise TypeError(
                f"[DtypeAudit] SCALAR CAST DETECTED at '{name}': "
                f"got {type(val)}, expected numpy scalar of {self.expected_dtype}"
            )
        self.checked_ops += 1
        return val


@dataclass
class Qwen25Config:
    L: int = 2
    d: int = 40
    h_Q: int = 4
    h_KV: int = 2
    m: int = 41
    vocab_size: int = 64
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    use_qkv_bias: bool = True
    dtype: type = np.float32

    @property
    def r(self) -> int:
        assert self.d % self.h_Q == 0
        return self.d // self.h_Q

    @property
    def g(self) -> int:
        assert self.h_Q % self.h_KV == 0
        return self.h_Q // self.h_KV

    @property
    def half_r(self) -> int:
        assert self.r % 2 == 0
        return self.r // 2


def silu_audited(z: np.ndarray, dt: type, aud: StrictDtypeAuditor) -> np.ndarray:
    aud.check(z, "silu.input")
    zero = dt(0.0)
    one = dt(1.0)
    aud.check_scalar(zero, "silu.zero")
    aud.check_scalar(one, "silu.one")
    pos = z >= zero
    out = np.empty_like(z, dtype=dt)
    z_pos = z[pos]
    z_neg = z[~pos]
    exp_neg = np.exp(-z_pos, dtype=dt)
    denom_pos = one + exp_neg
    out_pos = z_pos / denom_pos
    aud.check(exp_neg, "silu.exp_neg")
    aud.check(denom_pos, "silu.denom_pos")
    aud.check(out_pos, "silu.out_pos")
    out[pos] = out_pos

    ez = np.exp(z_neg, dtype=dt)
    denom_neg = one + ez
    sig_neg = ez / denom_neg
    out_neg = z_neg * sig_neg
    aud.check(ez, "silu.ez")
    aud.check(denom_neg, "silu.denom_neg")
    aud.check(out_neg, "silu.out_neg")
    out[~pos] = out_neg
    return aud.check(out, "silu.output")


def rms_norm_unit_audited(x: np.ndarray, eps_s, dt: type, aud: StrictDtypeAuditor) -> np.ndarray:
    aud.check(x, "rms.input")
    aud.check_scalar(eps_s, "rms.eps")
    x_sq = x * x
    aud.check(x_sq, "rms.x_sq")
    ms = np.mean(x_sq, axis=-1, keepdims=True, dtype=dt)
    aud.check(ms, "rms.ms")
    ms_eps = ms + eps_s
    aud.check(ms_eps, "rms.ms_eps")
    rms = np.sqrt(ms_eps, dtype=dt)
    aud.check(rms, "rms.sqrt")
    out = x / rms
    return aud.check(out, "rms.output")


def rope_frequencies(r: int, theta_base: float, dtype=np.float32) -> np.ndarray:
    half = r // 2
    dt = dtype
    exponents = (dt(-2.0) * np.arange(half, dtype=dt)) / dt(r)
    return np.power(dt(theta_base), exponents, dtype=dt).astype(dt)


def apply_rope_half_audited(
    x: np.ndarray,
    positions: np.ndarray,
    thetas: np.ndarray,
    dt: type,
    aud: StrictDtypeAuditor,
) -> np.ndarray:
    aud.check(x, "rope.input")
    aud.check(thetas, "rope.thetas")
    half = x.shape[-1] // 2
    pos_f = positions[:, None].astype(dt)
    aud.check(pos_f, "rope.pos_f")
    angles = pos_f * thetas[None, :]
    aud.check(angles, "rope.angles")
    cos_a = np.cos(angles, dtype=dt)
    sin_a = np.sin(angles, dtype=dt)
    aud.check(cos_a, "rope.cos")
    aud.check(sin_a, "rope.sin")
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos_a - x2 * sin_a
    y2 = x1 * sin_a + x2 * cos_a
    aud.check(y1, "rope.y1")
    aud.check(y2, "rope.y2")
    out = np.concatenate([y1, y2], axis=-1)
    return aud.check(out, "rope.output")


@dataclass
class Qwen25LayerWeights:
    gamma1: np.ndarray
    W_Q: np.ndarray
    b_Q: np.ndarray
    W_K: np.ndarray
    b_K: np.ndarray
    W_V: np.ndarray
    b_V: np.ndarray
    W_O: np.ndarray
    gamma2: np.ndarray
    W_gate: np.ndarray
    W_up: np.ndarray
    W_down: np.ndarray


class Qwen25Model:
    """Exact Qwen2.5 micro-architecture with mandatory runtime dtype audit."""

    def __init__(
        self,
        cfg: Qwen25Config,
        embed: np.ndarray,
        layers: List[Qwen25LayerWeights],
        gamma_final: np.ndarray,
        W_head: Optional[np.ndarray] = None,
        strict_audit: bool = True,
    ):
        self.cfg = cfg
        dt = cfg.dtype
        self.dt = dt
        self.auditor = StrictDtypeAuditor(dt, enabled=strict_audit)
        self.eps_s = dt(cfg.rms_norm_eps)
        self.scale_s = dt(1.0 / np.sqrt(float(cfg.r)))
        self.neg_inf_s = dt(-1e30)
        self.zero_s = dt(0.0)

        self.embed = np.array(embed, dtype=dt, copy=True)
        self.auditor.check(self.embed, "init.embed")
        self.gamma_final = np.array(gamma_final, dtype=dt, copy=True)
        self.auditor.check(self.gamma_final, "init.gamma_final")
        if cfg.tie_word_embeddings:
            self.W_head = self.embed
        else:
            assert W_head is not None
            self.W_head = np.array(W_head, dtype=dt, copy=True)
            self.auditor.check(self.W_head, "init.W_head")

        self.layers: List[Qwen25LayerWeights] = []
        for idx, ly in enumerate(layers):
            ly_cast = Qwen25LayerWeights(
                gamma1=np.array(ly.gamma1, dtype=dt, copy=True),
                W_Q=np.array(ly.W_Q, dtype=dt, copy=True),
                b_Q=np.array(ly.b_Q, dtype=dt, copy=True),
                W_K=np.array(ly.W_K, dtype=dt, copy=True),
                b_K=np.array(ly.b_K, dtype=dt, copy=True),
                W_V=np.array(ly.W_V, dtype=dt, copy=True),
                b_V=np.array(ly.b_V, dtype=dt, copy=True),
                W_O=np.array(ly.W_O, dtype=dt, copy=True),
                gamma2=np.array(ly.gamma2, dtype=dt, copy=True),
                W_gate=np.array(ly.W_gate, dtype=dt, copy=True),
                W_up=np.array(ly.W_up, dtype=dt, copy=True),
                W_down=np.array(ly.W_down, dtype=dt, copy=True),
            )
            for fname in ("gamma1", "W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_O", "gamma2", "W_gate", "W_up", "W_down"):
                self.auditor.check(getattr(ly_cast, fname), f"init.layer{idx}.{fname}")
            self.layers.append(ly_cast)

        self.thetas = rope_frequencies(cfg.r, cfg.rope_theta, dtype=dt)
        self.auditor.check(self.thetas, "init.thetas")

    @classmethod
    def random_init(
        cls,
        cfg: Qwen25Config,
        seed: int = 42,
        weight_scale: float = 0.72,
        bias_scale: float = 0.22,
        strict_audit: bool = True,
    ) -> "Qwen25Model":
        rng = np.random.default_rng(seed)
        dt = cfg.dtype
        d, r, h_Q, h_KV, m, V = cfg.d, cfg.r, cfg.h_Q, cfg.h_KV, cfg.m, cfg.vocab_size
        s_in = weight_scale / np.sqrt(d)
        s_ffn_out = weight_scale / np.sqrt(m)
        s_o = weight_scale / np.sqrt(d)

        embed = (rng.standard_normal((V, d)) * (0.8 / np.sqrt(d))).astype(dt)
        layers: List[Qwen25LayerWeights] = []
        for _ in range(cfg.L):
            gamma1 = (1.0 + 0.15 * rng.standard_normal(d)).astype(dt)
            gamma2 = (1.0 + 0.15 * rng.standard_normal(d)).astype(dt)
            W_Q = (rng.standard_normal((h_Q, r, d)) * (1.2 * s_in)).astype(dt)
            W_K = (rng.standard_normal((h_KV, r, d)) * (1.2 * s_in)).astype(dt)
            W_V = (rng.standard_normal((h_KV, r, d)) * s_in).astype(dt)
            W_O = (rng.standard_normal((h_Q, d, r)) * s_o).astype(dt)
            if cfg.use_qkv_bias:
                b_Q = (rng.standard_normal((h_Q, r)) * bias_scale).astype(dt)
                b_K = (rng.standard_normal((h_KV, r)) * bias_scale).astype(dt)
                b_V = (rng.standard_normal((h_KV, r)) * bias_scale).astype(dt)
            else:
                b_Q = np.zeros((h_Q, r), dtype=dt)
                b_K = np.zeros((h_KV, r), dtype=dt)
                b_V = np.zeros((h_KV, r), dtype=dt)
            W_gate = (rng.standard_normal((m, d)) * (1.1 * s_in)).astype(dt)
            W_up = (rng.standard_normal((m, d)) * s_in).astype(dt)
            W_down = (rng.standard_normal((d, m)) * s_ffn_out).astype(dt)
            layers.append(Qwen25LayerWeights(
                gamma1=gamma1, W_Q=W_Q, b_Q=b_Q, W_K=W_K, b_K=b_K,
                W_V=W_V, b_V=b_V, W_O=W_O, gamma2=gamma2,
                W_gate=W_gate, W_up=W_up, W_down=W_down,
            ))
        gamma_final = (1.0 + 0.15 * rng.standard_normal(d)).astype(dt)
        W_head = None if cfg.tie_word_embeddings else (rng.standard_normal((V, d)) * s_in).astype(dt)
        return cls(cfg, embed, layers, gamma_final, W_head, strict_audit=strict_audit)

    def forward_layer_attn_batched(
        self,
        x: np.ndarray,
        layer: Qwen25LayerWeights,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        dt = self.dt
        aud = self.auditor
        aud.check(x, "attn.x_in")
        B, n, d = x.shape
        g = self.cfg.g
        if positions is None:
            positions = np.arange(n, dtype=np.int64)

        x_hat = rms_norm_unit_audited(x, self.eps_s, dt, aud)
        x_tilde = x_hat * layer.gamma1[None, None, :]
        aud.check(x_tilde, "attn.x_tilde")

        if n == 1:
            V = np.einsum("crd,bd->bcr", layer.W_V, x_tilde[:, 0, :]) + layer.b_V[None, :, :]
            aud.check(V, "attn.n1.V")
            V_exp = np.repeat(V, g, axis=1)
            aud.check(V_exp, "attn.n1.V_exp")
            delta = np.einsum("hdr,bhr->bd", layer.W_O, V_exp)[:, None, :]
            aud.check(delta, "attn.n1.delta")
            u = x + delta
            return aud.check(u, "attn.n1.u")

        Q = np.einsum("hrd,bnd->bhnr", layer.W_Q, x_tilde) + layer.b_Q[None, :, None, :]
        K = np.einsum("crd,bnd->bcnr", layer.W_K, x_tilde) + layer.b_K[None, :, None, :]
        V = np.einsum("crd,bnd->bcnr", layer.W_V, x_tilde) + layer.b_V[None, :, None, :]
        aud.check(Q, "attn.Q"); aud.check(K, "attn.K"); aud.check(V, "attn.V")

        Q_rot = apply_rope_half_audited(Q, positions, self.thetas, dt, aud)
        K_rot = apply_rope_half_audited(K, positions, self.thetas, dt, aud)

        K_exp = np.repeat(K_rot, g, axis=1)
        V_exp = np.repeat(V, g, axis=1)
        aud.check(K_exp, "attn.K_exp"); aud.check(V_exp, "attn.V_exp")

        scores = np.einsum("bhtr,bhsr->bhts", Q_rot, K_exp) * self.scale_s
        aud.check(scores, "attn.scores_raw")
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask[None, None, :, :], self.neg_inf_s, scores)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        aud.check(scores, "attn.scores_shifted")
        exp_s = np.exp(scores, dtype=dt)
        exp_s = np.where(mask[None, None, :, :], self.zero_s, exp_s)
        aud.check(exp_s, "attn.exp_s")
        denom = np.sum(exp_s, axis=-1, keepdims=True, dtype=dt)
        aud.check(denom, "attn.softmax_denom")
        alpha = exp_s / denom
        aud.check(alpha, "attn.alpha")

        ctx = np.einsum("bhts,bhsr->bhtr", alpha, V_exp)
        aud.check(ctx, "attn.ctx")
        delta = np.einsum("hdr,bhtr->btd", layer.W_O, ctx)
        aud.check(delta, "attn.delta")
        u = x + delta
        return aud.check(u, "attn.u")

    def forward_layer_ffn_batched(self, u: np.ndarray, layer: Qwen25LayerWeights) -> np.ndarray:
        dt = self.dt
        aud = self.auditor
        aud.check(u, "ffn.u_in")
        u_hat = rms_norm_unit_audited(u, self.eps_s, dt, aud)
        u_tilde = u_hat * layer.gamma2[None, None, :]
        aud.check(u_tilde, "ffn.u_tilde")
        z_gate = u_tilde @ layer.W_gate.T
        aud.check(z_gate, "ffn.z_gate")
        gate = silu_audited(z_gate, dt, aud)
        up = u_tilde @ layer.W_up.T
        aud.check(up, "ffn.up")
        hidden = gate * up
        aud.check(hidden, "ffn.hidden")
        delta = hidden @ layer.W_down.T
        aud.check(delta, "ffn.delta")
        out = u + delta
        return aud.check(out, "ffn.out")

    def forward_hidden_batched(
        self,
        X0: np.ndarray,
        positions: Optional[np.ndarray] = None,
        return_pre_final_norm: bool = False,
    ) -> np.ndarray:
        x = np.asarray(X0, dtype=self.dt)
        self.auditor.check(x, "fwd.X0")
        for ly in self.layers:
            u = self.forward_layer_attn_batched(x, ly, positions=positions)
            x = self.forward_layer_ffn_batched(u, ly)
        if return_pre_final_norm:
            return self.auditor.check(x, "fwd.pre_final_norm")
        h_hat = rms_norm_unit_audited(x, self.eps_s, self.dt, self.auditor)
        h = h_hat * self.gamma_final[None, None, :]
        return self.auditor.check(h, "fwd.h_final")

    def forward_logits_batched(
        self,
        X0: np.ndarray,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        h = self.forward_hidden_batched(X0, positions=positions, return_pre_final_norm=False)
        logits = h @ self.W_head.T
        return self.auditor.check(logits, "fwd.logits")

    # Ground-truth evaluation helpers (NEVER called by any extractor!)
    def fused_head_fp64(self) -> np.ndarray:
        return self.W_head.astype(np.float64) * self.gamma_final.astype(np.float64)[None, :]

    def layer_fused_mov_fp64(self, l_idx: int) -> np.ndarray:
        ly = self.layers[l_idx]
        W_V_t = ly.W_V.astype(np.float64) * ly.gamma1.astype(np.float64)[None, None, :]
        W_O = ly.W_O.astype(np.float64)
        out = np.empty((self.cfg.h_Q, self.cfg.d, self.cfg.d), dtype=np.float64)
        for a in range(self.cfg.h_Q):
            out[a] = W_O[a] @ W_V_t[a // self.cfg.g]
        return out

    def layer_bov_sum_fp64(self, l_idx: int) -> np.ndarray:
        ly = self.layers[l_idx]
        W_O = ly.W_O.astype(np.float64)
        b_V = ly.b_V.astype(np.float64)
        out = np.zeros(self.cfg.d, dtype=np.float64)
        for a in range(self.cfg.h_Q):
            out += W_O[a] @ b_V[a // self.cfg.g]
        return out


class BlackBoxLogitsOracle:
    """Strict zero-leakage full-vocab logits oracle returning native target dtype."""

    def __init__(self, model: Qwen25Model):
        self._model = model
        self.cfg = model.cfg
        self.n_queries = 0
        self.n_tokens = 0

    @property
    def audit_ops(self) -> int:
        return self._model.auditor.checked_ops

    def query_batch(self, X_batch: np.ndarray, positions: Optional[np.ndarray] = None) -> np.ndarray:
        arr = np.asarray(X_batch, dtype=self.cfg.dtype)
        if arr.ndim == 2:
            B = arr.shape[0]
            self.n_queries += B
            self.n_tokens += B
            out = self._model.forward_logits_batched(arr[:, None, :], positions=positions)[:, 0, :]
        elif arr.ndim == 3:
            B, n, _ = arr.shape
            self.n_queries += B
            self.n_tokens += B * n
            out = self._model.forward_logits_batched(arr, positions=positions)
        else:
            raise ValueError(f"Unexpected ndim={arr.ndim}")
        assert out.dtype == np.dtype(self.cfg.dtype)
        return out


class BlackBoxSingleLayerFFNOracle:
    """
    Strict zero-leakage single-layer Pre-RMSNorm_2 + SwiGLU + Residual oracle
    (matching Phase 1 Exp 3 interface: input u_raw -> output u_raw + SwiGLU(RMSNorm_2(u_raw)),
    strictly executed in native target dtype).
    """

    def __init__(self, model: Qwen25Model, layer_idx: int = 0):
        self._model = model
        self._layer = model.layers[layer_idx]
        self.cfg = model.cfg
        self.n_queries = 0

    @property
    def audit_ops(self) -> int:
        return self._model.auditor.checked_ops

    def query_raw_batch(self, U_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(U_raw, dtype=self.cfg.dtype)
        self.n_queries += arr.shape[0]
        out = self._model.forward_layer_ffn_batched(arr[:, None, :], self._layer)[:, 0, :]
        assert out.dtype == np.dtype(self.cfg.dtype)
        return out


def verify_dtype_audit_self_test() -> dict:
    """Verify positive FP32 audit and negative FP64 upcast trap."""
    cfg = Qwen25Config(L=2, d=16, h_Q=4, h_KV=2, m=20, vocab_size=32, dtype=np.float32)
    m = Qwen25Model.random_init(cfg, seed=1, strict_audit=True)
    oracle = BlackBoxLogitsOracle(m)
    rng = np.random.default_rng(2)
    X1 = rng.standard_normal((4, cfg.d)).astype(np.float32)
    Y1 = oracle.query_batch(X1)
    assert Y1.dtype == np.float32
    X2 = rng.standard_normal((2, 3, cfg.d)).astype(np.float32)
    Y2 = oracle.query_batch(X2)
    assert Y2.dtype == np.float32

    caught_arr = False
    try:
        m.auditor.check(np.zeros((2, 2), dtype=np.float64), "intentional_fp64_array")
    except TypeError:
        caught_arr = True

    caught_scalar = False
    try:
        m.auditor.check_scalar(1.0, "intentional_py_float_scalar")
    except TypeError:
        caught_scalar = True

    assert caught_arr and caught_scalar
    return {
        "positive_fp32_audit_ops": oracle.audit_ops,
        "negative_fp64_array_caught": caught_arr,
        "negative_py_float_scalar_caught": caught_scalar,
    }
