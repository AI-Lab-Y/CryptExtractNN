"""
Strictly Audited Native IEEE-754 FP32 Deep Qwen2.5 (1C) Online Model & Zero-Leakage Oracle.
(Frozen inside iter_05_fp32_deep24l_e2e_qwen25/ for Milestone D2 L=16 & L=24 end-to-end verification.)

Hard P1 Compliance (AGENTS.md §2-3):
  - Audited via shared_tools.audit_static_ast(..., mode="fp32_forward", forbid_scipy=True)
    with ZERO violations (no float64, complex128, math, scipy, or float() anywhere).
  - Every parameter, scalar constant, input quantization, intermediate activation,
    reduction, matmul/einsum, and output logit tensor passes through shared_tools
    StrictDtypeAuditor(np.float32) with non-overlapping runtime checks.
  - Zero-leakage BlackBoxLogitsOracle isolates the target model inside closures so
    shared_tools.check_zero_leakage_oracle passes with zero exposed weights or model handles.
  - Exact Qwen2.5 micro-architecture (zero micro-operator simplifications):
    serial Pre-RMSNorm (eps=1e-6, no beta, random gamma1/gamma2), full-dim HuggingFace
    rotate_half RoPE (theta_base=1e6), causal GQA with full (b_Q, b_K, b_V) biases and
    biasless W_O, biasless 3-matrix SwiGLU (exact SiLU), Final RMSNorm (eps=1e-6) +
    tied embeddings W_head = E.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from shared_tools import (  # noqa: E402
    F32,
    ONE32,
    ZERO32,
    StrictDtypeAuditor,
    rms_norm_unit_fp32_audited,
    rope_frequencies_fp32_audited,
    silu_fp32_audited,
    softmax_fp32_audited,
)


@dataclass(frozen=True)
class Qwen25DeepConfig:
    L: int = 24
    d: int = 72
    h_Q: int = 2
    h_KV: int = 1
    r: int = 12
    d_ffn: int = 12
    vocab_size: int = 88
    rms_norm_eps: np.float32 = F32(1e-6)
    rope_theta: np.float32 = F32(1_000_000.0)
    tie_word_embeddings: bool = True
    use_qkv_bias: bool = True

    @property
    def g(self) -> int:
        assert self.h_Q % self.h_KV == 0
        return self.h_Q // self.h_KV

    @property
    def half_r(self) -> int:
        assert self.r % 2 == 0
        return self.r // 2

    @property
    def H_total(self) -> int:
        return self.L * self.h_Q

    @property
    def m_total(self) -> int:
        return self.L * self.d_ffn


@dataclass
class Qwen25LayerWeightsFP32:
    gamma1: np.ndarray   # (d,)
    W_Q: np.ndarray      # (h_Q, r, d)
    b_Q: np.ndarray      # (h_Q, r)
    W_K: np.ndarray      # (h_KV, r, d)
    b_K: np.ndarray      # (h_KV, r)
    W_V: np.ndarray      # (h_KV, r, d)
    b_V: np.ndarray      # (h_KV, r)
    W_O: np.ndarray      # (h_Q, d, r)
    gamma2: np.ndarray   # (d,)
    W_gate: np.ndarray   # (d_ffn, d)
    W_up: np.ndarray     # (d_ffn, d)
    W_down: np.ndarray   # (d, d_ffn)


def apply_rope_half_fp32_audited(
    x: np.ndarray,
    positions: np.ndarray,
    thetas: np.ndarray,
    aud: StrictDtypeAuditor,
) -> np.ndarray:
    """HuggingFace Qwen2 rotate_half RoPE strictly in native IEEE-754 float32."""
    aud.check(x, "rope.in")
    aud.check(thetas, "rope.thetas")
    half = x.shape[-1] // 2
    pos_f = positions[:, None].astype(F32)
    aud.check(pos_f, "rope.pos_f")
    angles = aud.check(pos_f * thetas[None, :], "rope.angles")
    cos_a = aud.check(np.cos(angles, dtype=F32), "rope.cos")
    sin_a = aud.check(np.sin(angles, dtype=F32), "rope.sin")
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = aud.check(x1 * cos_a - x2 * sin_a, "rope.y1")
    y2 = aud.check(x1 * sin_a + x2 * cos_a, "rope.y2")
    out = np.concatenate([y1, y2], axis=-1)
    return aud.check(out, "rope.out")


class Qwen25DeepModelFP32:
    """Micro-zero-simplification Qwen2.5 strictly audited in native IEEE-754 float32."""

    def __init__(
        self,
        cfg: Qwen25DeepConfig,
        embed: np.ndarray,
        layers: List[Qwen25LayerWeightsFP32],
        gamma_final: np.ndarray,
        W_head: Optional[np.ndarray] = None,
        strict_audit: bool = True,
    ):
        self.cfg = cfg
        self.auditor = StrictDtypeAuditor(F32, enabled=strict_audit)
        self.eps_s = self.auditor.check_scalar(F32(cfg.rms_norm_eps), "init.eps_s")
        self.scale_s = self.auditor.check_scalar(
            ONE32 / np.sqrt(F32(cfg.r), dtype=F32), "init.scale_s"
        )
        self.neg_inf_s = self.auditor.check_scalar(
            F32(-np.inf), "init.neg_inf_s", allow_neg_inf=True
        )
        self.zero_s = self.auditor.check_scalar(ZERO32, "init.zero_s")

        self.embed = self.auditor.check(np.array(embed, dtype=F32, copy=True), "init.embed")
        self.gamma_final = self.auditor.check(
            np.array(gamma_final, dtype=F32, copy=True), "init.gamma_final"
        )
        if cfg.tie_word_embeddings:
            self.W_head = self.embed
        else:
            assert W_head is not None
            self.W_head = self.auditor.check(
                np.array(W_head, dtype=F32, copy=True), "init.W_head"
            )

        self.layers: List[Qwen25LayerWeightsFP32] = []
        for idx, ly in enumerate(layers):
            ly32 = Qwen25LayerWeightsFP32(
                gamma1=np.array(ly.gamma1, dtype=F32, copy=True),
                W_Q=np.array(ly.W_Q, dtype=F32, copy=True),
                b_Q=np.array(ly.b_Q, dtype=F32, copy=True),
                W_K=np.array(ly.W_K, dtype=F32, copy=True),
                b_K=np.array(ly.b_K, dtype=F32, copy=True),
                W_V=np.array(ly.W_V, dtype=F32, copy=True),
                b_V=np.array(ly.b_V, dtype=F32, copy=True),
                W_O=np.array(ly.W_O, dtype=F32, copy=True),
                gamma2=np.array(ly.gamma2, dtype=F32, copy=True),
                W_gate=np.array(ly.W_gate, dtype=F32, copy=True),
                W_up=np.array(ly.W_up, dtype=F32, copy=True),
                W_down=np.array(ly.W_down, dtype=F32, copy=True),
            )
            for fname in (
                "gamma1", "W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V",
                "W_O", "gamma2", "W_gate", "W_up", "W_down",
            ):
                self.auditor.check(getattr(ly32, fname), f"init.L{idx}.{fname}")
            self.layers.append(ly32)

        self.thetas = rope_frequencies_fp32_audited(
            cfg.r, F32(cfg.rope_theta), self.auditor
        )

    @classmethod
    def random_init(
        cls,
        cfg: Qwen25DeepConfig,
        seed: int = 2026,
        weight_scale: np.float32 = F32(0.72),
        bias_scale: np.float32 = F32(0.22),
        depth_residual_scale: bool = True,
        strict_audit: bool = True,
    ) -> "Qwen25DeepModelFP32":
        rng = np.random.default_rng(seed)
        d, r, h_Q, h_KV, m, V = cfg.d, cfg.r, cfg.h_Q, cfg.h_KV, cfg.d_ffn, cfg.vocab_size
        ws = F32(weight_scale)
        bs = F32(bias_scale)
        inv_sqrt_d = ONE32 / np.sqrt(F32(d), dtype=F32)
        inv_sqrt_m = ONE32 / np.sqrt(F32(m), dtype=F32)
        if depth_residual_scale and cfg.L > 2:
            res_factor = ONE32 / np.sqrt(F32(cfg.L) * F32(0.5), dtype=F32)
        else:
            res_factor = ONE32

        s_in = ws * inv_sqrt_d
        s_o = ws * inv_sqrt_d * res_factor
        s_ffn_out = ws * inv_sqrt_m * res_factor
        s_emb = F32(0.8) * inv_sqrt_d

        embed = rng.standard_normal((V, d), dtype=F32) * s_emb
        layers: List[Qwen25LayerWeightsFP32] = []
        for _ in range(cfg.L):
            gamma1 = ONE32 + F32(0.15) * rng.standard_normal(d, dtype=F32)
            gamma2 = ONE32 + F32(0.15) * rng.standard_normal(d, dtype=F32)
            W_Q = rng.standard_normal((h_Q, r, d), dtype=F32) * (F32(1.2) * s_in)
            W_K = rng.standard_normal((h_KV, r, d), dtype=F32) * (F32(1.2) * s_in)
            W_V = rng.standard_normal((h_KV, r, d), dtype=F32) * s_in
            W_O = rng.standard_normal((h_Q, d, r), dtype=F32) * s_o
            if cfg.use_qkv_bias:
                b_Q = rng.standard_normal((h_Q, r), dtype=F32) * bs
                b_K = rng.standard_normal((h_KV, r), dtype=F32) * bs
                b_V = rng.standard_normal((h_KV, r), dtype=F32) * (bs * res_factor)
            else:
                b_Q = np.zeros((h_Q, r), dtype=F32)
                b_K = np.zeros((h_KV, r), dtype=F32)
                b_V = np.zeros((h_KV, r), dtype=F32)
            W_gate = rng.standard_normal((m, d), dtype=F32) * (F32(1.1) * s_in)
            W_up = rng.standard_normal((m, d), dtype=F32) * s_in
            W_down = rng.standard_normal((d, m), dtype=F32) * s_ffn_out
            layers.append(
                Qwen25LayerWeightsFP32(
                    gamma1=gamma1, W_Q=W_Q, b_Q=b_Q, W_K=W_K, b_K=b_K,
                    W_V=W_V, b_V=b_V, W_O=W_O, gamma2=gamma2,
                    W_gate=W_gate, W_up=W_up, W_down=W_down,
                )
            )
        gamma_final = ONE32 + F32(0.15) * rng.standard_normal(d, dtype=F32)
        W_head = None if cfg.tie_word_embeddings else (rng.standard_normal((V, d), dtype=F32) * s_in)
        return cls(cfg, embed, layers, gamma_final, W_head, strict_audit=strict_audit)

    def forward_layer_attn_batched(
        self,
        x: np.ndarray,
        layer: Qwen25LayerWeightsFP32,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        aud = self.auditor
        aud.check(x, "attn.x_in")
        _, n, _ = x.shape
        g = self.cfg.g
        if positions is None:
            positions = np.arange(n, dtype=np.int64)

        x_hat = rms_norm_unit_fp32_audited(x, self.eps_s, aud)
        x_tilde = aud.check(x_hat * layer.gamma1[None, None, :], "attn.x_tilde")

        if n == 1:
            V_lin = aud.einsum("crd,bd->bcr", layer.W_V, x_tilde[:, 0, :], name="attn.n1.V_lin")
            V = aud.check(V_lin + layer.b_V[None, :, :], "attn.n1.V")
            V_exp = aud.check(np.repeat(V, g, axis=1), "attn.n1.V_exp")
            delta = aud.einsum("hdr,bhr->bd", layer.W_O, V_exp, name="attn.n1.delta")[:, None, :]
            return aud.check(x + delta, "attn.n1.u")

        Q_lin = aud.einsum("hrd,bnd->bhnr", layer.W_Q, x_tilde, name="attn.Q_lin")
        K_lin = aud.einsum("crd,bnd->bcnr", layer.W_K, x_tilde, name="attn.K_lin")
        V_lin = aud.einsum("crd,bnd->bcnr", layer.W_V, x_tilde, name="attn.V_lin")
        Q = aud.check(Q_lin + layer.b_Q[None, :, None, :], "attn.Q")
        K = aud.check(K_lin + layer.b_K[None, :, None, :], "attn.K")
        V = aud.check(V_lin + layer.b_V[None, :, None, :], "attn.V")

        Q_rot = apply_rope_half_fp32_audited(Q, positions, self.thetas, aud)
        K_rot = apply_rope_half_fp32_audited(K, positions, self.thetas, aud)

        K_exp = aud.check(np.repeat(K_rot, g, axis=1), "attn.K_exp")
        V_exp = aud.check(np.repeat(V, g, axis=1), "attn.V_exp")

        aud.check_scalar(self.scale_s, "attn.scale_s")
        aud.check_scalar(self.neg_inf_s, "attn.neg_inf_s", allow_neg_inf=True)
        aud.check_scalar(self.zero_s, "attn.zero_s")

        raw_scores = aud.einsum("bhtr,bhsr->bhts", Q_rot, K_exp, name="attn.scores_dot")
        scores = aud.check(raw_scores * self.scale_s, "attn.scores_scaled")
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores_masked = aud.check(
            np.where(mask[None, None, :, :], self.neg_inf_s, scores),
            "attn.scores_masked",
            allow_neg_inf=True,
        )
        alpha = softmax_fp32_audited(scores_masked, aud, axis=-1)
        ctx = aud.einsum("bhts,bhsr->bhtr", alpha, V_exp, name="attn.ctx")
        delta = aud.einsum("hdr,bhtr->btd", layer.W_O, ctx, name="attn.delta")
        return aud.check(x + delta, "attn.u")

    def forward_layer_ffn_batched(
        self, u: np.ndarray, layer: Qwen25LayerWeightsFP32
    ) -> np.ndarray:
        aud = self.auditor
        aud.check(u, "ffn.u_in")
        u_hat = rms_norm_unit_fp32_audited(u, self.eps_s, aud)
        u_tilde = aud.check(u_hat * layer.gamma2[None, None, :], "ffn.u_tilde")
        z_gate = aud.matmul(u_tilde, layer.W_gate.T, name="ffn.z_gate")
        gate = silu_fp32_audited(z_gate, aud)
        up = aud.matmul(u_tilde, layer.W_up.T, name="ffn.up")
        hidden = aud.check(gate * up, "ffn.hidden")
        delta = aud.matmul(hidden, layer.W_down.T, name="ffn.delta")
        return aud.check(u + delta, "ffn.out")

    def forward_batched(
        self,
        X0: np.ndarray,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        x = np.asarray(X0, dtype=F32)
        self.auditor.check(x, "fwd.X0")
        for ly in self.layers:
            u = self.forward_layer_attn_batched(x, ly, positions=positions)
            x = self.forward_layer_ffn_batched(u, ly)
        h_hat = rms_norm_unit_fp32_audited(x, self.eps_s, self.auditor)
        h = self.auditor.check(h_hat * self.gamma_final[None, None, :], "fwd.h_final")
        return self.auditor.matmul(h, self.W_head.T, name="fwd.logits")

    def forward_token_ids(
        self,
        token_ids: np.ndarray,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64)
        assert ids.ndim == 1
        X0 = self.auditor.check(self.embed[ids][None, :, :], "fwd.token_embed")
        return self.forward_batched(X0, positions=positions)[0]


class BlackBoxLogitsOracle:
    """Strict zero-leakage online FP32 oracle isolating the target model inside closures."""

    def __init__(self, target: Qwen25DeepModelFP32):
        self.config = target.cfg
        self.calls = 0
        self.tokens_queried = 0
        self.discrete_calls = 0

        def _forward_batch(x_in: np.ndarray, positions: Optional[np.ndarray]) -> np.ndarray:
            arr = np.asarray(x_in, dtype=F32)
            if arr.ndim == 2:
                out = target.forward_batched(arr[:, None, :], positions=positions)[:, 0, :]
            elif arr.ndim == 3:
                out = target.forward_batched(arr, positions=positions)
            else:
                raise ValueError(f"Expected 2D or 3D input, got {arr.ndim}D")
            if out.dtype != np.dtype(F32):
                raise TypeError(f"[Oracle] Output dtype {out.dtype} != float32")
            return out

        def _forward_tokens(ids: np.ndarray, positions: Optional[np.ndarray]) -> np.ndarray:
            out = target.forward_token_ids(ids, positions=positions)
            if out.dtype != np.dtype(F32):
                raise TypeError(f"[Oracle] Token output dtype {out.dtype} != float32")
            return out

        def _get_ops() -> int:
            return target.auditor.checked_ops

        self._forward_impl: Callable = _forward_batch
        self._token_impl: Callable = _forward_tokens
        self._ops_impl: Callable = _get_ops

    @property
    def audit_ops(self) -> int:
        return int(self._ops_impl())

    def query_batch(
        self, X_batch: np.ndarray, positions: Optional[np.ndarray] = None
    ) -> np.ndarray:
        arr = np.asarray(X_batch, dtype=F32)
        if arr.ndim == 2:
            self.calls += int(arr.shape[0])
            self.tokens_queried += int(arr.shape[0])
        elif arr.ndim == 3:
            self.calls += int(arr.shape[0])
            self.tokens_queried += int(arr.shape[0] * arr.shape[1])
        else:
            raise ValueError(f"Unexpected ndim={arr.ndim}")
        return self._forward_impl(arr, positions)

    def query_token_ids(
        self, token_ids: np.ndarray, positions: Optional[np.ndarray] = None
    ) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64)
        self.calls += 1
        self.discrete_calls += 1
        self.tokens_queried += int(ids.shape[0])
        return self._token_impl(ids, positions)


def verify_32bit_blas_accumulation() -> Dict[str, object]:
    """Confirm native float32 matmul uses real 32-bit accumulation (not hidden float64)."""
    n_inner = 64
    A = np.zeros((4, n_inner), dtype=F32)
    B = np.ones((n_inner, 4), dtype=F32)
    A[:, 0] = F32(16777216.0)
    A[:, 1:63] = F32(0.25)
    A[:, 63] = F32(-16777216.0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        C = A @ B
    val = C[0, 0]
    diff = np.abs(val - F32(15.5))
    strict_32bit = bool(C.dtype == np.dtype(F32) and diff > F32(0.1))
    return {
        "strict_32bit_blas_confirmed": strict_32bit,
        "observed_sgemm_val": str(val),
        "expected_if_fp64": "15.5",
    }


def run_local_model_traps() -> Dict[str, bool]:
    """Verify post-init forward scalar mutation traps & batch invariance in native float32."""
    cfg = Qwen25DeepConfig(L=2, d=16, h_Q=4, h_KV=2, r=4, d_ffn=12, vocab_size=24)
    m = Qwen25DeepModelFP32.random_init(cfg, seed=7, strict_audit=True)
    oracle = BlackBoxLogitsOracle(m)
    rng = np.random.default_rng(11)
    X2 = rng.standard_normal((4, 3, cfg.d), dtype=F32)
    Y_batch = oracle.query_batch(X2)
    Y_single = np.stack([oracle.query_batch(X2[i : i + 1])[0] for i in range(4)], axis=0)
    batch_inv_ok = bool(np.max(np.abs(Y_batch - Y_single)) == ZERO32)

    traps: Dict[str, bool] = {"batch_invariance_exact": batch_inv_ok}
    for attr in ("scale_s", "neg_inf_s", "zero_s", "eps_s"):
        orig = getattr(m, attr)
        setattr(m, attr, np.float32(orig).item())
        caught = False
        try:
            oracle.query_batch(X2[:1])
        except TypeError:
            caught = True
        finally:
            setattr(m, attr, orig)
        traps[f"post_init_{attr}_pyfloat"] = caught
    return traps
