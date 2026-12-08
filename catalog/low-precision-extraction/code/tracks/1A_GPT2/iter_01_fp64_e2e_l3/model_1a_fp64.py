"""Strictly Audited IEEE-754 FP64 Online Target & Zero-Leakage Oracle for Track 1A (GPT-2 / OPT).

Full official GPT-2 microscopic architecture (zero microscopic simplifications):
  - Learnable Absolute Positional Embedding (APE) W_pos in R^{N_max x d}, pos_offset = 0,
    added BEFORE Layer 1: x_t^(0) = e_t + p_t.
  - Serial Pre-LN blocks (l = 1..L) with independent learnable (gamma, beta), eps = 1e-5.
  - Full-bias causal Multi-Head Attention (no RoPE, standard 1/sqrt(r) scaling).
  - Non-gated overcomplete official tanh-GELU (`gelu_new`) FFN (m_per > d), plus optional
    exact-GELU / no-APE contrast mode solely for Phase-1 Archive/GPT-2 M2/M3/6L rescue.
  - Learnable Final LayerNorm (gamma_f, beta_f, eps = 1e-5; supports signed gamma_f).
  - Dual output interfaces:
      * interface="fln"    : Y_t = gamma_f * C_eps(x_t^(L)) + beta_f  in R^d
      * interface="logits" : Y_t = E @ (gamma_f * C_eps(x_t^(L)) + beta_f) in R^{|V|}
        with tied vocabulary embedding table E in R^{|V| x d}.

Online precision hard constraint (AGENTS.md §2-3):
  - Strictly IEEE-754 float64 throughout parameters, input quantization, forward ops, and output.
  - Zero >64-bit libraries, zero SciPy, audited by `shared_tools.StrictDtypeAuditor(np.float64)`
    and `audit_static_ast(..., mode="fp64", forbid_scipy=True)`.
  - Zero ground-truth leakage: private weights live solely inside closures.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_tools.fp32_forward_ops import StrictDtypeAuditor

F64 = np.float64
_ERF_VEC = np.vectorize(math.erf, otypes=[F64])
_SQRT_2_OVER_PI = F64(math.sqrt(2.0 / math.pi))
_INV_SQRT_2 = F64(1.0 / math.sqrt(2.0))


@dataclass(frozen=True)
class GPT2Config:
    d: int
    L: int
    H_per: int
    r: int
    m_per: int
    max_seq_len: int = 32
    vocab_size: int = 64
    eps: float = 1e-5
    use_ape: bool = True
    activation: str = "gelu_tanh"   # "gelu_tanh" (official GPT-2) or "gelu_exact" (Phase-1 contrast)
    interface: str = "fln"          # "fln" (Interface A) or "logits" (Interface B tied LM Head)
    use_inv_sqrt_r: bool = True     # True (official GPT-2) or False (Phase-1 gpt2_toy exact match)

    @property
    def p(self) -> int:
        return self.d - 1

    @property
    def total_heads(self) -> int:
        return self.L * self.H_per

    @property
    def total_neurons(self) -> int:
        return self.L * self.m_per


def _ln_unit_fp64(x: np.ndarray, eps_s: np.float64, aud: StrictDtypeAuditor) -> np.ndarray:
    aud.check(x, "ln64.in")
    mu = aud.mean(x, axis=-1, keepdims=True, name="ln64.mean")
    c = aud.check(x - mu, "ln64.c")
    var = aud.mean(aud.check(c * c, "ln64.c2"), axis=-1, keepdims=True, name="ln64.var")
    std = aud.check(np.sqrt(aud.check(var + eps_s, "ln64.ve"), dtype=F64), "ln64.std")
    return aud.check(c / std, "ln64.out")


def _gelu_tanh_fp64(x: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    aud.check(x, "gt64.in")
    x3 = aud.check(x * x * x, "gt64.x3")
    inner = aud.check(_SQRT_2_OVER_PI * (x + F64(0.044715) * x3), "gt64.inner")
    th = aud.check(np.tanh(inner, dtype=F64), "gt64.tanh")
    return aud.check(F64(0.5) * x * (F64(1.0) + th), "gt64.out")


def _gelu_exact_fp64(x: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    aud.check(x, "ge64.in")
    e = aud.check(_ERF_VEC(x * _INV_SQRT_2).astype(F64, copy=False), "ge64.erf")
    return aud.check(F64(0.5) * x * (F64(1.0) + e), "ge64.out")


def _softmax_fp64(logits: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    aud.check(logits, "sm64.in", allow_neg_inf=True)
    m = aud.check(np.max(logits, axis=-1, keepdims=True), "sm64.max")
    sh = aud.check(logits - m, "sm64.sh", allow_neg_inf=True)
    ex = aud.check(np.exp(sh, dtype=F64), "sm64.ex")
    den = aud.sum(ex, axis=-1, keepdims=True, name="sm64.den")
    return aud.check(ex / den, "sm64.out")


class BlackBoxGPT2FP64Oracle:
    """Zero-leakage black-box online IEEE-754 FP64 oracle for 1A (GPT-2)."""

    def __init__(self, config: GPT2Config, forward_cont_fn, forward_disc_fn, auditor_ops_fn):
        self.config = config
        self.calls = 0
        self.discrete_calls = 0
        self.tokens_queried = 0
        self._forward_cont_impl = forward_cont_fn
        self._forward_disc_impl = forward_disc_fn
        self._auditor_ops_impl = auditor_ops_fn

    @property
    def auditor_ops(self) -> int:
        return int(self._auditor_ops_impl())

    def forward_batch(self, x_cont: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x_cont, dtype=F64)
        if x64.ndim == 2:
            x64 = x64[None, :, :]
        if x64.ndim != 3 or x64.shape[2] != self.config.d:
            raise ValueError(f"Expected (B, n, {self.config.d}), got {x64.shape}")
        if x64.shape[1] < 1 or x64.shape[1] > self.config.max_seq_len:
            raise ValueError(f"Sequence length {x64.shape[1]} out of [1, {self.config.max_seq_len}]")
        self.calls += int(x64.shape[0])
        self.tokens_queried += int(x64.shape[0] * x64.shape[1])
        return self._forward_cont_impl(x64)

    def forward_tokens(self, token_ids: np.ndarray) -> np.ndarray:
        if self.config.interface != "logits":
            raise RuntimeError("Discrete token queries require interface='logits'")
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2 or ids.shape[1] < 1 or ids.shape[1] > self.config.max_seq_len:
            raise ValueError(f"Invalid token_ids shape {ids.shape}")
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("Token IDs out of vocabulary range")
        self.discrete_calls += int(ids.shape[0])
        self.tokens_queried += int(ids.shape[0] * ids.shape[1])
        return self._forward_disc_impl(ids)


def _rand_f64(rng: np.random.Generator, shape: Tuple[int, ...], std: float) -> np.ndarray:
    return (rng.standard_normal(size=shape) * F64(std)).astype(F64, copy=False)


def build_gpt2_fp64_target(
    cfg: GPT2Config,
    seed: int = 2026,
    *,
    phase1_init_scale: bool = False,
    signed_final_gamma: bool = False,
    audit_enabled: bool = True,
) -> Tuple[BlackBoxGPT2FP64Oracle, Dict[str, object]]:
    """Build an audited IEEE-754 FP64 GPT-2 target and return (zero_leak_oracle, truth_dict).

    `truth_dict` is strictly for post-hoc evaluation and NEVER passed to any recovery solver.
    """
    rng = np.random.default_rng(seed)
    d, L, H_per, r, m_per = cfg.d, cfg.L, cfg.H_per, cfg.r, cfg.m_per
    eps_s = F64(cfg.eps)
    inv_sqrt_r_s = F64(1.0 / math.sqrt(r)) if cfg.use_inv_sqrt_r else F64(1.0)
    neg_inf_s = F64(-np.inf)

    aud = StrictDtypeAuditor(F64, enabled=audit_enabled)

    E = _rand_f64(rng, (cfg.vocab_size, d), 1.0 / math.sqrt(d)) if cfg.interface == "logits" else None
    W_pos = _rand_f64(rng, (cfg.max_seq_len, d), 0.25) if cfg.use_ape else None

    blocks = []
    for _ in range(L):
        ln1_g = (F64(1.0) + _rand_f64(rng, (d,), 0.08)).astype(F64)
        ln1_b = _rand_f64(rng, (d,), 0.08)
        ln2_g = (F64(1.0) + _rand_f64(rng, (d,), 0.08)).astype(F64)
        ln2_b = _rand_f64(rng, (d,), 0.08)

        if phase1_init_scale:
            q_std = k_std = v_std = o_std = 0.35
            bq_std = bk_std = bv_std = 0.08
            bo_std = 0.05
            w1_std = 0.45
            b1_std = 0.08
            w2_std = 0.20
            b2_std = 0.05
        else:
            inv_sd = 1.0 / math.sqrt(d)
            inv_sm = 1.0 / math.sqrt(m_per)
            q_std = 1.1 * inv_sd
            k_std = 1.1 * inv_sd
            v_std = 0.9 * inv_sd
            o_std = 0.9 / math.sqrt(H_per * r)
            bq_std = 0.20
            bk_std = 0.20
            bv_std = 0.15
            bo_std = 0.08
            w1_std = 1.4 * inv_sd
            b1_std = 0.30
            w2_std = 0.9 * inv_sm
            b2_std = 0.08

        blocks.append({
            "ln1_g": aud.check(ln1_g, "init.ln1_g"),
            "ln1_b": aud.check(ln1_b, "init.ln1_b"),
            "W_Q": aud.check(_rand_f64(rng, (H_per, d, r), q_std), "init.W_Q"),
            "b_Q": aud.check(_rand_f64(rng, (H_per, r), bq_std), "init.b_Q"),
            "W_K": aud.check(_rand_f64(rng, (H_per, d, r), k_std), "init.W_K"),
            "b_K": aud.check(_rand_f64(rng, (H_per, r), bk_std), "init.b_K"),
            "W_V": aud.check(_rand_f64(rng, (H_per, d, r), v_std), "init.W_V"),
            "b_V": aud.check(_rand_f64(rng, (H_per, r), bv_std), "init.b_V"),
            "W_O": aud.check(_rand_f64(rng, (H_per, r, d), o_std), "init.W_O"),
            "b_O": aud.check(_rand_f64(rng, (d,), bo_std), "init.b_O"),
            "ln2_g": aud.check(ln2_g, "init.ln2_g"),
            "ln2_b": aud.check(ln2_b, "init.ln2_b"),
            "W1": aud.check(_rand_f64(rng, (d, m_per), w1_std), "init.W1"),
            "b1": aud.check(_rand_f64(rng, (m_per,), b1_std), "init.b1"),
            "W2": aud.check(_rand_f64(rng, (m_per, d), w2_std), "init.W2"),
            "b2": aud.check(_rand_f64(rng, (d,), b2_std), "init.b2"),
        })

    lnf_g = (F64(1.0) + _rand_f64(rng, (d,), 0.12)).astype(F64)
    if signed_final_gamma:
        signs = np.where(rng.standard_normal(size=(d,)) >= 0.0, F64(1.0), F64(-1.0)).astype(F64)
        lnf_g = (lnf_g * signs).astype(F64)
    lnf_b = _rand_f64(rng, (d,), 0.12)
    aud.check(lnf_g, "init.lnf_g")
    aud.check(lnf_b, "init.lnf_b")
    if W_pos is not None:
        aud.check(W_pos, "init.W_pos")
    E_T = None
    if E is not None:
        aud.check(E, "init.E")
        E_T = np.ascontiguousarray(E.T, dtype=F64)
        aud.check(E_T, "init.E_T")

    act_fn = _gelu_tanh_fp64 if cfg.activation == "gelu_tanh" else _gelu_exact_fp64

    def _forward_cont_impl(x64: np.ndarray) -> np.ndarray:
        aud.check(x64, "fwd64.in")
        aud.check_scalar(eps_s, "fwd64.eps")
        aud.check_scalar(inv_sqrt_r_s, "fwd64.inv_sqrt_r")
        aud.check_scalar(neg_inf_s, "fwd64.neg_inf", allow_neg_inf=True)
        n = x64.shape[1]
        h = aud.check(x64 + W_pos[:n][None, :, :], "fwd64.ape") if W_pos is not None else x64
        mask = np.triu(np.ones((n, n), dtype=np.bool_), k=1)
        for li, blk in enumerate(blocks):
            u1 = _ln_unit_fp64(h, eps_s, aud)
            x1 = aud.check(u1 * blk["ln1_g"][None, None, :] + blk["ln1_b"][None, None, :], f"l{li}.ln1")
            Q = aud.check(aud.einsum("bnd,hdr->bhnr", x1, blk["W_Q"], name=f"l{li}.q") + blk["b_Q"][None, :, None, :], f"l{li}.qb")
            K = aud.check(aud.einsum("bnd,hdr->bhnr", x1, blk["W_K"], name=f"l{li}.k") + blk["b_K"][None, :, None, :], f"l{li}.kb")
            V = aud.check(aud.einsum("bnd,hdr->bhnr", x1, blk["W_V"], name=f"l{li}.v") + blk["b_V"][None, :, None, :], f"l{li}.vb")
            sc = aud.check(aud.einsum("bhqr,bhkr->bhqk", Q, K, name=f"l{li}.qk") * inv_sqrt_r_s, f"l{li}.sc")
            sc_m = aud.check(np.where(mask[None, None, :, :], neg_inf_s, sc), f"l{li}.scm", allow_neg_inf=True)
            probs = _softmax_fp64(sc_m, aud)
            ctx = aud.einsum("bhqk,bhkr->bhqr", probs, V, name=f"l{li}.ctx")
            att = aud.check(aud.einsum("bhqr,hrd->bqd", ctx, blk["W_O"], name=f"l{li}.o") + blk["b_O"][None, None, :], f"l{li}.att")
            h = aud.check(h + att, f"l{li}.res1")

            u2 = _ln_unit_fp64(h, eps_s, aud)
            x2 = aud.check(u2 * blk["ln2_g"][None, None, :] + blk["ln2_b"][None, None, :], f"l{li}.ln2")
            pre = aud.check(aud.matmul(x2, blk["W1"], name=f"l{li}.w1") + blk["b1"][None, None, :], f"l{li}.pre")
            act = act_fn(pre, aud)
            ffn = aud.check(aud.matmul(act, blk["W2"], name=f"l{li}.w2") + blk["b2"][None, None, :], f"l{li}.ffn")
            h = aud.check(h + ffn, f"l{li}.res2")

        uf = _ln_unit_fp64(h, eps_s, aud)
        y_fln = aud.check(uf * lnf_g[None, None, :] + lnf_b[None, None, :], "fln64.out")
        if E_T is not None:
            return aud.matmul(y_fln, E_T, name="lm_head64.out")
        return y_fln

    def _forward_disc_impl(ids: np.ndarray) -> np.ndarray:
        assert E is not None
        x_emb = aud.check(E[ids], "disc64.emb")
        return _forward_cont_impl(x_emb)

    def _auditor_ops_impl() -> int:
        return aud.checked_ops

    oracle = BlackBoxGPT2FP64Oracle(cfg, _forward_cont_impl, _forward_disc_impl, _auditor_ops_impl)
    truth = {
        "config": cfg,
        "E": None if E is None else E.copy(),
        "W_pos": None if W_pos is None else W_pos.copy(),
        "blocks": [{k: v.copy() for k, v in blk.items()} for blk in blocks],
        "lnf_g": lnf_g.copy(),
        "lnf_b": lnf_b.copy(),
    }
    return oracle, truth
