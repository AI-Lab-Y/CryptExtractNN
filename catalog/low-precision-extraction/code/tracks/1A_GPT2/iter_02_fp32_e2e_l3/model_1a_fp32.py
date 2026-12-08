"""Strictly Audited Native IEEE-754 FP32 Online Target & Oracle for Track 1A (GPT-2 / OPT).

Full official GPT-2 microscopic architecture (zero microscopic simplifications):
  - Learnable Absolute Positional Embedding (APE) W_pos in R^{N_max x d}, pos_offset=0
    added BEFORE Layer 1: x_t^(0) = e_t + p_t.
  - Serial Pre-LN blocks (l = 1..L) with independent learnable (gamma, beta), eps = 1e-5.
  - Full-bias causal Multi-Head Attention (no RoPE, standard 1/sqrt(r) scaling).
  - Non-gated overcomplete official tanh-GELU (`gelu_new`) FFN (m_per > d), with optional
    exact-GELU / no-APE contrast mode solely for Phase-1 Archive/GPT-2 collapse diagnostics.
  - Learnable Final LayerNorm (gamma_f, beta_f, eps = 1e-5).
  - Dual output interfaces:
      * interface="fln"    : Y_t = gamma_f * C_eps(x_t^(L)) + beta_f  in R^d
      * interface="logits" : Y_t = E @ (gamma_f * C_eps(x_t^(L)) + beta_f) in R^{|V|}
        with tied vocabulary embedding table E in R^{|V| x d}.

Online precision hard constraint (AGENTS.md §2-3):
  - Every parameter, input quantization, scalar constant, internal op, and output is
    strictly native IEEE-754 float32 audited by `shared_tools.StrictDtypeAuditor`.
  - Passes `audit_static_ast(..., mode="fp32_forward", forbid_scipy=True)` with 0 violations.
  - Zero ground-truth leakage: public oracle exposes zero weight arrays or model handles.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_tools.fp32_forward_ops import (
    F32,
    ONE32,
    StrictDtypeAuditor,
    gelu_exact_fp32_audited,
    gelu_tanh_fp32_audited,
    layer_norm_unit_fp32_audited,
    softmax_fp32_audited,
)


@dataclass(frozen=True)
class GPT2Config:
    d: int
    L: int
    H_per: int
    r: int
    m_per: int
    max_seq_len: int = 32
    vocab_size: int = 64
    eps: np.float32 = F32(1e-5)
    use_ape: bool = True
    activation: str = "gelu_tanh"   # "gelu_tanh" (official GPT-2) or "gelu_exact" (Phase-1 contrast)
    interface: str = "fln"          # "fln" (Interface A) or "logits" (Interface B tied LM Head)
    use_inv_sqrt_r: bool = True     # True (official GPT-2) or False (Phase-1 gpt2_toy contrast)

    @property
    def p(self) -> int:
        return self.d - 1

    @property
    def total_heads(self) -> int:
        return self.L * self.H_per

    @property
    def total_neurons(self) -> int:
        return self.L * self.m_per


class BlackBoxGPT2FP32Oracle:
    """Zero-leakage black-box online native-FP32 oracle for 1A (GPT-2)."""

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
        """Query continuous post-embedding input (before APE), quantized to native float32."""
        x32 = np.asarray(x_cont, dtype=F32)
        if x32.ndim == 2:
            x32 = x32[None, :, :]
        if x32.ndim != 3 or x32.shape[2] != self.config.d:
            raise ValueError(f"Expected (B, n, {self.config.d}), got {x32.shape}")
        if x32.shape[1] < 1 or x32.shape[1] > self.config.max_seq_len:
            raise ValueError(f"Sequence length {x32.shape[1]} out of [1, {self.config.max_seq_len}]")
        self.calls += int(x32.shape[0])
        self.tokens_queried += int(x32.shape[0] * x32.shape[1])
        return self._forward_cont_impl(x32)

    def forward_tokens(self, token_ids: np.ndarray) -> np.ndarray:
        """Query discrete token ID sequences (Interface B tied-vocabulary decoupling)."""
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


def _rand_f32(rng: np.random.Generator, shape: Tuple[int, ...], std: np.float32) -> np.ndarray:
    return (rng.standard_normal(size=shape, dtype=F32) * std).astype(F32, copy=False)


def build_gpt2_fp32_target(
    cfg: GPT2Config,
    seed: int = 2026,
    *,
    phase1_init_scale: bool = False,
    signed_final_gamma: bool = False,
    audit_enabled: bool = True,
) -> Tuple[BlackBoxGPT2FP32Oracle, Dict[str, object]]:
    """Construct a native IEEE-754 FP32 GPT-2 target and return (zero_leak_oracle, truth_dict).

    `truth_dict` is strictly for offline diagnostic evaluation and NEVER passed to any solver.
    """
    rng = np.random.default_rng(seed)
    d, L, H_per, r, m_per = cfg.d, cfg.L, cfg.H_per, cfg.r, cfg.m_per
    eps_s = F32(cfg.eps)
    inv_sqrt_r_s = ONE32 / np.sqrt(F32(r), dtype=F32) if cfg.use_inv_sqrt_r else ONE32
    neg_inf_s = F32(-np.inf)

    aud = StrictDtypeAuditor(F32, enabled=audit_enabled)

    # Embedding table E (tied to LM Head in Interface B)
    emb_std = ONE32 / np.sqrt(F32(d), dtype=F32)
    E = _rand_f32(rng, (cfg.vocab_size, d), emb_std) if cfg.interface == "logits" else None

    # Learnable APE table W_pos (N_max x d)
    W_pos = _rand_f32(rng, (cfg.max_seq_len, d), F32(0.25)) if cfg.use_ape else None

    blocks = []
    for _ in range(L):
        ln1_g = (ONE32 + _rand_f32(rng, (d,), F32(0.08))).astype(F32)
        ln1_b = _rand_f32(rng, (d,), F32(0.08))
        ln2_g = (ONE32 + _rand_f32(rng, (d,), F32(0.08))).astype(F32)
        ln2_b = _rand_f32(rng, (d,), F32(0.08))

        if phase1_init_scale:
            q_std = F32(0.35)
            k_std = F32(0.35)
            v_std = F32(0.35)
            o_std = F32(0.35)
            bq_std = F32(0.08)
            bk_std = F32(0.08)
            bv_std = F32(0.08)
            bo_std = F32(0.05)
            w1_std = F32(0.45)
            b1_std = F32(0.08)
            w2_std = F32(0.20)
            b2_std = F32(0.05)
        else:
            inv_sd = ONE32 / np.sqrt(F32(d), dtype=F32)
            inv_sm = ONE32 / np.sqrt(F32(m_per), dtype=F32)
            q_std = F32(1.1) * inv_sd
            k_std = F32(1.1) * inv_sd
            v_std = F32(0.9) * inv_sd
            o_std = F32(0.9) / np.sqrt(F32(H_per * r), dtype=F32)
            bq_std = F32(0.20)
            bk_std = F32(0.20)
            bv_std = F32(0.15)
            bo_std = F32(0.08)
            w1_std = F32(1.4) * inv_sd
            b1_std = F32(0.30)
            w2_std = F32(0.9) * inv_sm
            b2_std = F32(0.08)

        blocks.append({
            "ln1_g": aud.check(ln1_g, "init.ln1_g"),
            "ln1_b": aud.check(ln1_b, "init.ln1_b"),
            "W_Q": aud.check(_rand_f32(rng, (H_per, d, r), q_std), "init.W_Q"),
            "b_Q": aud.check(_rand_f32(rng, (H_per, r), bq_std), "init.b_Q"),
            "W_K": aud.check(_rand_f32(rng, (H_per, d, r), k_std), "init.W_K"),
            "b_K": aud.check(_rand_f32(rng, (H_per, r), bk_std), "init.b_K"),
            "W_V": aud.check(_rand_f32(rng, (H_per, d, r), v_std), "init.W_V"),
            "b_V": aud.check(_rand_f32(rng, (H_per, r), bv_std), "init.b_V"),
            "W_O": aud.check(_rand_f32(rng, (H_per, r, d), o_std), "init.W_O"),
            "b_O": aud.check(_rand_f32(rng, (d,), bo_std), "init.b_O"),
            "ln2_g": aud.check(ln2_g, "init.ln2_g"),
            "ln2_b": aud.check(ln2_b, "init.ln2_b"),
            "W1": aud.check(_rand_f32(rng, (d, m_per), w1_std), "init.W1"),
            "b1": aud.check(_rand_f32(rng, (m_per,), b1_std), "init.b1"),
            "W2": aud.check(_rand_f32(rng, (m_per, d), w2_std), "init.W2"),
            "b2": aud.check(_rand_f32(rng, (d,), b2_std), "init.b2"),
        })

    lnf_g = (ONE32 + _rand_f32(rng, (d,), F32(0.12))).astype(F32)
    if signed_final_gamma:
        signs = np.where(rng.standard_normal(size=(d,), dtype=F32) >= F32(0.0), ONE32, F32(-1.0)).astype(F32)
        lnf_g = (lnf_g * signs).astype(F32)
    lnf_b = _rand_f32(rng, (d,), F32(0.12))
    aud.check(lnf_g, "init.lnf_g")
    aud.check(lnf_b, "init.lnf_b")
    if W_pos is not None:
        aud.check(W_pos, "init.W_pos")
    E_T = None
    if E is not None:
        aud.check(E, "init.E")
        E_T = np.ascontiguousarray(E.T, dtype=F32)
        aud.check(E_T, "init.E_T")

    act_fn = gelu_tanh_fp32_audited if cfg.activation == "gelu_tanh" else gelu_exact_fp32_audited

    # Keep private parameters strictly inside closures (zero leakage on oracle object)
    def _forward_cont_impl(x32: np.ndarray) -> np.ndarray:
        aud.check(x32, "fwd.in")
        aud.check_scalar(eps_s, "fwd.eps")
        aud.check_scalar(inv_sqrt_r_s, "fwd.inv_sqrt_r")
        aud.check_scalar(neg_inf_s, "fwd.neg_inf", allow_neg_inf=True)
        n = x32.shape[1]
        if W_pos is not None:
            pos = aud.check(W_pos[:n], "fwd.ape")
            h = aud.check(x32 + pos[None, :, :], "fwd.ape_add")
        else:
            h = x32

        mask = np.triu(np.ones((n, n), dtype=np.bool_), k=1)
        for li, blk in enumerate(blocks):
            u1 = layer_norm_unit_fp32_audited(h, eps_s, aud, axis=-1)
            x1 = aud.check(u1 * blk["ln1_g"][None, None, :] + blk["ln1_b"][None, None, :], f"l{li}.ln1")

            Q = aud.check(
                aud.einsum("bnd,hdr->bhnr", x1, blk["W_Q"], name=f"l{li}.q") + blk["b_Q"][None, :, None, :],
                f"l{li}.qb",
            )
            K = aud.check(
                aud.einsum("bnd,hdr->bhnr", x1, blk["W_K"], name=f"l{li}.k") + blk["b_K"][None, :, None, :],
                f"l{li}.kb",
            )
            V = aud.check(
                aud.einsum("bnd,hdr->bhnr", x1, blk["W_V"], name=f"l{li}.v") + blk["b_V"][None, :, None, :],
                f"l{li}.vb",
            )
            sc = aud.check(
                aud.einsum("bhqr,bhkr->bhqk", Q, K, name=f"l{li}.qk") * inv_sqrt_r_s,
                f"l{li}.sc",
            )
            sc_m = aud.check(np.where(mask[None, None, :, :], neg_inf_s, sc), f"l{li}.scm", allow_neg_inf=True)
            probs = softmax_fp32_audited(sc_m, aud, axis=-1)
            ctx = aud.einsum("bhqk,bhkr->bhqr", probs, V, name=f"l{li}.ctx")
            att = aud.check(
                aud.einsum("bhqr,hrd->bqd", ctx, blk["W_O"], name=f"l{li}.o") + blk["b_O"][None, None, :],
                f"l{li}.att",
            )
            h = aud.check(h + att, f"l{li}.res1")

            u2 = layer_norm_unit_fp32_audited(h, eps_s, aud, axis=-1)
            x2 = aud.check(u2 * blk["ln2_g"][None, None, :] + blk["ln2_b"][None, None, :], f"l{li}.ln2")
            pre = aud.check(
                aud.matmul(x2, blk["W1"], name=f"l{li}.w1") + blk["b1"][None, None, :],
                f"l{li}.pre",
            )
            act = act_fn(pre, aud)
            ffn = aud.check(
                aud.matmul(act, blk["W2"], name=f"l{li}.w2") + blk["b2"][None, None, :],
                f"l{li}.ffn",
            )
            h = aud.check(h + ffn, f"l{li}.res2")

        uf = layer_norm_unit_fp32_audited(h, eps_s, aud, axis=-1)
        y_fln = aud.check(uf * lnf_g[None, None, :] + lnf_b[None, None, :], "fln.out")
        if E_T is not None:
            return aud.matmul(y_fln, E_T, name="lm_head.out")
        return y_fln

    def _forward_disc_impl(ids: np.ndarray) -> np.ndarray:
        assert E is not None
        x_emb = aud.check(E[ids], "disc.emb")
        return _forward_cont_impl(x_emb)

    def _auditor_ops_impl() -> int:
        return aud.checked_ops

    oracle = BlackBoxGPT2FP32Oracle(cfg, _forward_cont_impl, _forward_disc_impl, _auditor_ops_impl)
    truth = {
        "config": cfg,
        "E": None if E is None else E.copy(),
        "W_pos": None if W_pos is None else W_pos.copy(),
        "blocks": [{k: v.copy() for k, v in blk.items()} for blk in blocks],
        "lnf_g": lnf_g.copy(),
        "lnf_b": lnf_b.copy(),
    }
    return oracle, truth
