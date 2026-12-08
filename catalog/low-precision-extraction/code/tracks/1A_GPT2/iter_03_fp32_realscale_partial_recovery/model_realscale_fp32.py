"""Strictly Audited Native IEEE-754 FP32 Online Target & Oracle for Track 1A Phase 2 (`iter_03`).

Full official HuggingFace GPT2LMHeadModel microscopic architecture (zero microscopic simplifications):
  - Learnable Absolute Positional Embedding (APE) W_pos in R^{N_max x d}, pos_offset=0,
    added BEFORE Layer 1: x_t^(0) = e_t + p_t.
  - Serial Pre-LN blocks (l = 0..L-1) with independent learnable (gamma, beta), eps = 1e-5.
  - Fused 2D BLAS sgemm QKV + Output projections matching GPT2Attention (c_attn, c_proj),
    causal mask, standard 1/sqrt(r) scaling, no RoPE.
  - Non-gated official tanh-GELU (`gelu_new`) overcomplete FFN (c_fc, c_proj; m_per = 4d).
  - Learnable Final LayerNorm (gamma_f, beta_f, eps = 1e-5).
  - Dual output interfaces:
      * interface="fln"    : Y_t = gamma_f * C_eps(x_t^(L)) + beta_f in R^d
      * interface="logits" : Y_t = (gamma_f * C_eps(x_t^(L)) + beta_f) @ E^T in R^{|V|}
        with tied vocabulary embedding table E in R^{|V| x d}.
  - Zero-dependency pure-NumPy loader for real pretrained HuggingFace `openai-community/gpt2`
    checkpoints (`.safetensors` or `.npz`) under the exact same strict native-FP32 audit.

Online precision hard constraint (AGENTS.md §2-3):
  - Every weight, input quantization, scalar constant, internal op, and returned output is
    strictly native IEEE-754 float32 audited by `shared_tools.StrictDtypeAuditor(np.float32)`.
  - Passes `audit_static_ast(..., mode="fp32_forward", forbid_scipy=True, forbid_ctypes=True)`
    with 0 violations.
  - Zero ground-truth leakage: public oracle exposes zero weight tensors or model handles.
"""
from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_tools.fp32_forward_ops import (
    F32,
    ONE32,
    StrictDtypeAuditor,
    gelu_tanh_fp32_audited,
    layer_norm_unit_fp32_audited,
    softmax_fp32_audited,
)


@dataclass(frozen=True)
class RealScaleGPT2Config:
    d: int
    L: int
    H_per: int
    r: int
    m_per: int
    max_seq_len: int = 1024
    vocab_size: int = 50257
    eps: np.float32 = F32(1e-5)
    use_ape: bool = True
    activation: str = "gelu_tanh"
    interface: str = "fln"          # "fln" (Interface A) or "logits" (Interface B)

    @property
    def p(self) -> int:
        return self.d - 1

    @property
    def total_heads(self) -> int:
        return self.L * self.H_per

    @property
    def total_neurons(self) -> int:
        return self.L * self.m_per


class BlackBoxRealScaleGPT2FP32Oracle:
    """Zero-leakage black-box online native-FP32 oracle for real-scale 1A (GPT-2)."""

    def __init__(self, config: RealScaleGPT2Config, forward_cont_fn, forward_disc_fn, auditor_ops_fn):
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


def _assemble_audited_oracle(
    cfg: RealScaleGPT2Config,
    E: Optional[np.ndarray],
    W_pos: Optional[np.ndarray],
    blocks: List[Dict[str, np.ndarray]],
    lnf_g: np.ndarray,
    lnf_b: np.ndarray,
    *,
    audit_enabled: bool = True,
) -> Tuple[BlackBoxRealScaleGPT2FP32Oracle, Dict[str, object]]:
    """Wrap raw float32 GPT-2 weights inside a closure-isolated, strictly audited FP32 oracle."""
    if cfg.H_per * cfg.r != cfg.d:
        raise ValueError(f"Expected H_per * r == d, got {cfg.H_per} * {cfg.r} != {cfg.d}")
    if cfg.activation != "gelu_tanh":
        raise ValueError(f"Real-scale Track 1A requires official gelu_tanh, got {cfg.activation}")

    d, H_per, r = cfg.d, cfg.H_per, cfg.r
    eps_s = F32(cfg.eps)
    inv_sqrt_r_s = ONE32 / np.sqrt(F32(r), dtype=F32)
    neg_inf_s = F32(-np.inf)

    aud = StrictDtypeAuditor(F32, enabled=audit_enabled)

    checked_blocks: List[Dict[str, np.ndarray]] = []
    for li, blk in enumerate(blocks):
        cb = {
            "ln1_g": aud.check(np.ascontiguousarray(blk["ln1_g"], dtype=F32), f"init.l{li}.ln1_g"),
            "ln1_b": aud.check(np.ascontiguousarray(blk["ln1_b"], dtype=F32), f"init.l{li}.ln1_b"),
            "W_qkv": aud.check(np.ascontiguousarray(blk["W_qkv"], dtype=F32), f"init.l{li}.W_qkv"),
            "b_qkv": aud.check(np.ascontiguousarray(blk["b_qkv"], dtype=F32), f"init.l{li}.b_qkv"),
            "W_o": aud.check(np.ascontiguousarray(blk["W_o"], dtype=F32), f"init.l{li}.W_o"),
            "b_o": aud.check(np.ascontiguousarray(blk["b_o"], dtype=F32), f"init.l{li}.b_o"),
            "ln2_g": aud.check(np.ascontiguousarray(blk["ln2_g"], dtype=F32), f"init.l{li}.ln2_g"),
            "ln2_b": aud.check(np.ascontiguousarray(blk["ln2_b"], dtype=F32), f"init.l{li}.ln2_b"),
            "W1": aud.check(np.ascontiguousarray(blk["W1"], dtype=F32), f"init.l{li}.W1"),
            "b1": aud.check(np.ascontiguousarray(blk["b1"], dtype=F32), f"init.l{li}.b1"),
            "W2": aud.check(np.ascontiguousarray(blk["W2"], dtype=F32), f"init.l{li}.W2"),
            "b2": aud.check(np.ascontiguousarray(blk["b2"], dtype=F32), f"init.l{li}.b2"),
        }
        checked_blocks.append(cb)

    lnf_g_c = aud.check(np.ascontiguousarray(lnf_g, dtype=F32), "init.lnf_g")
    lnf_b_c = aud.check(np.ascontiguousarray(lnf_b, dtype=F32), "init.lnf_b")
    W_pos_c = None
    if W_pos is not None:
        W_pos_c = aud.check(np.ascontiguousarray(W_pos, dtype=F32), "init.W_pos")
    E_c = None
    E_T_c = None
    if E is not None:
        E_c = aud.check(np.ascontiguousarray(E, dtype=F32), "init.E")
        E_T_c = aud.check(np.ascontiguousarray(E_c.T, dtype=F32), "init.E_T")

    mask_cache: Dict[int, np.ndarray] = {}

    def _get_mask(n: int) -> np.ndarray:
        m = mask_cache.get(n)
        if m is None:
            m = np.triu(np.ones((n, n), dtype=np.bool_), k=1)
            mask_cache[n] = m
        return m

    def _forward_cont_impl(x32: np.ndarray) -> np.ndarray:
        aud.check(x32, "fwd.in")
        aud.check_scalar(eps_s, "fwd.eps")
        aud.check_scalar(inv_sqrt_r_s, "fwd.inv_sqrt_r")
        aud.check_scalar(neg_inf_s, "fwd.neg_inf", allow_neg_inf=True)
        B, n, _ = x32.shape
        if W_pos_c is not None:
            pos = aud.check(W_pos_c[:n], "fwd.ape")
            h = aud.check(x32 + pos[None, :, :], "fwd.ape_add")
        else:
            h = x32

        bn = B * n
        mask = _get_mask(n)

        for li, blk in enumerate(checked_blocks):
            u1 = layer_norm_unit_fp32_audited(h, eps_s, aud, axis=-1)
            x1 = aud.check(u1 * blk["ln1_g"][None, None, :] + blk["ln1_b"][None, None, :], f"l{li}.ln1")
            x1_2d = x1.reshape(bn, d)
            qkv = aud.check(
                aud.matmul(x1_2d, blk["W_qkv"], name=f"l{li}.qkv") + blk["b_qkv"][None, :],
                f"l{li}.qkv_b",
            ).reshape(B, n, 3, H_per, r)
            Q = qkv[:, :, 0, :, :].transpose(0, 2, 1, 3)
            K = qkv[:, :, 1, :, :].transpose(0, 2, 1, 3)
            V = qkv[:, :, 2, :, :].transpose(0, 2, 1, 3)

            Kt = K.transpose(0, 1, 3, 2)
            sc = aud.check(
                aud.matmul(Q, Kt, name=f"l{li}.qk") * inv_sqrt_r_s,
                f"l{li}.sc",
            )
            sc_m = aud.check(
                np.where(mask[None, None, :, :], neg_inf_s, sc),
                f"l{li}.scm",
                allow_neg_inf=True,
            )
            probs = softmax_fp32_audited(sc_m, aud, axis=-1)
            ctx = aud.matmul(probs, V, name=f"l{li}.ctx")

            ctx_2d = ctx.transpose(0, 2, 1, 3).reshape(bn, d)
            att_2d = aud.check(
                aud.matmul(ctx_2d, blk["W_o"], name=f"l{li}.o") + blk["b_o"][None, :],
                f"l{li}.att",
            )
            h = aud.check(h + att_2d.reshape(B, n, d), f"l{li}.res1")

            u2 = layer_norm_unit_fp32_audited(h, eps_s, aud, axis=-1)
            x2 = aud.check(u2 * blk["ln2_g"][None, None, :] + blk["ln2_b"][None, None, :], f"l{li}.ln2")
            pre_2d = aud.check(
                aud.matmul(x2.reshape(bn, d), blk["W1"], name=f"l{li}.w1") + blk["b1"][None, :],
                f"l{li}.pre",
            )
            act_2d = gelu_tanh_fp32_audited(pre_2d, aud)
            ffn_2d = aud.check(
                aud.matmul(act_2d, blk["W2"], name=f"l{li}.w2") + blk["b2"][None, :],
                f"l{li}.ffn",
            )
            h = aud.check(h + ffn_2d.reshape(B, n, d), f"l{li}.res2")

        uf = layer_norm_unit_fp32_audited(h, eps_s, aud, axis=-1)
        y_fln = aud.check(uf * lnf_g_c[None, None, :] + lnf_b_c[None, None, :], "fln.out")
        if E_T_c is not None:
            logits_2d = aud.matmul(y_fln.reshape(bn, d), E_T_c, name="lm_head.out")
            return logits_2d.reshape(B, n, cfg.vocab_size)
        return y_fln

    def _forward_disc_impl(ids: np.ndarray) -> np.ndarray:
        assert E_c is not None
        x_emb = aud.check(E_c[ids], "disc.emb")
        return _forward_cont_impl(x_emb)

    def _auditor_ops_impl() -> int:
        return aud.checked_ops

    oracle = BlackBoxRealScaleGPT2FP32Oracle(cfg, _forward_cont_impl, _forward_disc_impl, _auditor_ops_impl)
    truth: Dict[str, object] = {
        "config": cfg,
        "E": E_c,
        "W_pos": W_pos_c,
        "blocks": checked_blocks,
        "lnf_g": lnf_g_c,
        "lnf_b": lnf_b_c,
    }
    return oracle, truth


def build_realscale_gpt2_fp32_target(
    cfg: RealScaleGPT2Config,
    seed: int = 2026,
    *,
    init_regime: str = "gpt2_init",   # "gpt2_init" | "gpt2_heavy_tail" | "unscaled"
    signed_final_gamma: bool = False,
    audit_enabled: bool = True,
    heavy_tail_k_neurons: int = 16,
    heavy_tail_boost: np.float32 = F32(80.0),
) -> Tuple[BlackBoxRealScaleGPT2FP32Oracle, Dict[str, object]]:
    """Construct a real-scale native IEEE-754 FP32 synthetic GPT-2 target."""
    rng = np.random.default_rng(seed)
    d, L, H_per, r, m_per = cfg.d, cfg.L, cfg.H_per, cfg.r, cfg.m_per

    inv_sd = ONE32 / np.sqrt(F32(d), dtype=F32)
    inv_sm = ONE32 / np.sqrt(F32(m_per), dtype=F32)
    res_scale = ONE32 / np.sqrt(F32(2 * L), dtype=F32) if init_regime != "unscaled" else ONE32

    emb_std = F32(0.12)
    E = _rand_f32(rng, (cfg.vocab_size, d), emb_std) if cfg.interface == "logits" else None
    W_pos = _rand_f32(rng, (cfg.max_seq_len, d), F32(0.20)) if cfg.use_ape else None

    blocks: List[Dict[str, np.ndarray]] = []
    for li in range(L):
        ln_g_std = F32(0.15) if init_regime == "gpt2_heavy_tail" else F32(0.08)
        ln1_g = (ONE32 + _rand_f32(rng, (d,), ln_g_std)).astype(F32)
        ln1_b = _rand_f32(rng, (d,), F32(0.08))
        ln2_g = (ONE32 + _rand_f32(rng, (d,), ln_g_std)).astype(F32)
        ln2_b = _rand_f32(rng, (d,), F32(0.08))

        q_std = F32(1.25) * inv_sd
        k_std = F32(1.25) * inv_sd
        v_std = F32(1.00) * inv_sd
        o_std = F32(1.20) * inv_sd * res_scale

        W_Q = _rand_f32(rng, (d, d), q_std)
        W_K = _rand_f32(rng, (d, d), k_std)
        W_V = _rand_f32(rng, (d, d), v_std)
        W_o = _rand_f32(rng, (d, d), o_std)

        b_Q = _rand_f32(rng, (d,), F32(0.15))
        b_K = _rand_f32(rng, (d,), F32(0.15))
        b_V = _rand_f32(rng, (d,), F32(0.10))
        b_o = _rand_f32(rng, (d,), F32(0.06) * res_scale)

        w1_std = F32(1.20) * inv_sd
        w2_std = F32(1.00) * inv_sm * res_scale
        W1 = _rand_f32(rng, (d, m_per), w1_std)
        b1 = _rand_f32(rng, (m_per,), F32(0.20))
        W2 = _rand_f32(rng, (m_per, d), w2_std)
        b2 = _rand_f32(rng, (d,), F32(0.06) * res_scale)

        if init_regime == "gpt2_heavy_tail":
            h_scales = np.exp(_rand_f32(rng, (H_per,), F32(0.35)), dtype=F32)
            for h_i in range(H_per):
                s_h = h_scales[h_i]
                W_V[:, h_i * r : (h_i + 1) * r] = (W_V[:, h_i * r : (h_i + 1) * r] * s_h).astype(F32)
            n_dom_layer = heavy_tail_k_neurons // L + (1 if li < (heavy_tail_k_neurons % L) else 0)
            if n_dom_layer > 0 and n_dom_layer <= m_per:
                idx_dom = rng.choice(m_per, size=n_dom_layer, replace=False)
                boost_s = F32(heavy_tail_boost)
                W2[idx_dom, :] = (W2[idx_dom, :] * boost_s).astype(F32)

        W_qkv = np.concatenate([W_Q, W_K, W_V], axis=1).astype(F32, copy=False)
        b_qkv = np.concatenate([b_Q, b_K, b_V], axis=0).astype(F32, copy=False)

        blocks.append({
            "ln1_g": ln1_g,
            "ln1_b": ln1_b,
            "W_qkv": W_qkv,
            "b_qkv": b_qkv,
            "W_o": W_o,
            "b_o": b_o,
            "ln2_g": ln2_g,
            "ln2_b": ln2_b,
            "W1": W1,
            "b1": b1,
            "W2": W2,
            "b2": b2,
        })

    lnf_g_std = F32(0.25) if init_regime == "gpt2_heavy_tail" else F32(0.12)
    lnf_g = (ONE32 + _rand_f32(rng, (d,), lnf_g_std)).astype(F32)
    if signed_final_gamma:
        signs = np.where(rng.standard_normal(size=(d,), dtype=F32) >= F32(0.0), ONE32, F32(-1.0)).astype(F32)
        lnf_g = (lnf_g * signs).astype(F32)
    lnf_b = _rand_f32(rng, (d,), F32(0.15))

    return _assemble_audited_oracle(cfg, E, W_pos, blocks, lnf_g, lnf_b, audit_enabled=audit_enabled)


def _read_safetensors_fp32(path: Path) -> Dict[str, np.ndarray]:
    """Zero-dependency pure-NumPy reader for IEEE-754 float32 `.safetensors` files."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file: {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: Dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        off0, off1 = meta["data_offsets"]
        buf = memoryview(raw)[data_start + off0 : data_start + off1]
        if dtype_str == "F32":
            arr = np.frombuffer(buf, dtype=F32).reshape(shape).copy()
        elif dtype_str == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(F32)
        else:
            raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for '{name}' (expected F32/F16)")
        tensors[name] = arr
    return tensors


def write_safetensors_fp32(path: Path, tensors: Dict[str, np.ndarray]) -> None:
    """Zero-dependency writer for float32 `.safetensors` (for roundtrip hook verification)."""
    header: Dict[str, object] = {}
    chunks: List[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        arr32 = np.ascontiguousarray(arr, dtype=F32)
        b = arr32.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr32.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        chunks.append(b)
        offset += len(b)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes = header_bytes + (b" " * pad)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)


def load_gpt2_pretrained_fp32(
    checkpoint_path: Union[str, Path],
    *,
    interface: str = "logits",
    H_per: Optional[int] = None,
    audit_enabled: bool = True,
) -> Tuple[BlackBoxRealScaleGPT2FP32Oracle, Dict[str, object]]:
    """Load a real HuggingFace `openai-community/gpt2` (`.safetensors` or `.npz`) checkpoint into
    the exact same strictly audited Native IEEE-754 FP32 zero-leakage oracle.
    """
    p = Path(checkpoint_path)
    if p.suffix == ".safetensors":
        raw_t = _read_safetensors_fp32(p)
    elif p.suffix == ".npz":
        with np.load(p) as data:
            raw_t = {k: np.asarray(data[k], dtype=F32) for k in data.files}
    else:
        raise ValueError(f"Unsupported checkpoint suffix '{p.suffix}' (expected .safetensors or .npz)")

    prefix = "transformer." if "transformer.wte.weight" in raw_t else ""

    def _get(key: str) -> np.ndarray:
        return np.asarray(raw_t[prefix + key], dtype=F32)

    E_full = _get("wte.weight")
    W_pos = _get("wpe.weight")
    vocab_size, d = int(E_full.shape[0]), int(E_full.shape[1])
    max_seq_len = int(W_pos.shape[0])

    L = 0
    while (prefix + f"h.{L}.ln_1.weight") in raw_t:
        L += 1
    if L == 0:
        raise ValueError(f"No GPT-2 transformer blocks found in {p}")

    if H_per is None:
        if d % 64 != 0:
            raise ValueError(f"Cannot infer H_per for d={d}; pass H_per explicitly")
        H_per = d // 64
    r = d // H_per
    m_per = int(_get("h.0.mlp.c_fc.weight").shape[1])

    blocks: List[Dict[str, np.ndarray]] = []
    for li in range(L):
        blocks.append({
            "ln1_g": _get(f"h.{li}.ln_1.weight"),
            "ln1_b": _get(f"h.{li}.ln_1.bias"),
            "W_qkv": _get(f"h.{li}.attn.c_attn.weight"),
            "b_qkv": _get(f"h.{li}.attn.c_attn.bias"),
            "W_o": _get(f"h.{li}.attn.c_proj.weight"),
            "b_o": _get(f"h.{li}.attn.c_proj.bias"),
            "ln2_g": _get(f"h.{li}.ln_2.weight"),
            "ln2_b": _get(f"h.{li}.ln_2.bias"),
            "W1": _get(f"h.{li}.mlp.c_fc.weight"),
            "b1": _get(f"h.{li}.mlp.c_fc.bias"),
            "W2": _get(f"h.{li}.mlp.c_proj.weight"),
            "b2": _get(f"h.{li}.mlp.c_proj.bias"),
        })

    lnf_g = _get("ln_f.weight")
    lnf_b = _get("ln_f.bias")
    cfg = RealScaleGPT2Config(
        d=d,
        L=L,
        H_per=H_per,
        r=r,
        m_per=m_per,
        max_seq_len=max_seq_len,
        vocab_size=vocab_size,
        eps=F32(1e-5),
        use_ape=True,
        activation="gelu_tanh",
        interface=interface,
    )
    E_use = E_full if interface == "logits" else None
    return _assemble_audited_oracle(cfg, E_use, W_pos, blocks, lnf_g, lnf_b, audit_enabled=audit_enabled)
