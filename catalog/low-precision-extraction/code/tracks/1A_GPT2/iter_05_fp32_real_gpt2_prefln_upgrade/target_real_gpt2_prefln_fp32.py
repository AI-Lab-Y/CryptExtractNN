"""Strictly Audited Native IEEE-754 FP32 Online Pre-`ln_f` Oracle for Real Pretrained `openai-community/gpt2`.

Phase-3 Milestone (`iter_05_fp32_real_gpt2_prefln_upgrade`):
  - Input: continuous post-embedding sequence X_0 in R^{B x n x 768} (immediately quantized to
    `np.float32`; official `wpe[:n]` added inside the online model).
  - Output: full 768-dim continuous residual stream X_12 in R^{B x n x 768} right after Layer 11
    (`h.11`) FFN residual addition, BEFORE `ln_f` and `lm_head` (`wte^T`), strictly in `np.float32`.
  - Visible learnable parameters inside oracle: `85,840,896` native F32 params (`wpe` + `h.0..h.11`),
    ~343 MB resident RAM (`wte`, `ln_f.weight`, `ln_f.bias` are not loaded by the online oracle).

Hard P1 Compliance & Resource Envelope:
  - Target parameters, input quantization, ALL internal forward ops, and output are strictly
    Native IEEE-754 FP32 (`np.float32`, 23-bit mantissa), checked at runtime by
    `shared_tools.StrictDtypeAuditor(np.float32)`.
  - Zero `float64`, `math`, `scipy`, `ctypes`, or `>64-bit` libraries anywhere in this file.
  - Mandatory `MANIFEST.json` SHA-256 and byte-size verification against official
    `openai-community/gpt2` cache (`tracks/1A_GPT2/pretrained_cache/gpt2/`).
  - Zero Ground-Truth Leakage: weights live strictly inside a private closure; public oracle
    exposes ONLY `forward_batch`, `forward`, `config`, `auditor`, `calls`, `tokens_queried`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Callable, Dict, List, Tuple, Union

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared_tools.fp32_forward_ops import (
    StrictDtypeAuditor,
    gelu_tanh_fp32_audited,
    layer_norm_unit_fp32_audited,
    softmax_fp32_audited,
)

F32 = np.float32
ZERO32 = F32(0.0)
ONE32 = F32(1.0)
NEG_INF32 = F32(-np.inf)

DEFAULT_GPT2_CACHE_DIR = _HERE.parent / "pretrained_cache" / "gpt2"
ALLOWED_ORACLE_ATTRS = ("config", "auditor", "calls", "tokens_queried", "_run_forward")


def enforce_cpu_cap(max_threads: int = 1) -> None:
    """Enforce hard CPU thread ceiling (1 core, strictly <= 2 cores) across BLAS/OpenMP backends."""
    val = str(int(max_threads))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = val


@dataclass(frozen=True)
class RealGPT2PreFLNConfig:
    d: int = 768
    L: int = 12
    H_per: int = 12
    r: int = 64
    m_per: int = 3072
    max_seq_len: int = 1024
    eps: np.float32 = F32(1e-5)
    interface: str = "pre_ln_f"

    @property
    def p(self) -> int:
        return self.d - 1

    @property
    def total_heads(self) -> int:
        return self.L * self.H_per

    @property
    def total_neurons(self) -> int:
        return self.L * self.m_per


def verify_gpt2_manifest(cache_dir: Union[str, Path] = DEFAULT_GPT2_CACHE_DIR) -> Dict[str, object]:
    """Verify official unmodified `openai-community/gpt2` files against MANIFEST.json (bytes + SHA-256)."""
    cdir = Path(cache_dir)
    manifest_path = cdir / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing MANIFEST.json at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked: Dict[str, object] = {}
    for fname, meta in manifest["files"].items():
        fpath = cdir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing cached weight file: {fpath}")
        nbytes = fpath.stat().st_size
        if nbytes != int(meta["bytes"]):
            raise ValueError(f"Byte-size mismatch for {fname}: got {nbytes}, expected {meta['bytes']}")
        h = hashlib.sha256()
        with fpath.open("rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest()
        if digest != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {fname}: got {digest}, expected {meta['sha256']}")
        checked[fname] = {"bytes": nbytes, "sha256": digest, "verified": True}
    return {
        "model_id": manifest["model_id"],
        "commit_sha": manifest["commit_sha"],
        "files": checked,
    }


def _stream_safetensors_prefln_fp32(path: Path) -> Dict[str, np.ndarray]:
    """Memory-slim streaming pure-NumPy reader loading ONLY `wpe` + `h.0..h.11` native F32 tensors."""
    tensors: Dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if (
                name.endswith(".attn.bias")
                or name.endswith(".attn.masked_bias")
                or name.endswith("wte.weight")
                or name.endswith("ln_f.weight")
                or name.endswith("ln_f.bias")
            ):
                continue
            dtype_str = meta["dtype"]
            if dtype_str != "F32":
                raise ValueError(f"Expected native F32 tensor for '{name}', got '{dtype_str}'")
            shape = tuple(meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw_bytes = f.read(off1 - off0)
            arr = np.frombuffer(raw_bytes, dtype=F32).reshape(shape).copy()
            tensors[name] = np.ascontiguousarray(arr, dtype=F32)
    return tensors


class RealGPT2PreFLNFP32Oracle:
    """Strictly audited Native IEEE-754 FP32 zero-leakage pre-`ln_f` oracle for real `openai-community/gpt2`."""

    def __init__(
        self,
        config: RealGPT2PreFLNConfig,
        auditor: StrictDtypeAuditor,
        forward_fn: Callable[[np.ndarray], np.ndarray],
    ):
        self.config = config
        self.auditor = auditor
        self._run_forward = forward_fn
        self.calls: int = 0
        self.tokens_queried: int = 0

    @property
    def auditor_ops(self) -> int:
        return int(self.auditor.checked_ops)

    def forward_batch(self, x_cont: np.ndarray) -> np.ndarray:
        """Evaluate a batch of continuous post-embedding sequences (B, n, 768) -> X_12 (B, n, 768) in float32."""
        x32 = np.asarray(x_cont, dtype=F32)
        if x32.ndim == 2:
            x32 = x32[None, :, :]
        if x32.ndim != 3 or x32.shape[2] != self.config.d:
            raise ValueError(f"Expected shape (B, n, {self.config.d}), got {x32.shape}")
        if x32.shape[1] > self.config.max_seq_len:
            raise ValueError(f"Sequence length {x32.shape[1]} exceeds max_seq_len={self.config.max_seq_len}")
        x32 = np.ascontiguousarray(x32, dtype=F32)
        self.auditor.check(x32, "oracle.input_quantized_fp32")
        out = self._run_forward(x32)
        self.auditor.check(out, "oracle.output_pre_lnf_fp32")
        self.calls += int(x32.shape[0])
        self.tokens_queried += int(x32.shape[0] * x32.shape[1])
        return out

    def forward(self, x_cont: np.ndarray) -> np.ndarray:
        """Evaluate a single sequence (n, 768) -> X_12 (n, 768) strictly in float32."""
        return self.forward_batch(np.asarray(x_cont, dtype=F32)[None, :, :])[0]


def load_real_gpt2_prefln_oracle_fp32(
    cache_dir: Union[str, Path] = DEFAULT_GPT2_CACHE_DIR,
    *,
    verify_manifest: bool = True,
    audit_enabled: bool = True,
) -> RealGPT2PreFLNFP32Oracle:
    """Load unmodified official `openai-community/gpt2` backbone (`wpe` + `h.0..h.11`) into a zero-leakage FP32 oracle."""
    cdir = Path(cache_dir)
    if verify_manifest:
        verify_gpt2_manifest(cdir)
    cfg_raw = json.loads((cdir / "config.json").read_text(encoding="utf-8"))
    if cfg_raw.get("activation_function") != "gelu_new":
        raise ValueError(f"Expected gelu_new, got {cfg_raw.get('activation_function')}")

    raw_t = _stream_safetensors_prefln_fp32(cdir / "model.safetensors")
    prefix = "transformer." if "transformer.wpe.weight" in raw_t else ""

    def _pop(key: str) -> np.ndarray:
        return np.ascontiguousarray(raw_t.pop(prefix + key), dtype=F32)

    W_pos = _pop("wpe.weight")

    d = int(cfg_raw["n_embd"])
    L = int(cfg_raw["n_layer"])
    H_per = int(cfg_raw["n_head"])
    r = d // H_per
    m_per = int(cfg_raw.get("n_inner") or (4 * d))
    max_seq_len = int(cfg_raw["n_positions"])
    eps_s = F32(cfg_raw["layer_norm_epsilon"])

    cfg = RealGPT2PreFLNConfig(
        d=d,
        L=L,
        H_per=H_per,
        r=r,
        m_per=m_per,
        max_seq_len=max_seq_len,
        eps=eps_s,
        interface="pre_ln_f",
    )

    blocks_priv: List[Tuple[np.ndarray, ...]] = []
    for li in range(L):
        blocks_priv.append((
            _pop(f"h.{li}.ln_1.weight"),
            _pop(f"h.{li}.ln_1.bias"),
            _pop(f"h.{li}.attn.c_attn.weight"),
            _pop(f"h.{li}.attn.c_attn.bias"),
            _pop(f"h.{li}.attn.c_proj.weight"),
            _pop(f"h.{li}.attn.c_proj.bias"),
            _pop(f"h.{li}.ln_2.weight"),
            _pop(f"h.{li}.ln_2.bias"),
            _pop(f"h.{li}.mlp.c_fc.weight"),
            _pop(f"h.{li}.mlp.c_fc.bias"),
            _pop(f"h.{li}.mlp.c_proj.weight"),
            _pop(f"h.{li}.mlp.c_proj.bias"),
        ))
    if raw_t:
        raise RuntimeError(f"Unexpected leftover tensors: {sorted(raw_t.keys())}")

    auditor = StrictDtypeAuditor(F32, enabled=audit_enabled)
    auditor.check(W_pos, "param.wpe")
    for li, bt in enumerate(blocks_priv):
        for bi, arr in enumerate(bt):
            auditor.check(arr, f"param.h{li}.{bi}")

    inv_sqrt_r_s = F32(ONE32 / np.sqrt(F32(r), dtype=F32))
    auditor.check_scalar(eps_s, "const.eps")
    auditor.check_scalar(inv_sqrt_r_s, "const.inv_sqrt_r")
    auditor.check_scalar(NEG_INF32, "const.neg_inf", allow_neg_inf=True)

    mask_cache: Dict[int, np.ndarray] = {}

    def _get_mask(n: int) -> np.ndarray:
        m = mask_cache.get(n)
        if m is None:
            m = np.triu(np.ones((n, n), dtype=np.bool_), k=1)
            mask_cache[n] = m
        return m

    def _run_forward(x32: np.ndarray) -> np.ndarray:
        B, n, _ = x32.shape
        bn = B * n
        pos = auditor.check(W_pos[:n], "ape.slice")
        h = auditor.check(x32 + pos[None, :, :], "ape.add")

        mask = _get_mask(n) if n > 1 else None
        for li in range(L):
            ln1_g, ln1_b, W_qkv, b_qkv, W_o, b_o, ln2_g, ln2_b, W1, b1, W2, b2 = blocks_priv[li]

            u1 = layer_norm_unit_fp32_audited(h, eps_s, auditor, axis=-1)
            x1 = auditor.check(u1 * ln1_g[None, None, :] + ln1_b[None, None, :], f"L{li}.ln1")
            qkv = auditor.check(
                auditor.matmul(x1.reshape(bn, d), W_qkv, name=f"L{li}.qkv") + b_qkv[None, :],
                f"L{li}.qkv_b",
            ).reshape(B, n, 3, H_per, r)

            if n == 1:
                ctx = qkv[:, 0, 2, :, :].reshape(bn, d)
            else:
                Q = qkv[:, :, 0, :, :].transpose(0, 2, 1, 3)
                K = qkv[:, :, 1, :, :].transpose(0, 2, 1, 3)
                V = qkv[:, :, 2, :, :].transpose(0, 2, 1, 3)
                scores = auditor.check(
                    auditor.matmul(Q, K.transpose(0, 1, 3, 2), name=f"L{li}.attn.qk") * inv_sqrt_r_s,
                    f"L{li}.attn.scale",
                )
                scores_m = auditor.check(
                    np.where(mask[None, None, :, :], NEG_INF32, scores),
                    f"L{li}.attn.masked",
                    allow_neg_inf=True,
                )
                P_att = softmax_fp32_audited(scores_m, auditor, axis=-1)
                ctx = auditor.matmul(P_att, V, name=f"L{li}.attn.pv").transpose(0, 2, 1, 3).reshape(bn, d)

            ao = auditor.check(
                auditor.matmul(ctx, W_o, name=f"L{li}.attn.o") + b_o[None, :],
                f"L{li}.attn.o_b",
            ).reshape(B, n, d)
            h = auditor.check(h + ao, f"L{li}.attn.res")

            u2 = layer_norm_unit_fp32_audited(h, eps_s, auditor, axis=-1)
            x2 = auditor.check(u2 * ln2_g[None, None, :] + ln2_b[None, None, :], f"L{li}.ln2")
            f1 = auditor.check(
                auditor.matmul(x2.reshape(bn, d), W1, name=f"L{li}.ffn.w1") + b1[None, :],
                f"L{li}.ffn.w1_b",
            )
            act = gelu_tanh_fp32_audited(f1, auditor)
            fo = auditor.check(
                auditor.matmul(act, W2, name=f"L{li}.ffn.w2") + b2[None, :],
                f"L{li}.ffn.w2_b",
            ).reshape(B, n, d)
            h = auditor.check(h + fo, f"L{li}.ffn.res")

        return h

    return RealGPT2PreFLNFP32Oracle(cfg, auditor, _run_forward)
