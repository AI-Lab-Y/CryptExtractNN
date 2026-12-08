"""Strictly Audited Native IEEE-754 FP64 Online Oracle for Real EleutherAI/pythia-70m.

Track 1B-70M (`tracks/1B-70M`).
Faithfully implements official HuggingFace `EleutherAI/pythia-70m` (`GPTNeoXForCausalLM`,
commit `a39f36b100fe8a5377810d56c3f4789b9c53ac42`) under the pre-Final-LN backbone interface
`X_0 -> X_6` (aligned with Track 1B Phase-4 and Archive/deep-transformer-extraction.pdf):
  - L = 6 layers, d = 512 (p = 511), H_l = 8 heads/layer (H = 48 total, r = 64).
  - Interleaved per-head `query_key_value` layout `[8, 192]` (rows `h*3r : h*3r+r` = Q,
    `+r:+2r` = K, `+2r:+3r` = V).
  - 8-frequency `rotate_half` Partial RoPE on first `rotary_ndims = 16` dims (`[:8]` paired
    with `[8:16]`, `inv_freq = 1 / 10000^(arange(0, 16, 2) / 16)` generated analytically in
    IEEE-754 FP64, 48 static dims).
  - Parallel residual (`ffn + att + states`) with dual independent Pre-LN (`eps = 1e-5`),
    full biases, exact IEEE-754 FP64 GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`), m_l = 2048
    (m = 12,288 total).
  - Interface: post-embedding continuous input `(B, n, 512)` quantized to `np.float64` ->
    pre-Final-LN residual stream `X_6` `(B, n, 512)` in native IEEE-754 `np.float64`.
  - Only the 72 learnable backbone tensors (`18,914,304` raw params) are retained inside the
    private closure; `embed_in`, `final_layer_norm`, `embed_out`, and the 18 non-learnable
    buffer tensors are NOT retained in the online oracle.

Compliance Guarantees (AGENTS.md §2-3 & TRACK_SPEC.md §2):
  - 100% native IEEE-754 `FP64` (52-bit mantissa) across loaded weights (exact lossless upcast
    from stored F16 learnable weights), input quantization, all internal forward ops, and outputs.
  - Passes `audit_static_ast(..., mode="fp64", forbid_scipy=True)` with ZERO violations.
  - Supports both `backend="numpy"` (per-op `StrictDtypeAuditor(np.float64)`) and
    `backend="torch_cpu"` (per-op `torch.float64` dtype + finiteness assertions), verified to
    match to machine epsilon (~1e-15).
  - Zero ground-truth leakage: all real weights live strictly inside a private closure.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from shared_tools.fp32_forward_ops import StrictDtypeAuditor

F64 = np.float64
ZERO64 = F64(0.0)
ONE64 = F64(1.0)
HALF64 = F64(0.5)
TWO64 = F64(2.0)
NEG_INF64 = F64(-np.inf)

EXPECTED_CONFIG_SHA256 = (
    "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43"
)
EXPECTED_SAFETENSORS_SHA256 = (
    "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"
)


@dataclass(frozen=True)
class RealPythia70MConfig:
    model_id: str = "EleutherAI/pythia-70m"
    commit_sha: str = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
    d: int = 512
    layers: int = 6
    heads_per_layer: int = 8
    units_per_layer: int = 2048
    head_dim: int = 64
    rotary_ndims: int = 16
    rotary_emb_base: float = 10000.0
    epsilon: float = 1e-5
    vocab_size: int = 50304
    max_position_embeddings: int = 2048
    use_parallel_residual: bool = True
    tie_word_embeddings: bool = False
    output_mode: str = "pre_final_ln"
    backend: str = "numpy"

    def __post_init__(self) -> None:
        if self.output_mode != "pre_final_ln":
            raise ValueError(f"Unsupported output_mode: {self.output_mode}")
        if self.backend not in ("numpy", "torch_cpu", "torch_cuda"):
            raise ValueError(f"Unsupported backend: {self.backend}")

    @property
    def p(self) -> int:
        return self.d - 1

    @property
    def head_count(self) -> int:
        return self.layers * self.heads_per_layer

    @property
    def unit_count(self) -> int:
        return self.layers * self.units_per_layer

    @property
    def rotary_pairs(self) -> int:
        return self.rotary_ndims // 2

    @property
    def static_dim(self) -> int:
        return self.head_dim - self.rotary_ndims

    @property
    def output_dim(self) -> int:
        return self.d

    def as_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["p"] = self.p
        out["head_count"] = self.head_count
        out["unit_count"] = self.unit_count
        out["rotary_pairs"] = self.rotary_pairs
        out["static_dim"] = self.static_dim
        out["output_dim"] = self.output_dim
        return out


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_pythia70m_weights_sha256(weights_dir: Union[str, Path]) -> Dict[str, str]:
    wdir = Path(weights_dir)
    cfg_sha = compute_sha256(wdir / "config.json")
    st_sha = compute_sha256(wdir / "model.safetensors")
    if cfg_sha != EXPECTED_CONFIG_SHA256:
        raise ValueError(
            f"config.json SHA-256 mismatch: got {cfg_sha}, expected {EXPECTED_CONFIG_SHA256}"
        )
    if st_sha != EXPECTED_SAFETENSORS_SHA256:
        raise ValueError(
            f"model.safetensors SHA-256 mismatch: got {st_sha}, expected {EXPECTED_SAFETENSORS_SHA256}"
        )
    return {"config.json": cfg_sha, "model.safetensors": st_sha}


def _is_buffer_tensor_name(name: str) -> bool:
    return (
        name.endswith(".attention.bias")
        or name.endswith(".attention.masked_bias")
        or name.endswith(".attention.rotary_emb.inv_freq")
    )


def _read_backbone_safetensors_as_fp64(
    safetensors_path: Path, aud: StrictDtypeAuditor
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Pure-NumPy safetensors reader loading ONLY the 6-layer backbone learnable tensors in FP64."""
    with safetensors_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        raw = f.read()

    tensors: Dict[str, np.ndarray] = {}
    total_tensors = 0
    learnable_tensors = 0
    learnable_params = 0
    buffer_tensors = 0
    backbone_tensors = 0
    backbone_params = 0

    for name, info in header.items():
        if name == "__metadata__":
            continue
        total_tensors += 1
        dt = info["dtype"]
        shape = tuple(int(s) for s in info["shape"])
        numel = int(np.prod(shape)) if shape else 1
        if _is_buffer_tensor_name(name):
            buffer_tensors += 1
            continue
        learnable_tensors += 1
        learnable_params += numel
        if not name.startswith("gpt_neox.layers."):
            continue
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = memoryview(raw)[start:end]
        if dt == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(F64, copy=True)
        elif dt == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).astype(F64, copy=True)
        elif dt == "F64":
            arr = np.frombuffer(buf, dtype=F64).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype '{dt}' for tensor '{name}'")
        tensors[name] = aud.check(arr, f"load.{name}")
        backbone_tensors += 1
        backbone_params += numel

    stats = {
        "total_tensors": total_tensors,
        "learnable_tensors": learnable_tensors,
        "learnable_params": learnable_params,
        "buffer_tensors": buffer_tensors,
        "backbone_tensors": backbone_tensors,
        "backbone_params": backbone_params,
    }
    if learnable_tensors != 76 or learnable_params != 70426624:
        raise ValueError(f"Unexpected Pythia-70M learnable tensor stats: {stats}")
    if backbone_tensors != 72 or backbone_params != 18914304:
        raise ValueError(f"Unexpected Pythia-70M backbone tensor stats: {stats}")
    return tensors, stats


def _layer_norm_unit_fp64_audited(
    x: np.ndarray, eps_s: np.float64, aud: StrictDtypeAuditor, axis: int = -1
) -> np.ndarray:
    aud.check(x, "ln64.in")
    aud.check_scalar(eps_s, "ln64.eps")
    mu = aud.mean(x, axis=axis, keepdims=True, name="ln64.mean")
    c = aud.check(x - mu, "ln64.centered")
    c_sq = aud.check(c * c, "ln64.c_sq")
    var = aud.mean(c_sq, axis=axis, keepdims=True, name="ln64.var")
    var_eps = aud.check(var + eps_s, "ln64.var_eps")
    std = aud.check(np.sqrt(var_eps, dtype=F64), "ln64.sqrt")
    out = c / std
    return aud.check(out, "ln64.out")


def _softmax_fp64_audited(
    logits: np.ndarray, aud: StrictDtypeAuditor, axis: int = -1
) -> np.ndarray:
    aud.check(logits, "sm64.in", allow_neg_inf=True)
    m = aud.check(np.max(logits, axis=axis, keepdims=True), "sm64.max")
    shifted = aud.check(logits - m, "sm64.shifted", allow_neg_inf=True)
    ex = aud.check(np.exp(shifted, dtype=F64), "sm64.exp")
    denom = aud.sum(ex, axis=axis, keepdims=True, name="sm64.denom")
    out = ex / denom
    return aud.check(out, "sm64.out")


def _gelu_exact_fp64_audited(x: np.ndarray, aud: StrictDtypeAuditor) -> np.ndarray:
    """Vectorized IEEE-754 float64 exact GELU via torch.special.erf on float64."""
    aud.check(x, "gelu64.in")
    inv_sqrt2 = aud.check_scalar(ONE64 / np.sqrt(TWO64, dtype=F64), "gelu64.inv_sqrt2")
    scaled = aud.check(x * inv_sqrt2, "gelu64.scaled")
    t_in = torch.from_numpy(np.ascontiguousarray(scaled))
    if t_in.dtype != torch.float64:
        raise TypeError(f"[DtypeAudit] torch erf input dtype={t_in.dtype}, expected torch.float64")
    t_erf = torch.special.erf(t_in)
    if t_erf.dtype != torch.float64:
        raise TypeError(f"[DtypeAudit] torch erf output dtype={t_erf.dtype}, expected torch.float64")
    e = aud.check(t_erf.numpy(), "gelu64.erf")
    out = HALF64 * x * (ONE64 + e)
    return aud.check(out, "gelu64.out")


class TorchFP64Auditor:
    """Per-op IEEE-754 float64 dtype & finiteness auditor for torch.float64 online forward."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.checked_ops = 0

    def check(
        self, t: torch.Tensor, name: str = "", *, allow_neg_inf: bool = False
    ) -> torch.Tensor:
        if not self.enabled:
            return t
        if not isinstance(t, torch.Tensor) or t.dtype != torch.float64:
            raise TypeError(
                f"[TorchFP64Audit] SILENT CAST at '{name}': "
                f"got {getattr(t, 'dtype', type(t))}, expected torch.float64"
            )
        if allow_neg_inf:
            if bool(torch.isnan(t).any()) or bool(torch.isposinf(t).any()):
                raise FloatingPointError(f"[TorchFP64Audit] '{name}' contains NaN or +Inf")
        else:
            if not bool(torch.isfinite(t).all()):
                raise FloatingPointError(f"[TorchFP64Audit] '{name}' contains non-finite values")
        self.checked_ops += 1
        return t


class RealPythia70MFP64Oracle:
    """Closure-encapsulated native IEEE-754 float64 pre-Final-LN oracle for EleutherAI/pythia-70m."""

    def __init__(
        self,
        weights_dir: Union[str, Path],
        *,
        backend: str = "numpy",
        audit_enabled: bool = True,
        verify_sha256: bool = True,
    ) -> None:
        wdir = Path(weights_dir)
        sha_info: Optional[Dict[str, str]] = None
        if verify_sha256:
            sha_info = verify_pythia70m_weights_sha256(wdir)

        cfg_json = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
        d = int(cfg_json["hidden_size"])
        L = int(cfg_json["num_hidden_layers"])
        H_l = int(cfg_json["num_attention_heads"])
        m_l = int(cfg_json["intermediate_size"])
        r = d // H_l
        rot_ndims = int(round(float(cfg_json["rotary_pct"]) * float(r)))

        config = RealPythia70MConfig(
            d=d,
            layers=L,
            heads_per_layer=H_l,
            units_per_layer=m_l,
            head_dim=r,
            rotary_ndims=rot_ndims,
            rotary_emb_base=float(cfg_json["rotary_emb_base"]),
            epsilon=float(cfg_json["layer_norm_eps"]),
            vocab_size=int(cfg_json["vocab_size"]),
            max_position_embeddings=int(cfg_json["max_position_embeddings"]),
            use_parallel_residual=bool(cfg_json["use_parallel_residual"]),
            tie_word_embeddings=bool(cfg_json["tie_word_embeddings"]),
            output_mode="pre_final_ln",
            backend=backend,
        )
        if not config.use_parallel_residual:
            raise ValueError("Expected use_parallel_residual=True for Pythia-70M")

        self.config = config
        self.auditor = StrictDtypeAuditor(np.float64, enabled=audit_enabled)
        self.torch_auditor = TorchFP64Auditor(enabled=audit_enabled)
        self.calls = 0
        self.tokens_queried = 0
        self.sha256 = sha_info

        aud = self.auditor
        taud = self.torch_auditor
        tensors, load_stats = _read_backbone_safetensors_as_fp64(
            wdir / "model.safetensors", aud
        )
        self.load_stats = load_stats

        packed_np = []
        for idx in range(L):
            pfx = f"gpt_neox.layers.{idx}"
            packed_np.append({
                "ag": aud.check(tensors[f"{pfx}.input_layernorm.weight"], f"w.l{idx}.ag"),
                "ab": aud.check(tensors[f"{pfx}.input_layernorm.bias"], f"w.l{idx}.ab"),
                "fg": aud.check(tensors[f"{pfx}.post_attention_layernorm.weight"], f"w.l{idx}.fg"),
                "fb": aud.check(tensors[f"{pfx}.post_attention_layernorm.bias"], f"w.l{idx}.fb"),
                "qkv_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.attention.query_key_value.weight"].T),
                    f"w.l{idx}.qkv_w_T",
                ),
                "qkv_b": aud.check(
                    tensors[f"{pfx}.attention.query_key_value.bias"], f"w.l{idx}.qkv_b"
                ),
                "dense_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.attention.dense.weight"].T),
                    f"w.l{idx}.dense_w_T",
                ),
                "dense_b": aud.check(
                    tensors[f"{pfx}.attention.dense.bias"], f"w.l{idx}.dense_b"
                ),
                "fc_in_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.mlp.dense_h_to_4h.weight"].T),
                    f"w.l{idx}.fc_in_w_T",
                ),
                "fc_in_b": aud.check(
                    tensors[f"{pfx}.mlp.dense_h_to_4h.bias"], f"w.l{idx}.fc_in_b"
                ),
                "fc_out_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.mlp.dense_4h_to_h.weight"].T),
                    f"w.l{idx}.fc_out_w_T",
                ),
                "fc_out_b": aud.check(
                    tensors[f"{pfx}.mlp.dense_4h_to_h.bias"], f"w.l{idx}.fc_out_b"
                ),
            })
        tensors.clear()

        eps = aud.check_scalar(F64(config.epsilon), "c.eps")
        inv_sqrt_r = aud.check_scalar(ONE64 / np.sqrt(F64(r), dtype=F64), "c.inv_sr")
        inv_sqrt2 = aud.check_scalar(ONE64 / np.sqrt(TWO64, dtype=F64), "c.inv_s2")
        half_rot = rot_ndims // 2
        rot_idx = aud.check(np.arange(0, rot_ndims, 2, dtype=F64), "rope.idx")
        rot_exp = aud.check(rot_idx / F64(rot_ndims), "rope.exp")
        inv_freq = aud.check(
            ONE64 / np.power(F64(config.rotary_emb_base), rot_exp, dtype=F64),
            "rope.inv_freq",
        )
        max_pos = config.max_position_embeddings
        pos_all = aud.check(np.arange(max_pos, dtype=F64), "rope.pos_all")
        freqs_all = aud.check(np.outer(pos_all, inv_freq), "rope.freqs_all")
        emb_all = aud.check(np.concatenate([freqs_all, freqs_all], axis=-1), "rope.emb_all")
        cos_cache_np = aud.check(np.cos(emb_all, dtype=F64), "rope.cos_cache")
        sin_cache_np = aud.check(np.sin(emb_all, dtype=F64), "rope.sin_cache")

        if backend == "numpy":
            def _run_forward(inputs_bnd: np.ndarray) -> np.ndarray:
                states = aud.check(inputs_bnd, "fwd.in")
                if states.ndim != 3 or states.shape[2] != d:
                    raise ValueError(f"Expected shape (B, n, {d}), got {states.shape}")
                B_sz, n, _ = states.shape
                if n > max_pos:
                    raise ValueError(
                        f"Sequence length {n} exceeds max_position_embeddings={max_pos}"
                    )

                mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
                cos_n = cos_cache_np[:n][None, None, :, :] if n > 1 else None
                sin_n = sin_cache_np[:n][None, None, :, :] if n > 1 else None

                for ly in packed_np:
                    base = _layer_norm_unit_fp64_audited(states, eps, aud, axis=2)

                    za = aud.check(base * ly["ag"] + ly["ab"], "ln.za")
                    qkv = aud.check(
                        aud.matmul(za, ly["qkv_w_T"], "att.qkv_mm") + ly["qkv_b"],
                        "att.qkv",
                    )
                    qkv_h = qkv.reshape(B_sz, n, H_l, 3 * r)
                    if n == 1:
                        v_only = aud.check(qkv_h[:, :, :, 2 * r :], "att.v1")
                        ctx_m = v_only.reshape(B_sz, n, d)
                    else:
                        q = aud.check(qkv_h[:, :, :, :r].transpose(0, 2, 1, 3), "att.q")
                        k = aud.check(qkv_h[:, :, :, r : 2 * r].transpose(0, 2, 1, 3), "att.k")
                        v = aud.check(qkv_h[:, :, :, 2 * r :].transpose(0, 2, 1, 3), "att.v")

                        q_rot = q[:, :, :, :rot_ndims]
                        q_pass = q[:, :, :, rot_ndims:]
                        k_rot = k[:, :, :, :rot_ndims]
                        k_pass = k[:, :, :, rot_ndims:]

                        q_half = aud.check(
                            np.concatenate(
                                [-q_rot[:, :, :, half_rot:], q_rot[:, :, :, :half_rot]],
                                axis=-1,
                            ),
                            "rope.q_half",
                        )
                        k_half = aud.check(
                            np.concatenate(
                                [-k_rot[:, :, :, half_rot:], k_rot[:, :, :, :half_rot]],
                                axis=-1,
                            ),
                            "rope.k_half",
                        )
                        q_emb = aud.check(q_rot * cos_n + q_half * sin_n, "rope.q_emb")
                        k_emb = aud.check(k_rot * cos_n + k_half * sin_n, "rope.k_emb")

                        q_full = aud.check(
                            np.concatenate([q_emb, q_pass], axis=-1), "rope.q_full"
                        )
                        k_full = aud.check(
                            np.concatenate([k_emb, k_pass], axis=-1), "rope.k_full"
                        )

                        scores = aud.check(
                            aud.matmul(q_full, k_full.transpose(0, 1, 3, 2), "att.qk_mm")
                            * inv_sqrt_r,
                            "att.scores",
                        )
                        scores[:, :, mask] = NEG_INF64
                        aud.check(scores, "att.masked", allow_neg_inf=True)
                        w = _softmax_fp64_audited(scores, aud, axis=3)
                        ctx = aud.matmul(w, v, "att.ctx_mm")
                        ctx_m = aud.check(
                            ctx.transpose(0, 2, 1, 3).reshape(B_sz, n, d), "att.merge"
                        )

                    att = aud.check(
                        aud.matmul(ctx_m, ly["dense_w_T"], "att.o_mm") + ly["dense_b"],
                        "att.out",
                    )

                    zf = aud.check(base * ly["fg"] + ly["fb"], "ln.zf")
                    pre = aud.check(
                        aud.matmul(zf, ly["fc_in_w_T"], "ffn.pre_mm") + ly["fc_in_b"],
                        "ffn.pre",
                    )
                    act = _gelu_exact_fp64_audited(pre, aud)
                    ffn = aud.check(
                        aud.matmul(act, ly["fc_out_w_T"], "ffn.out_mm") + ly["fc_out_b"],
                        "ffn.out",
                    )

                    states = aud.check(ffn + att + states, "res.add")

                return aud.check(states, "fwd.out")

            self._run_forward = _run_forward
        else:
            dev = torch.device("cuda" if backend == "torch_cuda" else "cpu")
            packed_t = []
            for idx, ly in enumerate(packed_np):
                packed_t.append({
                    k: taud.check(
                        torch.tensor(v, dtype=torch.float64, device=dev),
                        f"tw.l{idx}.{k}",
                    )
                    for k, v in ly.items()
                })
            packed_np.clear()
            cos_cache_t = taud.check(
                torch.tensor(cos_cache_np, dtype=torch.float64, device=dev),
                "trope.cos_cache",
            )
            sin_cache_t = taud.check(
                torch.tensor(sin_cache_np, dtype=torch.float64, device=dev),
                "trope.sin_cache",
            )
            eps_val = float(eps)
            inv_sr_val = float(inv_sqrt_r)
            inv_s2_val = float(inv_sqrt2)
            mask_cache: Dict[int, torch.Tensor] = {}

            def _run_forward(inputs_bnd: np.ndarray) -> np.ndarray:
                aud.check(inputs_bnd, "fwd.in")
                if inputs_bnd.ndim != 3 or inputs_bnd.shape[2] != d:
                    raise ValueError(f"Expected shape (B, n, {d}), got {inputs_bnd.shape}")
                B_sz, n, _ = inputs_bnd.shape
                if n > max_pos:
                    raise ValueError(
                        f"Sequence length {n} exceeds max_position_embeddings={max_pos}"
                    )

                with torch.no_grad():
                    states = taud.check(
                        torch.from_numpy(np.ascontiguousarray(inputs_bnd)).to(
                            device=dev, dtype=torch.float64
                        ),
                        "tfwd.in",
                    )
                    if n > 1:
                        mask = mask_cache.get(n)
                        if mask is None:
                            mask = torch.triu(
                                torch.ones((n, n), dtype=torch.bool, device=dev), diagonal=1
                            )
                            mask_cache[n] = mask
                        cos_n = cos_cache_t[:n].view(1, 1, n, rot_ndims)
                        sin_n = sin_cache_t[:n].view(1, 1, n, rot_ndims)
                    else:
                        mask = None
                        cos_n = None
                        sin_n = None

                    for ly in packed_t:
                        mu = taud.check(states.mean(dim=2, keepdim=True), "tln.mean")
                        c = taud.check(states - mu, "tln.c")
                        var = taud.check((c * c).mean(dim=2, keepdim=True), "tln.var")
                        base = taud.check(c * torch.rsqrt(var + eps_val), "tln.base")

                        za = taud.check(base * ly["ag"] + ly["ab"], "tln.za")
                        qkv = taud.check(torch.matmul(za, ly["qkv_w_T"]) + ly["qkv_b"], "tatt.qkv")
                        qkv_h = qkv.view(B_sz, n, H_l, 3 * r)
                        if n == 1:
                            ctx_m = taud.check(
                                qkv_h[:, :, :, 2 * r :].reshape(B_sz, n, d), "tatt.v1"
                            )
                        else:
                            q = taud.check(qkv_h[:, :, :, :r].permute(0, 2, 1, 3), "tatt.q")
                            k = taud.check(
                                qkv_h[:, :, :, r : 2 * r].permute(0, 2, 1, 3), "tatt.k"
                            )
                            v = taud.check(
                                qkv_h[:, :, :, 2 * r :].permute(0, 2, 1, 3), "tatt.v"
                            )

                            q_rot = q[:, :, :, :rot_ndims]
                            q_pass = q[:, :, :, rot_ndims:]
                            k_rot = k[:, :, :, :rot_ndims]
                            k_pass = k[:, :, :, rot_ndims:]

                            q_half = taud.check(
                                torch.cat(
                                    [-q_rot[:, :, :, half_rot:], q_rot[:, :, :, :half_rot]],
                                    dim=-1,
                                ),
                                "trope.q_half",
                            )
                            k_half = taud.check(
                                torch.cat(
                                    [-k_rot[:, :, :, half_rot:], k_rot[:, :, :, :half_rot]],
                                    dim=-1,
                                ),
                                "trope.k_half",
                            )
                            q_emb = taud.check(q_rot * cos_n + q_half * sin_n, "trope.q_emb")
                            k_emb = taud.check(k_rot * cos_n + k_half * sin_n, "trope.k_emb")

                            q_full = taud.check(torch.cat([q_emb, q_pass], dim=-1), "trope.q_full")
                            k_full = taud.check(torch.cat([k_emb, k_pass], dim=-1), "trope.k_full")

                            scores = taud.check(
                                torch.matmul(q_full, k_full.transpose(-2, -1)) * inv_sr_val,
                                "tatt.scores",
                            )
                            scores = scores.masked_fill(mask, float("-inf"))
                            taud.check(scores, "tatt.masked", allow_neg_inf=True)
                            w = taud.check(torch.softmax(scores, dim=-1), "tatt.sm")
                            ctx = taud.check(torch.matmul(w, v), "tatt.ctx")
                            ctx_m = taud.check(
                                ctx.permute(0, 2, 1, 3).reshape(B_sz, n, d), "tatt.merge"
                            )

                        att = taud.check(
                            torch.matmul(ctx_m, ly["dense_w_T"]) + ly["dense_b"], "tatt.out"
                        )

                        zf = taud.check(base * ly["fg"] + ly["fb"], "tln.zf")
                        pre = taud.check(
                            torch.matmul(zf, ly["fc_in_w_T"]) + ly["fc_in_b"], "tffn.pre"
                        )
                        act = taud.check(
                            0.5 * pre * (1.0 + torch.special.erf(pre * inv_s2_val)), "tffn.act"
                        )
                        ffn = taud.check(
                            torch.matmul(act, ly["fc_out_w_T"]) + ly["fc_out_b"], "tffn.out"
                        )

                        states = taud.check(ffn + att + states, "tres.add")

                    out_np = states.cpu().numpy()
                return aud.check(out_np, "fwd.out")

            self._run_forward = _run_forward

    def forward_batch(self, inputs_bnd: np.ndarray) -> np.ndarray:
        """Batched native float64 forward: accepts (B, n, 512) -> returns (B, n, 512) float64."""
        x64 = np.asarray(inputs_bnd, dtype=F64)
        if x64.ndim != 3 or x64.shape[2] != self.config.d:
            raise ValueError(f"Expected shape (B, n, {self.config.d}), got {x64.shape}")
        self.calls += int(x64.shape[0])
        self.tokens_queried += int(x64.shape[0] * x64.shape[1])
        out = self._run_forward(x64)
        if out.dtype != np.float64:
            raise TypeError(f"Expected float64 output, got {out.dtype}")
        return out

    def forward(self, states_dn: np.ndarray) -> np.ndarray:
        """Single sequence forward: accepts (512, n) -> returns (512, n) float64."""
        arr = np.asarray(states_dn, dtype=F64)
        if arr.ndim != 2 or arr.shape[0] != self.config.d:
            raise ValueError(f"Expected shape ({self.config.d}, n), got {arr.shape}")
        out = self.forward_batch(arr.T[None, :, :])[0].T
        if out.dtype != np.float64:
            raise TypeError(f"Expected float64 output, got {out.dtype}")
        return out
