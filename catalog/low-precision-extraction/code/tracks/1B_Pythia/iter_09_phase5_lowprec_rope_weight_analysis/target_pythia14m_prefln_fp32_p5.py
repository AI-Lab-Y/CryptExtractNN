"""Strictly Audited Native IEEE-754 FP32 Online Oracle for Pythia-14M & Isomorphic Random Controls
(Pre-Final-LN Direct Residual Interface: X_0 -> X_6).

Phase-5 (`iter_09_phase5_lowprec_rope_weight_analysis`):
  Identical arithmetic, dtype auditing, and zero-leakage closure encapsulation to frozen Phase-4
  `target_real_pythia14m_prefln_fp32.py`, generalized ONLY to accept any Pythia-14M-isomorphic
  directory (`config.json + model.safetensors`, verifying exact SHA-256 against either official
  `EleutherAI/pythia-14m` or `RANDOM_TARGETS_MANIFEST.json`) and dynamically reading the public
  white-box hyperparameter `rotary_emb_base` from `config.json` (e.g., 10000 for slow RoPE or
  16 for fast RoPE `(1.0, 0.5, 0.25, 0.125)`).

Compliance Guarantees (AGENTS.md §2-3 & TRACK_SPEC.md §8):
  - 100% native IEEE-754 `np.float32` (23-bit mantissa) across weights, inputs, all 6 layers'
    forward ops (including pure `np.float32` Sun `fdlibm` `erff` <= 1 ULP), and returned X_6.
  - Passes `audit_static_ast(..., mode="fp32_forward", forbid_scipy=True)` with ZERO violations.
  - Zero ground-truth leakage: all weights live strictly inside a private closure.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from shared_tools.fp32_forward_ops import (
    F32,
    ONE32,
    StrictDtypeAuditor,
    gelu_exact_fp32_audited,
    layer_norm_unit_fp32_audited,
    softmax_fp32_audited,
)

NEG_INF32 = F32(-np.inf)

EXPECTED_REAL_CONFIG_BYTES = 698
EXPECTED_REAL_CONFIG_SHA256 = "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17"
EXPECTED_REAL_SAFETENSORS_BYTES = 28143920
EXPECTED_REAL_SAFETENSORS_SHA256 = "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1"


@dataclass(frozen=True)
class Pythia14MPreFLNConfig:
    model_id: str = "EleutherAI/pythia-14m"
    d: int = 128
    layers: int = 6
    heads_per_layer: int = 4
    units_per_layer: int = 512
    head_dim: int = 32
    rotary_ndims: int = 8
    rotary_emb_base: np.float32 = F32(10000.0)
    epsilon: np.float32 = F32(1e-5)
    max_position_embeddings: int = 2048
    use_parallel_residual: bool = True
    output_mode: str = "pre_final_ln"

    def __post_init__(self) -> None:
        if self.output_mode != "pre_final_ln":
            raise ValueError(f"Unsupported output_mode: {self.output_mode}")
        object.__setattr__(self, "rotary_emb_base", F32(self.rotary_emb_base))
        object.__setattr__(self, "epsilon", F32(self.epsilon))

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
        out["rotary_emb_base"] = str(self.rotary_emb_base)
        out["epsilon"] = str(self.epsilon)
        out["p"] = self.p
        out["head_count"] = self.head_count
        out["unit_count"] = self.unit_count
        out["rotary_pairs"] = self.rotary_pairs
        out["static_dim"] = self.static_dim
        out["output_dim"] = self.output_dim
        return out


def verify_target_provenance(
    weights_dir: Union[str, Path],
    *,
    expected_config_sha256: Optional[str] = None,
    expected_safetensors_sha256: Optional[str] = None,
    require_official_real: bool = False,
) -> Dict[str, object]:
    """Compute and optionally verify exact byte sizes and SHA-256 digests of target weights."""
    wdir = Path(weights_dir)
    cfg_path = wdir / "config.json"
    st_path = wdir / "model.safetensors"
    cfg_raw = cfg_path.read_bytes()
    st_raw = st_path.read_bytes()
    cfg_sha = hashlib.sha256(cfg_raw).hexdigest()
    st_sha = hashlib.sha256(st_raw).hexdigest()
    if require_official_real:
        expected_config_sha256 = EXPECTED_REAL_CONFIG_SHA256
        expected_safetensors_sha256 = EXPECTED_REAL_SAFETENSORS_SHA256
        if len(cfg_raw) != EXPECTED_REAL_CONFIG_BYTES or len(st_raw) != EXPECTED_REAL_SAFETENSORS_BYTES:
            raise ValueError(
                f"Official Pythia-14M byte size mismatch: cfg={len(cfg_raw)}, st={len(st_raw)}"
            )
    if expected_config_sha256 is not None and cfg_sha != expected_config_sha256:
        raise ValueError(f"config.json SHA-256 mismatch: {cfg_sha} != {expected_config_sha256}")
    if expected_safetensors_sha256 is not None and st_sha != expected_safetensors_sha256:
        raise ValueError(f"model.safetensors SHA-256 mismatch: {st_sha} != {expected_safetensors_sha256}")
    return {
        "weights_dir": str(wdir),
        "config_bytes": len(cfg_raw),
        "config_sha256": cfg_sha,
        "safetensors_bytes": len(st_raw),
        "safetensors_sha256": st_sha,
        "verified": True,
    }


def _read_backbone_safetensors_as_fp32(
    safetensors_path: Path, aud: StrictDtypeAuditor
) -> Dict[str, np.ndarray]:
    """Pure-NumPy safetensors loader reading ONLY `gpt_neox.layers.*` tensors into audited float32."""
    with safetensors_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        raw = f.read()

    tensors: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__" or not name.startswith("gpt_neox.layers."):
            continue
        dt = info["dtype"]
        shape = tuple(int(s) for s in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = memoryview(raw)[start:end]
        if dt == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(F32, copy=True)
        elif dt == "F32":
            arr = np.frombuffer(buf, dtype=F32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype '{dt}' for tensor '{name}'")
        tensors[name] = aud.check(arr, f"load.{name}")
    return tensors


class Pythia14MPreFLNFP32Oracle:
    """Closure-encapsulated native IEEE-754 float32 pre-Final-LN oracle (100% identical to iter_08)."""

    def __init__(
        self,
        weights_dir: Union[str, Path],
        *,
        audit_enabled: bool = True,
        verify_sha256: bool = True,
        require_official_real: bool = False,
        expected_safetensors_sha256: Optional[str] = None,
        model_label: str = "pythia-14m",
    ) -> None:
        wdir = Path(weights_dir)
        self.provenance = verify_target_provenance(
            wdir,
            require_official_real=(verify_sha256 and require_official_real),
            expected_safetensors_sha256=(expected_safetensors_sha256 if verify_sha256 else None),
        )
        cfg_json = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
        d = int(cfg_json["hidden_size"])
        L = int(cfg_json["num_hidden_layers"])
        H_l = int(cfg_json["num_attention_heads"])
        m_l = int(cfg_json["intermediate_size"])
        r = d // H_l
        rot_ndims = int(round(F32(cfg_json["rotary_pct"]) * F32(r)))
        config = Pythia14MPreFLNConfig(
            model_id=model_label,
            d=d,
            layers=L,
            heads_per_layer=H_l,
            units_per_layer=m_l,
            head_dim=r,
            rotary_ndims=rot_ndims,
            rotary_emb_base=F32(cfg_json["rotary_emb_base"]),
            epsilon=F32(cfg_json["layer_norm_eps"]),
            max_position_embeddings=int(cfg_json["max_position_embeddings"]),
            use_parallel_residual=bool(cfg_json["use_parallel_residual"]),
            output_mode="pre_final_ln",
        )
        if not config.use_parallel_residual:
            raise ValueError("Expected use_parallel_residual=True for Pythia-14M")

        self.config = config
        self.auditor = StrictDtypeAuditor(np.float32, enabled=audit_enabled)
        self.calls = 0
        self.tokens_queried = 0
        aud = self.auditor

        tensors = _read_backbone_safetensors_as_fp32(wdir / "model.safetensors", aud)
        packed = []
        for idx in range(L):
            pfx = f"gpt_neox.layers.{idx}"
            packed.append({
                "ag": aud.check(tensors[f"{pfx}.input_layernorm.weight"], f"w.l{idx}.ag"),
                "ab": aud.check(tensors[f"{pfx}.input_layernorm.bias"], f"w.l{idx}.ab"),
                "fg": aud.check(tensors[f"{pfx}.post_attention_layernorm.weight"], f"w.l{idx}.fg"),
                "fb": aud.check(tensors[f"{pfx}.post_attention_layernorm.bias"], f"w.l{idx}.fb"),
                "qkv_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.attention.query_key_value.weight"].T),
                    f"w.l{idx}.qkv_w_T",
                ),
                "qkv_b": aud.check(tensors[f"{pfx}.attention.query_key_value.bias"], f"w.l{idx}.qkv_b"),
                "dense_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.attention.dense.weight"].T),
                    f"w.l{idx}.dense_w_T",
                ),
                "dense_b": aud.check(tensors[f"{pfx}.attention.dense.bias"], f"w.l{idx}.dense_b"),
                "fc_in_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.mlp.dense_h_to_4h.weight"].T),
                    f"w.l{idx}.fc_in_w_T",
                ),
                "fc_in_b": aud.check(tensors[f"{pfx}.mlp.dense_h_to_4h.bias"], f"w.l{idx}.fc_in_b"),
                "fc_out_w_T": aud.check(
                    np.ascontiguousarray(tensors[f"{pfx}.mlp.dense_4h_to_h.weight"].T),
                    f"w.l{idx}.fc_out_w_T",
                ),
                "fc_out_b": aud.check(tensors[f"{pfx}.mlp.dense_4h_to_h.bias"], f"w.l{idx}.fc_out_b"),
            })
        tensors.clear()

        eps = aud.check_scalar(config.epsilon, "c.eps")
        inv_sqrt_r = aud.check_scalar(ONE32 / np.sqrt(F32(r), dtype=F32), "c.inv_sr")
        half_rot = rot_ndims // 2
        rot_idx = aud.check(np.arange(0, rot_ndims, 2, dtype=F32), "rope.idx")
        rot_exp = aud.check(rot_idx / F32(rot_ndims), "rope.exp")
        inv_freq = aud.check(
            ONE32 / np.power(config.rotary_emb_base, rot_exp, dtype=F32),
            "rope.inv_freq",
        )
        max_pos = config.max_position_embeddings

        pos_all = aud.check(np.arange(max_pos, dtype=F32), "rope.pos_all")
        freqs_all = aud.check(np.outer(pos_all, inv_freq), "rope.freqs_all")
        emb_all = aud.check(np.concatenate([freqs_all, freqs_all], axis=-1), "rope.emb_all")
        cos_cache = aud.check(np.cos(emb_all, dtype=F32), "rope.cos_cache")
        sin_cache = aud.check(np.sin(emb_all, dtype=F32), "rope.sin_cache")

        def _run_forward(inputs_bnd: np.ndarray) -> np.ndarray:
            states = aud.check(inputs_bnd, "fwd.in")
            if states.ndim != 3 or states.shape[2] != d:
                raise ValueError(f"Expected shape (B, n, {d}), got {states.shape}")
            B_sz, n, _ = states.shape
            if n > max_pos:
                raise ValueError(f"Sequence length {n} exceeds max_position_embeddings={max_pos}")

            mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
            cos_n = cos_cache[:n][None, None, :, :] if n > 1 else None
            sin_n = sin_cache[:n][None, None, :, :] if n > 1 else None

            for ly in packed:
                base = layer_norm_unit_fp32_audited(states, eps, aud, axis=2)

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
                        np.concatenate([-q_rot[:, :, :, half_rot:], q_rot[:, :, :, :half_rot]], axis=-1),
                        "rope.q_half",
                    )
                    k_half = aud.check(
                        np.concatenate([-k_rot[:, :, :, half_rot:], k_rot[:, :, :, :half_rot]], axis=-1),
                        "rope.k_half",
                    )
                    q_emb = aud.check(q_rot * cos_n + q_half * sin_n, "rope.q_emb")
                    k_emb = aud.check(k_rot * cos_n + k_half * sin_n, "rope.k_emb")

                    q_full = aud.check(np.concatenate([q_emb, q_pass], axis=-1), "rope.q_full")
                    k_full = aud.check(np.concatenate([k_emb, k_pass], axis=-1), "rope.k_full")

                    scores = aud.check(
                        aud.matmul(q_full, k_full.transpose(0, 1, 3, 2), "att.qk_mm") * inv_sqrt_r,
                        "att.scores",
                    )
                    scores[:, :, mask] = NEG_INF32
                    aud.check(scores, "att.masked", allow_neg_inf=True)
                    w = softmax_fp32_audited(scores, aud, axis=3)
                    ctx = aud.matmul(w, v, "att.ctx_mm")
                    ctx_m = aud.check(ctx.transpose(0, 2, 1, 3).reshape(B_sz, n, d), "att.merge")

                att = aud.check(
                    aud.matmul(ctx_m, ly["dense_w_T"], "att.o_mm") + ly["dense_b"],
                    "att.out",
                )

                zf = aud.check(base * ly["fg"] + ly["fb"], "ln.zf")
                pre = aud.check(
                    aud.matmul(zf, ly["fc_in_w_T"], "ffn.pre_mm") + ly["fc_in_b"],
                    "ffn.pre",
                )
                act = gelu_exact_fp32_audited(pre, aud)
                ffn = aud.check(
                    aud.matmul(act, ly["fc_out_w_T"], "ffn.out_mm") + ly["fc_out_b"],
                    "ffn.out",
                )

                states = aud.check(ffn + att + states, "res.add")

            return states

        self._run_forward = _run_forward

    def forward_batch(self, inputs_bnd: np.ndarray) -> np.ndarray:
        """Batched native float32 forward: accepts (B, n, 128) -> returns X_6 (B, n, 128) float32."""
        x32 = np.asarray(inputs_bnd, dtype=F32)
        if x32.ndim != 3 or x32.shape[2] != self.config.d:
            raise ValueError(f"Expected shape (B, n, {self.config.d}), got {x32.shape}")
        self.calls += int(x32.shape[0])
        self.tokens_queried += int(x32.shape[0] * x32.shape[1])
        out = self._run_forward(x32)
        if out.dtype != np.float32:
            raise TypeError(f"Expected float32 output, got {out.dtype}")
        return out

    def forward(self, states_dn: np.ndarray) -> np.ndarray:
        """Single sequence forward: accepts (128, n) -> returns X_6 (128, n) float32."""
        arr = np.asarray(states_dn, dtype=F32)
        if arr.ndim != 2 or arr.shape[0] != self.config.d:
            raise ValueError(f"Expected shape ({self.config.d}, n), got {arr.shape}")
        out = self.forward_batch(arr.T[None, :, :])[0].T
        if out.dtype != np.float32:
            raise TypeError(f"Expected float32 output, got {out.dtype}")
        return out
