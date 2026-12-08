"""Closure-Encapsulated Sub-FP32 Online Oracle for Pythia-14M & Random Controls (RQ1).

Wraps `subfp32_ops` inside a zero-leakage private closure implementing exact pre-Final-LN
`X_0 -> X_6` forward passes across all 12 RQ1 precision modes:
  - Pure mantissa ladder: `mant_23, mant_20, mant_17, mant_14, mant_11, mant_10 (TF32), mant_8, mant_7`
  - Strict native IEEE-754 `fp16_pure` (E=5, t=10, max=65504, pure float16 sequential accum)
  - Strict native `bf16_pure` (E=8, t=7, pure bfloat16 sequential accum; bit-exact with `mant_7`)
  - Realistic GPU mixed precision: `fp16_mixed`, `bf16_mixed` (FP16/BF16 weights & activations + FP32 accum)

Also tracks `nonfinite_outputs` (overflow/NaN count under `fp16_pure`) without silently clamping!
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch

from subfp32_ops import (
    ALL_MODES,
    SubFP32Mode,
    add_op,
    gelu_exact_op,
    layer_norm_unit_op,
    matmul_op,
    mul_op,
    q_mode,
    q_scalar,
    softmax_last_op,
)


@dataclass(frozen=True)
class SubFP32PythiaConfig:
    model_id: str
    mode_name: str
    t_mant: int
    exp_bits: int
    pure_accum: bool
    d: int = 128
    layers: int = 6
    heads_per_layer: int = 4
    units_per_layer: int = 512
    head_dim: int = 32
    rotary_ndims: int = 8
    rotary_emb_base: float = 10000.0
    epsilon: float = 1e-5
    max_position_embeddings: int = 2048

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


def _read_backbone_safetensors(path: Path) -> Dict[str, np.ndarray]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        raw = f.read()
    out: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__" or not name.startswith("gpt_neox.layers."):
            continue
        dt = info["dtype"]
        shape = tuple(int(s) for s in info["shape"])
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = memoryview(raw)[s:e]
        if dt == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32, copy=True)
        elif dt == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported dtype {dt}")
        out[name] = arr
    return out


class Pythia14MSubFP32Oracle:
    """Closure-encapsulated sub-FP32 online oracle (zero ground-truth exposure)."""

    def __init__(
        self,
        weights_dir: Union[str, Path],
        mode_name: str,
        *,
        device: str = "cuda",
        scaled_var_for_fp16: bool = False,
        model_label: str = "pythia-14m",
    ) -> None:
        if mode_name not in ALL_MODES:
            raise ValueError(f"Unknown mode '{mode_name}'; expected one of {sorted(ALL_MODES)}")
        mode = ALL_MODES[mode_name]
        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        wdir = Path(weights_dir)
        cfg_j = json.loads((wdir / "config.json").read_text(encoding="utf-8"))

        d = int(cfg_j["hidden_size"])
        L = int(cfg_j["num_hidden_layers"])
        H_l = int(cfg_j["num_attention_heads"])
        m_l = int(cfg_j["intermediate_size"])
        r = d // H_l
        rot_ndims = int(round(float(cfg_j["rotary_pct"]) * r))
        rot_base = float(cfg_j["rotary_emb_base"])
        eps_val = float(cfg_j["layer_norm_eps"])
        max_pos = int(cfg_j["max_position_embeddings"])

        self.config = SubFP32PythiaConfig(
            model_id=model_label,
            mode_name=mode_name,
            t_mant=mode.t_mant,
            exp_bits=mode.exp_bits,
            pure_accum=mode.pure_accum,
            d=d, layers=L, heads_per_layer=H_l, units_per_layer=m_l, head_dim=r,
            rotary_ndims=rot_ndims, rotary_emb_base=rot_base, epsilon=eps_val,
            max_position_embeddings=max_pos,
        )
        self.mode = mode
        self.device = dev
        self.scaled_var_for_fp16 = scaled_var_for_fp16
        self.calls = 0
        self.tokens_queried = 0
        self.nonfinite_calls = 0
        self.internal_overflow_events = 0
        self.silent_zero_ln_events = 0

        raw_t = _read_backbone_safetensors(wdir / "model.safetensors")
        packed = []
        for idx in range(L):
            pfx = f"gpt_neox.layers.{idx}"
            def _load(k: str, transpose: bool = False) -> torch.Tensor:
                arr = raw_t[k].T if transpose else raw_t[k]
                t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
                return q_mode(t, mode)
            packed.append({
                "ag": _load(f"{pfx}.input_layernorm.weight"),
                "ab": _load(f"{pfx}.input_layernorm.bias"),
                "fg": _load(f"{pfx}.post_attention_layernorm.weight"),
                "fb": _load(f"{pfx}.post_attention_layernorm.bias"),
                "qkv_w_T": _load(f"{pfx}.attention.query_key_value.weight", transpose=True),
                "qkv_b": _load(f"{pfx}.attention.query_key_value.bias"),
                "dense_w_T": _load(f"{pfx}.attention.dense.weight", transpose=True),
                "dense_b": _load(f"{pfx}.attention.dense.bias"),
                "fc_in_w_T": _load(f"{pfx}.mlp.dense_h_to_4h.weight", transpose=True),
                "fc_in_b": _load(f"{pfx}.mlp.dense_h_to_4h.bias"),
                "fc_out_w_T": _load(f"{pfx}.mlp.dense_4h_to_h.weight", transpose=True),
                "fc_out_b": _load(f"{pfx}.mlp.dense_4h_to_h.bias"),
            })
        raw_t.clear()

        eps_t = q_scalar(eps_val, mode, dev)
        inv_sr_t = q_scalar(1.0 / math.sqrt(float(r)), mode, dev)
        half_rot = rot_ndims // 2

        inv_freq_f32 = 1.0 / (rot_base ** (np.arange(0, rot_ndims, 2, dtype=np.float32) / np.float32(rot_ndims)))
        pos_f32 = np.arange(max_pos, dtype=np.float32)
        freqs_f32 = np.outer(pos_f32, inv_freq_f32)
        emb_f32 = np.concatenate([freqs_f32, freqs_f32], axis=-1)
        cos_cache = q_mode(torch.from_numpy(np.cos(emb_f32, dtype=np.float32)).to(dev), mode)
        sin_cache = q_mode(torch.from_numpy(np.sin(emb_f32, dtype=np.float32)).to(dev), mode)
        neg_inf_t = q_scalar(float("-inf"), mode, dev)

        @torch.no_grad()
        def _run_forward(x_q: torch.Tensor) -> torch.Tensor:
            states = x_q
            B_sz, n, _ = states.shape
            mask = torch.triu(torch.ones((n, n), dtype=torch.bool, device=dev), diagonal=1) if n > 1 else None
            cos_n = cos_cache[:n].view(1, 1, n, rot_ndims) if n > 1 else None
            sin_n = sin_cache[:n].view(1, 1, n, rot_ndims) if n > 1 else None

            for ly in packed:
                base = layer_norm_unit_op(states, eps_t, mode, scaled_var_for_fp16=scaled_var_for_fp16)
                # Detect silent FP16-Pure LayerNorm zero-collapse (var -> +Inf => base == 0 while states != 0)
                if mode.kind == "fp16_pure":
                    if not bool(torch.isfinite(base).all().item()):
                        self.internal_overflow_events += 1
                    elif bool((states.abs().max() > 1.0).item()) and bool((base.abs().max() == 0.0).item()):
                        self.internal_overflow_events += 1
                        self.silent_zero_ln_events += 1

                za = add_op(mul_op(base, ly["ag"], mode), ly["ab"], mode)
                qkv = add_op(matmul_op(za, ly["qkv_w_T"], mode), ly["qkv_b"], mode)
                qkv_h = qkv.view(B_sz, n, H_l, 3 * r)
                if n == 1:
                    ctx_m = qkv_h[:, :, :, 2 * r :].reshape(B_sz, n, d)
                else:
                    q = qkv_h[:, :, :, :r].transpose(1, 2)
                    k = qkv_h[:, :, :, r : 2 * r].transpose(1, 2)
                    v = qkv_h[:, :, :, 2 * r :].transpose(1, 2)

                    q_rot, q_pass = q[:, :, :, :rot_ndims], q[:, :, :, rot_ndims:]
                    k_rot, k_pass = k[:, :, :, :rot_ndims], k[:, :, :, rot_ndims:]
                    q_half = torch.cat([-q_rot[:, :, :, half_rot:], q_rot[:, :, :, :half_rot]], dim=-1)
                    k_half = torch.cat([-k_rot[:, :, :, half_rot:], k_rot[:, :, :, :half_rot]], dim=-1)
                    q_emb = add_op(mul_op(q_rot, cos_n, mode), mul_op(q_half, sin_n, mode), mode)
                    k_emb = add_op(mul_op(k_rot, cos_n, mode), mul_op(k_half, sin_n, mode), mode)

                    q_full = torch.cat([q_emb, q_pass], dim=-1)
                    k_full = torch.cat([k_emb, k_pass], dim=-1)
                    if not mode.pure_accum:
                        # Realistic GPU AMP / HF GPTNeoX Attention: scaled Q@K^T and softmax in FP32, cast attn weights to low-prec
                        scores_f32 = torch.matmul(
                            q_full.to(torch.float32), k_full.to(torch.float32).transpose(-1, -2)
                        ) * (1.0 / math.sqrt(float(r)))
                        scores_f32 = scores_f32.masked_fill(mask, float("-inf"))
                        w_att = q_mode(torch.softmax(scores_f32, dim=-1), mode)
                    elif scaled_var_for_fp16:
                        # Overflow-aware pure FP16: pre-scale Q by 1/sqrt(r) before pure FP16 sequential Q@K^T (zero FP32!)
                        q_sc = mul_op(q_full, inv_sr_t, mode)
                        scores = matmul_op(q_sc, k_full.transpose(-1, -2), mode)
                        if mode.kind == "fp16_pure" and not bool(torch.isfinite(scores).all().item()):
                            self.internal_overflow_events += 1
                        scores = scores.masked_fill(mask, neg_inf_t)
                        w_att = softmax_last_op(scores, mode)
                    else:
                        scores = mul_op(matmul_op(q_full, k_full.transpose(-1, -2), mode), inv_sr_t, mode)
                        if mode.kind == "fp16_pure" and not bool(torch.isfinite(scores).all().item()):
                            self.internal_overflow_events += 1
                        scores = scores.masked_fill(mask, neg_inf_t)
                        w_att = softmax_last_op(scores, mode)
                    ctx = matmul_op(w_att, v, mode)
                    ctx_m = ctx.transpose(1, 2).reshape(B_sz, n, d)

                att = add_op(matmul_op(ctx_m, ly["dense_w_T"], mode), ly["dense_b"], mode)

                zf = add_op(mul_op(base, ly["fg"], mode), ly["fb"], mode)
                pre = add_op(matmul_op(zf, ly["fc_in_w_T"], mode), ly["fc_in_b"], mode)
                act = gelu_exact_op(pre, mode)
                ffn = add_op(matmul_op(act, ly["fc_out_w_T"], mode), ly["fc_out_b"], mode)

                # Match exact HF parallel residual order: (ffn + att) + states
                states = add_op(add_op(ffn, att, mode), states, mode)

            return states

        self._run_forward = _run_forward

    @torch.no_grad()
    def quantize_input(self, arr: np.ndarray) -> np.ndarray:
        """Return exact online-quantized input (as float32 container holding exact rounded bits)."""
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self.device)
        tq = q_mode(t, self.mode)
        return tq.to(torch.float32).cpu().numpy()

    @torch.no_grad()
    def forward_batch(self, inputs_bnd: np.ndarray) -> np.ndarray:
        x_in = torch.from_numpy(np.ascontiguousarray(inputs_bnd, dtype=np.float32)).to(self.device)
        x_q = q_mode(x_in, self.mode)
        self.calls += int(x_q.shape[0])
        self.tokens_queried += int(x_q.shape[0] * x_q.shape[1])
        out_q = self._run_forward(x_q)
        if not bool(torch.isfinite(out_q).all().item()):
            self.nonfinite_calls += int(x_q.shape[0])
        return out_q.to(torch.float32).cpu().numpy()
