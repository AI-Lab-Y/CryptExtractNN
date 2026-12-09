"""Zero-Dependency HuggingFace Pretrained Llama/SmolLM Checkpoint Loader.

Reads real open-weight pretrained Transformer checkpoints directly from HuggingFace
`.safetensors` (F32 / BF16 / F16) and PyTorch `.bin` (zip-archive storage) files using
ONLY Python stdlib + NumPy (no PyTorch dependency!).

Handles:
  - Half-split RoPE (HuggingFace Llama rotate_half: pairs (i, i + d_head//2)) ->
    exact row-permutation to interleaved RoPE pairs (2i, 2i+1) on WQ and WK
    (mathematically bit-identical forward map!).
  - Learned pre-RMSNorm gains (input_layernorm.weight, post_attention_layernorm.weight),
    either preserved explicitly OR absorbed identically into (WQ, WK, WV) and (Wgate, Wup).
  - Real GQA (num_key_value_heads < num_attention_heads), rms_norm_eps, rope_theta,
    and optional Final RMSNorm (model.norm.weight) + lm_head.weight (tied or untied).
"""

from __future__ import annotations

import io
import json
import os
import pickle
import struct
import urllib.request
import zipfile
from typing import Dict, Optional, Tuple
import numpy as np

from ..model import LayerWeights, TransformerConfig, TransformerModelPy


def _bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def load_safetensors_numpy(path: str) -> Dict[str, np.ndarray]:
    """Pure-NumPy reader for HuggingFace .safetensors (F64, F32, F16, BF16)."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        tensors: Dict[str, np.ndarray] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F64":
                arr = np.frombuffer(raw, dtype=np.float64).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
            elif dtype == "BF16":
                arr = _bf16_bytes_to_f32(raw, shape).copy()
            else:
                continue
            tensors[name] = arr
    return tensors


class _StorageStub:
    def __init__(self, key: str, dtype_name: str, numel: int):
        self.key = key
        self.dtype_name = dtype_name
        self.numel = numel


def load_pytorch_bin_numpy(path: str) -> Dict[str, np.ndarray]:
    """Pure-Python/NumPy reader for standard PyTorch zip-format pytorch_model.bin checkpoints."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_name = next(n for n in names if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        raw_pkl = zf.read(pkl_name)

        storage_cache: Dict[str, bytes] = {}

        def _get_bytes(key: str) -> bytes:
            if key not in storage_cache:
                storage_cache[key] = zf.read(prefix + "data/" + key)
            return storage_cache[key]

        def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
            raw = _get_bytes(storage.key)
            shape = tuple(int(s) for s in size)
            strides_el = tuple(int(st) for st in stride)
            off = int(storage_offset)
            # Exact storage class name match (rejects e.g. ComplexFloatStorage!)
            dn_leaf = str(storage.dtype_name).rsplit(".", 1)[-1].strip("'>\" ")
            if dn_leaf == "FloatStorage":
                itemsize = 4
                base = np.frombuffer(raw, dtype=np.float32)
            elif dn_leaf == "DoubleStorage":
                itemsize = 8
                base = np.frombuffer(raw, dtype=np.float64)
            elif dn_leaf == "HalfStorage":
                base = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
                itemsize = 4
            elif dn_leaf == "BFloat16Storage":
                n_all = len(raw) // 2
                base = _bf16_bytes_to_f32(raw, (n_all,))
                itemsize = 4
            else:
                raise ValueError(f"Unsupported PyTorch storage type in checkpoint: {storage.dtype_name!r}")
            if len(shape) == 0:
                if off < 0 or off >= base.size:
                    raise ValueError(f"Scalar storage_offset={off} out of bounds for len={base.size}")
                return np.array(base[off], copy=True)
            if int(np.prod(shape)) == 0:
                return np.empty(shape, dtype=base.dtype)
            if len(strides_el) != len(shape):
                raise ValueError(f"Stride length {len(strides_el)} != shape length {len(shape)}")
            # Exact mixed-sign min/max reachable index bounds before as_strided!
            max_idx = off + sum((dim - 1) * st for dim, st in zip(shape, strides_el) if dim > 0 and st > 0)
            min_idx = off + sum((dim - 1) * st for dim, st in zip(shape, strides_el) if dim > 0 and st < 0)
            if min_idx < 0 or max_idx >= base.size:
                raise ValueError(
                    f"Tensor strided slice out of bounds: shape={shape}, stride={strides_el}, "
                    f"offset={off}, min_idx={min_idx}, max_idx={max_idx}, storage_len={base.size}"
                )
            # Construct strided view relative to base[0] then shift via byte pointer at off
            view = np.lib.stride_tricks.as_strided(
                base[off:],
                shape=shape,
                strides=tuple(st * itemsize for st in strides_el),
            )
            return np.array(view, copy=True)

        class _Unpickler(pickle.Unpickler):
            def persistent_load(self, pid):
                # pid = ('storage', StorageClass, key, location, numel)
                _, storage_cls, key, _, numel = pid
                return _StorageStub(str(key), str(storage_cls), int(numel))

            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "collections" and name == "OrderedDict":
                    from collections import OrderedDict
                    return OrderedDict
                if module == "torch" and name.endswith("Storage"):
                    return name
                return type(name, (), {})

        state = _Unpickler(io.BytesIO(raw_pkl)).load()
        return {k: v for k, v in state.items() if isinstance(v, np.ndarray)}


def download_hf_model(repo_id: str, cache_root: Optional[str] = None) -> Tuple[str, str]:
    """Download config.json and model.safetensors (or pytorch_model.bin) into models_cache."""
    if cache_root is None:
        cache_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "models_cache",
        )
    local_dir = os.path.join(cache_root, repo_id.replace("/", "__"))
    os.makedirs(local_dir, exist_ok=True)

    cfg_path = os.path.join(local_dir, "config.json")
    if not os.path.exists(cfg_path):
        url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
        urllib.request.urlretrieve(url, cfg_path)

    st_path = os.path.join(local_dir, "model.safetensors")
    bin_path = os.path.join(local_dir, "pytorch_model.bin")
    if os.path.exists(st_path):
        return cfg_path, st_path
    if os.path.exists(bin_path):
        return cfg_path, bin_path

    # Prefer safetensors if available, else fall back to pytorch_model.bin
    for fname, dest in [("model.safetensors", st_path), ("pytorch_model.bin", bin_path)]:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    urllib.request.urlretrieve(url, dest)
                    return cfg_path, dest
        except Exception:
            continue
    raise RuntimeError(f"Could not download weights for {repo_id}")


def _halfsplit_to_interleaved_perm(d_head: int) -> np.ndarray:
    """Permutation mapping HuggingFace half-split RoPE (i, i + dh/2) -> interleaved (2i, 2i+1)."""
    half = d_head // 2
    perm = np.empty(d_head, dtype=np.int64)
    perm[0::2] = np.arange(0, half)
    perm[1::2] = np.arange(half, d_head)
    return perm


def load_hf_llama_model(
    repo_id: str,
    max_layers: Optional[int] = None,
    absorb_gains: bool = True,
    include_final_norm_and_head: bool = False,
    vocab_subsample: Optional[int] = None,
    cache_root: Optional[str] = None,
) -> Tuple[TransformerModelPy, dict]:
    """Load a real pretrained HuggingFace LlamaForCausalLM checkpoint into TransformerModelPy.

    Args:
        repo_id: HuggingFace repo (e.g. 'nickypro/tinyllama-15M', 'JackFram/llama-68m',
                 'HuggingFaceTB/SmolLM2-135M', 'nickypro/tinyllama-42M')
        max_layers: Optional prefix slice of layers (None = full pretrained model!)
        absorb_gains: If True, absorbs learned input_layernorm.weight and post_attention_layernorm.weight
                      identically into (WQ, WK, WV) and (Wgate, Wup) — mathematically bit-identical!
        include_final_norm_and_head: Include model.norm.weight + lm_head.weight (Ext 5A logits mode)
        vocab_subsample: Optional smaller V <= vocab_size subset of rows of lm_head for fast testing

    Returns:
        (model: TransformerModelPy, meta: dict with real model statistics)
    """
    cfg_path, wt_path = download_hf_model(repo_id, cache_root=cache_root)
    with open(cfg_path) as f:
        hc = json.load(f)

    L_full = int(hc["num_hidden_layers"])
    L = L_full if max_layers is None else min(L_full, int(max_layers))
    d = int(hc["hidden_size"])
    H1 = int(hc["num_attention_heads"])
    Hkv1 = int(hc.get("num_key_value_heads", H1))
    d_head = int(hc.get("head_dim", d // H1))
    d_ffn1 = int(hc["intermediate_size"])
    rope_base = float(hc.get("rope_theta", 10000.0))
    eps_norm = float(hc.get("rms_norm_eps", 1e-5))

    tensors = load_safetensors_numpy(wt_path) if wt_path.endswith(".safetensors") else load_pytorch_bin_numpy(wt_path)
    perm_dh = _halfsplit_to_interleaved_perm(d_head)

    layers = []
    for l in range(L):
        pfx = f"model.layers.{l}."
        ga = tensors[pfx + "input_layernorm.weight"].astype(np.float64)
        gf = tensors[pfx + "post_attention_layernorm.weight"].astype(np.float64)

        WQ = tensors[pfx + "self_attn.q_proj.weight"].astype(np.float64).reshape(H1, d_head, d)
        WK = tensors[pfx + "self_attn.k_proj.weight"].astype(np.float64).reshape(Hkv1, d_head, d)
        WV = tensors[pfx + "self_attn.v_proj.weight"].astype(np.float64).reshape(Hkv1, d_head, d)
        # HF o_proj.weight has shape [d, H1*d_head] -> reshape [d, H1, d_head] -> transpose [H1, d, d_head]
        WO = tensors[pfx + "self_attn.o_proj.weight"].astype(np.float64).reshape(d, H1, d_head).transpose(1, 0, 2)

        # Permute Q, K head coordinates from HF half-split (i, i+dh/2) -> interleaved (2i, 2i+1)!
        # Note: V and O do NOT rotate under RoPE, so their inner dot product sum_r O[:,r] V[r,:] is invariant!
        WQ = np.ascontiguousarray(WQ[:, perm_dh, :])
        WK = np.ascontiguousarray(WK[:, perm_dh, :])

        Wgate = tensors[pfx + "mlp.gate_proj.weight"].astype(np.float64)
        Wup = tensors[pfx + "mlp.up_proj.weight"].astype(np.float64)
        Wdown = tensors[pfx + "mlp.down_proj.weight"].astype(np.float64)  # [d, d_ffn]

        if absorb_gains:
            WQ = WQ * ga[None, None, :]
            WK = WK * ga[None, None, :]
            WV = WV * ga[None, None, :]
            Wgate = Wgate * gf[None, :]
            Wup = Wup * gf[None, :]
            ga_out, gf_out = None, None
        else:
            ga_out, gf_out = ga, gf

        layers.append(
            LayerWeights(
                WQ=np.ascontiguousarray(WQ),
                WK=np.ascontiguousarray(WK),
                WV=np.ascontiguousarray(WV),
                WO=np.ascontiguousarray(WO),
                Wgate=np.ascontiguousarray(Wgate),
                Wup=np.ascontiguousarray(Wup),
                Wdown=np.ascontiguousarray(Wdown),
                gamma_attn=ga_out,
                gamma_ffn=gf_out,
            )
        )

    gamma_final = None
    W_unemb = None
    vocab_size = 0
    if include_final_norm_and_head:
        gamma_final = tensors["model.norm.weight"].astype(np.float64)
        lm_key = "lm_head.weight" if "lm_head.weight" in tensors else "model.embed_tokens.weight"
        W_unemb = tensors[lm_key].astype(np.float64)
        if vocab_subsample is not None:
            W_unemb = np.ascontiguousarray(W_unemb[:vocab_subsample])
        vocab_size = W_unemb.shape[0]

    rope_theta = rope_base ** (-2.0 * np.arange(d_head // 2, dtype=np.float64) / float(d_head))
    cfg = TransformerConfig(
        L=L,
        d=d,
        H=[H1] * L,
        H_kv=[Hkv1] * L,
        d_head=d_head,
        d_ffn=[d_ffn1] * L,
        eps_norm=eps_norm,
        eps_final=eps_norm,
        rope_theta=rope_theta,
        has_final_norm=include_final_norm_and_head,
        vocab_size=vocab_size,
        activation="silu",
    )
    model = TransformerModelPy(config=cfg, layers=layers, gamma_final=gamma_final, W_unemb=W_unemb)

    body_params = sum(
        (cfg.H[l] + 2 * cfg.H_kv[l] + cfg.H[l]) * d_head * d + 3 * cfg.d_ffn[l] * d
        for l in range(L)
    )
    # Inspect actual FFN neuron effective norms (important on real pretrained checkpoints!)
    eff_norms = []
    for lw in layers:
        en = np.linalg.norm(lw.Wdown, axis=0) * np.linalg.norm(lw.Wgate, axis=1) * np.linalg.norm(lw.Wup, axis=1)
        eff_norms.append(en)
    eff_all = np.concatenate(eff_norms)
    meta = {
        "repo_id": repo_id,
        "L": L,
        "L_full": L_full,
        "d": d,
        "H1": H1,
        "Hkv1": Hkv1,
        "H_total": L * H1,
        "d_head": d_head,
        "d_ffn1": d_ffn1,
        "m_total": L * d_ffn1,
        "rope_base": rope_base,
        "eps_norm": eps_norm,
        "body_params": body_params,
        "full_vocab": int(hc["vocab_size"]),
        "orig_dtype": str(hc.get("torch_dtype", "float32")),
        "ffn_norm_min": float(np.min(eff_all)),
        "ffn_norm_p01": float(np.percentile(eff_all, 1)),
        "ffn_norm_med": float(np.median(eff_all)),
        "ffn_norm_max": float(np.max(eff_all)),
    }
    return model, meta
