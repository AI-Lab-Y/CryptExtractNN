"""Deterministic Generator for Isomorphic Random Pythia-14M Control Models (RQ2 & RQ3).

Generates three 100% Pythia-14M-isomorphic (`6L, d=128, H=24, r=32, 4-freq Partial RoPE,
m=3,072, eps=1e-5, parallel residual, exact GELU, full biases, pre-Final-LN X_0 -> X_6,
1,189,632 raw / 1,179,067 canonical backbone params`) control models in standard HuggingFace
`config.json + model.safetensors` format (stored as native `F32` tensors):

  1. `rand_matched_rms` (Corner B — Main Apples-to-Apples Control):
     Isotropic i.i.d. Gaussian weights matching the exact per-layer Frobenius RMS of every
     tensor of official `EleutherAI/pythia-14m` — with gauge-balanced `(W_Q, W_K)` matching
     each layer's exact operational bilinear norm `mean_h ||Q_p^T K_p / sqrt(r)||_F` (avoiding
     artificial 43-sigma softmax explosion caused by raw `L5H2/L5H3` internal `D, D^{-1}`
     gauge imbalance where `||Q_p||=161` cancels against small `K_p` rows!) and matching
     layer-mean operational `b_q` and `beta_rot` norms — with identical ultra-slow RoPE
     `rotary_emb_base = 10000` (`Theta = (1.0, 0.1, 0.01, 0.001)`).
  2. `rand_fast_rope` (Corner C — RQ2 Architectural Factor Control):
     Bit-identical `model.safetensors` to `rand_matched_rms`, changing ONLY the public white-box
     hyperparameter `rotary_emb_base = 16` (`Theta_fast = (1.0, 0.5, 0.25, 0.125)`, exact powers of 2).
  3. `rand_std_init` (Official GPT-NeoX / Pythia-14M Standard Init Control):
     `std = 0.02` (`initializer_range`), residual output projections `0.02 / sqrt(2L) = 0.02 / sqrt(12)`,
     LN `gamma = 1, beta = 0`, small isotropic Gaussian biases `std = 0.02`, `rotary_emb_base = 10000`.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Dict

import numpy as np

D_FULL = 128
P_CENT = 127
L_LAYERS = 6
H_L = 4
R_HEAD = 32
B_ROT = 4
M_L = 512
V_VOCAB = 50304


def _helmert_basis_fp64(d: int = D_FULL) -> np.ndarray:
    p = d - 1
    U = np.zeros((d, p), dtype=np.float64)
    for j in range(p):
        k = j + 1
        U[:k, j] = 1.0 / math.sqrt(k * (k + 1))
        U[k, j] = -k / math.sqrt(k * (k + 1))
    return U


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _read_safetensors_fp64(path: Path) -> Dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        out: Dict[str, np.ndarray] = {}
        dt_map = {"F16": np.float16, "F32": np.float32, "F64": np.float64}
        for k, info in header.items():
            if k == "__metadata__":
                continue
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = np.frombuffer(f.read(off1 - off0), dtype=dt_map[info["dtype"]]).reshape(info["shape"])
            out[k] = raw.astype(np.float32).astype(np.float64)
    return out


def _write_safetensors_f32(path: Path, tensors: Dict[str, np.ndarray], metadata: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, object] = {"__metadata__": metadata}
    chunks = []
    offset = 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        raw = arr.tobytes()
        header[k] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)))


def _iso_rms(rng: np.random.Generator, shape, target_rms: float) -> np.ndarray:
    z = rng.standard_normal(shape)
    z = z * (target_rms / max(_rms(z), 1e-30))
    return z.astype(np.float32)


def _iso_mean_std(rng: np.random.Generator, shape, target_mean: float, target_std: float) -> np.ndarray:
    z = rng.standard_normal(shape)
    z = (z - float(np.mean(z))) / max(float(np.std(z)), 1e-30)
    arr = target_mean + target_std * z
    return arr.astype(np.float32)


def build_rand_matched_rms_tensors(real_w: Dict[str, np.ndarray], seed: int = 20260501) -> Dict[str, np.ndarray]:
    """Per-layer gauge-invariant operational RMS-matched isotropic Gaussian Pythia-14M weights."""
    rng = np.random.default_rng(seed)
    U = _helmert_basis_fp64(D_FULL)
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    out: Dict[str, np.ndarray] = {}

    for l_idx in range(L_LAYERS):
        pfx = f"gpt_neox.layers.{l_idx}"

        # LayerNorm gamma (positive, exact mean & std -> exact RMS) and beta (exact RMS)
        for ln_name in ("input_layernorm", "post_attention_layernorm"):
            g_ref = real_w[f"{pfx}.{ln_name}.weight"]
            b_ref = real_w[f"{pfx}.{ln_name}.bias"]
            out[f"{pfx}.{ln_name}.weight"] = _iso_mean_std(
                rng, g_ref.shape, float(np.mean(g_ref)), float(np.std(g_ref))
            )
            out[f"{pfx}.{ln_name}.bias"] = _iso_rms(rng, b_ref.shape, _rms(b_ref))

        ga_ref = real_w[f"{pfx}.input_layernorm.weight"]
        ba_ref = real_w[f"{pfx}.input_layernorm.bias"]
        ga_new = out[f"{pfx}.input_layernorm.weight"].astype(np.float64)
        ba_new = out[f"{pfx}.input_layernorm.bias"].astype(np.float64)

        Wqkv_ref = real_w[f"{pfx}.attention.query_key_value.weight"].reshape(H_L, 3 * R_HEAD, D_FULL)
        bqkv_ref = real_w[f"{pfx}.attention.query_key_value.bias"].reshape(H_L, 3 * R_HEAD)

        # Measure real layer-mean operational canonical norms: ||M0_Qp||_F, ||bq^T Kp / sqrt(r)||_2, ||beta_rot||_2
        real_m0_norms, real_bqk_norms, real_bkq_norms = [], [], []
        for h in range(H_L):
            Wq, Wk = Wqkv_ref[h, :R_HEAD], Wqkv_ref[h, R_HEAD:2*R_HEAD]
            bq_eff = bqkv_ref[h, :R_HEAD] + Wq @ ba_ref
            bk_eff = bqkv_ref[h, R_HEAD:2*R_HEAD] + Wk @ ba_ref
            Qp = (Wq * ga_ref[None, :]) @ U
            Kp = (Wk * ga_ref[None, :]) @ U
            real_m0_norms.append(float(np.linalg.norm(Qp.T @ Kp) * inv_sr))
            real_bqk_norms.append(float(np.linalg.norm(bq_eff @ Kp) * inv_sr))
            real_bkq_norms.append(float(np.linalg.norm(bk_eff[:2*B_ROT] @ Qp[:2*B_ROT]) * inv_sr))
        target_m0_rms = float(np.sqrt(np.mean(np.square(real_m0_norms))))
        target_bqk_rms = float(np.sqrt(np.mean(np.square(real_bqk_norms))))
        target_bkq_rms = float(np.sqrt(np.mean(np.square(real_bkq_norms))))

        # Draw isotropic unit-variance W_Q, W_K (balanced gauge!) and rescale to hit exact layer RMS of ||M0||_F
        Wq_raw = rng.standard_normal((H_L, R_HEAD, D_FULL))
        Wk_raw = rng.standard_normal((H_L, R_HEAD, D_FULL))
        cur_m0 = [
            float(np.linalg.norm(((Wq_raw[h] * ga_new[None, :]) @ U).T @ ((Wk_raw[h] * ga_new[None, :]) @ U)) * inv_sr)
            for h in range(H_L)
        ]
        cur_m0_rms = float(np.sqrt(np.mean(np.square(cur_m0))))
        qk_scale = math.sqrt(target_m0_rms / max(cur_m0_rms, 1e-30))
        Wq_new = (Wq_raw * qk_scale).astype(np.float32)
        Wk_new = (Wk_raw * qk_scale).astype(np.float32)
        Wv_new = _iso_rms(rng, (H_L, R_HEAD, D_FULL), _rms(Wqkv_ref[:, 2*R_HEAD:, :]))

        Wqkv_new = np.empty((H_L, 3 * R_HEAD, D_FULL), dtype=np.float32)
        Wqkv_new[:, :R_HEAD, :] = Wq_new
        Wqkv_new[:, R_HEAD:2*R_HEAD, :] = Wk_new
        Wqkv_new[:, 2*R_HEAD:, :] = Wv_new
        out[f"{pfx}.attention.query_key_value.weight"] = Wqkv_new.reshape(3 * D_FULL, D_FULL)

        # Draw isotropic effective biases bq_eff, bk_rot_eff matching operational ||bq^T K / sr|| and ||bk_rot^T Q_rot / sr||,
        # then convert back to raw qkv.bias = b_eff - W @ ba_new
        bq_eff_raw = rng.standard_normal((H_L, R_HEAD))
        cur_bqk = [
            float(np.linalg.norm(bq_eff_raw[h] @ ((Wk_new[h].astype(np.float64) * ga_new[None, :]) @ U)) * inv_sr)
            for h in range(H_L)
        ]
        bq_eff_new = bq_eff_raw * (target_bqk_rms / max(float(np.sqrt(np.mean(np.square(cur_bqk)))), 1e-30))

        bk_rot_eff_raw = rng.standard_normal((H_L, 2 * B_ROT))
        cur_bkq = [
            float(np.linalg.norm(bk_rot_eff_raw[h] @ ((Wq_new[h, :2*B_ROT].astype(np.float64) * ga_new[None, :]) @ U)) * inv_sr)
            for h in range(H_L)
        ]
        bk_rot_eff_new = bk_rot_eff_raw * (target_bkq_rms / max(float(np.sqrt(np.mean(np.square(cur_bkq)))), 1e-30))

        bqkv_new = np.empty((H_L, 3 * R_HEAD), dtype=np.float32)
        for h in range(H_L):
            bqkv_new[h, :R_HEAD] = (bq_eff_new[h] - Wq_new[h].astype(np.float64) @ ba_new).astype(np.float32)
            bk_raw_rot = (bk_rot_eff_new[h] - Wk_new[h, :2*B_ROT].astype(np.float64) @ ba_new).astype(np.float32)
            bqkv_new[h, R_HEAD:R_HEAD + 2*B_ROT] = bk_raw_rot
        # Static K bias (gauge-invisible in softmax; give modest O(1) scale to avoid FP16 overflow while nonzero)
        bqkv_new[:, R_HEAD + 2*B_ROT:2*R_HEAD] = _iso_rms(rng, (H_L, R_HEAD - 2 * B_ROT), 0.5)
        bqkv_new[:, 2*R_HEAD:] = _iso_rms(rng, (H_L, R_HEAD), _rms(bqkv_ref[:, 2*R_HEAD:]))
        out[f"{pfx}.attention.query_key_value.bias"] = bqkv_new.reshape(3 * D_FULL)

        # Attention dense & MLP weights/biases: exact per-tensor Frobenius RMS match
        for suf in (
            "attention.dense.weight",
            "attention.dense.bias",
            "mlp.dense_h_to_4h.weight",
            "mlp.dense_h_to_4h.bias",
            "mlp.dense_4h_to_h.weight",
            "mlp.dense_4h_to_h.bias",
        ):
            ref = real_w[f"{pfx}.{suf}"]
            out[f"{pfx}.{suf}"] = _iso_rms(rng, ref.shape, _rms(ref))

    # Synthetic post-hoc outer tensors (matched RMS, strictly never loaded by online pre-Final-LN oracle)
    out["gpt_neox.embed_in.weight"] = _iso_rms(rng, (V_VOCAB, D_FULL), _rms(real_w["gpt_neox.embed_in.weight"]))
    out["gpt_neox.final_layer_norm.weight"] = _iso_mean_std(
        rng, (D_FULL,),
        float(np.mean(real_w["gpt_neox.final_layer_norm.weight"])),
        float(np.std(real_w["gpt_neox.final_layer_norm.weight"])),
    )
    out["gpt_neox.final_layer_norm.bias"] = _iso_rms(rng, (D_FULL,), _rms(real_w["gpt_neox.final_layer_norm.bias"]))
    out["embed_out.weight"] = _iso_rms(rng, (V_VOCAB, D_FULL), _rms(real_w["embed_out.weight"]))
    return out


def build_rand_std_init_tensors(seed: int = 20260502) -> Dict[str, np.ndarray]:
    """Official GPT-NeoX / Pythia-14M standard init (std=0.02, res out=0.02/sqrt(2L), LN g=1,b=0, bias std=0.02)."""
    rng = np.random.default_rng(seed)
    sigma = 0.02
    sigma_res = sigma / math.sqrt(2.0 * L_LAYERS)  # 0.02 / sqrt(12)
    out: Dict[str, np.ndarray] = {}

    for l_idx in range(L_LAYERS):
        pfx = f"gpt_neox.layers.{l_idx}"
        out[f"{pfx}.input_layernorm.weight"] = np.ones(D_FULL, dtype=np.float32)
        out[f"{pfx}.input_layernorm.bias"] = np.zeros(D_FULL, dtype=np.float32)
        out[f"{pfx}.post_attention_layernorm.weight"] = np.ones(D_FULL, dtype=np.float32)
        out[f"{pfx}.post_attention_layernorm.bias"] = np.zeros(D_FULL, dtype=np.float32)

        out[f"{pfx}.attention.query_key_value.weight"] = (rng.standard_normal((3 * D_FULL, D_FULL)) * sigma).astype(np.float32)
        out[f"{pfx}.attention.query_key_value.bias"] = (rng.standard_normal(3 * D_FULL) * sigma).astype(np.float32)
        out[f"{pfx}.attention.dense.weight"] = (rng.standard_normal((D_FULL, D_FULL)) * sigma_res).astype(np.float32)
        out[f"{pfx}.attention.dense.bias"] = (rng.standard_normal(D_FULL) * sigma).astype(np.float32)

        out[f"{pfx}.mlp.dense_h_to_4h.weight"] = (rng.standard_normal((M_L, D_FULL)) * sigma).astype(np.float32)
        out[f"{pfx}.mlp.dense_h_to_4h.bias"] = (rng.standard_normal(M_L) * sigma).astype(np.float32)
        out[f"{pfx}.mlp.dense_4h_to_h.weight"] = (rng.standard_normal((D_FULL, M_L)) * sigma_res).astype(np.float32)
        out[f"{pfx}.mlp.dense_4h_to_h.bias"] = (rng.standard_normal(D_FULL) * sigma).astype(np.float32)

    out["gpt_neox.embed_in.weight"] = (rng.standard_normal((V_VOCAB, D_FULL)) * sigma).astype(np.float32)
    out["gpt_neox.final_layer_norm.weight"] = np.ones(D_FULL, dtype=np.float32)
    out["gpt_neox.final_layer_norm.bias"] = np.zeros(D_FULL, dtype=np.float32)
    out["embed_out.weight"] = (rng.standard_normal((V_VOCAB, D_FULL)) * sigma).astype(np.float32)
    return out


def generate_all_random_targets(real_weights_dir: Path, out_root: Path) -> Dict[str, object]:
    base_cfg = json.loads((real_weights_dir / "config.json").read_text(encoding="utf-8"))
    real_w = _read_safetensors_fp64(real_weights_dir / "model.safetensors")

    manifest: Dict[str, object] = {}

    # 1. Rand-MatchedRMS (Corner B: slow RoPE base=10000)
    t_mrms = build_rand_matched_rms_tensors(real_w, seed=20260501)
    d_mrms = out_root / "rand_matched_rms"
    d_mrms.mkdir(parents=True, exist_ok=True)
    cfg_mrms = dict(base_cfg)
    cfg_mrms["torch_dtype"] = "float32"
    cfg_mrms["rotary_emb_base"] = 10000
    (d_mrms / "config.json").write_text(json.dumps(cfg_mrms, indent=2) + "\n", encoding="utf-8")
    _write_safetensors_f32(
        d_mrms / "model.safetensors", t_mrms,
        {"model_variant": "rand_matched_rms_gauge_balanced", "seed": "20260501", "rotary_emb_base": "10000"},
    )

    # 2. Rand-FastRoPE (Corner C: IDENTICAL weights to Rand-MatchedRMS, fast RoPE base=16 -> (1, 0.5, 0.25, 0.125))
    d_fast = out_root / "rand_fast_rope"
    d_fast.mkdir(parents=True, exist_ok=True)
    cfg_fast = dict(base_cfg)
    cfg_fast["torch_dtype"] = "float32"
    cfg_fast["rotary_emb_base"] = 16
    (d_fast / "config.json").write_text(json.dumps(cfg_fast, indent=2) + "\n", encoding="utf-8")
    (d_fast / "model.safetensors").write_bytes((d_mrms / "model.safetensors").read_bytes())

    # 3. Rand-StdInit (Official GPT-NeoX std=0.02, res=0.02/sqrt(12), slow RoPE base=10000)
    t_std = build_rand_std_init_tensors(seed=20260502)
    d_std = out_root / "rand_std_init"
    d_std.mkdir(parents=True, exist_ok=True)
    cfg_std = dict(base_cfg)
    cfg_std["torch_dtype"] = "float32"
    cfg_std["rotary_emb_base"] = 10000
    (d_std / "config.json").write_text(json.dumps(cfg_std, indent=2) + "\n", encoding="utf-8")
    _write_safetensors_f32(
        d_std / "model.safetensors", t_std,
        {"model_variant": "rand_std_init", "seed": "20260502", "rotary_emb_base": "10000"},
    )

    for name, d in (("rand_matched_rms", d_mrms), ("rand_fast_rope", d_fast), ("rand_std_init", d_std)):
        manifest[name] = {
            "dir": str(d),
            "config_bytes": (d / "config.json").stat().st_size,
            "config_sha256": _sha256(d / "config.json"),
            "safetensors_bytes": (d / "model.safetensors").stat().st_size,
            "safetensors_sha256": _sha256(d / "model.safetensors"),
            "rotary_emb_base": json.loads((d / "config.json").read_text())["rotary_emb_base"],
        }

    assert manifest["rand_matched_rms"]["safetensors_sha256"] == manifest["rand_fast_rope"]["safetensors_sha256"]
    (out_root / "RANDOM_TARGETS_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    real_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("weights_pythia14m")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("random_targets")
    m = generate_all_random_targets(real_dir, out_dir)
    print(json.dumps(m, indent=2))
