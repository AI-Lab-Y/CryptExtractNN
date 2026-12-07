"""Real-checkpoint output-head recovery with discrete tokens and full scores/probabilities.

The recovery code consumes only token IDs and the selected position's full output
vectors. Checkpoint weights are used by the local black-box oracle and, after
recovery, by the clearly separated evaluation routines. No continuous state is
read or controlled by the attacker.

This is a high-precision FP64 experiment on real checkpoint parameters, not a
measurement of an online FP16/BF16 inference service.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.special import erf, logsumexp

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

MODEL_SPECS = {
    "bert_tiny": {
        "repo": "google/bert_uncased_L-2_H-128_A-2",
        "revision": "30b0a37ccaaa32f332884b96992754e246e48c5f",
        "seed": 2026120201,
    },
    "albert_base_v2": {
        "repo": "albert/albert-base-v2",
        "revision": "8e2f239c5f8a2c0f253781ca60135db913e5c80c",
        "seed": 2026120202,
    },
    "pythia_14m": {
        "repo": "EleutherAI/pythia-14m",
        "revision": "cf967c0a9a04383db6f7b1108d86b2962634b4ac",
        "seed": 2026120203,
    },
}


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Load F16/F32 safetensors into FP64 without third-party ML runtimes."""
    with path.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
        payload = handle.read()
    tensors: dict[str, np.ndarray] = {}
    dtypes = {"F16": "<f2", "F32": "<f4"}
    for name, record in header.items():
        if name == "__metadata__":
            continue
        dtype = dtypes[record["dtype"]]
        start, end = record["data_offsets"]
        count = math.prod(record["shape"])
        array = np.frombuffer(payload, dtype=dtype, count=count, offset=start)
        tensors[name] = array.reshape(record["shape"]).astype(np.float64)
    return tensors


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    result = x @ weight.T
    if bias is not None:
        result = result + bias
    return result


def layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalized output, zero-mean unit-variance normalized input)."""
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    u = centered / np.sqrt(variance + eps)
    return u * weight + bias, u


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def gelu_new(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / exp_x.sum(axis=axis, keepdims=True)


def split_heads(x: np.ndarray, heads: int) -> np.ndarray:
    batch, sequence, width = x.shape
    head_width = width // heads
    return x.reshape(batch, sequence, heads, head_width).transpose(0, 2, 1, 3)


def merge_heads(x: np.ndarray) -> np.ndarray:
    batch, heads, sequence, head_width = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, sequence, heads * head_width)


def bert_observed(
    t: dict[str, np.ndarray], config: dict, input_ids: np.ndarray, observed_position: int
) -> tuple[np.ndarray, np.ndarray]:
    batch, sequence = input_ids.shape
    positions = np.arange(sequence)
    prefix = "bert.embeddings."
    x = (
        t[prefix + "word_embeddings.weight"][input_ids]
        + t[prefix + "position_embeddings.weight"][positions][None, :, :]
        + t[prefix + "token_type_embeddings.weight"][np.zeros_like(input_ids)]
    )
    x, _ = layer_norm(
        x, t[prefix + "LayerNorm.weight"], t[prefix + "LayerNorm.bias"], config["layer_norm_eps"]
    )
    heads = config["num_attention_heads"]
    for layer in range(config["num_hidden_layers"]):
        prefix = f"bert.encoder.layer.{layer}."
        q = split_heads(linear(x, t[prefix + "attention.self.query.weight"], t[prefix + "attention.self.query.bias"]), heads)
        k = split_heads(linear(x, t[prefix + "attention.self.key.weight"], t[prefix + "attention.self.key.bias"]), heads)
        v = split_heads(linear(x, t[prefix + "attention.self.value.weight"], t[prefix + "attention.self.value.bias"]), heads)
        probabilities = softmax((q @ k.transpose(0, 1, 3, 2)) / math.sqrt(q.shape[-1]))
        context = merge_heads(probabilities @ v)
        attention = linear(
            context, t[prefix + "attention.output.dense.weight"], t[prefix + "attention.output.dense.bias"]
        )
        x, _ = layer_norm(
            x + attention,
            t[prefix + "attention.output.LayerNorm.weight"],
            t[prefix + "attention.output.LayerNorm.bias"],
            config["layer_norm_eps"],
        )
        intermediate = gelu(linear(x, t[prefix + "intermediate.dense.weight"], t[prefix + "intermediate.dense.bias"]))
        ffn = linear(intermediate, t[prefix + "output.dense.weight"], t[prefix + "output.dense.bias"])
        x, _ = layer_norm(
            x + ffn,
            t[prefix + "output.LayerNorm.weight"],
            t[prefix + "output.LayerNorm.bias"],
            config["layer_norm_eps"],
        )
    selected = x[:, observed_position, :]
    prefix = "cls.predictions.transform."
    transformed = gelu(linear(selected, t[prefix + "dense.weight"], t[prefix + "dense.bias"]))
    head, u = layer_norm(
        transformed, t[prefix + "LayerNorm.weight"], t[prefix + "LayerNorm.bias"], config["layer_norm_eps"]
    )
    return head, u


def albert_observed(
    t: dict[str, np.ndarray], config: dict, input_ids: np.ndarray, observed_position: int
) -> tuple[np.ndarray, np.ndarray]:
    batch, sequence = input_ids.shape
    positions = np.arange(sequence)
    prefix = "albert.embeddings."
    x = (
        t[prefix + "word_embeddings.weight"][input_ids]
        + t[prefix + "position_embeddings.weight"][positions][None, :, :]
        + t[prefix + "token_type_embeddings.weight"][np.zeros_like(input_ids)]
    )
    x, _ = layer_norm(
        x, t[prefix + "LayerNorm.weight"], t[prefix + "LayerNorm.bias"], config["layer_norm_eps"]
    )
    x = linear(
        x,
        t["albert.encoder.embedding_hidden_mapping_in.weight"],
        t["albert.encoder.embedding_hidden_mapping_in.bias"],
    )
    heads = config["num_attention_heads"]
    prefix = "albert.encoder.albert_layer_groups.0.albert_layers.0."
    for _ in range(config["num_hidden_layers"]):
        residual = x
        q = split_heads(linear(x, t[prefix + "attention.query.weight"], t[prefix + "attention.query.bias"]), heads)
        k = split_heads(linear(x, t[prefix + "attention.key.weight"], t[prefix + "attention.key.bias"]), heads)
        v = split_heads(linear(x, t[prefix + "attention.value.weight"], t[prefix + "attention.value.bias"]), heads)
        probabilities = softmax((q @ k.transpose(0, 1, 3, 2)) / math.sqrt(q.shape[-1]))
        context = merge_heads(probabilities @ v)
        attention = linear(context, t[prefix + "attention.dense.weight"], t[prefix + "attention.dense.bias"])
        x, _ = layer_norm(
            residual + attention,
            t[prefix + "attention.LayerNorm.weight"],
            t[prefix + "attention.LayerNorm.bias"],
            config["layer_norm_eps"],
        )
        residual = x
        intermediate = gelu_new(linear(x, t[prefix + "ffn.weight"], t[prefix + "ffn.bias"]))
        ffn = linear(intermediate, t[prefix + "ffn_output.weight"], t[prefix + "ffn_output.bias"])
        x, _ = layer_norm(
            residual + ffn,
            t[prefix + "full_layer_layer_norm.weight"],
            t[prefix + "full_layer_layer_norm.bias"],
            config["layer_norm_eps"],
        )
    selected = x[:, observed_position, :]
    transformed = gelu_new(linear(selected, t["predictions.dense.weight"], t["predictions.dense.bias"]))
    head, u = layer_norm(
        transformed, t["predictions.LayerNorm.weight"], t["predictions.LayerNorm.bias"], config["layer_norm_eps"]
    )
    return head, u


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def apply_partial_rope(
    q: np.ndarray, k: np.ndarray, rotary_width: int, base: float
) -> tuple[np.ndarray, np.ndarray]:
    sequence = q.shape[-2]
    positions = np.arange(sequence, dtype=np.float64)
    frequencies = 1.0 / (base ** (np.arange(0, rotary_width, 2, dtype=np.float64) / rotary_width))
    angles = positions[:, None] * frequencies[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]
    q_rot, q_pass = q[..., :rotary_width], q[..., rotary_width:]
    k_rot, k_pass = k[..., :rotary_width], k[..., rotary_width:]
    q_rot = q_rot * cos + rotate_half(q_rot) * sin
    k_rot = k_rot * cos + rotate_half(k_rot) * sin
    return np.concatenate((q_rot, q_pass), axis=-1), np.concatenate((k_rot, k_pass), axis=-1)


def pythia_observed(
    t: dict[str, np.ndarray], config: dict, input_ids: np.ndarray, observed_position: int
) -> tuple[np.ndarray, np.ndarray]:
    batch, sequence = input_ids.shape
    x = t["gpt_neox.embed_in.weight"][input_ids]
    heads = config["num_attention_heads"]
    head_width = config["hidden_size"] // heads
    rotary_width = int(head_width * config["rotary_pct"])
    causal = np.tril(np.ones((sequence, sequence), dtype=bool))
    for layer in range(config["num_hidden_layers"]):
        prefix = f"gpt_neox.layers.{layer}."
        residual = x
        attention_input, _ = layer_norm(
            x,
            t[prefix + "input_layernorm.weight"],
            t[prefix + "input_layernorm.bias"],
            config["layer_norm_eps"],
        )
        qkv = linear(
            attention_input,
            t[prefix + "attention.query_key_value.weight"],
            t[prefix + "attention.query_key_value.bias"],
        ).reshape(batch, sequence, heads, 3 * head_width)
        # GPT-NeoX interleaves Q/K/V inside each head, not as three global blocks.
        q = qkv[..., :head_width].transpose(0, 2, 1, 3)
        k = qkv[..., head_width : 2 * head_width].transpose(0, 2, 1, 3)
        v = qkv[..., 2 * head_width :].transpose(0, 2, 1, 3)
        q, k = apply_partial_rope(q, k, rotary_width, config["rotary_emb_base"])
        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(head_width)
        scores = np.where(causal[None, None, :, :], scores, -np.inf)
        probabilities = softmax(scores)
        context = merge_heads(probabilities @ v)
        attention = linear(context, t[prefix + "attention.dense.weight"], t[prefix + "attention.dense.bias"])
        mlp_input, _ = layer_norm(
            residual,
            t[prefix + "post_attention_layernorm.weight"],
            t[prefix + "post_attention_layernorm.bias"],
            config["layer_norm_eps"],
        )
        intermediate = gelu(linear(mlp_input, t[prefix + "mlp.dense_h_to_4h.weight"], t[prefix + "mlp.dense_h_to_4h.bias"]))
        mlp = linear(intermediate, t[prefix + "mlp.dense_4h_to_h.weight"], t[prefix + "mlp.dense_4h_to_h.bias"])
        x = residual + attention + mlp
    selected = x[:, observed_position, :]
    head, u = layer_norm(
        selected,
        t["gpt_neox.final_layer_norm.weight"],
        t["gpt_neox.final_layer_norm.bias"],
        config["layer_norm_eps"],
    )
    return head, u


def make_inputs(model_key: str, config: dict, total: int, sequence_length: int) -> tuple[np.ndarray, int, dict]:
    rng = np.random.default_rng(MODEL_SPECS[model_key]["seed"])
    vocab = config["vocab_size"]
    ids = rng.integers(1000, vocab, size=(total, sequence_length), dtype=np.int64)
    if model_key == "bert_tiny":
        special = {"cls": 101, "sep": 102, "mask": 103}
        ids[:, 0] = special["cls"]
        ids[:, -1] = special["sep"]
        observed_position = sequence_length // 2
        ids[:, observed_position] = special["mask"]
    elif model_key == "albert_base_v2":
        special = {"cls": 2, "sep": 3, "mask": 4}
        ids[:, 0] = special["cls"]
        ids[:, -1] = special["sep"]
        observed_position = sequence_length // 2
        ids[:, observed_position] = special["mask"]
    else:
        special = {"bos": 0}
        ids[:, 0] = special["bos"]
        observed_position = sequence_length - 1
    return ids, observed_position, special


def collect_observations(
    model_key: str,
    t: dict[str, np.ndarray],
    config: dict,
    ids: np.ndarray,
    observed_position: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if model_key == "bert_tiny":
        function = bert_observed
        embedding = t["bert.embeddings.word_embeddings.weight"]
        bias = t["cls.predictions.bias"]
    elif model_key == "albert_base_v2":
        function = albert_observed
        embedding = t["albert.embeddings.word_embeddings.weight"]
        bias = t["predictions.bias"]
    else:
        function = pythia_observed
        embedding = t["embed_out.weight"]
        bias = np.zeros(embedding.shape[0], dtype=np.float64)
    logits_parts, normalized_parts = [], []
    for start in range(0, len(ids), batch_size):
        head, u = function(t, config, ids[start : start + batch_size], observed_position)
        logits_parts.append(linear(head, embedding, bias))
        normalized_parts.append(u)
    logits = np.concatenate(logits_parts)
    normalized = np.concatenate(normalized_parts)
    if not np.all(np.isfinite(logits)):
        raise ValueError(f"Non-finite logits for {model_key}")
    return logits, normalized, embedding, bias, normalized_parts[0]


def centered_composite_truth(
    model_key: str, t: dict[str, np.ndarray], embedding: np.ndarray, output_bias: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if model_key == "bert_tiny":
        gamma = t["cls.predictions.transform.LayerNorm.weight"]
        beta = t["cls.predictions.transform.LayerNorm.bias"]
    elif model_key == "albert_base_v2":
        gamma = t["predictions.LayerNorm.weight"]
        beta = t["predictions.LayerNorm.bias"]
    else:
        gamma = t["gpt_neox.final_layer_norm.weight"]
        beta = t["gpt_neox.final_layer_norm.bias"]
    # Exact deterministic orthonormal basis of 1-perp, without a black-box SVD.
    width = embedding.shape[1]
    basis = np.zeros((width, width - 1), dtype=np.float64)
    for column in range(width - 1):
        basis[column, column] = width - column - 1
        basis[column + 1 :, column] = -1.0
        basis[:, column] /= np.linalg.norm(basis[:, column])
    composite = embedding * gamma[None, :]
    composite = composite @ basis
    offset = embedding @ beta + output_bias
    return composite, offset, basis


def probability_observation(logits: np.ndarray) -> tuple[np.ndarray, int]:
    """Simulate exact FP64 full probabilities, then remove softmax's query constant."""
    log_probabilities = logits - logsumexp(logits, axis=1, keepdims=True)
    probabilities = np.exp(log_probabilities)
    zero_count = int(np.count_nonzero(probabilities == 0))
    if zero_count:
        raise ValueError(f"Full-probability path has {zero_count} FP64 underflows")
    observed = np.log(probabilities)
    observed -= observed.mean(axis=1, keepdims=True)
    return observed, zero_count


def relative_norm(numerator: np.ndarray, denominator: np.ndarray) -> float:
    return float(np.linalg.norm(numerator.ravel()) / np.linalg.norm(denominator.ravel()))


def recover_affine_head(
    train: np.ndarray,
    test: np.ndarray,
    true_composite: np.ndarray,
    true_offset: np.ndarray | None,
    rank: int,
    center_across_queries: bool,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Recover with SVD; only this function's last evaluation section sees truth."""
    if center_across_queries:
        mean = train.mean(axis=0)
        train_centered = train - mean
        test_centered = test - mean
    else:
        mean = np.zeros(train.shape[1], dtype=np.float64)
        train_centered = train.copy()
        test_centered = test
    started = time.perf_counter()
    _, singular_values, vt = svd(
        train_centered,
        full_matrices=False,
        check_finite=False,
        overwrite_a=True,
        lapack_driver="gesdd",
    )
    svd_seconds = time.perf_counter() - started
    q = vt[:rank].T.copy()
    del vt
    recovered_composite = q * singular_values[:rank][None, :]

    # Black-box-only held-out reconstruction in the recovered output subspace.
    test_projection = test_centered @ q
    test_residual = test_centered - test_projection @ q.T
    threshold = float(singular_values[0] * 1e-10)
    numerical_rank = int(np.count_nonzero(singular_values > threshold))
    retained_energy = float(np.sum(singular_values[:rank] ** 2) / np.sum(singular_values**2))
    train_relative_residual = float(
        math.sqrt(np.sum(singular_values[rank:] ** 2) / np.sum(singular_values**2))
    )
    metrics = {
        "rank_target": int(rank),
        "center_across_queries": center_across_queries,
        "svd_seconds": svd_seconds,
        "singular_value_count": int(len(singular_values)),
        "numerical_rank_at_1e-10_relative": numerical_rank,
        "largest_singular_value": float(singular_values[0]),
        "smallest_retained_singular_value": float(singular_values[rank - 1]),
        "largest_discarded_singular_value": float(singular_values[rank]),
        "spectral_gap_retained_over_discarded": float(singular_values[rank - 1] / singular_values[rank]),
        "retained_energy": retained_energy,
        "train_relative_residual": train_relative_residual,
        "heldout_relative_residual": relative_norm(test_residual, test_centered),
        "heldout_max_absolute_residual": float(np.max(np.abs(test_residual))),
        "all_metric_inputs_finite": bool(
            np.all(np.isfinite(train)) and np.all(np.isfinite(test)) and np.all(np.isfinite(singular_values))
        ),
    }

    # Truth enters here only for post-recovery evaluation, never for SVD/projection.
    gram = true_composite.T @ true_composite
    cross = true_composite.T @ recovered_composite
    gram_condition = float(np.linalg.cond(gram))
    if gram_condition < 1e12:
        alignment = np.linalg.solve(gram, cross)
        alignment_solver = "normal_equations"
    else:
        alignment = np.linalg.lstsq(true_composite, recovered_composite, rcond=None)[0]
        alignment_solver = "least_squares_fallback"
    metrics.update(
        {
            "posthoc_equivalence_relative_error": relative_norm(
                recovered_composite - true_composite @ alignment, recovered_composite
            ),
            "posthoc_alignment_gram_condition": gram_condition,
            "posthoc_alignment_solver": alignment_solver,
        }
    )
    if true_offset is not None and center_across_queries:
        difference = mean - true_offset
        difference_perp = difference - q @ (q.T @ difference)
        offset_perp = true_offset - q @ (q.T @ true_offset)
        metrics["identifiable_offset_complement_relative_error"] = relative_norm(difference_perp, offset_perp)
        metrics["identifiable_offset_complement_absolute_error"] = float(np.linalg.norm(difference_perp))
    artifacts = {
        "singular_values": singular_values,
        "training_mean": mean,
        "recovered_right_basis": q,
        "recovered_singular_values": singular_values[:rank],
    }
    return metrics, artifacts


def run_model(model_key: str, train_queries: int, test_queries: int, sequence_length: int, batch_size: int) -> dict:
    started = time.perf_counter()
    spec = MODEL_SPECS[model_key]
    model_dir = CHECKPOINTS / model_key
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tensors = load_safetensors(model_dir / "model.safetensors")
    ids, observed_position, special = make_inputs(model_key, config, train_queries + test_queries, sequence_length)
    train_ids, test_ids = ids[:train_queries], ids[train_queries:]
    train_logits, train_u, embedding, output_bias, _ = collect_observations(
        model_key, tensors, config, train_ids, observed_position, batch_size
    )
    test_logits, test_u, _, _, _ = collect_observations(
        model_key, tensors, config, test_ids, observed_position, batch_size
    )
    composite, offset, normalized_basis = centered_composite_truth(model_key, tensors, embedding, output_bias)
    identity_numerator = train_logits - (train_u @ normalized_basis @ composite.T + offset)
    identity_error = relative_norm(identity_numerator, train_logits)
    if identity_error > 1e-12:
        raise ValueError(f"Head identity check failed for {model_key}: {identity_error}")

    result = {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "checkpoint_parameter_count_including_auxiliary_heads": int(sum(x.size for x in tensors.values())),
        "config": config,
        "input_control": "discrete token IDs only",
        "observed_position": observed_position,
        "sequence_length": sequence_length,
        "special_token_ids": special,
        "train_queries": train_queries,
        "test_queries": test_queries,
        "oracle_precision": "checkpoint tensors converted to FP64; deterministic NumPy forward; dropout disabled",
        "head_identity_relative_error": identity_error,
        "tied_output_embedding_shape": list(embedding.shape),
        "experiments": {},
    }
    if model_key == "albert_base_v2":
        result["albert_output_bias"] = {
            "active_tensor": "predictions.bias",
            "active_tensor_l2_norm": float(np.linalg.norm(tensors["predictions.bias"])),
            "decoder_bias_placeholder_all_zero": bool(np.all(tensors["predictions.decoder.bias"] == 0)),
            "active_minus_placeholder_max_absolute_difference": float(
                np.max(np.abs(tensors["predictions.bias"] - tensors["predictions.decoder.bias"]))
            ),
        }

    artifact_data: dict[str, np.ndarray] = {"train_ids": train_ids, "test_ids": test_ids}

    if model_key == "pythia_14m":
        # Raw affine scores retain the beta direction and have rank d.
        raw_metrics, raw_artifacts = recover_affine_head(
            train_logits,
            test_logits,
            embedding,
            None,
            rank=embedding.shape[1],
            center_across_queries=False,
        )
        raw_metrics["observation"] = "full raw scores, direct SVD"
        raw_metrics["recoverable_object"] = "W=embed_out.weight up to a right d-by-d invertible transform"
        result["experiments"]["raw_scores_direct"] = raw_metrics
        for name, value in raw_artifacts.items():
            artifact_data["raw_scores_direct__" + name] = value

    # All three architectures have a final LN, hence rank d-1 (or e-1) after centering.
    raw_metrics, raw_artifacts = recover_affine_head(
        train_logits,
        test_logits,
        composite,
        offset,
        rank=composite.shape[1],
        center_across_queries=True,
    )
    raw_metrics["observation"] = "full raw scores, centered across queries"
    raw_metrics["recoverable_object"] = "effective post-LN composite head, modulo the unobservable LN all-ones direction"
    result["experiments"]["raw_scores_centered"] = raw_metrics
    for name, value in raw_artifacts.items():
        artifact_data["raw_scores_centered__" + name] = value

    train_probability, train_zero = probability_observation(train_logits)
    test_probability, test_zero = probability_observation(test_logits)
    probability_composite = composite - composite.mean(axis=0, keepdims=True)
    probability_offset = offset - offset.mean()
    probability_metrics, probability_artifacts = recover_affine_head(
        train_probability,
        test_probability,
        probability_composite,
        probability_offset,
        rank=composite.shape[1],
        center_across_queries=True,
    )
    probability_metrics["observation"] = "full FP64 probabilities -> log -> subtract vocabulary mean per query -> center across queries"
    probability_metrics["recoverable_object"] = "P_V times the effective post-LN composite head; vocabulary-common shifts are not identifiable"
    probability_metrics["fp64_probability_underflow_count"] = train_zero + test_zero
    result["experiments"]["full_probabilities_centered"] = probability_metrics
    for name, value in probability_artifacts.items():
        artifact_data["full_probabilities_centered__" + name] = value

    np.savez(ARTIFACTS / f"{model_key}_recovery_artifacts.npz", **artifact_data)
    result["elapsed_seconds"] = time.perf_counter() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(MODEL_SPECS), default=list(MODEL_SPECS))
    parser.add_argument("--train-queries", type=int, default=192)
    parser.add_argument("--test-queries", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.train_queries < 129 or args.test_queries < 1:
        raise ValueError("Use at least 129 training queries and one held-out query")

    results_path = ROOT / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        results = {
            "protocol": {
                "threat_model": "attacker controls discrete token IDs and observes full raw scores or full probabilities at one specified position",
                "excluded": "no hidden-state access, no continuous-input control, no top-k/top-1 observations",
                "train_queries": args.train_queries,
                "test_queries": args.test_queries,
                "sequence_length": args.sequence_length,
                "precision": "FP64 black-box oracle over real checkpoint parameters; not an online low-precision service test",
                "truth_usage": "checkpoint truth is used only for post-recovery equivalence evaluation and local oracle forward computation",
                "numpy_version": np.__version__,
            },
            "models": {},
        }
    for model_key in args.models:
        print(f"RUNNING {model_key}", flush=True)
        model_result = run_model(
            model_key, args.train_queries, args.test_queries, args.sequence_length, args.batch_size
        )
        results["models"][model_key] = model_result
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"FINISHED {model_key}", flush=True)
        for name, metrics in model_result["experiments"].items():
            print(
                name,
                "rank", metrics["numerical_rank_at_1e-10_relative"],
                "equivalence", metrics["posthoc_equivalence_relative_error"],
                "heldout", metrics["heldout_relative_residual"],
                flush=True,
            )


if __name__ == "__main__":
    main()
