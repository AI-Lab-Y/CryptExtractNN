"""在真实 Gemma 3 270M 上迁移完整 logit/logprob/probability 输出头恢复。

威胁模型：恢复端只读取离散 token 查询产生的最后位置完整词表分数；不读取隐藏状态，
不控制连续输入。oracle 使用本地真实 BF16 checkpoint 的张量值，转换为 FP64 后做确定性
前向。真值嵌入与最终 norm 只在恢复和独立留出验证结束后用于等价误差评估。

前向依据（本地配置标注 transformers 4.55.0.dev0）：
https://raw.githubusercontent.com/huggingface/transformers/v4.55.0/src/transformers/models/gemma3/modeling_gemma3.py

示例：
  python run_gemma3_full_output_recovery.py --self-test-only
  python run_gemma3_full_output_recovery.py --generation-only
  python run_gemma3_full_output_recovery.py

默认 768 train + 128 heldout，T=8，三种模式共享同一批 raw logits。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "models" / "google__gemma-3-270m"
ARTIFACTS = HERE / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
SEED = 2026120205
SOURCE_REFERENCE = (
    "https://raw.githubusercontent.com/huggingface/transformers/v4.55.0/"
    "src/transformers/models/gemma3/modeling_gemma3.py"
)
MODES = ("logit", "logprob", "probability")


class SafeTensorReader:
    """按需读取 Safetensors；BF16 仅在当前张量或词表块上转换为 FP64。"""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as handle:
            self.header_length = struct.unpack("<Q", handle.read(8))[0]
            self.header = json.loads(handle.read(self.header_length))
        self.base = 8 + self.header_length
        self.mapping = np.memmap(path, mode="r", dtype=np.uint8)
        self.records = {k: v for k, v in self.header.items() if k != "__metadata__"}

    def bits(self, name: str, rows: slice | None = None) -> tuple[np.ndarray, str]:
        record = self.records[name]
        dtype = record["dtype"]
        np_dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[dtype]
        start, end = record["data_offsets"]
        view = np.frombuffer(
            self.mapping[self.base + start:self.base + end], dtype=np_dtype
        ).reshape(record["shape"])
        if rows is not None:
            view = view[rows]
        return view, dtype

    @staticmethod
    def convert(bits: np.ndarray, dtype: str) -> np.ndarray:
        if dtype == "BF16":
            contiguous = np.ascontiguousarray(bits, dtype=np.uint16)
            widened = contiguous.astype(np.uint32)
            widened <<= 16
            return widened.view(np.float32).astype(np.float64)
        return np.ascontiguousarray(bits).astype(np.float64)

    def tensor(self, name: str, rows: slice | None = None) -> np.ndarray:
        bits, dtype = self.bits(name, rows)
        return self.convert(bits, dtype)

    def selected_embedding(self, indices: np.ndarray) -> np.ndarray:
        bits, dtype = self.bits("model.embed_tokens.weight")
        return self.convert(bits[indices], dtype)

    def parameter_count(self) -> int:
        return int(sum(math.prod(record["shape"]) for record in self.records.values()))


def bf16_round_scalar(value: float) -> float:
    """与 BF16 round-to-nearest-even 对应的标量常量转换。"""
    bits = int(np.asarray([value], dtype=np.float32).view(np.uint32)[0])
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return float(np.asarray([rounded], dtype=np.uint32).view(np.float32)[0])


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    # Gemma3RMSNorm: normalized x * (1 + weight)，不是 Llama 型直接乘 weight。
    normalized = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return normalized * (1.0 + weight)


def linear(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return x @ weight.T


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def rope_tables(sequence: int, width: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    frequencies = 1.0 / (theta ** (np.arange(0, width, 2, dtype=np.float64) / width))
    angles = np.arange(sequence, dtype=np.float64)[:, None] * frequencies[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles), np.sin(angles)


def apply_rope(q: np.ndarray, k: np.ndarray, cos: np.ndarray, sin: np.ndarray):
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def merge_heads(x: np.ndarray) -> np.ndarray:
    batch, heads, sequence, width = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, sequence, heads * width)


def qkv_projections(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str,
                    config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch, sequence, _ = x.shape
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    width = config["head_dim"]
    q = linear(x, weights[prefix + "q_proj.weight"]).reshape(batch, sequence, heads, width)
    k = linear(x, weights[prefix + "k_proj.weight"]).reshape(batch, sequence, kv_heads, width)
    v = linear(x, weights[prefix + "v_proj.weight"]).reshape(batch, sequence, kv_heads, width)
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    q = rms_norm(q, weights[prefix + "q_norm.weight"], config["rms_norm_eps"])
    k = rms_norm(k, weights[prefix + "k_norm.weight"], config["rms_norm_eps"])
    return q, k, v


def causal_mask(sequence: int) -> np.ndarray:
    return np.tril(np.ones((sequence, sequence), dtype=bool))


def softmax_last(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    p = np.exp(shifted)
    return p / np.sum(p, axis=-1, keepdims=True)


def attention_vectorized(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str,
                         config: dict, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    batch, _, _ = x.shape
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    q, k, v = qkv_projections(x, weights, prefix, config)
    q, k = apply_rope(q, k, cos, sin)
    groups = heads // kv_heads
    k = np.repeat(k, groups, axis=1)
    v = np.repeat(v, groups, axis=1)
    scaling = config["query_pre_attn_scalar"] ** -0.5
    scores = (q @ k.transpose(0, 1, 3, 2)) * scaling
    mask = causal_mask(scores.shape[-1])
    scores = np.where(mask[None, None, :, :], scores, -np.inf)
    probabilities = softmax_last(scores)
    context = merge_heads(probabilities @ v)
    return linear(context, weights[prefix + "o_proj.weight"])


def attention_explicit_heads(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str,
                             config: dict, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """独立 head 循环，仅用于检查 GQA repeat 和向量注意力实现。"""
    batch, sequence, _ = x.shape
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    width = config["head_dim"]
    q, k, v = qkv_projections(x, weights, prefix, config)
    q, k = apply_rope(q, k, cos, sin)
    groups = heads // kv_heads
    scaling = config["query_pre_attn_scalar"] ** -0.5
    mask = causal_mask(sequence)
    merged = np.empty((batch, sequence, heads * width), dtype=np.float64)
    for head in range(heads):
        kv_head = head // groups
        scores = (q[:, head] @ k[:, kv_head].transpose(0, 2, 1)) * scaling
        scores = np.where(mask[None, :, :], scores, -np.inf)
        context = softmax_last(scores) @ v[:, kv_head]
        merged[:, :, head * width:(head + 1) * width] = context
    return linear(merged, weights[prefix + "o_proj.weight"])


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def layer_weight_names(layer: int) -> list[str]:
    prefix = f"model.layers.{layer}."
    return [
        prefix + "input_layernorm.weight",
        prefix + "post_attention_layernorm.weight",
        prefix + "pre_feedforward_layernorm.weight",
        prefix + "post_feedforward_layernorm.weight",
        prefix + "self_attn.q_proj.weight",
        prefix + "self_attn.k_proj.weight",
        prefix + "self_attn.v_proj.weight",
        prefix + "self_attn.o_proj.weight",
        prefix + "self_attn.q_norm.weight",
        prefix + "self_attn.k_norm.weight",
        prefix + "mlp.gate_proj.weight",
        prefix + "mlp.up_proj.weight",
        prefix + "mlp.down_proj.weight",
    ]


def forward_normalized(reader: SafeTensorReader, config: dict, input_ids: np.ndarray,
                       self_test: bool = False) -> tuple[np.ndarray, dict]:
    bits, dtype = reader.bits("model.embed_tokens.weight")
    x = reader.convert(bits[input_ids], dtype)
    # 官方 BF16 模块将 embed_scale.to(weight.dtype)；sqrt(640) 的 BF16 值为 25.25。
    embed_scale = bf16_round_scalar(config["hidden_size"] ** 0.5)
    x = x * embed_scale
    sequence = input_ids.shape[1]
    local_rope = rope_tables(sequence, config["head_dim"], config["rope_local_base_freq"])
    global_rope = rope_tables(sequence, config["head_dim"], config["rope_theta"])
    tests = {"attention_head_loop": {}, "embed_scale_bf16": embed_scale}
    for layer in range(config["num_hidden_layers"]):
        weights = {name: reader.tensor(name) for name in layer_weight_names(layer)}
        prefix = f"model.layers.{layer}."
        attention_prefix = prefix + "self_attn."
        rope = local_rope if config["layer_types"][layer] == "sliding_attention" else global_rope

        residual = x
        normalized = rms_norm(x, weights[prefix + "input_layernorm.weight"], config["rms_norm_eps"])
        attention = attention_vectorized(normalized, weights, attention_prefix, config, *rope)
        if self_test and layer in (0, 5):
            reference = attention_explicit_heads(normalized, weights, attention_prefix, config, *rope)
            difference = float(np.max(np.abs(attention - reference)))
            tests["attention_head_loop"][f"layer_{layer}_{config['layer_types'][layer]}"] = difference
            if difference > 1e-10:
                raise ValueError(f"Attention self-test failed at layer {layer}: {difference}")
            del reference
        attention = rms_norm(
            attention, weights[prefix + "post_attention_layernorm.weight"], config["rms_norm_eps"]
        )
        x = residual + attention

        residual = x
        normalized = rms_norm(x, weights[prefix + "pre_feedforward_layernorm.weight"], config["rms_norm_eps"])
        gate = linear(normalized, weights[prefix + "mlp.gate_proj.weight"])
        up = linear(normalized, weights[prefix + "mlp.up_proj.weight"])
        mlp = linear(gelu_tanh(gate) * up, weights[prefix + "mlp.down_proj.weight"])
        mlp = rms_norm(mlp, weights[prefix + "post_feedforward_layernorm.weight"], config["rms_norm_eps"])
        x = residual + mlp
        del weights, residual, normalized, attention, gate, up, mlp
        gc.collect()

    normalized = rms_norm(x, reader.tensor("model.norm.weight"), config["rms_norm_eps"])
    if not np.all(np.isfinite(normalized)):
        raise ValueError("Non-normalized forward produced non-finite values")
    return normalized, tests


def make_inputs(train: int, test: int, sequence: int, vocab: int, bos: int):
    rng = np.random.default_rng(SEED)
    ids = rng.integers(1000, vocab, size=(train + test, sequence), dtype=np.int64)
    ids[:, 0] = bos
    return ids[:train], ids[train:]


def run_self_test(reader: SafeTensorReader, config: dict) -> dict:
    rng = np.random.default_rng(SEED)
    ids = rng.integers(1000, config["vocab_size"], size=(2, 8), dtype=np.int64)
    ids[:, 0] = config["bos_token_id"]
    full, tests = forward_normalized(reader, config, ids, self_test=True)
    prefix, _ = forward_normalized(reader, config, ids[:, :7], self_test=False)
    causal_difference = float(np.max(np.abs(full[:, :7] - prefix)))
    tests["causal_prefix_max_absolute_difference"] = causal_difference
    if causal_difference > 1e-9:
        raise ValueError(f"Causal prefix self-test failed: {causal_difference}")

    selected = np.asarray([0, 1, 2, 3, 10, 100, 1000, 4095], dtype=np.int64)
    embedding = reader.selected_embedding(selected)
    head = full[:, -1, :]
    matrix = head @ embedding.T
    direct = np.asarray([[np.dot(head[i], embedding[j]) for j in range(len(selected))]
                         for i in range(len(head))])
    tests["selected_logits_matrix_vs_dot_max_absolute_difference"] = float(np.max(np.abs(matrix - direct)))
    tests["sample_last_hidden_finite"] = bool(np.all(np.isfinite(full)))
    tests["sample_last_hidden_rms"] = float(np.sqrt(np.mean(full[:, -1, :] ** 2)))
    tests["source_reference"] = SOURCE_REFERENCE
    tests["official_transformers_runtime_crosscheck"] = {
        "performed": False,
        "reason": "当前 Python 环境未安装 torch/transformers；这里是按 v4.55.0 源码实现的 FP64 oracle。",
    }
    path = HERE / "self_test.json"
    path.write_text(json.dumps(tests, ensure_ascii=False, indent=2), encoding="utf-8")
    return tests


def generate_scores(reader: SafeTensorReader, config: dict, train_ids: np.ndarray,
                    test_ids: np.ndarray, prompt_batch: int, vocab_block: int) -> dict:
    vocab = config["vocab_size"]
    started = time.perf_counter()
    for label, ids in (("train", train_ids), ("test", test_ids)):
        output = np.memmap(
            ARTIFACTS / f"{label}_raw_scores.f64", mode="w+", dtype=np.float64,
            shape=(len(ids), vocab),
        )
        for start in range(0, len(ids), prompt_batch):
            chunk_started = time.perf_counter()
            chunk_ids = ids[start:start + prompt_batch]
            normalized, _ = forward_normalized(reader, config, chunk_ids, self_test=False)
            head = normalized[:, -1, :]
            for vocab_start in range(0, vocab, vocab_block):
                vocab_end = min(vocab_start + vocab_block, vocab)
                embedding = reader.tensor(
                    "model.embed_tokens.weight", rows=slice(vocab_start, vocab_end)
                )
                logits = head @ embedding.T
                if not np.all(np.isfinite(logits)):
                    raise ValueError(f"Non-finite logits in {label} chunk {start}")
                output[start:start + len(chunk_ids), vocab_start:vocab_end] = logits
                del embedding, logits
            output.flush()
            print(f"SCORES {label} {start + len(chunk_ids)}/{len(ids)} "
                  f"seconds={time.perf_counter() - chunk_started:.2f}", flush=True)
            del normalized, head
            gc.collect()
        del output
    return {"generation_seconds": time.perf_counter() - started}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transform_raw(raw: np.ndarray, mode: str) -> tuple[np.ndarray, dict]:
    if mode == "logit":
        observed = np.array(raw, dtype=np.float64, copy=True)
        metadata = {}
    else:
        maximum = np.max(raw, axis=1, keepdims=True)
        shifted = raw - maximum
        log_normalizer = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        logprob = shifted - log_normalizer
        probability_sum_error = float(np.max(np.abs(np.sum(np.exp(logprob), axis=1) - 1.0)))
        if mode == "logprob":
            observed = logprob
            metadata = {"max_abs_probability_sum_error": probability_sum_error}
        elif mode == "probability":
            probability = np.exp(logprob)
            underflow = int(np.count_nonzero(probability == 0.0))
            minimum = float(np.min(probability))
            observed = np.log(probability)
            metadata = {
                "max_abs_probability_sum_error": probability_sum_error,
                "minimum_probability": minimum,
                "probability_underflow_count": underflow,
                "exp_log_roundtrip_max_absolute_error": float(np.max(np.abs(observed - logprob))),
            }
            if underflow:
                raise ValueError("FP64 probability underflow prevents complete log(probability) recovery")
        else:
            raise ValueError(mode)
    # 第一条居中：每条查询减去词表均值，消去 softmax 的任意逐查询常数。
    observed -= np.mean(observed, axis=1, keepdims=True)
    return observed, metadata


def materialize_observations(raw: np.memmap, mode: str, output_path: Path,
                             row_block: int = 16) -> dict:
    output = np.memmap(output_path, mode="w+", dtype=np.float64, shape=raw.shape)
    combined = {}
    for start in range(0, len(raw), row_block):
        end = min(start + row_block, len(raw))
        observed, metadata = transform_raw(np.asarray(raw[start:end]), mode)
        output[start:end] = observed
        for key, value in metadata.items():
            if key == "probability_underflow_count":
                combined[key] = combined.get(key, 0) + value
            elif key == "minimum_probability":
                combined[key] = min(combined.get(key, np.inf), value)
            else:
                combined[key] = max(combined.get(key, 0.0), value)
        del observed
    output.flush()
    del output
    return combined


def compute_training_mean(scores: np.memmap, row_block: int = 16) -> np.ndarray:
    mean = np.zeros(scores.shape[1], dtype=np.float64)
    for start in range(0, len(scores), row_block):
        mean += np.asarray(scores[start:start + row_block]).sum(axis=0)
    return mean / len(scores)


def centered_query_gram(scores: np.memmap, mean: np.ndarray, block: int) -> np.ndarray:
    n = len(scores)
    gram = np.zeros((n, n), dtype=np.float64)
    started = time.perf_counter()
    for i in range(0, n, block):
        i_end = min(i + block, n)
        # 第二条居中：同一 token 坐标减训练查询均值。
        xi = np.asarray(scores[i:i_end]) - mean
        for j in range(0, i_end, block):
            j_end = min(j + block, n)
            xj = np.asarray(scores[j:j_end]) - mean
            value = xi @ xj.T
            gram[i:i_end, j:j_end] = value
            if j != i:
                gram[j:j_end, i:i_end] = value.T
            del xj, value
        del xi
        print(f"GRAM rows {i_end}/{n} seconds={time.perf_counter() - started:.2f}", flush=True)
    return (gram + gram.T) * 0.5


def recover_right_subspace(scores: np.memmap, mean: np.ndarray, left_vectors: np.ndarray,
                           singular_values: np.ndarray, vocab_block: int, path: Path):
    vocab = scores.shape[1]
    rank = left_vectors.shape[1]
    q = np.memmap(path, mode="w+", dtype=np.float64, shape=(vocab, rank))
    basis_gram = np.zeros((rank, rank), dtype=np.float64)
    for start in range(0, vocab, vocab_block):
        end = min(start + vocab_block, vocab)
        x = np.asarray(scores[:, start:end]) - mean[start:end]
        q_block = (x.T @ left_vectors) / singular_values[None, :]
        q[start:end] = q_block
        basis_gram += q_block.T @ q_block
        del x, q_block
    q.flush()
    return q, basis_gram


def heldout_projection(test_scores: np.memmap, mean: np.ndarray, q: np.memmap,
                       basis_gram: np.ndarray, vocab_block: int) -> dict:
    n_test, vocab = test_scores.shape
    rank = q.shape[1]
    test_q = np.zeros((n_test, rank), dtype=np.float64)
    total_norm_squared = 0.0
    for start in range(0, vocab, vocab_block):
        end = min(start + vocab_block, vocab)
        y = np.asarray(test_scores[:, start:end]) - mean[start:end]
        total_norm_squared += float(np.sum(y * y))
        test_q += y @ q[start:end]
        del y
    coefficients = np.linalg.solve(basis_gram, test_q.T).T
    residual_squared = 0.0
    max_absolute = 0.0
    for start in range(0, vocab, vocab_block):
        end = min(start + vocab_block, vocab)
        y = np.asarray(test_scores[:, start:end]) - mean[start:end]
        residual = y - coefficients @ q[start:end].T
        residual_squared += float(np.sum(residual * residual))
        max_absolute = max(max_absolute, float(np.max(np.abs(residual))))
        del y, residual
    return {
        "heldout_relative_residual": math.sqrt(residual_squared / total_norm_squared),
        "heldout_max_absolute_residual": max_absolute,
        "heldout_total_norm": math.sqrt(total_norm_squared),
        "recovered_basis_gram_condition": float(np.linalg.cond(basis_gram)),
    }


def truth_equivalence(reader: SafeTensorReader, q: np.memmap, singular_values: np.ndarray,
                      vocab_block: int) -> dict:
    """恢复完成后才调用：P E diag(1+gamma) 与恢复子空间/等价矩阵比较。"""
    started = time.perf_counter()
    gamma = 1.0 + reader.tensor("model.norm.weight")
    width = len(gamma)
    rank = q.shape[1]
    vocab = len(q)
    embedding_sum = np.zeros(width, dtype=np.float64)
    for start in range(0, vocab, vocab_block):
        end = min(start + vocab_block, vocab)
        embedding_sum += reader.tensor(
            "model.embed_tokens.weight", rows=slice(start, end)
        ).sum(axis=0)
    vocabulary_mean = embedding_sum / vocab * gamma

    true_gram = np.zeros((width, width), dtype=np.float64)
    true_q_cross = np.zeros((width, rank), dtype=np.float64)
    for start in range(0, vocab, vocab_block):
        end = min(start + vocab_block, vocab)
        effective = reader.tensor(
            "model.embed_tokens.weight", rows=slice(start, end)
        ) * gamma[None, :] - vocabulary_mean[None, :]
        q_block = np.asarray(q[start:end])
        true_gram += effective.T @ effective
        true_q_cross += effective.T @ q_block
        del effective, q_block

    gram_condition = float(np.linalg.cond(true_gram))
    cross = true_q_cross * singular_values[None, :]
    if gram_condition < 1e12:
        alignment = np.linalg.solve(true_gram, cross)
        solver = "normal_equations"
    else:
        alignment = np.linalg.lstsq(true_gram, cross, rcond=None)[0]
        solver = "normal_equations_least_squares_fallback"

    residual_squared = 0.0
    recovered_norm_squared = 0.0
    projection_residual_squared = 0.0
    true_norm_squared = 0.0
    max_absolute = 0.0
    for start in range(0, vocab, vocab_block):
        end = min(start + vocab_block, vocab)
        effective = reader.tensor(
            "model.embed_tokens.weight", rows=slice(start, end)
        ) * gamma[None, :] - vocabulary_mean[None, :]
        q_block = np.asarray(q[start:end])
        recovered = q_block * singular_values[None, :]
        residual = recovered - effective @ alignment
        projection_residual = effective - q_block @ true_q_cross.T
        residual_squared += float(np.sum(residual * residual))
        recovered_norm_squared += float(np.sum(recovered * recovered))
        projection_residual_squared += float(np.sum(projection_residual * projection_residual))
        true_norm_squared += float(np.sum(effective * effective))
        max_absolute = max(max_absolute, float(np.max(np.abs(residual))))
        del effective, q_block, recovered, residual, projection_residual
    return {
        "posthoc_equivalence_relative_error": math.sqrt(residual_squared / recovered_norm_squared),
        "posthoc_equivalence_max_absolute_error": max_absolute,
        "posthoc_projection_relative_error": math.sqrt(projection_residual_squared / true_norm_squared),
        "posthoc_alignment_gram_condition": gram_condition,
        "posthoc_alignment_solver": solver,
        "truth_target": "P E diag(1 + model.norm.weight)",
        "truth_evaluation_seconds": time.perf_counter() - started,
    }


def recover_mode(reader: SafeTensorReader, config: dict, mode: str, train_count: int,
                 test_count: int, vocab_block: int, gram_block: int) -> dict:
    mode_dir = ARTIFACTS / mode
    mode_dir.mkdir(exist_ok=True)
    result_path = mode_dir / "mode_results.json"
    if result_path.exists():
        print(f"REUSING {mode} results", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))
    started = time.perf_counter()
    vocab = config["vocab_size"]
    train_raw = np.memmap(ARTIFACTS / "train_raw_scores.f64", mode="r",
                          dtype=np.float64, shape=(train_count, vocab))
    test_raw = np.memmap(ARTIFACTS / "test_raw_scores.f64", mode="r",
                         dtype=np.float64, shape=(test_count, vocab))
    observation_metadata = {}
    for label, raw in (("train", train_raw), ("test", test_raw)):
        observation_metadata[label] = materialize_observations(
            raw, mode, mode_dir / f"{label}_observed.f64"
        )
    train = np.memmap(mode_dir / "train_observed.f64", mode="r", dtype=np.float64,
                      shape=(train_count, vocab))
    test = np.memmap(mode_dir / "test_observed.f64", mode="r", dtype=np.float64,
                     shape=(test_count, vocab))

    mean = compute_training_mean(train)
    np.save(mode_dir / "training_query_mean.npy", mean)
    print(f"MODE {mode}: computing Gram", flush=True)
    gram = centered_query_gram(train, mean, gram_block)
    eigenvalues, eigenvectors = eigh(gram, check_finite=False, overwrite_a=True, driver="evd")
    descending_values = eigenvalues[::-1].copy()
    descending_vectors = eigenvectors[:, ::-1]
    singular_all = np.sqrt(np.maximum(descending_values, 0.0))
    rank = config["hidden_size"]
    if len(singular_all) <= rank:
        raise ValueError("Not enough queries for target rank and discarded spectrum")
    left = np.ascontiguousarray(descending_vectors[:, :rank])
    singular = singular_all[:rank].copy()
    if singular[-1] <= 0:
        raise ValueError("Retained singular value is not positive")
    np.save(mode_dir / "singular_values.npy", singular_all)
    np.save(mode_dir / "left_vectors.npy", left)

    q, basis_gram = recover_right_subspace(
        train, mean, left, singular, vocab_block, mode_dir / "recovered_right_basis.f64"
    )
    np.save(mode_dir / "recovered_basis_gram.npy", basis_gram)
    basis_orthogonality = float(np.max(np.abs(basis_gram - np.eye(rank))))
    heldout = heldout_projection(test, mean, q, basis_gram, vocab_block)
    truth = truth_equivalence(reader, q, singular, vocab_block)
    spectrum = {
        "largest_singular_value": float(singular_all[0]),
        "smallest_retained_singular_value": float(singular[-1]),
        "largest_discarded_singular_value": float(singular_all[rank]),
        "spectral_gap_retained_over_discarded": float(singular[-1] / max(singular_all[rank], 1e-300)),
        "minimum_eigenvalue_before_clipping": float(np.min(eigenvalues)),
        "numerical_rank_diagnostics": {
            str(exponent): int(np.count_nonzero(singular_all > singular_all[0] * 10.0**exponent))
            for exponent in (-10, -8, -7, -6, -5)
        },
        "train_relative_residual_from_discarded_spectrum": float(
            np.sqrt(np.sum(singular_all[rank:]**2) / np.sum(singular_all**2))
        ),
        "basis_orthogonality_max_absolute_error": basis_orthogonality,
    }
    result = {
        "mode": mode,
        "observation": observation_metadata,
        "spectrum": spectrum,
        "heldout": heldout,
        "truth": truth,
        "mode_elapsed_seconds": time.perf_counter() - started,
        "ground_truth_use": "only truth_equivalence, after Gram/recovery/heldout",
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MODE {mode}: heldout={heldout['heldout_relative_residual']:.6e} "
          f"truth={truth['posthoc_equivalence_relative_error']:.6e}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-queries", type=int, default=768)
    parser.add_argument("--test-queries", type=int, default=128)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--prompt-batch", type=int, default=64)
    parser.add_argument("--vocab-block", type=int, default=4096)
    parser.add_argument("--gram-block", type=int, default=128)
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()

    total_started = time.perf_counter()
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    reader = SafeTensorReader(MODEL_DIR / "model.safetensors")
    if config["architectures"] != ["Gemma3ForCausalLM"]:
        raise ValueError(config["architectures"])
    if config["final_logit_softcapping"] is not None:
        raise ValueError("This experiment expects no final soft-cap")
    if any(name.endswith("lm_head.weight") for name in reader.records):
        raise ValueError("Expected tied embedding, found independent lm_head")
    if args.train_queries <= config["hidden_size"]:
        raise ValueError("Double-centered recovery requires train_queries > hidden_size")

    self_test = run_self_test(reader, config)
    print("SELF_TEST " + json.dumps(self_test, ensure_ascii=False), flush=True)
    if args.self_test_only:
        return

    train_ids, test_ids = make_inputs(
        args.train_queries, args.test_queries, args.sequence_length,
        config["vocab_size"], config["bos_token_id"],
    )
    np.save(ARTIFACTS / "train_ids.npy", train_ids)
    np.save(ARTIFACTS / "test_ids.npy", test_ids)
    generation_path = ARTIFACTS / "generation_metadata.json"
    generation = None
    if generation_path.exists():
        previous = json.loads(generation_path.read_text(encoding="utf-8"))
        expected = (args.train_queries, args.test_queries, args.sequence_length, SEED)
        actual = (previous["train_queries"], previous["test_queries"],
                  previous["sequence_length"], previous["seed"])
        if actual == expected:
            generation = previous
            print("REUSING completed raw score generation", flush=True)
    if generation is None:
        generation = generate_scores(
            reader, config, train_ids, test_ids, args.prompt_batch, args.vocab_block
        )
        generation.update({
            "train_queries": args.train_queries,
            "test_queries": args.test_queries,
            "sequence_length": args.sequence_length,
            "seed": SEED,
            "checkpoint_sha256": sha256(MODEL_DIR / "model.safetensors"),
            "parameter_count": reader.parameter_count(),
            "tensor_count": len(reader.records),
            "tensor_dtypes": sorted({record["dtype"] for record in reader.records.values()}),
            "oracle_precision": (
                "BF16 checkpoint values and BF16 embed_scale converted to FP64; "
                "all forward arithmetic FP64; no intermediate BF16 rounding; dropout disabled"
            ),
            "source_reference": SOURCE_REFERENCE,
        })
        generation_path.write_text(json.dumps(generation, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.generation_only:
        print(json.dumps(generation, ensure_ascii=False, indent=2), flush=True)
        return

    results = {
        "protocol": {
            "attack_input": "discrete token IDs only",
            "observations": list(args.modes),
            "train_queries": args.train_queries,
            "test_queries": args.test_queries,
            "sequence_length": args.sequence_length,
            "rank": config["hidden_size"],
            "centering": "per-query vocabulary mean, then across-training-query coordinate mean",
            "recovery": "query Gram eigendecomposition and vocab-block right-subspace reconstruction",
            "no_hidden_state_access": True,
            "no_continuous_input_control": True,
            "real_recovery_executed": True,
        },
        "model": {
            "path": str(MODEL_DIR),
            "config": config,
            "checkpoint_sha256": generation["checkpoint_sha256"],
            "parameter_count": generation["parameter_count"],
        },
        "self_test": self_test,
        "generation": generation,
        "modes": {},
    }
    for mode in args.modes:
        results["modes"][mode] = recover_mode(
            reader, config, mode, args.train_queries, args.test_queries,
            args.vocab_block, args.gram_block,
        )
        (HERE / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    results["total_elapsed_seconds"] = time.perf_counter() - total_started
    (HERE / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"WROTE {HERE / 'results.json'} total_seconds={results['total_elapsed_seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
