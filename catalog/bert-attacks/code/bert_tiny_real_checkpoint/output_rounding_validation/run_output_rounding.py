"""Measure BF16/FP32 raw-score rounding in existing real-checkpoint attacks.

The oracle and recovery linear algebra remain FP64. Only the complete raw score
vectors observed by the attacker are rounded. BF16 is round-to-nearest-even after
an FP32 RNE conversion, matching a BF16 view of an FP32 service output.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
RESULTS_PATH = ROOT / "rounding_results.json"
PRECISIONS = ("fp32", "bf16")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SMALL = load_module("real_checkpoint_head_for_rounding", PARENT / "run_real_checkpoint_output_head.py")
QWEN_DIR = PARENT / "qwen25_05b_chunked_recovery"
QWEN = load_module("qwen_chunked_for_rounding", QWEN_DIR / "run_qwen_chunked_recovery.py")


def round_output(values: np.ndarray, precision: str) -> np.ndarray:
    """Round finite scores to FP32 or BF16 RNE and return exact FP64 values."""
    single = np.asarray(values, dtype=np.float32)
    if precision == "fp32":
        return single.astype(np.float64)
    if precision != "bf16":
        raise ValueError(precision)
    bits = np.ascontiguousarray(single).view(np.uint32)
    # RNE at the discarded 16-bit boundary. Inputs are finite logits, far from
    # the FP32 exponent overflow boundary, so uint32 wraparound is irrelevant.
    rounded_bits = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1)))
    rounded_bits &= np.uint32(0xFFFF0000)
    return rounded_bits.view(np.float32).astype(np.float64)


class RoundedScoreView:
    """Apply output rounding on every sliced read without materializing Z_q."""

    def __init__(self, source: np.memmap, precision: str):
        self.source = source
        self.precision = precision
        self.shape = source.shape

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index) -> np.ndarray:
        return round_output(self.source[index], self.precision)


def rounding_selftest() -> dict:
    fp32_tie = np.array(
        [1.0 + 2**-24, 1.0 - 2**-25, 1.0 - 3 * 2**-25], dtype=np.float64
    )
    fp32_actual = round_output(fp32_tie, "fp32")
    fp32_expected = np.array([1.0, 1.0, 1.0 - 2**-23], dtype=np.float32).astype(np.float64)
    assert np.array_equal(fp32_actual, fp32_expected), (fp32_actual, fp32_expected)

    bf16_ties = np.array(
        [1.0 + 2**-8, 1.0 + 3 * 2**-8, -(1.0 + 2**-8), -(1.0 + 3 * 2**-8)],
        dtype=np.float64,
    )
    bf16_expected = np.array([1.0, 1.0 + 2**-6, -1.0, -(1.0 + 2**-6)])
    bf16_actual = round_output(bf16_ties, "bf16")
    assert np.array_equal(bf16_actual, bf16_expected), (bf16_actual, bf16_expected)

    rng = np.random.default_rng(90210)
    sample = rng.normal(size=10000) * np.exp(rng.uniform(-10, 10, size=10000))
    for precision in PRECISIONS:
        rounded = round_output(sample, precision)
        assert np.all(np.isfinite(rounded))
        bits = rounded.astype(np.float32).view(np.uint32)
        if precision == "bf16":
            assert np.all((bits & np.uint32(0xFFFF)) == 0)
    return {
        "status": "passed",
        "bf16_ties_to_even": bf16_actual.tolist(),
        "fp32_tie_to_even": fp32_actual.tolist(),
        "random_sample_count": int(len(sample)),
    }


def energy_summary(original: np.ndarray, rounded: np.ndarray) -> tuple[float, float, float]:
    difference = rounded - original
    return float(np.sum(original * original)), float(np.sum(difference * difference)), float(np.max(np.abs(difference)))


def measure_small_quantization(
    train: np.ndarray,
    test: np.ndarray,
    rounded_train: np.ndarray,
    rounded_test: np.ndarray,
    original_mean: np.ndarray,
    rounded_mean: np.ndarray,
) -> dict:
    original_energy = error_energy = 0.0
    maximum = 0.0
    for original, rounded in ((train, rounded_train), (test, rounded_test)):
        o, e, m = energy_summary(original, rounded)
        original_energy += o
        error_energy += e
        maximum = max(maximum, m)
    centered_original = train - original_mean
    centered_rounded = rounded_train - rounded_mean
    centered_difference = centered_rounded - centered_original
    centered_original_energy = float(np.sum(centered_original * centered_original))
    centered_error_energy = float(np.sum(centered_difference * centered_difference))
    entries = train.size + test.size
    return {
        "score_rounding_relative_error": math.sqrt(error_energy / original_energy),
        "score_rounding_max_absolute_error": maximum,
        "rounding_error_rms": math.sqrt(error_energy / entries),
        "original_score_rms": math.sqrt(original_energy / entries),
        "centered_training_noise_relative_to_fp64": math.sqrt(centered_error_energy / centered_original_energy),
        "training_mean_max_absolute_change": float(np.max(np.abs(rounded_mean - original_mean))),
        "rounded_entries": int(entries),
    }


def measure_qwen_quantization(
    train: np.memmap,
    test: np.memmap,
    precision: str,
    original_mean: np.ndarray,
    rounded_mean: np.ndarray,
    row_block: int = 32,
) -> dict:
    original_energy = error_energy = 0.0
    centered_original_energy = centered_error_energy = 0.0
    maximum = 0.0
    entries = 0
    for label, scores in (("train", train), ("test", test)):
        for start in range(0, len(scores), row_block):
            end = min(start + row_block, len(scores))
            original = np.asarray(scores[start:end])
            rounded = round_output(original, precision)
            o, e, m = energy_summary(original, rounded)
            original_energy += o
            error_energy += e
            maximum = max(maximum, m)
            entries += original.size
            if label == "train":
                centered_original = original - original_mean
                centered_rounded = rounded - rounded_mean
                difference = centered_rounded - centered_original
                centered_original_energy += float(np.sum(centered_original * centered_original))
                centered_error_energy += float(np.sum(difference * difference))
    return {
        "score_rounding_relative_error": math.sqrt(error_energy / original_energy),
        "score_rounding_max_absolute_error": maximum,
        "rounding_error_rms": math.sqrt(error_energy / entries),
        "original_score_rms": math.sqrt(original_energy / entries),
        "centered_training_noise_relative_to_fp64": math.sqrt(centered_error_energy / centered_original_energy),
        "training_mean_max_absolute_change": float(np.max(np.abs(rounded_mean - original_mean))),
        "rounded_entries": int(entries),
    }


def add_comparisons(metrics: dict, baseline: dict) -> dict:
    metrics["heldout_error_ratio_to_fp64"] = float(
        metrics["heldout_relative_residual"] / baseline["heldout_relative_residual"]
    )
    metrics["equivalence_error_ratio_to_fp64"] = float(
        metrics["posthoc_equivalence_relative_error"] / baseline["posthoc_equivalence_relative_error"]
    )
    metrics["recovery_success_at_1e-6"] = bool(
        metrics["heldout_relative_residual"] < 1e-6
        and metrics["posthoc_equivalence_relative_error"] < 1e-6
    )
    return metrics


def small_modes(model_key: str, embedding: np.ndarray, composite: np.ndarray, offset: np.ndarray) -> dict:
    modes = {
        "raw_scores_centered": {
            "rank": composite.shape[1],
            "center": True,
            "truth": composite,
            "offset": offset,
        }
    }
    if model_key == "pythia_14m":
        modes["raw_scores_direct"] = {
            "rank": embedding.shape[1],
            "center": False,
            "truth": embedding,
            "offset": None,
        }
    return modes


def run_small_model(model_key: str, baseline_model: dict) -> dict:
    started = time.perf_counter()
    model_dir = PARENT / "checkpoints" / model_key
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tensors = SMALL.load_safetensors(model_dir / "model.safetensors")
    ids, observed_position, special = SMALL.make_inputs(model_key, config, 224, 8)
    train_ids, test_ids = ids[:192], ids[192:]
    with np.load(PARENT / "artifacts" / f"{model_key}_recovery_artifacts.npz") as original_artifacts:
        assert np.array_equal(train_ids, original_artifacts["train_ids"])
        assert np.array_equal(test_ids, original_artifacts["test_ids"])

    train, _, embedding, output_bias, _ = SMALL.collect_observations(
        model_key, tensors, config, train_ids, observed_position, 32
    )
    test, _, _, _, _ = SMALL.collect_observations(
        model_key, tensors, config, test_ids, observed_position, 32
    )
    composite, offset, _ = SMALL.centered_composite_truth(model_key, tensors, embedding, output_bias)
    np.save(ARTIFACTS / f"{model_key}_train_fp64.npy", train)
    np.save(ARTIFACTS / f"{model_key}_test_fp64.npy", test)
    original_mean = train.mean(axis=0)
    modes = small_modes(model_key, embedding, composite, offset)
    output = {
        "repo": baseline_model["repo"],
        "revision": baseline_model["revision"],
        "train_queries": 192,
        "test_queries": 32,
        "sequence_length": 8,
        "observed_position": observed_position,
        "special_token_ids": special,
        "baseline_fp64": baseline_model["experiments"],
        "precisions": {},
    }
    for precision in PRECISIONS:
        precision_started = time.perf_counter()
        rounded_train = round_output(train, precision)
        rounded_test = round_output(test, precision)
        rounded_mean = rounded_train.mean(axis=0)
        precision_output = {
            "quantization": measure_small_quantization(
                train, test, rounded_train, rounded_test, original_mean, rounded_mean
            ),
            "experiments": {},
        }
        artifact_data: dict[str, np.ndarray] = {"train_ids": train_ids, "test_ids": test_ids}
        for mode_name, mode in modes.items():
            metrics, recovered = SMALL.recover_affine_head(
                rounded_train,
                rounded_test,
                mode["truth"],
                mode["offset"],
                rank=mode["rank"],
                center_across_queries=mode["center"],
            )
            baseline = baseline_model["experiments"][mode_name]
            metrics["observation"] = baseline["observation"].replace("full raw scores", f"full raw scores rounded to {precision.upper()}")
            metrics["recoverable_object"] = baseline["recoverable_object"]
            add_comparisons(metrics, baseline)
            precision_output["experiments"][mode_name] = metrics
            for name, value in recovered.items():
                artifact_data[f"{mode_name}__{name}"] = value
            print(
                f"{model_key} {precision} {mode_name} "
                f"heldout={metrics['heldout_relative_residual']:.6e} "
                f"equivalence={metrics['posthoc_equivalence_relative_error']:.6e}",
                flush=True,
            )
        np.savez(ARTIFACTS / f"{model_key}_{precision}_recovery.npz", **artifact_data)
        precision_output["elapsed_seconds"] = time.perf_counter() - precision_started
        output["precisions"][precision] = precision_output
    output["elapsed_seconds"] = time.perf_counter() - started
    return output


def run_qwen(baseline_model: dict) -> dict:
    started = time.perf_counter()
    config = baseline_model["config"]
    rank = config["hidden_size"]
    vocab = config["vocab_size"]
    n_train = baseline_model["protocol"]["train_queries"]
    n_test = baseline_model["protocol"]["test_queries"]
    original_artifacts = QWEN_DIR / "artifacts"
    train = np.memmap(original_artifacts / "train_scores.f64", mode="r", dtype=np.float64, shape=(n_train, vocab))
    test = np.memmap(original_artifacts / "test_scores.f64", mode="r", dtype=np.float64, shape=(n_test, vocab))
    train_ids, test_ids = QWEN.make_inputs(n_train, n_test, 8, vocab, config["bos_token_id"])
    assert np.array_equal(train_ids, np.load(original_artifacts / "train_ids.npy"))
    assert np.array_equal(test_ids, np.load(original_artifacts / "test_ids.npy"))
    original_mean = np.load(original_artifacts / "training_mean.npy")
    reader = QWEN.SafeTensorReader(QWEN_DIR.parent / "checkpoints" / "qwen25_05b" / "model.safetensors")
    gamma = reader.tensor("model.norm.weight")
    baseline = baseline_model["recovery"]
    output = {
        "repo": baseline_model["protocol"]["repo"],
        "revision": baseline_model["protocol"]["revision"],
        "train_queries": n_train,
        "test_queries": n_test,
        "sequence_length": 8,
        "observed_position": 7,
        "baseline_fp64": {"raw_scores_centered": baseline},
        "precisions": {},
    }
    original_qwen_artifacts = QWEN.ARTIFACTS
    for precision in PRECISIONS:
        precision_started = time.perf_counter()
        precision_dir = ARTIFACTS / "qwen25_05b" / precision
        precision_dir.mkdir(parents=True, exist_ok=True)
        QWEN.ARTIFACTS = precision_dir
        rounded_train = RoundedScoreView(train, precision)
        rounded_test = RoundedScoreView(test, precision)
        mean = QWEN.compute_mean(rounded_train, row_block=64)
        np.save(precision_dir / "training_mean.npy", mean)
        gram = QWEN.centered_query_gram(rounded_train, mean, block=128)
        eigenvalues, eigenvectors = QWEN.eigh(gram, check_finite=False, overwrite_a=True, driver="evd")
        descending_values = eigenvalues[::-1].copy()
        descending_vectors = eigenvectors[:, ::-1]
        singular_all = np.sqrt(np.maximum(descending_values, 0.0))
        singular = singular_all[:rank].copy()
        left = np.ascontiguousarray(descending_vectors[:, :rank])
        np.save(precision_dir / "singular_values.npy", singular_all)
        np.save(precision_dir / "left_vectors.npy", left)
        q, basis_gram = QWEN.recover_right_subspace(
            rounded_train, mean, left, singular, vocab_block=4096
        )
        np.save(precision_dir / "recovered_basis_gram.npy", basis_gram)
        basis_orthogonality = float(np.max(np.abs(basis_gram - np.eye(rank))))
        heldout = QWEN.heldout_projection(rounded_test, mean, q, basis_gram, vocab_block=4096)
        truth = QWEN.truth_equivalence(reader, gamma, q, singular, vocab_block=4096)
        quantization = measure_qwen_quantization(train, test, precision, original_mean, mean)
        discarded_energy = float(np.sum(singular_all[rank:] ** 2) / np.sum(singular_all**2))
        metrics = {
            "rank_target": rank,
            "center_across_queries": True,
            "singular_value_count": int(len(singular_all)),
            "numerical_rank_at_1e-10_relative": int(np.count_nonzero(singular_all > singular_all[0] * 1e-10)),
            "numerical_rank_at_1e-6_gram_noise_aware": int(np.count_nonzero(singular_all > singular_all[0] * 1e-6)),
            "largest_singular_value": float(singular_all[0]),
            "smallest_retained_singular_value": float(singular[-1]),
            "largest_discarded_singular_value": float(singular_all[rank]),
            "spectral_gap_retained_over_discarded": float(singular[-1] / singular_all[rank]),
            "retained_energy": float(np.sum(singular**2) / np.sum(singular_all**2)),
            "train_relative_residual_from_discarded_spectrum": math.sqrt(discarded_energy),
            "minimum_eigenvalue_before_clipping": float(eigenvalues[0]),
            "recovered_basis_orthogonality_max_absolute_error": basis_orthogonality,
            **heldout,
            **truth,
            "all_metric_inputs_finite": bool(
                np.all(np.isfinite(singular_all))
                and np.isfinite(heldout["heldout_relative_residual"])
                and np.isfinite(truth["posthoc_equivalence_relative_error"])
            ),
            "observation": f"full raw scores rounded to {precision.upper()}, centered across queries",
            "recoverable_object": baseline["recoverable_object"] if "recoverable_object" in baseline else baseline_model["interpretation"]["recoverable_object"],
        }
        add_comparisons(metrics, baseline)
        precision_output = {
            "quantization": quantization,
            "experiments": {"raw_scores_centered": metrics},
            "elapsed_seconds": time.perf_counter() - precision_started,
        }
        output["precisions"][precision] = precision_output
        print(
            f"qwen25_05b {precision} raw_scores_centered "
            f"heldout={metrics['heldout_relative_residual']:.6e} "
            f"equivalence={metrics['posthoc_equivalence_relative_error']:.6e}",
            flush=True,
        )
    QWEN.ARTIFACTS = original_qwen_artifacts
    output["elapsed_seconds"] = time.perf_counter() - started
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["bert_tiny", "albert_base_v2", "pythia_14m", "qwen25_05b"],
        default=["bert_tiny", "albert_base_v2", "pythia_14m", "qwen25_05b"],
    )
    args = parser.parse_args()
    small_results = json.loads((PARENT / "results.json").read_text(encoding="utf-8"))
    qwen_results = json.loads((QWEN_DIR / "results.json").read_text(encoding="utf-8"))
    results = {
        "protocol": {
            "scope": "existing successful raw-score attacks on four real checkpoints",
            "attack_input": "the same fixed discrete token IDs as the FP64 experiments",
            "observation": "complete raw vocabulary scores only; no top-k/top-1 or continuous states",
            "fp32": "FP64 oracle scores -> IEEE FP32 round-to-nearest-even -> FP64 for recovery",
            "bf16": "FP64 oracle scores -> FP32 RNE -> BF16 RNE -> exact FP64 values for recovery",
            "recovery_linear_algebra": "FP64; only observed scores are quantized",
            "excluded": "no low-precision internal forward, no direct probability-output rounding, no JSON decimal truncation",
            "success_threshold": "heldout relative residual and posthoc equivalence relative error both < 1e-6",
            "rounding_selftest": rounding_selftest(),
        },
        "models": {},
    }
    for model_key in args.models:
        print(f"RUNNING {model_key}", flush=True)
        if model_key == "qwen25_05b":
            results["models"][model_key] = run_qwen(qwen_results)
        else:
            results["models"][model_key] = run_small_model(model_key, small_results["models"][model_key])
        RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"FINISHED {model_key}", flush=True)


if __name__ == "__main__":
    main()
