"""Independent verification of the real-checkpoint output-rounding experiments."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = json.loads((ROOT / "rounding_results.json").read_text(encoding="utf-8"))

spec = importlib.util.spec_from_file_location("rounding_run_for_verify", ROOT / "run_output_rounding.py")
RUN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RUN)

CHECKS: list[dict] = []
RECOMPUTED: dict[str, dict] = {}
ABS_TOL = 64 * np.finfo(np.float64).eps


def check(name: str, condition: bool, detail: object = None) -> None:
    CHECKS.append({"check": name, "passed": bool(condition), "detail": detail})


def close(recorded: float, recomputed: float, relative: float = 1e-8) -> bool:
    return abs(recorded - recomputed) <= ABS_TOL + relative * max(abs(recorded), abs(recomputed))


def check_value(name: str, recorded: float, recomputed: float, relative: float = 1e-8) -> None:
    check(name, close(recorded, recomputed, relative), {
        "recorded": recorded,
        "recomputed": recomputed,
        "absolute_difference": abs(recorded - recomputed),
    })


def relative_norm(numerator: np.ndarray, denominator: np.ndarray) -> float:
    return float(np.linalg.norm(numerator.ravel()) / np.linalg.norm(denominator.ravel()))


def verify_quantization(prefix: str, recorded: dict, recomputed: dict) -> None:
    for key, value in recomputed.items():
        if isinstance(value, (float, int)) and key != "rounded_entries":
            check_value(prefix + "_" + key, float(recorded[key]), float(value))
    check(prefix + "_rounded_entries", recorded["rounded_entries"] == recomputed["rounded_entries"])


def verify_small_model(model_key: str, model: dict) -> None:
    config = json.loads((PARENT / "checkpoints" / model_key / "config.json").read_text(encoding="utf-8"))
    tensors = RUN.SMALL.load_safetensors(PARENT / "checkpoints" / model_key / "model.safetensors")
    train = np.load(ARTIFACTS / f"{model_key}_train_fp64.npy")
    test = np.load(ARTIFACTS / f"{model_key}_test_fp64.npy")
    check(model_key + "_fp64_train_shape", train.shape == (192, config["vocab_size"]), list(train.shape))
    check(model_key + "_fp64_test_shape", test.shape == (32, config["vocab_size"]), list(test.shape))
    check(model_key + "_fp64_scores_finite", bool(np.all(np.isfinite(train)) and np.all(np.isfinite(test))))
    ids, _, _ = RUN.SMALL.make_inputs(model_key, config, 224, 8)
    embedding = (
        tensors["bert.embeddings.word_embeddings.weight"] if model_key == "bert_tiny"
        else tensors["albert.embeddings.word_embeddings.weight"] if model_key == "albert_base_v2"
        else tensors["embed_out.weight"]
    )
    output_bias = (
        tensors["cls.predictions.bias"] if model_key == "bert_tiny"
        else tensors["predictions.bias"] if model_key == "albert_base_v2"
        else np.zeros(config["vocab_size"], dtype=np.float64)
    )
    composite, offset, _ = RUN.SMALL.centered_composite_truth(model_key, tensors, embedding, output_bias)
    modes = RUN.small_modes(model_key, embedding, composite, offset)
    original_mean = train.mean(axis=0)

    for precision in ("fp32", "bf16"):
        rounded_train = RUN.round_output(train, precision)
        rounded_test = RUN.round_output(test, precision)
        rounded_mean = rounded_train.mean(axis=0)
        quantization = RUN.measure_small_quantization(
            train, test, rounded_train, rounded_test, original_mean, rounded_mean
        )
        prefix = f"{model_key}_{precision}"
        verify_quantization(prefix + "_quantization", model["precisions"][precision]["quantization"], quantization)
        bits = rounded_train[:2].astype(np.float32).view(np.uint32)
        if precision == "bf16":
            check(prefix + "_bf16_representable", bool(np.all((bits & np.uint32(0xFFFF)) == 0)))
        else:
            check(prefix + "_fp32_exact_roundtrip", bool(np.array_equal(bits.view(np.float32).astype(np.float64), rounded_train[:2])))

        with np.load(ARTIFACTS / f"{model_key}_{precision}_recovery.npz") as artifacts:
            check(prefix + "_exact_train_ids", np.array_equal(artifacts["train_ids"], ids[:192]))
            check(prefix + "_exact_test_ids", np.array_equal(artifacts["test_ids"], ids[192:]))
            for mode_name, mode in modes.items():
                name = prefix + "_" + mode_name
                metrics = model["precisions"][precision]["experiments"][mode_name]
                q = artifacts[mode_name + "__recovered_right_basis"]
                singular = artifacts[mode_name + "__singular_values"]
                retained = artifacts[mode_name + "__recovered_singular_values"]
                mean = artifacts[mode_name + "__training_mean"]
                rank = mode["rank"]
                check(name + "_q_shape", q.shape == (config["vocab_size"], rank), list(q.shape))
                check(name + "_spectrum_shape", singular.shape == (192,), list(singular.shape))
                check(name + "_retained_shape", retained.shape == (rank,), list(retained.shape))
                check(name + "_finite_artifacts", bool(np.all(np.isfinite(q)) and np.all(np.isfinite(singular)) and np.all(np.isfinite(mean))))
                check(name + "_singular_order", bool(np.all(singular >= 0) and np.all(singular[:-1] >= singular[1:])))
                rank_count = int(np.count_nonzero(singular > singular[0] * 1e-10))
                check(name + "_rank_count", rank_count == metrics["numerical_rank_at_1e-10_relative"], rank_count)
                expected_mean = rounded_mean if mode["center"] else np.zeros(config["vocab_size"])
                check_value(name + "_mean", float(np.max(np.abs(mean))), float(np.max(np.abs(expected_mean))))
                check(name + "_mean_exact", np.array_equal(mean, expected_mean))
                orthogonality = float(np.max(np.abs(q.T @ q - np.eye(rank))))
                check(name + "_basis_orthogonality", orthogonality < 1e-10, orthogonality)

                y = rounded_test - mean if mode["center"] else rounded_test
                residual = y - (y @ q) @ q.T
                heldout = relative_norm(residual, y)
                heldout_max = float(np.max(np.abs(residual)))
                check_value(name + "_heldout", metrics["heldout_relative_residual"], heldout)
                check_value(name + "_heldout_max", metrics["heldout_max_absolute_residual"], heldout_max)

                recovered = q * retained[None, :]
                truth = mode["truth"]
                # Direct least squares is independent of the main run's normal equations.
                alignment = np.linalg.lstsq(truth, recovered, rcond=None)[0]
                equivalence = relative_norm(recovered - truth @ alignment, recovered)
                check_value(name + "_equivalence", metrics["posthoc_equivalence_relative_error"], equivalence, relative=1e-6)
                if mode["offset"] is not None and mode["center"]:
                    difference = mean - mode["offset"]
                    difference_perp = difference - q @ (q.T @ difference)
                    offset_perp = mode["offset"] - q @ (q.T @ mode["offset"])
                    offset_error = relative_norm(difference_perp, offset_perp)
                    check_value(name + "_offset", metrics["identifiable_offset_complement_relative_error"], offset_error)
                success = bool(heldout < 1e-6 and equivalence < 1e-6)
                check(name + "_success_flag", success == metrics["recovery_success_at_1e-6"], success)
                RECOMPUTED[f"{model_key}/{precision}/{mode_name}"] = {
                    "heldout_relative_residual": heldout,
                    "heldout_max_absolute_residual": heldout_max,
                    "posthoc_equivalence_relative_error": equivalence,
                    "numerical_rank_at_1e-10_relative": rank_count,
                    "recovery_success_at_1e-6": success,
                }


def verify_qwen(model: dict) -> None:
    qwen_dir = PARENT / "qwen25_05b_chunked_recovery"
    original = qwen_dir / "artifacts"
    config = model_config = json.loads((qwen_dir.parent / "checkpoints" / "qwen25_05b" / "config.json").read_text(encoding="utf-8"))
    n_train, n_test, vocab, rank = 1024, 128, config["vocab_size"], config["hidden_size"]
    train = np.memmap(original / "train_scores.f64", mode="r", dtype=np.float64, shape=(n_train, vocab))
    test = np.memmap(original / "test_scores.f64", mode="r", dtype=np.float64, shape=(n_test, vocab))
    original_mean = np.load(original / "training_mean.npy")
    reader = RUN.QWEN.SafeTensorReader(qwen_dir.parent / "checkpoints" / "qwen25_05b" / "model.safetensors")
    gamma = reader.tensor("model.norm.weight")
    for precision in ("fp32", "bf16"):
        name = "qwen25_05b_" + precision
        directory = ARTIFACTS / "qwen25_05b" / precision
        metrics = model["precisions"][precision]["experiments"]["raw_scores_centered"]
        mean = np.load(directory / "training_mean.npy")
        singular = np.load(directory / "singular_values.npy")
        left = np.load(directory / "left_vectors.npy")
        basis_gram_saved = np.load(directory / "recovered_basis_gram.npy")
        q = np.memmap(directory / "recovered_right_basis.f64", mode="r", dtype=np.float64, shape=(vocab, rank))
        check(name + "_shapes", mean.shape == (vocab,) and singular.shape == (1024,) and left.shape == (1024, rank))
        check(name + "_q_bytes", (directory / "recovered_right_basis.f64").stat().st_size == vocab * rank * 8)
        check(name + "_singular_order", bool(np.all(singular >= 0) and np.all(singular[:-1] >= singular[1:])))
        rank_10 = int(np.count_nonzero(singular > singular[0] * 1e-10))
        rank_6 = int(np.count_nonzero(singular > singular[0] * 1e-6))
        check(name + "_rank_10", rank_10 == metrics["numerical_rank_at_1e-10_relative"], rank_10)
        check(name + "_rank_6", rank_6 == metrics["numerical_rank_at_1e-6_gram_noise_aware"], rank_6)
        left_orthogonality = float(np.max(np.abs(left.T @ left - np.eye(rank))))
        check(name + "_left_orthogonality", left_orthogonality < 1e-10, left_orthogonality)

        basis_gram = np.zeros((rank, rank), dtype=np.float64)
        q_finite = True
        for start in range(0, vocab, 2048):
            block = np.asarray(q[start:start + 2048])
            q_finite = q_finite and bool(np.all(np.isfinite(block)))
            basis_gram += block.T @ block
        check(name + "_q_finite", q_finite)
        gram_difference = float(np.max(np.abs(basis_gram - basis_gram_saved)))
        check(name + "_basis_gram", gram_difference < 1e-9, gram_difference)

        rounded_train = RUN.RoundedScoreView(train, precision)
        rounded_test = RUN.RoundedScoreView(test, precision)
        mean_recomputed = RUN.QWEN.compute_mean(rounded_train, row_block=48)
        mean_difference = float(np.max(np.abs(mean - mean_recomputed)))
        check(name + "_mean_recomputed", mean_difference < 1e-11, mean_difference)
        heldout = RUN.QWEN.heldout_projection(rounded_test, mean, q, basis_gram, vocab_block=2048)
        truth = RUN.QWEN.truth_equivalence(reader, gamma, q, singular[:rank], vocab_block=2048)
        check_value(name + "_heldout", metrics["heldout_relative_residual"], heldout["heldout_relative_residual"])
        check_value(name + "_heldout_max", metrics["heldout_max_absolute_residual"], heldout["heldout_max_absolute_residual"])
        check_value(name + "_equivalence", metrics["posthoc_equivalence_relative_error"], truth["posthoc_equivalence_relative_error"])
        quantization = RUN.measure_qwen_quantization(
            train, test, precision, original_mean, mean, row_block=24
        )
        verify_quantization(name + "_quantization", model["precisions"][precision]["quantization"], quantization)
        success = bool(
            heldout["heldout_relative_residual"] < 1e-6
            and truth["posthoc_equivalence_relative_error"] < 1e-6
        )
        check(name + "_success_flag", success == metrics["recovery_success_at_1e-6"], success)
        RECOMPUTED[f"qwen25_05b/{precision}/raw_scores_centered"] = {
            "heldout_relative_residual": heldout["heldout_relative_residual"],
            "heldout_max_absolute_residual": heldout["heldout_max_absolute_residual"],
            "posthoc_equivalence_relative_error": truth["posthoc_equivalence_relative_error"],
            "numerical_rank_at_1e-10_relative": rank_10,
            "numerical_rank_at_1e-6_gram_noise_aware": rank_6,
            "recovery_success_at_1e-6": success,
        }


def main() -> None:
    check("rounding_selftest_passed", RESULTS["protocol"]["rounding_selftest"]["status"] == "passed")
    check("raw_score_only_scope", RESULTS["protocol"]["observation"].startswith("complete raw vocabulary scores"))
    check("four_models", set(RESULTS["models"]) == {"bert_tiny", "albert_base_v2", "pythia_14m", "qwen25_05b"})
    for model_key in ("bert_tiny", "albert_base_v2", "pythia_14m"):
        verify_small_model(model_key, RESULTS["models"][model_key])
    verify_qwen(RESULTS["models"]["qwen25_05b"])
    status = "passed" if all(item["passed"] for item in CHECKS) else "failed"
    output = {
        "status": status,
        "check_count": len(CHECKS),
        "absolute_roundoff_tolerance": ABS_TOL,
        "checks": CHECKS,
        "recomputed": RECOMPUTED,
    }
    (ROOT / "rounding_verification.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": status, "checks": len(CHECKS), "recomputed": RECOMPUTED}, ensure_ascii=False, indent=2))
    if status != "passed":
        print(json.dumps({"failed_checks": [item for item in CHECKS if not item["passed"]]}, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
