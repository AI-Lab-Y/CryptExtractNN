"""Independently validate recovery artifacts and calculate scaling budgets."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results.json"

EXPECTED = {
    "bert_tiny": {"vocab": 30522, "width": 128, "experiments": {"raw_scores_centered": 127, "full_probabilities_centered": 127}},
    "albert_base_v2": {"vocab": 30000, "width": 128, "experiments": {"raw_scores_centered": 127, "full_probabilities_centered": 127}},
    "pythia_14m": {
        "vocab": 50304,
        "width": 128,
        "experiments": {"raw_scores_direct": 128, "raw_scores_centered": 127, "full_probabilities_centered": 127},
    },
}

BUDGET_SPECS = {
    "bert_tiny": {"name": "BERT-Tiny", "vocab": 30522, "width": 128, "centered_rank": 127, "minimum_queries": 128, "budget_queries": 192, "tested": True},
    "albert_base_v2": {"name": "ALBERT-base-v2", "vocab": 30000, "width": 128, "centered_rank": 127, "minimum_queries": 128, "budget_queries": 192, "tested": True},
    "pythia_14m": {"name": "Pythia-14M", "vocab": 50304, "width": 128, "centered_rank": 127, "minimum_queries": 128, "budget_queries": 192, "tested": True},
    "qwen25_05b": {"name": "Qwen2.5-0.5B", "vocab": 151936, "width": 896, "centered_rank": 896, "minimum_queries": 897, "budget_queries": 1024, "tested": False},
    "chatglm_6b": {"name": "ChatGLM-6B", "vocab": 130528, "width": 4096, "centered_rank": 4095, "minimum_queries": 4096, "budget_queries": 5120, "tested": False},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def byte_sizes(entries: int) -> dict:
    return {
        "entries": int(entries),
        "fp16_bytes": int(entries * 2),
        "fp32_bytes": int(entries * 4),
        "fp64_bytes": int(entries * 8),
        "fp16_MiB": float(entries * 2 / 2**20),
        "fp32_MiB": float(entries * 4 / 2**20),
        "fp64_MiB": float(entries * 8 / 2**20),
        "fp64_GiB": float(entries * 8 / 2**30),
    }


def validate_results() -> dict:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, condition: bool, detail: object = None) -> None:
        checks.append({"check": name, "passed": bool(condition), "detail": detail})
        if not condition:
            raise AssertionError(f"{name}: {detail}")

    check("protocol_train_queries", results["protocol"]["train_queries"] == 192)
    check("protocol_test_queries", results["protocol"]["test_queries"] == 32)
    check("protocol_excludes_continuous_control", "no hidden-state access" in results["protocol"]["excluded"])

    for model_key, expected in EXPECTED.items():
        model = results["models"][model_key]
        check(model_key + "_repo_revision", len(model["revision"]) == 40, model["revision"])
        check(model_key + "_head_identity", model["head_identity_relative_error"] < 1e-12, model["head_identity_relative_error"])
        artifact_path = ROOT / "artifacts" / f"{model_key}_recovery_artifacts.npz"
        with np.load(artifact_path) as artifacts:
            check(model_key + "_train_ids_shape", artifacts["train_ids"].shape == (192, 8), list(artifacts["train_ids"].shape))
            check(model_key + "_test_ids_shape", artifacts["test_ids"].shape == (32, 8), list(artifacts["test_ids"].shape))
            for experiment_name, rank in expected["experiments"].items():
                metrics = model["experiments"][experiment_name]
                prefix = model_key + "_" + experiment_name
                check(prefix + "_rank", metrics["numerical_rank_at_1e-10_relative"] == rank, metrics["numerical_rank_at_1e-10_relative"])
                check(prefix + "_equivalence", metrics["posthoc_equivalence_relative_error"] < 1e-10, metrics["posthoc_equivalence_relative_error"])
                check(prefix + "_heldout", metrics["heldout_relative_residual"] < 1e-10, metrics["heldout_relative_residual"])
                check(prefix + "_finite", metrics["all_metric_inputs_finite"])
                if "identifiable_offset_complement_relative_error" in metrics:
                    check(prefix + "_offset", metrics["identifiable_offset_complement_relative_error"] < 1e-8, metrics["identifiable_offset_complement_relative_error"])
                q = artifacts[experiment_name + "__recovered_right_basis"]
                s = artifacts[experiment_name + "__singular_values"]
                mean = artifacts[experiment_name + "__training_mean"]
                retained = artifacts[experiment_name + "__recovered_singular_values"]
                check(prefix + "_basis_shape", q.shape == (expected["vocab"], rank), list(q.shape))
                check(prefix + "_spectrum_shape", s.shape == (192,), list(s.shape))
                check(prefix + "_mean_shape", mean.shape == (expected["vocab"],), list(mean.shape))
                check(prefix + "_retained_shape", retained.shape == (rank,), list(retained.shape))
                orthogonality = float(np.max(np.abs(q.T @ q - np.eye(rank))))
                check(prefix + "_basis_orthogonality", orthogonality < 1e-10, orthogonality)
                check(prefix + "_all_artifact_values_finite", bool(np.all(np.isfinite(q)) and np.all(np.isfinite(s)) and np.all(np.isfinite(mean))))

    albert_bias = results["models"]["albert_base_v2"]["albert_output_bias"]
    check("albert_active_bias_nonzero", albert_bias["active_tensor_l2_norm"] > 0, albert_bias)
    check("albert_decoder_bias_zero_placeholder", albert_bias["decoder_bias_placeholder_all_zero"], albert_bias)

    manifest = json.loads((ROOT / "download_manifest.json").read_text(encoding="utf-8"))
    for record in manifest:
        if record["file"] == "model.safetensors":
            actual = sha256(Path(record["path"]))
            check(record["model"] + "_checkpoint_sha256", actual == record["sha256"], actual)

    return {"status": "passed", "check_count": len(checks), "checks": checks}


def calculate_budgets() -> dict:
    output = {}
    for key, spec in BUDGET_SPECS.items():
        vocab, width = spec["vocab"], spec["width"]
        output[key] = {
            **spec,
            "sequence_length_used_for_token_budget": 8,
            "full_head": byte_sizes(vocab * width),
            "score_matrix_at_minimum_queries": byte_sizes(spec["minimum_queries"] * vocab),
            "score_matrix_at_budget_queries": byte_sizes(spec["budget_queries"] * vocab),
            "budget_discrete_input_tokens": spec["budget_queries"] * 8,
            "notes": (
                "real-checkpoint FP64 experiment completed"
                if spec["tested"]
                else "analytical budget only; no real-checkpoint recovery run; direct SVD needs additional workspace and inference memory is excluded"
            ),
        }
    return output


def main() -> None:
    verification = validate_results()
    (ROOT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    budgets = calculate_budgets()
    (ROOT / "resource_estimates.json").write_text(json.dumps(budgets, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verification": verification["status"], "checks": verification["check_count"], "budget_models": list(budgets)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
