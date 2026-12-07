"""独立复核已保存的 Gemma 3 真实实验结果，不重新执行恢复。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import run_gemma3_full_output_recovery as R

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"


def main() -> None:
    results = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    train_count = results["protocol"]["train_queries"]
    test_count = results["protocol"]["test_queries"]
    vocab = results["model"]["config"]["vocab_size"]
    rank = results["protocol"]["rank"]
    train_raw = np.memmap(ARTIFACTS / "train_raw_scores.f64", mode="r",
                          dtype=np.float64, shape=(train_count, vocab))
    test_raw = np.memmap(ARTIFACTS / "test_raw_scores.f64", mode="r",
                         dtype=np.float64, shape=(test_count, vocab))
    report = {"all_checks_passed": True, "modes": {}}
    for mode in R.MODES:
        mode_dir = ARTIFACTS / mode
        checks = {}
        for label, raw, count in (("train", train_raw, train_count), ("test", test_raw, test_count)):
            observed = np.memmap(mode_dir / f"{label}_observed.f64", mode="r",
                                 dtype=np.float64, shape=(count, vocab))
            expected, _ = R.transform_raw(np.asarray(raw[:2]), mode)
            difference = float(np.max(np.abs(np.asarray(observed[:2]) - expected)))
            row_mean = float(np.max(np.abs(np.asarray(observed[:2]).mean(axis=1))))
            checks[label] = {
                "first_two_rows_recompute_max_absolute_difference": difference,
                "first_two_rows_vocabulary_mean_max_absolute": row_mean,
            }
            if difference != 0.0 or row_mean > 1e-10:
                raise AssertionError((mode, label, checks[label]))
            del observed
        basis = np.memmap(mode_dir / "recovered_right_basis.f64", mode="r",
                          dtype=np.float64, shape=(vocab, rank))
        if basis.shape != (vocab, rank):
            raise AssertionError((mode, basis.shape))
        del basis
        basis_gram = np.load(mode_dir / "recovered_basis_gram.npy")
        orthogonality = float(np.max(np.abs(basis_gram - np.eye(rank))))
        mode_result = results["modes"][mode]
        heldout = mode_result["heldout"]["heldout_relative_residual"]
        truth = mode_result["truth"]["posthoc_equivalence_relative_error"]
        if orthogonality > 1e-9 or heldout > 1e-10 or truth > 1e-10:
            raise AssertionError((mode, orthogonality, heldout, truth))
        checks.update({
            "basis_shape": [vocab, rank],
            "basis_orthogonality_max_absolute_error": orthogonality,
            "heldout_relative_residual": heldout,
            "posthoc_equivalence_relative_error": truth,
        })
        report["modes"][mode] = checks

    core_bytes = (ARTIFACTS / "train_raw_scores.f64").stat().st_size
    core_bytes += (ARTIFACTS / "test_raw_scores.f64").stat().st_size
    for mode in R.MODES:
        for filename in ("train_observed.f64", "test_observed.f64", "recovered_right_basis.f64"):
            core_bytes += (ARTIFACTS / mode / filename).stat().st_size
    report["core_score_observation_and_basis_bytes"] = core_bytes
    report["core_score_observation_and_basis_gib"] = core_bytes / 2**30
    expected_bytes = int(10.75 * 2**30)
    if core_bytes != expected_bytes:
        raise AssertionError((core_bytes, expected_bytes))
    report["result_scope"] = "real BF16 checkpoint with deterministic FP64 oracle; not BF16-service robustness"
    path = HERE / "verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
