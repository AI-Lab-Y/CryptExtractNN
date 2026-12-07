"""Final structural checks and exact recomputation of the naive Gemma-2 controls.

The first long run predated a fix that keeps naive logprob/probability SVD in the
observed space. This script recomputes only those two inexpensive controls from the
same model and observations; all alternating and restricted-interface attack results
remain the actual long-run outputs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import run_scale_experiments as R

ROOT = Path(__file__).resolve().parents[2] / "results"
RESULTS = ROOT / "scale_results.json"


def finite_numbers(value, path="root"):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from finite_numbers(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from finite_numbers(item, f"{path}[{index}]")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise AssertionError(f"Non-finite number at {path}: {value}")
        yield path, value


def main():
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert results["crosscheck"]["passed"] is True
    checks = {"crosscheck_passed": True, "models": {}}

    for name in ("gemma1", "gemma2"):
        cfg = R.model_config(name)
        model = R.C.Transformer(cfg)
        prompts = R.C.rand_prompts(R.N, R.T, R.V, seed=11)
        heldout_prompts = R.C.rand_prompts(48, R.T, R.V, seed=2026)
        _, hidden, _ = model.forward(prompts, return_hidden=True)
        centered_hidden = hidden[:, -1, :] - hidden[:, -1, :].mean(axis=0)
        rank = int(np.linalg.matrix_rank(centered_hidden))
        assert rank == R.D
        results["models"][name]["raw_diagnostic"]["centered_hidden_numeric_rank"] = rank
        model_checks = {"actual_centered_hidden_rank": rank}

        scenarios = results["models"][name]["scenarios"]
        if name == "gemma1":
            assert scenarios["topk_identity_pre_equals_post"]["oracle_queries"] == 37152
            assert scenarios["top1_identity_pre_equals_post"]["oracle_queries"] == 4415328
        else:
            assert scenarios["topk_post_refined"]["oracle_queries"] == 37152
            assert scenarios["top1_pre_bisect_30"]["oracle_queries"] == 4415328
            assert scenarios["top1_post_bisect_30_refined"]["oracle_queries"] == 4415328
            assert scenarios["topk_pre_multibias"]["successful_pass_queries"] == 111744

            raw = np.asarray(hidden[:, -1, :] @ model.E.T)
            raw_heldout = R.raw_forward(model, heldout_prompts)
            capped = cfg.final_cap * np.tanh(raw / cfg.final_cap)
            lp = R.logsoftmax(capped)
            controls = {
                "full_logprob_naive": np.round(lp, R.DECIMALS),
                "full_probability_fp64_naive": np.log(np.exp(lp)),
            }
            for key, observed in controls.items():
                what, _, metrics = R.factor_metrics(R.center_rows(observed), model.E, R.D)
                scenarios[key] = R.result_record(
                    metrics, what, raw_heldout, oracle_queries=R.N,
                    queries_per_prompt=1,
                    output_precision=("FP64 probabilities"
                                      if key.startswith("full_probability")
                                      else f"{R.DECIMALS} decimal places"),
                    method="vocabulary-centered SVD without soft-cap inversion")
                model_checks[key] = {"recomputed_in_observed_space": True,
                                     "rel": scenarios[key]["rel"]}
        model_checks["logical_query_counts_match_protocol"] = True
        checks["models"][name] = model_checks

    estimate = results["real_gemma2_2b_estimate"]
    assert estimate["config"]["W_out_parameters"] == 2304 * 256128
    for row in estimate["rows"]:
        n = row["n"]
        assert row["observed_elements"] == n * 256128
        assert row["V_times_n_squared_multiplies"] == 256128 * n * n
        assert row["n_times_V_times_d_multiplies_per_low_rank_projection"] == n * 256128 * 2304
    checks["real_2b_arithmetic_matches_formulas"] = True
    list(finite_numbers(results))
    checks["all_json_numbers_finite"] = True

    R.save_json(RESULTS, results)
    R.save_json(ROOT / "scale_validation.json", checks)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
