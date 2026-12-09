"""Re-evaluate the seven saved ordered networks using the archived evaluator."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import threadpoolctl


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolkit", required=True, type=Path,
                        help="original toolkit root containing validation/")
    parser.add_argument("--results-root", type=Path,
                        help="root containing runs/ (defaults to the toolkit root)")
    parser.add_argument("--cases", required=True, type=Path,
                        help="published seven-row normalized-query CSV")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    toolkit = args.toolkit.resolve()
    results = (args.results_root or toolkit).resolve()
    validation = toolkit / "validation"
    sys.path.insert(0, str(validation))
    from validate_results import evaluate_case

    args.output.mkdir(parents=True, exist_ok=True)
    with args.cases.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [item["id"] for item in rows] != ["M01", "M04", "M13", "M07", "M14", "M15", "M11"]:
        raise ValueError("Expected the seven published rows in their archived order")
    seed = 20261208
    summary = []
    with threadpoolctl.threadpool_limits(limits=1):
        info = [{k: v for k, v in item.items() if k != "filepath"}
                for item in threadpoolctl.threadpool_info()]
        for row in rows:
            started = time.perf_counter()
            source = Path(row["source_report"])
            report = results / source
            if digest(report) != row["source_report_sha256"]:
                raise ValueError(f"{row['id']}: archived report hash mismatch")
            evaluation = evaluate_case(report.parent, results / source.parts[0] / source.parts[1] / "targets", seed)
            evaluation["case_directory"] = source.parent.as_posix()
            item = evaluation["full_network"]
            passed = (item["status"] == "evaluated_saved_ordered_network" and item["input_count"] == 24
                      and item["maximum_relative_error"] <= 1e-3)
            (args.output / (row["id"] + ".json")).write_text(
                json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            summary.append({"id": row["id"], "architecture": evaluation["architecture"]["name"],
                            "target_seed": evaluation["target_seed"], "input_count": item["input_count"],
                            "output_threshold": 1e-3, "output_pass": passed,
                            "max_relative_error": item["maximum_relative_error"],
                            "max_absolute_error": item["maximum_absolute_error"],
                            "max_residual_update_relative_error": item["maximum_residual_update_relative_error"],
                            "posthoc_layer_assignment_correct": item["posthoc_layer_assignment_correct"],
                            "seconds": round(time.perf_counter() - started, 6)})
            print(row["id"], summary[-1]["output_pass"], summary[-1]["max_relative_error"], flush=True)
    manifest = {"scope": "New 24-input evaluation only, no recovery rerun",
                "seed": seed, "lengths": [1, 2, 3, 5, 8, 11], "scales": [0.17, 0.6, 1.7, 6.0],
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scipy": scipy.__version__, "threadpoolctl": threadpoolctl.__version__},
                "threadpools_during_test": info,
                "evaluator_sha256": digest(validation / "validate_results.py"),
                "forward_sha256": digest(validation / "independent_forward.py"),
                "source_csv_sha256": digest(args.cases), "summary": summary}
    (args.output / "summary.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
