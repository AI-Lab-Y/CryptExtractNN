"""Reproduce the package's synthetic-model experiments with independent outputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
CODE = ROOT
SEEDS = (13, 23, 43, 63)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    environment = os.environ.copy()
    thread_names = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    for name in thread_names:
        environment[name] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUNBUFFERED"] = "1"
    metadata = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "workers": args.workers,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
        "thread_environment": {name: environment[name] for name in thread_names},
        "tasks": [],
    }
    tasks = []
    for seed in SEEDS:
        tasks.append({
            "name": f"scale_gemma2_seed{seed}",
            "arguments": ["run_scale_experiments.py", "--models", "gemma2", "--gemma2-seed", str(seed)],
        })
    for seed in SEEDS:
        tasks.append({
            "name": f"small_gemma2_seed{seed}_iter16",
            "arguments": ["reference_topk_top1.py", "--model-seed", str(seed), "--iterations", "16"],
        })
    tasks.extend([
        {"name": "small_gemma2_seed13_iter10", "arguments": ["reference_topk_top1.py"]},
        {"name": "scale_gemma1_seed7", "arguments": ["run_scale_experiments.py", "--models", "gemma1"]},
    ])

    def execute(task):
        name = task["name"]
        output = ROOT / "results" / f"{name}.json"
        output.unlink(missing_ok=True)
        script, *arguments = task["arguments"]
        command = [sys.executable, "-u", str(CODE / script), *arguments, "--output", str(output)]
        started = time.perf_counter()
        print(f"Starting {name}", flush=True)
        with (logs / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        record = {
            "name": name,
            "command": command,
            "returncode": result.returncode,
            "seconds": time.perf_counter() - started,
            "output_exists": output.exists(),
        }
        print(f"Finished {name}, rc={result.returncode}, seconds={record['seconds']:.1f}", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(execute, task) for task in tasks]
        for future in as_completed(futures):
            metadata["tasks"].append(future.result())
            (ROOT / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (ROOT / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    failed = [task["name"] for task in metadata["tasks"] if task["returncode"] != 0 or not task["output_exists"]]
    print(f"Completed {len(tasks)} experiment jobs. Failed jobs: {failed}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
