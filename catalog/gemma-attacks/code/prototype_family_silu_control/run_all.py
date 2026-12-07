"""Run all attacks sequentially and rebuild results/summary.json."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

for script in sorted(ROOT.glob("exp*.py")):
    started = time.time()
    completed = subprocess.run(
        [sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True
    )
    print("=" * 70)
    print(f"{script.name} ({time.time() - started:.1f}s) rc={completed.returncode}")
    print(completed.stdout)
    if completed.returncode:
        print(completed.stderr, file=sys.stderr)
        raise SystemExit(completed.returncode)

summary = {
    path.name: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(RESULTS.glob("exp*.json"))
}
(RESULTS / "summary.json").write_text(
    json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
)
print(f"Done: {len(summary)} experiments; summary written to {RESULTS / 'summary.json'}")
