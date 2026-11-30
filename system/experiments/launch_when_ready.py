
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from agent_parsing.common import write_json
from .resources import all_preparation_cached


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--prepare-pid", type=int, required=True)
    p.add_argument("--test-size", type=int, default=400)
    p.add_argument("--cached-only", action="store_true")
    a = p.parse_args()
    run = Path(a.run_dir).resolve()
    while not (run / "splits/summary.json").exists():
        try:
            os.kill(a.prepare_pid, 0)
        except ProcessLookupError:
            write_json(run / "controller_status.json", {"state": "failed", "reason": "Data preparation stopped before publishing audited splits."})
            raise RuntimeError("Data preparation did not complete. Inspect its log.")
        write_json(run / "controller_status.json", {"state": "waiting_for_data", "updated_utc": datetime.now(timezone.utc).isoformat(),
                   "sanitized": len(list((run / "sanitization_audit").glob("*.json")))})
        time.sleep(20)
    for y, expected in ((2023, {("<=", 9)}), (2024, {("<=", 9)}), (2025, {(">=", 6), ("<=", 10)})):
        rows = json.loads((run / "constraints" / f"constraints_ICLR_{y}.json").read_text())
        actual = {(c["expected_value"].get("operator"), c["expected_value"].get("value")) for c in rows
                  if isinstance(c["expected_value"], dict) and type(c["expected_value"].get("value")) in (int, float)
                  and c["expected_value"].get("scope") == "body" and c["conditions"] == "N/A" and c["exceptions"] == "N/A"}
        if not expected <= actual:
            raise RuntimeError("CFP page-rule coverage is incomplete.")
    cached_only=all_preparation_cached(run)
    if a.cached_only and not cached_only:raise RuntimeError('Cache-only resume requested but prepared inputs are incomplete.')
    if not cached_only:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8000/v1/models", timeout=10) as response:
            models = json.load(response)
        if not any(m["id"] == "local-qwen32b" for m in models["data"]):
            raise RuntimeError("Expected Qwen service is not available.")
    splits = run / "splits"
    if a.test_size != 400:
        from dataset.two_stage import make_two_stage_splits
        records = json.loads((run / "pool.json").read_text())
        manifests, summary = make_two_stage_splits(records, validation_size=100, test_size=a.test_size,
                                                 agent_train_size=200, seed=42)
        splits = run / f"splits_budget{a.test_size}"
        for name, rows in {**manifests, "summary": summary}.items():
            path = splits / (name + ".json")
            if path.exists() and json.loads(path.read_text()) != rows:
                raise RuntimeError("Existing budget split differs; never silently overwrite frozen IDs.")
            if not path.exists(): write_json(path, rows)
    write_json(run / "active_splits.json", {"directory": str(splits), "test_size": a.test_size,
               "reason": "Pre-test runtime budget; no test predictions inspected", "seed": 42})
    write_json(run / "controller_status.json", {"state": "pilot_then_full_running", "updated_utc": datetime.now(timezone.utc).isoformat()})
    command=[sys.executable, "-m", "experiments.run_autodl", "--run-dir", str(run),
             "--splits-dir", str(splits), "--device", "cuda"]
    if cached_only:command.append('--cached-only')
    result = subprocess.run(command)
    write_json(run / "controller_status.json", {"state": "complete" if result.returncode == 0 else "failed",
               "exit_code": result.returncode, "updated_utc": datetime.now(timezone.utc).isoformat()})
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
