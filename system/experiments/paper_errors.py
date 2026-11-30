
from collections import Counter
from functools import lru_cache
import errno
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from agent_parsing.common import write_json


def read_list(path):
    path = Path(path)
    value = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else []
    if not isinstance(value, list):
        raise ValueError("Expected a JSON list: " + str(path))
    return value


def enabled(name, default=True):
    value = os.getenv(name, "1" if default else "0")
    if value not in {"0", "1"}:
        raise ValueError(name + " must be 0 or 1.")
    return value == "1"


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@lru_cache(maxsize=1)
def processing_revision():
    root = Path(__file__).resolve().parents[1]
    names = ["pipeline.py", "contracts.py"]
    names += [str(p.relative_to(root)) for folder in
              ("pdf_parsing", "prediction", "agent_parsing", "cfp_parsing",
               "manuscript_parsing", "compliance", "teacher", "encoders", "llm")
              for p in (root / folder).glob("*.py")]
    data = {n: digest(root / n) for n in sorted(names)}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def failure_context(row, mode, teacher):
    pass
    files = {}
    for name in ("manuscript_path", "cfp_path", "cfp_cache", "rule_specs", "sanitization_audit"):
        if row.get(name):
            path = Path(row[name])
            try:
                files[name] = {"path": str(path.resolve()), "sha256": digest(path)}
            except OSError as exc:
                files[name] = {"path": str(path.resolve()), "unavailable": type(exc).__name__,
                               "errno": exc.errno}
    return {"identity": {n: row.get(n) for n in
            ("paper_id", "family_id", "venue", "year", "split", "label")},
            "mode": mode, "teacher": bool(teacher), "files": files,
            "processing_revision": processing_revision()}


def failure_matches(failure, row, mode, teacher):
    return failure.get("context") == failure_context(row, mode, teacher)


def fatal_resource_error(exc):
    pass
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", 122)}:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def release_failed_resources():
    gc.collect()
    import torch
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def append_event(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")


def group_coverage(requested, available):
    ids = {r["paper_id"] for r in available}
    missing = [r["paper_id"] for r in requested if r["paper_id"] not in ids]
    return {"requested": len(requested), "available": len(available), "failed": len(missing),
            "coverage": len(available) / len(requested) if requested else None,
            "missing_ids": missing}


def effective_inputs(basic_requested, fine_requested, test_requested, basic, fine, test, target):
    pass
    parent_ids = {r["paper_id"] for r in basic}
    dependent = [r for r in fine if r["split"] == "train" and r["paper_id"] not in parent_ids]
    removed_ids = {r["paper_id"] for r in dependent}
    used_fine = [r for r in fine if r["paper_id"] not in removed_ids]
    validation_requested = [r for r in fine_requested if r["split"] == "validation"]
    validation_available = [r for r in used_fine if r["split"] == "validation"]
    coverage = {
        "basic": group_coverage(basic_requested, basic),
        "agent": group_coverage(fine_requested, fine),
        "validation": group_coverage(validation_requested, validation_available),
        "evaluation": group_coverage(test_requested, test),
        "dependent_finetune_exclusions": [{"paper_id": r["paper_id"],
             "reason": "No eligible basic-training parent; not a rejection prediction."} for r in dependent],
        "effective_finetune_train": sum(r["split"] == "train" for r in used_fine),
        "held_out_complete": not any(r["paper_id"] not in {x["paper_id"] for x in validation_available}
                                     for r in validation_requested)
                             and len(test) == len(test_requested),
        "failure_policy": "Recorded technical exclusions; no fabricated labels, scores or replacement papers.",
    }
    folder = Path(target) / "effective_inputs"
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (("basic", basic), ("finetune", used_fine), ("test", test)):
        write_json(folder / (name + ".json"), rows)
    write_json(Path(target) / "input_coverage.json", coverage)
    return used_fine, coverage


def ensure_training_snapshot(target, basic, fine, mode):
    pass
    target = Path(target)
    def signature(rows):
        data = []
        for row in rows:
            data.append({**{k: row.get(k) for k in
                ("paper_id", "family_id", "venue", "year", "split", "label", "manuscript_mode",
                 "desk_rejected", "hard_gate_enabled", "provenance")},
                 "encoded_sha256": digest(row["cache_path"]) if row.get("cache_path") else None})
        return hashlib.sha256(json.dumps(data, ensure_ascii=True, sort_keys=True).encode()).hexdigest()
    current = {"basic": signature(basic), "finetune": signature(fine), "mode": mode}
    path = target / "training_input_signature.json"
    before = json.loads(path.read_text()) if path.exists() else None
    basic_changed = before is None or before.get("basic") != current["basic"] or before.get("mode") != mode
    fine_changed = basic_changed or before.get("finetune") != current["finetune"]
    archived = []
    for name, changed in (("basic.pt", basic_changed), ("final.pt", fine_changed)):
        source = target / name
        if changed and source.exists():
            folder = target / "checkpoint_history"; folder.mkdir(exist_ok=True)
            destination = folder / (str(time.time_ns()) + "_" + name)
            if not source.resolve().is_relative_to(target.resolve()) or not destination.resolve().is_relative_to(target.resolve()):
                raise ValueError("Checkpoint archive escaped its experiment directory.")
            source.replace(destination)
            archived.append(str(destination))
    write_json(path, current)
    if archived:
        append_event(target / "checkpoint_history.jsonl",
                     {"time": time.time(), "reason": "Training/validation input signature changed.",
                      "archived": archived, "before": before, "after": current})
    return current


def begin_attempt(run, mode):
    run = Path(run)
    for suffix in ("complete", "partial"):
        source = run / (mode + "." + suffix + ".json")
        if source.exists():
            folder = run / "completion_history"; folder.mkdir(exist_ok=True)
            source.replace(folder / (str(time.time_ns()) + "_" + source.name))
