




import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json
import os
import time
import hashlib
import importlib.metadata
import traceback
import torch
from agent_parsing.common import write_json, safe_name
from dataset.dataset import read_manifest, load_encoded
from encoders import BackboneEncoders, EncoderConfig
from pipeline import AssessmentPipeline, file_hash
from train import train_basic, finetune, TrainConfig, LossConfig
from train.checkpoint import load_checkpoint
from evaluation.runner import evaluate_manifest
from .cached_client import CachedAgentClient
from .resources import release_preparation_resources
from .paper_errors import (read_list, enabled, failure_context, failure_matches,
                           fatal_resource_error, release_failed_resources, append_event,
                           effective_inputs, ensure_training_snapshot, begin_attempt)


def select_strata(rows, per_stratum=1):
    counts = Counter(); chosen = []
    for r in rows:
        key = (r["year"], r["label"])
        if counts[key] < per_stratum:
            chosen.append(r); counts[key] += 1
    return chosen


def _prepare_row(row, old, out, pipeline, mode, teacher, require_cached):
    if old:
        from pdf_parsing.versioning import require_current_provenance
        require_current_provenance(old.get("provenance", {}), row["manuscript_path"])
        if any(old[k] != row[k] for k in ("paper_id", "family_id", "venue", "year", "split", "label")):
            raise ValueError("Cached manifest identity changed.")
        if old.get("manuscript_mode") != mode:
            raise ValueError("Cached manuscript mode changed.")
        for name in ("manuscript", "cfp"):
            if old["provenance"][name + "_sha256"] != file_hash(row[name + "_path"]):
                raise ValueError("Source changed after preparation.")
        if old["provenance"].get("cfp_cache_sha256") != file_hash(row["cfp_cache"]):
            raise ValueError("CFP constraints changed after preparation.")
        expected_rules = file_hash(row["rule_specs"]) if row.get("rule_specs") else None
        if old["provenance"].get("rule_specs_sha256") != expected_rules:
            raise ValueError("Rule scope adapter changed after preparation; rebuild affected caches.")
        expected_audit = file_hash(row["sanitization_audit"]) if row.get("sanitization_audit") else None
        if old["provenance"].get("sanitization_audit_sha256") != expected_audit:
            raise ValueError("Sanitization audit changed; rebuild affected gate/embedding caches.")
        if not old.get("desk_rejected"):
            load_encoded(old["cache_path"])
        return old
    if require_cached:
        raise ValueError("Cache-only training cannot prepare missing paper: " + row["paper_id"])
    parse_cache = out / (safe_name(row["paper_id"]) + ".parsing.json")
    request = dict(row)
    if parse_cache.exists() and mode == "agent":
        provenance = json.loads(parse_cache.read_text())["provenance"]
        from pdf_parsing.versioning import require_current_provenance
        require_current_provenance(provenance, row["manuscript_path"])
        if any(provenance.get(k + "_sha256") != file_hash(row[k + "_path"]) for k in ("manuscript", "cfp")):
            raise ValueError("Interrupted parsing cache belongs to different source content.")
        request["manuscript_cache"] = str(parse_cache)
    return pipeline.prepare(request, out, teacher=teacher, manuscript_mode=mode)[0]


def prepare(rows, out, encoder, mode, teacher=False, require_cached=False,
            *, skip_errors=None, retry_failed=None):
    pass
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.prepared.json"
    previous_rows = read_list(manifest)
    previous = {r["paper_id"]: r for r in read_manifest(manifest)} if previous_rows else {}
    if len(previous) != len(previous_rows):
        raise ValueError("Duplicate prepared paper ID.")
    if set(previous) - {r["paper_id"] for r in rows}:
        raise ValueError("Prepared manifest contains papers outside frozen input.")
    skip_errors = enabled("VCA_SKIP_PAPER_ERRORS") if skip_errors is None else skip_errors
    retry_failed = enabled("VCA_RETRY_FAILED_PAPERS", False) if retry_failed is None else retry_failed
    failures_path = out / "skipped_papers.json"
    failures = {r["paper_id"]: r for r in read_list(failures_path)}
    requested_ids = {r["paper_id"] for r in rows}
    if set(failures) - requested_ids:
        raise ValueError("Failure ledger contains papers outside frozen input.")
    client = CachedAgentClient(out.parents[1] / "agent_response_cache") if mode == "agent" and not require_cached else None
    pipeline = AssessmentPipeline(encoder, client=client)
    complete, working, skipped = [], dict(previous), 0
    state_path = out / "preparation_status.json"
    def save_state(attempted, current, state):
        
        
        write_json(manifest, [working[r["paper_id"]] for r in rows if r["paper_id"] in working])
        write_json(failures_path, [failures[r["paper_id"]] for r in rows if r["paper_id"] in failures])
        write_json(state_path, {"state": state, "total": len(rows), "attempted": attempted,
                   "prepared": len(working), "validated_this_attempt": len(complete),
                   "skipped_this_attempt": skipped, "failed": len(failures),
                   "current_paper": current, "updated": time.time()})
    save_state(0, None, "running")
    try:
        for i, row in enumerate(rows):
            start = time.monotonic()
            pid = row["paper_id"]; old = working.get(pid); prior_failure = failures.get(pid)
            print(json.dumps({"stage": out.name, "event": "paper_start", "paper": pid,
                              "progress": [i + 1, len(rows)]}), flush=True)
            reused_failure = False
            try:
                reused_failure = bool(prior_failure and not retry_failed
                                      and failure_matches(prior_failure, row, mode, teacher))
                if reused_failure:
                    if not skip_errors:
                        raise ValueError("Previous paper preparation failed; retry or use skip-errors mode.")
                    result = None
                else:
                    result = _prepare_row(row, old, out, pipeline, mode, teacher, require_cached)
            except Exception as exc:
                if require_cached or not skip_errors or fatal_resource_error(exc):
                    raise
                record = {"paper_id": pid, "split": row.get("split"), "year": row.get("year"),
                          "status": "preparation_failed", "error_type": type(exc).__name__,
                          "error": str(exc), "traceback": traceback.format_exc(), "time": time.time(),
                          "context": failure_context(row, mode, teacher),
                          "cache_path": old.get("cache_path") if old else None,
                          "note": "Technical failure; no acceptance label or prediction was generated."}
                failures[pid] = record
                append_event(out / "failure_history.jsonl", record)
                release_failed_resources()
                result = None
            if result is None:
                working.pop(pid, None); skipped += 1
                save_state(i + 1, pid, "running")
                print(json.dumps({"stage": out.name, "event": "paper_skipped", "paper": pid,
                       "progress": [i + 1, len(rows)], "seconds": round(time.monotonic() - start, 2),
                       "previous_failure": reused_failure, "error": failures[pid]["error"],
                       "prepared": len(working), "failed": len(failures)}), flush=True)
                continue
            if pid in failures:
                append_event(out / "failure_history.jsonl",
                             {"paper_id": pid, "status": "recovered", "time": time.time()})
                failures.pop(pid)
            complete.append(result); working[pid] = result
            save_state(i + 1, pid, "running")
            print(json.dumps({"stage": out.name, "event": "paper_complete", "paper": pid,
                       "progress": [i + 1, len(rows)], "seconds": round(time.monotonic() - start, 2),
                       "resumed": bool(old), "desk_rejected": result["desk_rejected"],
                       "prepared": len(working), "failed": len(failures)}), flush=True)
    except BaseException as exc:
        save_state(i if "i" in locals() else 0, row["paper_id"] if "row" in locals() else None,
                   "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise
    finally:
        pipeline.close()
        if client:
            client.close()
    save_state(len(rows), None, "complete_with_errors" if failures else "complete")
    write_json(out / "summary.json", {"total": len(rows), "prepared": len(complete), "failed": len(failures),
        "failed_ids": list(failures), "encoded": sum(not r["desk_rejected"] for r in complete),
        "desk_rejected": sum(r["desk_rejected"] for r in complete),
        "rejected_year_label": dict(Counter(f"{r['year']}/{r['label']}" for r in complete if r["desk_rejected"])),
        "eligible_year_label": dict(Counter(f"{r['year']}/{r['label']}" for r in complete if not r["desk_rejected"]))})
    return complete


def execute(run, mode, encoder, device, splits=None, cached_only=False):
    splits = Path(splits) if splits else run / "splits"
    basic = read_manifest(splits / "basic.json")
    fine = read_manifest(splits / "finetune.json")
    test = read_manifest(splits / "test.json")
    target = run / mode
    
    for filename in ("basic.pt", "final.pt"):
        path = target / filename
        if path.exists():
            existing, _, info = load_checkpoint(path)
            prior = info["training"].get("loss_config", {})
            defaults = LossConfig()
            if existing.config.constraint_head != "learned" or any(
                prior.get(key) != getattr(defaults, key)
                for key in ("negative_weight", "hard_negative_fraction", "hard_negative_multiplier")
            ):
                raise ValueError("Different training recipe. Use a fresh run directory or train from cached manifests to new checkpoints.")
            del existing, info
    code_root = Path(__file__).resolve().parents[1]
    packages = ("agent_parsing", "cfp_parsing", "compliance", "dataset", "encoders", "evaluation", "experiments",
                "llm", "manuscript_parsing", "model", "pdf_parsing", "teacher", "train")
    code_paths = [code_root / n for n in ("pipeline.py", "contracts.py", "cli.py")]
    code_paths += [p for name in packages for p in (code_root / name).glob("*.py")]
    write_json(target / "provenance.json", {
        "code_sha256": {str(p.relative_to(code_root)): file_hash(p) for p in code_paths},
        "package_versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "pymupdf", "pandas", "scikit-learn", "openai")},
        "encoder_config": asdict(encoder.config), "llm_model": os.environ.get("LLM_MODEL", "local-qwen32b"),
        "agent_sample_workers": int(os.getenv("VCA_AGENT_SAMPLE_WORKERS", "1")),
        "max_json_format_retries": 2,
        "skip_paper_errors": enabled("VCA_SKIP_PAPER_ERRORS"),
        "retry_failed_papers": enabled("VCA_RETRY_FAILED_PAPERS", False),
        "cached_only_resume": cached_only,
        "split_directory": str(splits), "split_sha256": {p.name: file_hash(p) for p in splits.glob("*.json")},
        "input_version_limit": "Sanitized available PDF versions; not verified original submissions."})
    if mode == "pilot":
        train_rows = select_strata([r for r in fine if r["split"] == "train"])
        basic = train_rows + [r for r in select_strata(basic) if r["paper_id"] not in {x["paper_id"] for x in train_rows}]
        fine = train_rows + select_strata([r for r in fine if r["split"] == "validation"])
        
        used = {r["paper_id"] for r in fine}
        test = [dict(r, split="validation") for r in select_strata(
            [r for r in read_manifest(splits / "finetune.json") if r["split"] == "validation" and r["paper_id"] not in used])]
    write_json(target / "frozen_inputs.json", {"basic": basic, "finetune": fine, "evaluation": test})
    basic_rows = prepare(basic, target / "cache_basic", encoder, "basic", require_cached=cached_only)
    fine_rows = prepare(fine, target / "cache_agent", encoder, "agent", teacher=True, require_cached=cached_only)
    evaluation_rows = prepare(test, target / "cache_evaluation", encoder, "agent", require_cached=cached_only)
    fine_rows, coverage = effective_inputs(basic, fine, test, basic_rows, fine_rows, evaluation_rows, target)
    if mode == 'full':
        release_preparation_resources(run,encoder)
    eligible_basic = [r for r in basic_rows if not r.get("desk_rejected")]
    eligible_fine = [r for r in fine_rows if r["split"] == "train" and not r.get("desk_rejected")]
    validation = [r for r in fine_rows if r["split"] == "validation"]
    def both_labels_by_venue(rows):
        return bool(rows) and all({r["label"] for r in rows if r["venue"] == v} == {0, 1}
                                  for v in {r["venue"] for r in rows})
    if (not both_labels_by_venue(eligible_basic) or not both_labels_by_venue(eligible_fine)
            or {r["label"] for r in validation} != {0, 1}
            or not any(not r.get("desk_rejected") for r in validation)):
        result = {"complete": False, "evaluation_n": 0, "input_coverage": coverage,
                  "reason": "Preparation finished, but usable training/validation inputs are insufficient.",
                  "metrics_available": False}
        write_json(target / "metrics.json", {"input_coverage": coverage, "complete": False,
                                            "metrics_available": False, "reason": result["reason"]})
        write_json(target / "predictions.json", [])
        return result
    ensure_training_snapshot(target, basic_rows, fine_rows, mode)
    basic_checkpoint, final_checkpoint = target / "basic.pt", target / "final.pt"
    basic_done = False
    if basic_checkpoint.exists():
        state = load_checkpoint(basic_checkpoint)[2]["training"]
        basic_done = len(state["history"]) == (1 if mode == "pilot" else 20)
    if not basic_done:
        train_basic(basic_rows, basic_checkpoint,
                    train_config=TrainConfig(epochs=1 if mode == "pilot" else 20, device=device,
                                             prototype_steps=2 if mode == "pilot" else 20))
    if not final_checkpoint.exists() or not load_checkpoint(final_checkpoint)[2]["training"].get("calibrated"):
        finetune(fine_rows, basic_checkpoint, final_checkpoint,
                 train_config=TrainConfig(epochs=1 if mode == "pilot" else 10, learning_rate=3e-5,
                                          prototype_steps=0, device=device))
    model, threshold, payload = load_checkpoint(final_checkpoint, device)
    if evaluation_rows:
        result, predictions = evaluate_manifest(evaluation_rows, model, threshold, payload,
                                               split="validation" if mode == "pilot" else "test", device=device)
    else:
        result, predictions = {"metrics_available": False, "reason": "No successfully prepared evaluation papers."}, []
    result.update(input_coverage=coverage, complete=coverage["held_out_complete"],
                  evaluation_population="full_frozen_test" if coverage["held_out_complete"]
                  else "available_subset; not the complete frozen evaluation")
    write_json(target / "metrics.json", result)
    write_json(target / "predictions.json", predictions)
    return {"complete": coverage["held_out_complete"], "evaluation_n": len(predictions),
            "input_coverage": coverage, "threshold": asdict(threshold),
            "note": "Development pilot; not paper results" if mode == "pilot" else "Frozen independent test"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--cached-only", action="store_true", help="Forbid new Agent/encoder work; train from complete caches.")
    parser.add_argument("--splits-dir", help="Explicit frozen split directory; default RUN/splits")
    parser.add_argument("--pdf-cache-dir",help="Shared CPU PDF cache; default VCA_PDF_CACHE_DIR or RUN_PARENT/pdf_parse_cache")
    parser.add_argument("--strict-paper-errors", action="store_true", help="Stop at the first single-paper error.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry recorded paper failures.")
    args = parser.parse_args()
    if args.strict_paper_errors: os.environ["VCA_SKIP_PAPER_ERRORS"] = "0"
    if args.retry_failed: os.environ["VCA_RETRY_FAILED_PAPERS"] = "1"
    run = Path(args.run_dir).resolve()
    os.environ['VCA_PDF_CACHE_DIR']=str(Path(args.pdf_cache_dir or os.getenv('VCA_PDF_CACHE_DIR') or run.parent/'pdf_parse_cache').resolve())
    torch.set_num_threads(4)
    os.environ.setdefault("LLM_MODEL", "local-qwen32b")
    os.environ.setdefault("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    os.environ.setdefault("LLM_TIMEOUT", "600")
    cfg = EncoderConfig(**{**json.loads((run / "encoders.json").read_text()), "device": args.device})
    encoder = BackboneEncoders(cfg)
    started = time.time()
    try:
        for mode in ("pilot",) if args.pilot_only else ("pilot", "full"):
            begin_attempt(run, mode)
            write_json(run / "status.json", {"stage": mode, "state": "running", "started": started})
            result = execute(run, mode, encoder, args.device, args.splits_dir, args.cached_only)
            suffix = ".complete.json" if result["complete"] else ".partial.json"
            write_json(run / (mode + suffix), {**result, "elapsed_seconds": time.time() - started})
            print(mode.upper() + (" COMPLETE" if result["complete"] else " PARTIAL"), flush=True)
        write_json(run / "status.json", {"state": "complete" if result["complete"] else "partial",
                   "pilot_only": args.pilot_only, "elapsed_seconds": time.time() - started})
    except Exception as exc:
        write_json(run / "status.json", {"state": "failed", "stage": mode, "error": type(exc).__name__ + ": " + str(exc),
                                        "elapsed_seconds": time.time() - started})
        raise


if __name__ == "__main__":
    main()
