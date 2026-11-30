
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor
from agent_parsing.common import write_json
from dataset.two_stage import make_two_stage_splits
from .anonymize_pdf import anonymize_pdf, compact, sha256, VERSION


def process(item):
    row, destination, audit_path = item
    try:
        if Path(audit_path).exists() and Path(destination).exists():
            audit = json.loads(Path(audit_path).read_text())
            if (audit["version"] != VERSION or audit["original_sha256"] != sha256(row["manuscript_path"])
                    or audit["sanitized_sha256"] != sha256(destination)):
                raise ValueError("Existing sanitized source changed.")
        else:
            
            
            result = subprocess.run([sys.executable, "-m", "experiments.anonymize_pdf",
                                     "--source", row["manuscript_path"], "--destination", destination,
                                     "--title", row["title"], "--audit", audit_path],
                                    capture_output=True, text=True, timeout=90)
            if result.returncode:
                raise ValueError((result.stderr or result.stdout)[-1500:])
            audit = json.loads(Path(audit_path).read_text())
        return dict(row, manuscript_path=destination, original_path=row["manuscript_path"],
                    original_sha256=audit["original_sha256"], sanitized_sha256=audit["sanitized_sha256"]), None
    except Exception as exc:
        return None, {"paper_id": row["paper_id"], "error": type(exc).__name__ + ": " + str(exc)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    source, run = Path(a.data_root).resolve(), Path(a.run_dir).resolve()
    pdfs = {p.stem: p for p in (source / "pdfs").glob("*.pdf")}
    metadata, conflicts = {}, []
    for year in (2023, 2024, 2025):
        path = source / "metadata" / f"metadata_ICLR_{year}_sample3400.json"
        for row in json.loads(path.read_text()):
            pid = row["paper_id"]
            if pid in metadata:
                conflicts.append(pid)
            metadata[pid] = row
    if conflicts:
        raise ValueError("Conflicting metadata IDs: " + str(conflicts[:5]))
    rows, excluded = [], []
    for pid, path in sorted(pdfs.items()):
        meta = metadata.get(pid)
        if not meta or meta.get("decision") not in {"Accept", "Reject"} or not meta.get("title"):
            excluded.append({"paper_id": pid, "reason": "missing_metadata_or_binary_label"})
            continue
        if any(w in str(meta.get("raw_decision", "")).lower() for w in ("withdraw", "desk reject")):
            excluded.append({"paper_id": pid, "reason": "nonstandard_decision"})
            continue
        y = meta["year"]
        rows.append({"paper_id": pid, "family_id": pid, "venue": "ICLR", "year": y, "split": "train",
                     "label": int(meta["decision"] == "Accept"), "title": meta["title"], "manuscript_path": str(path),
                     "cfp_path": str(run / "cfp" / f"cfp_ICLR_{y}.txt"),
                     "cfp_cache": str(run / "constraints" / f"constraints_ICLR_{y}.json")})
    write_json(run / "inventory.json", {"pdf_count": len(pdfs), "matched": len(rows), "excluded": excluded,
        "year_label_counts": dict(Counter(f"{r['year']}/{r['label']}" for r in rows)),
        "source": str(source), "decision_source": "provided metadata; not re-verified against historical decisions"})
    work = [(r, str(run / "sanitized" / (r["paper_id"] + ".pdf")),
             str(run / "sanitization_audit" / (r["paper_id"] + ".json"))) for r in rows]
    clean, failures = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for n, (row, error) in enumerate(pool.map(process, work), 1):
            (clean if row else failures).append(row or error)
            if n % 50 == 0:
                print(f"sanitized {n}/{len(rows)} failures={len(failures)}", flush=True)
    
    seen_hashes, seen_titles, unique, duplicates = set(), set(), [], []
    for row in sorted(clean, key=lambda r: (r["year"], r["paper_id"])):
        title = compact(row["title"])
        if row["original_sha256"] in seen_hashes or title in seen_titles:
            duplicates.append(row["paper_id"])
            continue
        seen_hashes.add(row["original_sha256"]); seen_titles.add(title); unique.append(row)
    write_json(run / "sanitization_summary.json", {"processed": len(rows), "success": len(clean), "failures": failures,
        "duplicate_papers_excluded": duplicates, "eligible": len(unique),
        "limitations": "Explicit status/front identity/URLs/private sections removed. Versions are not historical submissions; implicit cues can remain."})
    if len(unique) < .9 * len(rows):
        raise RuntimeError("More than 10% lost in sanitization/deduplication; inspect before freezing splits.")
    write_json(run / "pool.json", unique)
    manifests, summary = make_two_stage_splits(unique, validation_size=100, test_size=400, agent_train_size=200, seed=42)
    if any((run / "splits" / (name + ".json")).exists() for name in manifests):
        raise RuntimeError("Frozen split already exists; do not overwrite it.")
    for name, records in manifests.items():
        write_json(run / "splits" / (name + ".json"), records)
    write_json(run / "splits" / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
