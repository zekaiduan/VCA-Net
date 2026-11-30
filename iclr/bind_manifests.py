

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("basic", "finetune", "test")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pdf-dir", type=Path, help="Flat directory with <paper_id>.pdf filenames.")
    inputs.add_argument("--pdf-index", type=Path,
                        help="JSON mapping paper_id to a PDF path or to manuscript_path and sanitization_audit.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory = read(args.pdf_index) if args.pdf_index else {}
    venue = ROOT / "venue_assets"
    manifests = {}
    missing = set()
    for name in SPLITS:
        manifests[name] = []
        for row in read(ROOT / "reference" / f"{name}.cohort.json"):
            pid, year = row["paper_id"], row["year"]
            entry = inventory.get(pid, {})
            if isinstance(entry, str):
                entry = {"manuscript_path": entry}
            pdf = (args.pdf_dir / f"{pid}.pdf" if args.pdf_dir else
                   args.pdf_index.parent / entry["manuscript_path"] if entry.get("manuscript_path") else None)
            if pdf is None or not pdf.is_file() or pdf.suffix.lower() != ".pdf":
                missing.add(pid)
                continue
            
            supplied = {k: row[k] for k in ("paper_id", "family_id", "venue", "year", "split", "label")}
            if entry.get("sanitization_audit"):
                audit = args.pdf_index.parent / entry["sanitization_audit"]
                if not audit.is_file():
                    parser.error(f"Missing sanitization audit for {pid}: {audit}")
                supplied["sanitization_audit"] = str(audit.resolve())
            manifests[name].append(dict(supplied, manuscript_path=str(pdf.resolve()),
                cfp_path=str(venue / "cfp" / f"cfp_ICLR_{year}.txt"),
                cfp_cache=str(venue / "constraints" / f"constraints_ICLR_{year}.json"),
                rule_specs=str(venue / "rules" / f"iclr{year}_main_text.json")))
    if missing:
        examples = ", ".join(sorted(missing)[:10])
        parser.error(f"Missing PDFs for {len(missing)} archived papers. First IDs: {examples}")
    args.out.mkdir(exist_ok=False, parents=True)
    for name, rows in manifests.items():
        (args.out / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
