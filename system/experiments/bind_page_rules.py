




import argparse
import json
from pathlib import Path
import re
from agent_parsing.common import write_json
from pipeline import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--archive-pilot", action="store_true")
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    mapping, audit = {}, {}
    for year in (2023, 2024, 2025):
        guide = root / "cfp" / f"author_guide_{year}.txt"
        text = guide.read_text()
        patterns = [r"This optional reproducibility statement will not count toward the page limit",
                    r"The optional ethic statement will not count toward the page limit",
                    r"Does the acknowledgement section included in the page limit\? No\."]
        if not all(re.search(p, text, re.I) for p in patterns):
            raise RuntimeError(f"Statement exemptions for {year} are not established by source.")
        constraints = json.loads((root / "constraints" / f"constraints_ICLR_{year}.json").read_text())
        specs = []
        for c in constraints:
            v = c["expected_value"]
            if (c["checkability"] == "machine-checkable" and isinstance(v, dict) and v.get("scope") == "body"
                    and v.get("unit") in {"page", "pages"} and type(v.get("value")) in (int, float)
                    and v.get("operator") in {"<=", "<", ">=", ">", "=="}):
                if c["conditions"] != "N/A" or c["exceptions"] != "N/A":
                    raise RuntimeError("Resolve applicability explicitly before binding this page constraint.")
                specs.append({"constraint_id": c["constraint_id"], "metric": "main_text_pages",
                              "operator": v["operator"], "expected": v["value"]})
        if not specs:
            raise RuntimeError("No grounded numerical page constraint available.")
        path = root / "rules" / f"iclr{year}_main_text.json"
        if path.exists() and json.loads(path.read_text()) != specs:
            raise RuntimeError("An existing rule binding differs; use a separately versioned policy.")
        write_json(path, specs); mapping[year] = str(path)
        audit[year] = {"source_url": f"https://iclr.cc/Conferences/{year}/AuthorGuide",
                       "source_path": str(guide), "source_sha256": file_hash(guide),
                       "exemptions": ["reproducibility statement", "ethics statement", "acknowledgments"],
                       "binding": specs, "reason": "Apply the official main-text definition; numerical limits unchanged."}
    paths = [root / "pool.json"]
    paths += [p for folder in ("splits", "splits_budget300") for p in (root / folder).glob("*.json") if p.stem != "summary"]
    changes = []
    for path in paths:
        old = json.loads(path.read_text()); new = [dict(r, rule_specs=mapping[r["year"]]) for r in old]
        if old != new:
            backup = root / "manifests_before_scope_fix" / str(path.relative_to(root)).replace("/", "__")
            if not backup.exists(): write_json(backup, old)
            before = [(r["paper_id"], r["family_id"], r["split"], r["label"]) for r in old]
            after = [(r["paper_id"], r["family_id"], r["split"], r["label"]) for r in new]
            assert before == after
            write_json(path, new); changes.append(str(path))
    write_json(root / "rules" / "scope_audit.json", {"sources": audit, "changed_manifests": changes,
               "paper_id_split_label_unchanged": True})
    if changes and args.archive_pilot and (root / "pilot").exists():
        archive = root / "pilot_before_statement_scope_fix"
        if archive.exists(): raise RuntimeError("Pilot archive already exists; do not overwrite it.")
        (root / "pilot").rename(archive)
    print("PAGE_SCOPE_BOUND; preserved IDs/labels/splits; changed manifests:", len(changes), flush=True)


if __name__ == "__main__":
    main()
