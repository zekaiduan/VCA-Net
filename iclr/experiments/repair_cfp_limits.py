




import argparse
from pathlib import Path
import json
from agent_parsing.common import write_json
from agent_parsing.document import load_source, SourceDocument
from cfp_parsing.agent import CFPAgent, CFPParserConfig
from cfp_parsing.structures import constraints_from_json, constraints_to_json


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run-dir", required=True); a = p.parse_args()
    root = Path(a.run_dir)
    for year, required in ((2023, {("<=", 9)}), (2024, {("<=", 9)}), (2025, {(">=", 6), ("<=", 10)})):
        path = root / "constraints" / f"constraints_ICLR_{year}.json"
        existing = constraints_from_json(json.loads(path.read_text()))
        def bounds(items):
            return {(c.expected_value.get("operator"), c.expected_value.get("value")) for c in items
                    if isinstance(c.expected_value, dict) and type(c.expected_value.get("value")) in (int, float)
                    and c.expected_value.get("scope") == "body" and c.conditions == "N/A" and c.exceptions == "N/A"}
        if required <= bounds(existing):
            print(year, "bounds already grounded", flush=True); continue
        source = load_source(root / "cfp" / f"cfp_ICLR_{year}.txt")
        paragraphs = [s for s in source.spans if "main text" in s.text.lower() and "page" in s.text.lower()
                      and ("strict upper limit" in s.text.lower() or "between" in s.text.lower())]
        if len(paragraphs) != 1:
            raise ValueError("Ambiguous page-limit paragraph; manual source inspection required.")
        focused = SourceDocument(source.document_id, paragraphs, source.source_path, source.metadata,
                                 source.warnings, source.complete)
        with CFPAgent(CFPParserConfig()) as agent:
            extracted, samples = agent.parse_document(focused, "ICLR", year)
            write_json(root / "constraints" / f"page_limits_{year}.audit.json", {
                "reason": "Mandatory page bounds missing after initial vote", "source_paragraphs": [s.render() for s in paragraphs],
                "diagnostics": agent.last_diagnostics, "samples": [constraints_to_json(s) for s in samples],
                "selected": constraints_to_json(extracted)})
        if not required <= bounds(extracted):
            raise RuntimeError("Focused extraction did not recover both grounded bounds; do not launch experiments.")
        merged = existing + [c for c in extracted if isinstance(c.expected_value, dict)
                              and (c.expected_value.get("operator"), c.expected_value.get("value")) in required - bounds(existing)]
        for i, c in enumerate(merged, 1): c.constraint_id = f"c{i}"
        write_json(path, constraints_to_json(merged))
        print(year, "recovered", sorted(required), flush=True)


if __name__ == "__main__":
    main()
