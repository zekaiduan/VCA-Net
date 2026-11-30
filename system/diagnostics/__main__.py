
import argparse
import json
from pathlib import Path

from agent_parsing.common import write_json

from .report import attach_topic_diagnostic, language_report, render_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True, help='Existing VCA-Net JSON report')
    parser.add_argument('--topic-results', type=Path, required=True, help='Topic JSON record or collection')
    parser.add_argument('--out', type=Path, required=True, help='New JSON output path')
    parser.add_argument('--llm-report', action='store_true')
    args = parser.parse_args()
    md = args.out.with_suffix('.md')
    if args.out.suffix.lower() != '.json' or args.out.exists() or md.exists():
        parser.error('--out must name a new .json file and its .md companion must also be new')
    report = json.loads(args.report.read_text(encoding='utf-8-sig'))
    results = json.loads(args.topic_results.read_text(encoding='utf-8-sig'))
    if isinstance(results, dict):
        results = [results] if "paper_id" in results else list(results.values())
    matches = [row for row in results if row.get("paper_id") == report["paper_id"]]
    if len(matches) != 1:
        parser.error('Expected exactly one topic result with the report paper_id')
    report = attach_topic_diagnostic(report, matches[0])
    report.pop("language_annex", None)
    if args.llm_report:
        from llm.client import LLMClient
        client = LLMClient()
        try:
            report["language_annex"] = language_report(report, client)
        finally:
            client.close()
    write_json(args.out, report)
    md.write_text(render_report(report), encoding='utf-8')


if __name__ == '__main__':
    main()
