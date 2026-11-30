
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

from llm import add_llm_arguments, config_from_args
from agent_parsing.common import (add_parsing_arguments, apply_parsing_arguments, safe_name, write_json)
from agent_parsing.document import load_source
from .agent import CFPAgent, CFPParserConfig
from .structures import constraints_to_json

logger = logging.getLogger(__name__)
FNAME_PATTERN = re.compile(r"cfp_(.+?)(?:_(\d{4}))?\.(txt|md|pdf|json)$", re.I)


def read_cfp_text(path: str) -> str:
    return load_source(path).text


def parse_one(agent: CFPAgent, cfp_path: str, venue: str, year=None,
              out_dir: str = "./cache/constraints", venue_kind: str = "conference") -> str:
    constraints, samples = agent.parse_document(load_source(cfp_path), venue, year, venue_kind)
    if not constraints:
        raise RuntimeError("No source-verified constraints survived voting; inspect the CFP and agent output.")
    name = f"constraints_{safe_name(venue)}_{year if year is not None else 'unspecified'}"
    output = Path(out_dir) / f"{name}.json"
    write_json(output, constraints_to_json(constraints))
    write_json(output.with_suffix(".meta.json"), {
        **agent.last_diagnostics,
        "validated_samples": [constraints_to_json(sample) for sample in samples],
    })
    logger.info("Saved %d constraints to %s", len(constraints), output)
    return str(output)


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen CFP parser for conference or journal requirements")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cfp_path", "--cfp-path")
    source.add_argument("--cfp_dir", "--cfp-dir")
    parser.add_argument("--venue")
    parser.add_argument("--year", type=int)
    parser.add_argument("--venue_kind", "--venue-kind", choices=("conference", "journal"), default="conference")
    parser.add_argument("--out_dir", "--out-dir", default="./cache/constraints")
    add_llm_arguments(parser)
    add_parsing_arguments(parser)
    args = parser.parse_args()
    tasks = []
    if args.cfp_path:
        if not args.venue:
            parser.error("--venue is required for a single CFP.")
        tasks.append((args.cfp_path, args.venue, args.year))
    else:
        for path in sorted(Path(args.cfp_dir).iterdir()):
            match = FNAME_PATTERN.fullmatch(path.name)
            if path.is_file() and match:
                tasks.append((str(path), match[1], int(match[2]) if match[2] else None))
        if not tasks:
            parser.error("No cfp_VENUE_YEAR or cfp_VENUE input files were found.")
    keys = [(safe_name(venue), year) for _, venue, year in tasks]
    if len(set(keys)) != len(keys):
        parser.error("Batch inputs must have distinct venue/year pairs to avoid overwriting caches.")
    try:
        config = apply_parsing_arguments(config_from_args(args, CFPParserConfig), args)
        failed = 0
        with CFPAgent(config) as agent:
            for path, venue, year in tasks:
                try:
                    parse_one(agent, path, venue, year, args.out_dir, args.venue_kind)
                except Exception as exc:
                    failed += 1
                    logger.error("FAIL %s: %s", path, exc)
        return 1 if failed else 0
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
