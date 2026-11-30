

import argparse
import logging
from pathlib import Path

from llm import add_llm_arguments, config_from_args
from agent_parsing.common import add_parsing_arguments, apply_parsing_arguments, safe_name, write_json
from agent_parsing.document import load_source
from .agent import ManuscriptAgent, ManuscriptParserConfig

logger = logging.getLogger(__name__)


def parse_one(agent: ManuscriptAgent, path: str, out_dir: str, paper_id=None) -> str:
    document = load_source(path)
    if paper_id:
        document.document_id = paper_id
    result = agent.parse_document(document)
    output = Path(out_dir) / f"features_{safe_name(document.document_id)}.json"
    write_json(output, result.to_dict())
    logger.info("Saved %d features to %s", len(result.features), output)
    return str(output)


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen manuscript parser with five logical units")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manuscript_path", "--manuscript-path")
    source.add_argument("--manuscript_dir", "--manuscript-dir")
    parser.add_argument("--paper_id", "--paper-id")
    parser.add_argument("--out_dir", "--out-dir", default="./cache/features")
    add_llm_arguments(parser)
    add_parsing_arguments(parser)
    args = parser.parse_args()
    if args.paper_id and args.manuscript_dir:
        parser.error("--paper_id can only be used with a single manuscript.")
    paths = [Path(args.manuscript_path)] if args.manuscript_path else sorted(
        path for path in Path(args.manuscript_dir).iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md", ".json"}
    )
    if not paths:
        parser.error("No manuscript input files were found.")
    if len({p.stem for p in paths}) != len(paths):
        parser.error("Batch inputs must have distinct filename stems to avoid overwriting feature caches.")
    try:
        config = apply_parsing_arguments(config_from_args(args, ManuscriptParserConfig), args)
        failed = 0
        with ManuscriptAgent(config) as agent:
            for path in paths:
                try:
                    parse_one(agent, str(path), args.out_dir, args.paper_id)
                except Exception as exc:
                    failed += 1
                    logger.error("FAIL %s: %s", path, exc)
        return 1 if failed else 0
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
