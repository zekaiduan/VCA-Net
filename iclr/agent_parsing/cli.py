

import argparse
import logging

from llm import LLMClient, add_llm_arguments, config_from_args
from cfp_parsing import CFPAgent, CFPParserConfig, constraints_to_json
from manuscript_parsing import ManuscriptAgent, ManuscriptParserConfig
from .common import add_parsing_arguments, apply_parsing_arguments, write_json
from .document import load_source


def main() -> int:
    parser = argparse.ArgumentParser(description="VCA-Net CFP and manuscript parsing")
    parser.add_argument("--cfp_path", "--cfp-path", required=True)
    parser.add_argument("--manuscript_path", "--manuscript-path", required=True)
    parser.add_argument("--venue", required=True)
    parser.add_argument("--year", type=int)
    parser.add_argument("--venue_kind", "--venue-kind", choices=("conference", "journal"), default="conference")
    parser.add_argument("--out", default="./cache/agents/parsed_agents.json")
    add_llm_arguments(parser)
    add_parsing_arguments(parser)
    args = parser.parse_args()
    try:
        cfp_config = apply_parsing_arguments(config_from_args(args, CFPParserConfig), args)
        manuscript_config = apply_parsing_arguments(config_from_args(args, ManuscriptParserConfig), args)
        cfp_document, manuscript_document = load_source(args.cfp_path), load_source(args.manuscript_path)
        with LLMClient(cfp_config) as client:
            cfp_agent = CFPAgent(cfp_config, client=client)
            constraints, _ = cfp_agent.parse_document(cfp_document, args.venue, args.year, args.venue_kind)
            if not constraints:
                raise ValueError("No source-verified CFP constraints survived voting; manual review is required.")
            manuscript = ManuscriptAgent(manuscript_config, client=client).parse_document(manuscript_document)
        write_json(args.out, {"schema_version": 2, "venue": args.venue, "year": args.year,
                              "venue_kind": args.venue_kind, "constraints": constraints_to_json(constraints),
                              "cfp_diagnostics": cfp_agent.last_diagnostics, "manuscript": manuscript.to_dict()})
        print(f"Saved {len(constraints)} constraints and {len(manuscript.features)} features to {args.out}")
        return 0
    except Exception as exc:
        logging.error("Agent parsing failed (%s): %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
