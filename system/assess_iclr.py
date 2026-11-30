

import argparse
from dataclasses import replace
from pathlib import Path

from agent_parsing.common import safe_name, write_json
from cli import encoder_config
from diagnostics import attach_topic_diagnostic, language_report, render_report
from encoders import BackboneEncoders, EncoderConfig
from evaluation.runner import semantic_encoder_config
from llm.config import add_llm_arguments, config_from_args
from pipeline import AssessmentPipeline
from train.checkpoint import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def same_encoder_settings(config, archived):
    pass
    expected = semantic_encoder_config(archived)
    actual = semantic_encoder_config(vars(config))
    canonical = EncoderConfig()
    for field in ("text_model", "image_model", "table_model"):
        if actual.get(field) == expected.get(field):
            continue
        model_id = getattr(canonical, field)
        known_name = model_id.rsplit("/", 1)[1]
        archived_name = expected.get(field, "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        local = Path(actual[field]).is_dir() and Path(actual[field]).resolve().name == known_name
        if archived_name != known_name or (actual[field] != model_id and not local):
            return False
        actual[field] = expected[field]
    return actual == expected


def topic_diagnosis(report, args):
    import numpy as np

    from experiments.constraint_suite_data import read_json, sha256
    from experiments.topic_retrieval import SCHEMA, score_legacy
    from experiments.topic_scope import create_encoder

    spec = read_json(args.topic_head)
    vectors = args.topic_head.with_name("bank_vectors.npz")
    if (spec["schema"] != SCHEMA or spec["baseline_sha256"] != sha256(args.checkpoint)
            or spec["bank_sha256"] != sha256(vectors)):
        raise ValueError("Topic reference bank and acceptance checkpoint must match the archived head.")
    encoder, encoder_hash = create_encoder(args.topic_encoder, args.device)
    if encoder_hash != spec["encoder_files_sha256"]:
        raise ValueError("The selected SciBERT files differ from the topic reference encoder.")
    paper_id = report["paper_id"]
    baseline = {"paper_id": paper_id, "venue": report["venue"], "score": report["score"],
                "prediction": int(report["decision"] == "accept"),
                "desk_rejected": report["decision"] == "desk_reject"}
    evidence = {paper_id: {"paper_id": paper_id, "abstract": args.topic_abstract.read_text(encoding="utf-8-sig").strip()}}
    n = spec["selected_size"]
    with np.load(vectors, allow_pickle=False) as data:
        result, = score_legacy([baseline], evidence, encoder, data["vectors"][:n], data["ids"][:n],
                               spec["cutoff"], active=False)
    return attach_topic_diagnostic(report, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--year", type=int, choices=(2023, 2024, 2025), required=True)
    parser.add_argument("--paper-id", help="Defaults to the PDF filename without its extension.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "reference" / "residual.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--encoder-config", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--llm-report", action="store_true", help="Generate an optional Qwen prose annex.")
    parser.add_argument("--topic-abstract", type=Path, help="Optional text file containing just the paper abstract.")
    parser.add_argument("--topic-encoder", type=Path, help="Frozen SciBERT directory, including download_manifest.json.")
    parser.add_argument("--topic-head", type=Path, default=ROOT / "reference" / "topic" / "topic_retrieval_head.json")
    add_llm_arguments(parser)
    args = parser.parse_args()
    if not args.pdf.is_file() or args.pdf.suffix.lower() != ".pdf":
        parser.error("--pdf must point to an existing PDF file.")
    if bool(args.topic_abstract) != bool(args.topic_encoder):
        parser.error("Topic diagnosis requires both --topic-abstract and --topic-encoder.")
    if args.topic_abstract and (not args.topic_abstract.is_file() or not args.topic_encoder.is_dir()):
        parser.error("Supply an existing abstract file and encoder directory.")

    model, thresholds, checkpoint = load_checkpoint(args.checkpoint, args.device)
    training = checkpoint["training"]
    if not training.get("calibrated") or "ICLR" not in model.venues:
        raise ValueError("Use a validation-calibrated ICLR checkpoint.")
    archived = training["encoder_config"]
    config = (encoder_config(args) if args.encoder_config else
              replace(EncoderConfig(**archived), device=args.device))
    if not args.encoder_config and not all(Path(getattr(config, f"{name}_model")).is_dir()
                                           for name in ("text", "image", "table")):
        defaults = EncoderConfig()
        config = replace(config, text_model=defaults.text_model, image_model=defaults.image_model,
                         table_model=defaults.table_model, local_files_only=args.local_files_only)
    if args.local_files_only:
        config = replace(config, local_files_only=True)
    if not same_encoder_settings(config, archived):
        raise ValueError("Use the checkpoint's encoder models and revisions. Only path relocation is allowed.")

    paper_id = args.paper_id or args.pdf.stem
    venue = ROOT / "venue_assets"
    row = {"paper_id": paper_id, "family_id": paper_id, "split": "inference", "venue": "ICLR",
           "year": args.year, "manuscript_path": args.pdf.resolve(),
           "cfp_path": venue / "cfp" / f"cfp_ICLR_{args.year}.txt",
           "cfp_cache": venue / "constraints" / f"constraints_ICLR_{args.year}.json",
           "rule_specs": venue / "rules" / f"iclr{args.year}_main_text.json"}
    args.out.mkdir(parents=True, exist_ok=False)
    pipeline = AssessmentPipeline(BackboneEncoders(config), llm_config=config_from_args(args),
                                  hard_gate_enabled=training.get("hard_gate_enabled", True))
    try:
        report = pipeline.assess(row, args.out / "artifacts", model, thresholds)
        if args.topic_abstract:
            if report["decision"] != "desk_reject":
                pipeline.encoder.release()
            report = topic_diagnosis(report, args)
        if args.llm_report:
            report["language_annex"] = language_report(report, pipeline.client)
    finally:
        pipeline.close()
    name = safe_name(paper_id)
    write_json(args.out / f"{name}.report.json", report)
    (args.out / f"{name}.report.md").write_text(render_report(report), encoding="utf-8")
    print(f"{report['decision']}: {args.out / (name + '.report.md')}")


if __name__ == "__main__":
    main()
