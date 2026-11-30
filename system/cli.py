
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import os
import torch
from agent_parsing.common import write_json, safe_name
from llm.config import add_llm_arguments, config_from_args

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def encoder_config(args, checkpoint=None):
    from encoders import EncoderConfig
    data = load_json(args.encoder_config) if getattr(args, "encoder_config", None) else dict((checkpoint or {}).get("training", {}).get("encoder_config", {}))
    data.update(device=args.device)
    if getattr(args, "local_files_only", False):
        data["local_files_only"] = True
    return EncoderConfig(**data)

def main(argv=None):
    parser = argparse.ArgumentParser(description="VCA-Net research implementation")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Parse, gate, encode; optional training-only teacher labels")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--out-dir", required=True)
    prepare.add_argument("--teacher", action="store_true")
    prepare.add_argument("--manuscript-mode", choices=["basic", "agent"], default="agent",
                         help="basic skips manuscript LLM calls and is training-only; CFP is still required")
    prepare.add_argument("--disable-hard-gate", action="store_true")
    train = sub.add_parser("train")
    train.add_argument("--manifest", required=True)
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--config", help="JSON with model, train, loss objects")
    train.add_argument("--phase", choices=["single", "basic", "finetune"], default="single")
    train.add_argument("--init-checkpoint", help="Basic checkpoint to continue in the finetune phase")
    split = sub.add_parser("split-two-stage", help="Stratified temporal split of original ICLR submissions")
    split.add_argument("--manifest", required=True)
    split.add_argument("--out-dir", required=True)
    split.add_argument("--validation-size", type=int, default=100)
    split.add_argument("--test-size", type=int, default=400)
    split.add_argument("--agent-train-size", type=int, default=200)
    split.add_argument("--seed", type=int, default=42)
    from evaluation.ablation import VARIANTS
    train.add_argument("--variant", choices=VARIANTS, default="full")
    infer = sub.add_parser("infer")
    infer.add_argument("--manifest", required=True, help="One or more rows with split=inference")
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--out-dir", required=True)
    infer.add_argument("--llm-report", action=argparse.BooleanOptionalAction, default=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", choices=["validation", "test"], default="test")
    evaluate.add_argument("--out", required=True)
    boot = sub.add_parser("bootstrap")
    boot.add_argument("--first", required=True)
    boot.add_argument("--second", required=True)
    boot.add_argument("--metric", default="auc_roc")
    boot.add_argument("--repetitions", type=int, default=2000)
    boot.add_argument("--out", required=True)
    adapt = sub.add_parser("adapt-prototype", help="Explicit labeled support-set adaptation for a new venue")
    adapt.add_argument("--manifest", required=True)
    adapt.add_argument("--checkpoint", required=True)
    adapt.add_argument("--out", required=True)
    for command in (prepare, train, infer, evaluate, adapt):
        command.add_argument("--device", default="cpu")
    for command in (prepare, infer):
        command.add_argument("--pdf-cache-dir",help="Reuse complete CPU PDF parsing; alternatively set VCA_PDF_CACHE_DIR")
        command.add_argument("--encoder-config")
        command.add_argument("--local-files-only", action="store_true")
        add_llm_arguments(command)
    args = parser.parse_args(argv)
    if getattr(args,'pdf_cache_dir',None):os.environ['VCA_PDF_CACHE_DIR']=str(Path(args.pdf_cache_dir).resolve())
    if args.command == "bootstrap":
        from evaluation.metrics import paired_bootstrap
        write_json(args.out, paired_bootstrap(load_json(args.first), load_json(args.second), args.metric, args.repetitions))
        return 0
    from dataset.dataset import read_manifest
    rows = read_manifest(args.manifest)
    if args.command == "split-two-stage":
        from dataset.two_stage import make_two_stage_splits
        manifests, summary = make_two_stage_splits(rows, validation_size=args.validation_size,
            test_size=args.test_size, agent_train_size=args.agent_train_size, seed=args.seed)
        paths = [Path(args.out_dir)/f"{name}.json" for name in (*manifests, "summary")]
        if any(p.exists() for p in paths):
            raise ValueError("Split files already exist; use a new output directory to preserve the frozen split.")
        for name, records in manifests.items():
            write_json(Path(args.out_dir)/f"{name}.json", records)
        write_json(Path(args.out_dir)/"summary.json", summary)
    elif args.command == "prepare":
        if args.manuscript_mode == "basic" and (args.teacher or any(r["split"] != "train" for r in rows)):
            raise ValueError("Basic preparation requires train-only rows and no --teacher.")
        from encoders import BackboneEncoders
        from pipeline import AssessmentPipeline
        pipeline = AssessmentPipeline(BackboneEncoders(encoder_config(args)), llm_config=config_from_args(args),
                                      hard_gate_enabled=not args.disable_hard_gate)
        output = []
        if len({safe_name(r["paper_id"]) for r in rows}) != len(rows):
            raise ValueError("Paper IDs collide after filename normalization.")
        try:
            for i, row in enumerate(rows):
                prepared, _, _ = pipeline.prepare(row, args.out_dir, teacher=args.teacher,
                                                  manuscript_mode=args.manuscript_mode)
                output.append(prepared)
                
                write_json(Path(args.out_dir)/"manifest.prepared.json", output)
                print(f"prepared {i+1}/{len(rows)}: {row['paper_id']}", flush=True)
        finally:
            pipeline.close()
    elif args.command == "train":
        from train import fit, TrainConfig, LossConfig
        from model import ModelConfig
        from evaluation.ablation import configure_variant
        config = load_json(args.config) if args.config else {}
        model_options = config.get("model", {})
        train_options = config.get("train", {})
        if args.phase == "finetune":
            if not args.init_checkpoint:
                raise ValueError("Fine-tuning requires --init-checkpoint.")
            from train.checkpoint import load_checkpoint
            _, _, parent = load_checkpoint(args.init_checkpoint)
            model_options = {**parent["model_config"], **model_options}
            if parent["training"].get("variant", "full") != args.variant:
                raise ValueError("Use the same ablation variant in both training stages.")
            train_options = {"epochs": 10, "learning_rate": 3e-5, "prototype_steps": 0, **train_options}
        mc, lc, hard_gate = configure_variant(args.variant, ModelConfig(**model_options), LossConfig(**config.get("loss", {})))
        if any(r.get("hard_gate_enabled", True) != hard_gate for r in rows):
            raise ValueError("Prepare caches with the matching hard-gate policy before training this variant.")
        tc = TrainConfig(**{**train_options, "device": args.device})
        model, thresholds, training = fit(rows, args.checkpoint, mc, tc, lc,
                                         phase=args.phase, init_checkpoint=args.init_checkpoint)
        from train.checkpoint import save_checkpoint
        training.update(variant=args.variant, hard_gate_enabled=hard_gate)
        save_checkpoint(args.checkpoint, model, thresholds, training)
    elif args.command == "adapt-prototype":
        from train.adapt import adapt_prototypes
        adapt_prototypes(args.checkpoint, rows, args.out, args.device)
    else:
        from train.checkpoint import load_checkpoint
        model, thresholds, checkpoint = load_checkpoint(args.checkpoint, args.device)
        if not checkpoint["training"].get("calibrated"):
            raise ValueError("Checkpoint has no validation-calibrated thresholds.")
        if args.command == "infer":
            from encoders import BackboneEncoders
            from pipeline import AssessmentPipeline
            from diagnostics import render_report, language_report
            if any(r["split"] != "inference" for r in rows):
                raise ValueError("infer requires split=inference; evaluate handles labeled experiments.")
            from evaluation.runner import semantic_encoder_config
            enc_config = encoder_config(args, checkpoint)
            if semantic_encoder_config(asdict(enc_config)) != semantic_encoder_config(checkpoint["training"].get("encoder_config", {})):
                raise ValueError("Inference encoder configuration must match the trained checkpoint.")
            pipeline = AssessmentPipeline(BackboneEncoders(enc_config), llm_config=config_from_args(args),
                                          hard_gate_enabled=checkpoint["training"].get("hard_gate_enabled", True))
            try:
                for row in rows:
                    report = pipeline.assess(row, args.out_dir, model, thresholds)
                    if args.llm_report:
                        report["language_annex"] = language_report(report, pipeline.client)
                    base = Path(args.out_dir)/safe_name(row["paper_id"])
                    write_json(str(base)+".report.json", report)
                    Path(str(base)+".report.md").write_text(render_report(report), encoding="utf-8")
            finally:
                pipeline.close()
        else:
            from evaluation.runner import evaluate_manifest
            result, predictions = evaluate_manifest(rows, model, thresholds, checkpoint, args.split, args.device)
            write_json(args.out, result)
            write_json(str(Path(args.out).with_suffix(""))+".predictions.json", predictions)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
