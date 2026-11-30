

import argparse
import copy
import json
from pathlib import Path

import torch

from contracts import Thresholds
from experiments.run_fusion_v4 import bootstrap, metrics, records, sha, write
from train.checkpoint import load_checkpoint, save_checkpoint
from train.fusion_refit import adapt_model, refit, select_threshold


REFERENCE = Path(__file__).resolve().parents[1] / "reference"
EXPECTED = {"train": 181, "validation": 94, "test": 292}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(reference, name, digest):
    path = reference / name
    if sha(path) != digest:
        raise ValueError(f"Reference file checksum mismatch: {name}")
    return path


def cohort(rows, split):
    selected = [row for row in rows if row["split"] == split]
    if len({row["paper_id"] for row in selected}) != len(selected):
        raise ValueError(f"Duplicate IDs in the {split} cohort")
    if {row["label"] for row in selected} != {0, 1}:
        raise ValueError(f"Both labels are required in the {split} cohort")
    return selected


def bank(reference, hashes, split, rows):
    name = f"{split}.representations.pt"
    result = torch.load(checked(reference, name, hashes[name]), weights_only=True, map_location="cpu")
    eligible = [r for r in rows if not r["desk_rejected"]]
    identities = list(zip(result["ids"], result["labels"].tolist()))
    if len(identities) != EXPECTED[split] or identities != [(r["paper_id"], r["label"]) for r in eligible]:
        raise ValueError(f"{split} representations do not match the frozen cohort")
    return result


def replay(reference, out, hashes):
    path = checked(reference, "residual.pt", hashes["residual.pt"])
    model, thresholds, _ = load_checkpoint(path, "cpu")
    if model.config.fusion_mode != "residual":
        raise ValueError("Expected the selected residual fusion model")
    test = cohort(read(reference / "test.cohort.json"), "test")
    predictions = records(model, bank(reference, hashes, "test", test), test, "test", thresholds.fusion)
    historical = read(checked(reference, "residual.test.predictions.json", hashes["residual.test.predictions.json"]))
    keys = ("paper_id", "label", "prediction", "neural_score_available")
    if [tuple(r[k] for k in keys) for r in predictions] != [tuple(r[k] for k in keys) for r in historical]:
        raise ValueError("Archived classifications differ from the replay")
    drift = max(abs(a["score"] - b["score"]) for a, b in zip(predictions, historical)
                if a["neural_score_available"])
    if drift > 2e-5:
        raise ValueError(f"Unexpected replay score drift: {drift}")
    summary = {"selected": "residual", "test": metrics(predictions), "score_max_abs_delta": drift,
               "classification_mismatches": 0, "historical_test_diagnostic": True}
    write(out / "test.predictions.json", predictions)
    write(out / "summary.json", summary)


def refit_banks(reference, out, hashes, device):
    protocol = read(reference / "protocol.json")
    config = protocol["config"]
    parent_path = checked(reference, "parent_final.pt", protocol["parent_sha256"])
    parent, _, checkpoint = load_checkpoint(parent_path, device)
    fine = read(reference / "finetune.cohort.json")
    train_rows, val_rows = (cohort(fine, split) for split in ("train", "validation"))
    train = bank(reference, hashes, "train", train_rows)
    validation = bank(reference, hashes, "validation", val_rows)
    models, variants = {}, {}
    for mode in config["variants"]:
        print(f"Refitting {mode} on {device}", flush=True)
        model = adapt_model(parent, mode, config["seed"]).to(device)
        history = refit(model, train, validation, config)
        validation_raw = records(model, validation, val_rows, "validation", .5)
        calibration = select_threshold(validation_raw, split="validation",
                                       precision_target=config["precision_target"],
                                       min_accept=config["min_validation_accept"])
        threshold = calibration["threshold"]
        val_predictions = records(model, validation, val_rows, "validation", threshold)
        variants[mode] = {"calibration": calibration, "validation": metrics(val_predictions),
                          "validation_bce": history["validation_bce"], "selected_epoch": history["selected_epoch"]}
        lineage = copy.deepcopy(checkpoint["training"])
        lineage.update(calibrated=True, fusion_refit=history, fusion_refit_config=config,
                       calibration=calibration, decision_policy="hard_gate_then_fusion_threshold",
                       parent_checkpoint_sha256=sha(parent_path), fusion_refit_ids=train["ids"])
        save_checkpoint(out / f"{mode}.pt", model, Thresholds(0., 0., threshold), lineage)
        write(out / f"{mode}.history.json", history)
        write(out / f"{mode}.validation.predictions.json", val_predictions)
        models[mode] = model
    feasible = [mode for mode in variants if variants[mode]["calibration"]["meets_target"]]
    order = ("recall", "precision") if feasible else ("precision", "recall")
    selected = max(feasible or list(variants), key=lambda mode: (
        *(variants[mode]["calibration"][metric] for metric in order), -variants[mode]["validation_bce"]))
    write(out / "frozen_selection.json", {"selected": selected, "validation_target_met": bool(feasible),
                                           "variants": variants})

    test_rows = cohort(read(reference / "test.cohort.json"), "test")
    test = bank(reference, hashes, "test", test_rows)
    historical_parent = read(checked(reference, "parent.test.predictions.json", hashes["parent.test.predictions.json"]))
    for name, model in models.items():
        threshold = variants[name]["calibration"]["threshold"]
        prediction = records(model, test, test_rows, "test", threshold)
        variants[name]["test"] = metrics(prediction)
        write(out / f"{name}.test.predictions.json", prediction)
        if name == selected:
            paired = bootstrap(prediction, historical_parent, config["bootstrap_repetitions"], config["seed"])
    write(out / "summary.json", {"selected": selected, "validation_target_met": bool(feasible),
                                  "variants": variants, "historical_test_diagnostic": True,
                                  "paired_selected_minus_parent_ci95": paired})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "refit"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and (args.mode == "replay" or not torch.cuda.is_available()):
        parser.error("Replay uses CPU. Refit on CUDA requires an available GPU.")
    torch.set_num_threads(4)
    hashes = read(args.reference / "complete.json")["files"]
    checked(args.reference, "protocol.json", hashes["protocol.json"])
    args.out.mkdir(exist_ok=False, parents=True)
    if args.mode == "replay":
        replay(args.reference, args.out, hashes)
    else:
        refit_banks(args.reference, args.out, hashes, args.device)
    print(f"Wrote {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
