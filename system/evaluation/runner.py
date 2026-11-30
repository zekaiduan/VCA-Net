import torch
from dataset.dataset import load_encoded, collate_papers
from .metrics import evaluate_records

def semantic_encoder_config(config):
    return {k: v for k, v in config.items() if k not in {"device", "local_files_only"}}

@torch.inference_mode()
def evaluate_manifest(rows, model, thresholds, checkpoint, split="test", device="cpu"):
    if checkpoint["training"].get("phase") == "basic":
        raise ValueError("Basic checkpoint is not a final model; complete Agent fine-tuning and calibration first.")
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError("Empty evaluation split.")
    seen = set(checkpoint["training"].get("train_ids", [])) | set(checkpoint["training"].get("support_ids", []))
    if split == "test":
        seen |= set(checkpoint["training"].get("validation_ids", []))
    if seen.intersection(r["paper_id"] for r in selected):
        raise ValueError("Evaluation papers overlap model-selection/training/support papers.")
    families = set(checkpoint["training"].get("train_families", [])) | set(checkpoint["training"].get("support_families", []))
    if split == "test":
        families |= set(checkpoint["training"].get("validation_families", []))
    if families.intersection(r["family_id"] for r in selected):
        raise ValueError("Evaluation manuscript families overlap training/model selection/support families.")
    predictions = []
    model.eval()
    expected_config = semantic_encoder_config(checkpoint["training"].get("encoder_config", {}))
    for row in selected:
        if row.get("manuscript_path"):
            from pdf_parsing.versioning import require_current_provenance
            require_current_provenance(row.get("provenance",{}),row["manuscript_path"])
            if checkpoint["training"].get("preprocessing_version") != row["provenance"]["preprocessing_version"]:
                raise ValueError("Checkpoint and evaluation preprocessing differ; retraining is required.")
            if checkpoint["training"].get("prediction_policy_version")!=row['provenance']['prediction_policy_version']:
                raise ValueError("Checkpoint and evaluation prediction policy differ; retrain on scientific-only features.")
        if row.get("hard_gate_enabled", True) != checkpoint["training"].get("hard_gate_enabled", True):
            raise ValueError("Evaluation hard-gate policy differs from checkpoint.")
        record = {"paper_id": row["paper_id"], "label": row["label"], "desk_rejected": row.get("desk_rejected", False),
                  "format_detected": row.get("format_detected", False), "violation_type": row.get("violation_type")}
        if record["desk_rejected"]:
            record.update(score=0., y_cons=0., y_cont=0., prediction=0, neural_score_available=False)
        else:
            paper = load_encoded(row["cache_path"])
            from pdf_parsing.versioning import require_current_embedding
            require_current_embedding(paper)
            if paper.paper_id != row["paper_id"] or paper.venue != row["venue"]:
                raise ValueError("Evaluation cache identity mismatch.")
            if semantic_encoder_config(paper.metadata.get("encoder_config", {})) != expected_config:
                raise ValueError("Evaluation embeddings use different backbone settings.")
            if checkpoint["training"].get("phase") == "finetune" and model.config.use_agent_features:
                from dataset.dataset import require_agent_parse
                require_agent_parse(paper)
            batch = collate_papers([(paper, row["label"])], model.venues).to(device)
            out = model(batch)
            prediction, final = thresholds.decide(out)
            record.update(score=float(out.score[0]), y_cons=float(out.y_cons[0]), y_cont=float(out.y_cont[0]),
                          final_score=float(final[0]), prediction=int(prediction[0]), neural_score_available=True)
        predictions.append(record)
    return evaluate_records(predictions, thresholds), predictions
