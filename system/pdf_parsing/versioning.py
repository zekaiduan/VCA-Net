
from pathlib import Path
from .page_artifacts import PREPROCESSING_VERSION
from prediction.policy import POLICY_VERSION


def expected_preprocessing(path):
    return PREPROCESSING_VERSION if Path(path).suffix.lower() in {".pdf", ".json"} else "plain-text-v1"


def require_current_provenance(provenance, path):
    expected = expected_preprocessing(path)
    if provenance.get("preprocessing_version") != expected:
        raise ValueError("Legacy or incompatible preprocessing cache; use a new output directory and rebuild from source.")
    if provenance.get("prediction_policy_version")!=POLICY_VERSION:
        raise ValueError("Legacy prediction feature policy; rebuild features in a new output directory.")


def require_current_embedding(paper):
    provenance = paper.metadata.get("provenance",{})
    
    if provenance.get("manuscript_sha256"):
        if provenance.get("prediction_policy_version")!=POLICY_VERSION or paper.metadata.get("prediction_policy_version")!=POLICY_VERSION:
            raise ValueError("Legacy prediction feature policy in embeddings; rebuild before training/evaluation.")
        version = provenance.get("preprocessing_version")
        if version not in {PREPROCESSING_VERSION, "plain-text-v1"}:
            raise ValueError("Legacy layout embeddings cannot be used for training/evaluation; rebuild in a new output directory.")
        if paper.metadata.get("preprocessing_version") != version:
            raise ValueError("Embedding and provenance preprocessing versions disagree.")


def require_current_checkpoint(checkpoint):
    training=checkpoint.get("training",{})
    sourced=any(r.get("source_hashes",{}).get("manuscript_sha256") for r in training.get("train_records",[]))
    if sourced and training.get("prediction_policy_version")!=POLICY_VERSION:
        raise ValueError("Legacy checkpoint prediction policy; rebuild scientific-only features and retrain.")
