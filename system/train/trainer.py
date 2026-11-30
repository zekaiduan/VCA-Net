
from dataclasses import dataclass, asdict, replace
from functools import partial
from pathlib import Path
import hashlib
import json
import math
import random
import torch
from torch.utils.data import DataLoader
from dataset.dataset import PaperDataset, collate_papers, load_encoded, audit_partitions
from model import VCANet, ModelConfig
from model.prototype import prototype_infonce
from contracts import Thresholds
from .losses import LossConfig, training_loss
from .stage1_prototype import initialize_and_refine, representation_bank
from .checkpoint import save_checkpoint, load_checkpoint
from .schedule import set_trainable, make_optimizer, EarlyStop

@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    prototype_steps: int = 20
    seed: int = 42
    device: str = "cpu"
    temporal_protocol: bool = True
    freeze_representation_epochs: int = 0
    representation_lr_multiplier: float = 1.0
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 1e-4

    def __post_init__(self):
        if self.freeze_representation_epochs < 0 or self.early_stopping_patience < 0:
            raise ValueError("Schedule epochs/patience must be nonnegative.")
        if not 0 < self.representation_lr_multiplier <= 1:
            raise ValueError("representation_lr_multiplier must be in (0, 1].")
        if not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0:
            raise ValueError("Invalid early stopping min_delta.")

def _identity(row, paper):
    pass
    return {**{k: row.get(k) for k in ("paper_id", "family_id", "venue", "label", "year")},
            "preprocessing_version": paper.metadata.get("preprocessing_version"),
            "prediction_policy_version":paper.metadata.get("prediction_policy_version"),
            "source_hashes": {k: v for k, v in paper.metadata.get("provenance", {}).items()
                              if k in {"manuscript_sha256", "cfp_sha256", "rule_specs_sha256"}},
            "constraints_sha256": hashlib.sha256(json.dumps(paper.metadata.get("constraints", []),
                sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
            "hard_gate_enabled": row.get("hard_gate_enabled", True)}


def _check_parent(rows, parent, train):
    if parent["training"].get("phase") != "basic":
        raise ValueError("Fine-tuning requires a basic-stage checkpoint.")
    old = parent["training"]
    identities = {r["paper_id"]: r for r in old["train_records"]}
    selected = {r["paper_id"]: r for r in train.rows}
    for paper, _ in train:
        row = selected[paper.paper_id]
        if identities.get(paper.paper_id) != _identity(row, paper):
            raise ValueError(f"Fine-tuning paper {paper.paper_id} must match a basic-training paper, label, and source.")
    seen_ids, seen_families = set(old["train_ids"]), set(old["train_families"])
    for row in rows:
        if row["split"] in {"validation", "test"} and (row["paper_id"] in seen_ids or row["family_id"] in seen_families):
            raise ValueError("Held-out papers overlap the complete basic-training set.")


def fit(rows, checkpoint_path, model_config=None, train_config=None, loss_config=None,
        *, phase="single", init_checkpoint=None):
    from evaluation.metrics import calibrate_thresholds
    tc, lc = train_config or TrainConfig(), loss_config or LossConfig()
    if phase not in {"single", "basic", "finetune"}:
        raise ValueError("Unknown training phase.")
    if (phase == "finetune") != (init_checkpoint is not None):
        raise ValueError("Only fine-tuning requires --init-checkpoint.")
    if init_checkpoint and Path(init_checkpoint).resolve() == Path(checkpoint_path).resolve():
        raise ValueError("Save fine-tuning to a new checkpoint; preserve the basic checkpoint.")
    if phase == "basic":
        lc = replace(lc, semantic_verification=False)
    if tc.epochs < 1 or tc.batch_size < 1 or tc.learning_rate <= 0 or tc.prototype_steps < 0:
        raise ValueError("Invalid training hyperparameters.")
    random.seed(tc.seed); torch.manual_seed(tc.seed)
    audit_partitions(rows, tc.temporal_protocol)
    policies = {r.get("hard_gate_enabled", True) for r in rows}
    if len(policies) != 1:
        raise ValueError("Training and validation must share a hard-gate policy.")
    feature_mode = "masked" if phase == "basic" else "required" if phase == "finetune" else "original"
    train = PaperDataset(rows, "train", feature_mode)
    val = None if phase == "basic" else PaperDataset(rows, "validation", feature_mode)
    train_families = {r["family_id"] for r in rows if r["split"] == "train"}
    if val is not None and train_families.intersection(r["family_id"] for r in val.rows):
        raise ValueError("Training and validation manuscript families overlap.")
    venues = sorted({r["venue"] for r in train.rows})
    for venue in venues:
        if {r["label"] for r in train.rows if r["venue"] == venue} != {0, 1}:
            raise ValueError(f"Training venue {venue} needs accepted and rejected papers for InfoNCE.")
    sample, _ = train[0]
    cfg = model_config or ModelConfig(text_dim=sample.text.shape[1], image_dim=sample.figures.shape[1], table_dim=sample.tables.shape[1])
    parent = None
    if phase == "finetune":
        model, _, parent = load_checkpoint(init_checkpoint, tc.device)
        if model.config.constraint_head == "legacy" and cfg.constraint_head != "legacy":
            raise ValueError("Train a new basic checkpoint for the learned constraint head before fine-tuning.")
        _check_parent(rows, parent, train)
        if parent["training"].get("hard_gate_enabled", True) not in policies:
            raise ValueError("Fine-tuning must preserve the basic hard-gate policy.")
        if model_config is not None and asdict(model_config) != asdict(model.config):
            raise ValueError("Fine-tuning must preserve the basic model architecture/configuration.")
        if venues != model.venues:
            raise ValueError("Fine-tuning must cover the same venues as basic training.")
        cfg = model.config
    else:
        model = VCANet(cfg, venues).to(tc.device)
    
    model.fusion.feature_projection.requires_grad_(phase != "basic")
    collator = partial(collate_papers, venues=venues)
    generator = torch.Generator().manual_seed(tc.seed)
    loader = DataLoader(train, batch_size=tc.batch_size, shuffle=True, collate_fn=collator, generator=generator)
    bank_loader = DataLoader(train, batch_size=tc.batch_size, collate_fn=collator)
    val_loader = DataLoader(val, batch_size=tc.batch_size, collate_fn=collator) if val is not None else None
    
    semantic_count = teacher_count = feature_count = 0
    signatures, identities = [], []
    train_rows = {r["paper_id"]: r for r in train.rows}
    from evaluation.runner import semantic_encoder_config
    print(f"phase={phase} stage=cache_validation train_papers={len(train)} validation_papers={len(val) if val is not None else 0}", flush=True)
    for paper, _ in train:
        semantic_count += int((~paper.machine).sum())
        teacher_count += int((~paper.machine & torch.isfinite(paper.teacher_targets)).sum())
        feature_count += len(paper.features)
        signatures.append(paper.metadata.get("encoder_config", {}))
        identities.append(_identity(train_rows[paper.paper_id], paper))
    if any(semantic_encoder_config(s) != semantic_encoder_config(signatures[0]) for s in signatures):
        raise ValueError("Training caches were built with different encoder configurations.")
    versions={r["preprocessing_version"] for r in identities}
    prediction_versions={r["prediction_policy_version"] for r in identities}
    if len(prediction_versions)!=1:
        raise ValueError("Training caches use different prediction feature policies.")
    if len(versions)!=1:
        raise ValueError("Training caches use different preprocessing versions.")
    if lc.verification and lc.semantic_verification and semantic_count and not teacher_count:
        raise ValueError("Full VCA-Net training needs training-only semantic teacher targets; prepare with --teacher.")
    if phase == "finetune" and not feature_count:
        raise ValueError("Fine-tuning needs actual Agent features in at least one training paper.")
    if parent and semantic_encoder_config(parent["training"]["encoder_config"]) != semantic_encoder_config(signatures[0]):
        raise ValueError("Fine-tuning encoder settings differ from basic training.")
    for paper, _ in (val if val is not None else []):
        if paper.metadata.get("prediction_policy_version") not in prediction_versions:
            raise ValueError("Validation prediction feature policy differs from training.")
        if paper.metadata.get("preprocessing_version") not in versions:
            raise ValueError("Validation preprocessing differs from training.")
        if semantic_encoder_config(paper.metadata.get("encoder_config", {})) != semantic_encoder_config(signatures[0]):
            raise ValueError("Validation encoder settings differ from training.")
    
    print(f"phase={phase} stage=prototype_initialization inherited={bool(parent)}", flush=True)
    initial = [] if parent else initialize_and_refine(model, bank_loader, tc.device, tc.prototype_steps, temperature=lc.temperature)
    optimizer = make_optimizer(model, phase, tc)
    early_stop = EarlyStop(tc.early_stopping_patience, tc.early_stopping_min_delta)
    lineage = {
        "preprocessing_version": identities[0]["preprocessing_version"],
        "prediction_policy_version":identities[0]["prediction_policy_version"],
        "phase": phase, "feature_mode": feature_mode,
        "train_ids": [r["paper_id"] for r in rows if r["split"] == "train"],
        "train_families": sorted(train_families), "train_records": identities,
        "validation_ids": [r["paper_id"] for r in rows if r["split"] == "validation"] if val is not None else [],
        "validation_families": sorted({r["family_id"] for r in rows if r["split"] == "validation"}) if val is not None else [],
    }
    if parent:
        lineage.update(train_ids=parent["training"]["train_ids"], train_families=parent["training"]["train_families"],
                       train_records=parent["training"]["train_records"],
                       finetune_ids=[r["paper_id"] for r in train.rows],
                       basic_training=parent["training"], init_checkpoint=str(Path(init_checkpoint).resolve()),
                       optimizer_initialization="new AdamW; model and prototypes inherited")
    best, history = float("inf"), []
    previous_negative_scores = {}
    for epoch in range(tc.epochs):
        frozen = set_trainable(model, phase, epoch, tc)
        
        
        count_hard = math.ceil(lc.hard_negative_fraction * len(previous_negative_scores))
        hard_ids = frozenset(sorted(previous_negative_scores,
                                    key=lambda pid: (-previous_negative_scores[pid], pid))[:count_hard])
        previous_negative_scores = {}
        print(f"phase={phase} epoch={epoch+1}/{tc.epochs} stage=representation_bank", flush=True)
        bank, ids, labels = representation_bank(model, bank_loader, tc.device)
        model.train()
        total, count = 0., 0
        for batch_index,batch in enumerate(loader,1):
            batch = batch.to(tc.device)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            ploss = prototype_infonce(model.prototypes.vectors, bank, ids, labels, lc.temperature)
            loss, components = training_loss(out, batch, lc, ploss, hard_ids)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            if lc.hard_negative_fraction and lc.hard_negative_multiplier > 1:
                for pid, score in zip(batch.paper_ids, out.score.detach().cpu().tolist()):
                    if train_rows[pid]["label"] == 0:
                        previous_negative_scores[pid] = score
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach())*len(batch.paper_ids); count += len(batch.paper_ids)
            if batch_index % 50 == 0 or batch_index == len(loader):
                print(f"phase={phase} epoch={epoch+1}/{tc.epochs} batch={batch_index}/{len(loader)} train_loss={total/count:.6f}", flush=True)
        vloss = None
        if val_loader is not None:
            predictions = predict_loader(model, val_loader, tc.device)
            logits = torch.tensor([p["score"] for p in predictions]).clamp(1e-7, 1-1e-7)
            vloss = float(torch.nn.functional.binary_cross_entropy(logits, torch.tensor([p["label"] for p in predictions], dtype=torch.float32)))
        history.append({"epoch": epoch+1, "train_loss": total/count, "validation_bce": vloss,
                        "representation_frozen": frozen,
                        "learning_rates": {g['name']: g['lr'] for g in optimizer.param_groups},
                        "hard_negative_ids": sorted(hard_ids)})
        print(f"phase={phase} epoch={epoch+1} train_loss={total/count:.6f} validation_bce={vloss}", flush=True)
        
        if phase == "basic" or vloss < best:
            best = vloss
            save_checkpoint(checkpoint_path, model, Thresholds(), {
                **lineage,
                "config": asdict(tc), "loss_config": asdict(lc), "history": history.copy(),
                "prototype_initialization": "inherited basic checkpoint" if parent else "accepted training mean",
                "prototype_warmup_losses": initial, "encoder_config": signatures[0],
                "feature_count": feature_count,
                "hard_gate_enabled": rows[0].get("hard_gate_enabled", True),
                "teacher_coverage": {"available": teacher_count, "semantic_constraints": semantic_count},
                "calibrated": False}, optimizer)
        if vloss is not None and early_stop.update(vloss):
            print(f"phase={phase} early_stop epoch={epoch+1} monitor=validation_bce", flush=True)
            break
    model, _, checkpoint = load_checkpoint(checkpoint_path, tc.device)
    if phase == "basic":
        model.fusion.feature_projection.requires_grad_(False)
        return model, Thresholds(), checkpoint["training"]
    predictions = predict_loader(model, val_loader, tc.device)
    
    
    
    predictions += [{"paper_id": r["paper_id"], "label": r["label"], "desk_rejected": True,
                     "score": 0., "y_cons": 0., "y_cont": 0., "neural_score_available": False}
                    for r in rows if r["split"] == "validation" and r.get("desk_rejected", False)]
    thresholds, calibration = calibrate_thresholds(predictions, split="validation")
    checkpoint["training"].update({"calibrated": True, "calibration": calibration, "full_history": history})
    save_checkpoint(checkpoint_path, model, thresholds, checkpoint["training"])
    return model, thresholds, checkpoint["training"]

@torch.inference_mode()
def predict_loader(model, loader, device="cpu"):
    model.eval()
    records = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        for i, paper_id in enumerate(batch.paper_ids):
            records.append({"paper_id": paper_id, "label": int(batch.labels[i]), "score": float(out.score[i]),
                            "y_cons": float(out.y_cons[i]), "y_cont": float(out.y_cont[i])})
    return records
