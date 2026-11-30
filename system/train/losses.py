from dataclasses import dataclass
import torch
from torch.nn import functional as F

@dataclass
class LossConfig:
    verification: float = 1.0
    prototype: float = .1
    content: float = 1.0
    constraint: float = 1.0
    temperature: float = .1
    semantic_verification: bool = True
    negative_weight: float = 1.5
    hard_negative_multiplier: float = 2.0
    hard_negative_fraction: float = .2

    def __post_init__(self):
        import math
        if not all(math.isfinite(w) and w >= 1 for w in (self.negative_weight, self.hard_negative_multiplier)):
            raise ValueError("Negative example loss weights must be finite and at least 1.")
        if not 0 <= self.hard_negative_fraction <= 1:
            raise ValueError("Hard-negative fraction must be between 0 and 1.")
        if any(not math.isfinite(v) or v < 0 for v in (self.verification, self.prototype, self.content, self.constraint)) or self.temperature <= 0:
            raise ValueError("Invalid loss weights/temperature.")

def verification_loss(output, batch, semantic=True):
    teacher = batch.teacher_targets if semantic else torch.full_like(batch.teacher_targets, float("nan"))
    target = torch.where(batch.machine, batch.rule_targets, teacher)
    mask = torch.isfinite(target) & batch.constraint_mask
    
    per_constraint = F.binary_cross_entropy_with_logits(output.satisfaction_logits,
                                                       torch.nan_to_num(target), reduction="none")
    return (per_constraint * mask).sum(1).mean()

def training_loss(output, batch, config, prototype_loss, hard_negative_ids=frozenset()):
    if not torch.isin(batch.labels, torch.tensor([0., 1.], device=batch.labels.device)).all():
        raise ValueError("Training requires binary acceptance labels.")
    negative = batch.labels == 0
    weights = torch.ones_like(batch.labels).masked_fill(negative, config.negative_weight)
    if hard_negative_ids:
        hard = batch.labels.new_tensor([pid in hard_negative_ids for pid in batch.paper_ids], dtype=torch.bool)
        weights = weights.masked_fill(negative & hard, config.negative_weight * config.hard_negative_multiplier)
    values = {"prediction": F.binary_cross_entropy_with_logits(output.fusion_logits, batch.labels, weight=weights),
              "content": F.binary_cross_entropy_with_logits(output.content_logits, batch.labels),
              "constraint": F.binary_cross_entropy_with_logits(output.constraint_logits, batch.labels),
              "verification": verification_loss(output, batch, config.semantic_verification), "prototype": prototype_loss}
    total = values["prediction"] + sum(getattr(config, k)*values[k] for k in
                                       ("content", "constraint", "verification", "prototype"))
    return total, values
