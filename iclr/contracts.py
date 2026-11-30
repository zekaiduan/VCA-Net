
from dataclasses import dataclass, field
from typing import Any
import torch

SCHEMA_VERSION = 1

@dataclass
class RuleResult:
    constraint_id: str
    status: str  
    reason: str
    observed: Any = None
    expected: Any = None
    evidence: list[dict] = field(default_factory=list)
    blocking: bool = False

    @property
    def target(self):
        return {"pass": 1.0, "fail": 0.0}.get(self.status)

@dataclass
class GateResult:
    checks: list[RuleResult]

    @property
    def rejected(self):
        return any(x.blocking and x.status == "fail" for x in self.checks)

    @property
    def needs_review(self):
        return any(x.status == "unknown" for x in self.checks)

@dataclass
class EncodedPaper:
    pass
    paper_id: str
    venue: str
    text: torch.Tensor
    figures: torch.Tensor
    tables: torch.Tensor
    features: torch.Tensor
    constraints: torch.Tensor
    machine: torch.Tensor
    rule_targets: torch.Tensor  
    teacher_targets: torch.Tensor
    metadata: dict = field(default_factory=dict)

    def validate(self):
        m = len(self.constraints)
        if not self.paper_id or not self.venue or not m or not len(self.text):
            raise ValueError("Paper, venue, text, and CFP constraints are required.")
        for name in ("text", "figures", "tables", "features", "constraints"):
            x = getattr(self, name)
            if x.ndim != 2 or x.shape[1] <= 0 or not torch.isfinite(x).all():
                raise ValueError(f"Invalid {name} embedding matrix.")
        if self.text.shape[1] != self.constraints.shape[1] or self.features.shape[1] != self.text.shape[1]:
            raise ValueError("Text, features, and constraints must share SciBERT dimensions.")
        for name in ("machine", "rule_targets", "teacher_targets"):
            if getattr(self, name).shape != (m,):
                raise ValueError(f"{name} must align exactly with constraint order.")
        if self.machine.dtype != torch.bool:
            raise ValueError("machine must be a boolean mask.")
        for name, values in (("rule_targets", (0., 1.)), ("teacher_targets", (0., .5, 1.))):
            x = getattr(self, name)
            if not (torch.isnan(x) | torch.isin(x, torch.tensor(values, device=x.device))).all():
                raise ValueError(f"Invalid {name} values.")
        return self

@dataclass
class ModelBatch:
    text: torch.Tensor
    figures: torch.Tensor
    tables: torch.Tensor
    features: torch.Tensor
    constraints: torch.Tensor
    text_mask: torch.Tensor
    figures_mask: torch.Tensor
    tables_mask: torch.Tensor
    features_mask: torch.Tensor
    constraint_mask: torch.Tensor
    machine: torch.Tensor
    rule_targets: torch.Tensor
    teacher_targets: torch.Tensor
    venue_ids: torch.Tensor
    labels: torch.Tensor
    paper_ids: list[str]
    metadata: list[dict]

    def to(self, device):
        from dataclasses import fields, replace
        return replace(self, **{f.name: getattr(self, f.name).to(device)
                               for f in fields(self) if isinstance(getattr(self, f.name), torch.Tensor)})

@dataclass
class ModelOutput:
    h_manu: torch.Tensor
    prototype: torch.Tensor
    alignment: torch.Tensor
    attention: torch.Tensor  
    satisfaction_logits: torch.Tensor
    satisfaction: torch.Tensor
    effective_satisfaction: torch.Tensor
    rule_override: torch.Tensor
    weights: torch.Tensor
    s_cons: torch.Tensor
    h_cons: torch.Tensor
    y_cons: torch.Tensor
    content_logits: torch.Tensor
    y_cont: torch.Tensor
    fusion_logits: torch.Tensor
    score: torch.Tensor
    fusion_gate: torch.Tensor
    modality_weights: torch.Tensor
    constraint_logits: torch.Tensor

@dataclass(frozen=True)
class Thresholds:
    constraint: float = .5
    content: float = .5
    fusion: float = .5
    epsilon: float = 0.0

    def __post_init__(self):
        import math
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in
               (self.constraint, self.content, self.fusion, self.epsilon)):
            raise ValueError("Thresholds and epsilon must be finite values in [0,1].")

    def decide(self, output):
        accepted = ((output.y_cons >= self.constraint) & (output.y_cont >= self.content)
                    & (output.score >= self.fusion))
        return accepted, torch.where(accepted, output.score, self.epsilon)
