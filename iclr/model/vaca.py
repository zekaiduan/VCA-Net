import math
import torch
from torch import nn

class VACA(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.project_prototype = nn.Linear(config.d_model, config.d_model, bias=False)
        self.adaptive = config.use_venue_weights
        self.override = config.use_rule_override

    def forward(self, constraints, aligned, satisfaction, prototype, batch):
        override = batch.machine & torch.isfinite(batch.rule_targets) & batch.constraint_mask
        if not self.override:
            override = torch.zeros_like(override)
        effective = torch.where(override, torch.nan_to_num(batch.rule_targets), satisfaction)
        if self.adaptive:
            logits = (constraints * self.project_prototype(prototype)[:, None]).sum(-1) / math.sqrt(constraints.shape[-1])
        else:
            logits = torch.zeros_like(satisfaction)
        weights = logits.masked_fill(~batch.constraint_mask, -torch.inf).softmax(-1)
        scores = weights * effective
        return scores.sum(-1), (scores.unsqueeze(-1)*aligned).sum(1), weights, effective, override
