
import torch
from torch import nn

def masked_mean(x, mask):
    return (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)

class AttentionPool(nn.Module):
    pass
    def __init__(self, dimension):
        super().__init__()
        self.scorer = nn.Linear(dimension, 1, bias=False)
        nn.init.zeros_(self.scorer.weight)

    def forward(self, x, mask):
        if x.shape[1] == 0:
            return x.sum(1)
        logits = self.scorer(x).squeeze(-1).masked_fill(~mask, -torch.inf)
        
        logits = torch.where(mask.any(1, keepdim=True), logits, torch.zeros_like(logits))
        weights = logits.softmax(1) * mask
        return (weights.unsqueeze(-1) * x).sum(1)

class ModalityFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.projections = nn.ModuleList([nn.Linear(n, d) for n in
                                         (config.text_dim, config.image_dim, config.table_dim)])
        self.modality_logits = nn.Parameter(torch.zeros(3))
        self.feature_projection = nn.Linear(config.text_dim, d)
        self.constraint_projection = nn.Linear(config.text_dim, d)
        self.pools = (nn.ModuleList([AttentionPool(d) for _ in range(3)])
                      if config.content_pooling == "attention" else None)
        self.agent_pool = AttentionPool(d) if config.content_agent_features else None
        self.agent_adapter = nn.Linear(d, d, bias=False) if config.content_agent_features else None
        if self.agent_adapter is not None:
            
            nn.init.zeros_(self.agent_adapter.weight)

    def encode_manuscript(self, batch):
        masks = (batch.text_mask, batch.figures_mask, batch.tables_mask)
        tokens = [proj(x) for proj, x in zip(self.projections, (batch.text, batch.figures, batch.tables))]
        present = torch.stack([m.any(1) for m in masks], 1)
        if not present.any(1).all():
            raise ValueError("At least one manuscript modality is required.")
        weights = self.modality_logits.expand(len(batch.paper_ids), -1).masked_fill(~present, -torch.inf).softmax(1)
        pooled = torch.stack([(self.pools[i](x, m) if self.pools is not None else masked_mean(x, m))
                              for i, (x, m) in enumerate(zip(tokens, masks))], 1)
        h = (weights.unsqueeze(-1) * pooled).sum(1)
        features = self.feature_projection(batch.features)
        if self.agent_pool is not None:
            h = h + self.agent_adapter(self.agent_pool(features, batch.features_mask))
        return h, tokens, masks, features, weights

    def forward(self, batch):
        h, tokens, masks, features, weights = self.encode_manuscript(batch)
        return (h, torch.cat(tokens, 1), torch.cat(masks, 1),
                features, self.constraint_projection(batch.constraints), weights)
