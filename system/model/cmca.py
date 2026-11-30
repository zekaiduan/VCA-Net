import torch
from torch import nn
from encoders.modality_fusion import masked_mean

class CMCA(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.enabled = config.use_cross_attention
        self.heads = config.heads
        self.attention = nn.MultiheadAttention(d, config.heads, dropout=config.dropout, batch_first=True)
        self.satisfaction = nn.Sequential(nn.Linear(3*d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, constraints, content, content_mask, constraint_mask):
        if self.enabled:
            aligned, attention = self.attention(constraints, content, content,
                key_padding_mask=~content_mask, need_weights=True, average_attn_weights=False)
        else:
            aligned = masked_mean(content, content_mask).unsqueeze(1).expand_as(constraints)
            
            attention = content_mask.to(content.dtype) / content_mask.sum(1, keepdim=True)
            attention = attention[:, None, None, :].expand(-1, self.heads, constraints.shape[1], -1)
        aligned = aligned * constraint_mask.unsqueeze(-1)
        attention = attention * constraint_mask[:, None, :, None]
        interaction = torch.cat((constraints, aligned, constraints * aligned), -1)
        logits = self.satisfaction(interaction).squeeze(-1)
        return aligned, logits, attention
