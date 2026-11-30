import torch
from torch import nn

class DualPathFusion(nn.Module):
    def __init__(self, dimension, constraint_head="learned", fusion_mode="gated"):
        super().__init__()
        if fusion_mode not in {"gated", "normalized", "residual"}:
            raise ValueError("Unknown fusion mode.")
        self.fusion_mode = fusion_mode
        self.content = nn.Sequential(nn.Linear(2*dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1))
        self.gate = nn.Linear(3*dimension, dimension)
        self.classifier = nn.Sequential(nn.Linear(dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1))
        self.constraint_classifier = (nn.Linear(2*dimension + 1, 1)
                                      if constraint_head == "learned" else None)
        if fusion_mode != "gated":
            self.content_norm = nn.LayerNorm(dimension)
            self.constraint_norm = nn.LayerNorm(dimension)
        if fusion_mode == "residual":
            self.prototype_norm = nn.LayerNorm(dimension)
            self.correction = nn.Sequential(nn.Linear(3*dimension + 1, dimension),
                                            nn.ReLU(), nn.Linear(dimension, 1))
            
            
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)

    def forward(self, h_manu, h_cons, prototype, s_cons):
        cont = self.content(torch.cat((h_manu, prototype), -1)).squeeze(-1)
        hm, hc = h_manu, h_cons
        if self.fusion_mode != "gated":
            hm, hc = self.content_norm(hm), self.constraint_norm(hc)
        if self.fusion_mode == "residual":
            correction_input = torch.cat((hm, hc, self.prototype_norm(prototype), s_cons.unsqueeze(-1)), -1)
            logit = cont + self.correction(correction_input).squeeze(-1)
            gate = torch.zeros_like(hm)  
        else:
            gate = self.gate(torch.cat((hm, hc, prototype), -1)).sigmoid()
            fused = gate * hc + (1-gate) * hm
            logit = self.classifier(fused).squeeze(-1)
        constraint_logit = s_cons
        if self.constraint_classifier is not None:
            evidence = torch.cat((h_cons, prototype, s_cons.unsqueeze(-1)), -1)
            constraint_logit = self.constraint_classifier(evidence).squeeze(-1)
        return constraint_logit, cont, cont.sigmoid(), logit, logit.sigmoid(), gate
