import torch
from torch import nn
from contracts import ModelOutput
from encoders.modality_fusion import ModalityFusion
from .config import ModelConfig
from .cmca import CMCA
from .prototype import VenuePrototypes
from .vaca import VACA
from .gate_fusion import DualPathFusion

class VCANet(nn.Module):
    pass
    def __init__(self, config: ModelConfig, venues: list[str]):
        super().__init__()
        if not venues or len(set(venues)) != len(venues):
            raise ValueError("Venue names must be nonempty and unique.")
        self.config, self.venues = config, list(venues)
        self.fusion = ModalityFusion(config)
        self.prototypes = VenuePrototypes(len(venues), config.d_model)
        self.cmca = CMCA(config)
        self.vaca = VACA(config)
        self.predictor = DualPathFusion(config.d_model, config.constraint_head, config.fusion_mode)

    def forward(self, batch):
        h, x, xmask, f, c, modality_weights = self.fusion(batch)
        if self.config.use_agent_features:
            x, xmask = torch.cat((x, f), 1), torch.cat((xmask, batch.features_mask), 1)
        p = self.prototypes(batch.venue_ids)
        aligned, logits, attention = self.cmca(c, x, xmask, batch.constraint_mask)
        s = logits.sigmoid()
        sc, hc, weights, effective, override = self.vaca(c, aligned, s, p, batch)
        constraint_logit, cl, yp, fl, y, g = self.predictor(h, hc, p, sc)
        return ModelOutput(h, p, aligned, attention, logits, s, effective, override,
                           weights, sc, hc, constraint_logit.sigmoid(), cl, yp, fl, y, g,
                           modality_weights, constraint_logit)
