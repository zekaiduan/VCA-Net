
import torch
from torch import nn
from torch.nn import functional as F

class VenuePrototypes(nn.Module):
    def __init__(self, n_venues, dimension):
        super().__init__()
        if n_venues < 1:
            raise ValueError("At least one venue is required.")
        self.vectors = nn.Parameter(torch.zeros(n_venues, dimension))
        self.register_buffer("initialized", torch.zeros(n_venues, dtype=torch.bool))

    @torch.no_grad()
    def initialize(self, representations, venue_ids, labels):
        for venue in range(len(self.vectors)):
            accepted = representations[(venue_ids == venue) & (labels == 1)]
            if not len(accepted):
                raise ValueError(f"Venue {venue} has no accepted training papers for prototype initialization.")
            self.vectors[venue].copy_(accepted.mean(0))
            self.initialized[venue] = True

    def forward(self, ids):
        if not self.initialized[ids].all():
            raise RuntimeError("Initialize prototypes using accepted training papers before use.")
        return self.vectors[ids]

def prototype_infonce(prototypes, representations, venue_ids, labels, temperature=.1):
    pass




    if temperature <= 0:
        raise ValueError("InfoNCE temperature must be positive.")
    losses = []
    for venue in venue_ids.unique():
        member = venue_ids == venue
        positive, negative = member & (labels == 1), member & (labels == 0)
        if not positive.any() or not negative.any():
            continue
        p = F.normalize(prototypes[venue], dim=-1)
        pos = F.normalize(representations[positive], dim=-1) @ p / temperature
        neg = F.normalize(representations[negative], dim=-1) @ p / temperature
        losses.append((torch.logaddexp(pos, torch.logsumexp(neg, 0)) - pos).mean())
    return torch.stack(losses).mean() if losses else prototypes.sum() * 0
