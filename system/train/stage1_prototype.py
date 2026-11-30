import torch
from model.prototype import prototype_infonce

@torch.no_grad()
def representation_bank(model, loader, device):
    model.eval()
    hs, venues, labels = [], [], []
    for batch in loader:
        batch = batch.to(device)
        hs.append(model.fusion(batch)[0])
        venues.append(batch.venue_ids)
        labels.append(batch.labels)
    return torch.cat(hs), torch.cat(venues), torch.cat(labels)

def initialize_and_refine(model, loader, device, steps=20, learning_rate=1e-3, temperature=.1):
    bank, ids, labels = representation_bank(model, loader, device)
    model.prototypes.initialize(bank, ids, labels)
    optimizer = torch.optim.Adam([model.prototypes.vectors], lr=learning_rate)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = prototype_infonce(model.prototypes.vectors, bank, ids, labels, temperature)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history
