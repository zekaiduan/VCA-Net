
import torch
from contracts import Thresholds
from dataset.dataset import PaperDataset, collate_papers
from model import VCANet
from .checkpoint import load_checkpoint, save_checkpoint

@torch.no_grad()
def adapt_prototypes(checkpoint_path, rows, out_path, device="cpu"):
    model, thresholds, payload = load_checkpoint(checkpoint_path, device)
    from pdf_parsing.versioning import require_current_checkpoint
    require_current_checkpoint(payload)
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Prototype adaptation requires a separate train/support manifest only.")
    support = PaperDataset(rows, "train")
    new_names = sorted({r["venue"] for r in support.rows} - set(model.venues))
    if not new_names:
        raise ValueError("Support manifest must contain a new target venue.")
    from evaluation.runner import semantic_encoder_config
    reference = semantic_encoder_config(payload["training"].get("encoder_config", {}))
    for paper, _ in support:
        if semantic_encoder_config(paper.metadata.get("encoder_config", {})) != reference:
            raise ValueError("Support embeddings use different backbone settings.")
    venues = model.venues + new_names
    extended = VCANet(model.config, venues).to(device)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("prototypes.")}
    extended.load_state_dict(state, strict=False)
    extended.prototypes.vectors[:len(model.venues)].copy_(model.prototypes.vectors)
    extended.prototypes.initialized[:len(model.venues)] = True
    for name in new_names:
        accepted = []
        for paper, label in support:
            if paper.venue == name and label == 1:
                batch = collate_papers([(paper, label)], venues).to(device)
                accepted.append(extended.fusion(batch)[0][0])
        if not accepted:
            raise ValueError(f"No accepted support papers for {name}.")
        index = venues.index(name)
        extended.prototypes.vectors[index].copy_(torch.stack(accepted).mean(0))
        extended.prototypes.initialized[index] = True
    training = payload["training"]
    training.update(support_ids=sorted(set(training.get("support_ids", [])) | {r["paper_id"] for r in rows}),
                    support_families=sorted(set(training.get("support_families", [])) | {r["family_id"] for r in rows}),
                    adaptation="accepted labeled support mean; heads and thresholds frozen")
    save_checkpoint(out_path, extended, thresholds, training)
