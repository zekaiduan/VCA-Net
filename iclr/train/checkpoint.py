from dataclasses import asdict
from pathlib import Path
import os
import tempfile
import torch
from model import VCANet, ModelConfig
from contracts import Thresholds, SCHEMA_VERSION

def save_checkpoint(path, model, thresholds, training, optimizer=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema_version": SCHEMA_VERSION, "model_config": asdict(model.config), "venues": model.venues,
            "state_dict": model.state_dict(), "thresholds": asdict(thresholds), "training": training}
    if optimizer is not None:
        data["optimizer"] = optimizer.state_dict()
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema.")
    
    model_config = {"constraint_head": "legacy", **data["model_config"]}
    historical_loss = data["training"].get("loss_config")
    if historical_loss is not None:
        historical_loss.setdefault("negative_weight", 1.)
        historical_loss.setdefault("hard_negative_multiplier", 1.)
        historical_loss.setdefault("hard_negative_fraction", 0.)
    model = VCANet(ModelConfig(**model_config), data["venues"]).to(device)
    model.load_state_dict(data["state_dict"])
    
    model.prediction_policy_version = data["training"].get("prediction_policy_version")
    model.eval()
    return model, Thresholds(**data["thresholds"]), data
