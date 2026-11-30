
import torch

class ImageEncoder:
    def __init__(self, model_name="google/vit-base-patch16-224-in21k", device="cpu", revision=None, local_files_only=False):
        from transformers import ViTModel, ViTImageProcessor
        self.processor = ViTImageProcessor.from_pretrained(model_name, revision=revision, local_files_only=local_files_only)
        self.model = ViTModel.from_pretrained(model_name, revision=revision, local_files_only=local_files_only).to(device).eval()
        self.model.requires_grad_(False)
        self.dimension, self.device = self.model.config.hidden_size, device
        self.signature = {"name": model_name, "revision": revision, "commit": getattr(self.model.config, "_commit_hash", None)}

    @torch.inference_mode()
    def encode(self, images):
        result = []
        for start in range(0, len(images), 8):
            batch = self.processor(images=images[start:start+8], return_tensors="pt").to(self.device)
            result.append(self.model(**batch).last_hidden_state[:, 0].cpu())
        return torch.cat(result) if result else torch.empty(0, self.dimension)
