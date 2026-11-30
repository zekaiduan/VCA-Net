
import torch

class TextEncoder:
    def __init__(self, model_name="allenai/scibert_scivocab_uncased", device="cpu", revision=None,
                 local_files_only=False, batch_size=16):
        from transformers import AutoTokenizer, AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_name, revision=revision, local_files_only=local_files_only).to(device).eval()
        self.model.requires_grad_(False)
        self.dimension, self.device, self.batch_size = self.model.config.hidden_size, device, batch_size
        self.window = self.model.config.max_position_embeddings - self.tokenizer.num_special_tokens_to_add()
        self.signature = {"name": model_name, "revision": revision, "commit": getattr(self.model.config, "_commit_hash", None)}

    @torch.inference_mode()
    def encode(self, texts, aggregate=False):
        windows, owners = [], []
        for i, text in enumerate(texts):
            ids = self.tokenizer.encode(str(text), add_special_tokens=False)
            if not ids:
                
                
                
                if not aggregate and str(text).strip():
                    continue
                raise ValueError("Empty text cannot be silently encoded.")
            for start in range(0, len(ids), self.window):
                windows.append(self.tokenizer.prepare_for_model(ids[start:start+self.window], return_attention_mask=True))
                owners.append(i)
        if not windows:
            return torch.empty(0, self.dimension), []
        outputs = []
        for start in range(0, len(windows), self.batch_size):
            batch = self.tokenizer.pad(windows[start:start+self.batch_size], padding=True, return_tensors="pt").to(self.device)
            outputs.append(self.model(**batch).last_hidden_state[:, 0].cpu())
        embeddings = torch.cat(outputs)
        if aggregate:
            indices = torch.tensor(owners)
            embeddings = torch.stack([embeddings[indices == i].mean(0) for i in range(len(texts))])
            owners = list(range(len(texts)))
        return embeddings, owners
