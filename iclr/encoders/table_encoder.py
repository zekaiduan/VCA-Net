
import torch
import re

class TableEncoder:
    def __init__(self, model_name="google/tapas-base", device="cpu", revision=None, local_files_only=False):
        from transformers import TapasTokenizer, TapasModel
        self.tokenizer = TapasTokenizer.from_pretrained(model_name, revision=revision, local_files_only=local_files_only)
        self.model = TapasModel.from_pretrained(model_name, revision=revision, local_files_only=local_files_only).to(device).eval()
        self.model.requires_grad_(False)
        self.dimension, self.device = self.model.config.hidden_size, device
        self.signature = {"name": model_name, "revision": revision, "commit": getattr(self.model.config, "_commit_hash", None)}

    @torch.inference_mode()
    def encode(self, tables):
        import pandas as pd
        outputs, owners = [], []
        self.last_chunks = []
        limit = self.model.config.max_position_embeddings
        def tokenize(frame):
            try:
                return self.tokenizer(table=frame, queries="Describe the reported table.",
                                      truncation=False, return_tensors="pt")
            except ValueError as exc:
                if "too many columns" in str(exc).lower():
                    return None
                raise
        def fits(batch):
            if batch is None or batch["input_ids"].shape[1] > limit:
                return False
            return all(int(batch["token_type_ids"][..., j].max()) < width
                       for j, width in enumerate(self.model.config.type_vocab_sizes))
        def emit(batch, owner, row, column, shape, char_range=None):
            outputs.append(self.model(**batch.to(self.device)).last_hidden_state[:, 0].cpu())
            owners.append(owner)
            self.last_chunks.append({"table_index": owner, "row_start": row, "row_end": row+shape[0],
                                     "column_start": column, "column_end": column+shape[1],
                                     "cell_char_range": list(char_range) if char_range else None})
        def overflow(frame, owner, row, column, char_range=None):
            batch = tokenize(frame)
            if fits(batch):
                emit(batch, owner, row, column, frame.shape, char_range)
                return
            nr, nc = frame.shape
            if nr > 1:
                cut = nr//2
                overflow(frame.iloc[:cut].reset_index(drop=True), owner, row, column)
                overflow(frame.iloc[cut:].reset_index(drop=True), owner, row+cut, column)
            elif nc > 1:
                cut = nc//2
                overflow(frame.iloc[:, :cut], owner, row, column)
                overflow(frame.iloc[:, cut:], owner, row, column+cut)
            else:
                text = str(frame.iat[0, 0])
                if len(text) < 2:
                    raise ValueError("TAPAS context cannot fit even one cell token and its header/query.")
                breaks = [m.end() for m in re.finditer(r"\s+", text) if m.end() < len(text)]
                cut = min(breaks, key=lambda n: abs(n-len(text)//2)) if breaks else len(text)//2
                offset = char_range[0] if char_range else 0
                for begin,end in ((0,cut),(cut,len(text))):
                    piece = frame.copy(); piece.iat[0, 0] = text[begin:end]
                    overflow(piece, owner, row, column, (offset+begin, offset+end))
        for i, rows in enumerate(tables):
            if not rows or not any(rows):
                raise ValueError("Empty table: inspect extraction before encoding.")
            width = max(map(len, rows))
            
            frame = pd.DataFrame([["" if c is None else str(c) for c in row]+[""]*(width-len(row)) for row in rows],
                                 columns=[f"column {j+1}" for j in range(width)], dtype=object)
            start = 0
            while start < len(frame):
                end = min(len(frame), start+32)
                while True:
                    part = frame.iloc[start:end].reset_index(drop=True)
                    batch = tokenize(part)
                    if fits(batch):
                        emit(batch, i, start, 0, part.shape)
                        break
                    if end-start == 1:
                        overflow(part, i, start, 0)
                        break
                    end = start + max(1, (end-start)//2)
                start = end
        return (torch.cat(outputs) if outputs else torch.empty(0, self.dimension)), owners
