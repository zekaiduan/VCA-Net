
from dataclasses import asdict, fields, replace
from pathlib import Path
import json
import os
import tempfile
import torch
from torch.utils.data import Dataset
from contracts import EncodedPaper, ModelBatch, SCHEMA_VERSION

def save_encoded(record, path):
    record.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": SCHEMA_VERSION, "record": asdict(record)}
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def load_encoded(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported embedding cache schema.")
    return EncodedPaper(**payload["record"]).validate()

def read_manifest(path):
    path = Path(path).resolve()
    text = path.read_text(encoding="utf-8-sig")
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must contain records.")
    seen, family_splits = set(), {}
    for row in rows:
        for name in ("paper_id", "family_id", "venue", "split"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(f"Manifest requires {name}.")
        if row["paper_id"] in seen:
            raise ValueError("Duplicate paper_id in manifest.")
        seen.add(row["paper_id"])
        if row["split"] not in {"train", "validation", "test", "inference"}:
            raise ValueError("Unknown split.")
        if row["split"] != "inference" and (type(row.get("label")) is not int or row["label"] not in (0, 1)):
            raise ValueError("Supervised split labels must be integer 0/1.")
        previous = family_splits.setdefault(row["family_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("Source paper and its derivatives must stay in one split.")
        for name in ("cache_path", "manuscript_path", "cfp_path", "cfp_cache", "manuscript_cache", "rule_specs", "gate_path", "sanitization_audit"):
            if row.get(name):
                row[name] = str((path.parent / row[name]).resolve())
    return rows

def audit_partitions(rows, temporal=False):
    pass
    seen, families = set(), {}
    for row in rows:
        if row["paper_id"] in seen:
            raise ValueError("Duplicate paper_id in manifest.")
        seen.add(row["paper_id"])
        if families.setdefault(row["family_id"], row["split"]) != row["split"]:
            raise ValueError("Manuscript families overlap partitions.")
    if temporal:
        for row in rows:
            if row["split"] == "train" and row.get("year") not in (2023, 2024):
                raise ValueError("Temporal protocol: training uses 2023–2024 only.")
            if row["split"] == "validation" and row.get("year") not in (2023, 2024):
                raise ValueError("Validation must be held out from 2023–2024 training years.")
            if row["split"] == "test" and row.get("year") != 2025:
                raise ValueError("Temporal protocol: final ICLR test is 2025.")

def require_agent_parse(paper):
    pass
    mode = paper.metadata.get("manuscript_mode")
    if mode == "basic" or (mode != "agent" and not len(paper.features)):
        raise ValueError(f"Paper {paper.paper_id} needs Agent preparation for fine-tuning/evaluation.")


class PaperDataset(Dataset):
    def __init__(self, rows, split=None, feature_mode="original"):
        if feature_mode not in {"original", "masked", "required"}:
            raise ValueError("Unknown feature mode.")
        self.feature_mode = feature_mode
        self.rows = [r for r in rows if (split is None or r["split"] == split) and not r.get("desk_rejected", False)]
        if not self.rows:
            raise ValueError("No eligible encoded papers in this split.")
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        paper = load_encoded(row["cache_path"])
        from pdf_parsing.versioning import require_current_embedding
        require_current_embedding(paper)
        if paper.paper_id != row["paper_id"] or paper.venue != row["venue"]:
            raise ValueError("Cache identity differs from manifest.")
        if row["split"] != "train":
            paper.teacher_targets = torch.full_like(paper.teacher_targets, float("nan"))
        if self.feature_mode == "required":
            require_agent_parse(paper)
        elif self.feature_mode == "masked":
            paper = replace(paper, features=paper.features[:0],
                            teacher_targets=torch.full_like(paper.teacher_targets, float("nan")))
        return paper, row.get("label", float("nan"))

def collate_papers(items, venues):
    papers, labels = zip(*items)
    for p in papers:
        p.validate()
        if p.venue not in venues:
            raise ValueError(f"No learned prototype for venue {p.venue}; supply an explicit prototype mapping/adaptation.")
    data = {}
    for name in ("text", "figures", "tables", "features", "constraints"):
        width = getattr(papers[0], name).shape[-1]
        length = max(1, max(len(getattr(p, name)) for p in papers))
        tensor = torch.zeros(len(papers), length, width)
        mask = torch.zeros(len(papers), length, dtype=torch.bool)
        for i, p in enumerate(papers):
            x = getattr(p, name)
            if x.shape[-1] != width:
                raise ValueError("Inconsistent embedding widths across papers.")
            tensor[i, :len(x)] = x
            mask[i, :len(x)] = True
        data[name] = tensor
        data["constraint_mask" if name == "constraints" else name+"_mask"] = mask
    for name in ("machine", "rule_targets", "teacher_targets"):
        tensor = torch.zeros_like(data["constraint_mask"]) if name == "machine" else torch.full(data["constraint_mask"].shape, float("nan"))
        for i, p in enumerate(papers):
            x = getattr(p, name)
            tensor[i, :len(x)] = x
        data[name] = tensor
    return ModelBatch(**data, venue_ids=torch.tensor([venues.index(p.venue) for p in papers]),
                      labels=torch.tensor(labels, dtype=torch.float32), paper_ids=[p.paper_id for p in papers],
                      metadata=[p.metadata for p in papers])
