from dataclasses import dataclass, asdict
import json
import torch
from contracts import EncodedPaper
from .text_encoder import TextEncoder
from .image_encoder import ImageEncoder
from .table_encoder import TableEncoder

@dataclass
class EncoderConfig:
    text_model: str = "allenai/scibert_scivocab_uncased"
    image_model: str = "google/vit-base-patch16-224-in21k"
    table_model: str = "google/tapas-base"
    text_revision: str | None = None
    image_revision: str | None = None
    table_revision: str | None = None
    device: str = "cpu"
    local_files_only: bool = False

class BackboneEncoders:
    pass
    def __init__(self, config=None):
        self.config = config or EncoderConfig()
        self._text = self._image = self._table = None

    def release(self):
        pass
        self._text = self._image = self._table = None

    @property
    def text(self):
        if self._text is None:
            self._text = TextEncoder(self.config.text_model, self.config.device,
                                     self.config.text_revision, self.config.local_files_only)
        return self._text

    def encode(self, document, manuscript, constraints, gate, venue, images=(), tables=(),
               figure_locations=(), table_locations=(), teacher_targets=None):
        from prediction.policy import prediction_source,prediction_features,excluded_constraint,POLICY_VERSION
        document=prediction_source(document)
        if any(excluded_constraint(c) for c in constraints):
            raise ValueError("Identity/status constraints cannot be encoded for acceptance prediction.")
        text, owners = self.text.encode([s.text for s in document.spans])
        encoded_paragraphs = set(owners)
        skipped = [s.paragraph_id for i, s in enumerate(document.spans) if i not in encoded_paragraphs]
        locations = [{"kind": "text", "paragraph_id": document.spans[i].paragraph_id,
                      "section": document.spans[i].section, "page": document.spans[i].page,
                      "quote": document.spans[i].text, "bbox": document.spans[i].bbox,
                      "block_id": document.spans[i].block_id} for i in owners]
        constraint_text = [json.dumps({"type": c.type, "description": c.description, "expected_value": c.expected_value,
                          "requirement_level": c.requirement_level, "checkability": c.checkability,
                          "conditions": c.conditions, "exceptions": c.exceptions}, ensure_ascii=False) for c in constraints]
        c, _ = self.text.encode(constraint_text, aggregate=True)
        fs = prediction_features(manuscript.features)
        f, _ = self.text.encode([json.dumps({"name": v.name, "type": v.type, "value": v.value,
            "status": v.status, "record_kind": v.record_kind, "experiment_status": v.experiment_status}, ensure_ascii=False)
                                 for v in fs], aggregate=True)
        if images and self._image is None:
            self._image = ImageEncoder(self.config.image_model, self.config.device, self.config.image_revision, self.config.local_files_only)
        if tables and self._table is None:
            self._table = TableEncoder(self.config.table_model, self.config.device, self.config.table_revision, self.config.local_files_only)
        figures = self._image.encode(images) if images else torch.empty(0, 768)
        tab, table_owners = self._table.encode(tables) if tables else (torch.empty(0, 768), [])
        chunks = getattr(self._table, "last_chunks", []) if tables else []
        rules = {r.constraint_id: r.target for r in gate.checks}
        teacher_targets = teacher_targets or {}
        nan = float("nan")
        record = EncodedPaper(document.document_id, venue, text, figures, tab, f, c,
            torch.tensor([x.checkability == "machine-checkable" for x in constraints]),
            torch.tensor([rules.get(x.constraint_id) if rules.get(x.constraint_id) is not None else nan for x in constraints]),
            torch.tensor([teacher_targets.get(x.constraint_id, nan) for x in constraints]),
            {"constraints": [x.to_dict() for x in constraints], "features": [x.to_dict() for x in fs],
             "text_locations": locations, "figure_locations": list(figure_locations),
             "table_locations": [dict(table_locations[i], **({"chunk": chunks[k]} if k < len(chunks) else {}))
                                 for k, i in enumerate(table_owners)],
             "feature_locations": [{"kind": "agent_feature", "feature_id": x.feature_id,
                                     "evidence": [e.to_dict() for e in x.evidence]} for x in fs],
             "prediction_policy_version":POLICY_VERSION,
             "preprocessing_version": document.metadata.get("preprocessing_version","plain-text-v1"),
             "encoder_config": asdict(self.config), "backbones": {
                 "text": self.text.signature,
                 "image": self._image.signature if self._image else {"name": self.config.image_model, "revision": self.config.image_revision},
                 "table": self._table.signature if self._table else {"name": self.config.table_model, "revision": self.config.table_revision}},
             "tokenizer_skipped_paragraph_ids": skipped,
             "warnings": list(document.warnings) + (["PDF spans with zero tokenizer tokens were skipped; original paragraph IDs recorded."] if skipped else [])})
        return record.validate()
