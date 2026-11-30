

from dataclasses import asdict, dataclass, field
from typing import Any

from agent_parsing.common import Evidence, NA


@dataclass
class ManuscriptFeature:
    feature_id: str
    name: str
    type: str
    value: Any
    status: str
    evidence: list[Evidence] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    scope: str = "section"
    record_kind: str = "observation"
    experiment_status: str = NA
    frequency: int = 0
    vote_ratio: float = 0.0
    warnings: list[str] = field(default_factory=list)
    category: str = "unspecified"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ManuscriptResult:
    paper_id: str
    source_path: str
    features: list[ManuscriptFeature]
    sections: dict
    metadata: dict
    diagnostics: dict
    schema_version: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["features"] = [ManuscriptFeature(**{**f, "evidence": [Evidence.from_dict(e) for e in f.get("evidence", [])]})
                            for f in data["features"]]
        return cls(**data)
