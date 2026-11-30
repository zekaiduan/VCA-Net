




from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


from agent_parsing.common import Evidence, NA, TYPES

CONSTRAINT_TYPES = TYPES

CHECKABILITY = ("machine-checkable", "semantic")


def normalize_checkability(value: Any) -> str:
    key = str(value).strip().lower()
    if key in {"machine-checkable", "machineable", "machine_checkable", "programmatic", "automatic"}:
        return "machine-checkable"
    if key in {"semantic", "unmachineable", "human", "non-machine-checkable"}:
        return "semantic"
    raise ValueError("Unknown checkability label.")


@dataclass
class Constraint:
    pass

    constraint_id: str                          
    type: str                                   
    description: str                            
    source_section: str                         
    checkability: str                           
    frequency: int = 0                          
    vote_ratio: float = 0.0                     
    expected_value: Any = NA
    requirement_level: str = NA                 
    conditions: str = NA
    exceptions: str = NA
    source: List[Evidence] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Constraint":
        return cls(
            constraint_id=data.get("constraint_id", ""),
            type=data["type"],
            description=data["description"],
            source_section=data.get("source_section", ""),
            checkability=normalize_checkability(data.get("checkability", "semantic")),
            frequency=data.get("frequency", 0),
            vote_ratio=data.get("vote_ratio", 0.0),
            expected_value=data.get("expected_value", NA),
            requirement_level=data.get("requirement_level", NA),
            conditions=data.get("conditions", NA),
            exceptions=data.get("exceptions", NA),
            source=[Evidence.from_dict(s) for s in data.get("source", []) if isinstance(s, dict)],
        )

    @staticmethod
    def validate_type(t: str) -> bool:
        return t in CONSTRAINT_TYPES

    @staticmethod
    def validate_checkability(c: str) -> bool:
        return c in CHECKABILITY


def constraints_to_json(constraints: List[Constraint]) -> List[Dict[str, Any]]:
    return [c.to_dict() for c in constraints]


def constraints_from_json(data: List[Dict[str, Any]]) -> List[Constraint]:
    return [Constraint.from_dict(d) for d in data]
