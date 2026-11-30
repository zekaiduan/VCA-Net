
from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

from llm import LLMConfig, LLMClient as SharedLLMClient
from agent_parsing.common import (
    NA, TYPES, decode_records, request_records, normalize_type, numeric_signature, polarity_signature,
    public_model_settings, similarity, text_key, unique_evidence, validate_sampling,
    value_key, verify_quotes,
)
from agent_parsing.document import SourceDocument, chunk_spans, document_from_text, render_spans
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from .structures import Constraint, normalize_checkability

logger = logging.getLogger(__name__)


@dataclass
class CFPParserConfig(LLMConfig):
    temperatures: Tuple[float, ...] = (0.3, 0.5, 0.7)
    min_votes: int = 2
    vote_jaccard: float = 0.85
    max_chunk_chars: int = 12000


class LLMClient(SharedLLMClient):
    pass
    def __init__(self, config: CFPParserConfig, *, sdk_client: Optional[Any] = None):
        super().__init__(config, system_prompt=SYSTEM_PROMPT, sdk_client=sdk_client)


def extract_json_array(raw: str) -> list[dict]:
    return decode_records(raw, "constraints")


def _parameters_grounded(expected: Any, description: str, quoted: str) -> bool:
    source = text_key(quoted).lower().replace("≤", "<=").replace("≥", ">=")
    units = {"page": r"pages?", "pages": r"pages?", "word": r"words?", "words": r"words?",
             "pt": r"(?:pt|points?)", "points": r"(?:pt|points?)", "cm": r"(?:cm|centimeters?)",
             "mm": r"(?:mm|millimeters?)", "inches": r"(?:inches|inch|in\.)"}
    if numeric_signature(description):
        for unit in ("pages", "words", "pt", "cm", "mm", "inches"):
            pattern = rf"(?<![a-z]){units[unit]}(?![a-z])"
            if re.search(pattern, description.lower()) and not re.search(pattern, source):
                return False
    if not isinstance(expected, dict):
        return True
    unit = expected.get("unit", NA)
    if unit != NA:
        if not isinstance(unit, str):
            return False
        pattern = units.get(unit.lower(), re.escape(unit.lower()))
        if not re.search(rf"(?<![a-z]){pattern}(?![a-z])", source):
            return False
    operator = expected.get("operator", NA)
    if not isinstance(operator, str):
        return False
    cues = {"<=": r"<=|up to|at most|not exceed|no more than|maximum|upper limit|\bmax\b",
            ">=": r">=|at least|no fewer than|minimum|lower limit|\bmin\b",
            "<": r"<(?![=])|less than|fewer than", ">": r">(?![=])|more than|greater than",
            "=": r"(?<![<>])=|exactly|must be|shall be"}
    if operator in cues and numeric_signature(expected.get("value", NA)):
        inclusive = re.search(r"between\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?).{0,30}inclusive", source)
        endpoint = (inclusive and operator in {"<=", ">="} and type(expected.get("value")) in (int, float)
                    and float(expected["value"]) == float(inclusive[2 if operator == "<=" else 1]))
        if not endpoint and not re.search(cues[operator], source):
            return False
    return True


def validate_constraint(item: dict, document: Optional[SourceDocument] = None,
                        allowed_ids: Optional[set[str]] = None) -> Optional[Constraint]:
    pass




    if not isinstance(item, dict):
        return None
    ctype = normalize_type(item.get("type"))
    description = item.get("description")
    if ctype is None or not isinstance(description, str) or len(description.strip()) < 8:
        return None
    try:
        checkability = normalize_checkability(item.get("checkability", "semantic"))
    except ValueError:
        return None
    level = item.get("requirement_level", NA)
    if not isinstance(level, str) or level not in {"mandatory", "recommended", "optional", NA}:
        return None
    conditions, exceptions = item.get("conditions", NA), item.get("exceptions", NA)
    if not isinstance(conditions, str) or not isinstance(exceptions, str):
        return None
    expected = item.get("expected_value", NA)
    if isinstance(expected, dict):
        expected = dict(expected)
        operators = {"less_than_or_equal_to": "<=", "less_than_or_equal": "<=", "at_most": "<=", "≤": "<=",
                     "greater_than_or_equal_to": ">=", "greater_than_or_equal": ">=", "at_least": ">=", "≥": ">=",
                     "less_than": "<", "greater_than": ">", "equal_to": "==", "equals": "=="}
        op = expected.get("operator")
        if isinstance(op, str):
            expected["operator"] = operators.get(op, op)
    if expected is None:
        expected = NA
    evidence = []
    section = str(item.get("source_section", NA))
    if document is not None:
        evidence = verify_quotes(item.get("source"), document, allowed_ids=allowed_ids, min_words=5)
        if not evidence:
            return None
        quoted_numbers = set(numeric_signature(" ".join(e.quote for e in evidence)))
        if not set(numeric_signature(description)) <= quoted_numbers:
            return None
        if not set(numeric_signature(expected)) <= quoted_numbers:
            return None
        quoted = " ".join(e.quote for e in evidence)
        if not _parameters_grounded(expected, description, quoted):
            return None
        if any(field != NA and text_key(field) not in text_key(quoted) for field in (conditions, exceptions)):
            return None
        section = evidence[0].section
    return Constraint("", ctype, description.strip(), section, checkability,
                      expected_value=expected, requirement_level=level,
                      conditions=conditions, exceptions=exceptions, source=evidence)


def _compatible(a: Constraint, b: Constraint, threshold: float) -> bool:
    if (a.type, a.checkability, a.requirement_level) != (b.type, b.checkability, b.requirement_level):
        return False
    if value_key(a.expected_value) != value_key(b.expected_value):
        return False
    if (text_key(a.conditions), text_key(a.exceptions)) != (text_key(b.conditions), text_key(b.exceptions)):
        return False
    ids_a, ids_b = {e.paragraph_id for e in a.source}, {e.paragraph_id for e in b.source}
    quotes_a, quotes_b = {e.quote for e in a.source}, {e.quote for e in b.source}
    if a.source or b.source:
        if not (ids_a & ids_b or quotes_a & quotes_b):
            return False
    elif text_key(a.description) != text_key(b.description):
        return False  
    value = a.expected_value
    if (a.checkability == "machine-checkable" and isinstance(value, dict)
            and value.get("operator") in {"<=", "<", ">=", ">", "=="}
            and type(value.get("value")) in (int, float)
            and value.get("unit") in {"page", "pages"} and value.get("scope") in {"body", "total"}
            and a.source and b.source and all(e.verified for e in a.source + b.source)):
        
        
        return True
    if numeric_signature(a.description) != numeric_signature(b.description):
        return False
    if polarity_signature(a.description) != polarity_signature(b.description):
        return False
    return similarity(a.description, b.description) >= threshold


def self_consistency_vote(samples: Sequence[list[Constraint]], min_votes: int = 2,
                          jaccard_threshold: float = 0.85) -> list[Constraint]:
    if not samples or not 1 <= min_votes <= len(samples):
        raise ValueError("Invalid number of voting samples or min_votes.")
    clusters: list[list[tuple[Constraint, int]]] = []
    for sample_index, sample in enumerate(samples):
        for candidate in sample:
            for cluster in clusters:
                if all(_compatible(candidate, member, jaccard_threshold) for member, _ in cluster):
                    cluster.append((candidate, sample_index))
                    break
            else:
                clusters.append([(candidate, sample_index)])
    final = []
    for cluster in clusters:
        frequency = len({sample_index for _, sample_index in cluster})
        if frequency < min_votes:
            continue
        representative = copy.deepcopy(max(cluster, key=lambda x: len(x[0].description))[0])
        representative.source = unique_evidence(e for member, _ in cluster for e in member.source)
        representative.frequency = frequency
        representative.vote_ratio = round(frequency / len(samples), 3)
        final.append(representative)
    final.sort(key=lambda c: (TYPES.index(c.type), c.source[0].paragraph if c.source else 0, c.description))
    for index, constraint in enumerate(final, 1):
        constraint.constraint_id = f"c{index}"
    return final


class CFPAgent:
    def __init__(self, config: Optional[CFPParserConfig] = None, client: Optional[Any] = None):
        self.config = config or CFPParserConfig()
        self.config.validate()
        validate_sampling(self.config.temperatures, self.config.min_votes, self.config.max_chunk_chars)
        self._owns_client = client is None
        self.client = LLMClient(self.config) if client is None else client
        self.last_diagnostics: dict = {}

    def sample_once(self, cfp_text: str, venue: str, year: Optional[int], temperature: float,
                    *, document: Optional[SourceDocument] = None, spans=None,
                    venue_kind: str = "conference", chunk_index: int = 1, chunk_count: int = 1) -> list[Constraint]:
        document = document or document_from_text(cfp_text, "cfp")
        spans = document.spans if spans is None else spans
        prompt = USER_PROMPT_TEMPLATE.format(
            venue=venue, year=year if year is not None else NA, venue_kind=venue_kind,
            chunk_index=chunk_index, chunk_count=chunk_count, cfp_text=render_spans(spans),
        )
        records = request_records(self.client, prompt, "constraints", temperature, system_prompt=SYSTEM_PROMPT)
        allowed = {span.paragraph_id for span in spans}
        chunk_document = SourceDocument(document.document_id, list(spans), document.source_path,
                                        document.metadata, document.warnings, document.complete)
        valid = [c for c in (validate_constraint(item, chunk_document, allowed) for item in records) if c]
        self.last_diagnostics.setdefault("calls", []).append({
            "chunk": chunk_index, "temperature": temperature, "records": len(records),
            "accepted": len(valid), "rejected": len(records) - len(valid),
        })
        return valid

    def parse_document(self, document: SourceDocument, venue: str, year: Optional[int] = None,
                       venue_kind: str = "conference") -> tuple[list[Constraint], list[list[Constraint]]]:
        if not venue.strip() or venue_kind not in {"conference", "journal"}:
            raise ValueError("Provide a venue name and venue_kind conference or journal.")
        if len(document.text.strip()) < 20:
            raise ValueError("CFP text is too short to parse reliably.")
        chunks = chunk_spans(document.spans, self.config.max_chunk_chars)
        self.last_diagnostics = {"schema_version": 2, "source_path": document.source_path,
                                 "prompt_version": PROMPT_VERSION,
                                 "venue": venue, "year": year, "venue_kind": venue_kind,
                                 "model_settings": public_model_settings(self.config),
                                 "chunks": len(chunks), "warnings": document.warnings, "calls": []}
        samples = [[] for _ in self.config.temperatures]
        for ci, chunk in enumerate(chunks, 1):
            for si, temperature in enumerate(self.config.temperatures):
                samples[si].extend(self.sample_once(
                    document.text, venue, year, temperature, document=document, spans=chunk,
                    venue_kind=venue_kind, chunk_index=ci, chunk_count=len(chunks),
                ))
        final = self_consistency_vote(samples, self.config.min_votes, self.config.vote_jaccard)
        self.last_diagnostics["retained"] = len(final)
        self.last_diagnostics["needs_review"] = not bool(final) or not document.complete or any(c["rejected"] for c in self.last_diagnostics["calls"])
        return final, samples

    def parse_cfp(self, cfp_text: str, venue: str, year: Optional[int] = None,
                  venue_kind: str = "conference") -> tuple[list[Constraint], list[list[Constraint]]]:
        return self.parse_document(document_from_text(cfp_text, "cfp"), venue, year, venue_kind)

    def close(self):
        if self._owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
