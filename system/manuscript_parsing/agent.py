

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, Tuple

from llm import LLMClient, LLMConfig
from agent_parsing.common import (
    NA, Evidence, request_records, normalize_type, public_model_settings, text_key,
    numeric_signature,
    unique_evidence, validate_sampling, value_key, verify_quotes,
)
from agent_parsing.document import SourceDocument, chunk_spans, document_from_text, load_source, render_spans
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from .sections import split_sections
from .structures import ManuscriptFeature, ManuscriptResult
from prediction.policy import POLICY_VERSION,prediction_source,prediction_features


@dataclass
class ManuscriptParserConfig(LLMConfig):
    temperatures: Tuple[float, ...] = (0.3, 0.5, 0.7)
    min_votes: int = 2
    max_chunk_chars: int = 12000
    sample_workers: int = 1


def _metadata_value(key: str, document: SourceDocument, allowed_ids: set[str]):
    if key.startswith("font_size:"):
        pid = key.split(":", 1)[1]
        span = next((s for s in document.spans if s.paragraph_id == pid and pid in allowed_ids), None)
        return span.font_size if span and span.font_size > 0 else NA
    return document.metadata.get(key, NA)


def validate_feature(item: dict, document: SourceDocument, unit, allowed_ids: set[str],
                     chunk_count: int) -> Optional[ManuscriptFeature]:
    ctype, name = normalize_type(item.get("type")), item.get("name")
    status = item.get("status")
    if ctype is None or not isinstance(name, str) or not name.strip() or not isinstance(status, str) or status not in {"present", "absent", "unknown"}:
        return None
    kind = item.get("record_kind", "observation")
    experiment = item.get("experiment_status", "unknown" if ctype == "Experiment" else NA)
    if not isinstance(kind, str) or not isinstance(experiment, str) or kind not in {"observation", "author_claim"} or experiment not in {"reported", "planned", "unknown", NA}:
        return None
    raw = item.get("evidence", [])
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    value, warnings = item.get("value", NA), []
    evidence = verify_quotes(raw, document, allowed_ids=allowed_ids)
    metadata_verified = False
    for ref in raw:
        if not isinstance(ref, dict):
            continue
        if ref.get("kind") == "metadata":
            key = ref.get("metadata_key", "")
            if not isinstance(key, str):
                continue
            actual = _metadata_value(key, document, allowed_ids)
            if actual != NA and value_key(actual) == value_key(value):
                evidence.append(Evidence(kind="metadata", metadata_key=key, section=unit.name, verified=True))
                metadata_verified = True
        elif ref.get("kind") == "identifier":
            identifier = ref.get("identifier", "")
            pid = ref.get("paragraph_id")
            if not isinstance(identifier, str) or not identifier:
                continue
            for span in document.spans:
                if span.paragraph_id not in allowed_ids or (pid and pid != span.paragraph_id):
                    continue
                if (re.match(r"^(?:Figure|Fig\.|Table)\s*\d+[A-Za-z]?\s*[:.]", span.text.strip(), re.I)
                        and text_key(identifier) in text_key(span.text)):
                    evidence.append(Evidence(kind="identifier", paragraph_id=span.paragraph_id,
                                             paragraph=span.paragraph, section=span.section, page=span.page,
                                             identifier=identifier, quote=span.text, verified=True))
    
    measurement = bool(re.search(r"font|margin|page|字号|页边距|页数", name, re.I))
    if status == "present" and ctype == "Format" and measurement and not metadata_verified:
        status, value = "unknown", NA
        warnings.append("A layout measurement was not supported by document metadata.")
    if status == "absent":
        expected_ids = {s.paragraph_id for s in unit.spans}
        verified_scope = False
        for ref in raw:
            if not isinstance(ref, dict) or ref.get("kind") != "absence_scope":
                continue
            checked = ref.get("checked_paragraph_ids")
            if (isinstance(checked, list) and all(isinstance(x, str) for x in checked)
                    and set(checked) == expected_ids and expected_ids == allowed_ids
                    and unit.complete and document.complete and chunk_count == 1):
                evidence = [Evidence(kind="absence_scope", section=unit.name,
                                     checked_paragraph_ids=sorted(expected_ids), verified=True)]
                verified_scope = True
        if not verified_scope:
            status, value = "unknown", NA
            warnings.append("Absence was not supported by a complete checked unit; downgraded to unknown.")
    if status == "unknown":
        value = NA
    elif not evidence or value is None or value == NA:
        return None
    if status == "present" and not metadata_verified:
        observed_numbers = set(numeric_signature(" ".join(e.quote for e in evidence)))
        if not set(numeric_signature(value)) <= observed_numbers:
            return None
    return ManuscriptFeature("", name.strip(), ctype, value, status, unique_evidence(evidence),
                             [unit.name], record_kind=kind, experiment_status=experiment,
                             warnings=warnings,category=item.get("category","unspecified"))


def vote_features(samples: list[list[ManuscriptFeature]], min_votes: int) -> list[ManuscriptFeature]:
    groups = {}
    for sample_index, sample in enumerate(samples):
        for feature in sample:
            key = (feature.type, feature.category, text_key(feature.name).lower(), value_key(feature.value), feature.status,
                   feature.record_kind, feature.experiment_status,
                   tuple(feature.sections) if feature.status != "present" else ())
            groups.setdefault(key, []).append((feature, sample_index))
    final = []
    for group in groups.values():
        count = len({sample_index for _, sample_index in group})
        if count < min_votes:
            continue
        representative = copy.deepcopy(group[0][0])
        representative.evidence = unique_evidence(e for f, _ in group for e in f.evidence)
        representative.warnings = sorted({w for f, _ in group for w in f.warnings})
        representative.frequency = count
        representative.vote_ratio = round(count / len(samples), 3)
        final.append(representative)
    return final


class ManuscriptAgent:
    def __init__(self, config: Optional[ManuscriptParserConfig] = None, client: Optional[Any] = None):
        self.config = config or ManuscriptParserConfig()
        self.config.validate()
        validate_sampling(self.config.temperatures, self.config.min_votes, self.config.max_chunk_chars)
        if type(self.config.sample_workers) is not int or not 1 <= self.config.sample_workers <= len(self.config.temperatures):
            raise ValueError("sample_workers must be between 1 and the temperature count.")
        self._owns_client = client is None
        self.client = LLMClient(self.config) if client is None else client

    def parse_document(self, document: SourceDocument) -> ManuscriptResult:
        document=prediction_source(document)
        units, unassigned = split_sections(document)
        features, calls, sections = [], [], {}
        for name, unit in units.items():
            chunks = chunk_spans(unit.spans, self.config.max_chunk_chars)
            sections[name] = {**unit.summary(), "chunks": len(chunks)}
            samples = [[] for _ in self.config.temperatures]
            for ci, chunk in enumerate(chunks, 1):
                allowed = {span.paragraph_id for span in chunk}
                metadata = {"prediction_policy_version":POLICY_VERSION}
                prompt = USER_PROMPT_TEMPLATE.format(
                    paper_id="manuscript", unit=name, unit_complete=str(unit.complete).lower(),
                    chunk_index=ci, chunk_count=len(chunks),
                    paragraph_ids=json.dumps([s.paragraph_id for s in unit.spans]),
                    metadata=json.dumps(metadata, ensure_ascii=False),
                    content="\n\n".join(f"[{s.paragraph_id}; section={s.section}]\n{s.text}" for s in chunk),
                )
                def generate(temperature):
                    return request_records(self.client, prompt, "features", temperature, system_prompt=SYSTEM_PROMPT)
                if self.config.sample_workers > 1:
                    with ThreadPoolExecutor(max_workers=self.config.sample_workers) as pool:
                        record_samples = list(pool.map(generate, self.config.temperatures))
                else:
                    record_samples = map(generate, self.config.temperatures)
                for si, (temperature, records) in enumerate(zip(self.config.temperatures, record_samples)):
                    chunk_document = SourceDocument(document.document_id, list(chunk), document.source_path,
                                                    document.metadata, document.warnings, document.complete)
                    valid = [f for f in (validate_feature(item, chunk_document, unit, allowed, len(chunks))
                                        for item in records) if f]
                    valid=prediction_features(valid)
                    samples[si].extend(valid)
                    calls.append({"unit": name, "chunk": ci, "temperature": temperature,
                                  "records": len(records), "accepted": len(valid),
                                  "rejected": len(records) - len(valid)})
            features.extend(vote_features(samples, self.config.min_votes))
        
        merged = {}
        for feature in features:
            key = (feature.type, feature.category, text_key(feature.name).lower(), value_key(feature.value), feature.status,
                   feature.record_kind, feature.experiment_status,
                   tuple(feature.sections) if feature.status != "present" else ())
            if key not in merged:
                merged[key] = feature
            else:
                kept = merged[key]
                kept.evidence = unique_evidence(kept.evidence + feature.evidence)
                kept.sections = sorted(set(kept.sections + feature.sections))
                kept.warnings = sorted(set(kept.warnings + feature.warnings))
                kept.frequency = min(kept.frequency, feature.frequency)
                kept.vote_ratio = min(kept.vote_ratio, feature.vote_ratio)
        features = list(merged.values())
        for index, feature in enumerate(features, 1):
            feature.feature_id = f"f{index}"
        diagnostics = {"prompt_version": PROMPT_VERSION, "model_settings": public_model_settings(self.config), "calls": calls,
                       "warnings": document.warnings, "unassigned_paragraph_ids": unassigned,
                       "needs_review": not features or not document.complete or any(not u.complete for u in units.values())
                                       or any(call["rejected"] for call in calls),
                       "absence_scope": "logical unit only; never a whole-manuscript absence claim"}
        return ManuscriptResult(document.document_id, document.source_path, features,
                                sections, {"prediction_policy_version":POLICY_VERSION}, diagnostics)

    def parse_text(self, text: str, paper_id: str = "manuscript") -> ManuscriptResult:
        return self.parse_document(document_from_text(text, paper_id))

    def parse_file(self, path: str) -> ManuscriptResult:
        return self.parse_document(load_source(path))

    def close(self):
        if self._owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
