

from dataclasses import dataclass, field
import re

from agent_parsing.document import SourceDocument, SourceSpan, heading_text

SECTION_NAMES = ("Abstract", "Introduction", "Method", "Experiments", "Conclusion")


@dataclass
class ManuscriptUnit:
    name: str
    spans: list[SourceSpan] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)
    complete: bool = False
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"name": self.name, "status": "present" if self.headings else "unknown",
                "source_headings": self.headings, "complete": self.complete,
                "paragraph_ids": [s.paragraph_id for s in self.spans],
                "text_characters": sum(len(s.text) for s in self.spans), "warnings": self.warnings}


def canonical_section(title: str):
    title = re.sub(r"\s+", " ", heading_text(title).lower().replace("-", " "))
    aliases = {
        "Abstract": {"abstract"},
        "Introduction": {"introduction", "background", "related work", "motivation", "contributions"},
        "Method": {"method", "methods", "methodology", "materials and methods", "approach",
                   "proposed method", "proposed approach", "our method", "our approach", "model",
                   "model architecture", "network architecture", "architecture", "proposed model",
                   "the proposed method", "preliminaries", "problem formulation", "problem definition",
                   "framework", "proposed framework", "approach overview", "method overview",
                   "system methodology"},
        "Experiments": {"experiments", "experiment", "experimental setup", "experimental evaluation",
                        "experimental results", "experimental study", "evaluation", "results",
                        "results and discussion", "results and analysis", "empirical evaluation",
                        "experiments and results", "implementation details", "ablation studies",
                        "experimental results and discussion"},
        "Conclusion": {"conclusion", "conclusions", "conclusion and future work", "conclusions and future work",
                       "discussion", "discussion and conclusion", "concluding remarks", "limitations"},
    }
    return next((name for name, names in aliases.items() if title in names), None)


def split_sections(document: SourceDocument) -> tuple[dict[str, ManuscriptUnit], list[str]]:
    units = {name: ManuscriptUnit(name) for name in SECTION_NAMES}
    current, front, unassigned, stopped = None, [], [], False
    for span in document.spans:
        title = heading_text(span.text).lower() if span.is_heading else ""
        if span.is_heading and re.match(r"^(references|bibliography|appendix|appendices|acknowledg)", title):
            stopped = True
        if stopped:
            unassigned.append(span.paragraph_id)
            continue
        category = canonical_section(span.text) if span.is_heading else None
        if (category and current and SECTION_NAMES.index(category) < SECTION_NAMES.index(current)
                and not re.match(r"^(?:\d|[IVXLCDM]+\.)", span.text.strip())):
            
            category = None
        if category:
            current = category
            units[current].headings.append(span.text)
        elif span.is_heading and current:
            units[current].warnings.append(f"Unmapped heading retained in this unit: {span.text}")
        if current:
            units[current].spans.append(span)
        else:
            front.append(span)
    
    units["Abstract"].spans = front + units["Abstract"].spans
    for unit in units.values():
        unit.complete = bool(unit.headings) and document.complete and not unit.warnings
        if not unit.headings:
            unit.warnings.append("No recognized heading; missing content must be treated as unknown.")
    return units, unassigned
