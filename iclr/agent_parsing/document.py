

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .common import NA, text_key


@dataclass
class SourceSpan:
    paragraph_id: str
    paragraph: int
    text: str
    page: Any = NA
    section: str = NA
    is_heading: bool = False
    font_size: float = 0.0
    bbox: list[float] | None = None
    block_id: str | None = None
    in_table: bool = False

    def render(self) -> str:
        return (f"[{self.paragraph_id}; page={self.page}; section={self.section}]\n{self.text}")


@dataclass
class SourceDocument:
    document_id: str
    spans: list[SourceSpan]
    source_path: str = NA
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    complete: bool = True

    @property
    def text(self) -> str:
        return "\n\n".join(span.text for span in self.spans)


_COMMON_HEADINGS = re.compile(
    r"^(abstract|introduction|background|related work|methods?|methodology|proposed .+|"
    r"approach|model(?: architecture)?|materials and methods|experimental .+|experiments?|"
    r"evaluation|results(?: and discussion)?|discussion|conclusions?(?: and .+)?|"
    r"limitations|references|bibliography|appendi[ xces]+|acknowledg.?ments?|"
    r"submission .+|formatting(?: .+)?|paper .+|topics?(?: of interest)?|"
    r"scope|important dates|call for papers|author .+|review .+)$", re.I)

END_STATEMENT_HEADING = re.compile(
    r"^(?:reproduc(?:i?bility)(?:\s+statement)?|ethic(?:s|al)?(?:\s+statement)?|code of ethics|"
    r"ethics?(?:\s+statement)?\s+and\s+reproducibility(?:\s+statement)?|"
    r"reproducibility\s+and\s+ethics?(?:\s+statement)?|"
    r"acknowledg(?:e)?ments?(?:\s+and\s+(?:disclosure of\s+)?funding)?)$", re.I)


def heading_text(text: str) -> str:
    text = re.sub(r"^#{1,6}\s+", "", text.strip())
    if (text.startswith("**") and text.endswith("**")) or (text.startswith("__") and text.endswith("__")):
        text = text[2:-2].strip()
    return re.sub(r"^(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+\.|[A-Z]\.)\s+", "", text).strip(" :.")


def looks_like_heading(text: str) -> bool:
    if "\n" in text.strip() or len(text.strip()) > 110:
        return False
    if "=" in text or re.match(r"^(?:Fig\.?|Figure|Table)\s+(?:\d+|[IVXLCDM]+)\b", text.strip(), re.I):
        return False
    if text.strip().endswith((".", "!", "?")) and len(text.split()) > 4:
        return False
    stripped = heading_text(text)
    if _COMMON_HEADINGS.fullmatch(stripped):
        return True
    return bool(len(stripped.split()) <= 12 and len(stripped) > 3 and
                (stripped.isupper() or stripped.endswith(":")))


def _parts(text: str):
    pass
    labels="Abstract|"+END_STATEMENT_HEADING.pattern[1:-1]
    match = re.match(r"^\s*("+labels+r")\s*[.:\-—–]\s*(\S.*)$", text, re.I | re.S)
    if match:
        
        
        title=match.group(1) if match.group(1).lower()=="abstract" else text[:match.start(2)].strip()
        return [(title, True), (match.group(2), False)]
    lines = text.strip().splitlines()
    
    if (len(lines) >= 2 and re.fullmatch(r"(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+\.)", lines[0].strip())
            and looks_like_heading(lines[0].strip() + " " + lines[1].strip())):
        heading = "\n".join(lines[:2])
        return [(heading, True)] + ([("\n".join(lines[2:]), False)] if len(lines) > 2 else [])
    if len(lines) > 1 and looks_like_heading(lines[0]):
        return [(lines[0], True), ("\n".join(lines[1:]), False)]
    return [(text.strip(), looks_like_heading(text))]


def _add_spans(records: list[tuple], heading_font_floor: float = 0.0) -> list[SourceSpan]:
    spans, section = [], NA
    for record in records:
        text, page, size = record[:3]
        in_table = len(record) > 3 and record[3]
        for part, is_heading in _parts(text):
            if not part.strip():
                continue
            normalized = heading_text(part).lower()
            exempt = (normalized in {"abstract", "references", "bibliography"}
                      or normalized.startswith(("appendix", "appendices", "acknowledg"))
                      or END_STATEMENT_HEADING.fullmatch(normalized))
            if is_heading and size > 0 and size < heading_font_floor and not exempt:
                is_heading = False  
            if in_table:
                is_heading = False
            if is_heading:
                section = part.strip()
            number = len(spans) + 1
            box = record[4] if len(record) > 4 else None
            raw_lines = record[6] if len(record) > 6 else []
            start = text.find(part)
            if raw_lines and start >= 0:
                first = text[:start].count("\n")
                selected = raw_lines[first:first+part.count("\n")+1]
                if selected:
                    box = [min(x["bbox"][0] for x in selected), min(x["bbox"][1] for x in selected),
                           max(x["bbox"][2] for x in selected), max(x["bbox"][3] for x in selected)]
            spans.append(SourceSpan(f"p{number:05d}", number, part.strip(), page,
                                    section, is_heading, size, box,
                                    record[5] if len(record) > 5 else None, in_table))
    return spans


def document_from_text(text: str, document_id: str = "text", source_path: str = NA) -> SourceDocument:
    records, pending = [], []
    for line in text.replace("\r\n", "\n").splitlines():
        if not line.strip() or looks_like_heading(line):
            if pending:
                records.append(("\n".join(pending), NA, 0.0))
                pending = []
            if line.strip():
                records.append((line.strip(), NA, 0.0))
        else:
            pending.append(line)
    if pending:
        records.append(("\n".join(pending), NA, 0.0))
    return SourceDocument(document_id, _add_spans(records), source_path,
                          metadata={"page_count": NA, "font_names": NA, "margins": NA})


def _reading_order(page):
    from pdf_parsing.reading_order import reading_order
    return reading_order(page)


def source_from_parsed(parsed) -> SourceDocument:
    records = []
    for page in parsed.pages:
        for block in _reading_order(page):
            in_table = any(table.bbox.contains_center(block.bbox) for table in page.table_blocks)
            records.append((block.text, page.page_idx + 1, block.avg_font_size, in_table,
                            block.bbox.to_list(), getattr(block, "block_id", None), getattr(block, "lines", [])))
    weighted_fonts = sorted((record[2], len(record[0])) for record in records if record[2] > 0)
    middle_weight = sum(weight for _, weight in weighted_fonts) / 2
    running, body_font = 0, 0.0
    for size, weight in weighted_fonts:
        running += weight
        if running >= middle_weight:
            body_font = size
            break
    spans = _add_spans(records, heading_font_floor=body_font * 0.9)
    warnings = list(parsed.meta.warnings)
    if any(not page.text_blocks for page in parsed.pages):
        warnings.append("One or more pages have no extractable text; absence claims are disabled.")
    metadata = {
        "preprocessing_version": getattr(parsed.meta, "preprocessing_version", "legacy"),
        "prediction_policy_version": getattr(parsed.meta,"prediction_policy_version","legacy"),
        "parser": {"library": parsed.meta.library, "library_version": parsed.meta.library_version,
                   "parser_version": parsed.meta.parser_version},
        "page_count": parsed.n_pages,
        "page_sizes": [{"page": p.page_idx + 1, "width_pt": p.width, "height_pt": p.height} for p in parsed.pages],
        "text_block_font_sizes": [{"paragraph_id": s.paragraph_id, "average_size_pt": s.font_size}
                                  for s in spans if s.font_size > 0],
        "image_count": parsed.n_image_blocks,
        "table_count": parsed.n_table_blocks,
        "font_names": NA, "margins": NA,
    }
    return SourceDocument(parsed.paper_id, spans, parsed.source_path, metadata, warnings, not warnings)


def load_source(path: str) -> SourceDocument:
    p = Path(path)
    if p.suffix.lower() in {".txt", ".md"}:
        doc = document_from_text(p.read_text(encoding="utf-8-sig"), p.stem, str(p))
    elif p.suffix.lower() in {".pdf", ".json"}:
        from pdf_parsing import PDFParser, ParserConfig, document_from_dict
        if p.suffix.lower() == ".pdf":
            
            parsed = PDFParser(ParserConfig(detect_tables=True, drop_text_in_tables=False,
                                           extract_images=True)).parse(str(p))
        else:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or "pages" not in data:
                raise ValueError("JSON input must be a pdf_parsing document cache.")
            parsed = document_from_dict(data)
            from pdf_parsing.page_artifacts import PREPROCESSING_VERSION
            if parsed.meta.preprocessing_version != PREPROCESSING_VERSION:
                raise ValueError("Legacy parsed PDF cache predates layout cleanup; rebuild it from the PDF.")
        doc = source_from_parsed(parsed)
        doc.source_path = str(p)
        if p.suffix.lower() == ".json" and parsed.n_table_blocks:
            doc.complete = False
            doc.warnings.append("A legacy parsed cache may omit table text; use the original PDF for complete-unit absence checks.")
    else:
        raise ValueError("Supported inputs: .pdf, .txt, .md, or parsed-document .json.")
    if not doc.spans or not doc.text.strip():
        raise ValueError("No extractable source text; provide a text-layer PDF or an OCR-derived text file.")
    return doc


def chunk_spans(spans: list[SourceSpan], max_chars: int) -> list[list[SourceSpan]]:
    pass
    pieces = []
    for span in spans:
        text = span.text
        while len(text) > max_chars:
            cut = text.rfind(" ", 0, max_chars)
            if cut < max_chars // 2:
                cut = max_chars
            pieces.append(replace(span, text=text[:cut]))
            text = text[cut:].lstrip()
        if text:
            pieces.append(replace(span, text=text))
    chunks, current, size = [], [], 0
    for span in pieces:
        cost = len(span.render())
        if current and size + cost > max_chars:
            chunks.append(current)
            current, size = [], 0
        current.append(span)
        size += cost
    if current:
        chunks.append(current)
    return chunks


def render_spans(spans: list[SourceSpan]) -> str:
    return "\n\n".join(span.render() for span in spans)
