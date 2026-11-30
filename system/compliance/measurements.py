
import re
from pathlib import Path
from collections import Counter
from agent_parsing.document import heading_text
from manuscript_parsing.sections import canonical_section

_STANDALONE_DRAFT = re.compile(
    r"(?:\[\s*)?(?:TODO|TBD|TO BE (?:ADDED|COMPLETED|WRITTEN)|INSERT (?:TEXT|RESULTS|TABLE|FIGURE) HERE)(?:\s*\])?[.!]?",
    re.I,
)
_DRAFT_PREFIX = re.compile(r"^(?:\[\s*)?(?:TODO|TBD)\s*:\s*(.+)", re.I)
_DRAFT_ACTION = re.compile(
    r"^(?:this (?:section|subsection|paragraph|table|figure|experiment)\s+(?:is\s+incomplete|(?:still\s+)?needs\s+to\s+be\s+(?:written|completed))\b|"
    r"(?:add|insert|complete|write|fill in)\s+(?:(?:the|this|our|more)\s+)?(?:results?|text|section|table|figure|experiments?|ablation|references?|citations?|analysis)\b)",
    re.I,
)
_PAPER_SIZES_PT = {"a5": (419.53, 595.28), "a4": (595.28, 841.89),
                   "a3": (841.89, 1190.55), "letter": (612., 792.),
                   "legal": (612., 1008.), "tabloid": (792., 1224.)}


def page_geometry(page):
    media = page.mediabox
    width, height = sorted((media.width, media.height))
    paper_size = next((name for name, (w, h) in _PAPER_SIZES_PT.items()
                       if abs(width-w) <= 2.0 and abs(height-h) <= 2.0), "other")
    view = page.rect
    orientation = ("square" if abs(view.width-view.height) <= 0.1
                   else "portrait" if view.width < view.height else "landscape")
    return {"kind": "pdf_page_geometry", "page": page.number+1, "paper_size": paper_size,
            "orientation": orientation, "media_width_pt": media.width, "media_height_pt": media.height,
            "visible_width_pt": view.width, "visible_height_pt": view.height, "rotation": page.rotation}


def draft_marker(text):
    text = " ".join(text.split())
    if _STANDALONE_DRAFT.fullmatch(text):
        return "confirmed"
    match = _DRAFT_PREFIX.match(text)
    if match:
        return "confirmed" if _DRAFT_ACTION.match(match.group(1)) else "candidate"
    return None


def measure_document(document, parsed=None, sanitization_audit=None):
    result = {"values": {}, "evidence": {}, "warnings": list(document.warnings)}
    values, evidence = result["values"], result["evidence"]
    def put(key, value, locations):
        values[key], evidence[key] = value, locations
    def loc(s):
        return {"paragraph_id": s.paragraph_id, "page": s.page, "section": s.section, "quote": s.text}
    page_count = document.metadata.get("page_count")
    put("total_pages", page_count if type(page_count) is int else None, [{"kind": "metadata", "key": "page_count"}])
    ignored = set()
    if parsed is not None and sanitization_audit:
        
        
        
        from agent_parsing.document import _reading_order, _parts
        boxes, index = {}, 0
        for page in parsed.pages:
            for block in _reading_order(page):
                for part, _ in _parts(block.text):
                    if part.strip():
                        index += 1
                        boxes[f"p{index:05d}"] = (page.page_idx+1, block.bbox)
        events = [e for e in sanitization_audit.get("events", []) if e["rule"] == "private_section"]
        for span in document.spans:
            if not re.fullmatch(r"\d{1,3}(?:\.\d{1,2})*\.?", span.text.strip()) or span.paragraph_id not in boxes:
                continue
            page, box = boxes[span.paragraph_id]
            for event in events:
                if event["page"] != page:
                    continue
                x0,y0,x1,y1 = event["bbox"]
                overlap = min(box.y1,y1)-max(box.y0,y0)
                height = max(box.y1-box.y0,y1-y0)
                if overlap >= .8*min(box.y1-box.y0,y1-y0) and 0 <= x0-box.x1 <= 3*height:
                    ignored.add(span.paragraph_id); break
    put("ignored_sanitization_artifacts", sorted(ignored),
        [{"kind":"orphaned_private_section_number", **loc(s)} for s in document.spans if s.paragraph_id in ignored])
    from .pagination import STATEMENT, TERMINAL, _before_region, is_boundary, measure_pagination
    pagination = measure_pagination(document, parsed, ignored)
    for key,value in pagination["values"].items():
        put(key,value,pagination["evidence"][key])
    result["quality"] = pagination["quality"]
    result["warnings"].extend(pagination["warnings"])
    main = pagination["main_spans"]
    main_pages = [s.page for s in main if isinstance(s.page,int)]
    terminal = next((s for s in document.spans if s.paragraph_id not in ignored and is_boundary(s, TERMINAL)), None)
    incomplete, ambiguous_empty, ambiguous_tables, ambiguous_draft = [], [], [], []
    for i, s in enumerate(main):
        if s.is_heading and not s.in_table:
            following = main[i+1:]
            content = []
            for t in following:
                if t.is_heading and not t.in_table:
                    break
                content.append(t)
            
            next_heading = following[0] if following and following[0].is_heading and not following[0].in_table else None
            parent = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", s.text.strip())
            next_number = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", next_heading.text.strip()) if next_heading else None
            child = bool(parent and next_number and next_number[1].startswith(parent[1]+"."))
            if not content and not child and document.complete:
                sibling = bool(parent and next_number and parent[1].count(".") == next_number[1].count("."))
                major_transition = bool(next_heading and canonical_section(s.text) and canonical_section(next_heading.text)
                                        and canonical_section(s.text) != canonical_section(next_heading.text))
                if not next_heading or sibling or major_transition:
                    media_state=False
                    end = next_heading or terminal
                    if parsed is not None:
                        for media_page in parsed.pages:
                            regions = [(x.bbox, True) for x in getattr(media_page,"image_blocks",[])]
                            regions += [(x.bbox, any(str(cell or '').strip() for row in x.cells for cell in row))
                                        for x in getattr(media_page,"table_blocks",[])]
                            regions += [(box, True) for box in getattr(media_page,"vector_regions",[])]
                            for box, has_content in regions:
                                after_start=_before_region(media_page,box,s)
                                before_end=_before_region(media_page,box,end) if end else True
                                if after_start is False and before_end is True and has_content:
                                    media_state=True
                                elif media_state is not True and after_start is not True and before_end is not False:
                                    media_state=None
                    if media_state is None:
                        ambiguous_empty.append(loc(s))
                    elif not media_state:
                        evidence_item = {"kind": "empty_section", **loc(s)}
                        if end is not None:
                            evidence_item["next_heading"] = loc(end)
                        incomplete.append(evidence_item)
                else:
                    ambiguous_empty.append(loc(s))
        marker = draft_marker(s.text) if not s.in_table else None
        if marker == "confirmed":
            incomplete.append({"kind": "placeholder", **loc(s)})
        elif marker == "candidate":
            ambiguous_draft.append({"kind": "candidate_placeholder", **loc(s)})
    if parsed:
        for page in parsed.pages:
            for table in page.table_blocks:
                if table.extraction_confidence >= 1 and table.n_rows and not any(str(c or "").strip() for row in table.cells for c in row):
                    
                    
                    ambiguous_tables.append({"kind": "unresolved_table_extraction", "page": page.page_idx+1,
                                             "identifier": table.block_id, "bbox": table.bbox.to_list()})
    uncertain = ambiguous_empty + ambiguous_tables + ambiguous_draft
    put("unfinished_content", True if incomplete else False if document.complete and not uncertain else None,
        incomplete or uncertain)
    if ambiguous_tables:
        result["warnings"].append("An empty detected grid may be a figure or extraction failure; it is not a verified unfinished table.")
    if ambiguous_empty:
        result["warnings"].append("Consecutive headings of uncertain hierarchy cannot establish an empty section.")
    
    
    path = Path(document.source_path)
    if path.suffix.lower() == ".pdf" and path.exists():
        import pymupdf
        from .body_font import measure_body_font
        font_counts, sizes, margins, body_sizes, body_fonts, body_font_evidence = Counter(), Counter(), [], set(), set(), []
        uncertain_body_fonts = []
        layout_pages = {page.page_idx: page for page in parsed.pages} if parsed is not None else {}
        with pymupdf.open(path) as pdf:
            geometry = [page_geometry(page) for page in pdf]
            if geometry:
                put("paper_sizes", sorted({e["paper_size"] for e in geometry}), geometry)
                put("page_orientations", sorted({e["orientation"] for e in geometry}), geometry)
            if parsed is not None:
                from pdf_parsing.page_artifacts import apply_page_artifacts
                apply_page_artifacts(pdf,getattr(parsed.meta,"page_artifacts",[]))
            prose = {}
            for span in main:
                if is_boundary(span, STATEMENT):
                    break
                if (not span.is_heading and not span.in_table and len(span.text) >= 60
                        and canonical_section(span.section) != "Abstract"
                        and not re.match(r"^(?:Fig\.?|Figure|Table|Algorithm)\s*\d", span.text, re.I)):
                    prose.setdefault(span.page, []).append(span)
            for i, page in enumerate(pdf):
                if main_pages and i+1 > max(main_pages):
                    continue
                blocks = page.get_text("dict")["blocks"]
                spans = [s for b in blocks for line in b.get("lines", []) for s in line.get("spans", []) if s.get("text", "").strip()]
                boxes = [s["bbox"] for s in spans]
                
                from pdf_parsing.page_artifacts import visible_drawings
                drawings = visible_drawings(page)
                boxes += [tuple(x["rect"]) for x in drawings if x.get("rect") and not x["rect"].is_empty]
                boxes += [tuple(x["bbox"]) for x in page.get_image_info()]
                if boxes:
                    margins.append({"page": i+1, "left": min(b[0] for b in boxes), "top": min(b[1] for b in boxes),
                        "right": page.rect.width-max(b[2] for b in boxes), "bottom": page.rect.height-max(b[3] for b in boxes)})
                for s in spans:
                    n = len(s["text"].strip())
                    sizes[round(s["size"], 1)] += n
                    font_counts[s["font"].split("+")[-1]] += n
                confirmed, uncertain = measure_body_font(page, blocks, prose.get(i+1, []),
                                                         layout_pages.get(i), drawings)
                body_sizes.update(item["size_pt"] for item in confirmed)
                body_fonts.update(item["font"] for item in confirmed)
                body_font_evidence.extend(confirmed)
                uncertain_body_fonts.extend(uncertain)
        if sizes:
            put("dominant_font_size_pt", sizes.most_common(1)[0][0], [{"kind": "pdf_font_histogram", "counts": dict(sizes)}])
            put("dominant_font_family", font_counts.most_common(1)[0][0], [{"kind": "pdf_font_histogram", "counts": dict(font_counts)}])
        for side in ("left", "right", "top", "bottom"):
            if margins:
                put(f"ink_margin_{side}_pt", min(m[side] for m in margins), [{"kind": "pdf_ink_clearance", **m} for m in margins])
        if body_sizes:
            put("observed_body_font_sizes_pt", sorted(body_sizes), body_font_evidence)
            put("observed_body_fonts", sorted(body_fonts), body_font_evidence)
        if uncertain_body_fonts:
            evidence["uncertain_body_font_sizes_pt"] = uncertain_body_fonts
        result["warnings"].append("Dominant PDF font and ink clearances are measurements, not proof of template/body-font compliance.")
    return result
