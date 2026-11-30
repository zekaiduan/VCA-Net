
import re
from pathlib import Path
from collections import Counter
from agent_parsing.document import heading_text
from manuscript_parsing.sections import canonical_section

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
    from .pagination import measure_pagination
    pagination = measure_pagination(document, parsed, ignored)
    for key,value in pagination["values"].items():
        put(key,value,pagination["evidence"][key])
    result["quality"] = pagination["quality"]
    result["warnings"].extend(pagination["warnings"])
    main = pagination["main_spans"]
    main_pages = [s.page for s in main if isinstance(s.page,int)]
    headings = [s for s in main if s.is_heading]
    present = sorted({canonical_section(s.text) for s in headings} - {None})
    put("sections", present if document.complete else None, [loc(s) for s in headings])
    incomplete, ambiguous_empty, ambiguous_tables = [], [], []
    for i, s in enumerate(main):
        if s.is_heading:
            following = main[i+1:]
            content = []
            for t in following:
                if t.is_heading:
                    break
                content.append(t)
            
            next_heading = following[0] if following and following[0].is_heading else None
            parent = re.match(r"^(\d+(?:\.\d+)*)[.\s]", s.text.strip())
            child = bool(next_heading and parent and next_heading.text.strip().startswith(parent[1]+"."))
            if not content and not child and document.complete:
                next_number = re.match(r"^(\d+(?:\.\d+)*)[.\s]", next_heading.text.strip()) if next_heading else None
                sibling = bool(parent and next_number and parent[1].count(".") == next_number[1].count("."))
                major_transition = bool(next_heading and canonical_section(s.text) and canonical_section(next_heading.text)
                                        and canonical_section(s.text) != canonical_section(next_heading.text))
                if not next_heading or sibling or major_transition:
                    media_state=False
                    if parsed is not None:
                        from .pagination import _before_region
                        for media_page in parsed.pages:
                            regions=[x.bbox for x in getattr(media_page,"image_blocks",[])]
                            regions += [x.bbox for x in getattr(media_page,"table_blocks",[]) if any(any(str(c or '').strip() for c in row) for row in x.cells)]
                            regions += list(getattr(media_page,"vector_regions",[]))
                            for box in regions:
                                after_start=_before_region(media_page,box,s)
                                before_end=_before_region(media_page,box,next_heading) if next_heading else True
                                if after_start is False and before_end is True:
                                    media_state=True
                                elif media_state is not True and after_start is not True and before_end is not False:
                                    media_state=None
                    if media_state is None:
                        ambiguous_empty.append(loc(s))
                    elif not media_state:
                        incomplete.append({"kind": "empty_section", **loc(s)})
                else:
                    ambiguous_empty.append(loc(s))
        if re.fullmatch(r"\s*(?:\[\s*)?(?:TODO|TBD|TO BE (?:ADDED|COMPLETED|WRITTEN)|INSERT (?:TEXT|RESULTS|TABLE|FIGURE) HERE)(?:\s*\])?[.!]?\s*", s.text, re.I):
            incomplete.append({"kind": "placeholder", **loc(s)})
    if parsed:
        for page in parsed.pages:
            for table in page.table_blocks:
                if table.extraction_confidence >= 1 and table.n_rows and not any(str(c or "").strip() for row in table.cells for c in row):
                    
                    
                    ambiguous_tables.append({"kind": "unresolved_table_extraction", "page": page.page_idx+1,
                                             "identifier": table.block_id, "bbox": table.bbox.to_list()})
    put("unfinished_content", True if incomplete else False if document.complete and not ambiguous_empty and not ambiguous_tables else None,
        incomplete or ambiguous_empty + ambiguous_tables)
    if ambiguous_tables:
        result["warnings"].append("An empty detected grid may be a figure or extraction failure; it is not a verified unfinished table.")
    if ambiguous_empty:
        result["warnings"].append("Consecutive headings of uncertain hierarchy cannot establish an empty section.")
    
    
    path = Path(document.source_path)
    if path.suffix.lower() == ".pdf" and path.exists():
        import pymupdf
        font_counts, sizes, margins, body_sizes, body_fonts, body_font_evidence = Counter(), Counter(), [], set(), set(), []
        with pymupdf.open(path) as pdf:
            if parsed is not None:
                from pdf_parsing.page_artifacts import apply_page_artifacts
                apply_page_artifacts(pdf,getattr(parsed.meta,"page_artifacts",[]))
            for i, page in enumerate(pdf):
                if main_pages and i+1 > max(main_pages):
                    continue
                spans = [s for b in page.get_text("dict")["blocks"] for line in b.get("lines", []) for s in line.get("spans", []) if s.get("text", "").strip()]
                boxes = [s["bbox"] for s in spans]
                
                from pdf_parsing.page_artifacts import visible_drawings
                boxes += [tuple(x["rect"]) for x in visible_drawings(page) if x.get("rect") and not x["rect"].is_empty]
                boxes += [tuple(x["bbox"]) for x in page.get_image_info()]
                if boxes:
                    margins.append({"page": i+1, "left": min(b[0] for b in boxes), "top": min(b[1] for b in boxes),
                        "right": page.rect.width-max(b[2] for b in boxes), "bottom": page.rect.height-max(b[3] for b in boxes)})
                for s in spans:
                    n = len(s["text"].strip())
                    sizes[round(s["size"], 1)] += n
                    font_counts[s["font"].split("+")[-1]] += n
                
                
                page_body = [s for s in main if s.page == i+1 and not s.is_heading and len(s.text) >= 100
                             and not re.match(r"^(Fig\.?|Figure|Table)\b", s.text, re.I)]
                for raw in spans:
                    text = raw["text"].strip()
                    if len(text) < 40 or sum(ch.isalpha() for ch in text) < 30:
                        continue
                    if any(" ".join(text.split()) in " ".join(s.text.split()) for s in page_body):
                        family = raw["font"].split("+")[-1]
                        body_sizes.add(round(raw["size"], 1)); body_fonts.add(family)
                        body_font_evidence.append({"page": i+1, "quote": text, "font": family, "size_pt": raw["size"]})
        if sizes:
            put("dominant_font_size_pt", sizes.most_common(1)[0][0], [{"kind": "pdf_font_histogram", "counts": dict(sizes)}])
            put("dominant_font_family", font_counts.most_common(1)[0][0], [{"kind": "pdf_font_histogram", "counts": dict(font_counts)}])
        for side in ("left", "right", "top", "bottom"):
            if margins:
                put(f"ink_margin_{side}_pt", min(m[side] for m in margins), [{"kind": "pdf_ink_clearance", **m} for m in margins])
        if body_sizes:
            put("observed_body_font_sizes_pt", sorted(body_sizes), body_font_evidence)
            put("observed_body_fonts", sorted(body_fonts), body_font_evidence)
        result["warnings"].append("Dominant PDF font and ink clearances are measurements, not proof of template/body-font compliance.")
    return result
