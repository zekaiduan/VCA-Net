




import re
from agent_parsing.document import heading_text, END_STATEMENT_HEADING
from manuscript_parsing.sections import canonical_section

TERMINAL = re.compile(r"^(references|bibliography|appendix|appendices)(?:\b.*)?$", re.I)
STATEMENT = END_STATEMENT_HEADING


def location(span):
    return {"kind": "text", "paragraph_id": span.paragraph_id, "page": span.page,
            "section": span.section, "quote": span.text,
            "bbox": getattr(span, "bbox", None), "block_id": getattr(span, "block_id", None)}


def is_boundary(span, pattern):
    if getattr(span, "in_table", False) or not span.is_heading:
        return False
    return bool(pattern.fullmatch(heading_text(span.text)))


def _real_text(span):
    text = span.text.strip()
    
    
    return bool(text and not re.fullmatch(r"[\d\s.,()\[\]]+", text))


def _before_region(page, box, boundary):
    pass
    if boundary is None:
        return None
    physical = page.page_idx + 1
    if physical != boundary.page:
        return physical < boundary.page
    end = getattr(boundary, "bbox", None)
    if end is None:
        return None
    from pdf_parsing.reading_order import has_two_columns
    if has_two_columns(page):
        mid = page.width / 2
        bcol = 0 if end[2] <= mid-3 else 1 if end[0] >= mid+3 else None
        rcol = 0 if box.x1 <= mid-3 else 1 if box.x0 >= mid+3 else None
        if bcol is not None and rcol is not None and bcol != rcol:
            return rcol < bcol
        if bcol is not None and rcol is None:
            return True if box.y1 <= end[1]+1 else None
    if box.y1 <= end[1]+1:
        return True
    if box.y0 >= end[3]-1:
        return False
    return None


def measure_pagination(document, parsed=None, ignored=()):
    spans = [s for s in document.spans if s.paragraph_id not in ignored]
    terminal = next((s for s in spans if is_boundary(s, TERMINAL)), None)
    prefix = spans[:spans.index(terminal)] if terminal else spans
    statement = next((s for s in prefix if is_boundary(s, STATEMENT)), None)
    possible_statement = next((s for s in prefix if STATEMENT.fullmatch(heading_text(s.text))
                               and not is_boundary(s,STATEMENT)),None)
    scientific = prefix[:prefix.index(statement)] if statement else prefix
    later_core = statement is not None and any(
        s.is_heading and canonical_section(s.text) in {"Introduction", "Method", "Experiments", "Conclusion"}
        for s in prefix[prefix.index(statement)+1:])
    result = {"values": {}, "evidence": {}, "quality": {}, "warnings": [], "main_spans": prefix}
    for metric, selected, boundary in (("body_pages", prefix, terminal),
                                       ("main_text_pages", scientific, statement or terminal)):
        text = [s for s in selected if isinstance(s.page, int) and _real_text(s)]
        evidence = [location(s) for s in text]
        uncertain = []
        if not document.complete:
            uncertain.append("PDF parsing is incomplete")
        if terminal is None:
            uncertain.append("No verified references/appendix boundary")
        if metric == "main_text_pages" and later_core:
            uncertain.append("Core content follows an end statement")
        if metric == "main_text_pages" and possible_statement and (statement is None or prefix.index(possible_statement)<prefix.index(statement)):
            uncertain.append("A possible exempt end statement is not confidently separated from a table or ordinary text")
        if metric == "main_text_pages" and statement and terminal and isinstance(statement.page,int) and isinstance(terminal.page,int):
            if terminal.page-statement.page > 1:
                uncertain.append("End statement extends across more than one page; exemption needs review")
        
        
        if parsed is not None:
            for page in parsed.pages:
                regions = [("figure", x.bbox, x.block_id) for x in getattr(page,"image_blocks",[])]
                regions += [("table", x.bbox, x.block_id) for x in getattr(page,"table_blocks",[]) if any(any(str(c or '').strip() for c in row) for row in x.cells)]
                regions += [("vector_figure", box, f"vector_{i}") for i,box in enumerate(getattr(page,"vector_regions",[]))]
                for kind,box,identifier in regions:
                    before = _before_region(page,box,boundary)
                    if before is True:
                        evidence.append({"kind":kind,"page":page.page_idx+1,"bbox":box.to_list(),"identifier":identifier})
                    elif before is None:
                        uncertain.append("A figure/table crosses or cannot be placed relative to the boundary")
        pages = [e["page"] for e in evidence]
        candidate = max(pages) if pages else None
        if candidate is not None and any(isinstance(s.page,int) and s.page>candidate and not _real_text(s) for s in selected):
            uncertain.append("Only unclassified numeric content extends beyond the last verified body page")
        if not pages:
            uncertain.append("No verified body content")
        last = [e for e in evidence if e["page"]==candidate]
        if boundary:
            last.append({**location(boundary),"kind":"excluded_end_statement" if boundary is statement else "section_boundary"})
        reasons = sorted(set(uncertain))
        result["values"][metric] = candidate if not reasons else None
        result["evidence"][metric] = last
        result["quality"][metric] = {"status":"unknown" if reasons else "verified",
                                     "candidate_pages":candidate,"reasons":reasons,
                                     "boundary":location(boundary) if boundary else None}
        result["warnings"].extend(f"{metric}: {r}." for r in reasons)
    return result
