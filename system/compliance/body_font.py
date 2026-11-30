
import re

import pymupdf


_CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|table|algorithm)\s+\d+[a-z]?\s*[:.]", re.I)
_TABLE_CAPTION = re.compile(r"^table\s+\d+[a-z]?\s*[:.]", re.I)
_NOTE_MARKER = re.compile(r"(?:\d{1,2}|[*\u2217\u2020\u2021\u00a7\u00b6]+)")


def _coverage(box, region):
    return (box & region).get_area() / max(box.get_area(), 1e-6)


def _horizontal_rules(drawings):
    for drawing in drawings:
        for item in drawing["items"]:
            if item[0] == "l":
                a, b = item[1:3]
                if abs(a.y - b.y) < 1 and abs(a.x - b.x) >= 30:
                    yield a.y, min(a.x, b.x), max(a.x, b.x)
            elif item[0] == "re":
                rect = item[1]
                if rect.height < 2 and rect.width >= 30:
                    yield rect.y0, rect.x0, rect.x1


def _table_regions(page, layout, captions, rules):
    regions = [pymupdf.Rect(table.bbox.to_list()) for table in layout.table_blocks
               if table.n_rows >= 2 and table.n_cols >= 2
               and any(str(cell or "").strip() for row in table.cells for cell in row)] if layout else []
    if not captions:
        return regions
    
    from pdf_parsing.pdf_parser import PDFParser
    for table in PDFParser()._extract_threeline_tables(page, page.number):
        region = pymupdf.Rect(table.bbox.to_list())
        if table.n_rows < 2 or table.n_cols < 2:
            continue
        if not any(0 <= region.y0 - caption.y1 <= 32 and
                   caption.x0 < region.x1 and region.x0 < caption.x1 for caption in captions):
            continue
        
        aligned = [y for y, left, right in rules if region.y0 - 1 <= y <= region.y1 + 1
                   and abs(left - region.x0) <= 4 and abs(right - region.x1) <= 4]
        if len(set(aligned)) >= 2:
            regions.append(pymupdf.Rect(region.x0, min(aligned), region.x1, max(aligned)))
    return regions


def _footnote_state(block, page_height, page_width, rules):
    first_line = block["lines"][0]
    spans = [span for span in first_line["spans"] if span["text"].strip()]
    if len(spans) < 2 or not _NOTE_MARKER.fullmatch(spans[0]["text"].strip()):
        return None
    marker, text = spans[:2]
    box = pymupdf.Rect(first_line["bbox"])
    if box.y0 < .75 * page_height or marker["size"] >= text["size"]:
        return None
    if marker["origin"][1] >= text["origin"][1] - 1:
        return None
    if any(0 <= box.y0 - y <= 20 and abs(box.x0 - left) <= 24 and
           right - left <= .65 * page_width for y, left, right in rules):
        return "footnote"
    return "possible_footnote"


def measure_body_font(page, blocks, prose, layout, drawings):
    pass
    if not prose:
        return [], []
    anchors = [(" ".join(span.text.split()), pymupdf.Rect(span.bbox) if span.bbox else None)
               for span in prose]
    text_blocks = [block for block in blocks if block.get("lines")]
    first_lines = ["".join(span["text"] for span in block["lines"][0]["spans"]).strip()
                   for block in text_blocks]
    captions = [pymupdf.Rect(block["bbox"]) for block, text in zip(text_blocks, first_lines)
                if _TABLE_CAPTION.match(text)]
    rules = list(_horizontal_rules(drawings))
    tables = _table_regions(page, layout, captions, rules)
    page_area = page.cropbox.get_area()
    figures = [pymupdf.Rect(box.to_list()) for box in layout.vector_regions] if layout else []
    images = [pymupdf.Rect(block.bbox.to_list()) for block in layout.image_blocks] if layout else []
    figures = [box for box in figures if box.get_area() < .5 * page_area]
    images = [box for box in images if box.get_area() < .5 * page_area]
    confirmed, uncertain = [], []
    for block, first_line in zip(text_blocks, first_lines):
        note = _footnote_state(block, page.cropbox.height, page.cropbox.width, rules)
        if _CAPTION.match(first_line) or note == "footnote":
            continue
        for line in block["lines"]:
            for raw in line["spans"]:
                text = " ".join(raw["text"].split())
                if len(text) < 40 or sum(char.isalpha() for char in text) < 30:
                    continue
                matching = [region for paragraph, region in anchors if text in paragraph]
                if not matching:
                    continue
                box = pymupdf.Rect(raw["bbox"])
                if any(_coverage(box, region) >= .8 for region in tables + images):
                    continue
                if any(_coverage(box, region) >= .6 and
                       region.contains(pymupdf.Point(raw["origin"])) for region in figures):
                    continue
                evidence = {"kind": "pdf_body_font_span", "page": page.number + 1, "quote": text,
                            "font": raw["font"].split("+")[-1], "size_pt": round(raw["size"], 1),
                            "bbox": list(box)}
                if (note == "possible_footnote" or
                        any(_coverage(box, region) > .15 for region in tables + images + figures) or
                        not any(region is not None and _coverage(box, region) >= .8 for region in matching)):
                    evidence["kind"] = "uncertain_pdf_body_font_span"
                    uncertain.append(evidence)
                else:
                    confirmed.append(evidence)
    return confirmed, uncertain
