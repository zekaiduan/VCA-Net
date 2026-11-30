




from collections import Counter, defaultdict
import math
import re

PREPROCESSING_VERSION = "layout-pagination-v2-20261031"


def _lines(page):
    for block in page.get_text("dict", flags=67)["blocks"]:
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(s.get("text", "") for s in spans).strip()
            if text:
                yield {"text": text, "bbox": list(line["bbox"]),
                       "font_size": max(s.get("size", 0.) for s in spans)}


def _quantile(values, fraction):
    return sorted(values)[int((len(values)-1)*fraction)]


def detect_page_artifacts(pdf):
    pass




    pages = [list(_lines(page)) for page in pdf]
    artifacts, early_templates, groups = [], [], {}
    for i, (page, lines) in enumerate(zip(pdf, pages)):
        prose = [x for x in lines if len(x["text"]) >= 45
                 and sum(c.isalpha() for c in x["text"]) >= 25
                 and .09*page.rect.height < x["bbox"][1] < .92*page.rect.height]
        left = _quantile([x["bbox"][0] for x in prose], .1) if prose else None
        right = _quantile([x["bbox"][2] for x in prose], .9) if prose else None
        candidates = defaultdict(list)
        for x in lines:
            b, text = x["bbox"], x["text"]
            if not re.fullmatch(r"\d{1,5}", text) or x["font_size"] > 11 or b[2]-b[0] > .06*page.rect.width:
                continue
            side = ("left" if b[2] < .17*page.rect.width and left is not None and b[2]+8 < left else
                    "right" if b[0] > .90*page.rect.width and right is not None and b[0]-8 > right else None)
            if side:
                candidates[(side, round((b[0] if side == "left" else b[2])/4))].append(x)
        groups[i] = []
        for (side, bucket), xs in candidates.items():
            xs.sort(key=lambda x: x["bbox"][1])
            values = [int(x["text"]) for x in xs]
            consecutive = sum(b == a+1 for a, b in zip(values, values[1:]))
            coverage = (xs[-1]["bbox"][3]-xs[0]["bbox"][1])/page.rect.height
            if len(xs) >= 12 and consecutive >= 10 and coverage >= .40:
                coordinate = sum(x["bbox"][0 if side == "left" else 2] for x in xs)/len(xs)
                groups[i].append((side, coordinate, xs))
                if i < 2:
                    early_templates.append((side, coordinate))
    for i, candidates in groups.items():
        for side, coordinate, xs in candidates:
            if any(side == s and abs(coordinate-c) <= 5 for s, c in early_templates):
                for x in xs:
                    artifacts.append({"page": i+1, "kind": "review_line_number", **x,
                                      "reason": "early-page gutter template, outside prose, vertically continuous numeric run"})

    repeated = defaultdict(list)
    for i, (page, lines) in enumerate(zip(pdf, pages)):
        for x in lines:
            b, text = x["bbox"], x["text"]
            if b[1] > .93*page.rect.height and re.fullmatch(r"\d{1,5}", text) and int(text) == i+1:
                if abs((b[0]+b[2])/2-page.rect.width/2) < .20*page.rect.width:
                    artifacts.append({"page": i+1, "kind": "page_number", **x,
                                      "reason": "centered footer numeral equals physical page index"})
            if b[3] < .08*page.rect.height or b[1] > .94*page.rect.height:
                key = " ".join(text.lower().split())
                if 4 <= len(key) <= 180 and not key.isdigit():
                    repeated[key].append((i, x))
                if re.match(r"^(?:published as (?:a )?(?:conference|workshop) paper|under review as a (?:conference|workshop) paper)\b", text, re.I):
                    artifacts.append({"page": i+1, "kind": "status_header", **x,
                                      "reason": "explicit publication/review status in running header"})
    for key, xs in repeated.items():
        if len({i for i, _ in xs}) >= max(2, math.ceil(len(pdf)*.5)):
            for i, x in xs:
                artifacts.append({"page": i+1, "kind": "running_header_footer", **x,
                                  "reason": "same text repeated in page-edge band"})
    unique = {}
    for x in artifacts:
        unique.setdefault((x["page"], tuple(x["bbox"])), x)
    return sorted(unique.values(), key=lambda x: (x["page"], x["bbox"][1], x["bbox"][0]))


def apply_page_artifacts(pdf, artifacts):
    pass
    import pymupdf
    by_page = defaultdict(list)
    for item in artifacts:
        by_page[item["page"]-1].append(item)
    for index, items in by_page.items():
        page = pdf[index]
        for item in items:
            page.add_redact_annot(pymupdf.Rect(item["bbox"]), fill=(1, 1, 1))
        image_mode=2 if any(x.get("redact_images") or x["kind"]=="review_line_number" for x in items) else 0
        page.apply_redactions(images=image_mode, graphics=0)


def preprocessing_summary(meta):
    pass
    return {"version": meta.preprocessing_version,
            "counts": dict(Counter(x["kind"] for x in meta.page_artifacts)),
            "excluded": meta.page_artifacts}


def visible_drawings(page):
    pass
    def colored(value):
        return value is not None and any(float(c)<.985 for c in value)
    return [d for d in page.get_drawings()
            if (colored(d.get("color")) and d.get("stroke_opacity",1)>0)
            or (colored(d.get("fill")) and d.get("fill_opacity",1)>0)]


def visible_vector_regions(page):
    pass




    import pymupdf
    drawings=page.get_drawings();ink=visible_drawings(page);result=[]
    for region in page.cluster_drawings(drawings=drawings):
        if region.width<36 or region.height<36:continue
        def overlaps(rect):
            return min(region.x1,rect.x1)>=max(region.x0,rect.x0) and min(region.y1,rect.y1)>=max(region.y0,rect.y0)
        if not any(d.get("rect") is not None and overlaps(d["rect"]) for d in ink):continue
        clip=region & page.rect
        if clip.is_empty:continue
        scale=min(1.,128/max(clip.width,clip.height))
        pix=page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),clip=clip,colorspace=pymupdf.csGRAY,alpha=False,annots=False)
        if pix.samples and min(pix.samples)<245:result.append(region)
    return result
