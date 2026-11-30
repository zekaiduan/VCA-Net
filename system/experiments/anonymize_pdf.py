




import hashlib
import re
import unicodedata
from pathlib import Path
import pymupdf as fitz

VERSION = "sanitized-available-pdf-v1"
STATUS = re.compile(r"under\s+review\s+as\s+a\s+(?:conference|workshop)\s+paper|"
                    r"published\s+as\s+(?:a\s+)?(?:conference|workshop)\s+paper|"
                    r"paper\s+under\s+double.blind\s+review|anonymous\s+authors?|"
                    r"^\s*arxiv:\s*\d{4}\.|^\s*(?:acceptance\s+decision|accepted\s+(?:at|by|for))", re.I)
EMAIL = re.compile(r"(?:\{[^{}]+\}|[\w.+-]+)@(?:[\w-]+\.)+[A-Za-z]{2,}")
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+|\b(?:github|gitlab|openreview)\.(?:com|net|org)/[^\s<>]+", re.I)
PRIVATE = re.compile(r"^(?:\d+[.\s]*)?(?:acknowledg(?:e)?ments?|funding(?: statement)?|author contributions?)(?: and funding)?$", re.I)
IDENTITY = re.compile(r"^\s*[*∗†‡\d.\s]*(?:correspond(?:ence|ing author)|equal contribution|"
                      r"these authors contributed equally|work (?:done|performed) (?:during|while|at))", re.I)


def compact(text):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lines(page):
    result = []
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(s.get("text", "") for s in spans).strip()
            if text:
                result.append({"text": text, "bbox": line["bbox"],
                               "font": max(s["size"] for s in spans)})
    return result


def anonymize_pdf(source, destination, title):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Never overwrite the original PDF.")
    events, warnings = [], []
    with fitz.open(source) as doc:
        first = lines(doc[0])
        abstract = next((i for i, line in enumerate(first) if compact(line["text"]) == "abstract"), None)
        if abstract is None:
            raise ValueError("No standalone Abstract on page 1; manual review required.")
        front = first[:abstract]
        joined = "".join(compact(line["text"]) for line in front)
        target = compact(title)
        start = joined.find(target) if target else -1
        keep, offset = set(), 0
        if start >= 0:
            for i, line in enumerate(front):
                end = offset + len(compact(line["text"]))
                if end > start and offset < start + len(target):
                    keep.add(i)
                offset = end
        else:
            eligible = [(i, line) for i, line in enumerate(front) if not STATUS.search(line["text"])]
            largest = max((line["font"] for _, line in eligible), default=0)
            if largest < 12:
                raise ValueError("Cannot safely locate title versus author block.")
            keep = {i for i, line in eligible if line["font"] >= .95 * largest}
            warnings.append("Title matched by largest front-matter font; inspect sample rendering.")
        if not keep:
            raise ValueError("No title retained.")
        private = False
        for number, page in enumerate(doc):
            page_lines = first if number == 0 else lines(page)
            rects = []
            for i, line in enumerate(page_lines):
                text = line["text"]
                reason = None
                if number == 0 and i < abstract and i not in keep:
                    reason = "front_matter_identity"
                elif STATUS.search(text):
                    reason = "publication_status"
                elif PRIVATE.fullmatch(text.strip()):
                    private, reason = True, "private_section"
                elif private:
                    heading = compact(text) in {"references", "bibliography", "appendix", "appendices"}
                    heading |= bool(re.match(r"^(?:\d+(?:\.\d+)*|[A-Z])\s+[A-Z]", text))
                    if heading:
                        private = False
                    else:
                        reason = "private_section"
                if not reason and IDENTITY.search(text):
                    reason = "identity_footnote"
                if reason:
                    rects.append(fitz.Rect(line["bbox"]))
                    events.append({"page": number + 1, "rule": reason, "bbox": list(line["bbox"])})
                else:
                    for pattern, rule in ((EMAIL, "email"), (URL, "url")):
                        for match in pattern.finditer(text):
                            for rect in page.search_for(match.group(), clip=fitz.Rect(line["bbox"])):
                                rects.append(rect)
                                events.append({"page": number + 1, "rule": rule, "bbox": list(rect)})
            for rect in rects:
                page.add_redact_annot(rect, fill=(1, 1, 1))
            if rects:
                page.apply_redactions(images=0, graphics=0)
            for link in list(page.get_links()):
                page.delete_link(link)
        doc.set_metadata({})
        doc.del_xml_metadata()
        destination.parent.mkdir(parents=True, exist_ok=True)
        doc.save(destination, garbage=3)
        page_count = len(doc)
        geometry = [(p.rect.width, p.rect.height) for p in doc]
    with fitz.open(destination) as clean:
        if len(clean) != page_count or [(p.rect.width, p.rect.height) for p in clean] != geometry:
            raise ValueError("PDF page geometry changed.")
        if any(STATUS.search(line["text"]) for page in clean for line in lines(page)):
            raise ValueError("Explicit publication-status marker survived sanitization.")
    return {"version": VERSION, "original_sha256": sha256(source), "sanitized_sha256": sha256(destination),
            "page_count": page_count, "events": events, "warnings": warnings,
            "limitation": "Available PDF versions sanitized; historical submission version not verified."}


if __name__ == "__main__":
    import argparse
    from agent_parsing.common import write_json
    parser = argparse.ArgumentParser()
    for name in ("source", "destination", "title", "audit"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    write_json(args.audit, anonymize_pdf(args.source, args.destination, args.title))
