




from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from pathlib import Path

GROUP_COUNTS = {"severe_topic": 100, "format_violation": 100, "in_scope_control": 200}
ISSUES = ("page_violation", "missing_section", "unfinished_section", "template_violation")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def neutral_id(source_id, variant="original"):
    return "p" + hashlib.sha256((source_id + "\0" + variant).encode()).hexdigest()[:20]


def seen_identifiers(metadata):
    pass
    ids, families = set(), set()
    def visit(training):
        for key in ("train_ids", "validation_ids", "support_ids", "finetune_ids"):
            ids.update(training.get(key, []))
        for key in ("train_families", "validation_families", "support_families"):
            families.update(training.get(key, []))
        if isinstance(training.get("basic_training"), dict):
            visit(training["basic_training"])
    visit(metadata.get("training", metadata))
    return ids, families | ids


def copy_verified(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise ValueError("Refusing to overwrite different bytes: " + str(destination))
    else:
        shutil.copy2(source, destination)
    return sha256(destination)


def pdf_facts(path):
    pass
    import pymupdf as fitz
    with fitz.open(path) as doc:
        texts = [p.get_text(sort=True) for p in doc]
        references = []
        for i, page in enumerate(doc):
            for block in page.get_text("blocks"):
                text = str(block[4]).strip()
                if re.fullmatch(r"(?:\d+[. ]*)?(?:references|bibliography)\s*", text, re.I):
                    preceding=[str(b[4]) for b in page.get_text('blocks') if b[3]<=block[1]
                               and len(re.findall(r'[A-Za-z]{2,}',str(b[4])))>=12]
                    references.append({"page_index": i, "y": float(block[1]), "heading": text,
                                       "body_pages_upper_bound":i+1 if preceding else i})
        first = texts[0] if texts else ""
        return {"pages": len(doc), "references": references,
                "abstract_on_first_page": bool(re.search(r"(?im)^\s*abstract\s*[:.]?\s*$", first)),
                "first_page_text":first,
                "text_chars": sum(map(len, texts)), "full_text": "\n".join(texts),
                "geometry": [list(p.rect) for p in doc]}


def validate_annotations(annotations, metadata, exact_counts=True):
    from collections import Counter
    ids, families = seen_identifiers(metadata)
    if len({a["paper_id"] for a in annotations}) != len(annotations):
        raise ValueError("Duplicate evaluation ID.")
    if exact_counts and dict(Counter(a["test_group"] for a in annotations)) != GROUP_COUNTS:
        raise ValueError("The frozen experiment requires 100/100/200 records.")
    for a in annotations:
        if a["test_group"] not in GROUP_COUNTS:
            raise ValueError("Unsupported group.")
        if a["source_paper_id"] in ids or a["family_id"] in families:
            raise ValueError("Training/validation/support family overlap: " + a["source_paper_id"])
        if a["test_group"] == "format_violation" and a.get("topic_label") != "in_scope":
            raise ValueError("Format cases must be in scope.")
        if a["test_group"] == "severe_topic" and a.get("topic_label") != "out_of_scope":
            raise ValueError("Severe-topic labels must be explicitly reviewed.")
    return True


def construct_variant(source, destination, issue):
    pass
    import pymupdf as fitz
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError("Derived PDFs must be new files.")
    facts = pdf_facts(source)
    if not facts["references"]:
        raise ValueError("A reliable References boundary is required.")
    boundary = facts["references"][0]
    ref_index = boundary["page_index"]
    if issue not in ISSUES:
        raise ValueError("Unknown perturbation.")
    evidence = {"issue": issue, "source_sha256": sha256(source), "source_page_count": facts["pages"],
                "reference_boundary_before": boundary, "construction_version": "paired-iclr2025-v1"}
    with fitz.open(source) as doc:
        if issue == "page_violation":
            
            
            count = max(1, 11 - ref_index)
            prose = " ".join(facts["full_text"][:20000].split())
            if len(prose) < 1500:
                raise ValueError("Insufficient source prose for populated added pages.")
            width, height = doc[0].rect.width, doc[0].rect.height
            for k in range(count):
                page = doc.new_page(pno=ref_index + k, width=width, height=height)
                title = "Additional Analysis"
                page.insert_text((108, 83), title, fontsize=12)
                body = prose[(k * 2500) % max(1,len(prose)-2500):][:2500]
                result = page.insert_textbox(fitz.Rect(108, 110, width-108, height-90), body, fontsize=10)
                if result < 0:
                    raise ValueError("Inserted body text does not fit.")
            evidence.update(inserted_pages=count, body_pages_before_references=ref_index+count,
                            nature="synthetic length stress; added prose copied from the same paper")
        elif issue in {"missing_section", "unfinished_section"}:
            
            
            headings = []
            for i in range(ref_index + 1):
                for b in doc[i].get_text("blocks"):
                    text = " ".join(str(b[4]).split())
                    if re.fullmatch(r"\d+(?:\.\d+)*\s+[A-Z][A-Z a-z/()\-]{2,85}", text):
                        headings.append((i, float(b[1]), float(b[3]), text))
            headings.sort()
            target = next((h for h in headings if re.search(r"\b(experiments?|method(?:ology)?|conclusions?)\b", h[3],re.I)
                           and not re.match(r"\d+\.\d+",h[3])), None)
            if target is None:
                raise ValueError("No independently identifiable major target section.")
            following = next((h for h in headings if (h[0],h[1]) > (target[0],target[1])
                              and not re.match(r"\d+\.\d+",h[3])),
                             (ref_index,boundary["y"],boundary["y"],"References"))
            start_y = target[1] if issue == "missing_section" else target[2]+2
            for i in range(target[0], following[0]+1):
                y0 = start_y if i == target[0] else 65
                y1 = following[1]-2 if i == following[0] else doc[i].rect.height-60
                if y1 > y0:
                    doc[i].add_redact_annot(fitz.Rect(85,y0,doc[i].rect.width-75,y1),fill=(1,1,1))
                    doc[i].apply_redactions(images=0, graphics=0)
            if issue == "unfinished_section":
                result = doc[target[0]].insert_textbox(
                    fitz.Rect(108,start_y+3,doc[target[0]].rect.width-90,start_y+55),
                    "TODO: This section is incomplete. Results will be added in the final version.",fontsize=10)
                if result < 0:
                    raise ValueError("Unfinished-section marker does not fit.")
            evidence.update(target_heading=target[3], start_page=target[0]+1, end_page=following[0]+1,
                            nature="structural completeness perturbation; no invented CFP mandatory section")
        else:
            
            
            
            page = doc[1]
            rect = fitz.Rect(18,130,82,min(600,page.rect.height-80))
            prose = " ".join(facts["full_text"][2000:2700].split())
            result = page.insert_textbox(rect,prose[:450],fontsize=8,fontname="helv")
            if result < 0:
                raise ValueError("Margin overflow text does not fit.")
            evidence.update(page=2, inserted_text_box=list(rect), left_text_clearance_pt=18,
                            nature="synthetic margin overflow; page boxes unchanged")
        destination.parent.mkdir(parents=True,exist_ok=True)
        doc.save(destination,garbage=3,deflate=True)
    after = pdf_facts(destination)
    if issue != "page_violation" and after["pages"] != facts["pages"]:
        raise ValueError("Unexpected page-count change.")
    if issue == "unfinished_section" and "TODO: This section is incomplete." not in after["full_text"]:
        raise ValueError("Incomplete marker missing from output.")
    if issue == "missing_section":
        normalized = " ".join(after["full_text"].split())
        if evidence["target_heading"] in normalized:
            raise ValueError("The target section heading survived redaction.")
    if issue == "page_violation" and not any(x["page_index"] >= 11 for x in after["references"]):
        raise ValueError("Added body pages did not move References beyond page eleven.")
    evidence.update(derived_sha256=sha256(destination), derived_page_count=after["pages"],
                    reference_boundaries_after=after["references"], verification="PDF text and geometry; no model outputs")
    return evidence


def build_inputs(annotations, root):
    pass
    root = Path(root)
    rows=[]
    for a in annotations:
        rows.append({"paper_id":a["paper_id"], "family_id":a["family_id"], "venue":"ICLR", "year":2025,
                     "split":"inference", "manuscript_path":f"data/{a['paper_id']}.pdf",
                     "sanitization_audit":f"audit/{a['paper_id']}.sanitization.json",
                     "cfp_path":"cfp/cfp_ICLR_2025.txt", "cfp_cache":"cfp/constraints_ICLR_2025.json",
                     "rule_specs":"cfp/iclr2025_main_text.json"})
    random.Random(42).shuffle(rows)
    return rows
