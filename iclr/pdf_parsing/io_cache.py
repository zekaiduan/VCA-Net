




from __future__ import annotations

import json
import os
from typing import Optional

from .structures import ParsedDocument, document_from_dict, document_to_dict

CACHE_VERSION = 1  


def save_document(doc: ParsedDocument, cache_dir: str, overwrite: bool = True) -> str:
    pass
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{doc.paper_id}.json")
    if os.path.exists(path) and not overwrite:
        return path
    payload = {"cache_version": CACHE_VERSION, **document_to_dict(doc)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    return path


def load_document(cache_dir: str, paper_id: str) -> Optional[ParsedDocument]:
    pass
    path = os.path.join(cache_dir, f"{paper_id}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data.pop("cache_version", None)
    return document_from_dict(data)