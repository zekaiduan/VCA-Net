









from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple






@dataclass
class BoundingBox:
    pass

    x0: float
    y0: float
    x1: float
    y1: float

    

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: "BoundingBox") -> float:
        pass
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def contains_center(self, other: "BoundingBox") -> bool:
        pass
        return self.contains_point(
            (other.x0 + other.x1) / 2.0, (other.y0 + other.y1) / 2.0
        )

    def to_normalized(self, page_width: float, page_height: float) -> "BoundingBox":
        pass
        return BoundingBox(
            self.x0 / page_width,
            self.y0 / page_height,
            self.x1 / page_width,
            self.y1 / page_height,
        )

    def to_list(self) -> List[float]:
        return [self.x0, self.y0, self.x1, self.y1]

    @classmethod
    def from_list(cls, values: List[float]) -> "BoundingBox":
        if isinstance(values, dict):
            values = [values[key] for key in ("x0", "y0", "x1", "y1")]
        if len(values) != 4:
            raise ValueError("A bounding box requires four coordinates.")
        return cls(*(float(value) for value in values))


@dataclass
class TextBlock:
    pass

    block_id: str                       
    page_idx: int
    bbox: BoundingBox
    text: str
    block_type: str = "text"            
    avg_font_size: float = 0.0          
    lines: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ImageBlock:
    pass

    block_id: str                       
    page_idx: int
    bbox: BoundingBox                   
    image_path: Optional[str] = None    
    pixel_width: int = 0                
    pixel_height: int = 0
    quality_score: float = 1.0          
    ocr_confidence: Optional[float] = None  


@dataclass
class TableBlock:
    pass

    block_id: str                       
    page_idx: int
    bbox: BoundingBox
    n_rows: int
    n_cols: int
    cells: List[List[str]] = field(default_factory=list)  
    extraction_confidence: float = 1.0  


@dataclass
class ParsedPage:
    pass

    page_idx: int
    width: float                        
    height: float
    text_blocks: List[TextBlock] = field(default_factory=list)
    image_blocks: List[ImageBlock] = field(default_factory=list)
    table_blocks: List[TableBlock] = field(default_factory=list)
    vector_regions: List[BoundingBox] = field(default_factory=list)

    def all_blocks(self) -> List[Tuple[str, BoundingBox]]:
        pass
        out = [(b.block_id, b.bbox) for b in self.text_blocks]
        out += [(b.block_id, b.bbox) for b in self.image_blocks]
        out += [(b.block_id, b.bbox) for b in self.table_blocks]
        return out


@dataclass
class ParseMeta:
    pass

    parser_version: str = "2.0.0"
    library: str = "pymupdf"
    library_version: str = ""
    timestamp: float = field(default_factory=time.time)
    warnings: List[str] = field(default_factory=list)
    preprocessing_version: str = "legacy"
    page_artifacts: List[Dict[str, Any]] = field(default_factory=list)
    prediction_policy_version: str = "legacy"
    unicode_repairs: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ParsedDocument:
    pass









    paper_id: str
    source_path: str                    
    n_pages: int
    pages: List[ParsedPage]
    meta: ParseMeta = field(default_factory=ParseMeta)

    

    def full_text(self, page_separator: str = "\n\n") -> str:
        pass
        page_texts = []
        for page in self.pages:
            blocks = sorted(page.text_blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))
            page_texts.append("\n".join(b.text for b in blocks if b.text.strip()))
        return page_separator.join(page_texts)

    @property
    def n_text_blocks(self) -> int:
        return sum(len(p.text_blocks) for p in self.pages)

    @property
    def n_image_blocks(self) -> int:
        return sum(len(p.image_blocks) for p in self.pages)

    @property
    def n_table_blocks(self) -> int:
        return sum(len(p.table_blocks) for p in self.pages)






def _block_to_dict(obj: Any) -> Any:
    pass
    if isinstance(obj, BoundingBox):
        return obj.to_list()
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _block_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {key: _block_to_dict(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_block_to_dict(v) for v in obj]
    return obj


def document_to_dict(doc: ParsedDocument) -> Dict[str, Any]:
    return _block_to_dict(doc)


def document_from_dict(data: Dict[str, Any]) -> ParsedDocument:
    pass
    meta = ParseMeta(**data.get("meta", {}))
    pages = []
    for p in data["pages"]:
        text_blocks = [
            TextBlock(
                block_id=b["block_id"], page_idx=b["page_idx"],
                bbox=BoundingBox.from_list(b["bbox"]), text=b["text"],
                block_type=b.get("block_type", "text"),
                avg_font_size=b.get("avg_font_size", 0.0),
                lines=b.get("lines", []),
            )
            for b in p.get("text_blocks", [])
        ]
        image_blocks = [
            ImageBlock(
                block_id=b["block_id"], page_idx=b["page_idx"],
                bbox=BoundingBox.from_list(b["bbox"]),
                image_path=b.get("image_path"),
                pixel_width=b.get("pixel_width", 0),
                pixel_height=b.get("pixel_height", 0),
                quality_score=b.get("quality_score", 1.0),
                ocr_confidence=b.get("ocr_confidence"),
            )
            for b in p.get("image_blocks", [])
        ]
        table_blocks = [
            TableBlock(
                block_id=b["block_id"], page_idx=b["page_idx"],
                bbox=BoundingBox.from_list(b["bbox"]),
                n_rows=b.get("n_rows", 0), n_cols=b.get("n_cols", 0),
                cells=b.get("cells", []),
                extraction_confidence=b.get("extraction_confidence", 1.0),
            )
            for b in p.get("table_blocks", [])
        ]
        pages.append(ParsedPage(
            page_idx=p["page_idx"], width=p["width"], height=p["height"],
            text_blocks=text_blocks, image_blocks=image_blocks,
            table_blocks=table_blocks,
            vector_regions=[BoundingBox.from_list(b) for b in p.get("vector_regions", [])],
        ))
    return ParsedDocument(
        paper_id=data["paper_id"], source_path=data["source_path"],
        n_pages=data["n_pages"], pages=pages, meta=meta,
    )
