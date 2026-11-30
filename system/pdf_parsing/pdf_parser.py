






















from __future__ import annotations

import logging
import os
import copy
from dataclasses import dataclass
from typing import List, Optional

import pymupdf  

from .structures import (
    BoundingBox,
    ImageBlock,
    ParsedDocument,
    ParsedPage,
    TableBlock,
    TextBlock,
)

logger = logging.getLogger(__name__)






@dataclass
class ParserConfig:
    pass

    extract_images: bool = True         
    image_dir: Optional[str] = None     
    image_dpi: int = 144                
    min_image_area_frac: float = 0.01   
    detect_tables: bool = True
    table_confidence_thresh: float = 0.3  
    drop_text_in_tables: bool = True    
    
    quality_ref_dpi: float = 150.0
        
    three_line_fallback: bool = True     
    threeline_gap_tol: float = 40.0      
    threeline_min_height: float = 20.0   
    cell_gap_thresh: float = 10.0        
    fallback_confidence: float = 0.5     






class PDFParser:
    pass

    def __init__(self, config: Optional[ParserConfig] = None):
        self.config = config or ParserConfig()
        if self.config.extract_images and self.config.image_dir:
            os.makedirs(self.config.image_dir, exist_ok=True)

    

    def parse(self, pdf_path: str, paper_id: Optional[str] = None) -> ParsedDocument:
        pass
        paper_id = paper_id or os.path.splitext(os.path.basename(pdf_path))[0]
        warnings_list: List[str] = []
        try:
            with pymupdf.open(pdf_path) as pdf:
                doc = self._parse_document(pdf, paper_id, pdf_path, warnings_list)
        except Exception as exc:  
            raise RuntimeError(f"解析失败 {pdf_path}: {exc}") from exc
        return doc

    def parse_bytes(
        self, pdf_bytes: bytes, paper_id: str = "unknown"
    ) -> ParsedDocument:
        pass
        warnings_list: List[str] = []
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
            return self._parse_document(pdf, paper_id, "<bytes>", warnings_list)

    def parse_for_prediction(self, pdf_path: str, paper_id: Optional[str] = None):
        pass
        from prediction.pdf_content import detect_identity_artifacts
        from prediction.policy import POLICY_VERSION
        from .page_artifacts import apply_page_artifacts
        paper_id=paper_id or os.path.splitext(os.path.basename(pdf_path))[0]
        with pymupdf.open(pdf_path) as pdf:
            layout=self._parse_document(pdf,paper_id,pdf_path,[])
            identity=detect_identity_artifacts(pdf)
            if identity:
                apply_page_artifacts(pdf,identity)
                content=self._collect_pages(pdf,paper_id,pdf_path,list(layout.meta.warnings),layout.meta.page_artifacts+identity)
            else:content=copy.deepcopy(layout)
            content.meta.prediction_policy_version=POLICY_VERSION
        return layout,content

    

    def _parse_document(self, pdf, paper_id, source_path, warnings_list):
        from .page_artifacts import detect_page_artifacts, apply_page_artifacts, PREPROCESSING_VERSION
        artifacts = detect_page_artifacts(pdf)
        apply_page_artifacts(pdf, artifacts)
        return self._collect_pages(pdf,paper_id,source_path,warnings_list,artifacts)

    def _collect_pages(self,pdf,paper_id,source_path,warnings_list,artifacts):
        from .page_artifacts import PREPROCESSING_VERSION
        pages: List[ParsedPage] = []
        for page_idx in range(pdf.page_count):
            page = pdf.load_page(page_idx)
            try:
                pages.append(self._parse_page(page, page_idx, paper_id, warnings_list))
            except Exception as exc:
                msg = f"page {page_idx} 解析失败: {exc}"
                logger.warning("%s (%s)", msg, paper_id)
                warnings_list.append(msg)
                pages.append(ParsedPage(page_idx=page_idx, width=0, height=0))

        doc = ParsedDocument(
            paper_id=paper_id,
            source_path=source_path,
            n_pages=len(pages),
            pages=pages,
        )
        doc.meta.library_version = pymupdf.__version__
        doc.meta.warnings = warnings_list
        doc.meta.preprocessing_version = PREPROCESSING_VERSION
        doc.meta.page_artifacts = artifacts
        from .unicode_repair import repair_document
        return repair_document(doc)

    def _parse_page(self, page, page_idx: int, paper_id: str, warnings) -> ParsedPage:
        rect = page.rect
        parsed = ParsedPage(page_idx=page_idx, width=rect.width, height=rect.height)

        
        if self.config.detect_tables:
            parsed.table_blocks = self._extract_tables(page, page_idx, warnings)

        
        parsed.text_blocks = self._extract_text(page, page_idx, parsed.table_blocks)

        
        if self.config.extract_images:
            parsed.image_blocks = self._extract_images(page, page_idx, paper_id)

        
        try:
            from .page_artifacts import visible_vector_regions
            parsed.vector_regions = [BoundingBox(*r) for r in visible_vector_regions(page)
                                     if r.width >= 36 and r.height >= 36
                                     and not any(r.intersects(pymupdf.Rect(t.bbox.to_list()))
                                                 for t in parsed.table_blocks if any(any(c for c in row) for row in t.cells))]
        except Exception as exc:
            warnings.append(f"page {page_idx}: vector region extraction incomplete: {exc}")

        return parsed

    

    def _extract_text(self, page, page_idx, table_blocks) -> List[TextBlock]:
        raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
        blocks: List[TextBlock] = []
        ti = 0
        for b in raw.get("blocks", []):
            if b.get("type") != 0:  
                continue
            bbox = BoundingBox(*b["bbox"])
            text_parts, sizes, lines = [], [], []
            for line in b.get("lines", []):
                line_text = "".join(
                    s["text"] for s in line.get("spans", [])
                ).strip()
                if line_text:
                    text_parts.append(line_text)
                    sizes.extend(s["size"] for s in line.get("spans", []))
                    lines.append({"text": line_text, "bbox": list(line["bbox"])})
            text = "\n".join(text_parts).strip()
            if not text:
                continue
            
            if self.config.drop_text_in_tables and any(
                t.bbox.contains_center(bbox) for t in table_blocks
            ):
                continue
            blocks.append(TextBlock(
                block_id=f"t{page_idx}_{ti}",
                page_idx=page_idx,
                bbox=bbox,
                text=text,
                avg_font_size=round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
                lines=lines,
            ))
            ti += 1
        return blocks

    

    def _extract_tables(self, page, page_idx, warnings) -> List[TableBlock]:
        
        out: List[TableBlock] = []
        try:
            from .page_artifacts import visible_drawings
            tabs = page.find_tables(paths=visible_drawings(page))
            for bi, tab in enumerate(tabs.tables):
                confidence = getattr(tab, "confidence", 1.0)
                if confidence < self.config.table_confidence_thresh:
                    continue
                try:
                    cells = [[(c or "").strip() for c in row] for row in tab.extract()]
                except Exception:
                    cells = []
                out.append(TableBlock(
                    block_id=f"b{page_idx}_{bi}",
                    page_idx=page_idx,
                    bbox=BoundingBox(*tab.bbox),
                    n_rows=tab.row_count, n_cols=tab.col_count,
                    cells=cells,
                    extraction_confidence=round(float(confidence), 3),
                ))
        except Exception as exc:
            warnings.append(f"page {page_idx} 表格检测失败: {exc}")

        
        if self.config.three_line_fallback and not out:
            try:
                out = self._extract_threeline_tables(page, page_idx)
            except Exception as exc:
                warnings.append(f"page {page_idx} 三线表兜底失败: {exc}")
        return out

    def _hline_clusters(self, page) -> List[List[tuple]]:
        pass
        lines = []
        from .page_artifacts import visible_drawings
        for d in visible_drawings(page):
            for it in d["items"]:
                if it[0] == "l":
                    p1, p2 = it[1], it[2]
                    if abs(p1.y - p2.y) < 1.0 and abs(p2.x - p1.x) > 30:
                        lines.append((p1.y, min(p1.x, p2.x), max(p1.x, p2.x)))
                elif it[0] == "re":
                    r = it[1]
                    if r.height < 2.0 and r.width > 30:
                        lines.append((r.y0, r.x0, r.x1))
        lines.sort()
        clusters: List[List[tuple]] = []
        for ln in lines:
            if clusters and ln[0] - clusters[-1][-1][0] <= self.config.threeline_gap_tol:
                clusters[-1].append(ln)
            else:
                clusters.append([ln])
        return clusters

    def _extract_threeline_tables(self, page, page_idx) -> List[TableBlock]:
        pass
        out: List[TableBlock] = []
        for ci, cluster in enumerate(self._hline_clusters(page)):
            ys = [c[0] for c in cluster]
            if len(ys) < 2:                      
                continue
            y0, y1 = ys[0], ys[-1]
            if y1 - y0 < self.config.threeline_min_height:
                continue
            x0 = min(c[1] for c in cluster)
            x1 = max(c[2] for c in cluster)
            bbox = BoundingBox(x0, y0, x1, y1)

            clip = pymupdf.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2)
            words = [w for w in page.get_text("words", clip=clip) if w[4].strip()]

            
            rows: List[List[tuple]] = []
            for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
                cy = (w[1] + w[3]) / 2
                if rows and abs(cy - rows[-1][0]) < 3.0:
                    rows[-1][1].append(w)
                else:
                    rows.append([cy, [w]])

            
            col_intervals: List[List[float]] = []   
            row_cells: List[List[str]] = []
            for _, ws in rows:
                ws.sort(key=lambda w: w[0])
                cells, cur, last_x1 = [], [], None
                for w in ws:
                    if last_x1 is not None and w[0] - last_x1 > self.config.cell_gap_thresh:
                        cells.append(cur); cur = []
                    cur.append(w[4]); last_x1 = w[2]
                cells.append(cur)
                row_cells.append([" ".join(c) for c in cells])
                for c, w in zip(cells, []):  
                    pass
                
                col_idx = 0
                intervals = []
                cur_w = [ws[0]]; last_x1 = ws[0][2]
                for w in ws[1:]:
                    if w[0] - last_x1 > self.config.cell_gap_thresh:
                        intervals.append(cur_w); cur_w = []
                    cur_w.append(w); last_x1 = w[2]
                intervals.append(cur_w)
                for iv in intervals:
                    ix0 = min(w[0] for w in iv); ix1 = max(w[2] for w in iv)
                    for col in col_intervals:
                        if not (ix1 < col[0] or ix0 > col[1]):   
                            col[0] = min(col[0], ix0); col[1] = max(col[1], ix1)
                            break
                    else:
                        col_intervals.append([ix0, ix1])

            n_cols = max(len(r) for r in row_cells) if row_cells else 0
            out.append(TableBlock(
                block_id=f"b{page_idx}_f{ci}",
                page_idx=page_idx,
                bbox=bbox,
                n_rows=len(row_cells),
                n_cols=n_cols,
                cells=row_cells,
                extraction_confidence=self.config.fallback_confidence,
            ))
        return out
    

    def _extract_images(self, page, page_idx, paper_id) -> List[ImageBlock]:
        page_area = page.rect.width * page.rect.height
        blocks: List[ImageBlock] = []
        seen: set = set()
        ii = 0
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                rects = page.get_image_rects(xref)
            except Exception:
                rects = []
            if not rects:  
                continue
            bbox = BoundingBox(*rects[0])
            if bbox.area / page_area < self.config.min_image_area_frac:
                continue

            pix_w = pix_h = 0
            rel_path: Optional[str] = None
            quality = 1.0
            try:
                
                img_dict = page.parent.extract_image(xref)
                pix_w, pix_h = img_dict["width"], img_dict["height"]
                if self.config.image_dir:
                    rel_path = self._save_image(img_dict, paper_id,
                                                page_idx, ii, bbox)
                quality = self._quality_score(bbox, pix_w, pix_h)
            except Exception:
                
                if self.config.image_dir:
                    rel_path, pix_w, pix_h = self._render_clip(
                        page, bbox, paper_id, page_idx, ii
                    )
                    quality = self._quality_score(bbox, pix_w, pix_h)

            blocks.append(ImageBlock(
                block_id=f"i{page_idx}_{ii}",
                page_idx=page_idx,
                bbox=bbox,
                image_path=rel_path,
                pixel_width=pix_w,
                pixel_height=pix_h,
                quality_score=round(quality, 3),
            ))
            ii += 1
        return blocks

    def _quality_score(self, bbox: BoundingBox, pix_w: int, pix_h: int) -> float:
        pass
        if bbox.width <= 0 or bbox.height <= 0:
            return 0.0
        dpi_w = pix_w / (bbox.width / 72.0)
        dpi_h = pix_h / (bbox.height / 72.0)
        eff_dpi = min(dpi_w, dpi_h)
        return min(1.0, eff_dpi / self.config.quality_ref_dpi)

    def _save_image(self, img_dict, paper_id, page_idx, ii, bbox) -> str:
        ext = img_dict.get("ext", "png")
        fname = f"{paper_id}_p{page_idx}_i{ii}_{int(bbox.x0)}_{int(bbox.y0)}.{ext}"
        fpath = os.path.join(self.config.image_dir, fname)
        with open(fpath, "wb") as f:
            f.write(img_dict["image"])
        return fpath

    def _render_clip(self, page, bbox, paper_id, page_idx, ii):
        pass
        zoom = self.config.image_dpi / 72.0
        mat = pymupdf.Matrix(zoom, zoom)
        clip = pymupdf.Rect(*bbox.to_list())
        pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
        fname = f"{paper_id}_p{page_idx}_i{ii}_clip.png"
        fpath = os.path.join(self.config.image_dir, fname)
        pix.save(fpath)
        return fpath, pix.width, pix.height
