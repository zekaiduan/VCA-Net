
def extract_media(path, parsed):
    from prediction.policy import POLICY_VERSION
    if getattr(parsed.meta,"prediction_policy_version",None)!=POLICY_VERSION:
        raise ValueError("Prediction media needs the scientific content view from parse_for_prediction().")
    import pymupdf
    from PIL import Image
    images, figures, tables, locations = [], [], [], []
    with pymupdf.open(path) as pdf:
        from pdf_parsing.page_artifacts import apply_page_artifacts
        apply_page_artifacts(pdf, getattr(parsed.meta, "page_artifacts", []))
        for page_data in parsed.pages:
            page = pdf[page_data.page_idx]
            table_boxes = [pymupdf.Rect(t.bbox.to_list()) for t in page_data.table_blocks
                           if t.cells and any(str(c or "").strip() for row in t.cells for c in row)]
            regions = [pymupdf.Rect(i.bbox.to_list()) for i in page_data.image_blocks]
            for rect in (pymupdf.Rect(r.to_list()) for r in page_data.vector_regions):
                
                if rect.width >= 36 and rect.height >= 36 and not any(rect.intersects(t) for t in table_boxes):
                    if not any(rect.intersects(old) for old in regions):
                        regions.append(rect)
            for k, rect in enumerate(regions):
                rect = rect & page.rect
                if rect.is_empty:
                    continue
                pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect, alpha=False)
                images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
                figures.append({"kind": "figure_region", "page": page_data.page_idx+1,
                                "identifier": f"figure_{page_data.page_idx+1}_{k}", "bbox": list(rect)})
            for t in page_data.table_blocks:
                if t.cells and any(str(c or "").strip() for row in t.cells for c in row):
                    tables.append(t.cells)
                    locations.append({"kind": "table", "page": page_data.page_idx+1,
                                      "identifier": t.block_id, "bbox": t.bbox.to_list(),
                                      "extraction_confidence": t.extraction_confidence})
    return images, tables, figures, locations
