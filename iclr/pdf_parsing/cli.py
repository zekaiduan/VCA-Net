












from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import List, Optional, Tuple

from .io_cache import save_document
from .pdf_parser import PDFParser, ParserConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("pdf_parsing.cli")


def batch_parse(
    pdf_paths: List[str],
    cache_dir: str,
    image_dir: str,
    config: Optional[ParserConfig] = None,
) -> Tuple[int, List[str]]:
    pass
    cfg = config or ParserConfig()
    cfg.image_dir = image_dir
    parser = PDFParser(cfg)
    ok, failed = 0, []
    for path in pdf_paths:
        paper_id = os.path.splitext(os.path.basename(path))[0]
        try:
            doc = parser.parse(path, paper_id=paper_id)
            if doc.n_pages == 0 or (doc.n_text_blocks == 0 and not doc.meta.warnings):
                
                raise RuntimeError("无文本内容，疑似损坏或纯扫描件")
            save_document(doc, cache_dir)
            ok += 1
            logger.info(
                "OK %s: %d页, %d文本块, %d图, %d表",
                paper_id, doc.n_pages, doc.n_text_blocks,
                doc.n_image_blocks, doc.n_table_blocks,
            )
        except Exception as exc:
            failed.append(path)
            logger.error("FAIL %s: %s", path, exc)
    return ok, failed


def main() -> int:
    ap = argparse.ArgumentParser(description="VCA-Net PDF 解析模块")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf_dir", help="PDF 目录（批量）")
    src.add_argument("--pdf_path", help="单个 PDF 路径")
    ap.add_argument("--paper_id", help="单篇解析时指定 paper_id（默认取文件名）")
    ap.add_argument("--cache_dir", default="./cache/parsed")
    ap.add_argument("--image_dir", default="./cache/images")
    ap.add_argument("--no_tables", action="store_true", help="跳过表格检测")
    args = ap.parse_args()

    if args.pdf_path:
        paths = [args.pdf_path]
    else:
        paths = sorted(
            os.path.join(args.pdf_dir, f)
            for f in os.listdir(args.pdf_dir)
            if f.lower().endswith(".pdf")
        )
    config = ParserConfig(detect_tables=not args.no_tables)

    ok, failed = batch_parse(paths, args.cache_dir, args.image_dir, config)
    logger.info("完成: 成功 %d, 失败 %d", ok, len(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())