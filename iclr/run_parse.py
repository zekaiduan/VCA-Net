


from pdf_parsing import PDFParser, ParserConfig, save_document
import sys, pymupdf
print(sys.executable, pymupdf.__version__)



PDF_PATH = r"D:\vca_net\vca_net\data\raw\pdfs\test.pdf"
CACHE_DIR = r"D:\vca_net\vca_net\cache\parsed"
IMAGE_DIR = r"D:\vca_net\vca_net\cache\images"

cfg = ParserConfig(image_dir=IMAGE_DIR)
parser = PDFParser(cfg)
doc = parser.parse(PDF_PATH)                      

if doc.n_text_blocks == 0 and not doc.meta.warnings:
    raise RuntimeError("无文本内容，疑似损坏或纯扫描件")

save_document(doc, CACHE_DIR)

print(f"解析完成: {doc.n_pages}页, "
      f"{doc.n_text_blocks}文本块, "
      f"{doc.n_image_blocks}图, "
      f"{doc.n_table_blocks}表")
print("warnings:", doc.meta.warnings)
print("全文预览:", doc.full_text()[:300])