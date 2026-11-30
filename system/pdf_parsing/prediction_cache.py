




from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

CACHE_SCHEMA = 1
DEPENDENCIES = (
    'pdf_parsing/prediction_cache.py', 'pdf_parsing/pdf_parser.py',
    'pdf_parsing/structures.py', 'pdf_parsing/page_artifacts.py',
    'pdf_parsing/reading_order.py', 'prediction/pdf_content.py',
    'prediction/policy.py', 'agent_parsing/document.py',
    'pdf_parsing/unicode_repair.py',
)


class ParseCacheError(ValueError):
    pass


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')


def parser_fingerprint():
    root=Path(__file__).resolve().parents[1]
    return hashlib.sha256(canonical({name:sha256_file(root/name) for name in DEPENDENCIES})).hexdigest()


def cache_identity(path,paper_id,config):
    import pymupdf
    from prediction.policy import POLICY_VERSION
    from .page_artifacts import PREPROCESSING_VERSION
    if config.image_dir is not None:
        raise ParseCacheError('Prediction caches require image_dir=None; media are cropped later from the source PDF.')
    return {'schema':CACHE_SCHEMA,'paper_id':paper_id,'source_sha256':sha256_file(path),
            'parser_fingerprint':parser_fingerprint(),'parser_config':asdict(config),
            'preprocessing_version':PREPROCESSING_VERSION,'prediction_policy_version':POLICY_VERSION,
            'pymupdf_version':pymupdf.__version__}


def _validate(views,identity,path):
    from .structures import document_from_dict
    try:
        layout,content=(document_from_dict(views[k]) for k in ('layout','content'))
        for doc in (layout,content):
            if doc.paper_id!=identity['paper_id'] or doc.meta.preprocessing_version!=identity['preprocessing_version']:
                raise ParseCacheError('Parsed document identity/version mismatch.')
            if doc.n_pages!=len(doc.pages) or [p.page_idx for p in doc.pages]!=list(range(doc.n_pages)):
                raise ParseCacheError('Invalid cached page sequence.')
            doc.source_path=str(Path(path).resolve())
        if content.meta.prediction_policy_version!=identity['prediction_policy_version'] or layout.n_pages!=content.n_pages:
            raise ParseCacheError('Parsed views have incompatible policy/page count.')
        return layout,content
    except (KeyError,TypeError) as exc:
        raise ParseCacheError('Invalid parse cache structure.') from exc


def parse_prediction(path,paper_id,config=None,cache_dir=None):
    pass





    from .pdf_parser import PDFParser,ParserConfig
    from .structures import document_to_dict
    config=config or ParserConfig(drop_text_in_tables=False)
    directory=cache_dir or os.getenv('VCA_PDF_CACHE_DIR')
    if not directory:
        layout,content=PDFParser(config).parse_for_prediction(str(path),paper_id)
        return layout,content,{'hit':False,'path':None}
    identity=cache_identity(path,paper_id,config)
    key=hashlib.sha256(canonical(identity)).hexdigest()
    folder=Path(directory).expanduser().resolve()/key[:2]
    target=folder/(key+'.json.gz')
    if target.is_file():
        try:
            data=json.loads(gzip.decompress(target.read_bytes()))
            if data.get('identity')!=identity:raise ParseCacheError('Parse cache key/identity mismatch.')
            views=data['views']
            if hashlib.sha256(canonical(views)).hexdigest()!=data.get('views_sha256'):
                raise ParseCacheError('Parse cache payload checksum mismatch.')
            layout,content=_validate(views,identity,path)
            audit_path=Path(str(target)+'.audit.json')
            if audit_path.exists():
                audit=json.loads(audit_path.read_text(encoding='utf-8'))
                if audit.get('cache_sha256')!=sha256_file(target) or not audit.get('audit_passed'):
                    raise ParseCacheError('CPU audit did not pass for this cache.')
        except (OSError,EOFError,ValueError,KeyError) as exc:
            raise ParseCacheError('Invalid parse cache; preserve it for inspection: '+str(target)) from exc
        return layout,content,{'hit':True,'path':str(target),'identity':identity,'cache_sha256':sha256_file(target)}
    layout,content=PDFParser(config).parse_for_prediction(str(path),paper_id)
    if sha256_file(path)!=identity['source_sha256']:
        raise ParseCacheError('Source PDF changed during parsing; no cache written.')
    views={'layout':document_to_dict(layout),'content':document_to_dict(content)}
    _validate(views,identity,path)
    payload={'identity':identity,'views_sha256':hashlib.sha256(canonical(views)).hexdigest(),'views':views}
    packed=gzip.compress(canonical(payload),compresslevel=6,mtime=0)
    folder.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix='.parse-',suffix='.tmp',dir=folder)
    try:
        with os.fdopen(fd,'wb') as f:f.write(packed)
        os.replace(temporary,target)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    return layout,content,{'hit':False,'path':str(target),'identity':identity,'cache_sha256':sha256_file(target)}
