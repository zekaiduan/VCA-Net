




import argparse
from collections import Counter
import hashlib,json,os
from pathlib import Path
import subprocess,sys,time

os.environ['CUDA_VISIBLE_DEVICES']='-1'
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[_key]='1'


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def one(row,out):
    from pdf_parsing import PDFParser,ParserConfig
    from prediction.policy import POLICY_VERSION,measurement_source,STATUS,IDENTITY
    from agent_parsing.document import source_from_parsed
    from compliance import measure_document
    import pymupdf
    start=time.monotonic();before=digest(row['manuscript_path'])
    layout,content=PDFParser(ParserConfig(drop_text_in_tables=False)).parse_for_prediction(row['manuscript_path'],row['paper_id'])
    source=source_from_parsed(content);raw=source_from_parsed(layout)
    measured=measure_document(measurement_source(raw),layout)
    private=[x for x in content.meta.page_artifacts if x['kind'].startswith('prediction_')]
    protected=0;lost=[]
    normalized=' '.join(source.text.split())
    
    
    for page in layout.pages:
        boxes=[pymupdf.Rect(a['bbox']) for a in private if a['page']==page.page_idx+1]
        for block in page.text_blocks:
            for line in block.lines:
                text=line['text'].strip();box=pymupdf.Rect(line['bbox'])
                if len(text)<35 or sum(c.isalpha() for c in text)<20:continue
                if any(box.intersects(b) for b in boxes):continue
                protected+=1
                if ' '.join(text.split()) not in normalized:lost.append({'page':page.page_idx+1,'text':text,'bbox':list(box)})
    
    body=source.text.split('REFERENCES',1)[0]
    hits=[{'kind':kind,'text':s.text} for s in source.spans if s.text in body
          for kind,pat in [('status',STATUS),('identity',IDENTITY)] if pat.search(s.text)]
    after=digest(row['manuscript_path'])
    result={'paper_id':row['paper_id'],'prediction_policy_version':POLICY_VERSION,
            'device':'cpu','llm_calls':0,'encoder_calls':0,'source_sha256_before':before,'source_sha256_after':after,
            'pages_layout':layout.n_pages,'pages_content':content.n_pages,
            'body_pages':measured['values'].get('body_pages'),
            'artifact_counts':dict(Counter(x['kind'] for x in content.meta.page_artifacts)),
            'explicit_identity_status_residuals':hits,'protected_prose_lines':protected,'lost_protected_prose_lines':lost,
            'warnings':content.meta.warnings,'seconds':time.monotonic()-start,
            'limitations':'Explicit-pattern and region checks; not exhaustive author-name OCR or proof against every version proxy.'}
    
    Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    Path(out).with_suffix('.content.txt').write_text(source.text,encoding='utf-8')
    Path(out).with_suffix('.identity_audit.json').write_text(json.dumps(private,ensure_ascii=False,indent=2),encoding='utf-8')
    if before!=after or hits or lost:raise RuntimeError('CPU identity/prose/source regression: inspect '+str(out))


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest');p.add_argument('--out-dir')
    p.add_argument('--one-row');p.add_argument('--one-out');p.add_argument('--timeout',type=int,default=240)
    a=p.parse_args()
    if a.one_row:one(json.loads(Path(a.one_row).read_text(encoding='utf-8')),a.one_out);return
    rows=json.loads(Path(a.manifest).read_text(encoding='utf-8'));out=Path(a.out_dir).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty audit output directory')
    out.mkdir(parents=True,exist_ok=True);records=[]
    for i,row in enumerate(rows,1):
        stem=out/f'{i:03}';request=stem.with_suffix('.input.json');target=stem.with_suffix('.json')
        request.write_text(json.dumps(row),encoding='utf-8')
        try:
            with stem.with_suffix('.log').open('w') as log:
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--one-row',str(request),'--one-out',str(target)],
                    stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout,env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1])))
            if proc.returncode:raise RuntimeError('Child failed; inspect '+str(stem.with_suffix('.log')))
            records.append(json.loads(target.read_text(encoding='utf-8')))
        except Exception as exc:records.append({'paper_id':row['paper_id'],'error':str(exc)})
        print(json.dumps({'progress':[i,len(rows)],'paper':row['paper_id'],'error':records[-1].get('error')}),flush=True)
    good=[r for r in records if 'error' not in r]
    result={'n':len(rows),'completed':len(good),'errors':[r for r in records if 'error' in r],
            'device':'cpu','llm_calls':0,'encoder_calls':0,
            'unchanged_source_pdfs':all(r['source_sha256_before']==r['source_sha256_after'] for r in good),
            'protected_prose_lines':sum(r['protected_prose_lines'] for r in good),
            'lost_protected_prose_lines':sum(len(r['lost_protected_prose_lines']) for r in good),
            'explicit_identity_status_residuals':sum(len(r['explicit_identity_status_residuals']) for r in good)}
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    if result['errors']:raise SystemExit(1)


if __name__=='__main__':main()
