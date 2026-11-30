




import argparse
from collections import Counter
from dataclasses import asdict
import hashlib,json,os
from pathlib import Path
import subprocess,sys,time

os.environ["CUDA_VISIBLE_DEVICES"]="-1"
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[_key]="1"


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def one(row,out):
    import pymupdf
    from pdf_parsing import PDFParser,ParserConfig
    from pdf_parsing.page_artifacts import preprocessing_summary
    from agent_parsing.document import source_from_parsed
    from cfp_parsing.structures import constraints_from_json
    from compliance import measure_document,RuleEngine,RuleSpec
    before=digest(row['manuscript_path']);start=time.monotonic()
    parsed=PDFParser(ParserConfig(drop_text_in_tables=False)).parse(row['manuscript_path'],row['paper_id'])
    source=source_from_parsed(parsed)
    audit=json.loads(Path(row['sanitization_audit']).read_text()) if row.get('sanitization_audit') else None
    measured=measure_document(source,parsed,audit)
    payload=json.loads(Path(row['cfp_cache']).read_text());cs=constraints_from_json(payload['constraints'] if isinstance(payload,dict) else payload)
    specs=[RuleSpec(**s) for s in json.loads(Path(row['rule_specs']).read_text())] if row.get('rule_specs') else []
    gate=RuleEngine(specs).evaluate(cs,measured)
    
    
    normalized=' '.join(source.text.split());lost=[];protected=0
    with pymupdf.open(row['manuscript_path']) as pdf:
        for i,page in enumerate(pdf):
            for block in page.get_text('dict',flags=pymupdf.TEXTFLAGS_TEXT)['blocks']:
                for line in block.get('lines',[]):
                    text=''.join(s['text'] for s in line['spans']).strip();b=line['bbox']
                    if b[0]>=.17*page.rect.width and b[2]<=.90*page.rect.width and .09*page.rect.height<b[1]<.92*page.rect.height and len(text)>=40 and sum(c.isalpha() for c in text)>=25:
                        protected+=1
                        if ' '.join(text.split()) not in normalized:lost.append({'page':i+1,'text':text,'bbox':list(b)})
    if before!=digest(row['manuscript_path']):raise RuntimeError('Original source PDF was modified')
    summary={**{k:row.get(k) for k in ('paper_id','year','label')},'device':'cpu','llm_calls':0,
             'source_sha256_before':before,'source_sha256_after':digest(row['manuscript_path']),
             'old_desk_rejected':row.get('desk_rejected'),'desk_rejected':gate.rejected,'needs_review':gate.needs_review,
             'measurements':measured,'checks':[asdict(c) for c in gate.checks],
             'layout':preprocessing_summary(parsed.meta),'text_blocks':parsed.n_text_blocks,
             'figures':parsed.n_image_blocks,'tables':parsed.n_table_blocks,
             'protected_prose_lines':protected,'lost_protected_prose':lost,
             'agent_metadata_has_artifact_trace':any(k in source.metadata for k in ('page_artifacts','excluded')),
             'seconds':time.monotonic()-start}
    Path(out).write_text(json.dumps(summary,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest');p.add_argument('--out-dir');p.add_argument('--timeout',type=int,default=180)
    p.add_argument('--one-row');p.add_argument('--one-out');a=p.parse_args()
    if a.one_row:
        one(json.loads(Path(a.one_row).read_text()),a.one_out);return
    rows=json.loads(Path(a.manifest).read_text());out=Path(a.out_dir).resolve()
    if out.exists() and any(out.iterdir()):raise RuntimeError('Use a new empty audit output directory')
    out.mkdir(parents=True,exist_ok=True);records=[]
    for i,row in enumerate(rows,1):
        name=str(i).zfill(3);request=out/(name+'.input.json');target=out/(name+'.json')
        request.write_text(json.dumps(row,ensure_ascii=False))
        try:
            with (out/(name+'.log')).open('w') as log:
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--one-row',str(request),'--one-out',str(target)],
                    stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout,env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1])))
            if proc.returncode or not target.exists():raise RuntimeError('PDF child failed; see '+str(out/(name+'.log')))
            result=json.loads(target.read_text());records.append(result)
        except Exception as exc:
            records.append({'paper_id':row['paper_id'],'error':type(exc).__name__+': '+str(exc)})
        print(json.dumps({'progress':[i,len(rows)],'paper':row['paper_id'],'error':records[-1].get('error'),
                          'body_pages':records[-1].get('measurements',{}).get('values',{}).get('main_text_pages'),
                          'desk_rejected':records[-1].get('desk_rejected')},ensure_ascii=False),flush=True)
    good=[r for r in records if 'error' not in r]
    summary={'n':len(rows),'completed':len(good),'errors':[r for r in records if 'error'in r],
             'device':'cpu','llm_calls':0,'encoder_calls':0,'source_pdfs_unchanged':all(r['source_sha256_before']==r['source_sha256_after'] for r in good),
             'lost_protected_prose_lines':sum(len(r['lost_protected_prose']) for r in good),
             'transitions':dict(Counter(str(r['old_desk_rejected'])+'->'+str(r['desk_rejected']) for r in good)),
             'unknown_pagination':sum(r['measurements']['values']['main_text_pages'] is None for r in good),
             'note':'Parsing and gate audit only; not acceptance prediction accuracy or a new training run.'}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
