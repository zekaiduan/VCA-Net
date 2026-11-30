




import argparse
from collections import Counter
from dataclasses import asdict
import hashlib,json,os
from pathlib import Path
import re,subprocess,sys,time

os.environ['CUDA_VISIBLE_DEVICES']='-1'
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[_key]='1'


def write_json(path,data):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)


def residuals(source):
    pass




    patterns={
        'status':r'under\s+review\s+as\s+a|published\s+as\s+(?:a\s+)?conference\s+paper|^\s*anonymous\s+authors?\s*$|\b(?:this|our)\s+(?:paper|manuscript)\s+(?:is|was|has been)\s+(?:accepted|published|rejected)\b',
        'identity_note':r'\b(?:co[ -])?corresponding\s+authors?\b|\bco[ -]first\s+authors?\b|^\s*[*∗†‡\d.\s]*(?:equal contributions?|equal advising)\s*[.;:]?\s*$',
        'email':r'[\w.+-]+\s*@\s*[\w.-]+\.[A-Za-z]{2,}',
        'link':r'https?\s*:\s*/\s*/\s*(?=(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b|(?:\d{1,3}\.){3}\d{1,3}\b|\[[0-9A-Fa-f:]+\])|www\.(?=[A-Za-z0-9])|anonymous\.4open\.science|(?:github|gitlab)\.com/',
        'anonymous_resource':r'\banonym(?:ous|ized|ised)\s+(?:source\s+)?(?:code|repository|repo|link|implementation)\b',
    }
    compiled={k:re.compile(v,re.I|re.M) for k,v in patterns.items()};found=[];references=False
    for span in source.spans:
        title=re.sub(r'^\d+(?:\.\d+)*\s+','',span.text.strip())
        if span.is_heading and re.match(r'^(references|bibliography)\b',title,re.I):references=True
        elif span.is_heading and re.match(r'^(appendix|appendices)\b',title,re.I):references=False
        if references:continue
        for kind,pattern in compiled.items():
            if pattern.search(span.text):found.append({'kind':kind,'page':span.page,'paragraph_id':span.paragraph_id,'text':span.text})
    return found


def one(row,out,cache_dir):
    from pdf_parsing.prediction_cache import parse_prediction,sha256_file
    from agent_parsing.document import source_from_parsed
    from prediction.policy import measurement_source,excluded_constraint
    from cfp_parsing.structures import constraints_from_json
    from compliance import measure_document,RuleEngine,RuleSpec
    import pymupdf
    start=time.monotonic();before=sha256_file(row['manuscript_path'])
    expected=row.get('expected_source_sha256') or row.get('sanitized_sha256')
    if expected and before!=expected:raise ValueError('Frozen source hash mismatch: '+row['paper_id'])
    layout,content,cache=parse_prediction(row['manuscript_path'],row['paper_id'],cache_dir=cache_dir)
    source=source_from_parsed(content);raw=source_from_parsed(layout)
    audit=json.loads(Path(row['sanitization_audit']).read_text(encoding='utf-8')) if row.get('sanitization_audit') else None
    measured=measure_document(measurement_source(raw),layout,audit)
    cs_data=json.loads(Path(row['cfp_cache']).read_text(encoding='utf-8'))
    constraints=constraints_from_json(cs_data['constraints'] if isinstance(cs_data,dict) else cs_data)
    constraints=[c for c in constraints if not excluded_constraint(c)]
    specs=[RuleSpec(**s) for s in json.loads(Path(row['rule_specs']).read_text(encoding='utf-8'))] if row.get('rule_specs') else []
    specs=[s for s in specs if s.constraint_id in {c.constraint_id for c in constraints}]
    gate=RuleEngine(specs).evaluate(constraints,measured)
    edits=[x for x in content.meta.page_artifacts if x['kind'].startswith('prediction_')]
    protected=0;lost=[];normalized=' '.join(source.text.split())
    for page in layout.pages:
        boxes=[pymupdf.Rect(a['bbox']) for a in edits if a['page']==page.page_idx+1]
        for block in page.text_blocks:
            for line in block.lines:
                text=line['text'].strip();box=pymupdf.Rect(line['bbox'])
                if len(text)<35 or sum(c.isalpha() for c in text)<20:continue
                if any(box.intersects(b) for b in boxes):continue
                protected+=1
                if ' '.join(text.split()) not in normalized:lost.append({'page':page.page_idx+1,'text':text,'bbox':list(box)})
    candidates=residuals(source);after=sha256_file(row['manuscript_path'])
    ready=before==after and not candidates and not lost
    result={**{k:row.get(k) for k in ('paper_id','year','label','split','family_id','selection_reason')},
            'cache':cache,'source_sha256_before':before,'source_sha256_after':after,
            'audit_passed':ready,'ready_for_features':ready,'residual_candidates':candidates,
            'orphaned_link_marker_lines':sum(bool(re.search(r'https?\s*:\s*$',line,re.I)) or line.strip()=='//' for line in source.text.splitlines()),
            'protected_prose_lines':protected,'lost_protected_prose':lost,'source_complete':source.complete,
            'pages':content.n_pages,'text_blocks':content.n_text_blocks,'tables':content.n_table_blocks,
            'images':content.n_image_blocks,'artifact_counts':dict(Counter(x['kind'] for x in content.meta.page_artifacts)),
            'measurements':measured,'checks':[asdict(c) for c in gate.checks],
            'desk_rejected':gate.rejected,'needs_review':gate.needs_review or not source.complete,
            'seconds':time.monotonic()-start,'llm_calls':0,'encoder_calls':0,'device':'cpu',
            'limitations':'Explicit-pattern review only; not exhaustive author-name NER/OCR or proof against all version proxies.'}
    write_json(out,result)
    Path(out).with_suffix('.content.txt').write_text(source.text,encoding='utf-8')
    write_json(Path(out).with_suffix('.identity_audit.json'),edits)
    write_json(str(cache['path'])+'.audit.json',{'cache_sha256':cache['cache_sha256'],'audit_passed':ready,
        'report':str(Path(out).resolve()),'residual_count':len(candidates),'lost_prose_count':len(lost)})
    if not ready:raise ValueError('Audit needs inspection; see '+str(out))


def summarize(rows,records,out,started,state):
    good=[r for r in records if not r.get('error') and r.get('audit_passed')]
    checked=[r for r in records if 'source_sha256_after' in r]
    summary={'state':state,'n':len(rows),'processed':len(records),'passed':len(good),
        'issues':[{'paper_id':r['paper_id'],'error':r.get('error'),'residual_candidates':r.get('residual_candidates',[]),
                   'lost_protected_prose':r.get('lost_protected_prose',[])} for r in records if r not in good],
        'strata':dict(Counter(str((r.get('year'),r.get('label'),r.get('split'))) for r in good)),
        'source_pdfs_unchanged':all(r['source_sha256_before']==r['source_sha256_after'] for r in checked),
        'protected_prose_lines':sum(r.get('protected_prose_lines',0) for r in checked),
        'lost_protected_prose_lines':sum(len(r.get('lost_protected_prose',[])) for r in checked),
        'parse_cache_hits':sum(bool(r.get('cache',{}).get('hit')) for r in records),
        'cache_bytes':sum(Path(r['cache']['path']).stat().st_size for r in good),
        'elapsed_seconds':time.monotonic()-started,'llm_calls':0,'encoder_calls':0,'device':'cpu'}
    write_json(out/'status.json',summary);write_json(out/'manifest.cached.json',[
        {**{k:v for k,v in r.items() if k!='_cache_dir'},'pdf_cache_dir':str(Path(r['_cache_dir']).resolve()),'cpu_audit_path':str(out/f'{i:03}.json')}
        for i,r in enumerate(rows,1) if r['paper_id'] in {x['paper_id'] for x in good}])
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest');p.add_argument('--out-dir');p.add_argument('--cache-dir',required=True)
    p.add_argument('--one-row');p.add_argument('--one-out');p.add_argument('--timeout',type=int,default=420);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.one_row:one(json.loads(Path(a.one_row).read_text(encoding='utf-8')),a.one_out,a.cache_dir);return
    rows=json.loads(Path(a.manifest).read_text(encoding='utf-8'));out=Path(a.out_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Input manifest must be nonempty')
    if len({r['paper_id'] for r in rows})!=len(rows):raise ValueError('Duplicate input paper IDs')
    frozen=out/'frozen_inputs.json';bytes_in=Path(a.manifest).read_bytes()
    if frozen.exists():
        if not a.resume or frozen.read_bytes()!=bytes_in:raise ValueError('Output exists or frozen manifest changed; use a new directory')
    else:frozen.write_bytes(bytes_in)
    records=[];started=time.monotonic()
    for i,original in enumerate(rows,1):
        row=dict(original);row['_cache_dir']=a.cache_dir
        request=out/f'{i:03}.input.json';target=out/f'{i:03}.json';write_json(request,row)
        try:
            with (out/f'{i:03}.log').open('w',encoding='utf-8') as log:
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--one-row',str(request),
                    '--one-out',str(target),'--cache-dir',a.cache_dir],stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout,
                    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1])))
            r=json.loads(target.read_text(encoding='utf-8')) if target.exists() else {'paper_id':row['paper_id']}
            if proc.returncode:r['error']='Child returned '+str(proc.returncode)+'; inspect '+str(out/f'{i:03}.log')
        except Exception as exc:r={'paper_id':row['paper_id'],'error':type(exc).__name__+': '+str(exc)}
        records.append(r)
        
        state='running' if i<len(rows) else 'complete' if all(x.get('audit_passed') and not x.get('error') for x in records) else 'needs_attention'
        enriched=[dict(x,_cache_dir=a.cache_dir) for x in rows]
        summary=summarize(enriched,records,out,started,state)
        print(json.dumps({'stage':'cpu_parse_cache','progress':[i,len(rows)],'paper':row['paper_id'],'seconds':round(r.get('seconds',0),2),
                          'cache_hit':r.get('cache',{}).get('hit'),'audit_passed':r.get('audit_passed'),'error':r.get('error')}),flush=True)
    write_json(out/'summary.json',summary)
    if summary['state']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
