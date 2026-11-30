




import argparse
from collections import Counter
from dataclasses import asdict
import hashlib,json,multiprocessing as mp,os
from pathlib import Path
import shutil,subprocess,sys,time,traceback

os.environ['CUDA_VISIBLE_DEVICES']='-1'
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[_k]='1'
from .legacy_quality import audit_input,digest
ACTIVE_RUN=None


def write(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)


def validate_membership(original,current):
    fields=('paper_id','family_id','year','venue','label','split')
    if [tuple(r.get(k) for k in fields) for r in original]!=[tuple(r.get(k) for k in fields) for r in current]:
        raise ValueError('Paper membership, labels or partitions changed')


def compact(record):
    return {k:record.get(k) for k in ('paper_id','audit_passed','ready_for_features','source_complete','seconds','error',
        'source_sha256_before','source_sha256_after','protected_prose_lines','desk_rejected','needs_review')} | {
        'cache_path':record.get('cache',{}).get('path'),'cache_hit':record.get('cache',{}).get('hit'),
        'lost_prose':len(record.get('lost_protected_prose',[])),'residuals':len(record.get('residual_candidates',[]))}


def fork_one(row,out,cache,log):
    with open(log,'w') as f:
        os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
        try:
            from .prepare_pdf_cache_cpu import one
            one(row,out,cache)
        except BaseException:
            traceback.print_exc();raise SystemExit(1)


def quality_child(row,folder,target,context,log):
    with open(log,'w') as f:
        os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
        try:
            quality=audit_input(row,folder);quality['context']=context;write(target,quality)
        except BaseException:
            traceback.print_exc();raise SystemExit(1)


def check_space(folder,status):
    if shutil.disk_usage(folder).free<2*1024**3:
        status.update(state='waiting_for_space',reason='Less than 2 GiB free; resume after making space')
        write(folder/'status.json',status);raise SystemExit(2)


def run_one(row,out,cache,log,timeout,use_fork):
    if use_fork:
        p=mp.get_context('fork').Process(target=fork_one,args=(row,str(out),cache,str(log)))
        p.start();p.join(timeout)
        if p.is_alive():
            p.terminate();p.join(10)
            if p.is_alive():p.kill();p.join()
            return {'paper_id':row['paper_id'],'error':'PDF worker timed out'}
        code=p.exitcode
    else:
        with log.open('w') as f:
            try:
                proc=subprocess.run([sys.executable,'-m','experiments.prepare_pdf_cache_cpu','--one-row',
                    str(out.with_suffix('.input.json')),'--one-out',str(out),'--cache-dir',cache],
                    stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
                code=proc.returncode
            except subprocess.TimeoutExpired:return {'paper_id':row['paper_id'],'error':'PDF worker timed out'}
    record=json.loads(out.read_text(encoding='utf-8')) if out.exists() else {'paper_id':row['paper_id']}
    if code:record['error']='PDF worker exited '+str(code)+'; see '+str(log)
    return record


def verified_previous(row,path,cache):
    pass
    from unittest.mock import patch
    from pdf_parsing.prediction_cache import parse_prediction
    if not path or not path.is_file() or row.get('input_quality_hold'):return None
    record=json.loads(path.read_text(encoding='utf-8'))
    if record.get('paper_id')!=row['paper_id'] or not record.get('audit_passed') or record.get('error'):return None
    expected=row.get('expected_source_sha256') or row.get('sanitized_sha256')
    if record.get('source_sha256_after')!=expected:return None
    with patch('pdf_parsing.pdf_parser.PDFParser.parse_for_prediction',side_effect=ValueError('Cache miss during reuse check')):
        _,_,info=parse_prediction(row['manuscript_path'],row['paper_id'],cache_dir=cache)
    if not info['hit'] or record['cache']['cache_sha256']!=info['cache_sha256']:return None
    record['cache']=info;record['reuse_report']=str(path.resolve());return record


def main():
    global ACTIVE_RUN
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--groups',required=True)
    p.add_argument('--run-dir',required=True);p.add_argument('--cache-dir',required=True);p.add_argument('--reuse-dir')
    p.add_argument('--timeout',type=int,default=600);p.add_argument('--resume',action='store_true')
    p.add_argument('--quality-timeout',type=int,default=240)
    p.add_argument('--limit',type=int);p.add_argument('--no-fork',action='store_true');a=p.parse_args()
    folder=Path(a.run_dir).resolve();folder.mkdir(parents=True,exist_ok=True);ACTIVE_RUN=folder
    rows=json.loads(Path(a.manifest).read_text(encoding='utf-8'));groups=json.loads(Path(a.groups).read_text(encoding='utf-8'))
    if not rows or len({r['paper_id'] for r in rows})!=len(rows):raise ValueError('Expected nonempty unique paper IDs')
    if a.limit:rows=rows[:a.limit]
    ids={r['paper_id'] for r in rows}
    if a.limit:groups={k:[r for r in v if r['paper_id'] in ids] for k,v in groups.items()}
    originals={r['paper_id']:r for r in rows}
    for group in groups.values():
        for r in group:
            matched=originals.get(r['paper_id'])
            if matched is None:raise ValueError('Split contains a paper outside the frozen inputs')
            validate_membership([r],[matched])
    config={'input_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
            'code':{n:digest(Path(__file__).parent/n) for n in ['full_cpu_cache.py','legacy_quality.py']},
            'cache_dir':str(Path(a.cache_dir).resolve()),'n':len(rows)}
    settings=folder/'settings.json'
    if settings.exists():
        if not a.resume or json.loads(settings.read_text())!=config:raise ValueError('Run/config changed; use a new directory')
    else:write(settings,config)
    for name in ('quality','papers'): (folder/name).mkdir(exist_ok=True)
    attempt_start=time.time();clock_file=folder/'run_clock.json'
    if not clock_file.exists():write(clock_file,{'first_started':attempt_start})
    start=json.loads(clock_file.read_text())['first_started']
    use_fork=not a.no_fork and 'fork' in mp.get_all_start_methods()
    if use_fork:
        import pymupdf,agent_parsing.document
    status={'state':'running','phase':'input_quality','total':len(rows),'quality_processed':0,
        'quality_repaired':0,'quality_held':0,'processed':0,'ready':0,'cached_but_held':0,'failed':0,'reused':0,'started':start}
    write(folder/'status.json',status);prepared=[]
    for i,row in enumerate(rows,1):
        check_space(folder,status)
        status.update(current_paper=row['paper_id'],current_index=i,current_started=time.time());write(folder/'status.json',status)
        qdir=folder/'quality'/f'{i:05}';qdir.mkdir(exist_ok=True);target=qdir/'result.json'
        context={'paper_id':row['paper_id'],'source':row['manuscript_path'],'expected':row.get('expected_source_sha256') or row.get('sanitized_sha256'),
                 'audit_sha256':digest(row['sanitization_audit']) if row.get('sanitization_audit') else None}
        try:
            if target.exists():
                quality=json.loads(target.read_text(encoding='utf-8'))
                if quality.get('context')!=context:raise ValueError('Quality checkpoint belongs to different source')
            else:
                raw_audit=json.loads(Path(row['sanitization_audit']).read_text(encoding='utf-8')) if row.get('sanitization_audit') else {}
                private=any(e.get('rule')=='private_section' for e in raw_audit.get('events',[]))
                if use_fork and private:
                    proc=mp.get_context('fork').Process(target=quality_child,args=(row,str(qdir),str(target),context,str(qdir/'audit.log')))
                    proc.start();proc.join(a.quality_timeout)
                    if proc.is_alive():
                        proc.terminate();proc.join(10)
                        if proc.is_alive():proc.kill();proc.join()
                        raise TimeoutError('Private-section audit timed out')
                    if proc.exitcode:raise ValueError('Private-section audit worker failed; see '+str(qdir/'audit.log'))
                    quality=json.loads(target.read_text(encoding='utf-8'))
                else:
                    quality=audit_input(row,qdir);quality['context']=context;write(target,quality)
        except Exception as exc:
            quality={'state':'needs_review','reason':type(exc).__name__+': '+str(exc),'row':dict(row,input_quality_hold=True),'context':context}
            write(target,quality)
        current=dict(quality['row'],source_quality_audit=str(target.resolve()),pdf_cache_dir=config['cache_dir'])
        if quality['state']=='needs_review':current['input_quality_hold']=True
        validate_membership([row],[current]);prepared.append(current)
        status['quality_processed']=i;status['quality_repaired']+=quality['state']=='repaired';status['quality_held']+=bool(current.get('input_quality_hold'))
        status['elapsed_seconds']=time.time()-start;write(folder/'status.json',status)
        if i%25==0 or i==len(rows):
            print(json.dumps({k:status[k] for k in ('phase','total','quality_processed','quality_repaired','quality_held')}),flush=True)
    write(folder/'inputs.quality_checked.json',prepared)
    by_id={r['paper_id']:r for r in prepared};splits=folder/'splits';splits.mkdir(exist_ok=True)
    for group,values in groups.items():
        updated=[by_id[r['paper_id']] for r in values];validate_membership(values,updated)
        write(splits/({'evaluation':'test'}.get(group,group)+'.json'),updated)
    prior={}
    if a.reuse_dir:
        for path in Path(a.reuse_dir).glob('*.json'):
            if not path.stem.isdigit():continue
            r=json.loads(path.read_text(encoding='utf-8'));prior[r['paper_id']]=path
    if use_fork:
        import pymupdf,gc
        pymupdf.TOOLS.store_shrink(100);gc.collect()
        
        import compliance,agent_parsing.document
    status.update(phase='parse_cache',fork_workers=use_fork);write(folder/'status.json',status)
    failures=[];ready_ids=set();journal=folder/'progress.jsonl'
    with journal.open('a',encoding='utf-8',buffering=1) as log:
        for i,row in enumerate(prepared,1):
            check_space(folder,status)
            status.update(current_paper=row['paper_id'],current_index=i,current_started=time.time());write(folder/'status.json',status)
            out=folder/'papers'/f'{i:05}.json';input_path=out.with_suffix('.input.json');write(input_path,row)
            previous=out if out.exists() else prior.get(row['paper_id']);reused=False
            try:
                record=verified_previous(row,previous,config['cache_dir'])
            except Exception:record=None
            if record is not None:
                reused=True;write(out,record)
            else:
                record=run_one(row,out,config['cache_dir'],out.with_suffix('.log'),a.timeout,use_fork)
            if row.get('input_quality_hold') and record.get('cache',{}).get('path'):
                record['ready_for_features']=False;record['input_quality_hold']=True
                side=Path(record['cache']['path']+'.audit.json')
                write(side,{'cache_sha256':record['cache']['cache_sha256'],'audit_passed':False,
                    'reason':'Source input needs quality review','quality_report':row['source_quality_audit']})
                write(out,record)
            entry=compact(record);entry['index']=i;entry['reused_report']=reused
            is_ready=bool(record.get('audit_passed') and not record.get('error') and not row.get('input_quality_hold'))
            if is_ready:status['ready']+=1;ready_ids.add(row['paper_id'])
            elif row.get('input_quality_hold') and record.get('cache',{}).get('path'):status['cached_but_held']+=1
            else:status['failed']+=1
            if not is_ready:failures.append({'paper_id':row['paper_id'],'report':str(out),'error':record.get('error'),'input_quality_hold':row.get('input_quality_hold',False)})
            status['processed']=i;status['reused']+=reused;status['remaining']=len(prepared)-i;status['elapsed_seconds']=time.time()-start
            status['attempt_elapsed_seconds']=time.time()-attempt_start
            status['current_paper']=row['paper_id'];status['issues']=failures[-20:]
            assert status['ready']+status['cached_but_held']+status['failed']==i
            write(folder/'status.json',status);log.write(json.dumps(entry,ensure_ascii=False)+'\n')
            print(json.dumps({k:status[k] for k in ('phase','processed','total','ready','cached_but_held','failed','reused','current_paper')}),flush=True)
    status['state']='complete' if status['ready']==len(prepared) else 'needs_attention'
    write(folder/'status.json',status);write(folder/'summary.json',status);write(folder/'issues.json',failures)
    write(folder/'manifest.ready.json',[r for r in prepared if r['paper_id'] in ready_ids])
    if status['state']!='complete':raise SystemExit(1)


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if ACTIVE_RUN and (ACTIVE_RUN/'status.json').exists():
            status=json.loads((ACTIVE_RUN/'status.json').read_text())
            if status.get('state') not in {'complete','needs_attention','waiting_for_space'}:
                status.update(state='failed',error=type(exc).__name__+': '+str(exc));write(ACTIVE_RUN/'status.json',status)
        raise
