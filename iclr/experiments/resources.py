
import gc
import json
import os
from pathlib import Path
import signal
import time
from agent_parsing.common import write_json


def all_preparation_cached(run):
    pass
    run=Path(run)
    try:
        for stage in ('pilot','full'):
            inputs=json.loads((run/stage/'frozen_inputs.json').read_text())
            for group,folder,mode in (('basic','cache_basic','basic'),('finetune','cache_agent','agent'),
                                      ('evaluation','cache_evaluation','agent')):
                expected=inputs[group]
                prepared=json.loads((run/stage/folder/'manifest.prepared.json').read_text())
                if not expected:return False
                by_id={r['paper_id']:r for r in prepared}
                from .paper_errors import read_list, failure_matches, enabled
                failures = {r['paper_id']: r for r in read_list(run/stage/folder/'skipped_papers.json')}
                if enabled('VCA_RETRY_FAILED_PAPERS', False) and failures:return False
                if (len(by_id)!=len(prepared) or set(by_id)&set(failures)
                        or set(by_id)|set(failures)!={r['paper_id'] for r in expected}):return False
                for source in expected:
                    if source['paper_id'] in failures:
                        if not failure_matches(failures[source['paper_id']], source, mode, group=='finetune'):return False
                        continue
                    row=by_id[source['paper_id']]
                    from pdf_parsing.versioning import require_current_provenance
                    require_current_provenance(row.get('provenance',{}),source['manuscript_path'])
                    if row.get('manuscript_mode')!=mode:return False
                    keys=('paper_id','family_id','venue','year','split','label','manuscript_path','cfp_path',
                          'cfp_cache','rule_specs','sanitization_audit')
                    if any(row.get(k)!=source.get(k) for k in keys):return False
                    if not row.get('desk_rejected') and not Path(row['cache_path']).is_file():return False
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False


def _group_members(pgid):
    members=[]
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields=path.read_text().rsplit(')',1)[1].split()
            if fields[0]!='Z' and int(fields[2])==pgid:members.append(int(path.parent.name))
        except (FileNotFoundError,ProcessLookupError):pass
    return members


def stop_owned_agent(run):
    pass
    path=Path(run)/'qwen.pid'
    if not path.exists():return {'state':'no_owned_pid_file'}
    pid=int(path.read_text());command=Path(f'/proc/{pid}/cmdline')
    if not command.exists():return {'state':'already_stopped','api_pid':pid}
    args=command.read_bytes().split(b'\0')
    expected=(b'serve',b'local-qwen32b',b'/root/autodl-tmp/models/Qwen2.5-32B-Instruct-AWQ')
    if not all(value in args for value in expected):
        return {'state':'stale_pid_preserved','api_pid':pid}
    if os.getpgid(pid)!=pid:
        raise RuntimeError('Qwen PID is not the dedicated run-owned service; no process was stopped.')
    os.killpg(pid,signal.SIGTERM)
    deadline=time.monotonic()+30
    while _group_members(pid) and time.monotonic()<deadline:time.sleep(.5)
    if _group_members(pid):raise RuntimeError('Run-owned Qwen is still stopping; training has not started.')
    return {'state':'stopped_for_training','api_pid':pid}


def release_preparation_resources(run,encoder):
    import torch
    
    encoder.release()
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    agent=stop_owned_agent(run)
    event={'frozen_encoders_released':True,'agent':agent,'prepared_caches_preserved':True}
    write_json(Path(run)/'training_resources.json',event)
    print('TRAINING_RESOURCES_RELEASED '+json.dumps(event),flush=True)
