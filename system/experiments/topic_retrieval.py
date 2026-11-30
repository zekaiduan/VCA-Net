
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from experiments.constraint_suite_data import read_json, sha256, write_json
from experiments.topic_scope import apply_score, choose_cutoff, create_encoder, index, load_study, metrics, read_reviews

SCHEMA='accepted-abstract-retrieval-v1'
BANK_SIZES=(30, 300, 1000)
TOP_K=5
BASELINE_SHA='b896c978d68e1b5b54849f3f3497c42b649e50c9449ad53ad7a9dc6797092f20'


def normalized_abstracts(encoder, rows):
    vectors=encoder.encode([r['abstract'] for r in rows],aggregate=True)[0].numpy()
    norm=np.linalg.norm(vectors,axis=1,keepdims=True)
    if np.any(norm==0) or not np.isfinite(vectors).all():
        raise ValueError('Invalid abstract embedding')
    return vectors/norm


def similarities(queries, bank, reference_ids):
    if len(bank)<TOP_K or len(bank)!=len(reference_ids):
        raise ValueError('Reference bank cannot support fixed top-k')
    matrix=np.clip(queries@bank.T,-1.,1.)
    nearest=np.argsort(-matrix,axis=1,kind='stable')[:,:TOP_K]
    values=np.take_along_axis(matrix,nearest,axis=1)
    return values.mean(axis=1).astype(float).tolist(), [
        [{'reference_id':str(reference_ids[j]),'cosine':float(v)} for j,v in zip(ids,scores)]
        for ids,scores in zip(nearest,values)]


def validate_bank(rows, annotations, baseline):
    if len(rows)!=max(BANK_SIZES) or any(r['venue']!='ICLR' or r['historical_decision']!='Accept' or
                                     r['year'] not in (2023,2024) or not r['abstract'].strip() for r in rows):
        raise ValueError('Expected 1,000 accepted historical ICLR training abstracts')
    for field in ('paper_id','family_id','pdf_sha256'):
        if len({r[field] for r in rows})!=len(rows):
            raise ValueError('Duplicate reference '+field)
    heldout_ids={r['source_id'] for r in annotations.values()} | {r['paper_id'] for r in baseline}
    if (heldout_ids & {r['paper_id'] for r in rows} or heldout_ids & {r['family_id'] for r in rows} or
            {r['pdf_sha256'] for r in rows} & {a['pdf_sha256'] for a in annotations.values()}):
        raise ValueError('A reference overlaps a Topic or regression evaluation manuscript')
    for size in BANK_SIZES:
        if Counter(r['year'] for r in rows[:size])!={2023:size//2,2024:size//2}:
            raise ValueError('Each nested bank must be balanced across training years')


def result_row(record, similarity, cutoff, active, neighbors):
    
    result=apply_score(record,None if similarity is None else (similarity+1)/2,
                       None if cutoff is None else (cutoff+1)/2,active)
    result.update(topic_similarity=similarity,topic_reference_neighbors=neighbors)
    return result


def evaluate(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    def stage(name,**kw):
        state={'stage':name,'seconds':time.monotonic()-started,**kw}
        write_json(out/'status.json',state)
        print(json.dumps(state),flush=True)
    stage('preflight')
    try:
        inputs,annotations=load_study(args.data)
        reviews=read_reviews(args.data/'reviews.initial.json',annotations)
        if set(reviews)!=set(inputs):
            raise ValueError('Topic reviews do not cover the frozen cohort')
        if sha256(args.baseline)!=BASELINE_SHA:
            raise ValueError('Unexpected frozen acceptance checkpoint')
        legacy=read_json(args.data/'regression_predictions.json')
        index(legacy)
        refs=read_json(args.references)
        validate_bank(refs,annotations,legacy)
        protocol={'schema':SCHEMA,'venue':'ICLR','top_k':TOP_K,'reference_sizes':BANK_SIZES,
            'similarity':'mean cosine similarity to top 5 accepted training abstracts, higher means in scope',
            'selection':'zero validation in-scope vetoes, at least 3 detected negatives, maximum detected negatives; ties by ROC-AUC then smaller bank',
            'fallback':'if none meets validation gate, report best validation AUC with no active veto',
            'baseline_sha256':BASELINE_SHA,'references_sha256':sha256(args.references),
            'inputs_sha256':sha256(args.data/'inputs.json'),'reviews_sha256':sha256(args.data/'reviews.initial.json')}
        write_json(out/'protocol.json',protocol)
        encoder,encoder_hash=create_encoder(args.encoder,args.device)
        chunks=[]
        for i in range(0,len(refs),64):
            chunks.append(normalized_abstracts(encoder,refs[i:i+64]))
            stage('reference_encoding',count=min(i+64,len(refs)),total=len(refs))
        vectors=np.concatenate(chunks)
        ids=np.asarray([r['paper_id'] for r in refs])
        np.savez_compressed(out/'bank_vectors.npz',vectors=vectors,ids=ids)
        def split(name):
            selected=[pid for pid,row in annotations.items() if row['split']==name and reviews[pid]['verdict']!='unknown']
            labels=[reviews[pid]['verdict'] for pid in selected]
            if min(labels.count('in_scope'),labels.count('out_of_scope'))<10:
                raise ValueError('Insufficient definitive Topic labels in '+name)
            return selected,labels,normalized_abstracts(encoder,[inputs[pid] for pid in selected])
        vid,yv,xv=split('validation')
        validation={}
        for size in BANK_SIZES:
            scores,_=similarities(xv,vectors[:size],ids[:size])
            cutoff=choose_cutoff(scores,yv)
            validation[size]={'cutoff':cutoff,**metrics(scores,yv,cutoff)}
            write_json(out/f'bank_{size}.validation.json',[{'paper_id':i,'reference':y,'cosine':s}
                       for i,y,s in zip(vid,yv,scores)])
        eligible=[n for n,v in validation.items() if v['cutoff'] is not None]
        selected=max(eligible or BANK_SIZES,key=lambda n:(validation[n]['out_of_scope_detected'],validation[n]['scope_roc_auc'],-n))
        cutoff=validation[selected]['cutoff']
        write_json(out/'frozen_selection.json',{'selected_size':selected,'validation':validation,
                   'cutoff':cutoff,'bank_sha256':sha256(out/'bank_vectors.npz')})
        stage('selection_frozen',selected_size=selected,cutoff=cutoff)
        test_ids,yt,xt=split('test')
        test={}
        for size in BANK_SIZES:
            scores,neighbors=similarities(xt,vectors[:size],ids[:size])
            boundary=validation[size]['cutoff']
            test[size]=metrics(scores,yt,boundary)
            write_json(out/f'bank_{size}.test.json',[{'paper_id':i,'reference':y,'cosine':s,'neighbors':near,
                         'would_veto':boundary is not None and s<boundary}
                        for i,y,s,near in zip(test_ids,yt,scores,neighbors)])
        evidence=index(read_json(args.data/'regression_inputs.json'))
        scored=score_legacy(legacy,evidence,encoder,vectors[:selected],ids[:selected],cutoff,False)
        accepted=[r for r in scored if r['baseline_prediction']==1]
        count=sum(r['topic_similarity'] is not None for r in accepted)
        vetoes=sum(r['topic_status']=='out_of_scope' for r in accepted)
        if not accepted or any(a['prediction']!=b['prediction'] or a.get('score')!=b.get('score') for a,b in zip(legacy,scored)):
            raise ValueError('Regression input is missing accepts or shadow mode changed a legacy result')
        regression={'baseline_accepts':len(accepted),'scored':count,'coverage':count/len(accepted),'would_veto':vetoes,
                    'would_veto_historical_accepts':sum(r['topic_status']=='out_of_scope' and r['label']==1 for r in accepted),
                    'shadow_decision_changes':0}
        approved=(cutoff is not None and test[selected]['in_scope_false_vetoes']==0 and
                  test[selected]['out_of_scope_detected']>0 and regression['coverage']>=.9 and vetoes==0)
        artifact={'schema':SCHEMA,'selected_size':selected,'cutoff':cutoff,'encoder_files_sha256':encoder_hash,
                  'bank_sha256':sha256(out/'bank_vectors.npz'),'baseline_sha256':BASELINE_SHA,'veto_eligible':approved}
        write_json(out/'topic_retrieval_head.json',artifact)
        write_json(out/'regression_shadow.json',scored)
        write_json(out/'summary.json',{'selected_size':selected,'veto_eligible':approved,'cutoff':cutoff,
                   'validation':validation,'test':test,'regression':regression,'topic_rejection_activated':False})
        stage('complete',selected_size=selected,veto_eligible=approved)
    except Exception as exc:
        stage('failed',error=f'{type(exc).__name__}: {exc}')
        raise


def score_legacy(rows,evidence,encoder,bank,ids,cutoff,active):
    available=[evidence[r['paper_id']] for r in rows if not r.get('desk_rejected',False)
               and evidence.get(r['paper_id'],{}).get('abstract')]
    scores={}
    if available:
        values,neighbors=similarities(normalized_abstracts(encoder,available),bank,ids)
        scores={r['paper_id']:(s,n) for r,s,n in zip(available,values,neighbors)}
    results=[]
    for row in rows:
        score,neighbors=scores.get(row['paper_id'],(None,[]))
        results.append(result_row(row,score,cutoff,active,neighbors))
    return results


def apply(args):
    spec=read_json(args.head)
    bank_file=args.head.parent/'bank_vectors.npz'
    if (spec['schema']!=SCHEMA or spec['baseline_sha256']!=sha256(args.baseline) or
            spec['bank_sha256']!=sha256(bank_file)):
        raise ValueError('Topic retrieval artifact or baseline differs')
    if args.activate and not spec['veto_eligible']:
        raise ValueError('Topic veto did not pass the held-out and acceptance protection checks')
    encoder,encoder_hash=create_encoder(args.encoder,args.device)
    if encoder_hash!=spec['encoder_files_sha256']:
        raise ValueError('Encoder differs from frozen references')
    rows=read_json(args.predictions)
    index(rows)
    n=spec['selected_size']
    with np.load(bank_file,allow_pickle=False) as data:
        results=score_legacy(rows,index(read_json(args.inputs)),encoder,data['vectors'][:n],data['ids'][:n],
                             spec['cutoff'],args.activate)
    write_json(args.out,results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name,paths in [('evaluate',('data','references')),('apply',('head','inputs','predictions'))]:
        q=sub.add_parser(name)
        for path in (*paths,'encoder','baseline','out'):
            q.add_argument('--'+path,type=Path,required=True)
        q.add_argument('--device',default='cpu',choices=('cpu','cuda'))
        if name=='apply': q.add_argument('--activate',action='store_true')
    args=p.parse_args()
    (evaluate if args.command=='evaluate' else apply)(args)

if __name__=='__main__':
    main()
