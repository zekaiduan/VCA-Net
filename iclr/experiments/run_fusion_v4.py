
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from dataclasses import asdict
import numpy as np
import torch
from dataset.dataset import read_manifest, audit_partitions, PaperDataset, collate_papers
from evaluation.runner import semantic_encoder_config
from evaluation.metrics import classification_metrics
from contracts import Thresholds
from train.checkpoint import load_checkpoint, save_checkpoint
from train.fusion_refit import adapt_model, refit, predict_representation, select_threshold


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=True, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


@torch.no_grad()
def extract(rows, split, model, checkpoint, output, status):
    dataset = PaperDataset(rows, split, 'required')
    bank = {k: [] for k in ('h_manu', 'h_cons', 'prototype', 's_cons')}
    bank.update(ids=[], labels=[])
    inventory = []
    expected = semantic_encoder_config(checkpoint['training'].get('encoder_config', {}))
    model.eval()
    for i, (paper, label) in enumerate(dataset):
        if semantic_encoder_config(paper.metadata.get('encoder_config', {})) != expected:
            raise ValueError('Encoder configuration mismatch: ' + paper.paper_id)
        for key in ('preprocessing_version', 'prediction_policy_version'):
            if paper.metadata.get(key) != checkpoint['training'].get(key):
                raise ValueError('Cache/checkpoint policy mismatch: ' + paper.paper_id)
        batch = collate_papers([(paper, label)], model.venues).to(next(model.parameters()).device)
        result = model(batch)
        for key in ('h_manu', 'h_cons', 'prototype', 's_cons'):
            bank[key].append(getattr(result, key).detach().cpu())
        bank['ids'].append(paper.paper_id); bank['labels'].append(label)
        path = dataset.rows[i]['cache_path']
        inventory.append(dict(paper_id=paper.paper_id, cache_path=path, sha256=sha(path)))
        if (i+1) % 20 == 0 or i+1 == len(dataset): status(phase='extract_' + split, progress=[i+1, len(dataset)])
    for key in ('h_manu', 'h_cons', 'prototype', 's_cons'): bank[key] = torch.cat(bank[key])
    bank['labels'] = torch.tensor(bank['labels'], dtype=torch.float32)
    torch.save(bank, output / (split + '.representations.pt'))
    write(output / (split + '.cache_inventory.json'), inventory)
    return bank


@torch.no_grad()
def records(model, bank, rows, split, threshold):
    cons, cont, pc, logits, score, _ = predict_representation(model, bank)
    index = {pid: i for i, pid in enumerate(bank['ids'])}
    result = []
    for row in rows:
        if row['split'] != split: continue
        rejected = bool(row.get('desk_rejected', False))
        r = dict(paper_id=row['paper_id'], label=row['label'], desk_rejected=rejected,
                 neural_score_available=not rejected, prediction=0, score=None, y_cont=None, y_cons=None)
        if not rejected:
            i = index[r['paper_id']]
            r.update(score=float(score[i]), y_cont=float(pc[i]), y_cons=float(cons[i].sigmoid()),
                     prediction=int(float(score[i]) >= threshold))
        result.append(r)
    return result


def metrics(rs):
    neural = [r for r in rs if r['neural_score_available']]
    allm = classification_metrics([r['label'] for r in rs], [r['score'] or 0. for r in rs], [r['prediction'] for r in rs])
    ranking = classification_metrics([r['label'] for r in neural], [r['score'] for r in neural], [r['prediction'] for r in neural])
    return dict(classification={k: allm[k] for k in ('n', 'precision', 'recall', 'f1', 'accuracy')},
                ranking={k: ranking[k] for k in ('n', 'auc_roc', 'auc_pr', 'average_precision')},
                confusion={name: sum(r['label'] == label and r['prediction'] == pred for r in rs)
                           for name, label, pred in [('tp', 1, 1), ('fp', 0, 1), ('fn', 1, 0), ('tn', 0, 0)]})


def bootstrap(a, b, repetitions, seed):
    if [r['paper_id'] for r in a] != [r['paper_id'] for r in b]: raise ValueError('Pair IDs differ')
    if [(r['label'], r['neural_score_available']) for r in a] != [(r['label'], r['neural_score_available']) for r in b]:
        raise ValueError('Pair labels or ranking scope differ')
    from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
    def fast(rs, idx, ranked=False):
        y = np.array([rs[i]['label'] for i in idx]); p = np.array([rs[i]['prediction'] for i in idx])
        if ranked:
            if len(set(y)) < 2: return {}
            s = np.array([rs[i]['score'] for i in idx]); precision, recall, _ = precision_recall_curve(y, s)
            return dict(auc_roc=roc_auc_score(y, s), auc_pr=auc(recall, precision))
        tp = np.sum((y == 1) & (p == 1)); fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
        return dict(precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn), f1=2*tp/max(1, 2*tp+fp+fn), accuracy=np.mean(y == p))
    rng = np.random.default_rng(seed); differences = {}
    neural = np.array([i for i, r in enumerate(a) if r['neural_score_available']])
    for _ in range(repetitions):
        for idx, ranked in [(rng.integers(len(a), size=len(a)), False), (rng.choice(neural, size=len(neural)), True)]:
            x, y = fast(a, idx, ranked), fast(b, idx, ranked)
            for k in x: differences.setdefault(k, []).append(float(x[k] - y[k]))
    return {k: np.quantile(v, [.025, .975]).tolist() for k, v in differences.items()}


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)  
    def status(**kw):
        state.update(kw, updated=time.time()); write(out/'status.json', state)
        print(json.dumps(kw), flush=True)
    state = dict(state='running', phase='preflight', pid=os.getpid())
    try:
        torch.set_num_threads(4)
        config = read(args.config)
        torch.manual_seed(config['seed'])
        if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('GPU unavailable')
        fine, test = read_manifest(args.finetune), read_manifest(args.test)
        audit_partitions(fine + test, temporal=True)
        if any(r['split'] not in {'train', 'validation'} for r in fine) or any(r['split'] != 'test' for r in test):
            raise ValueError('Unexpected split in manifest')
        missing = [r['cache_path'] for r in fine + test if not r.get('desk_rejected') and not Path(r['cache_path']).is_file()]
        if missing:
            write(out/'missing_caches.json', missing)
            raise FileNotFoundError(f'{len(missing)} required cached features are missing; no re-parsing attempted')
        parent_hash = sha(args.parent)
        parent, parent_threshold, ck = load_checkpoint(args.parent, args.device)
        if ck['training'].get('phase') != 'finetune' or not ck['training'].get('calibrated'):
            raise ValueError('Expected a calibrated, completed fine-tuned parent checkpoint')
        if parent.config.content_pooling != 'attention' or not parent.config.content_agent_features:
            raise ValueError('Expected content_v3 parent')
        train_ids = set(ck['training']['train_ids'])
        train_families = set(ck['training']['train_families'])
        train_identity = {r['paper_id']: r for r in ck['training']['train_records']}
        for r in fine + test:
            if r['split'] == 'train' and r['paper_id'] not in train_ids: raise ValueError('New training paper outside parent lineage')
            
            if r['split'] == 'train' and not r.get('desk_rejected', False):
                identity = train_identity.get(r['paper_id'])
                if identity is None or any(r[k] != identity[k] for k in ('label', 'family_id', 'venue')):
                    raise ValueError('Encoded training identity or label differs from parent lineage')
            if r['split'] != 'train' and (r['paper_id'] in train_ids or r['family_id'] in train_families):
                raise ValueError('Held-out data overlap parent training')
            if r.get('hard_gate_enabled', True) != ck['training'].get('hard_gate_enabled', True):
                raise ValueError('Hard-gate policy mismatch')
        if {r['paper_id'] for r in fine if r['split'] == 'validation'} != set(ck['training']['validation_ids']):
            raise ValueError('Parent validation cohort changed')
        source = Path(__file__).resolve().parents[1]
        write(out/'protocol.json', dict(config=config, parent_sha256=parent_hash, parent_path=args.parent,
            input_sha256={k: sha(getattr(args, k)) for k in ('finetune', 'test', 'config')},
            code_sha256={str(p.relative_to(source)): sha(p) for p in source.rglob('*.py')
                         if not any(part.startswith('.') or part in {'__pycache__', 'cache', 'data'}
                                    for part in p.relative_to(source).parts)},
            selection='per-variant minimum validation BCE including epoch zero; threshold target P>=70%, min15, max recall; variant max recall then precision then lower BCE; target-unmet fallback highest precision',
            decision='retain hard gate; fusion-only threshold (auxiliary head thresholds zero)',
            train_scope='fusion only; cached 181 Agent-feature training papers; no basic retraining',
            test_scope='historically inspected diagnostic cohort, not independent confirmation',
            environment=dict(torch=torch.__version__, device=args.device, cuda=torch.version.cuda)))
        train = extract(fine, 'train', parent, ck, out, status)
        val = extract(fine, 'validation', parent, ck, out, status)
        models, summaries = {}, {}
        for mode in config['variants']:
            status(phase='train_' + mode, progress=None)
            model = adapt_model(parent, mode, config['seed']).to(args.device)
            info = refit(model, train, val, config, lambda row: status(phase='train_'+mode, **row))
            rs = records(model, val, fine, 'validation', .5)
            calibration = select_threshold(rs, split='validation', precision_target=config['precision_target'], min_accept=config['min_validation_accept'])
            threshold = calibration['threshold']
            rs = records(model, val, fine, 'validation', threshold)
            lineage = copy.deepcopy(ck['training'])
            lineage.update(phase='finetune', calibrated=True, fusion_refit=info, fusion_refit_config=config,
                           fusion_refit_ids=train['ids'], parent_checkpoint_sha256=parent_hash,
                           decision_policy='hard_gate_then_fusion_threshold', calibration=calibration)
            save_checkpoint(out/(mode+'.pt'), model, Thresholds(0., 0., threshold), lineage)
            write(out/(mode+'.history.json'), info)
            write(out/(mode+'.validation.predictions.json'), rs)
            summaries[mode] = dict(validation=metrics(rs), calibration=calibration, selected_epoch=info['selected_epoch'], validation_bce=info['validation_bce'])
            models[mode] = model
        feasible = [m for m in config['variants'] if summaries[m]['calibration']['meets_target']]
        pool = feasible or config['variants']
        def key(m):
            c = summaries[m]['calibration']; b = summaries[m]['validation_bce']
            return (c['recall'], c['precision'], -b) if feasible else (c['precision'], c['recall'], -b)
        selected = max(pool, key=key)
        
        write(out/'frozen_selection.json', dict(selected=selected, target_met=bool(feasible), variants=summaries,
                                               checkpoint_sha256={m: sha(out/(m+'.pt')) for m in models}))
        status(phase='selection_frozen', selected=selected)
        test_bank = extract(test, 'test', parent, ck, out, status)
        baseline = records(parent, test_bank, test, 'test', parent_threshold.fusion)
        for r in baseline:
            if r['neural_score_available']:
                r['prediction'] = int(r['score'] >= parent_threshold.fusion and r['y_cont'] >= parent_threshold.content and r['y_cons'] >= parent_threshold.constraint)
        write(out/'parent.test.predictions.json', baseline)
        result = dict(selected=selected, validation_target_met=bool(feasible), parent=metrics(baseline), variants={},
                      interpretation='Historical test diagnostic; all candidates prespecified, no test-based selection or retries.')
        for mode, model in models.items():
            rs = records(model, test_bank, test, 'test', summaries[mode]['calibration']['threshold'])
            write(out/(mode+'.test.predictions.json'), rs)
            result['variants'][mode] = {**summaries[mode], 'test': metrics(rs)}
            if mode == selected:
                status(phase='bootstrap', selected=selected)
                result['paired_difference_selected_minus_parent_ci95'] = bootstrap(rs, baseline, config['bootstrap_repetitions'], config['seed'])
        if sha(args.parent) != parent_hash: raise AssertionError('Parent checkpoint modified')
        write(out/'summary.json', result)
        status(state='complete', phase='complete', selected=selected)
        write(out/'complete.json', dict(files={p.name: sha(p) for p in out.iterdir() if p.is_file()}))
    except Exception as error:
        status(state='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise


def main():
    p = argparse.ArgumentParser()
    for name in ('parent', 'finetune', 'test', 'config', 'out'): p.add_argument('--'+name, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    run(p.parse_args())


if __name__ == '__main__': main()
