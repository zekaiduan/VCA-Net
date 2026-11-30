
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from dataset.dataset import audit_partitions, collate_papers, load_encoded, read_manifest, require_agent_parse
from evaluation.runner import semantic_encoder_config
from experiments.constraint_suite_data import read_json, sha256, write_json
from experiments.topic_retrieval import BASELINE_SHA
from pdf_parsing.versioning import require_current_embedding
from train.checkpoint import load_checkpoint
from train.fusion_refit import refit, select_threshold

COHORT_SHA = '070a26e35ab68f186df5d655f726876a78931773c03e1e3d6d716fbf46fb75fa'
MODES = ('full', 'no_topic_branch', 'agent_multimodal_only')


def head_logits(head, bank):
    return head(bank['h_manu']).squeeze(-1)


def fit_head(fusion_run, finetune_path, cohort, model, out):
    protocol = read_json(fusion_run / 'protocol.json')
    if sha256(finetune_path) != protocol['input_sha256']['finetune']:
        raise ValueError('Original finetune manifest changed')
    config = protocol['config']
    manifest = read_manifest(finetune_path)
    audit_partitions(manifest, temporal=True)
    held_ids = {r['source_id'] for r in cohort} | {r['paper_id'] for r in cohort}
    if any(held_ids.intersection((r['paper_id'], r['family_id'])) for r in manifest):
        raise ValueError('A stress-test paper overlaps head training or calibration')
    banks = {}
    hashes = {}
    for split in ('train', 'validation'):
        path = fusion_run / (split + '.representations.pt')
        hashes[split] = sha256(path)
        bank = torch.load(path, map_location='cpu', weights_only=True)
        eligible = [r for r in manifest if r['split'] == split and not r.get('desk_rejected', False)]
        if bank['ids'] != [r['paper_id'] for r in eligible] or bank['labels'].tolist() != [r['label'] for r in eligible]:
            raise ValueError(f'{split} representation bank identity or labels changed')
        if bank['h_manu'].shape != (len(eligible), model.config.d_model) or not bank['h_manu'].isfinite().all():
            raise ValueError(f'Invalid {split} manuscript representations')
        banks[split] = {k: bank[k] for k in ('ids', 'labels', 'h_manu')}

    torch.manual_seed(config['seed'])
    d = model.config.d_model
    head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    report = refit(head, banks['train'], banks['validation'], config, logit_fn=head_logits)
    head.eval()
    with torch.inference_mode():
        scores = dict(zip(banks['validation']['ids'], head_logits(head, banks['validation']).sigmoid().tolist()))
    val = [{'paper_id': r['paper_id'], 'label': r['label'],
            'desk_rejected': r.get('desk_rejected', False), 'score': scores.get(r['paper_id'])}
           for r in manifest if r['split'] == 'validation']
    calibration = select_threshold(val, split='validation', precision_target=config['precision_target'],
                                   min_accept=config['min_validation_accept'])
    selected = {'training_neural': len(banks['train']['ids']), 'validation_neural': len(scores),
                'validation_total': len(val), 'banks_sha256': hashes, 'calibration': calibration,
                'selected_epoch': report['selected_epoch'], 'validation_bce': report['validation_bce'],
                'config': config, 'checkpoint_sha256': BASELINE_SHA,
                'interpretation': 'Frozen shared manuscript encoder; train a new head on manuscript features only.'}
    torch.save({'state_dict': head.state_dict(), 'input_dim': d, 'calibration': calibration,
                'frozen_encoder_sha256': BASELINE_SHA}, out / 'agent_multimodal_head.pt')
    write_json(out / 'head_history.json', report)
    write_json(out / 'validation_predictions.json', val)
    write_json(out / 'frozen_selection.json', selected)
    return head, selected


def run(args):
    root, stress, suite, fusion_run, finetune_path = map(Path, (args.out, args.stress, args.suite, args.fusion, args.finetune))
    root.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    cohort_path = stress / 'cohort.json'
    checkpoint_path = suite / 'model/final.pt'
    if sha256(cohort_path) != COHORT_SHA or sha256(checkpoint_path) != BASELINE_SHA:
        raise ValueError('Frozen cohort or checkpoint hash mismatch')
    cohort = read_json(cohort_path)
    if Counter(r['group'] for r in cohort) != {'severe': 100, 'control': 100}:
        raise ValueError('Unexpected stress cohort')
    model, thresholds, checkpoint = load_checkpoint(checkpoint_path)
    if not model.config.content_agent_features or model.config.fusion_mode != 'residual':
        raise ValueError('Expected frozen residual VCA-Net with Agent features in content encoder')
    parent_path = fusion_run.parent / 'parent/final.pt'
    if sha256(parent_path) != read_json(fusion_run / 'protocol.json')['parent_sha256']:
        raise ValueError('Frozen representation bank parent changed')
    parent, _, _ = load_checkpoint(parent_path)
    for key, value in model.fusion.state_dict().items():
        if not torch.equal(value, parent.fusion.state_dict()[key]):
            raise ValueError('Training bank encoder differs from final model: ' + key)
    del parent
    head, selection = fit_head(fusion_run, finetune_path, cohort, model, root)
    print(json.dumps({'stage': 'selection_frozen', **selection['calibration']}), flush=True)

    reference_path = stress / 'outputs/predictions.json'
    archived = read_json(reference_path)
    prepared = {r['paper_id']: r for r in read_json(suite / 'runtime/cache/prepared.json')}
    if set(archived) != {r['paper_id'] for r in cohort}:
        raise ValueError('Frozen run and evaluation IDs differ')
    output = []
    with torch.inference_mode():
        for sample in cohort:
            pid = sample['paper_id']
            original = archived[pid]
            row = {'paper_id': pid, 'group': sample['group'], 'source': sample['source'],
                   'state': original['state'], 'scope_similarity': original.get('topic_similarity')}
            if original['state'] != 'complete':
                row['failure'] = original['error']
                output.append(row)
                continue
            expected_gate = sample['group'] == 'control'
            if original['hard_gate_enabled'] != expected_gate or (not expected_gate and original['desk_rejected']):
                raise ValueError('Original format routing differs')
            row.update(desk_rejected=original['desk_rejected'], full=original['prediction'],
                       independent_topic_flag=original['topic_status'] == 'out_of_scope',
                       legacy_topic_flag=None, no_topic_branch=0, agent_multimodal_only=0,
                       original_acceptance_score=None, agent_multimodal_score=None)
            if not original['desk_rejected']:
                if sample['cached']:
                    path = Path(prepared[pid]['cache_path'])
                    if prepared[pid]['provenance']['manuscript_sha256'] != sample['prepared_sha256']:
                        raise ValueError('Prepared PDF identity mismatch')
                else:
                    path = stress / 'outputs/cache' / (pid + '.pt')
                    parsed = read_json(path.with_suffix('.parsing.json'))
                    if parsed['provenance']['manuscript_sha256'] != sample['prepared_sha256']:
                        raise ValueError('Stress PDF identity mismatch')
                paper = load_encoded(path)
                require_current_embedding(paper)
                require_agent_parse(paper)
                if paper.paper_id != pid or paper.venue != 'ICLR':
                    raise ValueError('Embedding identity mismatch')
                if semantic_encoder_config(paper.metadata['encoder_config']) != semantic_encoder_config(checkpoint['training']['encoder_config']):
                    raise ValueError('Embedding encoder mismatch')
                batch = collate_papers([(paper, float('nan'))], model.venues)
                baseline = model(batch)
                base_prediction = int(thresholds.decide(baseline)[0][0])
                base_score = float(baseline.score[0])
                if base_prediction != original['baseline_prediction'] or abs(base_score - original['score']) > 1e-4:
                    raise ValueError('Baseline replay mismatch for ' + pid)
                h_manu, _, _, _, _ = model.fusion.encode_manuscript(batch)
                if not torch.equal(h_manu, baseline.h_manu):
                    raise ValueError('Isolated manuscript representation differs')
                score = float(head(h_manu).sigmoid()[0, 0])
                row.update(no_topic_branch=base_prediction, legacy_topic_flag=original['topic_prediction'] == 0,
                           original_acceptance_score=base_score, agent_multimodal_score=score,
                           agent_multimodal_only=int(score >= selection['calibration']['threshold']),
                           feature_sha256=sha256(path))
            if row['no_topic_branch'] != original['baseline_prediction'] or row['full'] != (
                    row['no_topic_branch'] and not row['independent_topic_flag']):
                raise ValueError('Frozen decision attribution differs for ' + pid)
            output.append(row)
            if len(output) % 25 == 0:
                print(json.dumps({'stage': 'paired_inference', 'done': len(output)}), flush=True)

    groups = {}
    for group in ('severe', 'control'):
        rows = [r for r in output if r['group'] == group and r['state'] == 'complete']
        neural = [r for r in rows if not r['desk_rejected']]
        groups[group] = {'requested': 100, 'complete': len(rows), 'failed': 100 - len(rows),
                         'format_rejected': len(rows) - len(neural), 'neural_scored': len(neural),
                         'legacy_topic_detected': sum(r['legacy_topic_flag'] for r in neural),
                         'legacy_topic_scored': len(neural),
                         'final_rejected': {mode: sum(r[mode] == 0 for r in rows) for mode in MODES},
                         'paired_agent_vs_no_topic': dict(
                             additional_rejections=sum(r['no_topic_branch'] == 1 and r['agent_multimodal_only'] == 0 for r in rows),
                             additional_accepts=sum(r['no_topic_branch'] == 0 and r['agent_multimodal_only'] == 1 for r in rows))}
    summary = {'groups': groups, 'scope_full': read_json(stress / 'all_topic_summary.json')['groups'],
               'agent_multimodal_calibration': selection['calibration'],
               'head_training': {k: selection[k] for k in ('training_neural', 'validation_neural', 'validation_total', 'selected_epoch')},
               'cohort_sha256': COHORT_SHA, 'original_predictions_sha256': sha256(reference_path),
               'checkpoint_sha256': BASELINE_SHA, 'interpretation': 'Acceptance rejection is not a semantic topic prediction.'}
    write_json(root / 'paired_predictions.json', output)
    write_json(root / 'summary.json', summary)
    write_json(root / 'complete.json', {p.name: sha256(p) for p in root.iterdir() if p.is_file()})
    print(json.dumps({'stage': 'complete', **groups}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('out', 'stress', 'suite', 'fusion', 'finetune'):
        p.add_argument('--' + arg, required=True)
    run(p.parse_args())
