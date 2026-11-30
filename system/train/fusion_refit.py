
import copy
import math
from dataclasses import replace
import torch
from torch.nn import functional as F
from model import VCANet


def adapt_model(parent, mode, seed=42):
    if parent.config.fusion_mode != "gated":
        raise ValueError("Fusion comparison requires the same gated parent for all variants.")
    torch.manual_seed(seed)
    model = VCANet(replace(parent.config, fusion_mode=mode), parent.venues)
    original = parent.state_dict()
    initialized = model.state_dict()
    added = set(initialized) - set(original)
    permitted = ("predictor.content_norm.", "predictor.constraint_norm.",
                 "predictor.prototype_norm.", "predictor.correction.")
    if set(original) - set(initialized) or any(not k.startswith(permitted) for k in added):
        raise ValueError("Unexpected checkpoint migration; refusing partial loading.")
    initialized.update(original)
    model.load_state_dict(initialized, strict=True)
    model.requires_grad_(False)
    prefixes = (("predictor.correction.", "predictor.content_norm.",
                 "predictor.constraint_norm.", "predictor.prototype_norm.") if mode == "residual"
                else ("predictor.gate.", "predictor.classifier.",
                      "predictor.content_norm.", "predictor.constraint_norm."))
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(prefixes))
    return model.eval()


def predict_representation(model, bank):
    device = next(model.parameters()).device
    args = [bank[k].to(device) for k in ("h_manu", "h_cons", "prototype", "s_cons")]
    return model.predictor(*args)


def select_threshold(records, *, split, precision_target=.70, min_accept=15):
    if split != "validation":
        raise ValueError("Threshold selection requires validation only.")
    if not records or {r['label'] for r in records} != {0, 1}:
        raise ValueError("Both validation classes are required.")
    eligible = [r for r in records if not r.get('desk_rejected', False)]
    if any(not math.isfinite(r['score']) or not 0 <= r['score'] <= 1 for r in eligible):
        raise ValueError("Invalid validation probabilities.")
    grid = sorted(set([0., 1.] + [r['score'] for r in eligible]))
    positives = sum(r['label'] for r in records)
    candidates = []
    for t in grid:
        accepted = [r for r in eligible if r['score'] >= t]
        if len(accepted) < min_accept:
            continue
        tp = sum(r['label'] for r in accepted)
        precision, recall = tp / len(accepted), tp / positives
        candidates.append(dict(threshold=t, precision=precision, recall=recall,
                               predicted_accept=len(accepted), tp=tp,
                               meets_target=precision >= precision_target))
    feasible = [c for c in candidates if c['meets_target']]
    if feasible:
        chosen = max(feasible, key=lambda c: (c['recall'], c['precision'], c['threshold']))
    elif candidates:
        chosen = max(candidates, key=lambda c: (c['precision'], c['recall'], c['threshold']))
    else:
        raise ValueError("Too few eligible validation examples for minimum acceptance count.")
    return {**chosen, 'split': split, 'target': precision_target, 'min_accept': min_accept,
            'fallback': None if feasible else 'target unmet: highest precision with minimum count'}


def refit(model, train, validation, config, progress=None, *, logit_fn=None):
    pass
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or not len(train['labels']) or not len(validation['labels']):
        raise ValueError("Nonempty train, validation and trainable fusion parameters required.")
    frozen = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW(params, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    generator = torch.Generator().manual_seed(config['seed'])
    device = next(model.parameters()).device
    if logit_fn is None:
        def logit_fn(model, bank):
            return predict_representation(model, bank)[3]
    def validation_bce():
        with torch.no_grad():
            return float(F.binary_cross_entropy_with_logits(
                logit_fn(model, validation), validation['labels'].to(device)))
    best = validation_bce()
    if not math.isfinite(best): raise RuntimeError("Nonfinite initial validation loss")
    best_state = copy.deepcopy(model.state_dict())
    history = [{'epoch': 0, 'validation_bce': best, 'train_loss': None}]
    best_epoch, stale, previous = 0, 0, {}
    for epoch in range(1, config['epochs'] + 1):
        n_hard = math.ceil(config['hard_negative_fraction'] * len(previous))
        hard = set(sorted(previous, key=lambda pid: (-previous[pid], pid))[:n_hard])
        previous = {}
        indices = torch.randperm(len(train['labels']), generator=generator)
        total = 0.
        for selected in indices.split(config['batch_size']):
            subset = {k: v[selected] for k, v in train.items() if torch.is_tensor(v)}
            ids = [train['ids'][i] for i in selected.tolist()]
            logits = logit_fn(model, subset)
            labels = subset['labels'].to(device)
            weights = torch.tensor([1. if label else config['negative_weight'] *
                                   (config['hard_negative_multiplier'] if pid in hard else 1.)
                                   for pid, label in zip(ids, labels.tolist())], device=device)
            loss = F.binary_cross_entropy_with_logits(logits, labels, weight=weights)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite fusion loss")
            for pid, label, score in zip(ids, labels.tolist(), logits.detach().sigmoid().tolist()):
                if label == 0: previous[pid] = score
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.)
            optimizer.step()
            total += float(loss.detach()) * len(selected)
        value = validation_bce()
        if not math.isfinite(value): raise RuntimeError("Nonfinite validation loss")
        row = dict(epoch=epoch, validation_bce=value, train_loss=total / len(indices), hard_negative_ids=sorted(hard))
        history.append(row)
        if progress: progress(row)
        if value < best:
            improvement = best - value
            best, best_epoch, best_state = value, epoch, copy.deepcopy(model.state_dict())
            stale = 0 if improvement >= config['min_delta'] else stale + 1
        else: stale += 1
        if stale >= config['patience']: break
    model.load_state_dict(best_state)
    for name, old in frozen.items():
        if not torch.equal(old, dict(model.named_parameters())[name].detach().cpu()):
            raise AssertionError('Frozen parameter changed: ' + name)
    return dict(selected_epoch=best_epoch, validation_bce=best, history=history,
                frozen_parameters_verified=True,
                trainable_parameters=[n for n, p in model.named_parameters() if p.requires_grad])
