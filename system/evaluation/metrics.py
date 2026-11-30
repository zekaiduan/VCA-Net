
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, precision_recall_curve, auc, average_precision_score)
from contracts import Thresholds

def classification_metrics(labels, scores, predictions):
    y, s, p = np.asarray(labels), np.asarray(scores, dtype=float), np.asarray(predictions)
    if not len(y) or y.shape != s.shape or y.shape != p.shape:
        raise ValueError("Metrics require aligned nonempty one-dimensional arrays.")
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or not np.isin(p, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Invalid metric inputs.")
    out = {"n": len(y), "precision": float(precision_score(y, p, zero_division=0)),
           "recall": float(recall_score(y, p, zero_division=0)), "f1": float(f1_score(y, p, zero_division=0)),
           "accuracy": float(accuracy_score(y, p)), "auc_roc": None, "auc_pr": None, "average_precision": None}
    if len(np.unique(y)) == 2:
        precision, recall, _ = precision_recall_curve(y, s)
        out.update(auc_roc=float(roc_auc_score(y, s)), auc_pr=float(auc(recall, precision)),
                   average_precision=float(average_precision_score(y, s)))
    return out

def decisions(records, thresholds):
    return np.asarray([not r.get("desk_rejected", False) and r["y_cons"] >= thresholds.constraint
                       and r["y_cont"] >= thresholds.content and r["score"] >= thresholds.fusion for r in records], dtype=bool)

def calibrate_thresholds(records, *, split, points=31):
    if split != "validation":
        raise ValueError("Decision thresholds must be selected on validation data only.")
    if points < 2 or not records:
        raise ValueError("Threshold calibration requires data and at least two grid points.")
    labels = np.asarray([r["label"] for r in records])
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Validation must include both accepted and rejected manuscripts.")
    scores = np.asarray([[r["y_cons"], r["y_cont"], r["score"]] for r in records], dtype=float)
    eligible = np.asarray([not r.get("desk_rejected", False) for r in records])
    if not np.isfinite(scores[eligible]).all():
        raise ValueError("Non-finite calibration scores.")
    
    grid = np.unique(np.r_[0., np.quantile(scores[eligible], np.linspace(0, 1, points)) if eligible.any() else [], 1.])
    best, chosen = (-1., -1.), None
    for theta in grid:
        pred = eligible & (scores >= theta).all(1)
        tp = np.sum(pred & (labels == 1)); fp = np.sum(pred & (labels == 0)); fn = np.sum(~pred & (labels == 1))
        f1 = 2*tp / max(1, 2*tp+fp+fn)
        key = (float(f1), float(np.mean(pred == labels)))
        if key > best:
            best, chosen = key, Thresholds(float(theta), float(theta), float(theta))
    return chosen, {"split": split, "objective": "F1, accuracy tie-break", "f1": best[0],
                    "accuracy": best[1], "shared_theta": True, "grid_points": points, "n": len(records),
                    "n_neural": int(eligible.sum()), "n_desk_rejected": int((~eligible).sum()), "includes_hard_gate": True}

def paired_bootstrap(first, second, metric="auc_roc", repetitions=2000, seed=42):
    pass
    a, b = {r["paper_id"]: r for r in first}, {r["paper_id"]: r for r in second}
    if len(a) != len(first) or len(b) != len(second) or set(a) != set(b) or not a:
        raise ValueError("Paired comparison requires the same unique paper IDs.")
    ids = sorted(a)
    if any(a[i]["label"] != b[i]["label"] for i in ids):
        raise ValueError("Paired labels differ.")
    if metric in {"auc_roc", "auc_pr", "average_precision"} and any(
        r.get("neural_score_available") is False for r in first+second):
        raise ValueError("AUC comparison needs available continuous scores for every paired paper; do not replace absent neural scores with zero.")
    if repetitions < 100:
        raise ValueError("Use at least 100 bootstrap repetitions.")
    def estimate(data, chosen):
        rs = [data[ids[i]] for i in chosen]
        result = classification_metrics([r["label"] for r in rs], [r["score"] for r in rs], [r["prediction"] for r in rs])
        if metric not in result or metric == "n":
            raise ValueError("Unknown bootstrap metric.")
        return result[metric]
    rng, differences = np.random.default_rng(seed), []
    for _ in range(repetitions):
        chosen = rng.integers(0, len(ids), len(ids))
        x, y = estimate(a, chosen), estimate(b, chosen)
        if x is not None and y is not None:
            differences.append(x-y)
    x, y = estimate(a, range(len(ids))), estimate(b, range(len(ids)))
    return {"metric": metric, "difference": None if x is None or y is None else x-y,
            "ci95": np.quantile(differences, [.025, .975]).tolist() if differences else None,
            "valid_repetitions": len(differences), "requested_repetitions": repetitions, "seed": seed}

def evaluate_records(records, thresholds):
    pred = decisions(records, thresholds)
    continuous = [r for r in records if not r.get("desk_rejected", False)]
    final_scores = [r["score"] if p else thresholds.epsilon for r, p in zip(records, pred)]
    result = {"final_decision": classification_metrics([r["label"] for r in records], final_scores, pred),
              "continuous_ranking": None, "ranking_scope": "papers reaching the neural network; early desk rejects have no neural score",
              "desk_rejected": sum(r.get("desk_rejected", False) for r in records)}
    if continuous:
        result["continuous_ranking"] = classification_metrics([r["label"] for r in continuous],
            [r["score"] for r in continuous], decisions(continuous, thresholds))
    groups = {}
    for r in records:
        if r.get("violation_type"):
            groups.setdefault(r["violation_type"], []).append(r)
    result["format_detection"] = {k: {"n": len(rs), "detected": sum(r.get("format_detected", False) for r in rs),
                                    "detection_rate": sum(r.get("format_detected", False) for r in rs)/len(rs)} for k, rs in groups.items()}
    return result
