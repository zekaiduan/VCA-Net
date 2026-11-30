




from collections import Counter, defaultdict
import random
from .dataset import audit_partitions


def _sample(rows, size, seed):
    if type(size) is not int or size < 1 or size > len(rows):
        raise ValueError(f"Sample size {size} must be between 1 and {len(rows)}.")
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["paper_id"]):
        groups[(row["venue"], row["year"], row["label"])].append(row)
    if size < len(groups):
        raise ValueError("Sample size must cover every venue/year/label stratum.")
    
    counts = {k: 1 for k in groups}
    for _ in range(size - len(groups)):
        key = max((k for k in sorted(groups) if counts[k] < len(groups[k])),
                  key=lambda k: size * len(groups[k]) / len(rows) - counts[k])
        counts[key] += 1
    rng = random.Random(seed)
    chosen = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        chosen.extend(groups[key][:counts[key]])
    return sorted(chosen, key=lambda r: r["paper_id"])


def make_two_stage_splits(rows, *, validation_size=100, test_size=400, agent_train_size=200, seed=42):
    if len({r["paper_id"] for r in rows}) != len(rows) or len({r["family_id"] for r in rows}) != len(rows):
        raise ValueError("Use one original paper per family; keep derivatives in separate evaluation manifests.")
    if any(r.get("year") not in {2023, 2024, 2025} or r.get("label") not in {0, 1}
           or r.get("violation_type") for r in rows):
        raise ValueError("Expected labeled original ICLR 2023–2025 submissions.")
    if {r["venue"].upper() for r in rows} != {"ICLR"}:
        raise ValueError("This temporal splitter is for ICLR; target venues need separate manifests.")
    
    generated = {"cache_path", "gate_path", "desk_rejected", "format_detected", "format_violation_observed",
                 "hard_gate_enabled", "provenance", "manuscript_mode"}
    rows = [{k: v for k, v in r.items() if k not in generated} for r in rows]
    historical = [r for r in rows if r["year"] in {2023, 2024}]
    val = _sample(historical, validation_size, seed)
    val_ids = {r["paper_id"] for r in val}
    basic = [r for r in historical if r["paper_id"] not in val_ids]
    if {r["label"] for r in basic} != {0, 1}:
        raise ValueError("The historical training pool must retain both classes.")
    fine = _sample(basic, agent_train_size, seed + 1)
    test = _sample([r for r in rows if r["year"] == 2025], test_size, seed + 2)
    basic = [dict(r, split="train") for r in sorted(basic, key=lambda r: r["paper_id"])]
    fine = [dict(r, split="train") for r in fine]
    val = [dict(r, split="validation") for r in val]
    test = [dict(r, split="test") for r in test]
    audit_partitions(basic + val + test, temporal=True)
    def counts(records):
        return {"n": len(records), "labels": dict(Counter(str(r["label"]) for r in records)),
                "years": dict(Counter(str(r["year"]) for r in records))}
    summary = {"seed": seed, "basic": counts(basic), "agent_train": counts(fine),
               "validation": counts(val), "test": counts(test),
               "unused_2025": sum(r["year"] == 2025 for r in rows) - len(test),
               "note": "Agent training is a subset of basic training; counts precede hard gating."}
    return {"basic": basic, "finetune": fine + val, "test": test}, summary
