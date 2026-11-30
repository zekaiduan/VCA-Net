
import random

def temporal_split(rows, validation_fraction=.15, seed=42):
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")
    families = {}
    for row in rows:
        family = row["family_id"]
        if family in families and families[family] != row["year"]:
            raise ValueError("A manuscript family spans years; resolve its initial submission year first.")
        families[family] = row["year"]
        if row["year"] not in (2023, 2024, 2025):
            raise ValueError("Temporal splitter expects ICLR 2023–2025.")
    historical = sorted(f for f, y in families.items() if y in (2023, 2024))
    random.Random(seed).shuffle(historical)
    n = max(1, round(len(historical)*validation_fraction))
    validation = set(historical[:n])
    return [dict(r, split="test" if r["year"] == 2025 else "validation" if r["family_id"] in validation else "train") for r in rows]
