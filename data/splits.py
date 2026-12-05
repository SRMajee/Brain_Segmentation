"""Deterministic subject-level train/val/test split generator (seed=42)."""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.model_selection import train_test_split


def make_splits(
    records: list[dict],
    out_path: Path,
    seed: int = 42,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> dict[str, list[dict]]:
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    n = len(records)
    if n < 3:
        splits = {"train": records, "val": records, "test": records}
    elif n <= 5:
        # Small dataset (e.g., 4 BrainWeb volumes): 2 train, 1 val, 1 test
        splits = {"train": records[:2], "val": records[2:3], "test": records[3:]}
    else:
        train_val, test = train_test_split(records, test_size=test_ratio, random_state=seed)
        rel_val = val_ratio / (1.0 - test_ratio)
        train, val = train_test_split(train_val, test_size=rel_val, random_state=seed)
        splits = {"train": train, "val": val, "test": test}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits
