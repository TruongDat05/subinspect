"""Dataset loading and audits without downloads or split generation."""

from pathlib import Path

from . import mpdd, mvtec
from .base import Sample, audit, read_mask

_DATASETS = {"mvtec": mvtec, "mpdd": mpdd}
_OFFICIAL_COUNTS = {
    "mvtec": {"train": 3629, "test_normal": 467, "test_defect": 1258},
    "mpdd": {"train": 888, "test_normal": 176, "test_defect": 282},
}


def _dataset(name: str):
    try:
        return _DATASETS[name]
    except KeyError:
        raise ValueError(f"Unknown dataset: {name}; expected mvtec or mpdd") from None


def categories(dataset: str) -> tuple[str, ...]:
    return _dataset(dataset).CATEGORIES


def load(root: Path, dataset: str, category: str) -> list[Sample]:
    """Index one category. Call ``audit`` once on the combined dataset to validate it."""
    return _dataset(dataset).load(Path(root), category)


def check_counts(dataset: str, samples: list[Sample]) -> dict:
    """Compare to full official totals; subsets are reported, never resplit."""
    _dataset(dataset)
    expected = dict(_OFFICIAL_COUNTS[dataset])
    actual = {key: 0 for key in expected}
    for sample in samples:
        if sample.split not in {"train", "test"} or sample.label not in {0, 1}:
            raise ValueError(f"Invalid sample split or label: {sample.id}")
        if sample.split == "train":
            if sample.label != 0:
                raise ValueError(f"Training samples must be good: {sample.id}")
            actual["train"] += 1
        else:
            actual["test_normal" if sample.label == 0 else "test_defect"] += 1
    return {"expected": expected, "actual": actual, "matches": actual == expected}


__all__ = ["Sample", "audit", "categories", "check_counts", "load", "read_mask"]
