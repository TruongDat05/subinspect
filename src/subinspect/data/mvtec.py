"""MVTec AD's original, fixed train/test split."""

from pathlib import Path

from .base import Sample, load_layout

CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


def load(root: Path, category: str) -> list[Sample]:
    if category not in CATEGORIES:
        raise ValueError(f"Unknown MVTec AD category: {category}")
    return load_layout(root, category)
