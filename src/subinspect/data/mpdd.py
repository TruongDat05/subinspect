"""MPDD's fixed split; validation is accepted as a test-directory alias."""

from pathlib import Path

from .base import Sample, load_layout

CATEGORIES = (
    "bracket_black",
    "bracket_brown",
    "bracket_white",
    "connector",
    "metal_plate",
    "tubes",
)


def load(root: Path, category: str) -> list[Sample]:
    if category not in CATEGORIES:
        raise ValueError(f"Unknown MPDD category: {category}")
    return load_layout(root, category, validation_alias=True)
