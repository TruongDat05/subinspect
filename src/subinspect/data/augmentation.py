"""Replayable few-shot selection and rotations.

Adapted from SubspaceAD main.py and data/transforms.py (Apache-2.0).
Modified for SubInspect: local RNGs, stable IDs, and explicit saved angles.
"""

from __future__ import annotations

import random

import torch


def plan(
    ids: list[str], category: str, k: int, seed: int, count: int
) -> dict[str, list[float]]:
    """Select support IDs and return EXTRA rotation angles, excluding originals.

    Like the released few-shot workflow, shuffle the sorted candidates and use
    ``k`` images. ``count=30`` means 30 extra views plus the original.
    Rotations are uniform in [0, 345], with nearest interpolation, black fill,
    and no expansion applied later by the feature adapter. Transistor support
    has no extra views. The returned IDs and angles must be stored in the run
    manifest; replay should read that manifest rather than draw new angles.

    RNGs are isolated per plan. This removes dependence on category ordering
    and model initialization, rather than claiming identical draws to an
    upstream run that consumes global Python and Torch RNG streams.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    if not ids or any(
        not isinstance(sample_id, str) or not sample_id for sample_id in ids
    ):
        raise ValueError("support IDs must be nonempty strings")
    if len(ids) != len(set(ids)):
        raise ValueError("support IDs must be unique")
    if k > len(ids):
        raise ValueError("k exceeds the available support images")

    selected = sorted(ids)
    random.Random(seed).shuffle(selected)
    selected = selected[:k]
    rotations = torch.Generator(device="cpu").manual_seed(seed)
    extra_count = 0 if category == "transistor" else count
    return {
        sample_id: [
            float(torch.empty(1).uniform_(0.0, 345.0, generator=rotations).item())
            for _ in range(extra_count)
        ]
        for sample_id in selected
    }
