"""Local gradient descriptors and exact window coverage from the manuscript.

Only NumPy and Pillow are needed: this branch has no learned parameters.
"""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path

import numpy as np
from PIL import Image


def _validate_res(res: int) -> None:
    if isinstance(res, bool) or not isinstance(res, int) or res < 32 or res % 16:
        raise ValueError("res must be an integer >= 32 and a multiple of 16")


def _cell_histograms(gray: np.ndarray) -> np.ndarray:
    """Compute full-image derivatives and hard-cell, soft-orientation votes."""
    padded = np.pad(gray, 1, mode="edge")
    gx = padded[1:-1, 2:] - padded[1:-1, :-2]
    gy = padded[2:, 1:-1] - padded[:-2, 1:-1]
    magnitude = np.hypot(gx, gy)
    position = np.remainder(np.arctan2(gy, gx), np.pi) * (9 / np.pi)
    lower = np.floor(position).astype(np.intp)
    fraction = position - lower
    cells = gray.shape[0] // 8
    cell = (np.arange(gray.shape[0])[:, None] // 8) * cells
    cell = cell + np.arange(gray.shape[1])[None, :] // 8
    size = cells * cells * 9
    histograms = np.bincount(
        (cell * 9 + lower % 9).ravel(),
        weights=(magnitude * (1 - fraction)).ravel(),
        minlength=size,
    )
    histograms += np.bincount(
        (cell * 9 + (lower + 1) % 9).ravel(),
        weights=(magnitude * fraction).ravel(),
        minlength=size,
    )
    return histograms.reshape(cells, cells, 9)


def describe_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return float64 ``[nw, nw, 324]`` HOG for resized RGB values in [0, 1].

    The square image size must be at least 32 and divisible by 16. Gradients
    use replicated full-image boundaries. Windows are 32 pixels wide, stride
    16; cells are 8 pixels wide. Each 2x2-cell block uses L2-Hys with epsilon
    1e-5 and clipping at 0.2. Blocks, cells, and bins have row-major order.
    There is no gamma correction, spatial vote interpolation, or final
    normalization of the 324-dimensional window vector.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[0] != rgb.shape[1] or rgb.shape[2] != 3:
        raise ValueError("RGB values must have square shape [res, res, 3]")
    res = rgb.shape[0]
    _validate_res(res)
    if not np.isfinite(rgb).all() or np.any(rgb < 0) or np.any(rgb > 1):
        raise ValueError("RGB values must be finite and in [0, 1]")
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cells = _cell_histograms(gray)
    # Normalize each shared block once. Every window reuses exactly the same
    # pixel votes and block values, including blocks touching window edges.
    blocks = np.concatenate(
        [cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]],
        axis=-1,
    )
    blocks /= np.sqrt(np.sum(blocks * blocks, axis=-1, keepdims=True) + 1e-10)
    np.minimum(blocks, 0.2, out=blocks)
    blocks /= np.sqrt(np.sum(blocks * blocks, axis=-1, keepdims=True) + 1e-10)
    nw = (res - 32) // 16 + 1
    return np.concatenate(
        [
            blocks[row : row + 2 * nw : 2, col : col + 2 * nw : 2]
            for row in range(3)
            for col in range(3)
        ],
        axis=-1,
    )


class Hog:
    """Extract manuscript HOG features in manifest order, without a model."""

    def __init__(self, res: int = 672) -> None:
        _validate_res(res)
        self.res = res
        self.hidden_size = 324

    def __call__(self, samples: list[tuple[Path, float | None]]) -> np.ndarray:
        """Return float64 ``[B, nw, nw, 324]`` for image paths and rotations.

        Rotate RGB with PIL nearest-neighbor interpolation, no expansion,
        and black fill before square bicubic resize and division by 255.
        ``None`` and zero both preserve the original orientation.
        """
        nw = (self.res - 32) // 16 + 1
        features = np.empty((len(samples), nw, nw, self.hidden_size), dtype=np.float64)
        for index, (path, angle) in enumerate(samples):
            if angle is not None and (
                isinstance(angle, bool)
                or not isinstance(angle, Real)
                or not 0 <= angle <= 345
                or not math.isfinite(angle)
            ):
                raise ValueError("rotation angles must be finite and in [0, 345]")
            with Image.open(path) as source:
                image = source.convert("RGB")
            if angle is not None:
                image = image.rotate(
                    angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=0
                )
            image = image.resize((self.res, self.res), Image.Resampling.BICUBIC)
            features[index] = describe_rgb(np.asarray(image, dtype=np.float64) / 255)
        return features


def coverage_map(window_scores: np.ndarray, res: int) -> np.ndarray:
    """Average scores uniformly over each window's actual 32x32 footprint.

    The ``[nw, nw]`` score grid uses stride 16. Boundary pixels average one
    or two windows and interior pixels average four. Return the resized-image
    coordinates as float64 ``[res, res]``; native resize and Gaussian smoothing
    belong to the shared postprocessing stage.
    """
    _validate_res(res)
    scores = np.asarray(window_scores, dtype=np.float64)
    nw = (res - 32) // 16 + 1
    if scores.shape != (nw, nw):
        raise ValueError(f"window scores must have shape {(nw, nw)} for res={res}")
    if not np.isfinite(scores).all():
        raise ValueError("window scores must be finite")
    # A pixel's membership changes only on 16-pixel boundaries. Accumulate
    # the four quadrant contributions on this compact grid, then repeat.
    total = np.zeros((nw + 1, nw + 1), dtype=np.float64)
    count = np.zeros_like(total)
    for row in range(2):
        for col in range(2):
            total[row : row + nw, col : col + nw] += scores
            count[row : row + nw, col : col + nw] += 1
    return np.repeat(np.repeat(total / count, 16, axis=0), 16, axis=1)
