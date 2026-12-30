"""Whole-image postprocessing matching SubspaceAD's released pipeline.

Adapted from SubspaceAD's ``post_process/scoring.py`` and ``main.py``
(Apache-2.0). Modified for SubInspect: narrow public API, explicit validation,
and a PIL nearest-neighbor mask helper; optional research branches are omitted.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _check_2d(array: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty 2D array")
    return array


def _check_resolution(res: int) -> int:
    if (
        isinstance(res, (bool, np.bool_))
        or not isinstance(res, (int, np.integer))
        or res <= 0
    ):
        raise ValueError("res must be a positive integer")
    return int(res)


def anomaly_map(grid: np.ndarray, res: int) -> np.ndarray:
    """Resize a patch-score grid and apply the upstream 3x3 Gaussian blur.

    Scores become float32 before OpenCV bilinear interpolation. The Gaussian
    sigma is 4.0 and OpenCV's default reflected border handling is retained.
    Scores are never normalized, so different images remain comparable.
    """
    grid = _check_2d(grid, "grid")
    res = _check_resolution(res)
    resized = cv2.resize(
        grid.astype(np.float32, copy=False), (res, res), interpolation=cv2.INTER_LINEAR
    )
    return cv2.GaussianBlur(resized, (3, 3), 4.0)


def resize_mask(mask: np.ndarray, res: int) -> np.ndarray:
    """Resize a ground-truth mask with PIL nearest interpolation; return 0/1 uint8.

    This matches the upstream whole-image, no-crop mask path. PIL's sampling
    coordinates differ from OpenCV's nearest-neighbor implementation.
    """
    mask = _check_2d(mask, "mask")
    res = _check_resolution(res)
    binary = Image.fromarray((mask > 0).astype(np.uint8))
    return (
        np.asarray(binary.resize((res, res), resample=Image.Resampling.NEAREST)) > 0
    ).astype(np.uint8)


def image_score(heatmap: np.ndarray) -> float:
    """Return the upstream ``mtop1p`` score: mean of the top floor(1%) pixels.

    At least one pixel is selected. Retaining argpartition's selected ordering
    also retains the upstream floating-point reduction behavior.
    """
    flat = _check_2d(heatmap, "heatmap").ravel()
    k = max(1, int(flat.size * 0.01))
    indices = np.argpartition(flat, -k)[-k:]
    return float(np.mean(flat[indices]))
