"""Paper-first image scoring and native-resolution pixel localization.

Eq. 7 aggregates raw patch scores, independently of the pixel map. Section 3.4
upsamples bilinearly before Gaussian smoothing with sigma=4. The paper leaves
the finite kernel support and boundary rule unspecified; this implementation
uses a normalized 33x33 support (truncate=4) with half-sample reflected edges.
Raw scores are retained for metrics; visualization may normalize separately.

Adapted from SubspaceAD's post_process/scoring.py and main.py (Apache-2.0),
with paper-aligned scoring/localization and explicit numerical conventions.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _check_2d(array: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty 2D array")
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numeric values")
    return array


def _check_resolution(res: int) -> int:
    if (
        isinstance(res, (bool, np.bool_))
        or not isinstance(res, (int, np.integer))
        or res <= 0
    ):
        raise ValueError("res must be a positive integer")
    return int(res)


def anomaly_map(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize to native ``(height, width)``, then smooth at sigma=4.

    Float64 scores preserve raw ranking precision. A Gaussian with truncate=4
    gives radius 16, hence 33 samples per axis. ``reflect`` is SciPy's
    half-sample symmetric boundary rule. These support/boundary conventions
    make the paper's otherwise unspecified Gaussian operation reproducible.
    """
    grid = _check_2d(grid, "grid")
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError("shape must be a (height, width) tuple of positive integers")
    height, width = (_check_resolution(value) for value in shape)
    resized = cv2.resize(
        grid.astype(np.float64, copy=False), (width, height), interpolation=cv2.INTER_LINEAR
    )
    return gaussian_filter(resized, sigma=4.0, truncate=4.0, mode="reflect")


def resize_mask(mask: np.ndarray, res: int) -> np.ndarray:
    """Legacy square-mask utility; return binary uint8 using PIL nearest.

    The canonical evaluator retains native ground truth and does not call this
    helper. It remains available for external visualization utilities.
    """
    mask = _check_2d(mask, "mask")
    res = _check_resolution(res)
    binary = Image.fromarray((mask > 0).astype(np.uint8))
    return (
        np.asarray(binary.resize((res, res), resample=Image.Resampling.NEAREST)) > 0
    ).astype(np.uint8)


def image_score(grid: np.ndarray) -> float:
    """Mean patch scores at or above the 99th percentile (paper Eq. 7).

    Use the raw patch grid before resizing or smoothing. The percentile uses
    NumPy's linear interpolation convention; all scores tied at the threshold
    are included, so the selected set can contain more than 1% of patches.
    """
    flat = _check_2d(grid, "grid").astype(np.float64, copy=False).ravel()
    threshold = np.percentile(flat, 99, method="linear")
    return float(np.mean(flat[flat >= threshold]))
