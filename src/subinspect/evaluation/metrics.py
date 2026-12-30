"""Exact raw-score metrics with disk-backed, image-at-a-time accumulation.

AU-PRO integrates all unique thresholds up to FPR .3 with linear interpolation
of simultaneous score ties. Every 8-connected region has equal weight. Image
scores must be supplied separately, before dense-map postprocessing.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = ("image_auroc", "image_ap", "pixel_auroc", "au_pro")
_FPR_CAP = 0.3
_CHUNK_SIZE = 65_536


class _NonFinitePrediction(ValueError):
    """Distinguish the compatibility wrapper's undefined nonfinite case."""


class StreamingEvaluator:
    """Accumulate native-size maps without pooling pixel arrays in memory.

    Use as ``with StreamingEvaluator(work_dir=folder) as evaluator: ...``.
    ``work_dir`` is an optional existing parent for temporary files, removed on
    context exit even on failure. Negative scores are sorted in place in a
    float64 memory map; foreground scores and inverse region areas are read in
    bounded chunks. Memory scales with one image, a chunk, and image scores.

    Masks are binary, with foreground present exactly when label is 1. Scores
    must be finite real numbers; float32/float64 rankings are preserved. After
    compute(), results can be read again but updates are forbidden.
    """

    def __init__(self, work_dir: str | Path | None = None) -> None:
        self.work_dir = work_dir
        self._temporary: TemporaryDirectory | None = None
        self._negative_file: BinaryIO | None = None
        self._positive_file: BinaryIO | None = None
        self._entered = False
        self._active = False
        self._result: dict[str, float] | None = None
        self._labels: list[int] = []
        self._image_scores: list[float] = []
        self._n_negative = self._n_positive = self._n_regions = 0

    def __enter__(self) -> StreamingEvaluator:
        if self._entered:
            raise RuntimeError("an evaluator can only be entered once")
        self._entered = True
        self._temporary = TemporaryDirectory(prefix="subinspect-metrics-", dir=self.work_dir)
        self._directory = Path(self._temporary.name)
        try:
            self._negative_file = (self._directory / "negative.bin").open("w+b")
            self._positive_file = (self._directory / "positive.bin").open("w+b")
        except BaseException:
            self.close()
            raise
        self._active = True
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Close handles and remove this evaluator's temporary directory."""
        self._active = False
        for handle in (self._negative_file, self._positive_file):
            if handle is not None:
                handle.close()
        if self._temporary is not None:
            self._temporary.cleanup()

    def _check_active(self) -> None:
        if not self._active:
            raise RuntimeError("use StreamingEvaluator inside a with block")

    def update(self, label: int, mask: np.ndarray, heatmap: np.ndarray, image_score: float) -> None:
        """Append one raw map and its independently pooled image score.

        Validation happens before writing. H and W may differ between updates.
        """
        self._check_active()
        if self._result is not None:
            raise RuntimeError("cannot update after compute()")
        mask, raw = np.asarray(mask), np.asarray(heatmap)
        if mask.ndim != 2 or mask.shape != raw.shape or 0 in mask.shape:
            raise ValueError("mask and heatmap must have identical nonempty [H,W] shapes")
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("mask must contain only binary 0/1 values")
        if np.ndim(label) != 0 or label not in (0, 1):
            raise ValueError("label must be a binary 0/1 scalar")
        if bool(label) != bool(mask.any()):
            raise ValueError("label must be 1 exactly when mask contains foreground")
        if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
            raise ValueError("heatmap must contain real numeric scores")
        raw = raw.astype(np.float64, copy=False)
        if not np.isfinite(raw).all():
            raise _NonFinitePrediction("heatmap must contain only finite scores")
        score = np.asarray(image_score)
        if score.ndim != 0 or not np.issubdtype(score.dtype, np.number) or np.iscomplexobj(score):
            raise ValueError("image_score must be a finite real scalar")
        score_value = float(score)
        if not np.isfinite(score_value):
            raise _NonFinitePrediction("image_score must be finite")

        foreground = mask.astype(bool, copy=False)
        regions, n_regions = connected_components(foreground, structure=np.ones((3, 3)))
        negative = raw[~foreground]
        positive = np.empty((int(foreground.sum()), 2), dtype=np.float64)
        positive[:, 0] = raw[foreground]
        if n_regions:
            areas = np.bincount(regions.ravel())
            positive[:, 1] = 1.0 / areas[regions[foreground]]
        negative.tofile(self._negative_file)
        positive.tofile(self._positive_file)
        self._n_negative += negative.size
        self._n_positive += positive.shape[0]
        self._n_regions += n_regions
        self._labels.append(int(label))
        self._image_scores.append(score_value)

    def compute(self) -> dict[str, float]:
        """Return all metrics; undefined populations yield NaN.

        A positive at score s contributes a step when no negatives tie s, or a
        linear ramp across the tied-negative FPR interval. Integrating these
        events requires only sorted negatives, never a global positive sort.
        """
        self._check_active()
        if self._result is not None:
            return self._result.copy()
        result = dict.fromkeys(METRICS, float("nan"))
        if len(set(self._labels)) == 2:
            result["image_auroc"] = float(roc_auc_score(self._labels, self._image_scores))
            result["image_ap"] = float(average_precision_score(self._labels, self._image_scores))
        if self._n_negative and self._n_positive:
            self._negative_file.flush()
            self._positive_file.flush()
            negatives = np.memmap(self._directory / "negative.bin", mode="r+", dtype=np.float64,
                                  shape=(self._n_negative,))
            try:
                # Numeric quicksort uses only logarithmic auxiliary storage.
                negatives.sort(kind="quicksort")
                self._positive_file.seek(0)
                pixel_area = pro_area = 0.0
                while True:
                    records = np.fromfile(self._positive_file, dtype=np.float64, count=2 * _CHUNK_SIZE)
                    if not records.size:
                        break
                    records = records.reshape(-1, 2)
                    left = np.searchsorted(negatives, records[:, 0], side="left")
                    right = np.searchsorted(negatives, records[:, 0], side="right")
                    # Pairwise credit is 1 for a lower negative and .5 for a tie.
                    pixel_area += float(np.sum((left.astype(np.float64) + right) / (2 * self._n_negative)))
                    start = (self._n_negative - right) / self._n_negative
                    width = (right - left) / self._n_negative
                    distance = np.maximum(_FPR_CAP - start, 0.0)
                    integral = distance.copy()
                    tied = width > 0
                    ramp = tied & (distance < width)
                    integral[tied & ~ramp] -= width[tied & ~ramp] / 2
                    integral[ramp] = distance[ramp] ** 2 / (2 * width[ramp])
                    pro_area += float(np.sum(integral * records[:, 1]))
                result["pixel_auroc"] = pixel_area / self._n_positive
                result["au_pro"] = pro_area / (self._n_regions * _FPR_CAP)
            finally:
                negatives._mmap.close()
        self._result = result
        return result.copy()


def evaluate(labels: Sequence[int], masks: Sequence[np.ndarray], maps: Sequence[np.ndarray],
             *, image_scores: Sequence[float]) -> dict[str, float]:
    """Evaluate variable-size raw maps with explicit pre-postprocess image scores.

    Image AP uses sklearn average precision, not trapezoidal PR area. Empty
    evaluations and single-class populations yield NaN for undefined metrics.
    """
    if np.ndim(labels) != 1 or not (len(labels) == len(masks) == len(maps) == len(image_scores)):
        raise ValueError("labels, masks, maps and image_scores must contain one entry per image")
    with StreamingEvaluator() as evaluator:
        for label, mask, heatmap, score in zip(labels, masks, maps, image_scores):
            evaluator.update(label, mask, heatmap, score)
        return evaluator.compute()


def compute_aupro(anomaly_maps: Sequence[np.ndarray], gt_masks: Sequence[np.ndarray]) -> float:
    """Exact region-equal AU-PRO at FPR .3 with 8-connected regions.

    Inputs may have different native image sizes. All unique prediction scores,
    positive-only thresholds and grouped ties participate. Nonfinite predictions,
    no foreground regions or no negative pixels yield NaN.
    """
    if len(anomaly_maps) != len(gt_masks):
        raise ValueError("maps and masks must contain the same number of images")
    try:
        with StreamingEvaluator() as evaluator:
            for heatmap, mask in zip(anomaly_maps, gt_masks):
                evaluator.update(int(np.asarray(mask).any()), mask, heatmap, 0.0)
            return evaluator.compute()["au_pro"]
    except _NonFinitePrediction:
        return float("nan")
