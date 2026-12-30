#!/usr/bin/env python3
"""Offline scientific metric audit against an independent threshold-curve oracle.

Run ``python tools/verify_metrics.py``. Only small deterministic fixtures are
pooled by the oracle; production metrics use disk-backed streaming. No released
implementation or downloads are needed.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score

# Support a source checkout as well as an installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from subinspect.evaluation.metrics import compute_aupro, evaluate


def threshold_curve_aupro(maps, masks, cap=0.3):
    """Construct every unique-score point, then clip and integrate the curve."""
    scores, truths, weights = [], [], []
    total_regions = 0
    for heatmap, mask in zip(maps, masks):
        components, count = label(mask, structure=np.ones((3, 3)))
        region_weights = np.zeros(mask.shape, dtype=np.float64)
        for region_id in range(1, count + 1):
            member = components == region_id
            region_weights[member] = 1.0 / np.count_nonzero(member)
        total_regions += count
        scores.extend(heatmap.ravel().tolist())
        truths.extend(mask.ravel().tolist())
        weights.extend(region_weights.ravel().tolist())
    scores, truths, weights = np.asarray(scores), np.asarray(truths, dtype=bool), np.asarray(weights)
    n_negative = np.count_nonzero(~truths)
    if not total_regions or not n_negative:
        return float("nan")
    points = [(0.0, 0.0)]
    for score in sorted(set(scores), reverse=True):
        selected = scores >= score
        points.append((np.count_nonzero(selected & ~truths) / n_negative,
                       weights[selected].sum() / total_regions))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        if x1 <= x0 or x0 >= cap:
            continue
        endpoint = min(cap, x1)
        interpolated = y0 + (y1 - y0) * (endpoint - x0) / (x1 - x0)
        area += (endpoint - x0) * (y0 + interpolated) / 2
    return float(area / cap)


def _check(name, maps, masks):
    labels = [int(mask.any()) for mask in masks]
    result = evaluate(labels, masks, maps, image_scores=[float(i) for i in range(len(maps))])
    expected_pro = threshold_curve_aupro(maps, masks)
    expected_pixel = roc_auc_score(np.concatenate([m.ravel() for m in masks]),
                                   np.concatenate([m.ravel() for m in maps]))
    pro_difference = abs(result["au_pro"] - expected_pro)
    pixel_difference = abs(result["pixel_auroc"] - expected_pixel)
    if max(pro_difference, pixel_difference) > 2e-13:
        raise AssertionError(f"{name}: AU-PRO difference={pro_difference}, pixel AUROC difference={pixel_difference}")
    return result, pro_difference, pixel_difference


def main() -> None:
    mask = np.array([[0, 0], [0, 1]], dtype=np.uint8)
    fixtures = [
        ("perfect_binary", [mask.astype(float)], [mask]),
        ("constant_tie", [np.zeros(mask.shape)], [mask]),
        ("cap_within_tie", [np.array([[2., 1., 1., 0., 1.]])], [np.array([[0, 0, 0, 0, 1]])]),
    ]
    region_mask = np.zeros((5, 5), dtype=np.uint8)
    region_mask[(0, 1, 2, 4), (0, 1, 2, 0)] = 1
    region_map = np.arange(25, dtype=float).reshape(5, 5) / 100
    region_map[region_mask == 1] = -1.
    region_map[0, 0] = region_map[4, 0] = 1.
    fixtures.append(("equal_8connected_regions", [region_map], [region_mask]))
    for name, maps, masks in fixtures:
        result, pro_difference, pixel_difference = _check(name, maps, masks)
        print(f"{name}: AU-PRO={result['au_pro']:.16g} oracle_diff={pro_difference:.3g} "
              f"pixel_AUROC={result['pixel_auroc']:.16g} sklearn_diff={pixel_difference:.3g}")
    assert compute_aupro(fixtures[0][1], fixtures[0][2]) == 1.0
    assert np.isclose(compute_aupro(fixtures[1][1], fixtures[1][2]), .15)
    assert np.isclose(compute_aupro([region_map], [region_mask]), 2 / 3)
    maximum_pro = maximum_pixel = 0.0
    for seed in range(64):
        rng = np.random.default_rng(seed)
        shapes = [(3, 7), (8, 5), (2, 4)]
        masks = [rng.integers(0, 2, size=shape, dtype=np.uint8) for shape in shapes]
        maps = [(rng.integers(-2, 4, size=shape).astype(float) if seed % 2 else rng.normal(size=shape))
                for shape in shapes]
        _, pro_difference, pixel_difference = _check(f"random_{seed}", maps, masks)
        maximum_pro = max(maximum_pro, pro_difference)
        maximum_pixel = max(maximum_pixel, pixel_difference)
    print(f"64 variable-size continuous/discrete fixtures: max_AU-PRO_diff={maximum_pro:.3g} "
          f"max_pixel_AUROC_diff={maximum_pixel:.3g}")
    print("PASS: exact all-threshold AU-PRO, grouped ties, FPR cap .3, equal 8-connected regions, raw pixel AUROC")


if __name__ == "__main__":
    main()
