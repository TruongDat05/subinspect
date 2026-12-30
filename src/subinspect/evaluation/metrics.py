"""Four raw-score benchmark metrics, on a 0--1 scale.

Adapted from SubspaceAD ``main.py`` (Apache-2.0). Modified for SubInspect:
typed reusable evaluation, shape validation, bounding-box component extraction
instead of repeated full-image scans, and NumPy 2-compatible integration.
The AU-PRO thresholds, ties, anchor, interpolation, and reduction order match
the released implementation, including its finite-sample edge behavior.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import find_objects, generate_binary_structure, label
from sklearn.metrics import average_precision_score, roc_auc_score

from subinspect.core.postprocess import image_score

METRICS = ("image_auroc", "image_ap", "pixel_auroc", "au_pro")


def compute_aupro(anomaly_maps: np.ndarray, gt_masks: np.ndarray) -> float:
    """Upstream AU-PRO: 300 negative-quantile thresholds, FPR cap .3, 8-connectivity.

    Regions have equal weight regardless of area; normal pixels are pooled
    across images. Comparisons use >=, and integration starts at (0, 0).
    Undefined cases (nonfinite predictions, no regions, or no negatives)
    return NaN. Float32 predictions intentionally match upstream AU-PRO.
    """
    preds = np.asarray(anomaly_maps, dtype=np.float32)
    gts = np.asarray(gt_masks, dtype=np.uint8)
    if preds.ndim != 3 or preds.shape != gts.shape:
        raise ValueError("maps and masks must have identical [N,H,W] shapes")
    if preds.size == 0 or not np.isfinite(preds).all():
        return float("nan")

    region_sorted_scores = []
    structure = generate_binary_structure(2, 2)
    for i in range(gts.shape[0]):
        labeled, _ = label(gts[i], structure=structure)
        # find_objects returns components in label order, as in upstream.
        for region_id, slices in enumerate(find_objects(labeled), start=1):
            region_scores = preds[i][slices][labeled[slices] == region_id]
            region_sorted_scores.append(np.sort(region_scores))
    if not region_sorted_scores:
        return float("nan")

    neg_sorted = np.sort(preds[gts == 0])
    n_neg = neg_sorted.size
    if n_neg == 0:
        return float("nan")

    fpr_limit = 0.3
    num_thresholds = 300
    target_fprs = np.linspace(0.0, fpr_limit, num_thresholds + 1)[1:]
    q_idx = np.clip(
        np.floor((1.0 - target_fprs) * (n_neg - 1)).astype(np.int64), 0, n_neg - 1
    )
    thresholds = neg_sorted[q_idx]
    fp_counts = n_neg - np.searchsorted(neg_sorted, thresholds, side="left")
    fprs = fp_counts.astype(np.float64) / n_neg

    pros_accum = np.zeros(num_thresholds, dtype=np.float64)
    for region_scores in region_sorted_scores:
        ge_counts = region_scores.size - np.searchsorted(
            region_scores, thresholds, side="left"
        )
        pros_accum += ge_counts / region_scores.size
    pros = pros_accum / len(region_sorted_scores)

    order = np.argsort(fprs, kind="stable")
    fprs_s = np.concatenate([[0.0], fprs[order]])
    pros_s = np.concatenate([[0.0], pros[order]])
    if fprs_s[-1] > fpr_limit:
        cut = np.searchsorted(fprs_s, fpr_limit, side="right")
        f0, f1 = fprs_s[cut - 1], fprs_s[cut]
        p0, p1 = pros_s[cut - 1], pros_s[cut]
        p_at = p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0) if f1 > f0 else p0
        fprs_s = np.concatenate([fprs_s[:cut], [fpr_limit]])
        pros_s = np.concatenate([pros_s[:cut], [p_at]])
    elif fprs_s[-1] < fpr_limit:
        fprs_s = np.concatenate([fprs_s, [fpr_limit]])
        pros_s = np.concatenate([pros_s, [pros_s[-1]]])
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrate(pros_s, fprs_s) / fpr_limit)


def evaluate(
    labels: list[int], masks: np.ndarray, maps: np.ndarray
) -> dict[str, float]:
    """Evaluate raw, unnormalized whole-image scores and pooled pixels.

    Image AP uses sklearn's average_precision_score (not trapezoidal PR area).
    Single-class image/pixel populations produce NaN for their respective
    metrics, matching the upstream guards. Empty batches return four NaNs.
    """
    labels_arr = np.asarray(labels)
    maps = np.asarray(maps)
    masks = np.asarray(masks)
    if maps.ndim != 3 or maps.shape != masks.shape or 0 in maps.shape[1:]:
        raise ValueError(
            "maps and masks must have identical [N,H,W] shapes with H,W > 0"
        )
    if labels_arr.ndim != 1 or labels_arr.size != maps.shape[0]:
        raise ValueError("labels must contain one binary value per image")
    if not np.isin(labels_arr, [0, 1]).all() or not np.isin(masks, [0, 1]).all():
        raise ValueError("labels and masks must contain only binary 0/1 values")
    result = dict.fromkeys(METRICS, float("nan"))
    if maps.shape[0] == 0:
        return result

    scores = np.asarray([image_score(heatmap) for heatmap in maps])
    if np.unique(labels_arr).size > 1:
        result["image_auroc"] = float(roc_auc_score(labels_arr, scores))
        result["image_ap"] = float(average_precision_score(labels_arr, scores))
    pixels = masks.ravel()
    if (pixels == 1).any() and (pixels == 0).any():
        result["pixel_auroc"] = float(roc_auc_score(pixels, maps.ravel()))
    result["au_pro"] = compute_aupro(maps, masks)
    return result
