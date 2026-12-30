"""Synthetic checks for score fidelity and upstream metric edge behavior."""

import cv2
import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from subinspect.core.postprocess import anomaly_map, image_score, resize_mask
from subinspect.evaluation.metrics import METRICS, compute_aupro, evaluate


def test_postprocess_matches_opencv_upstream_order():
    grid = np.array([[0.0, 3.0, 2.0], [7.0, -2.0, 1.0]], dtype=np.float64)
    expected = cv2.GaussianBlur(
        cv2.resize(grid.astype(np.float32), (11, 11), interpolation=cv2.INTER_LINEAR),
        (3, 3),
        4.0,
    )
    actual = anomaly_map(grid, 11)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32
    assert actual.max() > 1  # no per-image min-max normalization


def test_mask_sampling_is_pil_nearest_and_binary():
    mask = np.array([[0, 255, 0], [255, 0, 0]], dtype=np.uint8)
    expected = (
        np.asarray(Image.fromarray(mask).resize((5, 5), Image.Resampling.NEAREST)) > 0
    ).astype(np.uint8)
    actual = resize_mask(mask, 5)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.uint8
    assert not np.array_equal(
        actual,
        cv2.resize(
            (mask > 0).astype(np.uint8), (5, 5), interpolation=cv2.INTER_NEAREST
        ),
    )


@pytest.mark.parametrize(
    "size,k", [(1, 1), (99, 1), (100, 1), (199, 1), (200, 2), (1000, 10)]
)
def test_image_score_uses_floor_top_one_percent(size, k):
    heatmap = np.arange(size, dtype=np.float32).reshape(1, -1)
    assert image_score(heatmap) == np.mean(np.arange(size - k, size, dtype=np.float32))


def test_four_metrics_use_raw_scores_sklearn_ap_and_pooled_pixels():
    labels = [0, 1, 0, 1]
    maps = np.array(
        [
            [[0, 0.1], [0.2, 0.3]],
            [[0, 0.4], [0.7, 0.8]],
            [[0, 0.6], [0.8, 0.9]],
            [[0, 0.3], [0.4, 0.5]],
        ],
        dtype=np.float32,
    )
    masks = np.array(
        [[[0, 0], [0, 0]], [[0, 0], [1, 1]], [[0, 0], [0, 0]], [[0, 0], [0, 1]]],
        dtype=np.uint8,
    )
    actual = evaluate(labels, masks, maps)
    scores = [float(x.max()) for x in maps]
    assert tuple(actual) == METRICS
    assert actual["image_auroc"] == roc_auc_score(labels, scores)
    assert actual["image_ap"] == average_precision_score(labels, scores)
    assert actual["pixel_auroc"] == roc_auc_score(masks.ravel(), maps.ravel())
    normalized = np.stack([(x - x.min()) / (x.max() - x.min()) for x in maps])
    assert actual["pixel_auroc"] != roc_auc_score(masks.ravel(), normalized.ravel())


def test_float64_raw_ranking_is_not_reduced_to_float32():
    maps = np.array([[[1.0]], [[1.0 + 1e-9]]], dtype=np.float64)
    masks = np.array([[[0]], [[1]]], dtype=np.uint8)
    actual = evaluate([0, 1], masks, maps)
    assert actual["image_auroc"] == actual["pixel_auroc"] == 1.0


def test_aupro_retains_anchor_and_tied_negative_edge_behavior():
    masks = np.array([[[0, 0], [0, 1]]], dtype=np.uint8)
    perfect = np.array([[[0, 0], [0, 1]]], dtype=np.float32)
    # All >= thresholds produce (FPR, PRO)=(1,1); interpolation from the
    # upstream (0,0) anchor to FPR=.3 gives a triangle with normalized area .15.
    assert compute_aupro(perfect, masks) == pytest.approx(0.15)
    assert compute_aupro(np.zeros_like(perfect), masks) == pytest.approx(0.15)


def test_aupro_eight_connectivity_and_equal_region_weight():
    # Diagonal pixels form one 8-connected region. Its mean detected fraction
    # is 1/3, and the isolated region contributes 1: mean PRO is 2/3.
    masks = np.zeros((1, 5, 5), dtype=np.uint8)
    masks[0, (0, 1, 2, 4), (0, 1, 2, 0)] = 1
    maps = np.arange(25, dtype=np.float32).reshape(1, 5, 5) / 100
    maps[masks == 1] = -1
    maps[0, 0, 0] = maps[0, 4, 0] = 1
    n_neg = int((masks == 0).sum())
    expected = (2 / 3) * (1 - 1 / (n_neg * 0.3))
    assert compute_aupro(maps, masks) == pytest.approx(expected)


@pytest.mark.parametrize("value", [0, 1])
def test_single_class_undefined_metrics(value):
    maps = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    masks = np.full(maps.shape, value, dtype=np.uint8)
    actual = evaluate([value, value], masks, maps)
    assert all(np.isnan(actual[key]) for key in METRICS)


def test_empty_evaluation_returns_nans():
    actual = evaluate([], np.empty((0, 3, 3), dtype=np.uint8), np.empty((0, 3, 3)))
    assert all(np.isnan(actual[key]) for key in METRICS)


def test_nonfinite_aupro_is_undefined():
    assert np.isnan(compute_aupro(np.array([[[0, np.nan]]]), np.array([[[0, 1]]])))


@pytest.mark.parametrize(
    "labels,masks,maps",
    [
        ([0], np.zeros((2, 2, 2)), np.zeros((2, 2, 2))),
        ([2], np.zeros((1, 2, 2)), np.zeros((1, 2, 2))),
        ([0], np.zeros((1, 2, 3)), np.zeros((1, 2, 2))),
        ([0], np.full((1, 2, 2), 255), np.zeros((1, 2, 2))),
    ],
)
def test_invalid_evaluation_inputs_are_rejected(labels, masks, maps):
    with pytest.raises(ValueError):
        evaluate(labels, masks, maps)


@pytest.mark.parametrize("res", [0, -1, 1.5, True])
def test_invalid_resolution_is_rejected(res):
    with pytest.raises(ValueError):
        anomaly_map(np.ones((2, 2)), res)
    with pytest.raises(ValueError):
        resize_mask(np.ones((2, 2)), res)
