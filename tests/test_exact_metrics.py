"""Compare streaming integration to an independent full-threshold curve oracle."""

import numpy as np
import pytest
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score

import subinspect.evaluation.metrics as metrics


def brute_force_curve(maps, masks, cap=.3):
    """Enumerate all score groups, then integrate clipped linear segments."""
    weights, n_regions = [], 0
    for mask in masks:
        regions, count = label(mask, structure=np.ones((3, 3)))
        weight = np.zeros(mask.shape, dtype=np.float64)
        for region in range(1, count + 1):
            selected = regions == region
            weight[selected] = 1. / selected.sum()
        weights.append(weight.ravel())
        n_regions += count
    scores = np.concatenate([x.ravel() for x in maps])
    truth = np.concatenate([x.ravel() for x in masks]).astype(bool)
    weights = np.concatenate(weights)
    n_negative = (~truth).sum()
    if not n_regions or not n_negative:
        return float("nan")
    xs, ys = [0.], [0.]
    for threshold in np.unique(scores)[::-1]:
        predicted = scores >= threshold
        xs.append(np.sum(predicted & ~truth) / n_negative)
        ys.append(weights[predicted].sum() / n_regions)
    area = 0.
    for x0, x1, y0, y1 in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        end = min(x1, cap)
        if end > x0:
            yend = y0 + (y1 - y0) * (end - x0) / (x1 - x0)
            area += (end - x0) * (y0 + yend) / 2
    return area / cap


def test_perfect_binary_and_constant_tie():
    masks = [np.array([[0, 0], [0, 1]], dtype=np.uint8)]
    assert metrics.compute_aupro([masks[0].astype(float)], masks) == 1.
    assert metrics.compute_aupro([np.zeros((2, 2))], masks) == pytest.approx(.15)


def test_eight_connectivity_region_equal_and_positive_only_thresholds():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[(0, 1, 2, 4), (0, 1, 2, 0)] = 1
    heatmap = np.arange(25, dtype=float).reshape(5, 5) / 100
    heatmap[mask == 1] = -1.
    heatmap[0, 0] = heatmap[4, 0] = 1.
    # Three diagonal pixels form one region; the isolated pixel forms another.
    # Detected fractions are 1/3 and 1, giving 2/3 independent of their areas.
    actual = metrics.compute_aupro([heatmap], [mask])
    assert actual == pytest.approx(2 / 3)
    assert actual == pytest.approx(brute_force_curve([heatmap], [mask]))
    assert actual != pytest.approx(2 / 4)  # Pixel weighting is incorrect for PRO.


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("seed", range(24))
def test_exact_variable_native_sizes_against_curve_and_sklearn(discrete, seed, tmp_path, monkeypatch):
    rng = np.random.default_rng(seed)
    shapes = [(3, 7), (8, 5), (2, 4), (5, 9)]
    masks = [rng.integers(0, 2, size=shape, dtype=np.uint8) for shape in shapes]
    masks[0][:] = 0
    masks[1][0, 0] = 1
    maps = [(rng.integers(-2, 4, size=s).astype(float) if discrete else rng.normal(size=s)) for s in shapes]
    labels = [int(x.any()) for x in masks]
    image_scores = rng.normal(size=len(shapes))
    monkeypatch.setattr(metrics, "_CHUNK_SIZE", 3)  # Cross chunks and image boundaries.
    with metrics.StreamingEvaluator(work_dir=tmp_path) as evaluator:
        for target, mask, heatmap, score in zip(labels, masks, maps, image_scores):
            evaluator.update(target, mask, heatmap, score)
        actual = evaluator.compute()
    assert not list(tmp_path.iterdir())
    expected_pro = brute_force_curve(maps, masks)
    expected_pixel = roc_auc_score(np.concatenate([m.ravel() for m in masks]),
                                   np.concatenate([m.ravel() for m in maps]))
    assert actual["au_pro"] == pytest.approx(expected_pro, abs=2e-14)
    assert actual["pixel_auroc"] == pytest.approx(expected_pixel, abs=2e-14)
    assert metrics.compute_aupro(maps, masks) == pytest.approx(expected_pro, abs=2e-14)
    batch = metrics.evaluate(labels, masks, maps, image_scores=image_scores)
    assert batch == pytest.approx(actual, abs=2e-14)


def test_cap_splits_a_tied_negative_group():
    mask = np.array([[0, 0, 0, 0, 1]])
    heatmap = np.array([[2., 1., 1., 0., 1.]])
    # The positive's tied ramp is [.25,.75]; cap .3 cuts through it.
    expected = ((.3 - .25) ** 2 / (2 * .5)) / .3
    assert metrics.compute_aupro([heatmap], [mask]) == pytest.approx(expected)
    assert brute_force_curve([heatmap], [mask]) == pytest.approx(expected)
