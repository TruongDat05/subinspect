"""Independent numerical checks of paper Eq. 7 and pixel localization."""

import numpy as np
import pytest
from PIL import Image

from subinspect.core.postprocess import anomaly_map, image_score, resize_mask


@pytest.mark.parametrize(
    "size,selected",
    [(1, 1), (99, 1), (100, 1), (101, 2), (199, 2), (200, 2), (1000, 10)],
)
def test_image_score_uses_linear_99th_percentile(size, selected):
    grid = np.arange(size, dtype=np.float64).reshape(1, -1)
    expected = (size - selected + size - 1) / 2
    assert image_score(grid) == expected


def test_image_score_includes_all_percentile_ties():
    grid = np.array([0.0] * 980 + [1.0] * 19 + [10.0]).reshape(20, 50)
    # The linear 99th percentile is 1: all 20 tail values must participate.
    assert image_score(grid) == pytest.approx(29 / 20)
    assert image_score(np.full((2, 3), 7.0)) == 7


def test_image_score_preserves_raw_patch_precision():
    grid = np.array([[1.0, 1.0 + 1e-9]], dtype=np.float64)
    assert image_score(grid) == 1.0 + 1e-9


def _analytical_kernel():
    coordinates = np.arange(-16, 17, dtype=np.float64)
    weights = np.exp(-(coordinates**2) / (2 * 4**2))
    return weights / weights.sum()


def test_gaussian_is_normalized_sigma_four_with_full_33_sample_support():
    grid = np.zeros((49, 49), dtype=np.float64)
    grid[24, 24] = 1
    result = anomaly_map(grid, grid.shape)
    weights = _analytical_kernel()
    expected = np.zeros_like(grid)
    expected[8:41, 8:41] = np.outer(weights, weights)
    np.testing.assert_allclose(result, expected, atol=1e-17, rtol=1e-14)
    assert result.sum() == pytest.approx(1)
    assert np.count_nonzero(result) == 33 * 33
    assert result[24, 8] > 0 and result[24, 7] == 0


def _bilinear_by_coordinates(grid, shape):
    # Pixel-center bilinear interpolation, with edge clipping, independently
    # of OpenCV. Non-square output catches swapped height and width.
    y = np.clip(
        (np.arange(shape[0]) + 0.5) * grid.shape[0] / shape[0] - 0.5,
        0,
        grid.shape[0] - 1,
    )
    x = np.clip(
        (np.arange(shape[1]) + 0.5) * grid.shape[1] / shape[1] - 0.5,
        0,
        grid.shape[1] - 1,
    )
    low_y, low_x = np.floor(y).astype(int), np.floor(x).astype(int)
    high_y = np.minimum(low_y + 1, grid.shape[0] - 1)
    high_x = np.minimum(low_x + 1, grid.shape[1] - 1)
    wy, wx = (y - low_y)[:, None], (x - low_x)[None, :]
    return (
        (1 - wy) * (1 - wx) * grid[low_y[:, None], low_x]
        + wy * (1 - wx) * grid[high_y[:, None], low_x]
        + (1 - wy) * wx * grid[low_y[:, None], high_x]
        + wy * wx * grid[high_y[:, None], high_x]
    )


def test_map_resizes_to_rectangular_native_shape_before_reflected_smoothing():
    grid = np.array([[0.0, 3.0, 2.0], [7.0, -2.0, 1.0]])
    shape = (19, 31)
    resized = _bilinear_by_coordinates(grid, shape)
    # numpy 'symmetric' pads half-sample reflected edges; convolve the
    # analytical Gaussian in each axis without using SciPy's filter.
    weights = _analytical_kernel()
    padded = np.pad(resized, ((16, 16), (0, 0)), mode="symmetric")
    smoothed = np.tensordot(
        np.lib.stride_tricks.sliding_window_view(padded, 33, axis=0),
        weights,
        axes=(-1, 0),
    )
    padded = np.pad(smoothed, ((0, 0), (16, 16)), mode="symmetric")
    expected = np.tensordot(
        np.lib.stride_tricks.sliding_window_view(padded, 33, axis=1),
        weights,
        axes=(-1, 0),
    )
    actual = anomaly_map(grid, shape)
    assert actual.shape == shape
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert actual.max() > 1  # raw maps are not normalized for evaluation


def test_constant_map_retains_scale_at_boundaries():
    np.testing.assert_allclose(anomaly_map(np.full((2, 3), 9.0), (7, 11)), 9.0)


def test_legacy_mask_sampling_is_pil_nearest_and_binary():
    mask = np.array([[0, 255, 0], [255, 0, 0]], dtype=np.uint8)
    expected = (
        np.asarray(Image.fromarray(mask).resize((5, 5), Image.Resampling.NEAREST)) > 0
    ).astype(np.uint8)
    np.testing.assert_array_equal(resize_mask(mask, 5), expected)


@pytest.mark.parametrize(
    "shape",
    [11, [3, 4], (), (1,), (1, 2, 3), (0, 2), (-1, 2), (1.5, 2), (True, 2)],
)
def test_map_rejects_invalid_native_shape(shape):
    with pytest.raises(ValueError):
        anomaly_map(np.ones((2, 2)), shape)


@pytest.mark.parametrize(
    "grid",
    [[], [1, 2], np.empty((0, 2)), [[np.nan]], [[np.inf]], [["1"]], [[1j]], [[True]]],
)
def test_scoring_rejects_empty_nonfinite_and_nonreal_arrays(grid):
    with pytest.raises(ValueError):
        image_score(grid)
    with pytest.raises(ValueError):
        anomaly_map(grid, (3, 4))
