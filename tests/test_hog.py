"""Independent, offline checks of the manuscript's precisely defined HOG."""

import math

import numpy as np
import pytest
from PIL import Image

from subinspect.features.hog import Hog, coverage_map, describe_rgb


def _oracle(rgb):
    """Literal window/pixel/block loops; do not reuse extractor internals.

    Each bin gets its triangular circular-distance weight independently.
    Gradients are evaluated from full-image neighbors even at window edges.
    """
    res = rgb.shape[0]
    gray = np.empty((res, res), dtype=np.float64)
    for y in range(res):
        for x in range(res):
            r, g, b = rgb[y, x]
            gray[y, x] = 0.299 * r + 0.587 * g + 0.114 * b
    nw = (res - 32) // 16 + 1
    result = np.empty((nw, nw, 324), dtype=np.float64)
    for wy in range(nw):
        for wx in range(nw):
            hist = np.zeros((4, 4, 9), dtype=np.float64)
            for dy in range(32):
                for dx in range(32):
                    y, x = wy * 16 + dy, wx * 16 + dx
                    gx = gray[y, min(res - 1, x + 1)] - gray[y, max(0, x - 1)]
                    gy = gray[min(res - 1, y + 1), x] - gray[max(0, y - 1), x]
                    magnitude = math.sqrt(gx * gx + gy * gy)
                    angle = math.atan2(gy, gx) % math.pi
                    for bin_index in range(9):
                        distance = abs(angle - bin_index * math.pi / 9)
                        distance = min(distance, math.pi - distance)
                        weight = max(0, 1 - distance / (math.pi / 9))
                        hist[dy // 8, dx // 8, bin_index] += magnitude * weight
            values = []
            for by in range(3):
                for bx in range(3):
                    block = [
                        hist[by + cy, bx + cx, bin_index]
                        for cy in range(2)
                        for cx in range(2)
                        for bin_index in range(9)
                    ]
                    norm = math.sqrt(sum(value * value for value in block) + 1e-10)
                    clipped = [min(value / norm, 0.2) for value in block]
                    norm = math.sqrt(sum(value * value for value in clipped) + 1e-10)
                    values.extend(value / norm for value in clipped)
            result[wy, wx] = values
    return result


def _normalize_known_block(hist):
    """Scalar closed-form normalization for four identical cell histograms."""
    first_norm = math.sqrt(4 * sum(value**2 for value in hist) + 1e-10)
    clipped = [min(value / first_norm, 0.2) for value in hist]
    second_norm = math.sqrt(4 * sum(value**2 for value in clipped) + 1e-10)
    return np.tile([value / second_norm for value in clipped], 4)


def test_random_rgb_matches_independent_pixel_oracle_and_order():
    rgb = np.random.default_rng(718).uniform(0, 1, (48, 48, 3))
    actual = describe_rgb(rgb)
    expected = _oracle(rgb)
    assert actual.shape == (2, 2, 324)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, atol=3e-15, rtol=3e-14)
    # Varied colors and locations make all nine block positions distinct.
    blocks = actual[0, 0].reshape(9, 36)
    assert len({block.tobytes() for block in blocks}) == 9
    assert np.linalg.norm(actual[0, 0]) == pytest.approx(3, abs=3e-9)


@pytest.mark.parametrize(
    "ax, ay, nonzero_bins",
    [
        (1, 0, {0: 1.0}),
        (0, 1, {4: 0.5, 5: 0.5}),
        (1, 1, {2: 0.75, 3: 0.25}),
        (1, -1, {6: 0.25, 7: 0.75}),
    ],
)
def test_literal_horizontal_vertical_and_diagonal_directions(ax, ay, nonzero_bins):
    y, x = np.indices((64, 64))
    gray = (ax * x + ay * y + (63 if ay < 0 else 0)) / 126
    rgb = np.repeat(gray[..., None], 3, axis=2)
    # This window lies wholly inside the image: every pixel has exactly the
    # same gradient, and every cell's raw magnitude is 64 * |gradient|.
    magnitude = 64 * 2 * math.sqrt(ax * ax + ay * ay) / 126
    hist = [nonzero_bins.get(index, 0) * magnitude for index in range(9)]
    expected = np.tile(_normalize_known_block(hist), 9)
    np.testing.assert_allclose(describe_rgb(rgb)[1, 1], expected, atol=2e-14)


def test_periodic_orientation_bins_wrap_from_160_degrees_to_zero():
    y, x = np.indices((64, 64))
    angle = math.radians(170)
    gray = 0.5 + (math.cos(angle) * (x - 31.5) + math.sin(angle) * (y - 31.5)) / 128
    rgb = np.repeat(gray[..., None], 3, axis=2)
    hist = [0.0] * 9
    hist[0] = hist[8] = 64 * (2 / 128) * 0.5
    expected = np.tile(_normalize_known_block(hist), 9)
    np.testing.assert_allclose(describe_rgb(rgb)[1, 1], expected, atol=2e-14)
    np.testing.assert_allclose(describe_rgb(1 - rgb), describe_rgb(rgb), atol=3e-14)


def test_l2_hys_clipping_and_row_major_block_cell_bin_order():
    # Sparse, differently directed edges make clipping and component order
    # observable, including hard assignment at each 8-pixel cell boundary.
    rgb = np.zeros((32, 32, 3), dtype=np.float64)
    rgb[3:8, 1:7, 0] = 1
    rgb[9:14, 10:16, 1] = 0.9
    rgb[18:25, 17:23, 2] = 0.8
    rgb[27:31, 26:32] = [0.7, 0.2, 0.4]
    actual = describe_rgb(rgb)
    np.testing.assert_allclose(actual, _oracle(rgb), atol=3e-15, rtol=3e-14)
    norms = np.linalg.norm(actual.reshape(9, 36), axis=1)
    np.testing.assert_allclose(norms[norms > 0], 1, atol=2e-9)
    assert np.max(actual) > 0.2  # The second normalization follows clipping.


def test_epsilon_is_applied_in_both_normalizations():
    y, x = np.indices((32, 32))
    gray = (x + 2 * y) * 1e-10
    rgb = np.repeat(gray[..., None], 3, axis=2)
    actual = describe_rgb(rgb)
    np.testing.assert_allclose(actual, _oracle(rgb), atol=2e-15, rtol=3e-14)
    assert 0 < np.linalg.norm(actual) < 3


def test_overlapping_windows_reuse_identical_full_image_blocks():
    rgb = np.random.default_rng(32).uniform(0, 1, (64, 64, 3))
    blocks = describe_rgb(rgb).reshape(3, 3, 3, 3, 36)
    # Windows shift two cells, while blocks shift one. Their common blocks
    # must retain the same votes, including stencil neighbors outside windows.
    np.testing.assert_array_equal(blocks[:, :-1, :, 2], blocks[:, 1:, :, 0])
    np.testing.assert_array_equal(blocks[:-1, :, 2], blocks[1:, :, 0])
    np.testing.assert_array_equal(blocks[0, 0, 2, 2], blocks[1, 1, 0, 0])


@pytest.mark.parametrize("value", [0, 0.18, 1])
def test_constant_rgb_has_exactly_zero_descriptor(value):
    actual = describe_rgb(np.full((32, 32, 3), value))
    np.testing.assert_array_equal(actual, np.zeros((1, 1, 324)))


def test_default_672_grid_shape_dtype_and_finite_values(tmp_path):
    path = tmp_path / "gradient.png"
    pixels = np.random.default_rng(9).integers(0, 256, (49, 61, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    features = Hog()([(path, None)])
    assert features.shape == (1, 41, 41, 324)
    assert features.dtype == np.float64
    assert np.isfinite(features).all()


def test_rotation_rgb_conversion_bicubic_resize_batching_and_empty(tmp_path):
    pixels = np.random.default_rng(72).integers(0, 256, (29, 43, 4), dtype=np.uint8)
    path = tmp_path / "rgba.png"
    Image.fromarray(pixels).save(path)
    hog = Hog(32)
    angles = [None, 0, 31.25, 345]
    actual = hog([(path, angle) for angle in angles])
    expected = []
    for angle in angles:
        image = Image.fromarray(pixels).convert("RGB")
        if angle is not None:
            image = image.rotate(
                angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=0
            )
        image = image.resize((32, 32), Image.Resampling.BICUBIC)
        expected.append(_oracle(np.asarray(image, dtype=np.float64) / 255))
    np.testing.assert_allclose(actual, expected, atol=3e-15, rtol=3e-14)
    np.testing.assert_array_equal(actual[:1], hog([(path, None)]))
    np.testing.assert_array_equal(actual[0], actual[1])
    assert not np.array_equal(actual[0], actual[2])
    assert hog([]).shape == (0, 1, 1, 324)
    assert hog([]).dtype == np.float64
    assert Hog()([]).shape == (0, 41, 41, 324)


def test_grayscale_image_input_converts_to_rgb(tmp_path):
    pixels = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
    path = tmp_path / "gray.png"
    Image.fromarray(pixels).save(path)
    expected = _oracle(np.repeat(pixels[..., None], 3, axis=2) / 255)
    np.testing.assert_allclose(Hog(32)([(path, None)])[0], expected, atol=3e-14)


@pytest.mark.parametrize("res", [0, 16, 31, 33, 40, 63, 32.0, True, None])
def test_invalid_resolutions(res):
    with pytest.raises(ValueError, match="multiple of 16"):
        Hog(res)
    with pytest.raises(ValueError, match="multiple of 16"):
        coverage_map(np.ones((1, 1)), res)


@pytest.mark.parametrize(
    "angle", [-1, 346, 10**400, math.nan, math.inf, -math.inf, "30", True]
)
def test_invalid_rotation_angles_rejected_before_image_open(angle, tmp_path):
    with pytest.raises(ValueError, match="rotation angles"):
        Hog(32)([(tmp_path / "not-opened.png", angle)])


@pytest.mark.parametrize("shape", [(32, 32), (32, 32, 4), (32, 48, 3)])
def test_rgb_helper_rejects_invalid_shapes(shape):
    with pytest.raises(ValueError, match="square shape"):
        describe_rgb(np.zeros(shape))


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.001, 1.001])
def test_rgb_helper_rejects_nonfinite_or_out_of_range_values(value):
    rgb = np.zeros((32, 32, 3))
    rgb[9, 10, 1] = value
    with pytest.raises(ValueError, match="finite and in"):
        describe_rgb(rgb)


def _coverage_oracle(scores, res):
    total = np.zeros((res, res), dtype=np.float64)
    count = np.zeros((res, res), dtype=np.int64)
    for y in range(scores.shape[0]):
        for x in range(scores.shape[1]):
            for dy in range(32):
                for dx in range(32):
                    total[16 * y + dy, 16 * x + dx] += scores[y, x]
                    count[16 * y + dy, 16 * x + dx] += 1
    return total / count, count


@pytest.mark.parametrize("res", [32, 48, 64, 672])
def test_coverage_matches_independent_brute_window_footprints(res):
    nw = (res - 32) // 16 + 1
    scores = np.arange(nw * nw, dtype=np.float64).reshape(nw, nw) / 7
    expected, count = _coverage_oracle(scores, res)
    actual = coverage_map(scores, res)
    assert actual.shape == (res, res)
    assert actual.dtype == np.float64
    # The compact accumulation visits up to four scores in a different order
    # from the per-window oracle, so allow floating-point addition roundoff.
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=5e-16)
    assert count[0, 0] == count[-1, -1] == 1
    if res > 32:
        assert count[0, 16] == 2
        assert count[16, 16] == 4


def test_coverage_literal_corners_edges_overlap_and_constant_regions():
    scores = np.array([[1, 3], [5, 11]], dtype=np.float32)
    actual = coverage_map(scores, 48)
    expected_tiles = np.array([[1, 2, 3], [3, 5, 7], [5, 8, 11]])
    np.testing.assert_array_equal(actual, expected_tiles.repeat(16, 0).repeat(16, 1))
    np.testing.assert_array_equal(coverage_map(np.full((3, 3), 7), 64), 7)
    # Uniform footprints keep corners unchanged and yield constant tiles;
    # interpolating between score centers would introduce ramps instead.
    assert np.unique(actual[:16, :16]).tolist() == [1]


@pytest.mark.parametrize("scores", [np.zeros((1, 1)), np.zeros((2, 3)), np.zeros((1, 2, 2))])
def test_coverage_rejects_unexpected_grid_shapes(scores):
    with pytest.raises(ValueError, match="shape"):
        coverage_map(scores, 48)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_coverage_rejects_nonfinite_scores(value):
    with pytest.raises(ValueError, match="finite"):
        coverage_map(np.array([[value]]), 32)
