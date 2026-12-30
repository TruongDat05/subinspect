import numpy as np
import pytest
from sklearn.decomposition import PCA

from subinspect.core.pca import fit
from subinspect.core.scoring import reconstruct, score


def test_single_extraction_and_projector():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(83, 6)) * [8, 4, 3, 2, 1, 0.1] + 7
    x = x.astype("float32")
    seen = []

    def stream():
        for batch in np.array_split(x, 5):
            seen.append(len(batch))
            yield batch
            batch[:] = 0  # simulate a reused extractor buffer

    ref = PCA(n_components=0.93, svd_solver="full").fit(x.astype(float))
    model = fit(stream(), 0.93)
    assert sum(seen) == model.tokens == 83
    np.testing.assert_allclose(model.mu, ref.mean_, atol=1e-12)
    c = model.components
    np.testing.assert_allclose(c @ c.T, ref.components_.T @ ref.components_, atol=1e-12)
    y = rng.normal(size=(10, 6))
    expected = ref.inverse_transform(ref.transform(y))
    np.testing.assert_allclose(reconstruct(y, model), expected, atol=1e-12)
    np.testing.assert_allclose(score(y, model), ((y - expected) ** 2).sum(1))


@pytest.mark.parametrize(
    "x", [np.ones((1, 3)), np.ones((10, 3)), np.full((2, 2), np.nan)]
)
def test_bad_features(x):
    with pytest.raises(ValueError):
        fit([x], 0.99)


def test_projection_keeps_fitted_subspace_precision_for_float32_descriptors():
    from subinspect.core.pca import PCA as Parameters

    # An exact rank-one affine plane; rounding its mean to float32 would lose
    # the sub-unit offsets at this magnitude and bias orthogonal residuals.
    mu = np.array([100_000_001.0, 100_000_003.0])
    components = np.array([[1.0], [0.0]])
    pca = Parameters(mu, components, 10)
    x = np.array([[100_000_000.0, 100_000_000.0]], dtype=np.float32)
    np.testing.assert_array_equal(reconstruct(x, pca), [[100_000_000.0, 100_000_003.0]])
    np.testing.assert_array_equal(score(x, pca), [9.0])


def test_cuda_projector_if_available():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = np.random.default_rng(48).normal(size=(300, 16)).astype("float32")
    cpu = fit([x], 0.8, "cpu")
    gpu = fit([x], 0.8, "cuda")
    np.testing.assert_allclose(cpu.mu, gpu.mu, atol=1e-12)
    np.testing.assert_allclose(
        cpu.components @ cpu.components.T, gpu.components @ gpu.components.T, atol=1e-12
    )
