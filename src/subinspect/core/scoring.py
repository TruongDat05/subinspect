"""PCA orthogonal reconstruction (SubspaceAD Eq. 5–6, Apache-2.0 adaptation).

Projection retains float64 PCA parameters to avoid rounding the fitted affine
subspace back to float32. Backbone descriptors remain frozen float32 values.
"""

import numpy as np

from .pca import PCA


def reconstruct(x: np.ndarray, pca: PCA) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(pca.mu, dtype=np.float64)
    components = np.asarray(pca.components, dtype=np.float64)
    z = (x - mu) @ components
    return (z @ components.T) + mu


def score(x: np.ndarray, pca: PCA) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.sum((x - reconstruct(x, pca)) ** 2, axis=1)
