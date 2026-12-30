"""Modified from SubspaceAD post_process/scoring.py (Apache-2.0).
Keep reconstruction only, with drop_k=0 and projection in the input dtype.
"""

import numpy as np

from .pca import PCA


def reconstruct(x: np.ndarray, pca: PCA) -> np.ndarray:
    mu = np.asarray(pca.mu, dtype=x.dtype)
    components = np.asarray(pca.components, dtype=x.dtype)
    z = (x - mu) @ components
    return (z @ components.T) + mu


def score(x: np.ndarray, pca: PCA) -> np.ndarray:
    return np.sum((x - reconstruct(x, pca)) ** 2, axis=1)
