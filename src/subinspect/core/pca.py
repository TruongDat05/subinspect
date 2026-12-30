"""Modified from SubspaceAD core/pca.py (Apache-2.0, based on dnhkng/PCAonGPU).
Spool batches once, count actual rows and replay identical values in pass two.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from tempfile import TemporaryFile

import numpy as np
import torch


@dataclass(frozen=True)
class PCA:
    mu: np.ndarray
    components: np.ndarray
    tokens: int


def fit(batches: Iterable[np.ndarray], ev: float, device: str = "cpu") -> PCA:
    """Use float64 for sums, sample covariance and symmetric eigendecomposition."""
    if not 0 < ev <= 1:
        raise ValueError("explained variance must be in (0, 1]")
    n = 0
    with TemporaryFile() as spool:
        for batch in batches:
            if batch.ndim != 2 or not batch.size or not np.isfinite(batch).all():
                raise ValueError("expected a finite nonempty matrix of patch tokens")
            if not n:
                d = batch.shape[1]
                total = torch.zeros(d, dtype=torch.float64, device=device)
            if batch.shape[1] != d:
                raise ValueError("inconsistent feature dimensions")
            np.save(spool, batch, allow_pickle=False)
            total += torch.as_tensor(batch, device=device, dtype=torch.float64).sum(0)
            n += len(batch)
        if n < 2:
            raise ValueError("PCA requires at least two tokens")
        mu = total / n
        cov = torch.zeros((d, d), dtype=torch.float64, device=device)
        spool.seek(0)
        seen = 0
        while seen < n:
            x = torch.from_numpy(np.load(spool, allow_pickle=False)).to(mu) - mu
            cov += x.T @ x
            seen += len(x)
    vals, vecs = torch.linalg.eigh(cov / (n - 1))
    order = torch.argsort(vals, descending=True)
    variance = vals[order]
    if variance.sum() <= 0:
        raise ValueError("PCA undefined for constant features")
    ratio = variance.cumsum(0) / variance.sum()
    rank = min(d, int(torch.searchsorted(ratio, ratio.new_tensor(ev))) + 1)
    return PCA(mu.cpu().numpy(), vecs[:, order[:rank]].cpu().numpy(), n)
