"""Read only the released reconstruction functions and compare identical inputs."""

import sys
from pathlib import Path

import numpy as np
from compare_evaluation import upstream_functions

from subinspect.core.pca import fit
from subinspect.core.scoring import score


def main(root: Path):
    upstream = upstream_functions(
        root / "src/subspacead/post_process/scoring.py",
        {"pca_reconstruct", "_calculate_pca_scores"},
    )
    rng = np.random.default_rng(42)
    for dtype in (np.float32, np.float64):
        for dimension in (3, 16, 64):
            x = rng.normal(size=(100, dimension)).astype(dtype)
            model = fit([x[:37], x[37:]], 0.8)
            params = {
                "components": model.components,
                "mu": model.mu,
                "k": model.components.shape[1],
            }
            test = rng.normal(size=(51, dimension)).astype(dtype)
            ref = upstream["_calculate_pca_scores"](test, params, "reconstruction", 0)
            np.testing.assert_array_equal(score(test, model), ref)
    print("PASS: 6 identical reconstruction score arrays (float32 and float64)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
