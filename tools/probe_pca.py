"""Instrument the trusted upstream generator and two PCA passes without weights."""

import ast
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from subinspect.core.pca import fit


def probe(source: Path):
    args = SimpleNamespace(
        aug_count=30,
        batch_size=4,
        image_res=28,
        agg_method="mean",
        docrop=False,
        use_clahe=False,
        dino_saliency_layer=0,
        bg_mask_method=None,
    )
    calls = []

    def rotate(image):
        angle = torch.empty(1).uniform_(0, 345).item()
        calls.append(angle)
        return image.rotate(angle)

    def extract(images, *unused, **kwargs):
        values = np.array([np.asarray(im)[0, 0, :2] for im in images], dtype=np.float32)
        return values, None, None

    with TemporaryDirectory() as directory:
        path = Path(directory) / "test.png"
        Image.new("RGB", (28, 28), "white").save(path)
        ctx = {
            "torch": torch,
            "np": np,
            "device": "cpu",
            "logging": logging,
            "tqdm": lambda it, **kw: it,
            "train_paths": [path],
            "args": args,
            "Image": Image,
            "aug_transform": rotate,
            "layers": [],
            "grouped_layers": [],
            "extractor": SimpleNamespace(extract_tokens=extract),
            "feature_dim": 2,
        }
        for file, name in (
            ("main.py", "feature_generator_full"),
            ("src/subspacead/core/pca.py", "PCAModel"),
        ):
            tree = ast.parse((source / file).read_text())
            (node,) = [
                n
                for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
            ]
            exec(compile(ast.Module(body=[node], type_ignores=[]), file, "exec"), ctx)  # noqa: S102
        x = np.random.default_rng(42).normal(size=(120, 10)).astype(np.float32)
        fixed = np.array_split(x, 4)
        ref = ctx["PCAModel"](ev=0.8).fit(lambda: iter(fixed), 10, 120, 4)
        new = fit(fixed, 0.8)
        np.testing.assert_array_equal(ref["mu"], new.mu)
        c = ref["components"]
        np.testing.assert_allclose(
            c @ c.T, new.components @ new.components.T, atol=1e-12
        )
        print("PASS: upstream fixed-input PCA mean and projector")
        torch.manual_seed(42)
        ctx["PCAModel"](ev=0.99).fit(ctx["feature_generator_full"], 2, 31, 8)
        assert len(calls) == 60 and calls[:30] != calls[30:]
        print(
            f"Upstream with instrumented random rotation: {len(calls)} calls, first angles "
            f"{calls[0]:.6f} and {calls[30]:.6f} degrees"
        )


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
