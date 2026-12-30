"""Compare synthetic evaluation with read-only local SubspaceAD source.

Run: python tools/compare_evaluation.py ../SubspaceAD
Only selected AST function definitions and metric expressions are executed;
the upstream package, torch models, and main() are never imported or run.
No files are written, including bytecode in the upstream tree.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as cc_label
from sklearn.metrics import average_precision_score, roc_auc_score

from subinspect.core.postprocess import anomaly_map, image_score
from subinspect.evaluation.metrics import compute_aupro, evaluate


class _NumpyCompatibility(ast.NodeTransformer):
    def visit_Attribute(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "np"
            and node.attr == "trapz"
            and not hasattr(np, "trapz")
        ):
            node.attr = "trapezoid"
        return node


def upstream_functions(path: Path, names: set[str]) -> dict:
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in nodes} != names:
        raise RuntimeError(f"Required upstream functions missing from {path}: {names}")
    module = ast.fix_missing_locations(
        _NumpyCompatibility().visit(ast.Module(body=nodes, type_ignores=[]))
    )
    namespace = {
        "np": np,
        "cv2": cv2,
        "cc_label": cc_label,
        "generate_binary_structure": generate_binary_structure,
    }
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 - trusted local upstream AST only
    return namespace


def upstream_metric_expressions(path: Path):
    tree = ast.parse(path.read_text(), filename=str(path))
    wanted = {"img_auroc", "img_aupr", "px_auroc"}
    nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in wanted
    ]
    if len(nodes) != 3:
        raise RuntimeError("Upstream metric assignments changed; inspect main.py")
    return compile(
        ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
        str(path),
        "exec",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    source = args.upstream.resolve()
    functions = upstream_functions(source / "main.py", {"topk_mean", "compute_aupro"})
    post = upstream_functions(
        source / "src/subspacead/post_process/scoring.py", {"post_process_map"}
    )
    metric_code = upstream_metric_expressions(source / "main.py")
    rng = np.random.default_rng(341)
    max_metric_diff = 0.0
    fixtures = []
    for i in range(60):
        shape = (6, 9 + i % 7, 11 + i % 5)
        maps = rng.normal(size=shape).astype(np.float32)
        if i % 3 == 0:
            maps = np.round(maps, 1)  # tied negative thresholds
        masks = (rng.random(shape) > 0.8).astype(np.uint8)
        masks[:2] = 0
        fixtures.append(([0, 0, 1, 1, 1, 1], masks, maps))
    for value in (0, 1):
        fixtures.append(
            (
                [value, value],
                np.full((2, 4, 5), value, dtype=np.uint8),
                np.zeros((2, 4, 5), dtype=np.float32),
            )
        )
    masks = np.array([[[0, 0], [0, 1]], [[0, 0], [0, 0]]], dtype=np.uint8)
    fixtures.append(([1, 0], masks, masks.astype(np.float32)))
    for labels, masks, maps in fixtures:
        reference_scores = [functions["topk_mean"](m) for m in maps]
        np.testing.assert_array_equal([image_score(m) for m in maps], reference_scores)
        namespace = {
            "np": np,
            "roc_auc_score": roc_auc_score,
            "average_precision_score": average_precision_score,
            "img_true": labels,
            "img_pred_auroc": reference_scores,
            "px_true_arr": masks.ravel(),
            "px_pred_arr_auroc": maps.ravel(),
            "has_pos": (masks == 1).any(),
            "has_neg": (masks == 0).any(),
        }
        exec(metric_code, namespace)  # noqa: S102 - trusted local upstream AST only
        expected = {
            "image_auroc": namespace["img_auroc"],
            "image_ap": namespace["img_aupr"],
            "pixel_auroc": namespace["px_auroc"],
            "au_pro": functions["compute_aupro"](maps, masks),
        }
        actual = evaluate(labels, masks, maps)
        for key, value in expected.items():
            np.testing.assert_allclose(
                actual[key], value, rtol=0, atol=0, equal_nan=True, err_msg=key
            )
            if np.isfinite(value):
                max_metric_diff = max(max_metric_diff, abs(actual[key] - value))
    for dtype in (np.float32, np.float64, np.int16):
        for shape in ((1, 1), (3, 7), (19, 13)):
            grid = rng.normal(size=shape).astype(dtype)
            np.testing.assert_array_equal(
                anomaly_map(grid, 31), post["post_process_map"](grid, 31)
            )
    for value in (np.nan, np.inf, -np.inf):
        maps = np.array([[[0, value]]], dtype=np.float32)
        masks = np.array([[[0, 1]]], dtype=np.uint8)
        assert np.isnan(compute_aupro(maps, masks))
        assert np.isnan(functions["compute_aupro"](maps, masks))
    print(
        f"PASS: {len(fixtures)} four-metric fixtures, 9 postprocessing fixtures, 3 nonfinite AU-PRO fixtures"
    )
    print(f"Maximum metric absolute difference: {max_metric_diff:.1f}")
    print(
        "NumPy compatibility: upstream np.trapz mapped to np.trapezoid when unavailable; source unchanged."
    )
    print(
        "Scope: synthetic, whole-image/no-crop, default mtop1p, 300 thresholds/FPR .3/8-connectivity."
    )


if __name__ == "__main__":
    main()
