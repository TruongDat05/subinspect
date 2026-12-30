"""Compatibility entry point for the paper-v1 mathematical metric audit.

Run: python tools/verify_metrics.py (preferred), or this script without args.
The AST utilities remain available to the reconstruction algebra comparison;
released evaluator parity is deliberately not a correctness target anymore.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as cc_label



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
    if len(sys.argv) > 1:
        raise SystemExit(
            "Released metric parity is no longer the active protocol. "
            "Run: python tools/verify_metrics.py"
        )
    from verify_metrics import main as verify

    verify()


if __name__ == "__main__":
    main()
