#!/usr/bin/env python3
"""Run actual CPU HOG/PCA on reproducible SYNTHETIC fixtures, not benchmarks.

Default: 672px, 30 rotations, 99% PCA variance, one shot, batch size one.
Run from a source checkout with ``python tools/smoke_hog.py``. All generated
fixtures, CLI logs, predictions and the explicit validation summary stay under
``results/hog-smoke``. ``--quick`` uses 48px and two rotations for development.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
SOURCE_LABEL = "synthetic smoke, not benchmark"

# Execute the real CLI while rejecting accidental DINO imports and networking.
# No extractor, PCA, scoring or CLI operation is mocked or replaced.
HOG_ONLY_CLI = """
import importlib.abc
import socket
import sys
class HogOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('subinspect.features.dinov2', 'transformers', 'huggingface_hub'):
            raise RuntimeError('HOG smoke attempted a model-provider import: ' + fullname)
sys.meta_path.insert(0, HogOnly())
def no_network(*args, **kwargs):
    raise RuntimeError('HOG smoke attempted network access')
socket.create_connection = no_network
socket.socket.connect = no_network
from subinspect.cli import main
raise SystemExit(main(sys.argv[1:]))
"""


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def make_fixture(root: Path, category: str, *, validation_alias: bool) -> dict:
    """Exactly three training, two normal test and two anomalous test images."""
    held_out = "validation" if validation_alias else "test"
    for i in range(7):
        height, width = 79 + i * 2, 95 + i
        yy, xx = np.mgrid[:height, :width]
        phase = 0.17 * i + (0.3 if validation_alias else 0.0)
        wave = 110 + 45 * np.sin(xx / 3.3 + phase) + 30 * np.cos(yy / 6.1 - phase)
        noise = np.random.default_rng(1000 + i).normal(0, 2, (height, width))
        pixels = np.stack(
            [wave + noise, 0.85 * wave + 19 + noise, 0.7 * wave + 37 + noise], axis=-1
        )
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
        if i < 3:
            relative = f"train/good/{i:03}.png"
        elif i < 5:
            relative = f"{held_out}/good/{i:03}.png"
        else:
            # A visible high-frequency defect changes orientation statistics.
            mask = np.zeros((height, width), dtype=np.uint8)
            top, left = 22 + (i - 5) * 7, 31 + (i - 5) * 9
            mask[top : top + 17, left : left + 19] = 255
            patch_y, patch_x = np.mgrid[:17, :19]
            checker = ((patch_x + patch_y) % 2 * 255).astype(np.uint8)
            pixels[top : top + 17, left : left + 19] = np.stack(
                [checker, 255 - checker, checker], axis=-1
            )
            relative = f"{held_out}/scratch/{i:03}.png"
            _save(root / category / f"ground_truth/scratch/{i:03}_mask.png", mask)
        _save(root / category / relative, pixels)
    return {
        "category": category,
        "source_of_data": SOURCE_LABEL,
        "research_result": False,
        "train": 3,
        "test_normal": 2,
        "test_anomaly": 2,
        "held_out_directory": held_out,
        "native_dimensions": "rectangular, vary by image",
    }


def _run_cli(args: list[str], name: str, output: Path, records: list[dict]) -> str:
    command = [sys.executable, "-c", HOG_ONLY_CLI, *args]
    environment = os.environ.copy()
    environment.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        # Small dense PCA covariance operations benefit from bounded CPU pools.
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO / "src"), environment.get("PYTHONPATH")))
    )
    print(f"[{name}] subinspect {shlex.join(args)}", flush=True)
    started = time.perf_counter()
    completed = subprocess.run(
        command, cwd=REPO, env=environment, text=True, capture_output=True, check=False
    )
    elapsed = time.perf_counter() - started
    log = output / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    records.append(
        {
            "name": name,
            "command": command,
            "cli_arguments": args,
            "cwd": str(REPO),
            "log": str(log),
            "returncode": completed.returncode,
            "seconds": round(elapsed, 4),
            "dino_imports_blocked": True,
            "network_blocked": True,
        }
    )
    if completed.returncode:
        raise RuntimeError(f"{name} failed; see {log}\n{completed.stdout}{completed.stderr}")
    return completed.stdout


def _folder(stdout: str) -> Path:
    # CLI emits progress first, then the complete run directory and metrics.
    for line in reversed(stdout.splitlines()):
        candidate = Path(line.strip())
        try:
            if (candidate / "result.json").is_file():
                return candidate
        except OSError:
            continue
    raise RuntimeError("CLI did not report a complete run directory")


def _assert_replay(original: Path, replayed: Path) -> None:
    if _read_json(original / "manifest.json") != _read_json(replayed / "manifest.json"):
        raise AssertionError("Replay changed the saved support manifest")
    result, replay_result = _read_json(original / "result.json"), _read_json(replayed / "result.json")
    if result != replay_result:
        raise AssertionError("Replay changed predictions, PCA identity or metrics")
    for filename in result["files"]:
        if _sha256(original / filename) != _sha256(replayed / filename):
            raise AssertionError(f"Replay changed artifact {filename}")


def smoke(output: Path, quick: bool) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    resolution, rotations = (48, 2) if quick else (672, 30)
    summary = {
        "source_of_data": SOURCE_LABEL,
        "research_result": False,
        "purpose": "Actual HOG/PCA implementation smoke validation only; no benchmark claim",
        "started_utc": datetime.now(UTC).isoformat(),
        "settings": {
            "method": "hog", "image_res": resolution, "aug_count": rotations,
            "pca_ev": 0.99, "batch_size": 1, "k": 1, "seed": 42,
            "device": "cpu", "quick": quick,
        },
        "commands": [],
        "datasets": {},
        "verification_status": "running",
    }
    summary_path = output / "summary.json"
    _write_json(summary_path, summary)
    try:
        for dataset, category in (("mvtec", "bottle"), ("mpdd", "bracket_black")):
            root = output / "datasets" / dataset
            fixture = make_fixture(root, category, validation_alias=dataset == "mpdd")
            _write_json(root / "fixture.json", fixture)
            config = output / "configs" / f"{dataset}_hog.yaml"
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text(
                f"dataset: {dataset}\nmethod: hog\nimage_res: {resolution}\n"
                f"aug_count: {rotations}\npca_ev: 0.99\nbatch_size: 1\n"
                "vis_count: 1\ndevice: cpu\n", encoding="utf-8",
            )
            records = summary["commands"]
            common = ["--root", str(root), "--config", str(config), "--category", category]
            _run_cli(["check", *common], f"{dataset}-check", output, records)
            _run_cli(["doctor", "--config", str(config)], f"{dataset}-doctor", output, records)
            arguments = ["run", *common, "--k", "1", "--seed", "42", "--output", str(output / "runs")]
            folder = _folder(_run_cli(arguments, f"{dataset}-run", output, records))
            verified = json.loads(_run_cli(
                ["verify", "--run", str(folder)], f"{dataset}-verify", output, records
            ))
            replay = _folder(_run_cli(
                ["replay", "--manifest", str(folder / "manifest.json"), "--root", str(root),
                 "--output", str(output / "replay")],
                f"{dataset}-replay", output, records,
            ))
            replay_verified = json.loads(_run_cli(
                ["verify", "--run", str(replay)], f"{dataset}-replay-verify", output, records
            ))
            _assert_replay(folder, replay)
            # A cached run must leave completion and extraction logs untouched.
            tracked = ["status.json", "result.json", "progress.log", "run.log"]
            before = {name: _sha256(folder / name) for name in tracked}
            resumed = _folder(_run_cli(arguments, f"{dataset}-resume", output, records))
            unchanged = folder == resumed and before == {
                name: _sha256(folder / name) for name in tracked
            }
            result = _read_json(folder / "result.json")
            expected_tokens = ((resolution - 32) // 16 + 1) ** 2 * (rotations + 1)
            with np.load(folder / result["pca_file"], allow_pickle=False) as pca:
                width = int(pca["mu"].size)
            if width != 324 or result["tokens"] != expected_tokens:
                raise AssertionError("Actual HOG dimensionality or support-window count differs")
            if not (verified["verified"] and replay_verified["verified"] and unchanged):
                raise AssertionError("Verification, replay or cached resume failed")
            summary["datasets"][dataset] = {
                **fixture,
                "config": str(config),
                "root": str(root),
                "run": str(folder),
                "replay": str(replay),
                "tokens": result["tokens"],
                "feature_dimension": width,
                "pca_rank": result["rank"],
                "test_count": result["test_count"],
                "synthetic_metrics_not_research_results": result["metrics"],
                "verification": verified,
                "replay_verification": replay_verified,
                "replay_artifacts_identical": True,
                "resume_reused_artifacts": unchanged,
            }
            _write_json(summary_path, summary)
            print(f"[{dataset}] verified {result['tokens']} real HOG windows, dimension {width}", flush=True)
        summary["verification_status"] = "passed"
    except Exception as exc:
        summary["verification_status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["finished_utc"] = datetime.now(UTC).isoformat()
        _write_json(summary_path, summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "results/hog-smoke")
    parser.add_argument("--quick", action="store_true", help="48px and two rotations instead of canonical settings")
    args = parser.parse_args(argv)
    smoke(args.output, args.quick)
    print(f"Synthetic validation passed. Summary: {args.output.resolve() / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
