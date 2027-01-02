"""Experiment identity, atomic completion records and integrity checks."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .config import Config, config_snapshot, protocol_for
from .evaluation.metrics import METRICS

UPSTREAM = "ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7"
WEIGHT_BYTES = 1_136_486_912 * 4


def digest(obj: dict) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write(path: Path, obj: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_arrays(path: Path, **arrays: np.ndarray) -> None:
    """Publish a complete compressed array file atomically, without pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def artifact_path(folder: Path, name: str) -> Path:
    """Artifact names must remain within their run directory."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid artifact path: {name}")
    path = folder / relative
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError(f"Artifact escapes run directory: {name}")
    return path


def runtime_info(cfg: Config) -> dict:
    """Report hardware limits without loading or downloading checkpoint weights."""
    cuda = torch.cuda.is_available()
    total = torch.cuda.get_device_properties(0).total_memory if cuda else 0
    if cfg.method == "hog":
        device = "cpu" if cfg.device == "auto" else cfg.device
        if device == "cuda" and not cuda:
            raise ValueError("CUDA requested for PCA but no CUDA device is available")
        return {
            "method": "hog",
            "device": device,
            "checkpoint": None,
            "revision": None,
            "weight_bytes_lower_bound": 0,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "gpu_total_bytes": total,
            "note": "HOG extraction is deterministic CPU computation with no pretrained weights; device controls PCA.",
        }
    # This reserve is a device selection heuristic, not a peak-memory guarantee.
    suggested = "cuda" if total >= WEIGHT_BYTES + 2 * 1024**3 else "cpu"
    device = suggested if cfg.device == "auto" else cfg.device
    if device == "cuda" and (not cuda or total <= WEIGHT_BYTES):
        raise ValueError(
            "CUDA cannot hold the float32 Giant weights on this device; "
            "select device: cpu or use a GPU with more memory."
        )
    return {
        "method": "dinov2",
        "device": device,
        "checkpoint": cfg.checkpoint,
        "revision": cfg.revision,
        "weight_bytes_lower_bound": WEIGHT_BYTES,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_total_bytes": total,
        "note": "Giant is preserved. CPU is valid but slower; peak RAM/VRAM exceeds weight storage.",
    }


def provenance(cfg: Config) -> dict:
    package = Path(__file__).resolve().parent
    source = {
        str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in package.rglob("*.py")
    }
    repo = package.parents[1]
    commit = None
    if (repo / ".git").exists():
        commit = (
            subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=repo,
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
            or None
        )
    device = runtime_info(cfg)["device"]
    packages = (
        "numpy",
        "torch",
        "transformers",
        "scipy",
        "scikit-learn",
        "Pillow",
        "opencv-python-headless",
        "pydantic",
        "PyYAML",
    )
    return {
        "config": config_snapshot(cfg),
        "protocol": protocol_for(cfg),
        "upstream": UPSTREAM,
        "subinspect": commit,
        "source_sha256": digest(source),
        "python": platform.python_version(),
        "versions": {k: version(k) for k in packages},
        "device": device,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name()
        if device == "cuda" and torch.cuda.is_available()
        else None,
        "deterministic_algorithms": True,
        "tf32": False,
    }


def valid_metrics(metrics: dict) -> bool:
    return (
        isinstance(metrics, dict)
        and set(metrics) == set(METRICS)
        and all(
            type(x) in (int, float) and 0 <= x <= 1 + 1e-12 for x in metrics.values()
        )
    )


def completed(folder: Path, config: dict, manifest: dict) -> dict | None:
    """Reject missing, partial, edited, stale or failed runs."""

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    try:
        status = read("status.json")
        if not isinstance(status, dict) or status.get("state") != "complete":
            return None
        if read("config.json") != config or read("manifest.json") != manifest:
            return None
        if (
            status.get("config_sha256") != digest(config)
            or status.get("manifest_sha256") != digest(manifest)
            or status.get("identity_sha256") != digest({"config": config, "manifest": manifest})
        ):
            return None
        result = read("result.json")
        if not isinstance(result, dict) or status.get("result_sha256") != digest(
            result
        ):
            return None
        if not valid_metrics(result.get("metrics")):
            return None
        files = result["files"]
        if not isinstance(files, dict) or not isinstance(result["predictions"], list):
            return None
        required = {result["pca_file"]}
        required.update(p["file"] for p in result["panels"])
        required.update(p["file"] for p in result["predictions"])
        if not required.issubset(files) or not result["predictions"]:
            return None
        for name, expected in files.items():
            path = artifact_path(folder, name)
            if not path.is_file() or file_digest(path) != expected:
                return None
        return result["metrics"]
    except (OSError, KeyError, ValueError, TypeError):
        return None
