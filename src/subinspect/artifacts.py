"""Experiment identity, atomic completion records and integrity checks."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch

from .config import PROTOCOL, Config
from .evaluation.metrics import METRICS

UPSTREAM = "ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7"


def digest(obj: dict) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write(path: Path, obj: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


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
    device = cfg.device
    if device == "auto":
        # A hard lower bound from the pinned Giant checkpoint metadata.
        weight_bytes = 1_136_486_912 * 4
        device = "cpu"
        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).total_memory > weight_bytes
        ):
            device = "cuda"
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
        "config": cfg.model_dump(mode="json"),
        "protocol": PROTOCOL,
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
        result = read("result.json")
        if not isinstance(result, dict) or status.get("result_sha256") != digest(
            result
        ):
            return None
        if not valid_metrics(result.get("metrics")):
            return None
        for panel in result["panels"]:
            if not (folder / panel["file"]).is_file():
                return None
        return result["metrics"]
    except (OSError, KeyError, ValueError, TypeError):
        return None
