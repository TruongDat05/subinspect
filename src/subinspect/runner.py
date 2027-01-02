"""One independent PCA per category, shot and seed. No test features in fit."""

import json
import math
import os
import random
import traceback
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .artifacts import (
    artifact_path,
    completed,
    digest,
    file_digest,
    provenance,
    valid_metrics,
    write,
    write_arrays,
)
from .config import SEEDS, SHOTS, Config, protocol_for
from .core.pca import fit
from .core.postprocess import anomaly_map, image_score
from .core.scoring import score
from .data import Sample, audit, categories, check_counts, load, read_mask
from .data.augmentation import plan
from .evaluation.aggregation import aggregate
from .evaluation.metrics import StreamingEvaluator
from .visualization import save_panel


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def prediction_map(grid: np.ndarray, shape: tuple[int, int], cfg: Config) -> np.ndarray:
    """Respect descriptor footprints before common native map smoothing."""
    if cfg.method == "hog":
        from .features.hog import coverage_map

        grid = coverage_map(grid, cfg.image_res)
    return anomaly_map(grid, shape)


def experiment(
    cfg: Config,
    samples: list[Sample],
    support: dict,
    extract,
    device: str,
    folder: Path,
) -> dict:
    folder.mkdir(parents=True, exist_ok=True)

    def progress(message: str) -> None:
        line = f"{datetime.now(UTC).isoformat()} {message}"
        print(line, flush=True)
        with (folder / "progress.log").open("a", encoding="utf-8") as log:
            print(line, file=log)

    train = {s.id: s.image for s in samples if s.split == "train" and s.label == 0}
    views = [
        (train[key], angle)
        for key, angles in support.items()
        for angle in [None, *angles]
    ]

    def tokens():
        for i, batch in enumerate(batches(views, cfg.batch_size), start=1):
            features = extract(batch)
            progress(f"Support views {min(i * cfg.batch_size, len(views))}/{len(views)}")
            yield features.reshape(-1, features.shape[-1])

    progress(f"Fitting PCA from {len(support)} support images, {len(views)} fixed views")
    model = fit(tokens(), cfg.pca_ev, device)
    progress(f"PCA fitted: {model.tokens} tokens, rank {model.components.shape[1]}")
    pca_file = "pca.npz"
    write_arrays(
        folder / pca_file,
        mu=model.mu,
        components=model.components,
        tokens=np.asarray(model.tokens, dtype=np.int64),
    )
    files = {pca_file: file_digest(folder / pca_file)}
    test = [s for s in samples if s.split == "test"]
    panels, predictions = [], []
    with StreamingEvaluator(work_dir=folder) as evaluator:
        for group in batches(test, cfg.batch_size):
            features = extract([(s.image, None) for s in group])
            grids = score(features.reshape(-1, features.shape[-1]), model).reshape(
                features.shape[:3]
            )
            for s, grid in zip(group, grids, strict=True):
                i = len(predictions)
                # Eq. 7 pools raw PATCH scores before any spatial processing.
                scalar = image_score(grid)
                mask = read_mask(s)
                heatmap = prediction_map(grid, mask.shape, cfg)
                evaluator.update(s.label, mask, heatmap, scalar)
                name = f"predictions/{i:05}.npz"
                # Native heatmaps are exactly reconstructable from this grid.
                # Persisting every dense map would multiply disk use by ~200x.
                write_arrays(folder / name, patch_scores=grid, mask=mask)
                files[name] = file_digest(folder / name)
                predictions.append(
                    {
                        "id": s.id,
                        "label": s.label,
                        "image_score": scalar,
                        "shape": list(mask.shape),
                        "file": name,
                    }
                )
                if len(panels) < cfg.vis_count:
                    name = f"panel-{i:03}.png"
                    save_panel(folder / name, s.image, mask, heatmap)
                    files[name] = file_digest(folder / name)
                    panels.append({"file": name, "id": s.id})
            progress(f"Test images {len(predictions)}/{len(test)}")
        progress("Computing exact native-resolution pixel metrics from disk-backed scores")
        metrics = evaluator.compute()
        progress("Metrics computed")
    if not valid_metrics(metrics):
        raise ValueError(f"Undefined metrics, check test classes and masks: {metrics}")
    return {
        "metrics": metrics,
        "panels": panels,
        "tokens": model.tokens,
        "rank": model.components.shape[1],
        "test_count": len(test),
        "pca_file": pca_file,
        "predictions": predictions,
        "files": files,
        "method": cfg.method,
    }


def verify_run(folder: Path) -> dict:
    """Verify every artifact and recompute metrics without data or model weights."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if completed(folder, config, manifest) is None:
        raise ValueError("Run is incomplete, stale, or has altered/missing artifacts")
    # A changed interpretation of saved grids must never silently verify old runs.
    cfg = Config.model_validate(config["config"])
    if config.get("protocol") != protocol_for(cfg):
        raise ValueError("Saved run uses a different protocol; keep its original evaluator")
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    with np.load(artifact_path(folder, result["pca_file"]), allow_pickle=False) as pca:
        mu, components = pca["mu"], pca["components"]
        if (
            mu.ndim != 1
            or components.ndim != 2
            or components.shape[0] != len(mu)
            or components.shape[1] != result["rank"]
            or int(pca["tokens"]) != result["tokens"]
            or not np.isfinite(mu).all()
            or not np.isfinite(components).all()
            or not np.allclose(
                components.T @ components,
                np.eye(components.shape[1]),
                rtol=0,
                atol=1e-10,
            )
        ):
            raise ValueError("Saved PCA parameters are inconsistent")
    if len(result["predictions"]) != result["test_count"]:
        raise ValueError("Prediction count differs from test count")
    with StreamingEvaluator(work_dir=folder) as evaluator:
        for prediction in result["predictions"]:
            with np.load(artifact_path(folder, prediction["file"]), allow_pickle=False) as data:
                grid, mask = data["patch_scores"], data["mask"]
            scalar = image_score(grid)
            if scalar != prediction["image_score"] or list(mask.shape) != prediction["shape"]:
                raise ValueError(f"Prediction metadata differs: {prediction['id']}")
            evaluator.update(prediction["label"], mask, prediction_map(grid, mask.shape, cfg), scalar)
        metrics = evaluator.compute()
    if not valid_metrics(metrics) or any(
        not math.isclose(metrics[key], value, rel_tol=1e-12, abs_tol=1e-12)
        for key, value in result["metrics"].items()
    ):
        raise ValueError("Recomputed metrics differ from saved results")
    return {"verified": True, "test_count": result["test_count"], "metrics": metrics}


def run_one(folder, config, manifest, cfg, samples, get_extractor):
    """Prevent two Linux benchmark processes from writing the same run."""
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Run already active in another process: {folder}") from exc
        cached = completed(folder, config, manifest)
        if cached is not None:
            return cached
        return _run_one(folder, config, manifest, cfg, samples, get_extractor)


def _run_one(folder, config, manifest, cfg, samples, get_extractor):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.log").open("a", encoding="utf-8") as log:

        def record(state, **extra):
            entry = {"state": state, "utc": datetime.now(UTC).isoformat(), **extra}
            print(entry, file=log, flush=True)
            write(folder / "status.json", entry)

        record("running")
        try:
            write(folder / "config.json", config)
            write(folder / "manifest.json", manifest)
            seed_all(manifest["seed"])
            result = experiment(
                cfg,
                samples,
                manifest["support"],
                get_extractor(),
                config["device"],
                folder,
            )
            write(folder / "result.json", result)
            record(
                "complete",
                result_sha256=digest(result),
                config_sha256=digest(config),
                manifest_sha256=digest(manifest),
                identity_sha256=digest({"config": config, "manifest": manifest}),
            )
            return result["metrics"]
        except BaseException as exc:
            traceback.print_exc(file=log)
            record("failed", error=str(exc))
            raise


def execute(
    cfg: Config,
    root: Path,
    output: Path,
    single: tuple[str, int, int] | None = None,
    report_only: bool = False,
    replay: dict | None = None,
) -> dict:
    config = provenance(cfg)
    extractor = None

    def get_extractor():
        nonlocal extractor
        if extractor is None:
            if cfg.method == "hog":
                from .features.hog import Hog

                extractor = Hog(cfg.image_res)
            else:
                from .features.dinov2 import Dino

                extractor = Dino(
                    cfg.checkpoint,
                    cfg.revision,
                    cfg.layers,
                    cfg.image_res,
                    config["device"],
                )
        return extractor

    names = (single[0],) if single else categories(cfg.dataset)
    indexed = {name: load(root, cfg.dataset, name) for name in names}
    all_samples = [s for group in indexed.values() for s in group]
    if not single:
        totals = check_counts(cfg.dataset, all_samples)
        if not totals["matches"]:
            raise ValueError(f"Dataset totals differ from benchmark: {totals}")
    base = output / cfg.dataset / cfg.method
    inventory = audit(all_samples)
    rows = {}
    run_ids = {}
    for category, samples in indexed.items():
        data = {
            "counts": inventory["categories"][category],
            "sha256": inventory["category_sha256"][category],
        }
        ids = [s.id for s in samples if s.split == "train" and s.label == 0]
        jobs = [single[1:]] if single else product(SHOTS, SEEDS)
        for k, seed in jobs:
            if replay is None:
                support = plan(ids, category, k, seed, cfg.aug_count)
            else:
                # A replay consumes the recorded views, never a newly sampled plan.
                order = replay.get("support_order", [])
                saved = replay.get("support", {})
                if (
                    not isinstance(order, list)
                    or len(order) != k
                    or not all(isinstance(key, str) for key in order)
                    or len(set(order)) != k
                    or not isinstance(saved, dict)
                    or set(order) != set(saved)
                    or not set(order).issubset(ids)
                ):
                    raise ValueError("Saved manifest contains invalid support IDs/order")
                support = {key: saved[key] for key in order}
                count = 0 if category == "transistor" else cfg.aug_count
                for angles in support.values():
                    if (
                        not isinstance(angles, list)
                        or len(angles) != count
                        or any(
                            type(angle) not in (int, float)
                            or not math.isfinite(angle)
                            or not 0 <= angle <= 345
                            for angle in angles
                        )
                    ):
                        raise ValueError("Saved manifest contains invalid rotation angles")
            manifest = {
                "category": category,
                "k": k,
                "seed": seed,
                "data": data,
                "support": support,
                "support_order": list(support),
                "include_original": True,
            }
            if replay is not None:
                if manifest != replay:
                    raise ValueError(
                        "Saved manifest differs from current dataset or experiment settings"
                    )
                manifest = replay
            key = digest({"config": config, "manifest": manifest})
            folder = base / category / f"k{k}" / f"seed{seed}" / key
            run_ids[str(folder.relative_to(base).parent)] = key
            metrics = completed(folder, config, manifest)
            if metrics is None and not report_only:
                print(f"Running {folder} on {config['device']}", flush=True)
                metrics = run_one(folder, config, manifest, cfg, samples, get_extractor)
            if metrics is not None:
                rows[category, k, seed] = metrics
            if single:
                return {"folder": str(folder), "metrics": metrics}
    report = aggregate(names, rows)
    base.mkdir(parents=True, exist_ok=True)
    write(
        base / "summary.json",
        {
            "config": config,
            "dataset_sha256": inventory["sha256"],
            "runs": run_ids,
            "shots": report,
        },
    )
    return report
