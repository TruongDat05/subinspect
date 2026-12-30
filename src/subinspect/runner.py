"""One independent PCA per category, shot and seed. No test features in fit."""

import random
import traceback
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .artifacts import completed, digest, provenance, valid_metrics, write
from .config import SEEDS, SHOTS, Config
from .core.pca import fit
from .core.postprocess import anomaly_map, resize_mask
from .core.scoring import score
from .data import Sample, audit, categories, check_counts, load, read_mask
from .data.augmentation import plan
from .evaluation.aggregation import aggregate
from .evaluation.metrics import evaluate
from .visualization import save_panel


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def experiment(
    cfg: Config,
    samples: list[Sample],
    support: dict,
    extract,
    device: str,
    folder: Path,
) -> dict:
    train = {s.id: s.image for s in samples if s.split == "train" and s.label == 0}
    views = [
        (train[key], angle)
        for key, angles in support.items()
        for angle in [None, *angles]
    ]

    def tokens():
        for batch in batches(views, cfg.batch_size):
            features = extract(batch)
            yield features.reshape(-1, features.shape[-1])

    model = fit(tokens(), cfg.pca_ev, device)
    test = [s for s in samples if s.split == "test"]
    shape = (len(test), cfg.image_res, cfg.image_res)
    maps = np.empty(shape, dtype=np.float32)
    masks = np.empty(shape, dtype=np.uint8)
    panels = []
    i = 0
    for group in batches(test, cfg.batch_size):
        features = extract([(s.image, None) for s in group])
        grids = score(features.reshape(-1, features.shape[-1]), model).reshape(
            features.shape[:3]
        )
        for s, grid in zip(group, grids, strict=True):
            maps[i] = anomaly_map(grid, cfg.image_res)
            masks[i] = resize_mask(read_mask(s), cfg.image_res)
            if len(panels) < cfg.vis_count:
                name = f"panel-{i:03}.png"
                save_panel(folder / name, s.image, masks[i], maps[i])
                panels.append({"file": name, "id": s.id})
            i += 1
    metrics = evaluate([s.label for s in test], masks, maps)
    if not valid_metrics(metrics):
        raise ValueError(f"Undefined metrics, check test classes and masks: {metrics}")
    return {
        "metrics": metrics,
        "panels": panels,
        "tokens": model.tokens,
        "rank": model.components.shape[1],
        "test_count": len(test),
    }


def run_one(folder, config, manifest, cfg, samples, get_extractor):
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
            record("complete", result_sha256=digest(result))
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
    base = output / cfg.dataset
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
            support = plan(ids, category, k, seed, cfg.aug_count)
            manifest = {
                "category": category,
                "k": k,
                "seed": seed,
                "data": data,
                "support": support,
                "include_original": True,
            }
            if replay is not None:
                if manifest != replay or list(support) != list(replay["support"]):
                    raise ValueError(
                        "Saved manifest differs from current data or sampling plan"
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
