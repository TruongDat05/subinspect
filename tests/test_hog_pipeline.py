"""Actual HOG/PCA integration on synthetic data; never benchmark evidence."""

import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from subinspect import runner
from subinspect.cli import main
from subinspect.config import Config, read_config
from subinspect.data import load
from subinspect.evaluation.metrics import evaluate
from subinspect.features.hog import Hog


def _put(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@pytest.fixture
def hog_data(tmp_path):
    """Different rectangular native sizes and no train/test pixel duplicates."""
    root = tmp_path / "synthetic-data"
    for category, split in (("bottle", "test"), ("bracket_black", "validation")):
        for i in range(4):
            rng = np.random.default_rng(i)
            pixels = rng.integers(0, 255, (53, 45, 3), dtype=np.uint8)
            _put(root / category / f"train/good/{i}.png", pixels)
        for i, kind in enumerate(("good", "good", "scratch", "scratch"), start=3):
            shape = (47 + i, 39 + i, 3)
            pixels = np.random.default_rng(i).integers(0, 255, shape, dtype=np.uint8)
            if kind != "good":
                pixels[13:27, 11:23] = [255, 0, 0]
                mask = np.zeros(shape[:2], dtype=np.uint8)
                mask[13:27, 11:23] = 255
                _put(root / category / f"ground_truth/{kind}/{i}_mask.png", mask)
            _put(root / category / f"{split}/{kind}/{i}.png", pixels)
    return root


def _cfg(dataset="mvtec", **kwargs):
    return Config(
        dataset=dataset,
        method="hog",
        image_res=48,
        aug_count=1,
        batch_size=2,
        vis_count=0,
        device="cpu",
        **kwargs,
    )


def _json(path):
    return json.loads(path.read_text())


def _manual_map(grid, image_res, shape):
    """Independent explicit 32px/16px overlap average, then native filtering."""
    sums = np.zeros((image_res, image_res), dtype=np.float64)
    counts = np.zeros_like(sums)
    for y in range(grid.shape[0]):
        for x in range(grid.shape[1]):
            area = np.s_[y * 16 : y * 16 + 32, x * 16 : x * 16 + 32]
            sums[area] += grid[y, x]
            counts[area] += 1
    assert counts.min() == 1 and counts.max() == 4
    dense = sums / counts
    native = cv2.resize(dense, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return gaussian_filter(native, sigma=4.0, truncate=4.0, mode="reflect")


@pytest.mark.parametrize(
    ("dataset", "category"), [("mvtec", "bottle"), ("mpdd", "bracket_black")]
)
def test_real_hog_saved_predictions_match_independent_pca_and_coverage(
    hog_data, tmp_path, dataset, category
):
    cfg = _cfg(dataset)
    response = runner.execute(cfg, hog_data, tmp_path / "runs", (category, 1, 42))
    folder = Path(response["folder"])
    assert folder.parts[-5:-1] == ("hog", category, "k1", "seed42")
    provenance = _json(folder / "config.json")
    assert provenance["protocol"]["version"] == "hog-v1"
    assert provenance["device"] == "cpu"
    result = _json(folder / "result.json")
    manifest = _json(folder / "manifest.json")
    samples = {s.id: s for s in load(hog_data, dataset, category)}
    extract = Hog(48)
    support_views = [
        (samples[key].image, angle)
        for key, angles in manifest["support"].items()
        for angle in [None, *angles]
    ]
    features = extract(support_views)
    assert features.shape == (2, 2, 2, 324)
    assert features.dtype == np.float64
    x = features.reshape(-1, 324)
    assert result["tokens"] == len(x) == 8
    mu = x.mean(axis=0)
    covariance = (x - mu).T @ (x - mu) / (len(x) - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    rank = int(np.searchsorted(np.cumsum(values[order]) / values.sum(), cfg.pca_ev)) + 1
    assert result["rank"] == rank
    projection = vectors[:, order[:rank]] @ vectors[:, order[:rank]].T
    with np.load(folder / result["pca_file"], allow_pickle=False) as pca:
        np.testing.assert_allclose(pca["mu"], mu, atol=2e-15, rtol=0)
        np.testing.assert_allclose(
            pca["components"] @ pca["components"].T,
            projection,
            atol=5e-12,
            rtol=0,
        )
    maps, masks, labels, scalars = [], [], [], []
    for prediction in result["predictions"]:
        test_features = extract([(samples[prediction["id"]].image, None)])[0]
        centered = test_features.reshape(-1, 324) - mu
        residual = centered - centered @ projection
        expected = np.sum(residual**2, axis=1).reshape(2, 2)
        with np.load(folder / prediction["file"], allow_pickle=False) as arrays:
            grid, mask = arrays["patch_scores"], arrays["mask"]
        np.testing.assert_allclose(grid, expected, rtol=1e-11, atol=2e-12)
        assert list(mask.shape) == prediction["shape"]
        # Four raw window scores have exactly one value in their 99% tail.
        assert prediction["image_score"] == float(grid.max())
        heatmap = _manual_map(grid, 48, mask.shape)
        assert prediction["image_score"] != pytest.approx(float(heatmap.max()))
        maps.append(heatmap)
        masks.append(mask)
        labels.append(prediction["label"])
        scalars.append(prediction["image_score"])
    assert result["test_count"] == 4
    assert len({tuple(mask.shape) for mask in masks}) == 4
    expected_metrics = evaluate(labels, masks, maps, image_scores=scalars)
    assert response["metrics"] == pytest.approx(expected_metrics, abs=1e-12)
    assert runner.verify_run(folder)["metrics"] == response["metrics"]


def test_real_hog_resume_tamper_repair_and_manifest_replay(hog_data, tmp_path, monkeypatch):
    from subinspect.features import hog

    cfg = _cfg()
    output = tmp_path / "runs"
    response = runner.execute(cfg, hog_data, output, ("bottle", 1, 42))
    folder = Path(response["folder"])
    manifest = _json(folder / "manifest.json")
    result = _json(folder / "result.json")
    real = hog.Hog

    def forbidden(*args, **kwargs):
        raise AssertionError("Valid resume/verification must not instantiate an extractor")

    monkeypatch.setattr(hog, "Hog", forbidden)
    status = (folder / "status.json").read_bytes()
    assert runner.execute(cfg, hog_data, output, ("bottle", 1, 42)) == response
    assert (folder / "status.json").read_bytes() == status
    assert runner.verify_run(folder)["verified"]
    artifact = folder / result["predictions"][0]["file"]
    artifact.write_bytes(b"deliberately corrupted synthetic prediction")
    with pytest.raises(ValueError, match="artifacts"):
        runner.verify_run(folder)
    monkeypatch.setattr(hog, "Hog", real)
    repaired = runner.execute(cfg, hog_data, output, ("bottle", 1, 42))
    assert repaired == response
    assert runner.verify_run(folder)["verified"]

    def no_resampling(*args, **kwargs):
        raise AssertionError("Replay must use saved support IDs and rotation angles")

    monkeypatch.setattr(runner, "plan", no_resampling)
    copied = runner.execute(
        cfg, hog_data, tmp_path / "copy", ("bottle", 1, 42), replay=manifest
    )
    copied_folder = Path(copied["folder"])
    assert copied["metrics"] == response["metrics"]
    assert _json(copied_folder / "manifest.json") == manifest
    assert runner.verify_run(copied_folder)["verified"]
    for prediction in result["predictions"]:
        with np.load(folder / prediction["file"]) as old, np.load(
            copied_folder / prediction["file"]
        ) as new:
            np.testing.assert_array_equal(old["patch_scores"], new["patch_scores"])


def test_hog_and_dino_have_paired_support_but_separate_pca_and_reports(
    hog_data, tmp_path, monkeypatch
):
    # Only the DINO arm is a stand-in. HOG extracts actual NumPy/Pillow features.
    from subinspect.features import dinov2

    class StandInDino:
        def __init__(self, *args):
            pass

        def __call__(self, batch):
            return np.stack(
                [
                    np.random.default_rng(int(path.stem)).normal(size=(2, 2, 5))
                    for path, _ in batch
                ]
            )

    monkeypatch.setattr(dinov2, "Dino", StandInDino)
    output = tmp_path / "runs"
    hog_cfg = _cfg()
    dino_cfg = Config(
        dataset="mvtec", image_res=56, aug_count=1, batch_size=2, vis_count=0, device="cpu"
    )
    hog_result = runner.execute(hog_cfg, hog_data, output, ("bottle", 1, 42))
    dino_result = runner.execute(dino_cfg, hog_data, output, ("bottle", 1, 42))
    hog_folder, dino_folder = Path(hog_result["folder"]), Path(dino_result["folder"])
    assert _json(hog_folder / "manifest.json") == _json(dino_folder / "manifest.json")
    assert hog_folder != dino_folder
    assert (output / "mvtec/hog") in hog_folder.parents
    assert (output / "mvtec/dinov2") in dino_folder.parents
    for folder, width, version in (
        (hog_folder, 324, "hog-v1"), (dino_folder, 5, "paper-v1")
    ):
        with np.load(folder / "pca.npz") as pca:
            assert pca["mu"].shape == (width,)
        assert _json(folder / "config.json")["protocol"]["version"] == version
    monkeypatch.setattr(runner, "categories", lambda _: ("bottle",))
    monkeypatch.setattr(runner, "check_counts", lambda *_: {"matches": True})
    for cfg in (hog_cfg, dino_cfg):
        report = runner.execute(cfg, hog_data, output, report_only=True)
        assert not report["1"]["complete"]
        summary = _json(output / "mvtec" / cfg.method / "summary.json")
        assert summary["config"]["config"]["method"] == cfg.method
        expected = hog_folder if cfg.method == "hog" else dino_folder
        assert summary["runs"]["bottle/k1/seed42"] == expected.name


def test_hog_cli_is_offline_without_importing_dino(hog_data, tmp_path):
    config = tmp_path / "hog.yaml"
    config.write_text(
        "dataset: mvtec\nmethod: hog\nimage_res: 48\naug_count: 0\n"
        "batch_size: 1\nvis_count: 0\ndevice: cpu\n"
    )
    # A fresh interpreter rules out an already-imported DINO module hiding a
    # dependency. Blocking sockets also proves this path needs no download.
    script = """
import importlib.abc
import socket
import sys
class NoDino(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('subinspect.features.dinov2', 'transformers', 'huggingface_hub'):
            raise AssertionError('HOG attempted a DINO/model-provider import: ' + fullname)
sys.meta_path.insert(0, NoDino())
def no_network(*args, **kwargs):
    raise AssertionError('HOG attempted network access')
socket.create_connection = no_network
socket.socket.connect = no_network
from subinspect.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    source = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
    commands = [
        ["doctor", "--config", str(config)],
        ["run", "--root", str(hog_data), "--config", str(config), "--category", "bottle",
         "--k", "1", "--output", str(tmp_path / "runs")],
    ]
    for args in commands:
        process = subprocess.run(
            [sys.executable, "-c", script, *args],
            env=env, capture_output=True, text=True, timeout=90,
        )
        assert process.returncode == 0, process.stdout + process.stderr
    folder = next((tmp_path / "runs").rglob("manifest.json")).parent
    assert runner.verify_run(folder)["verified"]
    assert main(["verify", "--run", str(folder)]) == 0
    assert main([
        "replay", "--manifest", str(folder / "manifest.json"),
        "--root", str(hog_data), "--output", str(tmp_path / "copy"),
    ]) == 0


@pytest.mark.parametrize("dataset", ["mvtec", "mpdd"])
def test_canonical_hog_configs(dataset):
    path = Path(__file__).resolve().parents[1] / "configs" / f"{dataset}_hog.yaml"
    cfg = read_config(path)
    assert cfg.method == "hog" and cfg.dataset == dataset
    assert (cfg.image_res, cfg.aug_count, cfg.pca_ev, cfg.batch_size) == (672, 30, 0.99, 1)


@pytest.mark.parametrize("resolution", [28, 31, 33, 47, 50, 671])
def test_hog_config_requires_complete_32px_windows_on_16px_stride(resolution):
    with pytest.raises(ValueError):
        Config(dataset="mvtec", method="hog", image_res=resolution)


@pytest.mark.parametrize("resolution", [32, 48, 64, 672])
def test_hog_config_accepts_its_grid_resolutions(resolution):
    assert Config(dataset="mvtec", method="hog", image_res=resolution).image_res == resolution
