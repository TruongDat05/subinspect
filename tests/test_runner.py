"""Offline CLI smoke test: no real dataset, hub request, or published scores."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from subinspect import runner
from subinspect.cli import main
from subinspect.config import SEEDS, SHOTS, Config, read_config
from subinspect.evaluation.aggregation import aggregate
from subinspect.evaluation.metrics import METRICS
from subinspect.features import dinov2


@pytest.mark.parametrize(
    "change",
    [
        {"image_res": 671},
        {"layers": []},
        {"layers": [-1, -1]},
        {"layers": [-41]},
        {"aggregation": "concat"},
        {"pca_ev": 0},
        {"pca_ev": 1.1},
        {"whiten": True},
        {"batch_size": 0},
        {"aug_count": -1},
        {"revision": "main"},
        {"device": "gpu"},
    ],
)
def test_invalid_config(change):
    with pytest.raises(ValidationError):
        Config(dataset="mvtec", **change)


@pytest.mark.parametrize("layers", [(0,), (-1,), (41,), (22, 22)])
def test_layers_are_explicit_one_based_blocks(layers):
    with pytest.raises(ValidationError):
        Config(dataset="mvtec", layers=layers)


def test_main_configs():
    for name in ("mvtec", "mpdd"):
        path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
        assert read_config(path) == Config(dataset=name)


def test_macro_then_sample_std():
    names = ("a", "b")
    rows = {
        (name, k, seed): dict.fromkeys(METRICS, i * 0.1 + j * 0.5)
        for k in SHOTS
        for i, seed in enumerate(SEEDS)
        for j, name in enumerate(names)
    }
    report = aggregate(names, rows)
    assert report["1"]["summary_percent"]["image_ap"] == pytest.approx(
        {"mean": 45.0, "std": np.sqrt(250.0)}
    )
    del rows["b", 2, 43]
    item = aggregate(names, rows)["2"]
    assert not item["complete"] and "summary_percent" not in item
    assert item["missing"] == [{"category": "b", "seed": 43}]
    assert "43" not in item["seed_percent"]


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (30, 34), value).save(path)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    root = tmp_path / "good-parent"
    output = tmp_path / "output"
    calls = []

    class Fake:
        def __init__(self, *args):
            pass

        def __call__(self, batch):
            calls.extend(batch)
            return np.stack(
                [
                    np.random.default_rng(int(p.stem)).normal(size=(2, 2, 4))
                    for p, _ in batch
                ]
            ).astype(np.float32)

    monkeypatch.setattr(dinov2, "Dino", Fake)
    for name in ("bottle", "bracket_black"):
        for i in range(4):
            put(root / name / f"train/good/{i}.png", i)
        put(root / name / "test/good/7.png", 7)
        put(root / name / "test/scratch/9.png", 9)
        put(root / name / "ground_truth/scratch/9_mask.png", 255)
    return root, output, calls


@pytest.mark.parametrize(
    ("dataset", "category"), [("mvtec", "bottle"), ("mpdd", "bracket_black")]
)
def test_cli_smoke_and_identity(rig, dataset, category):
    root, out, calls = rig
    config = root / "smoke.yaml"
    config.write_text(
        f"dataset: {dataset}\nimage_res: 28\naug_count: 2\nbatch_size: 2\ndevice: cpu\n"
    )
    common = ["--root", str(root), "--category", category, "--config", str(config)]
    assert main(["check", *common]) == 0
    args = ["run", *common, "--output", str(out), "--k", "2"]
    assert main(args) == 0
    assert len(calls) == 8
    assert all("train" in p.parts for p, _ in calls[:6])
    assert all("test" in p.parts and a is None for p, a in calls[6:])
    path = next(out.rglob("manifest.json"))
    folder = path.parent
    manifest = json.loads(path.read_text())
    assert [angle for _, angle in calls[:6]] == [
        angle for angles in manifest["support"].values() for angle in [None, *angles]
    ]
    assert json.loads((folder / "result.json").read_text())["tokens"] == 24
    assert len(list(folder.glob("panel*.png"))) == 2
    assert main(args) == 0 and len(calls) == 8
    (folder / "result.json").write_text("{}")
    assert main(args) == 0 and len(calls) == 16
    replay = [
        "replay",
        "--manifest",
        str(path),
        "--output",
        str(out / "copy"),
        "--root",
        str(root),
    ]
    assert main(replay) == 0 and calls[:8] == calls[16:]
    put(root / category / "test/good/7.png", 33)
    with pytest.raises(SystemExit):
        main(replay)
    assert main(args) == 0 and len(calls) == 32
    config.write_text(config.read_text().replace("aug_count: 2", "aug_count: 1"))
    assert main(args) == 0 and len(calls) == 38


def test_grid_resume_and_failure(rig, monkeypatch):
    root, output, calls = rig
    monkeypatch.setattr(runner, "categories", lambda _: ("bottle",))
    monkeypatch.setattr(runner, "check_counts", lambda *_: {"matches": True})
    cfg = Config(dataset="mvtec", image_res=28, aug_count=0, vis_count=0, device="cpu")
    assert not runner.execute(cfg, root, output, report_only=True)["1"]["complete"]
    real = dinov2.Dino

    def fail(*args):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(dinov2, "Dino", fail)
    with pytest.raises(RuntimeError, match="interruption"):
        runner.execute(cfg, root, output)
    status = next(output.rglob("status.json"))
    assert json.loads(status.read_text())["state"] == "failed"
    monkeypatch.setattr(dinov2, "Dino", real)
    assert all(s["complete"] for s in runner.execute(cfg, root, output).values())
    calls.clear()
    status.unlink()
    assert not runner.execute(cfg, root, output, report_only=True)["1"]["complete"]
    assert not calls
    runner.execute(cfg, root, output)
    assert len(calls) == 3


def test_native_predictions_can_be_verified_without_extractor_or_dataset(rig, monkeypatch):
    root, output, calls = rig
    # Keep a different, rectangular native resolution for the defective image.
    Image.new("RGB", (27, 41), 9).save(root / "bottle/test/scratch/9.png")
    mask = np.zeros((41, 27), dtype=np.uint8)
    mask[12:18, 10:15] = 255
    Image.fromarray(mask).save(root / "bottle/ground_truth/scratch/9_mask.png")
    cfg = Config(dataset="mvtec", image_res=28, aug_count=0, device="cpu")
    response = runner.execute(cfg, root, output, ("bottle", 1, 42))
    folder = Path(response["folder"])
    result = json.loads((folder / "result.json").read_text())
    assert {tuple(p["shape"]) for p in result["predictions"]} == {(34, 30), (41, 27)}
    for prediction in result["predictions"]:
        with np.load(folder / prediction["file"], allow_pickle=False) as arrays:
            assert list(arrays["mask"].shape) == prediction["shape"]
            # The 2x2 patch fixture has one value above its 99th percentile.
            assert prediction["image_score"] == float(arrays["patch_scores"].max())
    assert (folder / result["pca_file"]).is_file()
    count = len(calls)

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline verification must not extract features or load data")

    monkeypatch.setattr(dinov2, "Dino", forbidden)
    monkeypatch.setattr(runner, "load", forbidden)
    verified = runner.verify_run(folder)
    assert verified["verified"] and verified["metrics"] == response["metrics"]
    assert len(calls) == count
    assert main(["verify", "--run", str(folder)]) == 0


@pytest.mark.parametrize("target", ["panel", "prediction", "pca"])
def test_completion_rejects_altered_binary_artifacts(rig, target):
    from subinspect.artifacts import completed

    root, output, calls = rig
    cfg = Config(dataset="mvtec", image_res=28, aug_count=0, device="cpu")
    response = runner.execute(cfg, root, output, ("bottle", 1, 42))
    folder = Path(response["folder"])
    config = json.loads((folder / "config.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    names = {
        "panel": result["panels"][0]["file"],
        "prediction": result["predictions"][0]["file"],
        "pca": result["pca_file"],
    }
    assert completed(folder, config, manifest) == response["metrics"]
    (folder / names[target]).write_bytes(b"corrupted artifact")
    assert completed(folder, config, manifest) is None
    with pytest.raises(ValueError, match="artifacts"):
        runner.verify_run(folder)
    count = len(calls)
    runner.execute(cfg, root, output, ("bottle", 1, 42))
    assert len(calls) > count
    assert runner.verify_run(folder)["verified"]


def test_replay_reads_manifest_without_resampling(rig, monkeypatch):
    root, output, _ = rig
    cfg = Config(dataset="mvtec", image_res=28, aug_count=2, device="cpu")
    response = runner.execute(cfg, root, output, ("bottle", 2, 42))
    folder = Path(response["folder"])
    manifest = json.loads((folder / "manifest.json").read_text())

    def forbidden(*args, **kwargs):
        raise AssertionError("Replay must consume saved IDs and angles")

    monkeypatch.setattr(runner, "plan", forbidden)
    replayed = runner.execute(cfg, root, output / "copy", ("bottle", 2, 42), replay=manifest)
    assert replayed["metrics"] == response["metrics"]
    assert runner.verify_run(Path(replayed["folder"]))["verified"]


def test_doctor_does_not_load_model(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("doctor must not load/download model weights")

    monkeypatch.setattr(dinov2, "Dino", forbidden)
    assert main(["doctor", "--config", "configs/mvtec.yaml"]) == 0


@pytest.mark.parametrize("filename", ["config.json", "manifest.json"])
def test_verify_binds_experiment_metadata_to_completion(rig, filename):
    root, output, _ = rig
    cfg = Config(dataset="mvtec", image_res=28, aug_count=1, device="cpu")
    response = runner.execute(cfg, root, output, ("bottle", 1, 42))
    folder = Path(response["folder"])
    path = folder / filename
    content = json.loads(path.read_text())
    if filename == "config.json":
        content["config"]["revision"] = "0" * 40
    else:
        content["seed"] = 43
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="artifacts"):
        runner.verify_run(folder)


def test_same_run_cannot_be_overwritten_by_another_process(rig):
    import fcntl

    root, output, calls = rig
    cfg = Config(dataset="mvtec", image_res=28, aug_count=0, device="cpu")
    response = runner.execute(cfg, root, output, ("bottle", 1, 42))
    folder = Path(response["folder"])
    (folder / "status.json").unlink()
    before = len(calls)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already active"):
            runner.execute(cfg, root, output, ("bottle", 1, 42))
    assert len(calls) == before
    assert runner.execute(cfg, root, output, ("bottle", 1, 42))["metrics"] == response["metrics"]
