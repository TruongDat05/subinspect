"""Offline feature and augmentation checks; no pretrained weights downloaded."""

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import (
    BitImageProcessorPil,
    Dinov2WithRegistersConfig,
    Dinov2WithRegistersModel,
)

from subinspect.data.augmentation import plan
from subinspect.config import PROTOCOL, Config, read_config
from subinspect.features.dinov2 import Dino


def test_plan_is_order_independent_replayable_and_does_not_consume_global_rng():
    random.seed(9)
    torch.manual_seed(9)
    python_state, torch_state = random.getstate(), torch.random.get_rng_state()
    result = plan(["c", "a", "b"], "bottle", 2, 42, 30)
    assert result == plan(["a", "b", "c"], "bottle", 2, 42, 30)
    assert result == json.loads(json.dumps(result))
    assert len(result) == 2
    assert all(len(angles) == 30 for angles in result.values())
    assert all(0 <= angle <= 345 for angles in result.values() for angle in angles)
    assert result != plan(["a", "b", "c"], "bottle", 2, 43, 30)
    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_plan_disables_transistor_and_handles_available_support():
    assert plan(["b", "a"], "transistor", 2, 42, 30) == {"a": [], "b": []}
    assert all(not angles for angles in plan(["b", "a"], "bottle", 2, 42, 0).values())
    with pytest.raises(ValueError, match="unique"):
        plan(["a", "a"], "bottle", 1, 42, 30)
    with pytest.raises(ValueError, match="positive"):
        plan(["a"], "bottle", 0, 42, 30)
    with pytest.raises(ValueError, match="nonnegative"):
        plan(["a"], "bottle", 1, 42, -1)
    with pytest.raises(ValueError, match="available"):
        plan(["a"], "bottle", 2, 42, 30)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny-dino")
    torch.manual_seed(123)
    config = Dinov2WithRegistersConfig(
        image_size=28,
        patch_size=14,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_register_tokens=4,
    )
    model = Dinov2WithRegistersModel(config)
    model.save_pretrained(directory)
    processor = BitImageProcessorPil(
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        rescale_factor=1 / 255,
        resample=Image.Resampling.BICUBIC,
    )
    processor.save_pretrained(directory)
    return directory


def test_local_dino_patch_mean_preprocessing_rotation_and_batching(
    tiny_checkpoint, tmp_path
):
    pixels = np.arange(33 * 21 * 3, dtype=np.uint8).reshape(33, 21, 3)
    path = tmp_path / "image.png"
    Image.fromarray(pixels).save(path)
    dino = Dino(str(tiny_checkpoint), "local-test", (1, 2), 28, "cpu")
    assert not dino.model.training
    assert all(not parameter.requires_grad for parameter in dino.model.parameters())
    assert all(parameter.dtype == torch.float32 for parameter in dino.model.parameters())
    batch = dino([(path, None), (path, 31.25)])
    assert batch.shape == (2, 2, 2, 16)
    assert batch.dtype == np.float32
    assert np.isfinite(batch).all()

    originals = [Image.fromarray(pixels), Image.fromarray(pixels).rotate(31.25)]
    # Independent explicit equivalent of checkpoint-defined preprocessing.
    normalized = np.stack(
        [
            np.asarray(img.resize((28, 28), Image.Resampling.BICUBIC), dtype=np.float32)
            / 255
            for img in originals
        ]
    )
    normalized = (
        normalized - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    with torch.inference_mode():
        states = dino.model(
            pixel_values=torch.from_numpy(normalized.transpose(0, 3, 1, 2).copy()),
            output_hidden_states=True,
        ).hidden_states
        expected = torch.stack([states[i][:, 5:, :] for i in (1, 2)]).mean(0)
    np.testing.assert_allclose(batch, expected.reshape(2, 2, 2, 16).numpy(), atol=1e-6)
    np.testing.assert_allclose(batch[:1], dino([(path, None)]), atol=1e-6)
    assert dino([]).shape == (0, 2, 2, 16)
    with pytest.raises(ValueError, match="rotation"):
        dino([(path, float("nan"))])


def test_local_dino_rejects_invalid_resolution_and_layer(tiny_checkpoint):
    with pytest.raises(ValueError, match="divisible"):
        Dino(str(tiny_checkpoint), "local-test", (1,), 29, "cpu")
    with pytest.raises(ValueError, match="transformer blocks"):
        Dino(str(tiny_checkpoint), "local-test", (3,), 28, "cpu")


@pytest.mark.parametrize("layers", [(0,), (-1,), (1, 1), (True,), (1.5,), ()])
def test_local_dino_rejects_nonpositive_or_invalid_block_numbers(tiny_checkpoint, layers):
    with pytest.raises(ValueError, match="positive 1-based"):
        Dino(str(tiny_checkpoint), "local-test", layers, 28, "cpu")


@pytest.mark.parametrize("dataset", ["mvtec", "mpdd"])
def test_paper_config_defaults_and_yaml(dataset):
    cfg = Config(dataset=dataset)
    assert cfg.layers == tuple(range(22, 29))
    assert cfg.image_res == 672
    assert cfg.checkpoint == "facebook/dinov2-with-registers-giant"
    assert PROTOCOL["version"] == "paper-v1"
    path = Path(__file__).resolve().parents[1] / "configs" / f"{dataset}.yaml"
    assert read_config(path) == cfg


@pytest.mark.parametrize("layers", [(0,), (-12,), (41,), (1, 1), (True,), (1.5,), ()])
def test_config_rejects_ambiguous_or_invalid_block_numbers(layers):
    with pytest.raises(ValueError, match="1-based transformer block"):
        Config(dataset="mvtec", layers=layers)


def test_tiny_model_end_to_end(tiny_checkpoint, tmp_path):
    from subinspect.config import Config
    from subinspect.data import audit, load
    from subinspect.data.augmentation import plan
    from subinspect.runner import experiment

    rng = np.random.default_rng(7)
    for file in (
        "train/good/0.png",
        "test/good/1.png",
        "test/dent/2.png",
        "ground_truth/dent/2_mask.png",
    ):
        path = tmp_path / "bottle" / file
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = rng.integers(0, 255, (35, 35, 3), dtype=np.uint8)
        if "mask" in file:
            pixels[:] = 0
            pixels[10:20, 10:20] = 255
        Image.fromarray(pixels).save(path)
    samples = load(tmp_path, "mvtec", "bottle")
    assert audit(samples)["counts"]["total"] == 3
    cfg = Config(
        dataset="mvtec",
        image_res=28,
        layers=(1, 2),
        batch_size=2,
        aug_count=1,
        device="cpu",
    )
    dino = Dino(str(tiny_checkpoint), "local-test", cfg.layers, 28, "cpu")
    support = plan([s.id for s in samples if s.split == "train"], "bottle", 1, 42, 1)
    result = experiment(cfg, samples, support, dino, "cpu", tmp_path)
    assert result["tokens"] == 8 and result["test_count"] == 2
    assert all(np.isfinite(list(result["metrics"].values())))
    for panel in result["panels"]:
        with Image.open(tmp_path / panel["file"]) as image:
            image.verify()
