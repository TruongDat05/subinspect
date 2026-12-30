"""Small generated images exercise dataset contracts without external data."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from subinspect.data import Sample, audit, categories, check_counts, load, read_mask


def write_image(path: Path, value: int, size=(7, 5)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=value).save(path)
    return path


def make_category(root: Path, category="bottle", test_split="test") -> Path:
    directory = root / category
    write_image(directory / "train/good/002.png", 11)
    write_image(directory / "train/good/001.png", 12)
    write_image(directory / test_split / "good/001.png", 22)
    write_image(directory / test_split / "crack/001.png", 33)
    write_image(directory / "ground_truth/crack/001_mask.png", 255)
    return directory


def test_categories_are_fixed_and_unknown_inputs_are_explicit(tmp_path):
    assert len(categories("mvtec")) == 15
    assert categories("mpdd") == (
        "bracket_black",
        "bracket_brown",
        "bracket_white",
        "connector",
        "metal_plate",
        "tubes",
    )
    for name in ("mvtec", "mpdd"):
        assert categories(name) == tuple(sorted(categories(name)))
    with pytest.raises(ValueError, match="Unknown dataset"):
        categories("visa")
    with pytest.raises(ValueError, match="Unknown MVTec"):
        load(tmp_path, "mvtec", "../bottle")
    with pytest.raises(ValueError, match="Unknown MPDD"):
        load(tmp_path, "mpdd", "bottle")


def test_load_is_sorted_and_preserves_original_dimensions_and_split(tmp_path):
    make_category(tmp_path)
    samples = load(tmp_path, "mvtec", "bottle")
    assert [sample.id for sample in samples] == [
        "bottle/test/crack/001.png",
        "bottle/test/good/001.png",
        "bottle/train/good/001.png",
        "bottle/train/good/002.png",
    ]
    assert [(sample.split, sample.label) for sample in samples] == [
        ("test", 1),
        ("test", 0),
        ("train", 0),
        ("train", 0),
    ]
    for sample in samples:
        mask = read_mask(sample)
        assert mask.shape == (5, 7)
        assert mask.dtype == np.uint8
        assert np.all(mask == sample.label)
    assert audit(samples)["counts"] == {
        "train": 2,
        "test_normal": 1,
        "test_defect": 1,
        "total": 4,
    }


def test_mpdd_validation_is_alias_and_never_a_training_resplit(tmp_path):
    make_category(tmp_path, "bracket_black", "validation")
    samples = load(tmp_path, "mpdd", "bracket_black")
    assert sum(sample.split == "train" for sample in samples) == 2
    assert sum(sample.split == "test" for sample in samples) == 2
    assert all("/test/" in sample.id for sample in samples if sample.split == "test")
    assert all(
        "validation" in sample.image.parts
        for sample in samples
        if sample.split == "test"
    )
    before = audit(samples)["sha256"]
    (tmp_path / "bracket_black/validation").rename(tmp_path / "bracket_black/test")
    assert audit(load(tmp_path, "mpdd", "bracket_black"))["sha256"] == before


def test_mpdd_rejects_ambiguous_test_and_validation(tmp_path):
    directory = make_category(tmp_path, "bracket_black")
    write_image(directory / "validation/good/001.png", 44)
    with pytest.raises(ValueError, match="Ambiguous MPDD"):
        load(tmp_path, "mpdd", "bracket_black")


def test_fingerprint_is_order_and_root_independent_but_content_sensitive(tmp_path):
    source = tmp_path / "source"
    make_category(source)
    samples = load(source, "mvtec", "bottle")
    report = audit(samples)
    assert len(report["sha256"]) == 64
    assert audit(list(reversed(samples))) == report
    moved = tmp_path / "moved"
    shutil.copytree(source, moved)
    assert audit(load(moved, "mvtec", "bottle")) == report
    write_image(moved / "bottle/test/good/001.png", 99)
    assert audit(load(moved, "mvtec", "bottle"))["sha256"] != report["sha256"]
    json.dumps(report)


def test_annotation_changes_invalidate_fingerprint(tmp_path):
    directory = make_category(tmp_path)
    before = audit(load(tmp_path, "mvtec", "bottle"))["sha256"]
    write_image(directory / "ground_truth/crack/001_mask.png", 128)
    assert audit(load(tmp_path, "mvtec", "bottle"))["sha256"] != before


@pytest.mark.parametrize("bad_mask", ["missing", "wrong_size", "empty", "unreadable"])
def test_bad_anomaly_masks_fail_instead_of_becoming_normal(tmp_path, bad_mask):
    directory = make_category(tmp_path)
    path = directory / "ground_truth/crack/001_mask.png"
    if bad_mask == "missing":
        path.unlink()
        expected = "Missing anomaly mask"
    elif bad_mask == "wrong_size":
        write_image(path, 255, size=(6, 5))
        expected = "Mask size mismatch"
    elif bad_mask == "empty":
        write_image(path, 0)
        expected = "no foreground"
    else:
        path.write_bytes(b"not an image")
        expected = "Unreadable image"
    with pytest.raises(ValueError, match=expected):
        audit(load(tmp_path, "mvtec", "bottle"))


def test_corrupt_images_are_rejected(tmp_path):
    directory = make_category(tmp_path)
    (directory / "train/good/001.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Unreadable image"):
        audit(load(tmp_path, "mvtec", "bottle"))


def test_train_anomaly_and_train_test_leakage_are_rejected(tmp_path):
    directory = make_category(tmp_path)
    path = write_image(directory / "train/crack/001.png", 44)
    with pytest.raises(ValueError, match="Training samples must be good"):
        load(tmp_path, "mvtec", "bottle")
    path.unlink()
    # Different PNG compression, identical decoded pixels: still leakage.
    with Image.open(directory / "train/good/001.png") as image:
        image.save(directory / "test/good/001.png", compress_level=0)
    with pytest.raises(ValueError, match="Train/test image leakage"):
        audit(load(tmp_path, "mvtec", "bottle"))


def test_audit_catches_cross_category_leakage(tmp_path):
    make_category(tmp_path, "bottle")
    directory = make_category(tmp_path, "cable")
    write_image(directory / "test/good/001.png", 11)
    first = load(tmp_path, "mvtec", "bottle")
    # Build the second category records manually to exercise aggregate audit.
    test_image = directory / "test/good/001.png"
    second = Sample("cable/test/good/001.png", test_image, "cable", "test", 0, None)
    with pytest.raises(ValueError, match="Train/test image leakage"):
        audit(first + [second])


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"split": "validation"}, "Invalid split"),
        ({"label": 2}, "label must be"),
        ({"category": ""}, "Empty category"),
        ({"split": "train", "label": 1}, "Training samples must be good"),
    ],
)
def test_audit_rejects_invalid_sample_metadata(tmp_path, change, expected):
    make_category(tmp_path)
    normal = next(
        sample for sample in load(tmp_path, "mvtec", "bottle") if sample.label == 0
    )
    with pytest.raises(ValueError, match=expected):
        audit([replace(normal, **change)])


def test_duplicate_ids_and_normal_masks_are_rejected(tmp_path):
    make_category(tmp_path)
    normal = next(
        sample for sample in load(tmp_path, "mvtec", "bottle") if sample.label == 0
    )
    with pytest.raises(ValueError, match="duplicate sample ID"):
        audit([normal, normal])
    with pytest.raises(ValueError, match="Normal sample must not have a mask"):
        read_mask(replace(normal, mask=normal.image))


def test_missing_empty_and_nested_layouts_are_explicit_errors(tmp_path):
    with pytest.raises(ValueError, match="Missing category"):
        load(tmp_path, "mvtec", "bottle")
    (tmp_path / "bottle").mkdir()
    with pytest.raises(ValueError, match="Missing training good"):
        load(tmp_path, "mvtec", "bottle")
    (tmp_path / "bottle/train/good").mkdir(parents=True)
    with pytest.raises(ValueError, match="Missing held-out test"):
        load(tmp_path, "mvtec", "bottle")
    (tmp_path / "bottle/test").mkdir()
    with pytest.raises(ValueError, match="No images in train"):
        load(tmp_path, "mvtec", "bottle")
    make_category(tmp_path)
    write_image(tmp_path / "bottle/test/good/nested/001.png", 55)
    with pytest.raises(ValueError, match="Expected split/defect_type/image layout"):
        load(tmp_path, "mvtec", "bottle")


def test_official_counts_are_reported_separately_from_validity(tmp_path):
    make_category(tmp_path)
    samples = load(tmp_path, "mvtec", "bottle")
    for dataset, expected in [
        ("mvtec", {"train": 3629, "test_normal": 467, "test_defect": 1258}),
        ("mpdd", {"train": 888, "test_normal": 176, "test_defect": 282}),
    ]:
        report = check_counts(dataset, samples)
        assert report["expected"] == expected
        assert report["actual"] == {"train": 2, "test_normal": 1, "test_defect": 1}
        assert report["matches"] is False
        json.dumps(report)


def test_indexing_and_count_comparison_do_not_decode_images(tmp_path, monkeypatch):
    make_category(tmp_path)

    def unexpected_read(*args, **kwargs):
        raise AssertionError("Indexing/count checks must not decode images")

    monkeypatch.setattr(Image, "open", unexpected_read)
    samples = load(tmp_path, "mvtec", "bottle")
    assert check_counts("mvtec", samples)["actual"]["train"] == 2


def test_empty_audit_is_json_serializable_and_deterministic():
    report = audit([])
    assert report["counts"]["total"] == 0
    assert report["categories"] == {}
    assert audit([]) == report
    json.dumps(report)
