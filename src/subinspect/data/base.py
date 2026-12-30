"""Validated samples and deterministic, location-independent dataset audits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Sample:
    id: str
    image: Path
    category: str
    split: str
    label: int
    mask: Path | None


IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


def _read_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            image.load()
            if image.width <= 0 or image.height <= 0:
                raise ValueError("nonpositive image dimensions")
            return image.copy()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Unreadable image: {path}: {exc}") from exc


def read_mask(sample: Sample) -> np.ndarray:
    """Return an original-size binary uint8 mask, including zeros for normal data.

    Anomalous masks must exist, match their image, and contain foreground. No
    interpolation or implicit correction of invalid annotations is performed.
    """
    image = _read_image(sample.image)
    return _mask_for_image(sample, image.size)


def _mask_for_image(sample: Sample, size: tuple[int, int]) -> np.ndarray:
    if sample.label == 0:
        if sample.mask is not None:
            raise ValueError(f"Normal sample must not have a mask: {sample.id}")
        return np.zeros((size[1], size[0]), dtype=np.uint8)
    if sample.label != 1:
        raise ValueError(f"Sample label must be 0 or 1: {sample.id}")
    if sample.mask is None or not sample.mask.is_file():
        raise ValueError(f"Missing anomaly mask for {sample.id}: {sample.mask}")
    mask_image = _read_image(sample.mask)
    if mask_image.size != size:
        raise ValueError(
            f"Mask size mismatch for {sample.id}: image {size}, mask {mask_image.size}"
        )
    mask = (np.asarray(mask_image.convert("L")) > 0).astype(np.uint8)
    if not mask.any():
        raise ValueError(f"Anomaly mask has no foreground: {sample.id}")
    return mask


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_counts() -> dict[str, int]:
    return {"train": 0, "test_normal": 0, "test_defect": 0, "total": 0}


def audit(samples: list[Sample]) -> dict:
    """Validate every sample and fingerprint content, labels and logical IDs.

    The fingerprint is independent of list order and absolute dataset location.
    Leakage uses decoded RGB pixels, so re-encoding a training image does not
    hide its reuse in the held-out split. Duplicates within a split are allowed.
    """
    counts = _empty_counts()
    per_category: dict[str, dict[str, int]] = {}
    identities: set[str] = set()
    seen_pixels: dict[str, tuple[str, str]] = {}
    records = []
    for sample in sorted(samples, key=lambda item: item.id):
        if not sample.id or sample.id in identities:
            raise ValueError(f"Empty or duplicate sample ID: {sample.id!r}")
        identities.add(sample.id)
        if not sample.category:
            raise ValueError(f"Empty category: {sample.id}")
        if sample.split not in {"train", "test"}:
            raise ValueError(f"Invalid split for {sample.id}: {sample.split}")
        if sample.label not in {0, 1}:
            raise ValueError(f"Sample label must be 0 or 1: {sample.id}")
        if sample.split == "train" and sample.label != 0:
            raise ValueError(f"Training samples must be good: {sample.id}")
        image = _read_image(sample.image)
        _mask_for_image(sample, image.size)
        pixels = hashlib.sha256()
        pixels.update(str(image.size).encode("ascii"))
        pixels.update(image.convert("RGB").tobytes())
        pixel_hash = pixels.hexdigest()
        previous = seen_pixels.get(pixel_hash)
        if previous is not None and previous[0] != sample.split:
            raise ValueError(f"Train/test image leakage: {previous[1]} and {sample.id}")
        seen_pixels[pixel_hash] = (sample.split, sample.id)
        key = (
            "train"
            if sample.split == "train"
            else ("test_normal" if sample.label == 0 else "test_defect")
        )
        category_counts = per_category.setdefault(sample.category, _empty_counts())
        for counter in (counts, category_counts):
            counter[key] += 1
            counter["total"] += 1
        records.append(
            {
                "id": sample.id,
                "category": sample.category,
                "split": sample.split,
                "label": sample.label,
                "size": list(image.size),
                "image_sha256": _file_sha256(sample.image),
                "mask_sha256": _file_sha256(sample.mask)
                if sample.mask is not None
                else None,
            }
        )

    def fingerprint(items):
        encoded = json.dumps(items, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    return {
        "counts": counts,
        "categories": dict(sorted(per_category.items())),
        "sha256": fingerprint(records),
        "category_sha256": {
            name: fingerprint([r for r in records if r["category"] == name])
            for name in sorted(per_category)
        },
    }


def load_layout(
    root: Path, category: str, *, validation_alias: bool = False
) -> list[Sample]:
    """Index the original layout; run ``audit`` before consuming the samples."""
    category_root = Path(root) / category
    train = category_root / "train"
    test = category_root / "test"
    validation = category_root / "validation"
    if not category_root.is_dir():
        raise ValueError(f"Missing category directory: {category_root}")
    if not (train / "good").is_dir():
        raise ValueError(f"Missing training good directory: {train / 'good'}")
    if validation_alias and validation.is_dir():
        has_validation = any(_image_paths(validation))
        has_test = test.is_dir() and any(_image_paths(test))
        if has_validation and has_test:
            raise ValueError(
                f"Ambiguous MPDD layout: both test and validation contain images: {category_root}"
            )
        if has_validation:
            test = validation
    if not test.is_dir():
        raise ValueError(f"Missing held-out test directory: {test}")
    samples = []
    for split, directory in (("train", train), ("test", test)):
        paths = list(_image_paths(directory))
        if not paths:
            raise ValueError(f"No images in {split} split: {directory}")
        for path in paths:
            relative = path.relative_to(directory)
            if len(relative.parts) != 2:
                raise ValueError(f"Expected split/defect_type/image layout: {path}")
            defect_type = relative.parts[0]
            label = int(defect_type != "good")
            if split == "train" and label:
                raise ValueError(f"Training samples must be good: {path}")
            mask = None
            if label:
                mask = (
                    category_root
                    / "ground_truth"
                    / defect_type
                    / f"{path.stem}_mask.png"
                )
                if not mask.is_file():
                    raise ValueError(f"Missing anomaly mask for {path}: {mask}")
            samples.append(
                Sample(
                    id=f"{category}/{split}/{relative.as_posix()}",
                    image=path,
                    category=category,
                    split=split,
                    label=label,
                    mask=mask,
                )
            )
    samples.sort(key=lambda item: item.id)
    return samples


def _image_paths(directory: Path):
    return iter(
        sorted(
            (
                path
                for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda path: path.as_posix(),
        )
    )
