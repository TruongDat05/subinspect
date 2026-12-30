"""Validated experiment settings. Only the whole-image protocol is exposed."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

SHOTS = (1, 2, 4)
SEEDS = (42, 43, 44, 45, 46)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    dataset: Literal["mvtec", "mpdd"]
    checkpoint: Literal["facebook/dinov2-with-registers-giant"] = (
        "facebook/dinov2-with-registers-giant"
    )
    revision: str = Field(
        default="8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb", pattern="^[0-9a-f]{40}$"
    )
    image_res: int = Field(default=672, ge=28, multiple_of=14)
    layers: tuple[int, ...] = (-12, -13, -14, -15, -16, -17, -18)
    aggregation: Literal["mean"] = "mean"
    batch_size: int = Field(default=1, ge=1)
    aug_count: int = Field(default=30, ge=0)
    pca_ev: float = Field(default=0.99, gt=0, lt=1)
    vis_count: int = Field(default=3, ge=0, le=20)
    device: Literal["cpu", "cuda", "auto"] = "auto"

    @field_validator("layers", mode="before")
    @classmethod
    def validate_layers(cls, layers):
        if (
            not isinstance(layers, (list, tuple))
            or not layers
            or not all(type(i) is int and -40 <= i < 0 for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError(
                "layers must be unique negative block indices in [-40, -1]"
            )
        return tuple(layers)


def read_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


PROTOCOL = {
    "input": "RGB, checkpoint PIL bicubic square resize, no crop, checkpoint normalization",
    "features": "frozen eval float32 patch tokens, no CLS/registers",
    "support": "original + uniform [0,345] degrees nearest black fill, transistor original only",
    "pca": "float64 sample covariance, no whitening",
    "score": "squared reconstruction residual, drop_k=0",
    "postprocess": "linear resize to image_res, Gaussian 3x3 sigma=4, GT nearest",
    "image_score": "mtop1p floor min 1",
    "metrics": "raw image AUROC/AP, pooled pixel AUROC, AU-PRO@0.3 300 thresholds 8-connected",
    "filters": [],
}
