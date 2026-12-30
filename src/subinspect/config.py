"""Validated settings for the canonical whole-image, paper-first protocol.

Layers are 1-based transformer block numbers: hidden_states[0] is the embedding
output, and hidden_states[l] is the output of block l. The paper's blocks 22–28
are used literally. The release's negative indices -12..-18 on 41 hidden states
instead select blocks 29..23, one block deeper than that interpretation.
"""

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
    layers: tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)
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
            or not all(type(i) is int and 1 <= i <= 40 for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError(
                "layers must be unique 1-based transformer block numbers in [1, 40]"
            )
        return tuple(layers)


def read_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


PROTOCOL = {
    "version": "paper-v1",
    "input": "RGB, checkpoint PIL bicubic square resize, no crop, checkpoint normalization",
    "features": "frozen eval float32 patch tokens, mean of configured 1-based blocks (reference 22..28), no CLS/registers",
    "layer_numbering": "hidden_states[0] is embedding; hidden_states[l] is 1-based block l; release -12..-18 selects 29..23 on giant",
    "support": "original + uniform [0,345] degrees nearest black fill, transistor original only",
    "pca": "float64 sample covariance, no whitening",
    "score": "float64 orthogonal projection and squared reconstruction residual, drop_k=0",
    "postprocess": "OpenCV bilinear resize to native (height,width), then scipy Gaussian sigma=4, truncate=4 (33x33), mode=reflect; truncation/boundary are implementation conventions",
    "image_score": "mean of raw patch scores >=99th percentile, numpy linear percentile including ties, before resize/smoothing (Eq. 7)",
    "metrics": "raw patch image scores for AUROC/AP; raw native-resolution maps and masks for pooled pixel AUROC and exact AU-PRO@0.3 over all score events, 8-connected regions",
    "filters": [],
}
