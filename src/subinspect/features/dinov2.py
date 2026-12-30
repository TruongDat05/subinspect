"""Frozen patch features for the paper-first SubspaceAD DINOv2 workflow.

Adapted from SubspaceAD core/extractor.py (Apache-2.0).
Modified for SubInspect: pinned revision, frozen inference, manifest rotations,
PIL preprocessing backend, patch-only mean aggregation, and explicit validation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, BitImageProcessorPil


class Dino:
    """Load a register-token DINOv2 model and extract [B, h, w, d] features.

    ``layers`` contains positive, 1-based transformer block numbers. They index
    ``outputs.hidden_states`` directly because index zero is the embedding
    output. The paper's benchmark uses giant blocks 22 through 28, res=672,
    float32, square resize, no center crop, and checkpoint normalization.
    Negative release indices are deliberately rejected: on giant's 41 hidden
    states, -12 through -18 select blocks 29 through 23 rather than 22–28.
    """

    def __init__(
        self,
        checkpoint: str,
        revision: str,
        layers: tuple[int, ...],
        res: int,
        device: str,
    ) -> None:
        if not checkpoint or not revision:
            raise ValueError("checkpoint and revision must be explicit")
        if (
            not isinstance(layers, (tuple, list))
            or not layers
            or any(type(i) is not int or i < 1 for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("layers must contain unique positive 1-based block numbers")
        if not isinstance(res, int) or isinstance(res, bool) or res < 1:
            raise ValueError("res must be a positive integer")
        self.checkpoint = checkpoint
        self.revision = revision
        self.layers = tuple(layers)
        self.res = res
        self.device = torch.device(device)
        # AutoImageProcessor in Transformers 5 requires torchvision. The PIL
        # Bit backend loads the same DINOv2 preprocessor_config without it.
        self.processor = BitImageProcessorPil.from_pretrained(
            checkpoint, revision=revision
        )
        self.model = AutoModel.from_pretrained(
            checkpoint, revision=revision, attn_implementation="eager"
        )
        config = self.model.config
        if config.model_type != "dinov2_with_registers":
            raise ValueError("checkpoint must be DINOv2 with register tokens")
        self.patch_size = int(config.patch_size)
        self.num_register_tokens = int(config.num_register_tokens)
        self.hidden_size = int(config.hidden_size)
        if self.num_register_tokens < 1:
            raise ValueError("checkpoint must contain register tokens")
        if res % self.patch_size:
            raise ValueError("res must be divisible by the model patch size")
        blocks = int(config.num_hidden_layers)
        if any(i > blocks for i in self.layers):
            raise ValueError(f"layers must select transformer blocks in [1, {blocks}]")
        self.model.requires_grad_(False)
        self.model.eval().to(device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def __call__(self, samples: list[tuple[Path, float | None]]) -> np.ndarray:
        """Extract one batch, preserving manifest order and original image size.

        Rotation happens before preprocessing and follows torchvision's PIL
        RandomRotation defaults: nearest interpolation, no expansion, black
        fill. ``None`` denotes the unmodified original image.
        """
        grid = self.res // self.patch_size
        if not samples:
            return np.empty((0, grid, grid, self.hidden_size), dtype=np.float32)
        images = []
        for path, angle in samples:
            with Image.open(path) as source:
                image = source.convert("RGB")
            if angle is not None:
                if not math.isfinite(angle) or not 0 <= angle <= 345:
                    raise ValueError("rotation angles must be finite and in [0, 345]")
                image = image.rotate(
                    angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=0
                )
            images.append(image)
        inputs = self.processor(
            images=images,
            return_tensors="pt",
            do_resize=True,
            size={"height": self.res, "width": self.res},
            do_center_crop=False,
            crop_size={"height": self.res, "width": self.res},
        ).to(self.device)
        self.model.eval()
        outputs = self.model(
            **inputs, output_hidden_states=True, output_attentions=False
        )
        start = 1 + self.num_register_tokens
        count = grid * grid
        features = []
        for layer in self.layers:
            state = outputs.hidden_states[layer]
            if state.shape[1] != start + count:
                raise ValueError(
                    "model token count does not match the configured patch grid"
                )
            features.append(state[:, start : start + count, :])
        # Average raw hidden states; do not use final-layer normalized outputs,
        # L2 normalization, CLS, or register tokens.
        fused = torch.stack(features, dim=0).mean(dim=0)
        return (
            fused.reshape(len(samples), grid, grid, self.hidden_size)
            .float()
            .cpu()
            .numpy()
        )
