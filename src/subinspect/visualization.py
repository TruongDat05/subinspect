"""Visualization only. Never feed the rescaled maps into evaluation."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def save_panel(path: Path, image: Path, mask: np.ndarray, heat: np.ndarray) -> None:
    size = heat.shape[0]
    with Image.open(image) as source:
        rgb = source.convert("RGB").resize((size, size))
    scaled = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    field = Image.fromarray(cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
    panels = [
        rgb,
        Image.fromarray(mask.astype(np.uint8) * 255),
        field,
        Image.blend(rgb, field, 0.5),
    ]
    result = Image.new("RGB", (4 * size, size + 24), "#172035")
    draw = ImageDraw.Draw(result)
    for i, (title, panel) in enumerate(zip(("RGB", "GT", "Heat", "Mix"), panels)):
        draw.text((i * size + 2, 5), title, fill="white")
        result.paste(panel, (i * size, 24))
    result.save(path)
