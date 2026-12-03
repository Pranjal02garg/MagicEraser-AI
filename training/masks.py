"""Free-form irregular brush and object-like mask generators."""

from __future__ import annotations

import random
from typing import Optional, Tuple

import cv2
import numpy as np


def generate_irregular_mask(
    height: int,
    width: int,
    target_ratio_range: Tuple[float, float] = (0.08, 0.35),
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Generate a binary mask [H, W] float32 in {0.0, 1.0} simulating Magic Eraser brush strokes."""
    r = rng or random
    mask = np.zeros((height, width), dtype=np.uint8)
    min_ratio, max_ratio = target_ratio_range
    target_ratio = r.uniform(min_ratio, max_ratio)

    num_strokes = r.randint(2, 6)
    for _ in range(num_strokes):
        # Random thick polyline brush stroke
        num_vertices = r.randint(3, 8)
        x = r.randint(int(width * 0.1), int(width * 0.9))
        y = r.randint(int(height * 0.1), int(height * 0.9))
        brush_w = max(8, int(min(height, width) * r.uniform(0.06, 0.16)))

        for _ in range(num_vertices):
            angle = r.uniform(0, 2 * np.pi)
            length = r.uniform(min(height, width) * 0.1, min(height, width) * 0.38)
            nx = int(np.clip(x + length * np.cos(angle), 4, width - 5))
            ny = int(np.clip(y + length * np.sin(angle), 4, height - 5))
            cv2.line(mask, (x, y), (nx, ny), 1, thickness=brush_w)
            cv2.circle(mask, (nx, ny), brush_w // 2, 1, -1)
            x, y = nx, ny

        if mask.mean() >= target_ratio:
            break

    # Occasionally add an irregular ellipse/blob to simulate erased objects
    if mask.mean() < min_ratio:
        cx = r.randint(int(width * 0.25), int(width * 0.75))
        cy = r.randint(int(height * 0.25), int(height * 0.75))
        ax = max(8, int(width * r.uniform(0.12, 0.24)))
        ay = max(8, int(height * r.uniform(0.12, 0.24)))
        cv2.ellipse(mask, (cx, cy), (ax, ay), r.uniform(0, 180), 0, 360, 1, -1)

    return mask.astype(np.float32)
