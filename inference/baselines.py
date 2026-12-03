"""Classical OpenCV inpainting baselines (Telea & Navier-Stokes)."""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np


def inpaint_opencv(
    rgb_uint8: np.ndarray,
    mask_uint8: np.ndarray,
    method: str = "telea",
    radius: int = 5,
) -> Tuple[np.ndarray, float]:
    """Run classical OpenCV inpainting and return (output_rgb_uint8, latency_ms)."""
    flag = cv2.INPAINT_TELEA if method.lower() == "telea" else cv2.INPAINT_NS
    mask_bin = (mask_uint8 > 127).astype(np.uint8) * 255
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)

    t0 = time.perf_counter()
    out_bgr = cv2.inpaint(bgr, mask_bin, inpaintRadius=radius, flags=flag)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    return out_rgb, latency_ms
