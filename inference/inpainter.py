"""Inference wrapper for Big-LaMa TorchScript inpainting with feathered compositing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image


class LaMaInpainter:
    """Loads Big-LaMa TorchScript weights and inpaints masked image regions."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(str(checkpoint_path), map_location=self.device)
        self.model.eval()

    def inpaint(
        self,
        rgb_uint8: np.ndarray,
        mask_uint8: np.ndarray,
        max_dim: int = 512,
        feather_px: int = 7,
    ) -> Tuple[np.ndarray, float]:
        """Inpaint masked region and composite onto original image with soft edge feathering."""
        orig_h, orig_w = rgb_uint8.shape[:2]
        mask_bin = (mask_uint8 > 127).astype(np.float32)
        if mask_bin.sum() == 0:
            return rgb_uint8.copy(), 0.0

        # Resize working canvas keeping aspect ratio, dimensions divisible by 8
        scale = min(max_dim / max(orig_h, orig_w), 1.0)
        work_w = max(64, int(round((orig_w * scale) / 8.0) * 8))
        work_h = max(64, int(round((orig_h * scale) / 8.0) * 8))

        work_img = np.array(Image.fromarray(rgb_uint8).resize((work_w, work_h), Image.BICUBIC), dtype=np.float32) / 255.0
        work_mask = np.array(
            Image.fromarray((mask_bin * 255).astype(np.uint8)).resize((work_w, work_h), Image.NEAREST),
            dtype=np.float32,
        ) / 255.0
        work_mask = (work_mask > 0.5).astype(np.float32)

        img_t = torch.from_numpy(work_img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(work_mask).unsqueeze(0).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            pred_t = self.model(img_t, mask_t)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_np = pred_t.squeeze(0).cpu().permute(1, 2, 0).numpy()
        if float(pred_np.max()) <= 2.0:
            pred_np = pred_np * 255.0
        pred_work = np.clip(pred_np, 0, 255).astype(np.uint8)
        pred_full = np.array(Image.fromarray(pred_work).resize((orig_w, orig_h), Image.BICUBIC), dtype=np.float32)

        alpha = mask_bin.copy()
        if feather_px >= 3:
            k = feather_px if feather_px % 2 == 1 else feather_px + 1
            alpha = cv2.GaussianBlur(alpha, (k, k), 0)
            alpha = np.maximum(alpha, mask_bin * 0.88)
        alpha_3 = alpha[..., None]

        composited = pred_full * alpha_3 + rgb_uint8.astype(np.float32) * (1.0 - alpha_3)
        return np.clip(composited, 0, 255).astype(np.uint8), latency_ms
