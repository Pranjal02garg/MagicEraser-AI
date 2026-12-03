"""Automatic instance segmentation for one-click object masking via Mask R-CNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.transforms import functional as TF

COCO_CLASSES = MaskRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]


@dataclass
class DetectedObject:
    """Represents a single segmented object instance."""

    instance_id: int
    label: str
    score: float
    box_xyxy: tuple[int, int, int, int]
    mask_uint8: np.ndarray  # [H, W] uint8 {0, 255}


class ObjectAutoMasker:
    """Wraps pretrained Mask R-CNN to detect and mask individual foreground objects."""

    def __init__(self, device: torch.device | None = None) -> None:
        # Mask R-CNN ops are most reliable on CPU or CUDA; MPS lacks some ROIAlign backwards/ops in older torch
        self.device = device if (device and device.type == "cuda") else torch.device("cpu")
        self.model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT).to(self.device)
        self.model.eval()

    def detect(self, image: Image.Image, score_thresh: float = 0.55) -> List[DetectedObject]:
        rgb = image.convert("RGB")
        tensor = TF.to_tensor(rgb).to(self.device)
        with torch.no_grad():
            outputs = self.model([tensor])[0]

        boxes = outputs["boxes"].cpu().numpy()
        labels = outputs["labels"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()
        masks = outputs["masks"].cpu().numpy()  # [N, 1, H, W]

        detected: List[DetectedObject] = []
        counts: dict[str, int] = {}
        for idx, score in enumerate(scores):
            if float(score) < score_thresh:
                continue
            cls_idx = int(labels[idx])
            cls_name = COCO_CLASSES[cls_idx] if cls_idx < len(COCO_CLASSES) else f"class_{cls_idx}"
            counts[cls_name] = counts.get(cls_name, 0) + 1
            display_lbl = f"{cls_name} #{counts[cls_name]}"
            mask_bin = ((masks[idx, 0] > 0.5).astype(np.uint8)) * 255
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[idx]]
            detected.append(
                DetectedObject(
                    instance_id=len(detected),
                    label=display_lbl,
                    score=float(score),
                    box_xyxy=(x1, y1, x2, y2),
                    mask_uint8=mask_bin,
                )
            )
        return detected


def combine_and_dilate_masks(
    objects: List[DetectedObject],
    selected_ids: List[int],
    height: int,
    width: int,
    dilate_px: int = 8,
) -> np.ndarray:
    """Merge selected object masks and dilate slightly to eliminate halo edges."""
    combined = np.zeros((height, width), dtype=np.uint8)
    for obj in objects:
        if obj.instance_id in selected_ids:
            combined = np.maximum(combined, obj.mask_uint8)
    if dilate_px > 0 and np.any(combined > 0):
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        combined = cv2.dilate(combined, kernel, iterations=1)
    return combined
