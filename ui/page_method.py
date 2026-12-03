"""Pipeline View: Technical summary of masking, inpainting models, and evaluation setup."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st

from inference.inpainter import LaMaInpainter

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def render(inpainter: Optional[LaMaInpainter], cfg: dict) -> None:
    ckpt_path = PROJECT_ROOT / cfg["model"]["checkpoint_path"]
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 1) if ckpt_path.exists() else 0.0

    st.markdown('<div class="section-heading">System Pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        1. **Mask Selection**
           - **Free-form Brush:** Custom HTML5 canvas returning a binary pixel mask at full image resolution.
           - **Instance Segmentation (Optional):** Pretrained **Mask R-CNN (`ResNet50-FPN`)** detects COCO object instances and applies morphological dilation (`cv2.dilate`) to cover boundary shadows.

        2. **Inpainting Engines**
           - **Big-LaMa (FFC)** (`{ckpt_mb} MB` TorchScript weights, Suvorov et al. *WACV 2022*): Uses Fast Fourier Convolutions so early layers gain an image-wide receptive field across large holes.
           - **OpenCV Telea (`INPAINT_TELEA`):** Fast Marching diffusion from mask boundaries.
           - **OpenCV Navier-Stokes (`INPAINT_NS`):** Fluid-dynamics PDE propagating isophotes along contours.

        3. **Compositing & Evaluation**
           - Predicted hole pixels are blended back onto the original image with Gaussian edge feathering so unmasked pixels remain untouched.
           - Quantitative benchmarking (`training/evaluate.py`) evaluates 50 held-out `Imagenette2-160` test images across Small (`5–10%`), Medium (`10–25%`), and Large (`25–40%`) masks using PSNR, SSIM, and MAE.
        """
    )
