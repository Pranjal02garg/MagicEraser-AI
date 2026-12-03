"""Zero-dependency HTML5 interactive brush canvas component for Streamlit."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit.components.v1 as components
from PIL import Image

_COMPONENT_DIR = Path(__file__).resolve().parent
_brush_canvas = components.declare_component("magic_eraser_brush_canvas", path=str(_COMPONENT_DIR))


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def decode_mask_data_url(data_url: str, target_width: int, target_height: int) -> np.ndarray:
    """Decode base64 mask PNG returned by the HTML5 canvas into [H, W] uint8 {0, 255}."""
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as im:
        gray = im.convert("L").resize((target_width, target_height), Image.NEAREST)
        arr = np.array(gray, dtype=np.uint8)
    return ((arr > 127).astype(np.uint8)) * 255


def render_brush_canvas(
    image: Image.Image,
    brush_radius: int = 18,
    max_display_width: int = 580,
    auto_mask: Optional[np.ndarray] = None,
    key: str = "brush_canvas",
) -> Optional[np.ndarray]:
    """Render interactive painting canvas and return [H, W] uint8 mask at original image resolution."""
    orig_w, orig_h = image.size
    scale = min(max_display_width / max(orig_w, 1), 1.0)
    disp_w = max(120, int(round(orig_w * scale)))
    disp_h = max(120, int(round(orig_h * scale)))

    disp_img = image.convert("RGB").resize((disp_w, disp_h), Image.BILINEAR)
    img_url = _pil_to_data_url(disp_img)

    auto_url = ""
    if auto_mask is not None and np.any(auto_mask > 127):
        m_pil = Image.fromarray((auto_mask > 127).astype(np.uint8) * 255).resize((disp_w, disp_h), Image.NEAREST)
        auto_url = _pil_to_data_url(m_pil)

    res = _brush_canvas(
        image_data_url=img_url,
        auto_mask_data_url=auto_url,
        brush_radius=int(brush_radius),
        canvas_width=disp_w,
        canvas_height=disp_h,
        key=key,
        default=None,
    )
    if isinstance(res, dict) and res.get("mask_data_url"):
        return decode_mask_data_url(res["mask_data_url"], orig_w, orig_h)
    return auto_mask
