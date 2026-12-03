"""Studio View: Image Upload/Sample, Brush or Object Auto-Masking, Erasure & Export."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from components.brush_canvas import render_brush_canvas
from inference.auto_mask import DetectedObject, ObjectAutoMasker, combine_and_dilate_masks
from inference.baselines import inpaint_opencv
from inference.inpainter import LaMaInpainter
from inference.report_generator import generate_studio_pdf
from ui.theme import render_metric, st_image_full

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource(show_spinner="Loading Mask R-CNN detector...")
def _load_auto_masker() -> ObjectAutoMasker:
    return ObjectAutoMasker()


def _load_sample_paths() -> List[Path]:
    split_file = PROJECT_ROOT / "data" / "splits" / "test.json"
    if not split_file.exists():
        return []
    paths = json.loads(split_file.read_text(encoding="utf-8"))
    return [PROJECT_ROOT / p for p in paths[:24] if (PROJECT_ROOT / p).exists()]


def _make_mask_overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    vis = rgb.copy().astype(np.float32)
    m = mask > 127
    vis[m] = vis[m] * 0.45 + np.array([239.0, 68.0, 68.0]) * 0.55
    return Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))


def render(inpainter: Optional[LaMaInpainter]) -> None:
    if inpainter is None:
        st.warning("`checkpoints/big-lama.pt` is missing. Only OpenCV baselines are available.")

    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    with left_col:
        st.markdown('<div class="section-heading">1. Input & Mask</div>', unsafe_allow_html=True)
        src_mode = st.radio(
            "Source",
            ["Upload Image", "Test Sample"],
            horizontal=True,
            label_visibility="collapsed",
        )

        pil_img: Optional[Image.Image] = None
        source_name = "sample.jpg"

        if src_mode == "Upload Image":
            uploaded = st.file_uploader("Upload JPG or PNG", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                pil_img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
                source_name = uploaded.name
        else:
            samples = _load_sample_paths()
            if samples:
                idx = st.selectbox(
                    "Sample Image",
                    options=list(range(len(samples))),
                    format_func=lambda i: f"{samples[i].parent.name} / {samples[i].name}",
                    label_visibility="collapsed",
                )
                chosen = samples[idx]
                pil_img = ImageOps.exif_transpose(Image.open(chosen)).convert("RGB")
                source_name = chosen.name
            else:
                st.info("No test samples found. Upload an image above.")

        if pil_img is None:
            return

        orig_w, orig_h = pil_img.size
        rgb_np = np.array(pil_img, dtype=np.uint8)

        with st.expander("Object Auto-Mask (Mask R-CNN)", expanded=False):
            c_det1, c_det2 = st.columns(2)
            with c_det1:
                score_thresh = st.slider("Confidence", 0.30, 0.90, 0.55, 0.05)
            with c_det2:
                dilate_px = st.slider("Mask Dilation (px)", 0, 24, 8, 2)

            if st.button("Detect Objects", use_container_width=True):
                try:
                    detected = _load_auto_masker().detect(pil_img, score_thresh=score_thresh)
                    st.session_state["detected_objects"] = detected
                    st.session_state["detected_for_source"] = f"{source_name}_{orig_w}x{orig_h}"
                except Exception as exc:
                    st.error(f"Detection error: {exc}")

            if st.session_state.get("detected_for_source") == f"{source_name}_{orig_w}x{orig_h}":
                objs: List[DetectedObject] = st.session_state.get("detected_objects", [])
                if not objs:
                    st.caption("No objects detected above threshold.")
                else:
                    selected_ids = []
                    cols_obj = st.columns(2)
                    for i, obj in enumerate(objs):
                        with cols_obj[i % 2]:
                            if st.checkbox(f"{obj.label} ({obj.score*100:.0f}%)", key=f"obj_chk_{obj.instance_id}"):
                                selected_ids.append(obj.instance_id)
                    if selected_ids:
                        st.session_state["auto_mask_arr"] = combine_and_dilate_masks(
                            objs, selected_ids, orig_h, orig_w, dilate_px=dilate_px
                        )
                    else:
                        st.session_state.pop("auto_mask_arr", None)

        brush_radius = st.slider("Brush Radius (px)", 6, 50, 18, 2)
        auto_mask_arr = st.session_state.get("auto_mask_arr")
        if auto_mask_arr is not None and auto_mask_arr.shape[:2] != (orig_h, orig_w):
            auto_mask_arr = None

        final_mask = render_brush_canvas(
            pil_img,
            brush_radius=brush_radius,
            max_display_width=540,
            auto_mask=auto_mask_arr,
            key=f"canvas_{source_name}_{orig_w}x{orig_h}",
        )

    with right_col:
        st.markdown('<div class="section-heading">2. Erase & Compare</div>', unsafe_allow_html=True)

        engine_mode = st.selectbox(
            "Method",
            [
                "Compare All (LaMa vs Telea vs Navier-Stokes)",
                "Big-LaMa",
                "OpenCV Telea",
                "OpenCV Navier-Stokes",
            ],
        )

        max_dim = 512
        feather_px = 7

        mask_ready = final_mask is not None and np.any(final_mask > 127)
        mask_pct = float((final_mask > 127).mean() * 100.0) if final_mask is not None else 0.0
        st.caption(f"Mask coverage: {mask_pct:.2f}%")

        run_erase = st.button("Erase Masked Region", use_container_width=True, disabled=not mask_ready)
        if not mask_ready:
            st.caption("Paint over an object on the canvas or select a detected object to enable.")

        if run_erase and final_mask is not None:
            outputs: Dict[str, tuple[Image.Image, float]] = {}
            with st.spinner("Running inpainting..."):
                if engine_mode in ("Compare All (LaMa vs Telea vs Navier-Stokes)", "Big-LaMa") and inpainter is not None:
                    u_np, u_ms = inpainter.inpaint(rgb_np, final_mask, max_dim=max_dim, feather_px=feather_px)
                    outputs["Big-LaMa"] = (Image.fromarray(u_np), u_ms)

                if engine_mode in ("Compare All (LaMa vs Telea vs Navier-Stokes)", "OpenCV Telea"):
                    t_np, t_ms = inpaint_opencv(rgb_np, final_mask, method="telea", radius=5)
                    outputs["Telea"] = (Image.fromarray(t_np), t_ms)

                if engine_mode in ("Compare All (LaMa vs Telea vs Navier-Stokes)", "OpenCV Navier-Stokes"):
                    n_np, n_ms = inpaint_opencv(rgb_np, final_mask, method="ns", radius=5)
                    outputs["Navier-Stokes"] = (Image.fromarray(n_np), n_ms)

            if outputs:
                st.session_state["latest_magic_run"] = {
                    "source_name": source_name,
                    "original": pil_img,
                    "masked_preview": _make_mask_overlay(rgb_np, final_mask),
                    "outputs": outputs,
                    "mask_pct": mask_pct,
                }

        latest = st.session_state.get("latest_magic_run")
        if latest:
            outs = latest["outputs"]
            k_cols = st.columns(len(outs))
            for idx, (m_name, (_, m_ms)) in enumerate(outs.items()):
                with k_cols[idx]:
                    render_metric(m_name, f"{m_ms:.1f} ms")

            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            img_cols = st.columns(len(outs) + 1)
            with img_cols[0]:
                st_image_full(latest["original"], caption="Original")
            for idx, (m_name, (m_img, _)) in enumerate(outs.items(), start=1):
                with img_cols[idx]:
                    st_image_full(m_img, caption=m_name)

            primary_name = "Big-LaMa" if "Big-LaMa" in outs else next(iter(outs))
            png_buf = io.BytesIO()
            outs[primary_name][0].save(png_buf, format="PNG")
            pdf_bytes = generate_studio_pdf(
                original_img=latest["original"],
                masked_preview_img=latest["masked_preview"],
                outputs=outs,
                mask_coverage_pct=latest["mask_pct"],
                source_name=latest["source_name"],
            )

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    f"Download PNG ({primary_name})",
                    data=png_buf.getvalue(),
                    file_name=f"cleaned_{latest['source_name'].rsplit('.', 1)[0]}.png",
                    mime="image/png",
                    use_container_width=True,
                )
            with d2:
                st.download_button(
                    "Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"Inpaint_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
