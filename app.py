"""Magic Eraser — Object Removal & Image Inpainting."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st
import yaml

from inference.inpainter import LaMaInpainter
from ui import page_benchmark, page_method, page_studio
from ui.theme import inject_css

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Magic Eraser — Image Inpainting",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = ["Studio", "Benchmark", "Pipeline"]


@st.cache_resource(show_spinner=False)
def load_inpainter(ckpt_path_str: str) -> Optional[LaMaInpainter]:
    p = Path(ckpt_path_str)
    if not p.exists():
        return None
    return LaMaInpainter(p)


def main() -> None:
    inject_css()
    cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    inpainter = load_inpainter(str(PROJECT_ROOT / cfg["model"]["checkpoint_path"]))

    with st.sidebar:
        st.title("Magic Eraser")
        st.caption("Object Removal & Inpainting")
        active_page = st.radio("View", PAGES, key="magic_nav_radio", label_visibility="collapsed")
        st.divider()
        st.caption(
            f"Model: `{'Big-LaMa loaded' if inpainter else 'Missing'}`\n\n"
            f"Device: `{inpainter.device if inpainter else 'cpu'}`"
        )

    st.header(active_page)

    if active_page == "Studio":
        page_studio.render(inpainter)
    elif active_page == "Benchmark":
        page_benchmark.render(cfg)
    elif active_page == "Pipeline":
        page_method.render(inpainter, cfg)


if __name__ == "__main__":
    main()
