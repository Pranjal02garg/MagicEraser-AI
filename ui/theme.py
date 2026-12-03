"""Shared UI helpers for Magic Eraser."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Optional

import plotly.graph_objects as go
import streamlit as st

CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"

_IMG_FULL_KWARG = (
    {"use_container_width": True}
    if "use_container_width" in inspect.signature(st.image).parameters
    else {"use_column_width": True}
)


def st_image_full(image: Any, caption: Optional[str] = None) -> None:
    st.image(image, caption=caption, **_IMG_FULL_KWARG)


def inject_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_metric(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, title: str = "", height: int = 350) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e2e8f0", size=14), x=0, y=0.97) if title else None,
        paper_bgcolor="#111827",
        plot_bgcolor="#0b1120",
        font=dict(color="#cbd5e1", family="-apple-system, sans-serif"),
        height=height,
        margin=dict(l=45, r=20, t=46 if title else 24, b=68),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
    )
    return fig
