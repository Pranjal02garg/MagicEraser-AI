"""Benchmark View: Held-out PSNR, SSIM, MAE across mask sizes + PDF export."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from inference.report_generator import generate_benchmark_pdf
from ui.theme import render_metric, st_image_full, style_plotly

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def render(cfg: dict) -> None:
    bench_path = PROJECT_ROOT / cfg["results"]["benchmark_path"]
    if not bench_path.exists():
        st.info("Benchmark file not found. Run `python training/evaluate.py` to generate results.")
        return

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    overall = bench.get("overall", {})
    by_tier = bench.get("by_mask_tier", {})

    lama = overall.get("Big-LaMa (FFC)", {})
    telea = overall.get("OpenCV Telea", {})
    ns = overall.get("OpenCV Navier-Stokes", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric("Test Images", str(bench.get("test_image_count", 0)), f"{bench.get('image_size', 256)}×{bench.get('image_size', 256)} px")
    with c2:
        render_metric("Big-LaMa PSNR", f"{lama.get('psnr_db', 0):.2f} dB", f"Telea: {telea.get('psnr_db', 0):.2f} dB")
    with c3:
        render_metric("Big-LaMa SSIM", f"{lama.get('ssim', 0):.4f}", f"NS: {ns.get('ssim', 0):.4f}")
    with c4:
        render_metric("Big-LaMa MAE", f"{lama.get('mae', 0):.4f}", f"Telea: {telea.get('mae', 0):.4f}")

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Held-Out Test Metrics</div>', unsafe_allow_html=True)

    rows = [
        {
            "Method": method,
            "PSNR (dB)": round(vals["psnr_db"], 3),
            "SSIM": round(vals["ssim"], 4),
            "MAE": round(vals["mae"], 5),
            "Latency (ms)": round(vals["latency_ms"], 2),
        }
        for method, vals in overall.items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.download_button(
        "Download Benchmark PDF",
        data=generate_benchmark_pdf(bench),
        file_name=f"MagicEraser_Benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
    )

    tiers = list(by_tier.keys())
    methods = ["OpenCV Telea", "OpenCV Navier-Stokes", "Big-LaMa (FFC)"]
    colors = {"OpenCV Telea": "#64748b", "OpenCV Navier-Stokes": "#f59e0b", "Big-LaMa (FFC)": "#38bdf8"}

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_psnr = go.Figure()
        for m in methods:
            fig_psnr.add_trace(go.Bar(
                name=m,
                x=tiers,
                y=[by_tier[t][m]["psnr_db"] for t in tiers],
                marker_color=colors[m],
                text=[f"{by_tier[t][m]['psnr_db']:.1f}" for t in tiers],
                textposition="auto",
            ))
        fig_psnr.update_layout(barmode="group", yaxis_title="PSNR (dB)")
        st.plotly_chart(style_plotly(fig_psnr, title="PSNR by Mask Coverage"), use_container_width=True)

    with ch2:
        fig_ssim = go.Figure()
        for m in methods:
            fig_ssim.add_trace(go.Bar(
                name=m,
                x=tiers,
                y=[by_tier[t][m]["ssim"] for t in tiers],
                marker_color=colors[m],
                text=[f"{by_tier[t][m]['ssim']:.3f}" for t in tiers],
                textposition="auto",
            ))
        fig_ssim.update_layout(barmode="group", yaxis_title="SSIM", yaxis_range=[0.6, 1.0])
        st.plotly_chart(style_plotly(fig_ssim, title="SSIM by Mask Coverage"), use_container_width=True)

    samples_dir = PROJECT_ROOT / cfg["results"]["samples_dir"]
    vis_records = bench.get("visual_samples", [])
    if vis_records and samples_dir.exists():
        st.markdown('<div class="section-heading">Held-Out Test Samples</div>', unsafe_allow_html=True)
        for rec in vis_records:
            stem = rec["stem"]
            st.caption(f"{rec['tier']} — {rec['mask_coverage_pct']}% masked")
            cols = st.columns(5)
            for col, suffix, cap in (
                (cols[0], "gt", "Ground Truth"),
                (cols[1], "masked", "Masked"),
                (cols[2], "telea", "Telea"),
                (cols[3], "ns", "Navier-Stokes"),
                (cols[4], "lama", "Big-LaMa"),
            ):
                p = samples_dir / f"{stem}_{suffix}.png"
                if p.exists():
                    with col:
                        st_image_full(str(p), caption=cap)
