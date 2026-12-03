"""ReportLab PDF generators for MagicEraser AI session runs and benchmark reports."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Dict

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _pil_to_rl(pil_img: Image.Image, max_w: float, max_h: float) -> RLImage:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    w, h = pil_img.size
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    return RLImage(buf, width=w * scale, height=h * scale)


def generate_studio_pdf(
    original_img: Image.Image,
    masked_preview_img: Image.Image,
    outputs: Dict[str, tuple[Image.Image, float]],
    mask_coverage_pct: float,
    source_name: str,
) -> bytes:
    """Create a PDF report for an interactive object removal session."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=0.55 * inch, leftMargin=0.55 * inch, topMargin=0.55 * inch, bottomMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("METitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=4)
    sub_st = ParagraphStyle("MESub", parent=styles["Normal"], fontSize=10, textColor=colors.HexColor("#1d4ed8"), spaceAfter=10)
    sec_st = ParagraphStyle("MESec", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0f172a"), spaceBefore=10, spaceAfter=6)
    body_st = ParagraphStyle("MEBody", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#1e293b"))

    elements = [
        Paragraph("MAGIC ERASER — OBJECT REMOVAL REPORT", title_st),
        Paragraph("Image Inpainting & Baseline Comparison", sub_st),
    ]

    meta_rows = [
        ["Field", "Value"],
        ["Input Image", source_name],
        ["Image Resolution", f"{original_img.size[0]} x {original_img.size[1]} px"],
        ["Erased Mask Coverage", f"{mask_coverage_pct:.2f}% of pixels"],
        ["Timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    ]
    t = Table(meta_rows, colWidths=[2.2 * inch, 4.7 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Input & Mask Overlay", sec_st))
    inp_table = Table(
        [
            [_pil_to_rl(original_img, 3.1 * inch, 2.3 * inch), _pil_to_rl(masked_preview_img, 3.1 * inch, 2.3 * inch)],
            [Paragraph("Original Image", body_st), Paragraph("Target Erasure Mask", body_st)],
        ],
        colWidths=[3.45 * inch, 3.45 * inch],
    )
    inp_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")), ("PADDING", (0, 0), (-1, -1), 5)]))
    elements.append(inp_table)
    elements.append(Spacer(1, 8))

    elements.append(Paragraph("Inpainting Results & Inference Latency", sec_st))
    out_imgs, out_caps = [], []
    for name, (out_pil, lat_ms) in outputs.items():
        out_imgs.append(_pil_to_rl(out_pil, 2.15 * inch, 2.0 * inch))
        out_caps.append(Paragraph(f"<b>{name}</b> ({lat_ms:.1f} ms)", body_st))

    col_w = 6.9 * inch / max(len(out_imgs), 1)
    out_table = Table([out_imgs, out_caps], colWidths=[col_w] * len(out_imgs))
    out_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")), ("PADDING", (0, 0), (-1, -1), 5)]))
    elements.append(out_table)

    doc.build(elements)
    return buf.getvalue()


def generate_benchmark_pdf(bench: Dict[str, Any]) -> bytes:
    """Create a PDF report summarizing held-out PSNR/SSIM/MAE benchmarks."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=0.55 * inch, leftMargin=0.55 * inch, topMargin=0.55 * inch, bottomMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("MBTitle", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#0f172a"), spaceAfter=4)
    sub_st = ParagraphStyle("MBSub", parent=styles["Normal"], fontSize=10, textColor=colors.HexColor("#1d4ed8"), spaceAfter=10)
    sec_st = ParagraphStyle("MBSec", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0f172a"), spaceBefore=10, spaceAfter=6)

    elements = [
        Paragraph("MAGIC ERASER — HELD-OUT BENCHMARK REPORT", title_st),
        Paragraph(
            f"Test Set Size: {bench.get('test_image_count', 'N/A')} images | Resolution: {bench.get('image_size', 160)}x{bench.get('image_size', 160)} | Device: {bench.get('device', 'N/A')}",
            sub_st,
        ),
    ]

    overall = bench.get("overall", {})
    if overall:
        elements.append(Paragraph("Overall Held-Out Test Performance (Averaged Across All Mask Tiers)", sec_st))
        rows = [["Method", "PSNR (dB) ↑", "SSIM ↑", "MAE ↓", "Latency (ms)"]]
        for method, vals in overall.items():
            rows.append([
                method,
                f"{vals.get('psnr_db', 0):.2f}",
                f"{vals.get('ssim', 0):.4f}",
                f"{vals.get('mae', 0):.4f}",
                f"{vals.get('latency_ms', 0):.2f}",
            ])
        t = Table(rows, colWidths=[2.3 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(t)

    by_tier = bench.get("by_mask_tier", {})
    for tier_name, methods in by_tier.items():
        elements.append(Paragraph(f"Mask Coverage Tier: {tier_name}", sec_st))
        rows = [["Method", "PSNR (dB) ↑", "SSIM ↑", "MAE ↓", "Latency (ms)"]]
        for method, vals in methods.items():
            rows.append([
                method,
                f"{vals.get('psnr_db', 0):.2f}",
                f"{vals.get('ssim', 0):.4f}",
                f"{vals.get('mae', 0):.4f}",
                f"{vals.get('latency_ms', 0):.2f}",
            ])
        t = Table(rows, colWidths=[2.3 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(t)

    doc.build(elements)
    return buf.getvalue()
