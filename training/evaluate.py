"""Evaluate OpenCV Telea, OpenCV Navier-Stokes, and Big-LaMa (FFC) on held-out test split."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.baselines import inpaint_opencv
from inference.inpainter import LaMaInpainter
from training.masks import generate_irregular_mask
from training.metrics_utils import compute_psnr, compute_ssim

MASK_TIERS = {
    "Small (5-10%)": (0.05, 0.10),
    "Medium (10-25%)": (0.10, 0.25),
    "Large (25-40%)": (0.25, 0.40),
}


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    img_size = 256
    seed = int(cfg["data"]["seed"])
    splits_dir = PROJECT_ROOT / cfg["data"]["splits_dir"]
    ckpt_path = PROJECT_ROOT / cfg["model"]["checkpoint_path"]
    bench_path = PROJECT_ROOT / cfg["results"]["benchmark_path"]
    samples_dir = PROJECT_ROOT / cfg["results"]["samples_dir"]
    samples_dir.mkdir(parents=True, exist_ok=True)
    bench_path.parent.mkdir(parents=True, exist_ok=True)

    test_paths = [PROJECT_ROOT / p for p in json.loads((splits_dir / "test.json").read_text(encoding="utf-8"))]
    # Evaluate 50 held-out test images per tier (150 total evaluations across Small/Medium/Large masks)
    eval_paths = test_paths[:50]
    inpainter = LaMaInpainter(ckpt_path)

    tf = transforms.Resize((img_size, img_size))
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    sample_records: List[dict] = []

    methods = ("OpenCV Telea", "OpenCV Navier-Stokes", "Big-LaMa (FFC)")

    for tier_name, ratio_range in MASK_TIERS.items():
        tier_stats: Dict[str, Dict[str, List[float]]] = {
            m: {"psnr": [], "ssim": [], "mae": [], "latency_ms": []}
            for m in methods
        }

        for idx, img_path in enumerate(eval_paths):
            with Image.open(img_path) as im:
                rgb_pil = tf(im.convert("RGB"))
            gt_uint8 = np.array(rgb_pil, dtype=np.uint8)
            gt_float = gt_uint8.astype(np.float32) / 255.0

            rng = random.Random(seed + idx + hash(tier_name) % 1000)
            mask_f = generate_irregular_mask(img_size, img_size, target_ratio_range=ratio_range, rng=rng)
            mask_u8 = (mask_f * 255).astype(np.uint8)

            telea_out, telea_ms = inpaint_opencv(gt_uint8, mask_u8, method="telea", radius=5)
            ns_out, ns_ms = inpaint_opencv(gt_uint8, mask_u8, method="ns", radius=5)
            lama_out, lama_ms = inpainter.inpaint(gt_uint8, mask_u8, max_dim=img_size, feather_px=1)

            for method_name, out_u8, lat_ms in (
                ("OpenCV Telea", telea_out, telea_ms),
                ("OpenCV Navier-Stokes", ns_out, ns_ms),
                ("Big-LaMa (FFC)", lama_out, lama_ms),
            ):
                out_f = out_u8.astype(np.float32) / 255.0
                psnr = compute_psnr(gt_float, out_f, data_range=1.0)
                ssim = compute_ssim(gt_float, out_f, data_range=1.0)
                mae = float(np.mean(np.abs(gt_float - out_f)))
                tier_stats[method_name]["psnr"].append(psnr)
                tier_stats[method_name]["ssim"].append(ssim)
                tier_stats[method_name]["mae"].append(mae)
                tier_stats[method_name]["latency_ms"].append(lat_ms)

            if idx < 2:
                stem = f"{tier_name.split()[0].lower()}_{idx}"
                masked_vis = gt_uint8.copy()
                masked_vis[mask_u8 > 127] = [235, 64, 52]
                Image.fromarray(gt_uint8).save(samples_dir / f"{stem}_gt.png")
                Image.fromarray(masked_vis).save(samples_dir / f"{stem}_masked.png")
                Image.fromarray(telea_out).save(samples_dir / f"{stem}_telea.png")
                Image.fromarray(ns_out).save(samples_dir / f"{stem}_ns.png")
                Image.fromarray(lama_out).save(samples_dir / f"{stem}_lama.png")
                sample_records.append(
                    {
                        "tier": tier_name,
                        "stem": stem,
                        "mask_coverage_pct": round(float(mask_f.mean() * 100.0), 2),
                    }
                )

        results[tier_name] = {
            method_name: {
                "psnr_db": round(float(np.mean(vals["psnr"])), 3),
                "ssim": round(float(np.mean(vals["ssim"])), 4),
                "mae": round(float(np.mean(vals["mae"])), 5),
                "latency_ms": round(float(np.mean(vals["latency_ms"])), 2),
            }
            for method_name, vals in tier_stats.items()
        }
        print(f"Completed tier {tier_name}:", results[tier_name])

    overall = {}
    for method_name in methods:
        overall[method_name] = {
            metric: round(float(np.mean([results[t][method_name][metric] for t in MASK_TIERS])), 4)
            for metric in ("psnr_db", "ssim", "mae", "latency_ms")
        }

    payload = {
        "test_image_count": len(eval_paths),
        "image_size": img_size,
        "device": str(inpainter.device),
        "overall": overall,
        "by_mask_tier": results,
        "visual_samples": sample_records,
    }
    bench_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nOverall Held-Out Test Benchmark:")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
