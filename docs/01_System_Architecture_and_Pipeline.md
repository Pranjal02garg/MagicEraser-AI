# 1. System Architecture & Codebase Walkthrough

This document explains how every module in `MagicEraser-AI` works together from user input to output image and PDF report.

---

## High-Level Data Flow

```text
Input Image (JPG / PNG / Test Sample)
        │
        ├──► [Option A] HTML5 Brush Canvas (components/brush_canvas/)
        │         └──► User paints stroke → PNG Data URL → Binary Mask [H, W] {0, 255}
        │
        └──► [Option B] Mask R-CNN Auto-Masker (inference/auto_mask.py)
                  └──► Detects COCO instances → Select object(s) → cv2.dilate → Binary Mask [H, W]
                                                                          │
        ┌─────────────────────────────────────────────────────────────────┘
        ▼
Inpainting Engine (Selected in ui/page_studio.py)
  ├── Big-LaMa (inference/inpainter.py)      → Global spectral FFC reconstruction
  ├── OpenCV Telea (inference/baselines.py)  → Fast Marching boundary diffusion
  └── OpenCV Navier-Stokes (baselines.py)    → Isophote PDE propagation
        │
        ▼
Feathered Compositing (inference/inpainter.py)
  └──► Unmasked pixels kept 100% original; masked pixels blended with Gaussian feathering
        │
        ▼
Outputs: Cleaned PNG + Latency (ms) + ReportLab PDF (inference/report_generator.py)
```

---

## File-by-File Guide

| File | Responsibility | Key Functions / Classes |
|---|---|---|
| `app.py` | Entry point, sidebar navigation (`Studio`, `Benchmark`, `Pipeline`), model caching (`@st.cache_resource`). | `load_inpainter()`, `main()` |
| `config.yaml` | Central paths for `checkpoints/big-lama.pt`, `results/benchmark_metrics.json`, and dataset splits. | — |
| `components/brush_canvas/` | Zero-dependency HTML5 `<canvas>` Streamlit component (`index.html` + `__init__.py`). Captures pointer strokes, supports Undo/Clear, and sends a white-on-black mask PNG back to Python via `postMessage`. | `render_brush_canvas()`, `decode_mask_data_url()` |
| `inference/auto_mask.py` | Runs pretrained `maskrcnn_resnet50_fpn` on CPU/CUDA to segment individual COCO objects (`person #1`, `car #2`, etc.) and dilates masks to remove edge shadows. | `ObjectAutoMasker`, `combine_and_dilate_masks()` |
| `inference/inpainter.py` | Loads TorchScript `big-lama.pt`, resizes working canvas to a multiple of `8` (up to `512 px`), runs forward pass, upsamples back to original resolution, and composites with `cv2.GaussianBlur` feathering. | `LaMaInpainter.inpaint()` |
| `inference/baselines.py` | Wraps OpenCV's `cv2.inpaint(..., cv2.INPAINT_TELEA)` and `cv2.INPAINT_NS` and measures wall-clock latency (`time.perf_counter()`). | `inpaint_opencv()` |
| `inference/report_generator.py` | Generates downloadable PDF reports for both single-image Studio runs and the held-out Benchmark table. | `generate_studio_pdf()`, `generate_benchmark_pdf()` |
| `training/masks.py` | Generates deterministic irregular free-form brush/ellipse masks across configurable area ratio ranges (`5–10%`, `10–25%`, `25–40%`). | `generate_irregular_mask()` |
| `training/metrics_utils.py` | Pure NumPy + OpenCV implementations of **PSNR** and **SSIM** (Wang et al. 2004, 11×11 Gaussian window, $\sigma = 1.5$). | `compute_psnr()`, `compute_ssim()` |
| `training/evaluate.py` | Evaluates Telea, Navier-Stokes, and Big-LaMa on 50 held-out `Imagenette2-160` test images across 3 mask tiers and writes `results/benchmark_metrics.json` + `results/eval_samples/`. | `main()` |

---

## Key Engineering Details Inside `LaMaInpainter` (`inference/inpainter.py`)

1. **Divisibility by 8:** Downsampling/upsampling inside Big-LaMa's encoder-decoder requires input height $H$ and width $W$ to be multiples of $8$. `LaMaInpainter.inpaint()` scales the longest edge to at most `max_dim = 512` and rounds `work_w` and `work_h` to the nearest multiple of `8`.
2. **Nearest-Neighbor Mask Resize:** The binary mask is resized using `Image.NEAREST` (never bilinear) and re-thresholded at `> 0.5` so no fractional gray edges bleed into the model mask.
3. **Output Scale Normalization:** Handles `[0, 1]` vs `[0, 255]` tensor outputs safely before converting to `uint8`.
4. **Lossless Background Preservation:** Instead of returning the resized `512 px` model output directly, only pixels inside the Gaussian-feathered mask are blended onto the **full-resolution original `rgb_uint8`**, keeping unmasked regions crisp and untouched.
