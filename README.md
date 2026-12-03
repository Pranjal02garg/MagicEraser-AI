# Magic Eraser — Object Removal & Image Inpainting

Computer Vision application for object removal and image inpainting comparing **Big-LaMa (Fast Fourier Convolutions)** against classical OpenCV baselines (**Telea** and **Navier-Stokes**), with interactive HTML5 brush masking and optional **Mask R-CNN** object auto-detection.

## Views
- **Studio:** Upload an image or choose a held-out sample, paint a mask or auto-detect COCO objects via Mask R-CNN, compare Big-LaMa / Telea / Navier-Stokes side-by-side, and export PNG or PDF reports.
- **Benchmark:** Held-out evaluation on 50 `Imagenette2-160` test images (`256×256`) across Small (`5–10%`), Medium (`10–25%`), and Large (`25–40%`) masks measuring PSNR, SSIM, MAE, and latency.
- **Pipeline:** Concise technical breakdown of masking, inpainting, and compositing stages.

## Study Material (`docs/`)
- [01 — System Architecture & Pipeline Walkthrough](docs/01_System_Architecture_and_Pipeline.md)
- [02 — Computer Vision Theory & Math](docs/02_Computer_Vision_Theory_and_Math.md)
- [03 — Quantitative Benchmark Results & Analysis](docs/03_Benchmark_Results_Analysis.md)
- [04 — Viva Questions & Presentation Script](docs/04_Viva_Questions_and_Presentation_Script.md)

## Setup & Run
```bash
pip install -r requirements.txt
python scripts/download_weights.py   # downloads checkpoints/big-lama.pt (196 MB)
python training/prepare_data.py      # optional: downloads Imagenette2-160 test samples
python training/evaluate.py          # optional: re-runs held-out benchmark
streamlit run app.py
```
