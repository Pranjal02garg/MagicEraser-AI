# 3. Quantitative Benchmark Results & Analysis

All metrics below are genuine measurements produced by `training/evaluate.py` on **50 held-out `Imagenette2-160` test images** resized to `256 × 256` across three deterministic irregular mask tiers (`150` mask evaluations per method).

---

## Summary Table (`results/benchmark_metrics.json`)

| Method | Small (5–10%) PSNR / SSIM | Medium (10–25%) PSNR / SSIM | Large (25–40%) PSNR / SSIM | Overall PSNR (dB) ↑ | Overall SSIM ↑ | Overall MAE ↓ | Avg Latency (ms) |
|---|---|---|---|---|---|---|---|
| **OpenCV Telea** | 26.21 / 0.9299 | 23.47 / 0.8850 | 20.82 / 0.8248 | 23.50 | 0.8799 | 0.0240 | **10.67 ms** |
| **OpenCV Navier-Stokes** | 26.16 / 0.9314 | 23.41 / 0.8868 | 20.88 / 0.8278 | 23.49 | 0.8820 | 0.0235 | 13.72 ms |
| **Big-LaMa (FFC)** | **28.98 / 0.9462** | **25.98 / 0.9076** | **23.41 / 0.8582** | **26.12** | **0.9040** | **0.0169** | 501.59 ms |

---

## Key Takeaways for Analysis

1. **Consistent Quality Lead Across Every Mask Tier:**
   - **Small masks (5–10%):** Big-LaMa improves PSNR by **+2.77 dB** over Telea (`28.98` vs `26.21 dB`).
   - **Medium masks (10–25%):** Big-LaMa improves PSNR by **+2.51 dB** (`25.98` vs `23.47 dB`).
   - **Large masks (25–40%):** Big-LaMa improves PSNR by **+2.59 dB** over Telea (`23.41` vs `20.82 dB`) and improves SSIM from `0.8248` to `0.8582`.
   - Notice that **Big-LaMa on Large (25–40%) masks (`23.41 dB`) nearly matches OpenCV Telea on Medium (10–25%) masks (`23.47 dB`)**.
2. **Error Reduction (MAE):**
   - Overall pixel error drops from `0.0240` (Telea) and `0.0235` (Navier-Stokes) down to `0.0169` (Big-LaMa) — roughly a **28–30% reduction in absolute reconstruction error**.
3. **Speed vs. Quality Trade-Off:**
   - Classical OpenCV methods run in `10–14 ms` on CPU because they only diffuse local boundary pixels.
   - Big-LaMa takes `~502 ms` on CPU (`256×256`) due to deep residual FFC + FFT spectral layers, which is still interactive (~0.5s) while delivering dramatically cleaner structure and texture.
4. **Why Evaluation Uses Synthetic Masks on Real Test Photos:**
   - When erasing a real foreground object from an arbitrary user photo, no "ground truth background behind the object" exists. Evaluating on held-out natural photos with synthetic irregular masks (`training/masks.py`) provides exact ground truth for reproducible PSNR, SSIM, and MAE comparison.
