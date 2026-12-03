# 4. Viva / Presentation Guide & Anticipated Questions

## 3-Minute Live Demo Flow
1. **0:00–0:30 — Problem Statement:** Explain object removal as free-form image inpainting: given an image $I$ and binary mask $M$, synthesize missing pixels coherently without altering unmasked regions.
2. **0:30–1:30 — Live Studio Demo (`Studio` tab):**
   - Pick a **Test Sample** (or upload an image).
   - First show **Object Auto-Mask (Mask R-CNN)** → click **Detect Objects**, check an object (e.g. `person #1`), and show how dilation covers boundary shadows.
   - Paint an extra stroke on the HTML5 brush canvas, select **Compare All (LaMa vs Telea vs Navier-Stokes)**, and click **Erase Masked Region**.
   - Point out how Telea/Navier-Stokes smudge boundary colors while Big-LaMa reconstructs coherent background texture, and export the **PDF Report**.
3. **1:30–2:30 — Quantitative Proof (`Benchmark` tab):**
   - Show the 50-image held-out test metrics (`26.12 dB` PSNR / `0.9040` SSIM for Big-LaMa vs `23.50 dB` / `0.8799` for Telea).
   - Highlight the grouped bar charts showing performance across Small (`5–10%`), Medium (`10–25%`), and Large (`25–40%`) masks, plus the visual comparison grid.
4. **2:30–3:00 — Architecture & Limitations (`Pipeline` tab):**
   - Briefly summarize Fast Fourier Convolutions (global spectral receptive field) and feathered compositing.

---

## Likely Viva Questions & Concise Answers

1. **Q: What is image inpainting, and how is it different from image denoising or super-resolution?**
   - **A:** Denoising and super-resolution have corrupted signal everywhere in the image, whereas inpainting has **zero signal** inside the masked region ($M=1$) and must hallucinate missing structure and texture purely from surrounding context ($M=0$).

2. **Q: Why do OpenCV Telea and Navier-Stokes fail when the erased object is large?**
   - **A:** Both are classical PDE/fast-marching algorithms that only diffuse pixel intensities and gradients from the immediate mask boundary inward. They have no global receptive field or learned texture priors, causing visible blurring and color streaking on large holes.

3. **Q: Why does Big-LaMa use Fast Fourier Convolutions (FFCs) instead of ordinary convolutions?**
   - **A:** Standard $3\times 3$ convolutions only look at local neighbors, so early layers inside a large mask see no valid pixels. FFC transforms half the channels via 2D FFT into the spectral domain where a $1\times 1$ convolution mixes information across the **entire image** immediately.

4. **Q: Why do you use Mask R-CNN instead of a simple bounding box or YOLO?**
   - **A:** A bounding box masks a huge rectangular background area around a diagonal or irregular object (e.g., a person or bicycle), forcing the inpainter to hallucinate much more than necessary. Mask R-CNN outputs a tight **pixel-level instance mask**, minimizing the hole size.

5. **Q: Why do you dilate the Mask R-CNN mask and feather the final blend?**
   - **A:** Mask R-CNN boundaries often leave a 2–5 px halo or contact shadow around the object; `cv2.dilate` ensures those foreground fringes are inside the mask so they aren't copied into the background. Gaussian edge feathering (`cv2.GaussianBlur`) smoothly blends the seam while keeping all unmasked pixels 100% original.

6. **Q: Why do you resize working dimensions to a multiple of 8 (`% 8 == 0`)?**
   - **A:** The Big-LaMa encoder downsamples spatial resolution by $2\times$ across 3 stages ($2^3 = 8$). Input dimensions not divisible by 8 would cause shape mismatches during decoder skip-connection concatenation.

7. **Q: Why did you resize the mask with `Image.NEAREST` instead of `BILINEAR`/`BICUBIC`?**
   - **A:** Bilinear/bicubic interpolation blurs binary $\{0, 255\}$ mask edges into intermediate values, whereas nearest-neighbor keeps crisp binary hole boundaries before thresholding.

8. **Q: How can you measure PSNR and SSIM if an erased object has no ground-truth background?**
   - **A:** For user-uploaded object removal, evaluation is qualitative. For quantitative evaluation (`training/evaluate.py`), we use 50 held-out natural images from `Imagenette2-160` and apply synthetic irregular masks (`training/masks.py`) so the original unmasked photo acts as exact ground truth.

9. **Q: Why report both PSNR and SSIM instead of PSNR alone?**
   - **A:** PSNR is purely pixel-wise MSE on a log scale and can favor overly smooth/blurry predictions. SSIM measures local luminance, contrast, and structural correlation, better reflecting perceptual sharpness.

10. **Q: Why is Big-LaMa slower (`~502 ms`) than OpenCV Telea (`~11 ms`), and when would you still use Telea?**
    - **A:** Big-LaMa runs a deep multi-layer FFC neural network with 2D FFT operations, whereas Telea is a lightweight C++ fast-marching loop. For tiny 1–2% wire/scratch removal on low-power devices, Telea is instantaneous; for medium/large objects, Big-LaMa is vastly superior in visual quality.

11. **Q: What happens if Mask R-CNN misses an object (e.g., a logo or shadow not in COCO's 80 classes)?**
    - **A:** That is why the Studio combines **both** Mask R-CNN auto-masking and the **custom HTML5 free-form brush canvas**—you can paint over anything manually or refine an auto-detected mask with extra strokes.

12. **Q: What are the limitations and future improvements of this system?**
    - **A:** (1) Big-LaMa works best on textured/structural backgrounds; if an object completely occludes a complex unseen foreground (e.g., a person's face), diffusion-based inpainting (Stable Diffusion / ControlNet) is needed. (2) Running Big-LaMa on CUDA GPU instead of CPU cuts latency from `~500 ms` down to `<40 ms`.
