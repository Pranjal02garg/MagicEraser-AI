# 2. Computer Vision Theory & Mathematical Foundations

## 1. Problem Formulation: Free-Form Image Inpainting
Given an input RGB image $I \in [0, 1]^{H \times W \times 3}$ and a binary erasure mask $M \in \{0, 1\}^{H \times W}$ (where $M_{y,x} = 1$ marks pixels to remove and $M_{y,x} = 0$ marks valid context), the goal is to synthesize a plausible completion $\hat{I}$ such that the composited output:

$$I_{\text{out}} = I \odot (1 - M) + \hat{I} \odot M$$

is visually seamless, structurally consistent with surrounding edges, and faithful in texture and lighting.

---

## 2. Classical Baselines (OpenCV)

### A. Telea Method (`cv2.INPAINT_TELEA`, 2004)
- Uses the **Fast Marching Method (FMM)** to fill the hole inward starting from the boundary $\partial \Omega$.
- Each unknown pixel $p$ is estimated as a normalized weighted sum of known pixels inside a neighborhood $B_\varepsilon(p)$, weighted by:
  1. **Geometric distance** (closer pixels get higher weight),
  2. **Level-set distance** (pixels closer to the contour normal),
  3. **Directional gradient** $\nabla I(q)$ (propagating color along local edges).
- **Strength:** Very fast ($\approx 5\text{–}16\text{ ms}$) and clean on thin scratches or narrow text.
- **Limitation:** Purely local averaging; on large holes ($>15\%$ area), it produces smooth, smeared color gradients with no repeating texture.

### B. Navier-Stokes Method (`cv2.INPAINT_NS`, Bertalmío et al., 2001)
- Formulates image inpainting as a **2D incompressible fluid-dynamics PDE**, interpreting image intensity $I$ as the stream function and smoothness $\Delta I$ as vorticity transported along **isophotes** ($\nabla^\perp I$, lines of equal intensity):

$$\frac{\partial I}{\partial t} = \nabla^\perp I \cdot \nabla(\Delta I)$$

- **Strength:** Connects broken straight lines and contours slightly better than Telea.
- **Limitation:** Still lacks global context or semantic awareness; blurs textured regions (grass, bricks, water, faces) over large masks.

---

## 3. Deep Learning Engine: Big-LaMa (Fast Fourier Convolutions)
*Reference: Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions", WACV 2022.*

### Why Standard CNNs Struggle on Large Holes
A standard $3\times 3$ convolution only sees a tiny $3\times 3$ local window. Inside a large erased object (e.g., $100\times 100$ pixels), early CNN layers sit entirely inside the empty hole and see zero valid background context.

### How Fast Fourier Convolution (FFC) Solves This
Each **FFC ResNet Block** splits input feature channels into two parallel branches:
1. **Local Branch:** Standard $3\times 3$ spatial convolutions that capture fine local edges and textures.
2. **Global Spectral Branch:** Applies a **2D Real Fast Fourier Transform (rFFT2)** to move features into the frequency domain, applies a learnable $1\times 1$ convolution across frequency bins, and transforms back via **Inverse rFFT2**:

$$X_{\text{freq}} = \mathcal{F}(X_{\text{global}}), \quad \hat{X}_{\text{freq}} = \text{Conv}_{1\times 1}(X_{\text{freq}}), \quad Y_{\text{global}} = \mathcal{F}^{-1}(\hat{X}_{\text{freq}})$$

Because every single frequency bin in a 2D Fourier transform depends on **all spatial coordinates** $(x, y)$, a single FFC block immediately grants an **image-wide global receptive field** from the very first layer. Repeating structures (fences, windows, bricks, water ripples) are naturally synthesized across large masks.

### Training Losses Behind Big-LaMa
- **High Receptive Field Perceptual Loss:** Compares deep feature activations between $\hat{I}$ and ground truth $I$ using a dilated ResNet backbone (prevents blurry pixel-averaging).
- **Adversarial Loss (PatchGAN):** Encourages realistic high-frequency textures inside the hole.
- **Feature Matching Loss & $R_1$ Gradient Penalty:** Stabilizes training.

---

## 4. Object Auto-Masking: Mask R-CNN (`ResNet50-FPN`)
*Reference: He et al., ICCV 2017.*
- **Backbone + FPN:** Extracts multi-scale feature pyramids from the image.
- **Region Proposal Network (RPN):** Proposes candidate object bounding boxes.
- **RoIAlign:** Extracts fixed-size spatial features without quantization loss.
- **Three Parallel Heads:** Predicts class label (80 COCO classes), bounding-box offset, and a pixel-wise binary mask for each detected instance (`person #1`, `car #2`, etc.).
- **Morphological Dilation (`cv2.dilate`):** Expands the predicted mask by a configurable number of pixels (default `8 px`) to cover anti-aliased fringes and contact shadows around the object, preventing edge halos during inpainting.

---

## 5. Evaluation Metrics (`training/metrics_utils.py`)
1. **MAE (Mean Absolute Error / L1):**
   $$\text{MAE} = \frac{1}{N} \sum |I - \hat{I}| \quad (\text{lower is better})$$
2. **PSNR (Peak Signal-to-Noise Ratio, in dB):**
   $$\text{PSNR} = 10 \log_{10}\left(\frac{1.0^2}{\text{MSE}(I, \hat{I})}\right) \quad (\text{higher is better})$$
3. **SSIM (Structural Similarity Index, Wang et al., 2004):**
   Computed per RGB channel using an $11\times 11$ Gaussian window ($\sigma = 1.5$):
   $$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)} \quad (\text{closer to } 1.0 \text{ is better})$$
