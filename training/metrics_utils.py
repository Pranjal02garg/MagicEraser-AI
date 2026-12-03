"""Pure NumPy/OpenCV implementations of PSNR and SSIM (Wang et al. 2004)."""

from __future__ import annotations

import cv2
import numpy as np


def compute_psnr(target: np.ndarray, pred: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two float arrays."""
    mse = float(np.mean((target.astype(np.float64) - pred.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((data_range ** 2) / mse))


def compute_ssim(target: np.ndarray, pred: np.ndarray, data_range: float = 1.0) -> float:
    """Compute mean Structural Similarity Index (SSIM) over RGB channels (11x11 Gaussian, sigma=1.5)."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    t = target.astype(np.float64)
    p = pred.astype(np.float64)
    if t.ndim == 2:
        t = t[..., None]
        p = p[..., None]

    ssim_channels = []
    for ch in range(t.shape[2]):
        img1 = t[:, :, ch]
        img2 = p[:, :, ch]
        mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        ssim_channels.append(float(np.mean(ssim_map)))

    return float(np.mean(ssim_channels))
