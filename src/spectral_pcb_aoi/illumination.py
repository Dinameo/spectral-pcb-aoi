"""Classical local illumination normalization for PCB AOI (0% AI/ML)."""

from __future__ import annotations

import cv2
import numpy as np


def normalize_local_mean_std(
    template: np.ndarray,
    test_aligned: np.ndarray,
    valid_mask: np.ndarray | None = None,
    sigma: float = 21.0,
    eps: float = 10.0,
    auto_binary_guard: bool = True,
) -> np.ndarray:
    """Match local mean and standard deviation of ``test_aligned`` to ``template``.

    Implements:
        I_hat = ((I_test - mu_test) / (sigma_test + eps)) * sigma_temp + mu_temp
    with an optional near-binary guard (e.g. DeepPCB) that switches to global affine
    matching when >85% of pixels lie near extreme values (<20 or >235).
    """
    temp_f = template.astype(np.float32)
    test_f = test_aligned.astype(np.float32)

    if valid_mask is not None and np.any(valid_mask):
        v_mask = valid_mask.astype(bool)
    else:
        v_mask = np.ones(temp_f.shape, dtype=bool)

    if auto_binary_guard:
        temp_vals = temp_f[v_mask]
        extreme_ratio = float(np.mean((temp_vals < 20.0) | (temp_vals > 235.0)))
        if extreme_ratio > 0.85:
            # Near-binary PCB image (e.g. DeepPCB): global affine match avoids edge halos
            mu_t = float(np.mean(temp_vals))
            sd_t = float(np.std(temp_vals))
            test_vals = test_f[v_mask]
            mu_i = float(np.mean(test_vals))
            sd_i = float(np.std(test_vals))
            matched = ((test_f - mu_i) / (sd_i + 1e-6)) * sd_t + mu_t
            return np.clip(matched, 0.0, 255.0).astype(np.float32)

    sig = float(sigma)
    mu_temp = cv2.GaussianBlur(temp_f, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
    mu_test = cv2.GaussianBlur(test_f, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)

    var_temp = cv2.GaussianBlur(
        (temp_f - mu_temp) ** 2, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101
    )
    var_test = cv2.GaussianBlur(
        (test_f - mu_test) ** 2, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101
    )

    sd_temp = np.sqrt(np.maximum(var_temp, 0.0))
    sd_test = np.sqrt(np.maximum(var_test, 0.0))

    eps_f = float(eps)
    matched = ((test_f - mu_test) / (sd_test + eps_f)) * (sd_temp + eps_f) + mu_temp
    return np.clip(matched, 0.0, 255.0).astype(np.float32)


def normalize_morphological_background(
    image: np.ndarray,
    valid_mask: np.ndarray | None = None,
    radius: int = 31,
    eps: float = 1.0,
    ref_mean: float | None = None,
) -> np.ndarray:
    """Correct strong uneven illumination via Morphological Opening Background Division."""
    img_f = image.astype(np.float32)
    ksize = 2 * max(3, int(radius)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg = cv2.morphologyEx(img_f, cv2.MORPH_OPEN, kernel)

    if ref_mean is None:
        if valid_mask is not None and np.any(valid_mask):
            target_mean = float(np.mean(img_f[valid_mask.astype(bool)]))
        else:
            target_mean = float(np.mean(img_f))
    else:
        target_mean = float(ref_mean)

    norm = (img_f / (bg + float(eps))) * target_mean
    return np.clip(norm, 0.0, 255.0).astype(np.float32)


def normalize_illumination(
    template: np.ndarray,
    test_aligned: np.ndarray,
    mode: str = "local_mean_std",
    valid_mask: np.ndarray | None = None,
    sigma: float = 21.0,
    eps: float = 10.0,
    morph_radius: int = 31,
) -> np.ndarray:
    """Dispatch classical illumination normalization between template and aligned test."""
    if mode == "none":
        return test_aligned.astype(np.float32)
    if mode == "local_mean_std":
        return normalize_local_mean_std(
            template,
            test_aligned,
            valid_mask=valid_mask,
            sigma=sigma,
            eps=eps,
        )
    if mode == "morphological":
        v = valid_mask.astype(bool) if valid_mask is not None and np.any(valid_mask) else None
        ref_mean = float(np.mean(template[v])) if v is not None else float(np.mean(template))
        return normalize_morphological_background(
            test_aligned,
            valid_mask=valid_mask,
            radius=morph_radius,
            ref_mean=ref_mean,
        )
    raise ValueError(f"Unsupported illumination normalization mode: {mode!r}")
