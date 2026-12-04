"""Reference-Free Periodic Texture AOI via 2D FFT Symmetric Gaussian Notch Filtering (0% AI/ML)."""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal.windows import hann, tukey

from spectral_pcb_aoi.baseline import ConnectedComponent, run_periodic_baseline_b1


@dataclass
class PeriodicAOIResult:
    """Output of Reference-Free Periodic Texture AOI."""

    config_name: str
    mask: np.ndarray  # bool (H, W)
    energy_map: np.ndarray  # float32 (H, W)
    residual_image: np.ndarray  # float32 (H, W)
    log_spectrum: np.ndarray  # float32 (H', W')
    notch_filter: np.ndarray  # float32 (H', W')
    detected_peaks: list[tuple[int, int]]  # peak coordinates in shifted FFT plane
    threshold: float
    components: list[ConnectedComponent]
    runtime_ms: float


def _to_gray_f32(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return gray.astype(np.float32)


def _build_2d_window(
    height: int,
    width: int,
    window_type: str = "tukey",
    tukey_alpha: float | tuple[float, float] = 0.25,
) -> np.ndarray:
    if window_type == "none":
        return np.ones((height, width), dtype=np.float32)
    if window_type == "hann":
        wy = hann(height, sym=False).astype(np.float32)
        wx = hann(width, sym=False).astype(np.float32)
        return np.outer(wy, wx)
    if window_type == "tukey":
        if isinstance(tukey_alpha, tuple):
            ay, ax = float(tukey_alpha[0]), float(tukey_alpha[1])
        else:
            ay = ax = float(tukey_alpha)
        wy = tukey(height, alpha=ay, sym=False).astype(np.float32)
        wx = tukey(width, alpha=ax, sym=False).astype(np.float32)
        return np.outer(wy, wx)
    raise ValueError(f"Unsupported 2D window type: {window_type!r}")


def detect_periodic_spectral_peaks(
    log_spectrum: np.ndarray,
    dc_radius: float | None = None,
    median_size: int = 15,
    max_filter_size: int = 7,
    peak_k: float = 6.0,
    max_peaks: int = 60,
) -> list[tuple[int, int]]:
    """Detect conjugate-symmetric periodic frequency peaks in the shifted 2D log spectrum."""
    h, w = log_spectrum.shape
    u0, v0 = h // 2, w // 2
    r_dc = float(dc_radius) if dc_radius is not None else max(10.0, 0.03 * min(h, w))

    k_med = max(3, int(median_size) | 1)
    s_min = float(np.min(log_spectrum))
    s_max = float(np.max(log_spectrum))
    s_span = max(s_max - s_min, 1e-6)
    spec_u8 = np.clip(((log_spectrum - s_min) / s_span) * 255.0, 0.0, 255.0).astype(np.uint8)
    bg_u8 = cv2.medianBlur(spec_u8, k_med)
    bg = (bg_u8.astype(np.float32) / 255.0) * s_span + s_min
    res = log_spectrum - bg

    uu, vv = np.ogrid[:h, :w]
    dist_dc = np.sqrt((uu - u0) ** 2 + (vv - v0) ** 2)
    res_masked = np.where(dist_dc >= r_dc, res, 0.0)

    valid_vals = res_masked[dist_dc >= r_dc]
    med = float(np.median(valid_vals))
    mad = float(np.median(np.abs(valid_vals - med)))
    sigma_mad = max(1.4826 * mad, 1e-4)
    thresh = med + float(peak_k) * sigma_mad

    local_max = maximum_filter(res_masked, size=int(max_filter_size))
    is_peak = (res_masked == local_max) & (res_masked > thresh) & (dist_dc >= r_dc)

    # Scan upper half-plane (conjugate symmetry pairs each peak with (2*u0-u, 2*v0-v))
    upper_half = np.zeros_like(is_peak, dtype=bool)
    upper_half[:u0, :] = True
    upper_half[u0, :v0] = True
    is_peak &= upper_half

    ys, xs = np.nonzero(is_peak)
    if ys.size == 0:
        return []

    strengths = res_masked[ys, xs]
    order = np.argsort(strengths)[::-1][: int(max_peaks)]
    return [(int(ys[i]), int(xs[i])) for i in order]


def build_symmetric_gaussian_notch_filter(
    shape: tuple[int, int],
    peaks: list[tuple[int, int]],
    notch_radius: float = 6.0,
) -> np.ndarray:
    """Build a conjugate-symmetric 2D Gaussian Notch Reject Filter H_NR(u, v) via local ROI stamping."""
    h, w = int(shape[0]), int(shape[1])
    u0, v0 = h // 2, w // 2
    H_nr = np.ones((h, w), dtype=np.float32)
    if not peaks:
        return H_nr

    d0 = float(notch_radius)
    two_d0_sq = 2.0 * d0 * d0
    span = int(np.ceil(4.0 * d0))

    for uk, vk in peaks:
        for cu, cv in ((uk, vk), (2 * u0 - uk, 2 * v0 - vk)):
            u1 = max(0, cu - span)
            u2 = min(h, cu + span + 1)
            v1 = max(0, cv - span)
            v2 = min(w, cv + span + 1)
            if u1 >= u2 or v1 >= v2:
                continue
            uu = np.arange(u1, u2, dtype=np.float32)[:, None] - float(cu)
            vv = np.arange(v1, v2, dtype=np.float32)[None, :] - float(cv)
            d_sq = uu * uu + vv * vv
            H_nr[u1:u2, v1:v2] *= 1.0 - np.exp(-d_sq / two_d0_sq)

    return H_nr


def inspect_periodic_surface(
    image: np.ndarray,
    config: str = "B2",
    window_type: str = "tukey",
    tukey_alpha: float = 0.25,
    notch_radius: float = 8.0,
    peak_k: float = 6.0,
    max_peaks: int = 60,
    energy_sigma: float = 2.5,
    energy_mad_k: float = 6.0,
    energy_floor: float = 16.0,
    border_margin: int = 12,
    min_area: int = 30,
) -> PeriodicAOIResult:
    """Run Reference-Free Periodic Texture AOI under config ``B1`` (baseline) or ``B2`` (Full 2D FFT Notch)."""
    cfg = config.upper()
    if cfg not in ("B1", "B2"):
        raise ValueError(f"Unsupported periodic AOI config: {config!r}. Use B1 or B2.")

    if cfg == "B1":
        b1 = run_periodic_baseline_b1(image, min_area=min_area)
        h, w = b1.mask.shape
        return PeriodicAOIResult(
            config_name="B1",
            mask=b1.mask,
            energy_map=b1.score_map,
            residual_image=b1.score_map,
            log_spectrum=np.zeros((h, w), dtype=np.float32),
            notch_filter=np.ones((h, w), dtype=np.float32),
            detected_peaks=[],
            threshold=b1.threshold,
            components=b1.components,
            runtime_ms=b1.runtime_ms,
        )

    t0 = time.perf_counter()
    img_f = _to_gray_f32(image)
    h, w = img_f.shape
    img_zero = img_f - float(np.mean(img_f))

    # 1. Reflect padding + 2D Tukey/Hann window whose flat-top plateau covers 100% of original image
    pad = max(24, int(0.12 * min(h, w)))
    padded = cv2.copyMakeBorder(
        img_zero, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT_101
    )
    ph, pw = padded.shape
    if window_type == "tukey":
        alpha_y = min(float(tukey_alpha), 1.9 * pad / ph)
        alpha_x = min(float(tukey_alpha), 1.9 * pad / pw)
        win = _build_2d_window(ph, pw, window_type="tukey", tukey_alpha=(alpha_y, alpha_x))
    else:
        win = _build_2d_window(ph, pw, window_type=window_type, tukey_alpha=tukey_alpha)
    windowed = padded * win

    # 2. 2D FFT & shifted log magnitude spectrum
    fft_shifted = np.fft.fftshift(np.fft.fft2(windowed))
    log_spec = np.log1p(np.abs(fft_shifted)).astype(np.float32)

    # 3. Auto-detect periodic peaks (excluding DC disk) & build Gaussian Notch filter
    peaks = detect_periodic_spectral_peaks(
        log_spec,
        peak_k=peak_k,
        max_peaks=max_peaks,
    )
    notch_mask = build_symmetric_gaussian_notch_filter(
        (ph, pw),
        peaks=peaks,
        notch_radius=notch_radius,
    )

    # 4. Inverse 2D FFT & crop padding
    filtered_fft = np.fft.ifftshift(fft_shifted * notch_mask)
    recon_padded = np.real(np.fft.ifft2(filtered_fft)).astype(np.float32)
    residual = recon_padded[pad : pad + h, pad : pad + w]

    # 5. Local RMS energy map
    sq_smooth = cv2.GaussianBlur(
        residual * residual,
        (0, 0),
        sigmaX=float(energy_sigma),
        sigmaY=float(energy_sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )
    energy = np.sqrt(np.maximum(sq_smooth, 0.0)).astype(np.float32)

    # 6. Robust MAD threshold with energy floor & relative peak gate (trims RMS blur halo)
    # Exclude thin reflection-seam border ring from thresholding to prevent border kink false positives
    margin = max(0, min(int(border_margin), min(h, w) // 8))
    interior_mask = np.ones((h, w), dtype=bool)
    if margin > 0:
        interior_mask[:margin, :] = False
        interior_mask[-margin:, :] = False
        interior_mask[:, :margin] = False
        interior_mask[:, -margin:] = False

    interior_e = energy[interior_mask]
    med = float(np.median(interior_e))
    mad = float(np.median(np.abs(interior_e - med)))
    sigma_mad = max(1.4826 * mad, 0.5)
    tau_e = max(med + float(energy_mad_k) * sigma_mad, float(energy_floor))

    raw_mask = ((energy > tau_e) & interior_mask).astype(np.uint8) * 255
    se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, se_open)
    morph_mask = cv2.morphologyEx(morph_mask, cv2.MORPH_CLOSE, se_close)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        morph_mask, connectivity=8
    )
    cleaned = np.zeros((h, w), dtype=bool)
    components: list[ConnectedComponent] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[label_id, 0]), float(centroids[label_id, 1])
        cleaned[labels == label_id] = True
        components.append(
            ConnectedComponent(
                bbox=(x, y, x + bw, y + bh),
                area=area,
                centroid=(cx, cy),
                class_name="periodic_defect",
            )
        )

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return PeriodicAOIResult(
        config_name="B2",
        mask=cleaned,
        energy_map=energy,
        residual_image=residual,
        log_spectrum=log_spec,
        notch_filter=notch_mask,
        detected_peaks=peaks,
        threshold=float(tau_e),
        components=components,
        runtime_ms=float(runtime_ms),
    )
