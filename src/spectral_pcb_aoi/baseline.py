"""Phase 2 classical AOI baselines (A1 reference-based & B1 reference-free)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class ConnectedComponent:
    """Summary of one detected connected defect region."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area: int
    centroid: tuple[float, float]
    class_name: str = "defect"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class BaselineResult:
    """Output of a Phase 2 baseline detector."""

    config_name: str
    mask: np.ndarray  # bool (H, W)
    score_map: np.ndarray  # float32 (H, W)
    threshold: float
    components: list[ConnectedComponent]
    runtime_ms: float


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if gray.dtype != np.uint8:
        return np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _filter_connected_components(
    binary_mask: np.ndarray,
    min_area: int = 15,
) -> tuple[np.ndarray, list[ConnectedComponent]]:
    """Filter small noise speckles and return cleaned boolean mask + component list."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros(binary_mask.shape, dtype=bool)
    components: list[ConnectedComponent] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[label_id, 0]), float(centroids[label_id, 1])
        cleaned[labels == label_id] = True
        components.append(
            ConnectedComponent(
                bbox=(x, y, x + w, y + h),
                area=area,
                centroid=(cx, cy),
            )
        )
    return cleaned, components


def run_ref_baseline_a1(
    template: np.ndarray,
    test_image: np.ndarray,
    use_translation_align: bool = True,
    min_area: int = 15,
) -> BaselineResult:
    """A1 Reference-Based Baseline: basic translation alignment + direct abs-diff + global Otsu.

    This intentionally simple classical baseline highlights edge false positives under
    sub-pixel rotation/scale misalignment and illumination gradients, as well as Otsu
    false positives on defect-free boards.
    """
    t0 = time.perf_counter()
    temp_u8 = _to_gray_u8(template)
    test_u8 = _to_gray_u8(test_image)
    h, w = temp_u8.shape

    aligned_test = test_u8
    if use_translation_align:
        hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(
            temp_u8.astype(np.float32), test_u8.astype(np.float32), hann
        )
        # Shift test back toward template by (-dx, -dy)
        M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        aligned_test = cv2.warpAffine(
            test_u8, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    diff_u8 = cv2.absdiff(aligned_test, temp_u8)
    otsu_thresh, bin_u8 = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cleaned, components = _filter_connected_components(bin_u8 > 0, min_area=min_area)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return BaselineResult(
        config_name="A1",
        mask=cleaned,
        score_map=diff_u8.astype(np.float32),
        threshold=float(otsu_thresh),
        components=components,
        runtime_ms=float(runtime_ms),
    )


def run_periodic_baseline_b1(
    image: np.ndarray,
    blur_sigma: float = 15.0,
    mad_k: float = 4.5,
    min_area: int = 20,
) -> BaselineResult:
    """B1 Reference-Free Baseline: spatial Gaussian high-pass residual + MAD threshold + CC."""
    t0 = time.perf_counter()
    img_u8 = _to_gray_u8(image)
    img_f = img_u8.astype(np.float32)

    low_pass = cv2.GaussianBlur(img_f, (0, 0), sigmaX=float(blur_sigma), sigmaY=float(blur_sigma))
    high_pass = np.abs(img_f - low_pass)

    med = float(np.median(high_pass))
    mad = float(np.median(np.abs(high_pass - med)))
    sigma_mad = max(1.4826 * mad, 2.0)
    thresh = med + float(mad_k) * sigma_mad

    raw_mask = high_pass > thresh
    cleaned, components = _filter_connected_components(raw_mask, min_area=min_area)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return BaselineResult(
        config_name="B1",
        mask=cleaned,
        score_map=high_pass,
        threshold=float(thresh),
        components=components,
        runtime_ms=float(runtime_ms),
    )
