"""Reference-Based PCB AOI pipeline supporting Ablation configs A1, A2, and A3 (0% AI/ML)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time

import cv2
import numpy as np

from spectral_pcb_aoi.alignment import AlignmentResult, align_image_to_template
from spectral_pcb_aoi.illumination import normalize_illumination


@dataclass(frozen=True)
class ClassifiedDefect:
    """Detected PCB defect with geometric-topological class label."""

    class_name: str
    channel: str  # "excess", "deficit", or "unsigned"
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area: int
    centroid: tuple[float, float]
    delta_cc: int
    overlap: float
    circularity: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class ReferenceAOIResult:
    """Output of the Reference-Based PCB AOI pipeline."""

    config_name: str
    mask: np.ndarray  # bool (H, W)
    valid_mask: np.ndarray  # bool (H, W)
    excess_mask: np.ndarray  # bool (H, W)
    deficit_mask: np.ndarray  # bool (H, W)
    score_map: np.ndarray  # float32 (H, W)
    alignment: AlignmentResult
    defects: list[ClassifiedDefect]
    threshold_excess: float
    threshold_deficit: float
    runtime_ms: float


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if gray.dtype != np.uint8:
        return np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _robust_mad_gated_otsu_threshold(
    response: np.ndarray,
    valid_mask: np.ndarray,
    mad_k: float = 6.0,
    sigma_floor: float = 4.0,
    min_energy_gate: float = 35.0,
) -> float:
    """Compute a robust threshold combining MAD and Gated Otsu inside ``valid_mask``.

    Prevents Otsu from splitting background noise on defect-free boards by gating
    activation on ``max(response) > min_energy_gate``.
    """
    vals = response[valid_mask]
    if vals.size == 0:
        return float(min_energy_gate)

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma_mad = max(1.4826 * mad, float(sigma_floor))
    tau_mad = med + float(mad_k) * sigma_mad

    peak = float(np.max(vals))
    if peak <= float(min_energy_gate):
        return max(tau_mad, float(min_energy_gate))

    # Gated Otsu on valid pixels scaled to uint8
    vals_u8 = np.clip(vals, 0.0, 255.0).astype(np.uint8)
    otsu_val, _ = cv2.threshold(vals_u8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tau_otsu = max(float(otsu_val), float(min_energy_gate))
    # Use the stricter bound between Gated Otsu and MAD threshold to suppress false positives
    return float(max(tau_otsu, tau_mad))


def _classify_component_topology(
    comp_mask: np.ndarray,
    template_bin: np.ndarray,
    channel: str,
    bbox: tuple[int, int, int, int],
    area: int,
    pad: int = 10,
) -> tuple[str, int, float, float]:
    """Classify a PCB defect component into one of the 6 standard classes purely by topology & geometry."""
    h, w = comp_mask.shape
    x1, y1, x2, y2 = bbox
    wx1 = max(0, x1 - pad)
    wy1 = max(0, y1 - pad)
    wx2 = min(w, x2 + pad)
    wy2 = min(h, y2 + pad)

    comp_win = comp_mask[wy1:wy2, wx1:wx2]
    temp_win = template_bin[wy1:wy2, wx1:wx2]

    n_temp, _ = cv2.connectedComponents(temp_win.astype(np.uint8), connectivity=8)
    n_temp -= 1

    if channel == "deficit":
        mod_win = temp_win & ~comp_win
    else:
        mod_win = temp_win | comp_win

    n_test, _ = cv2.connectedComponents(mod_win.astype(np.uint8), connectivity=8)
    n_test -= 1
    delta_cc = int(n_test - n_temp)

    # 1-pixel outer ring overlap with golden copper
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(comp_win.astype(np.uint8), ring_kernel) > 0
    ring = dilated & ~comp_win
    ring_count = int(np.count_nonzero(ring))
    overlap = float(np.count_nonzero(ring & temp_win)) / max(ring_count, 1)

    # Circularity C = 4 * pi * A / P^2
    contours, _ = cv2.findContours(
        comp_win.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    perimeter = float(sum(cv2.arcLength(cnt, True) for cnt in contours))
    circularity = float((4.0 * np.pi * area) / (perimeter * perimeter)) if perimeter > 1e-6 else 0.0
    circularity = min(circularity, 1.0)

    if channel == "deficit":
        if delta_cc > 0:
            cls_name = "open"
        elif overlap >= 0.90 and circularity >= 0.55:
            cls_name = "pinhole"
        else:
            cls_name = "mousebite"
    else:
        if delta_cc < 0:
            cls_name = "short"
        elif overlap <= 0.05:
            cls_name = "spurious_copper"
        else:
            cls_name = "spur"

    return cls_name, delta_cc, overlap, circularity


def _extract_and_classify_components(
    binary_mask: np.ndarray,
    template_bin: np.ndarray,
    channel: str,
    min_area: int = 12,
    classify: bool = True,
) -> tuple[np.ndarray, list[ClassifiedDefect]]:
    """Filter connected components by area and classify each defect."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros(binary_mask.shape, dtype=bool)
    defects: list[ClassifiedDefect] = []

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        bbox = (x, y, x + bw, y + bh)
        cx, cy = float(centroids[label_id, 0]), float(centroids[label_id, 1])

        comp_mask = labels == label_id
        cleaned |= comp_mask

        if classify and channel in ("excess", "deficit"):
            cls_name, delta_cc, overlap, circ = _classify_component_topology(
                comp_mask, template_bin, channel, bbox, area
            )
        else:
            cls_name, delta_cc, overlap, circ = "defect", 0, 0.0, 0.0

        defects.append(
            ClassifiedDefect(
                class_name=cls_name,
                channel=channel,
                bbox=bbox,
                area=area,
                centroid=(cx, cy),
                delta_cc=delta_cc,
                overlap=float(overlap),
                circularity=float(circ),
            )
        )
    return cleaned, defects


def inspect_pcb_reference(
    template: np.ndarray,
    test_image: np.ndarray,
    config: str = "A3",
    border_margin: int = 6,
    illumination_mode: str = "local_mean_std",
    illumination_sigma: float = 21.0,
    denoise_kernel_size: int = 3,
    tophat_radius: int = 35,
    mad_k: float = 6.0,
    min_energy_gate: float = 35.0,
    min_area: int = 12,
) -> ReferenceAOIResult:
    """Run Reference-Based PCB AOI under Ablation config ``A1``, ``A2``, or ``A3``."""
    cfg = config.upper()
    if cfg not in ("A1", "A2", "A3"):
        raise ValueError(f"Unsupported reference AOI config: {config!r}. Use A1, A2, or A3.")

    t0 = time.perf_counter()
    temp_u8 = _to_gray_u8(template)
    test_u8 = _to_gray_u8(test_image)

    use_ecc = cfg in ("A2", "A3")
    alignment = align_image_to_template(
        temp_u8,
        test_u8,
        use_ecc=use_ecc,
        border_margin=border_margin,
    )
    valid_mask = alignment.valid_mask

    # Binary golden copper mask & automatic polarity detection (bright copper vs dark copper e.g. DeepPCB)
    _, temp_bin_u8 = cv2.threshold(temp_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    temp_bin = temp_bin_u8 > 0
    # Substrate normally occupies >50% of board area; if >50% of template is bright, copper is dark
    copper_is_dark = float(np.mean(temp_bin[valid_mask])) > 0.50 if np.any(valid_mask) else float(np.mean(temp_bin)) > 0.50
    if copper_is_dark:
        temp_bin = ~temp_bin

    if cfg in ("A1", "A2"):
        # Unsigned direct absolute difference + global Otsu (no illumination norm, no Top-Hat)
        diff_u8 = cv2.absdiff(alignment.aligned_image, temp_u8)
        if cfg == "A2":
            diff_eval = np.where(valid_mask, diff_u8, 0).astype(np.uint8)
            valid_vals = diff_u8[valid_mask]
            otsu_t, _ = cv2.threshold(
                valid_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            raw_bin = (diff_eval > otsu_t) & valid_mask
        else:
            otsu_t, bin_u8 = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            raw_bin = bin_u8 > 0

        cleaned, defects = _extract_and_classify_components(
            raw_bin, temp_bin, channel="unsigned", min_area=min_area, classify=False
        )
        empty = np.zeros_like(cleaned)
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return ReferenceAOIResult(
            config_name=cfg,
            mask=cleaned,
            valid_mask=valid_mask,
            excess_mask=empty,
            deficit_mask=empty,
            score_map=diff_u8.astype(np.float32),
            alignment=alignment,
            defects=defects,
            threshold_excess=float(otsu_t),
            threshold_deficit=float(otsu_t),
            runtime_ms=float(runtime_ms),
        )

    # Full A3 pipeline: Local illumination normalization + Signed Diff + Morphology + MAD/Gated Otsu + Topology Classifier
    norm_test = normalize_illumination(
        temp_u8,
        alignment.aligned_image,
        mode=illumination_mode,
        valid_mask=valid_mask,
        sigma=illumination_sigma,
    )

    polarity_sign = -1.0 if copper_is_dark else 1.0
    signed_diff = polarity_sign * (norm_test - temp_u8.astype(np.float32)) * valid_mask.astype(np.float32)
    d_pos = np.maximum(signed_diff, 0.0)
    d_neg = np.maximum(-signed_diff, 0.0)

    # 1. Opening to suppress 1-px sub-pixel edge jitter
    k_denoise = max(3, int(denoise_kernel_size) | 1)
    se_denoise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_denoise, k_denoise))
    d_pos_clean = cv2.morphologyEx(d_pos, cv2.MORPH_OPEN, se_denoise)
    d_neg_clean = cv2.morphologyEx(d_neg, cv2.MORPH_OPEN, se_denoise)

    # 2. White Top-Hat to strip any residual low-frequency illumination drift
    k_large = 2 * max(5, int(tophat_radius)) + 1
    se_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_large, k_large))
    wth_pos = cv2.morphologyEx(d_pos_clean, cv2.MORPH_TOPHAT, se_large)
    wth_neg = cv2.morphologyEx(d_neg_clean, cv2.MORPH_TOPHAT, se_large)

    # 3. Black Top-Hat booster for tiny dark pinholes inside wide copper pads
    se_hole = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bth_test = cv2.morphologyEx(norm_test, cv2.MORPH_BLACKHAT, se_hole)
    bth_temp = cv2.morphologyEx(temp_u8.astype(np.float32), cv2.MORPH_BLACKHAT, se_hole)
    bth_delta = np.maximum(bth_test - bth_temp, 0.0) * valid_mask.astype(np.float32)
    wth_neg = np.maximum(wth_neg, 0.5 * bth_delta * (d_neg_clean > 10.0))

    tau_pos = _robust_mad_gated_otsu_threshold(
        wth_pos, valid_mask, mad_k=mad_k, min_energy_gate=min_energy_gate
    )
    tau_neg = _robust_mad_gated_otsu_threshold(
        wth_neg, valid_mask, mad_k=mad_k, min_energy_gate=min_energy_gate
    )

    raw_pos = (wth_pos > tau_pos) & valid_mask
    raw_neg = (wth_neg > tau_neg) & valid_mask

    excess_mask, excess_defects = _extract_and_classify_components(
        raw_pos, temp_bin, channel="excess", min_area=min_area, classify=True
    )
    deficit_mask, deficit_defects = _extract_and_classify_components(
        raw_neg, temp_bin, channel="deficit", min_area=min_area, classify=True
    )

    combined_mask = excess_mask | deficit_mask
    score_map = np.maximum(wth_pos, wth_neg).astype(np.float32)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return ReferenceAOIResult(
        config_name=cfg,
        mask=combined_mask,
        valid_mask=valid_mask,
        excess_mask=excess_mask,
        deficit_mask=deficit_mask,
        score_map=score_map,
        alignment=alignment,
        defects=excess_defects + deficit_defects,
        threshold_excess=float(tau_pos),
        threshold_deficit=float(tau_neg),
        runtime_ms=float(runtime_ms),
    )
