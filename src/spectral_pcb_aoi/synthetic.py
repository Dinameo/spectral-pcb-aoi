"""Deterministic synthetic ground-truth generators for PCB and periodic surface AOI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

PCB_DEFECT_CLASSES: tuple[str, ...] = (
    "open",
    "short",
    "mousebite",
    "spur",
    "spurious_copper",
    "pinhole",
)


@dataclass(frozen=True)
class DefectAnnotation:
    """Ground-truth annotation for one synthetic defect instance."""

    class_name: str
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) inclusive-exclusive
    area: int
    channel: str  # "excess", "deficit", or "periodic"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class SyntheticPCBSample:
    """Synthetic PCB golden template + perturbed test image with exact ground truth."""

    template: np.ndarray  # uint8 (H, W)
    test: np.ndarray  # uint8 (H, W), warped by H_temp_to_test + lighting + noise
    test_aligned_gt: np.ndarray  # uint8 (H, W) defected image in template coordinates before warp
    template_copper_mask: np.ndarray  # bool (H, W)
    gt_mask: np.ndarray  # bool (H, W) in template coordinate frame
    annotations: list[DefectAnnotation]
    H_temp_to_test: np.ndarray  # float64 (3, 3): x_test ~ H_temp_to_test @ x_temp
    H_test_to_temp: np.ndarray  # float64 (3, 3): x_temp ~ H_test_to_temp @ x_test
    seed: int
    defect_free: bool


@dataclass
class SyntheticPeriodicSample:
    """Synthetic 2D periodic texture image with exact ground-truth defect mask."""

    image: np.ndarray  # uint8 (H, W)
    clean_image: np.ndarray  # uint8 (H, W) without defects
    gt_mask: np.ndarray  # bool (H, W)
    annotations: list[DefectAnnotation]
    seed: int
    defect_free: bool


def build_homography_matrix(
    image_shape: tuple[int, int],
    tx: float = 0.0,
    ty: float = 0.0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    persp_x: float = 0.0,
    persp_y: float = 0.0,
) -> np.ndarray:
    """Construct a 3x3 homography around the image center (template -> test)."""
    height, width = int(image_shape[0]), int(image_shape[1])
    cx, cy = width / 2.0, height / 2.0

    T_to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_back = np.array([[1.0, 0.0, cx + tx], [0.0, 1.0, cy + ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta) * scale, np.sin(theta) * scale
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [persp_x, persp_y, 1.0]], dtype=np.float64)

    H = T_back @ R @ T_to_origin
    H /= H[2, 2]
    return H


def _render_pcb_layout(height: int, width: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, object]]:
    """Render a deterministic synthetic PCB copper layout with rich corners for registration."""
    copper = np.zeros((height, width), dtype=np.uint8)
    sx = width / 512.0
    sy = height / 512.0

    def pt(x: float, y: float) -> tuple[int, int]:
        return (int(round(x * sx)), int(round(y * sy)))

    trace_w = max(5, int(round(8 * min(sx, sy))))

    # Corner fiducials and L-markers for strong ORB keypoints & ECC gradients
    fiducial_centers = [(48, 48), (464, 48), (48, 464), (464, 464)]
    for fx, fy in fiducial_centers:
        cv2.circle(copper, pt(fx, fy), max(6, int(round(12 * min(sx, sy)))), 255, -1)
        cv2.circle(copper, pt(fx, fy), max(3, int(round(5 * min(sx, sy)))), 0, -1)
        cv2.rectangle(
            copper,
            pt(fx - 22, fy - 22),
            pt(fx - 14, fy - 14),
            255,
            -1,
        )

    # Top horizontal bus traces (well-spaced for 'open' and 'short' defects)
    bus_ys = [110, 140, 170, 200]
    for y in bus_ys:
        cv2.line(copper, pt(70, y), pt(440, y), 255, trace_w)
        # End pads with vias
        for ex in (70, 440):
            cv2.circle(copper, pt(ex, y), max(6, int(round(9 * min(sx, sy)))), 255, -1)
            cv2.circle(copper, pt(ex, y), max(2, int(round(3 * min(sx, sy)))), 0, -1)

    # Central IC footprint (dual row of rectangular pads + connecting angled traces)
    for idx in range(6):
        px = 120 + idx * 52
        cv2.rectangle(copper, pt(px - 10, 250), pt(px + 10, 286), 255, -1)
        cv2.line(copper, pt(px, 286), pt(px + 16, 326), 255, max(4, trace_w - 1))
        cv2.line(copper, pt(px + 16, 326), pt(px + 16, 370), 255, max(4, trace_w - 1))
        cv2.circle(copper, pt(px + 16, 370), max(5, int(round(8 * min(sx, sy)))), 255, -1)

    # Wide copper pour pad on bottom-left (ideal for pinhole & mousebite)
    pad_rect = (pt(75, 395), pt(225, 455))
    cv2.rectangle(copper, pad_rect[0], pad_rect[1], 255, -1)

    # Lower right routing traces (ideal for spur & open space for spurious copper)
    cv2.line(copper, pt(265, 415), pt(430, 415), 255, max(6, trace_w + 2))
    cv2.line(copper, pt(265, 445), pt(380, 445), 255, trace_w)
    cv2.circle(copper, pt(430, 415), max(6, int(round(10 * min(sx, sy)))), 255, -1)

    # Small deterministic decorative pads to break rotational symmetry
    jitter = int(rng.integers(-6, 7))
    cv2.rectangle(copper, pt(245 + jitter, 52), pt(285 + jitter, 76), 255, -1)
    cv2.circle(copper, pt(330, 64), max(5, int(round(8 * min(sx, sy)))), 255, -1)

    anchors = {
        "open": (pt(195, 110), trace_w),
        "short": (pt(290, 140), pt(290, 170), trace_w),
        "mousebite": (pt(150, 395), max(7, int(round(10 * min(sx, sy))))),
        "spur": (pt(345, 415), max(6, int(round(9 * min(sx, sy))))),
        "spurious_copper": (pt(425, 330), max(6, int(round(9 * min(sx, sy))))),
        "pinhole": (pt(150, 428), max(5, int(round(7 * min(sx, sy))))),
    }
    return copper, anchors


def _apply_defects(
    copper_mask: np.ndarray,
    anchors: dict[str, object],
    defect_classes: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[DefectAnnotation]]:
    """Inject exact pixel-level PCB defects and return (defected_copper, gt_mask, annotations)."""
    defected = copper_mask.copy()
    gt_mask = np.zeros_like(copper_mask, dtype=np.uint8)
    annotations: list[DefectAnnotation] = []

    for cls_name in defect_classes:
        if cls_name not in PCB_DEFECT_CLASSES:
            raise ValueError(f"Unknown PCB defect class: {cls_name!r}")

        before = defected.copy()
        channel = "deficit"

        if cls_name == "open":
            (cx, cy), tw = anchors["open"]  # type: ignore[misc]
            half_w = max(5, tw)
            half_h = max(6, tw + 2)
            cv2.rectangle(defected, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), 0, -1)
            channel = "deficit"

        elif cls_name == "short":
            (x1, y1), (x2, y2), tw = anchors["short"]  # type: ignore[misc]
            cv2.line(defected, (x1, y1), (x2, y2), 255, max(5, tw - 1))
            channel = "excess"

        elif cls_name == "mousebite":
            (cx, cy), rad = anchors["mousebite"]  # type: ignore[misc]
            cv2.circle(defected, (cx, cy + 2), rad, 0, -1)
            channel = "deficit"

        elif cls_name == "spur":
            (cx, cy), length = anchors["spur"]  # type: ignore[misc]
            pts = np.array(
                [
                    [cx - 4, cy - 2],
                    [cx + 4, cy - 2],
                    [cx + 1, cy - length - 9],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(defected, pts, 255)
            channel = "excess"

        elif cls_name == "spurious_copper":
            (cx, cy), rad = anchors["spurious_copper"]  # type: ignore[misc]
            cv2.circle(defected, (cx, cy), rad, 255, -1)
            channel = "excess"

        elif cls_name == "pinhole":
            (cx, cy), rad = anchors["pinhole"]  # type: ignore[misc]
            cv2.circle(defected, (cx, cy), rad, 0, -1)
            channel = "deficit"

        diff_cls = (defected != before).astype(np.uint8)
        gt_mask = np.maximum(gt_mask, diff_cls)
        ys, xs = np.nonzero(diff_cls)
        if xs.size > 0:
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            annotations.append(
                DefectAnnotation(
                    class_name=cls_name,
                    bbox=bbox,
                    area=int(xs.size),
                    channel=channel,
                )
            )

    return defected, gt_mask.astype(bool), annotations


def _render_intensity_from_copper(
    copper_mask: np.ndarray,
    rng: np.random.Generator,
    substrate_level: float = 38.0,
    copper_level: float = 212.0,
    blur_sigma: float = 0.8,
) -> np.ndarray:
    """Convert binary copper mask into realistic grayscale PCB intensity."""
    h, w = copper_mask.shape
    base = np.where(copper_mask > 0, copper_level, substrate_level).astype(np.float32)
    # Subtle micro-texture on copper and substrate
    micro = rng.normal(0.0, 2.0, size=(h, w)).astype(np.float32)
    micro = cv2.GaussianBlur(micro, (5, 5), 1.0)
    img = cv2.GaussianBlur(base, (0, 0), blur_sigma) + micro
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def generate_pcb_pair(
    seed: int = 42,
    shape: tuple[int, int] = (512, 512),
    defect_classes: Sequence[str] | None = None,
    defect_free: bool = False,
    tx: float = 4.35,
    ty: float = -3.65,
    angle_deg: float = 1.75,
    scale: float = 1.008,
    persp_x: float = 0.0,
    persp_y: float = 0.0,
    illumination_gain: float = 0.18,
    illumination_bias: float = 14.0,
    noise_std: float = 2.5,
) -> SyntheticPCBSample:
    """Generate a deterministic PCB Golden Template + perturbed Test Image pair.

    Parameters
    ----------
    seed:
        Deterministic RNG seed.
    shape:
        Output image size ``(height, width)``.
    defect_classes:
        Subset of ``PCB_DEFECT_CLASSES`` to inject. Defaults to all 6 classes when
        ``defect_free=False``.
    defect_free:
        If True, injects zero defects (used to measure False Positive Rate).
    tx, ty, angle_deg, scale, persp_x, persp_y:
        Known ground-truth geometric perturbation ``H_temp_to_test``.
    illumination_gain, illumination_bias:
        Smooth spatial lighting gradient applied to the test image.
    noise_std:
        Gaussian sensor noise standard deviation (gray levels on 0-255).
    """
    rng = np.random.default_rng(seed)
    height, width = int(shape[0]), int(shape[1])

    copper_temp, anchors = _render_pcb_layout(height, width, rng)
    template = _render_intensity_from_copper(copper_temp, rng)

    if defect_free:
        active_classes: tuple[str, ...] = ()
    elif defect_classes is None:
        active_classes = PCB_DEFECT_CLASSES
    else:
        active_classes = tuple(defect_classes)

    copper_defected, gt_mask, annotations = _apply_defects(copper_temp, anchors, active_classes)
    # Render test in template frame using the same micro-texture realization + exact defect delta
    test_aligned_f = template.astype(np.float32).copy()
    defect_delta = (copper_defected.astype(np.float32) - copper_temp.astype(np.float32)) * (
        (212.0 - 38.0) / 255.0
    )
    defect_delta = cv2.GaussianBlur(defect_delta, (0, 0), 0.7)
    test_aligned_gt = np.clip(test_aligned_f + defect_delta, 0.0, 255.0).astype(np.uint8)

    H_temp_to_test = build_homography_matrix(
        (height, width),
        tx=tx,
        ty=ty,
        angle_deg=angle_deg,
        scale=scale,
        persp_x=persp_x,
        persp_y=persp_y,
    )
    H_test_to_temp = np.linalg.inv(H_temp_to_test)
    H_test_to_temp /= H_test_to_temp[2, 2]

    warped = cv2.warpPerspective(
        test_aligned_gt.astype(np.float32),
        H_temp_to_test,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Apply smooth spatial illumination variation
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = (xx / max(width - 1, 1)) * 2.0 - 1.0
    yn = (yy / max(height - 1, 1)) * 2.0 - 1.0
    gain_map = 1.0 + illumination_gain * (0.65 * xn - 0.55 * yn)
    bias_map = illumination_bias * (0.5 * yn + 0.5 * np.exp(-0.5 * (xn**2 + yn**2)))
    lit = warped * gain_map + bias_map

    if noise_std > 0.0:
        lit = lit + rng.normal(0.0, noise_std, size=(height, width)).astype(np.float32)

    test_img = np.clip(lit, 0.0, 255.0).astype(np.uint8)

    return SyntheticPCBSample(
        template=template,
        test=test_img,
        test_aligned_gt=test_aligned_gt,
        template_copper_mask=copper_temp > 0,
        gt_mask=gt_mask,
        annotations=annotations,
        H_temp_to_test=H_temp_to_test,
        H_test_to_temp=H_test_to_temp,
        seed=seed,
        defect_free=defect_free,
    )


def generate_periodic_surface(
    seed: int = 42,
    shape: tuple[int, int] = (512, 512),
    period_x: float = 16.0,
    period_y: float = 16.0,
    defect_free: bool = False,
    noise_std: float = 2.0,
) -> SyntheticPeriodicSample:
    """Generate a deterministic 2D periodic woven/grid texture with exact defect mask."""
    rng = np.random.default_rng(seed)
    height, width = int(shape[0]), int(shape[1])

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
    phase_y = float(rng.uniform(0.0, 2.0 * np.pi))

    # Multi-harmonic woven grid pattern
    wx = 2.0 * np.pi / float(period_x)
    wy = 2.0 * np.pi / float(period_y)
    pattern = (
        128.0
        + 42.0 * np.cos(wx * xx + phase_x)
        + 42.0 * np.cos(wy * yy + phase_y)
        + 14.0 * np.cos(2.0 * wx * xx + phase_x)
        + 14.0 * np.cos(2.0 * wy * yy + phase_y)
        + 10.0 * np.cos(wx * xx + wy * yy + 0.5)
    )

    clean_f = pattern.copy()
    if noise_std > 0.0:
        clean_f = clean_f + rng.normal(0.0, noise_std, size=(height, width)).astype(np.float32)
    clean_img = np.clip(clean_f, 0.0, 255.0).astype(np.uint8)

    img_f = clean_f.copy()
    gt_mask = np.zeros((height, width), dtype=bool)
    annotations: list[DefectAnnotation] = []

    if not defect_free:
        sx = width / 512.0
        sy = height / 512.0

        # 1. Broken strand / smeared patch (locally removes periodic texture)
        m1 = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(
            m1,
            (int(round(170 * sx)), int(round(180 * sy))),
            max(10, int(round(18 * min(sx, sy)))),
            255,
            -1,
        )
        m1_b = m1 > 0
        img_f[m1_b] = 128.0 + rng.normal(0.0, max(noise_std, 1.0), size=int(m1_b.sum()))
        gt_mask |= m1_b
        ys, xs = np.nonzero(m1_b)
        annotations.append(
            DefectAnnotation(
                class_name="broken_strand",
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                area=int(xs.size),
                channel="periodic",
            )
        )

        # 2. Bright contamination blob
        m2 = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(
            m2,
            (int(round(340 * sx)), int(round(290 * sy))),
            (max(8, int(round(16 * sx))), max(6, int(round(11 * sy)))),
            25.0,
            0.0,
            360.0,
            255,
            -1,
        )
        m2_b = m2 > 0
        img_f[m2_b] = np.clip(img_f[m2_b] + 85.0, 0.0, 255.0)
        gt_mask |= m2_b
        ys, xs = np.nonzero(m2_b)
        annotations.append(
            DefectAnnotation(
                class_name="blob",
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                area=int(xs.size),
                channel="periodic",
            )
        )

        # 3. Diagonal scratch
        m3 = np.zeros((height, width), dtype=np.uint8)
        cv2.line(
            m3,
            (int(round(150 * sx)), int(round(360 * sy))),
            (int(round(235 * sx)), int(round(395 * sy))),
            255,
            max(4, int(round(6 * min(sx, sy)))),
        )
        m3_b = m3 > 0
        img_f[m3_b] = np.clip(img_f[m3_b] - 80.0, 0.0, 255.0)
        gt_mask |= m3_b
        ys, xs = np.nonzero(m3_b)
        annotations.append(
            DefectAnnotation(
                class_name="scratch",
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                area=int(xs.size),
                channel="periodic",
            )
        )

    image = np.clip(img_f, 0.0, 255.0).astype(np.uint8)
    return SyntheticPeriodicSample(
        image=image,
        clean_image=clean_img,
        gt_mask=gt_mask,
        annotations=annotations,
        seed=seed,
        defect_free=defect_free,
    )


def save_synthetic_dataset(
    output_dir: str | Path,
    seed: int = 42,
    shape: tuple[int, int] = (512, 512),
) -> dict[str, object]:
    """Generate and persist a starter synthetic dataset (PCB + periodic) for CLI/evaluation."""
    out = Path(output_dir)
    pcb_dir = out / "pcb"
    periodic_dir = out / "periodic"
    pcb_dir.mkdir(parents=True, exist_ok=True)
    periodic_dir.mkdir(parents=True, exist_ok=True)

    pcb_def = generate_pcb_pair(seed=seed, shape=shape, defect_free=False)
    pcb_good = generate_pcb_pair(seed=seed + 1, shape=shape, defect_free=True)
    per_def = generate_periodic_surface(seed=seed + 2, shape=shape, defect_free=False)
    per_good = generate_periodic_surface(seed=seed + 3, shape=shape, defect_free=True)

    cv2.imwrite(str(pcb_dir / "defected_template.png"), pcb_def.template)
    cv2.imwrite(str(pcb_dir / "defected_test.png"), pcb_def.test)
    cv2.imwrite(str(pcb_dir / "defected_gt_mask.png"), pcb_def.gt_mask.astype(np.uint8) * 255)

    cv2.imwrite(str(pcb_dir / "good_template.png"), pcb_good.template)
    cv2.imwrite(str(pcb_dir / "good_test.png"), pcb_good.test)
    cv2.imwrite(str(pcb_dir / "good_gt_mask.png"), pcb_good.gt_mask.astype(np.uint8) * 255)

    cv2.imwrite(str(periodic_dir / "defected.png"), per_def.image)
    cv2.imwrite(str(periodic_dir / "defected_gt_mask.png"), per_def.gt_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(periodic_dir / "good.png"), per_good.image)
    cv2.imwrite(str(periodic_dir / "good_gt_mask.png"), per_good.gt_mask.astype(np.uint8) * 255)

    manifest = {
        "seed": seed,
        "shape": list(shape),
        "pcb_defected": {
            "H_temp_to_test": pcb_def.H_temp_to_test.tolist(),
            "annotations": [a.to_dict() for a in pcb_def.annotations],
        },
        "pcb_good": {
            "H_temp_to_test": pcb_good.H_temp_to_test.tolist(),
            "annotations": [],
        },
        "periodic_defected": {
            "annotations": [a.to_dict() for a in per_def.annotations],
        },
        "periodic_good": {
            "annotations": [],
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
