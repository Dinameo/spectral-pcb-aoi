"""Sub-pixel image registration via ORB + RANSAC Homography and Multi-Scale Pyramid ECC."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import cv2
import numpy as np


@dataclass
class AlignmentResult:
    """Result of aligning a test image to a golden template."""

    aligned_image: np.ndarray  # uint8 (H, W)
    valid_mask: np.ndarray  # bool (H, W)
    H_temp_to_test: np.ndarray  # float64 (3, 3): x_test ~ H_temp_to_test @ x_temp
    H_test_to_temp: np.ndarray  # float64 (3, 3): x_temp ~ H_test_to_temp @ x_test
    H_coarse_temp_to_test: np.ndarray  # float64 (3, 3)
    orb_inliers: int
    ecc_converged: bool
    ecc_cc: float | None
    runtime_ms: float


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if gray.dtype != np.uint8:
        return np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _scale_homography(H: np.ndarray, scale_factor: float) -> np.ndarray:
    """Transform homography H from scale s_prev to s_next = scale_factor * s_prev.

    Computes S_k @ H @ S_k^{-1} where S_k = diag(k, k, 1).
    """
    k = float(scale_factor)
    S = np.diag([k, k, 1.0])
    S_inv = np.diag([1.0 / k, 1.0 / k, 1.0])
    H_scaled = S @ np.asarray(H, dtype=np.float64) @ S_inv
    if abs(H_scaled[2, 2]) > 1e-12:
        H_scaled /= H_scaled[2, 2]
    return H_scaled


def _is_well_conditioned_homography(H: np.ndarray | None) -> bool:
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    det = float(np.linalg.det(H[:2, :2]))
    return 0.25 < abs(det) < 4.0 and abs(float(H[2, 2])) > 1e-8


def estimate_coarse_orb_homography(
    template: np.ndarray,
    test_image: np.ndarray,
    nfeatures: int = 2000,
    ratio_thresh: float = 0.75,
    ransac_reproj_thresh: float = 3.0,
    min_inliers: int = 10,
) -> tuple[np.ndarray, int]:
    """Estimate coarse H_temp_to_test using ORB + Hamming + Lowe's ratio test + RANSAC.

    Falls back safely to phase-correlation translation (or identity) if fewer than
    ``min_inliers`` geometric inliers are found.
    """
    temp_u8 = _to_gray_u8(template)
    test_u8 = _to_gray_u8(test_image)

    orb = cv2.ORB_create(
        nfeatures=nfeatures,
        scaleFactor=1.2,
        nlevels=8,
        fastThreshold=15,
    )
    kp_temp, des_temp = orb.detectAndCompute(temp_u8, None)
    kp_test, des_test = orb.detectAndCompute(test_u8, None)

    if des_temp is not None and des_test is not None and len(kp_temp) >= 4 and len(kp_test) >= 4:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn_matches = matcher.knnMatch(des_temp, des_test, k=2)
        good_matches = [
            pair[0]
            for pair in knn_matches
            if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance
        ]

        if len(good_matches) >= min_inliers:
            pts_temp = np.float32([kp_temp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            pts_test = np.float32([kp_test[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            H, inlier_mask = cv2.findHomography(
                pts_temp,
                pts_test,
                cv2.RANSAC,
                ransacReprojThreshold=ransac_reproj_thresh,
                maxIters=2000,
                confidence=0.995,
            )
            num_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
            if num_inliers >= min_inliers and _is_well_conditioned_homography(H):
                H_f = H.astype(np.float64)
                H_f /= H_f[2, 2]
                return H_f, num_inliers

    # Safe fallback: Hann-windowed phase correlation for coarse translation
    h, w = temp_u8.shape
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(
        temp_u8.astype(np.float32), test_u8.astype(np.float32), hann
    )
    H_fallback = np.eye(3, dtype=np.float64)
    if np.isfinite(dx) and np.isfinite(dy) and response > 0.05:
        H_fallback[0, 2] = float(dx)
        H_fallback[1, 2] = float(dy)
    return H_fallback, 0


def refine_ecc_pyramid(
    template: np.ndarray,
    test_image: np.ndarray,
    H_init_temp_to_test: np.ndarray,
    scales: Sequence[float] = (0.25, 0.5, 1.0),
    max_iters: int = 100,
    eps: float = 1e-6,
    gauss_filt_size: int = 5,
) -> tuple[np.ndarray, bool, float | None]:
    """Refine H_temp_to_test to sub-pixel accuracy using Multi-Scale Gaussian Pyramid ECC."""
    temp_f = _to_gray_u8(template).astype(np.float32)
    test_f = _to_gray_u8(test_image).astype(np.float32)
    h, w = temp_f.shape

    active_scales = [
        float(s) for s in scales if int(round(min(h, w) * s)) >= 64
    ]
    if not active_scales or active_scales[-1] != 1.0:
        active_scales.append(1.0)

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        int(max_iters),
        float(eps),
    )

    H_curr = _scale_homography(H_init_temp_to_test, active_scales[0])
    prev_scale = active_scales[0]
    converged_any = False
    last_cc: float | None = None

    for idx, scale in enumerate(active_scales):
        if idx > 0:
            H_curr = _scale_homography(H_curr, scale / prev_scale)
            prev_scale = scale

        if scale < 1.0:
            new_w = max(32, int(round(w * scale)))
            new_h = max(32, int(round(h * scale)))
            t_lvl = cv2.resize(temp_f, (new_w, new_h), interpolation=cv2.INTER_AREA)
            i_lvl = cv2.resize(test_f, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            t_lvl = temp_f
            i_lvl = test_f

        warp = H_curr.astype(np.float32).copy()
        try:
            cc, warp_refined = cv2.findTransformECC(
                t_lvl,
                i_lvl,
                warp,
                cv2.MOTION_HOMOGRAPHY,
                criteria,
                inputMask=None,
                gaussFiltSize=int(gauss_filt_size),
            )
            H_cand = warp_refined.astype(np.float64)
            if _is_well_conditioned_homography(H_cand):
                H_cand /= H_cand[2, 2]
                H_curr = H_cand
                converged_any = True
                last_cc = float(cc)
        except cv2.error:
            # Safe fallback: keep H_curr from previous pyramid level / coarse ORB
            continue

    if prev_scale != 1.0:
        H_curr = _scale_homography(H_curr, 1.0 / prev_scale)
    H_curr /= H_curr[2, 2]
    return H_curr, converged_any, last_cc


def compute_valid_roi_mask(
    image_shape: tuple[int, int],
    H_temp_to_test: np.ndarray,
    border_margin: int = 6,
) -> np.ndarray:
    """Compute Valid ROI Border Mask eroded by >=5 px to eliminate perspective border artifacts."""
    height, width = int(image_shape[0]), int(image_shape[1])
    margin = max(5, int(border_margin))

    ones = np.full((height, width), 255, dtype=np.uint8)
    warped_ones = cv2.warpPerspective(
        ones,
        H_temp_to_test.astype(np.float64),
        (width, height),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ksize = 2 * margin + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    eroded = cv2.erode(
        warped_ones,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return eroded > 127


def align_image_to_template(
    template: np.ndarray,
    test_image: np.ndarray,
    use_ecc: bool = True,
    border_margin: int = 6,
    scales: Sequence[float] = (0.25, 0.5, 1.0),
    ecc_max_iters: int = 100,
    ecc_eps: float = 1e-6,
) -> AlignmentResult:
    """Align ``test_image`` into ``template`` coordinates using ORB+RANSAC (+ optional Pyramid ECC)."""
    t0 = time.perf_counter()
    temp_u8 = _to_gray_u8(template)
    test_u8 = _to_gray_u8(test_image)
    h, w = temp_u8.shape

    H_coarse, orb_inliers = estimate_coarse_orb_homography(temp_u8, test_u8)

    if use_ecc:
        H_final, ecc_converged, ecc_cc = refine_ecc_pyramid(
            temp_u8,
            test_u8,
            H_coarse,
            scales=scales,
            max_iters=ecc_max_iters,
            eps=ecc_eps,
        )
    else:
        H_final = H_coarse.copy()
        ecc_converged = False
        ecc_cc = None

    H_test_to_temp = np.linalg.inv(H_final)
    H_test_to_temp /= H_test_to_temp[2, 2]

    aligned = cv2.warpPerspective(
        test_u8,
        H_final,
        (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    valid_mask = compute_valid_roi_mask((h, w), H_final, border_margin=border_margin)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return AlignmentResult(
        aligned_image=aligned,
        valid_mask=valid_mask,
        H_temp_to_test=H_final,
        H_test_to_temp=H_test_to_temp,
        H_coarse_temp_to_test=H_coarse,
        orb_inliers=orb_inliers,
        ecc_converged=ecc_converged,
        ecc_cc=ecc_cc,
        runtime_ms=float(runtime_ms),
    )
