"""Quantitative evaluation metrics for Classical PCB & Periodic Surface AOI."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentationMetrics:
    """Pixel-level binary segmentation and false-positive metrics."""

    iou: float
    dice: float
    f1: float
    precision: float
    recall: float
    fpr: float
    image_false_positive: bool
    tp: int
    fp: int
    fn: int
    tn: int

    def to_dict(self) -> dict[str, float | int | bool]:
        """Serialize metrics to a JSON-friendly dictionary."""
        return asdict(self)


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> SegmentationMetrics:
    """Compute IoU, Dice/F1, Precision, Recall, and FPR between binary masks.

    Parameters
    ----------
    pred_mask:
        Predicted binary defect mask (non-zero = defect).
    gt_mask:
        Ground-truth binary defect mask (non-zero = defect).
    valid_mask:
        Optional boolean ROI mask restricting evaluation to valid interior pixels.
    """
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Mask shape mismatch: pred={pred_mask.shape} vs gt={gt_mask.shape}"
        )

    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)

    if valid_mask is not None:
        if valid_mask.shape != gt_mask.shape:
            raise ValueError(
                f"valid_mask shape mismatch: valid={valid_mask.shape} vs gt={gt_mask.shape}"
            )
        valid_b = valid_mask.astype(bool)
        pred_b = pred_b & valid_b
        gt_b = gt_b & valid_b
        total_eval = int(np.count_nonzero(valid_b))
    else:
        total_eval = int(gt_b.size)

    tp = int(np.count_nonzero(pred_b & gt_b))
    fp = int(np.count_nonzero(pred_b & ~gt_b))
    fn = int(np.count_nonzero(~pred_b & gt_b))
    tn = max(total_eval - tp - fp - fn, 0)

    gt_pos = tp + fn
    pred_pos = tp + fp
    union = tp + fp + fn

    if gt_pos == 0:
        # Defect-free sample: perfect score only if zero false positives
        iou = 1.0 if fp == 0 else 0.0
        dice = 1.0 if fp == 0 else 0.0
        precision = 1.0 if fp == 0 else 0.0
        recall = 1.0
        image_fp = fp > 0
    else:
        iou = tp / union if union > 0 else 0.0
        dice = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        precision = tp / pred_pos if pred_pos > 0 else 0.0
        recall = tp / gt_pos
        image_fp = False

    neg_total = fp + tn
    fpr = fp / neg_total if neg_total > 0 else 0.0

    return SegmentationMetrics(
        iou=float(iou),
        dice=float(dice),
        f1=float(dice),
        precision=float(precision),
        recall=float(recall),
        fpr=float(fpr),
        image_false_positive=bool(image_fp),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def compute_alignment_corner_rmse(
    H_est: np.ndarray,
    H_gt: np.ndarray,
    image_shape: tuple[int, int],
    margin: float = 0.0,
) -> float:
    """Compute sub-pixel Corner RMSE (px) between estimated and ground-truth homographies.

    Both ``H_est`` and ``H_gt`` must be 3x3 homography matrices in the same mapping
    direction (e.g., both template->test or both test->template).
    """
    H_est_f = np.asarray(H_est, dtype=np.float64)
    H_gt_f = np.asarray(H_gt, dtype=np.float64)
    if H_est_f.shape != (3, 3) or H_gt_f.shape != (3, 3):
        raise ValueError("H_est and H_gt must both have shape (3, 3).")

    height, width = int(image_shape[0]), int(image_shape[1])
    x0, x1 = float(margin), float(width - 1) - float(margin)
    y0, y1 = float(margin), float(height - 1) - float(margin)

    corners = np.array(
        [
            [x0, y0, 1.0],
            [x1, y0, 1.0],
            [x1, y1, 1.0],
            [x0, y1, 1.0],
        ],
        dtype=np.float64,
    ).T  # shape (3, 4)

    proj_est = H_est_f @ corners
    proj_gt = H_gt_f @ corners

    proj_est = proj_est[:2] / np.where(np.abs(proj_est[2:3]) > 1e-12, proj_est[2:3], 1e-12)
    proj_gt = proj_gt[:2] / np.where(np.abs(proj_gt[2:3]) > 1e-12, proj_gt[2:3], 1e-12)

    sq_dists = np.sum((proj_est - proj_gt) ** 2, axis=0)
    return float(np.sqrt(np.mean(sq_dists)))
