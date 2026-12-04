"""Quantitative evaluation and ablation benchmark suite for spectral-pcb-aoi (0% AI/ML)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from spectral_pcb_aoi.dataset import (
    DeepPCBBox,
    DeepPCBSample,
    MVTecGridSample,
    load_deeppcb_samples,
    load_mvtec_grid_samples,
)
from spectral_pcb_aoi.metrics import (
    compute_alignment_corner_rmse,
    compute_segmentation_metrics,
)
from spectral_pcb_aoi.pcb_reference_aoi import ClassifiedDefect, inspect_pcb_reference
from spectral_pcb_aoi.periodic_fft_aoi import inspect_periodic_surface
from spectral_pcb_aoi.synthetic import (
    build_homography_matrix,
    generate_pcb_pair,
    generate_periodic_surface,
)


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def _box_center_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int], pad: int = 4) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def match_predicted_defects_to_boxes(
    pred_defects: Sequence[ClassifiedDefect],
    gt_boxes: Sequence[DeepPCBBox],
    iou_threshold: float = 0.10,
) -> dict[str, int]:
    """Match predicted defect components to DeepPCB ground-truth boxes (IoU or center-hit)."""
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    class_correct = 0

    for p_idx, pred in enumerate(pred_defects):
        best_g = -1
        best_score = -1.0
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx in matched_gt:
                continue
            gt_b = (gt.x1, gt.y1, gt.x2, gt.y2)
            iou = _box_iou(pred.bbox, gt_b)
            center_hit = _box_center_inside(pred.bbox, gt_b, pad=4) or _box_center_inside(gt_b, pred.bbox, pad=4)
            if iou >= iou_threshold or center_hit:
                score = iou + (0.5 if center_hit else 0.0)
                if score > best_score:
                    best_score = score
                    best_g = g_idx
        if best_g >= 0:
            matched_gt.add(best_g)
            matched_pred.add(p_idx)
            if pred.class_name == gt_boxes[best_g].class_name:
                class_correct += 1

    tp = len(matched_gt)
    fp = len(pred_defects) - len(matched_pred)
    fn = len(gt_boxes) - len(matched_gt)
    return {"tp": tp, "fp": fp, "fn": fn, "class_correct": class_correct}


def _perturb_real_pcb_template(
    template: np.ndarray,
    seed: int,
    tx: float = 4.2,
    ty: float = -3.5,
    angle_deg: float = 1.6,
    scale: float = 1.006,
    illumination_gain: float = 0.16,
    illumination_bias: float = 12.0,
    noise_std: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a semi-synthetic clean perturbed board from a real DeepPCB template with exact H_gt."""
    rng = np.random.default_rng(seed)
    h, w = template.shape
    H_gt = build_homography_matrix((h, w), tx=tx, ty=ty, angle_deg=angle_deg, scale=scale)
    warped = cv2.warpPerspective(
        template.astype(np.float32),
        H_gt,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / max(w - 1, 1)) * 2.0 - 1.0
    yn = (yy / max(h - 1, 1)) * 2.0 - 1.0
    lit = warped * (1.0 + illumination_gain * (0.6 * xn - 0.5 * yn)) + illumination_bias * (0.5 * yn)
    if noise_std > 0:
        lit = lit + rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
    return np.clip(lit, 0.0, 255.0).astype(np.uint8), H_gt


def evaluate_synthetic_benchmark(
    seeds: Sequence[int] = (42, 43, 44, 45, 46, 47),
    shape: tuple[int, int] = (512, 512),
) -> dict[str, object]:
    """Run multi-seed synthetic benchmarks for both PCB (A1-A3) and Periodic (B1-B2) branches."""
    pcb_results: dict[str, dict[str, float]] = {}
    for cfg in ("A1", "A2", "A3"):
        ious, f1s, precs, recs, rmses, runtimes = [], [], [], [], [], []
        clean_fprs, clean_img_fps = [], []
        cls_correct_total = 0
        cls_total = 0

        for idx, s in enumerate(seeds):
            sample = generate_pcb_pair(
                seed=s,
                shape=shape,
                tx=3.8 + 0.3 * idx,
                ty=-3.2 - 0.25 * idx,
                angle_deg=1.4 + 0.15 * idx,
                scale=1.006,
                illumination_gain=0.25,
                illumination_bias=18.0,
                noise_std=2.5,
            )
            res = inspect_pcb_reference(sample.template, sample.test, config=cfg)
            m = compute_segmentation_metrics(res.mask, sample.gt_mask, valid_mask=res.valid_mask)
            rmse = compute_alignment_corner_rmse(
                res.alignment.H_temp_to_test, sample.H_temp_to_test, sample.template.shape
            )
            ious.append(m.iou)
            f1s.append(m.f1)
            precs.append(m.precision)
            recs.append(m.recall)
            rmses.append(rmse)
            runtimes.append(res.runtime_ms)

            if cfg == "A3":
                gt_boxes = [
                    DeepPCBBox(a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3], 0, a.class_name)
                    for a in sample.annotations
                ]
                match = match_predicted_defects_to_boxes(res.defects, gt_boxes)
                cls_correct_total += match["class_correct"]
                cls_total += match["tp"]

            clean = generate_pcb_pair(
                seed=s + 100,
                shape=shape,
                defect_free=True,
                tx=-3.4,
                ty=2.8,
                angle_deg=-1.5,
                scale=0.994,
                illumination_gain=0.20,
                illumination_bias=16.0,
                noise_std=2.5,
            )
            res_c = inspect_pcb_reference(clean.template, clean.test, config=cfg)
            mc = compute_segmentation_metrics(res_c.mask, clean.gt_mask, valid_mask=res_c.valid_mask)
            clean_fprs.append(mc.fpr)
            clean_img_fps.append(1.0 if mc.image_false_positive else 0.0)

        pcb_results[cfg] = {
            "num_defected": len(seeds),
            "num_clean": len(seeds),
            "align_rmse_px": round(float(np.mean(rmses)), 4),
            "pixel_iou": round(float(np.mean(ious)), 4),
            "pixel_dice_f1": round(float(np.mean(f1s)), 4),
            "pixel_precision": round(float(np.mean(precs)), 4),
            "pixel_recall": round(float(np.mean(recs)), 4),
            "clean_pixel_fpr": round(float(np.mean(clean_fprs)), 6),
            "clean_image_fpr": round(float(np.mean(clean_img_fps)), 4),
            "six_class_accuracy": round(cls_correct_total / max(cls_total, 1), 4) if cfg == "A3" else 0.0,
            "runtime_ms": round(float(np.mean(runtimes)), 2),
        }

    periodic_results: dict[str, dict[str, float]] = {}
    for cfg in ("B1", "B2"):
        ious, f1s, precs, recs, runtimes = [], [], [], [], []
        clean_fprs, clean_img_fps = [], []
        for s in seeds:
            sample = generate_periodic_surface(seed=s, shape=shape, defect_free=False)
            res = inspect_periodic_surface(sample.image, config=cfg)
            m = compute_segmentation_metrics(res.mask, sample.gt_mask)
            ious.append(m.iou)
            f1s.append(m.f1)
            precs.append(m.precision)
            recs.append(m.recall)
            runtimes.append(res.runtime_ms)

            clean = generate_periodic_surface(seed=s + 100, shape=shape, defect_free=True)
            res_c = inspect_periodic_surface(clean.image, config=cfg)
            mc = compute_segmentation_metrics(res_c.mask, clean.gt_mask)
            clean_fprs.append(mc.fpr)
            clean_img_fps.append(1.0 if mc.image_false_positive else 0.0)

        periodic_results[cfg] = {
            "num_defected": len(seeds),
            "num_clean": len(seeds),
            "pixel_iou": round(float(np.mean(ious)), 4),
            "pixel_dice_f1": round(float(np.mean(f1s)), 4),
            "pixel_precision": round(float(np.mean(precs)), 4),
            "pixel_recall": round(float(np.mean(recs)), 4),
            "clean_pixel_fpr": round(float(np.mean(clean_fprs)), 6),
            "clean_image_fpr": round(float(np.mean(clean_img_fps)), 4),
            "runtime_ms": round(float(np.mean(runtimes)), 2),
        }

    return {"pcb": pcb_results, "periodic": periodic_results}


def evaluate_deeppcb_benchmark(
    samples: Sequence[DeepPCBSample],
    clean_eval_count: int = 12,
) -> dict[str, dict[str, float]]:
    """Evaluate A1, A2, A3 on real DeepPCB pairs (box-level + clean semi-synthetic FPR/RMSE)."""
    results: dict[str, dict[str, float]] = {}
    clean_subset = samples[: min(clean_eval_count, len(samples))]

    for cfg in ("A1", "A2", "A3"):
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_cls_ok = 0
        pix_in_gt_sum = 0
        pix_pred_sum = 0
        runtimes: list[float] = []

        for sample in samples:
            res = inspect_pcb_reference(
                sample.template,
                sample.test,
                config=cfg,
                border_margin=6,
                min_area=10,
            )
            runtimes.append(res.runtime_ms)
            match = match_predicted_defects_to_boxes(res.defects, sample.boxes)
            total_tp += match["tp"]
            total_fp += match["fp"]
            total_fn += match["fn"]
            total_cls_ok += match["class_correct"]

            gt_union = np.zeros(sample.template.shape, dtype=bool)
            for b in sample.boxes:
                gt_union[max(0, b.y1) : b.y2, max(0, b.x1) : b.x2] = True
            pred_b = res.mask & res.valid_mask
            pix_pred_sum += int(np.count_nonzero(pred_b))
            pix_in_gt_sum += int(np.count_nonzero(pred_b & gt_union))

        box_prec = total_tp / max(total_tp + total_fp, 1)
        box_rec = total_tp / max(total_tp + total_fn, 1)
        box_f1 = (2.0 * box_prec * box_rec / (box_prec + box_rec)) if (box_prec + box_rec) > 0 else 0.0
        pix_prec_in_gt = pix_in_gt_sum / max(pix_pred_sum, 1)
        cls_acc = total_cls_ok / max(total_tp, 1) if cfg == "A3" else 0.0

        # Clean perturbed real DeepPCB templates for sub-pixel RMSE & FPR measurement
        clean_fprs: list[float] = []
        clean_img_fps: list[float] = []
        rmses: list[float] = []
        for idx, sample in enumerate(clean_subset):
            pert_img, H_gt = _perturb_real_pcb_template(
                sample.template,
                seed=500 + idx,
                tx=3.5 + 0.2 * idx,
                ty=-2.8 - 0.15 * idx,
                angle_deg=1.5 if idx % 2 == 0 else -1.5,
                scale=1.005,
                illumination_gain=0.14,
                illumination_bias=10.0,
                noise_std=2.0,
            )
            res_c = inspect_pcb_reference(sample.template, pert_img, config=cfg, border_margin=6, min_area=10)
            rmse = compute_alignment_corner_rmse(
                res_c.alignment.H_temp_to_test, H_gt, sample.template.shape
            )
            empty_gt = np.zeros(sample.template.shape, dtype=bool)
            mc = compute_segmentation_metrics(res_c.mask, empty_gt, valid_mask=res_c.valid_mask)
            rmses.append(rmse)
            clean_fprs.append(mc.fpr)
            clean_img_fps.append(1.0 if mc.image_false_positive else 0.0)

        results[cfg] = {
            "num_pairs": len(samples),
            "num_gt_boxes": total_tp + total_fn,
            "box_tp": total_tp,
            "box_fp": total_fp,
            "box_fn": total_fn,
            "box_precision": round(float(box_prec), 4),
            "box_recall": round(float(box_rec), 4),
            "box_f1": round(float(box_f1), 4),
            "pixel_precision_in_gt_boxes": round(float(pix_prec_in_gt), 4),
            "six_class_accuracy": round(float(cls_acc), 4),
            "semi_synth_align_rmse_px": round(float(np.mean(rmses)), 4),
            "clean_pixel_fpr": round(float(np.mean(clean_fprs)), 6),
            "clean_image_fpr": round(float(np.mean(clean_img_fps)), 4),
            "runtime_ms": round(float(np.mean(runtimes)), 2),
        }
    return results


def evaluate_mvtec_grid_benchmark(
    samples: Sequence[MVTecGridSample],
    b2_params: dict[str, float | int | str] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate B1 (Spatial High-Pass) vs B2 (2D FFT Symmetric Gaussian Notch) on real MVTec `grid`."""
    defective = [s for s in samples if s.is_defect]
    good = [s for s in samples if not s.is_defect]

    # Scientifically tuned classical DSP defaults for 1024x1024 metal wire mesh (MVTec grid)
    eff_b2: dict[str, float | int | str] = {
        "window_type": "tukey",
        "tukey_alpha": 0.25,
        "notch_radius": 16.0,
        "peak_k": 3.0,
        "max_peaks": 180,
        "energy_sigma": 6.5,
        "energy_mad_k": 5.5,
        "energy_floor": 11.0,
        "border_margin": 20,
        "min_area": 80,
    }
    if b2_params:
        eff_b2.update(b2_params)

    results: dict[str, dict[str, float]] = {}
    for cfg in ("B1", "B2"):
        ious, f1s, precs, recs, runtimes = [], [], [], [], []
        img_hits = 0
        for s in defective:
            if cfg == "B1":
                res = inspect_periodic_surface(s.image, config="B1", min_area=60)
            else:
                res = inspect_periodic_surface(s.image, config="B2", **eff_b2)  # type: ignore[arg-type]
            m = compute_segmentation_metrics(res.mask, s.gt_mask)
            ious.append(m.iou)
            f1s.append(m.f1)
            precs.append(m.precision)
            recs.append(m.recall)
            runtimes.append(res.runtime_ms)
            if m.tp > 0:
                img_hits += 1

        clean_fprs, clean_img_fps = [], []
        for s in good:
            if cfg == "B1":
                res_c = inspect_periodic_surface(s.image, config="B1", min_area=60)
            else:
                res_c = inspect_periodic_surface(s.image, config="B2", **eff_b2)  # type: ignore[arg-type]
            mc = compute_segmentation_metrics(res_c.mask, s.gt_mask)
            clean_fprs.append(mc.fpr)
            clean_img_fps.append(1.0 if mc.image_false_positive else 0.0)

        results[cfg] = {
            "num_defective": len(defective),
            "num_good": len(good),
            "pixel_iou": round(float(np.mean(ious)), 4),
            "pixel_dice_f1": round(float(np.mean(f1s)), 4),
            "pixel_precision": round(float(np.mean(precs)), 4),
            "pixel_recall": round(float(np.mean(recs)), 4),
            "image_defect_recall": round(img_hits / max(len(defective), 1), 4),
            "clean_pixel_fpr": round(float(np.mean(clean_fprs)), 6),
            "clean_image_fpr": round(float(np.mean(clean_img_fps)), 4),
            "runtime_ms": round(float(np.mean(runtimes)), 2),
        }
    return results


def save_benchmark_artifacts(
    summary: dict[str, object],
    output_dir: str | Path = "docs/benchmarks",
) -> dict[str, Path]:
    """Persist ``eval_summary.json``, ``pcb_ablation.csv``, and ``periodic_ablation.csv``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "eval_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 1. PCB Ablation CSV (Synthetic + Real DeepPCB)
    pcb_csv = out / "pcb_ablation.csv"
    pcb_fields = [
        "dataset",
        "config",
        "align_rmse_px",
        "primary_f1",
        "primary_precision",
        "primary_recall",
        "pixel_iou_or_gt_prec",
        "six_class_accuracy",
        "clean_pixel_fpr",
        "clean_image_fpr",
        "runtime_ms",
    ]
    with pcb_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=pcb_fields)
        writer.writeheader()
        syn_pcb = summary["synthetic"]["pcb"]  # type: ignore[index]
        for cfg in ("A1", "A2", "A3"):
            r = syn_pcb[cfg]
            writer.writerow(
                {
                    "dataset": "synthetic_pcb",
                    "config": cfg,
                    "align_rmse_px": r["align_rmse_px"],
                    "primary_f1": r["pixel_dice_f1"],
                    "primary_precision": r["pixel_precision"],
                    "primary_recall": r["pixel_recall"],
                    "pixel_iou_or_gt_prec": r["pixel_iou"],
                    "six_class_accuracy": r["six_class_accuracy"],
                    "clean_pixel_fpr": r["clean_pixel_fpr"],
                    "clean_image_fpr": r["clean_image_fpr"],
                    "runtime_ms": r["runtime_ms"],
                }
            )
        if "deeppcb" in summary:
            real_pcb = summary["deeppcb"]  # type: ignore[index]
            for cfg in ("A1", "A2", "A3"):
                r = real_pcb[cfg]
                writer.writerow(
                    {
                        "dataset": "real_deeppcb",
                        "config": cfg,
                        "align_rmse_px": r["semi_synth_align_rmse_px"],
                        "primary_f1": r["box_f1"],
                        "primary_precision": r["box_precision"],
                        "primary_recall": r["box_recall"],
                        "pixel_iou_or_gt_prec": r["pixel_precision_in_gt_boxes"],
                        "six_class_accuracy": r["six_class_accuracy"],
                        "clean_pixel_fpr": r["clean_pixel_fpr"],
                        "clean_image_fpr": r["clean_image_fpr"],
                        "runtime_ms": r["runtime_ms"],
                    }
                )

    # 2. Periodic Ablation CSV (Synthetic + Real MVTec grid)
    per_csv = out / "periodic_ablation.csv"
    per_fields = [
        "dataset",
        "config",
        "pixel_iou",
        "pixel_dice_f1",
        "pixel_precision",
        "pixel_recall",
        "clean_pixel_fpr",
        "clean_image_fpr",
        "runtime_ms",
    ]
    with per_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=per_fields)
        writer.writeheader()
        syn_per = summary["synthetic"]["periodic"]  # type: ignore[index]
        for cfg in ("B1", "B2"):
            r = syn_per[cfg]
            writer.writerow(
                {
                    "dataset": "synthetic_periodic",
                    "config": cfg,
                    "pixel_iou": r["pixel_iou"],
                    "pixel_dice_f1": r["pixel_dice_f1"],
                    "pixel_precision": r["pixel_precision"],
                    "pixel_recall": r["pixel_recall"],
                    "clean_pixel_fpr": r["clean_pixel_fpr"],
                    "clean_image_fpr": r["clean_image_fpr"],
                    "runtime_ms": r["runtime_ms"],
                }
            )
        if "mvtec_grid" in summary:
            real_per = summary["mvtec_grid"]  # type: ignore[index]
            for cfg in ("B1", "B2"):
                r = real_per[cfg]
                writer.writerow(
                    {
                        "dataset": "real_mvtec_grid",
                        "config": cfg,
                        "pixel_iou": r["pixel_iou"],
                        "pixel_dice_f1": r["pixel_dice_f1"],
                        "pixel_precision": r["pixel_precision"],
                        "pixel_recall": r["pixel_recall"],
                        "clean_pixel_fpr": r["clean_pixel_fpr"],
                        "clean_image_fpr": r["clean_image_fpr"],
                        "runtime_ms": r["runtime_ms"],
                    }
                )

    return {"json": json_path, "pcb_csv": pcb_csv, "periodic_csv": per_csv}


def run_full_evaluation(
    data_root: str | Path = "data/real_datasets",
    output_dir: str | Path = "docs/benchmarks",
    include_real: bool = True,
) -> dict[str, object]:
    """Run all Phase 4 benchmarks and persist JSON + CSV artifacts."""
    summary: dict[str, object] = {
        "synthetic": evaluate_synthetic_benchmark(),
    }
    root = Path(data_root)
    if include_real and (root / "manifest.json").exists():
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        summary["real_dataset_provenance"] = {
            "total_images": manifest["total_images"],
            "unique_image_sha256_count": manifest["unique_image_sha256_count"],
            "all_images_unique_sha256": manifest["all_images_unique_sha256"],
            "deeppcb_pairs": manifest["datasets"]["deeppcb"]["num_pairs"],
            "deeppcb_license": manifest["datasets"]["deeppcb"]["license"],
            "mvtec_grid_good": manifest["datasets"]["mvtec_grid"]["num_good"],
            "mvtec_grid_defective": manifest["datasets"]["mvtec_grid"]["num_defective"],
            "mvtec_grid_license": manifest["datasets"]["mvtec_grid"]["license"],
        }
        deeppcb_samples = load_deeppcb_samples(root)
        mvtec_samples = load_mvtec_grid_samples(root)
        summary["deeppcb"] = evaluate_deeppcb_benchmark(deeppcb_samples)
        summary["mvtec_grid"] = evaluate_mvtec_grid_benchmark(mvtec_samples)

    save_benchmark_artifacts(summary, output_dir=output_dir)
    return summary
