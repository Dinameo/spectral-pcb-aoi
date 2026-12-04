"""Generate 4 deterministic verification figures in docs/assets/ for Phase 5 release (0% AI/ML)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from spectral_pcb_aoi.baseline import run_ref_baseline_a1
from spectral_pcb_aoi.dataset import (
    compute_file_sha256,
    load_deeppcb_samples,
    load_mvtec_grid_samples,
)
from spectral_pcb_aoi.metrics import (
    compute_alignment_corner_rmse,
    compute_segmentation_metrics,
)
from spectral_pcb_aoi.pcb_reference_aoi import inspect_pcb_reference
from spectral_pcb_aoi.periodic_fft_aoi import inspect_periodic_surface
from spectral_pcb_aoi.synthetic import generate_pcb_pair, generate_periodic_surface


def _overlay_mask(gray: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (230, 45, 45)) -> np.ndarray:
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    out = rgb.copy()
    out[mask] = (
        (0.45 * rgb[mask] + 0.55 * np.array(color, dtype=np.float32)).astype(np.uint8)
    )
    return out


def generate_fig1_pcb_alignment_and_ablation(out_path: Path) -> None:
    """Figure 1: Sub-pixel PCB alignment + A1 vs A2 vs A3 ablation & 6-class topology overlay."""
    sample = generate_pcb_pair(
        seed=42,
        shape=(512, 512),
        tx=4.35,
        ty=-3.65,
        angle_deg=1.75,
        scale=1.008,
        illumination_gain=0.30,
        illumination_bias=22.0,
        noise_std=2.5,
    )
    res_a1_base = run_ref_baseline_a1(sample.template, sample.test)
    res_a2 = inspect_pcb_reference(sample.template, sample.test, config="A2")
    res_a3 = inspect_pcb_reference(sample.template, sample.test, config="A3")

    m_a1 = compute_segmentation_metrics(res_a1_base.mask, sample.gt_mask, valid_mask=res_a3.valid_mask)
    m_a2 = compute_segmentation_metrics(res_a2.mask, sample.gt_mask, valid_mask=res_a3.valid_mask)
    m_a3 = compute_segmentation_metrics(res_a3.mask, sample.gt_mask, valid_mask=res_a3.valid_mask)
    rmse_ecc = compute_alignment_corner_rmse(
        res_a3.alignment.H_temp_to_test, sample.H_temp_to_test, sample.template.shape
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), dpi=160)
    fig.suptitle(
        f"Reference-Based PCB AOI: Sub-Pixel Pyramid ECC (RMSE={rmse_ecc:.3f} px) & Ablation (A1 vs A2 vs A3)",
        fontsize=13,
        fontweight="bold",
    )

    axes[0, 0].imshow(sample.template, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("1. Golden Template (512×512)")

    axes[0, 1].imshow(sample.test, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("2. Perturbed Test (tx=4.35, ty=-3.65, 1.75° + Light)")

    axes[0, 2].imshow(_overlay_mask(sample.template, sample.gt_mask, (40, 200, 80)))
    axes[0, 2].set_title("3. Exact Ground-Truth Mask (6 PCB Classes)")

    axes[1, 0].imshow(_overlay_mask(sample.template, res_a1_base.mask, (230, 50, 50)))
    axes[1, 0].set_title(f"4. A1 Baseline (Trans+Otsu)\nIoU={m_a1.iou:.3f}, F1={m_a1.f1:.3f}")

    axes[1, 1].imshow(_overlay_mask(res_a2.alignment.aligned_image, res_a2.mask, (240, 150, 30)))
    axes[1, 1].set_title(f"5. A2 (+Pyramid ECC + Valid ROI)\nIoU={m_a2.iou:.3f}, F1={m_a2.f1:.3f}")

    ax_a3 = axes[1, 2]
    ax_a3.imshow(_overlay_mask(res_a3.alignment.aligned_image, res_a3.mask, (235, 45, 45)))
    for d in res_a3.defects:
        x1, y1, x2, y2 = d.bbox
        rect = patches.Rectangle((x1 - 3, y1 - 3), (x2 - x1) + 6, (y2 - y1) + 6, linewidth=1.3, edgecolor="cyan", facecolor="none")
        ax_a3.add_patch(rect)
        ax_a3.text(
            x1,
            max(12, y1 - 6),
            d.class_name,
            color="yellow",
            fontsize=7.5,
            fontweight="bold",
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.2, "edgecolor": "none"},
        )
    ax_a3.set_title(f"6. A3 Full (+Illum +Morph +Topology)\nIoU={m_a3.iou:.3f}, F1={m_a3.f1:.3f} (6/6 classes)")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_fig2_deeppcb_contact_sheet(data_root: Path, out_path: Path) -> None:
    """Figure 2: Real DeepPCB contact sheet (Template | Test | Residual | A3 vs GT Boxes)."""
    samples = load_deeppcb_samples(data_root)
    # Pick 4 diverse groups
    chosen = []
    seen_groups: set[str] = set()
    for s in samples:
        if s.group not in seen_groups and len(s.boxes) >= 3:
            chosen.append(s)
            seen_groups.add(s.group)
        if len(chosen) == 4:
            break
    if len(chosen) < 4:
        chosen = samples[:4]

    fig, axes = plt.subplots(len(chosen), 4, figsize=(15, 3.6 * len(chosen)), dpi=150)
    fig.suptitle(
        "Real DeepPCB (MIT License) Contact Sheet — Full A3 Classical Pipeline vs. Ground-Truth Boxes",
        fontsize=13,
        fontweight="bold",
    )

    col_titles = [
        "Golden Template",
        "Defective Test PCB",
        "A3 Morphological Residual",
        "A3 Detections (Red/Cyan) vs. GT (Lime)",
    ]
    for row_idx, s in enumerate(chosen):
        res = inspect_pcb_reference(s.template, s.test, config="A3", border_margin=6, min_area=10)
        axes[row_idx, 0].imshow(s.template, cmap="gray", vmin=0, vmax=255)
        axes[row_idx, 1].imshow(s.test, cmap="gray", vmin=0, vmax=255)
        axes[row_idx, 2].imshow(res.score_map, cmap="inferno")

        ax_ov = axes[row_idx, 3]
        ax_ov.imshow(_overlay_mask(res.alignment.aligned_image, res.mask, (240, 45, 45)))
        for b in s.boxes:
            rect = patches.Rectangle(
                (b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, linewidth=1.4, edgecolor="lime", facecolor="none"
            )
            ax_ov.add_patch(rect)
        for d in res.defects:
            x1, y1, x2, y2 = d.bbox
            rect = patches.Rectangle(
                (x1 - 2, y1 - 2), (x2 - x1) + 4, (y2 - y1) + 4, linewidth=1.0, edgecolor="cyan", linestyle="--", facecolor="none"
            )
            ax_ov.add_patch(rect)

        axes[row_idx, 0].set_ylabel(f"{s.sample_id}\n({s.group})", fontsize=9, fontweight="bold")
        if row_idx == 0:
            for c_idx, title in enumerate(col_titles):
                axes[0, c_idx].set_title(title, fontsize=10, fontweight="bold")

        for c_idx in range(4):
            axes[row_idx, c_idx].set_xticks([])
            axes[row_idx, c_idx].set_yticks([])

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_fig3_fft_notch_walkthrough(out_path: Path) -> None:
    """Figure 3: Step-by-step mathematical walkthrough of B2 (2D FFT Symmetric Gaussian Notch)."""
    sample = generate_periodic_surface(seed=42, shape=(512, 512), defect_free=False)
    res_b2 = inspect_periodic_surface(sample.image, config="B2")
    m_b2 = compute_segmentation_metrics(res_b2.mask, sample.gt_mask)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4.0), dpi=160)
    fig.suptitle(
        f"B2 Reference-Free 2D FFT Symmetric Gaussian Notch Walkthrough ({len(res_b2.detected_peaks)} Peak Pairs, IoU={m_b2.iou:.3f}, F1={m_b2.f1:.3f})",
        fontsize=12,
        fontweight="bold",
    )

    axes[0].imshow(sample.image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("1. Periodic Texture\n(3 Local Defects)")

    axes[1].imshow(res_b2.log_spectrum, cmap="magma")
    axes[1].set_title("2. 2D Log-FFT Spectrum\n(Reflect-Pad + Tukey)")

    axes[2].imshow(res_b2.notch_filter, cmap="viridis", vmin=0.0, vmax=1.0)
    u0, v0 = res_b2.notch_filter.shape[0] // 2, res_b2.notch_filter.shape[1] // 2
    for uk, vk in res_b2.detected_peaks:
        axes[2].plot(vk, uk, "ro", markersize=3.5, fillstyle="none")
        axes[2].plot(2 * v0 - vk, 2 * u0 - uk, "ro", markersize=3.5, fillstyle="none")
    axes[2].set_title(f"3. Auto-Detected Peaks\n& Symmetric Notch Filter")

    axes[3].imshow(res_b2.energy_map, cmap="inferno")
    axes[3].set_title("4. 2D IFFT Local RMS\nResidual Energy Map")

    axes[4].imshow(_overlay_mask(sample.image, res_b2.mask, (240, 45, 45)))
    axes[4].set_title(f"5. Final MAD + Morph Mask\n(F1={m_b2.f1:.3f})")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout(rect=(0, 0, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_fig4_mvtec_grid_contact_sheet(data_root: Path, out_path: Path) -> None:
    """Figure 4: Real MVTec AD `grid` contact sheet (Original | GT | B1 | B2) including 1 clean `good` row."""
    samples = load_mvtec_grid_samples(data_root)
    by_cat: dict[str, list] = {}
    for s in samples:
        by_cat.setdefault(s.category, []).append(s)

    # 3 defective categories + 1 clean 'good' sample
    chosen = []
    for cat in ("broken", "metal_contamination", "thread", "good"):
        if cat in by_cat and by_cat[cat]:
            chosen.append(by_cat[cat][0])

    b2_kwargs = {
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

    fig, axes = plt.subplots(len(chosen), 4, figsize=(15, 3.6 * len(chosen)), dpi=150)
    fig.suptitle(
        "Real MVTec AD `grid` (CC BY-NC-SA 4.0) Contact Sheet — B1 Spatial Baseline vs. B2 2D FFT Notch",
        fontsize=13,
        fontweight="bold",
    )

    col_titles = [
        "Original MVTec `grid`",
        "Ground-Truth Pixel Mask",
        "B1 Spatial High-Pass Baseline",
        "B2 Full 2D FFT Notch (Proposed)",
    ]

    for row_idx, s in enumerate(chosen):
        res_b1 = inspect_periodic_surface(s.image, config="B1", min_area=60)
        res_b2 = inspect_periodic_surface(s.image, config="B2", **b2_kwargs)  # type: ignore[arg-type]
        m_b1 = compute_segmentation_metrics(res_b1.mask, s.gt_mask)
        m_b2 = compute_segmentation_metrics(res_b2.mask, s.gt_mask)

        axes[row_idx, 0].imshow(s.image, cmap="gray", vmin=0, vmax=255)
        axes[row_idx, 1].imshow(_overlay_mask(s.image, s.gt_mask, (40, 210, 80)))
        axes[row_idx, 2].imshow(_overlay_mask(s.image, res_b1.mask, (240, 150, 30)))
        axes[row_idx, 3].imshow(_overlay_mask(s.image, res_b2.mask, (240, 45, 45)))

        if s.is_defect:
            axes[row_idx, 2].set_xlabel(f"IoU={m_b1.iou:.3f}, F1={m_b1.f1:.3f}", fontsize=8.5)
            axes[row_idx, 3].set_xlabel(f"IoU={m_b2.iou:.3f}, F1={m_b2.f1:.3f}", fontsize=8.5)
        else:
            axes[row_idx, 2].set_xlabel(f"Clean FPR={m_b1.fpr:.5f}", fontsize=8.5)
            axes[row_idx, 3].set_xlabel(f"Clean FPR={m_b2.fpr:.5f}", fontsize=8.5)

        axes[row_idx, 0].set_ylabel(f"{s.sample_id}\n({'defect' if s.is_defect else 'clean'})", fontsize=9, fontweight="bold")
        if row_idx == 0:
            for c_idx, title in enumerate(col_titles):
                axes[0, c_idx].set_title(title, fontsize=10, fontweight="bold")

        for c_idx in range(4):
            axes[row_idx, c_idx].set_xticks([])
            axes[row_idx, c_idx].set_yticks([])

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 4 Phase 5 verification PNG assets.")
    parser.add_argument("--data-root", default="data/real_datasets")
    parser.add_argument("--assets-dir", default="docs/assets")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    assets_dir = Path(args.assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "pcb_alignment_and_ablation.png": assets_dir / "pcb_alignment_and_ablation.png",
        "deeppcb_real_contact_sheet.png": assets_dir / "deeppcb_real_contact_sheet.png",
        "fft_notch_spectrum_walkthrough.png": assets_dir / "fft_notch_spectrum_walkthrough.png",
        "mvtec_grid_real_contact_sheet.png": assets_dir / "mvtec_grid_real_contact_sheet.png",
    }

    generate_fig1_pcb_alignment_and_ablation(outputs["pcb_alignment_and_ablation.png"])
    generate_fig2_deeppcb_contact_sheet(data_root, outputs["deeppcb_real_contact_sheet.png"])
    generate_fig3_fft_notch_walkthrough(outputs["fft_notch_spectrum_walkthrough.png"])
    generate_fig4_mvtec_grid_contact_sheet(data_root, outputs["mvtec_grid_real_contact_sheet.png"])

    hashes = {name: compute_file_sha256(path) for name, path in outputs.items()}
    print(json.dumps(hashes, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
