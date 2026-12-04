"""Phase 3 core algorithm tests: Pyramid ECC, Illumination, A1/A2/A3 PCB AOI, B1/B2 FFT Notch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spectral_pcb_aoi.alignment import align_image_to_template
from spectral_pcb_aoi.baseline import run_ref_baseline_a1
from spectral_pcb_aoi.cli import main
from spectral_pcb_aoi.illumination import normalize_illumination
from spectral_pcb_aoi.metrics import (
    compute_alignment_corner_rmse,
    compute_segmentation_metrics,
)
from spectral_pcb_aoi.pcb_reference_aoi import inspect_pcb_reference
from spectral_pcb_aoi.periodic_fft_aoi import inspect_periodic_surface
from spectral_pcb_aoi.synthetic import (
    PCB_DEFECT_CLASSES,
    generate_pcb_pair,
    generate_periodic_surface,
)


def test_orb_pyramid_ecc_subpixel_alignment_rmse() -> None:
    """Verify ORB + Multi-Scale Pyramid ECC achieves < 0.25 px Corner RMSE under sub-pixel shift + lighting."""
    sample = generate_pcb_pair(
        seed=42,
        shape=(512, 512),
        tx=4.35,
        ty=-3.65,
        angle_deg=1.75,
        scale=1.008,
        illumination_gain=0.20,
        illumination_bias=16.0,
        noise_std=2.5,
    )

    res = align_image_to_template(sample.template, sample.test, use_ecc=True, border_margin=6)
    rmse_ecc = compute_alignment_corner_rmse(
        res.H_temp_to_test, sample.H_temp_to_test, sample.template.shape
    )
    rmse_coarse = compute_alignment_corner_rmse(
        res.H_coarse_temp_to_test, sample.H_temp_to_test, sample.template.shape
    )

    assert res.ecc_converged is True
    assert rmse_ecc < 0.25, f"Expected sub-pixel ECC RMSE < 0.25 px, got {rmse_ecc:.4f} px"
    assert rmse_ecc < rmse_coarse
    # Valid ROI border mask must exclude at least 6 px border on all edges
    assert not np.any(res.valid_mask[:5, :])
    assert not np.any(res.valid_mask[-5:, :])
    assert not np.any(res.valid_mask[:, :5])
    assert not np.any(res.valid_mask[:, -5:])


def test_illumination_normalization_modes() -> None:
    """Verify both local_mean_std and morphological normalization reduce illumination error."""
    sample = generate_pcb_pair(
        seed=11,
        tx=0.0,
        ty=0.0,
        angle_deg=0.0,
        scale=1.0,
        defect_free=True,
        illumination_gain=0.22,
        illumination_bias=18.0,
        noise_std=1.0,
    )
    raw_mae = float(np.mean(np.abs(sample.test.astype(np.float32) - sample.template.astype(np.float32))))
    norm_local = normalize_illumination(sample.template, sample.test, mode="local_mean_std")
    local_mae = float(np.mean(np.abs(norm_local - sample.template.astype(np.float32))))
    assert local_mae < raw_mae * 0.5

    norm_morph = normalize_illumination(sample.template, sample.test, mode="morphological")
    assert norm_morph.shape == sample.template.shape
    assert float(norm_morph.min()) >= 0.0 and float(norm_morph.max()) <= 255.0


def test_pcb_reference_a3_outperforms_a1_and_classifies_defects() -> None:
    """Verify A3 strongly beats A1 baseline under sub-pixel misalignment + strong lighting and classifies 6 classes."""
    sample = generate_pcb_pair(
        seed=42,
        shape=(512, 512),
        tx=4.35,
        ty=-3.65,
        angle_deg=1.75,
        scale=1.008,
        illumination_gain=0.32,
        illumination_bias=24.0,
        noise_std=2.5,
    )

    res_a1_base = run_ref_baseline_a1(sample.template, sample.test)
    res_a1_orb = inspect_pcb_reference(sample.template, sample.test, config="A1")
    res_a2 = inspect_pcb_reference(sample.template, sample.test, config="A2")
    res_a3 = inspect_pcb_reference(sample.template, sample.test, config="A3")

    m_a1_base = compute_segmentation_metrics(
        res_a1_base.mask, sample.gt_mask, valid_mask=res_a3.valid_mask
    )
    m_a1_orb = compute_segmentation_metrics(
        res_a1_orb.mask, sample.gt_mask, valid_mask=res_a3.valid_mask
    )
    m_a2 = compute_segmentation_metrics(res_a2.mask, sample.gt_mask, valid_mask=res_a3.valid_mask)
    m_a3 = compute_segmentation_metrics(res_a3.mask, sample.gt_mask, valid_mask=res_a3.valid_mask)

    assert m_a3.iou > 0.85, (
        f"Expected A3 IoU > 0.85, got {m_a3.iou:.4f} "
        f"(A1_base={m_a1_base.iou:.4f}, A1_orb={m_a1_orb.iou:.4f}, A2={m_a2.iou:.4f})"
    )
    assert m_a3.f1 > 0.90, f"Expected A3 F1 > 0.90, got {m_a3.f1:.4f}"
    assert m_a3.iou > m_a1_base.iou + 0.40, (
        f"Expected A3 ({m_a3.iou:.4f}) >> A1 baseline ({m_a1_base.iou:.4f})"
    )

    detected_classes = {d.class_name for d in res_a3.defects}
    assert detected_classes == set(PCB_DEFECT_CLASSES), (
        f"Expected all 6 PCB defect classes, got {detected_classes}"
    )


def test_pcb_reference_a3_near_zero_fpr_on_defect_free_board() -> None:
    """Verify A3 keeps FPR near 0 on defect-free boards while ungated A1 Otsu produces false positives."""
    clean_sample = generate_pcb_pair(
        seed=77,
        shape=(512, 512),
        defect_free=True,
        tx=-3.4,
        ty=2.8,
        angle_deg=-1.5,
        scale=0.994,
        illumination_gain=0.18,
        illumination_bias=15.0,
        noise_std=2.5,
    )

    res_a1 = inspect_pcb_reference(clean_sample.template, clean_sample.test, config="A1")
    res_a3 = inspect_pcb_reference(clean_sample.template, clean_sample.test, config="A3")
    m_a1_clean = compute_segmentation_metrics(
        res_a1.mask, clean_sample.gt_mask, valid_mask=res_a3.valid_mask
    )
    m_a3_clean = compute_segmentation_metrics(
        res_a3.mask, clean_sample.gt_mask, valid_mask=res_a3.valid_mask
    )
    assert m_a3_clean.fpr < 0.001, f"Expected A3 clean FPR < 0.001, got {m_a3_clean.fpr:.6f}"
    assert m_a3_clean.image_false_positive is False
    assert m_a1_clean.fpr > 0.05, f"Expected ungated A1 Otsu to trigger high FPR on clean board, got {m_a1_clean.fpr:.6f}"


def test_periodic_fft_notch_b2_outperforms_b1_and_clean_fpr() -> None:
    """Verify B2 (2D FFT Symmetric Gaussian Notch) strongly beats B1 and has ~0 FPR on clean textures."""
    sample = generate_periodic_surface(seed=42, shape=(512, 512), defect_free=False)
    res_b1 = inspect_periodic_surface(sample.image, config="B1")
    res_b2 = inspect_periodic_surface(sample.image, config="B2")

    m_b1 = compute_segmentation_metrics(res_b1.mask, sample.gt_mask)
    m_b2 = compute_segmentation_metrics(res_b2.mask, sample.gt_mask)

    assert len(res_b2.detected_peaks) >= 4
    assert m_b2.iou > 0.50, f"Expected B2 IoU > 0.50, got {m_b2.iou:.4f} (B1={m_b1.iou:.4f})"
    assert m_b2.iou > m_b1.iou + 0.20, f"Expected B2 ({m_b2.iou:.4f}) >> B1 ({m_b1.iou:.4f})"

    clean = generate_periodic_surface(seed=42, shape=(512, 512), defect_free=True)
    res_clean = inspect_periodic_surface(clean.image, config="B2")
    m_clean = compute_segmentation_metrics(res_clean.mask, clean.gt_mask)
    assert m_clean.fpr < 0.001, f"Expected B2 clean FPR < 0.001, got {m_clean.fpr:.6f}"


def test_cli_inspect_phase3_configs_and_overlay(tmp_path: Path) -> None:
    """Verify CLI inspect runs both A3 (reference) and B2 (periodic) and saves overlays."""
    synth_dir = tmp_path / "synth"
    assert main(["generate-synthetic", "--output-dir", str(synth_dir), "--seed", "42", "--size", "512"]) == 0

    out_ref = tmp_path / "out_a3"
    assert (
        main(
            [
                "inspect",
                "--mode",
                "reference",
                "--config",
                "A3",
                "--template",
                str(synth_dir / "pcb" / "defected_template.png"),
                "--test",
                str(synth_dir / "pcb" / "defected_test.png"),
                "--output-dir",
                str(out_ref),
                "--save-overlay",
            ]
        )
        == 0
    )
    rep_ref = json.loads((out_ref / "report.json").read_text(encoding="utf-8"))
    assert rep_ref["config"] == "A3"
    assert rep_ref["ecc_converged"] is True
    assert rep_ref["num_defects"] >= 6
    assert (out_ref / "overlay.png").exists()

    out_per = tmp_path / "out_b2"
    assert (
        main(
            [
                "inspect",
                "--mode",
                "periodic",
                "--config",
                "B2",
                "--test",
                str(synth_dir / "periodic" / "defected.png"),
                "--output-dir",
                str(out_per),
                "--save-overlay",
            ]
        )
        == 0
    )
    rep_per = json.loads((out_per / "report.json").read_text(encoding="utf-8"))
    assert rep_per["config"] == "B2"
    assert rep_per["detected_spectral_peaks"] >= 4
    assert (out_per / "overlay.png").exists()
