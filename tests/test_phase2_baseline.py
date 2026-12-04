"""Phase 2 tests: synthetic ground-truth generators, metrics, and A1/B1 baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spectral_pcb_aoi.baseline import run_periodic_baseline_b1, run_ref_baseline_a1
from spectral_pcb_aoi.cli import main
from spectral_pcb_aoi.metrics import (
    compute_alignment_corner_rmse,
    compute_segmentation_metrics,
)
from spectral_pcb_aoi.synthetic import (
    PCB_DEFECT_CLASSES,
    build_homography_matrix,
    generate_pcb_pair,
    generate_periodic_surface,
)


def test_pcb_synthetic_generator_determinism_and_all_six_classes() -> None:
    """Verify PCB synthetic generator is deterministic and produces all 6 defect classes."""
    s1 = generate_pcb_pair(seed=123, shape=(512, 512))
    s2 = generate_pcb_pair(seed=123, shape=(512, 512))

    assert np.array_equal(s1.template, s2.template)
    assert np.array_equal(s1.test, s2.test)
    assert np.array_equal(s1.gt_mask, s2.gt_mask)
    assert np.allclose(s1.H_temp_to_test, s2.H_temp_to_test)
    assert np.allclose(s1.H_temp_to_test @ s1.H_test_to_temp, np.eye(3), atol=1e-9)

    found_classes = {ann.class_name for ann in s1.annotations}
    assert found_classes == set(PCB_DEFECT_CLASSES)
    assert int(np.count_nonzero(s1.gt_mask)) > 100


def test_pcb_synthetic_defect_free_mode() -> None:
    """Verify defect-free PCB sample has empty ground-truth mask and annotations."""
    sample = generate_pcb_pair(seed=7, defect_free=True)
    assert sample.defect_free is True
    assert sample.annotations == []
    assert int(np.count_nonzero(sample.gt_mask)) == 0


def test_periodic_synthetic_generator_determinism_and_defect_free() -> None:
    """Verify periodic texture generator produces deterministic defected and good samples."""
    p1 = generate_periodic_surface(seed=99, defect_free=False)
    p2 = generate_periodic_surface(seed=99, defect_free=False)
    assert np.array_equal(p1.image, p2.image)
    assert np.array_equal(p1.gt_mask, p2.gt_mask)
    assert len(p1.annotations) == 3
    assert int(np.count_nonzero(p1.gt_mask)) > 200

    p_good = generate_periodic_surface(seed=99, defect_free=True)
    assert p_good.annotations == []
    assert int(np.count_nonzero(p_good.gt_mask)) == 0


def test_metrics_segmentation_and_corner_rmse() -> None:
    """Verify IoU, Dice/F1, Precision, Recall, FPR, and Alignment Corner RMSE calculations."""
    gt = np.zeros((20, 20), dtype=bool)
    pred = np.zeros((20, 20), dtype=bool)
    gt[2:6, 2:6] = True  # 16 px
    pred[4:8, 2:6] = True  # 16 px, overlap 8 px

    m = compute_segmentation_metrics(pred, gt)
    assert m.tp == 8
    assert m.fp == 8
    assert m.fn == 8
    assert m.tn == 400 - 24
    assert m.iou == pytest.approx(8 / 24)
    assert m.dice == pytest.approx(16 / 32)
    assert m.f1 == pytest.approx(0.5)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.fpr == pytest.approx(8 / (8 + 376))
    assert m.image_false_positive is False

    # Defect-free FPR check
    empty_gt = np.zeros((20, 20), dtype=bool)
    m_clean = compute_segmentation_metrics(empty_gt, empty_gt)
    assert m_clean.fpr == 0.0
    assert m_clean.image_false_positive is False
    assert m_clean.iou == 1.0

    m_fp = compute_segmentation_metrics(pred, empty_gt)
    assert m_fp.fpr == pytest.approx(16 / 400)
    assert m_fp.image_false_positive is True

    # Corner RMSE exact check for pure translation shift of (3, 4) -> RMSE = 5.0
    H_id = np.eye(3, dtype=np.float64)
    H_shift = build_homography_matrix((100, 100), tx=3.0, ty=4.0)
    assert compute_alignment_corner_rmse(H_shift, H_id, (100, 100)) == pytest.approx(5.0)
    assert compute_alignment_corner_rmse(H_shift, H_shift, (100, 100)) == pytest.approx(0.0)


def test_baselines_a1_and_b1_run_and_cli_integration(tmp_path: Path) -> None:
    """Verify A1 and B1 baselines execute cleanly and CLI generate-synthetic + inspect work."""
    pcb = generate_pcb_pair(seed=42, tx=0.0, ty=0.0, angle_deg=0.0, scale=1.0, illumination_gain=0.0, illumination_bias=0.0, noise_std=1.0)
    res_a1 = run_ref_baseline_a1(pcb.template, pcb.test, use_translation_align=False)
    assert res_a1.config_name == "A1"
    assert res_a1.mask.shape == pcb.template.shape
    metrics_a1 = compute_segmentation_metrics(res_a1.mask, pcb.gt_mask)
    assert metrics_a1.recall > 0.7

    periodic = generate_periodic_surface(seed=42, defect_free=False)
    res_b1 = run_periodic_baseline_b1(periodic.image)
    assert res_b1.config_name == "B1"
    assert res_b1.mask.shape == periodic.image.shape

    # End-to-end CLI generate-synthetic + inspect
    synth_dir = tmp_path / "synth"
    assert main(["generate-synthetic", "--output-dir", str(synth_dir), "--seed", "42", "--size", "256"]) == 0
    assert (synth_dir / "manifest.json").exists()

    out_ref = tmp_path / "inspect_ref"
    assert (
        main(
            [
                "inspect",
                "--mode",
                "reference",
                "--template",
                str(synth_dir / "pcb" / "defected_template.png"),
                "--test",
                str(synth_dir / "pcb" / "defected_test.png"),
                "--output-dir",
                str(out_ref),
            ]
        )
        == 0
    )
    report_ref = json.loads((out_ref / "report.json").read_text(encoding="utf-8"))
    assert report_ref["mode"] == "reference"
    assert (out_ref / "defect_mask.png").exists()

    out_per = tmp_path / "inspect_per"
    assert (
        main(
            [
                "inspect",
                "--mode",
                "periodic",
                "--test",
                str(synth_dir / "periodic" / "defected.png"),
                "--output-dir",
                str(out_per),
            ]
        )
        == 0
    )
    report_per = json.loads((out_per / "report.json").read_text(encoding="utf-8"))
    assert report_per["mode"] == "periodic"
    assert (out_per / "defect_mask.png").exists()
