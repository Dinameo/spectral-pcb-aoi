"""Phase 4 tests: dataset parsing, SHA-256 verification, box matching, and ablation evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from spectral_pcb_aoi.cli import main
from spectral_pcb_aoi.dataset import (
    DeepPCBBox,
    compute_file_sha256,
    parse_deeppcb_annotation,
)
from spectral_pcb_aoi.eval import (
    evaluate_synthetic_benchmark,
    match_predicted_defects_to_boxes,
    save_benchmark_artifacts,
)
from spectral_pcb_aoi.pcb_reference_aoi import ClassifiedDefect

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deeppcb_annotation_parser_and_sha256(tmp_path: Path) -> None:
    """Verify DeepPCB `.txt` label parsing and deterministic SHA-256 hashing."""
    lbl = tmp_path / "sample.txt"
    lbl.write_text("10 20 40 50 1\n100 110 130 140 6\n", encoding="utf-8")

    boxes = parse_deeppcb_annotation(lbl)
    assert len(boxes) == 2
    assert boxes[0] == DeepPCBBox(10, 20, 40, 50, 1, "open")
    assert boxes[1] == DeepPCBBox(100, 110, 130, 140, 6, "pinhole")

    h1 = compute_file_sha256(lbl)
    h2 = compute_file_sha256(lbl)
    assert h1 == h2 and len(h1) == 64


def test_match_predicted_defects_to_boxes() -> None:
    """Verify 1-to-1 box matching counts TP, FP, FN, and class accuracy accurately."""
    gt = [
        DeepPCBBox(10, 10, 30, 30, 1, "open"),
        DeepPCBBox(80, 80, 100, 100, 2, "short"),
    ]
    preds = [
        ClassifiedDefect("open", "deficit", (12, 12, 28, 28), 256, (20.0, 20.0), 1, 0.5, 0.7),
        ClassifiedDefect("spur", "excess", (82, 82, 98, 98), 256, (90.0, 90.0), 0, 0.5, 0.7),
        ClassifiedDefect("spurious_copper", "excess", (200, 200, 215, 215), 225, (207.5, 207.5), 0, 0.0, 0.8),
    ]
    res = match_predicted_defects_to_boxes(preds, gt)
    assert res == {"tp": 2, "fp": 1, "fn": 0, "class_correct": 1}


def test_synthetic_eval_and_artifact_persistence(tmp_path: Path) -> None:
    """Verify synthetic evaluation runs end-to-end and writes JSON + CSV artifacts."""
    syn = evaluate_synthetic_benchmark(seeds=(42, 43), shape=(256, 256))
    paths = save_benchmark_artifacts({"synthetic": syn}, output_dir=tmp_path)

    assert paths["json"].exists()
    assert paths["pcb_csv"].exists()
    assert paths["periodic_csv"].exists()

    loaded = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert set(loaded["synthetic"]["pcb"].keys()) == {"A1", "A2", "A3"}
    assert set(loaded["synthetic"]["periodic"].keys()) == {"B1", "B2"}

    with paths["pcb_csv"].open("r", encoding="utf-8") as fh:
        pcb_rows = list(csv.DictReader(fh))
    assert len(pcb_rows) == 3

    with paths["periodic_csv"].open("r", encoding="utf-8") as fh:
        per_rows = list(csv.DictReader(fh))
    assert len(per_rows) == 2


def test_cli_evaluate_synthetic_only(tmp_path: Path) -> None:
    """Verify CLI `evaluate --synthetic-only` exits 0 and emits benchmark files."""
    out_dir = tmp_path / "bench"
    rc = main(["evaluate", "--synthetic-only", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "eval_summary.json").exists()
    assert (out_dir / "pcb_ablation.csv").exists()
    assert (out_dir / "periodic_ablation.csv").exists()


def test_committed_benchmark_artifacts_consistency() -> None:
    """Verify tracked docs/benchmarks JSON and CSV files exist and match exactly."""
    bench_dir = REPO_ROOT / "docs" / "benchmarks"
    summary_path = bench_dir / "eval_summary.json"
    pcb_csv_path = bench_dir / "pcb_ablation.csv"
    per_csv_path = bench_dir / "periodic_ablation.csv"

    assert summary_path.exists()
    assert pcb_csv_path.exists()
    assert per_csv_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "synthetic" in summary
    assert "deeppcb" in summary
    assert "mvtec_grid" in summary
    assert summary["real_dataset_provenance"]["all_images_unique_sha256"] is True

    with pcb_csv_path.open("r", encoding="utf-8") as fh:
        pcb_rows = list(csv.DictReader(fh))
    assert len(pcb_rows) == 6  # 3 synthetic + 3 real deeppcb

    with per_csv_path.open("r", encoding="utf-8") as fh:
        per_rows = list(csv.DictReader(fh))
    assert len(per_rows) == 4  # 2 synthetic + 2 real mvtec_grid
