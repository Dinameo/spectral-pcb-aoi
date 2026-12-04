"""Command-line interface for spectral-pcb-aoi."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import cv2
import numpy as np

from spectral_pcb_aoi import __version__
from spectral_pcb_aoi.eval import run_full_evaluation
from spectral_pcb_aoi.pcb_reference_aoi import inspect_pcb_reference
from spectral_pcb_aoi.periodic_fft_aoi import inspect_periodic_surface
from spectral_pcb_aoi.synthetic import save_synthetic_dataset


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="spectral-pcb-aoi",
        description=(
            "Classical Computer Vision & 2D Spectral Processing for PCB and "
            "periodic surface AOI (0% AI/ML/DL)."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show package version and exit.",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    synth_parser = subparsers.add_parser(
        "generate-synthetic",
        help="Generate synthetic PCB/periodic-surface datasets with exact ground truth.",
    )
    synth_parser.add_argument(
        "--output-dir",
        default="outputs/synthetic",
        help="Directory where synthetic images and masks will be saved.",
    )
    synth_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation.",
    )
    synth_parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Square image resolution (pixels).",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a test PCB/surface image against a reference or periodic model.",
    )
    inspect_parser.add_argument(
        "--mode",
        choices=("reference", "periodic"),
        default=None,
        help="Inspection branch: 'reference' (PCB template) or 'periodic' (ref-free texture).",
    )
    inspect_parser.add_argument(
        "--config",
        choices=("A1", "A2", "A3", "B1", "B2"),
        default=None,
        help="Algorithm config (default: A3 for reference mode, B2 for periodic mode).",
    )
    inspect_parser.add_argument(
        "--template",
        help="Path to the golden reference image (required for reference mode).",
    )
    inspect_parser.add_argument(
        "--test",
        required=True,
        help="Path to the test image to inspect.",
    )
    inspect_parser.add_argument(
        "--output-dir",
        default="outputs/inspect",
        help="Directory to write inspection masks, optional overlay, and JSON report.",
    )
    inspect_parser.add_argument(
        "--save-overlay",
        action="store_true",
        help="Save a color defect overlay image alongside defect_mask.png.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate inspection accuracy and ablation metrics on synthetic and real datasets.",
    )
    eval_parser.add_argument(
        "--data-root",
        default="data/real_datasets",
        help="Path to downloaded real datasets directory (DeepPCB + MVTec grid).",
    )
    eval_parser.add_argument(
        "--output-dir",
        default="docs/benchmarks",
        help="Directory to write eval_summary.json, pcb_ablation.csv, and periodic_ablation.csv.",
    )
    eval_parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Run only the synthetic benchmark without requiring downloaded real datasets.",
    )

    return parser


def _render_overlay(base_gray: np.ndarray, defect_mask: np.ndarray, bboxes: Sequence[tuple[int, int, int, int]]) -> np.ndarray:
    overlay = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)
    red_tint = overlay.copy()
    red_tint[defect_mask] = (0, 0, 255)
    blended = cv2.addWeighted(overlay, 0.55, red_tint, 0.45, 0.0)
    for x1, y1, x2, y2 in bboxes:
        cv2.rectangle(blended, (x1, y1), (x2, y2), (0, 255, 255), 1)
    return blended


def _cmd_generate_synthetic(args: argparse.Namespace) -> int:
    manifest = save_synthetic_dataset(
        output_dir=args.output_dir,
        seed=args.seed,
        shape=(args.size, args.size),
    )
    print(
        f"Generated synthetic dataset in '{args.output_dir}' "
        f"(seed={manifest['seed']}, shape={manifest['shape']})."
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    mode = args.mode or ("reference" if args.template else "periodic")
    test_img = cv2.imread(args.test, cv2.IMREAD_GRAYSCALE)
    if test_img is None:
        raise FileNotFoundError(f"Could not read test image: {args.test}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "reference":
        if not args.template:
            raise ValueError("--template is required when --mode=reference.")
        template_img = cv2.imread(args.template, cv2.IMREAD_GRAYSCALE)
        if template_img is None:
            raise FileNotFoundError(f"Could not read template image: {args.template}")
        cfg = args.config or "A3"
        result = inspect_pcb_reference(template_img, test_img, config=cfg)
        mask = result.mask
        bboxes = [d.bbox for d in result.defects]
        base_vis = result.alignment.aligned_image
        report = {
            "mode": mode,
            "config": result.config_name,
            "orb_inliers": result.alignment.orb_inliers,
            "ecc_converged": result.alignment.ecc_converged,
            "threshold_excess": round(result.threshold_excess, 3),
            "threshold_deficit": round(result.threshold_deficit, 3),
            "num_defects": len(result.defects),
            "defect_pixels": int(np.count_nonzero(mask)),
            "runtime_ms": round(result.runtime_ms, 3),
            "defects": [d.to_dict() for d in result.defects],
        }
    else:
        cfg = args.config or "B2"
        result_p = inspect_periodic_surface(test_img, config=cfg)
        mask = result_p.mask
        bboxes = [c.bbox for c in result_p.components]
        base_vis = test_img
        report = {
            "mode": mode,
            "config": result_p.config_name,
            "detected_spectral_peaks": len(result_p.detected_peaks),
            "threshold": round(result_p.threshold, 3),
            "num_defects": len(result_p.components),
            "defect_pixels": int(np.count_nonzero(mask)),
            "runtime_ms": round(result_p.runtime_ms, 3),
            "defects": [c.to_dict() for c in result_p.components],
        }

    cv2.imwrite(str(out_dir / "defect_mask.png"), mask.astype(np.uint8) * 255)
    if args.save_overlay:
        cv2.imwrite(str(out_dir / "overlay.png"), _render_overlay(base_vis, mask, bboxes))

    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"spectral-pcb-aoi {__version__}")
        return 0

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "generate-synthetic":
        return _cmd_generate_synthetic(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "evaluate":
        summary = run_full_evaluation(
            data_root=args.data_root,
            output_dir=args.output_dir,
            include_real=not args.synthetic_only,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
