"""Command-line interface for spectral-pcb-aoi."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import cv2
import numpy as np

from spectral_pcb_aoi import __version__
from spectral_pcb_aoi.baseline import run_periodic_baseline_b1, run_ref_baseline_a1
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
        help="Directory to write inspection masks and diagnostics.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate inspection accuracy and ablation metrics on synthetic or real datasets (Phase 4).",
    )
    eval_parser.add_argument(
        "--dataset-dir",
        help="Path to dataset directory containing images and ground-truth masks.",
    )
    eval_parser.add_argument(
        "--output-json",
        default="outputs/eval_report.json",
        help="Path to save the quantitative evaluation report.",
    )

    return parser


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
        result = run_ref_baseline_a1(template_img, test_img)
    else:
        result = run_periodic_baseline_b1(test_img)

    mask_path = out_dir / "defect_mask.png"
    cv2.imwrite(str(mask_path), result.mask.astype(np.uint8) * 255)
    report = {
        "mode": mode,
        "config": result.config_name,
        "threshold": result.threshold,
        "num_components": len(result.components),
        "defect_pixels": int(np.count_nonzero(result.mask)),
        "runtime_ms": round(result.runtime_ms, 3),
        "components": [c.to_dict() for c in result.components],
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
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

    print(
        f"Command '{args.command}' is scaffolded and will be expanded in Phase 4."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
