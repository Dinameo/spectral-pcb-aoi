"""Command-line interface for spectral-pcb-aoi."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from spectral_pcb_aoi import __version__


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
        help="Generate synthetic PCB/periodic-surface datasets with exact ground truth (Phase 2).",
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

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a test PCB/surface image against a reference or periodic model (Phase 2-3).",
    )
    inspect_parser.add_argument(
        "--template",
        help="Path to the golden reference image.",
    )
    inspect_parser.add_argument(
        "--test",
        help="Path to the test image to inspect.",
    )
    inspect_parser.add_argument(
        "--output-dir",
        default="outputs/inspect",
        help="Directory to write inspection masks and diagnostics.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate inspection accuracy and ablation metrics on synthetic or real datasets (Phase 2 & 4).",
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

    print(
        f"Command '{args.command}' is scaffolded in Phase 1 and will be implemented in upcoming phases."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
