"""Download and verify DeepPCB (MIT) and MVTec AD grid (CC BY-NC-SA 4.0) real subsets."""

from __future__ import annotations

import argparse
import json

from spectral_pcb_aoi.dataset import download_all_real_datasets


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify DeepPCB and MVTec AD grid subsets."
    )
    parser.add_argument("--data-root", default="data/real_datasets")
    parser.add_argument("--deeppcb-pairs", type=int, default=24)
    parser.add_argument("--mvtec-good", type=int, default=12)
    parser.add_argument("--mvtec-per-class", type=int, default=4)
    args = parser.parse_args()

    manifest = download_all_real_datasets(
        data_root=args.data_root,
        deeppcb_pairs=args.deeppcb_pairs,
        mvtec_good=args.mvtec_good,
        mvtec_per_class=args.mvtec_per_class,
    )
    summary = {
        "total_images": manifest["total_images"],
        "unique_image_sha256_count": manifest["unique_image_sha256_count"],
        "all_images_unique_sha256": manifest["all_images_unique_sha256"],
        "deeppcb_pairs": manifest["datasets"]["deeppcb"]["num_pairs"],
        "deeppcb_classes": manifest["datasets"]["deeppcb"]["classes_present"],
        "mvtec_grid_good": manifest["datasets"]["mvtec_grid"]["num_good"],
        "mvtec_grid_defective": manifest["datasets"]["mvtec_grid"]["num_defective"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
