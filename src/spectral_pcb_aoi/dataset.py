"""Real open-dataset downloaders, loaders, and SHA-256 provenance verification (0% AI/ML).

Datasets supported (verified HTTP 200, open licenses, downloaded at runtime into gitignored data/):
1. DeepPCB (tangsanli5201/DeepPCB) — MIT License
2. MVTec AD `grid` subset (foersben/mvtec-ad mirror) — CC BY-NC-SA 4.0
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import urllib.request

import cv2
import numpy as np

DEEPPCB_RAW_BASE = "https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/PCBData"
MVTEC_GRID_RAW_BASE = "https://huggingface.co/datasets/foersben/mvtec-ad/resolve/main/grid"

DEEPPCB_CLASS_MAP: dict[int, str] = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "spurious_copper",
    6: "pinhole",
}

MVTEC_GRID_DEFECT_CLASSES: tuple[str, ...] = (
    "bent",
    "broken",
    "glue",
    "metal_contamination",
    "thread",
)


@dataclass(frozen=True)
class DeepPCBBox:
    """One DeepPCB ground-truth defect bounding box."""

    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    class_name: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class DeepPCBSample:
    """Loaded DeepPCB image pair with ground-truth bounding boxes."""

    sample_id: str
    group: str
    template_path: Path
    test_path: Path
    label_path: Path
    template: np.ndarray  # uint8 (H, W)
    test: np.ndarray  # uint8 (H, W)
    boxes: list[DeepPCBBox]


@dataclass
class MVTecGridSample:
    """Loaded MVTec AD grid test image with pixel-level binary ground-truth mask."""

    sample_id: str
    category: str  # "good" or one of MVTEC_GRID_DEFECT_CLASSES
    is_defect: bool
    image_path: Path
    mask_path: Path | None
    image: np.ndarray  # uint8 (H, W)
    gt_mask: np.ndarray  # bool (H, W)


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, timeout: float = 30.0) -> Path:
    """Download a file via HTTP GET if not already cached on disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "spectral-pcb-aoi/0.1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if not data:
        raise RuntimeError(f"Empty response from {url}")
    dest.write_bytes(data)
    return dest


def parse_deeppcb_annotation(label_path: str | Path) -> list[DeepPCBBox]:
    """Parse a DeepPCB `.txt` annotation file (`x1 y1 x2 y2 class_id`)."""
    boxes: list[DeepPCBBox] = []
    text = Path(label_path).read_text(encoding="utf-8")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        x1, y1, x2, y2, cls_id = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
        boxes.append(
            DeepPCBBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                class_id=cls_id,
                class_name=DEEPPCB_CLASS_MAP.get(cls_id, f"class_{cls_id}"),
            )
        )
    return boxes


def _select_diverse_deeppcb_entries(lines: list[str], num_pairs: int) -> list[tuple[str, str]]:
    """Deterministically select ``num_pairs`` entries spread evenly across all PCB groups."""
    by_group: dict[str, list[tuple[str, str]]] = {}
    for raw in lines:
        parts = raw.strip().split()
        if len(parts) != 2:
            continue
        img_rel, lbl_rel = parts[0], parts[1]
        group = img_rel.split("/")[0]
        by_group.setdefault(group, []).append((img_rel, lbl_rel))

    groups = sorted(by_group.keys())
    if not groups:
        raise RuntimeError("No valid entries found in DeepPCB test.txt")

    selected: list[tuple[str, str]] = []
    # Round-robin across groups with deterministic stride inside each group
    group_cursors = {g: 0 for g in groups}
    group_strides = {g: max(1, len(by_group[g]) // max(1, (num_pairs // len(groups)) + 1)) for g in groups}

    while len(selected) < num_pairs:
        progressed = False
        for g in groups:
            if len(selected) >= num_pairs:
                break
            idx = group_cursors[g]
            if idx < len(by_group[g]):
                selected.append(by_group[g][idx])
                group_cursors[g] = idx + group_strides[g]
                progressed = True
        if not progressed:
            break
    return selected[:num_pairs]


def download_deeppcb_subset(
    data_root: str | Path = "data/real_datasets",
    num_pairs: int = 24,
    max_workers: int = 6,
) -> list[dict[str, object]]:
    """Download a deterministic, diverse subset of DeepPCB test pairs + labels."""
    base_dir = Path(data_root) / "deeppcb"
    base_dir.mkdir(parents=True, exist_ok=True)

    test_list_path = base_dir / "test.txt"
    _download_file(f"{DEEPPCB_RAW_BASE}/test.txt", test_list_path)
    lines = test_list_path.read_text(encoding="utf-8").splitlines()
    selected = _select_diverse_deeppcb_entries(lines, num_pairs=num_pairs)

    jobs: list[tuple[str, Path]] = []
    records: list[dict[str, object]] = []
    for img_rel, lbl_rel in selected:
        stem = img_rel[:-4] if img_rel.endswith(".jpg") else img_rel
        temp_rel = f"{stem}_temp.jpg"
        test_rel = f"{stem}_test.jpg"
        group = img_rel.split("/")[0]
        sample_id = Path(stem).name

        temp_dest = base_dir / temp_rel
        test_dest = base_dir / test_rel
        lbl_dest = base_dir / lbl_rel

        jobs.append((f"{DEEPPCB_RAW_BASE}/{temp_rel}", temp_dest))
        jobs.append((f"{DEEPPCB_RAW_BASE}/{test_rel}", test_dest))
        jobs.append((f"{DEEPPCB_RAW_BASE}/{lbl_rel}", lbl_dest))

        records.append(
            {
                "sample_id": sample_id,
                "group": group,
                "template_rel": str(Path("deeppcb") / temp_rel).replace("\\", "/"),
                "test_rel": str(Path("deeppcb") / test_rel).replace("\\", "/"),
                "label_rel": str(Path("deeppcb") / lbl_rel).replace("\\", "/"),
                "template_url": f"{DEEPPCB_RAW_BASE}/{temp_rel}",
                "test_url": f"{DEEPPCB_RAW_BASE}/{test_rel}",
                "label_url": f"{DEEPPCB_RAW_BASE}/{lbl_rel}",
            }
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_download_file, url, dest): (url, dest) for url, dest in jobs}
        for fut in as_completed(futs):
            fut.result()

    # Attach SHA-256 digests and class counts
    root = Path(data_root)
    for rec in records:
        temp_path = root / str(rec["template_rel"])
        test_path = root / str(rec["test_rel"])
        lbl_path = root / str(rec["label_rel"])
        boxes = parse_deeppcb_annotation(lbl_path)
        rec["template_sha256"] = compute_file_sha256(temp_path)
        rec["test_sha256"] = compute_file_sha256(test_path)
        rec["label_sha256"] = compute_file_sha256(lbl_path)
        rec["num_boxes"] = len(boxes)
        rec["classes"] = sorted({b.class_name for b in boxes})

    return records


def download_mvtec_grid_subset(
    data_root: str | Path = "data/real_datasets",
    num_good: int = 12,
    per_defect_class: int = 4,
    max_workers: int = 6,
) -> list[dict[str, object]]:
    """Download a deterministic subset of MVTec AD `grid` (good + 5 defect classes + GT masks)."""
    base_dir = Path(data_root) / "mvtec_grid"
    base_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path]] = [
        (f"{MVTEC_GRID_RAW_BASE}/license.txt", base_dir / "license.txt")
    ]
    records: list[dict[str, object]] = []

    for idx in range(num_good):
        name = f"{idx:03d}"
        img_rel = f"test/good/{name}.png"
        jobs.append((f"{MVTEC_GRID_RAW_BASE}/{img_rel}", base_dir / img_rel))
        records.append(
            {
                "sample_id": f"good_{name}",
                "category": "good",
                "is_defect": False,
                "image_rel": str(Path("mvtec_grid") / img_rel).replace("\\", "/"),
                "mask_rel": None,
                "image_url": f"{MVTEC_GRID_RAW_BASE}/{img_rel}",
                "mask_url": None,
            }
        )

    for cat in MVTEC_GRID_DEFECT_CLASSES:
        for idx in range(per_defect_class):
            name = f"{idx:03d}"
            img_rel = f"test/{cat}/{name}.png"
            mask_rel = f"ground_truth/{cat}/{name}_mask.png"
            jobs.append((f"{MVTEC_GRID_RAW_BASE}/{img_rel}", base_dir / img_rel))
            jobs.append((f"{MVTEC_GRID_RAW_BASE}/{mask_rel}", base_dir / mask_rel))
            records.append(
                {
                    "sample_id": f"{cat}_{name}",
                    "category": cat,
                    "is_defect": True,
                    "image_rel": str(Path("mvtec_grid") / img_rel).replace("\\", "/"),
                    "mask_rel": str(Path("mvtec_grid") / mask_rel).replace("\\", "/"),
                    "image_url": f"{MVTEC_GRID_RAW_BASE}/{img_rel}",
                    "mask_url": f"{MVTEC_GRID_RAW_BASE}/{mask_rel}",
                }
            )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_download_file, url, dest): (url, dest) for url, dest in jobs}
        for fut in as_completed(futs):
            fut.result()

    root = Path(data_root)
    for rec in records:
        img_path = root / str(rec["image_rel"])
        rec["image_sha256"] = compute_file_sha256(img_path)
        if rec["mask_rel"] is not None:
            rec["mask_sha256"] = compute_file_sha256(root / str(rec["mask_rel"]))
        else:
            rec["mask_sha256"] = None

    return records


def download_all_real_datasets(
    data_root: str | Path = "data/real_datasets",
    deeppcb_pairs: int = 24,
    mvtec_good: int = 12,
    mvtec_per_class: int = 4,
) -> dict[str, object]:
    """Download DeepPCB + MVTec `grid` subsets, verify 100% unique image SHA-256, and save manifest."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    deeppcb_records = download_deeppcb_subset(root, num_pairs=deeppcb_pairs)
    mvtec_records = download_mvtec_grid_subset(
        root, num_good=mvtec_good, per_defect_class=mvtec_per_class
    )

    # Verify 100% unique SHA-256 across all downloaded images
    all_image_hashes: list[str] = []
    for rec in deeppcb_records:
        all_image_hashes.append(str(rec["template_sha256"]))
        all_image_hashes.append(str(rec["test_sha256"]))
    for rec in mvtec_records:
        all_image_hashes.append(str(rec["image_sha256"]))

    unique_hashes = set(all_image_hashes)
    if len(unique_hashes) != len(all_image_hashes):
        raise RuntimeError(
            f"Duplicate image content detected! total={len(all_image_hashes)}, unique={len(unique_hashes)}"
        )

    deeppcb_classes_seen = sorted(
        {cls for rec in deeppcb_records for cls in rec["classes"]}  # type: ignore[attr-defined]
    )

    manifest = {
        "total_images": len(all_image_hashes),
        "unique_image_sha256_count": len(unique_hashes),
        "all_images_unique_sha256": True,
        "datasets": {
            "deeppcb": {
                "source": "https://github.com/tangsanli5201/DeepPCB",
                "license": "MIT License",
                "attribution": "Tang et al., 'Online PCB Defect Detector on a New PCB Defect Dataset', arXiv:1902.06197 (2019).",
                "num_pairs": len(deeppcb_records),
                "num_images": len(deeppcb_records) * 2,
                "classes_present": deeppcb_classes_seen,
                "samples": deeppcb_records,
            },
            "mvtec_grid": {
                "source": "https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/grid",
                "license": "CC BY-NC-SA 4.0",
                "attribution": "Bergmann et al., 'MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection', CVPR 2019.",
                "num_good": sum(1 for r in mvtec_records if not r["is_defect"]),
                "num_defective": sum(1 for r in mvtec_records if r["is_defect"]),
                "num_images": len(mvtec_records),
                "samples": mvtec_records,
            },
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_deeppcb_samples(data_root: str | Path = "data/real_datasets") -> list[DeepPCBSample]:
    """Load downloaded DeepPCB samples using ``manifest.json``."""
    root = Path(data_root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    samples: list[DeepPCBSample] = []
    for rec in manifest["datasets"]["deeppcb"]["samples"]:
        temp_path = root / rec["template_rel"]
        test_path = root / rec["test_rel"]
        lbl_path = root / rec["label_rel"]
        temp_img = cv2.imread(str(temp_path), cv2.IMREAD_GRAYSCALE)
        test_img = cv2.imread(str(test_path), cv2.IMREAD_GRAYSCALE)
        if temp_img is None or test_img is None:
            raise FileNotFoundError(f"Failed to read DeepPCB pair: {temp_path}, {test_path}")
        samples.append(
            DeepPCBSample(
                sample_id=str(rec["sample_id"]),
                group=str(rec["group"]),
                template_path=temp_path,
                test_path=test_path,
                label_path=lbl_path,
                template=temp_img,
                test=test_img,
                boxes=parse_deeppcb_annotation(lbl_path),
            )
        )
    return samples


def load_mvtec_grid_samples(data_root: str | Path = "data/real_datasets") -> list[MVTecGridSample]:
    """Load downloaded MVTec AD `grid` samples using ``manifest.json``."""
    root = Path(data_root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    samples: list[MVTecGridSample] = []
    for rec in manifest["datasets"]["mvtec_grid"]["samples"]:
        img_path = root / rec["image_rel"]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Failed to read MVTec grid image: {img_path}")
        if rec["mask_rel"] is not None:
            mask_path = root / rec["mask_rel"]
            mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_u8 is None:
                raise FileNotFoundError(f"Failed to read MVTec grid mask: {mask_path}")
            gt_mask = mask_u8 > 127
        else:
            mask_path = None
            gt_mask = np.zeros(img.shape, dtype=bool)
        samples.append(
            MVTecGridSample(
                sample_id=str(rec["sample_id"]),
                category=str(rec["category"]),
                is_defect=bool(rec["is_defect"]),
                image_path=img_path,
                mask_path=mask_path,
                image=img,
                gt_mask=gt_mask,
            )
        )
    return samples
