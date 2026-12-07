"""
Dataset Preparation & Ground-Truth Annotation Utility.

Supports the primary PlantVillage dataset without requiring users to download
the entire dataset just to run the application.

Supported Target Classes (4 classes):
1. Potato Early Blight   (PlantVillage folder: Potato___Early_blight)
2. Tomato Bacterial Spot (PlantVillage folder: Tomato___Bacterial_spot / Tomato_Bacterial_spot)
3. Apple Black Rot       (PlantVillage folder: Apple___Black_rot)
4. Healthy Tomato        (PlantVillage folder: Tomato___healthy / Tomato_healthy)

Official Sources:
- GitHub: https://github.com/spMohanty/PlantVillage-Dataset
- Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease

Important Academic Note:
PlantVillage provides image-level CLASS labels (e.g., "Potato Early Blight"),
NOT pixel-level lesion segmentation masks. Pixel-level ground-truth masks must
be manually annotated (for example using LabelMe or CVAT) and stored separately
in `data/ground_truth_masks/`.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import SUPPORTED_IMAGE_EXTENSIONS
from src.utils import is_supported_image_file, save_image


# Mapping from friendly project class names to common PlantVillage / Kaggle folder names
TARGET_PLANTVILLAGE_CLASSES: dict[str, tuple[str, ...]] = {
    "Potato_Early_Blight": (
        "Potato___Early_blight",
        "Potato__Early_blight",
        "Potato_Early_blight",
    ),
    "Tomato_Bacterial_Spot": (
        "Tomato___Bacterial_spot",
        "Tomato__Bacterial_spot",
        "Tomato_Bacterial_spot",
    ),
    "Apple_Black_Rot": (
        "Apple___Black_rot",
        "Apple__Black_rot",
        "Apple_Black_rot",
    ),
    "Healthy_Tomato": (
        "Tomato___healthy",
        "Tomato__healthy",
        "Tomato_healthy",
    ),
}


def find_plantvillage_class_directories(raw_root: str | Path) -> dict[str, Path]:
    """Search `raw_root` recursively for the 4 target PlantVillage class folders.

    Handles nested PlantVillage archive structures automatically, such as:
    - data/raw/PlantVillage/raw/color/Potato___Early_blight/
    - data/raw/PlantVillage/PlantVillage/Potato___Early_blight/
    - data/raw/PlantVillage/Potato___Early_blight/
    """
    root = Path(raw_root)
    if not root.exists():
        raise FileNotFoundError(
            f"Raw PlantVillage directory not found at '{root}'.\n"
            "Please download PlantVillage manually from:\n"
            "  - GitHub: https://github.com/spMohanty/PlantVillage-Dataset\n"
            "  - Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease\n"
            "and place the extracted folders inside `data/raw/PlantVillage/`."
        )

    all_subdirs = [p for p in root.rglob("*") if p.is_dir()]
    found: dict[str, Path] = {}

    for friendly_name, candidate_names in TARGET_PLANTVILLAGE_CLASSES.items():
        lower_candidates = {name.lower() for name in candidate_names}
        # Prefer folders under 'color' if multiple variants (color/grayscale/segmented) exist
        matches = [d for d in all_subdirs if d.name.lower() in lower_candidates]
        if matches:
            color_matches = [m for m in matches if "color" in str(m).lower()]
            found[friendly_name] = color_matches[0] if color_matches else matches[0]

    return found


def prepare_plantvillage_subset(
    raw_root: str | Path = Path("data/raw/PlantVillage"),
    processed_root: str | Path = Path("data/processed"),
    sample_images_dir: str | Path | None = None,
    max_per_class: int = 25,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Organize downloaded PlantVillage images into `data/processed/<Class>/`.

    Original files in `data/raw/PlantVillage/` are NEVER modified or deleted;
    selected images are copied cleanly into `data/processed/`.
    """
    found_classes = find_plantvillage_class_directories(raw_root)
    if not found_classes:
        raise FileNotFoundError(
            f"No matching PlantVillage class folders were found inside '{raw_root}'.\n"
            "Expected folders such as: Potato___Early_blight, Tomato___Bacterial_spot, "
            "Apple___Black_rot, Tomato___healthy."
        )

    out_processed = Path(processed_root)
    out_processed.mkdir(parents=True, exist_ok=True)
    out_samples = Path(sample_images_dir) if sample_images_dir is not None else None
    if out_samples is not None:
        out_samples.mkdir(parents=True, exist_ok=True)

    rng = random.Random(random_seed)
    summary: dict[str, Any] = {
        "source_root": str(raw_root),
        "processed_root": str(out_processed),
        "classes_copied": {},
        "missing_classes": [],
    }

    for friendly_name in TARGET_PLANTVILLAGE_CLASSES:
        if friendly_name not in found_classes:
            summary["missing_classes"].append(friendly_name)
            continue

        src_dir = found_classes[friendly_name]
        image_files = sorted(
            p for p in src_dir.iterdir() if p.is_file() and is_supported_image_file(p)
        )
        if not image_files:
            summary["classes_copied"][friendly_name] = 0
            continue

        rng.shuffle(image_files)
        selected = image_files[:max_per_class] if max_per_class > 0 else image_files

        class_dest = out_processed / friendly_name
        class_dest.mkdir(parents=True, exist_ok=True)

        for idx, src_file in enumerate(selected, start=1):
            clean_name = f"{friendly_name.lower()}_{idx:03d}{src_file.suffix.lower()}"
            shutil.copy2(src_file, class_dest / clean_name)
            if out_samples is not None and idx <= 5:
                shutil.copy2(src_file, out_samples / clean_name)

        summary["classes_copied"][friendly_name] = len(selected)

    return summary


def convert_labelme_json_to_mask(
    json_path: str | Path,
    output_mask_path: str | Path,
    lesion_labels: set[str] | None = None,
) -> Path:
    """Convert a LabelMe polygon annotation JSON file into a binary PNG lesion mask.

    LabelMe exports polygons in JSON format containing `imageHeight`, `imageWidth`,
    and `shapes` (each having `label` and `points`). This utility draws every
    lesion polygon as solid white (255) on a black (0) background.

    Args:
        json_path: Path to the LabelMe `.json` annotation file.
        output_mask_path: Destination `.png` file path inside `data/ground_truth_masks/`.
        lesion_labels: Optional set of label names to include (e.g., {"lesion", "spot"}).
            If None, all polygon shapes in the JSON are treated as lesion regions.
    """
    src = Path(json_path)
    if not src.exists():
        raise FileNotFoundError(f"LabelMe JSON file not found: {src}")

    data = json.loads(src.read_text(encoding="utf-8"))
    height = int(data["imageHeight"])
    width = int(data["imageWidth"])
    mask = np.zeros((height, width), dtype=np.uint8)

    allowed = {lbl.lower() for lbl in lesion_labels} if lesion_labels else None

    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).lower()
        if allowed is not None and label not in allowed:
            continue
        points = shape.get("points", [])
        if len(points) >= 3:
            pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], color=255)

    return save_image(mask, output_mask_path)


def generate_synthetic_illustrative_samples(
    sample_images_dir: str | Path = Path("data/sample_images"),
    gt_masks_dir: str | Path = Path("data/ground_truth_masks"),
    image_size: int = 512,
) -> list[tuple[Path, Path]]:
    """Generate clearly labeled SYNTHETIC test leaf images and matching ground-truth masks.

    IMPORTANT TRANSPARENCY NOTICE:
    These images are programmatically generated synthetic test fixtures meant
    ONLY for quick smoke testing, educational demonstrations, and verifying
    the evaluation pipeline without requiring the external PlantVillage download.
    They are explicitly named `synthetic_*.png` and are NOT real photographs
    or human-annotated PlantVillage masks.
    """
    img_dir = Path(sample_images_dir)
    mask_dir = Path(gt_masks_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    created_pairs: list[tuple[Path, Path]] = []

    def _make_base_leaf() -> tuple[np.ndarray, np.ndarray]:
        """Create a realistic-looking synthetic green leaf on a neutral dark-gray background."""
        # Subtle textured neutral background (low saturation gray)
        bg = np.full((image_size, image_size, 3), (42, 44, 46), dtype=np.int16)
        noise = rng.integers(-6, 7, size=(image_size, image_size, 3))
        canvas = np.clip(bg + noise, 0, 255).astype(np.uint8)

        # Draw an organic leaf silhouette (rotated ellipse + pointed tip + stem)
        leaf_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        center = (image_size // 2, image_size // 2)
        cv2.ellipse(leaf_mask, center, (130, 185), -12, 0, 360, 255, cv2.FILLED)
        # Tapered tip at top-left
        tip_pts = np.array([[185, 110], [225, 45], [275, 115]], dtype=np.int32)
        cv2.fillPoly(leaf_mask, [tip_pts], 255)
        # Short petiole/stem at bottom
        cv2.line(leaf_mask, (275, 425), (295, 480), 255, thickness=14)

        # Smooth leaf edges slightly
        leaf_mask = cv2.GaussianBlur(leaf_mask, (7, 7), 0)
        leaf_mask = np.where(leaf_mask > 127, 255, 0).astype(np.uint8)

        # Paint healthy green foliage (BGR: low blue, rich green, moderate-low red)
        green_layer = np.zeros((image_size, image_size, 3), dtype=np.int16)
        green_layer[:, :] = (42, 138, 52)  # Natural healthy leaf green in BGR
        # Add subtle spatial illumination gradient (simulating natural light)
        yy, xx = np.mgrid[0:image_size, 0:image_size]
        grad = ((xx - image_size / 2) * 0.04 + (yy - image_size / 2) * -0.03)
        for ch in range(3):
            green_layer[:, :, ch] = green_layer[:, :, ch] + grad.astype(np.int16)
        leaf_tex = rng.integers(-7, 8, size=(image_size, image_size, 3))
        green_layer = np.clip(green_layer + leaf_tex, 0, 255).astype(np.uint8)

        # Add a subtle lighter-green central midrib vein
        cv2.line(green_layer, (226, 65), (282, 445), (56, 155, 68), thickness=5)

        canvas[leaf_mask > 0] = green_layer[leaf_mask > 0]
        return canvas, leaf_mask

    def _paint_lesions(
        canvas: np.ndarray,
        leaf_mask: np.ndarray,
        spots: list[tuple[int, int, int, int, int, tuple[int, int, int]]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Paint chlorotic (yellow) or necrotic (brown) spots strictly inside leaf_mask."""
        gt_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        result = canvas.copy()

        for cx, cy, ax, ay, angle, color_bgr in spots:
            spot_mask = np.zeros((image_size, image_size), dtype=np.uint8)
            cv2.ellipse(spot_mask, (cx, cy), (ax, ay), angle, 0, 360, 255, cv2.FILLED)
            # Restrict spot strictly to inside the leaf
            spot_mask = cv2.bitwise_and(spot_mask, leaf_mask)
            gt_mask = cv2.bitwise_or(gt_mask, spot_mask)

            spot_layer = np.zeros((image_size, image_size, 3), dtype=np.int16)
            spot_layer[:, :] = color_bgr
            spot_noise = rng.integers(-8, 9, size=(image_size, image_size, 3))
            spot_layer = np.clip(spot_layer + spot_noise, 0, 255).astype(np.uint8)
            result[spot_mask > 0] = spot_layer[spot_mask > 0]

        return result, gt_mask

    # Color definitions in OpenCV BGR
    brown_necrosis = (32, 62, 138)    # Dark brown necrotic tissue
    tan_necrosis = (45, 92, 155)      # Lighter brown lesion
    yellow_chlorosis = (35, 195, 215) # Yellow chlorotic halo/patch

    scenarios: list[tuple[str, list[tuple[int, int, int, int, int, tuple[int, int, int]]]]] = [
        # 1. Healthy synthetic leaf (0% infection)
        ("synthetic_01_healthy_leaf.png", []),
        # 2. Mild infection (~6% infection, 4 small necrotic spots)
        (
            "synthetic_02_mild_necrosis.png",
            [
                (215, 190, 22, 18, 15, brown_necrosis),
                (290, 235, 26, 20, -20, brown_necrosis),
                (240, 310, 18, 15, 30, tan_necrosis),
                (195, 280, 16, 14, 0, brown_necrosis),
            ],
        ),
        # 3. Moderate infection (~22% infection, mixed chlorosis + necrosis)
        (
            "synthetic_03_moderate_mixed.png",
            [
                (220, 185, 48, 36, 10, yellow_chlorosis),
                (220, 185, 26, 20, 10, brown_necrosis),
                (305, 270, 52, 40, -18, yellow_chlorosis),
                (305, 270, 30, 22, -18, brown_necrosis),
                (210, 330, 38, 30, 25, tan_necrosis),
                (270, 150, 28, 22, -10, brown_necrosis),
            ],
        ),
        # 4. Severe infection (~48% infection, extensive blight patches)
        (
            "synthetic_04_severe_blight.png",
            [
                (225, 175, 78, 65, -10, yellow_chlorosis),
                (225, 175, 55, 44, -10, brown_necrosis),
                (290, 275, 84, 70, 15, yellow_chlorosis),
                (290, 275, 58, 46, 15, brown_necrosis),
                (225, 345, 72, 55, -20, tan_necrosis),
            ],
        ),
    ]

    for filename, spots in scenarios:
        base_img, leaf_mask = _make_base_leaf()
        final_img, gt_mask = _paint_lesions(base_img, leaf_mask, spots)
        img_path = save_image(final_img, img_dir / filename)
        mask_path = save_image(gt_mask, mask_dir / filename)
        created_pairs.append((img_path, mask_path))

    return created_pairs


def _cli() -> None:
    """Command-line entry point for dataset preparation and LabelMe mask conversion."""
    parser = argparse.ArgumentParser(
        description="PlantVillage dataset preparation & ground-truth mask utility."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser(
        "prepare-plantvillage",
        help="Organize downloaded PlantVillage images into data/processed/",
    )
    prep.add_argument("--raw-dir", default="data/raw/PlantVillage")
    prep.add_argument("--processed-dir", default="data/processed")
    prep.add_argument("--sample-dir", default=None)
    prep.add_argument("--max-per-class", type=int, default=25)

    lme = subparsers.add_parser(
        "labelme-to-mask",
        help="Convert a LabelMe JSON annotation into a binary PNG lesion mask.",
    )
    lme.add_argument("--json", required=True, help="Path to LabelMe JSON file.")
    lme.add_argument("--output", required=True, help="Path to output PNG mask.")

    syn = subparsers.add_parser(
        "generate-synthetic",
        help="Generate synthetic illustrative sample images & masks for testing.",
    )
    syn.add_argument("--sample-dir", default="data/sample_images")
    syn.add_argument("--gt-dir", default="data/ground_truth_masks")

    args = parser.parse_args()
    if args.command == "prepare-plantvillage":
        summary = prepare_plantvillage_subset(
            raw_root=args.raw_dir,
            processed_root=args.processed_dir,
            sample_images_dir=args.sample_dir,
            max_per_class=args.max_per_class,
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "labelme-to-mask":
        out = convert_labelme_json_to_mask(args.json, args.output)
        print(f"Saved binary mask to: {out}")
    elif args.command == "generate-synthetic":
        pairs = generate_synthetic_illustrative_samples(args.sample_dir, args.gt_dir)
        print(f"Generated {len(pairs)} synthetic illustrative sample pairs.")


if __name__ == "__main__":
    _cli()
