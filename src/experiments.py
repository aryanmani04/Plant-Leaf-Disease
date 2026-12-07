"""
Reproducible Academic Experiments Module (Part 13).

Supports four structured Digital Image Processing experiments:
- Experiment 1: Color-Space Comparison (RGB vs. HSV vs. CIE LAB)
- Experiment 2: Thresholding Comparison (Fixed vs. Otsu vs. K-Means)
- Experiment 3: Robustness Testing (real-world photographs across lighting/backgrounds)
- Experiment 4: Severity Estimation Accuracy (Predicted vs. Ground-Truth Severity %,
                Absolute Percentage Error, and Mean Absolute Error)

All experiments run deterministically on actual user-supplied images and masks.
No results are ever fabricated.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.evaluation import (
    compute_ground_truth_severity,
    compute_severity_error,
    evaluate_segmentation_masks,
)
from src.pipeline import process_image
from src.segmentation import (
    segment_lesions_hsv_experimental,
    segment_lesions_rgb_experimental,
)
from src.utils import (
    is_supported_image_file,
    load_binary_mask_from_path,
    load_image_from_path,
)


def _discover_image_gt_pairs(
    images_dir: str | Path,
    ground_truth_dir: str | Path,
) -> list[tuple[str, Path, Path]]:
    """Pair image files and ground-truth mask files strictly by matching filename stem."""
    img_root = Path(images_dir)
    gt_root = Path(ground_truth_dir)

    if not img_root.exists():
        raise FileNotFoundError(f"Images directory not found: {img_root}")
    if not gt_root.exists():
        raise FileNotFoundError(f"Ground-truth directory not found: {gt_root}")

    img_map = {
        p.stem.lower(): p
        for p in sorted(img_root.iterdir())
        if p.is_file() and is_supported_image_file(p)
    }
    gt_map = {
        p.stem.lower(): p
        for p in sorted(gt_root.iterdir())
        if p.is_file() and is_supported_image_file(p)
    }

    common_stems = sorted(set(img_map.keys()) & set(gt_map.keys()))
    return [(img_map[s].name, img_map[s], gt_map[s]) for s in common_stems]


def run_experiment_1_color_spaces(
    images_dir: str | Path = Path("data/sample_images"),
    ground_truth_dir: str | Path = Path("data/ground_truth_masks"),
    output_csv: str | Path = Path("outputs/evaluation/experiment_1_color_spaces.csv"),
    base_config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Experiment 1: Compare lesion segmentation in RGB, HSV, and CIE LAB color spaces.

    Uses the exact same extracted leaf mask and morphological refinement across
    all three color spaces so the comparison isolates the color-space choice.
    """
    cfg = base_config if base_config is not None else PipelineConfig()
    pairs = _discover_image_gt_pairs(images_dir, ground_truth_dir)
    if not pairs:
        raise ValueError("No matching image and ground-truth pairs found for Experiment 1.")

    rows: list[dict[str, Any]] = []
    for name, img_path, gt_path in pairs:
        img_bgr = load_image_from_path(img_path)
        gt_mask = load_binary_mask_from_path(gt_path)

        # Run standard LAB pipeline first
        lab_res = process_image(img_bgr, config=cfg, filename=name)
        if not lab_res.is_successful or lab_res.preprocessing is None or lab_res.leaf_segmentation is None or lab_res.lesion_segmentation is None:
            continue

        enhanced_bgr = lab_res.preprocessing.enhanced_bgr
        leaf_mask = lab_res.leaf_segmentation.leaf_mask
        lab_mask = lab_res.lesion_segmentation.final_lesion_mask

        # Experimental RGB and HSV masks using the same leaf_mask & refinement
        rgb_mask = segment_lesions_rgb_experimental(
            enhanced_bgr,
            leaf_mask,
            morph_kernel_size=cfg.lesion.morph_kernel_size,
            min_lesion_area=cfg.lesion.min_lesion_area,
        )
        hsv_mask = segment_lesions_hsv_experimental(
            enhanced_bgr,
            leaf_mask,
            morph_kernel_size=cfg.lesion.morph_kernel_size,
            min_lesion_area=cfg.lesion.min_lesion_area,
        )

        for space_name, pred_mask in [
            ("RGB", rgb_mask),
            ("HSV", hsv_mask),
            ("CIE_LAB", lab_mask),
        ]:
            m = evaluate_segmentation_masks(
                pred_mask,
                gt_mask,
                image_name=name,
                resize_gt_to_pred=True,
            )
            rows.append(
                {
                    "Image": name,
                    "Color_Space": space_name,
                    "IoU": round(m.iou, 4),
                    "Dice": round(m.dice, 4),
                    "Precision": round(m.precision, 4),
                    "Recall": round(m.recall, 4),
                }
            )

    df = pd.DataFrame(rows)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def run_experiment_2_thresholding(
    images_dir: str | Path = Path("data/sample_images"),
    ground_truth_dir: str | Path = Path("data/ground_truth_masks"),
    output_csv: str | Path = Path("outputs/evaluation/experiment_2_thresholding.csv"),
    base_config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Experiment 2: Compare Fixed thresholding, Otsu thresholding, and K-Means clustering."""
    base = base_config if base_config is not None else PipelineConfig()
    pairs = _discover_image_gt_pairs(images_dir, ground_truth_dir)
    if not pairs:
        raise ValueError("No matching image and ground-truth pairs found for Experiment 2.")

    rows: list[dict[str, Any]] = []
    for name, img_path, gt_path in pairs:
        img_bgr = load_image_from_path(img_path)
        gt_mask = load_binary_mask_from_path(gt_path)

        for method in ("fixed", "otsu", "kmeans"):
            cfg = deepcopy(base)
            cfg.lesion.method = method
            res = process_image(img_bgr, config=cfg, filename=name)
            if not res.is_successful or res.lesion_segmentation is None:
                continue

            m = evaluate_segmentation_masks(
                res.lesion_segmentation.final_lesion_mask,
                gt_mask,
                image_name=name,
                resize_gt_to_pred=True,
            )
            rows.append(
                {
                    "Image": name,
                    "Method": method.upper(),
                    "IoU": round(m.iou, 4),
                    "Dice": round(m.dice, 4),
                    "Precision": round(m.precision, 4),
                    "Recall": round(m.recall, 4),
                }
            )

    df = pd.DataFrame(rows)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def run_experiment_3_robustness(
    real_world_dir: str | Path,
    output_csv: str | Path = Path("outputs/evaluation/experiment_3_robustness.csv"),
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Experiment 3: Run robustness evaluation across a folder of real-world leaf photographs.

    Logs leaf detection success, warnings, severity estimate, spot count, and
    grade across varying lighting, shadows, backgrounds, and orientations.
    Does not fabricate results—requires real images in `real_world_dir`.
    """
    folder = Path(real_world_dir)
    if not folder.exists():
        raise FileNotFoundError(
            f"Real-world test folder not found: '{folder}'. "
            "Place at least 10 real-world phone photographs in a folder and pass its path."
        )

    images = sorted(
        p for p in folder.iterdir() if p.is_file() and is_supported_image_file(p)
    )
    if not images:
        raise ValueError(f"No supported images found inside '{folder}'.")

    cfg = config if config is not None else PipelineConfig()
    rows: list[dict[str, Any]] = []

    for img_path in images:
        try:
            img_bgr = load_image_from_path(img_path)
            res = process_image(img_bgr, config=cfg, filename=img_path.name)
            row = res.to_batch_row()
            row["Leaf Detected"] = bool(
                res.leaf_segmentation is not None and res.leaf_segmentation.leaf_detected
            )
            row["Warnings"] = " | ".join(res.warnings)
            rows.append(row)
        except Exception as exc:
            rows.append(
                {
                    "Filename": img_path.name,
                    "Total Leaf Area (px)": 0,
                    "Lesion Area (px)": 0,
                    "Severity (%)": 0.0,
                    "Spot Count": 0,
                    "Severity Grade": "Error",
                    "Processing Status": f"Failed: {exc}",
                    "Leaf Detected": False,
                    "Warnings": str(exc),
                }
            )

    df = pd.DataFrame(rows)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def run_experiment_4_severity_analysis(
    images_dir: str | Path = Path("data/sample_images"),
    ground_truth_dir: str | Path = Path("data/ground_truth_masks"),
    output_csv: str | Path = Path("outputs/evaluation/experiment_4_severity_analysis.csv"),
    config: PipelineConfig | None = None,
) -> tuple[pd.DataFrame, float]:
    """Experiment 4: Compare predicted severity (%) vs ground-truth severity (%).

    Formula:
        Absolute Error = |Predicted Severity - Ground Truth Severity|
        MAE = mean(Absolute Error across all evaluated images)

    Returns:
        (results_dataframe, mean_absolute_error)
    """
    cfg = config if config is not None else PipelineConfig()
    pairs = _discover_image_gt_pairs(images_dir, ground_truth_dir)
    if not pairs:
        raise ValueError("No matching image and ground-truth pairs found for Experiment 4.")

    rows: list[dict[str, Any]] = []
    abs_errors: list[float] = []

    for name, img_path, gt_path in pairs:
        img_bgr = load_image_from_path(img_path)
        gt_mask = load_binary_mask_from_path(gt_path)
        res = process_image(img_bgr, config=cfg, filename=name)

        if (
            not res.is_successful
            or res.leaf_segmentation is None
            or res.quantification is None
            or not res.quantification.is_valid
        ):
            continue

        pred_sev = res.quantification.severity_percentage
        gt_sev = compute_ground_truth_severity(
            res.leaf_segmentation.leaf_mask,
            gt_mask,
            resize_gt_to_leaf=True,
        )
        abs_err = compute_severity_error(pred_sev, gt_sev)
        abs_errors.append(abs_err)

        rows.append(
            {
                "Image": name,
                "Predicted_Severity_Pct": round(pred_sev, 2),
                "Ground_Truth_Severity_Pct": round(gt_sev, 2),
                "Absolute_Error_Pct": round(abs_err, 2),
                "Predicted_Grade": res.quantification.severity_grade,
            }
        )

    mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    if rows:
        rows.append(
            {
                "Image": "MAE_SUMMARY",
                "Predicted_Severity_Pct": round(float(np.mean([r["Predicted_Severity_Pct"] for r in rows])), 2),
                "Ground_Truth_Severity_Pct": round(float(np.mean([r["Ground_Truth_Severity_Pct"] for r in rows])), 2),
                "Absolute_Error_Pct": round(mae, 2),
                "Predicted_Grade": "-",
            }
        )

    df = pd.DataFrame(rows)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df, mae


def _cli() -> None:
    """Command-line interface for running academic comparison experiments."""
    parser = argparse.ArgumentParser(description="Run Plant Leaf DIP Academic Experiments.")
    parser.add_argument(
        "--experiment",
        choices=["exp1", "exp2", "exp3", "exp4", "all"],
        default="all",
        help="Which experiment to run (exp1=Color Spaces, exp2=Thresholding, exp3=Robustness, exp4=Severity).",
    )
    parser.add_argument("--images-dir", default="data/sample_images")
    parser.add_argument("--gt-dir", default="data/ground_truth_masks")
    parser.add_argument("--real-world-dir", default=None)
    args = parser.parse_args()

    if args.experiment in {"exp1", "all"}:
        df1 = run_experiment_1_color_spaces(args.images_dir, args.gt_dir)
        print("\n=== Experiment 1: Color-Space Comparison ===")
        print(df1.groupby("Color_Space")[["IoU", "Dice", "Precision", "Recall"]].mean().round(4))

    if args.experiment in {"exp2", "all"}:
        df2 = run_experiment_2_thresholding(args.images_dir, args.gt_dir)
        print("\n=== Experiment 2: Thresholding Comparison ===")
        print(df2.groupby("Method")[["IoU", "Dice", "Precision", "Recall"]].mean().round(4))

    if args.experiment == "exp3":
        if not args.real_world_dir:
            raise SystemExit("Please supply --real-world-dir for Experiment 3.")
        df3 = run_experiment_3_robustness(args.real_world_dir)
        print("\n=== Experiment 3: Robustness Testing ===")
        print(df3.to_string(index=False))

    if args.experiment in {"exp4", "all"}:
        df4, mae = run_experiment_4_severity_analysis(args.images_dir, args.gt_dir)
        print(f"\n=== Experiment 4: Severity Analysis (MAE = {mae:.2f}%) ===")
        print(df4.to_string(index=False))


if __name__ == "__main__":
    _cli()
