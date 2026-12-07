"""
Stage 6 — Segmentation Evaluation Module.

Provides rigorous academic evaluation metrics comparing predicted binary
lesion masks against manually annotated ground-truth binary masks:
- Intersection over Union (IoU / Jaccard Index)
- Dice Similarity Coefficient (F1 Score)
- Precision
- Recall
- Confusion counts: True Positives (TP), False Positives (FP),
  False Negatives (FN), and True Negatives (TN)
- Severity Absolute Percentage Error and Mean Absolute Error (MAE)
- Paired batch evaluation with filename-stem matching and CSV export

Empty-Mask Metric Convention (Explicitly Documented):
1. Both prediction (P) and ground truth (G) are empty (|P| = 0, |G| = 0):
   This occurs when a healthy leaf has no lesions and the algorithm correctly
   predicts no lesions. All four metrics are defined as 1.0 (perfect match).
2. Ground truth is empty (|G| = 0) but prediction has false positives (|P| > 0):
   IoU = 0.0, Dice = 0.0, Precision = 0.0, Recall = 0.0.
3. Ground truth has lesions (|G| > 0) but prediction is empty (|P| = 0):
   IoU = 0.0, Dice = 0.0, Precision = 0.0, Recall = 0.0.
This guarantees deterministic finite scores in [0.0, 1.0] with zero NaN/Inf values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.utils import load_binary_mask_from_path, normalize_binary_mask


@dataclass
class EvaluationMetrics:
    """Pixel-level segmentation evaluation metrics for one image pair."""

    image_name: str
    iou: float
    dice: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int
    tn: int
    note: str = ""

    def to_row_dict(self) -> dict[str, Any]:
        """Convert to a flat dictionary matching the required CSV schema."""
        return {
            "Image": self.image_name,
            "IoU": round(self.iou, 4),
            "Dice": round(self.dice, 4),
            "Precision": round(self.precision, 4),
            "Recall": round(self.recall, 4),
            "TP": self.tp,
            "FP": self.fp,
            "FN": self.fn,
        }


@dataclass
class BatchEvaluationResult:
    """Results from evaluating a batch of predicted vs. ground-truth masks."""

    per_image_metrics: list[EvaluationMetrics]
    summary_stats: dict[str, dict[str, float]]
    missing_ground_truth: list[str] = field(default_factory=list)
    missing_predictions: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dataframe(self, include_confusion_counts: bool = False) -> pd.DataFrame:
        """Build a Pandas DataFrame with per-image rows and aggregate summary rows."""
        base_cols = ["Image", "IoU", "Dice", "Precision", "Recall"]
        cols = base_cols + (["TP", "FP", "FN"] if include_confusion_counts else [])

        rows: list[dict[str, Any]] = []
        for item in self.per_image_metrics:
            row = item.to_row_dict()
            rows.append({k: row[k] for k in cols})

        if self.per_image_metrics and self.summary_stats:
            for stat_label, stat_key in [
                ("MEAN", "mean"),
                ("MEDIAN", "median"),
                ("STD", "std"),
            ]:
                summary_row: dict[str, Any] = {
                    "Image": stat_label,
                    "IoU": round(self.summary_stats["IoU"][stat_key], 4),
                    "Dice": round(self.summary_stats["Dice"][stat_key], 4),
                    "Precision": round(self.summary_stats["Precision"][stat_key], 4),
                    "Recall": round(self.summary_stats["Recall"][stat_key], 4),
                }
                if include_confusion_counts:
                    summary_row["TP"] = ""
                    summary_row["FP"] = ""
                    summary_row["FN"] = ""
                rows.append(summary_row)

        return pd.DataFrame(rows, columns=cols)


def _validate_single_mask(mask: np.ndarray, label: str) -> np.ndarray:
    """Validate that a mask is not an accidental color RGB photo, then binarize to bool."""
    if mask is None or not isinstance(mask, np.ndarray) or mask.size == 0:
        raise ValueError(f"{label} mask is empty or None.")

    # Guard against accidentally passing a full-color RGB leaf photo as a binary mask.
    # A grayscale mask saved as a 3-channel PNG has identical R, G, B channels.
    if mask.ndim == 3 and mask.shape[2] >= 3:
        ch0 = mask[:, :, 0]
        ch1 = mask[:, :, 1]
        ch2 = mask[:, :, 2]
        if not (np.array_equal(ch0, ch1) and np.array_equal(ch1, ch2)):
            raise ValueError(
                f"{label} mask has differing RGB color channels (shape={mask.shape}). "
                "Please provide a binary grayscale mask (white=lesion, black=non-lesion), "
                "not a color photograph."
            )

    binary_u8 = normalize_binary_mask(mask)
    return binary_u8 > 0


def evaluate_segmentation_masks(
    predicted_mask: np.ndarray,
    ground_truth_mask: np.ndarray,
    image_name: str = "image",
    resize_gt_to_pred: bool = False,
) -> EvaluationMetrics:
    """Compute IoU, Dice, Precision, Recall, and TP/FP/FN/TN for one mask pair.

    Args:
        predicted_mask: Binary mask output by the segmentation pipeline.
        ground_truth_mask: Binary mask created by manual annotation.
        image_name: Identifier included in the returned EvaluationMetrics.
        resize_gt_to_pred: If False (default), mismatched spatial dimensions raise
            a ValueError. If True, ground_truth_mask is resized with nearest-neighbor
            interpolation to match predicted_mask (useful when GT is at original size
            and predictions are 512x512).
    """
    pred_bool = _validate_single_mask(predicted_mask, "Predicted")
    gt_bool = _validate_single_mask(ground_truth_mask, "Ground-truth")

    if pred_bool.shape != gt_bool.shape:
        if resize_gt_to_pred:
            pred_h, pred_w = pred_bool.shape
            gt_u8 = (gt_bool.astype(np.uint8)) * 255
            gt_resized = cv2.resize(gt_u8, (pred_w, pred_h), interpolation=cv2.INTER_NEAREST)
            gt_bool = gt_resized > 0
        else:
            raise ValueError(
                f"Dimension mismatch for '{image_name}': predicted mask has shape "
                f"{pred_bool.shape} but ground-truth mask has shape {gt_bool.shape}."
            )

    # Compute pixel-wise confusion matrix counts
    # TP: predicted lesion AND actually lesion
    tp = int(np.count_nonzero(pred_bool & gt_bool))
    # FP: predicted lesion BUT actually healthy/background
    fp = int(np.count_nonzero(pred_bool & (~gt_bool)))
    # FN: predicted healthy/background BUT actually lesion
    fn = int(np.count_nonzero((~pred_bool) & gt_bool))
    # TN: predicted healthy/background AND actually healthy/background
    tn = int(np.count_nonzero((~pred_bool) & (~gt_bool)))

    pred_total = tp + fp
    gt_total = tp + fn
    union = tp + fp + fn

    note = ""
    if pred_total == 0 and gt_total == 0:
        # Both masks are completely empty -> perfect agreement on a healthy leaf
        iou = 1.0
        dice = 1.0
        precision = 1.0
        recall = 1.0
        note = "Both predicted and ground-truth masks are empty (exact match = 1.0)."
    elif gt_total == 0 and pred_total > 0:
        # Ground truth has no disease, but prediction flagged false-positive pixels
        iou = 0.0
        dice = 0.0
        precision = 0.0
        recall = 0.0
        note = "Ground-truth mask is empty while prediction contains false positives."
    elif pred_total == 0 and gt_total > 0:
        # Ground truth has lesions, but prediction missed all of them
        iou = 0.0
        dice = 0.0
        precision = 0.0
        recall = 0.0
        note = "Predicted mask is empty while ground-truth contains lesions."
    else:
        # Standard formulas with safe denominators (guaranteed > 0 in this branch)
        iou = tp / union
        dice = (2.0 * tp) / (pred_total + gt_total)
        precision = tp / pred_total
        recall = tp / gt_total

    return EvaluationMetrics(
        image_name=image_name,
        iou=float(iou),
        dice=float(dice),
        precision=float(precision),
        recall=float(recall),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        note=note,
    )


def _normalize_stem(filename: str) -> str:
    """Normalize a filename to its lowercase stem for reliable image-mask pairing."""
    return Path(filename).stem.lower().strip()


def evaluate_mask_batch(
    predicted_masks: dict[str, np.ndarray],
    ground_truth_masks: dict[str, np.ndarray],
    resize_gt_to_pred: bool = False,
) -> BatchEvaluationResult:
    """Evaluate multiple predicted masks against ground-truth masks matched by filename stem.

    Pairing convention:
    Files are paired strictly by matching filename stems (ignoring extension),
    for example:
        predicted:    leaf_001.png  (stem: 'leaf_001')
        ground truth: leaf_001.png  (stem: 'leaf_001')
    Unmatched files on either side are explicitly reported so mismatched
    images are NEVER evaluated against each other.
    """
    pred_by_stem: dict[str, tuple[str, np.ndarray]] = {
        _normalize_stem(name): (name, mask) for name, mask in predicted_masks.items()
    }
    gt_by_stem: dict[str, tuple[str, np.ndarray]] = {
        _normalize_stem(name): (name, mask) for name, mask in ground_truth_masks.items()
    }

    matched_stems = sorted(set(pred_by_stem.keys()) & set(gt_by_stem.keys()))
    missing_gt = [pred_by_stem[s][0] for s in sorted(set(pred_by_stem.keys()) - set(gt_by_stem.keys()))]
    missing_pred = [gt_by_stem[s][0] for s in sorted(set(gt_by_stem.keys()) - set(pred_by_stem.keys()))]

    per_image: list[EvaluationMetrics] = []
    errors: list[str] = []

    for stem in matched_stems:
        pred_name, pred_mask = pred_by_stem[stem]
        _gt_name, gt_mask = gt_by_stem[stem]
        try:
            metrics = evaluate_segmentation_masks(
                predicted_mask=pred_mask,
                ground_truth_mask=gt_mask,
                image_name=pred_name,
                resize_gt_to_pred=resize_gt_to_pred,
            )
            per_image.append(metrics)
        except ValueError as exc:
            errors.append(f"{pred_name}: {exc}")

    summary_stats: dict[str, dict[str, float]] = {}
    if per_image:
        for metric_label, values in [
            ("IoU", [m.iou for m in per_image]),
            ("Dice", [m.dice for m in per_image]),
            ("Precision", [m.precision for m in per_image]),
            ("Recall", [m.recall for m in per_image]),
        ]:
            arr = np.array(values, dtype=np.float64)
            summary_stats[metric_label] = {
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
                "std": float(np.std(arr)),
            }

    return BatchEvaluationResult(
        per_image_metrics=per_image,
        summary_stats=summary_stats,
        missing_ground_truth=missing_gt,
        missing_predictions=missing_pred,
        errors=errors,
    )


def evaluate_directories(
    predicted_dir: str | Path,
    ground_truth_dir: str | Path,
    resize_gt_to_pred: bool = False,
) -> BatchEvaluationResult:
    """Load mask files from two directories and run paired batch evaluation."""
    pred_path = Path(predicted_dir)
    gt_path = Path(ground_truth_dir)

    if not pred_path.exists():
        raise FileNotFoundError(f"Predicted masks directory not found: {pred_path}")
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground-truth masks directory not found: {gt_path}")

    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    pred_masks = {
        p.name: load_binary_mask_from_path(p)
        for p in sorted(pred_path.iterdir())
        if p.is_file() and p.suffix.lower() in valid_exts
    }
    gt_masks = {
        p.name: load_binary_mask_from_path(p)
        for p in sorted(gt_path.iterdir())
        if p.is_file() and p.suffix.lower() in valid_exts
    }
    return evaluate_mask_batch(pred_masks, gt_masks, resize_gt_to_pred=resize_gt_to_pred)


def export_evaluation_csv(
    batch_result: BatchEvaluationResult,
    output_path: str | Path = Path("outputs/evaluation/evaluation_results.csv"),
    include_confusion_counts: bool = False,
) -> Path:
    """Save batch evaluation metrics (including mean/median/std summary) to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = batch_result.to_dataframe(include_confusion_counts=include_confusion_counts)
    df.to_csv(path, index=False)
    return path


def compute_severity_error(
    predicted_severity_pct: float,
    ground_truth_severity_pct: float,
) -> float:
    """Calculate Absolute Percentage Error: |Predicted Severity - Ground Truth Severity|."""
    return float(abs(predicted_severity_pct - ground_truth_severity_pct))


def compute_ground_truth_severity(
    leaf_mask: np.ndarray,
    ground_truth_lesion_mask: np.ndarray,
    resize_gt_to_leaf: bool = True,
) -> float:
    """Compute the ground-truth disease severity percentage inside a given leaf_mask."""
    leaf_bin = normalize_binary_mask(leaf_mask) > 0
    leaf_area = int(np.count_nonzero(leaf_bin))
    if leaf_area == 0:
        return 0.0

    gt_u8 = normalize_binary_mask(ground_truth_lesion_mask)
    if gt_u8.shape[:2] != leaf_bin.shape[:2]:
        if resize_gt_to_leaf:
            gt_u8 = cv2.resize(
                gt_u8,
                (leaf_bin.shape[1], leaf_bin.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            raise ValueError("Leaf mask and ground-truth lesion mask shapes do not match.")

    gt_inside_leaf = (gt_u8 > 0) & leaf_bin
    gt_lesion_area = int(np.count_nonzero(gt_inside_leaf))
    return float(np.clip((gt_lesion_area / leaf_area) * 100.0, 0.0, 100.0))
