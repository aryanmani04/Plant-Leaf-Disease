"""Automated unit tests for Stage 6: Evaluation Metrics (src/evaluation.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.evaluation import (
    compute_severity_error,
    evaluate_mask_batch,
    evaluate_segmentation_masks,
    export_evaluation_csv,
)


def test_exact_iou_dice_precision_recall_known_counts() -> None:
    """Verify formulas against hand-calculated TP=50, FP=25, FN=50.

    Expected:
    - IoU       = 50 / (50 + 25 + 50) = 50 / 125 = 0.40
    - Dice      = 2*50 / (75 + 100)   = 100 / 175 = 4/7 ≈ 0.57142857
    - Precision = 50 / (50 + 25)      = 50 / 75   = 2/3 ≈ 0.66666667
    - Recall    = 50 / (50 + 50)      = 50 / 100  = 0.50
    """
    gt = np.zeros((20, 20), dtype=np.uint8)
    gt[0:10, 0:10] = 255  # 100 GT pixels

    pred = np.zeros((20, 20), dtype=np.uint8)
    pred[0:5, 0:10] = 255   # 50 pixels overlapping GT (TP = 50)
    pred[10:15, 0:5] = 255  # 25 pixels outside GT     (FP = 25)
    # Remaining 50 GT pixels missed                    (FN = 50)

    metrics = evaluate_segmentation_masks(pred, gt, image_name="synthetic_case")

    assert metrics.tp == 50
    assert metrics.fp == 25
    assert metrics.fn == 50
    assert metrics.tn == 400 - 125
    assert metrics.iou == pytest.approx(50 / 125, abs=1e-6)
    assert metrics.dice == pytest.approx(100 / 175, abs=1e-6)
    assert metrics.precision == pytest.approx(50 / 75, abs=1e-6)
    assert metrics.recall == pytest.approx(50 / 100, abs=1e-6)


def test_empty_mask_conventions_no_nan_or_inf() -> None:
    """Verify documented empty-mask conventions produce finite scores in [0, 1]."""
    empty = np.zeros((50, 50), dtype=np.uint8)
    non_empty = np.zeros((50, 50), dtype=np.uint8)
    non_empty[10:20, 10:20] = 255

    # Case 1: Both empty -> perfect agreement (1.0)
    both_empty = evaluate_segmentation_masks(empty, empty, "healthy_match")
    assert both_empty.iou == 1.0
    assert both_empty.dice == 1.0
    assert both_empty.precision == 1.0
    assert both_empty.recall == 1.0

    # Case 2: GT empty, prediction has false positives -> 0.0
    gt_empty = evaluate_segmentation_masks(non_empty, empty, "false_alarm")
    assert gt_empty.iou == 0.0
    assert gt_empty.dice == 0.0
    assert gt_empty.precision == 0.0
    assert gt_empty.recall == 0.0

    # Case 3: Prediction empty, GT has lesions -> 0.0
    pred_empty = evaluate_segmentation_masks(empty, non_empty, "missed_all")
    assert pred_empty.iou == 0.0
    assert pred_empty.dice == 0.0
    assert pred_empty.precision == 0.0
    assert pred_empty.recall == 0.0


def test_rejects_mismatched_dimensions_and_rgb_photo() -> None:
    """Mismatched mask shapes and full-color RGB photos must raise ValueError."""
    pred = np.zeros((64, 64), dtype=np.uint8)
    gt_wrong_size = np.zeros((32, 32), dtype=np.uint8)

    with pytest.raises(ValueError, match="Dimension mismatch"):
        evaluate_segmentation_masks(pred, gt_wrong_size, resize_gt_to_pred=False)

    # Color RGB image (channels differ) must be rejected
    rgb_photo = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb_photo[:, :, 1] = 150
    with pytest.raises(ValueError, match="color channels"):
        evaluate_segmentation_masks(pred, rgb_photo)


def test_batch_evaluation_pairing_missing_detection_and_csv_export(tmp_path: Path) -> None:
    """Batch evaluation must match stems, flag unmatched files, and export CSV."""
    m1 = np.zeros((30, 30), dtype=np.uint8)
    m1[5:15, 5:15] = 255

    preds = {"leaf_001.png": m1, "leaf_002.png": m1}
    gts = {"leaf_001.png": m1, "leaf_003.png": m1}

    batch = evaluate_mask_batch(preds, gts)
    assert len(batch.per_image_metrics) == 1
    assert batch.per_image_metrics[0].iou == 1.0
    assert batch.missing_ground_truth == ["leaf_002.png"]
    assert batch.missing_predictions == ["leaf_003.png"]

    csv_file = export_evaluation_csv(batch, tmp_path / "eval_test.csv")
    assert csv_file.exists()
    content = csv_file.read_text(encoding="utf-8")
    assert "Image,IoU,Dice,Precision,Recall" in content
    assert "MEAN" in content


def test_severity_absolute_error() -> None:
    """Verify |Predicted - Ground Truth| severity error calculation."""
    assert compute_severity_error(18.5, 15.0) == pytest.approx(3.5)
    assert compute_severity_error(10.0, 12.5) == pytest.approx(2.5)
