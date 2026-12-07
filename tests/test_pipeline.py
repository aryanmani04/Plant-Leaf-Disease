"""End-to-end automated tests for the central DIP pipeline (src/pipeline.py)."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import PipelineConfig
from src.pipeline import (
    compare_segmentation_methods,
    process_image,
    process_image_bytes,
)


def _make_test_diseased_leaf() -> np.ndarray:
    """Create a 400x320 synthetic green leaf with visible brown and yellow lesions."""
    img = np.full((400, 320, 3), (42, 42, 42), dtype=np.uint8)
    leaf = np.zeros((400, 320), dtype=np.uint8)
    cv2.ellipse(leaf, (160, 200), (95, 140), 0, 0, 360, 255, cv2.FILLED)
    img[leaf > 0] = (40, 145, 48)

    # Brown necrotic spots and yellow chlorotic patch
    cv2.circle(img, (130, 160), 22, (32, 60, 145), cv2.FILLED)
    cv2.circle(img, (190, 230), 26, (30, 195, 215), cv2.FILLED)
    cv2.circle(img, (190, 230), 14, (32, 58, 140), cv2.FILLED)
    return img


def test_pipeline_runs_end_to_end_and_returns_all_outputs() -> None:
    """Pipeline must execute all stages cleanly and return valid outputs."""
    img = _make_test_diseased_leaf()
    cfg = PipelineConfig()
    cfg.compute_kmeans_comparison = True

    res = process_image(img, config=cfg, filename="test_leaf.png")

    assert res.is_successful is True
    assert res.preprocessing is not None
    assert res.leaf_segmentation is not None
    assert res.lesion_segmentation is not None
    assert res.quantification is not None
    assert res.visualizations is not None

    # Dimensions standardized to 512 x 512
    assert res.preprocessing.resized_bgr.shape == (512, 512, 3)
    assert res.leaf_segmentation.leaf_mask.shape == (512, 512)
    assert res.lesion_segmentation.final_lesion_mask.shape == (512, 512)
    assert res.visualizations.lesion_overlay_bgr.shape == (512, 512, 3)

    # Valid quantification results
    assert res.quantification.is_valid is True
    assert res.quantification.total_leaf_area > 50000
    assert res.quantification.lesion_area > 500
    assert 0.0 <= res.quantification.severity_percentage <= 100.0
    assert res.quantification.spot_count >= 1
    assert res.quantification.severity_grade in {"Healthy", "Mild", "Moderate", "Severe"}

    # Overlay should visually differ from raw resized image when lesions exist
    assert not np.array_equal(
        res.visualizations.original_bgr,
        res.visualizations.lesion_overlay_bgr,
    )

    # K-Means comparison was requested and populated
    assert res.lesion_segmentation.kmeans_result is not None

    # Report & batch row builders work cleanly
    report = res.to_report_dict()
    assert report["filename"] == "test_leaf.png"
    batch_row = res.to_batch_row()
    assert batch_row["Filename"] == "test_leaf.png"


def test_pipeline_handles_invalid_inputs_gracefully() -> None:
    """Corrupted bytes and invalid configs must return error status instead of crashing."""
    bad_bytes_res = process_image_bytes(b"corrupted-data", filename="broken.jpg")
    assert bad_bytes_res.status == "error"
    assert bad_bytes_res.error_message is not None

    bad_cfg = PipelineConfig()
    bad_cfg.hsv_leaf.hue_min = 120
    bad_cfg.hsv_leaf.hue_max = 30  # Invalid: min > max
    bad_cfg_res = process_image(_make_test_diseased_leaf(), config=bad_cfg, filename="bad_cfg.png")
    assert bad_cfg_res.status == "error"
    assert "Invalid configuration" in (bad_cfg_res.error_message or "")


def test_compare_segmentation_methods_returns_all_three() -> None:
    """compare_segmentation_methods must run Fixed, Otsu, and K-Means independently."""
    img = _make_test_diseased_leaf()
    results = compare_segmentation_methods(img, filename="cmp.png")

    assert set(results.keys()) == {"fixed", "otsu", "kmeans"}
    for method, res in results.items():
        assert res.is_successful is True
        assert res.lesion_segmentation is not None
        assert res.lesion_segmentation.method_used == method
        assert res.quantification is not None and res.quantification.is_valid
