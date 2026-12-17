"""Automated unit tests for Stages 2 & 3: Leaf & Lesion Segmentation (src/segmentation.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import HSVLeafConfig, LesionSegmentationConfig
from src.segmentation import (
    compute_otsu_channel_mask,
    extract_leaf_mask,
    segment_lesions,
    segment_lesions_hsv_experimental,
    segment_lesions_rgb_experimental,
)


def _create_synthetic_leaf_with_brown_spots() -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic 256x256 synthetic green leaf with two brown spots."""
    img = np.full((256, 256, 3), (40, 40, 40), dtype=np.uint8)  # Neutral dark gray background
    expected_leaf = np.zeros((256, 256), dtype=np.uint8)
    cv2.ellipse(expected_leaf, (128, 128), (70, 95), 0, 0, 360, 255, cv2.FILLED)

    # Healthy green leaf color in BGR
    img[expected_leaf > 0] = (40, 145, 45)

    # Two distinct brown necrotic spots inside the leaf
    cv2.circle(img, (108, 105), 14, (30, 58, 145), cv2.FILLED)
    cv2.circle(img, (150, 155), 16, (30, 58, 145), cv2.FILLED)
    return img, expected_leaf


def test_leaf_extraction_produces_strict_binary_mask() -> None:
    """Leaf mask must be 2D uint8 containing strictly 0 and 255."""
    img, _ = _create_synthetic_leaf_with_brown_spots()
    res = extract_leaf_mask(img, HSVLeafConfig(min_leaf_area_pixels=500))

    assert res.leaf_detected is True
    assert res.leaf_mask.shape == (256, 256)
    assert res.leaf_mask.dtype == np.uint8
    assert set(np.unique(res.leaf_mask)).issubset({0, 255})
    assert res.largest_contour_area > 15000


def test_leaf_extraction_handles_empty_background_gracefully() -> None:
    """An all-gray image with no leaf should return an empty mask and a warning."""
    blank = np.full((256, 256, 3), (50, 50, 50), dtype=np.uint8)
    res = extract_leaf_mask(blank)

    assert res.leaf_detected is False
    assert int(np.count_nonzero(res.leaf_mask)) == 0
    assert len(res.warnings) > 0


@pytest.mark.parametrize("method", ["fixed", "otsu", "kmeans"])
def test_lesion_segmentation_modes_and_leaf_boundary_restriction(method: str) -> None:
    """All three methods must produce strict binary masks confined inside leaf_mask."""
    img, _ = _create_synthetic_leaf_with_brown_spots()
    # Add bright red/brown background noise outside the leaf to verify restriction
    cv2.rectangle(img, (5, 5), (30, 30), (20, 40, 200), cv2.FILLED)

    leaf_res = extract_leaf_mask(img, HSVLeafConfig(min_leaf_area_pixels=500))
    lesion_cfg = LesionSegmentationConfig(
        method=method,
        a_threshold=128,
        b_threshold=150,
        combine_mode="a_only" if method == "fixed" else "or",
        min_lesion_area=15,
    )
    lesion_res = segment_lesions(img, leaf_res.leaf_mask, lesion_cfg)

    mask = lesion_res.final_lesion_mask
    assert mask.shape == leaf_res.leaf_mask.shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})

    # Verify ZERO lesion pixels exist outside leaf_mask
    outside_leaf = (mask > 0) & (leaf_res.leaf_mask == 0)
    assert int(np.count_nonzero(outside_leaf)) == 0

    # Verify spots were actually detected
    assert int(np.count_nonzero(mask)) > 200


def test_empty_leaf_mask_returns_empty_lesion_mask_without_error() -> None:
    """Passing an all-zero leaf_mask should return an all-zero lesion mask and warning."""
    img, _ = _create_synthetic_leaf_with_brown_spots()
    empty_leaf = np.zeros((256, 256), dtype=np.uint8)

    for method in ("fixed", "otsu", "kmeans"):
        res = segment_lesions(img, empty_leaf, LesionSegmentationConfig(method=method))
        assert int(np.count_nonzero(res.final_lesion_mask)) == 0
        assert len(res.warnings) > 0


def test_low_variation_otsu_detects_tail_without_splitting_uniform_leaf() -> None:
    """A low-contrast lesion tail should be detectable without detecting noise on uniform tissue."""
    uniform_channel = np.full((64, 64), 120, dtype=np.uint8)
    uniform_leaf = np.full((64, 64), 255, dtype=np.uint8)
    uniform_mask, _ = compute_otsu_channel_mask(
        uniform_channel,
        uniform_leaf,
        direction="above",
        min_std=3.0,
    )
    assert int(np.count_nonzero(uniform_mask)) == 0

    subtle_channel = uniform_channel.copy()
    subtle_channel[16:48, 16:48] = 127
    subtle_mask, _ = compute_otsu_channel_mask(
        subtle_channel,
        uniform_leaf,
        direction="above",
        min_std=3.0,
    )
    assert int(np.count_nonzero(subtle_mask)) > 0


def test_entirely_brown_leaf_is_still_detected_as_leaf() -> None:
    """A fully diseased brown leaf must not be rejected merely because it has no green pixels."""
    img = np.full((256, 256, 3), (40, 40, 40), dtype=np.uint8)
    leaf_mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.ellipse(leaf_mask, (128, 128), (75, 100), 0, 0, 360, 255, cv2.FILLED)
    img[leaf_mask > 0] = (30, 58, 145)

    res = extract_leaf_mask(
        img,
        HSVLeafConfig(isolate_prominent_leaf=True, min_leaf_area_pixels=500),
    )

    assert res.leaf_detected is True
    assert int(np.count_nonzero(res.leaf_mask)) > 15000


def test_kmeans_handles_insufficient_unique_colors_gracefully() -> None:
    """A perfectly uniform single-color leaf has < k unique colors and must not crash K-Means."""
    img = np.full((128, 128, 3), (40, 145, 45), dtype=np.uint8)
    leaf_mask = np.full((128, 128), 255, dtype=np.uint8)

    res = segment_lesions(img, leaf_mask, LesionSegmentationConfig(method="kmeans", kmeans_k=3))
    assert int(np.count_nonzero(res.final_lesion_mask)) == 0
    assert any("unique color" in w.lower() for w in res.warnings)


def test_experimental_rgb_and_hsv_baselines_confined_to_leaf() -> None:
    """Experimental RGB and HSV baselines must return valid binary masks inside leaf_mask."""
    img, leaf_mask = _create_synthetic_leaf_with_brown_spots()
    rgb_mask = segment_lesions_rgb_experimental(img, leaf_mask)
    hsv_mask = segment_lesions_hsv_experimental(img, leaf_mask)

    for mask in (rgb_mask, hsv_mask):
        assert mask.shape == leaf_mask.shape
        assert set(np.unique(mask)).issubset({0, 255})
        assert int(np.count_nonzero((mask > 0) & (leaf_mask == 0))) == 0
        assert int(np.count_nonzero(mask)) > 200


def test_shadow_suppression_rejects_dark_green_shadow_while_keeping_lesion() -> None:
    """A dark shadowed green patch on a healthy leaf must NOT be classified as a lesion."""
    img = np.full((256, 256, 3), (40, 40, 40), dtype=np.uint8)
    leaf_mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.ellipse(leaf_mask, (128, 128), (80, 100), 0, 0, 360, 255, cv2.FILLED)

    # Sunlit healthy green leaf
    img[leaf_mask > 0] = (40, 150, 45)
    # Cast a heavy dark green shadow over the left half of the leaf (same green hue, 3x darker)
    shadow_region = (leaf_mask > 0) & (np.indices((256, 256))[1] < 128)
    img[shadow_region] = (14, 52, 16)
    # Paint one genuine brown necrotic spot on the right half
    spot_mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.circle(spot_mask, (165, 130), 16, 255, cv2.FILLED)
    img[spot_mask > 0] = (30, 58, 145)

    res = segment_lesions(
        img,
        leaf_mask,
        LesionSegmentationConfig(method="otsu", suppress_shadows=True),
        raw_bgr=img,
    )

    # Shadowed left half must have ZERO (or near-zero) false positive lesion pixels
    shadow_fp = int(np.count_nonzero((res.final_lesion_mask > 0) & shadow_region))
    spot_tp = int(np.count_nonzero((res.final_lesion_mask > 0) & (spot_mask > 0)))
    assert shadow_fp == 0
    assert spot_tp > 500
