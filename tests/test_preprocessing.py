"""Automated unit tests for Stage 1: Image Preprocessing (src/preprocessing.py)."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import PreprocessingConfig
from src.preprocessing import (
    apply_clahe_to_lab,
    apply_gaussian_blur,
    convert_bgr_to_lab,
    preprocess_image,
    resize_image,
    validate_image,
)
from src.utils import load_image_from_bytes


def test_preprocess_valid_bgr_dimensions_and_types() -> None:
    """Any valid color image should be standardized to 512 x 512 x 3 uint8."""
    sample = np.full((300, 420, 3), (40, 150, 50), dtype=np.uint8)
    result = preprocess_image(sample)

    assert result.original_bgr.shape == (300, 420, 3)
    assert result.resized_bgr.shape == (512, 512, 3)
    assert result.blurred_bgr.shape == (512, 512, 3)
    assert result.enhanced_bgr.shape == (512, 512, 3)
    assert result.l_channel_before.shape == (512, 512)
    assert result.l_channel_after.shape == (512, 512)
    assert result.enhanced_bgr.dtype == np.uint8


def test_validate_grayscale_image_converted_to_3_channels() -> None:
    """2D grayscale images must be cleanly promoted to 3-channel BGR."""
    gray = np.full((120, 160), 128, dtype=np.uint8)
    validated = validate_image(gray)
    assert validated.shape == (120, 160, 3)
    assert np.all(validated[:, :, 0] == 128)
    assert np.all(validated[:, :, 1] == 128)
    assert np.all(validated[:, :, 2] == 128)


def test_validate_bgra_image_converted_to_bgr() -> None:
    """4-channel BGRA images should be alpha-composited into 3-channel BGR."""
    bgra = np.zeros((100, 100, 4), dtype=np.uint8)
    bgra[:, :, :3] = (20, 200, 40)
    bgra[:, :50, 3] = 255  # Opaque left half
    bgra[:, 50:, 3] = 0    # Fully transparent right half

    bgr = validate_image(bgra)
    assert bgr.shape == (100, 100, 3)
    assert tuple(bgr[10, 10]) == (20, 200, 40)
    assert tuple(bgr[10, 80]) == (0, 0, 0)


def test_invalid_images_raise_value_error() -> None:
    """Empty, None, or corrupted byte streams must raise clear ValueErrors."""
    with pytest.raises(ValueError):
        validate_image(None)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        validate_image(np.array([], dtype=np.uint8))

    with pytest.raises(ValueError):
        load_image_from_bytes(b"", filename="empty.jpg")

    with pytest.raises(ValueError):
        load_image_from_bytes(b"not-a-valid-image-bytes", filename="corrupted.jpg")


def test_clahe_modifies_only_l_channel_preserving_a_and_b() -> None:
    """CLAHE must be applied strictly to the L channel without altering a* or b*."""
    # Create an image with a brightness gradient so CLAHE changes L
    yy, xx = np.mgrid[0:128, 0:128]
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :, 0] = 30
    img[:, :, 1] = np.clip(60 + xx, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(40 + yy // 2, 0, 255).astype(np.uint8)

    lab_before = convert_bgr_to_lab(img)
    enhanced_bgr, lab_after, l_before, l_after = apply_clahe_to_lab(
        lab_before, clip_limit=2.0, tile_grid_size=(8, 8)
    )

    assert enhanced_bgr.shape == img.shape
    assert l_before.shape == (128, 128)
    assert l_after.shape == (128, 128)
    # a* (index 1) and b* (index 2) must be byte-for-byte identical before & after CLAHE
    assert np.array_equal(lab_before[:, :, 1], lab_after[:, :, 1])
    assert np.array_equal(lab_before[:, :, 2], lab_after[:, :, 2])


def test_invalid_preprocessing_config_rejected() -> None:
    """Even Gaussian kernel sizes and non-positive CLAHE clip limits must fail validation."""
    with pytest.raises(ValueError):
        preprocess_image(
            np.zeros((64, 64, 3), dtype=np.uint8),
            PreprocessingConfig(gaussian_kernel_size=4),
        )

    with pytest.raises(ValueError):
        preprocess_image(
            np.zeros((64, 64, 3), dtype=np.uint8),
            PreprocessingConfig(clahe_clip_limit=0.0),
        )


def test_resize_and_gaussian_blur_helpers() -> None:
    """Verify resize_image and apply_gaussian_blur directly."""
    small = np.full((100, 100, 3), (10, 120, 20), dtype=np.uint8)
    resized = resize_image(small, 512, 512)
    assert resized.shape == (512, 512, 3)

    blurred = apply_gaussian_blur(resized, kernel_size=5)
    assert blurred.shape == (512, 512, 3)
