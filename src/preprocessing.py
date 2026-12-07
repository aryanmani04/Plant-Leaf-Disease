"""
Stage 1 — Image Preprocessing Module.

This module prepares raw plant leaf photographs for color-based segmentation:
1. Input validation and color format normalization (grayscale/RGBA -> BGR uint8).
2. Resizing to a standard 512 x 512 resolution.
3. Gaussian smoothing (5 x 5 default) to suppress sensor noise.
4. BGR -> CIE LAB conversion.
5. CLAHE (Contrast Limited Adaptive Histogram Equalization) applied ONLY to
   the Lightness (L) channel so lighting becomes more uniform without
   distorting the color channels (a* and b*) needed for lesion detection.
6. Merging enhanced L with original a* and b* and converting back to BGR.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import PreprocessingConfig
from src.utils import ensure_bgr_uint8


@dataclass
class PreprocessingResult:
    """Stores all intermediate and final images produced during preprocessing."""

    original_bgr: np.ndarray        # Validated original image (original dimensions)
    resized_bgr: np.ndarray         # Resized to 512 x 512 BGR
    blurred_bgr: np.ndarray         # After Gaussian Blur
    lab_before_clahe: np.ndarray    # LAB image before contrast enhancement
    l_channel_before: np.ndarray    # Original Lightness channel (L)
    l_channel_after: np.ndarray     # Lightness channel after CLAHE
    lab_after_clahe: np.ndarray     # LAB image with enhanced L + original a*, b*
    enhanced_bgr: np.ndarray        # Final preprocessed BGR image ready for segmentation


def validate_image(image: np.ndarray) -> np.ndarray:
    """Validate an input image array and convert it to 3-channel uint8 BGR.

    Raises ValueError with an understandable message if the image is None,
    empty, has invalid dimensions, or contains zero pixels.
    """
    if image is None:
        raise ValueError("No image was provided (received None).")
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Expected a NumPy ndarray image, got {type(image).__name__}.")
    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("The provided image has zero width or height.")

    return ensure_bgr_uint8(image)


def resize_image(
    image_bgr: np.ndarray,
    target_width: int = 512,
    target_height: int = 512,
) -> np.ndarray:
    """Resize the input image to a standard size (default 512 x 512 pixels).

    Why we choose the interpolation method dynamically:
    - cv2.INTER_AREA is best when shrinking a larger image (reduces aliasing).
    - cv2.INTER_LINEAR is smooth and fast when enlarging a smaller image.

    Limitation documented for students:
    Resizing rectangular photos directly to a square 512 x 512 frame introduces
    aspect-ratio distortion if the original photo is not square. However, it
    keeps morphological kernel sizes (7x7, 3x3) and pixel-area thresholds
    consistent across all inputs.
    """
    current_h, current_w = image_bgr.shape[:2]
    if current_w == target_width and current_h == target_height:
        return image_bgr.copy()

    if current_w > target_width or current_h > target_height:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR

    return cv2.resize(image_bgr, (target_width, target_height), interpolation=interpolation)


def apply_gaussian_blur(image_bgr: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian smoothing using a square kernel (default 5 x 5).

    Why Gaussian Blur is necessary before segmentation:
    Camera sensors and leaf surface textures introduce tiny pixel-to-pixel
    intensity fluctuations. Gaussian blur averages each pixel with its
    neighbors (giving higher weight to closer pixels), which:
    - Reduces high-frequency noise
    - Makes Otsu and fixed thresholding more stable
    - Prevents isolated noisy pixels from creating false spots
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"Gaussian kernel size must be a positive odd integer (got {kernel_size}).")
    if kernel_size == 1:
        return image_bgr.copy()

    # sigmaX=0 lets OpenCV compute the standard deviation automatically from kernel_size.
    return cv2.GaussianBlur(image_bgr, (kernel_size, kernel_size), sigmaX=0)


def convert_bgr_to_lab(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image into CIE LAB color space.

    The three LAB channels represent:
    - L (Lightness): brightness from black (0) to white (255 in OpenCV uint8).
    - a*: green-to-red axis (centered at 128 in OpenCV; <128 = green, >128 = red).
    - b*: blue-to-yellow axis (centered at 128 in OpenCV; <128 = blue, >128 = yellow).
    """
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)


def apply_clahe_to_lab(
    image_lab: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply CLAHE strictly to the L (Lightness) channel of a LAB image.

    Why we ONLY enhance the L channel:
    Applying histogram equalization to all RGB channels or to a* and b* would
    shift actual colors (for example turning healthy light-green into yellow),
    which would severely harm disease spot detection. Enhancing only L
    balances shadows and uneven lighting while keeping true color hues intact.

    Returns:
        (enhanced_bgr, lab_after_clahe, l_before, l_after)
    """
    # Split the 3-channel LAB array into separate 2D arrays for L, a*, and b*
    l_channel, a_channel, b_channel = cv2.split(image_lab)

    # Create OpenCV's Contrast Limited Adaptive Histogram Equalization object.
    # - clipLimit caps local contrast amplification so noise is not over-enhanced.
    # - tileGridSize divides the image into an 8x8 grid of local tiles.
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    # Merge the enhanced Lightness channel back with the UNCHANGED a* and b* channels
    lab_after = cv2.merge([l_enhanced, a_channel, b_channel])

    # Convert back from LAB to BGR for downstream HSV extraction and display
    enhanced_bgr = cv2.cvtColor(lab_after, cv2.COLOR_LAB2BGR)
    return enhanced_bgr, lab_after, l_channel, l_enhanced


def preprocess_image(
    image: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    """Run the complete Stage 1 preprocessing pipeline on an input image."""
    cfg = config if config is not None else PreprocessingConfig()
    cfg.validate()

    # Step 1: Validate and normalize to 3-channel uint8 BGR
    original_bgr = validate_image(image)

    # Step 2: Standardize dimensions to 512 x 512
    resized_bgr = resize_image(original_bgr, cfg.target_width, cfg.target_height)

    # Step 3: Reduce sensor noise with 5 x 5 Gaussian Blur
    blurred_bgr = apply_gaussian_blur(resized_bgr, cfg.gaussian_kernel_size)

    # Step 4: Convert blurred image from BGR to CIE LAB
    lab_before = convert_bgr_to_lab(blurred_bgr)

    # Step 5: Apply CLAHE to the L channel only, merge, and convert back to BGR
    enhanced_bgr, lab_after, l_before, l_after = apply_clahe_to_lab(
        lab_before,
        clip_limit=cfg.clahe_clip_limit,
        tile_grid_size=cfg.clahe_tile_grid_size,
    )

    return PreprocessingResult(
        original_bgr=original_bgr,
        resized_bgr=resized_bgr,
        blurred_bgr=blurred_bgr,
        lab_before_clahe=lab_before,
        l_channel_before=l_before,
        l_channel_after=l_after,
        lab_after_clahe=lab_after,
        enhanced_bgr=enhanced_bgr,
    )
