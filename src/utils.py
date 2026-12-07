"""
Utility functions for image I/O, color conversions, mask validation,
report generation (CSV, JSON, HTML), and ZIP archive handling.
"""

from __future__ import annotations

import html
import io
import json
import logging
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import SUPPORTED_IMAGE_EXTENSIONS


def get_logger(name: str = "leaf_disease_dip") -> logging.Logger:
    """Create or retrieve a cleanly formatted logger for the application."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def is_supported_image_file(filename: str | Path) -> bool:
    """Return True if the filename has a supported image extension."""
    suffix = Path(filename).suffix.lower()
    return suffix in SUPPORTED_IMAGE_EXTENSIONS


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image into standard RGB order for display.

    OpenCV reads and processes color images in Blue-Green-Red (BGR) channel
    order, whereas Streamlit, Matplotlib, and Pillow expect Red-Green-Blue (RGB).
    Always convert before displaying to prevent swapped red/blue colors.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot convert an empty image from BGR to RGB.")
    if image_bgr.ndim == 2:
        # Grayscale image: duplicate into 3 identical channels so RGB display works.
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image_rgb: np.ndarray) -> np.ndarray:
    """Convert a standard RGB image (e.g., from Pillow) into OpenCV BGR order."""
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("Cannot convert an empty image from RGB to BGR.")
    if image_rgb.ndim == 2:
        return cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def load_image_from_path(image_path: str | Path) -> np.ndarray:
    """Load an image file from disk as an OpenCV BGR uint8 NumPy array.

    Uses np.fromfile + cv2.imdecode so that paths containing spaces or
    non-ASCII characters work reliably on Windows.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, but got a directory: {path}")
    if not is_supported_image_file(path):
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported formats: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
        )

    raw_bytes = path.read_bytes()
    return load_image_from_bytes(raw_bytes, filename=path.name)


def load_image_from_bytes(file_bytes: bytes, filename: str = "uploaded_image") -> np.ndarray:
    """Decode raw image bytes (for example from Streamlit file_uploader) into BGR uint8.

    Handles:
    - Corrupted or empty files
    - Grayscale images (converted to 3-channel BGR)
    - RGBA transparent images (composited onto a black/neutral background then converted to BGR)
    - Standard RGB/BGR JPEG, PNG, BMP, TIFF, WebP images
    """
    if not file_bytes:
        raise ValueError(f"The file '{filename}' is empty (0 bytes).")

    # First try OpenCV's imdecode preserving original channels (UNCHANGED)
    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(np_buffer, cv2.IMREAD_UNCHANGED)

    if decoded is None:
        # Fall back to Pillow for edge-case formats OpenCV might not decode directly
        try:
            with Image.open(io.BytesIO(file_bytes)) as pil_img:
                pil_img.load()
                if pil_img.mode == "RGBA":
                    # Composite transparent areas cleanly onto a dark background
                    background = Image.new("RGB", pil_img.size, (0, 0, 0))
                    background.paste(pil_img, mask=pil_img.split()[3])
                    rgb_array = np.array(background)
                else:
                    rgb_array = np.array(pil_img.convert("RGB"))
                return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(
                f"Could not decode '{filename}'. The file may be corrupted or not a valid image."
            ) from exc

    return ensure_bgr_uint8(decoded)


def ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize a NumPy image array to 3-channel uint8 BGR format.

    This guarantees that downstream OpenCV operations always receive an
    array of shape (Height, Width, 3) with pixel values in [0, 255].
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or invalid.")

    # Convert floating-point or 16-bit images safely to 8-bit [0, 255]
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            max_val = float(np.nanmax(image)) if image.size > 0 else 1.0
            scaled = image * 255.0 if max_val <= 1.0 else image
            image = np.clip(scaled, 0, 255).astype(np.uint8)
        elif image.dtype == np.uint16:
            # 16-bit images store values in [0, 65535]; shift right by 8 bits to [0, 255]
            image = (image >> 8).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        # Grayscale (H, W) -> 3-channel BGR (H, W, 3)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 3:
            return image.copy()
        if channels == 4:
            # BGRA image: blend transparent pixels over a black background using alpha
            bgr = image[:, :, :3].astype(np.float32)
            alpha = (image[:, :, 3:4].astype(np.float32)) / 255.0
            blended = (bgr * alpha).astype(np.uint8)
            return blended

    raise ValueError(
        f"Unsupported image shape {image.shape}. Expected 2D grayscale or 3D color (3 or 4 channels)."
    )


def load_binary_mask_from_path(mask_path: str | Path) -> np.ndarray:
    """Load a ground-truth or predicted mask file from disk as a clean 0/255 uint8 mask."""
    path = Path(mask_path)
    if not path.exists():
        raise FileNotFoundError(f"Mask file not found: {path}")
    return load_binary_mask_from_bytes(path.read_bytes(), filename=path.name)


def load_binary_mask_from_bytes(file_bytes: bytes, filename: str = "mask") -> np.ndarray:
    """Decode raw mask bytes into a strict 2D binary mask (values 0 or 255, dtype uint8)."""
    if not file_bytes:
        raise ValueError(f"Mask file '{filename}' is empty (0 bytes).")

    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(np_buffer, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"Could not decode mask file '{filename}'.")

    return normalize_binary_mask(decoded)


def normalize_binary_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Convert any 2D or 3D mask array into a strict 2D uint8 binary mask (0 or 255).

    Why this matters:
    Annotation tools sometimes save binary masks as 3-channel PNGs or with
    JPEG compression artifacts (values like 2, 253 instead of pure 0 and 255).
    Thresholding at 127 ensures every pixel is cleanly either 0 (background)
    or 255 (foreground).
    """
    if mask is None or not isinstance(mask, np.ndarray) or mask.size == 0:
        raise ValueError("Mask array is empty or invalid.")

    if mask.ndim == 3:
        if mask.shape[2] == 4:
            gray = cv2.cvtColor(mask, cv2.COLOR_BGRA2GRAY)
        elif mask.shape[2] == 3:
            gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        elif mask.shape[2] == 1:
            gray = mask[:, :, 0]
        else:
            raise ValueError(f"Unexpected mask channel count: {mask.shape}")
    elif mask.ndim == 2:
        gray = mask
    else:
        raise ValueError(f"Mask must be 2D or 3D, got shape {mask.shape}.")

    # Handle boolean masks or 0/1 masks cleanly
    if gray.dtype == bool:
        return (gray.astype(np.uint8)) * 255

    max_val = float(np.max(gray))
    if max_val <= 1.0:
        return np.where(gray > 0, 255, 0).astype(np.uint8)

    gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)
    binary = np.where(gray_uint8 > threshold, 255, 0).astype(np.uint8)
    return binary


def encode_image_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    """Encode a BGR or grayscale NumPy image to PNG bytes for download buttons."""
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise RuntimeError("Failed to encode image as PNG.")
    return encoded.tobytes()


def save_image(image_bgr: np.ndarray, output_path: str | Path) -> Path:
    """Save a BGR or grayscale image to disk safely on Windows."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    png_bytes = encode_image_to_png_bytes(image_bgr)
    path.write_bytes(png_bytes)
    return path


def extract_images_from_zip(zip_bytes: bytes) -> list[tuple[str, bytes]]:
    """Extract all supported image files from an uploaded ZIP archive.

    Skips macOS metadata entries (__MACOSX) and directories automatically.
    Returns a sorted list of (filename, raw_bytes) pairs.
    """
    extracted: list[tuple[str, bytes]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir():
                    continue
                if "__MACOSX" in info.filename or Path(info.filename).name.startswith("."):
                    continue
                if is_supported_image_file(info.filename):
                    extracted.append((Path(info.filename).name, zf.read(info.filename)))
    except zipfile.BadZipFile as exc:
        raise ValueError("Uploaded file is not a valid ZIP archive.") from exc

    return extracted


def create_images_zip_bytes(named_images_bgr: dict[str, np.ndarray]) -> bytes:
    """Package multiple processed BGR images into an in-memory ZIP archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, img in named_images_bgr.items():
            png_bytes = encode_image_to_png_bytes(img)
            arc_name = name if name.lower().endswith(".png") else f"{Path(name).stem}_overlay.png"
            zf.writestr(arc_name, png_bytes)
    buffer.seek(0)
    return buffer.getvalue()


def build_single_image_report_dict(
    filename: str,
    original_shape: tuple[int, int, int],
    processed_shape: tuple[int, int, int],
    config_dict: dict[str, Any],
    quantification_dict: dict[str, Any],
    warnings: list[str],
    status: str,
) -> dict[str, Any]:
    """Build a structured dictionary for JSON, CSV, and HTML per-image reports."""
    return {
        "report_title": "Plant Leaf Disease Spot Segmentation & Severity Analysis Report",
        "disclaimer": (
            "This report presents classical Digital Image Processing segmentation of "
            "visually discolored leaf regions. It is not a biological or agricultural diagnosis."
        ),
        "filename": filename,
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "original_dimensions_hwc": list(original_shape),
        "processed_dimensions_hwc": list(processed_shape),
        "segmentation_method": config_dict.get("lesion", {}).get("method", "unknown"),
        "parameters": config_dict,
        "quantification": quantification_dict,
        "warnings": warnings,
    }


def build_json_report(report_dict: dict[str, Any]) -> str:
    """Serialize a single-image report dictionary to formatted JSON text."""
    return json.dumps(report_dict, indent=2)


def build_html_report(report_dict: dict[str, Any]) -> str:
    """Generate a clean, self-contained HTML report for a single analyzed leaf."""
    quant = report_dict.get("quantification", {})
    lesion_params = report_dict.get("parameters", {}).get("lesion", {})
    hsv_params = report_dict.get("parameters", {}).get("hsv_leaf", {})
    pre_params = report_dict.get("parameters", {}).get("preprocessing", {})

    warnings_list = report_dict.get("warnings", [])
    warnings_html = (
        "<ul>" + "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings_list) + "</ul>"
        if warnings_list
        else "<p>No processing warnings.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Leaf Analysis Report - {html.escape(str(report_dict.get('filename', 'leaf')))}</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; color: #1f2937; margin: 32px; line-height: 1.5; }}
    h1 {{ font-size: 22px; border-bottom: 2px solid #2e7d32; padding-bottom: 8px; }}
    h2 {{ font-size: 16px; margin-top: 24px; color: #2e7d32; }}
    table {{ border-collapse: collapse; width: 100%; max-width: 720px; margin-top: 8px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px 12px; text-align: left; }}
    th {{ background-color: #f3f4f6; width: 45%; }}
    .note {{ background: #f9fafb; border-left: 4px solid #6b7280; padding: 10px 14px; margin-top: 16px; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>{html.escape(str(report_dict.get('report_title', '')))}</h1>
  <div class="note">{html.escape(str(report_dict.get('disclaimer', '')))}</div>

  <h2>1. Image Information</h2>
  <table>
    <tr><th>Filename</th><td>{html.escape(str(report_dict.get('filename', '')))}</td></tr>
    <tr><th>Processing Date/Time</th><td>{html.escape(str(report_dict.get('processed_at', '')))}</td></tr>
    <tr><th>Status</th><td>{html.escape(str(report_dict.get('status', '')))}</td></tr>
    <tr><th>Original Dimensions (H x W x C)</th><td>{html.escape(str(report_dict.get('original_dimensions_hwc', '')))}</td></tr>
    <tr><th>Processed Dimensions (H x W x C)</th><td>{html.escape(str(report_dict.get('processed_dimensions_hwc', '')))}</td></tr>
    <tr><th>Segmentation Method</th><td>{html.escape(str(report_dict.get('segmentation_method', '')))}</td></tr>
  </table>

  <h2>2. Severity &amp; Quantification Results</h2>
  <table>
    <tr><th>Total Leaf Area (pixels)</th><td>{quant.get('total_leaf_area', 0):,}</td></tr>
    <tr><th>Visually Detected Lesion Area (pixels)</th><td>{quant.get('lesion_area', 0):,}</td></tr>
    <tr><th>Estimated Disease Severity (%)</th><td>{quant.get('severity_percentage', 0.0):.2f}%</td></tr>
    <tr><th>Severity Grade (Project Thresholds)</th><td>{html.escape(str(quant.get('severity_grade', 'N/A')))}</td></tr>
    <tr><th>Detected Lesion Spots</th><td>{quant.get('spot_count', 0)}</td></tr>
    <tr><th>Average Lesion Size (pixels)</th><td>{quant.get('average_lesion_size', 0.0):.2f}</td></tr>
    <tr><th>Largest Lesion Size (pixels)</th><td>{quant.get('largest_lesion_size', 0)}</td></tr>
  </table>

  <h2>3. Key Processing Parameters</h2>
  <table>
    <tr><th>Gaussian Blur Kernel</th><td>{pre_params.get('gaussian_kernel_size', 5)} x {pre_params.get('gaussian_kernel_size', 5)}</td></tr>
    <tr><th>CLAHE Clip Limit / Tile Grid</th><td>{pre_params.get('clahe_clip_limit', 2.0)} / {pre_params.get('clahe_tile_grid_size', [8, 8])}</td></tr>
    <tr><th>Primary HSV Hue Range</th><td>{hsv_params.get('hue_min')} to {hsv_params.get('hue_max')}</td></tr>
    <tr><th>Primary HSV Saturation Range</th><td>{hsv_params.get('sat_min')} to {hsv_params.get('sat_max')}</td></tr>
    <tr><th>Primary HSV Value Range</th><td>{hsv_params.get('val_min')} to {hsv_params.get('val_max')}</td></tr>
    <tr><th>LAB a* / b* Thresholds</th><td>a*={lesion_params.get('a_threshold')} ({lesion_params.get('a_direction')}), b*={lesion_params.get('b_threshold')} ({lesion_params.get('b_direction')})</td></tr>
    <tr><th>Channel Combination Mode</th><td>{html.escape(str(lesion_params.get('combine_mode', 'or')))}</td></tr>
    <tr><th>Minimum Lesion Component Area</th><td>{lesion_params.get('min_lesion_area', 20)} pixels</td></tr>
  </table>

  <h2>4. Processing Warnings</h2>
  {warnings_html}
</body>
</html>
"""
