"""
Central Digital Image Processing Pipeline Coordinator.

This module connects all independent stages into one clean, reusable entry point:
1. Input validation
2. Image preprocessing (512 x 512 resize, 5 x 5 Gaussian blur, LAB L-channel CLAHE)
3. Leaf foreground extraction (HSV thresholding, closing, opening, largest contour)
4. Lesion segmentation (CIE LAB a*/b* fixed/Otsu or K-Means k=3 + morphological opening)
5. Quantification & severity estimation (leaf area, lesion area, severity %, spot count, grade)
6. Visualization generation (all 5 required stages + leaf overlay + contours)

Important architectural rule:
This module has ZERO dependency on Streamlit. It can be called from the
Streamlit dashboard, CLI scripts, experimental comparisons, or pytest tests.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import PipelineConfig
from src.preprocessing import PreprocessingResult, preprocess_image
from src.quantification import QuantificationResult, quantify_disease
from src.segmentation import (
    LeafSegmentationResult,
    LesionSegmentationResult,
    extract_leaf_mask,
    segment_lesions,
)
from src.utils import (
    build_single_image_report_dict,
    get_logger,
    load_image_from_bytes,
    load_image_from_path,
)
from src.visualization import VisualizationBundle, generate_visualizations

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """Complete structured output returned by `process_image()`."""

    filename: str
    status: str  # "success", "warning", or "error"
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)

    # Stage outputs (None only if an early fatal input/config error occurred)
    preprocessing: PreprocessingResult | None = None
    leaf_segmentation: LeafSegmentationResult | None = None
    lesion_segmentation: LesionSegmentationResult | None = None
    quantification: QuantificationResult | None = None
    visualizations: VisualizationBundle | None = None

    # Snapshot of the configuration used to produce this result
    config_used: dict[str, Any] = field(default_factory=dict)

    @property
    def is_successful(self) -> bool:
        """True if processing completed without a fatal error."""
        return self.status in {"success", "warning"}

    def to_report_dict(self) -> dict[str, Any]:
        """Build a report dictionary suitable for JSON or HTML export."""
        orig_shape = (
            self.preprocessing.original_bgr.shape if self.preprocessing is not None else (0, 0, 0)
        )
        proc_shape = (
            self.preprocessing.resized_bgr.shape if self.preprocessing is not None else (0, 0, 0)
        )
        quant_dict = (
            self.quantification.to_summary_dict()
            if self.quantification is not None
            else {
                "is_valid": False,
                "total_leaf_area": 0,
                "lesion_area": 0,
                "healthy_area": 0,
                "severity_percentage": 0.0,
                "spot_count": 0,
                "severity_grade": "Error",
                "average_lesion_size": 0.0,
                "largest_lesion_size": 0,
                "error_message": self.error_message or "",
            }
        )
        return build_single_image_report_dict(
            filename=self.filename,
            original_shape=orig_shape,
            processed_shape=proc_shape,
            config_dict=self.config_used,
            quantification_dict=quant_dict,
            warnings=self.warnings,
            status=self.status,
        )

    def to_batch_row(self) -> dict[str, Any]:
        """Return a flat summary row for batch processing tables and CSV export."""
        if self.quantification is None or not self.quantification.is_valid:
            return {
                "Filename": self.filename,
                "Total Leaf Area (px)": 0,
                "Lesion Area (px)": 0,
                "Severity (%)": 0.0,
                "Spot Count": 0,
                "Severity Grade": (
                    self.quantification.severity_grade
                    if self.quantification is not None
                    else "Error"
                ),
                "Processing Status": f"Failed: {self.error_message or 'No valid leaf detected'}",
            }

        status_text = "Success" if not self.warnings else f"Success ({len(self.warnings)} warning(s))"
        return {
            "Filename": self.filename,
            "Total Leaf Area (px)": self.quantification.total_leaf_area,
            "Lesion Area (px)": self.quantification.lesion_area,
            "Severity (%)": round(self.quantification.severity_percentage, 2),
            "Spot Count": self.quantification.spot_count,
            "Severity Grade": self.quantification.severity_grade,
            "Processing Status": status_text,
        }


def process_image(
    image: np.ndarray,
    config: PipelineConfig | None = None,
    filename: str = "image",
) -> PipelineResult:
    """Run the complete end-to-end DIP pipeline on an OpenCV BGR NumPy image.

    Gracefully catches invalid inputs, invalid parameters, and unexpected
    OpenCV runtime errors so a single bad image never crashes the application.
    """
    cfg = config if config is not None else PipelineConfig()
    warnings: list[str] = []

    try:
        cfg.validate()
    except ValueError as exc:
        logger.warning("Configuration error for '%s': %s", filename, exc)
        return PipelineResult(
            filename=filename,
            status="error",
            error_message=f"Invalid configuration: {exc}",
            config_used=cfg.to_dict(),
        )

    try:
        # Stage 1: Validation, 512x512 Resize, Gaussian Blur, LAB CLAHE
        prep_res = preprocess_image(image, cfg.preprocessing)

        # Stage 2: Leaf Foreground Extraction (HSV + Closing/Opening + Prominent Single Leaf)
        leaf_res = extract_leaf_mask(
            prep_res.enhanced_bgr,
            cfg.hsv_leaf,
            raw_bgr=prep_res.blurred_bgr,
        )
        warnings.extend(leaf_res.warnings)

        # Stage 3: Lesion Segmentation (CIE LAB Fixed / Otsu / K-Means + Shadow Suppression + Refinement)
        lesion_res = segment_lesions(
            enhanced_bgr=prep_res.enhanced_bgr,
            leaf_mask=leaf_res.leaf_mask,
            config=cfg.lesion,
            compute_kmeans_comparison=cfg.compute_kmeans_comparison,
            raw_bgr=prep_res.blurred_bgr,
        )
        warnings.extend(lesion_res.warnings)

        # Stage 4: Quantification & Severity Grading
        quant_res = quantify_disease(
            leaf_mask=leaf_res.leaf_mask,
            lesion_mask=lesion_res.final_lesion_mask,
            config=cfg.quantification,
        )
        if not quant_res.is_valid and quant_res.error_message:
            warnings.append(quant_res.error_message)

        # Stage 5: Visual Overlays (5 pipeline stages + leaf overlay + spot contours)
        vis_res = generate_visualizations(
            resized_bgr=prep_res.resized_bgr,
            enhanced_bgr=prep_res.enhanced_bgr,
            leaf_mask=leaf_res.leaf_mask,
            lesion_mask=lesion_res.final_lesion_mask,
            components=quant_res.components,
            kmeans_label_map=(
                lesion_res.kmeans_result.label_map
                if lesion_res.kmeans_result is not None
                else None
            ),
            kmeans_selected_clusters=(
                lesion_res.kmeans_result.selected_clusters
                if lesion_res.kmeans_result is not None
                else None
            ),
            config=cfg.visualization,
        )

        status = "success" if not warnings else "warning"
        return PipelineResult(
            filename=filename,
            status=status,
            error_message=None,
            warnings=warnings,
            preprocessing=prep_res,
            leaf_segmentation=leaf_res,
            lesion_segmentation=lesion_res,
            quantification=quant_res,
            visualizations=vis_res,
            config_used=cfg.to_dict(),
        )

    except (ValueError, cv2.error) as exc:
        logger.error("Processing failed for '%s': %s", filename, exc)
        return PipelineResult(
            filename=filename,
            status="error",
            error_message=str(exc),
            warnings=warnings,
            config_used=cfg.to_dict(),
        )
    except Exception as exc:  # pragma: no cover - defensive catch for unexpected runtime issues
        logger.exception("Unexpected error processing '%s'", filename)
        return PipelineResult(
            filename=filename,
            status="error",
            error_message=f"Unexpected processing error: {exc}",
            warnings=warnings,
            config_used=cfg.to_dict(),
        )


def process_image_path(
    image_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Load an image file from disk and run the complete DIP pipeline."""
    path = Path(image_path)
    try:
        image_bgr = load_image_from_path(path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        return PipelineResult(
            filename=path.name,
            status="error",
            error_message=str(exc),
            config_used=(config or PipelineConfig()).to_dict(),
        )
    return process_image(image_bgr, config=config, filename=path.name)


def process_image_bytes(
    file_bytes: bytes,
    filename: str,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Decode raw uploaded bytes and run the complete DIP pipeline."""
    try:
        image_bgr = load_image_from_bytes(file_bytes, filename=filename)
    except ValueError as exc:
        return PipelineResult(
            filename=filename,
            status="error",
            error_message=str(exc),
            config_used=(config or PipelineConfig()).to_dict(),
        )
    return process_image(image_bgr, config=config, filename=filename)


def compare_segmentation_methods(
    image: np.ndarray,
    base_config: PipelineConfig | None = None,
    filename: str = "image",
) -> dict[str, PipelineResult]:
    """Run Fixed, Otsu, and K-Means segmentation on the same image for side-by-side comparison."""
    base = base_config if base_config is not None else PipelineConfig()
    results: dict[str, PipelineResult] = {}

    for method in ("fixed", "otsu", "kmeans"):
        cfg_copy = deepcopy(base)
        cfg_copy.lesion.method = method
        results[method] = process_image(image, config=cfg_copy, filename=filename)

    return results
