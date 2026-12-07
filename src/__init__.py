"""
Plant Leaf Disease Spot Segmentation & Severity Estimation Package.

This package implements a classical Digital Image Processing (DIP) pipeline
using OpenCV, NumPy, scikit-image, and scikit-learn (K-Means only) to:
1. Preprocess leaf images (validation, resizing, Gaussian blur, LAB CLAHE).
2. Extract the complete leaf foreground using HSV thresholding and morphology.
3. Segment visible chlorotic and necrotic lesion spots in CIE LAB color space.
4. Quantify total leaf area, diseased area, severity percentage, and spot count.
5. Visualize intermediate and final stages with lesion contours and overlays.
6. Evaluate segmentation accuracy against manually annotated ground-truth masks.
"""

from src.config import (
    HSVLeafConfig,
    LesionSegmentationConfig,
    PipelineConfig,
    PreprocessingConfig,
    QuantificationConfig,
    VisualizationConfig,
)

__all__ = [
    "PreprocessingConfig",
    "HSVLeafConfig",
    "LesionSegmentationConfig",
    "QuantificationConfig",
    "VisualizationConfig",
    "PipelineConfig",
]
