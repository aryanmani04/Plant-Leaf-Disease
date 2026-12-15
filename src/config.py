"""
Configuration module for the Plant Leaf Disease DIP pipeline.

All adjustable parameters are stored in clean Python dataclasses instead of
global mutable variables. This makes the pipeline deterministic, easy to test,
and easy to connect to Streamlit sliders.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# Supported image file extensions for upload and folder scanning
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


@dataclass
class PreprocessingConfig:
    """Settings for Stage 1: Image Preprocessing."""

    # Every input image is resized to 512 x 512 so that morphological kernel
    # sizes and minimum pixel-area thresholds behave consistently across images.
    target_width: int = 512
    target_height: int = 512

    # Gaussian blur kernel size (must be a positive odd number, e.g., 3, 5, 7).
    # Default is 5 (creates a 5 x 5 smoothing kernel).
    gaussian_kernel_size: int = 5

    # CLAHE parameters applied ONLY to the LAB Lightness (L) channel.
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)

    def validate(self) -> None:
        """Check that all preprocessing settings are valid."""
        if self.target_width <= 0 or self.target_height <= 0:
            raise ValueError("Target image width and height must be positive integers.")

        if self.gaussian_kernel_size < 1 or self.gaussian_kernel_size % 2 == 0:
            raise ValueError(
                f"Gaussian kernel size must be a positive odd integer (got {self.gaussian_kernel_size})."
            )

        if self.clahe_clip_limit <= 0:
            raise ValueError(
                f"CLAHE clip limit must be greater than 0 (got {self.clahe_clip_limit})."
            )

        grid_w, grid_h = self.clahe_tile_grid_size
        if grid_w < 1 or grid_h < 1:
            raise ValueError("CLAHE tile grid dimensions must be positive integers.")


@dataclass
class HSVLeafConfig:
    """Settings for Stage 2: Leaf Foreground Extraction in HSV color space.

    Note on OpenCV HSV ranges:
    - Hue (H) ranges from 0 to 179 (representing 0° to 358° in steps of 2°).
    - Saturation (S) ranges from 0 to 255.
    - Value / Brightness (V) ranges from 0 to 255.
    """

    # Primary vegetation range: covers green and yellow-green leaf tissue.
    # Starting Hue at 18 retains yellowing (chlorotic) leaf areas.
    # Saturation >= 45 and Value >= 35 cleanly reject neutral gray/black/white backgrounds.
    hue_min: int = 18
    hue_max: int = 95
    sat_min: int = 45
    sat_max: int = 255
    val_min: int = 35
    val_max: int = 255

    # Optional secondary range for brown/yellow-brown necrotic leaf margins.
    # Hue starts at 8 (instead of 0) to reduce false matches with pink/red human skin
    # while still keeping brown diseased tissue along leaf rims.
    use_discolored_range: bool = True
    discolored_hue_min: int = 8
    discolored_hue_max: int = 25
    discolored_sat_min: int = 50
    discolored_sat_max: int = 255
    discolored_val_min: int = 35
    discolored_val_max: int = 220

    # Isolate ONE prominent foreground leaf (excludes background soil, hands, and
    # cluttered surrounding foliage using adjacent-only discolored attachment,
    # clutter-triggered OpenCV GrabCut, thin-bridge separation, and centrality scoring).
    isolate_prominent_leaf: bool = True

    # Elliptical structuring element size for morphological closing & opening.
    # Default is 7 (creates a 7 x 7 ellipse).
    morph_kernel_size: int = 7

    # Minimum number of pixels required for a contour to be considered a valid leaf.
    # On a 512 x 512 image (262,144 pixels), 1,500 pixels is ~0.57% of the frame.
    min_leaf_area_pixels: int = 1500

    def validate(self) -> None:
        """Validate HSV bounds and morphology kernel size."""
        _validate_hsv_range(
            "Primary HSV",
            self.hue_min,
            self.hue_max,
            self.sat_min,
            self.sat_max,
            self.val_min,
            self.val_max,
        )
        if self.use_discolored_range:
            _validate_hsv_range(
                "Discolored HSV",
                self.discolored_hue_min,
                self.discolored_hue_max,
                self.discolored_sat_min,
                self.discolored_sat_max,
                self.discolored_val_min,
                self.discolored_val_max,
            )

        if self.morph_kernel_size < 1 or self.morph_kernel_size % 2 == 0:
            raise ValueError(
                f"Leaf morphology kernel size must be a positive odd integer (got {self.morph_kernel_size})."
            )

        if self.min_leaf_area_pixels < 1:
            raise ValueError("Minimum leaf area must be at least 1 pixel.")


@dataclass
class LesionSegmentationConfig:
    """Settings for Stage 3: Diseased Lesion Segmentation in CIE LAB color space.

    Note on OpenCV 8-bit LAB representation:
    - L* is scaled to [0, 255] (0 = black, 255 = white).
    - a* is shifted by +128 into [0, 255]:
        * Values < 128 lean toward GREEN (healthy chlorophyll).
        * Values > 128 lean toward RED/MAGENTA (brown/necrotic spots often have higher a*).
    - b* is shifted by +128 into [0, 255]:
        * Values < 128 lean toward BLUE.
        * Values > 128 lean toward YELLOW (chlorotic spots often have higher b*).
    """

    # Segmentation method: "otsu", "fixed", or "kmeans"
    method: str = "otsu"

    # Fixed threshold values (used directly when method == "fixed")
    # Healthy green foliage typically sits around a* in [80, 108] and b* in [145, 172];
    # brown necrosis raises a* (> 115) and yellow chlorosis raises b* (> 180) and a*.
    a_threshold: int = 115
    b_threshold: int = 180

    # Minimum intra-leaf standard deviation required before applying Otsu thresholding
    # to a channel. Because Otsu assumes a bimodal histogram (healthy + diseased),
    # skipping channels with tiny spread prevents splitting a uniform healthy leaf in half.
    otsu_min_std: float = 6.5

    # Threshold direction for each LAB channel: "above" (> thresh) or "below" (< thresh)
    a_direction: str = "above"
    b_direction: str = "above"

    # How to combine the a* and b* candidate masks:
    # "or"     -> pixel is flagged if detected in a* OR b* (captures both necrosis & chlorosis)
    # "and"    -> pixel must be detected in BOTH a* AND b* (stricter, fewer false positives)
    # "a_only" -> use only the a* channel mask
    # "b_only" -> use only the b* channel mask
    combine_mode: str = "or"

    # K-Means clustering settings (used when method == "kmeans" or comparison is requested)
    kmeans_k: int = 3
    # Feature set for K-Means: "ab" (color only, lighting-invariant) or "lab" (includes lightness)
    kmeans_features: str = "ab"
    # Cluster selection strategy: "auto" (color heuristic) or "manual" (user picks cluster IDs)
    kmeans_cluster_mode: str = "auto"
    kmeans_manual_clusters: tuple[int, ...] = (2,)
    kmeans_random_state: int = 42

    # Morphological opening kernel size to remove tiny isolated noise pixels (default 3 x 3)
    morph_kernel_size: int = 3

    # Minimum connected component area (in pixels) to retain in the final lesion mask
    min_lesion_area: int = 20

    # Shadow & Healthy-Green Suppression (Classical Illumination-Invariant Guard):
    # In CIE LAB, dark shadows compress a* and b* toward neutral (128), making
    # shadowed healthy green look less green than sunlit green and tricking Otsu/K-Means.
    # Enabling this filter uses illumination-invariant HSV Hue and raw brightness (L*)
    # to prevent shadowed green foliage and deep dark neutral shadows from counting as lesions.
    suppress_shadows: bool = True
    shadow_l_threshold: int = 55
    healthy_green_hue_min: int = 34
    healthy_green_hue_max: int = 92
    # Minimum LAB b* value required for Otsu yellow-chlorosis candidates (prevents
    # warm sunlit green foliage around b*=145..160 from being flagged as yellow disease)
    min_chlorosis_b: int = 165

    def validate(self) -> None:
        """Validate lesion segmentation settings."""
        valid_methods = {"fixed", "otsu", "kmeans"}
        if self.method not in valid_methods:
            raise ValueError(
                f"Invalid segmentation method '{self.method}'. Choose from {sorted(valid_methods)}."
            )

        if not (0 <= self.a_threshold <= 255):
            raise ValueError(
                f"LAB a* threshold must be between 0 and 255 (got {self.a_threshold})."
            )
        if not (0 <= self.b_threshold <= 255):
            raise ValueError(
                f"LAB b* threshold must be between 0 and 255 (got {self.b_threshold})."
            )

        valid_directions = {"above", "below"}
        if self.a_direction not in valid_directions:
            raise ValueError(f"a_direction must be 'above' or 'below' (got '{self.a_direction}').")
        if self.b_direction not in valid_directions:
            raise ValueError(f"b_direction must be 'above' or 'below' (got '{self.b_direction}').")

        valid_combine = {"or", "and", "a_only", "b_only"}
        if self.combine_mode not in valid_combine:
            raise ValueError(
                f"combine_mode must be one of {sorted(valid_combine)} (got '{self.combine_mode}')."
            )

        if self.kmeans_k < 2 or self.kmeans_k > 8:
            raise ValueError(f"K-Means k must be between 2 and 8 (got {self.kmeans_k}).")

        if self.kmeans_features not in {"ab", "lab"}:
            raise ValueError(
                f"kmeans_features must be 'ab' or 'lab' (got '{self.kmeans_features}')."
            )

        if self.kmeans_cluster_mode not in {"auto", "manual"}:
            raise ValueError(
                f"kmeans_cluster_mode must be 'auto' or 'manual' (got '{self.kmeans_cluster_mode}')."
            )

        if self.kmeans_cluster_mode == "manual":
            for cid in self.kmeans_manual_clusters:
                if cid < 0 or cid >= self.kmeans_k:
                    raise ValueError(
                        f"Manual cluster index {cid} is out of range for k={self.kmeans_k}."
                    )

        if self.morph_kernel_size < 1 or self.morph_kernel_size % 2 == 0:
            raise ValueError(
                f"Lesion morphology kernel size must be a positive odd integer (got {self.morph_kernel_size})."
            )

        if self.min_lesion_area < 0:
            raise ValueError("min_lesion_area cannot be negative.")

        if not (0 <= self.shadow_l_threshold <= 255):
            raise ValueError(
                f"shadow_l_threshold must be between 0 and 255 (got {self.shadow_l_threshold})."
            )
        if not (0 <= self.healthy_green_hue_min <= self.healthy_green_hue_max <= 179):
            raise ValueError("Healthy green hue bounds must satisfy 0 <= min <= max <= 179.")
        if not (0 <= self.min_chlorosis_b <= 255):
            raise ValueError("min_chlorosis_b must be between 0 and 255.")


@dataclass
class QuantificationConfig:
    """Settings for Stage 4: Quantification and Severity Grading."""

    # Minimum connected component area (in pixels) to count as an individual spot.
    min_spot_area: int = 20

    # Project-defined severity grade thresholds (percentage of leaf area).
    # Healthy:  < 2.0%
    # Mild:     2.0% <= severity < 15.0%
    # Moderate: 15.0% <= severity <= 40.0%
    # Severe:   > 40.0%
    healthy_max_exclusive: float = 2.0
    mild_max_exclusive: float = 15.0
    moderate_max_inclusive: float = 40.0

    def validate(self) -> None:
        """Validate quantification settings."""
        if self.min_spot_area < 1:
            raise ValueError("min_spot_area must be at least 1 pixel.")
        if not (0.0 < self.healthy_max_exclusive < self.mild_max_exclusive < self.moderate_max_inclusive < 100.0):
            raise ValueError("Severity thresholds must be strictly increasing within (0, 100).")


@dataclass
class VisualizationConfig:
    """Settings for Stage 5: Visual Overlays and Spot Annotations."""

    # Transparency of the colored lesion overlay (0.0 = invisible, 1.0 = solid).
    overlay_alpha: float = 0.40

    # Colors stored in OpenCV BGR order (Blue, Green, Red).
    lesion_fill_bgr: tuple[int, int, int] = (0, 0, 255)  # Red fill tint
    lesion_contour_bgr: tuple[int, int, int] = (0, 0, 255)  # Red boundary contour
    leaf_contour_bgr: tuple[int, int, int] = (0, 255, 0)  # Green leaf outline

    contour_thickness: int = 2

    # Optional bounding boxes and numbered spot IDs on the overlay
    show_spot_boxes: bool = False

    def validate(self) -> None:
        """Validate visualization settings."""
        if not (0.0 <= self.overlay_alpha <= 1.0):
            raise ValueError(f"overlay_alpha must be between 0.0 and 1.0 (got {self.overlay_alpha}).")
        if self.contour_thickness < 1:
            raise ValueError("contour_thickness must be at least 1.")


@dataclass
class PipelineConfig:
    """Master configuration object passed to the central DIP pipeline."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    hsv_leaf: HSVLeafConfig = field(default_factory=HSVLeafConfig)
    lesion: LesionSegmentationConfig = field(default_factory=LesionSegmentationConfig)
    quantification: QuantificationConfig = field(default_factory=QuantificationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    # When True, also compute K-Means output even if Otsu/Fixed is the active method
    # so the user can compare methods side-by-side without changing the input image.
    compute_kmeans_comparison: bool = False

    def validate(self) -> None:
        """Validate all sub-configurations."""
        self.preprocessing.validate()
        self.hsv_leaf.validate()
        self.lesion.validate()
        self.quantification.validate()
        self.visualization.validate()

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a plain JSON-serializable dictionary."""
        return asdict(self)


def _validate_hsv_range(
    label: str,
    h_min: int,
    h_max: int,
    s_min: int,
    s_max: int,
    v_min: int,
    v_max: int,
) -> None:
    """Validate that OpenCV HSV minimum and maximum values are within legal bounds."""
    if not (0 <= h_min <= 179 and 0 <= h_max <= 179):
        raise ValueError(
            f"{label} Hue values must be between 0 and 179 (got min={h_min}, max={h_max})."
        )
    if h_min > h_max:
        raise ValueError(
            f"{label} Minimum Hue ({h_min}) cannot be greater than Maximum Hue ({h_max})."
        )

    if not (0 <= s_min <= 255 and 0 <= s_max <= 255):
        raise ValueError(
            f"{label} Saturation values must be between 0 and 255 (got min={s_min}, max={s_max})."
        )
    if s_min > s_max:
        raise ValueError(
            f"{label} Minimum Saturation ({s_min}) cannot be greater than Maximum Saturation ({s_max})."
        )

    if not (0 <= v_min <= 255 and 0 <= v_max <= 255):
        raise ValueError(
            f"{label} Value/Brightness must be between 0 and 255 (got min={v_min}, max={v_max})."
        )
    if v_min > v_max:
        raise ValueError(
            f"{label} Minimum Value ({v_min}) cannot be greater than Maximum Value ({v_max})."
        )
