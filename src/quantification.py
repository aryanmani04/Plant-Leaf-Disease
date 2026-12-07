"""
Stage 4 — Disease Quantification and Severity Estimation Module.

This module converts binary segmentation masks (leaf_mask and lesion_mask)
into objective, pixel-based numerical measurements:
- Total Leaf Area (in pixels)
- Visually Detected Lesion Area (in pixels)
- Estimated Disease Severity Percentage (%)
- Connected Component Spot Count, individual spot areas, bounding boxes, and centroids
- Average and Largest Lesion Sizes (in pixels)
- Project-defined Severity Grade (Healthy / Mild / Moderate / Severe)

Note on pixel area vs. physical area:
All areas are reported in PIXELS, not square centimeters, because a standard
photograph without a physical calibration object (like a ruler or coin) does
not encode physical scale. Severity percentage is scale-invariant because the
pixel units cancel out in the ratio (Lesion Pixels / Leaf Pixels).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from src.config import QuantificationConfig


@dataclass
class SpotComponent:
    """Measurements for a single connected diseased region (spot)."""

    spot_id: int
    area_pixels: int
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    centroid_x: float
    centroid_y: float


@dataclass
class QuantificationResult:
    """Structured numerical measurements calculated from leaf and lesion masks."""

    is_valid: bool
    total_leaf_area: int
    lesion_area: int
    healthy_area: int
    severity_percentage: float
    spot_count: int
    severity_grade: str
    average_lesion_size: float
    largest_lesion_size: int
    components: list[SpotComponent] = field(default_factory=list)
    error_message: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a flat dictionary suitable for CSV tables and JSON reports."""
        return {
            "is_valid": self.is_valid,
            "total_leaf_area": self.total_leaf_area,
            "lesion_area": self.lesion_area,
            "healthy_area": self.healthy_area,
            "severity_percentage": round(self.severity_percentage, 2),
            "spot_count": self.spot_count,
            "severity_grade": self.severity_grade,
            "average_lesion_size": round(self.average_lesion_size, 2),
            "largest_lesion_size": self.largest_lesion_size,
            "error_message": self.error_message or "",
        }

    def to_full_dict(self) -> dict[str, Any]:
        """Return summary metrics plus individual spot component statistics."""
        data = self.to_summary_dict()
        data["components"] = [asdict(comp) for comp in self.components]
        return data


def classify_severity(
    severity_percentage: float,
    config: QuantificationConfig | None = None,
) -> str:
    """Classify disease severity using exact project-defined percentage boundaries.

    Boundary specification:
    - Healthy  : severity < 2.0%            (e.g., 0.0%, 1.5%, 1.99%)
    - Mild     : 2.0% <= severity < 15.0%   (e.g., 2.0%, 10.0%, 14.99%)
    - Moderate : 15.0% <= severity <= 40.0% (e.g., 15.0%, 25.0%, 40.0%)
    - Severe   : severity > 40.0%           (e.g., 40.01%, 65.0%)

    Disclaimer: These are project-defined educational thresholds, not universal
    agricultural or plant-pathology diagnostic standards.
    """
    cfg = config if config is not None else QuantificationConfig()

    if severity_percentage < cfg.healthy_max_exclusive:
        return "Healthy"
    if severity_percentage < cfg.mild_max_exclusive:
        return "Mild"
    if severity_percentage <= cfg.moderate_max_inclusive:
        return "Moderate"
    return "Severe"


def analyze_lesion_components(
    lesion_mask: np.ndarray,
    min_spot_area: int = 20,
) -> list[SpotComponent]:
    """Identify and measure individual connected lesion spots.

    Uses OpenCV's cv2.connectedComponentsWithStats with 8-connectivity
    (pixels touching horizontally, vertically, or diagonally belong to the
    same spot).

    Important DIP limitation to understand for viva:
    - Two separate disease spots that touch or overlap at their edges will be
      merged and counted as ONE connected component.
    - Conversely, one irregular lesion split by a thin healthy vein or shadow
      may be counted as MULTIPLE smaller components.
    """
    if lesion_mask is None or np.count_nonzero(lesion_mask) == 0:
        return []

    binary = np.where(lesion_mask > 0, 255, 0).astype(np.uint8)
    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    components: list[SpotComponent] = []
    spot_counter = 0

    # Label 0 is always the background; iterate through foreground labels 1..num_labels-1
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_spot_area:
            continue

        spot_counter += 1
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[label_id][0])
        cy = float(centroids[label_id][1])

        components.append(
            SpotComponent(
                spot_id=spot_counter,
                area_pixels=area,
                bbox_x=x,
                bbox_y=y,
                bbox_w=w,
                bbox_h=h,
                centroid_x=round(cx, 2),
                centroid_y=round(cy, 2),
            )
        )

    # Sort spots from largest area to smallest area and re-number spot_id cleanly
    components.sort(key=lambda c: c.area_pixels, reverse=True)
    for idx, comp in enumerate(components, start=1):
        comp.spot_id = idx

    return components


def quantify_disease(
    leaf_mask: np.ndarray,
    lesion_mask: np.ndarray,
    config: QuantificationConfig | None = None,
) -> QuantificationResult:
    """Compute area, severity percentage, spot count, and severity grade.

    Safely enforces:
    - Matching mask dimensions
    - Restriction of lesion_mask strictly inside leaf_mask
    - Division-by-zero protection when no leaf is detected
    - Valid severity bounds [0.0%, 100.0%]
    """
    cfg = config if config is not None else QuantificationConfig()
    cfg.validate()

    if leaf_mask is None or lesion_mask is None:
        return QuantificationResult(
            is_valid=False,
            total_leaf_area=0,
            lesion_area=0,
            healthy_area=0,
            severity_percentage=0.0,
            spot_count=0,
            severity_grade="Invalid (Missing Mask)",
            average_lesion_size=0.0,
            largest_lesion_size=0,
            components=[],
            error_message="Leaf mask or lesion mask was None.",
        )

    if leaf_mask.shape[:2] != lesion_mask.shape[:2]:
        raise ValueError(
            f"Leaf mask shape {leaf_mask.shape[:2]} does not match "
            f"lesion mask shape {lesion_mask.shape[:2]}."
        )

    # Convert to strict 0/255 masks and guarantee lesion stays inside leaf
    leaf_bin = np.where(leaf_mask > 0, 255, 0).astype(np.uint8)
    lesion_bin = np.where(lesion_mask > 0, 255, 0).astype(np.uint8)
    restricted_lesion = cv2.bitwise_and(lesion_bin, leaf_bin)

    # Step 1: Count non-zero pixels in leaf_mask using NumPy
    total_leaf_area = int(np.count_nonzero(leaf_bin))

    # Handle division-by-zero gracefully if no leaf was detected
    if total_leaf_area == 0:
        return QuantificationResult(
            is_valid=False,
            total_leaf_area=0,
            lesion_area=0,
            healthy_area=0,
            severity_percentage=0.0,
            spot_count=0,
            severity_grade="Invalid (No Leaf Detected)",
            average_lesion_size=0.0,
            largest_lesion_size=0,
            components=[],
            error_message=(
                "Total leaf area is 0 pixels. Cannot compute disease severity percentage "
                "because dividing by zero is undefined. Please adjust HSV leaf thresholds."
            ),
        )

    # Step 2: Count non-zero pixels in restricted lesion_mask using NumPy
    lesion_area = int(np.count_nonzero(restricted_lesion))
    healthy_area = max(0, total_leaf_area - lesion_area)

    # Step 3: Disease Severity (%) = (Lesion Area / Total Leaf Area) * 100
    raw_severity = (lesion_area / total_leaf_area) * 100.0
    severity_percentage = float(np.clip(raw_severity, 0.0, 100.0))

    # Step 4: Connected component analysis for spot count and spot sizes
    components = analyze_lesion_components(restricted_lesion, min_spot_area=cfg.min_spot_area)
    spot_count = len(components)

    if spot_count > 0:
        areas = [c.area_pixels for c in components]
        average_lesion_size = float(np.mean(areas))
        largest_lesion_size = int(max(areas))
    else:
        average_lesion_size = 0.0
        largest_lesion_size = 0

    # Step 5: Assign severity category based on exact project thresholds
    severity_grade = classify_severity(severity_percentage, cfg)

    return QuantificationResult(
        is_valid=True,
        total_leaf_area=total_leaf_area,
        lesion_area=lesion_area,
        healthy_area=healthy_area,
        severity_percentage=severity_percentage,
        spot_count=spot_count,
        severity_grade=severity_grade,
        average_lesion_size=average_lesion_size,
        largest_lesion_size=largest_lesion_size,
        components=components,
        error_message=None,
    )
