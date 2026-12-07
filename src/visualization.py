"""
Stage 5 — Visualization Module.

Generates clear, color-accurate visualizations for every major stage of the
Digital Image Processing pipeline:
1. Original (resized) leaf image
2. Preprocessed (Gaussian + LAB CLAHE) image
3. Leaf segmentation mask and leaf overlay (for validating leaf extraction)
4. Lesion segmentation mask
5. Final lesion overlay (semi-transparent red tint via cv2.addWeighted +
   red boundary contours via cv2.findContours + optional spot bounding boxes)
6. Optional visual maps for LAB a*/b* channels and K-Means clusters

All internal processing stays in OpenCV BGR order. Use `to_rgb()` (or
`bgr_to_rgb()`) right before passing images to Streamlit or Matplotlib.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import VisualizationConfig
from src.quantification import SpotComponent
from src.utils import bgr_to_rgb


@dataclass
class VisualizationBundle:
    """Holds all generated visualization images in OpenCV BGR format."""

    original_bgr: np.ndarray            # Stage 1: Resized original image
    preprocessed_bgr: np.ndarray        # Stage 2: Gaussian + CLAHE enhanced image
    leaf_mask_bgr: np.ndarray           # Stage 3: Binary leaf mask as 3-channel image
    leaf_overlay_bgr: np.ndarray        # Leaf validation overlay (green tint + contour)
    lesion_mask_bgr: np.ndarray         # Stage 4: Binary lesion mask as 3-channel image
    lesion_overlay_bgr: np.ndarray      # Stage 5: Final overlay (red tint + red contours)
    kmeans_map_bgr: np.ndarray | None = None  # Colored visualization of K-Means clusters


def mask_to_bgr(binary_mask: np.ndarray) -> np.ndarray:
    """Convert a 2D binary mask (0/255) into a 3-channel BGR image for display."""
    if binary_mask.ndim == 3:
        return binary_mask.copy()
    return cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)


def create_leaf_overlay(
    original_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    config: VisualizationConfig | None = None,
) -> np.ndarray:
    """Overlay the extracted leaf mask onto the original image for visual validation.

    Background regions outside leaf_mask are slightly darkened and the leaf
    boundary is traced in bright green so the user can immediately check
    whether the entire leaf (including diseased borders) was captured.
    """
    cfg = config if config is not None else VisualizationConfig()
    output = original_bgr.copy()

    if np.count_nonzero(leaf_mask) == 0:
        return output

    # Slightly dim the background (outside leaf_mask) so the extracted leaf stands out
    dimmed = (original_bgr.astype(np.float32) * 0.35).astype(np.uint8)
    mask_bool = leaf_mask > 0
    output[~mask_bool] = dimmed[~mask_bool]

    # Draw the outer contour of the leaf mask in green
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(
        output,
        contours,
        contourIdx=-1,
        color=cfg.leaf_contour_bgr,
        thickness=cfg.contour_thickness,
    )
    return output


def create_lesion_overlay(
    original_bgr: np.ndarray,
    lesion_mask: np.ndarray,
    components: list[SpotComponent] | None = None,
    config: VisualizationConfig | None = None,
) -> np.ndarray:
    """Generate the final disease lesion overlay on top of the original leaf image.

    How alpha blending works here:
    1. Create a copy of the original image where only lesion pixels are painted
       with solid red (BGR = (0, 0, 255)).
    2. Blend the painted image with the original image using cv2.addWeighted():
           output = (1 - alpha) * original + alpha * painted
       Because non-lesion pixels are identical in both images, ONLY the
       diseased pixels receive the semi-transparent red highlight, keeping the
       healthy leaf appearance completely natural.
    3. Find contours strictly from the final lesion_mask and draw crisp red
       boundaries around every detected lesion.
    4. Optionally draw bounding boxes and numbered labels for each spot.
    """
    cfg = config if config is not None else VisualizationConfig()
    cfg.validate()

    overlay = original_bgr.copy()
    if np.count_nonzero(lesion_mask) == 0:
        return overlay

    lesion_bool = lesion_mask > 0

    # Paint lesion pixels on a copy, leaving healthy leaf and background untouched
    tinted = original_bgr.copy()
    tinted[lesion_bool] = cfg.lesion_fill_bgr

    # Blend the tinted copy with the original image using alpha blending
    alpha = cfg.overlay_alpha
    overlay = cv2.addWeighted(tinted, alpha, original_bgr, 1.0 - alpha, 0.0)

    # Draw crisp red contours around the FINAL lesion mask
    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(
        overlay,
        contours,
        contourIdx=-1,
        color=cfg.lesion_contour_bgr,
        thickness=cfg.contour_thickness,
    )

    # Optionally draw bounding boxes and numbered spot labels
    if cfg.show_spot_boxes and components:
        for comp in components:
            top_left = (comp.bbox_x, comp.bbox_y)
            bottom_right = (comp.bbox_x + comp.bbox_w, comp.bbox_y + comp.bbox_h)
            cv2.rectangle(overlay, top_left, bottom_right, (0, 255, 255), 1)
            label_y = max(14, comp.bbox_y - 4)
            cv2.putText(
                overlay,
                f"#{comp.spot_id}",
                (comp.bbox_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                f"#{comp.spot_id}",
                (comp.bbox_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 200),
                1,
                cv2.LINE_AA,
            )

    return overlay


def create_kmeans_cluster_map(
    label_map: np.ndarray,
    selected_clusters: list[int],
) -> np.ndarray:
    """Visualize K-Means cluster assignments as a color-coded BGR image.

    Background pixels (-1) are shown in dark gray.
    Healthy clusters are shown in shades of green/teal, while clusters
    selected as lesions are highlighted in distinct orange/red tones.
    """
    height, width = label_map.shape[:2]
    vis = np.full((height, width, 3), 30, dtype=np.uint8)

    healthy_palette_bgr = [
        (60, 165, 60),    # Healthy green
        (120, 190, 90),   # Light green
        (160, 180, 70),   # Olive/teal
        (140, 140, 90),   # Muted green-gray
    ]
    lesion_palette_bgr = [
        (40, 60, 230),    # Red-orange
        (0, 165, 255),    # Amber/orange
        (180, 50, 210),   # Magenta
        (0, 215, 255),    # Gold-yellow
    ]

    unique_ids = sorted(int(cid) for cid in np.unique(label_map) if cid >= 0)
    h_idx = 0
    l_idx = 0
    for cid in unique_ids:
        if cid in selected_clusters:
            color = lesion_palette_bgr[l_idx % len(lesion_palette_bgr)]
            l_idx += 1
        else:
            color = healthy_palette_bgr[h_idx % len(healthy_palette_bgr)]
            h_idx += 1
        vis[label_map == cid] = color

    return vis


def create_channel_heatmap(channel_2d: np.ndarray, leaf_mask: np.ndarray | None = None) -> np.ndarray:
    """Render a single 2D grayscale channel (such as LAB a* or b*) with a readable colormap.

    Pixels outside leaf_mask (if provided) are darkened so color variations
    inside the leaf are easy to inspect.
    """
    colored = cv2.applyColorMap(channel_2d, cv2.COLORMAP_VIRIDIS)
    if leaf_mask is not None and np.count_nonzero(leaf_mask) > 0:
        colored[leaf_mask == 0] = (25, 25, 25)
    return colored


def generate_visualizations(
    resized_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    lesion_mask: np.ndarray,
    components: list[SpotComponent] | None = None,
    kmeans_label_map: np.ndarray | None = None,
    kmeans_selected_clusters: list[int] | None = None,
    config: VisualizationConfig | None = None,
) -> VisualizationBundle:
    """Generate the complete bundle of 5 required stages plus validation overlays."""
    cfg = config if config is not None else VisualizationConfig()

    leaf_overlay = create_leaf_overlay(resized_bgr, leaf_mask, cfg)
    lesion_overlay = create_lesion_overlay(resized_bgr, lesion_mask, components, cfg)

    kmeans_map = None
    if kmeans_label_map is not None:
        kmeans_map = create_kmeans_cluster_map(
            kmeans_label_map,
            kmeans_selected_clusters or [],
        )

    return VisualizationBundle(
        original_bgr=resized_bgr.copy(),
        preprocessed_bgr=enhanced_bgr.copy(),
        leaf_mask_bgr=mask_to_bgr(leaf_mask),
        leaf_overlay_bgr=leaf_overlay,
        lesion_mask_bgr=mask_to_bgr(lesion_mask),
        lesion_overlay_bgr=lesion_overlay,
        kmeans_map_bgr=kmeans_map,
    )


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convenience wrapper converting BGR images to RGB for Streamlit/Matplotlib."""
    return bgr_to_rgb(image_bgr)
