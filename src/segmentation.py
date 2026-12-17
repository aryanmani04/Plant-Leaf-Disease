"""
Stages 2 & 3 — Leaf Foreground Extraction and Lesion Spot Segmentation.

This module contains two major classical Digital Image Processing stages:

1. Leaf Foreground Extraction (HSV color space):
   Separates the COMPLETE leaf (including green, yellow, and brown diseased
   tissue) from the background using configurable HSV thresholding,
   morphological closing (7x7), morphological opening (7x7), and largest
   external contour extraction.

2. Lesion / Diseased Spot Segmentation (CIE LAB color space):
   Detects chlorotic (yellow) and necrotic (brown/dark) regions strictly
   inside the extracted leaf mask using:
   - Method 1: Fixed thresholding on a* and b* channels
   - Method 2: Otsu automatic thresholding on a* and b* channels
   - Method 3: K-Means clustering (k=3) on LAB color features
   Followed by morphological opening (3x3), minimum component area filtering,
   and a final bitwise AND restriction to the leaf mask.

Also includes experimental RGB and HSV lesion segmentation helpers used by
Experiment 1 (color-space comparison).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import KMeans

from src.config import HSVLeafConfig, LesionSegmentationConfig


@dataclass
class LeafSegmentationResult:
    """Stores intermediate and final outputs from leaf foreground extraction."""

    hsv_image: np.ndarray           # Enhanced image converted to HSV color space
    raw_hsv_mask: np.ndarray        # Binary mask immediately after HSV inRange thresholding
    closed_mask: np.ndarray         # Mask after morphological closing (fills small holes)
    opened_mask: np.ndarray         # Mask after morphological opening (removes tiny noise)
    leaf_mask: np.ndarray           # Final filled binary mask from the largest valid contour (0 or 255)
    leaf_detected: bool             # True if a valid leaf contour was found
    contour_count: int              # Total number of external contours found
    largest_contour_area: int       # Pixel area of the selected leaf contour
    warnings: list[str] = field(default_factory=list)


@dataclass
class ClusterInfo:
    """Summary statistics for a single K-Means color cluster inside the leaf."""

    cluster_id: int
    pixel_count: int
    leaf_percentage: float
    mean_l: float
    mean_a: float
    mean_b: float
    selected_as_lesion: bool


@dataclass
class KMeansSegmentationResult:
    """Outputs produced when K-Means clustering is executed on leaf pixels."""

    label_map: np.ndarray                       # 2D int array: -1 = background, 0..k-1 = cluster ID
    cluster_masks: dict[int, np.ndarray]        # Individual 0/255 binary mask for each cluster
    cluster_stats: list[ClusterInfo]            # Mean LAB values and area for each cluster
    selected_clusters: list[int]                # Cluster IDs chosen as diseased tissue
    raw_kmeans_mask: np.ndarray                 # Unrefined binary mask of selected clusters
    refined_kmeans_mask: np.ndarray             # Morphologically cleaned & leaf-restricted K-Means mask
    warnings: list[str] = field(default_factory=list)


@dataclass
class LesionSegmentationResult:
    """Stores all intermediate and final masks from lesion segmentation.

    Every intermediate mask is stored separately (never overwritten) so the
    dashboard and experimental scripts can inspect and compare each stage.
    """

    lab_image: np.ndarray
    l_channel: np.ndarray
    a_channel: np.ndarray
    b_channel: np.ndarray

    # Separate candidate masks from the a* and b* channels
    a_mask: np.ndarray
    b_mask: np.ndarray
    a_threshold_used: float
    b_threshold_used: float

    # Combined candidate mask before morphological cleanup (restricted to leaf)
    combined_candidate_mask: np.ndarray

    # Method-specific refined masks
    fixed_mask: np.ndarray | None
    otsu_mask: np.ndarray | None
    kmeans_result: KMeansSegmentationResult | None

    # Active final binary lesion mask (strictly 0 or 255, strictly inside leaf_mask)
    final_lesion_mask: np.ndarray
    method_used: str
    # Binary mask of pixels suppressed as healthy green or dark shadows (255 = suppressed)
    shadow_suppression_mask: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)


# =============================================================================
# STAGE 2: LEAF FOREGROUND EXTRACTION (HSV + MORPHOLOGY + LARGEST CONTOUR)
# =============================================================================


def _refine_cluttered_leaf_with_grabcut(
    reference_bgr: np.ndarray,
    opened_mask: np.ndarray,
    morph_kernel: np.ndarray,
    min_leaf_area: int,
) -> np.ndarray:
    """Use classical OpenCV GrabCut to isolate ONE prominent leaf in cluttered scenes.

    When a photograph has background foliage, soil, or hands touching the image
    borders, simple HSV thresholding merges the leaf with the background.
    GrabCut (Gaussian Mixture Models + Min-Cut graph segmentation) separates the
    single most prominent foreground leaf using:
    - Outer image border initialized as definite background (GC_BGD)
    - Interior HSV foliage initialized as probable foreground (GC_PR_FGD)
    - Center-weighted distance-transform peak initialized as definite foreground (GC_FGD)
    """
    height, width = opened_mask.shape[:2]
    gc_mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)

    margin_y, margin_x = int(height * 0.11), int(width * 0.11)
    gc_mask[:margin_y, :] = cv2.GC_BGD
    gc_mask[-margin_y:, :] = cv2.GC_BGD
    gc_mask[:, :margin_x] = cv2.GC_BGD
    gc_mask[:, -margin_x:] = cv2.GC_BGD

    interior_fg = opened_mask.copy()
    interior_fg[:margin_y, :] = 0
    interior_fg[-margin_y:, :] = 0
    interior_fg[:, :margin_x] = 0
    interior_fg[:, -margin_x:] = 0

    if int(np.count_nonzero(interior_fg)) < min_leaf_area:
        return opened_mask

    gc_mask[interior_fg > 0] = cv2.GC_PR_FGD

    # Place definite foreground seed at the thickest, most central part of the leaf
    dist = cv2.distanceTransform(interior_fg, cv2.DIST_L2, 5)
    yy, xx = np.mgrid[0:height, 0:width]
    center_gauss = np.exp(
        -(((xx - width / 2.0) / (width * 0.30)) ** 2 + ((yy - height / 2.0) / (height * 0.30)) ** 2)
    )
    weighted_dist = dist * center_gauss
    if float(weighted_dist.max()) > 0.0:
        gc_mask[weighted_dist >= 0.50 * float(weighted_dist.max())] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(reference_bgr, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
        gc_fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        # Keep GrabCut confined near foliage-like colors so it cannot bleed into skin or dirt
        gc_fg = cv2.bitwise_and(gc_fg, cv2.dilate(opened_mask, morph_kernel))
        gc_fg = cv2.morphologyEx(gc_fg, cv2.MORPH_OPEN, morph_kernel)
        if int(np.count_nonzero(gc_fg)) >= min_leaf_area:
            return gc_fg
    except cv2.error:
        pass
    return opened_mask


def extract_leaf_mask(
    enhanced_bgr: np.ndarray,
    config: HSVLeafConfig | None = None,
    raw_bgr: np.ndarray | None = None,
) -> LeafSegmentationResult:
    """Extract a clean binary mask of ONE prominent foreground leaf.

    Why we use HSV color space here:
    HSV separates pure color (Hue) from color richness (Saturation) and
    brightness (Value). This makes it much easier to separate plant foliage
    (green, yellow, brown) from gray, white, black, or neutral backgrounds
    than using raw RGB thresholds.

    When `config.isolate_prominent_leaf` is True:
    - Discolored brown margins are only attached where adjacent to green foliage
      (so distant brown soil or hands never merge into the leaf).
    - If heavy background clutter touches >= 22% of the image perimeter,
      classical OpenCV `cv2.grabCut()` isolates the central foreground leaf.
    - Thin bridges between touching leaves are separated, and the single most
      prominent central contour (area weighted by centrality) is selected.
    """
    cfg = config if config is not None else HSVLeafConfig()
    cfg.validate()

    warnings: list[str] = []
    height, width = enhanced_bgr.shape[:2]

    # Step 1: Convert enhanced BGR image into HSV color space.
    # OpenCV HSV channel ranges: H in [0, 179], S in [0, 255], V in [0, 255].
    hsv_image = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV)

    # Step 2: Threshold pixels whose HSV values fall within the primary vegetation range.
    # cv2.inRange outputs 255 (white) for pixels inside [lower, upper] and 0 (black) otherwise.
    primary_lower = np.array([cfg.hue_min, cfg.sat_min, cfg.val_min], dtype=np.uint8)
    primary_upper = np.array([cfg.hue_max, cfg.sat_max, cfg.val_max], dtype=np.uint8)
    primary_mask = cv2.inRange(hsv_image, primary_lower, primary_upper)
    raw_hsv_mask = primary_mask.copy()

    # Optional secondary range for brown/yellow-brown necrotic leaf margins.
    if cfg.use_discolored_range:
        discolored_lower = np.array(
            [cfg.discolored_hue_min, cfg.discolored_sat_min, cfg.discolored_val_min],
            dtype=np.uint8,
        )
        discolored_upper = np.array(
            [cfg.discolored_hue_max, cfg.discolored_sat_max, cfg.discolored_val_max],
            dtype=np.uint8,
        )
        discolored_mask = cv2.inRange(hsv_image, discolored_lower, discolored_upper)
        if cfg.isolate_prominent_leaf and int(np.count_nonzero(primary_mask)) > 0:
            # Only attach discolored pixels that lie near green foliage so brown soil
            # or human skin elsewhere in the photo is NOT merged into the leaf mask.
            near_green = cv2.dilate(
                primary_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
            )
            discolored_mask = cv2.bitwise_and(discolored_mask, near_green)
        elif cfg.isolate_prominent_leaf:
            # An entirely yellow/brown/diseased leaf may have no green pixels left.
            # Keep the discolored foreground in this case, but morphology and contour
            # ranking below still require a sufficiently large central object.
            discolored_mask = discolored_mask.copy()
        raw_hsv_mask = cv2.bitwise_or(raw_hsv_mask, discolored_mask)

    # Step 3: Create an elliptical structuring element (default 7 x 7) for morphology.
    # An ellipse matches natural curved leaf edges better than a sharp square.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (cfg.morph_kernel_size, cfg.morph_kernel_size),
    )

    # Step 4a: Morphological CLOSING (dilation followed by erosion).
    # Purpose: Fills small dark holes inside the leaf (such as tiny dark spots or
    # specular reflections) and connects slightly separated leaf fragments.
    closed_mask = cv2.morphologyEx(raw_hsv_mask, cv2.MORPH_CLOSE, kernel)

    # Step 4b: Morphological OPENING (erosion followed by dilation).
    # Purpose: Removes small isolated white speckles in the background without
    # significantly shrinking the main leaf body.
    opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel)

    work_mask = opened_mask.copy()

    # Step 4c: Single-prominent-leaf isolation for cluttered / multi-leaf scenes
    if cfg.isolate_prominent_leaf and int(np.count_nonzero(opened_mask)) >= cfg.min_leaf_area_pixels:
        # Measure what fraction of the 4 outer image borders contains foliage clutter.
        # Clean single leaves on plain backgrounds touch < 15% of the border, whereas
        # cluttered field / hand-held bush photos touch >= 22% of the perimeter.
        perimeter_pixels = np.concatenate(
            [opened_mask[0, :], opened_mask[-1, :], opened_mask[:, 0], opened_mask[:, -1]]
        )
        border_foliage_fraction = float(np.count_nonzero(perimeter_pixels)) / float(perimeter_pixels.size)

        if border_foliage_fraction >= 0.22:
            reference_bgr = raw_bgr if raw_bgr is not None else enhanced_bgr
            work_mask = _refine_cluttered_leaf_with_grabcut(
                reference_bgr,
                opened_mask,
                kernel,
                cfg.min_leaf_area_pixels,
            )

        # Break thin bridges between two touching leaves using a 13 x 13 opening
        # ONLY if it cleanly splits a merged blob into multiple sizable leaves.
        sep_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        separated = cv2.morphologyEx(work_mask, cv2.MORPH_OPEN, sep_kernel)
        orig_c, _ = cv2.findContours(work_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sep_c, _ = cv2.findContours(separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big_orig = [c for c in orig_c if cv2.contourArea(c) >= max(4000, cfg.min_leaf_area_pixels)]
        big_sep = [c for c in sep_c if cv2.contourArea(c) >= max(4000, cfg.min_leaf_area_pixels)]
        if len(big_sep) > len(big_orig):
            work_mask = separated

    # Step 5: Find external contours of all foreground blobs.
    # RETR_EXTERNAL retrieves only outer boundaries (ignoring holes inside the leaf).
    contours, _ = cv2.findContours(work_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_mask = np.zeros((height, width), dtype=np.uint8)

    if not contours:
        warnings.append(
            "No leaf foreground was detected with the current HSV thresholds. "
            "Try widening the Hue, Saturation, or Value sliders."
        )
        return LeafSegmentationResult(
            hsv_image=hsv_image,
            raw_hsv_mask=raw_hsv_mask,
            closed_mask=closed_mask,
            opened_mask=opened_mask,
            leaf_mask=leaf_mask,
            leaf_detected=False,
            contour_count=0,
            largest_contour_area=0,
            warnings=warnings,
        )

    # Rank candidate contours: when isolate_prominent_leaf is True, score by
    # (area * centrality) so the prominent leaf near the center of the photo wins
    # over peripheral background fragments; otherwise use pure largest area.
    def _contour_priority(contour: np.ndarray) -> float:
        area = float(cv2.contourArea(contour))
        if not cfg.isolate_prominent_leaf:
            return area
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            return area * 0.3
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dist_center = float(np.hypot((cx - width / 2.0) / (width / 2.0), (cy - height / 2.0) / (height / 2.0)))
        center_weight = max(0.30, 1.0 - 0.60 * dist_center)
        return area * center_weight

    sorted_contours = sorted(contours, key=_contour_priority, reverse=True)
    largest_contour = sorted_contours[0]
    largest_area = int(round(cv2.contourArea(largest_contour)))

    # Check if the selected leaf object is too small to be a real leaf
    if largest_area < cfg.min_leaf_area_pixels:
        warnings.append(
            f"Detected foreground region is very small ({largest_area} pixels, "
            f"minimum required is {cfg.min_leaf_area_pixels} pixels). "
            "Leaf extraction may have failed—please adjust HSV thresholds."
        )
        return LeafSegmentationResult(
            hsv_image=hsv_image,
            raw_hsv_mask=raw_hsv_mask,
            closed_mask=closed_mask,
            opened_mask=opened_mask,
            leaf_mask=leaf_mask,
            leaf_detected=False,
            contour_count=len(contours),
            largest_contour_area=largest_area,
            warnings=warnings,
        )

    # Warn if there are multiple large disconnected leaf-like regions
    significant_others = [
        c for c in sorted_contours[1:]
        if cv2.contourArea(c) >= max(cfg.min_leaf_area_pixels, 0.15 * largest_area)
    ]
    if significant_others:
        warnings.append(
            f"Detected {len(significant_others) + 1} sizable disconnected foreground objects. "
            "Only the largest contour was kept as the primary leaf mask."
        )

    # Draw the largest contour as a completely filled white (255) region.
    # Filling the outer contour ensures dark necrotic spots inside the leaf
    # remain part of total leaf area.
    cv2.drawContours(leaf_mask, [largest_contour], contourIdx=-1, color=255, thickness=cv2.FILLED)
    actual_leaf_pixels = int(np.count_nonzero(leaf_mask))

    return LeafSegmentationResult(
        hsv_image=hsv_image,
        raw_hsv_mask=raw_hsv_mask,
        closed_mask=closed_mask,
        opened_mask=opened_mask,
        leaf_mask=leaf_mask,
        leaf_detected=actual_leaf_pixels >= cfg.min_leaf_area_pixels,
        contour_count=len(contours),
        largest_contour_area=actual_leaf_pixels,
        warnings=warnings,
    )


# =============================================================================
# STAGE 3: LESION / DISEASED SPOT SEGMENTATION (CIE LAB)
# =============================================================================


def _apply_directional_threshold(
    channel: np.ndarray,
    threshold_value: float,
    direction: str,
) -> np.ndarray:
    """Apply a binary threshold either above (> T) or below (< T) a given value."""
    flag = cv2.THRESH_BINARY if direction == "above" else cv2.THRESH_BINARY_INV
    _, binary_mask = cv2.threshold(channel, threshold_value, 255, flag)
    return binary_mask.astype(np.uint8)


def compute_fixed_channel_mask(
    channel: np.ndarray,
    leaf_mask: np.ndarray,
    threshold_value: int,
    direction: str = "above",
) -> tuple[np.ndarray, float]:
    """Threshold a single LAB channel using a user-supplied fixed threshold value.

    The result is restricted to pixels inside leaf_mask using bitwise AND so
    background pixels are never treated as lesions.
    """
    raw_mask = _apply_directional_threshold(channel, float(threshold_value), direction)
    masked = cv2.bitwise_and(raw_mask, leaf_mask)
    return masked, float(threshold_value)


def compute_otsu_channel_mask(
    channel: np.ndarray,
    leaf_mask: np.ndarray,
    direction: str = "above",
    min_std: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Compute an automatic Otsu threshold strictly over pixels inside leaf_mask.

    Why we compute Otsu on leaf pixels instead of the entire 512 x 512 frame:
    If the background is dark or white, computing Otsu on the whole image
    usually chooses a threshold that separates the leaf from the background
    rather than separating diseased spots from healthy green leaf tissue.

    Why we check `min_std` (Otsu's Bimodality Assumption):
    Otsu's method assumes the histogram contains TWO distinct peaks (healthy
    tissue vs. diseased spots). On a completely healthy leaf—or in the b*
    channel when a leaf has only dark brown spots and no yellow chlorosis—the
    channel values inside the leaf form a single narrow peak (low standard
    deviation). Checking `std < min_std` prevents Otsu from arbitrarily
    splitting a single healthy green peak in half.
    """
    leaf_pixels = channel[leaf_mask > 0]
    if leaf_pixels.size == 0:
        return np.zeros_like(channel, dtype=np.uint8), 0.0

    leaf_std = float(np.std(leaf_pixels))
    leaf_mean = float(np.mean(leaf_pixels))

    # A perfectly uniform leaf has no evidence of lesion contrast and must remain empty.
    if int(leaf_pixels.min()) == int(leaf_pixels.max()):
        return np.zeros_like(channel, dtype=np.uint8), leaf_mean

    # Near-uniform leaves can still contain a small, pale lesion.  Instead of
    # skipping every low-variance histogram, use an adaptive tail cutoff only
    # when the channel distribution has a real separation from the mean.
    if leaf_std < min_std:
        if direction == "above":
            percentile_value = float(np.percentile(leaf_pixels, 90.0))
            if percentile_value - leaf_mean < 2.5:
                return np.zeros_like(channel, dtype=np.uint8), leaf_mean
            otsu_thresh = percentile_value
        else:
            percentile_value = float(np.percentile(leaf_pixels, 10.0))
            if leaf_mean - percentile_value < 2.5:
                return np.zeros_like(channel, dtype=np.uint8), leaf_mean
            otsu_thresh = percentile_value
    else:
        # OpenCV's Otsu implementation requires a 2D uint8 array (N x 1 works directly).
        leaf_column = leaf_pixels.reshape(-1, 1).astype(np.uint8)
        otsu_thresh, _ = cv2.threshold(
            leaf_column,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

    raw_mask = _apply_directional_threshold(channel, float(otsu_thresh), direction)
    masked = cv2.bitwise_and(raw_mask, leaf_mask)
    return masked, float(otsu_thresh)


def combine_channel_masks(
    a_mask: np.ndarray,
    b_mask: np.ndarray,
    leaf_mask: np.ndarray,
    combine_mode: str = "or",
) -> np.ndarray:
    """Combine a* and b* candidate masks and restrict the result to leaf_mask.

    - "or":     Pixel is a candidate lesion if flagged by a* OR b*.
    - "and":    Pixel is a candidate lesion only if flagged by BOTH a* AND b*.
    - "a_only": Use only the a* channel mask (highlights red/brown necrosis).
    - "b_only": Use only the b* channel mask (highlights yellow chlorosis).
    """
    if combine_mode == "or":
        combined = cv2.bitwise_or(a_mask, b_mask)
    elif combine_mode == "and":
        combined = cv2.bitwise_and(a_mask, b_mask)
    elif combine_mode == "a_only":
        combined = a_mask.copy()
    elif combine_mode == "b_only":
        combined = b_mask.copy()
    else:
        raise ValueError(f"Unsupported combine_mode: {combine_mode}")

    # Restrict candidate lesions strictly to the extracted leaf boundary
    return cv2.bitwise_and(combined, leaf_mask)


def filter_small_components(binary_mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove connected foreground components smaller than min_area pixels.

    Uses OpenCV connectedComponentsWithStats so tiny dust/noise speckles are
    filtered out while preserving real lesion spots >= min_area pixels.
    """
    if min_area <= 0 or np.count_nonzero(binary_mask) == 0:
        return binary_mask.copy()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )
    filtered = np.zeros_like(binary_mask, dtype=np.uint8)

    # Label 0 is always the background; iterate over foreground labels 1..num_labels-1
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            filtered[labels == label_id] = 255

    return filtered


def refine_lesion_mask(
    candidate_mask: np.ndarray,
    leaf_mask: np.ndarray,
    morph_kernel_size: int = 3,
    min_lesion_area: int = 10,
) -> np.ndarray:
    """Refine a candidate lesion mask using morphological opening and area filtering.

    Steps:
    1. Morphological opening (default 3 x 3 ellipse) removes isolated pinpoint noise.
    2. Minimum component area filtering discards tiny stray specks.
    3. Final bitwise AND with leaf_mask guarantees no lesion pixel lies outside the leaf.
    """
    if np.count_nonzero(candidate_mask) == 0 or np.count_nonzero(leaf_mask) == 0:
        return np.zeros_like(leaf_mask, dtype=np.uint8)

    if morph_kernel_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (morph_kernel_size, morph_kernel_size),
        )
        opened = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel)
    else:
        opened = candidate_mask.copy()

    filtered = filter_small_components(opened, min_lesion_area)

    # Final boundary safeguard: ensure zero lesion pixels exist outside leaf_mask
    final_mask = cv2.bitwise_and(filtered, leaf_mask)
    return final_mask.astype(np.uint8)


def segment_lesions_kmeans(
    lab_image: np.ndarray,
    leaf_mask: np.ndarray,
    config: LesionSegmentationConfig,
) -> KMeansSegmentationResult:
    """Segment leaf pixels into k color clusters using classical K-Means clustering.

    Why K-Means runs ONLY on leaf pixels:
    If background pixels were included, one or more of the k=3 clusters would
    be wasted representing the background instead of separating healthy leaf
    tissue from chlorotic/necrotic lesions.

    Feature configuration:
    - "ab"  (default): clusters using [a*, b*] color channels only, reducing
      sensitivity to brightness/shadow variations across the leaf.
    - "lab": clusters using [L*, a*, b*], which can help when lesions are much
      darker than healthy tissue (deep dark necrosis).

    Documented Automatic Cluster Selection Strategy ("auto" mode):
    K-Means is unsupervised—it does not inherently know which cluster is
    "healthy" and which is "diseased". Our deterministic heuristic:
    1. Compute the mean (L*, a*, b*) of every cluster.
    2. Identify the greenest cluster (lowest mean a*) as the healthy anchor,
       since green chlorophyll has low a* values in CIE LAB (< 128 in OpenCV).
    3. Flag a cluster as candidate lesion if:
       - Its mean a* is strongly shifted toward red/brown compared to the
         healthy anchor (mean_a >= healthy_mean_a + 12) OR mean_a >= 128, OR
       - Its mean b* is strongly shifted toward yellow (mean_b >= healthy_mean_b + 18)
         while also being less green than the healthy anchor (mean_a >= healthy_mean_a + 4).
    Users can always switch to "manual" mode in the UI to pick exact cluster IDs.
    """
    height, width = leaf_mask.shape[:2]
    empty_mask = np.zeros((height, width), dtype=np.uint8)
    label_map = np.full((height, width), -1, dtype=np.int32)
    warnings: list[str] = []

    leaf_coords = np.where(leaf_mask > 0)
    num_leaf_pixels = leaf_coords[0].size

    if num_leaf_pixels < config.kmeans_k:
        warnings.append(
            f"Insufficient leaf pixels ({num_leaf_pixels}) for K-Means with k={config.kmeans_k}."
        )
        return KMeansSegmentationResult(
            label_map=label_map,
            cluster_masks={},
            cluster_stats=[],
            selected_clusters=[],
            raw_kmeans_mask=empty_mask,
            refined_kmeans_mask=empty_mask.copy(),
            warnings=warnings,
        )

    # Extract LAB values for leaf pixels only
    leaf_lab = lab_image[leaf_coords].astype(np.float32)  # shape (N, 3): L, a*, b*
    if config.kmeans_features == "ab":
        features = leaf_lab[:, 1:3]  # Use a* and b* channels
    else:
        features = leaf_lab          # Use L*, a*, and b* channels

    # Guard against uniform leaf regions with fewer unique color rows than k
    unique_rows = np.unique(features, axis=0)
    if unique_rows.shape[0] < config.kmeans_k:
        warnings.append(
            f"Leaf contains fewer unique color values ({unique_rows.shape[0]}) than "
            f"k={config.kmeans_k}. K-Means clustering skipped."
        )
        return KMeansSegmentationResult(
            label_map=label_map,
            cluster_masks={},
            cluster_stats=[],
            selected_clusters=[],
            raw_kmeans_mask=empty_mask,
            refined_kmeans_mask=empty_mask.copy(),
            warnings=warnings,
        )

    # Fit deterministic K-Means with a fixed random_state so results are repeatable
    kmeans = KMeans(
        n_clusters=config.kmeans_k,
        random_state=config.kmeans_random_state,
        n_init=10,
    )
    raw_labels = kmeans.fit_predict(features)

    # Sort cluster IDs consistently by ascending mean a* (0 = greenest, k-1 = reddest/brownest)
    # so cluster numbering is intuitive and stable for students and manual selection!
    raw_mean_a = [
        float(np.mean(leaf_lab[raw_labels == cid, 1]))
        for cid in range(config.kmeans_k)
    ]
    sorted_old_ids = np.argsort(raw_mean_a)
    remap = {int(old_id): new_id for new_id, old_id in enumerate(sorted_old_ids)}
    ordered_labels = np.array([remap[int(lbl)] for lbl in raw_labels], dtype=np.int32)

    # Map cluster IDs back onto the 2D image grid
    label_map[leaf_coords] = ordered_labels

    # Compute cluster statistics and individual binary masks
    cluster_masks: dict[int, np.ndarray] = {}
    temp_stats: list[dict[str, float | int]] = []
    for cid in range(config.kmeans_k):
        mask_c = np.zeros((height, width), dtype=np.uint8)
        mask_c[label_map == cid] = 255
        cluster_masks[cid] = mask_c

        pixels_c = leaf_lab[ordered_labels == cid]
        count_c = int(pixels_c.shape[0])
        temp_stats.append(
            {
                "cluster_id": cid,
                "pixel_count": count_c,
                "leaf_percentage": (count_c / num_leaf_pixels) * 100.0,
                "mean_l": float(np.mean(pixels_c[:, 0])) if count_c > 0 else 0.0,
                "mean_a": float(np.mean(pixels_c[:, 1])) if count_c > 0 else 0.0,
                "mean_b": float(np.mean(pixels_c[:, 2])) if count_c > 0 else 0.0,
            }
        )

    # Choose which cluster(s) represent diseased lesions
    selected_clusters: list[int] = []
    if config.kmeans_cluster_mode == "manual":
        selected_clusters = sorted(set(config.kmeans_manual_clusters))
    else:
        # Cluster 0 has the lowest mean a* (greenest healthy reference)
        healthy_a = float(temp_stats[0]["mean_a"])
        healthy_b = float(temp_stats[0]["mean_b"])

        for stat in temp_stats[1:]:
            cid = int(stat["cluster_id"])
            c_a = float(stat["mean_a"])
            c_b = float(stat["mean_b"])

            is_necrotic_shift = (c_a >= healthy_a + 8.0) or (c_a >= 126.0)
            is_chlorotic_shift = (c_b >= healthy_b + 10.0) and (c_a >= healthy_a + 2.0)

            if is_necrotic_shift or is_chlorotic_shift:
                selected_clusters.append(cid)

        if not selected_clusters:
            warnings.append(
                "K-Means automatic selection found no strongly discolored cluster "
                "(the leaf may be healthy or have subtle lesions). You can switch to "
                "Manual cluster selection to inspect individual clusters."
            )

    cluster_stats = [
        ClusterInfo(
            cluster_id=int(s["cluster_id"]),
            pixel_count=int(s["pixel_count"]),
            leaf_percentage=round(float(s["leaf_percentage"]), 2),
            mean_l=round(float(s["mean_l"]), 2),
            mean_a=round(float(s["mean_a"]), 2),
            mean_b=round(float(s["mean_b"]), 2),
            selected_as_lesion=int(s["cluster_id"]) in selected_clusters,
        )
        for s in temp_stats
    ]

    # Combine all selected clusters into a single binary mask
    raw_kmeans_mask = np.zeros((height, width), dtype=np.uint8)
    for cid in selected_clusters:
        if cid in cluster_masks:
            raw_kmeans_mask = cv2.bitwise_or(raw_kmeans_mask, cluster_masks[cid])

    refined_kmeans_mask = refine_lesion_mask(
        raw_kmeans_mask,
        leaf_mask,
        morph_kernel_size=config.morph_kernel_size,
        min_lesion_area=config.min_lesion_area,
    )

    return KMeansSegmentationResult(
        label_map=label_map,
        cluster_masks=cluster_masks,
        cluster_stats=cluster_stats,
        selected_clusters=selected_clusters,
        raw_kmeans_mask=raw_kmeans_mask,
        refined_kmeans_mask=refined_kmeans_mask,
        warnings=warnings,
    )


def build_shadow_and_green_suppression_mask(
    reference_bgr: np.ndarray,
    lab_image: np.ndarray,
    config: LesionSegmentationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Build classical shadow- and healthy-green-suppression masks.

    Why shadows falsely trigger LAB lesion detectors:
    When a healthy green leaf falls into shadow, its brightness L* drops sharply.
    In CIE LAB space, darker colors mathematically collapse toward the neutral
    gray axis (a* = 128, b* = 128). As a result, shadowed healthy green moves
    UPWARD in a* (from ~95 toward ~120) and looks "less green" than sunlit leaf
    tissue, causing Otsu or K-Means to misclassify shadows as lesions.

    How this classical DIP filter solves it without deep learning:
    1. Healthy-Green Hue Guard (Illumination-Invariant):
       In HSV color space, Hue (H) depends only on RGB channel ratios, NOT
       brightness. Dividing RGB by 3 in a shadow leaves Hue unchanged (still
       green, H in [34, 92]). Therefore, pixels with green Hue, saturation >= 25,
       and LAB a* < 126 (still on the green side) are healthy foliage—even in
       heavy shadow or bright sunlight.
    2. Deep Neutral Shadow Guard:
       Very dark pixels in the pre-CLAHE image (L_raw < shadow_l_threshold) with
       low color saturation (S < 95) and non-reddish a* (<= 131) are neutral dark
       shadows rather than brown/yellow lesions.

    Returns:
        (allowed_lesion_mask, suppressed_mask):
            - allowed_lesion_mask: 255 where a pixel is eligible to be a lesion.
            - suppressed_mask:     255 where a pixel was rejected as healthy green or shadow.
    """
    hsv = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2HSV)
    raw_lab = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2LAB)

    h_ch, s_ch, _v_ch = cv2.split(hsv)
    l_raw = raw_lab[:, :, 0]
    a_ch = lab_image[:, :, 1]

    # Rule 1: Sunlit OR shadowed healthy green leaf tissue
    is_healthy_green = (
        (h_ch >= config.healthy_green_hue_min)
        & (h_ch <= config.healthy_green_hue_max)
        & (s_ch >= 25)
        & (a_ch < 126)
    )

    # Rule 2: Deep dark neutral shadows (low raw brightness, not strongly brown/red)
    is_dark_shadow = (
        (l_raw < config.shadow_l_threshold)
        & (a_ch <= 131)
        & (s_ch < 95)
    )

    suppressed_bool = is_healthy_green | is_dark_shadow
    suppressed_mask = (suppressed_bool.astype(np.uint8)) * 255
    allowed_mask = ((~suppressed_bool).astype(np.uint8)) * 255
    return allowed_mask, suppressed_mask


def segment_lesions(
    enhanced_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    config: LesionSegmentationConfig | None = None,
    compute_kmeans_comparison: bool = False,
    raw_bgr: np.ndarray | None = None,
) -> LesionSegmentationResult:
    """Run Stage 3 lesion segmentation in CIE LAB color space.

    Always preserves intermediate a*, b*, combined, Otsu/Fixed, and K-Means
    masks separately without overwriting earlier results.

    Args:
        enhanced_bgr: Preprocessed BGR image after LAB L-channel CLAHE.
        leaf_mask: Binary leaf foreground mask (0 or 255).
        config: LesionSegmentationConfig parameters.
        compute_kmeans_comparison: If True, also compute K-Means output alongside Otsu/Fixed.
        raw_bgr: Optional pre-CLAHE blurred BGR image used by shadow suppression so
            true shadow brightness (L_raw) is measured before CLAHE brightens shadows.
    """
    cfg = config if config is not None else LesionSegmentationConfig()
    cfg.validate()

    warnings: list[str] = []

    # Step 1: Convert enhanced BGR image to CIE LAB and split into L*, a*, b*
    lab_image = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    empty = np.zeros_like(leaf_mask, dtype=np.uint8)
    leaf_pixel_count = int(np.count_nonzero(leaf_mask))

    if leaf_pixel_count == 0:
        warnings.append("Leaf mask is empty; lesion segmentation was skipped.")
        return LesionSegmentationResult(
            lab_image=lab_image,
            l_channel=l_channel,
            a_channel=a_channel,
            b_channel=b_channel,
            a_mask=empty.copy(),
            b_mask=empty.copy(),
            a_threshold_used=0.0,
            b_threshold_used=0.0,
            combined_candidate_mask=empty.copy(),
            fixed_mask=None,
            otsu_mask=None,
            kmeans_result=None,
            final_lesion_mask=empty.copy(),
            method_used=cfg.method,
            shadow_suppression_mask=empty.copy(),
            warnings=warnings,
        )

    # Step 2: Optional illumination-invariant shadow & healthy-green suppression mask
    reference_bgr = raw_bgr if raw_bgr is not None else enhanced_bgr
    allowed_mask: np.ndarray | None = None
    shadow_suppression_mask: np.ndarray | None = None
    if cfg.suppress_shadows:
        allowed_mask, shadow_suppression_mask = build_shadow_and_green_suppression_mask(
            reference_bgr, lab_image, cfg
        )
        shadow_suppression_mask = cv2.bitwise_and(shadow_suppression_mask, leaf_mask)

    # Always compute the channel-based masks (either Otsu or Fixed) so users
    # can inspect individual a* and b* masks in the dashboard.
    fixed_mask: np.ndarray | None = None
    otsu_mask: np.ndarray | None = None
    kmeans_result: KMeansSegmentationResult | None = None

    if cfg.method == "fixed":
        a_mask, a_thresh = compute_fixed_channel_mask(
            a_channel, leaf_mask, cfg.a_threshold, cfg.a_direction
        )
        b_mask, b_thresh = compute_fixed_channel_mask(
            b_channel, leaf_mask, cfg.b_threshold, cfg.b_direction
        )
        combined_candidate = combine_channel_masks(a_mask, b_mask, leaf_mask, cfg.combine_mode)
        if allowed_mask is not None:
            combined_candidate = cv2.bitwise_and(combined_candidate, allowed_mask)
        fixed_mask = refine_lesion_mask(
            combined_candidate,
            leaf_mask,
            morph_kernel_size=cfg.morph_kernel_size,
            min_lesion_area=cfg.min_lesion_area,
        )
        final_lesion_mask = fixed_mask.copy()
    else:
        # Compute Otsu masks (active when method == "otsu", and informative reference for kmeans)
        a_mask, a_thresh = compute_otsu_channel_mask(
            a_channel, leaf_mask, cfg.a_direction, min_std=cfg.otsu_min_std
        )
        b_mask, b_thresh = compute_otsu_channel_mask(
            b_channel, leaf_mask, cfg.b_direction, min_std=cfg.otsu_min_std
        )
        # When shadow/green suppression is active, ensure b* candidates have genuinely
        # elevated yellowness (b* > min_chlorosis_b) so sunlit green isn't flagged as chlorosis.
        if cfg.suppress_shadows and cfg.b_direction == "above":
            yellow_gate = (b_channel > cfg.min_chlorosis_b).astype(np.uint8) * 255
            b_mask = cv2.bitwise_and(b_mask, yellow_gate)

        combined_candidate = combine_channel_masks(a_mask, b_mask, leaf_mask, cfg.combine_mode)
        if allowed_mask is not None:
            combined_candidate = cv2.bitwise_and(combined_candidate, allowed_mask)
        otsu_mask = refine_lesion_mask(
            combined_candidate,
            leaf_mask,
            morph_kernel_size=cfg.morph_kernel_size,
            min_lesion_area=cfg.min_lesion_area,
        )
        final_lesion_mask = otsu_mask.copy()

    # Run K-Means when explicitly selected OR when side-by-side comparison is requested
    if cfg.method == "kmeans" or compute_kmeans_comparison:
        kmeans_result = segment_lesions_kmeans(lab_image, leaf_mask, cfg)
        if allowed_mask is not None and np.count_nonzero(kmeans_result.raw_kmeans_mask) > 0:
            filtered_km = cv2.bitwise_and(kmeans_result.raw_kmeans_mask, allowed_mask)
            kmeans_result.refined_kmeans_mask = refine_lesion_mask(
                filtered_km,
                leaf_mask,
                morph_kernel_size=cfg.morph_kernel_size,
                min_lesion_area=cfg.min_lesion_area,
            )
        warnings.extend(kmeans_result.warnings)
        if cfg.method == "kmeans":
            final_lesion_mask = kmeans_result.refined_kmeans_mask.copy()

    # Safeguard warning: if an unusually high fraction (>85%) of the leaf is
    # marked as diseased, alert the user to check thresholds/polarity.
    lesion_pixels = int(np.count_nonzero(final_lesion_mask))
    lesion_ratio = lesion_pixels / leaf_pixel_count
    if lesion_ratio > 0.85:
        warnings.append(
            f"{lesion_ratio * 100:.1f}% of the leaf was classified as lesion. "
            "Verify threshold polarity (above/below), try 'and' / 'a_only' combination, "
            "or switch to Fixed thresholding / K-Means if the leaf is actually healthy."
        )
    elif lesion_pixels == 0:
        warnings.append("No diseased lesion regions were detected inside the leaf mask.")

    return LesionSegmentationResult(
        lab_image=lab_image,
        l_channel=l_channel,
        a_channel=a_channel,
        b_channel=b_channel,
        a_mask=a_mask,
        b_mask=b_mask,
        a_threshold_used=a_thresh,
        b_threshold_used=b_thresh,
        combined_candidate_mask=combined_candidate,
        fixed_mask=fixed_mask,
        otsu_mask=otsu_mask,
        kmeans_result=kmeans_result,
        final_lesion_mask=final_lesion_mask,
        method_used=cfg.method,
        shadow_suppression_mask=shadow_suppression_mask,
        warnings=warnings,
    )


# =============================================================================
# EXPERIMENTAL COLOR-SPACE SEGMENTATION HELPERS (EXPERIMENT 1: RGB vs HSV vs LAB)
# =============================================================================


def segment_lesions_rgb_experimental(
    enhanced_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    morph_kernel_size: int = 3,
    min_lesion_area: int = 10,
) -> np.ndarray:
    """Experimental RGB baseline for Experiment 1 (Color-Space Comparison).

    Uses the normalized Red-minus-Green difference channel ((R - G + 255) / 2):
    healthy green leaves have G > R (lower values), while brown and yellow
    lesions have R >= G (higher values). Otsu thresholding is applied inside
    leaf_mask, followed by the same morphological refinement used for LAB.
    """
    if np.count_nonzero(leaf_mask) == 0:
        return np.zeros_like(leaf_mask, dtype=np.uint8)

    # OpenCV channel order is B=0, G=1, R=2
    green = enhanced_bgr[:, :, 1].astype(np.float32)
    red = enhanced_bgr[:, :, 2].astype(np.float32)

    # Shift R - G from [-255, 255] into [0, 255] uint8 for Otsu thresholding
    rg_diff = np.clip((red - green + 255.0) / 2.0, 0, 255).astype(np.uint8)

    candidate, _ = compute_otsu_channel_mask(rg_diff, leaf_mask, direction="above")
    return refine_lesion_mask(
        candidate,
        leaf_mask,
        morph_kernel_size=morph_kernel_size,
        min_lesion_area=min_lesion_area,
    )


def segment_lesions_hsv_experimental(
    enhanced_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    healthy_hue_min: int = 35,
    healthy_hue_max: int = 85,
    morph_kernel_size: int = 3,
    min_lesion_area: int = 10,
) -> np.ndarray:
    """Experimental HSV baseline for Experiment 1 (Color-Space Comparison).

    Flags pixels inside leaf_mask whose Hue falls outside the typical healthy
    green band [35, 85] (such as yellow chlorosis or brown/reddish necrosis),
    followed by the same morphological refinement used for LAB.
    """
    if np.count_nonzero(leaf_mask) == 0:
        return np.zeros_like(leaf_mask, dtype=np.uint8)

    hsv = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]

    # Pixels inside the leaf that are NOT in the healthy green hue band
    non_green = np.where((hue < healthy_hue_min) | (hue > healthy_hue_max), 255, 0).astype(np.uint8)
    candidate = cv2.bitwise_and(non_green, leaf_mask)
    return refine_lesion_mask(
        candidate,
        leaf_mask,
        morph_kernel_size=morph_kernel_size,
        min_lesion_area=min_lesion_area,
    )
