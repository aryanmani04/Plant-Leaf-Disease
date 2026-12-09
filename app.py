"""
Streamlit Interactive Dashboard — Plant Disease Analyzer.

Title:
    Plant Disease Analyzer
    Plant Leaf Disease Spot Segmentation & Severity Estimation Using Digital Image Processing

Architecture note:
    This file handles ONLY the graphical user interface, user inputs, session state,
    and report downloads. All Digital Image Processing logic lives inside `src/`.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    HSVLeafConfig,
    LesionSegmentationConfig,
    PipelineConfig,
    PreprocessingConfig,
    QuantificationConfig,
    VisualizationConfig,
)
from src.evaluation import (
    compute_ground_truth_severity,
    compute_severity_error,
    evaluate_mask_batch,
    evaluate_segmentation_masks,
    export_evaluation_csv,
)
from src.pipeline import (
    PipelineResult,
    compare_segmentation_methods,
    process_image,
    process_image_bytes,
)
from src.segmentation import (
    segment_lesions_hsv_experimental,
    segment_lesions_rgb_experimental,
)
from src.utils import (
    build_html_report,
    build_json_report,
    create_images_zip_bytes,
    encode_image_to_png_bytes,
    extract_images_from_zip,
    is_supported_image_file,
    load_binary_mask_from_bytes,
    load_binary_mask_from_path,
    load_image_from_bytes,
    load_image_from_path,
)
from src.visualization import create_channel_heatmap, to_rgb


# =============================================================================
# PAGE CONFIGURATION & RESTRAINED STYLING
# =============================================================================

st.set_page_config(
    page_title="Plant Disease Analyzer | Classical DIP",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      h1, h2, h3 { color: #1b4332; }
      .severity-scale {
        width: 100%;
        height: 14px;
        border-radius: 7px;
        background: linear-gradient(
          to right,
          #2e7d32 0%, #2e7d32 2%,
          #9ccc65 2%, #9ccc65 15%,
          #f9a825 15%, #f9a825 40%,
          #c62828 40%, #c62828 100%
        );
        position: relative;
        margin: 8px 0 4px 0;
        border: 1px solid #cbd5e1;
      }
      .severity-marker {
        position: absolute;
        top: -4px;
        width: 4px;
        height: 22px;
        background-color: #111827;
        border-radius: 2px;
      }
      .small-note {
        font-size: 0.85rem;
        color: #4b5563;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# SESSION STATE INITIALIZATION & CONFIGURATION BUILDER
# =============================================================================

DEFAULT_STATE: dict[str, Any] = {
    # Preprocessing
    "pre_gaussian_k": 5,
    "pre_clahe_clip": 2.0,
    # Leaf HSV
    "hsv_h_min": 18,
    "hsv_h_max": 95,
    "hsv_s_min": 45,
    "hsv_s_max": 255,
    "hsv_v_min": 35,
    "hsv_v_max": 255,
    "hsv_use_discolored": True,
    "hsv_d_h_min": 0,
    "hsv_d_h_max": 25,
    "hsv_d_s_min": 50,
    "hsv_d_s_max": 255,
    "hsv_d_v_min": 35,
    "hsv_d_v_max": 220,
    "hsv_morph_k": 7,
    "hsv_min_leaf_area": 1500,
    # Lesion LAB
    "lesion_method": "otsu",
    "lab_a_thresh": 115,
    "lab_b_thresh": 180,
    "otsu_min_std": 6.5,
    "lab_a_dir": "above",
    "lab_b_dir": "above",
    "lab_combine": "or",
    "kmeans_k": 3,
    "kmeans_features": "ab",
    "kmeans_mode": "auto",
    "kmeans_manual_clusters": [2],
    "lesion_morph_k": 3,
    "min_lesion_area": 20,
    "suppress_shadows": True,
    "shadow_l_threshold": 55,
    "min_chlorosis_b": 165,
    # Visualization
    "overlay_alpha": 0.40,
    "show_spot_boxes": False,
    "compute_kmeans_compare": False,
    # Active single-image data
    "single_image_bytes": None,
    "single_image_name": None,
    "single_result": None,
    "single_comparison": None,
    # Batch results
    "batch_results": [],
}


def init_session_state() -> None:
    """Ensure all parameter keys exist in Streamlit session_state."""
    for key, default_val in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def reset_default_parameters() -> None:
    """Restore all DIP parameter controls back to their recommended defaults."""
    for key, val in DEFAULT_STATE.items():
        if not key.startswith("single_") and not key.startswith("batch_"):
            st.session_state[key] = val


def build_config_from_state() -> PipelineConfig:
    """Construct an immutable-style PipelineConfig snapshot from current UI settings."""
    manual_clusters = tuple(int(c) for c in st.session_state["kmeans_manual_clusters"])
    if st.session_state["kmeans_mode"] == "manual" and not manual_clusters:
        manual_clusters = (st.session_state["kmeans_k"] - 1,)

    return PipelineConfig(
        preprocessing=PreprocessingConfig(
            target_width=512,
            target_height=512,
            gaussian_kernel_size=int(st.session_state["pre_gaussian_k"]),
            clahe_clip_limit=float(st.session_state["pre_clahe_clip"]),
            clahe_tile_grid_size=(8, 8),
        ),
        hsv_leaf=HSVLeafConfig(
            hue_min=int(st.session_state["hsv_h_min"]),
            hue_max=int(st.session_state["hsv_h_max"]),
            sat_min=int(st.session_state["hsv_s_min"]),
            sat_max=int(st.session_state["hsv_s_max"]),
            val_min=int(st.session_state["hsv_v_min"]),
            val_max=int(st.session_state["hsv_v_max"]),
            use_discolored_range=bool(st.session_state["hsv_use_discolored"]),
            discolored_hue_min=int(st.session_state["hsv_d_h_min"]),
            discolored_hue_max=int(st.session_state["hsv_d_h_max"]),
            discolored_sat_min=int(st.session_state["hsv_d_s_min"]),
            discolored_sat_max=int(st.session_state["hsv_d_s_max"]),
            discolored_val_min=int(st.session_state["hsv_d_v_min"]),
            discolored_val_max=int(st.session_state["hsv_d_v_max"]),
            morph_kernel_size=int(st.session_state["hsv_morph_k"]),
            min_leaf_area_pixels=int(st.session_state["hsv_min_leaf_area"]),
        ),
        lesion=LesionSegmentationConfig(
            method=str(st.session_state["lesion_method"]),
            a_threshold=int(st.session_state["lab_a_thresh"]),
            b_threshold=int(st.session_state["lab_b_thresh"]),
            otsu_min_std=float(st.session_state["otsu_min_std"]),
            a_direction=str(st.session_state["lab_a_dir"]),
            b_direction=str(st.session_state["lab_b_dir"]),
            combine_mode=str(st.session_state["lab_combine"]),
            kmeans_k=int(st.session_state["kmeans_k"]),
            kmeans_features=str(st.session_state["kmeans_features"]),
            kmeans_cluster_mode=str(st.session_state["kmeans_mode"]),
            kmeans_manual_clusters=manual_clusters,
            kmeans_random_state=42,
            morph_kernel_size=int(st.session_state["lesion_morph_k"]),
            min_lesion_area=int(st.session_state["min_lesion_area"]),
            suppress_shadows=bool(st.session_state["suppress_shadows"]),
            shadow_l_threshold=int(st.session_state["shadow_l_threshold"]),
            min_chlorosis_b=int(st.session_state["min_chlorosis_b"]),
        ),
        quantification=QuantificationConfig(
            min_spot_area=max(1, int(st.session_state["min_lesion_area"])),
        ),
        visualization=VisualizationConfig(
            overlay_alpha=float(st.session_state["overlay_alpha"]),
            show_spot_boxes=bool(st.session_state["show_spot_boxes"]),
        ),
        compute_kmeans_comparison=bool(st.session_state["compute_kmeans_compare"]),
    )


def render_sidebar_controls() -> None:
    """Render quick-access DIP controls in the sidebar."""
    with st.sidebar:
        st.header("Quick Pipeline Controls")
        st.caption(
            "Adjust core parameters here or open the **Segmentation Settings** tab "
            "for complete fine-grained tuning."
        )

        st.subheader("Segmentation Method")
        st.selectbox(
            "Lesion Method",
            options=["otsu", "fixed", "kmeans"],
            format_func=lambda m: {
                "otsu": "Otsu Thresholding (Automatic)",
                "fixed": "Fixed LAB Thresholding",
                "kmeans": "K-Means Clustering (k=3)",
            }[m],
            key="lesion_method",
        )

        if st.session_state["lesion_method"] == "fixed":
            st.slider("LAB a* Threshold", 0, 255, key="lab_a_thresh")
            st.slider("LAB b* Threshold", 0, 255, key="lab_b_thresh")

        if st.session_state["lesion_method"] in {"otsu", "fixed"}:
            st.selectbox(
                "Channel Combination",
                options=["or", "and", "a_only", "b_only"],
                format_func=lambda c: {
                    "or": "a* OR b* (Chlorosis + Necrosis)",
                    "and": "a* AND b* (Stricter overlap)",
                    "a_only": "a* Channel Only (Red/Brown)",
                    "b_only": "b* Channel Only (Yellow)",
                }[c],
                key="lab_combine",
            )

        if st.session_state["lesion_method"] == "kmeans":
            st.selectbox(
                "K-Means Cluster Selection",
                options=["auto", "manual"],
                format_func=lambda x: "Automatic (Color Heuristic)" if x == "auto" else "Manual Cluster IDs",
                key="kmeans_mode",
            )
            if st.session_state["kmeans_mode"] == "manual":
                k_val = int(st.session_state["kmeans_k"])
                valid_defaults = [c for c in st.session_state["kmeans_manual_clusters"] if c < k_val]
                if not valid_defaults:
                    valid_defaults = [k_val - 1]
                st.multiselect(
                    "Select Lesion Cluster ID(s)",
                    options=list(range(k_val)),
                    default=valid_defaults,
                    key="kmeans_manual_clusters",
                    help="Cluster 0 is the greenest cluster; higher IDs are progressively shifted toward red/brown.",
                )

        st.divider()
        st.subheader("Leaf HSV Extraction")
        h_range = st.slider(
            "Hue Range (0–179)",
            0,
            179,
            (int(st.session_state["hsv_h_min"]), int(st.session_state["hsv_h_max"])),
        )
        st.session_state["hsv_h_min"], st.session_state["hsv_h_max"] = h_range

        s_range = st.slider(
            "Saturation Range (0–255)",
            0,
            255,
            (int(st.session_state["hsv_s_min"]), int(st.session_state["hsv_s_max"])),
        )
        st.session_state["hsv_s_min"], st.session_state["hsv_s_max"] = s_range

        v_range = st.slider(
            "Value/Brightness Range (0–255)",
            0,
            255,
            (int(st.session_state["hsv_v_min"]), int(st.session_state["hsv_v_max"])),
        )
        st.session_state["hsv_v_min"], st.session_state["hsv_v_max"] = v_range

        st.checkbox(
            "Include Discolored (Brown/Red) Leaf Range",
            key="hsv_use_discolored",
            help="Keeps dark brown/necrotic leaf margins inside the leaf foreground mask.",
        )

        st.divider()
        st.checkbox(
            "Suppress Shadows & Healthy Green",
            key="suppress_shadows",
            help="Uses illumination-invariant HSV Hue and raw brightness (L*) to stop dark green shadows and sunlit green foliage from being counted as lesions.",
        )
        if st.session_state["suppress_shadows"]:
            st.slider(
                "Shadow Brightness Cutoff (L*)",
                0,
                120,
                key="shadow_l_threshold",
                help="Dark neutral regions below this pre-CLAHE lightness L* are ignored as shadows.",
            )
        st.slider(
            "Min Lesion Spot Area (px)",
            0,
            500,
            key="min_lesion_area",
            help="Connected lesion components smaller than this area are discarded as noise.",
        )
        st.checkbox("Show Spot Bounding Boxes & IDs", key="show_spot_boxes")

        if st.button("Reset Default Parameters", width="stretch"):
            reset_default_parameters()
            st.rerun()


def render_severity_indicator(severity_pct: float, severity_grade: str) -> None:
    """Display a clean horizontal severity scale and progress bar."""
    clamped = max(0.0, min(100.0, severity_pct))
    st.markdown(
        f"""
        <div>
          <strong>Estimated Severity Scale:</strong> {clamped:.2f}% &mdash; <strong>{severity_grade}</strong>
          <div class="severity-scale">
            <div class="severity-marker" style="left: calc({clamped:.2f}% - 2px);"></div>
          </div>
          <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#4b5563;">
            <span>0% Healthy (&lt;2%)</span>
            <span>2%–15% Mild</span>
            <span>15%–40% Moderate</span>
            <span>&gt;40% Severe (100%)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(int(round(clamped)))


def _discover_local_dataset_folders() -> dict[str, Path]:
    """Discover ready-to-browse image folders under data/sample_images and data/processed."""
    folders: dict[str, Path] = {}
    sample_dir = Path("data/sample_images")
    if sample_dir.exists():
        folders["Sample Images (data/sample_images)"] = sample_dir

    processed_root = Path("data/processed")
    if processed_root.exists():
        for subdir in sorted(p for p in processed_root.rglob("*") if p.is_dir()):
            has_images = any(
                f.is_file() and is_supported_image_file(f) for f in subdir.iterdir()
            )
            if has_images:
                rel_label = str(subdir.relative_to(processed_root)).replace("\\", " / ")
                folders[f"Dataset: {rel_label}"] = subdir
    return folders


def render_single_analysis_tab() -> None:
    """Tab 1: Home / Single-Image Upload, 5-Stage Visualization, Metrics & Downloads."""
    st.subheader("Single-Image Leaf Lesion Analysis")
    st.write(
        "Upload a plant leaf photograph (JPG, JPEG, or PNG) or browse the loaded local dataset "
        "to segment visible discolored spots and estimate severity using classical Digital Image Processing."
    )

    col_upload, col_sample = st.columns([1.4, 1.6])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload a plant leaf image",
            type=["jpg", "jpeg", "png"],
            key="single_uploader",
        )

    selected_local_path: Path | None = None
    with col_sample:
        dataset_folders = _discover_local_dataset_folders()
        folder_options = ["(None)"] + list(dataset_folders.keys())
        # Default to PlantDoc Potato Early Blight if loaded, otherwise Sample Images
        default_idx = 0
        for idx, opt in enumerate(folder_options):
            if "Potato leaf early blight" in opt:
                default_idx = idx
                break
        if default_idx == 0 and len(folder_options) > 1:
            default_idx = 1

        chosen_folder_label = st.selectbox(
            "Or browse loaded dataset folder",
            options=folder_options,
            index=default_idx,
            help="Includes data/sample_images/ and all loaded PlantDoc / PlantVillage folders under data/processed/.",
        )

        if chosen_folder_label != "(None)":
            folder_path = dataset_folders[chosen_folder_label]
            folder_images = sorted(
                p for p in folder_path.iterdir() if p.is_file() and is_supported_image_file(p)
            )
            image_names = [p.name for p in folder_images]
            if image_names:
                chosen_image_name = st.selectbox(
                    f"Select image ({len(image_names)} available)",
                    options=image_names,
                    key="local_dataset_image_select",
                )
                selected_local_path = folder_path / chosen_image_name

    # Determine current candidate image bytes without running the pipeline automatically
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        if st.session_state["single_image_name"] != uploaded_file.name or st.session_state["single_image_bytes"] != raw_bytes:
            st.session_state["single_image_bytes"] = raw_bytes
            st.session_state["single_image_name"] = uploaded_file.name
            st.session_state["single_result"] = None
            st.session_state["single_comparison"] = None
    elif selected_local_path is not None:
        display_key = f"{selected_local_path.parent.name}/{selected_local_path.name}"
        if st.session_state["single_image_name"] != display_key:
            st.session_state["single_image_bytes"] = selected_local_path.read_bytes()
            st.session_state["single_image_name"] = display_key
            st.session_state["single_result"] = None
            st.session_state["single_comparison"] = None

    if st.session_state["single_image_bytes"] is None:
        st.info("Upload a leaf image or select a sample image above, then click **Analyze Image**.")
        return

    # Preview uploaded image and validate before processing
    try:
        preview_bgr = load_image_from_bytes(
            st.session_state["single_image_bytes"],
            filename=st.session_state["single_image_name"] or "uploaded_image",
        )
    except ValueError as exc:
        st.error(f"Could not read the selected image: {exc}")
        return

    action_col1, action_col2, action_col3 = st.columns([1.4, 1.8, 2.8])
    with action_col1:
        analyze_clicked = st.button("Analyze Image", type="primary", width="stretch")
    with action_col2:
        compare_clicked = st.button(
            "Compare Fixed / Otsu / K-Means",
            width="stretch",
            help="Runs all three segmentation methods on the current image without modifying the original.",
        )
    with action_col3:
        st.caption(
            f"Loaded: **{st.session_state['single_image_name']}** "
            f"({preview_bgr.shape[1]} × {preview_bgr.shape[0]} px). "
            "After changing sliders, click **Analyze Image** to re-run."
        )

    if analyze_clicked:
        cfg = build_config_from_state()
        try:
            cfg.validate()
            with st.spinner("Running classical DIP pipeline..."):
                st.session_state["single_result"] = process_image_bytes(
                    st.session_state["single_image_bytes"],
                    filename=st.session_state["single_image_name"] or "uploaded_image",
                    config=cfg,
                )
        except ValueError as exc:
            st.error(f"Invalid parameter settings: {exc}")
            return

    if compare_clicked:
        cfg = build_config_from_state()
        try:
            cfg.validate()
            with st.spinner("Comparing Fixed, Otsu, and K-Means segmentation..."):
                st.session_state["single_comparison"] = compare_segmentation_methods(
                    preview_bgr,
                    base_config=cfg,
                    filename=st.session_state["single_image_name"] or "uploaded_image",
                )
        except ValueError as exc:
            st.error(f"Invalid parameter settings: {exc}")
            return

    result: PipelineResult | None = st.session_state["single_result"]
    if result is None:
        st.image(
            to_rgb(preview_bgr),
            caption=f"Uploaded Image Preview: {st.session_state['single_image_name']}",
            width=360,
        )
        return

    if not result.is_successful or result.visualizations is None or result.quantification is None:
        st.error(f"Processing failed: {result.error_message}")
        return

    # Show any processing warnings clearly
    if result.warnings:
        for warn in result.warnings:
            st.warning(warn)

    # -------------------------------------------------------------------------
    # FIVE-STAGE PIPELINE VISUALIZATION
    # -------------------------------------------------------------------------
    st.markdown("### Five-Stage DIP Pipeline Output")
    vis = result.visualizations
    stages = [
        ("1. Original (512×512)", vis.original_bgr, "Resized input leaf image."),
        ("2. Preprocessed", vis.preprocessed_bgr, "5×5 Gaussian Blur + LAB L-channel CLAHE."),
        ("3. Leaf Mask", vis.leaf_mask_bgr, "HSV foreground + 7×7 closing/opening + largest contour."),
        ("4. Lesion Mask", vis.lesion_mask_bgr, f"Detected spots ({result.lesion_segmentation.method_used.upper()}) restricted to leaf."),
        ("5. Final Overlay", vis.lesion_overlay_bgr, "Semi-transparent red tint + red contours on original."),
    ]
    stage_cols = st.columns(5)
    for col, (title, img_bgr, caption) in zip(stage_cols, stages):
        with col:
            st.markdown(f"**{title}**")
            st.image(to_rgb(img_bgr), width="stretch")
            st.caption(caption)

    # -------------------------------------------------------------------------
    # QUANTIFICATION METRICS & SEVERITY SCALE
    # -------------------------------------------------------------------------
    st.markdown("### Quantitative Severity Analysis")
    quant = result.quantification
    if not quant.is_valid:
        st.error(quant.error_message or "Quantification could not be completed because no valid leaf was detected.")
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Leaf Area", f"{quant.total_leaf_area:,} px")
        m2.metric("Lesion Area", f"{quant.lesion_area:,} px")
        m3.metric("Infection Percentage", f"{quant.severity_percentage:.2f}%")
        m4.metric("Detected Spots", f"{quant.spot_count}")
        m5.metric("Severity Grade", quant.severity_grade)

        render_severity_indicator(quant.severity_percentage, quant.severity_grade)

        extra1, extra2, extra3 = st.columns(3)
        extra1.caption(f"Healthy Leaf Pixels: **{quant.healthy_area:,} px**")
        extra2.caption(f"Average Spot Size: **{quant.average_lesion_size:.1f} px**")
        extra3.caption(f"Largest Spot Size: **{quant.largest_lesion_size:,} px**")

        st.markdown(
            '<p class="small-note">Note: Areas are measured in pixels (not physical cm²). '
            "Severity categories use project-defined thresholds for visual lesion area, "
            "not biological pathogen diagnosis.</p>",
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------------
    # DETAILED DIAGNOSTIC INSPECTION (LEAF VALIDATION, LAB CHANNELS, K-MEANS)
    # -------------------------------------------------------------------------
    with st.expander("Inspect Intermediate Stages (Leaf Validation, LAB a*/b*, K-Means & Spots)"):
        sub_leaf, sub_lab, sub_spots = st.tabs(
            ["Leaf Extraction Validation", "LAB Channels & Candidate Masks", "Detected Spot Table"]
        )

        with sub_leaf:
            leaf_res = result.leaf_segmentation
            c1, c2, c3, c4 = st.columns(4)
            c1.image(to_rgb(vis.original_bgr), caption="Original (512×512)", width="stretch")
            c2.image(leaf_res.raw_hsv_mask, caption="Raw HSV Mask (Before Morphology)", width="stretch")
            c3.image(leaf_res.leaf_mask, caption="Refined Leaf Mask (Largest Contour)", width="stretch")
            c4.image(to_rgb(vis.leaf_overlay_bgr), caption="Leaf Mask Overlay on Original", width="stretch")
            st.caption(
                f"External contours found: {leaf_res.contour_count} | "
                f"Selected leaf contour pixels: {leaf_res.largest_contour_area:,} px"
            )

        with sub_lab:
            les_res = result.lesion_segmentation
            l1, l2, l3, l4 = st.columns(4)
            l1.image(
                to_rgb(create_channel_heatmap(les_res.a_channel, result.leaf_segmentation.leaf_mask)),
                caption=f"LAB a* Channel (thresh={les_res.a_threshold_used:.1f})",
                width="stretch",
            )
            l2.image(
                to_rgb(create_channel_heatmap(les_res.b_channel, result.leaf_segmentation.leaf_mask)),
                caption=f"LAB b* Channel (thresh={les_res.b_threshold_used:.1f})",
                width="stretch",
            )
            l3.image(les_res.a_mask, caption="a* Candidate Mask", width="stretch")
            l4.image(les_res.b_mask, caption="b* Candidate Mask", width="stretch")

            if les_res.kmeans_result is not None and vis.kmeans_map_bgr is not None:
                st.markdown("#### K-Means Cluster Details")
                kc1, kc2 = st.columns([1, 1.5])
                with kc1:
                    st.image(
                        to_rgb(vis.kmeans_map_bgr),
                        caption=f"K-Means Cluster Map (Selected as lesion: {les_res.kmeans_result.selected_clusters})",
                        width="stretch",
                    )
                with kc2:
                    cluster_rows = [
                        {
                            "Cluster ID": c.cluster_id,
                            "Pixels": c.pixel_count,
                            "% of Leaf": c.leaf_percentage,
                            "Mean L*": c.mean_l,
                            "Mean a*": c.mean_a,
                            "Mean b*": c.mean_b,
                            "Selected as Lesion": "Yes" if c.selected_as_lesion else "No",
                        }
                        for c in les_res.kmeans_result.cluster_stats
                    ]
                    st.dataframe(pd.DataFrame(cluster_rows), width="stretch", hide_index=True)

        with sub_spots:
            if quant.components:
                spot_df = pd.DataFrame(
                    [
                        {
                            "Spot #": c.spot_id,
                            "Area (px)": c.area_pixels,
                            "BBox (x, y, w, h)": f"({c.bbox_x}, {c.bbox_y}, {c.bbox_w}, {c.bbox_h})",
                            "Centroid (x, y)": f"({c.centroid_x:.1f}, {c.centroid_y:.1f})",
                        }
                        for c in quant.components
                    ]
                )
                st.dataframe(spot_df, width="stretch", hide_index=True)
            else:
                st.info("No connected lesion spots met the minimum spot area threshold.")

    # -------------------------------------------------------------------------
    # OPTIONAL SIDE-BY-SIDE METHOD COMPARISON
    # -------------------------------------------------------------------------
    comparison: dict[str, PipelineResult] | None = st.session_state["single_comparison"]
    if comparison:
        st.markdown("### Side-by-Side Comparison: Fixed vs. Otsu vs. K-Means")
        comp_cols = st.columns(3)
        for col, method_key in zip(comp_cols, ["fixed", "otsu", "kmeans"]):
            comp_res = comparison[method_key]
            with col:
                st.markdown(f"**{method_key.upper()}**")
                if comp_res.visualizations is not None and comp_res.quantification is not None:
                    st.image(to_rgb(comp_res.visualizations.lesion_overlay_bgr), width="stretch")
                    st.caption(
                        f"Severity: **{comp_res.quantification.severity_percentage:.2f}%** "
                        f"({comp_res.quantification.severity_grade}) | "
                        f"Spots: **{comp_res.quantification.spot_count}**"
                    )

    # -------------------------------------------------------------------------
    # DOWNLOADABLE REPORTS & OUTPUT IMAGES
    # -------------------------------------------------------------------------
    st.markdown("### Download Reports & Processed Outputs")
    report_dict = result.to_report_dict()
    single_csv_bytes = pd.DataFrame([result.to_batch_row()]).to_csv(index=False).encode("utf-8")
    json_bytes = build_json_report(report_dict).encode("utf-8")
    html_bytes = build_html_report(report_dict).encode("utf-8")
    overlay_png = encode_image_to_png_bytes(vis.lesion_overlay_bgr)
    mask_png = encode_image_to_png_bytes(result.lesion_segmentation.final_lesion_mask)
    stem = Path(result.filename).stem

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.download_button(
        "CSV Summary",
        data=single_csv_bytes,
        file_name=f"{stem}_analysis.csv",
        mime="text/csv",
        width="stretch",
    )
    d2.download_button(
        "JSON Report",
        data=json_bytes,
        file_name=f"{stem}_report.json",
        mime="application/json",
        width="stretch",
    )
    d3.download_button(
        "HTML Report",
        data=html_bytes,
        file_name=f"{stem}_report.html",
        mime="text/html",
        width="stretch",
    )
    d4.download_button(
        "Overlay PNG",
        data=overlay_png,
        file_name=f"{stem}_overlay.png",
        mime="image/png",
        width="stretch",
    )
    d5.download_button(
        "Lesion Mask PNG",
        data=mask_png,
        file_name=f"{stem}.png",
        mime="image/png",
        width="stretch",
    )


def render_batch_processing_tab() -> None:
    """Tab 2: Multi-Image and ZIP Archive Batch Processing."""
    st.subheader("Batch Image Processing")
    st.write(
        "Process multiple leaf images sequentially using the active segmentation settings. "
        "Upload multiple files directly or upload a `.zip` folder of leaf images. "
        "Each image is validated independently so one corrupted file will not stop the batch."
    )

    b_col1, b_col2, b_col3 = st.columns(3)
    with b_col1:
        multi_files = st.file_uploader(
            "Upload multiple leaf images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_multi_uploader",
        )
    with b_col2:
        zip_file = st.file_uploader(
            "Or upload a ZIP archive containing images",
            type=["zip"],
            key="batch_zip_uploader",
        )
    with b_col3:
        local_folders = _discover_local_dataset_folders()
        plantdoc_root = Path("data/processed/PlantDoc")
        batch_folder_options = ["(None)"]
        if plantdoc_root.exists():
            batch_folder_options.append("ALL PlantDoc Test Classes")
        batch_folder_options.extend(local_folders.keys())
        selected_batch_folder = st.selectbox(
            "Or select a loaded local dataset folder",
            options=batch_folder_options,
            key="batch_local_folder_select",
        )

    run_batch = st.button("Run Batch Analysis", type="primary")
    if run_batch:
        items_to_process: list[tuple[str, bytes]] = []
        if multi_files:
            for f in multi_files:
                items_to_process.append((f.name, f.getvalue()))
        if zip_file is not None:
            try:
                zip_items = extract_images_from_zip(zip_file.getvalue())
                items_to_process.extend(zip_items)
            except ValueError as exc:
                st.error(str(exc))
        if selected_batch_folder == "ALL PlantDoc Test Classes" and plantdoc_root.exists():
            for p in sorted(plantdoc_root.rglob("*")):
                if p.is_file() and is_supported_image_file(p):
                    items_to_process.append((f"{p.parent.name}/{p.name}", p.read_bytes()))
        elif selected_batch_folder in local_folders:
            folder_p = local_folders[selected_batch_folder]
            for p in sorted(folder_p.iterdir()):
                if p.is_file() and is_supported_image_file(p):
                    items_to_process.append((p.name, p.read_bytes()))

        if not items_to_process:
            st.warning("Please upload images, upload a ZIP archive, or select a loaded dataset folder.")
            return

        cfg = build_config_from_state()
        try:
            cfg.validate()
        except ValueError as exc:
            st.error(f"Invalid settings: {exc}")
            return

        results: list[PipelineResult] = []
        progress_bar = st.progress(0, text="Starting batch analysis...")
        total = len(items_to_process)

        for idx, (fname, raw_bytes) in enumerate(items_to_process, start=1):
            progress_bar.progress(idx / total, text=f"Processing {idx}/{total}: {fname}")
            res = process_image_bytes(raw_bytes, filename=fname, config=cfg)
            results.append(res)

        progress_bar.empty()
        st.session_state["batch_results"] = results

    batch_results: list[PipelineResult] = st.session_state["batch_results"]
    if not batch_results:
        return

    rows = [res.to_batch_row() for res in batch_results]
    batch_df = pd.DataFrame(rows)
    st.markdown("### Batch Processing Results")
    st.dataframe(batch_df, width="stretch", hide_index=True)

    # Download batch CSV and overlays ZIP
    csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
    overlays_dict = {
        res.filename: res.visualizations.lesion_overlay_bgr
        for res in batch_results
        if res.is_successful and res.visualizations is not None
    }
    masks_dict = {
        f"{Path(res.filename).stem}.png": res.lesion_segmentation.final_lesion_mask
        for res in batch_results
        if res.is_successful and res.lesion_segmentation is not None
    }

    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(
        "Download Batch Summary CSV",
        data=csv_bytes,
        file_name="batch_severity_report.csv",
        mime="text/csv",
        width="stretch",
    )
    if overlays_dict:
        dl2.download_button(
            "Download Processed Overlays (ZIP)",
            data=create_images_zip_bytes(overlays_dict),
            file_name="processed_overlays.zip",
            mime="application/zip",
            width="stretch",
        )
    if masks_dict:
        dl3.download_button(
            "Download Predicted Lesion Masks (ZIP)",
            data=create_images_zip_bytes(masks_dict),
            file_name="predicted_lesion_masks.zip",
            mime="application/zip",
            width="stretch",
        )

    # Preview thumbnails of processed overlays
    if overlays_dict:
        with st.expander(f"Preview Processed Overlays ({len(overlays_dict)} images)"):
            preview_items = list(overlays_dict.items())[:12]
            cols = st.columns(4)
            for idx, (fname, img_bgr) in enumerate(preview_items):
                with cols[idx % 4]:
                    st.image(to_rgb(img_bgr), caption=fname, width="stretch")


def render_settings_tab() -> None:
    """Tab 3: Dedicated Full Segmentation Settings Panel."""
    st.subheader("Complete DIP Pipeline Parameters")
    st.write(
        "Every control below directly updates the `PipelineConfig` used in Home and Batch Processing. "
        "Return to **Home / Image Analysis** and click **Analyze Image** to see the updated output."
    )

    col_pre, col_hsv, col_lab = st.columns(3)

    with col_pre:
        st.markdown("#### 1. Preprocessing")
        st.select_slider(
            "Gaussian Blur Kernel Size",
            options=[1, 3, 5, 7, 9],
            key="pre_gaussian_k",
            help="Default is 5 (5×5 kernel). Set to 1 to disable smoothing.",
        )
        st.slider(
            "CLAHE Clip Limit (L-channel only)",
            0.5,
            6.0,
            step=0.25,
            key="pre_clahe_clip",
            help="Default is 2.0. Controls local illumination contrast limit.",
        )
        st.divider()
        st.markdown("#### 4. Overlay Visualization")
        st.slider(
            "Overlay Transparency (Alpha)",
            0.10,
            0.85,
            step=0.05,
            key="overlay_alpha",
        )
        st.checkbox(
            "Also compute K-Means when using Otsu/Fixed",
            key="compute_kmeans_compare",
            help="Allows viewing K-Means clusters inside the detailed inspector even when Otsu is active.",
        )

    with col_hsv:
        st.markdown("#### 2. Leaf Foreground (HSV)")
        st.select_slider(
            "Leaf Morphology Kernel (Closing & Opening)",
            options=[3, 5, 7, 9, 11],
            key="hsv_morph_k",
            help="Default is 7 (7×7 elliptical structuring element).",
        )
        st.number_input(
            "Minimum Valid Leaf Area (pixels)",
            min_value=100,
            max_value=50000,
            step=100,
            key="hsv_min_leaf_area",
        )

        if st.session_state["hsv_use_discolored"]:
            st.markdown("**Secondary Discolored Leaf Range (Brown/Red)**")
            dh = st.slider(
                "Discolored Hue (0–179)",
                0,
                179,
                (int(st.session_state["hsv_d_h_min"]), int(st.session_state["hsv_d_h_max"])),
            )
            st.session_state["hsv_d_h_min"], st.session_state["hsv_d_h_max"] = dh

            ds = st.slider(
                "Discolored Saturation (0–255)",
                0,
                255,
                (int(st.session_state["hsv_d_s_min"]), int(st.session_state["hsv_d_s_max"])),
            )
            st.session_state["hsv_d_s_min"], st.session_state["hsv_d_s_max"] = ds

            dv = st.slider(
                "Discolored Value (0–255)",
                0,
                255,
                (int(st.session_state["hsv_d_v_min"]), int(st.session_state["hsv_d_v_max"])),
            )
            st.session_state["hsv_d_v_min"], st.session_state["hsv_d_v_max"] = dv

    with col_lab:
        st.markdown("#### 3. Lesion Segmentation (CIE LAB)")
        st.selectbox(
            "a* Threshold Direction",
            options=["above", "below"],
            key="lab_a_dir",
            help="'above' flags pixels with higher a* (shifted toward red/brown necrosis).",
        )
        st.selectbox(
            "b* Threshold Direction",
            options=["above", "below"],
            key="lab_b_dir",
            help="'above' flags pixels with higher b* (shifted toward yellow chlorosis).",
        )
        st.select_slider(
            "Lesion Opening Kernel Size",
            options=[1, 3, 5, 7],
            key="lesion_morph_k",
            help="Default is 3 (3×3 elliptical opening to remove pinpoint noise).",
        )
        st.slider(
            "Otsu Min Channel Spread (Std Dev)",
            0.0,
            15.0,
            step=0.5,
            key="otsu_min_std",
            help="Skips Otsu on uniform unimodal channels (prevents splitting healthy green leaves in half). Set 0.0 for raw unguarded Otsu.",
        )
        st.slider(
            "Min Yellow Chlorosis b* Value",
            128,
            210,
            key="min_chlorosis_b",
            help="Minimum LAB b* required when shadow/green suppression is enabled so warm sunlit green is not flagged as yellow chlorosis.",
        )
        st.divider()
        st.markdown("**K-Means Options**")
        st.slider("Number of Clusters (k)", 2, 6, key="kmeans_k")
        st.selectbox(
            "K-Means Color Features",
            options=["ab", "lab"],
            format_func=lambda f: "a* and b* only (lighting invariant)" if f == "ab" else "L*, a*, and b* (includes brightness)",
            key="kmeans_features",
        )


def render_evaluation_tab() -> None:
    """Tab 4: Ground-Truth Segmentation Evaluation & Academic Method Comparison."""
    st.subheader("Segmentation Accuracy Evaluation")
    st.write(
        "Evaluate predicted binary lesion masks against manually annotated ground-truth masks using "
        "**IoU**, **Dice Coefficient**, **Precision**, and **Recall**. "
        "Files are matched strictly by filename stem (for example, `leaf_001.png` matches `leaf_001.png`)."
    )

    eval_mode = st.radio(
        "Evaluation Workflow",
        options=["Upload Predicted & Ground-Truth Masks", "Run Method Comparison on Leaf Images + Ground Truth"],
        horizontal=True,
    )

    if eval_mode == "Upload Predicted & Ground-Truth Masks":
        c_pred, c_gt = st.columns(2)
        with c_pred:
            pred_files = st.file_uploader(
                "Upload Predicted Binary Lesion Masks",
                type=["png", "jpg", "jpeg", "bmp"],
                accept_multiple_files=True,
                key="eval_pred_files",
            )
        with c_gt:
            gt_files = st.file_uploader(
                "Upload Ground-Truth Binary Lesion Masks",
                type=["png", "jpg", "jpeg", "bmp"],
                accept_multiple_files=True,
                key="eval_gt_files",
            )

        resize_gt = st.checkbox(
            "Resize ground-truth masks to match predicted mask dimensions (nearest-neighbor)",
            value=True,
            help="Enable if ground-truth masks are at original camera resolution while predictions are 512×512.",
        )

        if st.button("Compute Evaluation Metrics", type="primary"):
            if not pred_files or not gt_files:
                st.warning("Please upload both predicted masks and ground-truth masks.")
                return

            pred_dict: dict[str, np.ndarray] = {}
            gt_dict: dict[str, np.ndarray] = {}
            decode_errors: list[str] = []

            for f in pred_files:
                try:
                    pred_dict[f.name] = load_binary_mask_from_bytes(f.getvalue(), f.name)
                except ValueError as exc:
                    decode_errors.append(f"Predicted '{f.name}': {exc}")

            for f in gt_files:
                try:
                    gt_dict[f.name] = load_binary_mask_from_bytes(f.getvalue(), f.name)
                except ValueError as exc:
                    decode_errors.append(f"Ground-truth '{f.name}': {exc}")

            for err in decode_errors:
                st.error(err)

            batch_eval = evaluate_mask_batch(pred_dict, gt_dict, resize_gt_to_pred=resize_gt)

            if batch_eval.missing_ground_truth:
                st.warning(
                    "Predicted masks with NO matching ground-truth file: "
                    + ", ".join(batch_eval.missing_ground_truth)
                )
            if batch_eval.missing_predictions:
                st.warning(
                    "Ground-truth masks with NO matching predicted file: "
                    + ", ".join(batch_eval.missing_predictions)
                )
            for err in batch_eval.errors:
                st.error(err)

            if batch_eval.per_image_metrics:
                summary = batch_eval.summary_stats
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Mean IoU", f"{summary['IoU']['mean']:.4f}")
                s2.metric("Mean Dice", f"{summary['Dice']['mean']:.4f}")
                s3.metric("Mean Precision", f"{summary['Precision']['mean']:.4f}")
                s4.metric("Mean Recall", f"{summary['Recall']['mean']:.4f}")

                df_full = batch_eval.to_dataframe(include_confusion_counts=True)
                st.dataframe(df_full, width="stretch", hide_index=True)

                df_csv = batch_eval.to_dataframe(include_confusion_counts=False)
                saved_path = export_evaluation_csv(
                    batch_eval,
                    output_path=Path("outputs/evaluation/streamlit_evaluation_results.csv"),
                )
                st.caption(f"Saved copy to `{saved_path}`")
                st.download_button(
                    "Download Evaluation CSV",
                    data=df_csv.to_csv(index=False).encode("utf-8"),
                    file_name="evaluation_results.csv",
                    mime="text/csv",
                )
            else:
                st.error("No matched image-mask pairs could be evaluated. Check that filenames share the same stem.")

    else:
        st.info(
            "Compare **Fixed**, **Otsu**, and **K-Means** (plus **RGB vs HSV vs CIE LAB** and "
            "**Severity Absolute Error**) directly on uploaded leaf images + ground-truth masks, "
            "or run on the included synthetic test fixtures in `data/sample_images/`."
        )
        use_local_samples = st.checkbox(
            "Use local synthetic test samples in data/sample_images/ & data/ground_truth_masks/",
            value=True,
        )

        img_uploads = []
        gt_uploads = []
        if not use_local_samples:
            uc1, uc2 = st.columns(2)
            with uc1:
                img_uploads = st.file_uploader(
                    "Upload Leaf Images",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key="cmp_leaf_imgs",
                )
            with uc2:
                gt_uploads = st.file_uploader(
                    "Upload Matching Ground-Truth Masks",
                    type=["png", "jpg", "jpeg"],
                    accept_multiple_files=True,
                    key="cmp_gt_masks",
                )

        if st.button("Run Method & Color-Space Benchmark", type="primary"):
            pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
            if use_local_samples:
                img_dir = Path("data/sample_images")
                gt_dir = Path("data/ground_truth_masks")
                if not img_dir.exists() or not gt_dir.exists():
                    st.error("Local sample directories were not found.")
                    return
                gt_map = {p.stem.lower(): p for p in gt_dir.iterdir() if p.is_file() and is_supported_image_file(p)}
                for p in sorted(img_dir.iterdir()):
                    if p.is_file() and is_supported_image_file(p) and p.stem.lower() in gt_map:
                        pairs.append((p.name, load_image_from_path(p), load_binary_mask_from_path(gt_map[p.stem.lower()])))
            else:
                gt_map_up = {Path(f.name).stem.lower(): f for f in gt_uploads}
                for f in img_uploads:
                    stem = Path(f.name).stem.lower()
                    if stem in gt_map_up:
                        pairs.append(
                            (
                                f.name,
                                load_image_from_bytes(f.getvalue(), f.name),
                                load_binary_mask_from_bytes(gt_map_up[stem].getvalue(), gt_map_up[stem].name),
                            )
                        )

            if not pairs:
                st.warning("No matching leaf image and ground-truth mask pairs found.")
                return

            base_cfg = build_config_from_state()
            method_rows: list[dict[str, Any]] = []
            space_rows: list[dict[str, Any]] = []
            sev_rows: list[dict[str, Any]] = []

            for name, img_bgr, gt_mask in pairs:
                for method in ("fixed", "otsu", "kmeans"):
                    cfg = deepcopy(base_cfg)
                    cfg.lesion.method = method
                    res = process_image(img_bgr, config=cfg, filename=name)
                    if not res.is_successful or res.lesion_segmentation is None:
                        continue
                    m = evaluate_segmentation_masks(
                        res.lesion_segmentation.final_lesion_mask,
                        gt_mask,
                        image_name=name,
                        resize_gt_to_pred=True,
                    )
                    method_rows.append(
                        {
                            "Image": name,
                            "Method": method.upper(),
                            "IoU": round(m.iou, 4),
                            "Dice": round(m.dice, 4),
                            "Precision": round(m.precision, 4),
                            "Recall": round(m.recall, 4),
                        }
                    )

                    if method == base_cfg.lesion.method and res.preprocessing is not None and res.leaf_segmentation is not None and res.quantification is not None:
                        rgb_m = segment_lesions_rgb_experimental(res.preprocessing.enhanced_bgr, res.leaf_segmentation.leaf_mask)
                        hsv_m = segment_lesions_hsv_experimental(res.preprocessing.enhanced_bgr, res.leaf_segmentation.leaf_mask)
                        for space_lbl, pred_m in [
                            ("RGB", rgb_m),
                            ("HSV", hsv_m),
                            ("CIE_LAB", res.lesion_segmentation.final_lesion_mask),
                        ]:
                            sm = evaluate_segmentation_masks(pred_m, gt_mask, image_name=name, resize_gt_to_pred=True)
                            space_rows.append(
                                {
                                    "Image": name,
                                    "Color Space": space_lbl,
                                    "IoU": round(sm.iou, 4),
                                    "Dice": round(sm.dice, 4),
                                    "Precision": round(sm.precision, 4),
                                    "Recall": round(sm.recall, 4),
                                }
                            )

                        gt_sev = compute_ground_truth_severity(res.leaf_segmentation.leaf_mask, gt_mask, resize_gt_to_leaf=True)
                        pred_sev = res.quantification.severity_percentage
                        sev_rows.append(
                            {
                                "Image": name,
                                "Predicted Severity (%)": round(pred_sev, 2),
                                "Ground-Truth Severity (%)": round(gt_sev, 2),
                                "Absolute Error (%)": round(compute_severity_error(pred_sev, gt_sev), 2),
                            }
                        )

            st.markdown("#### Experiment 2: Fixed vs. Otsu vs. K-Means")
            df_methods = pd.DataFrame(method_rows)
            st.dataframe(df_methods, width="stretch", hide_index=True)
            if not df_methods.empty:
                st.markdown("**Mean Metrics by Segmentation Method**")
                st.dataframe(
                    df_methods.groupby("Method")[["IoU", "Dice", "Precision", "Recall"]].mean().round(4),
                    width="stretch",
                )
                st.download_button(
                    "Download Method Comparison CSV",
                    data=df_methods.to_csv(index=False).encode("utf-8"),
                    file_name="method_comparison_results.csv",
                    mime="text/csv",
                )

            st.markdown("#### Experiment 1: RGB vs. HSV vs. CIE LAB")
            df_spaces = pd.DataFrame(space_rows)
            if not df_spaces.empty:
                st.dataframe(
                    df_spaces.groupby("Color Space")[["IoU", "Dice", "Precision", "Recall"]].mean().round(4),
                    width="stretch",
                )

            st.markdown("#### Experiment 4: Severity Estimation Error")
            df_sev = pd.DataFrame(sev_rows)
            if not df_sev.empty:
                st.dataframe(df_sev, width="stretch", hide_index=True)
                mae = float(df_sev["Absolute Error (%)"].mean())
                st.metric("Mean Absolute Severity Error (MAE)", f"{mae:.2f}%")


def render_about_tab() -> None:
    """Tab 5: Educational Overview, DIP Methodology, Formulas, Dataset & Limitations."""
    st.subheader("About This Project")
    st.write(
        "**Plant Leaf Disease Spot Segmentation and Severity Estimation Using Classical Digital Image Processing** "
        "is a deterministic, interpretable computer vision application built without deep learning or pretrained AI models."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Classical DIP Pipeline Stages")
        st.markdown(
            """
            1. **Validation & Standardization**: Validates file integrity, converts grayscale/RGBA to 3-channel BGR, and resizes to `512 × 512`.
            2. **Gaussian Smoothing (5×5)**: Suppresses sensor noise and micro-texture fluctuations.
            3. **LAB L-Channel CLAHE**: Normalizes local lighting (`clipLimit=2.0`, `tileGrid=8×8`) without distorting color channels `a*` and `b*`.
            4. **HSV Leaf Extraction**: Separates the complete leaf (including yellow/brown margins) from background using configurable HSV bounds, `7×7` morphological closing & opening, and largest external contour extraction.
            5. **LAB Lesion Segmentation**: Extracts `a*` (green–red) and `b*` (blue–yellow) channels and segments chlorotic/necrotic spots via Fixed thresholding, Otsu's method, or K-Means (`k=3`), refined with `3×3` opening and restricted strictly to the leaf mask.
            6. **Quantification**: Computes pixel areas, severity percentage, connected component spot count, and severity grade.
            """
        )

        st.markdown("#### Severity Classification Thresholds (Project-Defined)")
        st.table(
            pd.DataFrame(
                [
                    {"Severity Grade": "Healthy", "Infection Percentage": "< 2.0%"},
                    {"Severity Grade": "Mild", "Infection Percentage": "2.0% to < 15.0%"},
                    {"Severity Grade": "Moderate", "Infection Percentage": "15.0% to 40.0% (inclusive)"},
                    {"Severity Grade": "Severe", "Infection Percentage": "> 40.0%"},
                ]
            )
        )

    with col_b:
        st.markdown("#### Mathematical Formulas")
        st.latex(r"\text{Severity (\%)} = \frac{\text{Lesion Pixels}}{\text{Total Leaf Pixels}} \times 100")
        st.latex(r"\text{IoU} = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}")
        st.latex(r"\text{Dice} = \frac{2|P \cap G|}{|P| + |G|} = \frac{2TP}{2TP + FP + FN}")
        st.latex(r"\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}")

        st.markdown("#### Dataset & Ground-Truth Masks")
        st.markdown(
            """
            - **Primary Dataset**: PlantVillage ([GitHub](https://github.com/spMohanty/PlantVillage-Dataset) | [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease))
            - **Recommended Classes**: Potato Early Blight, Tomato Bacterial Spot, Apple Black Rot, Healthy Tomato.
            - **Important Distinction**: PlantVillage provides *class labels*, not pixel-level lesion masks. Ground-truth binary masks should be manually annotated using **LabelMe** or **CVAT** (white = lesion, black = non-lesion) and placed in `data/ground_truth_masks/`.
            - **No Dataset Required**: You can upload any individual leaf image immediately without downloading PlantVillage.
            """
        )

        st.markdown("#### Documented Limitations")
        st.markdown(
            """
            - Performs **visual discoloration segmentation**, not biological pathogen diagnosis.
            - Sensitive to extreme shadows, harsh specular glare, and cluttered green foliage backgrounds.
            - Touching lesions merge into one connected component; irregular lesions split by veins may count as multiple spots.
            - Resizing non-square photos to `512 × 512` introduces mild aspect-ratio distortion.
            """
        )


# =============================================================================
# MAIN APPLICATION ENTRY POINT
# =============================================================================


def main() -> None:
    """Render the complete Plant Disease Analyzer Streamlit dashboard."""
    init_session_state()
    render_sidebar_controls()

    st.title("Plant Disease Analyzer")
    st.caption(
        "Plant Leaf Disease Spot Segmentation & Severity Estimation Using Digital Image Processing"
    )

    tab_home, tab_batch, tab_settings, tab_eval, tab_about = st.tabs(
        [
            "Home / Image Analysis",
            "Batch Processing",
            "Segmentation Settings",
            "Evaluation",
            "About the Project",
        ]
    )

    with tab_home:
        render_single_analysis_tab()
    with tab_batch:
        render_batch_processing_tab()
    with tab_settings:
        render_settings_tab()
    with tab_eval:
        render_evaluation_tab()
    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
