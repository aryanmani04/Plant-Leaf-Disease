"""
Streamlit Interactive Dashboard — Plant Leaf Disease Analyzer.

Architecture note:
    This file handles ONLY the graphical user interface, user inputs, session state,
    and report downloads. All Digital Image Processing logic lives inside `src/`.
"""

from __future__ import annotations

import base64
import html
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
# PAGE CONFIGURATION & REAL BOTANICAL VISUAL STYLING
# =============================================================================

st.set_page_config(
    page_title="Plant Leaf Disease Analyzer",
    
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _load_leaf_background_b64() -> str:
    """Load the real leaf photograph as base64 for the page backdrop and hero header."""
    candidates = [
        Path("assets/leaf_bg.jpg"),
        Path("data/raw/PlantDoc/test/Apple leaf/Apple-Leaf-Wallpaper-17.jpg"),
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return base64.b64encode(path.read_bytes()).decode("ascii")
    return ""


def inject_styles() -> None:
    """Apply clean, large, readable typography, wide sidebar controls, and real leaf background."""
    bg_b64 = _load_leaf_background_b64()
    if bg_b64:
        app_bg_rule = f"""
        background-image:
          linear-gradient(180deg, rgba(14, 34, 21, 0.34) 0px, rgba(235, 243, 235, 0.84) 300px, rgba(241, 246, 240, 0.90) 100%),
          url("data:image/jpeg;base64,{bg_b64}");
        background-size: cover;
        background-position: center top;
        background-attachment: fixed;
        """
        hero_bg_rule = f"""
        background-image:
          linear-gradient(100deg, rgba(10, 32, 19, 0.88) 0%, rgba(18, 53, 33, 0.72) 58%, rgba(22, 65, 38, 0.42) 100%),
          url("data:image/jpeg;base64,{bg_b64}");
        background-size: cover;
        background-position: center 38%;
        """
    else:
        app_bg_rule = "background-color: #EEF3EC;"
        hero_bg_rule = "background: linear-gradient(100deg, #123522 0%, #245A3D 100%);"

    st.markdown(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

          /* Base App & Real Leaf Backdrop */
          html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #132018;
            font-size: 16px;
          }}

          .stApp {{
            {app_bg_rule}
          }}

          /* Transparent Streamlit top chrome so real leaf backdrop shows seamlessly */
          header[data-testid="stHeader"] {{
            background: rgba(255, 255, 255, 0.0) !important;
          }}

          /* =================================================================
             LEFT SIDEBAR — WIDE, BIG, HIGH-CONTRAST, EASY TO USE
             ================================================================= */
          @media (min-width: 960px) {{
            section[data-testid="stSidebar"] {{
              width: 380px !important;
              min-width: 380px !important;
              max-width: 380px !important;
            }}
          }}

          section[data-testid="stSidebar"] {{
            background: rgba(249, 252, 248, 0.96) !important;
            backdrop-filter: blur(14px);
            border-right: 1px solid rgba(25, 56, 37, 0.16);
          }}

          section[data-testid="stSidebar"] .block-container {{
            padding: 1.5rem 1.4rem 2.5rem 1.4rem !important;
          }}

          .sb-main-heading {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.5rem;
            font-weight: 800;
            color: #102418;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
          }}
          .sb-subtext {{
            font-size: 0.95rem;
            color: #3D4F44;
            line-height: 1.45;
            margin-bottom: 1.15rem;
          }}
          .sb-section {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.12rem;
            font-weight: 700;
            color: #1B4D35;
            margin: 1.35rem 0 0.65rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid rgba(45, 106, 79, 0.22);
          }}

          /* Make ALL sidebar widget labels large and crisp */
          section[data-testid="stSidebar"] label p,
          section[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p {{
            font-size: 1.0rem !important;
            font-weight: 600 !important;
            color: #14241B !important;
            line-height: 1.4 !important;
          }}

          /* Larger selectboxes and inputs in sidebar */
          section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            min-height: 46px !important;
            font-size: 0.98rem !important;
            background-color: #FFFFFF !important;
            border-color: #C2D1C4 !important;
            border-radius: 8px !important;
          }}

          /* Larger checkboxes with comfortable vertical spacing */
          section[data-testid="stSidebar"] div[data-testid="stCheckbox"] {{
            padding: 0.2rem 0 !important;
          }}
          section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label span {{
            font-size: 0.98rem !important;
          }}

          /* =================================================================
             RIGHT MAIN WORKSPACE — CLEAN FROSTED SURFACE, HIGH READABILITY
             ================================================================= */
          section.main > div.block-container,
          div[data-testid="stMainBlockContainer"] {{
            max-width: 1280px !important;
            margin: 1.2rem auto 2.8rem auto !important;
            padding: 1.8rem 2.2rem 2.8rem 2.2rem !important;
            background: rgba(255, 255, 255, 0.94);
            backdrop-filter: blur(16px);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.85);
            box-shadow: 0 12px 36px rgba(15, 38, 24, 0.10);
          }}

          /* Photographic Real-Leaf Hero Banner */
          .leaf-hero {{
            {hero_bg_rule}
            border-radius: 14px;
            padding: 2.1rem 2.3rem;
            margin-bottom: 1.4rem;
            color: #FFFFFF;
            box-shadow: 0 8px 24px rgba(12, 35, 21, 0.16);
          }}
          .leaf-hero h1 {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 2.35rem !important;
            font-weight: 800 !important;
            color: #FFFFFF !important;
            margin: 0 0 0.45rem 0 !important;
            letter-spacing: -0.025em !important;
            line-height: 1.18 !important;
          }}
          .leaf-hero p {{
            font-size: 1.08rem !important;
            font-weight: 400 !important;
            color: rgba(244, 250, 245, 0.94) !important;
            margin: 0 !important;
            max-width: 720px;
            line-height: 1.5 !important;
          }}

          /* Clean, Large Navigation Tabs */
          div[data-baseweb="tab-list"] {{
            gap: 0.5rem !important;
            border-bottom: 2px solid #E2EAE2 !important;
            padding-bottom: 0.15rem !important;
          }}
          button[data-baseweb="tab"] {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 1.02rem !important;
            font-weight: 700 !important;
            padding: 0.7rem 1.15rem !important;
            color: #46594D !important;
            border-radius: 8px 8px 0 0 !important;
            transition: background-color 0.15s ease, color 0.15s ease !important;
          }}
          button[data-baseweb="tab"]:hover {{
            background-color: #EFF5F0 !important;
            color: #1B4D35 !important;
          }}
          button[data-baseweb="tab"][aria-selected="true"] {{
            color: #1B5E3A !important;
            background-color: #EDF5EE !important;
          }}

          /* Plain, Readable Typography in Main Area */
          h2, .clean-h2 {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            color: #122219 !important;
            margin: 1.6rem 0 0.35rem 0 !important;
            letter-spacing: -0.02em !important;
          }}
          .clean-lead {{
            font-size: 1.03rem;
            color: #3F5146;
            margin: 0 0 1.15rem 0;
            line-height: 1.55;
          }}
          .section-divider {{
            height: 1px;
            background: #DFE7DF;
            margin: 2rem 0 0.5rem 0;
          }}

          /* Main Workspace Widget Labels */
          div[data-testid="stMainBlockContainer"] label p,
          div[data-testid="stMainBlockContainer"] div[data-testid="stWidgetLabel"] p {{
            font-size: 0.98rem !important;
            font-weight: 600 !important;
            color: #182A20 !important;
          }}

          /* Direct, Readable Result Summary (No AI template boxes) */
          .result-header-row {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1.1rem 1.35rem;
            background: #F5F9F5;
            border: 1px solid #D5E2D6;
            border-radius: 12px;
            margin: 0.6rem 0 1.25rem 0;
          }}
          .result-big-number {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 2.3rem;
            font-weight: 800;
            color: #102418;
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
          }}
          .result-summary-text {{
            font-size: 1.04rem;
            color: #2E4035;
            margin-top: 0.25rem;
          }}
          .result-pill {{
            display: inline-block;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.0rem;
            font-weight: 700;
            padding: 0.45rem 1rem;
            border-radius: 999px;
          }}

          /* Clean Severity Bar */
          .sev-bar-track {{
            width: 100%;
            height: 12px;
            border-radius: 6px;
            position: relative;
            background: linear-gradient(
              to right,
              #2D6A4F 0%, #2D6A4F 2%,
              #6A994E 2%, #6A994E 15%,
              #D9822B 15%, #D9822B 40%,
              #C0392B 40%, #C0392B 100%
            );
            margin: 0.5rem 0 0.35rem 0;
          }}
          .sev-bar-pin {{
            position: absolute;
            top: -5px;
            width: 5px;
            height: 22px;
            background: #102418;
            border: 1.5px solid #FFFFFF;
            border-radius: 3px;
          }}
          .sev-bar-ticks {{
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            font-size: 0.86rem;
            font-weight: 500;
            color: #4A5D51;
            margin-bottom: 1.25rem;
          }}

          /* Image Titles & Plain Captions */
          .img-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.06rem;
            font-weight: 700;
            color: #14261C;
            margin-bottom: 0.4rem;
          }}
          .img-caption {{
            font-size: 0.93rem;
            color: #46584D;
            margin-top: 0.35rem;
            margin-bottom: 0.8rem;
            line-height: 1.45;
          }}

          div[data-testid="stImage"] img {{
            border-radius: 10px;
            border: 1px solid #D6E0D6;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
          }}
          div[data-testid="stImage"] img:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(18, 45, 28, 0.10);
          }}

          /* Big, Clear Metrics */
          div[data-testid="stMetric"] {{
            background: #FAFDF9;
            border: 1px solid #DAE4DA;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
          }}
          div[data-testid="stMetricLabel"] p {{
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: #485B4F !important;
          }}
          div[data-testid="stMetricValue"] {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 1.65rem !important;
            font-weight: 800 !important;
            color: #12241A !important;
            font-variant-numeric: tabular-nums !important;
          }}

          /* Modern Dynamic Buttons */
          .stButton > button, .stDownloadButton > button {{
            min-height: 46px !important;
            border-radius: 9px !important;
            font-size: 0.98rem !important;
            font-weight: 600 !important;
            transition: transform 0.12s ease, box-shadow 0.15s ease !important;
          }}
          .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(27, 77, 53, 0.15);
          }}

          /* Responsive Mobile & Tablet Adjustments */
          @media (max-width: 768px) {{
            div[data-testid="stMainBlockContainer"] {{
              margin: 0.5rem !important;
              padding: 1.1rem !important;
              border-radius: 12px;
            }}
            .leaf-hero {{
              padding: 1.4rem 1.25rem;
            }}
            .leaf-hero h1 {{
              font-size: 1.7rem !important;
            }}
            .result-big-number {{
              font-size: 1.85rem;
            }}
          }}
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
    "hsv_isolate_prominent": True,
    "hsv_d_h_min": 5,
    "hsv_d_h_max": 25,
    "hsv_d_s_min": 50,
    "hsv_d_s_max": 255,
    "hsv_d_v_min": 35,
    "hsv_d_v_max": 220,
    "hsv_morph_k": 7,
    "hsv_min_leaf_area": 1500,
    # Lesion LAB
    "lesion_method": "otsu",
    "lab_a_thresh": 108,
    "lab_b_thresh": 150,
    "otsu_min_std": 3.0,
    "lab_a_dir": "above",
    "lab_b_dir": "above",
    "lab_combine": "or",
    "kmeans_k": 3,
    "kmeans_features": "ab",
    "kmeans_mode": "auto",
    "kmeans_manual_clusters": [2],
    "lesion_morph_k": 3,
    "min_lesion_area": 10,
    "suppress_shadows": True,
    "shadow_l_threshold": 55,
    "min_chlorosis_b": 150,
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


GRADE_COLORS: dict[str, tuple[str, str, str]] = {
    "Healthy": ("#E3F2E8", "#185434", "Almost no discoloration (< 2% of leaf area)."),
    "Mild": ("#EAF3E4", "#355E2B", "Small localized spots (2% to 15% of leaf area)."),
    "Moderate": ("#FEF1DC", "#8F5100", "Noticeable spotting across the leaf (15% to 40% of leaf area)."),
    "Severe": ("#FDE8E6", "#96231A", "Widespread discoloration (> 40% of leaf area)."),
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
            st.session_state[key] = deepcopy(val)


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
            isolate_prominent_leaf=bool(st.session_state["hsv_isolate_prominent"]),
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


# =============================================================================
# SIMPLE, READABLE UI HELPERS
# =============================================================================


def show_image_card(image_arr: np.ndarray, title: str, caption: str) -> None:
    """Display an image with a clear, readable title above and plain caption below."""
    st.markdown(f'<div class="img-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    st.image(image_arr, width="stretch")
    st.markdown(f'<div class="img-caption">{html.escape(caption)}</div>', unsafe_allow_html=True)


def render_sidebar_controls() -> None:
    """Render a large, wide, easy-to-read settings menu on the left."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sb-main-heading">Settings</div>
            <div class="sb-subtext">
              Tune how the leaf and disease spots are detected, then click <strong>Analyze Image</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Group 1: Spot Detection
        st.markdown('<div class="sb-section">Spot Detection</div>', unsafe_allow_html=True)
        st.selectbox(
            "Detection Method",
            options=["otsu", "fixed", "kmeans"],
            format_func=lambda m: {
                "otsu": "Automatic (Otsu)",
                "fixed": "Manual Cutoffs (Fixed LAB)",
                "kmeans": "Color Grouping (K-Means)",
            }[m],
            key="lesion_method",
        )

        if st.session_state["lesion_method"] == "fixed":
            st.slider("Brown / Red Cutoff (a*)", 0, 255, key="lab_a_thresh")
            st.slider("Yellow Cutoff (b*)", 0, 255, key="lab_b_thresh")

        if st.session_state["lesion_method"] in {"otsu", "fixed"}:
            st.selectbox(
                "Spot Colors to Detect",
                options=["or", "and", "a_only", "b_only"],
                format_func=lambda c: {
                    "or": "Yellow + Brown Spots (a* OR b*)",
                    "and": "Strict Overlap (a* AND b*)",
                    "a_only": "Brown / Dark Spots Only (a*)",
                    "b_only": "Yellow Spots Only (b*)",
                }[c],
                key="lab_combine",
            )

        if st.session_state["lesion_method"] == "kmeans":
            st.selectbox(
                "Cluster Selection",
                options=["auto", "manual"],
                format_func=lambda x: "Automatic" if x == "auto" else "Pick Clusters Manually",
                key="kmeans_mode",
            )
            if st.session_state["kmeans_mode"] == "manual":
                k_val = int(st.session_state["kmeans_k"])
                valid_defaults = [c for c in st.session_state["kmeans_manual_clusters"] if c < k_val]
                if not valid_defaults:
                    valid_defaults = [k_val - 1]
                st.multiselect(
                    "Diseased Cluster ID(s)",
                    options=list(range(k_val)),
                    default=valid_defaults,
                    key="kmeans_manual_clusters",
                )

        # Group 2: Leaf & Background
        st.markdown('<div class="sb-section">Leaf &amp; Background</div>', unsafe_allow_html=True)
        st.checkbox(
            "Isolate Single Prominent Leaf",
            key="hsv_isolate_prominent",
            help="Removes soil, hands, and extra background leaves so only the main leaf is measured.",
        )
        st.checkbox(
            "Include Discolored (Brown/Red) Leaf Range",
            key="hsv_use_discolored",
            help="Keeps brown diseased leaf edges attached to the leaf.",
        )

        h_range = st.slider(
            "Leaf Hue Range (0–179)",
            0,
            179,
            (int(st.session_state["hsv_h_min"]), int(st.session_state["hsv_h_max"])),
        )
        st.session_state["hsv_h_min"], st.session_state["hsv_h_max"] = h_range

        s_range = st.slider(
            "Leaf Saturation Range (0–255)",
            0,
            255,
            (int(st.session_state["hsv_s_min"]), int(st.session_state["hsv_s_max"])),
        )
        st.session_state["hsv_s_min"], st.session_state["hsv_s_max"] = s_range

        v_range = st.slider(
            "Leaf Brightness Range (0–255)",
            0,
            255,
            (int(st.session_state["hsv_v_min"]), int(st.session_state["hsv_v_max"])),
        )
        st.session_state["hsv_v_min"], st.session_state["hsv_v_max"] = v_range

        # Group 3: Shadows & Noise
        st.markdown('<div class="sb-section">Shadows &amp; Noise</div>', unsafe_allow_html=True)
        st.checkbox(
            "Suppress Shadows & Healthy Green",
            key="suppress_shadows",
            help="Stops dark green shadows on the leaf from being counted as disease.",
        )
        if st.session_state["suppress_shadows"]:
            st.slider(
                "Shadow Darkness Cutoff (L*)",
                0,
                120,
                key="shadow_l_threshold",
            )
        st.slider(
            "Ignore Spots Smaller Than (px)",
            0,
            500,
            key="min_lesion_area",
        )
        st.checkbox("Number & Box Detected Spots", key="show_spot_boxes")

        st.write("")
        st.button(
            "Reset Default Parameters",
            on_click=reset_default_parameters,
            width="stretch",
        )


def render_clean_result_summary(
    severity_pct: float,
    severity_grade: str,
    spot_count: int,
) -> None:
    """Render a direct, high-contrast, easy-to-read severity summary and bar."""
    clamped = max(0.0, min(100.0, severity_pct))
    pill_bg, pill_fg, plain_meaning = GRADE_COLORS.get(
        severity_grade,
        ("#EFF3ED", "#1E2923", "Measured from visually discolored pixels inside the isolated leaf."),
    )
    spot_word = "spot" if spot_count == 1 else "spots"

    st.markdown(
        f"""
        <div class="result-header-row">
          <div>
            <div class="result-big-number">{clamped:.2f}% Affected &mdash; {html.escape(severity_grade)}</div>
            <div class="result-summary-text">
              <strong>{spot_count}</strong> discolored {spot_word} detected on the isolated leaf.
              {html.escape(plain_meaning)}
            </div>
          </div>
          <div>
            <span class="result-pill" style="background:{pill_bg}; color:{pill_fg};">
              {html.escape(severity_grade)}
            </span>
          </div>
        </div>
        <div class="sev-bar-track">
          <div class="sev-bar-pin" style="left: calc({clamped:.2f}% - 2px);"></div>
        </div>
        <div class="sev-bar-ticks">
          <span>Healthy (&lt; 2%)</span>
          <span>Mild (2% &ndash; 15%)</span>
          <span>Moderate (15% &ndash; 40%)</span>
          <span>Severe (&gt; 40%)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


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


# =============================================================================
# TAB 1: HOME / IMAGE ANALYSIS
# =============================================================================


def render_single_analysis_tab() -> None:
    """Tab 1: Clean, readable single-leaf upload, big comparison, and stage breakdown."""
    st.markdown('<h2 class="clean-h2">Choose a Leaf Photo</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="clean-lead">Upload a clear photo of one plant leaf (JPG or PNG), or pick an image from the loaded dataset.</p>',
        unsafe_allow_html=True,
    )

    col_upload, col_sample = st.columns([1.15, 1.15], gap="large")
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload leaf photo from your device",
            type=["jpg", "jpeg", "png"],
            key="single_uploader",
        )

    selected_local_path: Path | None = None
    with col_sample:
        dataset_folders = _discover_local_dataset_folders()
        folder_options = ["(None)"] + list(dataset_folders.keys())
        default_idx = 0
        for idx, opt in enumerate(folder_options):
            if "grape leaf black rot" in opt:
                default_idx = idx
                break
        if default_idx == 0 and len(folder_options) > 1:
            default_idx = 1

        chosen_folder_label = st.selectbox(
            "Or browse loaded dataset folder",
            options=folder_options,
            index=default_idx,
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

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        if (
            st.session_state["single_image_name"] != uploaded_file.name
            or st.session_state["single_image_bytes"] != raw_bytes
        ):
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
        st.info("Upload a leaf photo or select one from the dataset list, then click **Analyze Image**.")
        return

    try:
        preview_bgr = load_image_from_bytes(
            st.session_state["single_image_bytes"],
            filename=st.session_state["single_image_name"] or "uploaded_image",
        )
    except ValueError as exc:
        st.error(f"Could not read the selected image: {exc}")
        return

    act1, act2, act3 = st.columns([1.2, 1.4, 2.2], gap="medium")
    with act1:
        analyze_clicked = st.button("Analyze Image", type="primary", width="stretch")
    with act2:
        compare_clicked = st.button("Compare Fixed / Otsu / K-Means", width="stretch")
    with act3:
        st.write(
            f"**Selected:** `{st.session_state['single_image_name']}` "
            f"({preview_bgr.shape[1]} × {preview_bgr.shape[0]} px)"
        )

    if analyze_clicked:
        cfg = build_config_from_state()
        try:
            cfg.validate()
            with st.spinner("Analyzing leaf..."):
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
            with st.spinner("Comparing Fixed, Otsu, and K-Means..."):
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
        st.write("")
        p1, _p2 = st.columns([1, 1.2], gap="large")
        with p1:
            show_image_card(
                to_rgb(preview_bgr),
                "Selected Leaf Preview",
                "Click Analyze Image above to isolate the leaf and measure diseased spots.",
            )
        return

    if not result.is_successful or result.visualizations is None or result.quantification is None:
        st.error(f"Processing failed: {result.error_message}")
        return

    if result.warnings:
        for warn in result.warnings:
            st.warning(warn)

    vis = result.visualizations
    quant = result.quantification

    # =========================================================================
    # MAIN ANALYSIS RESULT
    # =========================================================================
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<h2 class="clean-h2">Analysis Result</h2>', unsafe_allow_html=True)

    if not quant.is_valid:
        st.error(
            quant.error_message
            or "No valid leaf could be separated from the background. Try adjusting the Leaf Hue or Saturation sliders on the left."
        )
    else:
        render_clean_result_summary(
            severity_pct=quant.severity_percentage,
            severity_grade=quant.severity_grade,
            spot_count=quant.spot_count,
        )

        # Large side-by-side comparison: Original vs Final Detected Spots
        hero_left, hero_right = st.columns(2, gap="large")
        with hero_left:
            show_image_card(
                to_rgb(vis.original_bgr),
                "Original Leaf Photo",
                "Resized to 512 × 512 pixels before analysis.",
            )
        with hero_right:
            show_image_card(
                to_rgb(vis.lesion_overlay_bgr),
                "Detected Disease Spots",
                "Affected spots are highlighted and outlined in red on the isolated leaf.",
            )

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Infection Percentage", f"{quant.severity_percentage:.2f}%")
        m2.metric("Detected Spots", f"{quant.spot_count}")
        m3.metric("Total Leaf Area", f"{quant.total_leaf_area:,} px")
        m4.metric("Lesion Area", f"{quant.lesion_area:,} px")

    # =========================================================================
    # INTERMEDIATE PROCESSING STAGES (NO DUPLICATE IMAGES)
    # =========================================================================
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<h2 class="clean-h2">Processing Stages</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="clean-lead">How the system enhanced lighting, removed the background, and isolated the spots.</p>',
        unsafe_allow_html=True,
    )

    s1, s2, s3 = st.columns(3, gap="large")
    with s1:
        show_image_card(
            to_rgb(vis.preprocessed_bgr),
            "1. Lighting & Noise Cleaned",
            "Smoothed camera grain and balanced uneven shadows.",
        )
    with s2:
        show_image_card(
            to_rgb(vis.leaf_overlay_bgr),
            "2. Isolated Main Leaf",
            "Green outline shows the single leaf kept; dimmed background is ignored.",
        )
    with s3:
        show_image_card(
            to_rgb(vis.lesion_mask_bgr),
            "3. Detected Spot Mask",
            f"White pixels mark discolored spots ({result.lesion_segmentation.method_used.upper()}) inside the leaf.",
        )

    # =========================================================================
    # OPTIONAL SIDE-BY-SIDE METHOD COMPARISON
    # =========================================================================
    comparison: dict[str, PipelineResult] | None = st.session_state["single_comparison"]
    if comparison:
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown('<h2 class="clean-h2">Method Comparison</h2>', unsafe_allow_html=True)
        method_titles = {
            "fixed": "Manual Cutoffs (Fixed LAB)",
            "otsu": "Automatic (Otsu)",
            "kmeans": "Color Grouping (K-Means)",
        }
        comp_cols = st.columns(3, gap="large")
        for col, method_key in zip(comp_cols, ["fixed", "otsu", "kmeans"]):
            comp_res = comparison[method_key]
            with col:
                if comp_res.visualizations is not None and comp_res.quantification is not None:
                    show_image_card(
                        to_rgb(comp_res.visualizations.lesion_overlay_bgr),
                        method_titles[method_key],
                        (
                            f"{comp_res.quantification.severity_percentage:.2f}% affected "
                            f"({comp_res.quantification.severity_grade}) · "
                            f"{comp_res.quantification.spot_count} spots"
                        ),
                    )

    # =========================================================================
    # TECHNICAL DETAILS & DOWNLOADS
    # =========================================================================
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    with st.expander("View Technical Masks, Color Channels & Spot Coordinates"):
        sub_leaf, sub_lab, sub_spots = st.tabs(
            ["Leaf Binary Masks", "LAB Color Channels & K-Means", "Spot Coordinates Table"]
        )

        with sub_leaf:
            leaf_res = result.leaf_segmentation
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                show_image_card(leaf_res.raw_hsv_mask, "Raw HSV Mask", "Initial color threshold before cleanup.")
            with c2:
                show_image_card(leaf_res.leaf_mask, "Final Binary Leaf Mask", "White = measured leaf, Black = ignored background.")
            with c3:
                show_image_card(to_rgb(vis.leaf_overlay_bgr), "Isolated Leaf Boundary", f"Leaf area: {leaf_res.largest_contour_area:,} px.")

        with sub_lab:
            les_res = result.lesion_segmentation
            l1, l2, l3, l4 = st.columns(4, gap="medium")
            with l1:
                show_image_card(
                    to_rgb(create_channel_heatmap(les_res.a_channel, result.leaf_segmentation.leaf_mask)),
                    f"LAB a* (cutoff {les_res.a_threshold_used:.1f})",
                    "Green-to-red channel.",
                )
            with l2:
                show_image_card(
                    to_rgb(create_channel_heatmap(les_res.b_channel, result.leaf_segmentation.leaf_mask)),
                    f"LAB b* (cutoff {les_res.b_threshold_used:.1f})",
                    "Blue-to-yellow channel.",
                )
            with l3:
                show_image_card(les_res.a_mask, "a* Mask", "Red/brown candidates.")
            with l4:
                show_image_card(les_res.b_mask, "b* Mask", "Yellow candidates.")

            if les_res.kmeans_result is not None and vis.kmeans_map_bgr is not None:
                kc1, kc2 = st.columns([1, 1.5], gap="large")
                with kc1:
                    show_image_card(
                        to_rgb(vis.kmeans_map_bgr),
                        "K-Means Clusters",
                        f"Selected lesion clusters: {les_res.kmeans_result.selected_clusters}",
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
                            "Diseased": "Yes" if c.selected_as_lesion else "No",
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
                            "Box (x, y, w, h)": f"({c.bbox_x}, {c.bbox_y}, {c.bbox_w}, {c.bbox_h})",
                            "Center (x, y)": f"({c.centroid_x:.1f}, {c.centroid_y:.1f})",
                        }
                        for c in quant.components
                    ]
                )
                st.dataframe(spot_df, width="stretch", hide_index=True)
            else:
                st.info("No spots detected.")

    st.markdown('<h2 class="clean-h2">Download Results</h2>', unsafe_allow_html=True)
    report_dict = result.to_report_dict()
    single_csv_bytes = pd.DataFrame([result.to_batch_row()]).to_csv(index=False).encode("utf-8")
    json_bytes = build_json_report(report_dict).encode("utf-8")
    html_bytes = build_html_report(report_dict).encode("utf-8")
    overlay_png = encode_image_to_png_bytes(vis.lesion_overlay_bgr)
    mask_png = encode_image_to_png_bytes(result.lesion_segmentation.final_lesion_mask)
    stem = Path(result.filename).stem

    d1, d2, d3, d4, d5 = st.columns(5, gap="small")
    d1.download_button("CSV Summary", data=single_csv_bytes, file_name=f"{stem}_analysis.csv", mime="text/csv", width="stretch")
    d2.download_button("JSON Report", data=json_bytes, file_name=f"{stem}_report.json", mime="application/json", width="stretch")
    d3.download_button("HTML Report", data=html_bytes, file_name=f"{stem}_report.html", mime="text/html", width="stretch")
    d4.download_button("Overlay PNG", data=overlay_png, file_name=f"{stem}_overlay.png", mime="image/png", width="stretch")
    d5.download_button("Spot Mask PNG", data=mask_png, file_name=f"{stem}.png", mime="image/png", width="stretch")


# =============================================================================
# TAB 2: BATCH PROCESSING
# =============================================================================


def render_batch_processing_tab() -> None:
    """Tab 2: Multi-Image, ZIP Archive, and Local Dataset Folder Batch Analysis."""
    st.markdown('<h2 class="clean-h2">Batch Image Processing</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="clean-lead">Analyze multiple leaf photos at once by uploading files, a ZIP folder, or picking a loaded dataset class.</p>',
        unsafe_allow_html=True,
    )

    b_col1, b_col2, b_col3 = st.columns(3, gap="medium")
    with b_col1:
        multi_files = st.file_uploader(
            "Upload multiple leaf images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_multi_uploader",
        )
    with b_col2:
        zip_file = st.file_uploader(
            "Or upload a ZIP folder of images",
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
            st.warning("Select images, upload a ZIP file, or choose a dataset folder first.")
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
            progress_bar.progress(idx / total, text=f"Analyzing {idx}/{total}: {fname}")
            res = process_image_bytes(raw_bytes, filename=fname, config=cfg)
            results.append(res)

        progress_bar.empty()
        st.session_state["batch_results"] = results

    batch_results: list[PipelineResult] = st.session_state["batch_results"]
    if not batch_results:
        return

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<h2 class="clean-h2">Batch Results</h2>', unsafe_allow_html=True)

    valid_quants = [
        r.quantification
        for r in batch_results
        if r.is_successful and r.quantification is not None and r.quantification.is_valid
    ]
    bm1, bm2, bm3 = st.columns(3, gap="medium")
    bm1.metric("Images Processed", f"{len(batch_results)}")
    bm2.metric("Valid Leaves", f"{len(valid_quants)}")
    mean_sev = float(np.mean([q.severity_percentage for q in valid_quants])) if valid_quants else 0.0
    bm3.metric("Average Severity", f"{mean_sev:.2f}%")

    st.write("")
    rows = [res.to_batch_row() for res in batch_results]
    batch_df = pd.DataFrame(rows)
    st.dataframe(batch_df, width="stretch", hide_index=True)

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

    dl1, dl2, dl3 = st.columns(3, gap="medium")
    dl1.download_button("Download Batch Summary CSV", data=csv_bytes, file_name="batch_severity_report.csv", mime="text/csv", width="stretch")
    if overlays_dict:
        dl2.download_button("Download Overlays (ZIP)", data=create_images_zip_bytes(overlays_dict), file_name="processed_overlays.zip", mime="application/zip", width="stretch")
    if masks_dict:
        dl3.download_button("Download Spot Masks (ZIP)", data=create_images_zip_bytes(masks_dict), file_name="predicted_lesion_masks.zip", mime="application/zip", width="stretch")

    if overlays_dict:
        with st.expander(f"Preview Highlighted Leaves (up to 9 of {len(overlays_dict)})"):
            preview_items = list(overlays_dict.items())[:9]
            cols = st.columns(3, gap="medium")
            for idx, (fname, img_bgr) in enumerate(preview_items):
                with cols[idx % 3]:
                    show_image_card(to_rgb(img_bgr), fname, "Detected spots outlined in red.")


# =============================================================================
# TAB 3: ADVANCED SEGMENTATION SETTINGS
# =============================================================================


def render_settings_tab() -> None:
    """Tab 3: Dedicated Advanced Parameters Panel."""
    st.markdown('<h2 class="clean-h2">Advanced Processing Settings</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="clean-lead">Fine-tune smoothing, lighting contrast, morphology kernel sizes, and K-Means clustering.</p>',
        unsafe_allow_html=True,
    )

    col_pre, col_hsv, col_lab = st.columns(3, gap="large")

    with col_pre:
        st.markdown("#### Preprocessing & Overlay")
        st.select_slider("Gaussian Blur Kernel Size", options=[1, 3, 5, 7, 9], key="pre_gaussian_k")
        st.slider("CLAHE Contrast Limit (L*)", 0.5, 6.0, step=0.25, key="pre_clahe_clip")
        st.slider("Red Highlight Opacity", 0.10, 0.85, step=0.05, key="overlay_alpha")
        st.checkbox("Also compute K-Means in background", key="compute_kmeans_compare")

    with col_hsv:
        st.markdown("#### Leaf Cleanup & Brown Edges")
        st.select_slider("Leaf Cleanup Kernel Size", options=[3, 5, 7, 9, 11], key="hsv_morph_k")
        st.number_input("Minimum Valid Leaf Area (px)", min_value=100, max_value=50000, step=100, key="hsv_min_leaf_area")

        if st.session_state["hsv_use_discolored"]:
            dh = st.slider(
                "Brown Edge Hue (0–179)",
                0,
                179,
                (int(st.session_state["hsv_d_h_min"]), int(st.session_state["hsv_d_h_max"])),
            )
            st.session_state["hsv_d_h_min"], st.session_state["hsv_d_h_max"] = dh

            ds = st.slider(
                "Brown Edge Saturation (0–255)",
                0,
                255,
                (int(st.session_state["hsv_d_s_min"]), int(st.session_state["hsv_d_s_max"])),
            )
            st.session_state["hsv_d_s_min"], st.session_state["hsv_d_s_max"] = ds

            dv = st.slider(
                "Brown Edge Brightness (0–255)",
                0,
                255,
                (int(st.session_state["hsv_d_v_min"]), int(st.session_state["hsv_d_v_max"])),
            )
            st.session_state["hsv_d_v_min"], st.session_state["hsv_d_v_max"] = dv

    with col_lab:
        st.markdown("#### LAB Thresholds & K-Means")
        st.selectbox("a* Direction", options=["above", "below"], key="lab_a_dir")
        st.selectbox("b* Direction", options=["above", "below"], key="lab_b_dir")
        st.select_slider("Spot Noise Cleanup Kernel", options=[1, 3, 5, 7], key="lesion_morph_k")
        st.slider("Otsu Uniform-Leaf Guard (Std Dev)", 0.0, 15.0, step=0.5, key="otsu_min_std")
        st.slider("Minimum Yellow b* Value", 128, 210, key="min_chlorosis_b")
        st.slider("K-Means Clusters (k)", 2, 6, key="kmeans_k")
        st.selectbox(
            "K-Means Channels",
            options=["ab", "lab"],
            format_func=lambda f: "a* + b* (ignores brightness)" if f == "ab" else "L* + a* + b*",
            key="kmeans_features",
        )


# =============================================================================
# TAB 4: EVALUATION
# =============================================================================


def render_evaluation_tab() -> None:
    """Tab 4: Ground-Truth Segmentation Evaluation & Method Benchmark."""
    st.markdown('<h2 class="clean-h2">Accuracy Evaluation</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="clean-lead">Compare detected spot masks against manually traced ground-truth masks using IoU, Dice, Precision, and Recall.</p>',
        unsafe_allow_html=True,
    )

    eval_mode = st.radio(
        "Evaluation Workflow",
        options=[
            "Upload Predicted & Ground-Truth Masks",
            "Run Method Comparison on Leaf Images + Ground Truth",
        ],
        horizontal=True,
    )

    if eval_mode == "Upload Predicted & Ground-Truth Masks":
        c_pred, c_gt = st.columns(2, gap="large")
        with c_pred:
            pred_files = st.file_uploader(
                "Upload Predicted Binary Masks",
                type=["png", "jpg", "jpeg", "bmp"],
                accept_multiple_files=True,
                key="eval_pred_files",
            )
        with c_gt:
            gt_files = st.file_uploader(
                "Upload Ground-Truth Binary Masks",
                type=["png", "jpg", "jpeg", "bmp"],
                accept_multiple_files=True,
                key="eval_gt_files",
            )

        resize_gt = st.checkbox(
            "Resize ground-truth masks to match predicted mask dimensions",
            value=True,
        )

        if st.button("Compute Evaluation Metrics", type="primary"):
            if not pred_files or not gt_files:
                st.warning("Upload both predicted masks and ground-truth masks first.")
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
                st.warning("No matching ground-truth file for: " + ", ".join(batch_eval.missing_ground_truth))
            if batch_eval.missing_predictions:
                st.warning("No matching predicted file for: " + ", ".join(batch_eval.missing_predictions))
            for err in batch_eval.errors:
                st.error(err)

            if batch_eval.per_image_metrics:
                summary = batch_eval.summary_stats
                s1, s2, s3, s4 = st.columns(4, gap="medium")
                s1.metric("Mean IoU", f"{summary['IoU']['mean']:.4f}")
                s2.metric("Mean Dice", f"{summary['Dice']['mean']:.4f}")
                s3.metric("Mean Precision", f"{summary['Precision']['mean']:.4f}")
                s4.metric("Mean Recall", f"{summary['Recall']['mean']:.4f}")

                st.write("")
                df_full = batch_eval.to_dataframe(include_confusion_counts=True)
                st.dataframe(df_full, width="stretch", hide_index=True)

                df_csv = batch_eval.to_dataframe(include_confusion_counts=False)
                export_evaluation_csv(
                    batch_eval,
                    output_path=Path("outputs/evaluation/streamlit_evaluation_results.csv"),
                )
                st.download_button(
                    "Download Evaluation CSV",
                    data=df_csv.to_csv(index=False).encode("utf-8"),
                    file_name="evaluation_results.csv",
                    mime="text/csv",
                )
            else:
                st.error("No matching filename pairs found.")

    else:
        use_local_samples = st.checkbox(
            "Use local test samples in data/sample_images/ & data/ground_truth_masks/",
            value=True,
        )

        img_uploads = []
        gt_uploads = []
        if not use_local_samples:
            uc1, uc2 = st.columns(2, gap="large")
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
                    st.error("Local sample folders were not found.")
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
                st.warning("No matching image and ground-truth pairs found.")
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

                    if (
                        method == base_cfg.lesion.method
                        and res.preprocessing is not None
                        and res.leaf_segmentation is not None
                        and res.quantification is not None
                    ):
                        rgb_m = segment_lesions_rgb_experimental(
                            res.preprocessing.enhanced_bgr, res.leaf_segmentation.leaf_mask
                        )
                        hsv_m = segment_lesions_hsv_experimental(
                            res.preprocessing.enhanced_bgr, res.leaf_segmentation.leaf_mask
                        )
                        for space_lbl, pred_m in [
                            ("RGB", rgb_m),
                            ("HSV", hsv_m),
                            ("CIE_LAB", res.lesion_segmentation.final_lesion_mask),
                        ]:
                            sm = evaluate_segmentation_masks(
                                pred_m, gt_mask, image_name=name, resize_gt_to_pred=True
                            )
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

                        gt_sev = compute_ground_truth_severity(
                            res.leaf_segmentation.leaf_mask, gt_mask, resize_gt_to_leaf=True
                        )
                        pred_sev = res.quantification.severity_percentage
                        sev_rows.append(
                            {
                                "Image": name,
                                "Predicted Severity (%)": round(pred_sev, 2),
                                "Ground-Truth Severity (%)": round(gt_sev, 2),
                                "Absolute Error (%)": round(compute_severity_error(pred_sev, gt_sev), 2),
                            }
                        )

            st.markdown("#### Fixed vs. Otsu vs. K-Means")
            df_methods = pd.DataFrame(method_rows)
            st.dataframe(df_methods, width="stretch", hide_index=True)
            if not df_methods.empty:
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

            st.markdown("#### RGB vs. HSV vs. CIE LAB")
            df_spaces = pd.DataFrame(space_rows)
            if not df_spaces.empty:
                st.dataframe(
                    df_spaces.groupby("Color Space")[["IoU", "Dice", "Precision", "Recall"]].mean().round(4),
                    width="stretch",
                )

            st.markdown("#### Severity Error")
            df_sev = pd.DataFrame(sev_rows)
            if not df_sev.empty:
                st.dataframe(df_sev, width="stretch", hide_index=True)
                mae = float(df_sev["Absolute Error (%)"].mean())
                st.metric("Mean Absolute Error (MAE)", f"{mae:.2f}%")


# =============================================================================
# TAB 5: ABOUT THE PROJECT
# =============================================================================


def render_about_tab() -> None:
    """Tab 5: Concise, readable explanation of how the analyzer works."""
    st.markdown('<h2 class="clean-h2">How It Works</h2>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            """
            1. **Standardize & Clean**: Resizes the photo to `512 × 512`, smooths camera grain (`5 × 5` Gaussian blur), and balances shadows (`CLAHE` on the LAB lightness channel).
            2. **Isolate One Leaf**: Separates the main leaf from background dirt, hands, or surrounding leaves using HSV color bounds, morphological cleanup, and OpenCV **GrabCut**.
            3. **Detect Spots (Ignore Shadows)**: Finds yellow and brown spots in CIE LAB (`a*`, `b*`) using Otsu, Fixed cutoffs, or K-Means (`k = 3`), while rejecting dark green leaf shadows via HSV Hue.
            4. **Measure Severity**: Divides diseased pixels by total isolated leaf pixels and counts separate spots.
            """
        )
        st.table(
            pd.DataFrame(
                [
                    {"Grade": "Healthy", "Affected Area": "Under 2%"},
                    {"Grade": "Mild", "Affected Area": "2% to under 15%"},
                    {"Grade": "Moderate", "Affected Area": "15% to 40%"},
                    {"Grade": "Severe", "Affected Area": "Over 40%"},
                ]
            )
        )

    with col_b:
        st.markdown("#### Formulas")
        st.latex(r"\text{Severity (\%)} = \frac{\text{Lesion Pixels}}{\text{Total Leaf Pixels}} \times 100")
        st.latex(r"\text{IoU} = \frac{TP}{TP + FP + FN}, \qquad \text{Dice} = \frac{2TP}{2TP + FP + FN}")
        st.markdown("#### Scope Note")
        st.write(
            "This tool measures visible discoloration on a leaf using classical Digital Image Processing. "
            "Areas are measured in pixels rather than physical square centimeters, and it does not "
            "diagnose specific biological pathogens."
        )


# =============================================================================
# MAIN APPLICATION ENTRY POINT
# =============================================================================


def main() -> None:
    """Render the complete Plant Leaf Disease Analyzer application."""
    init_session_state()
    inject_styles()
    render_sidebar_controls()

    st.markdown(
        """
        <div class="leaf-hero">
          <h1>Plant Leaf Disease Analyzer</h1>
          <p>Isolate a single leaf, detect discolored spots without shadow false alarms, and measure affected leaf area.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_home, tab_batch, tab_settings, tab_eval, tab_about = st.tabs(
        [
            "Analyze Leaf",
            "Batch Processing",
            "Advanced Settings",
            "Evaluation",
            "How It Works",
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
