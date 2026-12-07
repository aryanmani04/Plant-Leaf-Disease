# Plant Leaf Disease Spot Segmentation & Severity Estimation Using Classical Digital Image Processing

A complete, modular, deterministic Python and Streamlit application that segments visible plant leaf disease lesions (chlorosis and necrosis) at the pixel level and estimates disease severity using **classical Digital Image Processing (DIP)**—without deep learning, neural networks, or external AI APIs.

> **Important Scope Disclaimer:** This system performs *visual lesion segmentation and severity estimation* based on color and spatial image properties. It identifies visually discolored (yellow/brown/dark) regions on a leaf, and does **not** biologically diagnose specific pathogens.

---

## 1. Key Features

- **5-Stage Modular Classical DIP Pipeline**:
  1. Image validation, `512 × 512` standardization, `5 × 5` Gaussian smoothing, and LAB **L-channel-only CLAHE**.
  2. Complete leaf foreground extraction in **HSV color space** (capturing healthy green *and* yellow/brown diseased leaf borders), refined with `7 × 7` elliptical morphological closing, opening, and largest external contour extraction.
  3. Diseased lesion segmentation in **CIE LAB color space** (`a*` and `b*` channels) with three selectable methods:
     - **Fixed Thresholding** (manual `a*` and `b*` thresholds)
     - **Otsu Thresholding** (automatic intra-leaf histogram thresholding)
     - **K-Means Clustering** (`k = 3`, fixed random seed, `a*b*` or `L*a*b*` features, automatic heuristic + manual cluster override)
  4. Pixel-level quantification: Total Leaf Area (px), Lesion Area (px), Severity Percentage (%), Connected Component Spot Count, Average/Largest Spot Size, and exact Severity Grading (`Healthy`, `Mild`, `Moderate`, `Severe`).
  5. Color-accurate visual outputs: all 5 pipeline stages, leaf validation overlay, alpha-blended red lesion overlay (`cv2.addWeighted`), red lesion contours (`cv2.findContours`), and optional numbered spot bounding boxes.
- **Interactive Streamlit Dashboard (`Plant Disease Analyzer`)**:
  - Single-image upload & analysis with interactive HSV, LAB, CLAHE, morphology, and K-Means controls.
  - Side-by-side comparison of Fixed vs. Otsu vs. K-Means on the same image.
  - Multi-image and `.zip` folder **Batch Processing** with failure isolation, summary table, CSV export, and ZIP overlay download.
  - **Evaluation Interface** computing IoU, Dice, Precision, Recall, TP/FP/FN, Mean/Median/Std summary, and CSV export.
  - Downloadable per-image **CSV**, **JSON**, **HTML** reports, plus processed overlay and binary lesion mask PNGs.
- **Reproducible Academic Experiments (`src/experiments.py`)**:
  - Experiment 1: Color-Space Comparison (RGB vs. HSV vs. CIE LAB)
  - Experiment 2: Thresholding Comparison (Fixed vs. Otsu vs. K-Means)
  - Experiment 3: Robustness Testing on real-world smartphone photographs
  - Experiment 4: Severity Estimation Error & Mean Absolute Error (MAE)
- **Automated Unit & Integration Tests (`pytest`)** across all core modules.

---

## 2. Technology Stack (Classical DIP Only)

| Library | Role in Project |
|---|---|
| **Python 3.10+** | Core programming language with type hints and dataclasses |
| **OpenCV (`opencv-python`)** | Resizing, Gaussian blur, BGR/HSV/LAB color conversions, CLAHE, morphological closing/opening, contours, Otsu thresholding, bitwise masking, connected components, alpha blending |
| **NumPy** | Fast array operations, pixel counting, binary masking, statistics |
| **scikit-image** | Classical image-processing ecosystem support |
| **scikit-learn** | Classical **K-Means clustering** (`k=3`) only (no deep learning) |
| **Streamlit** | Interactive web dashboard for image analysis, tuning, batching, and evaluation |
| **Matplotlib** | Visualization and plotting support |
| **Pandas** | Tabular batch summaries, evaluation statistics, and CSV export |
| **Pillow** | Fallback image decoding and format handling |
| **pytest** | Automated unit and end-to-end pipeline verification |

*Strictly zero deep learning frameworks (no TensorFlow, PyTorch, YOLO, CNNs, U-Net, or cloud AI APIs).*

---

## 3. Project Structure & Module Responsibilities

```text
leaf-disease-dip/
├── app.py                        # Streamlit graphical interface (UI only; calls src/pipeline.py)
├── src/
│   ├── __init__.py               # Package exports
│   ├── config.py                 # Validated dataclasses for all adjustable DIP parameters
│   ├── preprocessing.py          # Validation, 512x512 resize, Gaussian blur, LAB L-channel CLAHE
│   ├── segmentation.py           # HSV leaf extraction + LAB Fixed/Otsu/K-Means lesion segmentation
│   ├── quantification.py         # Pixel areas, severity %, connected-component spot counting, grading
│   ├── visualization.py          # 5 stage images, leaf overlay, alpha-blended lesion contours & boxes
│   ├── evaluation.py             # IoU, Dice, Precision, Recall, batch stem pairing, CSV export
│   ├── pipeline.py               # Central UI-independent coordinator: process_image(image, config)
│   ├── dataset_utils.py          # PlantVillage subset organizer, LabelMe JSON->PNG converter
│   ├── experiments.py            # Reproducible Experiments 1–4 CLI & Python API
│   └── utils.py                  # Safe image I/O, BGR<->RGB, mask normalization, JSON/HTML/ZIP helpers
├── data/
│   ├── sample_images/            # Ready-to-test sample images (clearly labeled synthetic fixtures)
│   ├── ground_truth_masks/       # Matching binary ground-truth masks (white=lesion, black=other)
│   ├── raw/PlantVillage/         # User-downloaded PlantVillage raw dataset (optional)
│   ├── processed/                # Organized 4-class PlantVillage subset
│   └── README.md                 # Dataset acquisition & manual annotation guide
├── outputs/
│   ├── processed_images/         # Saved output overlays
│   ├── reports/                  # Generated analysis reports
│   └── evaluation/               # Saved evaluation & experiment CSVs
├── tests/
│   ├── test_preprocessing.py
│   ├── test_segmentation.py
│   ├── test_quantification.py
│   ├── test_evaluation.py
│   └── test_pipeline.py
├── requirements.txt
├── README.md
└── VIVA_PREPARATION.md           # Student study guide for university viva defense
```

### Pipeline Architecture Diagram

```text
  Input Image (JPG/PNG)
          │
          ▼
 [1. preprocessing.py]  Validate -> Resize (512x512) -> Gaussian Blur (5x5) -> LAB -> L-Channel CLAHE -> BGR
          │
          ▼
 [2. segmentation.py]   BGR -> HSV -> Threshold (Green + Discolored) -> Close (7x7) -> Open (7x7) -> Largest Contour
          │                                                                                               │
          │                                                                                           leaf_mask
          ▼                                                                                               │
 [3. segmentation.py]   BGR -> LAB (a*, b*) -> Fixed / Otsu / K-Means (k=3) -> Combine -> Open (3x3) -> AND leaf_mask
          │                                                                                               │
          │                                                                                         lesion_mask
          ▼                                                                                               │
 [4. quantification.py] Count Leaf & Lesion Pixels -> Severity (%) -> Connected Components -> Severity Grade
          │
          ▼
 [5. visualization.py]  5-Stage Bundle + Leaf Validation Overlay + Alpha-Blended Red Contours -> Streamlit / Reports
```

---

## 4. Installation Instructions

### 1. Create a Virtual Environment

```bash
python -m venv venv
```

### 2. Activate the Virtual Environment

**Windows (PowerShell or Command Prompt):**
```powershell
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Running the Application, Tests, and Experiments

### Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

### Run Automated Tests (`pytest`)

```bash
pytest -v
```

### Run Academic Experiments (CLI)

```bash
# Run Experiments 1 (Color Spaces), 2 (Thresholding), and 4 (Severity MAE) on data/sample_images
python -m src.experiments --experiment all

# Run Experiment 3 (Robustness) on your own folder of >=10 real-world phone photos
python -m src.experiments --experiment exp3 --real-world-dir path/to/phone_photos
```

---

## 6. Classical DIP Methodology Explained

1. **Image Resizing (`512 × 512`)**: Ensures consistent spatial scale so fixed morphological kernels (`7×7`, `3×3`) and minimum spot pixel areas behave uniformly across photos from different cameras. *(Note: resizing non-square photos directly to 512×512 introduces mild aspect-ratio distortion.)*
2. **Gaussian Filtering (`5 × 5`)**: Weighted spatial smoothing that suppresses high-frequency sensor noise and fine leaf texture variations so thresholding is cleaner and more stable.
3. **CIE LAB Color Space**: Separates brightness (`L*`) from chromaticity (`a*` green–red axis and `b*` blue–yellow axis). OpenCV stores `a*` and `b*` as unsigned 8-bit values shifted by `+128` (`0..255`), so `128` is neutral, `< 128` in `a*` is green, `> 128` in `a*` is red/brown, and higher `b*` values shift toward yellow.
4. **CLAHE on `L*` Channel Only (`clipLimit=2.0`, `tileGrid=8×8`)**: Balances uneven shadows and lighting locally without altering `a*` or `b*`, preserving true leaf and lesion colors.
5. **HSV Leaf Foreground Extraction**: HSV separates color hue from lighting intensity. Combining a primary green/yellow-green range with an optional brown/reddish necrotic range prevents diseased leaf borders from being cut off.
6. **Morphological Closing (`7×7`) & Opening (`7×7`)**: Closing (dilation → erosion) fills tiny holes inside the leaf mask; opening (erosion → dilation) removes stray background speckles.
7. **Largest External Contour**: Extracts the main leaf object and fills its interior completely (`cv2.FILLED`) so dark necrotic spots inside the leaf still count toward total leaf area.
8. **Otsu Thresholding (`cv2.THRESH_BINARY + cv2.THRESH_OTSU`)**: Automatically finds the threshold minimizing intra-class variance strictly across leaf pixels inside `leaf_mask`.
9. **K-Means Clustering (`k = 3`, `random_state = 42`)**: Groups leaf pixels by `[a*, b*]` (or `[L*, a*, b*]`) into 3 clusters sorted from greenest to most red/brown, using a documented heuristic with optional manual cluster override.
10. **Lesion Refinement (`3×3` Opening + Min Area + Bitwise AND)**: Removes isolated pinpoint noise and mathematically guarantees zero lesion pixels exist outside `leaf_mask`.
11. **Connected Component Analysis (`cv2.connectedComponentsWithStats`)**: Labels each contiguous 8-connected white region to count individual spots and measure bounding boxes, centroids, average size, and largest spot size.

---

## 7. Mathematical Formulas

- **Total Leaf Area (pixels)**:
  $$\text{Total Leaf Area} = \sum_{(x,y)} \mathbb{I}(\text{leaf\_mask}(x,y) > 0)$$
- **Lesion Area (pixels)**:
  $$\text{Lesion Area} = \sum_{(x,y)} \mathbb{I}(\text{lesion\_mask}(x,y) > 0 \land \text{leaf\_mask}(x,y) > 0)$$
- **Estimated Disease Severity (%)**:
  $$\text{Severity (\%)} = \frac{\text{Lesion Area}}{\text{Total Leaf Area}} \times 100$$
- **Project-Defined Severity Grades**:
  - **Healthy**: `< 2.0%`
  - **Mild**: `2.0% <= Severity < 15.0%`
  - **Moderate**: `15.0% <= Severity <= 40.0%`
  - **Severe**: `> 40.0%`
- **Segmentation Accuracy Metrics** (where $P$ = predicted lesion pixels, $G$ = ground-truth lesion pixels, $TP = |P \cap G|$, $FP = |P \setminus G|$, $FN = |G \setminus P|$):
  $$\text{IoU} = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}$$
  $$\text{Dice} = \frac{2|P \cap G|}{|P| + |G|} = \frac{2TP}{2TP + FP + FN}$$
  $$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$
- **Empty-Mask Convention**: If both $P$ and $G$ are empty (healthy leaf correctly predicted with 0 lesions), all four metrics equal `1.0`. If exactly one is empty, all four metrics equal `0.0` (never `NaN` or `Inf`).
- **Severity Estimation Error (Experiment 4)**:
  $$\text{Absolute Error} = \left|\text{Predicted Severity} - \text{Ground Truth Severity}\right|$$

---

## 8. Dataset Acquisition & Ground-Truth Workflow

See [data/README.md](data/README.md) for complete step-by-step instructions covering:
- Downloading **PlantVillage** from GitHub (`spMohanty/PlantVillage-Dataset`) or Kaggle (`emmarex/plantdisease`).
- Organizing the 4 target classes (`Potato Early Blight`, `Tomato Bacterial Spot`, `Apple Black Rot`, `Healthy Tomato`) via `python -m src.dataset_utils prepare-plantvillage`.
- Manually annotating binary lesion masks with **LabelMe** or **CVAT** and converting LabelMe JSON files via `python -m src.dataset_utils labelme-to-mask`.

---

## 9. Known Limitations

1. **Lighting & Specular Glare**: Harsh direct sunlight or glossy leaf reflections can mimic pale chlorosis even after L-channel CLAHE.
2. **Cluttered Backgrounds**: Green grass, soil, or overlapping leaves in the background may connect to the target leaf in HSV space, requiring manual HSV tuning or a plain background.
3. **Natural Leaf Discoloration**: Aging (senescence), nutrient deficiency, insect damage, or dust spots can resemble fungal/bacterial lesions visually.
4. **Healthy-vs.-Lesion Color Overlap**: Very early or pale lesions close to healthy green can be missed by classical color thresholds; pure Otsu on a completely uniform healthy leaf can over-split subtle shading variations (use Fixed thresholds or K-Means auto-check for healthy leaves).
5. **Touching & Split Lesions**: Connected-component counting merges touching spots into one count and may split an irregular lesion crossed by a healthy leaf vein into multiple counts.
6. **Lab vs. Field Gap**: PlantVillage images are captured on uniform neutral backgrounds; real-world smartphone photos generally require wider HSV/LAB tuning.
7. **Pixel Area vs. Physical Area**: Without a physical reference ruler in the frame, areas are measured strictly in pixels (not $\text{cm}^2$).

---

## 10. Troubleshooting

- **PowerShell blocks `venv\Scripts\activate`**: Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once in PowerShell, or invoke `.\venv\Scripts\streamlit.exe run app.py` directly.
- **`No leaf foreground was detected` warning**: Open the **Leaf Extraction Validation** expander inside the dashboard, inspect the *Raw HSV Mask*, and widen the Hue/Saturation/Value sliders in the sidebar.
- **Colors look swapped (blue leaves)**: Always display OpenCV BGR arrays through `src.visualization.to_rgb()` before passing them to Streamlit or Matplotlib.
- **Dimension mismatch in Evaluation**: Enable *"Resize ground-truth masks to match predicted mask dimensions"* when evaluating original-resolution masks against `512 × 512` pipeline predictions.
