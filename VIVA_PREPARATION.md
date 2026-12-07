# Viva Preparation & Digital Image Processing Study Guide

This guide is written specifically for a **BS Computer Science** student defending the project:
**Plant Leaf Disease Spot Segmentation & Severity Estimation Using Classical Digital Image Processing**.

Every concept is explained from first principles in simple language, with small numerical examples and direct references to the actual source files and functions in this repository.

---

## Section A: Project Overview

### 1. What problem does this project solve?
When farmers or agricultural researchers inspect a sick plant leaf by eye, estimating how badly it is infected is **subjective** (two people might guess 10% vs. 25%) and **slow**. This project provides an objective, repeatable computer program that takes a leaf photograph, finds every pixel that looks visually diseased (yellow or brown/dark spots), counts individual spots, and calculates the exact **infection percentage** and **severity category**.

### 2. What is image segmentation?
**Image segmentation** means dividing an image into meaningful pixel-level regions. Instead of outputting a single text label for the whole photo, segmentation produces a **binary mask** (a black-and-white image of the same size) that tells us *which exact pixels* belong to the leaf and *which exact pixels* belong to diseased spots.

### 3. How is this different from image classification?
| Aspect | Image Classification | Image Segmentation & Severity Estimation (This Project) |
|---|---|---|
| **Output** | One label per image (e.g., `"Potato Early Blight"`) | Pixel-level binary masks (`leaf_mask`, `lesion_mask`) + numeric severity % + spot count |
| **Tells you WHERE spots are?** | No | Yes (exact pixel coordinates & red boundary contours) |
| **Tells you HOW SEVERE the infection is?** | No | Yes (`Lesion Pixels / Leaf Pixels × 100`) |
| **Requires biological pathogen diagnosis?** | Claims disease species | No—focuses strictly on *visually discolored lesion area* |

### 4. What is disease severity estimation?
Disease severity is the **percentage of the total visible leaf area covered by diseased lesions**:
$$\text{Severity (\%)} = \frac{\text{Lesion Pixels}}{\text{Total Leaf Pixels}} \times 100$$
Because both numerator and denominator are in pixels, the units cancel out, giving a scale-independent percentage even without a ruler in the photo.

### 5. Why use classical Digital Image Processing instead of Deep Learning?
1. **Interpretability (White-Box)**: Every single step—Gaussian blur, CLAHE, HSV bounds, LAB channels, Otsu threshold, morphology—has a clear mathematical meaning that we can inspect and explain. Deep neural networks act like "black boxes".
2. **No massive labeled training dataset needed**: Training a U-Net requires thousands of pixel-annotated leaf masks and a GPU. Classical DIP works immediately on a CPU with zero training.
3. **Deterministic & Lightweight**: Given the same image and parameters, our pipeline always produces the exact same output in milliseconds on any standard laptop.
4. **Academic DIP Objective**: This course evaluates mastery of color spaces, spatial filtering, histogram enhancement, thresholding, mathematical morphology, contours, and connected components.

---

## Section B: System Architecture

### Why is the project modular?
Instead of writing one giant 1,500-line script inside `app.py`, the system is split into small, focused Python files inside `src/`. Benefits:
- **Separation of Concerns**: The Streamlit UI (`app.py`) never performs math or OpenCV calls directly—it only collects slider values, calls `process_image()`, and renders outputs.
- **Independent Testing**: We can test `quantify_disease()` or `evaluate_segmentation_masks()` with `pytest` in milliseconds without launching a browser.
- **Easy Debugging**: If leaf extraction misses a brown edge, you immediately know to look in `src/segmentation.py` (`extract_leaf_mask`), not anywhere else.

### What each file does
- `app.py`: Interactive Streamlit dashboard (5 tabs: Home/Image Analysis, Batch Processing, Segmentation Settings, Evaluation, About).
- `src/config.py`: Holds all adjustable settings in clean dataclasses (`PreprocessingConfig`, `HSVLeafConfig`, `LesionSegmentationConfig`, `QuantificationConfig`, `VisualizationConfig`, `PipelineConfig`) with `.validate()` checks.
- `src/preprocessing.py`: Validates input images, resizes to `512 × 512`, applies `5 × 5` Gaussian blur, converts to LAB, and runs CLAHE on the `L` channel only.
- `src/segmentation.py`: Extracts `leaf_mask` in HSV (threshold + `7×7` closing + `7×7` opening + largest contour) and extracts `lesion_mask` in CIE LAB (Fixed / Otsu / K-Means + `3×3` opening + min-area filter + bitwise AND with `leaf_mask`).
- `src/quantification.py`: Counts leaf & lesion pixels, calculates severity %, runs connected-component spot counting, and assigns the severity grade.
- `src/visualization.py`: Generates all 5 visual stages, the leaf validation overlay, alpha-blended red lesion overlays with contours, and optional spot bounding boxes.
- `src/evaluation.py`: Computes IoU, Dice, Precision, Recall, TP/FP/FN, batch stem matching, severity MAE, and CSV export.
- `src/pipeline.py`: Central coordinator (`process_image`) connecting preprocessing → leaf segmentation → lesion segmentation → quantification → visualization.
- `src/dataset_utils.py`: Organizes downloaded PlantVillage classes, converts LabelMe JSON polygons to binary masks, and generates clearly labeled synthetic test fixtures.
- `src/experiments.py`: Reproducible scripts for Experiments 1–4 (Color spaces, Thresholding methods, Robustness, Severity MAE).
- `src/utils.py`: Safe Windows image loading/saving, BGR↔RGB conversion, binary mask normalization, JSON/HTML/ZIP export helpers.

---

## Section C: Image Processing Concepts (From Absolute Basics)

1. **Digital Image Representation**: A digital image is a 2D (grayscale) or 3D (color) grid of numbers stored as a NumPy array of shape `(Height, Width, Channels)`. For standard 8-bit images (`uint8`), every number is an integer from `0` (darkest) to `255` (brightest).
2. **Pixels and Dimensions**: A **pixel** ("picture element") is one tiny square in the grid. A `512 × 512` color image has $512 \times 512 = 262,144$ pixels, and each pixel has 3 numbers (channels).
3. **RGB vs. BGR**: Standard software (Streamlit, Pillow, Matplotlib) stores color channels in **Red, Green, Blue (RGB)** order. **OpenCV** historically stores them backwards as **Blue, Green, Red (BGR)**. Forgetting to convert BGR→RGB before displaying makes red disease overlays look blue! That is why we always call `bgr_to_rgb()` / `to_rgb()` right before display.
4. **HSV Color Space**: Stands for **Hue** (what color it is: red, yellow, green, blue; OpenCV range `0–179`), **Saturation** (how vivid vs. washed-out gray; `0–255`), and **Value** (how bright vs. dark; `0–255`). Useful for leaf extraction because green/yellow/brown leaves have higher saturation than neutral gray/white/black backgrounds.
5. **CIE LAB Color Space**: Designed to approximate human color vision by separating brightness from color:
   - `L*`: Lightness (`0` = black, `255` = white in OpenCV).
   - `a*`: Green-to-Red axis. In mathematical CIE LAB it runs from `-128` to `+127`, so **OpenCV adds `+128`** to fit it into unsigned 8-bit `[0, 255]`. Thus `128` is neutral, `< 128` is green (healthy leaf), and `> 128` shifts toward red/brown (necrosis).
   - `b*`: Blue-to-Yellow axis (also shifted by `+128` in OpenCV). Higher values (`> 128`) shift strongly toward yellow (chlorosis).
6. **Gaussian Filtering**: Smooths an image by replacing each pixel with a weighted average of its `5 × 5` neighborhood, where center pixels get the highest weight (bell-shaped Gaussian curve). It removes camera sensor speckle noise without creating harsh block artifacts.
7. **Histogram Equalization**: Spreads out pixel intensity values across the full `[0, 255]` range to increase contrast. However, global histogram equalization can over-brighten already bright regions and amplify background noise.
8. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Improves on global equalization in two ways:
   - *Adaptive*: splits the image into small tiles (`8 × 8` grid) and equalizes local contrast in each tile so shadowed parts of a leaf brighten without blowing out sunlit parts.
   - *Contrast Limited*: clips histogram peaks (`clipLimit = 2.0`) so noise is not over-amplified.
9. **Thresholding**: Converts a single-channel grayscale image into a binary (`0` or `255`) mask by comparing every pixel against a cutoff value `T` (e.g., if `pixel > T` → `255`, else `0`).
10. **Otsu's Method**: Automatically chooses the optimal threshold `T` from the image histogram by searching all possible thresholds `0..255` and picking the one that minimizes **within-class variance** (equivalently maximizes separation between two intensity groups, such as healthy leaf vs. diseased spots).
11. **K-Means Clustering**: An unsupervised classical clustering algorithm that groups pixels into `k` clusters (here `k = 3`) by iteratively assigning each pixel to its nearest cluster center (centroid) in color space (`a*b*` or `L*a*b*`) and updating those centers until convergence.
12. **Binary Masks**: Single-channel `uint8` images containing ONLY `0` (black = background/absent) and `255` (white = foreground/present).
13. **Morphological Operations**: Shape-based operations that slide a small template called a **structuring element** (in our code, an elliptical kernel created via `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))`) over a binary mask to clean up its shape.
14. **Erosion and Dilation**:
    - **Erosion** shrinks white foreground regions (a pixel stays white only if the entire kernel fits inside white). Removes thin noise specks.
    - **Dilation** grows white foreground regions (a pixel becomes white if *any* pixel under the kernel is white). Bridges small gaps and holes.
15. **Opening and Closing**:
    - **Opening** = Erosion followed by Dilation. Removes small isolated white noise dots while keeping large objects roughly their original size.
    - **Closing** = Dilation followed by Erosion. Fills small dark holes inside a white object without inflating the outer boundary.
16. **Contours**: Curves joining continuous boundary points of a white object in a binary mask. Using `cv2.findContours(..., cv2.RETR_EXTERNAL, ...)` finds the outermost boundary of each foreground blob.
17. **Connected Components**: Groups touching white pixels (using 8-connectivity: horizontal, vertical, and diagonal neighbors) into numbered objects (`1, 2, 3, ...`) and returns each object's area, bounding box, and centroid.
18. **Bitwise Operations**: Pixel-by-pixel boolean logic on binary masks:
    - `cv2.bitwise_or(A, B)`: white if white in `A` **OR** `B` (used to combine `a*` and `b*` lesion masks).
    - `cv2.bitwise_and(A, B)`: white only if white in **BOTH** `A` and `B` (used to restrict `lesion_mask` strictly inside `leaf_mask`).
19. **Alpha Blending**: Smoothly blends two images using weights $\alpha$ and $(1 - \alpha)$:
    $$\text{Output} = \alpha \cdot \text{Overlay} + (1 - \alpha) \cdot \text{Original}$$
    With $\alpha = 0.40$, red highlights make lesions clearly visible while keeping the natural leaf texture underneath readable.

---

## Section D: Mathematical Concepts (With Small Numerical Examples)

### 1. Leaf Area, Lesion Area, and Severity Percentage
Suppose after segmentation on a `512 × 512` image:
- `leaf_mask` has **100,000** white pixels.
- `lesion_mask` (inside `leaf_mask`) has **12,500** white pixels.

Then:
$$\text{Severity (\%)} = \frac{12,500}{100,000} \times 100 = 12.5\%$$
Using our exact grading table (`< 2%` Healthy, `2% <= s < 15%` Mild, `15% <= s <= 40%` Moderate, `> 40%` Severe), **12.5% = Mild**.

### 2. Segmentation Evaluation Metrics (IoU, Dice, Precision, Recall)
Suppose a ground-truth mask has **100** lesion pixels, and our algorithm predicts **75** lesion pixels, of which **50** overlap with the ground truth:
- **True Positives (`TP`)** = `50` (correctly predicted lesion pixels)
- **False Positives (`FP`)** = `75 - 50 = 25` (healthy pixels wrongly marked as lesion)
- **False Negatives (`FN`)** = `100 - 50 = 50` (actual lesion pixels that were missed)

Now compute all four metrics:
- **IoU (Intersection over Union)**:
  $$\text{IoU} = \frac{TP}{TP + FP + FN} = \frac{50}{50 + 25 + 50} = \frac{50}{125} = 0.4000$$
- **Dice Coefficient (F1 Score)**:
  $$\text{Dice} = \frac{2 \times TP}{2 \times TP + FP + FN} = \frac{100}{100 + 25 + 50} = \frac{100}{175} \approx 0.5714$$
- **Precision** (*"Of all pixels we predicted as diseased, how many were truly diseased?"*):
  $$\text{Precision} = \frac{TP}{TP + FP} = \frac{50}{50 + 25} = \frac{50}{75} \approx 0.6667$$
- **Recall** (*"Of all truly diseased pixels, how many did we successfully catch?"*):
  $$\text{Recall} = \frac{TP}{TP + FN} = \frac{50}{50 + 50} = \frac{50}{100} = 0.5000$$

*(Notice that Dice is always slightly higher than or equal to IoU because it weights overlapping `TP` pixels twice.)*

### 3. Severity Absolute Error vs. Segmentation Accuracy
Suppose ground-truth severity is `15.0%` and predicted severity is `13.5%`:
$$\text{Absolute Error} = |13.5 - 15.0| = 1.5\%$$
**Important distinction for viva:** A model could accidentally have low Severity Error if false positives in one region happen to equal false negatives in another region! That is why we evaluate **both** pixel-level overlap (`IoU`, `Dice`) **and** area-level severity error (`Absolute Error` / `MAE`).

---

## Section E: Frequently Asked Viva Questions & Answers

**Q1: Why do we resize every image to `512 × 512`?**
Standardizing resolution ensures that fixed pixel-based parameters—like our `5×5` Gaussian blur, `7×7` leaf morphology kernel, `3×3` lesion opening kernel, and `20 px` minimum spot size—have consistent physical effect whether the input came from a 256px PlantVillage image or a 4000px phone camera. *(Trade-off: non-square photos experience mild aspect-ratio distortion.)*

**Q2: Why use Gaussian Blur before segmentation?**
Raw photographs contain sensor noise and tiny leaf-surface micro-reflections. A `5×5` Gaussian blur smooths those tiny variations so thresholding produces solid spot regions instead of scattered salt-and-pepper noise pixels.

**Q3: Why apply CLAHE ONLY to the `L` channel in LAB, and not to RGB or all three LAB channels?**
In CIE LAB, `L` controls brightness while `a*` and `b*` hold pure color. If we equalized RGB or `a*`/`b*`, healthy green colors could shift toward yellow or brown, causing huge false positives. Equalizing `L` alone fixes uneven shadows while keeping colors true.

**Q4: Why use HSV for leaf extraction instead of RGB?**
In RGB, shadow vs. sunlight changes all three values (`R`, `G`, `B`) together. HSV isolates color (`Hue`) and color richness (`Saturation`) from brightness (`Value`), making it much easier to separate colorful vegetation (green, yellow, and brown) from dull neutral backgrounds.

**Q5: Why use CIE LAB for lesion segmentation?**
CIE LAB separates green vs. red/brown cleanly along `a*` and blue vs. yellow cleanly along `b*`. Healthy leaves sit strongly in the green side (`a* < 128`), necrotic brown spots rise in `a*`, and chlorotic yellow spots rise in `b*`—independently of brightness `L*`.

**Q6: What is the difference between `a*` and `b*`?**
`a*` measures the **green-to-red** opponent axis (great for brown/dark/reddish **necrosis**). `b*` measures the **blue-to-yellow** opponent axis (great for yellowing **chlorosis**). Combining them with `OR` catches both types of leaf damage.

**Q7: Why use Otsu thresholding, and why do we compute it inside `leaf_mask`?**
Otsu automatically calculates the best threshold from the pixel histogram without manual guessing. Computing Otsu *strictly over pixels inside `leaf_mask`* prevents dark or white backgrounds from dominating the histogram and skewing the threshold away from the healthy-vs.-lesion boundary. In addition, Otsu assumes a **bimodal** histogram (two distinct color groups: healthy vs. diseased). In `compute_otsu_channel_mask()`, we also check `std < min_std` (default `otsu_min_std = 6.5`): if a channel inside the leaf is nearly uniform (for example on a completely healthy leaf, or in the `b*` channel when a leaf has only dark brown spots and no yellow chlorosis), skipping Otsu prevents it from arbitrarily cutting a single uniform healthy peak in half.

**Q8: What does K-Means (`k = 3`) do, and how does it know which cluster is diseased?**
K-Means partitions leaf pixels into 3 color groups (roughly corresponding to healthy green, lighter/yellowish tissue, and brown/necrotic tissue) using a fixed random seed (`42`) for repeatability. K-Means itself is unsupervised and does NOT know biological meaning—so our code sorts clusters from lowest mean `a*` (greenest = healthy anchor) to highest mean `a*`, automatically flags clusters shifted strongly in `a*` or `b*`, and lets the user override manually in the UI.

**Q9: Why apply Morphological Closing first and Opening second for the leaf mask?**
For the leaf mask, **closing** (`7×7`) first fills small interior holes (like dark spots or glare inside the leaf) so the leaf becomes one continuous silhouette; **opening** (`7×7`) second removes tiny stray white specks in the background. For the lesion mask, **opening** (`3×3`) removes isolated pinpoint noise pixels.

**Q10: Why select the largest external contour and fill it?**
Background clutter sometimes produces small leftover blobs even after opening. Selecting the largest external contour isolates the main leaf, and filling its interior (`cv2.FILLED`) ensures dark dead holes in the middle of the leaf are still counted in `Total Leaf Area`.

**Q11: Why use connected components for spot counting?**
`cv2.connectedComponentsWithStats()` groups touching white lesion pixels into distinct numbered spots and gives each spot's exact pixel area, bounding box, and centroid. *(Limitation: two touching spots merge into one count; one spot cut by a green vein may split into two counts.)*

**Q12: Why is a ground-truth mask necessary if PlantVillage already has labels?**
PlantVillage labels only tell you the disease *name* of the whole image—they do not mark which exact pixels are diseased. To calculate pixel-level accuracy (`IoU`, `Dice`, `Precision`, `Recall`), we must compare our predicted binary mask against a human-annotated binary mask created in LabelMe or CVAT.

**Q13: What happens if no leaf is detected in an uploaded image?**
`extract_leaf_mask()` sets `leaf_detected = False` and returns an empty `leaf_mask` plus a clear warning. `quantify_disease()` explicitly checks `if total_leaf_area == 0` so it **never divides by zero**, returning `is_valid = False` and instructing the user to widen the HSV sliders.

**Q14: What are the main limitations of this project?**
Sensitivity to harsh lighting/glare and green cluttered backgrounds; inability to distinguish biological disease from mechanical/insect damage or natural aging visually; touching lesions merging in spot counts; and non-square aspect-ratio distortion when resizing to `512 × 512`.

---

## Section F: Code Walkthrough (Exact Implemented Functions)

Below are the most important functions in the actual repository and what their OpenCV/NumPy parameters mean:

1. **`src/preprocessing.py` → `preprocess_image(image, config)` & `apply_clahe_to_lab(image_lab, clip_limit=2.0, tile_grid_size=(8, 8))`**
   - `cv2.GaussianBlur(image_bgr, (5, 5), sigmaX=0)`: `5×5` smoothing window; `sigmaX=0` tells OpenCV to compute $\sigma$ automatically from the kernel size.
   - `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`: splits the `L` channel into an `8×8` tile grid and caps local contrast gain at `2.0`.
   - `cv2.split(image_lab)` / `cv2.merge([l_enhanced, a_channel, b_channel])`: ensures `a*` and `b*` remain byte-for-byte unchanged.

2. **`src/segmentation.py` → `extract_leaf_mask(enhanced_bgr, config)`**
   - `cv2.inRange(hsv_image, primary_lower, primary_upper)`: returns `255` wherever `H`, `S`, `V` simultaneously fall within `[lower, upper]` and `0` elsewhere.
   - `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))`: builds a curved `7×7` elliptical kernel.
   - `cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)` and `cv2.MORPH_OPEN`: fills holes then removes background specks.
   - `cv2.findContours(opened_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`: extracts only outer contours; `cv2.drawContours(..., thickness=cv2.FILLED)` fills the largest contour completely.

3. **`src/segmentation.py` → `compute_otsu_channel_mask(channel, leaf_mask, direction)` & `segment_lesions_kmeans(lab_image, leaf_mask, config)`**
   - Extracts `leaf_pixels = channel[leaf_mask > 0]` and passes `leaf_pixels.reshape(-1, 1)` to `cv2.threshold(..., 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)` so Otsu is unbiased by the background.
   - `refine_lesion_mask(...)` applies `3×3` morphological opening, `filter_small_components(...)` removes specks smaller than `min_lesion_area`, and `cv2.bitwise_and(filtered, leaf_mask)` guarantees zero lesion pixels outside the leaf.

4. **`src/quantification.py` → `quantify_disease(leaf_mask, lesion_mask, config)` & `analyze_lesion_components(lesion_mask, min_spot_area)`**
   - Uses `int(np.count_nonzero(...))` for fast exact pixel area counting.
   - Uses `cv2.connectedComponentsWithStats(binary, connectivity=8)` to measure spot areas (`stats[i, cv2.CC_STAT_AREA]`), bounding boxes (`CC_STAT_LEFT/TOP/WIDTH/HEIGHT`), and centroids while skipping background label `0`.
   - Calls `classify_severity(severity_percentage, cfg)` with exact boundary checks (`< 2.0`, `< 15.0`, `<= 40.0`, `> 40.0`).

5. **`src/visualization.py` → `create_lesion_overlay(original_bgr, lesion_mask, components, config)`**
   - Paints only lesion pixels red on a copy of the original image, blends using `cv2.addWeighted(tinted, alpha, original_bgr, 1.0 - alpha, 0.0)`, and traces boundaries using `cv2.findContours` + `cv2.drawContours` strictly from the final `lesion_mask`.

6. **`src/evaluation.py` → `evaluate_segmentation_masks(predicted_mask, ground_truth_mask, ...)` & `evaluate_mask_batch(...)`**
   - Validates dimensions and blocks accidental color RGB images, computes exact boolean intersections (`TP`, `FP`, `FN`, `TN`), applies the documented empty-mask convention (no `NaN`/`Inf`), matches multi-file batches by filename stem, and exports CSVs via `export_evaluation_csv()`.

7. **`src/pipeline.py` → `process_image(image, config, filename)`**
   - Coordinates Stages 1–5 end-to-end without any dependency on Streamlit, catches invalid inputs/configs/OpenCV errors cleanly, and returns a structured `PipelineResult` object used by `app.py`, `src/experiments.py`, and `tests/test_pipeline.py`.
