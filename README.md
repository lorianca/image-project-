# Image Processing Project – Field-PDD

## Project Overview

This project focuses on applying classical Digital Image Processing techniques to detect and segment plant leaf diseases using the Field-PDD dataset.

The project explores different image processing methods, including image enhancement, degradation and restoration, frequency domain analysis, segmentation, morphological operations, and quantitative evaluation.

The main objective is to generate binary lesion masks from leaf images and evaluate the performance of different processing pipelines.

## 1. Problem Statement and Dataset

The project uses the Field-PDD dataset, which contains 240 RGB leaf images with pixel-level ground-truth masks.

The dataset includes three disease classes:

- `wheat_stripe_rust`
- `soybean_bacterial_blight`
- `cedar_apple_rust`

**Dataset Source:** [Field-PDD Dataset – Kaggle](https://www.kaggle.com/datasets/alexzcheny/testdataset)

**License:** CC BY-NC 4.0

**Split Reproducibility:** The dataset split is fixed and managed via `split.csv` to ensure consistent, leak-free evaluation across experiments.

### Dataset Split

| Split | Images | Images per Class |
|---|---:|---:|
| Training | 168 | 56 |
| Validation | 36 | 12 |
| Test | 36 | 12 |
| **Total** | **240** | **80** |

### Ground-Truth Mask Values

- `0`: Background
- `127`: Ignore / uncertain pixels
- `255`: Lesion foreground

Pixels with value `127` are excluded from evaluation (`ground_truth != 127`), and lesion pixels are identified using `mask == 255`.

### Exploratory Data Analysis (EDA) & Design Decisions

| Image Property | Observation / Consideration | Linked Design Decision |
|---|---|---|
| **Data Type & Range** | Images stored as `uint8` (`0–255`); masks use `0`, `127`, `255` | Convert images to `float32` (`[0, 1]`) inside `degrade_image`, then `clip`/`round` back to `uint8`; exclude `127` pixels from evaluation. |
| **Size / Resolution** | Varying/raw dimensions across source images | Keep pixel-level masks aligned with input dimensions during evaluation without arbitrary resizing. |
| **Gray Levels & Histograms** | Overlapping intensity distributions between healthy leaf tissue and lesions | Applied **CLAHE** (on L channel in LAB) and **Gamma correction (0.7)** to enhance contrast, and included Otsu thresholding as a baseline. |
| **Illumination** | Non-uniform field lighting and shadows on leaves | Avoid relying on a single fixed threshold (`trivial_baseline: gray > 127`) as the final solution; explore adaptive local contrast (CLAHE). |
| **Noise** | Sensitivity of classical thresholding and edge detectors to noise | Built controlled noise degradation (`gaussian`, `speckle`, `salt_and_pepper`) with fixed `seed=42` and evaluated 3×3 median filtering. |
| **Color Spectrum** | Color cues help distinguish rust/blight lesions from healthy green tissue | Supported RGB loading and LAB-space CLAHE enhancement; recognized that grayscale-only thresholding discards chromatic information. |

## 2. Target User and Task

The intended users are researchers and developers working on plant disease image analysis.

**Input:** RGB leaf image.

**Output:** Binary lesion segmentation mask (matching input dimensions) and inference latency (`ms/frame`).

The system aims to identify diseased regions and estimate their area.

### Cost of Wrong Outputs

- **False Negatives (FN – missed lesions):** Higher practical risk in early disease screening, as undetected infections (such as rust or blight) may spread if missed.
- **False Positives (FP – over-segmentation):** Increase manual inspection effort and **overestimate the predicted lesion area**. This is the dominant error mode observed in Pipeline A (high Recall paired with low Precision).
- **High Latency:** Reduces suitability for fast screening or large-batch processing.

## 3. Primary Evaluation Metric

The primary evaluation metric is **Intersection over Union (IoU)**, chosen over plain pixel accuracy because large background areas inflate accuracy even when lesion localization is poor.

Additional evaluation metrics include:

- **Dice Score:** Emphasizes overlap on smaller lesion regions.
- **Precision:** Quantifies false positives (over-segmentation), directly reflecting area-estimation reliability.
- **Recall:** Quantifies missed lesions (false negatives), critical for early detection.
- **MSE / PSNR:** Implemented in `metrics.py` for pixel-level numerical verification after excluding `127` ignore pixels.
- **Inference Latency (ms/frame):** Measures computational efficiency.

Ignored ground-truth pixels (`127`) are excluded from all metric calculations. Core metric equations (`IoU`, `Dice`, `Precision`, `Recall`, `MSE`, `PSNR`) were also verified manually using a `2×2` toy matrix containing an ignore pixel (`127`).

## 4. Results

### 4.1 Validation Results

The following table compares the three pipeline configurations on the validation set.

| Metric | Pipeline A | Pipeline B | Pipeline C |
|---|---:|---:|---:|
| Global IoU | 0.092503 | 0.084345 | 0.093082 |
| Global Dice | 0.169341 | 0.155569 | 0.170311 |
| Precision | 0.095215 | 0.086984 | 0.093854 |
| Recall | 0.764583 | 0.735461 | 0.918812 |
| Mean Latency (ms/frame) | 3.145160 | 33.453276 | 51.584025 |

Pipeline A was selected as the final configuration based on its validation trade-off between segmentation performance and computational efficiency. Pipeline C achieved slightly higher IoU and Dice, but required considerably more processing time.

### 4.2 Final Test Set Evaluation

Pipeline A was evaluated on the held-out test set containing 36 images.

| Metric | Pipeline A |
|---|---:|
| Test Images | 36 |
| Global IoU | 0.104894 |
| Global Dice | 0.189872 |
| Precision | 0.107455 |
| Recall | 0.814882 |
| Mean Latency (ms/frame) | 2.695768 |

### 4.3 Class-wise Test Results

| Class | Mean IoU | Mean Dice | Precision | Recall | Latency (ms/frame) |
|---|---:|---:|---:|---:|---:|
| Cedar Apple Rust | 0.023513 | 0.044949 | 0.023541 | 0.907032 | 2.706894 |
| Soybean Bacterial Blight | 0.252327 | 0.390307 | 0.278755 | 0.765140 | 2.742311 |
| Wheat Stripe Rust | 0.075511 | 0.138546 | 0.075607 | 0.990694 | 2.638098 |

**Diagnosis:** Pipeline A achieves **low IoU** across all three classes—especially `cedar_apple_rust` (`0.0235`) and `wheat_stripe_rust` (`0.0755`)—due to severe **over-segmentation** (very high Recall `0.77–0.99` paired with low Precision `0.02–0.28`). While it captures most lesion pixels at very low latency (`~2.7 ms/frame`), the large number of false positives reduces IoU and causes raw lesion area estimates to be overestimated.

**Note:** The reported final test results are confirmed for Pipeline A. Other pipeline configurations (including `trivial_baseline` and `simple_baseline`) should be evaluated using the same final test protocol before adding their test results.

## 5. Pipeline Components

The project explores multiple processing configurations using classical image processing techniques.

The main processing stages include:

1. Image enhancement.
2. Image degradation and restoration.
3. Frequency domain analysis.
4. Image segmentation.
5. Morphological refinement.
6. Lesion measurement and evaluation.

### Pipeline Configurations

The project includes the following configurations:

- **Trivial Baseline:** A simple fixed-threshold reference configuration (`gray > 127`).
- **Simple Baseline:** A basic segmentation configuration using automatic Otsu thresholding followed by `3×3` morphological opening (`cv2.MORPH_OPEN`).
- **Pipeline A:** An enhancement and segmentation configuration.
- **Pipeline B:** An alternative configuration combining image enhancement, restoration, and segmentation methods.
- **Pipeline C:** An advanced configuration that includes additional morphological refinement.

The exact operations and parameters of each configuration are maintained in the corresponding source code.

## 6. Degradation and Restoration

This part focuses on studying image degradation and applying restoration techniques.

The implemented experiments include:

- Controlled noise generation (`gaussian`, `speckle`, `salt_and_pepper`) using a fixed default random seed (`seed=42`) via `np.random.default_rng(seed)` for reproducible degradation experiments.
- Image degradation.
- Median filtering using a 3×3 NumPy implementation.

Relevant modules:

- `src/data.py`
- `src/restoration.py`

## 7. Frequency Domain Analysis

Frequency domain processing is used to analyze image characteristics and filtering behavior.

The implemented functions include:

- Centered Fourier log-magnitude spectrum.
- Two-dimensional Gaussian low-pass filtering.

Relevant module:

- `src/frequency.py`

## 8. Segmentation Baselines

The segmentation experiments provide baseline methods for identifying lesion regions.

The implemented functionality includes:

- NumPy-based thresholding.
- Global thresholding (`trivial_baseline`).
- Otsu thresholding (`simple_baseline` with `3×3` opening).
- Binary mask generation.
- IoU evaluation.
- CSV result logging.

The segmentation output uses binary foreground and background values.

## 9. Image Enhancement Experiments

Image enhancement techniques are used to improve image contrast and intensity.

### 9.1 Gamma Correction

Gamma correction is applied using a gamma value of 0.7 to adjust image intensity.

### 9.2 CLAHE

Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied to the L channel in LAB color space.

The experiment uses:

- Clip Limit: 2.0
- Tile Grid Size: 8×8

## 10. Morphology and Evaluation

This section focuses on refining segmentation masks, measuring lesion regions, and evaluating the final pipeline.

### 10.1 Morphological Operations

The implemented morphological operations include:

- **Erosion:** Removes pixels from object boundaries.
- **Dilation:** Expands foreground regions.
- **Opening:** Removes small foreground objects and noise.
- **Closing:** Fills small gaps and connects nearby regions.
- **Hole Filling:** Fills internal holes in foreground regions.
- **Connected Components:** Identifies separate connected regions.

Different structuring element sizes were investigated:

- 3×3
- 5×5
- 7×7

### 10.2 Morphological Mask Preservation Experiments

| Operation | Kernel Size | Mean IoU |
|---|---|---:|
| Closing | 3×3 | 0.986536 |
| Hole Filling | — | 0.983655 |

These values represent mask-preservation experiments and should not be interpreted as end-to-end disease segmentation performance.

### 10.3 Evaluation Metrics

The evaluation module calculates:

- Global IoU.
- Dice Score.
- Precision.
- Recall.
- Inference latency.
- Class-wise performance.

Ground-truth pixels marked as `127` are excluded from the evaluation.

### 10.4 Final Test Set Evaluation

The final Pipeline A evaluation was performed on 36 test images.

The evaluation produced:

- Global IoU: 0.104894
- Global Dice: 0.189872
- Precision: 0.107455
- Recall: 0.814882
- Mean Latency: 2.695768 ms/frame

### 10.5 Evaluation Results

The final evaluation was performed on the held-out test set containing 36 images, with 12 images from each disease class.

The evaluation compared the three pipelines (A, B, and C) using the following metrics:

- Global IoU
- Dice Score
- Precision
- Recall
- Average Inference Latency per Image

The results are summarized in **Section 6.1 – Final Locked Pipeline Evaluation on Test Set** of the project report. The test evaluation was conducted independently to assess the final performance of each pipeline.

## 11. Testing

Unit tests are available for the implemented morphology, evaluation metrics, and segmentation functions.

The latest unit test run completed successfully:

**19 passed tests**

To run the tests:

```bash
python -m pytest -v

## 12. Installation and Execution

### Clone the Repository

```bash
git clone https://github.com/lorianca/image-project-.git
cd image-project-
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Unit Tests

```bash
python -m pytest -v
```

### Dataset Location

The dataset is expected at:

```text
/kaggle/input/testdataset/Dataset
```

The project pipeline runner and configuration files are used to execute the experiments and generate evaluation results.

## 13. Limitations and Future Work

### Limitations

- Segmentation performance varies across disease classes.
- The current classical image processing approach may produce false-positive regions.
- Morphological operations can remove small lesion regions or change their boundaries.
- The dataset contains a limited number of images.

### Future Work

- Improve segmentation accuracy.
- Investigate adaptive thresholding and parameter selection.
- Evaluate additional datasets.
- Improve false-positive reduction.
- Explore hybrid approaches combining classical image processing and machine learning.

## 14. Team Contributions

| Team Member | Role | Main Responsibilities |
|---|---|---|
| Tech Lead | Project Integration | Project coordination, integration, final pipeline selection, configuration, and merging team contributions |
| Zina Ashraf Abdelfatah | Data and Baseline Engineer | Dataset preparation and baseline experiments |
| Lorianca Makram | Enhancement Engineer | Image enhancement experiments |
| Ahmed Mohamed Abd Al Halim | Restoration and Frequency Engineer | Image restoration and frequency domain analysis |
| Ahmed Ossama Hassan | Segmentation Engineer | Segmentation methods and experiments |
| Sara Mohamed Maher | Morphology and Evaluation Engineer | Morphological operations, lesion measurement, evaluation, test-set analysis, and failure analysis |

## 15. References

1. Gonzalez, R. C., and Woods, R. E. *Digital Image Processing*.
2. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms.
3. Canny, J. (1986). A Computational Approach to Edge Detection.
4. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization.
5. OpenCV Documentation: https://docs.opencv.org/
6. NumPy Documentation: https://numpy.org/doc/
7. SciPy Documentation: https://docs.scipy.org/
8. Field-PDD Dataset: https://www.kaggle.com/datasets/alexzcheny/testdataset
