# Image Processing Project – Field-PDD

## Project Overview

This project focuses on classical digital image processing techniques for detecting and segmenting plant leaf diseases using the Field-PDD dataset.

The main objective is to generate binary lesion masks from leaf images and evaluate the segmentation performance using quantitative metrics.

## 1. Problem Statement and Dataset

The project uses the Field-PDD dataset, which contains 240 RGB leaf images with pixel-level ground-truth masks.

The dataset includes three disease classes:

- `wheat_stripe_rust`
- `soybean_bacterial_blight`
- `cedar_apple_rust`

**Dataset source:** [Field-PDD Dataset – Kaggle](https://www.kaggle.com/datasets/alexzcheny/testdataset)

**License:** CC BY-NC 4.0

### Dataset Split

| Split | Images | Images per Class |
|---|---:|---:|
| Training | 168 | 56 |
| Validation | 36 | 12 |
| Test | 36 | 12 |
| **Total** | **240** | **80** |

### Ground-Truth Mask Values

The ground-truth masks use the following pixel values:

- `0`: Background
- `127`: Ignore / uncertain pixels
- `255`: Lesion foreground

Pixels with value `127` are excluded from evaluation. The ground-truth lesion region is defined using `mask == 255`.

## 2. Target User and Task

The intended users are researchers and developers working on plant disease image analysis.

**Input:** RGB leaf image.

**Output:** Binary lesion segmentation mask.

The system aims to identify diseased regions and estimate their area.

## 3. Evaluation Metrics

The primary evaluation metric is Intersection over Union (IoU).

Additional metrics include:

- Dice Score
- Precision
- Recall
- Inference Latency (ms/frame)

Evaluation excludes ignored ground-truth pixels.

## 4. Experimental Results

### 4.1 Validation Results

The following table presents the validation results for the three pipeline configurations.

| Metric | Pipeline A | Pipeline B | Pipeline C |
|---|---:|---:|---:|
| Global IoU | 0.092503 | 0.084345 | 0.093082 |
| Global Dice | 0.169341 | 0.155569 | 0.170311 |
| Precision | 0.095215 | 0.086984 | 0.093854 |
| Recall | 0.764583 | 0.735461 | 0.918812 |
| Mean Latency (ms/frame) | 3.145160 | 33.453276 | 51.584025 |

Pipeline A was selected as the final configuration based on its validation trade-off between segmentation performance and computational efficiency. Pipeline C achieved slightly higher IoU and Dice, but required considerably more processing time.

### 4.2 Final Test Set Results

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

**Note:** The test-set values above are the confirmed results for Pipeline A. Results for other configurations should be added after they are evaluated using the same final test protocol.

## 5. Pipeline Components

The project explores different configurations of classical image processing techniques.

The pipeline experiments cover the following processing stages:

1. Image enhancement.
2. Noise reduction and restoration.
3. Image segmentation.
4. Morphological refinement.
5. Lesion measurement and evaluation.

The configurations are implemented in the project pipeline modules. Their exact operations and parameters should be checked against the current source code before documenting each configuration individually.

## 6. Morphological Operations

Morphological operations are used to refine binary segmentation masks.

The implemented operations include:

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

### Mask Preservation Experiments

| Operation | Kernel Size | Mean IoU |
|---|---|---:|
| Closing | 3×3 | 0.986536 |
| Hole Filling | — | 0.983655 |

These values measure mask preservation in the morphology experiments. They are not end-to-end disease segmentation results.

## 7. Degradation and Restoration

The project includes experiments for image degradation and restoration.

The degradation module generates controlled noise, while the restoration module implements a 3×3 NumPy median filter.

Relevant modules:

- `src/data.py`
- `src/restoration.py`

## 8. Frequency Domain Analysis

Frequency domain experiments are implemented in:

- `src/frequency.py`

The module includes:

- Centered Fourier log-magnitude spectrum.
- Two-dimensional Gaussian low-pass filtering.

These techniques are used to study image frequency characteristics and filtering behavior.

## 9. Segmentation Baselines

The project includes baseline segmentation experiments using thresholding techniques.

The experiments cover:

- Global thresholding.
- Otsu thresholding.
- Binary mask generation.
- IoU evaluation.
- CSV result logging.

The segmentation output uses binary foreground and background values.

## 10. Enhancement Experiments

Image enhancement experiments include:

### Gamma Correction

Gamma correction is applied using a gamma value of 0.7 to adjust image intensity.

### CLAHE

Contrast Limited Adaptive Histogram Equalization is applied to the L channel in LAB color space.

The experiment uses:

- Clip Limit: 2.0
- Tile Grid Size: 8×8

## 11. Evaluation and Testing

The evaluation module calculates segmentation metrics while excluding ignored ground-truth pixels.

The evaluation includes:

- Global IoU.
- Dice Score.
- Precision.
- Recall.
- Inference latency.
- Class-wise performance analysis.

Unit tests are available for the implemented morphology, metrics, and segmentation functions.

The latest unit test run completed successfully with **19 passed tests**.

## 12. Output Files

The test evaluation generates CSV files containing per-image, class-wise, and global results.

Important output files include:

```text
results/
└── test/
    ├── pipeline_a/
    │   ├── test_per_image.csv
    │   ├── test_class_summary.csv
    │   └── test_global_summary.csv
    ├── test_all_per_image.csv
    └── test_final_comparison.csv
```

## 13. Installation and Execution

### Clone the Repository

```bash
git clone https://github.com/lorianca/image-project-.git
cd image-project-
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux or macOS:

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

The project runner uses the dataset and project configuration to execute the evaluation. Check the current runner configuration before running it outside the original environment.

## 14. Team Contributions

| Team Member | Role | Main Responsibilities |
|---|---|---|
| Tech Lead | Project Integration | Project coordination, integration, and final pipeline selection |
| Zina Ashraf Abdelfatah | Data and Baseline Engineer | Dataset preparation and baseline experiments |
| Lorianca Makram | Enhancement Engineer | Image enhancement experiments |
| Ahmed Mohamed Abd Al Halim | Restoration and Frequency Engineer | Image restoration and frequency domain analysis |
| Ahmed Ossama Hassan | Segmentation Engineer | Segmentation methods and experiments |
| Sara Mohamed Maher | Morphology and Evaluation Engineer | Morphological operations, lesion measurement, evaluation, test-set analysis, and failure analysis |

## 15. Limitations and Future Work

### Limitations

- Segmentation performance varies across disease classes.
- The current classical image processing approach may produce false-positive regions.
- Morphological operations can remove small lesion regions or change their boundaries.
- The current dataset contains a limited number of images.

### Future Work

- Improve segmentation accuracy.
- Investigate adaptive thresholding and parameter selection.
- Evaluate additional datasets.
- Improve false-positive reduction.
- Explore hybrid approaches combining classical image processing and machine learning.

## 16. References

1. Gonzalez, R. C., and Woods, R. E. *Digital Image Processing*.
2. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms.
3. Canny, J. (1986). A Computational Approach to Edge Detection.
4. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization.
5. OpenCV Documentation: https://docs.opencv.org/
6. NumPy Documentation: https://numpy.org/doc/
7. SciPy Documentation: https://docs.scipy.org/
8. Field-PDD Dataset: https://www.kaggle.com/datasets/alexzcheny/testdataset
