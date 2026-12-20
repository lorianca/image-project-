#  Image Processing for Field-PDD Leaf Lesion Quantification

**Repository:** https://github.com/lorianca/image-project-

## Project Overview

This project focuses on applying classical Digital Image Processing techniques to detect and quantify plant leaf diseases using the Field-PDD dataset.

The project explores different image processing methods, including image enhancement, image degradation and restoration, frequency-domain analysis, segmentation, morphological operations, and quantitative evaluation.

The main objective is to generate binary lesion masks from RGB leaf images and calculate quantitative indicators such as lesion area and infection ratio.

The final selected configuration, Pipeline C, achieved a Mean IoU of **0.127583**, a Median IoU of **0.062433**, and a Mean Dice coefficient of **0.199923** on the independent test set containing 36 images.

---

## 1. Problem Statement and Dataset

The project uses the Field-PDD dataset, which contains 240 RGB plant leaf images with pixel-level ground-truth masks.

The dataset includes three disease classes:

- wheat_stripe_rust
- soybean_bacterial_blight
- cedar_apple_rust

**Dataset Source:** [Field-PDD Dataset – Kaggle](https://www.kaggle.com/datasets/alexzcheny/testdataset)

**License:** CC BY-NC 4.0 (non-commercial academic use with attribution).

**Split Reproducibility:** The dataset split is fixed and managed through `split.csv` to ensure consistent and reproducible evaluation across all team members.

### Dataset Split

| Split | Images | Images per Class |
|---|---:|---:|
| Training | 168 | 56 |
| Validation | 36 | 12 |
| Test | 36 | 12 |
| **Total** | **240** | **80** |

### Ground-Truth Mask Values

The annotation masks contain three pixel values:

- `0`: Background.
- `127`: Healthy leaf tissue / ignored region.
- `255`: Lesion foreground.

For evaluation:

- Lesion pixels are identified using `mask == 255`.
- Pixels with value `127` are excluded from metric calculations.
- Ground-truth masks remain unchanged throughout the processing pipeline.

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

**Input:** RGB plant leaf image.

**Output:**
- Binary lesion segmentation mask.
- Estimated lesion area.
- Infection ratio.
- Quantitative evaluation metrics.
- Inference latency (ms/image).

The system aims to identify diseased regions and estimate their relative area within the leaf.

### Cost of Incorrect Predictions

**False Negatives (FN – Missed Lesions):**

Undetected infected regions may lead to underestimated disease severity and reduced reliability in early disease screening.

**False Positives (FP – Over-Segmentation):**

Incorrectly detected regions increase the estimated lesion area and reduce the reliability of infection-ratio measurements.

**High Latency:**

Long processing times reduce the suitability of the system for large-scale image processing and real-time applications.

---

## 3. Primary Evaluation Metrics

The primary evaluation metric is Intersection over Union (IoU), which measures the overlap between the predicted lesion mask and the ground-truth mask.

Additional evaluation metrics include:

- **Dice Score:** Measures the overlap between predicted and ground-truth lesion regions.
- **Precision:** Measures the proportion of predicted lesion pixels that are correct.
- **Recall:** Measures the proportion of actual lesion pixels detected by the system.
- **MSE / PSNR:** Used to evaluate image restoration quality.
- **Inference Latency:** Measures the average processing time per image.

Ignored ground-truth pixels (127) are excluded from segmentation metric calculations.

All segmentation metrics are calculated per image and then averaged over the evaluated dataset.

---

## 4. Results

### 4.1 Validation Results and Pipeline Selection

Five configurations were compared on the validation set:

- Trivial Baseline.
- Simple Baseline.
- Pipeline A.
- Pipeline B.
- Pipeline C.

The validation results are summarized below.

| Pipeline Configuration | Validation Mean IoU |
|---|---:|
| Trivial Baseline | 0.0982 |
| Simple Baseline | 0.1084 |
| Pipeline A | 0.1130 |
| Pipeline B | 0.1047 |
| **Pipeline C** | **0.126676** |

Pipeline C achieved the highest validation Mean IoU among the evaluated configurations and was therefore selected for the final independent test evaluation.

The test set was excluded from pipeline selection and parameter tuning.

### 4.2 Final Test Set Evaluation – Pipeline C

Pipeline C was evaluated on the held-out test set containing 36 images, with 12 images from each disease class.

| Metric | Test Result |
|---|---:|
| Test Images | 36 |
| Mean IoU | 0.127583 |
| Median IoU | 0.062433 |
| Mean Dice | 0.199923 |

These results represent the final independent test evaluation of the selected Pipeline C configuration.

### 4.3 Class-wise Test Results

| Disease Class | Mean IoU |
|---|---:|
| Cedar Apple Rust | 0.024528 |
| Soybean Bacterial Blight | 0.304285 |
| Wheat Stripe Rust | 0.053935 |
| **Overall Mean IoU** | **0.127583** |


### 4.4 Robustness Evaluation (Pipeline C)

| Noise Type | Level | Seeds | Mean Global IoU | Std Global IoU | Mean Latency (ms/frame) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| gaussian | low / medium / high | 42, 101, 2026 | - | - | - |
| speckle | low / medium / high | 42, 101, 2026 | - | - | - |
| salt_and_pepper | low / medium / high | 42, 101, 2026 | - | - | - |

**Performance Analysis:**

Soybean Bacterial Blight achieved the highest segmentation performance, with a Mean IoU of 0.304285.

Cedar Apple Rust achieved the lowest Mean IoU of 0.024528, indicating substantial difficulty in identifying its lesion regions.

Wheat Stripe Rust also showed limited segmentation performance, with a Mean IoU of 0.053935.

These results demonstrate that segmentation performance varies considerably across disease classes.

### 4.4 Validation vs. Test Comparison

The final Pipeline C configuration was evaluated separately on the validation and test sets.

| Metric | Validation | Test |
|---|---:|---:|
| Mean IoU | 0.1270 | 0.1276 |
| Median IoU | 0.0273 | 0.0624 |

The similar Mean IoU values indicate that the final test performance is consistent with the validation results.

The test set remained independent of all parameter selection and tuning decisions.

---

## 5. Pipeline Components

The project explores multiple classical image-processing configurations.

The main processing stages include:

1. Image preprocessing.
2. Image enhancement.
3. Image degradation and restoration.
4. Frequency-domain analysis.
5. Image segmentation.
6. Morphological refinement.
7. Lesion measurement and evaluation.

### Pipeline Configurations

**Trivial Baseline:**

Converts the image to grayscale and applies a fixed threshold of 127.

**Simple Baseline:**

Applies global Otsu thresholding followed by a 3×3 morphological opening.

**Pipeline A – Enhancement-Based Pipeline:**

Applies Gamma Correction (γ = 0.7) and CLAHE on the L channel in LAB color space before segmentation.

**Pipeline B – Restoration-Based Pipeline:**

Investigates image restoration techniques, including Median Filtering and Gaussian Low-Pass Filtering, before downstream processing.

**Pipeline C – Final Selected Pipeline:**

Combines the implemented processing stages and morphological refinement according to the selected configuration in the project source code.

Pipeline C achieved the highest validation Mean IoU and was selected for the final test evaluation.

The exact processing operations and parameters are maintained in the corresponding source files.

---

## 6. Image Degradation and Restoration

This part focuses on studying image degradation and applying restoration techniques.

The implemented experiments include:

- Controlled Gaussian noise generation.
- Speckle noise generation.
- Salt-and-Pepper noise generation.
- Median filtering using a 3×3 kernel.
- Restoration evaluation using MSE and PSNR.

Noise generation uses a fixed random seed to ensure reproducibility.

**Relevant modules:**

- `src/data.py`
- `src/restoration.py`

---

## 7. Frequency-Domain Analysis

Frequency-domain processing is used to analyze image characteristics and investigate filtering behavior.

The implemented functionality includes:

- Two-dimensional Fast Fourier Transform (2D FFT).
- Centered Fourier log-magnitude spectrum.
- Gaussian Low-Pass Filtering.
- Frequency-domain image restoration.

The Gaussian Low-Pass Filter uses a cutoff frequency of:

`D0 = 35.0`

**Relevant module:**

- `src/frequency.py`

---

## 8. Segmentation Experiments

The segmentation experiments investigate different approaches for identifying lesion regions.

The implemented methods include:

- Global thresholding.
- Otsu thresholding.
- Adaptive Mean thresholding.
- Adaptive Gaussian thresholding.
- Roberts edge detection.
- Prewitt edge detection.
- Sobel edge detection.
- Laplacian and LoG operators.
- Point and line detection.
- Edge linking.
- Hough Transform.

The segmentation experiments were conducted using the development data (training and validation sets).

The test set was excluded from segmentation parameter selection.

The best individual validation configuration in the detector study was Adaptive Mean Thresholding on the combined LAB channel (a + 0.5b), using:

- Block size: 31.
- C: -8.
- Validation Mean IoU: 0.2976.

This result belongs to the individual segmentation detector experiment and should not be confused with the end-to-end Pipeline C validation or test results.

**Relevant module:**

- `src/Segmentation.py`

---

## 9. Image Enhancement Experiments

Image enhancement techniques are used to improve illumination and local contrast.

### 9.1 Gamma Correction

Gamma correction is applied using:

`Gamma = 0.7`

This transformation improves the visibility of darker regions.

### 9.2 CLAHE

Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied to the L channel in LAB color space.

The selected parameters are:

- Clip Limit: 2.0.
- Tile Grid Size: (8, 8).

Operating on the L channel helps improve illumination and local contrast while preserving the chromatic information in the a and b channels.

**Relevant module:**

- `src/enhancement.py`

---

## 10. Morphology and Evaluation

This section focuses on refining binary lesion masks, analyzing connected regions, measuring lesion areas, and evaluating segmentation performance.

### 10.1 Morphological Operations

The implemented morphological operations include:

- **Erosion:** Shrinks foreground regions.
- **Dilation:** Expands foreground regions.
- **Opening:** Removes small isolated foreground regions.
- **Closing:** Fills small gaps and connects nearby foreground regions.
- **Hole Filling:** Fills enclosed background regions inside foreground objects.
- **Connected Components:** Identifies and analyzes separate foreground regions.

Different structuring element shapes and sizes were investigated:

**Shapes:**
- Disk.
- Square.
- Cross.

**Kernel Sizes:**
- 3×3.
- 5×5.
- 7×7.

### 10.2 Morphological Mask Preservation Experiments

Additional experiments were conducted to measure the similarity between binary masks before and after applying morphological operations.

| Operation | Kernel Size | Mean IoU |
|---|---|---:|
| Closing | 3×3 | 0.986536 |
| Hole Filling | — | 0.983655 |

Closing with a 3×3 kernel achieved the highest reported mask-preservation Mean IoU.

**Important:** These values represent mask-preservation experiments. They measure the similarity between masks before and after morphological processing and do not represent end-to-end lesion segmentation accuracy.

They should not be compared directly with the final Pipeline C test Mean IoU of 0.127583.

### 10.3 Evaluation Metrics

The evaluation module calculates:

- IoU.
- Dice Score.
- Precision.
- Recall.
- Class-wise performance.
- Mean and median segmentation scores.
- Inference latency.

Ground-truth pixels with value 127 are excluded from segmentation evaluation.

### 10.4 Final Test Evaluation

The final evaluation was performed using Pipeline C on the independent test set.

The evaluation produced:

- Mean IoU: 0.127583.
- Median IoU: 0.062433.
- Mean Dice: 0.199923.
- Test Images: 36.

The results are saved as CSV files containing per-image metrics, class-wise summaries, and the overall evaluation summary.

**Relevant modules:**

- `src/morphology.py`
- `src/evaluate.py`
- `src/run_pipeline.py`
- `src/pipelines.py`

---

## 11. Testing

Unit tests are available for the implemented morphology, evaluation metrics, and segmentation functions.

The latest reported unit test run completed successfully:

**19 passed tests.**

To run the tests:

```bash
python -m pytest -v
```

---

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

## Requirements
```bash 
pip install -r requirements.txt
 ```
### Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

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

The dataset should be downloaded from the Field-PDD Kaggle dataset.

The original execution environment used the following path:

```text
/kaggle/input/testdataset/Dataset
```

If running locally, configure the dataset path in the project configuration or data-loading code to point to the downloaded dataset directory.

### Run the Final Evaluation

The project includes a pipeline runner for executing the selected Pipeline C configuration on the independent test set.

```bash
python src/run_pipeline.py
```

The runner processes the test images and generates evaluation results, including per-image metrics, class-wise summaries, and overall evaluation statistics.

The exact dataset path and execution configuration must match the settings expected by the project source code.

---

## 13. Interactive Demo Application

The project includes an interactive Streamlit demonstration application.

The demo allows users to inspect different image-processing stages and compare their outputs.

The main demonstration features include:

- Image enhancement using Gamma Correction and CLAHE.
- Salt-and-Pepper noise simulation and Median Filtering.
- Segmentation and edge-detection methods.
- Binary mask visualization.
- Overlay comparison.
- Active pixel and coverage-ratio measurements.
- Pipeline stage comparison.
- Failure-case inspection and mitigation demonstrations.

To launch the demo:

```bash
streamlit run app/demo_app.py
```

The application provides an interactive environment for understanding the behavior of the implemented classical image-processing techniques.

---

## 14. Limitations and Future Work

### Limitations

The project has several limitations:

- Segmentation performance varies significantly across disease classes.
- Low lesion-to-background contrast can reduce detection accuracy.
- Uneven illumination and specular reflections may affect segmentation.
- Small lesions may be removed during morphological processing.
- Large structuring elements may merge nearby regions or distort boundaries.
- The dataset contains a limited number of disease categories.
- The final test Mean IoU indicates that further segmentation improvements are necessary.

### Future Work

Possible improvements include:

- More robust illumination correction.
- Improved adaptive segmentation techniques.
- Better preservation of small lesion details.
- Adaptive morphological structuring element selection.
- Reduced false-positive detections.
- Evaluation on additional datasets and disease categories.
- Hybrid approaches combining classical image processing and machine learning.
- Inference-time optimization for real-time applications.

---

## 15. Team Contributions

| Team Member | Role | Main Responsibilities |
|---|---|---|
| Lorianca Makram | Team Lead & Enhancement Engineer | Project coordination, image enhancement, and enhancement experiments. |
| Zina Adam | Data & Baseline Engineer | Dataset preparation, data analysis, and baseline experiments. |
| Ahmed Abd El Halim | Restoration & Frequency Engineer | Image degradation, restoration, frequency-domain analysis, and hand-worked examples. |
| Ahmed Ossama Hassan | Segmentation Engineer | Segmentation methods, thresholding, edge detection, and segmentation experiments. |
| Sara Mohamed Maher | Morphology & Evaluation Engineer | Morphological operations, evaluation metrics, lesion measurement, test-set evaluation, failure analysis, and demo integration. |

---

## 16. References

1. Gonzalez, R. C., and Woods, R. E. *Digital Image Processing*, 4th ed., Pearson, 2018.
2. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms.
3. Canny, J. (1986). A Computational Approach to Edge Detection.
4. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization.
5. OpenCV Documentation: https://docs.opencv.org/
6. NumPy Documentation: https://numpy.org/doc/
7. SciPy Documentation: https://docs.scipy.org/
8. Field-PDD Dataset: https://www.kaggle.com/datasets/alexzcheny/testdataset
