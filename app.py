### Field-PDD Studio (`demo_app.py`)

An interactive Streamlit application for inspecting unseen images, tuning image-processing parameters automatically, and walking through sequential enhancement, restoration, segmentation, morphological refinement, and failure-mode analysis.

#### Auto-Tune Logic
Before applying manual adjustments, **Auto-Tune** inspects the input image (`Mean`, `Std`, `Glare`, and `HF-Noise` / impulse activity) and configures parameters across four stages:
* **Diagnosis:** Measures overall brightness (`Mean`), contrast (`Std`), bright specular glare (`>= 245`), and high-frequency / impulse noise (`Laplacian` std and extreme values).
* **Restoration:** Selects `Median Filter` with adaptive kernel size (`k=5` for heavy noise/spikes, `k=3` for lighter noise) to suppress impulse noise while preserving edges.
* **Enhancement:** Applies `Gamma + CLAHE` on the `LAB` luminance (`L`) channel so brightness and local contrast improve without distorting `a`/`b` chromaticity, scaling `Gamma` and `CLAHE Clip Limit` based on lighting and glare.
* **Segmentation & Morphology:** Switches between `Adaptive Mean` + `Opening` (under glare or low contrast) and `Otsu Threshold` + `Closing` (under stable lighting and contrast).

#### Stages & Quantitative Metrics
* **Enhancement (`LAB` / `L` channel):** Compares `Gamma Correction`, `Gamma + CLAHE (LAB)`, `Histogram Equalization (L)`, and `Log Transform`, tracking `Luma Mean` (brightness balance) and `Luma Std` (contrast).
* **Restoration:** Evaluates `Salt & Pepper` noise suppression using `Median Filter`, `Mean Filter`, and `2D DFT Low-Pass Filter` (with log-magnitude spectrum view), reporting `MSE` and `PSNR`.
* **Segmentation & Edge Overlays:** Supports `Otsu Threshold`, `Global Threshold`, `Adaptive Mean`, `Sobel Gradient`, and `Laplacian Edges` (with edge cutoff normalization), followed by morphological refinement (`None`, `Opening`, `Closing`, `Fill Holes`) and colored overlays, tracking `Active Pixels`, `Coverage Ratio`, `Otsu Auto Threshold`, and `Components (8-conn)`.
* **Pipeline:** Runs `Input / Noisy -> Restored -> Enhanced -> Segmented` sequentially and reports `Pipeline Active Pixels`, `Pipeline Coverage`, and `Components (8-conn)`.
* **Failure Case:** Contrasts brittle settings (such as unsmoothed `Laplacian` / `Sobel`, low `C` in `Adaptive Mean`, or `Otsu` under glare/noise) against a mitigated configuration (`Median` + tuned `CLAHE` + `Adaptive C` + `Opening`) to show false-positive reduction.
