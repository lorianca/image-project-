## Interactive Demo Walkthrough (Field-PDD Studio)

### 1. Overview & Unseen EvaluationField-PDD Studio is an interactive Streamlit demonstration application built with OpenCV and NumPy to evaluate image-processing stages on previously unseen inputs—either user-uploaded images (PNG, JPG, JPEG) or built-in test presets covering low-light contrast, specular glare, and heavy noise with fine texture. Rather than showing static outputs, the interface lets reviewers test parameter changes live, monitor presentation pacing with a session timer and three-minute story guide, and inspect real failure modes alongside practical mitigations.

---

### 2. Stage-by-Stage Workflow

#### EnhancementConverts the input image into the LAB color space and isolates the lightness channel (L) from the chromaticity channels (a and b) before applying a lookup-table Gamma correction followed by CLAHE. Processing illumination on L improves brightness and local contrast while keeping original color balance intact.

#### RestorationIntroduces configurable Salt & Pepper impulse noise and applies a Median filter before LAB contrast enhancement. Because rank-order median filtering removes extreme pixel spikes while preserving sharp boundaries better than linear smoothing, it prepares cleaner data for subsequent stages.

#### Segmentation & Edge OverlaysConverts the image to grayscale and evaluates Otsu Threshold (displaying the automatically computed threshold value), Global Threshold, Adaptive Mean, Sobel Gradient, and Laplacian Edges. Results are presented as binary masks and colored overlays with adjustable highlight colors and opacity, alongside Active Pixels, Coverage Ratio, and direct PNG download buttons for both the mask and overlay.

#### End-to-End PipelineLinks the workflow sequentially—Input / Noisy → Restored (Median) → Enhanced (Gamma + CLAHE) → Segmented Overlay—with optional inclusion of the noise-and-median step, live coverage metrics, and a PNG download button for the final pipeline output.

#### Failure Case & MitigationDemonstrates how sensitive detectors (such as Laplacian Edges or unsmoothed gradients) or low C offsets in Adaptive Mean can over-trigger on specular glare or fine-scale noise in unseen images, inflating Coverage Ratio and false positives. It compares the unmitigated result against a mitigated setup using median smoothing, capped CLAHE clip limits, and higher Adaptive C offsets.

---

### 3. Running the DemoInstall streamlit, opencv-python, and numpy, then launch the application with streamlit run app/demo_app.py
