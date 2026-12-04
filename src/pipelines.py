
"""
Classical image segmentation pipelines for Field-PDD.

Pipeline A:
    Grayscale -> Gamma Correction -> Histogram Equalization -> Otsu

Pipeline B:
    Gamma Correction -> CLAHE -> Median Filtering -> Otsu

Pipeline C:
    Pipeline B -> Opening -> Closing -> Hole Filling -> Area Filtering
"""

import cv2
import numpy as np

from scipy import ndimage

from src.morphology import (
    apply_opening,
    apply_closing,
)


# ============================================================
# CONFIGURATION
# ============================================================

PIPELINE_A_GAMMA = 1.2
PIPELINE_B_GAMMA = 0.7

KERNEL_SIZE = 3
MIN_COMPONENT_AREA = 200


# ============================================================
# HELPER: GAMMA CORRECTION
# ============================================================

def gamma_correction(image, gamma):
    """Apply gamma correction using a lookup table."""

    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    lookup = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    return cv2.LUT(image, lookup)


# ============================================================
# PIPELINE A
# ============================================================

def pipeline_a(image):
    """
    Grayscale -> Gamma Correction -> Histogram Equalization -> Otsu.

    Returns a binary mask with values 0 and 255.
    """

    if image is None:
        raise ValueError("Input image cannot be None.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    corrected = gamma_correction(
        gray,
        PIPELINE_A_GAMMA
    )

    enhanced = cv2.equalizeHist(corrected)

    _, prediction = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return prediction


# ============================================================
# PIPELINE B
# ============================================================

def pipeline_b(image):
    """
    Gamma Correction -> CLAHE -> Median Filtering -> Otsu.

    Returns a binary mask with values 0 and 255.
    """

    if image is None:
        raise ValueError("Input image cannot be None.")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    corrected = gamma_correction(
        rgb,
        PIPELINE_B_GAMMA
    )

    lab = cv2.cvtColor(
        corrected,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge((
        enhanced_l,
        a_channel,
        b_channel
    ))

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    gray = cv2.cvtColor(
        enhanced_rgb,
        cv2.COLOR_RGB2GRAY
    )

    filtered = cv2.medianBlur(gray, 5)

    _, prediction = cv2.threshold(
        filtered,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return prediction


# ============================================================
# PIPELINE C
# ============================================================

def pipeline_c(image):
    """
    Pipeline B -> Opening -> Closing -> Hole Filling
    -> Connected Components -> Area Filtering.

    Returns a binary mask with values 0 and 255.
    """

    if image is None:
        raise ValueError("Input image cannot be None.")

    # Step 1: Pipeline B
    prediction = pipeline_b(image)

    mask = (
        (prediction > 0).astype(np.uint8) * 255
    )

    # Step 2: Opening
    opened = apply_opening(
        mask,
        kernel_size=KERNEL_SIZE
    )

    # Step 3: Closing
    closed = apply_closing(
        opened,
        kernel_size=KERNEL_SIZE
    )

    # Step 4: Hole Filling
    binary = np.asarray(closed) == 255
    filled = ndimage.binary_fill_holes(binary)

    filled = filled.astype(np.uint8)

    # Step 5: Connected Components
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            filled,
            connectivity=8
        )
    )

    # Step 6: Area Filtering
    filtered = np.zeros_like(filled, dtype=np.uint8)

    for label_id in range(1, num_labels):

        area = stats[label_id, cv2.CC_STAT_AREA]

        if area >= MIN_COMPONENT_AREA:
            filtered[labels == label_id] = 255

    return filtered * 255


# ============================================================
# FINAL PIPELINE C
# ============================================================

def pipeline_c_final(image):
    """Run the final Pipeline C configuration."""

    return pipeline_c(image)
