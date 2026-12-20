"""
Pipeline B:
Gamma Correction -> CLAHE -> Median Filtering -> Otsu.
"""

import cv2
import numpy as np


PIPELINE_B_GAMMA = 0.7


def gamma_correction(image, gamma):
    """Apply gamma correction using a lookup table."""

    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    lookup = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    return cv2.LUT(image, lookup)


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
