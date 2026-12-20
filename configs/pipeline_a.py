
Pipeline A:
Grayscale -> Gamma Correction -> Histogram Equalization -> Otsu
"""

import cv2
import numpy as np


PIPELINE_A_GAMMA = 1.2


def gamma_correction(image, gamma):
    """Apply gamma correction using a lookup table."""

    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    lookup = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    return cv2.LUT(image, lookup)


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
