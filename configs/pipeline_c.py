"""
Pipeline C:
Pipeline B -> Opening -> Closing -> Hole Filling
-> Connected Components -> Area Filtering.
"""

import cv2
import numpy as np

from scipy import ndimage

from src.pipeline_b import pipeline_b
from src.morphology import (
    apply_opening,
    apply_closing,
)


KERNEL_SIZE = 3
MIN_COMPONENT_AREA = 200


def pipeline_c(image):
    """
    Run Pipeline B followed by morphological processing.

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
    filtered = np.zeros_like(
        filled,
        dtype=np.uint8
    )

    for label_id in range(1, num_labels):

        area = stats[
            label_id,
            cv2.CC_STAT_AREA
        ]

        if area >= MIN_COMPONENT_AREA:
            filtered[labels == label_id] = 255

    return filtered


def pipeline_c_final(image):
    """Run the final Pipeline C configuration."""

    return pipeline_c(image)

