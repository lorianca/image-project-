
import numpy as np
import cv2
from scipy import ndimage

from src import morphology


def test_erosion():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1

    expected = cv2.erode(mask, np.ones((3, 3), np.uint8))
    actual = morphology.erosion_numpy(mask)

    assert np.array_equal(actual, expected)


def test_dilation():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[3, 3] = 1

    expected = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    actual = morphology.dilation_numpy(mask)

    assert np.array_equal(actual, expected)


def test_opening():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1

    expected = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    actual = morphology.opening_numpy(mask)

    assert np.array_equal(actual, expected)


def test_closing():
    mask = np.ones((7, 7), dtype=np.uint8)
    mask[3, 3] = 0

    expected = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    actual = morphology.closing_numpy(mask)

    assert np.array_equal(actual, expected)


def test_hole_filling():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1
    mask[3, 3] = 0

    expected = ndimage.binary_fill_holes(mask).astype(np.uint8)
    actual = morphology.fill_holes_numpy(mask)

    assert np.array_equal(actual, expected)


def test_connected_components():
    mask = np.array([
        [1, 1, 0, 0, 0],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 1],
        [0, 0, 0, 0, 1]
    ], dtype=np.uint8)

    actual = morphology.connected_components_numpy(
        mask, connectivity=8
    )

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    actual_areas = sorted(actual["stats"][:, 4].tolist())
    expected_areas = sorted(stats[1:, cv2.CC_STAT_AREA].tolist())

    assert actual["num_components"] == count - 1
    assert actual_areas == expected_areas
