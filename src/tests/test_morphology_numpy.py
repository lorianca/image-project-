
import numpy as np
import cv2
from scipy import ndimage

from src import morphology


# =========================================================
# 1. Erosion Test
# =========================================================

def test_erosion():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1

    kernel = np.ones((3, 3), dtype=np.uint8)

    expected = cv2.erode(mask, kernel)
    actual = morphology.erosion_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 2. Dilation Test
# =========================================================

def test_dilation():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[3, 3] = 1

    kernel = np.ones((3, 3), dtype=np.uint8)

    expected = cv2.dilate(mask, kernel)
    actual = morphology.dilation_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 3. Opening Test
# =========================================================

def test_opening():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1

    kernel = np.ones((3, 3), dtype=np.uint8)

    expected = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    actual = morphology.opening_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 4. Closing Test
# =========================================================

def test_closing():
    mask = np.ones((7, 7), dtype=np.uint8)
    mask[3, 3] = 0

    kernel = np.ones((3, 3), dtype=np.uint8)

    expected = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    actual = morphology.closing_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 5. Hole Filling Test
# =========================================================

def test_hole_filling():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1
    mask[3, 3] = 0

    expected = ndimage.binary_fill_holes(
        mask
    ).astype(np.uint8)

    actual = morphology.fill_holes_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 6. Connected Components - 8 Connectivity
# =========================================================

def test_connected_components_8():
    mask = np.array([
        [1, 1, 0, 0, 0],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 1],
        [0, 0, 0, 0, 1]
    ], dtype=np.uint8)

    actual = morphology.connected_components_numpy(
        mask,
        connectivity=8
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    actual_areas = sorted(
        actual["stats"][:, 4].tolist()
    )

    expected_areas = sorted(
        stats[1:, cv2.CC_STAT_AREA].tolist()
    )

    assert actual["num_components"] == count - 1
    assert actual_areas == expected_areas

    actual_boxes = sorted(
        map(tuple, actual["stats"][:, :4].tolist())
    )

    expected_boxes = sorted(
        map(tuple, stats[1:, :4].tolist())
    )

    assert actual_boxes == expected_boxes

    actual_centroids = sorted(
        map(tuple, actual["centroids"].tolist())
    )

    expected_centroids = sorted(
        map(tuple, centroids[1:].tolist())
    )

    np.testing.assert_allclose(
        actual_centroids,
        expected_centroids
    )


# =========================================================
# 7. Connected Components - 4 Connectivity
# =========================================================

def test_connected_components_4():
    mask = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ], dtype=np.uint8)

    actual = morphology.connected_components_numpy(
        mask,
        connectivity=4
    )

    assert actual["num_components"] == 3


# =========================================================
# 8. Empty Mask Test
# =========================================================

def test_empty_connected_components():
    mask = np.zeros((5, 5), dtype=np.uint8)

    actual = morphology.connected_components_numpy(mask)

    assert actual["num_components"] == 0
    assert actual["largest_area"] == 0
    assert actual["smallest_area"] == 0
    assert actual["average_area"] == 0


# =========================================================
# 9. Ignore Pixels Test
# =========================================================

def test_ignore_pixels():
    mask = np.array([
        [0, 0, 0, 0, 0],
        [0, 255, 255, 127, 0],
        [0, 255, 255, 127, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.uint8)

    binary = morphology.to_binary_mask(mask)

    assert np.all(binary[mask == 127] == 0)
    assert np.all(binary[mask == 255] == 1)
    assert np.all(binary[mask == 0] == 0)


# =========================================================
# 10. Invalid Connectivity Test
# =========================================================

def test_invalid_connectivity():
    mask = np.zeros((5, 5), dtype=np.uint8)

    try:
        morphology.connected_components_numpy(
            mask,
            connectivity=6
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid connectivity should raise ValueError"
        )
