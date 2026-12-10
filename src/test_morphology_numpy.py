
import numpy as np
import cv2
from scipy import ndimage

from src import morphology


# =========================================================
# 1. Erosion Test
# =========================================================

def test_erosion():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 255
import numpy as np
import cv2
from scipy import ndimage

from src import morphology


# =========================================================
# 1. Erosion Test
# =========================================================

def test_erosion():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 255

    expected = cv2.erode(
        (mask == 255).astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.erosion_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 2. Dilation Test
# =========================================================

def test_dilation():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[3, 3] = 255

    expected = cv2.dilate(
        (mask == 255).astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.dilation_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 3. Opening Test
# =========================================================

def test_opening():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 255

    expected = cv2.morphologyEx(
        (mask == 255).astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.opening_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 4. Closing Test
# =========================================================

def test_closing():
    mask = np.ones((7, 7), dtype=np.uint8) * 255
    mask[3, 3] = 0

    expected = cv2.morphologyEx(
        (mask == 255).astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.closing_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 5. Hole Filling Test
# =========================================================

def test_hole_filling():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 255
    mask[3, 3] = 0

    expected = ndimage.binary_fill_holes(
        mask == 255
    ).astype(np.uint8) * 255

    actual = morphology.fill_holes_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 6. Connected Components - 8 Connectivity
# =========================================================

def test_connected_components_8():
    mask = np.array([
        [255, 255, 0, 0, 0],
        [255, 255, 0, 255, 0],
        [0, 0, 0, 255, 0],
        [255, 0, 0, 0, 255],
        [0, 0, 0, 0, 255]
    ], dtype=np.uint8)

    actual = morphology.connected_components_numpy(
        mask,
        connectivity=8
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            (mask == 255).astype(np.uint8),
            connectivity=8
        )
    )

    assert actual["num_components"] == count - 1

    actual_areas = sorted(
        actual["stats"][:, 4].tolist()
    )

    expected_areas = sorted(
        stats[1:, cv2.CC_STAT_AREA].tolist()
    )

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
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255]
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


# =========================================================
# 11. NumPy vs OpenCV Morphology
# =========================================================

def test_numpy_vs_opencv_morphology():

    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 255

    operations = [
        (morphology.erosion_numpy, morphology.apply_erosion),
        (morphology.dilation_numpy, morphology.apply_dilation),
        (morphology.opening_numpy, morphology.apply_opening),
        (morphology.closing_numpy, morphology.apply_closing)
    ]

    for numpy_function, opencv_function in operations:

        expected = opencv_function(mask, kernel_size=3)
        actual = numpy_function(mask, kernel_size=3)

        assert np.array_equal(actual, expected)


# =========================================================
# 12. Ignore Pixels Preservation
# =========================================================

def test_ignore_pixels_preserved():

    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    mask[3, 3] = 127

    operations = [
        morphology.erosion_numpy,
        morphology.dilation_numpy,
        morphology.opening_numpy,
        morphology.closing_numpy,
        morphology.apply_erosion,
        morphology.apply_dilation,
        morphology.apply_opening,
        morphology.apply_closing,
        morphology.fill_holes,
        morphology.fill_holes_numpy
    ]

    for operation in operations:

        result = operation(mask)

        assert np.all(result[mask == 127] == 127)


# =========================================================
# 13. Invalid Kernel Size
# =========================================================

def test_invalid_kernel_size():

    for size in (0, -1, 2, 4):

        try:
            morphology.create_kernel(size)

        except ValueError:
            pass

        else:
            raise AssertionError(
                f"Invalid kernel size accepted: {size}"
            )


# =========================================================
# 14. Calculate IoU Test
# =========================================================

def test_calculate_iou():

    gt = np.array([
        [255, 255, 0],
        [255, 0, 0],
        [0, 0, 0]
    ], dtype=np.uint8)

    pred = np.array([
        [255, 255, 0],
        [0, 255, 0],
        [0, 0, 0]
    ], dtype=np.uint8)

    result = morphology.calculate_iou(gt, pred)

    assert result == 0.5


# =========================================================
# 15. Calculate IoU - Ignore Pixels
# =========================================================

def test_calculate_iou_ignore():

    gt = np.array([
        [255, 127],
        [0, 0]
    ], dtype=np.uint8)

    pred = np.array([
        [255, 0],
        [255, 0]
    ], dtype=np.uint8)

    result = morphology.calculate_iou(gt, pred)

    assert result == 0.5


# =========================================================
# 16. Calculate IoU - Empty Masks
# =========================================================

def test_calculate_iou_empty():

    gt = np.zeros((3, 3), dtype=np.uint8)
    pred = np.zeros((3, 3), dtype=np.uint8)

    result = morphology.calculate_iou(gt, pred)

    assert result == 1.0


# =========================================================
# 17. Calculate IoU - Invalid Shape
# =========================================================

def test_calculate_iou_invalid_shape():

    gt = np.zeros((3, 3), dtype=np.uint8)
    pred = np.zeros((4, 4), dtype=np.uint8)

    try:
        morphology.calculate_iou(gt, pred)

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Different shapes should raise ValueError"
        )


# =========================================================
# 18. Invalid Mask Values
# =========================================================

def test_invalid_mask_values():

    mask = np.array([
        [0, 255],
        [127, 100]
    ], dtype=np.uint8)

    try:
        morphology.to_binary_mask(mask)

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Invalid mask values should raise ValueError"
        )
        
# =========================================================
# 14. IoU Test
# =========================================================

def test_calculate_iou():

    gt = np.array([
        [255, 255, 0],
        [255, 0, 0],
        [0, 0, 0]
    ], dtype=np.uint8)

    pred = np.array([
        [255, 255, 0],
        [0, 255, 0],
        [0, 0, 0]
    ], dtype=np.uint8)

    result = morphology.calculate_iou(gt, pred)

    assert result == 0.5


# =========================================================
# 15. IoU with Ignore Pixels
# =========================================================

def test_calculate_iou_ignore():

    gt = np.array([
        [255, 127],
        [0, 0]
    ], dtype=np.uint8)

    pred = np.array([
        [255, 0],
        [255, 0]
    ], dtype=np.uint8)

    result = morphology.calculate_iou(gt, pred)

    assert result == 0.5


# =========================================================
# 16. IoU Empty Masks
# =========================================================

def test_calculate_iou_empty():

    gt = np.zeros((3, 3), dtype=np.uint8)
    pred = np.zeros((3, 3), dtype=np.uint8)

    result = morphology.calculate_iou(gt, pred)

    assert result == 1.0


# =========================================================
# 17. IoU Invalid Shape
# =========================================================

def test_calculate_iou_invalid_shape():

    gt = np.zeros((3, 3), dtype=np.uint8)
    pred = np.zeros((4, 4), dtype=np.uint8)

    try:
        morphology.calculate_iou(gt, pred)

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Different shapes should raise ValueError"
        )



    expected = cv2.erode(
        (mask == 255).astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.erosion_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 2. Dilation Test
# =========================================================

def test_dilation():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[3, 3] = 255

    expected = cv2.dilate(
        (mask == 255).astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.dilation_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 3. Opening Test
# =========================================================

def test_opening():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 255

    expected = cv2.morphologyEx(
        (mask == 255).astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.opening_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 4. Closing Test
# =========================================================

def test_closing():
    mask = np.ones((7, 7), dtype=np.uint8) * 255
    mask[3, 3] = 0

    expected = cv2.morphologyEx(
        (mask == 255).astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8)
    ) * 255

    actual = morphology.closing_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 5. Hole Filling Test
# =========================================================

def test_hole_filling():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 255
    mask[3, 3] = 0

    expected = ndimage.binary_fill_holes(
        mask == 255
    ).astype(np.uint8) * 255

    actual = morphology.fill_holes_numpy(mask)

    assert np.array_equal(actual, expected)


# =========================================================
# 6. Connected Components - 8 Connectivity
# =========================================================

def test_connected_components_8():
    mask = np.array([
        [255, 255, 0, 0, 0],
        [255, 255, 0, 255, 0],
        [0, 0, 0, 255, 0],
        [255, 0, 0, 0, 255],
        [0, 0, 0, 0, 255]
    ], dtype=np.uint8)

    actual = morphology.connected_components_numpy(
        mask,
        connectivity=8
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            (mask == 255).astype(np.uint8),
            connectivity=8
        )
    )

    # Compare component count
    assert actual["num_components"] == count - 1

    # Compare areas
    actual_areas = sorted(
        actual["stats"][:, 4].tolist()
    )

    expected_areas = sorted(
        stats[1:, cv2.CC_STAT_AREA].tolist()
    )

    assert actual_areas == expected_areas

    # Compare bounding boxes
    actual_boxes = sorted(
        map(tuple, actual["stats"][:, :4].tolist())
    )

    expected_boxes = sorted(
        map(tuple, stats[1:, :4].tolist())
    )

    assert actual_boxes == expected_boxes

    # Compare centroids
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
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255]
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


# =========================================================
# 11. NumPy vs OpenCV Morphology
# =========================================================

def test_numpy_vs_opencv_morphology():

    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 255

    operations = [
        (
            morphology.erosion_numpy,
            morphology.apply_erosion
        ),
        (
            morphology.dilation_numpy,
            morphology.apply_dilation
        ),
        (
            morphology.opening_numpy,
            morphology.apply_opening
        ),
        (
            morphology.closing_numpy,
            morphology.apply_closing
        )
    ]

    for numpy_function, opencv_function in operations:

        expected = opencv_function(mask, kernel_size=3)
        actual = numpy_function(mask, kernel_size=3)

        assert np.array_equal(actual, expected)


# =========================================================
# 12. Ignore Pixels Preservation
# =========================================================

def test_ignore_pixels_preserved():

    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    mask[3, 3] = 127

    operations = [
        morphology.erosion_numpy,
        morphology.dilation_numpy,
        morphology.opening_numpy,
        morphology.closing_numpy,
        morphology.apply_erosion,
        morphology.apply_dilation,
        morphology.apply_opening,
        morphology.apply_closing,
        morphology.fill_holes,
        morphology.fill_holes_numpy
    ]

    for operation in operations:

        result = operation(mask)

        assert np.all(result[mask == 127] == 127)


# =========================================================
# 13. Invalid Kernel Size
# =========================================================

def test_invalid_kernel_size():

    for size in (0, -1, 2, 4):

        try:
            morphology.create_kernel(size)

        except ValueError:
            pass

        else:
            raise AssertionError(
                f"Invalid kernel size accepted: {size}"
            )
