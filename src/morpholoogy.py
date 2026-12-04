
import cv2
import numpy as np
from scipy import ndimage


# =========================================================
# 1. Binary Mask Conversion
# =========================================================

def to_binary_mask(mask):
    """
    Convert grayscale mask into binary lesion mask.

    0   = Background
    127 = Ignore / Uncertain
    255 = Lesion

    Returns:
        Binary uint8 mask containing 0 and 1.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a grayscale image.")

    return (mask == 255).astype(np.uint8)


def to_255_mask(binary):
    """Convert binary mask (0/1) into (0/255)."""

    return np.asarray(binary, dtype=np.uint8) * 255


def _restore_ignore_pixels(output, original):
    """Preserve original Ignore pixels (127)."""

    output = np.asarray(output).copy()
    output[np.asarray(original) == 127] = 127

    return output


# =========================================================
# 2. Structuring Element
# =========================================================

def create_kernel(kernel_size=3):
    """
    Create a square structuring element.

    Kernel size must be a positive odd integer.
    """

    if (
        not isinstance(kernel_size, (int, np.integer))
        or kernel_size <= 0
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "Kernel size must be a positive odd integer."
        )

    return np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )


# =========================================================
# 3. NumPy Morphological Operations
# =========================================================

def numpy_morphology(binary, kernel_size=3, operation="erosion"):
    """
    Apply binary erosion or dilation using NumPy only.

    Input:
        Binary image containing 0 and 1.

    Border handling:
        Erosion: outside pixels = 1
        Dilation: outside pixels = 0

    Returns:
        Binary image containing 0 and 1.
    """

    binary = np.asarray(binary)

    if binary.ndim != 2:
        raise ValueError("Input must be a 2D binary mask.")

    if not np.isin(np.unique(binary), [0, 1]).all():
        raise ValueError("Input must contain only 0 and 1.")

    if operation not in ("erosion", "dilation"):
        raise ValueError("Operation must be erosion or dilation.")

    kernel = create_kernel(kernel_size)
    pad = kernel_size // 2

    pad_value = 1 if operation == "erosion" else 0

    padded = np.pad(
        binary,
        pad_width=pad,
        mode="constant",
        constant_values=pad_value
    )

    height, width = binary.shape
    output = np.zeros_like(binary, dtype=np.uint8)

    for i in range(height):
        for j in range(width):

            region = padded[
                i:i + kernel_size,
                j:j + kernel_size
            ]

            if operation == "erosion":
                output[i, j] = np.all(region == 1)

            else:
                output[i, j] = np.any(region == 1)

    return output


def erosion_numpy(mask, kernel_size=3):
    """Apply erosion using NumPy."""

    binary = to_binary_mask(mask)

    result = numpy_morphology(
        binary, kernel_size, "erosion"
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


def dilation_numpy(mask, kernel_size=3):
    """Apply dilation using NumPy."""

    binary = to_binary_mask(mask)

    result = numpy_morphology(
        binary, kernel_size, "dilation"
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


def opening_numpy(mask, kernel_size=3):
    """
    Opening = Erosion followed by Dilation.
    """

    binary = to_binary_mask(mask)

    eroded = numpy_morphology(
        binary, kernel_size, "erosion"
    )

    result = numpy_morphology(
        eroded, kernel_size, "dilation"
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


def closing_numpy(mask, kernel_size=3):
    """
    Closing = Dilation followed by Erosion.
    """

    binary = to_binary_mask(mask)

    dilated = numpy_morphology(
        binary, kernel_size, "dilation"
    )

    result = numpy_morphology(
        dilated, kernel_size, "erosion"
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


# =========================================================
# 4. OpenCV Morphological Operations
# =========================================================

def apply_erosion(mask, kernel_size=3):
    """Apply morphological erosion using OpenCV."""

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.erode(
        binary,
        kernel,
        iterations=1
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


def apply_dilation(mask, kernel_size=3):
    """Apply morphological dilation using OpenCV."""

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.dilate(
        binary,
        kernel,
        iterations=1
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


def apply_opening(mask, kernel_size=3):
    """Apply morphological opening using OpenCV."""

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


def apply_closing(mask, kernel_size=3):
    """Apply morphological closing using OpenCV."""

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return _restore_ignore_pixels(
        to_255_mask(result), mask
    )


# =========================================================
# 5. Connected Components - OpenCV
# =========================================================

def connected_components(mask, connectivity=8):
    """
    Analyze connected components using OpenCV.

    Background is label 0.
    Component count excludes background.

    OpenCV stats include background as the first row.
    """

    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")

    binary = to_binary_mask(mask)

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=connectivity
        )
    )

    areas = stats[1:, cv2.CC_STAT_AREA]

    return {
        "num_components": num_labels - 1,
        "labels": labels,
        "stats": stats,
        "centroids": centroids,
        "largest_area": int(areas.max()) if len(areas) else 0,
        "smallest_area": int(areas.min()) if len(areas) else 0,
        "average_area": float(areas.mean()) if len(areas) else 0.0
    }


# =========================================================
# 6. Connected Components - NumPy
# =========================================================

def connected_components_numpy(mask, connectivity=8):
    """
    Find connected components using NumPy flood fill.

    NumPy stats contain components only (no background row).

    Stats columns:
        left, top, width, height, area
    """

    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")

    binary = to_binary_mask(mask)

    height, width = binary.shape

    labels = np.zeros(
        (height, width),
        dtype=np.int32
    )

    if connectivity == 8:

        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]

    else:

        neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

    current_label = 0

    for row in range(height):
        for col in range(width):

            if (
                binary[row, col] == 0
                or labels[row, col] != 0
            ):
                continue

            current_label += 1
            labels[row, col] = current_label

            stack = [(row, col)]

            while stack:

                r, c = stack.pop()

                for dr, dc in neighbors:

                    nr = r + dr
                    nc = c + dc

                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and binary[nr, nc] == 1
                        and labels[nr, nc] == 0
                    ):

                        labels[nr, nc] = current_label
                        stack.append((nr, nc))

    stats = []
    centroids = []

    for label in range(1, current_label + 1):

        rows, cols = np.where(labels == label)

        left = int(cols.min())
        top = int(rows.min())

        box_width = int(cols.max() - left + 1)
        box_height = int(rows.max() - top + 1)

        area = int(len(rows))

        stats.append([
            left,
            top,
            box_width,
            box_height,
            area
        ])

        centroids.append([
            float(cols.mean()),
            float(rows.mean())
        ])

    stats = np.array(
        stats, dtype=np.int32
    ).reshape(-1, 5)

    centroids = np.array(
        centroids, dtype=np.float64
    ).reshape(-1, 2)

    areas = stats[:, 4]

    return {
        "num_components": current_label,
        "labels": labels,
        "stats": stats,
        "centroids": centroids,
        "largest_area": int(areas.max()) if len(areas) else 0,
        "smallest_area": int(areas.min()) if len(areas) else 0,
        "average_area": float(areas.mean()) if len(areas) else 0.0
    }


# =========================================================
# 7. Hole Filling - SciPy
# =========================================================

def fill_holes(mask):
    """
    Fill enclosed background regions using SciPy.

    Ignore pixels (127) are preserved.

    Returns:
        Mask containing 0, 127 and 255.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a grayscale image.")

    binary = to_binary_mask(mask)

    result = ndimage.binary_fill_holes(binary)

    output = to_255_mask(
        result.astype(np.uint8)
    )

    return _restore_ignore_pixels(output, mask)


# =========================================================
# 8. Hole Filling - NumPy
# =========================================================

def fill_holes_numpy(mask):
    """
    Fill enclosed background regions using NumPy flood fill.

    Uses 4-connectivity for exterior background.

    Ignore pixels (127) are preserved.

    Returns:
        Mask containing 0, 127 and 255.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a grayscale image.")

    binary = to_binary_mask(mask)

    height, width = binary.shape

    if height == 0 or width == 0:
        raise ValueError("Mask cannot be empty.")

    exterior = np.zeros(
        (height, width),
        dtype=bool
    )

    neighbors = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    stack = []

    # Add border background pixels

    for col in range(width):

        if binary[0, col] == 0:
            stack.append((0, col))

        if binary[height - 1, col] == 0:
            stack.append((height - 1, col))

    for row in range(height):

        if binary[row, 0] == 0:
            stack.append((row, 0))

        if binary[row, width - 1] == 0:
            stack.append((row, width - 1))

    # Flood fill exterior background

    while stack:

        row, col = stack.pop()

        if exterior[row, col]:
            continue

        if binary[row, col] == 1:
            continue

        exterior[row, col] = True

        for dr, dc in neighbors:

            nr = row + dr
            nc = col + dc

            if (
                0 <= nr < height
                and 0 <= nc < width
                and not exterior[nr, nc]
                and binary[nr, nc] == 0
            ):

                stack.append((nr, nc))

    # Fill enclosed holes

    result = binary.copy()

    holes = (
        (binary == 0)
        & (~exterior)
    )

    result[holes] = 1

    output = to_255_mask(result)

    return _restore_ignore_pixels(output, mask)


# =========================================================
# 9. Intersection over Union (IoU)
# =========================================================

def calculate_iou(original, processed):
    """
    Calculate Intersection over Union.

    Ground Truth:
        0   = Background
        127 = Ignore / Uncertain
        255 = Lesion

    Prediction:
        0/1 or 0/255

    Pixels where GT == 127 are excluded.

    Returns:
        IoU score between 0 and 1.
    """

    original = np.asarray(original)
    processed = np.asarray(processed)

    if original.ndim != 2 or processed.ndim != 2:
        raise ValueError("Masks must be grayscale images.")

    if original.shape != processed.shape:
        raise ValueError("Mask dimensions must match.")

    # Validate ground truth

    if not np.isin(
        np.unique(original), [0, 127, 255]
    ).all():

        raise ValueError(
            "Ground truth must contain only 0, 127 and 255."
        )

    # Ignore uncertain ground-truth pixels

    valid = original != 127

    # Only 255 represents lesion

    gt = original == 255

    # Validate prediction encoding

    unique_values = np.unique(processed)

    if np.isin(unique_values, [0, 1]).all():

        pred = processed == 1

    elif np.isin(unique_values, [0, 255]).all():

        pred = processed == 255

    else:

        raise ValueError(
            "Prediction must contain only 0/1 or 0/255."
        )

    # Exclude ignored pixels

    gt = gt[valid]
    pred = pred[valid]

    intersection = np.logical_and(
        gt, pred
    ).sum()

    union = np.logical_or(
        gt, pred
    ).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)
