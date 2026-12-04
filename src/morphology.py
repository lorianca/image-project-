
import cv2
import numpy as np
from scipy import ndimage


# =========================================================
# 1. Binary Mask Conversion
# =========================================================

def to_binary_mask(mask):
    """
    Extract lesion pixels only.

    Pixel values:
        0   = Background
        127 = Ignore / Uncertain
        255 = Lesion / Foreground

    Returns:
        Binary mask with values 0 and 1.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a grayscale image.")

    return (mask == 255).astype(np.uint8)


def to_255_mask(binary):
    """
    Convert binary mask (0/1) to standard mask (0/255).
    """

    return np.asarray(binary, dtype=np.uint8) * 255


# =========================================================
# 2. Connected Components Analysis
# =========================================================

def connected_components(mask, connectivity=8):
    """
    Analyze connected components in a binary lesion mask.

    Args:
        mask: Original grayscale mask.
        connectivity: 4 or 8 connectivity.

    Returns:
        Dictionary containing component statistics.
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

    # Exclude background label (0)
    areas = stats[1:, cv2.CC_STAT_AREA]

    return {
        "num_components": len(areas),
        "labels": labels,
        "stats": stats,
        "centroids": centroids,
        "largest_area": int(areas.max()) if len(areas) else 0,
        "smallest_area": int(areas.min()) if len(areas) else 0,
        "average_area": float(areas.mean()) if len(areas) else 0
    }


# =========================================================
# 3. Structuring Element
# =========================================================

def create_kernel(kernel_size=3):
    """
    Create a square structuring element.

    Args:
        kernel_size: Positive odd integer.

    Returns:
        Square uint8 kernel.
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
# 4. NumPy Morphological Implementations
# =========================================================

def _numpy_binary_operation(binary, kernel_size, operation):
    """
    Apply binary erosion or dilation using NumPy only.
    Outside-image pixels:
        Erosion: 1
        Dilation: 0
    """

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

            elif operation == "dilation":
                output[i, j] = np.any(region == 1)

    return output


def erosion_numpy(mask, kernel_size=3):
    """Apply erosion using NumPy."""

    mask = np.asarray(mask)
    binary = to_binary_mask(mask)

    result = _numpy_binary_operation(
        binary, kernel_size, "erosion"
    )

    output = to_255_mask(result)
    output[mask == 127] = 127

    return output


def dilation_numpy(mask, kernel_size=3):
    """Apply dilation using NumPy."""

    mask = np.asarray(mask)
    binary = to_binary_mask(mask)

    result = _numpy_binary_operation(
        binary, kernel_size, "dilation"
    )

    output = to_255_mask(result)
    output[mask == 127] = 127

    return output


def opening_numpy(mask, kernel_size=3):
    """Opening = Erosion followed by Dilation."""

    mask = np.asarray(mask)
    binary = to_binary_mask(mask)

    eroded = _numpy_binary_operation(
        binary, kernel_size, "erosion"
    )

    result = _numpy_binary_operation(
        eroded, kernel_size, "dilation"
    )

    output = to_255_mask(result)
    output[mask == 127] = 127

    return output


def closing_numpy(mask, kernel_size=3):
    """Closing = Dilation followed by Erosion."""

    mask = np.asarray(mask)
    binary = to_binary_mask(mask)

    dilated = _numpy_binary_operation(
        binary, kernel_size, "dilation"
    )

    result = _numpy_binary_operation(
        dilated, kernel_size, "erosion"
    )

    output = to_255_mask(result)
    output[mask == 127] = 127

    return output

# =========================================================
# 4. Morphological Erosion
# =========================================================

def apply_erosion(mask, kernel_size=3):
    """
    Apply morphological erosion.

    Erosion shrinks foreground regions.
    """

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.erode(
        binary,
        kernel,
        iterations=1
    )

    output = to_255_mask(result)

    # Preserve Ignore pixels
    output[np.asarray(mask) == 127] = 127

    return output


# =========================================================
# 5. Morphological Dilation
# =========================================================

def apply_dilation(mask, kernel_size=3):
    """
    Apply morphological dilation.

    Dilation expands foreground regions.
    """

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.dilate(
        binary,
        kernel,
        iterations=1
    )

    output = to_255_mask(result)

    # Preserve Ignore pixels
    output[np.asarray(mask) == 127] = 127

    return output


# =========================================================
# 6. Morphological Opening
# =========================================================

def apply_opening(mask, kernel_size=3):
    """
    Apply morphological opening.

    Opening = Erosion followed by Dilation.

    It helps remove small foreground regions.
    """

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    output = to_255_mask(result)

    # Preserve Ignore pixels
    output[np.asarray(mask) == 127] = 127

    return output


# =========================================================
# 7. Morphological Closing
# =========================================================

def apply_closing(mask, kernel_size=3):
    """
    Apply morphological closing.

    Closing = Dilation followed by Erosion.

    It helps fill small gaps inside foreground regions.
    """

    binary = to_binary_mask(mask)
    kernel = create_kernel(kernel_size)

    result = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    output = to_255_mask(result)

    # Preserve Ignore pixels
    output[np.asarray(mask) == 127] = 127

    return output


# =========================================================
# 8. Hole Filling
# =========================================================

def fill_holes(mask):
    """
    Fill enclosed background holes inside lesion regions.

    Ignore pixels (127) are preserved.

    Returns:
        Mask with values 0, 127, and 255.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a grayscale image.")

    binary = (mask == 255)

    result = ndimage.binary_fill_holes(binary)

    output = to_255_mask(result.astype(np.uint8))

    # Preserve uncertain pixels
    output[mask == 127] = 127

    return output


# =========================================================
# 9. Intersection over Union (IoU)
# =========================================================

def calculate_iou(original, processed):
    """
    Calculate Intersection over Union (IoU).

    Ground-truth rules:
        0   = Background
        127 = Ignore / Uncertain
        255 = Lesion

    Ignore pixels (127) are excluded from evaluation.

    Predictions can be encoded as:
        0/1 or 0/255.

    Returns:
        IoU score between 0 and 1.
    """

    original = np.asarray(original)
    processed = np.asarray(processed)

    if original.ndim != 2 or processed.ndim != 2:
        raise ValueError("Masks must be grayscale images.")

    if original.shape != processed.shape:
        raise ValueError("Mask dimensions must match.")

    # Ignore uncertain ground-truth pixels
    valid = original != 127

    # Ground-truth lesion pixels
    gt = original == 255

    # Validate and convert predictions to binary
    unique_values = np.unique(processed)

    if np.isin(unique_values, [0, 1]).all():
        pred = processed == 1

    elif np.isin(unique_values, [0, 255]).all():
        pred = processed == 255

    else:
        raise ValueError(
            "Prediction must contain only 0/1 or 0/255 values."
        )

    # Evaluate only valid ground-truth pixels
    gt = gt[valid]
    pred = pred[valid]

    intersection = np.logical_and(
        gt, pred
    ).sum()

    union = np.logical_or(
        gt, pred
    ).sum()

    return (
        float(intersection / union)
        if union > 0
        else 1.0
    )

# =========================================================
# NumPy Morphological Implementations
# =========================================================

def numpy_morphology(binary, kernel_size=3, operation="erosion"):

    binary = np.asarray(binary, dtype=np.uint8)

    if binary.ndim != 2:
        raise ValueError("Input must be a 2D binary mask.")

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer.")

    if operation not in ("erosion", "dilation"):
        raise ValueError("Invalid operation.")

    pad = kernel_size // 2
    pad_value = 1 if operation == "erosion" else 0

    padded = np.pad(
        binary,
        pad,
        mode="constant",
        constant_values=pad_value
    )

    height, width = binary.shape
    output = np.zeros_like(binary)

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
    binary = to_binary_mask(mask)
    return numpy_morphology(binary, kernel_size, "erosion")


def dilation_numpy(mask, kernel_size=3):
    binary = to_binary_mask(mask)
    return numpy_morphology(binary, kernel_size, "dilation")


def opening_numpy(mask, kernel_size=3):
    eroded = erosion_numpy(mask, kernel_size)
    return numpy_morphology(eroded, kernel_size, "dilation")


def closing_numpy(mask, kernel_size=3):
    dilated = dilation_numpy(mask, kernel_size)
    return numpy_morphology(dilated, kernel_size, "erosion")
    
# =========================================================
# NumPy Connected Components
# =========================================================

def connected_components_numpy(mask, connectivity=8):
    """
    Find connected components using NumPy and flood fill.

    Args:
        mask: Original grayscale mask.
        connectivity: 4 or 8.

    Returns:
        Dictionary containing component statistics.
    """

    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")

    binary = to_binary_mask(mask)

    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)

    if connectivity == 8:
        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
    else:
        neighbors = [
            (-1, 0), (1, 0),
            (0, -1), (0, 1)
        ]

    current_label = 0

    # Scan the image
    for row in range(height):
        for col in range(width):

            if binary[row, col] == 0 or labels[row, col] != 0:
                continue

            current_label += 1
            labels[row, col] = current_label

            stack = [(row, col)]

            # Flood fill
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

    # Calculate component statistics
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
            left, top, box_width, box_height, area
        ])

        centroids.append([
            float(cols.mean()),
            float(rows.mean())
        ])

    stats = np.array(stats, dtype=np.int32).reshape(-1, 5)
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
        "average_area": float(areas.mean()) if len(areas) else 0
    }
    
# =========================================================
# NumPy Hole Filling
# =========================================================

def fill_holes_numpy(mask):
    """
    Fill enclosed background regions using NumPy only.

    Background connected to the image border is preserved.
    Enclosed background regions are filled.
    """

    binary = to_binary_mask(mask)

    if binary.ndim != 2:
        raise ValueError("Mask must be a grayscale image.")

    height, width = binary.shape

    # Track background pixels connected to the border
    exterior = np.zeros_like(binary, dtype=bool)

    # 4-connectivity, matching scipy.ndimage default
    neighbors = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    stack = []

    # Add background pixels on all image borders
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

    # Fill background pixels not connected to the border
    result = binary.copy()
    holes = (binary == 0) & (~exterior)
    result[holes] = 1

    return result.astype(np.uint8)


