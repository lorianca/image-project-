import csv
import os
import time
from datetime import date

import cv2
import numpy as np

# Columns of the shared experiment log
LOG_FIELDS = ["run_id", "date", "author", "pipeline", "stage", "method",
              "parameters", "seed", "time_s", "metric_name", "metric_value"]


def validate_image(image):
    ## Return image as an array raise ValueError unless non-empty 2-D uint8
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError(f"Image must be a non-empty 2D uint8 array, got shape "
                         f"{image.shape} and dtype {image.dtype}.")
    return image


def check_foreground(foreground):
    #Raise ValueError unless ``foreground`` is 'bright' or 'dark'
    if foreground not in ("bright", "dark"):
        raise ValueError("foreground must be 'bright' or 'dark'")


def global_threshold(image, threshold=127, foreground="bright"):
    ##Fixed threshold: ``image > threshold`` (bright) or ``<= threshold`` (dark).
    image = validate_image(image)
    check_foreground(foreground)
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    return (image > threshold if foreground == "bright"
            else image <= threshold).astype(np.uint8)


def otsu_threshold(image):
   
    image = validate_image(image)
    p = np.bincount(image.ravel(), minlength=256) / image.size
    w, m = np.cumsum(p), np.cumsum(p * np.arange(256))
    denom = w * (1 - w)
    score = np.zeros(256)
    ok = denom > 0                         
    # skip t where one class is empty
    score[ok] = (m[-1] * w[ok] - m[ok]) ** 2 / denom[ok]
    return int(np.argmax(score))


def verify_otsu(image):
    ##True if the NumPy Otsu gives OpenCV's threshold and mask
    image = validate_image(image)
    t = otsu_threshold(image)
    cv_t, cv_mask = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return t == int(cv_t) and np.array_equal(global_threshold(image, t), cv_mask)


def trivial_baseline(image, foreground="bright"):
    ##Baseline 1: fixed threshold of 127 on the raw grayscale image
    return global_threshold(image, 127, foreground)


def simple_baseline(image, foreground="bright"):
    ##Baseline 2: Otsu threshold, then one 3 x 3 square opening
    mask = global_threshold(image, otsu_threshold(image), foreground)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def iou(pred, truth):
    ##IoU of two masks (1.0 if both empty) Fallback: use ``metrics.py`` IoU
    pred, truth = np.asarray(pred) > 0, np.asarray(truth) > 0
    if pred.shape != truth.shape:
        raise ValueError("Prediction and ground truth shapes differ.")
    union = np.logical_or(pred, truth).sum()
    return float(np.logical_and(pred, truth).sum() / union) if union else 1.0


def log_run(path, row):
    ##Append one run (dict keyed by ``LOG_FIELDS``) to the CSV, header once
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def measure_baselines(images, masks, foreground="bright", author="", log_path=None,
                      metric=iou, seed=0):
   
    check_foreground(foreground)
    if len(images) != len(masks) or len(images) == 0:
        raise ValueError("Images and masks must have equal non-zero lengths.")
    methods = {
        "trivial_T127"
        : (lambda im: trivial_baseline(im, foreground),
                         {"threshold": 127, "foreground": foreground}),
        "simple_otsu_open3x3"
        : (lambda im: simple_baseline(im, foreground),
                                {"method": "Otsu", "kernel": "3x3",
                                 "foreground": foreground}),
    }
    results = []
    for name, (fn, params) in methods.items():
        start = time.perf_counter()
        scores = [float(metric(fn(im), mk)) for im, mk in zip(images, masks)]
        elapsed = (time.perf_counter() - start) / len(images)
        mean, std = float(np.mean(scores)), float(np.std(scores))
        results.append({"method": name, "mean": mean, "std": std,
                        "per_image": scores})
        if log_path:
            log_run(log_path, {
                "run_id": f"baseline-{name}-{foreground}-{time.time_ns()}",
                "date": date.today().isoformat(), "author": author,
                "pipeline": "baseline", "stage": "segmentation", "method": name,
                "parameters": str(params), "seed": seed, "time_s": round(elapsed, 5),
                "metric_name": "IoU", "metric_value": round(mean, 5)})
    return results


def _self_check():
    ## Otsu vs OpenCV, hand-worked examples, and a guard that foreground is used
    for s in range(30):
        base = np.random.default_rng(s).integers(0, 256, (64, 64))
        img = np.clip(base // (s % 3 + 1) + 20 * s, 0, 255).astype(np.uint8)
        assert verify_otsu(img), f"Otsu differs from OpenCV (seed {s})"
    # 15 pixels = 10, 10 pixels = 90: p0 = 0.6, p1 = 0.4, sigma_b^2 = 0.6*0.4*80^2
    # = 1536 for every t in 10..89; the first maximum is t = 10.
    tiny = np.array([10] * 15 + [90] * 10, dtype=np.uint8).reshape(5, 5)
    assert otsu_threshold(tiny) == 10 and verify_otsu(tiny)
    row = np.array([[100, 127, 128]], dtype=np.uint8)       
    # T = 127 by hand
    assert global_threshold(row, 127, "bright").tolist() == [[0, 0, 1]]
    assert global_threshold(row, 127, "dark").tolist() == [[1, 1, 0]]
    scene = np.full((20, 20), 20, dtype=np.uint8)
    # lone noise pixel
    scene[5, 5] = 200   
    # real object                                     
    scene[10:16, 10:16] = 200                                
    out = simple_baseline(scene)
     # opening keeps object
    assert out[5, 5] == 0 and out[12, 12] == 1  
    # regression: foreground            
    dark = np.full((20, 20), 200, dtype=np.uint8)            
    dark[5:12, 5:12] = 30
    truth = np.zeros((20, 20), dtype=np.uint8)
    truth[5:12, 5:12] = 1
    for fg, want in (("dark", 1.0), ("bright", 0.0)):
        assert [r["mean"] for r in measure_baselines([dark], [truth], fg)] == [want] * 2
    for bad in (np.zeros((4, 4)), np.zeros((4, 4, 3), np.uint8),
                np.zeros((0, 4), np.uint8)):
        try:
            otsu_threshold(bad)
        except ValueError:
            continue
        raise AssertionError("invalid image accepted")
    print("all checks passed: Otsu == OpenCV (30 images), hand examples, opening, "
          "foreground used when scoring, invalid images rejected")

# ============================================================
# ADDITIONAL SEGMENTATION METHODS
# Adaptive Thresholding, Edge Detection, Point and Line Detection
# ============================================================


# -------------------- Adaptive Thresholding --------------------

def adaptive_mean_numpy(gray, block_size=31, C=5, polarity="bright"):
    """Pure NumPy adaptive-mean threshold with replicated-edge padding."""
    a = validate_image(gray)

    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and >=3")

    check_foreground(polarity)

    r = block_size // 2

    padded = np.pad(
        a.astype(np.float64),
        ((r, r), (r, r)),
        mode="edge"
    )

    integral = np.pad(
        padded.cumsum(0).cumsum(1),
        ((1, 0), (1, 0)),
        mode="constant"
    )

    sums = (
        integral[block_size:, block_size:]
        - integral[:-block_size, block_size:]
        - integral[block_size:, :-block_size]
        + integral[:-block_size, :-block_size]
    )

    mean = sums / (block_size * block_size)
    z = a.astype(np.float64)

    if polarity == "bright":
        return (z > mean - float(C)).astype(np.uint8)

    return (z <= mean - float(C)).astype(np.uint8)


def adaptive_mean_opencv(gray, block_size=31, C=5, polarity="bright"):
    """OpenCV adaptive mean threshold."""
    a = validate_image(gray)

    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and >=3")

    check_foreground(polarity)

    typ = (
        cv2.THRESH_BINARY
        if polarity == "bright"
        else cv2.THRESH_BINARY_INV
    )

    result = cv2.adaptiveThreshold(
        a,
        1,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        typ,
        block_size,
        float(C)
    )

    return (result > 0).astype(np.uint8)


# -------------------- Edge Detection Kernels --------------------

_KERNELS = {
    "roberts_x": np.array(
        [[1, 0], [0, -1]], np.float32
    ),

    "roberts_y": np.array(
        [[0, 1], [-1, 0]], np.float32
    ),

    "prewitt_x": np.array(
        [[-1, 0, 1],
         [-1, 0, 1],
         [-1, 0, 1]], np.float32
    ),

    "prewitt_y": np.array(
        [[-1, -1, -1],
         [0, 0, 0],
         [1, 1, 1]], np.float32
    ),

    "sobel_x": np.array(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]], np.float32
    ),

    "sobel_y": np.array(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]], np.float32
    )
}


# -------------------- NumPy Correlation --------------------

def _correlate_numpy(gray, kernel):
    """2D correlation with symmetric padding."""
    a = validate_image(gray).astype(np.float32)

    kh, kw = kernel.shape

    py0, px0 = (kh - 1) // 2, (kw - 1) // 2
    py1, px1 = kh // 2, kw // 2

    padded = np.pad(
        a,
        ((py0, py1), (px0, px1)),
        mode="symmetric"
    )

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (kh, kw)
    )

    return np.einsum(
        "ijkl,kl->ij",
        windows,
        kernel.astype(np.float32),
        optimize=True
    )


# -------------------- Gradient Magnitude --------------------

def gradient_magnitude_numpy(gray, method="sobel"):
    """Calculate gradient magnitude using Roberts, Prewitt or Sobel."""
    validate_image(gray)

    if method not in ("roberts", "prewitt", "sobel"):
        raise ValueError(
            "method must be roberts/prewitt/sobel"
        )

    gx = _correlate_numpy(
        gray,
        _KERNELS[method + "_x"]
    )

    gy = _correlate_numpy(
        gray,
        _KERNELS[method + "_y"]
    )

    return np.hypot(gx, gy)


# -------------------- Laplacian --------------------

def laplacian_numpy(gray):
    """Calculate Laplacian response."""
    validate_image(gray)

    kernel = np.array(
        [[0, 1, 0],
         [1, -4, 1],
         [0, 1, 0]],
        np.float32
    )

    return _correlate_numpy(gray, kernel)


# -------------------- Edge Mask --------------------

def edge_mask(
    gray,
    method="sobel",
    percentile=85,
    canny_low=50,
    canny_high=150
):
    """Generate binary edge mask."""

    a = validate_image(gray)

    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")

    if canny_low < 0 or canny_high < canny_low:
        raise ValueError("Invalid Canny thresholds")

    if method in ("sobel", "prewitt", "roberts"):

        response = gradient_magnitude_numpy(a, method)

        return (
            response >= np.percentile(response, percentile)
        ).astype(np.uint8)

    if method == "laplacian":

        response = np.abs(laplacian_numpy(a))

        return (
            response >= np.percentile(response, percentile)
        ).astype(np.uint8)

    if method == "log":

        smoothed = cv2.GaussianBlur(
            a,
            (0, 0),
            1.0,
            borderType=cv2.BORDER_REFLECT
        )

        response = np.abs(
            cv2.Laplacian(
                smoothed,
                cv2.CV_32F,
                ksize=3,
                borderType=cv2.BORDER_REFLECT
            )
        )

        return (
            response >= np.percentile(response, percentile)
        ).astype(np.uint8)

    if method == "canny":

        return (
            cv2.Canny(a, canny_low, canny_high) > 0
        ).astype(np.uint8)

    raise ValueError("Unsupported edge method")


# -------------------- Point Detection --------------------

def point_mask(gray, threshold=200):
    """Detect bright point candidates."""
    a = validate_image(gray)

    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")

    return (a >= threshold).astype(np.uint8)


# -------------------- Line Detection --------------------

def line_mask(gray, orientation="horizontal", threshold=0):
    """Detect line candidates using morphological top-hat."""

    a = validate_image(gray)

    kernels = {
        "horizontal": cv2.getStructuringElement(
            cv2.MORPH_RECT, (9, 1)
        ),

        "vertical": cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, 9)
        ),

        "diagonal45": np.eye(9, dtype=np.uint8),

        "diagonal135": np.fliplr(
            np.eye(9, dtype=np.uint8)
        )
    }

    if orientation not in kernels:
        raise ValueError("Unknown orientation")

    if threshold < 0:
        raise ValueError("threshold must be >= 0")

    response = cv2.morphologyEx(
        a,
        cv2.MORPH_TOPHAT,
        kernels[orientation]
    )

    return (response > threshold).astype(np.uint8)


# -------------------- Hand Worked Otsu Example --------------------

def hand_worked_otsu_example():
    """Check Otsu using a small hand-worked example."""

    x = np.array(
        [10] * 15 + [90] * 10,
        dtype=np.uint8
    ).reshape(5, 5)

    t = otsu_threshold(x)

    return {
        "class_probabilities": (0.6, 0.4),
        "between_class_variance": 1536.0,
        "expected_threshold": 10,
        "computed_threshold": t,
        "passed": t == 10
    }


# -------------------- Implementation Comparison --------------------

def compare_implementations(seed=281):
    """Compare NumPy implementations with OpenCV."""

    rng = np.random.default_rng(seed)

    a = rng.integers(
        0, 256,
        (64, 64),
        dtype=np.uint8
    )

    # Otsu comparison
    tn = otsu_threshold(a)

    tc, _ = cv2.threshold(
        a,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Adaptive threshold comparison
    an = adaptive_mean_numpy(a, 11, 5)
    ac = adaptive_mean_opencv(a, 11, 5)

    # Sobel comparison
    gx = gradient_magnitude_numpy(a, "sobel")

    gx_ref = cv2.magnitude(
        cv2.Sobel(
            a, cv2.CV_32F, 1, 0,
            ksize=3,
            borderType=cv2.BORDER_REFLECT
        ),

        cv2.Sobel(
            a, cv2.CV_32F, 0, 1,
            ksize=3,
            borderType=cv2.BORDER_REFLECT
        )
    )

    return {
        "otsu_exact": bool(tn == int(tc)),
        "otsu_numpy": tn,
        "otsu_opencv": int(tc),

        "adaptive_pixel_agreement": float(
            np.mean(an == ac)
        ),

        "sobel_max_abs_difference": float(
            np.max(np.abs(gx - gx_ref))
        )
    }


# ============================================================
# ADDITIONAL SEGMENTATION METHODS
# Adaptive Thresholding, Edge Detection, Point and Line Detection
# ============================================================


# -------------------- Adaptive Thresholding --------------------

def adaptive_mean_numpy(gray, block_size=31, C=5, polarity="bright"):
    """Pure NumPy adaptive-mean threshold with replicated-edge padding."""
    a = validate_image(gray)

    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and >=3")

    check_foreground(polarity)

    r = block_size // 2

    padded = np.pad(
        a.astype(np.float64),
        ((r, r), (r, r)),
        mode="edge"
    )

    integral = np.pad(
        padded.cumsum(0).cumsum(1),
        ((1, 0), (1, 0)),
        mode="constant"
    )

    sums = (
        integral[block_size:, block_size:]
        - integral[:-block_size, block_size:]
        - integral[block_size:, :-block_size]
        + integral[:-block_size, :-block_size]
    )

    mean = sums / (block_size * block_size)
    z = a.astype(np.float64)

    if polarity == "bright":
        return (z > mean - float(C)).astype(np.uint8)

    return (z <= mean - float(C)).astype(np.uint8)


def adaptive_mean_opencv(gray, block_size=31, C=5, polarity="bright"):
    """OpenCV adaptive mean threshold."""
    a = validate_image(gray)

    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and >=3")

    check_foreground(polarity)

    typ = (
        cv2.THRESH_BINARY
        if polarity == "bright"
        else cv2.THRESH_BINARY_INV
    )

    result = cv2.adaptiveThreshold(
        a,
        1,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        typ,
        block_size,
        float(C)
    )

    return (result > 0).astype(np.uint8)


# -------------------- Edge Detection Kernels --------------------

_KERNELS = {
    "roberts_x": np.array(
        [[1, 0], [0, -1]], np.float32
    ),

    "roberts_y": np.array(
        [[0, 1], [-1, 0]], np.float32
    ),

    "prewitt_x": np.array(
        [[-1, 0, 1],
         [-1, 0, 1],
         [-1, 0, 1]], np.float32
    ),

    "prewitt_y": np.array(
        [[-1, -1, -1],
         [0, 0, 0],
         [1, 1, 1]], np.float32
    ),

    "sobel_x": np.array(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]], np.float32
    ),

    "sobel_y": np.array(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]], np.float32
    )
}


# -------------------- NumPy Correlation --------------------

def _correlate_numpy(gray, kernel):
    """2D correlation with symmetric padding."""
    a = validate_image(gray).astype(np.float32)

    kh, kw = kernel.shape

    py0, px0 = (kh - 1) // 2, (kw - 1) // 2
    py1, px1 = kh // 2, kw // 2

    padded = np.pad(
        a,
        ((py0, py1), (px0, px1)),
        mode="symmetric"
    )

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (kh, kw)
    )

    return np.einsum(
        "ijkl,kl->ij",
        windows,
        kernel.astype(np.float32),
        optimize=True
    )


# -------------------- Gradient Magnitude --------------------

def gradient_magnitude_numpy(gray, method="sobel"):
    """Calculate gradient magnitude using Roberts, Prewitt or Sobel."""
    validate_image(gray)

    if method not in ("roberts", "prewitt", "sobel"):
        raise ValueError(
            "method must be roberts/prewitt/sobel"
        )

    gx = _correlate_numpy(
        gray,
        _KERNELS[method + "_x"]
    )

    gy = _correlate_numpy(
        gray,
        _KERNELS[method + "_y"]
    )

    return np.hypot(gx, gy)


# -------------------- Laplacian --------------------

def laplacian_numpy(gray):
    """Calculate Laplacian response."""
    validate_image(gray)

    kernel = np.array(
        [[0, 1, 0],
         [1, -4, 1],
         [0, 1, 0]],
        np.float32
    )

    return _correlate_numpy(gray, kernel)


# -------------------- Edge Mask --------------------

def edge_mask(
    gray,
    method="sobel",
    percentile=85,
    canny_low=50,
    canny_high=150
):
    """Generate binary edge mask."""

    a = validate_image(gray)

    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")

    if canny_low < 0 or canny_high < canny_low:
        raise ValueError("Invalid Canny thresholds")

    if method in ("sobel", "prewitt", "roberts"):

        response = gradient_magnitude_numpy(a, method)

        return (
            response >= np.percentile(response, percentile)
        ).astype(np.uint8)

    if method == "laplacian":

        response = np.abs(laplacian_numpy(a))

        return (
            response >= np.percentile(response, percentile)
        ).astype(np.uint8)

    if method == "log":

        smoothed = cv2.GaussianBlur(
            a,
            (0, 0),
            1.0,
            borderType=cv2.BORDER_REFLECT
        )

        response = np.abs(
            cv2.Laplacian(
                smoothed,
                cv2.CV_32F,
                ksize=3,
                borderType=cv2.BORDER_REFLECT
            )
        )

        return (
            response >= np.percentile(response, percentile)
        ).astype(np.uint8)

    if method == "canny":

        return (
            cv2.Canny(a, canny_low, canny_high) > 0
        ).astype(np.uint8)

    raise ValueError("Unsupported edge method")


# -------------------- Point Detection --------------------

def point_mask(gray, threshold=200):
    """Detect bright point candidates."""
    a = validate_image(gray)

    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")

    return (a >= threshold).astype(np.uint8)


# -------------------- Line Detection --------------------

def line_mask(gray, orientation="horizontal", threshold=0):
    """Detect line candidates using morphological top-hat."""

    a = validate_image(gray)

    kernels = {
        "horizontal": cv2.getStructuringElement(
            cv2.MORPH_RECT, (9, 1)
        ),

        "vertical": cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, 9)
        ),

        "diagonal45": np.eye(9, dtype=np.uint8),

        "diagonal135": np.fliplr(
            np.eye(9, dtype=np.uint8)
        )
    }

    if orientation not in kernels:
        raise ValueError("Unknown orientation")

    if threshold < 0:
        raise ValueError("threshold must be >= 0")

    response = cv2.morphologyEx(
        a,
        cv2.MORPH_TOPHAT,
        kernels[orientation]
    )

    return (response > threshold).astype(np.uint8)


# -------------------- Hand Worked Otsu Example --------------------

def hand_worked_otsu_example():
    """Check Otsu using a small hand-worked example."""

    x = np.array(
        [10] * 15 + [90] * 10,
        dtype=np.uint8
    ).reshape(5, 5)

    t = otsu_threshold(x)

    return {
        "class_probabilities": (0.6, 0.4),
        "between_class_variance": 1536.0,
        "expected_threshold": 10,
        "computed_threshold": t,
        "passed": t == 10
    }


# -------------------- Implementation Comparison --------------------

def compare_implementations(seed=281):
    """Compare NumPy implementations with OpenCV."""

    rng = np.random.default_rng(seed)

    a = rng.integers(
        0, 256,
        (64, 64),
        dtype=np.uint8
    )

    # Otsu comparison
    tn = otsu_threshold(a)

    tc, _ = cv2.threshold(
        a,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Adaptive threshold comparison
    an = adaptive_mean_numpy(a, 11, 5)
    ac = adaptive_mean_opencv(a, 11, 5)

    # Sobel comparison
    gx = gradient_magnitude_numpy(a, "sobel")

    gx_ref = cv2.magnitude(
        cv2.Sobel(
            a, cv2.CV_32F, 1, 0,
            ksize=3,
            borderType=cv2.BORDER_REFLECT
        ),

        cv2.Sobel(
            a, cv2.CV_32F, 0, 1,
            ksize=3,
            borderType=cv2.BORDER_REFLECT
        )
    )

    return {
        "otsu_exact": bool(tn == int(tc)),
        "otsu_numpy": tn,
        "otsu_opencv": int(tc),

        "adaptive_pixel_agreement": float(
            np.mean(an == ac)
        ),

        "sobel_max_abs_difference": float(
            np.max(np.abs(gx - gx_ref))
        )
    }


if __name__ == "__main__":
    _self_check()
