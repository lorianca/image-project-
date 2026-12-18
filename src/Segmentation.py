import csv
import os
import time
from datetime import date

import cv2
import numpy as np

from metrics import iou

LOG_FIELDS = ["run_id", "date", "author", "pipeline", "stage", "method",
              "parameters", "seed", "time_s", "metric_name", "metric_value"]


def validate_image(image):
    """Return image as an array; raise ValueError unless non-empty 2-D uint8."""
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError(f"Image must be a non-empty 2D uint8 array, got shape "
                         f"{image.shape} and dtype {image.dtype}.")
    return image


def check_foreground(foreground):
    """Raise ValueError unless ``foreground`` is 'bright' or 'dark'."""
    if foreground not in ("bright", "dark"):
        raise ValueError("foreground must be 'bright' or 'dark'")


def global_threshold(image, threshold=127, foreground="bright"):
    
    image = validate_image(image)
    check_foreground(foreground)
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    return (image > threshold if foreground == "bright"
            else image <= threshold).astype(np.uint8)


def otsu_threshold(image):
    """NumPy Otsu: the t that maximizes the between-class variance."""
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
    """True if the NumPy Otsu gives OpenCV's threshold and mask."""
    image = validate_image(image)
    t = otsu_threshold(image)
    cv_t, cv_mask = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return t == int(cv_t) and np.array_equal(global_threshold(image, t), cv_mask)


def trivial_baseline(image, foreground="bright"):
    """Baseline 1: fixed threshold of 127 on the raw grayscale image."""
    return global_threshold(image, 127, foreground)


def simple_baseline(image, foreground="bright"):
    """Baseline 2: Otsu threshold, then one 3 x 3 square opening."""
    mask = global_threshold(image, otsu_threshold(image), foreground)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))




def log_run(path, row):
    """Append one run (dict keyed by ``LOG_FIELDS``) to the CSV, header once."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def measure_baselines(images, masks, foreground="bright", author="", log_path=None,
                      metric=iou, seed=0):
    """Score both baselines on development images and optionally log them."""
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
    """Otsu vs OpenCV, hand-worked examples, and a guard that foreground is used."""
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


# ADDITIONAL SEGMENTATION METHODS    (Milestone 3)
# Adaptive Thresholding, Edge Detection, Point and Line Detection
# ============================================================


# -------------------- Adaptive Thresholding --------------------

def adaptive_mean_numpy(gray, block_size=31, C=5, polarity="bright"):
    """NumPy adaptive mean using replicated borders (OpenCV BORDER_REPLICATE)."""
    a = validate_image(gray)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and >=3")
    check_foreground(polarity)
    r = block_size // 2
    padded = np.pad(a.astype(np.float64), ((r, r), (r, r)), mode="edge")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)), mode="constant")
    sums = (integral[block_size:, block_size:] - integral[:-block_size, block_size:]
            - integral[block_size:, :-block_size] + integral[:-block_size, :-block_size])
    mean = np.rint(sums / float(block_size * block_size))
    z = a.astype(np.float64)
    return ((z > mean - float(C)) if polarity == "bright" else
            (z <= mean - float(C))).astype(np.uint8)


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

# Each operator stores its x/y kernels together.
KERNELS = {
    "roberts": (np.array([[1, 0], [0, -1]], np.float32),
                np.array([[0, 1], [-1, 0]], np.float32)),
    "prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32),
                np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)),
    "sobel": (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
              np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32)),
}


# -------------------- Edge Mask --------------------

def edge_mask(gray, method="sobel", percentile=85, canny_low=50, canny_high=150):
    """Keep the strongest positive edge responses; zero responses stay background."""
    a = validate_image(gray)
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if canny_low < 0 or canny_high < canny_low:
        raise ValueError("Invalid Canny thresholds")
    if method == "canny":
        return (cv2.Canny(a, canny_low, canny_high) > 0).astype(np.uint8)
    response = edge_response(a, method)
    positive = response[response > 0]
    if positive.size == 0:
        return np.zeros(a.shape, np.uint8)
    cutoff = np.percentile(positive, percentile)
    return ((response > 0) & (response >= cutoff)).astype(np.uint8)


# -------------------- Point Detection --------------------

def point_mask(gray, threshold=200):
    """Detect isolated points using the absolute 8-neighbour Laplacian response."""
    a = validate_image(gray)
    if not 0 <= threshold <= 2040:
        raise ValueError("threshold must be between 0 and 2040")
    kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float64)
    return (np.abs(correlate(a, kernel)) >= threshold).astype(np.uint8)


# -------------------- Line Detection --------------------

def line_mask(gray, orientation="horizontal", threshold=0):
    """Detect directional 3x3 line responses using correlation kernels."""
    a = validate_image(gray)
    if orientation not in LINE_KERNELS:
        raise ValueError("Unknown orientation")
    if threshold < 0:
        raise ValueError("threshold must be >= 0")
    return (correlate(a, LINE_KERNELS[orientation]) >= threshold).astype(np.uint8)




# -------------------- Implementation Comparison --------------------

def compare_implementations(seed=281):
    """Compare NumPy and OpenCV implementations with aligned border rules."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    tn = otsu_threshold(a)
    tc, _ = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    an = adaptive_mean_numpy(a, 11, 5)
    ac = adaptive_mean_opencv(a, 11, 5)
    gx, gy = KERNELS["sobel"]
    mag_np = np.hypot(correlate(a, gx), correlate(a, gy))
    mag_cv = cv2.magnitude(
        cv2.Sobel(a, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT),
        cv2.Sobel(a, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT))
    corr = float(np.corrcoef(mag_np.ravel(), mag_cv.ravel())[0, 1])
    return {"otsu_exact": bool(tn == int(tc)), "otsu_numpy": tn, "otsu_opencv": int(tc),
            "adaptive_pixel_agreement": float(np.mean(an == ac)),
            "adaptive_max_difference": int(np.max(np.abs(an.astype(int) - ac.astype(int)))),
            "sobel_max_abs_difference": float(np.max(np.abs(mag_np - mag_cv))),
            "sobel_correlation": corr}




# Directional line kernels used by the line detector and experiment runner.
LINE_KERNELS = {
    "horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], np.float32),
    "vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], np.float32),
    "diagonal45": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], np.float32),
    "diagonal135": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], np.float32),
}

def correlate(gray, kernel):
    """NumPy correlation, same size, symmetric border (cv2.BORDER_REFLECT)."""
    a = validate_image(gray).astype(np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.size == 0:
        raise ValueError("kernel must be a non-empty 2D array")
    kh, kw = k.shape
    py0, px0 = (kh - 1) // 2, (kw - 1) // 2
    py1, px1 = kh // 2, kw // 2
    padded = np.pad(a, ((py0, py1), (px0, px1)), mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", windows, k, optimize=True)

def gradient_magnitude(gray, method="sobel"):
    """sqrt(gx^2 + gy^2) with Roberts, Prewitt or Sobel masks."""
    a = validate_image(gray)
    if method not in KERNELS:
        raise ValueError("method must be roberts/prewitt/sobel")
    gx, gy = KERNELS[method]
    return np.hypot(correlate(a, gx), correlate(a, gy))

def edge_response(gray, method="sobel", sigma=1.0):
    """Edge strength for roberts, prewitt, sobel, laplacian or log."""
    a = validate_image(gray)
    if method in KERNELS:
        return gradient_magnitude(a, method)
    if method == "laplacian":
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)
        return np.abs(correlate(a, kernel))
    if method == "log":
        if sigma <= 0:
            raise ValueError("sigma must be > 0")
        blurred = cv2.GaussianBlur(a, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)
        return np.abs(cv2.Laplacian(blurred, cv2.CV_64F, ksize=1,
                                    borderType=cv2.BORDER_REFLECT))
    raise ValueError(f"Unknown edge method: {method}")

def adaptive_gaussian(gray, block_size=31, C=5, foreground="bright"):
    """Adaptive Gaussian threshold (OpenCV library version)."""
    a = validate_image(gray)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and >=3")
    check_foreground(foreground)
    mode = cv2.THRESH_BINARY if foreground == "bright" else cv2.THRESH_BINARY_INV
    result = cv2.adaptiveThreshold(a, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   mode, block_size, float(C))
    return (result > 0).astype(np.uint8)

def adaptive_mean(gray, block_size=31, C=5, foreground="bright"):
    """Adaptive mean threshold used by the studies (OpenCV; the NumPy twin is
    ``adaptive_mean_numpy`` and is tested to give identical masks)."""
    return adaptive_mean_opencv(gray, block_size, C, foreground)

# Vectorized neighbour candidate generation avoids scanning a Python window per edge.
def edge_linking(gray, threshold=40, angle=None, tolerance=45, gap=5):
  
    a = validate_image(gray)
    if threshold < 0 or tolerance < 0 or tolerance > 90 or gap < 0:
        raise ValueError("Invalid edge-linking parameters")
    if angle is not None and not np.isfinite(angle):
        raise ValueError("angle must be a finite number or None")

    gx, gy = (correlate(a, k) for k in KERNELS["sobel"])
    magnitude = np.hypot(gx, gy)
    edges = magnitude >= threshold
    if not edges.any():
        return np.zeros(a.shape, np.uint8)

    # Gradient direction is perpendicular to the edge direction.
    edge_orientation = (np.degrees(np.arctan2(gy, gx)) + 90) % 180
    linked = edges.astype(np.uint8)
    h, w = a.shape
    ys, xs = np.nonzero(edges)
    distance = gap + 1

    for dy in range(-distance, distance + 1):
        for dx in range(-distance, distance + 1):
            if dx == 0 and dy == 0:
                continue
            yy_all, xx_all = ys + dy, xs + dx
            valid = ((yy_all >= 0) & (yy_all < h) &
                     (xx_all >= 0) & (xx_all < w))
            src_y, src_x = ys[valid], xs[valid]
            dst_y, dst_x = yy_all[valid], xx_all[valid]
            hit = edges[dst_y, dst_x]
            if not hit.any():
                continue
            src_y, src_x = src_y[hit], src_x[hit]
            dst_y, dst_x = dst_y[hit], dst_x[hit]

            direction = (np.degrees(np.arctan2(dy, dx)) + 180) % 180
            local = edge_orientation[src_y, src_x]
            direction_diff = np.abs((direction - local + 90) % 180 - 90)
            keep = direction_diff <= tolerance
            if angle is not None:
                expected_diff = np.abs((float(angle) - local + 90) % 180 - 90)
                keep &= expected_diff <= tolerance

            for y1, x1, y2, x2 in zip(src_y[keep], src_x[keep],
                                     dst_y[keep], dst_x[keep]):
                cv2.line(linked, (int(x1), int(y1)),
                         (int(x2), int(y2)), 1, 1)
    return linked

def hough_accumulator(mask, theta_step=1):
    """NumPy Hough transform: votes[rho + offset, theta in degrees], integer rho bins."""
    a = np.asarray(mask)
    if a.ndim != 2 or a.size == 0 or theta_step <= 0:
        raise ValueError("mask must be non-empty 2D and theta_step positive")
    points = np.argwhere(a > 0)
    thetas = np.arange(0, 180, theta_step)
    radius = int(np.ceil(np.hypot(*a.shape)))
    accumulator = np.zeros((2 * radius + 1, len(thetas)), dtype=np.uint64)
    if points.size:
        y, x = points[:, 0], points[:, 1]
        for j, theta in enumerate(np.deg2rad(thetas)):
            rho = np.rint(x * np.cos(theta) + y * np.sin(theta)).astype(np.int64)
            accumulator[:, j] = np.bincount(rho + radius, minlength=2 * radius + 1)
    return accumulator, radius

def hough_lines(mask, threshold=1, max_lines=10):
   
    if threshold < 0 or max_lines <= 0:
        raise ValueError("threshold must be non-negative and max_lines positive")
    votes, offset = hough_accumulator(mask)
    candidates = np.argwhere(votes >= threshold)
    ranked = sorted(((int(votes[r, t]), int(r - offset), int(t))
                     for r, t in candidates), reverse=True)
    selected = []
    for count, rho, theta in ranked:
        if all(not ((abs(rho - old_rho) <= 1 and abs(theta - old_theta) <= 2)
                    or (abs(rho + old_rho) <= 1 and 180 - abs(theta - old_theta) <= 2))
               for old_rho, old_theta, _ in selected):
            selected.append((rho, theta, count))
            if len(selected) >= max_lines:
                break
    return selected

def hough_mask(gray, votes=50):

    a = validate_image(gray)
    edges = edge_mask(a, "sobel", 95)
    ys, xs = np.nonzero(edges)
    keep = np.zeros(ys.size, bool)
    for rho, theta, _ in hough_lines(edges, threshold=votes, max_lines=10):
        angle = np.deg2rad(theta)
        keep |= np.abs(xs * np.cos(angle) + ys * np.sin(angle) - rho) <= 1 + 1e-9
    out = np.zeros(a.shape, np.uint8)
    out[ys[keep], xs[keep]] = 1
    return out


def _extra_self_check():
    """Detector sanity checks and NumPy-vs-OpenCV adaptive threshold."""
    flat = np.full((8, 8), 9, np.uint8)
    assert edge_mask(flat, "sobel", 50).sum() == 0
    dot = np.zeros((5, 5), np.uint8); dot[2, 2] = 100
    assert point_mask(dot, 800).sum() == 1
    row = np.zeros((7, 7), np.uint8); row[3, :] = 50
    detected = line_mask(row, "horizontal", 100)
    assert detected[3, :].all()
    assert detected.sum() >= 7
    assert detected[:2, :].sum() == 0
    # A vertical step with a short missing section in its boundary.
    step = np.zeros((15, 15), np.uint8)
    step[:, 8:] = 255
    step[6:9, 8:] = 0
    original_edges = np.hypot(
        correlate(step, KERNELS["sobel"][0]),
        correlate(step, KERNELS["sobel"][1])) >= 100
    linked = edge_linking(step, threshold=100, angle=90,
                          tolerance=45, gap=5)
    assert linked.dtype == np.uint8
    assert np.any((linked > 0) & ~original_edges)
    assert linked[6:9, 7:9].any()
    rng = np.random.default_rng(281)
    sample = rng.integers(0, 256, (32, 40), np.uint8)
    ref = cv2.adaptiveThreshold(sample, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY, 11, 5)
    assert np.array_equal(adaptive_mean_numpy(sample, 11, 5), ref)
    assert np.array_equal(adaptive_gaussian(sample, 11, 5),
                          cv2.adaptiveThreshold(sample, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                cv2.THRESH_BINARY, 11, 5))

if __name__ == "__main__":
    _self_check()
    _extra_self_check()
