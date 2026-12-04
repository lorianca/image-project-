import csv
import os
import time
from datetime import date

import cv2
import numpy as np

from src.frequency import apply_gaussian_lpf, gaussian_lpf
from src.restoration import compute_psnr_mse, median_numpy_3x3


LOG_FIELDS = [
    "run_id", "date", "author", "pipeline", "stage", "method",
    "parameters", "seed", "time_s", "metric_name", "metric_value"
]


def dft2d_numpy_manual(img: np.ndarray) -> np.ndarray:
    """Pure NumPy matrix-multiplication 2D DFT (for small verification matrices)."""
    f = np.asarray(img, dtype=np.float64)
    M, N = f.shape
    x = np.arange(M).reshape(-1, 1)
    u = np.arange(M).reshape(1, -1)
    y = np.arange(N).reshape(-1, 1)
    v = np.arange(N).reshape(1, -1)
    W_M = np.exp(-2j * np.pi * (x @ u) / M)
    W_N = np.exp(-2j * np.pi * (y @ v) / N)
    return W_M @ f @ W_N


def verify_numpy_vs_library(seed: int = 42) -> None:
    """1) Check NumPy spatial filter & 2D DFT / LPF against OpenCV & NumPy FFT."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)

    # A) Spatial filter check: median_numpy_3x3 vs cv2.medianBlur (interior pixels)
    np_med = median_numpy_3x3(img)
    cv_med = cv2.medianBlur(img, 3)
    assert np.array_equal(np_med[1:-1, 1:-1], cv_med[1:-1, 1:-1]), (
        "Mismatch between NumPy 3x3 median and OpenCV medianBlur!"
    )

    # B) 2D DFT check: manual matrix DFT vs np.fft.fft2
    small = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    assert np.allclose(dft2d_numpy_manual(small), np.fft.fft2(small), atol=1e-9), (
        "Mismatch between manual 2D DFT and fft2!"
    )

    # C) Frequency filtering check: apply_gaussian_lpf vs reference FFT * mask
    _, lpf_out = apply_gaussian_lpf(img, d0=25.0)
    f_shift = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    ref_rec = np.fft.ifft2(np.fft.ifftshift(f_shift * gaussian_lpf(img.shape, 25.0)))
    ref_out = np.clip(np.abs(ref_rec), 0, 255).round().astype(np.uint8)
    assert np.array_equal(lpf_out, ref_out), "Mismatch in Gaussian LPF pipeline!"
    print("[OK] NumPy spatial median, 2D DFT, and Gaussian LPF match reference libraries.")


def verify_hand_worked_examples() -> None:
    """2) Verify exact hand-worked 3x3 median and 2x2 2D DFT examples."""
    # Hand-worked 3x3 median example
    patch = np.array([
        [10, 20, 30],
        [40, 255, 60],
        [70, 80, 90],
    ], dtype=np.uint8)
    med_out = median_numpy_3x3(patch)
    assert int(med_out[1, 1]) == 60, f"Expected center 60, got {med_out[1, 1]}"
    assert int(med_out[0, 0]) == 40, f"Expected corner 40, got {med_out[0, 0]}"

    # Hand-worked 2x2 2D DFT example
    tiny = np.array([[1, 2], [3, 4]], dtype=np.float64)
    expected_dft = np.array([[10.0 + 0j, -2.0 + 0j], [-4.0 + 0j, 0.0 + 0j]])
    assert np.allclose(dft2d_numpy_manual(tiny), expected_dft, atol=1e-9)
    assert np.allclose(np.fft.fft2(tiny), expected_dft, atol=1e-9)
    print("[OK] Hand-worked 3x3 median and 2x2 2D DFT examples verified.")


def append_experiment_log(log_path: str, row: dict) -> None:
    """Append a single experiment run to experiments_log.csv."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    file_exists = os.path.exists(log_path) and os.path.getsize(log_path) > 0
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def run_spatial_vs_frequency_end_to_end(
    clean_gray: np.ndarray,
    noise_type: str = "salt_and_pepper",
    seed: int = 42,
    author: str = "AhmedHalim01",
    log_path: str = "experiments/experiments_log.csv",
) -> dict:
    """3) End-to-end degradation -> Spatial vs Frequency restoration -> PSNR logging."""
    rng = np.random.default_rng(seed)
    noisy = clean_gray.copy()
    if noise_type == "salt_and_pepper":
        prob = 0.05
        r = rng.random(clean_gray.shape)
        noisy[r < prob / 2] = 0
        noisy[r > 1 - prob / 2] = 255
    elif noise_type == "gaussian":
        noisy = np.clip(
            clean_gray.astype(np.float32) + rng.normal(0, 20.0, clean_gray.shape),
            0, 255
        ).astype(np.uint8)

    _, psnr_noisy = compute_psnr_mse(clean_gray, noisy)

    # Spatial restoration (3x3 Median)
    t0 = time.perf_counter()
    spatial_restored = median_numpy_3x3(noisy)
    t_spatial = time.perf_counter() - t0
    _, psnr_spatial = compute_psnr_mse(clean_gray, spatial_restored)

    # Frequency restoration (Gaussian LPF, d0=35)
    t1 = time.perf_counter()
    _, freq_restored = apply_gaussian_lpf(noisy, d0=35.0)
    t_freq = time.perf_counter() - t1
    _, psnr_freq = compute_psnr_mse(clean_gray, freq_restored)

    # Log both runs to experiments_log.csv
    for pipeline_name, method_name, params, elapsed, psnr_val in [
        ("spatial_restoration", "median_numpy_3x3", f"{{'noise': '{noise_type}', 'kernel': '3x3'}}", t_spatial, psnr_spatial),
        ("frequency_restoration", "gaussian_lpf", f"{{'noise': '{noise_type}', 'd0': 35.0}}", t_freq, psnr_freq),
    ]:
        append_experiment_log(log_path, {
            "run_id": f"{method_name}-{noise_type}-{time.time_ns()}",
            "date": date.today().isoformat(),
            "author": author,
            "pipeline": pipeline_name,
            "stage": "restoration_frequency",
            "method": method_name,
            "parameters": params,
            "seed": seed,
            "time_s": round(elapsed, 5),
            "metric_name": "PSNR",
            "metric_value": round(psnr_val, 4),
        })

    return {
        "psnr_noisy": round(psnr_noisy, 4),
        "psnr_spatial": round(psnr_spatial, 4),
        "psnr_frequency": round(psnr_freq, 4),
    }


if __name__ == "__main__":
    verify_numpy_vs_library()
    verify_hand_worked_examples()
    # Quick end-to-end smoke test on synthetic leaf-like image
    sample = np.full((128, 128), 110, dtype=np.uint8)
    sample[30:95, 40:90] = 180
    scores = run_spatial_vs_frequency_end_to_end(sample, noise_type="salt_and_pepper")
    print("[OK] End-to-End PSNR summary:", scores)
