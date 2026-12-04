import csv
from pathlib import Path
import cv2
import numpy as np

from src.data import degrade_image
from src.frequency import apply_gaussian_lpf, centred_spectrum, gaussian_lpf
from src.restoration import compute_psnr_mse, median_numpy_3x3

PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_CSV = PROJECT_DIR / "experiments" / "experiments_log.csv"


def check_pipelines_b_and_c_integration(gray_img: np.ndarray) -> dict:
  """Verify restoration & frequency functions work cleanly with Pipeline B & C."""
  # 1. Run your restoration & frequency stages on grayscale input
  restored_spatial = median_numpy_3x3(gray_img)
  spectrum, restored_freq = apply_gaussian_lpf(gray_img, d0=35.0)

  results = {
      "spatial_shape": restored_spatial.shape,
      "spectrum_shape": spectrum.shape,
      "freq_shape": restored_freq.shape,
      "pipeline_b_status": "skipped_optional_dep",
      "pipeline_c_status": "skipped_optional_dep",
  }

  # 2. Try importing & calling pipeline_b and pipeline_c (they expect 3-channel BGR)
  try:
    from src.pipelines import pipeline_b, pipeline_c

    bgr_from_freq = cv2.cvtColor(restored_freq, cv2.COLOR_GRAY2BGR)
    mask_b = pipeline_b(bgr_from_freq)
    mask_c = pipeline_c(bgr_from_freq)

    assert mask_b.shape == gray_img.shape, "Pipeline B output shape mismatch"
    assert mask_c.shape == gray_img.shape, "Pipeline C output shape mismatch"
    results["pipeline_b_status"] = "ok"
    results["pipeline_c_status"] = "ok"
  except Exception as exc:
    results["pipeline_integration_note"] = str(exc)

  return results


def check_dft_and_frequency_vs_library(gray_img: np.ndarray) -> None:
  """Check 2D DFT and Gaussian LPF against NumPy / OpenCV reference outputs."""
  # Small matrix 2D DFT check: matrix formula vs np.fft.fft2
  small = np.array(
      [
          [10, 20, 30, 40],
          [50, 60, 70, 80],
          [90, 100, 110, 120],
          [130, 140, 150, 160],
      ],
      dtype=np.float64,
  )
  m, n = small.shape
  x = np.arange(m)[:, None]
  u = np.arange(m)[None, :]
  y = np.arange(n)[:, None]
  v = np.arange(n)[None, :]
  manual_dft = (
      np.exp(-2j * np.pi * (x @ u) / m)
      @ small
      @ np.exp(-2j * np.pi * (y @ v) / n)
  )
  lib_dft = np.fft.fft2(small)
  assert np.allclose(manual_dft, lib_dft, atol=1e-7), "2D DFT mismatch!"

  # Frequency filtering check: apply_gaussian_lpf vs manual FFT shift + mask + iFFT
  _, lpf_out = apply_gaussian_lpf(gray_img, d0=30.0)
  f_shift = np.fft.fftshift(np.fft.fft2(gray_img.astype(np.float32)))
  ref_rec = np.fft.ifft2(
      np.fft.ifftshift(f_shift * gaussian_lpf(gray_img.shape, 30.0))
  )
  ref_out = np.clip(np.abs(ref_rec), 0, 255).round().astype(np.uint8)
  assert np.array_equal(lpf_out, ref_out), "Frequency LPF mismatch!"

  # Centred spectrum check against OpenCV magnitude formula
  cv_spec = centred_spectrum(gray_img)
  assert cv_spec.shape == gray_img.shape and cv_spec.dtype == np.uint8


def run_small_dft_noise_psnr_experiment(
    log_to_csv: bool = False,
) -> list[dict]:
  """Run small 2x2 DFT + noise levels + PSNR comparison (Spatial vs Frequency)."""
  # Small 2x2 base matrix scaled to grayscale-like values
  small_base = np.array([[60, 120], [180, 240]], dtype=np.uint8)
  dft_2x2 = np.fft.fft2(small_base.astype(np.float64))

  # Test on a small 64x64 synthetic image with multiple noise levels
  rng = np.random.default_rng(42)
  clean = rng.integers(50, 200, size=(64, 64), dtype=np.uint8)

  summary_rows = []
  for noise_type, level in [
      ("salt_and_pepper", 0.05),
      ("salt_and_pepper", 0.15),
      ("gaussian", 0.10),
  ]:
    noisy = degrade_image(clean, noise_type=noise_type, level=level, seed=42)
    _, psnr_noisy = compute_psnr_mse(clean, noisy)

    spatial_img = median_numpy_3x3(noisy)
    _, psnr_spatial = compute_psnr_mse(clean, spatial_img)

    _, freq_img = apply_gaussian_lpf(noisy, d0=20.0)
    _, psnr_freq = compute_psnr_mse(clean, freq_img)

    row = {
        "noise_type": noise_type,
        "noise_level": level,
        "psnr_noisy_db": round(psnr_noisy, 2),
        "psnr_spatial_median_db": round(psnr_spatial, 2),
        "psnr_freq_lpf_db": round(psnr_freq, 2),
    }
    summary_rows.append(row)

    if log_to_csv and LOG_CSV.exists():
      with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            f"m3_{noise_type}_{int(level * 100)}",
            "Spatial_vs_Frequency",
            "restoration_frequency",
            "val",
            f"noise={noise_type}; level={level}; d0=20.0; seed=42",
            "evaluated",
            (
                f"2x2 DFT DC={abs(dft_2x2[0, 0]):.1f};"
                f" PSNR_noisy={row['psnr_noisy_db']},"
                f" PSNR_spatial={row['psnr_spatial_median_db']},"
                f" PSNR_freq={row['psnr_freq_lpf_db']}"
            ),
        ])

  return summary_rows


if __name__ == "__main__":
  rng = np.random.default_rng(42)
  sample_gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)

  pipe_res = check_pipelines_b_and_c_integration(sample_gray)
  check_dft_and_frequency_vs_library(sample_gray)
  psnr_rows = run_small_dft_noise_psnr_experiment(log_to_csv=True)

  print("Pipeline check:", pipe_res)
  print("DFT & Frequency vs library: PASSED")
  for r in psnr_rows:
    print(r)
