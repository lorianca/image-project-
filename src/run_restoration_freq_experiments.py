import csv
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd

from src.data import degrade_image, load_grayscale_image
from src.frequency import apply_frequency_filter
from src.restoration import apply_spatial_filter, evaluate_restoration

PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_CSV = PROJECT_DIR / "experiments" / "experiments_log.csv"

LOG_COLUMNS = [
    "run_id",
    "pipeline",
    "stage",
    "split",
    "parameters",
    "status",
    "notes",
]


def _next_run_id(log_path: Path) -> str:
  """Generate next exp_XXX run_id based on existing rows in experiments_log.csv."""
  if not log_path.exists() or log_path.stat().st_size == 0:
    return "exp_010"

  df = pd.read_csv(log_path, sep="\t" if log_path.read_text(encoding="utf-8").splitlines()[0].count("\t") > 0 else ",")
  max_num = 9
  if "run_id" in df.columns:
    for val in df["run_id"].astype(str):
      if val.startswith("exp_"):
        suffix = val.split("_", 1)[1]
        if suffix.isdigit():
          max_num = max(max_num, int(suffix))
  return f"exp_{max_num + 1:03d}"


def append_log_row(
    pipeline: str,
    stage: str,
    split: str,
    parameters: str,
    status: str,
    notes: str,
    log_path: Path = LOG_CSV,
) -> str:
  """Append a single experiment record matching experiments_log.csv schema."""
  log_path.parent.mkdir(parents=True, exist_ok=True)
  run_id = _next_run_id(log_path)
  file_exists = log_path.exists() and log_path.stat().st_size > 0

  with open(log_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
    if not file_exists:
      writer.writeheader()
    writer.writerow({
        "run_id": run_id,
        "pipeline": pipeline,
        "stage": stage,
        "split": split,
        "parameters": parameters,
        "status": status,
        "notes": notes,
    })
  return run_id


def run_comparison_on_images(
    image_paths: list[str],
    split: str = "val",
    noise_types: tuple[str, ...] = ("salt_and_pepper", "gaussian"),
    level: float = 0.10,
    d0: float = 35.0,
    seed: int = 42,
) -> pd.DataFrame:
  """Compare Spatial (3x3 median) vs Frequency (Gaussian LPF) restoration via PSNR."""
  records = []

  for noise_type in noise_types:
    spatial_psnrs = []
    freq_psnrs = []
    noisy_psnrs = []
    t_spatial_total = 0.0
    t_freq_total = 0.0
    used_count = 0

    for img_path in image_paths:
      if not os.path.exists(img_path):
        continue
      clean = load_grayscale_image(img_path)
      noisy = degrade_image(clean, noise_type=noise_type, level=level, seed=seed)
      noisy_psnrs.append(evaluate_restoration(clean, noisy)["psnr"])

      t0 = time.perf_counter()
      spatial_out = apply_spatial_filter(noisy, method="median", ksize=3)
      t_spatial_total += time.perf_counter() - t0
      spatial_psnrs.append(evaluate_restoration(clean, spatial_out)["psnr"])

      t1 = time.perf_counter()
      _, freq_out = apply_frequency_filter(noisy, filter_type="gaussian_lpf", d0=d0)
      t_freq_total += time.perf_counter() - t1
      freq_psnrs.append(evaluate_restoration(clean, freq_out)["psnr"])
      used_count += 1

    if used_count == 0:
      continue

    mean_noisy = round(float(np.mean(noisy_psnrs)), 4)
    mean_spatial = round(float(np.mean(spatial_psnrs)), 4)
    mean_freq = round(float(np.mean(freq_psnrs)), 4)

    spatial_id = append_log_row(
        pipeline="Spatial_Restoration",
        stage="restoration",
        split=split,
        parameters=f"noise={noise_type}; level={level}; filter=median_3x3; seed={seed}; time_s={round(t_spatial_total, 4)}",
        status="evaluated",
        notes=f"Spatial vs Frequency comparison (n={used_count}): noisy_PSNR={mean_noisy} dB, spatial_PSNR={mean_spatial} dB, freq_PSNR={mean_freq} dB",
    )
    freq_id = append_log_row(
        pipeline="Frequency_Restoration",
        stage="frequency_filtering",
        split=split,
        parameters=f"noise={noise_type}; level={level}; filter=gaussian_lpf; d0={d0}; seed={seed}; time_s={round(t_freq_total, 4)}",
        status="evaluated",
        notes=f"Spatial vs Frequency comparison (n={used_count}): noisy_PSNR={mean_noisy} dB, freq_PSNR={mean_freq} dB, spatial_PSNR={mean_spatial} dB",
    )

    records.append({
        "noise_type": noise_type,
        "samples": used_count,
        "noisy_psnr": mean_noisy,
        "spatial_psnr": mean_spatial,
        "freq_psnr": mean_freq,
        "spatial_run_id": spatial_id,
        "freq_run_id": freq_id,
    })

  return pd.DataFrame(records)


if __name__ == "__main__":
  # Example: pass real dataset image paths from your environment
  sample_paths = []
  if os.path.exists("baselines_dev.csv"):
    dev_df = pd.read_csv("baselines_dev.csv")
    if "image_path" in dev_df.columns:
      sample_paths = dev_df["image_path"].dropna().head(10).tolist()

  if sample_paths:
    summary = run_comparison_on_images(sample_paths, split="val")
    print(summary.to_string(index=False))
  else:
    print("No dataset image paths found in current working directory. Pass image_paths to run_comparison_on_images().")
