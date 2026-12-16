import csv
import os
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PROJECT_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path("/content")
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
    return "exp_001"

  first_line = log_path.read_text(encoding="utf-8").splitlines()[0]
  df = pd.read_csv(log_path, sep="\t" if first_line.count("\t") > 0 else ",")
  max_num = 0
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


def gamma_correction(rgb: np.ndarray, gamma: float = 0.7) -> np.ndarray:
  if gamma <= 0:
    raise ValueError("gamma must be greater than 0.")
  if abs(gamma - 1.0) < 1e-6:
    return rgb.copy()

  inv_gamma = 1.0 / gamma
  lut = np.clip(
      np.power(np.linspace(0.0, 1.0, 256), inv_gamma) * 255.0, 0, 255
  ).astype(np.uint8)
  return cv2.LUT(rgb, lut)


def clahe_luminance(
    rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
  lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
  l_ch, a_ch, b_ch = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
  l_enhanced = clahe.apply(l_ch)
  return cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def enhance_image(
    rgb: np.ndarray,
    gamma: float = 0.7,
    use_clahe: bool = True,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
  enhanced = gamma_correction(rgb, gamma=gamma)
  if use_clahe:
    enhanced = clahe_luminance(
        enhanced, clip_limit=clip_limit, tile_grid_size=tile_grid_size
    )
  return enhanced


def hist_eq_luminance(rgb: np.ndarray) -> np.ndarray:
  lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
  l_ch, a_ch, b_ch = cv2.split(lab)
  l_eq = cv2.equalizeHist(l_ch)
  return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def log_transform(rgb: np.ndarray) -> np.ndarray:
  img_f = rgb.astype(np.float32)
  max_val = max(float(np.max(img_f)), 1e-6)
  c = 255.0 / np.log(1.0 + max_val)
  log_img = c * np.log(1.0 + img_f)
  return np.clip(log_img, 0, 255).astype(np.uint8)


def image_negative(rgb: np.ndarray) -> np.ndarray:
  return 255 - rgb


def adjust_brightness(rgb: np.ndarray, beta: int) -> np.ndarray:
  adjusted = rgb.astype(np.int16) + beta
  return np.clip(adjusted, 0, 255).astype(np.uint8)


def luma_stats(rgb: np.ndarray) -> tuple[float, float]:
  gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
  return float(gray.mean()), float(gray.std())


def run_enhancement_experiments(
    image_paths: list[Path | str],
    split: str = "val",
    gamma: float = 0.7,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    betas: tuple[int, ...] = (-50, -20, 20, 50, 80),
    log_path: Path = LOG_CSV,
    save_to_log: bool = True,
) -> pd.DataFrame:
  """Evaluate enhancement methods on images and log results to experiments_log.csv."""
  configs: list[dict] = [
      {
          "name": "gamma_clahe",
          "pipeline": "Pipeline_A",
          "parameters": f"gamma={gamma}; clahe_channel=L; clip_limit={clip_limit}; tile_grid=({tile_grid_size[0]},{tile_grid_size[1]})",
          "status": "selected",
          "fn": lambda img: enhance_image(
              img,
              gamma=gamma,
              use_clahe=True,
              clip_limit=clip_limit,
              tile_grid_size=tile_grid_size,
          ),
      },
      {
          "name": "hist_eq_L",
          "pipeline": "Ablation",
          "parameters": "hist_eq(channel=L, space=LAB)",
          "status": "evaluated",
          "fn": hist_eq_luminance,
      },
      {
          "name": "log_transform",
          "pipeline": "Ablation",
          "parameters": "log_transform(scale=1.0)",
          "status": "evaluated",
          "fn": log_transform,
      },
      {
          "name": "image_negative",
          "pipeline": "Ablation",
          "parameters": "image_negative(s=255-r)",
          "status": "evaluated",
          "fn": image_negative,
      },
  ]

  for b in betas:
    configs.append({
        "name": f"brightness_beta_{b:+d}",
        "pipeline": "Ablation",
        "parameters": f"brightness(beta={b:+d})",
        "status": "evaluated",
        "fn": lambda img, beta=b: adjust_brightness(img, beta=beta),
    })

  valid_images: list[np.ndarray] = []
  for p in image_paths:
    if not os.path.exists(str(p)):
      continue
    bgr = cv2.imread(str(p))
    if bgr is not None:
      valid_images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

  if not valid_images:
    return pd.DataFrame()

  orig_means, orig_stds = [], []
  for img in valid_images:
    m, s = luma_stats(img)
    orig_means.append(m)
    orig_stds.append(s)

  mean_orig = round(float(np.mean(orig_means)), 2)
  std_orig = round(float(np.mean(orig_stds)), 2)

  records = []
  for cfg in configs:
    proc_means, proc_stds = [], []
    t0 = time.perf_counter()
    for img in valid_images:
      out = cfg["fn"](img)
      mp, sp = luma_stats(out)
      proc_means.append(mp)
      proc_stds.append(sp)
    elapsed = round(time.perf_counter() - t0, 4)

    mean_proc = round(float(np.mean(proc_means)), 2)
    std_proc = round(float(np.mean(proc_stds)), 2)
    delta_mean = round(mean_proc - mean_orig, 2)
    delta_std = round(std_proc - std_orig, 2)

    params_with_time = f"{cfg['parameters']}; time_s={elapsed}"
    notes_str = (
        f"n={len(valid_images)}: orig_mean={mean_orig}, proc_mean={mean_proc} "
        f"(delta={delta_mean:+g}), orig_std={std_orig}, proc_std={std_proc} "
        f"(delta={delta_std:+g})"
    )

    run_id = None
    if save_to_log:
      run_id = append_log_row(
          pipeline=cfg["pipeline"],
          stage="enhancement",
          split=split,
          parameters=params_with_time,
          status=cfg["status"],
          notes=notes_str,
          log_path=log_path,
      )

    records.append({
        "run_id": run_id,
        "method": cfg["name"],
        "samples": len(valid_images),
        "orig_mean": mean_orig,
        "proc_mean": mean_proc,
        "delta_mean": delta_mean,
        "orig_std": std_orig,
        "proc_std": std_proc,
        "delta_std": delta_std,
        "time_s": elapsed,
    })

  return pd.DataFrame(records)


if __name__ == "__main__":
  if "val_paths" in globals() and len(val_paths) > 0:
    summary_df = run_enhancement_experiments(val_paths, split="val", save_to_log=True)
    print(summary_df.to_string(index=False))
  else:
    print("Pass image paths to run_enhancement_experiments(image_paths).")
