import csv
import time
from pathlib import Path
import cv2
import numpy as np

from src.pipeline_c import pipeline_c_final

from src.data import degrade_image


SEEDS = [42, 101, 2026]
NOISE_TYPES = ["gaussian", "speckle", "salt_and_pepper"]
LEVELS = {
    "low": 0.05,     # عدّلي القيم حسب تعريف الدالة في src/data.py
    "medium": 0.15,
    "high": 0.30,
}

SPLIT_CSV = Path("split.csv")
TARGET_SPLIT = "test"
IGNORE_VALUE = 127


def load_test_samples(split_csv: Path, split_name: str):
    """
    عدّلي أسماء الأعمدة (image_path, mask_path, split)
    لو أسماء الأعمدة في split.csv مختلفة عندكم.
    """
    samples = []
    with split_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split") != split_name:
                continue
            img_path = Path(row["image_path"])
            mask_path = Path(row["mask_path"])

            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                raise FileNotFoundError(f"Missing sample: {img_path} or {mask_path}")

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            samples.append((row.get("id", img_path.stem), img_rgb, mask))

    if not samples:
        raise RuntimeError(f"No samples found for split='{split_name}' in {split_csv}")
    return samples


def apply_degradation(image: np.ndarray, noise_type: str, level: float, seed: int) -> np.ndarray:
    
    return degrade_image(image, noise_type=noise_type, level=level, seed=seed)


def main():
    samples = load_test_samples(SPLIT_CSV, TARGET_SPLIT)
    rows = []

    for noise_type in NOISE_TYPES:
        for level_name, level_val in LEVELS.items():
            for seed in SEEDS:
                total_inter = 0
                total_union = 0
                latencies_ms = []

                for _, img_rgb, gt_mask in samples:
                    noisy_img = apply_degradation(img_rgb, noise_type, level_val, seed)

                    t0 = time.perf_counter()
                    pred_mask = pipeline_c_final(noisy_img)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(dt_ms)

                    valid = gt_mask != IGNORE_VALUE
                    pred_fg = pred_mask[valid] > 0
                    gt_fg = gt_mask[valid] == 255

                    total_inter += int(np.logical_and(pred_fg, gt_fg).sum())
                    total_union += int(np.logical_or(pred_fg, gt_fg).sum())

                global_iou = (total_inter / total_union) if total_union > 0 else 1.0
                rows.append({
                    "pipeline": "Pipeline_C",
                    "split": TARGET_SPLIT,
                    "noise_type": noise_type,
                    "level_name": level_name,
                    "level_value": level_val,
                    "seed": seed,
                    "global_iou": f"{global_iou:.6f}",
                    "mean_latency_ms": f"{np.mean(latencies_ms):.3f}",
                })

    out_csv = Path("robustness_results.csv")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "pipeline",
            "split",
            "noise_type",
            "level_name",
            "level_value",
            "seed",
            "global_iou",
            "mean_latency_ms",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    main()
