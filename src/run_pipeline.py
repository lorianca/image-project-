
"""
Run Pipeline A, B, and C on the Field-PDD dataset.

Evaluates all 240 samples using:
- Ground truth lesion pixels: value 255
- Ignore pixels: value 127
- Background pixels: value 0

Saves predictions and evaluation CSV files.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.pipelines import pipeline_a, pipeline_b, pipeline_c


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = Path("/kaggle/input/testdataset/Dataset")

SPLIT_CSV = PROJECT_DIR / "split.csv"

RESULTS_DIR = PROJECT_DIR / "results"

PIPELINES = {
    "pipeline_a": pipeline_a,
    "pipeline_b": pipeline_b,
    "pipeline_c": pipeline_c,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ============================================================
# 2. LOAD AND VALIDATE DATASET
# ============================================================

def load_manifest():
    if not SPLIT_CSV.exists():
        raise FileNotFoundError(
            f"split.csv not found: {SPLIT_CSV}"
        )

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    df = pd.read_csv(SPLIT_CSV)

    required_columns = [
        "class",
        "name",
        "image",
        "label",
        "split",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    return df


# ============================================================
# 3. LOAD IMAGE AND GROUND TRUTH
# ============================================================

def load_sample(row):

    image_path = DATASET_DIR / row["image"]
    mask_path = DATASET_DIR / row["label"]

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    ground_truth = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    if ground_truth is None:
        raise FileNotFoundError(
            f"Could not read label mask: {mask_path}"
        )

    if image.shape[:2] != ground_truth.shape:
        raise ValueError(
            f"Dimension mismatch: {row['name']}"
        )

    return image, ground_truth


# ============================================================
# 4. CALCULATE CORRECT IoU
# ============================================================

def calculate_iou(ground_truth, prediction):

    if ground_truth.shape != prediction.shape:
        raise ValueError("Ground truth and prediction sizes differ.")

    # Ignore uncertain pixels (127)
    valid_pixels = ground_truth != 127

    # Only value 255 represents the actual lesion
    true_lesion = ground_truth == 255

    # Pipeline output is treated as binary foreground/background
    predicted_lesion = prediction > 0

    intersection = np.logical_and(
        true_lesion,
        predicted_lesion
    ) & valid_pixels

    union = np.logical_or(
        true_lesion,
        predicted_lesion
    ) & valid_pixels

    intersection_count = int(intersection.sum())
    union_count = int(union.sum())

    if union_count == 0:
        iou = 1.0
    else:
        iou = intersection_count / union_count

    return {
        "iou": float(iou),
        "intersection_pixels": intersection_count,
        "union_pixels": union_count,
        "valid_pixels": int(valid_pixels.sum()),
        "ignored_pixels": int((~valid_pixels).sum()),
        "ground_truth_lesion_pixels": int(
            (true_lesion & valid_pixels).sum()
        ),
        "predicted_lesion_pixels": int(
            (predicted_lesion & valid_pixels).sum()
        ),
    }


# ============================================================
# 5. RUN ONE PIPELINE
# ============================================================

def run_pipeline(df, pipeline_name, pipeline_function):

    print("\n" + "=" * 65)
    print(f"RUNNING {pipeline_name.upper()}")
    print("=" * 65)

    output_dir = RESULTS_DIR / pipeline_name
    predictions_dir = output_dir / "predictions"

    predictions_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    for index, row in df.iterrows():

        try:
            image, ground_truth = load_sample(row)

            # Generate segmentation prediction
            prediction = pipeline_function(image)

            if prediction is None:
                raise ValueError("Pipeline returned None.")

            if prediction.ndim != 2:
                raise ValueError(
                    "Prediction must be a 2D binary mask."
                )

            if prediction.shape != ground_truth.shape:
                raise ValueError(
                    f"Prediction size mismatch: {row['name']}"
                )

            # Normalize prediction to 0 and 255
            prediction = (
                (prediction > 0).astype(np.uint8) * 255
            )

            metrics = calculate_iou(
                ground_truth,
                prediction
            )

            prediction_path = (
                predictions_dir /
                f"{Path(row['name']).stem}_prediction.png"
            )

            saved = cv2.imwrite(
                str(prediction_path),
                prediction
            )

            if not saved:
                raise IOError(
                    f"Could not save prediction: {prediction_path}"
                )

            records.append({
                "name": row["name"],
                "class": row["class"],
                "split": row["split"],
                **metrics,
            })

            if (len(records) % 20) == 0:
                print(
                    f"Processed {len(records)} samples..."
                )

        except Exception as error:
            print(
                f"ERROR in {row['name']}: {error}"
            )

    results_df = pd.DataFrame(records)

    if results_df.empty:
        raise RuntimeError(
            f"No samples were processed for {pipeline_name}."
        )

    # Save per-image results
    results_df.to_csv(
        output_dir / f"{pipeline_name}_per_image.csv",
        index=False
    )

    # Class-wise and split-wise summary
    class_summary = (
        results_df
        .groupby(["split", "class"])["iou"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    class_summary.to_csv(
        output_dir / f"{pipeline_name}_class_summary.csv",
        index=False
    )

    split_summary = (
        results_df
        .groupby("split")["iou"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    split_summary.to_csv(
        output_dir / f"{pipeline_name}_split_summary.csv",
        index=False
    )

    print(f"\n{pipeline_name} completed.")
    print("Processed samples:", len(results_df))
    print("\nResults by split:")
    print(split_summary.to_string(index=False))

    return results_df


# ============================================================
# 6. RUN ALL PIPELINES
# ============================================================

def main():

    df = load_manifest()

    print("Dataset loaded successfully.")
    print("Total samples:", len(df))
    print("\nSplit distribution:")
    print(df["split"].value_counts())

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    for pipeline_name, pipeline_function in PIPELINES.items():

        results_df = run_pipeline(
            df,
            pipeline_name,
            pipeline_function
        )

        results_df["pipeline"] = pipeline_name
        all_results.append(results_df)

    # Combine all pipeline results
    combined_results = pd.concat(
        all_results,
        ignore_index=True
    )

    combined_results.to_csv(
        RESULTS_DIR / "all_pipelines_per_image.csv",
        index=False
    )

    comparison = (
        combined_results
        .groupby(["pipeline", "split"])["iou"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    comparison.to_csv(
        RESULTS_DIR / "all_pipelines_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL PIPELINE COMPARISON")
    print("=" * 65)

    print(comparison.to_string(index=False))

    print("\nAll pipelines finished successfully.")


if __name__ == "__main__":
    main()
