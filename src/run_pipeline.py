
"""
Run Pipeline A, B, and C on a selected Field-PDD dataset split.

Ground truth:
- 255: Lesion
- 127: Ignore
- 0: Background

Saves predictions and evaluation CSV files.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.pipelines import pipeline_a, pipeline_b, pipeline_c
from src.morphology import calculate_iou


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = Path("/kaggle/input/testdataset/Dataset")

SPLIT_CSV = PROJECT_DIR / "split.csv"

RESULTS_DIR = PROJECT_DIR / "results"

# Use validation during parameter selection.
# Change to "test" ONLY after freezing all parameters.
SPLIT_TO_RUN = "val"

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

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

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
# 4. RUN ONE PIPELINE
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
    failed_samples = []

    for _, row in df.iterrows():

        try:
            image, ground_truth = load_sample(row)

            # Generate prediction
            prediction = pipeline_function(image)

            if prediction is None:
                raise ValueError(
                    "Pipeline returned None."
                )

            if prediction.ndim != 2:
                raise ValueError(
                    "Prediction must be a 2D mask."
                )

            if prediction.shape != ground_truth.shape:
                raise ValueError(
                    f"Prediction size mismatch: {row['name']}"
                )

            # Normalize prediction to 0 and 255
            prediction = (
                (prediction > 0).astype(np.uint8) * 255
            )

            # Calculate IoU using the shared function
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

            if len(records) % 20 == 0:
                print(
                    f"Processed {len(records)} samples..."
                )

        except Exception as error:

            print(
                f"ERROR in {row['name']}: {error}"
            )

            failed_samples.append({
                "name": row["name"],
                "error": str(error)
            })

    # Save failed samples
    if failed_samples:

        pd.DataFrame(failed_samples).to_csv(
            output_dir / f"{pipeline_name}_failed_samples.csv",
            index=False
        )

        raise RuntimeError(
            f"{pipeline_name} has {len(failed_samples)} "
            "failed samples. Check the failed samples CSV."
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

    # Class-wise summary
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

    # Split summary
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
# 5. RUN ALL PIPELINES
# ============================================================

def main():

    df = load_manifest()

    print("Dataset loaded successfully.")
    print("Total samples:", len(df))

    print("\nAvailable splits:")
    print(df["split"].value_counts())

    # Select only the required split
    df = df[
        df["split"].astype(str).str.strip().str.lower()
        == SPLIT_TO_RUN.lower()
    ].copy()

    if df.empty:
        raise ValueError(
            f"No samples found for split: {SPLIT_TO_RUN}"
        )

    print(
        f"\nRunning on {SPLIT_TO_RUN}: {len(df)} samples"
    )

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

    # Compare pipelines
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
