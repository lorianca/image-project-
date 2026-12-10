
"""
Run Pipeline A, B, and C on the Validation set.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.pipelines import pipeline_a, pipeline_b, pipeline_c
from src.morphology import calculate_iou


# Configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = Path("/kaggle/input/testdataset/Dataset")
SPLIT_CSV = PROJECT_DIR / "split.csv"

SPLIT_TO_RUN = "val"
RESULTS_DIR = PROJECT_DIR / "results" / SPLIT_TO_RUN

PIPELINES = {
    "pipeline_a": pipeline_a,
    "pipeline_b": pipeline_b,
    "pipeline_c": pipeline_c,
}


def load_manifest():

    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Missing: {SPLIT_CSV}")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Missing: {DATASET_DIR}")

    df = pd.read_csv(SPLIT_CSV)

    required = ["class", "name", "image", "label", "split"]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    return df


def load_sample(row):

    image_path = DATASET_DIR / str(row["image"])
    mask_path = DATASET_DIR / str(row["label"])

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    ground_truth = cv2.imread(
        str(mask_path), cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(image_path)

    if ground_truth is None:
        raise FileNotFoundError(mask_path)

    if image.shape[:2] != ground_truth.shape:
        raise ValueError(f"Dimension mismatch: {row['name']}")

    return image, ground_truth


def run_pipeline(df, pipeline_name, pipeline_function):

    print(f"\nRunning {pipeline_name}")

    output_dir = RESULTS_DIR / pipeline_name
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    records = []
    errors = []

    for _, row in df.iterrows():

        try:
            image, ground_truth = load_sample(row)

            prediction = pipeline_function(image)

            if prediction is None or prediction.ndim != 2:
                raise ValueError("Invalid prediction.")

            if prediction.shape != ground_truth.shape:
                raise ValueError("Prediction size mismatch.")

            prediction = (prediction > 0).astype(np.uint8) * 255

            metrics = calculate_iou(ground_truth, prediction)

            prediction_path = (
                predictions_dir /
                f"{Path(str(row['name'])).stem}_prediction.png"
            )

            if not cv2.imwrite(str(prediction_path), prediction):
                raise IOError(f"Could not save {prediction_path}")

            records.append({
                "name": row["name"],
                "class": row["class"],
                "split": row["split"],
                **metrics,
            })

        except Exception as error:
            errors.append({
                "name": row["name"],
                "error": str(error),
            })

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        output_dir / f"{pipeline_name}_per_image.csv",
        index=False
    )

    if not results_df.empty:

        class_summary = (
            results_df.groupby(["split", "class"])["iou"]
            .agg(["count", "mean", "median", "std"])
            .reset_index()
        )

        class_summary.to_csv(
            output_dir / f"{pipeline_name}_class_summary.csv",
            index=False
        )

    if errors:
        pd.DataFrame(errors).to_csv(
            output_dir / f"{pipeline_name}_failed_samples.csv",
            index=False
        )

        raise RuntimeError(
            f"{pipeline_name}: {len(errors)} samples failed. "
            "Check the failed_samples.csv file."
        )

    if len(results_df) != len(df):
        raise RuntimeError(
            f"{pipeline_name}: processed sample count is incorrect."
        )

    print(f"{pipeline_name} completed: {len(results_df)} samples")

    return results_df


def main():

    df = load_manifest()

    df["split"] = df["split"].astype(str).str.lower()
    df = df[df["split"] == SPLIT_TO_RUN].copy()

    if df.empty:
        raise RuntimeError(f"No samples found for {SPLIT_TO_RUN}")

    print("Selected split:", SPLIT_TO_RUN)
    print("Samples:", len(df))
    print(df["class"].value_counts())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for pipeline_name, pipeline_function in PIPELINES.items():

        results_df = run_pipeline(
            df,
            pipeline_name,
            pipeline_function
        )

        results_df["pipeline"] = pipeline_name
        all_results.append(results_df)

    combined = pd.concat(all_results, ignore_index=True)

    combined.to_csv(
        RESULTS_DIR / "all_pipelines_per_image.csv",
        index=False
    )

    comparison = (
        combined.groupby("pipeline")["iou"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    comparison.to_csv(
        RESULTS_DIR / "all_pipelines_comparison.csv",
        index=False
    )

    print("\nFINAL VALIDATION COMPARISON")
    print(comparison.to_string(index=False))
    print("\nValidation completed successfully.")


if __name__ == "__main__":
    main()
