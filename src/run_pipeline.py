
"""
Run Pipeline A, B, and C on the Validation set.

Evaluation excludes Ignore pixels (127).
"""

from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from src.pipelines import pipeline_a, pipeline_b, pipeline_c
from src.evaluate import evaluate_single_image


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = Path("/kaggle/input/testdataset/Dataset")

SPLIT_CSV = PROJECT_DIR / "split.csv"

SPLIT_TO_RUN = "val"

EXPECTED_SAMPLES = 36

RESULTS_DIR = PROJECT_DIR / "results" / SPLIT_TO_RUN

PIPELINES = {
    "pipeline_a": pipeline_a,
    "pipeline_b": pipeline_b,
    "pipeline_c": pipeline_c,
}


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_manifest():

    if not SPLIT_CSV.exists():
        raise FileNotFoundError(
            f"split.csv not found: {SPLIT_CSV}"
        )

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_DIR}"
        )

    df = pd.read_csv(SPLIT_CSV)

    required_columns = [
        "class",
        "name",
        "image",
        "label",
        "split"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    return df


# ============================================================
# 3. LOAD IMAGE AND MASK
# ============================================================

def load_sample(row):

    image_path = DATASET_DIR / str(row["image"])
    mask_path = DATASET_DIR / str(row["label"])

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
            f"Cannot read image: {image_path}"
        )

    if ground_truth is None:
        raise FileNotFoundError(
            f"Cannot read mask: {mask_path}"
        )

    if image.shape[:2] != ground_truth.shape:
        raise ValueError(
            f"Dimension mismatch: {row['name']}"
        )

    return image, ground_truth


# ============================================================
# 4. GLOBAL METRICS
# ============================================================

def calculate_global_metrics(results_df):

    intersection = int(
        results_df["intersection_pixels"].sum()
    )

    union = int(
        results_df["union_pixels"].sum()
    )

    gt_pixels = int(
        results_df["gt_lesion_pixels"].sum()
    )

    pred_pixels = int(
        results_df["predicted_lesion_pixels"].sum()
    )

    global_iou = (
        intersection / union
        if union > 0 else 1.0
    )

    global_dice = (
        2 * intersection / (gt_pixels + pred_pixels)
        if (gt_pixels + pred_pixels) > 0 else 1.0
    )

    precision = (
        intersection / pred_pixels
        if pred_pixels > 0 else 0.0
    )

    recall = (
        intersection / gt_pixels
        if gt_pixels > 0 else 0.0
    )

    return {
        "global_iou": global_iou,
        "global_dice": global_dice,
        "precision": precision,
        "recall": recall
    }


# ============================================================
# 5. RUN ONE PIPELINE
# ============================================================

def run_pipeline(df, pipeline_name, pipeline_function):

    print("\n" + "=" * 60)
    print(f"RUNNING {pipeline_name.upper()}")
    print("=" * 60)

    output_dir = RESULTS_DIR / pipeline_name

    predictions_dir = output_dir / "predictions"

    predictions_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    errors = []

    for _, row in df.iterrows():

        try:

            image, ground_truth = load_sample(row)

            # Measure pipeline inference time only
            start_time = time.perf_counter()

            prediction = pipeline_function(image)

            latency = (
                time.perf_counter() - start_time
            ) * 1000

            if prediction is None:
                raise ValueError(
                    "Pipeline returned None."
                )

            prediction = np.asarray(prediction)

            if prediction.ndim != 2:
                raise ValueError(
                    "Prediction must be a 2D mask."
                )

            if prediction.shape != ground_truth.shape:
                raise ValueError(
                    "Prediction size mismatch."
                )

            # Convert prediction to 0 and 255
            prediction = (
                (prediction > 0).astype(np.uint8) * 255
            )

            # Evaluate prediction
            metrics = evaluate_single_image(
                prediction,
                ground_truth
            )

            prediction_path = (
                predictions_dir /
                f"{Path(str(row['name'])).stem}_prediction.png"
            )

            saved = cv2.imwrite(
                str(prediction_path),
                prediction
            )

            if not saved:
                raise IOError(
                    f"Could not save: {prediction_path}"
                )

            records.append({
                "name": row["name"],
                "class": row["class"],
                "split": row["split"],
                **metrics,
                "latency_ms": latency
            })

        except Exception as error:

            print(
                f"ERROR: {row['name']} - {error}"
            )

            errors.append({
                "name": row["name"],
                "error": str(error)
            })

    # Save errors if any

    if errors:

        pd.DataFrame(errors).to_csv(
            output_dir / f"{pipeline_name}_failed_samples.csv",
            index=False
        )

        raise RuntimeError(
            f"{pipeline_name}: {len(errors)} samples failed."
        )

    if len(records) != len(df):

        raise RuntimeError(
            f"Expected {len(df)} results, got {len(records)}."
        )

    results_df = pd.DataFrame(records)

    # Save per-image results

    results_df.to_csv(
        output_dir / f"{pipeline_name}_per_image.csv",
        index=False
    )

    # Class-wise summary

    class_summary = (
        results_df
        .groupby(["split", "class"])
        .agg(
            count=("iou", "count"),
            mean_iou=("iou", "mean"),
            mean_dice=("dice", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_latency_ms=("latency_ms", "mean")
        )
        .reset_index()
    )

    class_summary.to_csv(
        output_dir / f"{pipeline_name}_class_summary.csv",
        index=False
    )

    # Global metrics

    global_metrics = calculate_global_metrics(
        results_df
    )

    global_summary = pd.DataFrame([{
        "pipeline": pipeline_name,
        "total_images": len(results_df),
        **global_metrics,
        "mean_latency_ms": results_df["latency_ms"].mean()
    }])

    global_summary.to_csv(
        output_dir / f"{pipeline_name}_global_summary.csv",
        index=False
    )

    print(
        f"Completed: {len(results_df)} samples"
    )

    print(
        f"Global IoU: {global_metrics['global_iou']:.6f}"
    )

    print(
        f"Mean latency: {results_df['latency_ms'].mean():.4f} ms"
    )

    return results_df, global_summary


# ============================================================
# 6. MAIN
# ============================================================

def main():

    df = load_manifest()

    df["split"] = (
        df["split"]
        .astype(str)
        .str.lower()
    )

    # Select Validation only

    df = df[
        df["split"] == SPLIT_TO_RUN
    ].copy()

    if len(df) != EXPECTED_SAMPLES:

        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} validation samples, "
            f"found {len(df)}."
        )

    print("Selected split:", SPLIT_TO_RUN)
    print("Total samples:", len(df))

    print("\nClass distribution:")
    print(df["class"].value_counts())

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []
    all_summaries = []

    # Run all pipelines

    for pipeline_name, pipeline_function in PIPELINES.items():

        results_df, global_summary = run_pipeline(
            df,
            pipeline_name,
            pipeline_function
        )

        results_df["pipeline"] = pipeline_name

        all_results.append(results_df)
        all_summaries.append(global_summary)

    # Combine per-image results

    combined_results = pd.concat(
        all_results,
        ignore_index=True
    )

    combined_results.to_csv(
        RESULTS_DIR / "all_pipelines_per_image.csv",
        index=False
    )

    # Combine global summaries

    comparison = pd.concat(
        all_summaries,
        ignore_index=True
    )

    comparison.to_csv(
        RESULTS_DIR / "all_pipelines_comparison.csv",
        index=False
    )

    # Final comparison

    print("\n" + "=" * 60)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 60)

    print(
        comparison.to_string(index=False)
    )

    print("\nValidation completed successfully.")


if __name__ == "__main__":
    main()
