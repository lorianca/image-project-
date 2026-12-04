
"""
Evaluation utilities for the Field-PDD image processing project.

Ground-truth mask encoding:
    0   = Background
    127 = Ignore
    255 = Lesion

IoU is calculated only on valid pixels.
Ignore pixels (127) are excluded.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.morphology import calculate_iou


def load_mask(mask):
    """
    Load a grayscale mask from a file path or NumPy array.
    """

    if isinstance(mask, (str, Path)):
        mask_path = str(mask)

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise FileNotFoundError(
                f"Could not read mask: {mask_path}"
            )

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError(
            "Masks must be 2D grayscale arrays."
        )

    return mask


def evaluate_single_image(prediction, ground_truth):
    """
    Evaluate one predicted mask against its ground truth.

    Prediction values:
        0/1 or 0/255

    Ground truth values:
        0   = Background
        127 = Ignore
        255 = Lesion
    """

    prediction = load_mask(prediction)
    ground_truth = load_mask(ground_truth)

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: prediction={prediction.shape}, "
            f"ground_truth={ground_truth.shape}"
        )

    # Validate prediction values
    valid_prediction_values = [0, 1, 255]

    if not np.isin(
        np.unique(prediction),
        valid_prediction_values
    ).all():
        raise ValueError(
            "Prediction must contain only 0, 1, or 255."
        )

    # Validate ground-truth values
    valid_ground_truth_values = [0, 127, 255]

    if not np.isin(
        np.unique(ground_truth),
        valid_ground_truth_values
    ).all():
        raise ValueError(
            "Ground truth must contain only 0, 127, or 255."
        )

    # Exclude ignore pixels
    valid_pixels = ground_truth != 127

    # Lesion pixels only
    gt_lesion = ground_truth == 255

    # Convert prediction to binary lesion mask
    predicted_lesion = prediction > 0

    # Calculate intersection and union on valid pixels only
    intersection = (
        predicted_lesion & gt_lesion
    ) & valid_pixels

    union = (
        predicted_lesion | gt_lesion
    ) & valid_pixels

    # Calculate IoU
    iou = calculate_iou(
        ground_truth,
        prediction
    )

    return {
        "iou": float(iou),

        "gt_lesion_pixels": int(
            np.sum(gt_lesion & valid_pixels)
        ),

        "predicted_lesion_pixels": int(
            np.sum(predicted_lesion & valid_pixels)
        ),

        "intersection_pixels": int(
            intersection.sum()
        ),

        "union_pixels": int(
            union.sum()
        ),

        "valid_pixels": int(
            valid_pixels.sum()
        ),

        "ignored_pixels": int(
            (ground_truth == 127).sum()
        )
    }


def evaluate_records(records, output_dir):
    """
    Evaluate multiple prediction records.

    Each record must contain:
        name
        class
        split
        prediction
        ground_truth

    prediction and ground_truth can be:
        - NumPy arrays
        - Image file paths

    Returns:
        results_df
        class_summary
        split_summary
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for record in records:

        metrics = evaluate_single_image(
            record["prediction"],
            record["ground_truth"]
        )

        results.append({
            "name": record["name"],
            "class": record["class"],
            "split": record["split"],
            **metrics
        })

    if not results:
        raise ValueError(
            "No prediction records were provided."
        )

    results_df = pd.DataFrame(results)

    # Save per-image results
    results_df.to_csv(
        output_dir / "per_image_results.csv",
        index=False
    )

    # Mean IoU per class and split
    class_summary = (
        results_df
        .groupby(["split", "class"])["iou"]
        .mean()
        .reset_index(name="mean_iou")
    )

    class_summary.to_csv(
        output_dir / "class_summary.csv",
        index=False
    )

    # Overall mean IoU per split
    split_summary = (
        results_df
        .groupby("split")["iou"]
        .mean()
        .reset_index(name="mean_iou")
    )

    split_summary.to_csv(
        output_dir / "split_summary.csv",
        index=False
    )

    return (
        results_df,
        class_summary,
        split_summary
    )
