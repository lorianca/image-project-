
"""
Evaluation utilities for the Field-PDD image processing project.

Ground-truth mask encoding:
    0   = Background
    127 = Ignore
    255 = Lesion

Ignore pixels (127) are excluded from evaluation.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# ============================================================
# 1. LOAD MASK
# ============================================================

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


# ============================================================
# 2. EVALUATE SINGLE IMAGE
# ============================================================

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
            "Prediction and ground truth dimensions must match."
        )

    # Validate prediction values

    if not np.isin(
        np.unique(prediction), [0, 1, 255]
    ).all():

        raise ValueError(
            "Prediction must contain only 0, 1, or 255."
        )

    # Validate ground truth values

    if not np.isin(
        np.unique(ground_truth), [0, 127, 255]
    ).all():

        raise ValueError(
            "Ground truth must contain only 0, 127, or 255."
        )

    # Exclude ignore pixels

    valid = ground_truth != 127

    gt = ground_truth == 255

    if np.isin(
        np.unique(prediction), [0, 1]
    ).all():

        pred = prediction == 1

    else:

        pred = prediction == 255

    gt = gt[valid]
    pred = pred[valid]

    # Calculate pixel counts

    intersection = np.logical_and(
        gt, pred
    ).sum()

    union = np.logical_or(
        gt, pred
    ).sum()

    gt_pixels = int(gt.sum())
    pred_pixels = int(pred.sum())

    # IoU

    iou = (
        float(intersection / union)
        if union > 0 else 1.0
    )

    # Dice

    dice_denominator = gt_pixels + pred_pixels

    dice = (
        float(2 * intersection / dice_denominator)
        if dice_denominator > 0 else 1.0
    )

    # Precision

    precision = (
        float(intersection / pred_pixels)
        if pred_pixels > 0 else 0.0
    )

    # Recall

    recall = (
        float(intersection / gt_pixels)
        if gt_pixels > 0 else 0.0
    )

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "gt_lesion_pixels": gt_pixels,
        "predicted_lesion_pixels": pred_pixels,
        "intersection_pixels": int(intersection),
        "union_pixels": int(union),
        "valid_pixels": int(valid.sum()),
        "ignored_pixels": int((~valid).sum())
    }


# ============================================================
# 3. EVALUATE MULTIPLE RECORDS
# ============================================================

def evaluate_records(records, output_dir):
    """
    Evaluate multiple prediction records.

    Each record must contain:
        name
        class
        split
        prediction
        ground_truth

    Returns:
        results_df
        class_summary
        split_summary
        global_summary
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

    # Class-wise summary

    class_summary = (
        results_df
        .groupby(["split", "class"])
        .agg(
            count=("iou", "count"),
            mean_iou=("iou", "mean"),
            mean_dice=("dice", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean")
        )
        .reset_index()
    )

    class_summary.to_csv(
        output_dir / "class_summary.csv",
        index=False
    )

    # Split-wise summary

    split_summary = (
        results_df
        .groupby("split")
        .agg(
            count=("iou", "count"),
            mean_iou=("iou", "mean"),
            mean_dice=("dice", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean")
        )
        .reset_index()
    )

    split_summary.to_csv(
        output_dir / "split_summary.csv",
        index=False
    )

    # Global metrics using total pixel counts

    total_intersection = int(
        results_df["intersection_pixels"].sum()
    )

    total_union = int(
        results_df["union_pixels"].sum()
    )

    total_gt = int(
        results_df["gt_lesion_pixels"].sum()
    )

    total_pred = int(
        results_df["predicted_lesion_pixels"].sum()
    )

    global_iou = (
        total_intersection / total_union
        if total_union > 0 else 1.0
    )

    global_dice = (
        2 * total_intersection / (total_gt + total_pred)
        if (total_gt + total_pred) > 0 else 1.0
    )

    global_precision = (
        total_intersection / total_pred
        if total_pred > 0 else 0.0
    )

    global_recall = (
        total_intersection / total_gt
        if total_gt > 0 else 0.0
    )

    global_summary = pd.DataFrame([{
        "total_images": len(results_df),
        "global_iou": global_iou,
        "global_dice": global_dice,
        "global_precision": global_precision,
        "global_recall": global_recall,
        "total_gt_lesion_pixels": total_gt,
        "total_predicted_lesion_pixels": total_pred,
        "total_intersection_pixels": total_intersection,
        "total_union_pixels": total_union
    }])

    global_summary.to_csv(
        output_dir / "global_summary.csv",
        index=False
    )

    return (
        results_df,
        class_summary,
        split_summary,
        global_summary
    )
