"""Evaluation metrics for grayscale images and lesion masks.

Ground-truth lesion masks use 0=background, 127=ignore, 255=lesion.
Predictions may use either 0/1 or 0/255. Ignore pixels are excluded from IoU.
MSE and PSNR are standard full-array image metrics; pass ignore_value=127
when comparing an image/mask pair that contains ignored pixels.
"""
import numpy as np


def _same_shape(reference, prediction):
    a = np.asarray(reference)
    b = np.asarray(prediction)
    if a.shape != b.shape:
        raise ValueError("Inputs must have the same shape")
    if a.size == 0:
        raise ValueError("Inputs must not be empty")
    return a.astype(np.float64), b.astype(np.float64)


def mean_squared_error(reference, prediction, ignore_value=None):
    """Return mean squared error; optionally exclude reference==ignore_value."""
    a, b = _same_shape(reference, prediction)
    if ignore_value is not None:
        valid = np.asarray(reference) != ignore_value
        if not np.any(valid):
            raise ValueError("No valid pixels remain after ignoring")
        a, b = a[valid], b[valid]
    return float(np.mean((a - b) ** 2))


def peak_signal_to_noise_ratio(reference, prediction, max_value=255.0,
                               ignore_value=None):
    """Return PSNR in dB. Identical arrays yield infinity."""
    if max_value <= 0:
        raise ValueError("max_value must be positive")
    error = mean_squared_error(reference, prediction, ignore_value)
    if error == 0:
        return float("inf")
    return float(10.0 * np.log10((float(max_value) ** 2) / error))


def intersection_over_union(ground_truth, prediction, ignore_value=127,
                            lesion_value=255):
    """Binary lesion IoU, excluding ignored GT pixels; empty union gives 1."""
    gt_raw = np.asarray(ground_truth)
    pred_raw = np.asarray(prediction)
    if gt_raw.shape != pred_raw.shape:
        raise ValueError("Inputs must have the same shape")
    if gt_raw.ndim != 2 or gt_raw.size == 0:
        raise ValueError("Masks must be non-empty 2-D arrays")
    if not np.isin(np.unique(gt_raw), [0, ignore_value, lesion_value]).all():
        raise ValueError("Ground truth contains unsupported values")
    if np.isin(np.unique(pred_raw), [0, 1]).all():
        pred = pred_raw == 1
    elif np.isin(np.unique(pred_raw), [0, 255]).all():
        pred = pred_raw == 255
    else:
        raise ValueError("Prediction must contain only 0/1 or 0/255")
    valid = gt_raw != ignore_value
    truth = gt_raw == lesion_value
    intersection = np.logical_and(truth, pred)[valid].sum()
    union = np.logical_or(truth, pred)[valid].sum()
    return 1.0 if union == 0 else float(intersection / union)
