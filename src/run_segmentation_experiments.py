"""Threshold, edge, point and line studies. The test split is never read.

No morphology in the studies; the only opening is inside the mandatory simple baseline.

python src/run_segmentation_experiments.py --root Dataset --author "Your Name"
Settings are selected on train and checked on val. Every method here is deterministic,
so no random number is drawn and the logged seed is 0. The two mandatory baselines
(fixed T=127, Otsu + 3 x 3 opening) run on raw gray and are logged beside the studies,
but they are never the selected final configuration.
"""
import argparse
import os
import time
from datetime import date
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

import segmentation as seg

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHANNELS = ("inv_gray", "lab_a", "lab_b", "lab_ab")
BASELINES = ("baseline_trivial", "baseline_simple")
SEED = 0  # logged only: no method is random, so no seed is actually used
EDGES = ("roberts", "prewitt", "sobel", "laplacian", "log")


def content_box(bgr, limit=30):
    """Slices that drop near-black padding rows and columns at the image borders."""
    level = bgr.max(axis=2)
    rows = np.flatnonzero(np.percentile(level, 95, axis=1) > limit)
    cols = np.flatnonzero(np.percentile(level, 95, axis=0) > limit)
    if rows.size == 0 or cols.size == 0:
        return slice(None), slice(None)
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def channel(bgr, name):
    """One single-channel input, lesions expected bright. lab_ab is a + 0.5 b.

    "gray" is the raw grayscale image used by the two baselines.
    """
    if name == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if name == "inv_gray":
        return 255 - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    if name == "lab_ab":
        return np.clip(lab[:, :, 1] + 0.5 * lab[:, :, 2], 0, 255).astype(np.uint8)
    return lab[:, :, 1 if name == "lab_a" else 2]


def apply_method(x, method, value):
    """Run one method; value is a dict of its parameters."""
    if method == "global":
        return seg.global_threshold(x, value["t"])
    if method == "otsu":
        return seg.global_threshold(x, seg.otsu_threshold(x))
    if method == "baseline_trivial":
        return seg.trivial_baseline(x, value["fg"])
    if method == "baseline_simple":
        return seg.simple_baseline(x, value["fg"])
    if method in ("adaptive_mean", "adaptive_gaussian"):
        return getattr(seg, method)(x, value["block"], value["c"])
    if method in EDGES:
        return seg.edge_mask(x, method, value["percentile"])
    if method == "point":
        return seg.point_mask(x, value["t"])
    if method == "edge_linking":
        return seg.edge_linking(x, value["t"])
    if method == "hough":
        return seg.hough_mask(x, value["votes"])
    return seg.line_mask(x, method.replace("line_", ""), value["t"])


def configurations():
    """(channel, method, parameters): every family varies one factor at a time."""
    out = []
    for ch in CHANNELS:
        for t in (115, 127, 135, 145, 160):
            out.append((ch, "global", {"t": t}))
        out.append((ch, "otsu", {}))
        for method in ("adaptive_mean", "adaptive_gaussian"):
            out += [(ch, method, {"block": b, "c": -5}) for b in (15, 31, 61, 101)]
            out += [(ch, method, {"block": 31, "c": c}) for c in (-3, -8, -12)]
        for method in EDGES:
            out += [(ch, method, {"percentile": q}) for q in (75, 85, 95)]
        for method in ["point"] + [f"line_{o}" for o in seg.LINE_KERNELS]:
            out += [(ch, method, {"t": t}) for t in (10, 30, 60)]
        out += [(ch, "edge_linking", {"t": t}) for t in (20, 40)]
    out += [(ch, "hough", {"votes": v}) for ch in ("lab_a", "lab_ab")
            for v in (50, 100, 150)]
    # Appended last so the ids of the studies above never change.
    for fg in ("bright", "dark"):
        out.append(("gray", "baseline_trivial", {"t": 127, "fg": fg}))
        out.append(("gray", "baseline_simple", {"fg": fg}))
    return out


def load(root, row):
    """Image, label and content box of one sample."""
    bgr = cv2.imread(str(Path(root) / row["image"]))
    gt = cv2.imread(str(Path(root) / row["label"]), cv2.IMREAD_GRAYSCALE)
    if bgr is None or gt is None:
        raise FileNotFoundError(row["image"])
    return bgr, gt, content_box(bgr)


def predict(bgr, box, config):
    """Full-size 0/1 mask; padding stays background."""
    name, method, value = config
    out = np.zeros(bgr.shape[:2], np.uint8)
    out[box] = apply_method(channel(bgr[box], name), method, value)
    return out


def score_image(root, row):
    """(TP, predicted pixels, seconds, threshold) of every configuration on one image,
    then (ground-truth pixels, ground-truth pixels outside the content box, 0, 0)."""
    cv2.setNumThreads(1)
    bgr, gt, box = load(root, row)
    truth = gt == 255
    result = []
    for config in configurations():
        start = time.perf_counter()
        mask = predict(bgr, box, config)
        elapsed = time.perf_counter() - start
        name, method, value = config
        threshold = value.get("t", np.nan)
        if method in ("otsu", "baseline_simple"):
            threshold = seg.otsu_threshold(channel(bgr[box], name))
        result.append(((truth & (mask > 0)).sum(), mask.sum(), elapsed, threshold))
    inside = np.zeros(gt.shape, bool)
    inside[box] = True
    result.append((truth.sum(), (truth & ~inside).sum(), 0, 0))
    return np.array(result, dtype=float)


def ratio(top, bottom, empty):
    """top / bottom element by element; empty where bottom is 0."""
    return np.where(bottom > 0, top / np.maximum(bottom, 1), empty)


def settings(config):
    """Descriptive CSV columns of one configuration."""
    name, method, value = config
    kernel = {"roberts": 2, "prewitt": 3, "sobel": 3, "laplacian": 3, "log": 3,
              "point": 3, "edge_linking": 3, "hough": 3}.get(method)
    if method.startswith("line_") or method == "baseline_simple":
        kernel = 3
    return {"method": method,
            "color_space": "Gray" if name in ("inv_gray", "gray") else "LAB",
            "channel": {"gray": "raw gray", "inv_gray": "inverted gray", "lab_a": "a",
                        "lab_b": "b", "lab_ab": "a+0.5b"}[name],
            "block_size": value.get("block"), "C": value.get("c"),
            "percentile": value.get("percentile"), "hough_votes": value.get("votes"),
            "kernel_size": kernel,
            "morphology": "open3x3" if method == "baseline_simple" else "none",
            "pipeline": "baseline" if method in BASELINES else "study",
            "parameters": f"crop=True;{value}"}


def build_table(dev, data, author):
    """One per_image row per image and configuration, then summary rows."""
    frames = []
    truth, outside = data[:, -1, 0], data[:, -1, 1]
    for i, config in enumerate(configurations()):
        tp, predicted, seconds, threshold = data[:, i].T
        fp, fn = predicted - tp, truth - tp
        dice = ratio(2 * tp, 2 * tp + fp + fn, 1.0)
        frames.append(pd.DataFrame({
            "record_type": "per_image", "config_id": f"seg_{i:03d}",
            "image": dev["name"], "class": dev["class"], "split": dev["split"],
            **settings(config), "threshold_value": threshold,
            "gt_lesion_pixels": truth, "pred_lesion_pixels": predicted,
            "gt_outside_crop": outside, "TP": tp, "FP": fp, "FN": fn,
            "IoU": ratio(tp, tp + fp + fn, 1.0), "Dice": dice,
            "Precision": ratio(tp, tp + fp, 0.0), "Recall": ratio(tp, tp + fn, 1.0),
            "F1": dice, "time_s": seconds}))
    rows = pd.concat(frames, ignore_index=True)
    metrics = ["IoU", "Dice", "Precision", "Recall", "F1", "time_s"]
    first = ["config_id", "split"]
    same = list(settings(configurations()[0]))
    summaries = []
    for keys in (first, first + ["class"]):
        grouped = rows.groupby(keys)
        part = grouped[same].first()
        for m in metrics:
            part[m if m == "time_s" else f"mean_{m}"] = grouped[m].mean()
        part["std_IoU"] = grouped["IoU"].std(ddof=0)
        part = part.reset_index()
        if "class" not in keys:
            part["class"] = "all"
        summaries.append(part.assign(record_type="summary"))
    summary = pd.concat(summaries, ignore_index=True)
    overall = summary[(summary["class"] == "all") & (summary.split == "train")
                      & (summary.pipeline == "study")]
    chosen = overall.loc[overall.mean_IoU.idxmax(), "config_id"]
    table = pd.concat([rows, summary], ignore_index=True)
    table["metric_name"] = "IoU"
    table["metric_value"] = np.where(table.record_type == "per_image",
                                     table["IoU"], table["mean_IoU"])
    table["selected_final"] = table.config_id == chosen
    table.insert(1, "run_id", table.config_id + "_" + table.split + "_"
                 + table["image"].fillna(table["class"]))
    table = table.assign(date=date.today().isoformat(), author=author,
                         stage="segmentation", seed=SEED)
    return table


def figure(path, samples, root, columns):
    """One row per sample: image, ground truth, then one column per configuration."""
    titles = ["original", "ground truth"] + list(columns)
    fig, axes = plt.subplots(len(samples), len(titles), squeeze=False,
                             figsize=(3 * len(titles), 3 * len(samples)))
    for axis_row, (_, row) in zip(axes, samples.iterrows()):
        bgr, gt, box = load(root, row)
        images = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), gt == 255]
        masks = [predict(bgr, box, c) for c in columns.values()]
        labels = titles[:2] + [f"{t}\nIoU={seg.iou(m, gt):.2f}"
                               for t, m in zip(columns, masks)]
        for axis, image, label in zip(axis_row, images + masks, labels):
            axis.imshow(image[box], cmap="gray")
            axis.set_title(label, fontsize=10)
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    """Log every run, select on train, save figures and the final masks."""
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="Dataset")
    p.add_argument("--csv", default="split.csv")
    p.add_argument("--author", default="Segmentation Engineer")
    p.add_argument("--output", default="experiments/segmentation")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()
    out = Path(args.output)
    (out / "compare").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    df = pd.read_csv(args.csv)
    dev = df[df.split.isin(["train", "val"])].reset_index(drop=True)
    rows = [row for _, row in dev.iterrows()]
    with Pool(args.workers) as pool:
        data = np.array(pool.map(partial(score_image, args.root), rows))
    table = build_table(dev, data, args.author)
    table.to_csv(out / "segmentation_results.csv", index=False)
    overall = table[(table.record_type == "summary") & (table["class"] == "all")].copy()
    overall["config"] = overall.config_id.str[4:].astype(int)
    train = overall[overall.split == "train"].sort_values(
        "metric_value", ascending=False, kind="stable")
    best = train.drop_duplicates("method").set_index("method")
    val = overall[overall.split == "val"].set_index("config")
    by_method = best.assign(val_IoU=val.metric_value.loc[best.config].to_numpy())
    by_method = by_method.rename(columns={"metric_value": "train_IoU"})
    by_method = by_method[["config_id", "pipeline", "channel", "parameters",
                           "train_IoU", "val_IoU", "time_s"]]
    by_method.to_csv(out / "best_per_method.csv")
    print(by_method[["pipeline", "train_IoU", "val_IoU"]].to_string())

    def pick(names):
        return {n: configurations()[best.config[n]] for n in names}

    samples = dev[dev.split == "val"].groupby("class").head(1)
    groups = {
        "thresholding": ["global", "otsu", "adaptive_mean", "adaptive_gaussian"],
        "edges": list(EDGES),
        "points_lines": ["point"] + [f"line_{o}" for o in seg.LINE_KERNELS] + ["hough"],
        "baselines": list(BASELINES)}
    for name, methods in groups.items():
        figure(out / "compare" / f"{name}.png", samples, args.root, pick(methods))
    winner = train[train.pipeline == "study"].iloc[0]
    config = configurations()[winner.config]
    figure(out / "compare" / "final.png", samples, args.root, {"prediction": config})
    for row in rows:
        bgr, _, box = load(args.root, row)
        cv2.imwrite(str(out / "masks" / f"{row['name']}.png"),
                    predict(bgr, box, config) * 255)
    print("FINAL", config, "train", winner.metric_value,
          "val", val.metric_value[winner.config])


if __name__ == "__main__":
    main()
