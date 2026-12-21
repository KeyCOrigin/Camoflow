#!/usr/bin/env python3
"""Score raw per-image predictions with the fixed CamoFlow COD protocol."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import py_sod_metrics as sod
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score
from skimage.morphology import skeletonize


def score_prediction(prediction, mask_path):
    gt_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gt_u8 is None:
        raise FileNotFoundError(mask_path)
    gt = gt_u8 > 0
    prediction = np.asarray(prediction, dtype=np.float32)
    prediction = cv2.resize(prediction, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    prediction = (prediction - prediction.min()) / (prediction.max() - prediction.min() + 1e-8)
    pred_u8 = np.clip(prediction * 255, 0, 255).astype(np.uint8)
    target_u8 = gt.astype(np.uint8) * 255

    weighted, structure, enhanced, absolute = (
        sod.WeightedFmeasure(beta=1), sod.Smeasure(alpha=0.5), sod.Emeasure(), sod.MAE()
    )
    for metric in (weighted, structure, enhanced, absolute):
        metric.step(pred_u8, target_u8)

    binary = prediction >= 0.5
    boundary_kernel = np.ones((11, 11), dtype=bool)
    eroded = ndi.binary_erosion(gt, structure=boundary_kernel, border_value=0)
    dilated = ndi.binary_dilation(gt, structure=boundary_kernel, border_value=0)
    boundary = gt & ~eroded
    near_background = dilated & ~gt
    skeleton = skeletonize(gt) if gt.any() else np.zeros_like(gt)
    thin = np.zeros_like(gt)
    if skeleton.any():
        nearest = ndi.distance_transform_edt(~skeleton, return_indices=True)[1]
        radius = ndi.distance_transform_edt(gt)[tuple(nearest)]
        thin = gt & (radius <= 5)

    predicted_boundary = binary ^ ndi.binary_erosion(
        binary, structure=np.ones((3, 3), dtype=bool), border_value=0
    )
    target_boundary = gt ^ ndi.binary_erosion(
        gt, structure=np.ones((3, 3), dtype=bool), border_value=0
    )
    if not predicted_boundary.any() and not target_boundary.any():
        boundary_f1 = 1.0
    elif not predicted_boundary.any() or not target_boundary.any():
        boundary_f1 = 0.0
    else:
        precision = (ndi.distance_transform_edt(~target_boundary)[predicted_boundary] <= 2).mean()
        recall = (ndi.distance_transform_edt(~predicted_boundary)[target_boundary] <= 2).mean()
        boundary_f1 = float(2 * precision * recall / max(precision + recall, 1e-12))

    return {
        "s_measure": float(structure.get_results()["sm"]),
        "weighted_f": float(weighted.get_results()["wfm"]),
        "mean_e": float(np.asarray(enhanced.get_results()["em"]["curve"]).mean()),
        "mae": float(absolute.get_results()["mae"]),
        "pixel_ap": float(average_precision_score(gt.ravel(), prediction.ravel()))
        if gt.any() and (~gt).any() else float("nan"),
        "iou": float((binary & gt).sum() / max(1, (binary | gt).sum())),
        "boundary_f1": boundary_f1,
        "thin_recall": float((binary & thin).sum() / max(1, thin.sum())),
        "near_bg_fp_rate": float((binary & near_background).sum() / max(1, near_background.sum())),
    }


def prediction_array(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False).astype(np.float32)
    value = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if value is None:
        raise FileNotFoundError(path)
    return value.astype(np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = sorted(path for path in args.pred_dir.iterdir()
                   if path.is_file() and path.suffix.lower() in (".npy", ".png", ".jpg", ".jpeg"))
    if not paths:
        raise ValueError(f"No predictions found in {args.pred_dir}")
    rows = []
    for path in paths:
        gt = next((args.gt_dir / f"{path.stem}{suffix}" for suffix in (".png", ".jpg", ".jpeg")
                   if (args.gt_dir / f"{path.stem}{suffix}").is_file()), None)
        if gt is None:
            raise FileNotFoundError(f"No GT with ID {path.stem} under {args.gt_dir}")
        rows.append({"id": path.stem, **score_prediction(prediction_array(path), gt)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
