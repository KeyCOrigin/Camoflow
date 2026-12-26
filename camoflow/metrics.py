import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from sklearn.metrics import average_precision_score
import py_sod_metrics as sod

from . import legacy_cv2 as cv2


def structural(pred, gt):
    st = np.ones((11, 11), bool)
    eroded = ndi.binary_erosion(gt, structure=st, border_value=0)
    dilated = ndi.binary_dilation(gt, structure=st, border_value=0)
    boundary = gt & ~eroded
    near = dilated & ~gt
    skel = skeletonize(gt) if gt.any() else np.zeros_like(gt)
    thin = np.zeros_like(gt)
    if skel.any():
        nearest = ndi.distance_transform_edt(~skel, return_indices=True)[1]
        radius = ndi.distance_transform_edt(gt)[tuple(nearest)]
        thin = gt & (radius <= 5)
    pb = pred ^ ndi.binary_erosion(
        pred, structure=np.ones((3, 3), bool), border_value=0
    )
    gb = gt ^ ndi.binary_erosion(gt, structure=np.ones((3, 3), bool), border_value=0)
    if not pb.any() and not gb.any():
        bf = 1.0
    elif not pb.any() or not gb.any():
        bf = 0.0
    else:
        prec = (ndi.distance_transform_edt(~gb)[pb] <= 2).mean()
        rec = (ndi.distance_transform_edt(~pb)[gb] <= 2).mean()
        bf = float(2 * prec * rec / max(prec + rec, 1e-12))
    return {
        "boundary_recall": float((pred & boundary).sum() / max(1, boundary.sum())),
        "thin_recall": float((pred & thin).sum() / max(1, thin.sum())),
        "near_bg_fp_rate": float((pred & near).sum() / max(1, near.sum())),
        "boundary_f1": bf,
    }


def auxiliary_score(prob, target):
    binary = prob >= 0.5
    ap = (
        float(average_precision_score(target.ravel(), prob.ravel()))
        if target.any() and not target.all()
        else float("nan")
    )
    iou = int((binary & target).sum()) / max(int((binary | target).sum()), 1)
    return {"pixel_ap": ap, "iou": iou, **structural(binary, target)}


def score_prediction(prediction, mask_path):
    target = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if target is None:
        raise FileNotFoundError(mask_path)
    prediction = cv2.resize(
        np.asarray(prediction, dtype=np.float32),
        (target.shape[1], target.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    prediction = (prediction - prediction.min()) / (
        prediction.max() - prediction.min() + 1e-8
    )
    target = target > 0
    pred_u8 = np.clip(prediction * 255, 0, 255).astype(np.uint8)
    target_u8 = target.astype(np.uint8) * 255
    weighted, structure, enhanced, absolute = (
        sod.WeightedFmeasure(beta=1),
        sod.Smeasure(alpha=0.5),
        sod.Emeasure(),
        sod.MAE(),
    )
    for metric in (weighted, structure, enhanced, absolute):
        metric.step(pred_u8, target_u8)
    auxiliary = auxiliary_score(pred_u8.astype(np.float32) / 255, target)
    return {
        "weighted_f": float(weighted.get_results()["wfm"]),
        "s_measure": float(structure.get_results()["sm"]),
        "mean_e": float(np.asarray(enhanced.get_results()["em"]["curve"]).mean()),
        "mae": float(absolute.get_results()["mae"]),
        "pixel_ap": auxiliary["pixel_ap"],
        "iou": auxiliary["iou"],
        "boundary_f1": auxiliary["boundary_f1"],
        "thin_recall": auxiliary["thin_recall"],
        "near_bg_fp_rate": auxiliary["near_bg_fp_rate"],
    }
