#!/usr/bin/env python3
"""Build the fixed 3,232/808 detector feature cache used by the refiner trainer."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camoflow.detectors import DETECTORS, make_detector, prepare_image, stable_seed


def read_rows(manifest, data_root, expected_split):
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    output = []
    for row in rows:
        if row.get("split") != expected_split:
            raise ValueError(f"{manifest} contains split {row.get('split')!r}, expected {expected_split!r}")
        image_path = data_root / row["image_relpath"]
        gt_path = data_root / row["gt_relpath"]
        if not image_path.is_file() or not gt_path.is_file():
            raise FileNotFoundError((image_path, gt_path))
        output.append((row["dataset"], row["id"], image_path, gt_path))
    ids = [(dataset, sample_id) for dataset, sample_id, _, _ in output]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {manifest}")
    return output


def preprocess_target(gt_path, detector_id, size):
    resample = Image.Resampling.BILINEAR if detector_id in ("bgnet", "camodiffusion") else Image.Resampling.NEAREST
    with Image.open(gt_path) as image:
        mask = image.convert("L").resize((size, size), resample)
    values = np.asarray(mask, np.float32) / 255.0
    if detector_id in ("zoomnext_b2", "zoomnext_b4", "sinet_v2"):
        values = (values > 0).astype(np.float32)
    return torch.from_numpy(values.copy())[None, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=DETECTORS, required=True)
    parser.add_argument("--train-manifest", type=Path, default=ROOT / "configs/probe_train_3232.csv")
    parser.add_argument("--dev-manifest", type=Path, default=ROOT / "configs/probe_val_808.csv")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--detector-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="Limit rows for a small preprocessing smoke test")
    args = parser.parse_args()

    train = read_rows(args.train_manifest, args.data_root, "probe_train")
    dev = read_rows(args.dev_manifest, args.data_root, "probe_val")
    if not args.limit and (len(train) != 3232 or len(dev) != 808):
        raise ValueError(f"Expected historical split 3232/808, got {len(train)}/{len(dev)}")
    rows = train + dev
    if args.limit:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[:args.limit]
    ids = [(dataset, sample_id) for dataset, sample_id, _, _ in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Train and development IDs overlap")
    device = torch.device(args.device)
    detector = make_detector(args.detector, args.base_checkpoint, device, args.detector_source)
    features, p0_values, targets, metadata, seeds = [], [], [], [], []
    for index, (dataset, sample_id, image_path, gt_path) in enumerate(rows, 1):
        image = prepare_image(image_path, args.detector, detector.input_size, device)
        if args.detector == "camodiffusion":
            with Image.open(image_path) as original:
                native_size = (original.height, original.width)
            seed = stable_seed(dataset, sample_id)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            p0, feature, _ = detector.extract(image, native_size)
        else:
            seed = None
            p0, feature = detector.extract(image)
        target = preprocess_target(gt_path, args.detector, detector.input_size)
        if not torch.isfinite(p0).all() or not torch.isfinite(feature).all():
            raise FloatingPointError(f"Nonfinite detector output for {dataset}/{sample_id}")
        features.append(feature[0].detach().cpu().half())
        p0_values.append(p0[0].detach().cpu().float())
        targets.append(target[0].half())
        metadata.append((dataset, sample_id, "probe_train" if index <= len(train) else "probe_val"))
        seeds.append(seed)
        if index % 100 == 0:
            print(json.dumps({"cached": index, "total": len(rows), "detector": args.detector}), flush=True)

    feature = torch.stack(features)
    p0 = torch.stack(p0_values)
    target = torch.stack(targets)
    if not (len(set((row[0], row[1]) for row in metadata)) == len(rows)):
        raise RuntimeError("Cache ID validation failed")
    if not all(torch.isfinite(value.float()).all() for value in (feature, p0, target)):
        raise FloatingPointError("Nonfinite value in final cache")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = hashlib.sha256(args.base_checkpoint.read_bytes()).hexdigest()
    payload = {
        "feature": feature, "p0": p0, "gt": target,
        "meta": metadata, "seeds": seeds, "train_count": min(len(train), len(rows)),
        "detector": args.detector, "base_checkpoint_sha256": checkpoint_hash,
        "feature_shape": list(feature.shape), "p0_shape": list(p0.shape),
        "gt_shape": list(target.shape),
    }
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "train_count": payload["train_count"],
                      "dev_count": len(rows) - payload["train_count"], "feature_shape": list(feature.shape),
                      "p0_shape": list(p0.shape), "gt_shape": list(target.shape),
                      "checkpoint_sha256": checkpoint_hash}, indent=2))


if __name__ == "__main__":
    main()
