#!/usr/bin/env python3
"""Evaluate one image or a CSV manifest with the fixed CamoFlow update."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camoflow.core import load_refiner, refine
from camoflow.detectors import DETECTORS, make_detector, prepare_image, stable_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=DETECTORS, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--dataset", default="image")
    parser.add_argument("--sample-id")
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--camoflow-checkpoint", required=True)
    parser.add_argument("--detector-source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.manifest:
        with args.manifest.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = [{"id": args.sample_id or args.image.stem, "dataset": args.dataset,
                 "image_relpath": str(args.image)}]
    if not rows:
        raise ValueError("The manifest is empty")
    if len({(row["dataset"], row["id"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate dataset and sample ID in manifest")
    device = torch.device(args.device)
    detector = make_detector(args.detector, args.base_checkpoint, device, args.detector_source)
    head, adapter = load_refiner(args.camoflow_checkpoint, args.detector, device)

    with torch.inference_mode():
        for row in rows:
            image_path = args.data_root / row["image_relpath"]
            sample_id, dataset = row["id"], row["dataset"]
            image = prepare_image(image_path, args.detector, detector.input_size, device)
            if args.detector == "camodiffusion":
                with Image.open(image_path) as original:
                    native_shape = original.height, original.width
                seed = stable_seed(dataset, sample_id)
                torch.manual_seed(seed)
                p0, feature, frozen = detector.extract(image, native_shape)
            else:
                p0, feature = detector.extract(image)
                frozen = p0
            full, controlled = refine(head, adapter, feature, p0)
            for name, prediction in (("frozen", frozen), ("full", full), ("controlled", controlled)):
                target = args.output_dir / dataset / name
                target.mkdir(parents=True, exist_ok=True)
                prediction = prediction[0, 0].cpu().float()
                np.save(target / f"{sample_id}.npy", prediction.numpy())


if __name__ == "__main__":
    main()
