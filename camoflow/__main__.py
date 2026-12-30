"""Run one detector per process to isolate upstream package imports."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, default_collate

from .spatial_support import spatial_support_blend
from . import legacy_cv2
from .detectors import CONFIGS, ROOT, Detector, Refiner

MANIFESTS = ROOT / "manifests"
DATASETS = {"COD10K": 2019, "CAMO": 250, "CHAMELEON": 76, "NC4K": 4121}
MODES = ("Frozen", "Full", "Controlled")


def prediction_maps(refiner, logits, feature, spatial_support=False):
    p0, full, controlled = refiner(logits, feature)
    maps = dict(zip(MODES, (p0, full, controlled)))
    if spatial_support:
        maps["Spatial_Support"] = spatial_support_blend(p0, full)
    return maps


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class Samples(Dataset):
    def __init__(self, rows, root, detector):
        self.rows = rows
        self.root = root
        self.detector = detector

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.detector.prepare(self.root / row["image_relpath"])


def score(predictions, mask):
    from .metrics import score_prediction

    return score_prediction(predictions, str(mask))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args, detector, refiners):
    source = read_rows(MANIFESTS / "official_test_ids.csv")
    excluded = {
        row["test_id"]
        for row in json.loads((MANIFESTS / "cod10k_exact_overlap.json").read_text())[
            "ids"
        ]
    }
    rows = [
        row
        for row in source
        if not (row["dataset"] == "COD10K" and row["id"] in excluded)
    ]
    ids = [(row["dataset"], row["id"]) for row in rows]
    counts = {name: sum(dataset == name for dataset, _ in ids) for name in DATASETS}
    if counts != DATASETS or len(ids) != len(set(ids)):
        raise ValueError(f"Official manifest mismatch: {counts}")
    args.output.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(
        Samples(rows, args.data_root, detector), batch_size=args.batch_size
    )
    results = []
    for step, images in enumerate(loader):
        logits, feature = detector.extract(images)
        for name, refiner in refiners.items():
            maps = {
                mode: prob[:, 0].cpu().half().numpy()
                for mode, prob in prediction_maps(refiner, logits, feature, args.spatial_support).items()
            }
            for local in range(len(logits)):
                row = rows[step * args.batch_size + local]
                for mode, predictions in maps.items():
                    if mode == "Frozen" and name != next(iter(refiners)):
                        continue
                    method = mode if mode == "Frozen" else f"{name} {mode}"
                    results.append(
                        {
                            "dataset": row["dataset"],
                            "id": row["id"],
                            "method": method,
                            **score(
                                predictions[local], args.data_root / row["gt_relpath"]
                            ),
                        }
                    )
        if (step + 1) % 100 == 0:
            print(
                f"Scored {min((step + 1) * args.batch_size, len(rows))}/{len(rows)} images",
                flush=True,
            )
    write_csv(args.output / "per_image.csv", results)
    groups = defaultdict(list)
    for row in results:
        groups[row["method"], row["dataset"]].append(row)
    metrics = tuple(key for key in results[0] if key not in {"method", "dataset", "id"})
    summaries = [
        {
            "method": method,
            "dataset": dataset,
            "n": len(values),
            **{
                metric: float(np.mean([row[metric] for row in values]))
                for metric in metrics
            },
        }
        for (method, dataset), values in groups.items()
    ]
    for method in dict.fromkeys(row["method"] for row in summaries):
        per_dataset = [row for row in summaries if row["method"] == method]
        summaries.append(
            {
                "method": method,
                "dataset": "macro_equal_dataset_weight",
                "n": len(rows),
                **{
                    metric: float(np.mean([row[metric] for row in per_dataset]))
                    for metric in metrics
                },
            }
        )
    write_csv(args.output / "summary.csv", summaries)


def training_target(detector, mask_path):
    size = (detector.size, detector.size)
    if detector.name == "sinet_v2":
        with Image.open(mask_path) as mask:
            target = np.asarray(
                mask.convert("L").resize(size, Image.Resampling.NEAREST)
            )
        return torch.from_numpy((target > 0).astype(np.uint8))[None]
    if detector.name == "bgnet":
        with Image.open(mask_path) as mask:
            target = np.asarray(
                mask.convert("L").resize(size, Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        return torch.from_numpy(target / 255)[None].half()
    if detector.name == "birefnet_v2_cod":
        import cv2

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)
        return (
            torch.from_numpy(cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR))
            .half()
            .div_(255)
        )
    mask = legacy_cv2.imread(str(mask_path), legacy_cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    target = legacy_cv2.resize(
        (mask > 0).astype(np.uint8), size, interpolation=legacy_cv2.INTER_NEAREST
    )
    return torch.from_numpy(target)[None]


def cache(args, detector):
    train = read_rows(MANIFESTS / "probe_train_3232.csv")
    dev = read_rows(MANIFESTS / "probe_val_808.csv")
    rows = train + dev
    assert len(train) == 3232 and len(dev) == 808
    biref = detector.name == "birefnet_v2_cod"
    b2 = detector.name == "zoomnext_b2"
    shards = 1 if b2 else 4
    ranks = range(shards) if args.shard is None else (args.shard,)
    key = "p0" if biref else "logit"
    for rank in ranks:
        if rank not in range(shards):
            raise ValueError(f"Expected shard index in [0, {shards})")
        start, end = (len(rows) * item // shards for item in (rank, rank + 1))
        indices = (
            list(range(rank, len(rows), shards)) if biref else list(range(start, end))
        )
        selected = [rows[index] for index in indices]
        path = (
            ROOT
            / "cache"
            / (
                "zoomnext_b2.pt"
                if b2
                else (
                    f"{detector.name}/train_dev_rank{rank:02d}_of_04.pt"
                    if biref
                    else f"{detector.name}/shard_{rank:02d}_of_04.pt"
                )
            )
        )
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        loader = DataLoader(
            Samples(selected, args.data_root, detector),
            batch_size=1 if biref else args.batch_size,
        )
        payload = {
            "train_count": len(train),
            "val_count": len(dev),
            "start": start,
            "end": end,
            "meta": [],
        }
        offset = 0
        for images in loader:
            logits, feature = detector.extract(images)
            values = {
                "feature": feature.cpu().half(),
                key: (logits.sigmoid()[:, 0] if biref else logits).cpu().half(),
            }
            values["gt"] = torch.stack(
                [
                    training_target(detector, args.data_root / row["gt_relpath"])
                    for row in selected[offset : offset + len(logits)]
                ]
            )
            for name, value in values.items():
                if name not in payload:
                    payload[name] = value.new_empty((len(indices), *value.shape[1:]))
                payload[name][offset : offset + len(value)].copy_(value)
            offset += len(logits)
            if offset % 100 == 0:
                print(
                    f"Cached shard {rank}: {offset}/{len(indices)} images", flush=True
                )
        for index, row in zip(indices, selected):
            if biref:
                payload["meta"].append(
                    (
                        index,
                        row["split"],
                        row["dataset"],
                        row["id"],
                        row["image_relpath"],
                        row["gt_relpath"],
                    )
                )
            else:
                payload["meta"].append((row["dataset"], row["id"], row["split"]))
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("infer", "evaluate", "cache"))
    parser.add_argument("--detector", required=True, choices=CONFIGS)
    parser.add_argument("--detector-weights", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--head", type=Path, action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--spatial-support", action="store_true",
                        help="include the 7×7 Spatial Support prediction in infer or evaluate")
    args = parser.parse_args()
    if args.command == "cache" and args.spatial_support:
        parser.error("--spatial-support applies to infer and evaluate")
    if args.command != "cache" and (not args.head or args.output is None):
        parser.error("infer and evaluate require --head and --output")
    if args.command == "infer" and (
        args.image is None or len(args.head) != 1 or args.output.suffix != ".npz"
    ):
        parser.error("infer requires one --head, --image and an .npz output")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(3)
    detector = Detector(args.detector, args.detector_weights, args.repo, args.device)
    if args.command == "cache":
        cache(args, detector)
        return
    refiners = {
        path.stem: Refiner(args.detector, path, args.device) for path in args.head
    }
    if len(refiners) != len(args.head):
        parser.error("Head filenames must have unique stems")
    if args.command == "evaluate":
        evaluate(args, detector, refiners)
    else:
        logits, feature = detector.extract(
            default_collate([detector.prepare(args.image)])
        )
        outputs = prediction_maps(next(iter(refiners.values())), logits, feature, args.spatial_support)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            **{mode.lower(): p[0, 0].cpu().numpy() for mode, p in outputs.items()},
        )


if __name__ == "__main__":
    main()
