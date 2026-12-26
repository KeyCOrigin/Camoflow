#!/usr/bin/env python3
"""Train one of the mask-refinement controls on a detector cache."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from camoflow import head as flow_head

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
EPOCHS = 10
BATCH = 16


class FeatureAdapter(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.project = nn.Conv2d(input_channels, 64, 1)

    def forward(self, feature, target_size):
        feature = self.project(feature)
        if feature.shape[-2:] != target_size:
            feature = F.interpolate(
                feature, size=target_size, mode="bilinear", align_corners=False
            )
        return feature


def initial_hash(modules):
    digest = hashlib.sha256()
    for module in modules:
        if module is None:
            continue
        for key, value in module.state_dict().items():
            digest.update(key.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_cache(detector):
    directory_name = {
        "zoomnext_b4": "zoomnext_b4",
        "sinet_v2": "sinet_v2",
        "bgnet": "bgnet",
    }[detector]
    directory = ROOT / "cache" / directory_name
    shards = [
        torch.load(
            directory / f"shard_{index:02d}_of_04.pt",
            map_location="cpu",
            weights_only=False,
        )
        for index in range(4)
    ]
    for left, right in zip(shards, shards[1:]):
        if left["end"] != right["start"]:
            raise RuntimeError("noncontiguous cache shards")
    cache = {
        key: torch.cat([shard[key] for shard in shards])
        for key in ("feature", "logit", "gt")
    }
    cache["meta"] = [tuple(row) for shard in shards for row in shard["meta"]]
    cache["train_count"] = int(shards[0]["train_count"])
    if len(cache["meta"]) != cache["feature"].shape[0] or len(
        set(cache["meta"])
    ) != len(cache["meta"]):
        raise RuntimeError("cache IDs are missing or duplicated")
    if not all(
        torch.isfinite(block).all()
        for key in ("feature", "logit", "gt")
        for block in cache[key].split(64)
    ):
        raise FloatingPointError("nonfinite detector cache")
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--detector", choices=("zoomnext_b4", "sinet_v2", "bgnet"), required=True
    )
    parser.add_argument(
        "--method", choices=("dice", "direct", "camoflow"), required=True
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = ROOT / "outputs/train_exp14"
    group = f"{args.detector}_{args.method}"
    checkpoint_dir = output / "checkpoints" / group
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (output / "training_logs").mkdir(exist_ok=True)
    cache = load_cache(args.detector)
    device = torch.device(args.device)
    torch.manual_seed(SEED + 1200)
    torch.cuda.manual_seed_all(SEED + 1200)
    adapter = (
        FeatureAdapter(cache["feature"].shape[1]).to(device)
        if args.detector == "sinet_v2"
        else None
    )
    head = flow_head.FlowHead().to(device)
    modules = [adapter, head]
    digest = initial_hash(modules)
    parameters = [
        parameter
        for module in modules
        if module is not None
        for parameter in module.parameters()
    ]
    optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=1e-4)
    steps = math.ceil(cache["train_count"] / BATCH)
    total_steps = steps * EPOCHS

    def lr_factor(step):
        return (
            (step + 1) / steps
            if step < steps
            else 0.5
            * (
                1
                + math.cos(
                    math.pi * min(1, (step - steps) / max(total_steps - steps, 1))
                )
            )
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    start_epoch = 0
    logs = []
    resume_path = checkpoint_dir / "latest_resume.pt"
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["initial_sha256"] != digest:
            raise RuntimeError("resume initialization hash mismatch")
        if adapter is not None:
            adapter.load_state_dict(saved["adapter"], strict=True)
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = int(saved["epoch"])
        logs = saved["logs"]

    train_count = cache["train_count"]
    rng = np.random.default_rng(SEED)
    order = np.arange(train_count)
    time_generator = torch.Generator(device="cpu").manual_seed(SEED + 1201)
    timed = []
    for _ in range(EPOCHS):
        values = []
        for start in range(0, train_count, BATCH):
            size = min(BATCH, train_count - start)
            sampled = torch.rand(size, generator=time_generator)
            zero = torch.rand(size, generator=time_generator) < 0.3
            values.append((sampled, zero))
        timed.append(values)

    for _ in range(start_epoch):
        rng.shuffle(order)
    for epoch in range(start_epoch, EPOCHS):
        rng.shuffle(order)
        totals = {key: 0.0 for key in ("loss", "fm", "dice", "grad_norm")}
        started = time.time()
        for step, start in enumerate(range(0, train_count, BATCH)):
            indices = torch.as_tensor(order[start : start + BATCH], dtype=torch.long)
            feature = cache["feature"][indices].float().to(device)
            p0 = cache["logit"][indices].float().sigmoid().to(device)
            target = cache["gt"][indices].float().to(device)
            sampled, zero = timed[epoch][step]
            time_value = sampled[: len(indices)].to(device)
            zero = zero[: len(indices)].to(device)
            time_value = torch.where(zero, torch.zeros_like(time_value), time_value)
            residual = target - p0
            if adapter is not None:
                feature = adapter(feature, (p0.shape[-2] // 4, p0.shape[-1] // 4))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=device.type == "cuda"
            ):
                if args.method == "camoflow":
                    state = p0 + time_value[:, None, None, None] * residual
                    fm_velocity = head(feature, state, time_value)
                    fm = F.mse_loss(fm_velocity.float(), residual.float())
                else:
                    fm_velocity = head(feature, p0, torch.zeros_like(time_value))
                    fm = (
                        F.mse_loss(fm_velocity.float(), residual.float())
                        if args.method == "direct"
                        else torch.zeros((), device=device)
                    )
                dice_velocity = head(feature, p0, torch.zeros_like(time_value))
                dice = flow_head.dice_loss((p0 + dice_velocity).clamp(0, 1), target)
                loss = 0.1 * dice if args.method == "dice" else fm + 0.1 * dice
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss in {group}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"nonfinite gradient in {group}")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            totals["loss"] += float(loss.detach())
            totals["fm"] += float(fm.detach())
            totals["dice"] += float(dice.detach())
            totals["grad_norm"] += float(grad_norm)
        row = {
            "detector": args.detector,
            "method": args.method,
            "epoch": epoch + 1,
            "updates": steps,
            "seconds": time.time() - started,
            "initial_sha256": digest,
            "trainable_params": sum(parameter.numel() for parameter in parameters),
            "lr": optimizer.param_groups[0]["lr"],
            **{key: value / steps for key, value in totals.items()},
        }
        logs.append(row)
        log_path = output / "training_logs" / f"{group}.csv"
        with log_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(logs)
        checkpoint = {
            "head": head.state_dict(),
            "adapter": adapter.state_dict() if adapter else None,
            "epoch": epoch + 1,
            "group": group,
            "initial_sha256": digest,
        }
        torch.save(checkpoint, checkpoint_dir / f"{group}_epoch{epoch + 1:02d}.pth")
        torch.save(
            {
                **checkpoint,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "logs": logs,
            },
            resume_path,
        )
        print(json.dumps({"phase": "epoch", **row}), flush=True)
    print(
        json.dumps(
            {
                "phase": "complete",
                "group": group,
                "checkpoint": str(checkpoint_dir / f"{group}_epoch10.pth"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
