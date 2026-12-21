#!/usr/bin/env python3
"""Train the final Dice-only, Direct, or Linear CamoFlow head from feature caches.

Cache format is a torch file with feature, p0, gt and train_count tensors. The
same script implements the Exp14/Exp15 optimizer, time sampling and objectives.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camoflow.core import FeatureAdapter, FlowHead, dice_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--method", choices=("dice", "direct", "camoflow"), required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--feature-channels", type=int, required=True)
    parser.add_argument("--adapter-mode", choices=("none", "conv1x1", "resize_conv1x1"), default="none")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    features = cache["feature"]
    p0 = cache["p0"]
    target = cache["gt"]
    train_count = int(cache["train_count"])
    if p0.dtype != torch.float32 or features.shape[1] != args.feature_channels:
        raise ValueError("cache dtype/channel mismatch: expected FP32 P0 and requested feature channels")
    if p0.shape[0] != features.shape[0] or target.shape[0] != features.shape[0]:
        raise ValueError("cache tensor count mismatch")
    torch.manual_seed(3226)
    torch.cuda.manual_seed_all(3226)
    if args.adapter_mode == "none" and args.feature_channels != 64:
        raise ValueError("Features with non-64 channel width require an adapter")
    if args.adapter_mode != "none" and args.feature_channels == 64:
        raise ValueError("The historical 64-channel detector interfaces do not use an adapter")
    if args.adapter_mode == "conv1x1":
        adapter = torch.nn.Conv2d(args.feature_channels, 64, 1).to(device)
    elif args.adapter_mode == "resize_conv1x1":
        adapter = FeatureAdapter(args.feature_channels).to(device)
    else:
        adapter = None
    head = FlowHead().to(device)
    modules = [module for module in (adapter, head) if module is not None]
    digest = hashlib.sha256()
    for module in modules:
        for name, value in module.state_dict().items():
            digest.update(name.encode()); digest.update(value.cpu().numpy().tobytes())
    parameters = [parameter for module in modules for parameter in module.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=1e-4)
    steps = math.ceil(train_count / args.batch_size)
    total = steps * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: (step + 1) / steps if step < steps else
        0.5 * (1 + math.cos(math.pi * min(1, (step - steps) / max(total - steps, 1)))))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    numpy_rng = np.random.default_rng(2026)
    time_rng = torch.Generator(device="cpu").manual_seed(3227)
    orders, time_batches = [], []
    order = np.arange(train_count)
    for _ in range(args.epochs):
        numpy_rng.shuffle(order)
        orders.append(order.copy())
        epoch_times = []
        for start in range(0, train_count, args.batch_size):
            size = min(args.batch_size, train_count - start)
            sampled = torch.rand(size, generator=time_rng)
            zero = torch.rand(size, generator=time_rng) < 0.3
            epoch_times.append((sampled, zero))
        time_batches.append(epoch_times)
    logs = []
    output = Path(args.checkpoint_dir); output.mkdir(parents=True, exist_ok=True)
    resume_path = output / "latest_resume.pth"
    start_epoch = 0
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["initial_sha256"] != digest.hexdigest():
            raise RuntimeError("Resume checkpoint initialization does not match")
        head.load_state_dict(saved["head"], strict=True)
        if adapter is not None:
            adapter.load_state_dict(saved["adapter"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch, logs = int(saved["epoch"]), saved["logs"]
    for epoch in range(start_epoch, args.epochs):
        order = orders[epoch]
        totals = {name: 0.0 for name in ("loss", "fm", "dice")}
        for step, start in enumerate(range(0, train_count, args.batch_size)):
            ids = torch.as_tensor(order[start:start + args.batch_size], dtype=torch.long)
            f = features[ids].float().to(device)
            initial = p0[ids].to(device)
            y = target[ids].float().to(device)
            sampled, zero = time_batches[epoch][step]
            t = sampled[:len(ids)]
            zero = zero[:len(ids)]
            t = torch.where(zero, torch.zeros_like(t), t).to(device)
            residual = y - initial
            optimizer.zero_grad(set_to_none=True)
            target_size = (initial.shape[-2] // 4, initial.shape[-1] // 4)
            if args.adapter_mode == "resize_conv1x1":
                adapted = adapter(f, target_size)
            elif adapter is not None:
                adapted = adapter(f)
            else:
                adapted = f
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                if args.method == "camoflow":
                    velocity = head(adapted, initial + t[:, None, None, None] * residual, t)
                    fm = F.mse_loss(velocity.float(), residual.float())
                else:
                    velocity = head(adapted, initial, torch.zeros_like(t))
                    fm = F.mse_loss(velocity.float(), residual.float()) if args.method == "direct" else torch.zeros((), device=device)
                dice_velocity = head(adapted, initial, torch.zeros_like(t))
                dice = dice_loss((initial + dice_velocity).clamp(0, 1), y)
                loss = 0.1 * dice if args.method == "dice" else fm + 0.1 * dice
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if not torch.isfinite(loss) or not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"Nonfinite loss or gradient in epoch {epoch + 1}, step {step + 1}")
            scaler.step(optimizer); scaler.update(); scheduler.step()
            totals["loss"] += float(loss.detach()); totals["fm"] += float(fm.detach()); totals["dice"] += float(dice.detach())
        row = {"epoch": epoch + 1, "updates": steps, "initial_sha256": digest.hexdigest(),
               "loss": totals["loss"] / steps, "fm": totals["fm"] / steps,
               "dice": totals["dice"] / steps}
        logs.append(row)
        checkpoint = {"head": head.state_dict(), "adapter": adapter.state_dict() if adapter else None,
                      "epoch": epoch + 1, "method": args.method, "initial_sha256": digest.hexdigest()}
        torch.save(checkpoint, output / f"{args.method}_epoch{epoch + 1:02d}.pth")
        torch.save({**checkpoint, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "logs": logs}, resume_path)
        with (output / "training_log.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=logs[0].keys()); writer.writeheader(); writer.writerows(logs)
        print(json.dumps(row), flush=True)


if __name__ == "__main__": main()
