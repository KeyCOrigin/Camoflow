#!/usr/bin/env python3
"""Matched training runs for Experiment 13B mechanism controls."""

from __future__ import annotations
import argparse, csv, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from camoflow import head as flow_head

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "train_b2"
CACHE = ROOT / "cache" / "zoomnext_b2.pt"
CONFIG = {"B0_linear_full": ("A1_linear", 1.0, True, True)}
EPOCHS = 10
BATCH = 16
SEED = 2026


def state_hash(net):
    d = hashlib.sha256()
    for k, v in net.state_dict().items():
        d.update(k.encode())
        d.update(v.detach().cpu().numpy().tobytes())
    return d.hexdigest()


def write(path, rows):
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def common_draws(n):
    rng = np.random.default_rng(SEED)
    order = np.arange(n)
    orders = []
    times = []
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1201)
    for _ in range(EPOCHS):
        rng.shuffle(order)
        orders.append(order.copy())
        epoch = []
        for start in range(0, n, BATCH):
            b = min(BATCH, n - start)
            u = torch.rand(b, generator=gen)
            z = torch.rand(b, generator=gen) < 0.3
            epoch.append((u, z))
        times.append(epoch)
    return orders, times


def train(name, device, cache, orders, times, resume=False):
    path_type, fm_scale, use_dice, use_fm = CONFIG[name]
    n = cache["train_count"]
    net = flow_head.FlowHead().to(device)
    torch.manual_seed(SEED + 1200)
    torch.cuda.manual_seed_all(SEED + 1200)
    net = flow_head.FlowHead().to(device)
    initial = state_hash(net)
    expected = "82e62fc08e86b9fe1708dd2fcf37f41d228bc3cc6c310b87b0b1746790afc10a"
    assert initial == expected
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = math.ceil(n / BATCH)
    total = EPOCHS * steps

    def lr_factor(s):
        return (
            (s + 1) / steps
            if s < steps
            else 0.5
            * (1 + math.cos(math.pi * min(1.0, (s - steps) / max(total - steps, 1))))
        )

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_factor)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    logs = []
    ckdir = OUT / "checkpoints" / name
    ckdir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    if resume and (ckdir / "latest_resume.pt").exists():
        saved = torch.load(
            ckdir / "latest_resume.pt", map_location="cpu", weights_only=False
        )
        net.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = int(saved["epoch"])
        logs = saved["logs"]
        if not logs or logs[0]["initial_state_sha256"] != initial:
            raise RuntimeError(f"{name} resume initialization audit failed")
    for ep in range(start_epoch, EPOCHS):
        net.train()
        order = orders[ep]
        acc = np.zeros(7, dtype=np.float64)
        start_time = time.time()
        for step, start in enumerate(range(0, n, BATCH)):
            ids = torch.as_tensor(order[start : start + BATCH], dtype=torch.long)
            feat = cache["feature"][ids].float().to(device)
            p0 = cache["logit"][ids].float().sigmoid().to(device)
            y = cache["gt"][ids].float().to(device)
            res = y - p0
            u, zero = times[ep][step]
            t = torch.where(zero, torch.zeros_like(u), u).to(device)
            if name == "B6_dice_only":
                state = p0
                t = torch.zeros_like(t)
                vel = res
            else:
                state, vel = p0 + t[:, None, None, None] * res, res
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=device.type == "cuda"
            ):
                dice_pred = net(feat, p0, torch.zeros_like(t)) if use_dice else None
                fm_pred = net(feat, state, t) if use_fm else None
                fm = (
                    F.mse_loss(fm_pred.float(), vel.float())
                    if use_fm
                    else torch.zeros((), device=device)
                )
                dice = (
                    flow_head.dice_loss((p0 + dice_pred).clamp(0, 1), y)
                    if use_dice
                    else torch.zeros((), device=device)
                )
                loss = fm_scale * fm + 0.1 * dice
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name} nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if not torch.isfinite(gn):
                raise FloatingPointError(f"{name} nonfinite gradients")
            scaler.step(opt)
            scaler.update()
            sched.step()
            acc += np.array(
                [
                    float(loss.detach()),
                    float(fm.detach()),
                    float(dice.detach()),
                    float(t.mean()),
                    float(vel.square().mean()) if use_fm else 0.0,
                    float(gn),
                    fm_scale,
                ]
            )
        row = {
            "group": name,
            "path": path_type,
            "fm_scale": fm_scale,
            "uses_fm": use_fm,
            "uses_dice": use_dice,
            "epoch": ep + 1,
            "updates": steps,
            "loss": acc[0] / steps,
            "fm_loss_unscaled": acc[1] / steps,
            "dice_loss_unweighted": acc[2] / steps,
            "mean_t": acc[3] / steps,
            "target_velocity_sq_mean": acc[4] / steps,
            "grad_norm": acc[5] / steps,
            "lr": opt.param_groups[0]["lr"],
            "seconds": time.time() - start_time,
            "initial_state_sha256": initial,
        }
        logs.append(row)
        write(OUT / "training_logs" / f"{name}.csv", logs)
        torch.save(
            {
                "model": net.state_dict(),
                "epoch": ep + 1,
                "group": name,
                "seed": SEED,
                "fm_scale": fm_scale,
                "uses_fm": use_fm,
                "uses_dice": use_dice,
                "initial_state_sha256": initial,
            },
            ckdir / f"{name}_epoch{ep+1:02d}.pth",
        )
        torch.save(
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": ep + 1,
                "logs": logs,
            },
            ckdir / "latest_resume.pt",
        )
        print(json.dumps({"phase": "epoch", **row}), flush=True)
    return ckdir / f"{name}_epoch10.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["camoflow", *CONFIG], default="camoflow")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.group = "B0_linear_full" if args.group == "camoflow" else args.group
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "training_logs").mkdir(exist_ok=True)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False, mmap=True)
    orders, times = common_draws(cache["train_count"])
    p = train(args.group, torch.device(args.device), cache, orders, times, args.resume)
    print(
        json.dumps({"phase": "complete", "group": args.group, "checkpoint": str(p)}),
        flush=True,
    )


if __name__ == "__main__":
    main()
