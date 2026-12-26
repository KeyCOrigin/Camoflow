#!/usr/bin/env python3
"""Train matched Direct/CamoFlow heads on the frozen BiRefNet-V2 cache."""

from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from camoflow import head as flow_head

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/train_birefnet"
EPOCHS = 10
BATCH = 16
DICE_WEIGHT = 0.1


class FeatureAdapter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv2d(channels, 64, 1)

    def forward(self, x):
        return self.project(x)


def hash_modules(modules):
    h = hashlib.sha256()
    for mod in modules:
        for key, value in mod.state_dict().items():
            h.update(key.encode())
            h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_cache():
    paths = sorted((ROOT / "cache/birefnet_v2_cod").glob("train_dev_rank*_of_04.pt"))
    if len(paths) != 4:
        raise FileNotFoundError(
            f"expected 4 complete train/dev cache shards, found {len(paths)}"
        )
    payload = [
        torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in paths
    ]
    lookup = {}
    for shard_index, shard in enumerate(payload):
        for local, meta in enumerate(shard["meta"]):
            index = int(meta[0])
            if index in lookup:
                raise RuntimeError(f"duplicate cache sample index {index}")
            lookup[index] = (shard_index, local)
    if len(lookup) != 4040 or set(lookup) != set(range(4040)):
        raise RuntimeError("fixed cache index coverage failure")
    return {"parts": payload, "lookup": lookup, "train_count": 3232}


def fetch_batch(cache, indices):
    grouped = {}
    for index in indices:
        part, local = cache["lookup"][int(index)]
        grouped.setdefault(part, []).append(local)
    p0 = []
    feature = []
    gt = []
    for part, local_ids in grouped.items():
        ids = torch.as_tensor(local_ids, dtype=torch.long)
        shard = cache["parts"][part]
        p0.append(shard["p0"].index_select(0, ids))
        feature.append(shard["feature"].index_select(0, ids))
        gt.append(shard["gt"].index_select(0, ids))
    return (
        torch.cat(p0).float().unsqueeze(1),
        torch.cat(feature).float(),
        torch.cat(gt).float().unsqueeze(1),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["direct", "camoflow"], required=True)
    ap.add_argument("--seed", type=int, choices=[42, 123, 2026], required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(3)
    seed = a.seed
    cache = load_cache()
    device = torch.device(a.device)
    torch.manual_seed(seed + 1200)
    torch.cuda.manual_seed_all(seed + 1200)
    adapter = FeatureAdapter(cache["parts"][0]["feature"].shape[1]).to(device)
    head = flow_head.FlowHead().to(device)
    modules = [adapter, head]
    initial = hash_modules(modules)
    params = [p for m in modules for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    steps = math.ceil(cache["train_count"] / BATCH)
    total = steps * EPOCHS

    def lr_factor(step):
        return (
            (step + 1) / steps
            if step < steps
            else 0.5
            * (1 + math.cos(math.pi * min(1.0, (step - steps) / max(1, total - steps))))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    group = f"{a.method}_seed{seed}"
    ckdir = OUT / "checkpoints" / group
    ckdir.mkdir(parents=True, exist_ok=True)
    (OUT / "training_logs").mkdir(exist_ok=True)
    start_epoch = 0
    logs = []
    resume_path = ckdir / "latest_resume.pt"
    if a.resume and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["initial_sha256"] != initial:
            raise RuntimeError("resume initialization hash mismatch")
        adapter.load_state_dict(state["adapter"], strict=True)
        head.load_state_dict(state["head"], strict=True)
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"])
        logs = state["logs"]
    rng = np.random.default_rng(seed)
    order = np.arange(cache["train_count"])
    gen = torch.Generator(device="cpu").manual_seed(seed + 1201)
    times = []
    for epoch in range(EPOCHS):
        values = []
        for start in range(0, cache["train_count"], BATCH):
            n = min(BATCH, cache["train_count"] - start)
            u = torch.rand(n, generator=gen)
            zero = torch.rand(n, generator=gen) < 0.3
            values.append((u, zero))
        times.append(values)
    for _ in range(start_epoch):
        rng.shuffle(order)
    for epoch in range(start_epoch, EPOCHS):
        rng.shuffle(order)
        sums = {"loss": 0.0, "fm": 0.0, "dice": 0.0, "grad_norm": 0.0}
        t0 = time.time()
        for step, start in enumerate(range(0, cache["train_count"], BATCH)):
            ix = order[start : start + BATCH]
            p0_cpu, feature_cpu, gt_cpu = fetch_batch(cache, ix)
            p0 = p0_cpu.to(device)
            f = adapter(feature_cpu.to(device))
            y = gt_cpu.to(device)
            u, zero = times[epoch][step]
            t = torch.where(zero, torch.zeros_like(u), u).to(device)
            residual = y - p0
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                if a.method == "camoflow":
                    state = p0 + t[:, None, None, None] * residual
                    v = head(f, state, t)
                    fm = F.mse_loss(v.float(), residual.float())
                else:
                    v = head(f, p0, torch.zeros_like(t))
                    fm = F.mse_loss(v.float(), residual.float())
                v0 = v if a.method == "direct" else head(f, p0, torch.zeros_like(t))
                dice = flow_head.dice_loss((p0 + v0).clamp(0, 1), y)
                loss = fm + DICE_WEIGHT * dice
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{group} nonfinite loss")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(gn):
                raise FloatingPointError(f"{group} nonfinite gradient")
            opt.step()
            scheduler.step()
            for k, val in [("loss", loss), ("fm", fm), ("dice", dice)]:
                sums[k] += float(val.detach())
            sums["grad_norm"] += float(gn)
        row = {
            "detector": "birefnet_v2_cod",
            "method": a.method,
            "seed": seed,
            "epoch": epoch + 1,
            "updates": steps,
            "seconds": time.time() - t0,
            "initial_sha256": initial,
            "trainable_params": sum(p.numel() for p in params),
            "lr": opt.param_groups[0]["lr"],
            **{k: v / steps for k, v in sums.items()},
        }
        logs.append(row)
        write_csv(OUT / "training_logs" / f"{group}.csv", logs)
        state = {
            "adapter": adapter.state_dict(),
            "head": head.state_dict(),
            "group": group,
            "seed": seed,
            "epoch": epoch + 1,
            "initial_sha256": initial,
        }
        torch.save(state, ckdir / f"{group}_epoch{epoch+1:02d}.pth")
        torch.save(
            {
                **state,
                "optimizer": opt.state_dict(),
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
                "checkpoint": str(ckdir / f"{group}_epoch10.pth"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
