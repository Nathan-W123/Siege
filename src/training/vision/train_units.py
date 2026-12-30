"""Train UnitNet on packed frames (see `prepare`).

  python -m src.training.vision.train_units --data data/vision/units \
      --imagenet regnet_x_400mf-62229a5f.pth --out checkpoints/vision/unitnet.pt

On a CUDA machine it uses the GPU. On a CPU it starts `--procs` one-thread
workers that share gradients, which is faster than one many-thread process.
`--minutes` stops the run on time: the learning rate follows the clock.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from src.live.learned.backbone import load_imagenet
from src.live.learned.unitnet import UnitNet, load_unitnet, save_unitnet
from src.training.vision.packed import PackedFrames, Sampler
from src.training.vision.score import print_scores, score_sets

# The 2026 frames miss some units. Where the network is already fairly sure of
# an unlabelled unit there, "nothing here" counts for only a tenth: real units
# survive because their labelled twins vote with full weight, while a repeated
# false alarm is still voted down.
DOUBT_ABOVE = 0.15
DOUBT_WEIGHT = 0.1


def focal_loss(logits, target, care, doubt):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    positive = target.ge(0.999).float()
    unsure = (doubt[:, None] > 0) & (p.detach() > DOUBT_ABOVE) & (target < 0.05)
    care = torch.where(unsure, care * DOUBT_WEIGHT, care)
    pos = -torch.log(p) * (1 - p).pow(2) * positive * care
    neg = -torch.log(1 - p) * p.pow(2) * (1 - target).pow(4) * (1 - positive) * care
    return (pos.sum() + neg.sum()) / positive.sum().clamp(min=1.0)


def box_loss(pred, target, weight):
    """Generalised IoU between two boxes that share a centre patch."""
    pl, pt, pr, pb = pred.unbind(1)
    tl, tt, tr, tb = target.unbind(1)
    inter = (torch.min(pl, tl) + torch.min(pr, tr)) * (torch.min(pt, tt) + torch.min(pb, tb))
    union = (pl + pr) * (pt + pb) + (tl + tr) * (tt + tb) - inter
    hull = (torch.max(pl, tl) + torch.max(pr, tr)) * (torch.max(pt, tt) + torch.max(pb, tb))
    giou = inter / (union + 1e-6) - (hull - union) / (hull + 1e-6)
    return ((1 - giou) * weight).sum() / weight.sum().clamp(min=1.0)


def side_loss(logits, target, weight):
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp(min=1.0)


def total_loss(out, t):
    parts = {
        "heat": focal_loss(out["heat"], t["heat"], t["care"], t["doubt"]),
        "box": 2.5 * box_loss(out["unit_box"], t["box"][:, 0], t["weight"][:, 0]),
        "bar": 1.5 * box_loss(out["bar_box"], t["box"][:, 1], t["weight"][:, 1]),
        "side": (side_loss(out["unit_side"], t["side"][:, 0], t["side_weight"][:, 0])
                 + 0.3 * side_loss(out["bar_side"], t["side"][:, 1], t["side_weight"][:, 1])),
    }
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def _average(tensors, world: int) -> None:
    flat = torch.cat([t.flatten() for t in tensors])
    dist.all_reduce(flat)
    flat /= world
    at = 0
    for t in tensors:
        t.copy_(flat[at:at + t.numel()].view_as(t))
        at += t.numel()


def run(rank: int, args) -> None:
    world = args.procs
    cuda = torch.cuda.is_available() and world == 1
    device = torch.device("cuda" if cuda else "cpu")
    if world > 1:
        torch.set_num_threads(1)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(args.port))
        dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(args.seed)
    data = Path(args.data)
    names = [n for n in ("y2026_train", "katacr_train") if (data / f"{n}.npz").exists()]
    share = {"y2026_train": args.share_2026, "katacr_train": 1 - args.share_2026}
    shares = np.asarray([share[n] for n in names])
    sampler = Sampler([PackedFrames(data / n) for n in names],
                      list(shares / shares.sum()), seed=args.seed * 1000 + rank)
    val = {n: PackedFrames(data / n) for n in ("katacr_val", "y2026_val")
           if (data / f"{n}.npz").exists()}

    if args.resume:
        net = load_unitnet(args.resume)
    else:
        net = UnitNet()
        if args.imagenet:
            load_imagenet(net, args.imagenet)
    net = net.to(device, memory_format=torch.channels_last).train()
    slow, fast = [], []
    for name, p in net.named_parameters():
        (slow if name.startswith(("stem", "trunk_output")) else fast).append(p)
    opt = torch.optim.AdamW([{"params": slow, "scale": 0.4}, {"params": fast, "scale": 1.0}],
                            lr=args.lr, weight_decay=0.03)
    ema = copy.deepcopy(net).eval()
    log = open(Path(args.out).with_suffix(".log.jsonl"), "a") if rank == 0 else None
    began, step, frames, tally = time.time(), 0, 0, {}
    next_eval = args.eval_minutes * 60
    while True:
        spent = time.time() - began
        progress = torch.tensor(min(1.0, spent / (args.minutes * 60)))
        if world > 1:
            dist.broadcast(progress, 0)            # every worker stops together
        progress = float(progress)
        if progress >= 1.0:
            break
        lr = args.lr * min(1.0, (step + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = lr * g["scale"]
        batch = {k: v.to(device) for k, v in sampler.batch(args.batch).items()}
        out = net(batch.pop("image").to(memory_format=torch.channels_last))
        loss, parts = total_loss(out, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            if world > 1:
                _average([p.grad for p in net.parameters()], world)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        with torch.no_grad():
            d = min(0.999, (1 + step) / (10 + step))
            for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                if a.dtype.is_floating_point:
                    a.lerp_(b, 1 - d)
                else:
                    a.copy_(b)
        step += 1
        frames += args.batch * world
        for k, v in parts.items():
            tally[k] = 0.98 * tally.get(k, v) + 0.02 * v
        if rank == 0 and step % 100 == 0:
            line = dict(step=step, min=round((time.time() - began) / 60, 1),
                        fps=round(frames / (time.time() - began), 1), lr=round(lr, 6),
                        **{k: round(v, 3) for k, v in tally.items()})
            print(json.dumps(line), flush=True)
            print(json.dumps(line), file=log, flush=True)
        due = torch.tensor(float(time.time() - began > next_eval))
        if world > 1:
            dist.broadcast(due, 0)
        if due > 0:
            next_eval += args.eval_minutes * 60
            _evaluate(ema, val, args, rank, world, step, log)
    _evaluate(ema, val, args, rank, world, step, log)
    if world > 1:
        dist.destroy_process_group()


def _evaluate(ema, val, args, rank, world, step, log) -> None:
    if world > 1:
        with torch.no_grad():
            _average([b for n, b in ema.named_buffers() if b.dtype.is_floating_point], world)
    if rank == 0:
        save_unitnet(ema, args.out, step=step)
    scores = score_sets(ema, val, args.val_frames, rank, world)
    if rank == 0:
        print_scores(scores)
        print(json.dumps(dict(step=step, scores=scores)), file=log, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/vision/units")
    ap.add_argument("--out", default="checkpoints/vision/unitnet.pt")
    ap.add_argument("--imagenet", help="torchvision regnet_x_400mf weights to start from")
    ap.add_argument("--resume", help="a UnitNet file to continue from")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--eval-minutes", type=float, default=20)
    ap.add_argument("--val-frames", type=int, default=240)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=5, help="frames per worker")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--share-2026", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=29517)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.procs > 1:
        torch.multiprocessing.spawn(run, args=(args,), nprocs=args.procs)
    else:
        run(0, args)


if __name__ == "__main__":
    main()
