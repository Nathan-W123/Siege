"""Train CardNet on packed crops (see `prepare_cards`).

  python -m src.training.vision.train_cards --data data/vision/cards \
      --imagenet regnet_x_400mf-62229a5f.pth --out checkpoints/vision/cardnet.pt

Same way of running as `train_units`: a GPU when there is one, otherwise
`--procs` one-thread workers that share gradients, for `--minutes`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

from src.live.learned.backbone import load_imagenet, normalise
from src.live.learned.cardnet import CROP, CardNet, load_cardnet, save_cardnet
from src.live.learned.names import card_for_class
from src.training.vision.train_units import _average

SOURCES = ("y2026", "frames", "katacr", "junk")


class Crops:
    """One `<name>.npy` + `<name>.npz` pair."""

    def __init__(self, base: Path):
        z = np.load(f"{base}.npz")
        self.labels, self.sides, self.videos = z["labels"], z["sides"], z["videos"]
        self.pictures = np.load(f"{base}.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.labels)


def augment(picture: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A loosely placed box, any lighting, any video quality -> CROP x CROP."""
    size = picture.shape[0]
    scale = rng.uniform(0.78, 1.12) * size / CROP          # input px per output px
    sx, sy = scale * rng.uniform(0.92, 1.08), scale * rng.uniform(0.92, 1.08)
    cx = size / 2 + rng.uniform(-0.09, 0.09) * size
    cy = size / 2 + rng.uniform(-0.09, 0.09) * size
    if rng.random() < 0.5:
        sx = -sx
    image = Image.fromarray(picture)
    if rng.random() < 0.35:                                # low-resolution capture
        small = int(rng.uniform(0.3, 0.8) * size)
        image = image.resize((small, small), Image.Resampling.BOX).resize(
            (size, size), Image.Resampling.BILINEAR)
    image = image.transform((CROP, CROP), Image.Transform.AFFINE,
                            (sx, 0, cx - sx * CROP / 2, 0, sy, cy - sy * CROP / 2),
                            resample=Image.Resampling.BILINEAR)
    if rng.random() < 0.8:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.7, 1.35))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.7, 1.35))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.6, 1.4))
    if rng.random() < 0.15:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    out = np.asarray(image).copy()
    if rng.random() < 0.35:                                # something in front of it
        w, h = rng.integers(10, 38, 2)
        x, y = rng.integers(0, CROP - w), rng.integers(0, CROP - h)
        out[y:y + h, x:x + w] = rng.integers(0, 256, 3)
    return out


def center(picture: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(picture).resize((CROP, CROP), Image.Resampling.BILINEAR))


class Sampler:
    """Endless batches: rare classes more often, and each crop less often the
    more there are of its class from one recording, because those are near copies.

    What is rare is counted for each source by itself. Counted over all of them,
    a unit that only one source has many of is hardly ever shown as the others
    see it: with its look of 2026, a skeleton passed for a goblin."""

    def __init__(self, sets: list[Crops], classes: list[str], shares: list[float], seed: int):
        self.sets, self.rng = sets, np.random.default_rng(seed)
        self.index = {c: i for i, c in enumerate(classes)}
        self.shares = np.asarray(shares) / np.sum(shares)
        self.cdf = []
        for s in sets:
            per_class, groups = Counter(s.labels), Counter(zip(s.labels, s.videos))
            # A network that is trained further may not know every class.
            w = np.array([per_class[c] ** -0.5 * groups[c, v] ** -0.35 * (c in self.index)
                          for c, v in zip(s.labels, s.videos)])
            self.cdf.append(np.cumsum(w / w.sum()))

    def batch(self, n: int):
        pictures, labels, sides = [], [], []
        for _ in range(n):
            k = int(self.rng.choice(len(self.sets), p=self.shares))
            s = self.sets[k]
            i = min(int(np.searchsorted(self.cdf[k], self.rng.random())), len(s) - 1)
            pictures.append(augment(s.pictures[i], self.rng))
            labels.append(self.index[s.labels[i]])
            sides.append(int(s.sides[i]))
        return (normalise(np.stack(pictures)), torch.tensor(labels),
                torch.tensor(sides, dtype=torch.float32))


@torch.no_grad()
def predict(net: CardNet, crops: Crops, rows: np.ndarray, batch: int = 64):
    device = next(net.parameters()).device
    names, sides = [], []
    for at in range(0, len(rows), batch):
        x = normalise(np.stack([center(crops.pictures[i]) for i in rows[at:at + batch]]))
        a, b = net(x.to(device))
        names.append(a.softmax(1).cpu().numpy())
        sides.append(b.sigmoid().cpu().numpy())
    return np.concatenate(names), np.concatenate(sides)


def score(net: CardNet, crops: Crops, cards, rows: np.ndarray, rank=0, world=1) -> dict:
    """Shares of held-out crops that come out right.

    `exact`: the footage's own class. `card`: the project's card, over units
    only. `unit`: unit or not. `side`: ours or theirs, where known.
    """
    to_card = [card_for_class(c, cards) for c in net.classes]
    known = [i for i in rows if crops.labels[i] in set(net.classes)]
    mine = np.asarray(known[rank::world], dtype=int)
    tally = np.zeros(10)
    if len(mine):
        p, side = predict(net, crops, mine)
        best = p.argmax(1)
        is_unit = np.array([c is not None for c in to_card])
        p_unit = p[:, is_unit].sum(1)
        columns = defaultdict(list)
        for k, c in enumerate(to_card):
            if c:
                columns[c].append(k)
        names = list(columns)
        by_card = np.stack([p[:, columns[c]].sum(1) for c in names], 1)
        card_best = by_card.argmax(1)
        sure = by_card.max(1) / np.maximum(p_unit, 1e-6)
        for j, i in enumerate(mine):
            truth = card_for_class(str(crops.labels[i]), cards)
            tally[0] += 1
            tally[1] += net.classes[best[j]] == crops.labels[i]
            tally[2] += (p_unit[j] > 0.5) == (truth is not None)
            if truth:
                right = names[card_best[j]] == truth
                tally[3] += 1
                tally[4] += right
                tally[5] += sure[j] >= 0.7
                tally[6] += right and sure[j] >= 0.7
            if crops.sides[i] >= 0:
                tally[7] += 1
                tally[8] += (side[j] > 0.5) == (crops.sides[i] == 1)
    t = torch.from_numpy(tally)
    if world > 1:
        dist.all_reduce(t)
    n, exact, unit, units, card, sure_n, sure_right, sided, side_right, _ = t.tolist()
    return dict(crops=int(n), exact=round(exact / max(n, 1), 3), unit=round(unit / max(n, 1), 3),
                card=round(card / max(units, 1), 3),
                sure_share=round(sure_n / max(units, 1), 3),
                card_when_sure=round(sure_right / max(sure_n, 1), 3),
                side=round(side_right / max(sided, 1), 3))


def run(rank: int, args) -> None:
    from src.simulator.cards import load_cards

    world = args.procs
    cuda = torch.cuda.is_available() and world == 1
    device = torch.device("cuda" if cuda else "cpu")
    if world > 1:
        torch.set_num_threads(1)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(args.port))
        dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(args.seed + rank)
    data, cards = Path(args.data), load_cards()
    share = dict(y2026=args.share_2026, frames=args.share_frames, junk=args.share_junk)
    share["katacr"] = 1 - sum(share.values())
    names = [s for s in SOURCES if (data / f"{s}_train.npz").exists() and share[s] > 0]
    train = [Crops(data / f"{s}_train") for s in names]
    val = {s: Crops(data / f"{s}_val") for s in SOURCES if (data / f"{s}_val.npz").exists()}
    if args.resume:
        net = load_cardnet(args.resume)
    else:
        torch.manual_seed(args.seed)
        net = CardNet(sorted({str(c) for s in train for c in s.labels}))
        if args.imagenet:
            load_imagenet(net, args.imagenet)
        torch.manual_seed(args.seed + rank)
    sampler = Sampler(train, net.classes, [share[s] for s in names], args.seed * 1000 + rank)
    net = net.to(device, memory_format=torch.channels_last).train()
    slow = [p for n, p in net.named_parameters() if n.startswith(("stem", "trunk_output"))]
    fast = [p for n, p in net.named_parameters() if not n.startswith(("stem", "trunk_output"))]
    opt = torch.optim.AdamW([{"params": slow, "scale": 0.5}, {"params": fast, "scale": 1.0}],
                            lr=args.lr, weight_decay=0.05)
    ema = copy.deepcopy(net).eval()
    log = open(Path(args.out).with_suffix(".log.jsonl"), "a") if rank == 0 else None
    began, step, seen, tally = time.time(), 0, 0, {}
    next_eval = args.eval_minutes * 60

    def evaluate(final: bool) -> None:
        if world > 1:
            with torch.no_grad():
                _average([b for b in ema.buffers() if b.dtype.is_floating_point], world)
        if rank == 0:
            save_cardnet(ema, args.out, step=step)
        for name, crops in val.items():
            rows = np.arange(len(crops))
            if not final:
                rows = np.random.default_rng(3).permutation(len(crops))[:900]
            s = score(ema, crops, cards, rows, rank, world)
            if rank == 0:
                line = dict(step=step, min=round((time.time() - began) / 60, 1), val=name, **s)
                print(json.dumps(line), flush=True)
                print(json.dumps(line), file=log, flush=True)

    while True:
        progress = torch.tensor(min(1.0, (time.time() - began) / (args.minutes * 60)))
        due = torch.tensor(float(time.time() - began > next_eval))
        if world > 1:
            dist.broadcast(progress, 0)
            dist.broadcast(due, 0)
        if due > 0:
            next_eval += args.eval_minutes * 60
            evaluate(False)
        progress = float(progress)
        if progress >= 1.0:
            break
        lr = args.lr * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = lr * g["scale"]
        x, y, side = sampler.batch(args.batch)
        logits, side_logit = net(x.to(device, memory_format=torch.channels_last))
        name_loss = F.cross_entropy(logits, y.to(device), label_smoothing=0.05)
        known = (side >= 0).float().to(device)
        side_loss = (F.binary_cross_entropy_with_logits(
            side_logit, side.clamp(min=0).to(device), reduction="none") * known
        ).sum() / known.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        (name_loss + 0.4 * side_loss).backward()
        with torch.no_grad():
            if world > 1:
                _average([p.grad for p in net.parameters()], world)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            d = min(0.999, (1 + step) / (10 + step))
            for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                if a.dtype.is_floating_point:
                    a.lerp_(b, 1 - d)
                else:
                    a.copy_(b)
        step += 1
        seen += args.batch * world
        for k, v in (("name", name_loss), ("side", side_loss)):
            tally[k] = 0.98 * tally.get(k, float(v)) + 0.02 * float(v)
        if rank == 0 and step % 100 == 0:
            print(json.dumps(dict(step=step, min=round((time.time() - began) / 60, 1),
                                  crops_per_s=round(seen / (time.time() - began)),
                                  lr=round(lr, 6), **{k: round(v, 3) for k, v in tally.items()})),
                  flush=True)
    evaluate(True)
    if world > 1:
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/vision/cards")
    ap.add_argument("--out", default="checkpoints/vision/cardnet.pt")
    ap.add_argument("--imagenet", help="torchvision regnet_x_400mf weights to start from")
    ap.add_argument("--resume", help="a CardNet file to continue from")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--eval-minutes", type=float, default=15)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32, help="crops per worker")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--share-2026", type=float, default=0.45,
                    help="how much of a batch comes from the 2026 table of crops")
    ap.add_argument("--share-frames", type=float, default=0.2,
                    help="how much of a batch is units cut out of the 2026 frames")
    ap.add_argument("--share-junk", type=float, default=0.0,
                    help="how much of a batch is false alarms collected by `find_junk`")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=29518)
    args = ap.parse_args()
    # The crops of 2021 to 2024 get what the others leave. With nothing left they would
    # be missing without a word.
    taken = args.share_2026 + args.share_frames + args.share_junk
    if round(taken, 6) >= 1 and (Path(args.data) / "katacr_train.npz").exists():
        raise SystemExit("--share-2026, --share-frames and --share-junk add up to "
                         f"{taken:.2f}. Keep them below 1: the rest is for the crops "
                         "of 2021 to 2024.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.procs > 1:
        torch.multiprocessing.spawn(run, args=(args,), nprocs=args.procs)
    else:
        run(0, args)


if __name__ == "__main__":
    main()
