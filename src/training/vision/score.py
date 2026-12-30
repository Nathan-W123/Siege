"""How good is a unit detector? The same scoring for every model.

A prediction counts as right when it is matched one-to-one to a labelled unit
whose centre is close: within 0.6 of the unit's own size, at least 14 px.
Precision is given only for footage in which every unit is labelled. In the
2026 set most finds without a label are real units that nobody labelled.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.distributed as dist

from src.live.learned.unitnet import (KIND_BAR, KIND_TOWER_BAR, KIND_UNIT, decode,
                                      to_input)
from src.training.vision.prepare import KIND_BACKGROUND, KIND_IGNORE

THRESHOLDS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)


def match(found, boxes) -> list[tuple[int, int]]:
    """Greedy one-to-one pairs (index in found, index in boxes), best score first."""
    pairs, used = [], set()
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]) for b in boxes]
    for i in sorted(range(len(found)), key=lambda i: -found[i].score):
        px, py = found[i].center
        best, best_d = None, 1.0
        for j, (cx, cy, w, h) in enumerate(centers):
            if j in used:
                continue
            d = math.hypot((px - cx) / max(0.6 * w, 14.0), (py - cy) / max(0.6 * h, 14.0))
            if d < best_d:
                best, best_d = j, d
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    return pairs


def inside(point, box) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _pick(data, n: int) -> np.ndarray:
    """A fixed sample of frames that have at least one labelled unit."""
    owner = np.repeat(np.arange(len(data)), np.diff(data.starts))
    ok = np.unique(owner[data.kinds == KIND_UNIT])
    return np.sort(np.random.default_rng(7).choice(ok, min(n, len(ok)), replace=False))


def score_sets(net, sets, n_frames: int, rank: int = 0, world: int = 1) -> dict:
    """Counts are summed over workers, so each worker scores its own share."""
    result = {}
    device = next(net.parameters()).device
    for name, data in sets.items():
        # per threshold: predicted, right place, right place and side, side known, known background hit
        tally = np.zeros((len(THRESHOLDS), 5))
        truth = np.zeros(1)
        bars = np.zeros((2, 3))
        for i in _pick(data, n_frames)[rank::world]:
            with torch.no_grad():
                out = net(to_input(data.image(i)).to(device, memory_format=torch.channels_last))
            found = decode({k: v.cpu() for k, v in out.items()}, threshold=(THRESHOLDS[0], 0.3, 0.3))
            boxes, kinds, sides, _ = data.labels(i)
            unit = np.flatnonzero(kinds == KIND_UNIT)
            hide = boxes[kinds == KIND_IGNORE]
            junk = boxes[kinds == KIND_BACKGROUND]
            truth += len(unit)
            for t, threshold in enumerate(THRESHOLDS):
                f = [x for x in found if x.kind == KIND_UNIT and x.score >= threshold]
                pairs = match(f, boxes[unit])
                hit = {a for a, _ in pairs}
                f_free = {a for a in range(len(f)) if a not in hit
                          and any(inside(f[a].center, b) for b in hide)}
                known = [(a, b) for a, b in pairs if sides[unit[b]] >= 0]
                right = sum((f[a].hostile > 0.5) == (sides[unit[b]] == 1) for a, b in known)
                bad = sum(any(inside(f[a].center, b) for b in junk)
                          for a in range(len(f)) if a not in hit and a not in f_free)
                tally[t] += (len(f) - len(f_free), len(pairs), right, len(known), bad)
            if data.complete:
                for b, kind in enumerate((KIND_BAR, KIND_TOWER_BAR)):
                    f = [x for x in found if x.kind == kind]
                    g = boxes[kinds == kind]
                    bars[b] += (len(f), len(match(f, g)), len(g))
        flat = torch.from_numpy(np.concatenate([tally.ravel(), truth, bars.ravel()]))
        if world > 1:
            dist.all_reduce(flat)
        flat = flat.numpy()
        tally = flat[:tally.size].reshape(tally.shape)
        truth = flat[tally.size]
        bars = flat[tally.size + 1:].reshape(2, 3)
        rows = {}
        for t, threshold in enumerate(THRESHOLDS):
            n, hit, right, known, bad = tally[t]
            p, r = hit / max(n, 1), hit / max(truth, 1)
            rows[str(threshold)] = row = dict(
                recall=round(r, 3), side=round(right / max(known, 1), 3), junk=int(bad),
                found=int(n))
            if data.complete:
                row.update(precision=round(p, 3), f1=round(2 * p * r / max(p + r, 1e-9), 3))
        result[name] = dict(units=int(truth), at=rows)
        if data.complete:
            for b, label in enumerate(("bar", "tower_bar")):
                n, hit, g = bars[b]
                result[name][label] = dict(precision=round(hit / max(n, 1), 3),
                                           recall=round(hit / max(g, 1), 3), labelled=int(g))
    return result


def print_scores(scores: dict) -> None:
    for name, s in scores.items():
        print(f"== {name}: {s['units']} labelled units"
              + "".join(f"; {k} P {s[k]['precision']} R {s[k]['recall']}"
                        for k in ("bar", "tower_bar") if k in s))
        for threshold, r in s["at"].items():
            print(f"   at {threshold:>4}: R {r['recall']:.3f} "
                  + (f"P {r['precision']:.3f} F1 {r['f1']:.3f} " if "f1" in r else "")
                  + f"side {r['side']:.3f} junk {r['junk']}", flush=True)
