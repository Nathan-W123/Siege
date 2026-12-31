"""How well does the whole arena reader do on matches it has never seen?

  python -m src.training.vision.evaluate --katacr <clash-royale-detection-dataset>

Runs `ArenaReader` over the held-out 2021-24 recordings in the order they were
played and compares what the policy would be told with the labels: is each unit
there, whose is it, which card is it, on which tile, and what was made up.
Every unit in those recordings is labelled, so mistakes of both kinds count.

The last line is the same mistakes as an `obs_noise` block, so that a policy can
practise with them (configs/training_human.yaml).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.live.learned.frame import FRAME_H, FRAME_W
from src.live.learned.ground import tile_of
from src.live.learned.names import card_for_class, is_unit
from src.simulator.cards import load_cards
from src.training.vision.prepare import katacr_items

FPS = 30.0            # the frame numbers in the file names count at this rate
NEAR_TILES = 1.5      # a report this close to a labelled unit is about that unit


def recordings(root: Path):
    """(recording, [(seconds, picture path, label path, class names)]) in order."""
    parts = defaultdict(list)
    for split, video, name, (jpg, txt, names) in katacr_items(root):
        if split == "val":
            parts[video, str(Path(name).parent)].append((int(jpg.stem) / FPS, jpg, txt, names))
    for (video, _), frames in sorted(parts.items()):
        yield video, sorted(frames, key=lambda f: f[0])


def labelled_units(txt: Path, names, cards) -> list[tuple[str, bool, float, float]]:
    """(card, hostile, tile x, tile y) of every unit a person marked."""
    out = []
    for line in txt.read_text().splitlines():
        p = line.split()
        if len(p) < 6 or not is_unit(names[int(p[0])]):
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        box = ((cx - w / 2) * FRAME_W, (cy - h / 2) * FRAME_H,
               (cx + w / 2) * FRAME_W, (cy + h / 2) * FRAME_H)
        card = card_for_class(names[int(p[0])], cards) or ""
        out.append((card, int(p[5]) == 1, *tile_of(box, card, cards)))
    return out


def pair(seen, truth) -> list[tuple[int, int, float]]:
    """One-to-one pairs of reports and labelled units, closest first."""
    options = sorted((math.hypot(s.tile_x - t[2], s.tile_y - t[3]), i, j)
                     for i, s in enumerate(seen) for j, t in enumerate(truth))
    pairs, used_i, used_j = [], set(), set()
    for d, i, j in options:
        if d <= NEAR_TILES and i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            pairs.append((i, j, d))
    return pairs


class Tally:
    def __init__(self):
        self.frames = self.units = self.seen = self.hit = 0
        self.side = self.named = self.card = 0
        self.dx, self.dy = [], []

    def add(self, seen, truth) -> None:
        self.frames += 1
        self.units += len(truth)
        self.seen += len(seen)
        for i, j, _ in pair(seen, truth):
            s, t = seen[i], truth[j]
            self.hit += 1
            self.side += s.hostile == t[1]
            self.named += bool(s.card)
            self.card += s.card == t[0]
            self.dx.append(s.tile_x - t[2])
            self.dy.append(s.tile_y - t[3])

    def report(self) -> dict:
        def share(a, b):
            return round(a / b, 3) if b else None
        near = np.hypot(self.dx, self.dy) if self.dx else np.zeros(1)
        return dict(
            frames=self.frames, units=self.units,
            found=share(self.hit, self.units), true_reports=share(self.hit, self.seen),
            made_up_per_frame=share(self.seen - self.hit, self.frames),
            side_right=share(self.side, self.hit), card_named=share(self.named, self.hit),
            card_right=share(self.card, self.hit),
            tile_error_median=round(float(np.median(near)), 2),
            tile_error_sigma=round(float(np.sqrt(np.mean(near ** 2) / 2)), 2))


def run(read, reset, root: Path, cards, share: float = 1.0) -> dict[str, Tally]:
    """`read(picture, seconds)` returns perceived units; one tally per recording.

    `share`: only this part of each recording, from its start. Leaving frames
    out in between would be no fair test: units are followed from one to the next.
    """
    tallies: dict[str, Tally] = defaultdict(Tally)
    for video, frames in recordings(root):
        reset()
        for seconds, jpg, txt, names in frames[:math.ceil(share * len(frames))]:
            frame = Image.open(jpg).convert("RGB")
            if frame.size != (FRAME_W, FRAME_H):
                frame = frame.resize((FRAME_W, FRAME_H), Image.Resampling.BILINEAR)
            tallies[video].add(read(frame, seconds), labelled_units(txt, names, cards))
    return tallies


def total(tallies) -> Tally:
    out = Tally()
    for t in tallies:
        for name, value in vars(t).items():
            setattr(out, name, getattr(out, name) + value)
    return out


def as_noise(tally: Tally) -> dict:
    """The mistakes that were counted, as settings for `ObservationNoise`."""
    r = tally.report()
    phantoms, p = 3, np.linspace(0.0, 1.0, 1001)
    mean = sum(p ** k for k in range(1, phantoms + 1))      # each one needs the one before
    return dict(
        jitter_tiles=r["tile_error_sigma"],
        p_miss=round(1.0 - r["found"], 3),
        p_false_positive=round(float(p[np.abs(mean - r["made_up_per_frame"]).argmin()]), 3),
        max_false_positives=phantoms,
        p_identity_confusion=round(1.0 - r["card_right"], 3),
        p_side_flip=round(1.0 - r["side_right"], 3))


def main() -> None:
    from src.live.learned.reader import ArenaReader

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--katacr", type=Path, required=True)
    ap.add_argument("--units", type=Path, default=Path("checkpoints/vision/unitnet.pt"))
    ap.add_argument("--cards", type=Path, default=Path("checkpoints/vision/cardnet.pt"))
    ap.add_argument("--share", type=float, default=1.0,
                    help="use only this part of each recording, from its start")
    args = ap.parse_args()
    cards = load_cards()
    reader = ArenaReader.load(args.units, args.cards, cards)
    tallies = run(lambda frame, now: reader.read_frame(frame, now).units, reader.reset,
                  args.katacr, cards, args.share)
    for video, t in tallies.items():
        print(json.dumps({"recording": video, **t.report()}))
    everything = total(tallies.values())
    print(json.dumps({"recording": "ALL", **everything.report()}))
    if everything.hit:          # without a unit that was found there is no rate to give
        print(json.dumps({"obs_noise": as_noise(everything)}))


if __name__ == "__main__":
    main()
