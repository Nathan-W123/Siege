"""Collect the detector's own false alarms, for CardNet to learn to reject.

  python -m src.training.vision.find_junk \
      --units  checkpoints/vision/unitnet.pt \
      --katacr <clash-royale-detection-dataset> \
      --packed data/vision/units \
      --out    data/vision/cards

The 2021-24 training frames are searched one by one: every unit in them is
labelled, so a box far from every label really is a mistake. In a 2026 frame it
could just as well be a unit that nobody labelled. There the empty arena is
searched instead, which is what is left when all frames of a match are put
together: whatever the detector finds in it is scenery, a tower or a button,
or a building that stood there for most of the match, which the labels tell.

Output: `junk_train.npy` + `junk_train.npz`, used by `train_cards --share-junk`.
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.live.learned.cardnet import cut
from src.live.learned.frame import FRAME_H, FRAME_W
from src.live.learned.names import is_unit
from src.live.learned.unitnet import KIND_UNIT, decode, load_unitnet, to_input
from src.training.vision.packed import PackedFrames
from src.training.vision.prepare import KIND_IGNORE, katacr_items
from src.training.vision.prepare_cards import SIZE, _save

VIEWS = 45              # frames of a match that make up its empty arena
SAME_LOOK = 14.0        # mean grey levels by which an uncovered spot may differ
STAYS = 0.2             # a unit labelled in more of the views may be part of the empty arena

_net = _frames = None


def _start(weights: str, packed: Path | None = None) -> None:
    global _net, _frames
    torch.set_num_threads(1)
    _net = load_unitnet(weights)
    _frames = PackedFrames(packed / "y2026_train") if packed else None


def is_false_alarm(found, units: np.ndarray) -> bool:
    """Whether a found box has nothing to do with any labelled unit.

    A box that is merely loose, or that covers half of a unit, is a badly
    placed hit. Calling it junk would teach CardNet to reject real units.
    """
    if not len(units):
        return True
    w = np.minimum(found.x1, units[:, 2]) - np.maximum(found.x0, units[:, 0])
    h = np.minimum(found.y1, units[:, 3]) - np.maximum(found.y0, units[:, 1])
    shared = np.maximum(w, 0) * np.maximum(h, 0)
    smaller = np.minimum(found.width * found.height,
                         (units[:, 2] - units[:, 0]) * (units[:, 3] - units[:, 1]))
    return bool((shared / np.maximum(smaller, 1.0)).max() < 0.15)


def _search(args) -> list[np.ndarray]:
    jpg, txt, names, threshold = args
    units = []
    for line in Path(txt).read_text().splitlines():
        p = line.split()
        if len(p) >= 6 and is_unit(names[int(p[0])]):
            cx, cy, w, h = (float(v) for v in p[1:5])
            units.append(((cx - w / 2) * FRAME_W, (cy - h / 2) * FRAME_H,
                          (cx + w / 2) * FRAME_W, (cy + h / 2) * FRAME_H))
    units = np.asarray(units, np.float32).reshape(-1, 4)
    frame = Image.open(jpg).convert("RGB")
    if frame.size != (FRAME_W, FRAME_H):
        frame = frame.resize((FRAME_W, FRAME_H), Image.Resampling.BILINEAR)
    with torch.no_grad():
        found = decode(_net(to_input(frame)), threshold=(threshold, 2.0, 2.0))
    return [cut(frame, (f.x0, f.y0, f.x1, f.y1), SIZE) for f in found
            if f.kind == KIND_UNIT and is_false_alarm(f, units)]


def _labelled(i: int) -> np.ndarray:
    """Boxes of all units known in a packed frame, however sure their names are."""
    boxes, kinds, _, _ = _frames.labels(i)
    return boxes[np.isin(kinds, (KIND_UNIT, KIND_IGNORE))]


def _search_empty_arena(args) -> list[np.ndarray]:
    """What is found in a 2026 arena without any units, as seen in up to four
    frames of the match in which nothing covers the spot."""
    rows, threshold = args
    views = np.stack([np.asarray(_frames.image(i).convert("RGB")) for i in rows])
    empty = np.median(views, axis=0).astype(np.uint8)
    with torch.no_grad():
        found = decode(_net(to_input(empty)), threshold=(threshold, 2.0, 2.0))
    crops, labelled = [], [_labelled(i) for i in rows]
    for f in found:
        occupied = sum(not is_false_alarm(f, units) for units in labelled)
        if f.kind != KIND_UNIT or occupied > STAYS * len(rows):
            continue
        x0, y0, x1, y1 = (int(v / 2) for v in (f.x0, f.y0, f.x1 + 1, f.y1 + 1))
        spot = np.s_[:, y0:y1 + 1, x0:x1 + 1]
        differs = np.abs(views[spot].astype(int) - empty[None][spot]).mean((1, 2, 3))
        free = np.flatnonzero(differs < SAME_LOOK)
        for k in free[np.linspace(0, len(free) - 1, min(4, len(free))).astype(int)]:
            frame = Image.fromarray(views[k]).resize((FRAME_W, FRAME_H), Image.Resampling.BILINEAR)
            crops.append(cut(frame, (f.x0, f.y0, f.x1, f.y1), SIZE))
    return crops


def _matches(packed: Path) -> list[tuple[str, list[int]]]:
    """(recording, evenly spread frames) of every 2026 training match."""
    frames, by_match = PackedFrames(packed / "y2026_train"), defaultdict(list)
    for i, (video, path) in enumerate(zip(frames.videos, frames.frames)):
        by_match[str(video), str(path).rpartition("/")[0]].append(i)
    return [(video, [rows[k] for k in np.linspace(0, len(rows) - 1, VIEWS).astype(int)])
            for (video, _), rows in sorted(by_match.items()) if len(rows) >= VIEWS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", type=Path, default=Path("checkpoints/vision/unitnet.pt"))
    ap.add_argument("--katacr", type=Path)
    ap.add_argument("--packed", type=Path, help="output folder of `prepare`, for the 2026 arenas")
    ap.add_argument("--out", type=Path, default=Path("data/vision/cards"))
    ap.add_argument("--threshold", type=float, default=0.12,
                    help="also look at sightings this faint, as live play does")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    items = [i for i in katacr_items(args.katacr) if i[0] == "train"] if args.katacr else []
    matches = _matches(args.packed) if args.packed else []
    pictures, videos = [], []
    with ProcessPoolExecutor(args.jobs, initializer=_start,
                             initargs=(str(args.units), args.packed)) as pool:
        frames = pool.map(_search, [(*payload, args.threshold) for _, _, _, payload in items],
                          chunksize=16)
        arenas = pool.map(_search_empty_arena, [(rows, args.threshold) for _, rows in matches])
        for video, crops in [*zip((i[1] for i in items), frames),
                             *zip((m[0] for m in matches), arenas)]:
            pictures += crops
            videos += [video] * len(crops)
    _save(args.out, "junk_train", pictures, ["drop"] * len(pictures), [-1] * len(pictures), videos)


if __name__ == "__main__":
    main()
