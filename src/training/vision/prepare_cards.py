"""Cut every labelled unit out of the two public footage sets for CardNet.

  python -m src.training.vision.prepare_cards \
      --crops   <train-*.parquet of the 2026 set's "crops" table> \
      --readme  <that set's README.md, which lists the class names> \
      --bundles <folder of unpacked 2026 bundles> \
      --packed  data/vision/units \
      --katacr  <clash-royale-detection-dataset> \
      --out     data/vision/cards

The 2026 table is crops a person named or confirmed (needs `pyarrow` to read):
one per unit, and few of the units everybody plays. So the same units are also
cut out of the 2026 frames that `prepare` packed, all along their way. The
2021-24 frames add units seen by whole-frame labelling: smaller, overlapped and
half hidden, which is how live play sees them.

Output, per split: `<source>_<split>.npy` (N x 112 x 112 x 3) + `.npz` labels.
"""
from __future__ import annotations

import argparse
import io
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.live.learned.cardnet import cut
from src.live.learned.frame import FRAME_H, FRAME_W
from src.live.learned.names import is_unit
from src.live.learned.unitnet import KIND_UNIT
from src.training.vision.classes import video_is_held_out
from src.training.vision.packed import PackedFrames
from src.training.vision.prepare import (SIDE_UNKNOWN, _load, katacr_items,
                                         track_side)

SIZE = 112              # a little more than CardNet looks at, for shifting about
PER_RECORDING = 160     # at most this many of one class from one recording

# The walking Furnace of 2026 shares nothing with the 2021-24 building.
KATACR_SKIP = frozenset({"furnace"})


def _square(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def _save(out: Path, name: str, pictures, labels, sides, videos) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}.npy", np.stack(pictures))
    np.savez_compressed(out / f"{name}.npz", labels=np.asarray(labels),
                        sides=np.asarray(sides, np.int8), videos=np.asarray(videos))
    print(f"{name}: {len(labels)} crops, {len(set(labels))} classes, "
          f"{len(set(videos))} recordings, side known for "
          f"{int((np.asarray(sides) >= 0).sum())}", flush=True)


# ---------------------------------------------------------------- 2026 crops

def _decode(raw: bytes) -> np.ndarray:
    return _square(Image.open(io.BytesIO(raw)))


def class_names(readme: Path) -> list[str]:
    """The class list in the header of the dataset's README."""
    import yaml

    header = yaml.safe_load(readme.read_text().split("---")[1])
    for table in header["dataset_info"]:
        if table["config_name"] == "crops":
            for feature in table["features"]:
                if feature["name"] == "label":
                    names = feature["dtype"]["class_label"]["names"]
                    return [names[str(i)] for i in range(len(names))]
    raise ValueError(f"{readme} does not list the class names of `crops`")


def pack_2026(table: Path, readme: Path, bundles: Path | None, out: Path, jobs: int) -> None:
    import pyarrow.parquet as pq

    data = pq.read_table(table)
    names = class_names(readme)
    rows = data.select(["label", "video_id", "track_id"]).to_pydict()
    pictures = [r["bytes"] for r in data.column("image").to_pylist()]
    tracks: dict[str, dict] = {}
    sides = []
    for label, video, track in zip(rows["label"], rows["video_id"], rows["track_id"]):
        if video not in tracks:
            raw = _load(bundles / video / "tracks.json") if bundles else {}
            tracks[video] = {t["id"]: t["boxes"] for t in raw.get("tracks", [])}
        boxes = tracks[video].get(track)
        name = names[label]
        sides.append(track_side(boxes, name) if boxes and is_unit(name) else SIDE_UNKNOWN)
    with ProcessPoolExecutor(jobs) as pool:
        squares = list(pool.map(_decode, pictures, chunksize=64))
    held = np.asarray([video_is_held_out(v) for v in rows["video_id"]])
    for split, keep in (("train", ~held), ("val", held)):
        i = np.flatnonzero(keep)
        _save(out, f"y2026_{split}", [squares[k] for k in i],
              [names[rows["label"][k]] for k in i], [sides[k] for k in i],
              [rows["video_id"][k] for k in i])


# ---------------------------------------------------------- units in frames

def _cut_all(args):
    (file, start, size), boxes = args
    with open(file, "rb") as f:
        f.seek(start)
        frame = Image.open(io.BytesIO(f.read(size))).convert("RGB")
    if frame.size != (FRAME_W, FRAME_H):
        frame = frame.resize((FRAME_W, FRAME_H), Image.Resampling.BILINEAR)
    return [cut(frame, b, SIZE) for b in boxes]


def pack_frames(source: str, frames: list, out: Path, jobs: int) -> None:
    """Cut units out of frames, given as (split, recording, picture, [(name,
    side, box)]), where a picture is (file, where it starts, bytes or -1)."""
    pool_of = defaultdict(list)
    for f, (split, video, _, rows) in enumerate(frames):
        for r, (name, _, _) in enumerate(rows):
            pool_of[split, video, name].append((f, r))
    rng = np.random.default_rng(0)
    chosen = defaultdict(list)
    for key in sorted(pool_of):
        rows = pool_of[key]
        for k in rng.permutation(len(rows))[:PER_RECORDING]:
            f, r = rows[k]
            chosen[f].append(r)
    order = sorted(chosen)
    cuts = [(frames[f][2], [frames[f][3][r][2] for r in chosen[f]]) for f in order]
    packed = defaultdict(lambda: ([], [], [], []))
    with ProcessPoolExecutor(jobs) as pool:
        for f, pictures in zip(order, pool.map(_cut_all, cuts, chunksize=16)):
            split, video, _, rows = frames[f]
            to = packed[split]
            for r, picture in zip(chosen[f], pictures):
                name, side, _ = rows[r]
                to[0].append(picture)
                to[1].append(name)
                to[2].append(side)
                to[3].append(video)
    for split, (pictures, names, sides, videos) in packed.items():
        _save(out, f"{source}_{split}", pictures, names, sides, videos)


def frames_2026(packed: Path) -> list:
    """The units of the packed 2026 frames whose name a person gave them; the
    machine's own guesses, marked `~`, are left out."""
    # Few recordings can all be in one part, and `prepare` writes no file for an empty one.
    splits = [s for s in ("train", "val") if (packed / f"y2026_{s}.npz").exists()]
    if not splits:
        raise FileNotFoundError(f"There are no packed 2026 frames in {packed}.")
    out = []
    for split in splits:
        base = packed / f"y2026_{split}"
        data = PackedFrames(base)
        for i in range(len(data)):
            start, end = (int(v) for v in data.offsets[i:i + 2])
            rows = [(str(name), int(side), tuple(float(v) for v in box))
                    for box, kind, side, name in zip(*data.labels(i))
                    if kind == KIND_UNIT and not name.startswith("~")]
            out.append((split, str(data.videos[i]), (f"{base}.bin", start, end - start), rows))
    return out


def _katacr_labels(args):
    txt, names = args
    rows = []
    for line in Path(txt).read_text().splitlines():
        p = line.split()
        name = names[int(p[0])] if len(p) >= 6 else ""
        if name and is_unit(name) and name not in KATACR_SKIP:
            cx, cy, w, h = (float(v) for v in p[1:5])
            rows.append((name, int(p[5]), ((cx - w / 2) * FRAME_W, (cy - h / 2) * FRAME_H,
                                           (cx + w / 2) * FRAME_W, (cy + h / 2) * FRAME_H)))
    return rows


def frames_katacr(root: Path, jobs: int) -> list:
    items = list(katacr_items(root))
    with ProcessPoolExecutor(jobs) as pool:
        labels = list(pool.map(_katacr_labels, [(i[3][1], i[3][2]) for i in items],
                               chunksize=64))
    return [(split, video, (payload[0], 0, -1), rows)
            for (split, video, _, payload), rows in zip(items, labels)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--crops", type=Path)
    ap.add_argument("--readme", type=Path)
    ap.add_argument("--bundles", type=Path)
    ap.add_argument("--packed", type=Path, help="output folder of `prepare`, for the 2026 frames")
    ap.add_argument("--katacr", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/vision/cards"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.crops:
        pack_2026(args.crops, args.readme, args.bundles, args.out, args.jobs)
    if args.packed:
        pack_frames("frames", frames_2026(args.packed), args.out, args.jobs)
    if args.katacr:
        pack_frames("katacr", frames_katacr(args.katacr, args.jobs), args.out, args.jobs)


if __name__ == "__main__":
    main()
