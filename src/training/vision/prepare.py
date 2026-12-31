"""Turn the two public footage sets into one packed set of labelled frames.

  python -m src.training.vision.prepare \
      --katacr  <clash-royale-detection-dataset> \
      --bundles <folder of unpacked 2026 bundles> \
      --out     data/vision/units

Sources
  * KataCR (MIT): 2021-24 match frames. Every unit, side and health bar is
    labelled, so these frames also teach sides and bars.
  * SudhishNeel/clash-royale-detection bundles (no licence stated): 2026 match
    frames at half size. A machine tracked the units and a person named most of
    them. Units the tracker missed are unlabelled, and sides are not given.

A 2026 unit's side is worked out from how it moved over its whole track (our
units walk up the screen, theirs walk down) or, for a building, from which half
it stands in. Anything else keeps side = unknown and does not train the side.

Output, per split: `<split>.bin` (JPEG bytes back to back) + `<split>.npz`.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.live.learned.frame import FRAME_H, FRAME_W
from src.live.learned.names import BUILDINGS, is_unit
from src.live.learned.unitnet import (HALF_H, HALF_W, KIND_BAR, KIND_TOWER_BAR,
                                      KIND_UNIT)
from src.training.vision.classes import (KATACR_HELD_OUT, TOWER_BARS,
                                         video_is_held_out)

KIND_IGNORE = 3
KIND_BACKGROUND = 4           # judged to be no unit, by a person or the set's programs
SIDE_OURS, SIDE_THEIRS, SIDE_UNKNOWN = 0, 1, -1

# A tracked box nobody named is trusted as a unit only above this confidence of
# the set's own classifier: below it, a fifth to a third turned out to be junk.
MIN_GUESS_CONFIDENCE = 0.35
# A person named one picture of a track. Where the box was more than this many times
# larger or smaller than in that one, one name in ten was wrong; elsewhere one in 150.
SAME_SIZE = 1.25
MIN_WALK_PX = 45.0            # vertical travel that settles a unit's side
OUTLINE_PX = 5                # half-size width of the drawn yellow outline
SAME_UNIT = 0.5               # boxes that overlap this much (IoU) are one unit
SAME_SPOT = 0.9               # and with this much, nothing has moved


def _jpeg(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=93, subsampling=0)
    return buf.getvalue()


# --------------------------------------------------------------------- KataCR

def _katacr_names(root: Path) -> dict[int, str]:
    names = {}
    for line in (root / "ClashRoyale_detection.yaml").read_text().splitlines():
        key, sep, value = line.strip().partition(":")
        if sep and key.isdigit():
            names[int(key)] = value.strip()
    return names


def _katacr_frame(args):
    jpg, txt, names = args
    rows = []
    for line in Path(txt).read_text().splitlines():
        p = line.split()
        if len(p) < 6:
            continue
        name = names[int(p[0])]
        if is_unit(name):
            kind = KIND_UNIT
        elif name in TOWER_BARS:
            kind = KIND_TOWER_BAR
        elif name == "bar":
            kind = KIND_BAR
        else:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        rows.append((kind, int(p[5]),
                     (cx - w / 2) * FRAME_W, (cy - h / 2) * FRAME_H,
                     (cx + w / 2) * FRAME_W, (cy + h / 2) * FRAME_H, name))
    image = Image.open(jpg).convert("RGB").resize((HALF_W, HALF_H), Image.Resampling.BOX)
    return _jpeg(image), rows


def katacr_items(root: Path):
    root = root / "images" / "part2"
    names = _katacr_names(root)
    for video in sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != "background"):
        split = "val" if video in KATACR_HELD_OUT else "train"
        for txt in sorted((root / video).rglob("*.txt")):
            jpg = txt.with_suffix(".jpg")
            if jpg.exists():
                yield split, video, str(jpg.relative_to(root)), (jpg, txt, names)


# ---------------------------------------------------------------- 2026 bundles

def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def track_side(boxes: list[dict], name: str) -> int:
    """Whose unit a track is, from where it walked or where it was built."""
    y = [(b["xyxy"][1] + b["xyxy"][3]) / 2 for b in boxes]
    if name in BUILDINGS:
        mid = float(np.median(y))
        if name.startswith("goblin-drill") or 430 <= mid <= 470:
            return SIDE_UNKNOWN
        return SIDE_OURS if mid > 470 else SIDE_THEIRS
    travel = y[-1] - y[0]
    if abs(travel) < MIN_WALK_PX or abs(travel) < 0.7 * (max(y) - min(y)):
        return SIDE_UNKNOWN
    return SIDE_THEIRS if travel > 0 else SIDE_OURS


def bundle_tracks(folder: Path):
    """[(track, name, kind, side)] for every track worth keeping."""
    data = _load(folder / "tracks.json")
    named = {}
    # Later files win: the labeller's own word is read last.
    for f in ("trusted.json", "auto_user.json", "names_user.json"):
        for k, v in _load(folder / f).items():
            named[str(k)] = v["label"] if isinstance(v, dict) else v
    out = []
    for t in data.get("tracks", []):
        if not t["boxes"]:
            continue
        label = named.get(str(t["id"]))
        if label is not None:
            name, sure = label, True
        else:
            name, sure = t["guess"], t["conf"] >= MIN_GUESS_CONFIDENCE
        if not sure:
            kind = KIND_IGNORE
        elif is_unit(name):
            kind = KIND_UNIT
        else:           # units can stand inside a spell, but not in a `drop`
            kind = KIND_BACKGROUND if label == "drop" else KIND_IGNORE
        out.append((t, name if label is not None else "~" + name, kind,
                    track_side(t["boxes"], name) if kind == KIND_UNIT else SIDE_UNKNOWN))
    return out


def _band(box, grow: int) -> np.ndarray:
    """Pixels of a half-size frame under the yellow outline drawn around `box`."""
    x0, y0, x1, y1 = (int(round(v / 2)) for v in box)
    mask = np.zeros((HALF_H, HALF_W), dtype=bool)
    mask[max(0, y0 - grow):y1 + grow + 1, max(0, x0 - grow):x1 + grow + 1] = True
    if y1 - grow > y0 + grow and x1 - grow > x0 + grow:
        mask[y0 + grow + 1:y1 - grow, x0 + grow + 1:x1 - grow] = False
    return mask


def _overlap(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    shared = max(w, 0) * max(h, 0)
    return shared / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared, 1)


def _once_each(rows: list[tuple]) -> list[tuple]:
    """Now and then the machine tracked one unit twice. One label is kept: a
    person's name before a guess, a known side before an unknown one."""
    kept = []
    for row in sorted(rows, key=lambda r: (r[6].startswith("~"), r[1] == SIDE_UNKNOWN)):
        if row[0] != KIND_UNIT or not any(
                k[0] == KIND_UNIT and _overlap(row[2:6], k[2:6]) > SAME_UNIT for k in kept):
            kept.append(row)
    return kept


def _bundle_frame(args):
    """One 2026 frame. Each preview has one unit outlined in yellow: with two
    previews of the same frame the outlines are swapped out for clean pixels;
    with one, the outlined unit is left out of the training loss."""
    previews, rows = args
    rows = _once_each(rows)
    images = []
    for path, _ in previews:
        im = Image.open(path).convert("RGB")
        if im.size != (HALF_W, HALF_H):
            im = im.resize((HALF_W, HALF_H), Image.Resampling.BOX)
        images.append(np.asarray(im))
    picture = images[0].copy()
    if len(images) == 1:
        x0, y0, x1, y1 = previews[0][1]
        rows = [r for r in rows if _overlap(r[2:6], previews[0][1]) <= SAME_UNIT]
        rows.append((KIND_IGNORE, SIDE_UNKNOWN, x0 - 14, y0 - 14, x1 + 14, y1 + 14, "outlined"))
    else:
        bands = [_band(box, OUTLINE_PX) for _, box in previews]
        dirty = bands[0].copy()
        for im, band in zip(images[1:], bands[1:]):
            use = dirty & ~band
            picture[use] = im[use]
            dirty &= band
    return _jpeg(Image.fromarray(picture)), rows


def _same_size(a, b) -> bool:
    sides = [(a[i + 2] - a[i], b[i + 2] - b[i]) for i in (0, 1)]
    return all(max(side) <= SAME_SIZE * min(side) for side in sides)


def bundle_items(root: Path):
    for folder in sorted(p for p in root.iterdir() if (p / "tracks.json").exists()):
        split = "val" if video_is_held_out(folder.name) else "train"
        by_frame, previews = defaultdict(list), defaultdict(list)
        for t, name, kind, side in bundle_tracks(folder):
            best = t["boxes"][t["best"]]
            for b in t["boxes"]:
                # Only the best picture of a track was judged. Once the box has
                # moved from there, the machine may have followed something else.
                if (kind == KIND_BACKGROUND
                        and _overlap(b["xyxy"], best["xyxy"]) < SAME_SPOT):
                    continue
                # Units do move. For them another size is the warning, and the name
                # is only a guess again.
                called = name
                if not name.startswith("~") and not _same_size(b["xyxy"], best["xyxy"]):
                    called = "~" + name
                by_frame[b["path"]].append((kind, side, *b["xyxy"], called))
            preview = folder / "ctx" / f"{t['id']}.jpg"
            if preview.exists():
                previews[best["path"]].append((preview, tuple(best["xyxy"])))
        for path in sorted(previews):
            yield split, folder.name, path, (previews[path], by_frame[path])


# ------------------------------------------------------------------ packing

def pack(items, worker, out: Path, source: str, complete: bool, jobs: int) -> None:
    """Write every item of one source; `complete` = all units and bars labelled."""
    groups = defaultdict(list)
    for split, video, frame, payload in items:
        groups[split].append((video, frame, payload))
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in groups.items():
        base = out / f"{source}_{split}"
        offsets, starts, boxes, kinds, sides, names = [0], [0], [], [], [], []
        with open(f"{base}.bin", "wb") as f, ProcessPoolExecutor(jobs) as pool:
            for blob, labels in pool.map(worker, (r[2] for r in rows), chunksize=16):
                f.write(blob)
                offsets.append(offsets[-1] + len(blob))
                for kind, side, x0, y0, x1, y1, name in labels:
                    boxes.append((x0, y0, x1, y1))
                    kinds.append(kind)
                    sides.append(side)
                    names.append(name)
                starts.append(len(boxes))
        np.savez_compressed(
            f"{base}.npz", offsets=np.asarray(offsets, np.int64),
            starts=np.asarray(starts, np.int64),
            boxes=np.asarray(boxes, np.float32).reshape(-1, 4),
            kinds=np.asarray(kinds, np.int8), sides=np.asarray(sides, np.int8),
            names=np.asarray(names), videos=np.asarray([r[0] for r in rows]),
            frames=np.asarray([str(r[1]) for r in rows]), complete=np.asarray(complete))
        k, s = np.asarray(kinds), np.asarray(sides)
        print(f"{base.name}: {len(rows)} frames, {int((k == KIND_UNIT).sum())} units "
              f"({int(((k == KIND_UNIT) & (s >= 0)).sum())} with a known side), "
              f"{int((k == KIND_BAR).sum())} bars, {int((k == KIND_TOWER_BAR).sum())} tower bars, "
              f"{int((k == KIND_IGNORE).sum())} ignored, "
              f"{int((k == KIND_BACKGROUND).sum())} known background", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--katacr", type=Path)
    ap.add_argument("--bundles", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/vision/units"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.katacr:
        pack(katacr_items(args.katacr), _katacr_frame, args.out, "katacr", True, args.jobs)
    if args.bundles:
        pack(bundle_items(args.bundles), _bundle_frame, args.out, "y2026", False, args.jobs)


if __name__ == "__main__":
    main()
