"""Reading packed frames, augmenting them, and building training targets."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from src.live.learned.unitnet import (HALF_H, HALF_W, KIND_BAR, KIND_TOWER_BAR,
                                      KIND_UNIT, NET_H, NET_W, STRIDE, to_input)
from src.training.vision.prepare import KIND_BACKGROUND, KIND_IGNORE

GRID_H, GRID_W = NET_H // STRIDE, NET_W // STRIDE


class PackedFrames:
    """One `<name>.bin` + `<name>.npz` pair written by `prepare`."""

    def __init__(self, base: Path | str):
        base = str(base)
        z = np.load(base + ".npz")
        self.offsets, self.starts = z["offsets"], z["starts"]
        self.boxes, self.kinds, self.sides = z["boxes"], z["kinds"], z["sides"]
        self.names, self.videos, self.frames = z["names"], z["videos"], z["frames"]
        self.complete = bool(z["complete"])
        self.blob = np.memmap(base + ".bin", dtype=np.uint8, mode="r")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def image(self, i: int) -> Image.Image:
        raw = self.blob[self.offsets[i]:self.offsets[i + 1]].tobytes()
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def labels(self, i: int):
        s = slice(self.starts[i], self.starts[i + 1])
        return self.boxes[s], self.kinds[s], self.sides[s], self.names[s]

    def frame_weights(self) -> np.ndarray:
        """Show frames with rare units more often, and empty ones less."""
        names, inverse, counts = np.unique(self.names, return_inverse=True, return_counts=True)
        unit = self.kinds == KIND_UNIT
        per_box = np.where(unit, np.sqrt(400.0 / np.maximum(counts[inverse], 1)), 0.0)
        w = np.zeros(len(self))
        owner = np.repeat(np.arange(len(self)), np.diff(self.starts))
        np.maximum.at(w, owner, per_box)
        return np.where(w > 0, np.clip(w, 0.6, 3.0), 0.25)


def augment(image: Image.Image, boxes: np.ndarray, rng: np.random.Generator):
    """Random flip, small zoom and shift, and lighting; boxes in full-frame px."""
    boxes = boxes.copy() / 2.0
    sx = rng.uniform(0.9, 1.12)
    sy = sx * rng.uniform(0.96, 1.04)
    tx = rng.uniform(-10, 10) + (1 - sx) * HALF_W / 2
    ty = rng.uniform(-12, 12) + (1 - sy) * HALF_H / 2
    flip = rng.random() < 0.5
    # PIL maps output pixels back to input pixels.
    if flip:
        # out = sx * (W - x) + tx  ->  x = W - (out - tx) / sx
        a, c = -1 / sx, HALF_W + tx / sx
        boxes[:, [0, 2]] = HALF_W - boxes[:, [2, 0]]
    else:
        a, c = 1 / sx, -tx / sx
    image = image.transform((HALF_W, HALF_H), Image.Transform.AFFINE,
                            (a, 0, c, 0, 1 / sy, -ty / sy),
                            resample=Image.Resampling.BILINEAR)
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * sx + tx
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * sy + ty

    if rng.random() < 0.8:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.7, 1.3))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.75, 1.3))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.7, 1.35))
    if rng.random() < 0.12:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    if rng.random() < 0.15:
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=int(rng.integers(35, 85)))
        image = Image.open(buf).convert("RGB")
    return image, boxes


def _gauss(r: int) -> np.ndarray:
    d = np.arange(-r, r + 1, dtype=np.float32)
    sigma = (2 * r + 1) / 6.0
    return np.exp(-(d * d) / (2 * sigma * sigma))


def build_targets(boxes, kinds, sides, complete: bool) -> dict[str, np.ndarray]:
    """Boxes in half-size pixels -> the maps UnitNet is trained against."""
    heat = np.zeros((3, GRID_H, GRID_W), np.float32)
    care = np.ones((3, GRID_H, GRID_W), np.float32)
    care[:, HALF_H // STRIDE:], care[:, :, HALF_W // STRIDE:] = 0, 0
    if not complete:
        care[KIND_BAR] = care[KIND_TOWER_BAR] = 0.0
    box = np.zeros((2, 4, GRID_H, GRID_W), np.float32)      # 0 units, 1 bars
    weight = np.zeros((2, GRID_H, GRID_W), np.float32)
    side = np.zeros((2, GRID_H, GRID_W), np.float32)
    side_weight = np.zeros((2, GRID_H, GRID_W), np.float32)

    area = np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)
    # Patches of an incompletely labelled frame that may hide a missed unit.
    doubt = np.full((GRID_H, GRID_W), 0.0 if complete else 1.0, np.float32)
    for wanted, value in ((KIND_BACKGROUND, None), (KIND_IGNORE, 0.0)):
        for j in np.flatnonzero(kinds == wanted):
            x0, y0, x1, y1 = boxes[j]
            ys = slice(max(0, int(y0 // STRIDE)), max(0, int(np.ceil(y1 / STRIDE))))
            xs = slice(max(0, int(x0 // STRIDE)), max(0, int(np.ceil(x1 / STRIDE))))
            if value is None:
                doubt[ys, xs] = 0.0
            else:
                care[KIND_UNIT, ys, xs] = value
    for j in np.argsort(-area):                     # small boxes last, so they win
        x0, y0, x1, y1 = boxes[j]
        kind = int(kinds[j])
        if kind in (KIND_IGNORE, KIND_BACKGROUND):
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not (0 <= cx < HALF_W and 0 <= cy < HALF_H) or x1 - x0 < 2 or y1 - y0 < 1:
            continue
        gx, gy = int(cx // STRIDE), int(cy // STRIDE)
        rx = int((x1 - x0) / STRIDE / 2 * 0.54)
        ry = int((y1 - y0) / STRIDE / 2 * 0.54)
        g = _gauss(ry)[:, None] * _gauss(rx)[None, :]
        ys = slice(max(0, gy - ry), min(GRID_H, gy + ry + 1))
        xs = slice(max(0, gx - rx), min(GRID_W, gx + rx + 1))
        g = g[ys.start - gy + ry:ys.stop - gy + ry, xs.start - gx + rx:xs.stop - gx + rx]
        np.maximum(heat[kind, ys, xs], g, out=heat[kind, ys, xs])
        care[kind, gy, gx] = 1.0
        b = 0 if kind == KIND_UNIT else 1
        yy, xx = np.mgrid[ys, xs]
        px, py = (xx + 0.5) * STRIDE, (yy + 0.5) * STRIDE
        on = g > 0.05
        w = g / g.sum() * np.log(max(area[j], 4.0))
        for k, d in enumerate((px - x0, py - y0, x1 - px, y1 - py)):
            box[b, k, ys, xs][on] = np.maximum(d, 0.1)[on]
        weight[b, ys, xs][on] = w[on]
        known = sides[j] >= 0
        side[b, ys, xs][on] = float(sides[j] == 1)
        side_weight[b, ys, xs][on] = w[on] if known else 0.0
    return dict(heat=heat, care=care, doubt=doubt, box=box, weight=weight, side=side,
                side_weight=side_weight)


@dataclass
class Sampler:
    """Endless augmented batches mixing the footage sets."""

    sets: list[PackedFrames]
    shares: list[float]
    seed: int

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.p = []
        for s in self.sets:
            w = s.frame_weights()
            self.p.append(np.cumsum(w / w.sum()))

    def batch(self, n: int) -> dict[str, torch.Tensor]:
        images, targets = [], []
        for _ in range(n):
            k = int(self.rng.choice(len(self.sets), p=self.shares))
            s = self.sets[k]
            i = min(int(np.searchsorted(self.p[k], self.rng.random())), len(s) - 1)
            boxes, kinds, sides, _ = s.labels(i)
            image, boxes = augment(s.image(i), boxes, self.rng)
            images.append(to_input(image))
            targets.append(build_targets(boxes, kinds, sides, s.complete))
        out = {k: torch.from_numpy(np.stack([t[k] for t in targets])) for k in targets[0]}
        out["image"] = torch.cat(images)
        return out
