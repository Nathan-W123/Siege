"""UnitNet: finds units, their health bars and the tower health bars.

A small centre-point detector in plain PyTorch, so live play needs nothing the
project does not already depend on. It looks at the arena at half size
(284x448) and predicts, for every 4x4 patch, how likely the patch is the
centre of something, the box around it, and whose side it is on.

The backbone is the first three stages of RegNetX-400MF (see backbone.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from src.live.learned.backbone import WIDTHS, conv_bn, normalise, stages, stem
from src.live.learned.frame import FRAME_H, FRAME_W

# What a heatmap channel means.
KIND_UNIT, KIND_BAR, KIND_TOWER_BAR = 0, 1, 2
KINDS = ("unit", "bar", "tower_bar")

STRIDE = 4
HALF_W, HALF_H = FRAME_W // 2, FRAME_H // 2      # 284 x 448
NET_W, NET_H = 288, 448                          # padded to a multiple of 32


class UnitNet(nn.Module):
    """Image batch -> dict of maps at 1/4 of the network's input size."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.width = width
        self.stem = stem()
        self.trunk_output = stages(3)
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in WIDTHS[:3]])
        self.neck = nn.Sequential(
            conv_bn(width, width, 3, groups=width), conv_bn(width, width, 1),
            conv_bn(width, width, 3, groups=width), conv_bn(width, width, 1))
        self.heat_branch = conv_bn(width, width, 3)
        self.heat = nn.Conv2d(width, len(KINDS), 1)
        # unit box (4), bar box (4), unit side (1), bar side (1)
        self.box_branch = conv_bn(width, width, 3)
        self.box = nn.Conv2d(width, 10, 1)
        nn.init.constant_(self.heat.bias, -4.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.stem(x)
        top = None
        feats = []
        for stage in self.trunk_output:
            x = stage(x)
            feats.append(x)
        for lateral, feat in zip(reversed(self.lateral), reversed(feats)):
            y = lateral(feat)
            top = y if top is None else y + F.interpolate(top, scale_factor=2, mode="nearest")
        z = self.neck(top)
        heat = self.heat(self.heat_branch(z))
        reg = self.box(self.box_branch(z))
        return {
            "heat": heat,
            # distances from the patch centre to the box's left, top, right,
            # bottom edges, in half-size pixels
            "unit_box": F.softplus(reg[:, 0:4]) * 8.0,
            "bar_box": F.softplus(reg[:, 4:8]) * 8.0,
            "unit_side": reg[:, 8],
            "bar_side": reg[:, 9],
        }


@dataclass(frozen=True)
class Found:
    """One thing the network found, in standard-frame (568x896) pixels."""

    kind: int
    score: float
    x0: float
    y0: float
    x1: float
    y1: float
    hostile: float          # probability that it belongs to the opponent

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0


def to_input(frame: Image.Image | np.ndarray) -> torch.Tensor:
    """Standard frame (or its half-size version) -> one normalised input."""
    image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
    if image.size != (HALF_W, HALF_H):
        image = image.resize((HALF_W, HALF_H), Image.Resampling.BOX)
    x = np.zeros((1, NET_H, NET_W, 3), dtype=np.uint8)
    x[0, :HALF_H, :HALF_W] = np.asarray(image.convert("RGB"))
    return normalise(x)


def iou(a, b) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a.width * a.height + b.width * b.height - inter)


def suppress(found: list[Found], max_iou: float = 0.6) -> list[Found]:
    """Drop the weaker of two boxes of the same kind that mostly coincide."""
    keep: list[Found] = []
    for f in sorted(found, key=lambda f: -f.score):
        if all(k.kind != f.kind or iou(k, f) <= max_iou for k in keep):
            keep.append(f)
    return keep


def decode(out: dict[str, torch.Tensor], index: int = 0,
           threshold: float | tuple[float, ...] = 0.3, top: int = 80,
           max_iou: float = 0.6, size: tuple[int, int] = (FRAME_W, FRAME_H)) -> list[Found]:
    """Network maps -> boxes in standard-frame pixels, cut off at `size`."""
    thresholds = (threshold,) * len(KINDS) if isinstance(threshold, (int, float)) else threshold
    heat = torch.sigmoid(out["heat"][index])
    peak = F.max_pool2d(heat[None], 3, 1, 1)[0]
    found: list[Found] = []
    for kind in range(heat.shape[0]):
        h = torch.where(peak[kind] == heat[kind], heat[kind], torch.zeros_like(heat[kind]))
        score, flat = h.flatten().topk(min(top, h.numel()))
        n = int((score >= thresholds[kind]).sum())
        if not n:
            continue
        flat = flat[:n]
        ys, xs = (flat // h.shape[1]), (flat % h.shape[1])
        boxes = out["unit_box" if kind == KIND_UNIT else "bar_box"][index][:, ys, xs]
        side = torch.sigmoid(out["unit_side" if kind == KIND_UNIT else "bar_side"][index][ys, xs])
        cx, cy = (xs + 0.5) * STRIDE, (ys + 0.5) * STRIDE
        rows = torch.stack([score[:n], cx - boxes[0], cy - boxes[1],
                            cx + boxes[2], cy + boxes[3], side]).T.tolist()
        for s, x0, y0, x1, y1, p in rows:
            x0, x1 = (min(max(2.0 * v, 0.0), size[0]) for v in (x0, x1))
            y0, y1 = (min(max(2.0 * v, 0.0), size[1]) for v in (y0, y1))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                found.append(Found(kind, s, x0, y0, x1, y1, p))
    return suppress(found, max_iou)


def save_unitnet(net: UnitNet, path: Path | str, **about) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "width": net.width, "about": about}, path)


def load_unitnet(path: Path | str) -> UnitNet:
    # weights_only: a weights file is data, and must not be able to run code.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = UnitNet(ckpt["width"])
    net.load_state_dict(ckpt["state_dict"])
    return net.eval()
