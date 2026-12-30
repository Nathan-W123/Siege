"""CardNet: names the unit inside a box, and says whose it is.

UnitNet looks at the whole arena at half size, which is enough to find units
but not to tell a wizard from an ice wizard. CardNet looks at each found box
again at full size. It knows the footage's own class names, so an evolution or
a hero is told apart from the plain card, and spells, effects and leftovers
are classes too: that is how a false alarm gets thrown out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.live.learned.backbone import normalise, stages, stem

CROP = 96
# The labelled crops show each box with 15% of its size added on every side.
MARGIN = 0.15


def cut(frame: Image.Image, box, size: int = CROP) -> np.ndarray:
    """A box of the frame as a square picture: margin added, proportions kept,
    the rest black."""
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
    x0, y0 = max(0.0, x0 - mx), max(0.0, y0 - my)
    x1, y1 = min(float(frame.width), x1 + mx), min(float(frame.height), y1 + my)
    out = np.zeros((size, size, 3), np.uint8)
    w, h = x1 - x0, y1 - y0
    if w < 1 or h < 1:
        return out
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    part = frame.resize((nw, nh), Image.Resampling.BILINEAR, box=(x0, y0, x1, y1))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = np.asarray(part.convert("RGB"))
    return out


class CardNet(nn.Module):
    """Crops -> (class logits, logit that the unit is the opponent's)."""

    def __init__(self, classes: list[str]):
        super().__init__()
        self.classes = list(classes)
        self.stem = stem()
        self.trunk_output = stages(4)
        self.drop = nn.Dropout(0.2)
        self.name_head = nn.Linear(400, len(self.classes))
        self.side_head = nn.Linear(400, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.drop(self.trunk_output(self.stem(x)).mean((2, 3)))
        return self.name_head(z), self.side_head(z).squeeze(1)


@dataclass(frozen=True)
class Named:
    """CardNet's opinion of one box."""

    card: str            # "" when it is a unit but no card stands out
    confidence: float    # of the card
    unit: float          # probability that the box holds a unit at all
    hostile: float       # probability that it is the opponent's
    # Probability of each of `CardNamer.cards`; they add up to at most `unit`.
    by_card: np.ndarray = field(repr=False, compare=False)


def save_cardnet(net: CardNet, path: Path | str, **about) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "classes": net.classes, "about": about}, path)


def load_cardnet(path: Path | str) -> CardNet:
    # weights_only: a weights file is data, and must not be able to run code.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = CardNet(ckpt["classes"])
    net.load_state_dict(ckpt["state_dict"])
    return net.eval()


class CardNamer:
    """CardNet plus the translation from footage classes to the project's cards."""

    def __init__(self, net: CardNet, cards, min_confidence: float = 0.4):
        from src.live.learned.names import card_for_class

        self.net = net.eval()
        self.min_confidence = min_confidence
        names = [card_for_class(c, cards) for c in net.classes]
        self.cards = sorted({n for n in names if n})
        index = {c: i for i, c in enumerate(self.cards)}
        # class -> card; classes that are not units add up to "no unit".
        self.to_card = torch.zeros(len(names), len(self.cards))
        for i, n in enumerate(names):
            if n:
                self.to_card[i, index[n]] = 1.0
        self.is_unit = torch.tensor([float(n is not None) for n in names])

    @torch.no_grad()
    def __call__(self, frame: Image.Image, boxes) -> list[Named]:
        if not len(boxes):
            return []
        device = next(self.net.parameters()).device
        crops = np.stack([cut(frame, b) for b in boxes])
        logits, side = self.net(normalise(crops).to(device))
        p = logits.softmax(1).cpu()
        unit = p @ self.is_unit
        by_card = p @ self.to_card
        score, best = by_card.max(1)
        hostile = side.sigmoid().cpu()
        out = []
        for i in range(len(boxes)):
            # How sure of the card, given that something is there.
            sure = float(score[i] / unit[i].clamp(min=1e-6))
            out.append(Named(card=self.cards[int(best[i])] if sure >= self.min_confidence else "",
                             confidence=sure, unit=float(unit[i]), hostile=float(hostile[i]),
                             by_card=by_card[i].numpy()))
        return out
