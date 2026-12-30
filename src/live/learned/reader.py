"""Reads the whole arena from one screen capture.

capture -> standard view -> UnitNet (where something is) -> CardNet (what it is
and whose) -> health bars -> the tile it stands on, joined over time by
`UnitTracker`, plus the state of the six towers.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.live.bridge import PerceivedUnit
from src.live.homography import Homography
from src.live.learned.bars import assign_bars, bar_fill
from src.live.learned.cardnet import CardNamer, Named, load_cardnet
from src.live.learned.frame import FRAME_H, rectify
from src.live.learned.ground import tile_of
from src.live.learned.towers import TowerReading, TowerTracker, read_towers
from src.live.learned.track import Sighting, UnitTracker
from src.live.learned.unitnet import (KIND_BAR, KIND_UNIT, Found, UnitNet, decode,
                                      load_unitnet, to_input)

# Scores from which on a unit, a health bar and a tower bar are looked at.
THRESHOLDS = (0.15, 0.3, 0.3)
# No unit reaches as close to the bottom edge of the view as this; none of the
# 29,000 labelled ones of 2021 to 2024 does. The round ability buttons of heroes
# and champions do, and with a face on them they look like units.
LOWEST = FRAME_H - 6
# How much less a card counts for one of our own units when it is not in our
# deck. Not nothing, because cards also bring units that are no card themselves.
NOT_IN_DECK = 0.1
# How much more the colour of its health bar says about a unit's side than its
# looks do.
BAR_COUNTS = 3.0


@dataclass
class ArenaReading:
    """What one capture showed."""

    units: list[PerceivedUnit]
    # (hostile, kind) -> (standing, health fraction)
    towers: dict[tuple[bool, str], tuple[bool, float]]
    # For `--diagnose`: the picture the networks saw, and what they said.
    frame: Image.Image | None = None
    found: list[Found] = field(default_factory=list)
    names: list[Named] = field(default_factory=list)
    tower_bars: dict[tuple[bool, str], TowerReading] = field(default_factory=dict)


class ArenaReader:
    def __init__(self, units: UnitNet, namer: CardNamer, cards, deck: Iterable[str] = ()):
        """`deck` names our own eight cards, if they are known."""
        self.net = units.eval()
        self.namer = namer
        self.cards = cards
        ours = {_plain(c) for c in deck}
        self.weight_of_ours = np.array(
            [1.0 if not ours or _plain(c) in ours else NOT_IN_DECK for c in namer.cards])
        self.tracker = UnitTracker()
        self.towers = TowerTracker()

    @classmethod
    def load(cls, unit_weights: Path | str, card_weights: Path | str, cards,
             deck: Iterable[str] = ()) -> "ArenaReader":
        return cls(load_unitnet(unit_weights), CardNamer(load_cardnet(card_weights), cards),
                   cards, deck)

    def reset(self) -> None:
        """Forget everything; a new match has begun."""
        self.tracker.reset()
        self.towers.reset()

    def read(self, image: Image.Image, homography: Homography, now: float) -> ArenaReading:
        """`homography` must already be scaled to this capture."""
        return self.read_frame(rectify(image, homography), now)

    def read_frame(self, frame: Image.Image, now: float) -> ArenaReading:
        """The same for a picture that already is the standard view."""
        picture = np.asarray(frame)
        device = next(self.net.parameters()).device
        with torch.no_grad():
            found = decode(self.net(to_input(frame).to(device)), threshold=THRESHOLDS)
        units = [f for f in found if f.kind == KIND_UNIT and f.y1 < LOWEST]
        names = self.namer(frame, [(f.x0, f.y0, f.x1, f.y1) for f in units])
        tracks = self.tracker.update(self._sightings(picture, found, units, names), now)
        tower_bars = read_towers(picture, found)
        towers = self.towers.update(tower_bars, now)
        return ArenaReading(units=[self._perceived(t) for t in tracks], towers=towers,
                            frame=frame, found=found, names=names, tower_bars=tower_bars)

    def _sightings(self, picture, found, units, names) -> list[Sighting]:
        bars = [f for f in found if f.kind == KIND_BAR]
        out = []
        for f, n, bar in zip(units, names, assign_bars(units, bars)):
            side, health = _logit(f.hostile) + _logit(n.hostile), None
            if bar is not None:
                b = bars[bar]
                side += BAR_COUNTS * _logit(b.hostile)
                health = bar_fill(picture, (b.x0, b.y0, b.x1, b.y1), b.hostile > 0.5)
            out.append(Sighting(box=(f.x0, f.y0, f.x1, f.y1), score=f.score * n.unit,
                                side=side, cards=n.by_card, health=health))
        return out

    def _perceived(self, track) -> PerceivedUnit:
        evidence = track.cards if track.hostile else track.cards * self.weight_of_ours
        # The likeliest card, however unsure. Even a wrong one is mostly right
        # about health and about flying or not, and a policy that is told
        # "unknown" instead strays further from what it would do with the truth.
        card = self.namer.cards[int(evidence.argmax())]
        x, y = tile_of(track.last.box, card, self.cards)
        return PerceivedUnit(card=card, tile_x=x, tile_y=y, hostile=track.hostile,
                             hp_fraction=track.health, hp_confident=track.health_read)


def _logit(p: float) -> float:
    p = min(max(p, 0.02), 0.98)
    return math.log(p / (1.0 - p))


def _plain(card: str) -> str:
    """A hero or an evolution is played from the slot of its plain card."""
    return card.removeprefix("hero_").removesuffix("_evo")
