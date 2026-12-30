"""Which towers still stand, and with how much health.

`read_towers` looks at one picture, `TowerTracker` joins the readings over time.
Three facts about the game decide how a missing bar is understood:

- a princess tower shows its bar as long as it stands, so when the bar stays
  away the tower has fallen;
- a king tower shows a bar only after it was hit or woken, so a missing bar
  means nothing;
- tower health never goes up, and a fallen tower never comes back.

Anything can hide a bar for a moment (spells, big units, card names), and any
single reading can be wrong, so the tracker believes nothing it saw only once.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from src.live.learned.bars import MIN_TOWER_SCORE, fit_tower_bar, scale_of, tower_bar_middle
from src.live.learned.frame import frame_to_tile, tile_to_frame
from src.live.learned.unitnet import KIND_TOWER_BAR, Found

# (hostile, kind). Left and right are as seen on screen, for both players.
TOWERS: tuple[tuple[bool, str], ...] = tuple(
    (hostile, kind) for hostile in (False, True)
    for kind in ("king", "princess_left", "princess_right"))

# Middle of each tower's health bar (with its badge and number) in tiles.
BAR_PLACES = {
    (False, "king"): (9.0, 0.5),
    (False, "princess_left"): (3.5, 6.8),
    (False, "princess_right"): (14.5, 6.8),
    (True, "king"): (9.0, 33.4),
    (True, "princess_left"): (3.5, 29.0),
    (True, "princess_right"): (14.5, 29.0),
}
# How far from there a bar may be: tiles for a found bar, half-size pixels for
# a direct look (0.6 tiles sideways; 1.2, for kings 0.9, up and down).
FOUND_REACH = (1.0, 1.7)
LOOK_REACH = {False: (10, 15), True: (10, 12)}


@dataclass(frozen=True)
class TowerReading:
    """What one picture says about one tower."""

    seen: bool                  # a tower bar was found at this tower's place
    hp_fraction: float | None   # None when it cannot be told


def read_towers(picture: np.ndarray, found: Sequence[Found]) -> dict[tuple[bool, str], TowerReading]:
    """Read all six towers. `found` is in the picture's own pixels.

    The unit finder often misses bars at the very edge of the view (their king),
    so a bar it did not find is looked for at its place."""
    return {tower: _read_tower(picture, found, tower) for tower in TOWERS}


def _read_tower(picture: np.ndarray, found: Sequence[Found],
                tower: tuple[bool, str]) -> TowerReading:
    hostile, kind = tower
    king = kind == "king"
    scale = scale_of(picture)
    box = _found_bar(found, tower, scale)
    if box is not None:
        half = (box.x0 / scale, box.y0 / scale, box.x1 / scale, box.y1 / scale)
        fit = fit_tower_bar(picture, tower_bar_middle(half, hostile, king), hostile, king)
        if fit.score >= MIN_TOWER_SCORE[king]:
            return TowerReading(True, fit.fill)
    x, y = (v / 2 for v in tile_to_frame(*BAR_PLACES[tower]))
    fit = fit_tower_bar(picture, tower_bar_middle((x, y, x, y), hostile, king), hostile, king,
                        LOOK_REACH[king])
    if fit.score >= MIN_TOWER_SCORE[king]:
        return TowerReading(True, fit.fill)
    return TowerReading(box is not None, None)


def _found_bar(found: Sequence[Found], tower: tuple[bool, str], scale: int) -> Found | None:
    """The best tower bar the unit finder saw at this tower's place."""
    hostile, _ = tower
    place = BAR_PLACES[tower]
    best = None
    for f in found:
        if f.kind != KIND_TOWER_BAR or (f.hostile > 0.5) != hostile:
            continue
        x, y = frame_to_tile(f.center[0] * 2 / scale, f.center[1] * 2 / scale)
        near = abs(x - place[0]) <= FOUND_REACH[0] and abs(y - place[1]) <= FOUND_REACH[1]
        if near and (best is None or f.score > best.score):
            best = f
    return best


# --- over time ---------------------------------------------------------------

# A princess tower has fallen when its bar was away for this long, in at least
# this many pictures.
FALLEN_AFTER, FALLEN_PICTURES = 5.0, 3
# Time that passed without a picture says nothing about the towers.
LONGEST_STEP = 2.5
# Pictures it takes to bring a tower back that was taken for fallen.
BACK_PICTURES = 2
# Health readings that count at a time, and how many must agree to raise it.
DROP_READINGS, RISE_READINGS, RISE_MARGIN = 3, 5, 0.04
LEAST_HEALTH = 0.01             # of a tower that stands


@dataclass
class _Tower:
    standing: bool = True
    health: float = 1.0
    recent: deque = field(default_factory=lambda: deque(maxlen=RISE_READINGS))
    missing: float = 0.0        # seconds without its bar
    missed: int = 0             # pictures without its bar
    back: int = 0               # pictures with its bar since it was called fallen


class TowerTracker:
    """Steady answers for all six towers from one reading after the other.

    Starts with all towers at full health, the start of a match. When live play
    starts later, the first readings correct that at once."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget everything; a new match has begun."""
        self._towers = {tower: _Tower() for tower in TOWERS}
        self._last: float | None = None

    def update(self, readings: Mapping[tuple[bool, str], TowerReading],
               now: float) -> dict[tuple[bool, str], tuple[bool, float]]:
        """(standing, health fraction) for every tower."""
        step = 0.0 if self._last is None else min(max(now - self._last, 0.0), LONGEST_STEP)
        self._last = now
        # Without a single tower bar this is no picture of a match.
        if any(r.seen for r in readings.values()):
            for tower, state in self._towers.items():
                reading = readings.get(tower, TowerReading(False, None))
                self._see(state, reading) if reading.seen else self._miss(state, tower, step)
        return {tower: (s.standing, s.health if s.standing else 0.0)
                for tower, s in self._towers.items()}

    @staticmethod
    def _miss(state: _Tower, tower: tuple[bool, str], step: float) -> None:
        state.back = 0
        state.missing += step
        state.missed += 1
        if tower[1] != "king" and state.missing >= FALLEN_AFTER and state.missed >= FALLEN_PICTURES:
            state.standing = False
            state.recent.clear()

    @staticmethod
    def _see(state: _Tower, reading: TowerReading) -> None:
        state.missing, state.missed = 0.0, 0
        if reading.hp_fraction is not None:
            state.recent.append(reading.hp_fraction)
        if not state.standing:
            state.back += 1
            if state.back < BACK_PICTURES:
                return
            state.standing, state.back, state.health = True, 0, 1.0
        if not state.recent:
            return
        last = sorted(list(state.recent)[-DROP_READINGS:])
        # of two readings the higher one: health is easier read too low
        health = min(state.health, last[len(last) // 2])
        if len(state.recent) == RISE_READINGS and min(state.recent) > health + RISE_MARGIN:
            health = sorted(state.recent)[RISE_READINGS // 2]
        state.health = max(health, LEAST_HEALTH)
