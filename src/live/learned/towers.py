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

from src.live.learned.bars import fit_tower_bar, scale_of, tower_bar_middle, tower_health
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


def read_towers(picture: np.ndarray,
                found: Sequence[Found]) -> dict[tuple[bool, str], TowerReading]:
    """Read all six towers. `found` is in the picture's own pixels.

    The unit finder often misses bars at the very edge of the view (their king),
    so a bar it did not find is looked for at its place."""
    return {tower: _read_tower(picture, found, tower) for tower in TOWERS}


def _read_tower(picture: np.ndarray, found: Sequence[Found],
                tower: tuple[bool, str]) -> TowerReading:
    hostile, kind = tower
    king = kind == "king"
    scale = scale_of(picture)
    x, y = (v / 2 for v in tile_to_frame(*BAR_PLACES[tower]))
    looks = [((x, y, x, y), LOOK_REACH[king])]
    bar = _found_bar(found, tower, scale)
    if bar is not None:
        looks.insert(0, (tuple(v / scale for v in (bar.x0, bar.y0, bar.x1, bar.y1)), (8, 3)))
    for box, reach in looks:
        fit = fit_tower_bar(picture, tower_bar_middle(box, hostile, king), hostile, king, reach)
        health = tower_health(fit, king)
        if health is not None:
            return TowerReading(True, health)
    return TowerReading(bar is not None, None)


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

# A princess tower whose bar stays away has fallen after this many seconds, and
# at least this many pictures. When it falls, its king wakes up and shows a bar;
# without that a hidden bar is more likely. In 33 videos the bar of a standing
# tower was hidden 425 times: 9 times for 4 seconds or more, always with its king
# asleep, and 3 times, under a player's emotes, for 8 seconds or more.
FALLEN_KING_AWAKE, FALLEN, FALLEN_PICTURES = 4.0, 8.0, 3
KING_MEMORY = 5.0               # seconds a king counts as awake after its bar was read
BACK_PICTURES = 2               # with a bar, to bring back a tower taken for fallen
# Health goes down when all readings of the last seconds agree that it is lower:
# a card name across the bar can spoil them for two seconds. It never really
# goes up, so to correct it upwards takes longer.
DROP_SECONDS, DROP_READINGS = 2.0, 2
RISE_SECONDS, RISE_READINGS, RISE_MARGIN = 3.0, 5, 0.04
LEAST_HEALTH = 0.01             # of a tower that stands


@dataclass
class _Tower:
    standing: bool = True
    health: float = 1.0
    readings: deque[tuple[float, float]] = field(default_factory=deque)     # (time, health)
    read_at: float = -np.inf    # when its bar was last read
    missing_since: float | None = None
    missed: int = 0             # pictures without its bar in a row


class TowerTracker:
    """Steady answers for all six towers from one reading after the other.

    Starts with all towers at full health, the start of a match. When live play
    starts later, the first two readings correct that."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget everything; a new match has begun."""
        self._towers = {tower: _Tower() for tower in TOWERS}

    def update(self, readings: Mapping[tuple[bool, str], TowerReading],
               now: float) -> dict[tuple[bool, str], tuple[bool, float]]:
        """(standing, health fraction) for every tower."""
        # Without a single tower bar this is no picture of a match.
        match = any(r.seen for r in readings.values())
        for tower, state in self._towers.items():       # kings come first on each side
            reading = readings.get(tower, TowerReading(False, None))
            if reading.seen:
                self._see(state, reading.hp_fraction, now)
            elif not match:
                state.missing_since, state.missed = None, 0
            elif tower[1] != "king":
                self._miss(tower, now)
        return {tower: (state.standing, state.health if state.standing else 0.0)
                for tower, state in self._towers.items()}

    def _miss(self, tower: tuple[bool, str], now: float) -> None:
        state, king = self._towers[tower], self._towers[tower[0], "king"]
        state.missed += 1
        if state.missing_since is None:
            state.missing_since = now
        wait = FALLEN_KING_AWAKE if now - king.read_at <= KING_MEMORY else FALLEN
        if now - state.missing_since >= wait and state.missed >= FALLEN_PICTURES:
            state.standing = False
        if not state.standing:
            state.readings.clear()      # only readings in a row bring it back

    @staticmethod
    def _see(state: _Tower, health: float | None, now: float) -> None:
        state.missing_since, state.missed = None, 0
        if health is None:
            return
        state.read_at = now
        state.readings.append((now, health))
        if not state.standing:
            if len(state.readings) < BACK_PICTURES:
                return
            state.standing, state.health = True, 1.0
        while len(state.readings) > RISE_READINGS and state.readings[0][0] < now - RISE_SECONDS:
            state.readings.popleft()
        drop = _recent(state.readings, now - DROP_SECONDS, DROP_READINGS)
        rise = _recent(state.readings, now - RISE_SECONDS, RISE_READINGS)
        if len(drop) >= DROP_READINGS and max(drop) < state.health:
            state.health = max(max(drop), LEAST_HEALTH)
        elif len(rise) >= RISE_READINGS and min(rise) > state.health + RISE_MARGIN:
            state.health = min(rise)


def _recent(readings: Sequence[tuple[float, float]], since: float, count: int) -> list[float]:
    """The health read since a time, and in any case the last `count` readings."""
    first = len(readings) - count
    return [health for i, (t, health) in enumerate(readings) if i >= first or t >= since]
