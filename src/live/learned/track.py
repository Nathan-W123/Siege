"""Joins what single frames say about the same unit.

One frame is not enough to trust: the detector sees a unit only faintly now and
then, or names it wrongly. So sightings of one unit are linked from frame to
frame. A unit is reported under the card and side that its sightings agree on,
and a faint sighting counts only where a unit is already known.

A unit that is not seen at all is not reported, however long it was there
before: on real matches, at two frames a second, it is dead more than twice as
often as it is merely missed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# How far a unit can be from where it was expected, in standard-view pixels:
# a bit of jitter, plus what the fastest cards walk in that time.
JITTER_PX = 18.0
SPEED_PX = 75.0

# How much of the older evidence counts at each new sighting. What stands there
# can have changed: a cage breaks and its brawler walks out, a golem falls apart
# into golemites. They must not go by the old name for long.
FADE = 0.7

# From this share of the smaller box on, two boxes of one side that lie in each
# other are the same unit seen twice: its weapon, its shadow, or what an effect
# leaves of it. Units that stand side by side hardly ever overlap so far.
SAME_UNIT = 0.6


@dataclass
class Sighting:
    """One unit in one frame."""

    box: tuple[float, float, float, float]
    score: float            # how sure that a unit is there at all
    side: float             # evidence that it is the opponent's, in logits
    cards: np.ndarray       # probability of each card
    health: float | None    # None when no health bar was read

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0


@dataclass
class Track:
    """One unit followed over time."""

    last: Sighting
    seen_at: float
    side: float                       # summed evidence, fading, like the cards
    cards: np.ndarray
    health: float = 1.0
    health_read: bool = False
    velocity: tuple[float, float] = (0.0, 0.0)
    sightings: int = 1

    @property
    def hostile(self) -> bool:
        return self.side > 0.0


class UnitTracker:
    """Takes the sightings of one frame at a time and gives the units in it."""

    def __init__(self, sure: float = 0.3, memory_seconds: float = 0.8):
        # From this score on a new sighting is believed at once.
        self.sure = sure
        # A unit that turns up again within this time is still the same one.
        self.memory_seconds = memory_seconds
        self.tracks: list[Track] = []

    def reset(self) -> None:
        self.tracks = []

    def update(self, sightings: list[Sighting], now: float) -> list[Track]:
        sightings = _without_doubles(sightings)
        self.tracks = [t for t in self.tracks if now - t.seen_at <= self.memory_seconds + 1e-6]
        left = set(range(len(sightings)))
        for track, i in self._pairs(sightings, now):
            self._join(track, sightings[i], now)
            left.discard(i)
        for i in sorted(left):
            s = sightings[i]
            if s.score >= self.sure:
                self.tracks.append(Track(
                    last=s, seen_at=now, side=s.side, cards=s.cards * s.score,
                    health=1.0 if s.health is None else s.health,
                    health_read=s.health is not None))
        return [t for t in self.tracks if t.seen_at == now]

    def _pairs(self, sightings: list[Sighting], now: float):
        """Which sighting continues which track, closest pairs first."""
        options = []
        for track in self.tracks:
            dt = now - track.seen_at
            x, y = track.last.center
            x, y = x + track.velocity[0] * dt, y + track.velocity[1] * dt
            size = max(track.last.box[2] - track.last.box[0], 1.0)
            for i, s in enumerate(sightings):
                sx, sy = s.center
                far = math.hypot(sx - x, sy - y) / (JITTER_PX + SPEED_PX * dt)
                if far > 1.0:
                    continue
                other_side = (s.side > 0.0) != track.hostile
                resized = abs(math.log(max(s.box[2] - s.box[0], 1.0) / size))
                alike = float(s.cards @ track.cards) / max(
                    float(np.linalg.norm(s.cards) * np.linalg.norm(track.cards)), 1e-6)
                options.append((far + 0.6 * other_side + 0.4 * resized + 0.4 * (1.0 - alike),
                                len(options), track, i))
        taken_tracks, taken = set(), set()
        for _, _, track, i in sorted(options, key=lambda o: o[:2]):
            if id(track) in taken_tracks or i in taken:
                continue
            taken_tracks.add(id(track))
            taken.add(i)
            yield track, i

    @staticmethod
    def _join(track: Track, s: Sighting, now: float) -> None:
        dt = max(now - track.seen_at, 1e-3)
        (x0, y0), (x1, y1) = track.last.center, s.center
        vx, vy = track.velocity
        track.velocity = (0.5 * vx + 0.5 * (x1 - x0) / dt, 0.5 * vy + 0.5 * (y1 - y0) / dt)
        # Where one unit fell and another came out, the health is a new one's.
        other_card = _sure_card(s.cards) is not None and (
            _sure_card(track.cards) not in (None, _sure_card(s.cards)))
        track.side = FADE * track.side + s.side
        track.cards = FADE * track.cards + s.cards * s.score
        if s.health is not None:
            track.health, track.health_read = s.health, True
        elif other_card:
            track.health, track.health_read = 1.0, False
        track.last, track.seen_at = s, now
        track.sightings += 1


def _without_doubles(sightings: list[Sighting]) -> list[Sighting]:
    """Leaves out what mostly lies in a surer sighting of the same side."""
    keep: list[Sighting] = []
    for s in sorted(sightings, key=lambda s: -s.score):
        if all((s.side > 0.0) != (k.side > 0.0) or _overlap(s.box, k.box) < SAME_UNIT
               for k in keep):
            keep.append(s)
    return keep


def _overlap(a, b) -> float:
    """What two boxes share, as a part of the smaller one."""
    wide = min(a[2], b[2]) - max(a[0], b[0])
    high = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(wide, 0.0) * max(high, 0.0) / max(smaller, 1e-6)


def _sure_card(cards: np.ndarray) -> int | None:
    """The card that has nearly all the evidence, if one has."""
    best = int(cards.argmax())
    return best if cards[best] > 0.8 * cards.sum() else None
