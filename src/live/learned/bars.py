"""How full a health bar is, and which unit it belongs to.

The unit finder puts a box around every health bar, but that box is loose: it
can hold the level badge and a strip of ground, or miss an end of the bar. So
the box is only a hint. A simple model of a bar (known length, coloured part,
then dark part) is slid over the neighbourhood, and where it fits best the end
of the coloured part is measured. If nothing fits well there is no answer.

Everything is measured at half the standard size, so full-size and half-size
pictures give the same result; "px" below means half-size pixels. The colour
limits were chosen on matches of 2021-24 and of 2026. Our bars are blue and
theirs red, the lost part is nearly black, and a bar turns white for a moment
after every hit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.live.learned.unitnet import HALF_W, Found

# The game draws unit bars in three lengths (inside the outline). Undamaged
# units have a level badge but no bar.
UNIT_LENGTHS = (9, 17, 25)
# From a good box's ends to the inside of the bar, in px. The level badge on the
# left is part of most boxes; a box as low as this holds the bar alone.
BADGE, NO_BADGE, RIGHT_EDGE = 9.0, 1.0, 1.5
LOW_BOX = 6.7
MIN_UNIT_SCORE = 0.5
# A strip of a single colour, as dark or as blue or red as a bar, can be anything:
# a shadow, a carpet. So a bar this close to empty or to full counts only when its
# level badge is seen.
ONE_COLOUR, SURE_BADGE = 0.05, 0.8

# Tower bars, inside the outline: princess tower, king tower.
TOWER_LENGTH = {False: 35, True: 49}
# Clean bars score 2.8 (princess) and 2.6 (king); rubble, carpets and effects
# reached 1.77 and 1.71.
MIN_TOWER_SCORE = {False: 1.82, True: 1.75}
MIN_TOWER_BOX = 40.5            # px; tower bar boxes are wider, unit bar boxes narrower

# Where a bar's middle lies from the top middle of its unit's box, in heights of
# a bar box (18 px on a full-size picture). In labelled matches it is centred to
# within half a height for 9 of 10 units, and between 1.8 above and 0.7 below the
# edge; the bar of a Tesla under ground hangs 3.3 above its hatch.
ABOVE = 0.3
SPREAD_X, SPREAD_UP, SPREAD_DOWN = 0.55, 1.1, 0.8
MAX_COST = 10.0
MAX_SIDE_GAP = 0.7              # sides that differ by more belong to different players


@dataclass(frozen=True)
class BarFit:
    """The best place for a bar, in half-size pixels, and what it says there."""

    score: float
    fill: float         # 0..1
    left: int           # inside of the bar
    right: int
    top: int


def bar_fill(picture: np.ndarray, box: tuple[float, float, float, float],
             hostile: bool) -> float | None:
    """How full the health bar in `box` is, 0..1. None when it cannot be told:
    the bar is covered, or there is no bar (only a level badge)."""
    k = scale_of(picture)
    x0, y0, x1, y1 = (v / k for v in box)
    if x1 - x0 >= MIN_TOWER_BOX:
        king = (x1 - x0) > 1.6 * TOWER_LENGTH[False]
        tower = fit_tower_bar(picture, tower_bar_middle((x0, y0, x1, y1), hostile, king),
                              hostile, king)
        health = tower_health(tower, king)
        if health is not None:
            return health
    fit = fit_unit_bar(picture, (x0, y0, x1, y1), hostile)
    return fit.fill if fit is not None and fit.score >= MIN_UNIT_SCORE else None


def assign_bars(units: Sequence[Found], bars: Sequence[Found]) -> list[int | None]:
    """For each unit the index of its health bar, or None if it shows none."""
    if not units or not bars:
        return [None] * len(units)
    size = float(np.median([b.height for b in bars]))
    cost = np.array([[_bar_cost(u, b, size) for b in bars] for u in units])
    return _match(cost, MAX_COST)


def _bar_cost(unit: Found, bar: Found, size: float) -> float:
    gap = abs(unit.hostile - bar.hostile)
    if gap > MAX_SIDE_GAP:
        return np.inf
    dx = (bar.center[0] - unit.center[0]) / size
    dy = (bar.center[1] - unit.y0) / size + ABOVE
    return (dx / SPREAD_X) ** 2 + (dy / (SPREAD_DOWN if dy > 0 else SPREAD_UP)) ** 2 + 4 * gap ** 2


def _match(cost: np.ndarray, limit: float) -> list[int | None]:
    """One-to-one pairs with the smallest total cost; staying alone costs `limit`.

    Units bid for bars. The price of a wanted bar rises until only the unit with
    no better alternative still wants it, so in a crowd of stacked units a bar
    does not simply go to whoever is nearest."""
    owner: dict[int, int] = {}
    price = np.zeros(cost.shape[1])
    waiting = list(range(len(cost)))
    while waiting:
        unit = waiting.pop()
        gain = limit - cost[unit] - price
        bar = int(gain.argmax())
        if not gain[bar] > 0:           # also when it is not a number
            continue
        second = np.delete(gain, bar).max(initial=0.0)
        price[bar] += gain[bar] - second + 0.01
        if bar in owner:
            waiting.append(owner[bar])
        owner[bar] = unit
    taken: list[int | None] = [None] * len(cost)
    for bar, unit in owner.items():
        taken[unit] = bar
    return taken


# --- pictures ----------------------------------------------------------------

def scale_of(picture: np.ndarray) -> int:
    """2 for a full-size standard picture, 1 for a half-size one."""
    return 2 if picture.shape[1] > 1.5 * HALF_W else 1


def half_crop(picture: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Half-size pixels [x0, x1) x [y0, y1) as float RGB. Outside the picture
    the edge pixels are repeated."""
    k = scale_of(picture)
    ys = np.clip(np.arange(y0, y1), 0, picture.shape[0] // k - 1)
    xs = np.clip(np.arange(x0, x1), 0, picture.shape[1] // k - 1)
    part = picture[ys[0] * k:(ys[-1] + 1) * k, xs[0] * k:(xs[-1] + 1) * k].astype(np.float32)
    if k == 2:
        part = (part[0::2, 0::2] + part[1::2, 0::2] + part[0::2, 1::2] + part[1::2, 1::2]) / 4
    return part[np.ix_(ys - ys[0], xs - xs[0])]


def ramp(v, low: float, high: float):
    """0 below `low`, 1 above `high`, a straight line between."""
    return np.clip((v - low) / (high - low), 0.0, 1.0)


def _split(rgb: np.ndarray):
    return rgb[..., 0], rgb[..., 1], rgb[..., 2]


def _sums(values: np.ndarray) -> np.ndarray:
    """Running sums along the rows, starting with 0."""
    return np.pad(np.cumsum(values, axis=1), ((0, 0), (1, 0)))


# --- unit bars ---------------------------------------------------------------

def fit_unit_bar(picture: np.ndarray, box: tuple[float, float, float, float],
                 hostile: bool) -> BarFit | None:
    """`box` in half-size pixels. The score is about 1 for a clean bar.

    Only two rows are read, wherever they fit best: in many videos no more than
    two are free of the dark outline."""
    x0, y0, x1, y1 = box
    badge = BADGE if y1 - y0 > LOW_BOX else NO_BADGE
    middle = (y0 + y1) / 2
    left, top = int(np.floor(x0)) - 13, int(np.floor(middle)) - 9
    view = half_crop(picture, left, top, int(np.ceil(x1)) + 8, int(np.ceil(middle)) + 11)
    width = view.shape[1]
    rows = np.arange(3, len(view) - 6)          # first of the two rows inside the bar
    rows = rows[np.abs(rows + 1 + top - middle - 0.3) <= 3.0]
    inside = (view[rows] + view[rows + 1]) / 2
    level = _red_level(view[6:15, 10 + int(badge):-8])
    full, empty = _unit_evidence(view, rows, inside, hostile, level)
    full_sums = _sums(full)
    gain = full_sums - _sums(empty)
    closing = _closing_line(inside)
    level_badge = _level_badge(view, rows)

    best: tuple[float, float, int, int, int, int] | None = None
    for length in UNIT_LENGTHS:
        starts = np.arange(int(x0) - 3 - left, min(width - length, int(x0) + 18 - left) + 1)
        ends = starts + length
        ok = (ends + left >= x1 - 11) & (ends + left <= x1 + 4)
        starts, ends = starts[ok], ends[ok]
        if len(starts) == 0:
            continue
        # value of every possible end of the fill, for every row and start
        options = sliding_window_view(gain, length + 1, axis=1)[:, starts].copy()
        options[..., 0] -= 2.5                  # an all but dead unit is rare
        split = options.argmax(-1)
        value = options.max(-1) - full_sums[:, starts] + (full_sums - gain)[:, ends]
        off = (starts + ends) / 2 + left - (x0 + badge + x1 - RIGHT_EDGE) / 2
        stretch = length + badge + RIGHT_EDGE - (x1 - x0)
        total = (value + 5.0 * closing[:, ends] + 6.0 * level_badge[:, starts]
                 - 0.06 * off ** 2 - 0.04 * stretch ** 2)
        row, i = np.unravel_index(int(total.argmax()), total.shape)
        if best is None or total[row, i] > best[0]:
            best = (float(total[row, i]), float(value[row, i]) / length, int(starts[i]), length,
                    int(split[row, i]), int(row))
    if best is None:
        return None
    _, score, start, length, split_at, row = best
    fill = _unit_fill_end(inside[row, start:start + length], split_at, hostile) / length
    if not ONE_COLOUR <= fill <= 1 - ONE_COLOUR and level_badge[row, start] < SURE_BADGE:
        score = 0.0
    return BarFit(score, min(1.0, fill), start + left, start + length + left, int(rows[row]) + top)


def _unit_evidence(view: np.ndarray, rows: np.ndarray, inside: np.ndarray, hostile: bool,
                   level: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """How much every place looks like the full and like the empty part, -1..1."""
    colour = _fill_colour(view, hostile, level)
    bright, dark = view.max(-1), view.min(-1)
    value = inside.max(-1)
    solid = _fill_colour(inside, hostile, level)
    # the dark outline tells the bar from ground of the same colour; white ground
    # is so common that a white flash needs a line on both sides
    lines = _outline(value, bright, rows, *((-10, 20) if hostile else (0, 40))).mean(0)
    white_lines = _outline(inside.min(-1), dark, rows, 5, 35).min(0)
    full = np.maximum(solid * (0.4 + 0.6 * lines),
                      _flash_colour(inside, hostile) * (0.4 + 0.6 * white_lines))

    above = np.maximum(bright[rows - 2], bright[rows - 3])
    below = np.maximum(bright[rows + 3], bright[rows + 4])
    limit = 120 + 0.2 * np.clip(np.maximum(above, below) - 150, 0, None)
    contrast = (ramp(above - value, -5, 20) + ramp(below - value, -5, 20)) / 2
    empty = ramp(limit + 35 - value, 0, 35) * (0.25 + 0.75 * contrast)
    if hostile:
        empty = empty * (1 - solid)
    # a dark row next to a bright one is the outline along the fill
    empty = empty * (1 - ramp(np.abs(bright[rows] - bright[rows + 1]), 40, 70))
    # fill right above or below means this row runs beside the bar, not in it
    beside = np.max([colour[rows + i] for i in (-2, -1, 2, 3)], axis=0)
    return 2.4 * full - 1, 2.0 * empty - 1 - beside


def _outline(inside: np.ndarray, view: np.ndarray, rows: np.ndarray, low: float,
             high: float) -> np.ndarray:
    """1 where a darker line runs close above, and the same for close below."""
    above = np.minimum(view[rows - 1], view[rows - 2])
    below = np.minimum(view[rows + 2], view[rows + 3])
    return np.stack([ramp(inside - above, low, high), ramp(inside - below, low, high)])


def _level_badge(view: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """1 for every column with a level badge in the 8 px before it, else less.
    The digits make the colour jump from pixel to pixel, also in the rows above
    and below the two that are read. Each jump is capped, so that a single sharp
    edge is no badge."""
    jumps = _sums(np.minimum(np.abs(np.diff(view, axis=1)).max(-1), 60))
    mean = np.zeros_like(jumps)
    mean[:, 8:] = (jumps[:, 6:-2] - jumps[:, :-8]) / 6
    return ramp(np.min([mean[rows + i] for i in (-1, 0, 1, 2)], axis=0), 10, 30)


def _red_level(rgb: np.ndarray) -> tuple[float, float]:
    """Red, and red minus green, of the reddest pixels. How bright their red is
    differs a lot between videos, but the fill is always the reddest part."""
    red, green, _ = _split(rgb.reshape(-1, 3))
    keep = (red - green > 80) & (green < 90)
    if keep.sum() < 6:
        return 200.0, 150.0
    return (float(np.clip(np.percentile(red[keep], 95), 160, 230)),
            float(np.clip(np.percentile((red - green)[keep], 95), 105, 190)))


def _fill_colour(rgb: np.ndarray, hostile: bool, level: tuple[float, float]) -> np.ndarray:
    r, g, b = _split(rgb)
    if hostile:
        red, strength = level
        return (ramp(r - g, 0.55 * strength, 0.82 * strength) * ramp(r, 0.70 * red, 0.88 * red)
                * ramp(b - g, -30, -5) * ramp(-g, -100, -75))
    # in some videos it is as pale as (150, 180, 215); more red than that is ice
    return ramp(b - r, 35, 65) * ramp(g, 115, 145) * ramp(b, 150, 185) * ramp(-r, -190, -165)


def _flash_colour(rgb: np.ndarray, hostile: bool) -> np.ndarray:
    r, g, b = _split(rgb)
    if hostile:
        return ramp(r, 175, 210) * ramp(g, 75, 100) * ramp(b - g, -25, 0)
    return ramp(g, 165, 200) * ramp(b, 180, 210) * ramp(rgb.min(-1), 130, 170) * ramp(b - r, -25, 0)


def _closing_line(inside: np.ndarray) -> np.ndarray:
    """High where a dark column is followed by a brighter one: the outline that
    closes a bar on the right."""
    value = inside.max(-1)
    after = np.maximum(np.roll(value, -1, 1), np.roll(value, -2, 1))
    line = ramp(after - value, 0, 40)
    line[:, -2:] = 0
    return np.pad(line, ((0, 0), (0, 1)))


def _unit_fill_end(line: np.ndarray, split: int, hostile: bool) -> float:
    """End of the fill in px. The pixel at the edge is a mix of both parts, so
    it is placed between their colours."""
    if hostile:
        full, empty = np.array([200.0, 45, 70]), np.array([95.0, 40, 50])
    else:
        full, empty = np.array([115.0, 185, 230]), np.array([60.0, 70, 100])
    if split >= 3:
        full = np.median(line[max(0, split - 5):split - 1], axis=0)
    if split <= len(line) - 3:
        empty = np.median(line[split + 1:split + 5], axis=0)
    axis = full - empty
    share = np.clip((line - empty) @ axis / max(float(axis @ axis), 1.0), 0, 1)
    low, high = max(0, split - 1), min(len(line), split + 1)
    return low + float(share[low:high].sum())


# --- tower bars --------------------------------------------------------------

def tower_bar_middle(box: tuple[float, float, float, float], hostile: bool,
                     king: bool) -> tuple[float, float]:
    """Middle of the rows a tower bar is read from, given a box around the whole
    bar with its badge and number (half-size pixels)."""
    x0, y0, x1, y1 = box
    return ((x0 + x1) / 2 + (7.5 if king else 5.0),
            (y0 + y1) / 2 + (1.7 if hostile else -2.8))


def fit_tower_bar(picture: np.ndarray, middle: tuple[float, float], hostile: bool, king: bool,
                  reach: tuple[int, int] = (8, 3)) -> BarFit:
    """Best tower bar whose inside is centred within `reach` px of `middle`.

    A tower bar has a gold badge on its left and its health printed on it: over
    the top edge of their bars, over the lower part of ours. So theirs is read
    from the rows below the number and ours from the top. (In the older style
    the digits cover our whole bar; there white pixels simply count little.)
    `tower_health` says which fits can be trusted.
    """
    length = TOWER_LENGTH[king]
    left = int(round(middle[0] - length / 2)) - reach[0] - 12
    top = int(round(middle[1])) - reach[1] - 8
    view = half_crop(picture, left, top, left + length + 2 * reach[0] + 24,
                     top + 2 * reach[1] + 18)
    rows = np.arange(8, 9 + 2 * reach[1])       # first of the three rows that are read
    starts = np.arange(12, 13 + 2 * reach[0])
    ends = starts + length
    weight = 1 - 0.95 * ramp(view.min(-1), 110, 160)
    inside = (sum(view[rows + i] * weight[rows + i][..., None] for i in range(3))
              / sum(weight[rows + i] for i in range(3))[..., None])
    brightness, evidence = _tower_evidence(inside, view[rows], hostile, king)

    # the best split into a full and an empty part, and how well both agree
    sums = _sums(evidence)
    options = sliding_window_view(sums, length + 1, axis=1)[:, starts]
    split = options.argmax(-1)
    agree = (2 * options.max(-1) - sums[:, starts] - sums[:, ends]) / length
    # the dark outline: free of digits above our bar and below theirs
    line = view[rows + 3] if hostile else view[rows - 1]
    edge = _mean_between(ramp(inside.max(-1) - line.max(-1), 0, 60), starts, ends)
    badge = _badge(view, rows, starts, hostile)
    digits = _digits(view, rows, starts, ends if king else starts + 14, hostile)
    off = starts + left + length / 2 - middle[0]
    # a carpet can look like a bar, but it has no number; the number of their king
    # is often cut off by the edge of the view
    score = agree + 0.8 * badge + 0.5 * edge + (0.3 if king else 0.5) * digits - 0.002 * off ** 2
    score = np.where(badge < 0.1, 0.0, score)
    if king:
        # The dark gap above its gold frame looks like an empty bar. A real one is
        # never seen: when a king has no health left the match is over.
        score = np.where(split < 2, 0.0, score)

    row, i = np.unravel_index(int(score.argmax()), score.shape)
    start = int(starts[i])
    fill = _tower_fill_end(brightness[row, start:start + length + 1], int(split[row, i]), hostile)
    return BarFit(float(score[row, i]), min(1.0, fill / length), start + left,
                  start + length + left, int(rows[row]) + top)


def tower_health(fit: BarFit, king: bool) -> float | None:
    """The health that a fit stands for, or None if it is too poor to be a bar."""
    return fit.fill if fit.score >= MIN_TOWER_SCORE[king] else None


def _tower_evidence(inside: np.ndarray, first_row: np.ndarray, hostile: bool,
                    king: bool) -> tuple[np.ndarray, np.ndarray]:
    """(brightness, evidence): 1 where it looks full, -1 where it looks empty,
    0 where it does not look like a bar.

    A solid white stretch is the flash after a hit and counts as full, but not
    on a king tower: many arenas have a white carpet right there. The empty part
    of a king's bar is brown. (The Royal Chef's pan bar hangs near it and is
    blue-grey when empty.)
    """
    r, g, b = _split(inside)
    value, brown = inside.max(-1), ramp(r - b, -10, 15)
    if hostile:
        full = ramp(r, 120, 160)
        white = ramp(inside.min(-1), 130, 170)
        fill = ramp(r - g, 70, 100) * ramp(b - g, -10, 10)
        if not king:
            fill = np.maximum(fill, 0.6 * white)
        rest = ramp(-value, -150, -120) * (brown if king else ramp(b - g, -25, -5))
        return r, full * fill - (1 - full) * rest
    brightness = 0.55 * g + 0.45 * b - 0.2 * r
    full = ramp(brightness, 90, 120) * ramp(g - r, 24, 35)
    rest = ramp(-value, -165, -130) * (brown if king else ramp(b - r, -5, 15))
    evidence = full * ramp(b - g, -5, 10) - (1 - full) * rest
    if not king:        # white digits come with dark gaps, which outweigh this
        white = ramp(first_row.min(-1), 140, 180)
        evidence = np.maximum(evidence, evidence + (0.3 - evidence) * white)
    return brightness, evidence


def _badge(view: np.ndarray, rows: np.ndarray, starts: np.ndarray, hostile: bool) -> np.ndarray:
    """Share of gold in the 7 px left of the bar."""
    r, g, b = _split(view)
    gold = ramp(r, 120, 150) * ramp(g, 90, 120) * ramp(g - b, 35, 75) * ramp(r - g, -20, 0)
    above = 4 if hostile else 3
    band = sum(gold[rows - above + i] for i in range(above + 5)) / (above + 5)
    return _mean_between(band, starts - 9, starts - 2)


def _digits(view: np.ndarray, rows: np.ndarray, starts: np.ndarray, ends: np.ndarray,
            hostile: bool) -> np.ndarray:
    """1 if there is enough white for a number where it is printed, else less."""
    white = ramp(view.min(-1), 130, 170)
    lines = range(-5, -1) if hostile else range(2, 7)
    band = sum(white[rows + i] for i in lines) / len(lines)
    return np.minimum(_mean_between(band, starts + 1, ends) / 0.25, 1.0)


def _mean_between(values: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Mean of every row's columns starts..ends, for every pair of them."""
    sums = _sums(values)
    return (sums[:, ends] - sums[:, starts]) / (ends - starts)


def _tower_fill_end(line: np.ndarray, split: int, hostile: bool) -> float:
    """Like `_unit_fill_end`, on brightness alone."""
    full, empty = (200.0, 95.0) if hostile else (160.0, 80.0)
    if split >= 3:
        full = float(np.median(line[max(0, split - 4):split - 1]))
    if split + 2 <= len(line) - 1:
        empty = float(np.median(line[split + 1:split + 4]))
    if full - empty < 15:
        return float(split)
    low, high = max(0, split - 1), min(len(line) - 1, split + 1)
    return low + float(np.clip((line[low:high] - empty) / (full - empty), 0, 1).sum())
