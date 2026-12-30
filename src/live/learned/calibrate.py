"""Finds the arena on a capture by itself, so nobody has to measure pixels.

The game draws its arena without perspective: on every screen the board is the
same picture, only scaled and shifted. Two things in that picture give the
scale and shift away:

1. The princess towers' health bars, which UnitNet finds at any size. They are
   right to about half a tile, because some towers carry the bar higher.
2. The seams between the floor tiles. They are evenly spaced, so together they
   fix the grid to a pixel or two, once it is known which seam is which; the
   river, which is always two tiles wide, settles that.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations, product

import numpy as np
import torch
from PIL import Image

from src.live.homography import ANCHOR_NAMES, Homography, anchor_tiles
from src.live.learned.backbone import normalise
from src.live.learned.frame import (FRAME_W, TILE_H, TILE_TO_FRAME, TILE_W, rectify,
                                    tile_to_frame)
from src.live.learned.unitnet import KIND_TOWER_BAR, Found, UnitNet, decode, to_input

# Centre of each princess tower's health bar in the standard view: tile (3.4,
# 6.6) and its mirror images, halfway between the lowest and the highest seen.
BARS = {(False, "left"): (113.6, 704.0), (False, "right"): (461.5, 704.0),
        (True, "left"): (113.6, 127.0), (True, "right"): (461.5, 127.0)}
NEAR_PX = 26.0           # how far from its place a bar may be and still count

# The standard view is 1.6% narrower than the game draws the arena.
SQUEEZE = 0.984

# Rows whose floor shows the upright seams, and columns (with the rows above
# and below the river) that show the level ones, in standard-view pixels.
SEAM_ROWS = ((524, 600), (300, 410), (650, 690))
SEAM_COLUMNS = ((190, 380), (20, 60), (508, 548), (160, 200), (380, 420))
SEAM_HALVES = ((472, 660), (250, 424))
MIN_SEAMS = 5.0          # below this strength the seams are not to be trusted
MIN_RIVER = 1.0          # same for the river


@dataclass(frozen=True)
class Calibration:
    homography: Homography       # for a capture of the size that was given
    towers: int                  # how many princess health bars were found
    exact: bool                  # whether the floor seams could be used too

    def anchors(self, arena, image_size, reference_size) -> dict[str, list[int]]:
        """The `homography_anchors` block for the config."""
        kx, ky = reference_size[0] / image_size[0], reference_size[1] / image_size[1]
        out = {}
        for name in ANCHOR_NAMES:
            x, y = self.homography.tile_to_pixel(*anchor_tiles(arena)[name])
            out[name] = [round(x * kx), round(y * ky)]
        return out


# -------------------------------------------------------------- tower bars

def _place(points) -> np.ndarray:
    """Least squares (s, ox, oy) with view = (SQUEEZE s x + ox, s y + oy)."""
    pixel = np.array([p for p, _ in points], float) * (SQUEEZE, 1.0)
    view = np.array([v for _, v in points], float)
    a, b = pixel - pixel.mean(0), view - view.mean(0)
    s = float((a * b).sum() / max((a * a).sum(), 1e-9))
    return np.array([s, *(view.mean(0) - s * pixel.mean(0))])


def _in_place(place, bars):
    """[(name, found bar, its distance from where it belongs)]"""
    out = []
    for name, (x, y) in BARS.items():
        near = [(float(np.hypot(SQUEEZE * place[0] * f.center[0] + place[1] - x,
                                place[0] * f.center[1] + place[2] - y)), i)
                for i, f in enumerate(bars) if (f.hostile > 0.5) == name[0]]
        if near and min(near)[0] <= NEAR_PX:
            d, i = min(near)
            out.append((name, bars[i], d))
    return out


def fit_bars(found: list[Found]) -> tuple[np.ndarray, int, float] | None:
    """The scale and shift that bring the most tower bars to their places, as
    ((s, ox, oy), bars in place, mean distance left)."""
    bars = [f for f in found if f.kind == KIND_TOWER_BAR]
    best = None
    for (a, b), (f, g) in product(combinations(BARS, 2), permutations(bars, 2)):
        if (f.hostile > 0.5) != a[0] or (g.hostile > 0.5) != b[0]:
            continue
        place = _place([(f.center, BARS[a]), (g.center, BARS[b])])
        hits = _in_place(place, bars) if place[0] > 0 else []
        if len(hits) > 1:
            place = _place([(h.center, BARS[n]) for n, h, _ in hits])
            hits = _in_place(place, bars)
        if len(hits) < 2:
            continue
        error = float(np.mean([d for *_, d in hits]))
        if best is None or (len(hits), -error) > (best[1], -best[2]):
            best = (place, len(hits), error)
    return best


# -------------------------------------------------------------- floor seams

def _comb(profiles, nominal: float, middle: float) -> tuple[float, float, float]:
    """Evenly spaced lines in brightness profiles: (their distance, where the
    one next to `middle` lies, how clearly they show)."""
    periods = nominal * np.linspace(0.95, 1.05, 201)
    others = nominal * np.r_[np.linspace(0.72, 0.88, 9), np.linspace(1.14, 1.3, 9)]
    total = np.zeros(len(periods), complex)
    for first, p in profiles:
        at = first + np.arange(len(p)) - middle
        smooth = np.convolve(np.pad(p, 27, "edge"), np.ones(55) / 55, "valid")
        p = (p - smooth) * np.hanning(len(p))
        z = np.exp(-2j * np.pi * np.outer(1 / periods, at)) @ p
        z /= np.sqrt(np.mean(np.abs(np.exp(-2j * np.pi * np.outer(1 / others, at)) @ p) ** 2)) + 1e-9
        total += z * min(1.0, 4.0 / np.abs(z).max())       # no region decides alone
    k = int(np.abs(total).argmax())
    return periods[k], middle - np.angle(total[k]) / (2 * np.pi) * periods[k], abs(total[k])


def _river(view: np.ndarray, line: float, height: float) -> float:
    """How much the two tile rows around pixel row `line` differ from the two
    above and the two below them, between the bridges."""
    x0, x1 = (int(tile_to_frame(t, 0)[0]) for t in (5.2, 12.8))
    rows = np.array([view[round(line + t * height):round(line + (t + 0.5) * height), x0:x1]
                     .reshape(-1, 3).mean(0) for t in np.arange(-3, 3, 0.5)])
    river, banks = rows[4:8], np.r_[rows[:4], rows[8:]]
    spread = np.sqrt(river.var(0).sum() + banks.var(0).sum())
    return float(np.linalg.norm(river.mean(0) - banks.mean(0)) / (spread + 3.0))


def fit_seams(view: np.ndarray, middle: float | None = None):
    """The tile grid of a picture that is already within a tile of the standard
    view: (x of column 9, tile width, y of row 16, tile height, how clearly the
    river shows there), or None. `middle` is where the towers put row 16.
    """
    grey = view.astype(np.float32).mean(2)
    step_x = np.minimum(np.abs(np.diff(grey, axis=1)), 10)
    step_y = np.minimum(np.abs(np.diff(grey, axis=0)), 10)
    mx, my = tile_to_frame(9, 16)
    width, x, clear_x = _comb([(31, step_x[a:b, 30:538].mean(0)) for a, b in SEAM_ROWS], TILE_W, mx)
    height, y, clear_y = _comb([(lo + 1, step_y[lo:hi, a:b].mean(1)) for a, b in SEAM_COLUMNS
                                for lo, hi in SEAM_HALVES], TILE_H, my)
    if min(clear_x, clear_y) < MIN_SEAMS:
        return None
    # Which of the level seams is the middle of the river? Some tower skins wear
    # their bar almost a tile off, so the river itself has the bigger say.
    expected = my if middle is None else middle
    lines = [y + k * height for k in (-1, 0, 1)]
    rivers = [_river(view, line, height) for line in lines]
    k = min(range(3), key=lambda i: 0.5 * ((lines[i] - expected) / height) ** 2
            - min(rivers[i], 2.0))
    return x, width, lines[k], height, rivers[k]


# ------------------------------------------------------------------ together

def _look(net: UnitNet, image: Image.Image, scale: float) -> list[Found]:
    """Tower bars anywhere on a capture shown to the network at this scale."""
    size = (round(image.width * scale * SQUEEZE / 2), round(image.height * scale / 2))
    x = np.zeros((1, -(-size[1] // 32) * 32, -(-size[0] // 32) * 32, 3), np.uint8)
    x[0, :size[1], :size[0]] = np.asarray(image.resize(size, Image.Resampling.BOX))
    found = decode(net(normalise(x)), threshold=(2.0, 2.0, 0.25), size=(2 * size[0], 2 * size[1]))
    return [Found(f.kind, f.score, f.x0 / scale / SQUEEZE, f.y0 / scale,
                  f.x1 / scale / SQUEEZE, f.y1 / scale, f.hostile) for f in found]


@torch.no_grad()
def find_arena(net: UnitNet, captures: list[Image.Image]) -> Calibration | None:
    """Locate the arena on some captures of one match, taken while the princess
    towers stand. None when it cannot be found for sure.

    Our own towers may show no health bar before they are first hit. The two
    opposite ones are enough if floor and river can be made out as well.
    """
    # Units come and go; the middle value of several moments is the bare arena.
    still = Image.fromarray(np.median([np.asarray(c.convert("RGB")) for c in captures], 0)
                            .astype(np.uint8))
    best = None
    # The arena is about as wide as the screen; try from two thirds of it up.
    for share in np.geomspace(0.66, 1.08, 8):
        got = fit_bars(_look(net, still, FRAME_W / SQUEEZE / (share * still.width)))
        if got and (best is None or (got[1], -got[2]) > (best[1], -best[2])):
            best = got
    if best is None:
        return None
    s, ox, oy = best[0]
    view_from_pixel = np.array([[SQUEEZE * s, 0, ox], [0, s, oy], [0, 0, 1.0]])
    exact, river = False, 0.0
    for _ in range(2):
        homography = _homography(view_from_pixel)
        view = rectify(still, homography)
        found = decode(net(to_input(view)), threshold=(2.0, 2.0, 0.25))
        grid = fit_seams(np.asarray(view), _bars_middle(found))
        if grid is None:
            break
        x, width, y, height, river = grid
        mx, my = tile_to_frame(9, 16)
        fix = np.array([[TILE_W / width, 0, mx - x * TILE_W / width],
                        [0, TILE_H / height, my - y * TILE_H / height], [0, 0, 1.0]])
        view_from_pixel, exact = fix @ view_from_pixel, True
    if best[1] < 3 and river < MIN_RIVER:
        return None
    return Calibration(_homography(view_from_pixel), best[1], exact)


def _bars_middle(found: list[Found]) -> float | None:
    """Where row 16 should be in the standard view, going by the tower bars."""
    guesses = {False: [], True: []}
    for f in found:
        for (hostile, _), (x, y) in BARS.items():
            dx, dy = f.center[0] - x, f.center[1] - y
            if (f.hostile > 0.5) == hostile and np.hypot(dx, dy) < 2 * NEAR_PX:
                guesses[hostile].append(tile_to_frame(9, 16)[1] + dy)
    sides = [np.mean(g) for g in guesses.values() if g]
    return float(np.mean(sides)) if sides else None


def _homography(view_from_pixel: np.ndarray) -> Homography:
    matrix = np.linalg.inv(TILE_TO_FRAME) @ view_from_pixel
    return Homography(matrix=matrix, inverse_matrix=np.linalg.inv(matrix))
