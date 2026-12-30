"""Finding the arena on a capture from its tower bars, floor seams and river."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src.live.homography import Homography
from src.live.learned.calibrate import BARS, SQUEEZE, find_arena, fit_bars, fit_seams
from src.live.learned.frame import (FRAME_H, FRAME_W, TILE_H, TILE_W, X0, Y0, frame_to_tile,
                                    tile_to_frame)
from src.live.learned.unitnet import KIND_TOWER_BAR, KIND_UNIT, Found


def _bar(x, y, hostile, score=0.9):
    return Found(KIND_TOWER_BAR, score, x - 46, y - 12, x + 46, y + 12, float(hostile))


def _all_bars(move=lambda x, y: (x, y), skip=()):
    return [_bar(*move(*at), hostile) for (hostile, lane), at in BARS.items()
            if (hostile, lane) not in skip]


def _floor(dx=0.0, dy=0.0, seed=0) -> np.ndarray:
    """A made-up arena: checkered floor with seams, a river, and some noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(float)
    tx, ty = (x - dx - X0) / TILE_W, (Y0 - (y - dy)) / TILE_H
    shade = 120 + 10 * ((np.floor(tx) + np.floor(ty)) % 2)
    seam = (np.abs(tx - np.round(tx)) * TILE_W < 1.0) | (np.abs(ty - np.round(ty)) * TILE_H < 1.0)
    shade = np.where(seam, shade - 25, shade)
    picture = np.stack([shade * 0.9, shade, shade * 0.7], 2)
    picture[(ty > 15) & (ty < 17)] = (40, 110, 190)
    return np.clip(picture + rng.normal(0, 3, picture.shape), 0, 255).astype(np.uint8)


# -------------------------------------------------------------- tower bars


def _pixel(x, y, scale=0.7, ox=31.0, oy=-12.0):
    """Where a point of the standard view is on a capture."""
    return (x - ox) / (SQUEEZE * scale), (y - oy) / scale


def test_bars_give_scale_and_shift():
    place, n, error = fit_bars(_all_bars(_pixel))
    assert n == 4 and error < 0.01
    assert place == pytest.approx([0.7, 31.0, -12.0], abs=1e-3)


def test_two_bars_are_enough_and_false_ones_do_no_harm():
    found = _all_bars(_pixel, skip=[(False, "left"), (False, "right")])
    found += [_bar(300, 900, False), _bar(640, 300, True), _bar(20, 40, True),
              Found(KIND_UNIT, 0.9, 0, 0, 50, 50, 1.0)]
    place, n, _ = fit_bars(found)
    assert n == 2 and place == pytest.approx([0.7, 31.0, -12.0], abs=1e-3)


def test_one_bar_settles_nothing():
    assert fit_bars([_bar(100, 100, True)]) is None
    assert fit_bars([]) is None


# -------------------------------------------------------------- floor seams


@pytest.mark.parametrize("dx, dy", [(0, 0), (6.0, -9.0), (-11.0, 11.5)])
def test_seams_give_the_exact_grid(dx, dy):
    x, width, y, height, river = fit_seams(_floor(dx, dy))
    mx, my = tile_to_frame(9, 16)
    assert (x - mx, y - my) == pytest.approx((dx, dy), abs=1.0)
    assert width == pytest.approx(TILE_W, rel=0.004) and height == pytest.approx(TILE_H, rel=0.004)
    assert river > 1.0


def test_the_river_tells_which_seam_is_which():
    """More than half a tile off, the nearest seam is the wrong one."""
    dy = 0.65 * TILE_H
    _, _, y, _, _ = fit_seams(_floor(0, dy))
    assert y - tile_to_frame(9, 16)[1] == pytest.approx(dy, abs=1.0)


def test_a_floor_without_seams_is_not_guessed_at():
    blank = np.random.default_rng(1).integers(100, 140, (FRAME_H, FRAME_W, 3)).astype(np.uint8)
    assert fit_seams(blank) is None


# ------------------------------------------------------------------ together


class _BarNet:
    """Stands in for UnitNet: answers with the tower bars drawn in pure colours."""

    def __call__(self, x):
        h, w = x.shape[2] // 4, x.shape[3] // 4
        heat = torch.full((1, 3, h, w), -9.0)
        out = dict(heat=heat, unit_box=torch.ones(1, 4, h, w), bar_box=torch.full((1, 4, h, w), 20.0),
                   unit_side=torch.zeros(1, h, w), bar_side=torch.zeros(1, h, w))
        red, green, blue = x[0]
        for colour, side in ((red - green - blue, 9.0), (blue - red - green, -9.0)):
            for left in (True, False):
                part = torch.zeros_like(colour, dtype=torch.bool)
                half = colour.shape[1] // 2
                if left:
                    part[:, :half] = colour[:, :half] > 4.5
                else:
                    part[:, half:] = colour[:, half:] > 4.5
                ys, xs = torch.nonzero(part, as_tuple=True)
                if len(ys) > 6:
                    gy, gx = int(ys.float().mean() // 4), int(xs.float().mean() // 4)
                    heat[0, KIND_TOWER_BAR, gy, gx] = 5.0
                    out["bar_side"][0, gy, gx] = side
        return out


def _capture(scale=1.3, ox=17, oy=40, bars=tuple(BARS), size=(800, 1500)):
    view = _floor()
    for hostile, lane in bars:
        x, y = BARS[hostile, lane]
        view[int(y) - 10:int(y) + 10, int(x) - 45:int(x) + 45] = (255, 0, 0) if hostile else (0, 0, 255)
    arena = Image.fromarray(view).resize((round(FRAME_W * scale / SQUEEZE), round(FRAME_H * scale)))
    out = Image.new("RGB", size, (70, 60, 50))
    out.paste(arena, (ox, oy))
    return out


def _worst_error(homography: Homography, scale=1.3, ox=17, oy=40) -> float:
    worst = 0.0
    for x, y in ((60, 120), (500, 120), (284, 450), (60, 800), (500, 800)):
        seen = homography.pixel_to_tile(ox + x * scale / SQUEEZE, oy + y * scale)
        worst = max(worst, float(np.hypot(*np.subtract(seen, frame_to_tile(x, y)))))
    return worst


@pytest.mark.parametrize("bars", [tuple(BARS), ((True, "left"), (True, "right"))])
def test_finds_the_arena_on_a_whole_screen(bars):
    found = find_arena(_BarNet(), [_capture(bars=bars)])
    assert found.exact and found.towers == len(bars)
    assert _worst_error(found.homography) < 0.15


def test_a_screen_without_an_arena_is_not_an_arena():
    blank = Image.fromarray(np.random.default_rng(0).integers(0, 255, (900, 500, 3)).astype(np.uint8))
    assert find_arena(_BarNet(), [blank]) is None


def test_the_printed_anchors_give_the_same_mapping(arena):
    found = find_arena(_BarNet(), [_capture()])
    anchors = found.anchors(arena, (800, 1500), (400, 750))
    again = Homography.from_anchors(arena, anchors).scaled_to((400, 750), (800, 1500))
    # Anchors are whole pixels of a reference half this size: off by a pixel or so here.
    for tile in ((1, 1), (17, 31), (9, 16)):
        assert again.tile_to_pixel(*tile) == pytest.approx(found.homography.tile_to_pixel(*tile), abs=1.5)


def test_the_network_input_is_a_size_it_can_work_with():
    sizes = []
    net = _BarNet()
    find_arena(lambda x: sizes.append(x.shape[2:]) or net(x), [_capture(size=(777, 1441))])
    assert all(h % 32 == 0 and w % 32 == 0 for h, w in sizes)
