"""Reading health bars and following towers, on pictures drawn here."""
from __future__ import annotations

import numpy as np
import pytest

from src.live.learned.bars import assign_bars, bar_fill
from src.live.learned.frame import tile_to_frame
from src.live.learned.towers import (BAR_PLACES, FALLEN, FALLEN_KING_AWAKE, TOWERS, TowerReading,
                                     TowerTracker, read_towers)
from src.live.learned.unitnet import KIND_BAR, KIND_TOWER_BAR, KIND_UNIT, Found

GROUND, LINE = (205, 175, 125), (28, 24, 30)
FULL = {False: (105, 190, 235), True: (205, 45, 70)}
EMPTY = {False: (50, 65, 100), True: (85, 25, 40)}
GOLD, BROWN, WHITE = (220, 175, 45), (100, 80, 60), (245, 245, 245)
PALE_BLUE, ICE = (160, 186, 218), (190, 235, 250)       # our fill in the palest videos; ground
PRINCESS = TOWERS[1]                # ours, on the left
KINGS = [t for t in TOWERS if t[1] == "king"]


# --- drawing, all in half-size pixels ----------------------------------------

def _arena(ground=GROUND) -> np.ndarray:
    return np.full((448, 284, 3), ground, np.uint8)


def _paint(picture, x0, y0, x1, y1, colour):
    height, width = picture.shape[:2]
    picture[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = colour


def _bar(picture, x, y, length, rows, fill, full, empty):
    """A bar in a dark outline; (x, y) is the first pixel inside."""
    _paint(picture, x - 1, y - 1, x + length + 1, y + rows + 1, LINE)
    for i in range(length):
        share = np.clip(fill * length - i, 0, 1)
        _paint(picture, x + i, y, x + i + 1, y + rows,
               np.round(share * np.array(full) + (1 - share) * np.array(empty)))


def _unit_bar(picture, x, y, length, fill, hostile, rows=3, full=None):
    """A unit's bar with its level badge; returns the box around both."""
    _paint(picture, x - 9, y - 3, x - 1, y + 6, (150, 20, 45) if hostile else (30, 80, 190))
    for i in (7, 5, 3):                     # the strokes of its digits
        _paint(picture, x - i, y - 2, x - i + 1, y + 4, WHITE)
    _bar(picture, x, y, length, rows, fill, full or FULL[hostile], EMPTY[hostile])
    return x - 9.0, y - 3.0, x + length + 1.5, y + 6.0


def _tower_bar(picture, tower, fill, full=None):
    """A tower's bar with its gold badge and its number, where it belongs."""
    hostile, kind = tower
    length = 49 if kind == "king" else 35
    middle = tile_to_frame(*BAR_PLACES[tower])
    x = round(middle[0] / 2 + (7.5 if kind == "king" else 5) - length / 2)
    y = round(middle[1] / 2) + (0 if hostile else -4)
    _paint(picture, x - 11, y - 5, x - 1, y + 8, GOLD)
    _bar(picture, x, y, length, 4 if hostile else 7, fill, full or FULL[hostile],
         BROWN if kind == "king" else EMPTY[hostile])
    top = y - 5 if hostile else y + 3
    for i in range(3, length // 2, 3):      # the number: strokes with gaps
        _paint(picture, x + i, top, x + i + 1, top + 4, WHITE)
    return x - 11.0, y - 5.0, x + length + 1.0, y + 8.0


def _double(picture):
    return picture.repeat(2, 0).repeat(2, 1)


def _found(kind, box, hostile=1.0, score=0.9):
    return Found(kind, score, *(float(v) for v in box), hostile)


# --- how full a bar is -------------------------------------------------------

@pytest.mark.parametrize("hostile", [False, True])
@pytest.mark.parametrize("length,fill", [(9, 0.5), (17, 0.15), (17, 0.8), (25, 0.4), (25, 1.0)])
def test_a_unit_bar_is_read_at_both_sizes(hostile, length, fill):
    picture = _arena()
    box = _unit_bar(picture, 100, 200, length, fill, hostile)
    half = bar_fill(picture, box, hostile)
    assert half == pytest.approx(fill, abs=0.05)
    assert bar_fill(_double(picture), tuple(2 * v for v in box), hostile) == pytest.approx(half)


@pytest.mark.parametrize("hostile,full", [(False, FULL[False]), (False, PALE_BLUE),
                                          (True, FULL[True])])
@pytest.mark.parametrize("length,fill", [(17, 0.3), (17, 0.8), (25, 0.5), (25, 1.0)])
def test_a_bar_only_two_rows_high_is_read(hostile, full, length, fill):
    picture = _arena()
    box = _unit_bar(picture, 100, 200, length, fill, hostile, rows=2, full=full)
    assert bar_fill(picture, box, hostile) == pytest.approx(fill, abs=0.05)


@pytest.mark.parametrize("hostile,ground", [(False, ICE), (False, WHITE), (True, WHITE),
                                            (False, FULL[False]), (True, FULL[True])])
@pytest.mark.parametrize("fill", [0.0, 0.3, 0.8])
def test_ground_like_the_fill_does_not_fill_the_bar(hostile, ground, fill):
    """The box is a bit too high, so ground alone is one of the places tried."""
    picture = _arena(ground)
    x0, y0, x1, y1 = _unit_bar(picture, 100, 200, 25, fill, hostile)
    health = bar_fill(picture, (x0, y0 - 2, x1, y1 - 2), hostile)
    if health is not None or ground != FULL[hostile]:       # there no answer is fine
        assert health == pytest.approx(fill, abs=0.05)


@pytest.mark.parametrize("shift", [(-2, 0, 1, 0), (2, 1, 3, 1), (0, -2, 0, -1)])
def test_the_box_may_be_a_little_off(shift):
    picture = _arena()
    box = _unit_bar(picture, 100, 200, 25, 0.6, True)
    box = tuple(b + s for b, s in zip(box, shift))
    assert bar_fill(picture, box, True) == pytest.approx(0.6, abs=0.05)


@pytest.mark.parametrize("hostile,pale", [(False, (84, 152, 188)), (True, (192, 136, 140))])
@pytest.mark.parametrize("length,fill", [(17, 0.5), (25, 0.3), (25, 0.5)])
def test_the_box_may_leave_out_the_level_badge(hostile, pale, length, fill):
    """On a pale bar the box decides the length: with a badge expected in it, a
    shorter bar would win."""
    picture = _arena()
    _unit_bar(picture, 100, 200, length, fill, hostile)
    _bar(picture, 100, 200, length, 3, fill, pale, EMPTY[hostile])
    box = (99.0, 198.5, 101.5 + length, 204.5)
    assert bar_fill(picture, box, hostile) == pytest.approx(fill, abs=0.05)


@pytest.mark.parametrize("hostile", [False, True])
@pytest.mark.parametrize("fill", [0.4, 0.7, 0.9])
def test_a_long_unit_bar_is_not_taken_for_a_tower_bar(hostile, fill):
    """Yellow digits left of it and white ground around it, like a tower's badge
    and number."""
    picture = _arena()
    _paint(picture, 85, 185, 135, 215, WHITE)
    x0, y0, x1, y1 = _unit_bar(picture, 100, 200, 25, fill, hostile)
    _paint(picture, 91, 193, 99, 203, GOLD)
    box = (x0 - 0.5, y0 - 4, x1 + 0.5, y1)
    assert bar_fill(picture, box, hostile) == pytest.approx(fill, abs=0.05)


def test_where_no_bar_is_there_is_no_answer():
    picture = _arena()
    assert bar_fill(picture, (91, 197, 126, 206), True) is None
    _paint(picture, 91, 197, 99, 206, (150, 20, 45))        # only a level badge
    assert bar_fill(picture, (91, 197, 126, 206), True) is None
    noise = np.random.default_rng(0).integers(0, 256, picture.shape, np.uint8)
    assert bar_fill(noise, (91, 197, 126, 206), True) is None


@pytest.mark.parametrize("hostile", [False, True])
def test_a_dark_strip_is_an_empty_bar_only_with_a_level_badge(hostile):
    picture = _arena()
    box = _unit_bar(picture, 100, 200, 17, 0.0, hostile)
    assert bar_fill(picture, box, hostile) == pytest.approx(0.0, abs=0.05)
    _paint(picture, 91, 197, 99, 206, GROUND)
    assert bar_fill(picture, box, hostile) is None
    for x in (93, 95, 97):                  # specks in a single row are no badge
        _paint(picture, x, 201, x + 1, 202, LINE)
    assert bar_fill(picture, box, hostile) is None


@pytest.mark.parametrize("hostile", [False, True])
def test_a_patch_of_its_colour_above_the_bar_is_not_its_fill(hostile):
    """On dark ground, with a box that is too high and leaves out the level badge."""
    picture = _arena(EMPTY[hostile])
    _bar(picture, 100, 200, 25, 3, 0.3, FULL[hostile], EMPTY[hostile])
    _paint(picture, 100, 194, 118, 199, FULL[hostile])
    assert bar_fill(picture, (99.0, 196.5, 126.5, 202.5), hostile) is None


@pytest.mark.parametrize("hostile", [False, True])
def test_white_ground_next_to_a_shadow_is_no_flash(hostile):
    """A flashing bar is white between two dark lines; here is only one."""
    picture = _arena()
    _paint(picture, 100, 194, 114, 202, WHITE)
    _paint(picture, 114, 199, 125, 202, EMPTY[hostile])
    _paint(picture, 99, 202, 126, 203, LINE)
    assert bar_fill(picture, (91.0, 197.0, 126.5, 206.0), hostile) is None


def test_a_box_over_the_edge_of_the_picture_is_no_error():
    picture = _arena()
    for box in [(-6, -4, 20, 5), (260, 440, 300, 455), (270, 200, 283, 210)]:
        bar_fill(picture, box, True)


@pytest.mark.parametrize("tower", TOWERS)
@pytest.mark.parametrize("fill", [0.1, 0.55, 1.0])
def test_a_tower_bar_is_read_at_both_sizes(tower, fill):
    picture = _arena()
    box = _tower_bar(picture, tower, fill)
    half = bar_fill(picture, box, tower[0])
    assert half == pytest.approx(fill, abs=0.05)
    assert bar_fill(_double(picture), tuple(2 * v for v in box), tower[0]) == pytest.approx(half)


# --- whose bar it is ---------------------------------------------------------

def _unit(x, y, hostile=1.0):
    return _found(KIND_UNIT, (x - 20, y, x + 20, y + 50), hostile)


def _bar_box(x, y, hostile=1.0):
    return _found(KIND_BAR, (x - 25, y - 9, x + 25, y + 9), hostile)


def test_every_unit_gets_the_bar_above_it():
    units = [_unit(100, 300), _unit(300, 300), _unit(500, 300)]
    bars = [_bar_box(498, 296), _bar_box(103, 290)]
    assert assign_bars(units, bars) == [1, None, 0]


def test_a_bar_of_the_other_player_is_not_taken():
    assert assign_bars([_unit(100, 300, 0.95)], [_bar_box(100, 295, 0.05)]) == [None]
    # an unsure side is no reason to give the bar up
    assert assign_bars([_unit(100, 300, 0.6)], [_bar_box(100, 295, 0.1)]) == [0]


def test_two_units_never_share_a_bar():
    given = assign_bars([_unit(100, 300), _unit(106, 304)], [_bar_box(100, 295)])
    assert sorted(given, key=str) == [0, None]


def test_in_a_stack_everybody_gets_a_bar():
    """The first bar is nearest to the second unit, but only the first unit has
    no other bar to take."""
    units = [_unit(100, 300), _unit(118, 300)]
    bars = [_bar_box(112, 295), _bar_box(135, 295)]
    assert assign_bars(units, bars) == [0, 1]


def test_no_units_or_no_bars():
    assert assign_bars([], [_bar_box(100, 100)]) == []
    assert assign_bars([_unit(100, 100)], []) == [None]


def test_a_side_that_is_not_a_number_gets_no_bar():
    assert assign_bars([_unit(100, 300, float("nan"))], [_bar_box(100, 295)]) == [None]


# --- towers in one picture ---------------------------------------------------

def test_all_towers_are_read_with_and_without_the_unit_finder():
    picture = _arena()
    fills = dict(zip(TOWERS, (0.7, 0.3, 1.0, 0.45, 0.9, 0.2)))
    boxes = {tower: _tower_bar(picture, tower, fill) for tower, fill in fills.items()}
    found = [_found(KIND_TOWER_BAR, box, float(tower[0])) for tower, box in boxes.items()]
    doubled = [_found(f.kind, (2 * f.x0, 2 * f.y0, 2 * f.x1, 2 * f.y1), f.hostile) for f in found]
    for readings in (read_towers(picture, found), read_towers(picture, []),
                     read_towers(_double(picture), doubled)):
        assert set(readings) == set(TOWERS)
        for tower, fill in fills.items():
            assert readings[tower].seen
            assert readings[tower].hp_fraction == pytest.approx(fill, abs=0.05)


def test_left_is_left_and_our_side_is_below():
    for (hostile, kind), place in BAR_PLACES.items():
        x, y = tile_to_frame(*place)        # in a picture of 568 x 896
        assert (y < 448) == hostile
        if kind != "king":
            assert (x < 284) == (kind == "princess_left")


def test_a_place_without_a_bar_is_not_seen():
    readings = read_towers(_arena(), [])
    assert all(r == TowerReading(False, None) for r in readings.values())


@pytest.mark.parametrize("tower", TOWERS)
def test_a_carpet_with_a_little_gold_is_no_tower_bar(tower):
    """The colours of a bar in the right place, but no outline and no number."""
    hostile, kind = tower
    picture = _arena()
    x, y = (round(v / 2) for v in tile_to_frame(*BAR_PLACES[tower]))
    _paint(picture, x - 26, y - 1, x - 22, y + 3, GOLD)
    _paint(picture, x - 20, y - 8, x + 40, y + 8, FULL[hostile])
    assert read_towers(picture, [])[tower] == TowerReading(False, None)


@pytest.mark.parametrize("tower", [t for t in TOWERS if t not in KINGS])
@pytest.mark.parametrize("fill", [0.4, 0.9])
def test_a_princess_tower_flashing_white_is_read(tower, fill):
    picture = _arena()
    _tower_bar(picture, tower, fill, WHITE)
    assert read_towers(picture, [])[tower].hp_fraction == pytest.approx(fill, abs=0.05)


@pytest.mark.parametrize("fill", [0.3, 0.8, 1.0])
def test_our_king_flashing_white_is_not_read_as_empty(fill):
    """The dark gap above its bar looks like an empty one."""
    picture, king = _arena(), (False, "king")
    x0, y0, x1, y1 = box = _tower_bar(picture, king, fill, WHITE)
    _paint(picture, int(x0) + 11, int(y0), int(x1), int(y0) + 1, (10, 8, 5))
    _paint(picture, int(x0) + 11, int(y0) + 1, int(x1), int(y0) + 4, (40, 30, 10))
    assert read_towers(picture, [])[king] == TowerReading(False, None)
    found = [_found(KIND_TOWER_BAR, box, 0.0)]
    assert read_towers(picture, found)[king] == TowerReading(True, None)


def test_a_covered_bar_that_was_found_is_seen_without_a_number():
    x, y = (v / 2 for v in tile_to_frame(*BAR_PLACES[PRINCESS]))
    box = (x - 23, y - 7, x + 23, y + 7)
    assert read_towers(_arena(), [_found(KIND_TOWER_BAR, box, 0.0)])[PRINCESS] == \
        TowerReading(True, None)
    # not by a bar of the other side, and not by one somewhere else
    for other in (_found(KIND_TOWER_BAR, box, 1.0),
                  _found(KIND_TOWER_BAR, (x + 30, y - 7, x + 76, y + 7), 0.0)):
        assert not read_towers(_arena(), [other])[PRINCESS].seen


# --- towers over time --------------------------------------------------------

def _readings(**health):
    """All princess bars full and no king bar, except as told by `ours_left=...`;
    None hides a bar."""
    names = {f"{'theirs' if h else 'ours'}_{k.split('_')[-1]}": (h, k) for h, k in TOWERS}
    out = {t: TowerReading(t not in KINGS, None if t in KINGS else 1.0) for t in TOWERS}
    for name, value in health.items():
        out[names[name]] = TowerReading(value is not None, value)
    return out


def _run(tracker, seconds, start=0.0, step=0.2, **health):
    """Feed the same picture for a while; returns (last answer, time after it)."""
    now = start
    while now < start + seconds - 1e-9:
        towers = tracker.update(_readings(**health), now)
        now += step
    return towers, now


def test_a_match_starts_with_six_full_towers():
    towers, _ = _run(TowerTracker(), 0.2)
    assert towers == {t: (True, 1.0) for t in TOWERS}


def test_health_follows_the_bar_down():
    tracker = TowerTracker()
    _, now = _run(tracker, 3.0)
    towers, _ = _run(tracker, 3.0, now, ours_left=0.4)
    assert towers[PRINCESS] == (True, pytest.approx(0.4))


def test_a_bar_hidden_for_a_moment_changes_nothing():
    tracker = TowerTracker()
    _, now = _run(tracker, 1.0, ours_left=0.6)
    towers, now = _run(tracker, FALLEN - 1.0, now, ours_left=None)
    assert towers[PRINCESS] == (True, pytest.approx(0.6))
    towers, _ = _run(tracker, 0.4, now, ours_left=0.6)
    assert towers[PRINCESS] == (True, pytest.approx(0.6))


def test_a_princess_tower_without_its_bar_has_fallen():
    tracker = TowerTracker()
    _, now = _run(tracker, 1.0, ours_left=0.1)
    towers, _ = _run(tracker, FALLEN + 1.0, now, ours_left=None)
    assert towers[PRINCESS] == (False, 0.0)
    assert all(standing for t, (standing, _) in towers.items() if t != PRINCESS)


def test_a_king_without_a_bar_stands_at_full_health():
    towers, _ = _run(TowerTracker(), 60.0, step=1.0)
    assert all(towers[t] == (True, 1.0) for t in KINGS)
    tracker = TowerTracker()
    _, now = _run(tracker, 1.0, theirs_king=0.5)
    towers, _ = _run(tracker, 60.0, now, step=1.0)
    assert towers[True, "king"] == (True, pytest.approx(0.5))


def test_a_tower_taken_for_fallen_stands_again_when_its_bar_is_back():
    tracker = TowerTracker()
    _, now = _run(tracker, FALLEN + 2.0, ours_left=None)
    towers, now = _run(tracker, 0.2, now, ours_left=0.8)
    assert not towers[PRINCESS][0]                      # one picture is not enough
    _, now = _run(tracker, 0.2, now, ours_left=None)
    towers, now = _run(tracker, 0.2, now, ours_left=0.8)
    assert not towers[PRINCESS][0]                      # nor are two that are apart
    towers, _ = _run(tracker, 0.2, now, ours_left=0.8)
    assert towers[PRINCESS] == (True, pytest.approx(0.8))


def test_a_tower_falls_sooner_when_its_king_is_awake():
    tracker = TowerTracker()
    _, now = _run(tracker, 1.0, ours_left=0.1)
    towers, now = _run(tracker, FALLEN_KING_AWAKE - 1.0, now, ours_left=None, ours_king=1.0)
    assert towers[PRINCESS][0]
    towers, _ = _run(tracker, 1.6, now, ours_left=None, ours_king=1.0)
    assert towers[PRINCESS] == (False, 0.0)
    # the other side's king says nothing about our towers
    tracker = TowerTracker()
    towers, _ = _run(tracker, FALLEN_KING_AWAKE + 1.0, ours_left=None, theirs_king=1.0)
    assert towers[PRINCESS][0]


def test_a_bar_that_cannot_be_read_does_not_bring_a_tower_back():
    """It keeps a standing tower from being called fallen, no more than that."""
    unreadable = {**_readings(), PRINCESS: TowerReading(True, None)}
    tracker = TowerTracker()
    for i in range(100):
        towers = tracker.update(unreadable, i * 0.2)
    assert towers[PRINCESS] == (True, 1.0)
    _, now = _run(tracker, FALLEN + 1.0, 20.0, ours_left=None)
    for i in range(100):
        towers = tracker.update(unreadable, now + i * 0.2)
    assert towers[PRINCESS] == (False, 0.0)


@pytest.mark.parametrize("wrong", [0.0, 0.3])
def test_misread_health_does_not_stay(wrong):
    tracker = TowerTracker()
    _, now = _run(tracker, 3.0, ours_left=0.8)
    towers, now = _run(tracker, 1.6, now, ours_left=wrong)
    assert towers[PRINCESS] == (True, pytest.approx(0.8))
    towers, now = _run(tracker, 2.0, now, ours_left=wrong)      # wrong for longer
    assert towers[PRINCESS][1] < 0.5
    towers, _ = _run(tracker, 4.0, now, ours_left=0.8)
    assert towers[PRINCESS] == (True, pytest.approx(0.8))


@pytest.mark.parametrize("wrong", [0.0, 0.3])
@pytest.mark.parametrize("before", [None, 0.8])
def test_a_king_misread_once_keeps_its_health(before, wrong):
    """Its bar may not be seen again, so nothing would ever correct it."""
    tracker = TowerTracker()
    _, now = _run(tracker, 3.0, ours_king=before)
    towers, now = _run(tracker, 0.2, now, ours_king=wrong)
    assert towers[False, "king"] == (True, pytest.approx(before or 1.0))
    towers, _ = _run(tracker, 60.0, now)
    assert towers[False, "king"] == (True, pytest.approx(before or 1.0))


def test_small_wobbles_never_raise_the_health():
    tracker, rng, last = TowerTracker(), np.random.default_rng(1), 1.0
    for i in range(200):
        towers = tracker.update(_readings(ours_left=0.6 + rng.uniform(-0.015, 0.015)), i * 0.2)
        assert towers[PRINCESS][1] <= last
        last = towers[PRINCESS][1]
    assert last == pytest.approx(0.6, abs=0.02)


def test_starting_in_the_middle_of_a_match():
    tracker = TowerTracker()
    towers, now = _run(tracker, 0.4, ours_left=0.3, ours_right=None, theirs_king=0.7)
    assert towers[PRINCESS] == (True, pytest.approx(0.3))
    assert towers[True, "king"] == (True, pytest.approx(0.7))
    towers, _ = _run(tracker, FALLEN + 1.0, now, ours_left=0.3, ours_right=None)
    assert towers[False, "princess_right"] == (False, 0.0)


def test_pictures_without_any_tower_bar_say_nothing():
    """The menu between two matches, or a covered window."""
    tracker = TowerTracker()
    _, now = _run(tracker, 1.0, ours_left=0.6)
    nothing = {t: TowerReading(False, None) for t in TOWERS}
    _, now = _run(tracker, 1.0, now, ours_left=None)
    for i in range(100):
        towers = tracker.update(nothing, now + i)
    assert towers[PRINCESS] == (True, pytest.approx(0.6))
    # nor does the time that passed until the next one
    towers, _ = _run(tracker, 1.0, now + 100, ours_left=None)
    assert towers[PRINCESS][0]


def test_reset_starts_a_new_match():
    tracker = TowerTracker()
    _run(tracker, FALLEN + 2.0, ours_left=None, theirs_king=0.2)
    tracker.reset()
    towers, _ = _run(tracker, 0.2)
    assert towers == {t: (True, 1.0) for t in TOWERS}
