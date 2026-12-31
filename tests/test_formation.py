"""How the units of one card stand when they are placed."""
from math import hypot

import pytest

from src.simulator import mechanics
from src.simulator.constants import Side
from src.simulator.spell_effects import apply_clone
from tests.conftest import make_engine, spawn_unit

BOTH_SIDES = pytest.mark.parametrize("side", list(Side), ids=["bottom", "top"])


def stand(engine, name, side, x=9.0, y=8.0):
    """(steps to the right, steps ahead) of the card's units, played at (x, y)."""
    if side == Side.TOP:
        y = engine.arena.height - y
    ahead = 1 if side == Side.BOTTOM else -1
    engine.players[side].hand[0] = engine.cards[name]
    engine.players[side].elixir = 10.0
    engine.play_card(side, 0, x, y)
    return [(u.stats.name, u.x - x, ahead * (u.y - y)) for u in engine.units]


@BOTH_SIDES
@pytest.mark.parametrize("name, places", [
    ("archers", [(-0.5, 0.0), (0.5, 0.0)]),
    ("elite_barbarians", [(-0.7, 0.0), (0.7, 0.0)]),
    ("minions", [(-0.5, -0.29), (0.0, 0.58), (0.5, -0.29)]),
    ("goblins", [(-0.76, -0.76), (-0.76, 0.76), (0.76, -0.76), (0.76, 0.76)]),
    ("royal_hogs", [(-1.75, 0.0), (-0.58, 0.0), (0.58, 0.0), (1.75, 0.0)]),
    ("royal_recruits", [(-7.0, -0.25), (-4.2, 0.25), (-1.4, -0.25),
                        (1.4, 0.25), (4.2, -0.25), (7.0, 0.25)]),
])
def test_the_units_of_a_card_stand_apart(cards, arena, side, name, places):
    came = sorted((round(dx, 2), round(dy, 2))
                  for _, dx, dy in stand(make_engine(cards, arena), name, side))
    assert len(came) == len(places)
    for place, expected in zip(came, places):
        assert place == pytest.approx(expected, abs=0.011)


@BOTH_SIDES
def test_a_goblin_gang_stands_in_one_ring(cards, arena, side):
    came = stand(make_engine(cards, arena), "goblin_gang", side)
    assert [name for name, _, _ in came] == ["goblin_gang"] * 3 + ["spear_goblins"] * 3
    assert [hypot(dx, dy) for _, dx, dy in came] == pytest.approx([1.154] * 6)
    ahead = [dy for _, _, dy in came]
    assert min(ahead[:3]) > 0.5 and max(ahead[3:]) < -0.5


def test_of_seven_one_stands_in_the_middle():
    """Such as a Skeleton Barrel lets fall."""
    away = sorted(hypot(dx, dy) for dx, dy in mechanics.ring(7, 0.5, Side.BOTTOM))
    assert away == pytest.approx([0.0] + [1.388] * 6, abs=0.001)


def test_a_skeleton_army_fills_its_ring(cards, arena):
    away = [hypot(dx, dy) for _, dx, dy in stand(make_engine(cards, arena), "skeleton_army",
                                                 Side.BOTTOM)]
    assert max(away) == pytest.approx(2.76, abs=0.01)
    assert len({round(d, 2) for d in away}) == 7, "on seven circles"


@BOTH_SIDES
def test_royal_hogs_in_the_middle_split_over_both_lanes(cards, arena, side):
    engine = make_engine(cards, arena)
    stand(engine, "royal_hogs", side, y=13.0)
    hogs = list(engine.units)
    for _ in range(50):
        engine.tick()
    assert sorted(h.x < arena.width / 2 for h in hogs) == [False, False, True, True]


@BOTH_SIDES
@pytest.mark.parametrize("y", [14.5, 14.95, 17.5])
def test_all_units_of_a_card_stay_on_its_bank(cards, arena, side, y):
    """17.5 is in the pocket that a fallen tower leaves."""
    engine = make_engine(cards, arena)
    for tower in engine.towers_of(side.other):
        tower.hp = 0.0 if tower.kind == "princess_left" else tower.hp
    came = stand(engine, "skeleton_army", side, x=3.5, y=y)
    if y < arena.river_y_min:
        assert all(y + dy < arena.river_y_min for _, _, dy in came)
    else:
        assert all(y + dy > arena.river_y_max for _, _, dy in came)


@pytest.mark.parametrize("x", [0.5, 9.5, 17.5])
def test_a_line_is_moved_until_it_fits_on_the_board(cards, arena, x):
    engine = make_engine(cards, arena)
    stand(engine, "royal_recruits", Side.BOTTOM, x=x)
    across = [u.x for u in engine.units]
    assert across[-1] - across[0] == pytest.approx(14.0, abs=0.011)
    assert all(0.0 <= a < arena.width for a in across)


@BOTH_SIDES
@pytest.mark.parametrize("name", ["goblin_gang", "royal_hogs", "royal_recruits"])
def test_a_clone_is_one_more_right_where_the_first_stands(cards, arena, side, name):
    """Not the whole card once more, nor moved until all of it would fit."""
    engine = make_engine(cards, arena)
    first = spawn_unit(engine, cards[name], side, 1.0, 10.0)
    apply_clone(engine.cast(side, cards["clone"], 1.0, 10.0), engine, [first])
    assert [(u.x, u.y) for u in engine.units] == [(1.0, 10.0)] * 2
