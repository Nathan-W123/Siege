"""Whom one hit reaches, and what it does there besides its damage.

The numbers are those of the public card table (RoyaleAPI's cr-api-data); each
test is about the play that depends on them.
"""
from __future__ import annotations

import pytest

from src.simulator.constants import Side
from tests.conftest import dummy_stats, make_engine, spawn_unit

BOTH_SIDES = pytest.mark.parametrize("side", [Side.BOTTOM, Side.TOP], ids=["bottom", "top"])


def quiet(cards, arena):
    """A match without princess towers; the kings sleep, so nobody shoots by himself."""
    engine = make_engine(cards, arena)
    engine.towers = [t for t in engine.towers if t.is_king]
    return engine


def bag(engine, side, x, y, **stats):
    """A troop that only stands there; `lost` says what it has taken."""
    return spawn_unit(engine, dummy_stats(**stats), side.other, x, y)


def lost(body):
    return body.stats.hp - body.hp


def spot(engine, side, x, y):
    """(x, y) as `side` sees it: it attacks upward from y = 0."""
    return (x, y) if side == Side.BOTTOM else engine.mirror(x, y)


def strike(engine, attacker, seconds=6.0):
    """Let the match run until `attacker` has hit once."""
    attacker.cooldown = 0.0
    for _ in range(int(seconds / engine.arena.dt)):
        engine.tick()
        if attacker.cooldown > 0:
            return
    raise AssertionError(f"{attacker.stats.name} did not hit within {seconds} s")


# ------------------------------------------------------------------- towers


def test_a_tower_takes_a_quarter_of_the_miners_hits(cards, arena):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    miner = spawn_unit(engine, cards["miner"], Side.BOTTOM, tower.x, tower.y - 2.0)
    strike(engine, miner)
    assert lost(tower) == pytest.approx(cards["miner"].damage / 4)

    engine = quiet(cards, arena)
    victim = bag(engine, Side.BOTTOM, 9.0, 11.0)
    strike(engine, spawn_unit(engine, cards["miner"], Side.BOTTOM, 9.0, 10.0))
    assert lost(victim) == pytest.approx(cards["miner"].damage)


# ------------------------------------------------------------------- splash


@BOTH_SIDES
def test_splash_reaches_the_tower_beside_a_troop_and_the_troop_beside_a_tower(cards, arena, side):
    for aim_at_tower in (True, False):
        engine = make_engine(cards, arena)
        tower = next(t for t in engine.towers if t.side == side.other and t.kind == "princess_left")
        front = -1.0 if side == Side.BOTTOM else 1.0
        defender = bag(engine, side, tower.x + 1.0, tower.y + front)
        wizard = spawn_unit(engine, cards["wizard"], side, tower.x, tower.y + 5 * front)
        wizard.target_id = tower.id if aim_at_tower else defender.id
        strike(engine, wizard)
        assert lost(tower) == cards["wizard"].damage
        assert lost(defender) == cards["wizard"].damage


def test_splash_counts_from_edge_to_edge_and_spares_its_own_side(cards, arena):
    engine = quiet(cards, arena)
    wizard = spawn_unit(engine, cards["wizard"], Side.BOTTOM, 9.0, 8.0)
    aim = bag(engine, Side.BOTTOM, 9.0, 12.0)
    radius = cards["wizard"].splash_radius + aim.radius
    touched = bag(engine, Side.BOTTOM, 9.0 + radius - 0.01, 12.0)
    beyond = bag(engine, Side.BOTTOM, 9.0 - radius - 0.01, 12.0)
    friend = bag(engine, Side.TOP, 9.0, 13.0)
    strike(engine, wizard)
    assert [lost(b) for b in (aim, touched, beyond, friend)] == [133.0, 133.0, 0.0, 0.0]


def test_the_blast_of_wall_breakers_takes_the_troops_beside_the_building(cards, arena):
    engine = quiet(cards, arena)
    cannon = spawn_unit(engine, cards["cannon"], Side.TOP, 9.0, 12.0)
    beside = bag(engine, Side.BOTTOM, 10.2, 12.0)
    above = bag(engine, Side.BOTTOM, 8.0, 12.0, flying=True)
    strike(engine, spawn_unit(engine, cards["wall_breakers"], Side.BOTTOM, 9.0, 10.8))
    assert lost(cannon) == lost(beside) == lost(above) == cards["wall_breakers"].damage
