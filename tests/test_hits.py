"""Whom one hit reaches, and what it does there besides its damage.

The numbers are those of the public card table (RoyaleAPI's cr-api-data); each
test is about the play that depends on them.
"""
from __future__ import annotations

import dataclasses

import pytest

from src.simulator import mechanics, targeting
from src.simulator.cards import load_cards
from src.simulator.constants import CardType, Side
from src.simulator.targeting import dist
from tests.conftest import dummy_stats, force_hand, make_engine, scaled_tables, spawn_unit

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


def play(engine, cards, side, name, x, y):
    """Play a card at (x, y) as `side` sees it, and return the unit."""
    player = engine.players[side]
    force_hand(player, cards, [name, "knight", "archers", "goblins"])
    player.elixir = 10.0
    engine.play_card(side, 0, *spot(engine, side, x, y))
    return engine.units[-1]


def run(engine, seconds):
    for _ in range(round(seconds / engine.arena.dt)):
        engine.tick()


def until(engine, done, seconds):
    """Let the match run until `done()`, and say how long that took."""
    start = engine.time
    while not done():
        assert engine.time - start < seconds, f"nothing within {seconds} s"
        engine.tick()
    return engine.time - start


def ready(engine, attacker):
    """It has its target already and has loaded for it: it hits as soon as it can."""
    enemy = attacker.side.other
    attacker.target_id = attacker.target_id or targeting.unit_acquire(
        attacker, engine.units_of(enemy), engine.towers_of(enemy))
    attacker.cooldown = 0.0


def strike(engine, attacker, seconds=6.0):
    """Let the match run until `attacker` has hit once."""
    ready(engine, attacker)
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
    damage = cards["wizard"].damage
    assert [lost(b) for b in (aim, touched, beyond, friend)] == [damage, damage, 0.0, 0.0]


def test_the_blast_of_wall_breakers_takes_the_troops_beside_the_building(cards, arena):
    engine = quiet(cards, arena)
    cannon = spawn_unit(engine, cards["cannon"], Side.TOP, 9.0, 12.0)
    beside = bag(engine, Side.BOTTOM, 10.2, 12.0)
    above = bag(engine, Side.BOTTOM, 8.0, 12.0, flying=True)
    strike(engine, spawn_unit(engine, cards["wall_breakers"], Side.BOTTOM, 9.0, 10.8))
    assert lost(cannon) == lost(beside) == lost(above) == cards["wall_breakers"].damage


# ---------------------------------------------------------- several targets


@BOTH_SIDES
def test_the_electro_wizard_hits_two_at_once_and_stuns_both(cards, arena, side):
    engine = quiet(cards, arena)
    wizard = spawn_unit(engine, cards["electro_wizard"], side, *spot(engine, side, 9.0, 8.0))
    first, second, third = (bag(engine, side, *spot(engine, side, 9.0 + dx, 11.0))
                            for dx in (0.0, 1.5, -2.5))
    strike(engine, wizard)
    beam = cards["electro_wizard"].damage
    assert [lost(b) for b in (first, second, third)] == [beam, beam, 0.0]
    assert first.frozen_until == second.frozen_until > engine.time
    assert third.frozen_until == 0.0


def test_a_lone_target_takes_both_beams(cards, arena):
    engine = quiet(cards, arena)
    alone = bag(engine, Side.BOTTOM, 9.0, 11.0)
    bag(engine, Side.BOTTOM, 9.0, 14.5)         # half a tile beyond his reach
    strike(engine, spawn_unit(engine, cards["electro_wizard"], Side.BOTTOM, 9.0, 8.0))
    assert lost(alone) == 2 * cards["electro_wizard"].damage


# ----------------------------------------------------------------- landing


@pytest.mark.parametrize("name, radius, air, tower_share, delay, push", [
    ("electro_wizard", 2.5, True, 0.0, 0.0, 0.0),
    ("ice_wizard", 3.0, True, 0.0, 0.0, 0.0),
    ("mega_knight", 2.2, False, 1.0, 0.3, 1.0),
    ("goblin_drill", 2.0, False, 0.3, 0.0, 1.0),
])
def test_what_a_card_does_where_it_lands(cards, arena, name, radius, air, tower_share, delay,
                                         push):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.BOTTOM and t.kind == "princess_left")
    tower.side = Side.TOP                       # so that a hostile one stands in our half
    engine.towers = [t for t in engine.towers if t.is_king or t is tower]
    x, y = tower.x, tower.y - 2.5
    reach = radius + 0.5
    near = bag(engine, Side.BOTTOM, x + reach - 0.01, y)
    far = bag(engine, Side.BOTTOM, x - reach - 0.01, y)
    flyer = bag(engine, Side.BOTTOM, x, y, flying=True)
    play(engine, cards, Side.BOTTOM, name, x, y)
    took = until(engine, lambda: lost(near), 6.0)
    # A Goblin Drill may first have to dig its way there.
    assert name == "goblin_drill" or took == pytest.approx(delay + arena.dt)
    damage = cards[name].land_damage
    assert [lost(near), lost(far), lost(flyer)] == [damage, 0.0, damage if air else 0.0]
    assert [b.x - x for b in (near, far, flyer)] == pytest.approx(
        [reach - 0.01 + push, -reach - 0.01, 0.0])
    assert lost(tower) == pytest.approx(damage * tower_share)
    run(engine, 0.5)
    assert lost(near) == damage, "once, and long before the card itself can act"


def test_the_electro_wizard_clears_a_swarm_where_he_is_put(cards, arena):
    """His landing is what he is played for against a Skeleton Army at the tower."""
    engine = quiet(cards, arena)
    for dx in (-1.0, 0.0, 1.0):
        spawn_unit(engine, cards["skeletons"], Side.TOP, 9.0 + dx, 9.0)
    giant = spawn_unit(engine, cards["giant"], Side.TOP, 9.0, 10.0)
    wizard = play(engine, cards, Side.BOTTOM, "electro_wizard", 9.0, 8.0)
    engine.tick()
    assert engine.units == [giant, wizard]
    assert giant.frozen_until == pytest.approx(cards["electro_wizard"].land_stun)


# ------------------------------------------------------------ striking back


def electric(engine, side, x, y, hp=1e6):
    """An Electro Giant of level 1 who stands still, and hostile to `side`."""
    giant = load_cards()["electro_giant"]
    return bag(engine, side, *spot(engine, side, x, y), hp=hp, **{
        f: getattr(giant, f) for f in ("reflect_damage", "reflect_tower_damage",
                                       "reflect_radius", "reflect_stun")})


@BOTH_SIDES
@pytest.mark.parametrize("name, gap, pays", [
    ("knight", 1.0, True), ("musketeer", 1.99, True), ("musketeer", 2.01, False),
    ("hunter", 1.0, True), ("cannon", 1.0, True), ("electro_wizard", 1.0, True)])
def test_who_hits_an_electro_giant_from_near_pays_for_it(cards, arena, side, name, gap, pays):
    """Once for each attack, however many shots it has."""
    engine = quiet(cards, arena)
    giant = electric(engine, side, 9.0, 11.0)
    attacker = spawn_unit(engine, cards[name], side, *spot(
        engine, side, 9.0, 11.0 - giant.radius - cards[name].radius - gap))
    strike(engine, attacker)
    assert lost(giant) > 0
    assert lost(attacker) == (cards["electro_giant"].reflect_damage if pays else 0.0)
    assert engine._is_frozen(attacker) == pays
    if pays:
        assert attacker.frozen_until == pytest.approx(engine.time - arena.dt + 0.5)
        assert attacker.target_id is None


def test_the_ram_riders_bola_is_paid_for_too(cards, arena):
    engine = quiet(cards, arena)
    electric(engine, Side.BOTTOM, 9.0, 11.0)
    ram = spawn_unit(engine, cards["ram_rider"], Side.BOTTOM, 9.0, 8.8)
    until(engine, lambda: lost(ram) > 0, 1.0)
    assert lost(ram) == cards["electro_giant"].reflect_damage and engine._is_frozen(ram)


def test_a_tower_pays_less():
    cards, arena = scaled_tables(11)
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    spawn_unit(engine, cards["electro_giant"], Side.BOTTOM, tower.x, tower.y - 2.6)
    until(engine, lambda: tower.hp < tower.stats.hp, 3.0)
    assert (lost(tower), cards["electro_giant"].reflect_damage) == (128.0, 192.0)
    assert engine._is_frozen(tower)


def test_the_last_hit_on_an_electro_giant_is_paid_for_too(cards, arena):
    engine = quiet(cards, arena)
    giant = electric(engine, Side.BOTTOM, 9.0, 11.0, hp=1.0)
    knight = spawn_unit(engine, cards["knight"], Side.BOTTOM, 9.0, 10.0)
    strike(engine, knight)
    assert giant not in engine.units and lost(knight) > 0


def test_what_an_electro_giant_does_not_strike_back_at(cards, arena):
    """A blast and a landing beside him, a dash, and anything while he is stunned."""
    engine = quiet(cards, arena)
    giant = electric(engine, Side.BOTTOM, 9.0, 11.0)
    spawn_unit(engine, cards["golemite"], Side.BOTTOM, 9.0, 10.0).hp = 0.0
    engine.tick()
    wizard = play(engine, cards, Side.BOTTOM, "electro_wizard", 9.0, 9.9)
    engine.tick()
    assert lost(giant) == cards["golemite"].death_damage + cards["electro_wizard"].land_damage
    assert lost(wizard) == 0.0 and engine._is_frozen(giant)
    wizard.hp = 0.0
    knight = spawn_unit(engine, cards["knight"], Side.BOTTOM, 9.0, 10.0)
    ready(engine, knight)
    engine.tick()
    assert knight.cooldown > 0 and lost(knight) == 0.0, "he is stunned"
    knight.hp = 0.0
    bandit = spawn_unit(engine, cards["bandit"], Side.BOTTOM, 9.0, 5.9)
    until(engine, lambda: bandit.dashing, 2.0)
    before = lost(giant)
    until(engine, lambda: lost(giant) > before, 1.0)
    assert lost(bandit) == 0.0 and not engine._is_frozen(bandit)


# ----------------------------------------------------------------- healing


def patient(engine, side, x, y, missing=300.0, **stats):
    """A hurt troop of `side`; `lost` says what it still lacks."""
    return spawn_unit(engine, dummy_stats(hp=1000.0, **stats), side, *spot(engine, side, x, y),
                      hp=1000.0 - missing)


@BOTH_SIDES
def test_a_battle_healer_heals_all_around_her_with_each_hit(cards, arena, side):
    """Not beyond their full health, no building and no enemy."""
    engine = quiet(cards, arena)
    foe = bag(engine, side, *spot(engine, side, 9.0, 11.0))
    healer = spawn_unit(engine, cards["battle_healer"], side, *spot(engine, side, 9.0, 9.0),
                        hp=400.0)
    near, far = (patient(engine, side, x, 9.0) for x in (13.49, 4.49))
    flyer = patient(engine, side, 9.0, 6.0, flying=True)
    scratched = patient(engine, side, 9.0, 7.0, missing=10.0)
    building = patient(engine, side, 7.0, 7.0, type=CardType.BUILDING, lifetime=1e9)
    strike(engine, healer)
    engine.tick()
    amount = cards["battle_healer"].heal_hit
    assert healer.hp == 400.0 + amount and lost(foe) == cards["battle_healer"].damage
    assert [lost(u) for u in (near, far, flyer, scratched, building)] == pytest.approx(
        [300.0 - amount, 300.0, 300.0 - amount, 0.0, 300.0])


@BOTH_SIDES
def test_a_heal_spirit_heals_where_it_lands(cards, arena, side):
    engine = quiet(cards, arena)
    foe = bag(engine, side, *spot(engine, side, 9.0, 11.0))
    spirit = spawn_unit(engine, cards["heal_spirit"], side, *spot(engine, side, 9.0, 8.5))
    near, far, behind = (patient(engine, side, *at)
                         for at in ((11.99, 11.0), (5.99, 11.0), (9.0, 7.5)))
    strike(engine, spirit)
    engine.tick()
    assert spirit not in engine.units and lost(foe) == cards["heal_spirit"].damage
    assert [lost(u) for u in (near, far, behind)] == [
        300.0 - cards["heal_spirit"].heal_hit, 300.0, 300.0]


@BOTH_SIDES
def test_a_battle_healer_heals_where_she_lands(cards, arena, side):
    engine = quiet(cards, arena)
    foe = bag(engine, side, *spot(engine, side, 9.0, 10.0))
    near, far = (patient(engine, side, x, 8.0) for x in (11.99, 5.99))
    play(engine, cards, side, "battle_healer", 9.0, 8.0)
    run(engine, 0.5)
    assert [lost(u) for u in (near, far, foe)] == [
        300.0 - cards["battle_healer"].land_heal, 300.0, 0.0]


def test_a_battle_healer_at_rest_heals_herself(cards, arena):
    engine, stats = quiet(cards, arena), cards["battle_healer"]
    healer = spawn_unit(engine, stats, Side.BOTTOM, 9.0, 5.0, hp=400.0)
    run(engine, 1.0)
    rested = 400.0 + stats.heal_self
    assert healer.hp == pytest.approx(rested)
    foe = bag(engine, Side.BOTTOM, 9.0, healer.y + 2.0)
    until(engine, lambda: lost(foe) > 0, 3.0)
    engine.tick()
    foe.hp, before = 0.0, healer.hp
    assert before == pytest.approx(rested + stats.heal_hit), "not while she fights"
    assert until(engine, lambda: healer.hp > before, 6.0) == pytest.approx(5.0)
    healer.hp = healer.stats.hp - 1.0
    run(engine, 1.0)
    assert lost(healer) == 0.0


def test_two_battle_healers_gain_the_same(cards, arena):
    """Both strike in the same tick. The first in line must not heal before she is hurt."""
    engine = quiet(cards, arena)
    both = [spawn_unit(engine, cards["battle_healer"], side, 9.0, y)
            for side, y in ((Side.BOTTOM, 9.0), (Side.TOP, 11.0))]
    run(engine, 5.0)
    assert both[0].hp == both[1].hp < both[0].stats.hp


def test_how_much_is_healed():
    """At level 11, where most players know the cards."""
    eleven, _ = scaled_tables(11)
    healer, spirit = eleven["battle_healer"], eleven["heal_spirit"]
    assert (healer.heal_hit, healer.heal_self, healer.land_heal) == (101.0, 33.0, 201.0)
    assert spirit.heal_hit == 400.0


def test_nobody_heals_a_clone(cards, arena):
    engine = quiet(cards, arena)
    clone, = engine.spawn_units(cards["knight"], Side.BOTTOM, 9.0, 8.0, 1, hp_override=1.0)
    mechanics.heal(engine, Side.BOTTOM, 9.0, 8.0, 2.0, 100.0)
    assert clone.hp == 1.0


# ------------------------------------------------------------------ stages


def beam(engine, attacker, victim, seconds):
    """(seconds since the first hit, damage) of every hit of `attacker` on `victim`."""
    hits, before = [], victim.hp
    first = None
    for _ in range(round(seconds / engine.arena.dt)):
        engine.tick()
        if victim.hp < before:
            first = engine.time if first is None else first
            hits.append((round(engine.time - first, 1), before - victim.hp))
            before = victim.hp
    return hits


@pytest.mark.parametrize("name, stages, each", [
    ("inferno_tower", (1, 3.75, 20), 2.0),
    ("inferno_dragon", (1, 100 / 30, 350 / 30), 2.0),
    ("mighty_miner", (1, 5, 10), 2.25),
])
def test_a_beam_grows_in_three_stages(cards, arena, name, stages, each):
    engine = quiet(cards, arena)
    victim = bag(engine, Side.BOTTOM, 9.0, 11.0)
    attacker = spawn_unit(engine, cards[name], Side.BOTTOM, 9.0, 9.5)
    attacker.cooldown = 0.0
    hits = beam(engine, attacker, victim, 7.0)
    assert len(hits) > 14, "a hit every 0.4 s"
    for when, damage in hits:
        stage = stages[min(int(when / each + 1e-6), 2)]
        assert damage == pytest.approx(stage * cards[name].damage, rel=1e-3)


def test_the_beam_starts_again_with_a_new_target_a_stun_and_on_the_way(cards, arena):
    engine = quiet(cards, arena)
    dragon = spawn_unit(engine, cards["inferno_dragon"], Side.BOTTOM, 9.0, 4.0)
    first = bag(engine, Side.BOTTOM, 9.0, 13.5)     # 5 tiles to walk until he reaches it
    until(engine, lambda: lost(first), 8.0)
    assert dragon.ramp_time <= dragon.stats.hit_speed
    run(engine, 5.0)
    assert mechanics.ramp_multiplier(dragon) == pytest.approx(350 / 30, abs=0.001)

    second = bag(engine, Side.BOTTOM, 8.0, 12.0)
    first.hp = 0.0
    assert beam(engine, dragon, second, 2.0)[0][1] == cards["inferno_dragon"].damage
    run(engine, 5.0)
    mechanics.stun(dragon, engine.time + 0.5)
    assert beam(engine, dragon, second, 2.5)[0][1] == cards["inferno_dragon"].damage


def test_a_beam_does_not_grow_while_it_loads_and_grows_slower_under_a_slow(cards, arena):
    engine = quiet(cards, arena)
    victim = bag(engine, Side.BOTTOM, 9.0, 11.0)
    dragon = spawn_unit(engine, cards["inferno_dragon"], Side.BOTTOM, 9.0, 9.5)
    loaded = until(engine, lambda: lost(victim), 3.0)
    assert loaded == pytest.approx(dragon.stats.load_time, abs=0.11) and dragon.ramp_time == 0.0
    run(engine, 1.0)
    assert dragon.ramp_time == pytest.approx(1.0)
    mechanics.slow(dragon, engine.time, 2.0, 0.35, 0.35)
    run(engine, 1.0)
    assert dragon.ramp_time == pytest.approx(1.65)


def test_an_inferno_tower_melts_a_golem_in_seven_seconds(cards, arena):
    engine = quiet(cards, arena)
    golem = spawn_unit(engine, cards["golem"], Side.TOP, 9.0, 12.0)
    tower = spawn_unit(engine, cards["inferno_tower"], Side.BOTTOM, 9.0, 9.0)
    tower.cooldown = 0.0
    while golem in engine.units:
        assert engine.time < 8.0
        engine.tick()
    assert engine.time > 5.0


# ------------------------------------------------------------------- slows


def paces(engine, body):
    return mechanics.walk_pace(body, engine.time), mechanics.hit_pace(body, engine.time)


def test_the_ice_wizard_slows_all_that_he_hits(cards, arena):
    """35% off for 2.5 s, in his whole splash and on a tower as well."""
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    defender = bag(engine, Side.BOTTOM, tower.x, tower.y - 1.5)
    beyond = bag(engine, Side.BOTTOM, tower.x + 3.0, tower.y - 1.5)
    strike(engine, spawn_unit(engine, cards["ice_wizard"], Side.BOTTOM, tower.x, tower.y - 6.0))
    hit_at = engine.time - arena.dt
    assert paces(engine, defender) == paces(engine, tower) == (0.65, 0.65)
    assert paces(engine, beyond) == (1.0, 1.0)
    assert defender.slowed_until == pytest.approx(hit_at + 2.5)


def test_a_giant_under_the_ice_wizards_fire_needs_half_as_long_again(cards, arena):
    def way(name):
        engine = quiet(cards, arena)
        giant = spawn_unit(engine, cards["giant"], Side.TOP, 9.0, 14.0)
        shooter = spawn_unit(engine, cards[name], Side.BOTTOM, 9.0, 8.0)
        strike(engine, shooter)
        start = giant.y
        run(engine, 4.0)
        return start - giant.y

    assert way("ice_wizard") == pytest.approx(0.65 * way("musketeer"), rel=0.05)


def test_the_ice_wizard_slows_for_a_second_where_he_lands(cards, arena):
    engine = quiet(cards, arena)
    knight = spawn_unit(engine, cards["knight"], Side.TOP, 9.0, 10.0)
    play(engine, cards, Side.BOTTOM, "ice_wizard", 9.0, 8.0)
    engine.tick()
    assert paces(engine, knight) == (0.65, 0.65)
    assert knight.slowed_until == pytest.approx(1.0)


def test_the_end_of_an_ice_golem_slows_those_around_it(cards, arena):
    engine = quiet(cards, arena)
    golem = spawn_unit(engine, cards["ice_golem"], Side.BOTTOM, 9.0, 10.0)
    near = bag(engine, Side.BOTTOM, 11.49, 10.0)
    flyer = bag(engine, Side.BOTTOM, 9.0, 12.0, flying=True)
    far = bag(engine, Side.BOTTOM, 6.49, 10.0)
    golem.hp = 0.0
    engine.tick()
    assert paces(engine, near) == paces(engine, flyer) == (0.65, 0.65)
    assert near.slowed_until == pytest.approx(1.5)
    assert paces(engine, far) == (1.0, 1.0)

    king = next(t for t in engine.towers if t.side == Side.TOP)
    spawn_unit(engine, cards["ice_golem"], Side.BOTTOM, king.x, king.y - 2.9).hp = 0.0
    engine.tick()
    assert paces(engine, king)[1] == 0.65


def test_a_shorter_slow_does_not_end_a_longer_one(cards, arena):
    victim = bag(quiet(cards, arena), Side.BOTTOM, 9.0, 10.0)
    mechanics.slow(victim, 0.0, 2.5, 0.35, 0.35)
    mechanics.slow(victim, 0.5, 1.0, 0.35, 0.35)
    assert victim.slowed_until == 2.5


# ------------------------------------------------------------------- lanes


@pytest.mark.parametrize("distance, pellets", [
    (1.0, 10), (2.4, 10), (2.6, 7), (3.5, 5), (4.1, 3), (5.0, 3),
])
def test_a_hunter_hits_with_all_his_pellets_only_close_up(cards, arena, distance, pellets):
    """Ten, 7 degrees apart, that all start a tile in front of him. 5 is as far as he shoots."""
    engine = quiet(cards, arena)
    victim = bag(engine, Side.BOTTOM, 9.0, 8.0 + distance)
    strike(engine, spawn_unit(engine, cards["hunter"], Side.BOTTOM, 9.0, 8.0))
    assert lost(victim) == pellets * cards["hunter"].damage


def test_each_pellet_ends_at_the_first_body(cards, arena):
    engine = quiet(cards, arena)
    hunter = spawn_unit(engine, cards["hunter"], Side.BOTTOM, 9.0, 8.0)
    behind = bag(engine, Side.BOTTOM, 9.0, 10.6)
    front = bag(engine, Side.BOTTOM, 9.0, 9.5)
    pellet = cards["hunter"].damage
    strike(engine, hunter)
    assert (lost(front), lost(behind)) == (10 * pellet, 0.0)

    # Two of them fell him, and the others fly on: all but the three outermost hit.
    front.hp = 1.5 * pellet
    strike(engine, hunter)
    assert front.hp <= 0
    assert lost(behind) == 5 * pellet


def test_in_a_crowd_at_his_feet_all_pellets_hit_the_one_in_front(cards, arena):
    engine = quiet(cards, arena)
    crowd = [bag(engine, Side.BOTTOM, 9.0 + dx, 9.6) for dx in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    strike(engine, spawn_unit(engine, cards["hunter"], Side.BOTTOM, 9.0, 8.0))
    assert [lost(b) / cards["hunter"].damage for b in crowd] == [0, 0, 10, 0, 0]


@BOTH_SIDES
def test_a_hunters_fan_catches_a_crowd(cards, arena, side):
    """The tenth pellet, the outermost, flies to the same side of the board for both."""
    engine = quiet(cards, arena)
    crowd = [bag(engine, side, *spot(engine, side, 9.0 + dx, 12.0 - abs(dx) / 3))
             for dx in (-1.8, 0.0, 1.8)]
    hunter = spawn_unit(engine, cards["hunter"], side, *spot(engine, side, 9.0, 8.0))
    hunter.target_id = crowd[1].id
    strike(engine, hunter)
    assert [lost(b) / cards["hunter"].damage for b in crowd] == [3, 3, 2]


@BOTH_SIDES
def test_a_boulder_rolls_on_through_all_that_stand_in_its_lane(cards, arena, side):
    engine = quiet(cards, arena)

    def at(x, y, **stats):
        return bag(engine, side, *spot(engine, side, x, y), **stats)

    tank, behind, edge = at(9.0, 6.8), at(9.0, 12.5), at(10.49, 11.0)
    # It starts a tile in front of him, ends 7.5 from him and is a tile wide to each side.
    last, too_far = at(8.0, 14.0), at(9.0, 14.6)
    beside, flyer, at_his_back = at(7.4, 11.0), at(9.0, 10.0, flying=True), at(9.0, 4.05)
    bowler = spawn_unit(engine, cards["bowler"], side, *spot(engine, side, 9.0, 5.5))
    strike(engine, bowler)
    assert {lost(b) for b in (tank, behind, edge, last)} == {cards["bowler"].damage}
    assert {lost(b) for b in (too_far, beside, flyer, at_his_back)} == {0.0}


def test_a_magic_archer_reaches_the_tower_behind_a_troop(cards, arena):
    """What he is played for: the arrow goes on for 11 tiles, over the river too."""
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    archer = spawn_unit(engine, cards["magic_archer"], Side.BOTTOM, tower.x, tower.y - 11.5)
    knight = bag(engine, Side.BOTTOM, tower.x, tower.y - 6.0)
    beside = bag(engine, Side.BOTTOM, tower.x + 0.8, tower.y - 5.0)
    strike(engine, archer)
    assert lost(knight) == lost(tower) == cards["magic_archer"].damage
    assert lost(beside) == 0.0


def test_an_arrow_is_wider_where_it_starts(cards, arena):
    engine = quiet(cards, arena)
    target = bag(engine, Side.BOTTOM, 9.0, 13.0)
    at_his_elbow = bag(engine, Side.BOTTOM, 10.1, 8.8)
    archer = spawn_unit(engine, cards["magic_archer"], Side.BOTTOM, 9.0, 8.0)
    archer.target_id = target.id
    strike(engine, archer)
    assert lost(target) == lost(at_his_elbow) == cards["magic_archer"].damage


def test_the_axe_hits_again_on_its_way_back(cards, arena):
    """Out and back takes 1.5 s, and the next throw comes 0.9 s later: the 2.4 s
    between two attacks that the game shows for him."""
    engine, damage = quiet(cards, arena), cards["executioner"].damage
    axe_man = spawn_unit(engine, cards["executioner"], Side.BOTTOM, 9.0, 8.0)
    stays, leaves = bag(engine, Side.BOTTOM, 9.0, 12.0), bag(engine, Side.BOTTOM, 9.5, 13.5)
    strike(engine, axe_man)
    assert (lost(stays), lost(leaves)) == (damage, damage)
    run(engine, 1.0)
    leaves.x = 13.0
    run(engine, 0.6)
    assert (lost(stays), lost(leaves)) == (2 * damage, damage)
    while lost(stays) == 2 * damage:
        assert engine.time < 3.0
        thrown_at = engine.time
        engine.tick()
    assert thrown_at == pytest.approx(2.4, abs=0.11)


def test_an_executioner_waits_for_his_axe(cards, arena):
    engine = quiet(cards, arena)
    axe_man = spawn_unit(engine, cards["executioner"], Side.BOTTOM, 9.0, 8.0)
    victim = bag(engine, Side.BOTTOM, 9.0, 12.0)
    strike(engine, axe_man)
    victim.hp = 0.0
    bag(engine, Side.BOTTOM, 9.0, 14.0)         # further than he throws
    run(engine, 0.7)
    mechanics.stun(axe_man, engine.time + 0.5)
    assert axe_man.cooldown > 1.5, "a stun does not bring it back sooner"
    run(engine, 0.7)
    assert axe_man.y == 8.0
    run(engine, 0.5)
    assert axe_man.y > 8.0


def test_a_valkyrie_hits_what_stands_behind_her(cards, arena):
    engine = quiet(cards, arena)
    valkyrie = spawn_unit(engine, cards["valkyrie"], Side.BOTTOM, 9.0, 10.0)
    target, behind = bag(engine, Side.BOTTOM, 9.0, 11.2), bag(engine, Side.BOTTOM, 9.0, 7.6)
    beyond = bag(engine, Side.BOTTOM, 9.0, 12.6)    # within 2 tiles of the target only
    strike(engine, valkyrie)
    damage = cards["valkyrie"].damage
    assert [lost(b) for b in (target, behind, beyond)] == [damage, damage, 0.0]


@BOTH_SIDES
def test_a_mortar_does_not_see_what_stands_right_beside_it(cards, arena, side):
    engine = quiet(cards, arena)
    mortar = spawn_unit(engine, cards["mortar"], side, *spot(engine, side, 9.0, 8.0))
    near = bag(engine, side, *spot(engine, side, 9.0, 11.9))
    far = bag(engine, side, *spot(engine, side, 9.0, 16.0))
    strike(engine, mortar)
    assert mortar.target_id == far.id
    assert (lost(near), lost(far)) == (0.0, cards["mortar"].damage)

    far.x, far.y = spot(engine, side, 11.0, 9.0)    # it runs in under the shells
    mortar.cooldown = 0.0
    run(engine, 1.0)
    assert (lost(near), lost(far)) == (0.0, cards["mortar"].damage)
    assert mortar.target_id not in (near.id, far.id)


# ------------------------------------------------- hook, bola and sparks


@BOTH_SIDES
def test_a_fisherman_pulls_a_troop_to_him(cards, arena, side):
    engine = quiet(cards, arena)
    fisherman = spawn_unit(engine, cards["fisherman"], side, *spot(engine, side, 9.0, 6.0))
    victim = bag(engine, side, *spot(engine, side, 9.0, 12.4))
    engine.tick()
    where = fisherman.x, fisherman.y
    took = until(engine, lambda: victim.slowed_until, 4.0)
    assert (fisherman.x, fisherman.y) == where, "he stands and aims"
    assert took == pytest.approx(1.3 + 5.3 / (800 / 60), abs=0.11)

    until(engine, lambda: fisherman.hook is None, 2.0)
    assert abs(victim.y - fisherman.y) - victim.radius - fisherman.radius == pytest.approx(0.2)
    assert lost(victim) == 0.0, "the hook itself does no damage"
    assert paces(engine, victim) == (0.65, 0.65)
    until(engine, lambda: lost(victim), 1.6)
    assert lost(victim) == cards["fisherman"].damage


def test_a_hooked_prince_loses_his_charge(cards, arena):
    engine = quiet(cards, arena)
    fisherman = spawn_unit(engine, cards["fisherman"], Side.BOTTOM, 9.0, 4.0)
    prince = spawn_unit(engine, cards["prince"], Side.TOP, 9.0, 14.0)
    mechanics.advance_charge(prince, cards["prince"].charge_distance)
    until(engine, lambda: fisherman.hook, 5.0)
    assert prince.charged
    until(engine, lambda: fisherman.hook.caught, 2.0)
    assert not prince.charged
    assert engine._is_frozen(prince), "on the hook he can do nothing"
    where = prince.y
    engine.tick()
    assert prince.y < where - 0.5, "at 8.5 tiles a second, not at his own pace"


@pytest.mark.parametrize("what", ["tower", "building"])
def test_a_fisherman_pulls_himself_to_a_building(cards, arena, what):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    engine.towers = [t for t in engine.towers if t.is_king or t is tower]
    if what == "building":
        tower.hp = 0.0
        target = spawn_unit(engine, cards["cannon"], Side.TOP, tower.x, tower.y)
    else:
        target = tower
    fisherman = spawn_unit(engine, cards["fisherman"], Side.BOTTOM, tower.x, tower.y - 7.5)
    fisherman.stats = dataclasses.replace(fisherman.stats, hp=1e6)
    fisherman.hp = 1e6
    until(engine, lambda: fisherman.hook and fisherman.hook.caught, 4.0)
    assert (target.x, target.y) == (tower.x, tower.y)
    took = until(engine, lambda: fisherman.hook is None, 2.0)
    assert took < 1.0
    assert abs(target.y - fisherman.y) == pytest.approx(target.radius + fisherman.radius)
    until(engine, lambda: target.hp <= target.stats.hp - cards["fisherman"].damage, 1.6)


def test_the_hook_is_not_for_those_near_or_far(cards, arena):
    for distance in (3.8, 7.7):
        engine = quiet(cards, arena)
        fisherman = spawn_unit(engine, cards["fisherman"], Side.BOTTOM, 9.0, 4.0)
        bag(engine, Side.BOTTOM, 9.0, 4.0 + distance)
        engine.tick()
        assert fisherman.hook is None
        assert fisherman.y > 4.0, "he walks on"


def test_a_stun_and_his_death_let_go_of_the_hooked(cards, arena):
    for stop in (lambda e, f: mechanics.stun(f, e.time + 0.5), lambda e, f: setattr(f, "hp", 0.0)):
        engine = quiet(cards, arena)
        fisherman = spawn_unit(engine, cards["fisherman"], Side.BOTTOM, 9.0, 4.0)
        giant = spawn_unit(engine, cards["giant"], Side.TOP, 9.0, 10.8)
        until(engine, lambda: fisherman.hook and fisherman.hook.caught, 4.0)
        stop(engine, fisherman)
        run(engine, 0.2)
        where = giant.y
        run(engine, 1.0)
        assert 0.0 < where - giant.y < 1.0, "he walks again, by himself"


def test_a_troop_between_two_hooks_follows_the_last_one(cards, arena):
    engine = quiet(cards, arena)
    first = spawn_unit(engine, cards["fisherman"], Side.BOTTOM, 5.0, 7.0)
    victim = bag(engine, Side.BOTTOM, 9.0, 11.0)
    until(engine, lambda: first.hook and first.hook.caught, 3.0)
    last = spawn_unit(engine, cards["fisherman"], Side.BOTTOM, 13.0, 7.0)
    last.hook = mechanics.Hook(victim.id, 0.0)
    until(engine, lambda: last.hook is None, 3.0)
    assert dist(last.x, last.y, victim.x, victim.y) == pytest.approx(1.2)


def test_nobody_is_left_in_the_river_by_a_hook(cards, arena):
    engine = quiet(cards, arena)
    fisherman = spawn_unit(engine, cards["fisherman"], Side.BOTTOM, 9.0, 14.6)
    giant = bag(engine, Side.BOTTOM, 9.0, 20.0)
    until(engine, lambda: fisherman.hook and fisherman.hook.caught, 3.0)
    until(engine, lambda: fisherman.hook is None, 2.0)
    assert giant.y < arena.river_y_min


def test_the_rider_throws_at_troops_while_her_ram_runs_on(cards, arena):
    engine = quiet(cards, arena)
    ram = spawn_unit(engine, cards["ram_rider"], Side.BOTTOM, 9.0, 8.0)
    cannon = spawn_unit(engine, cards["cannon"], Side.TOP, 9.0, 13.0)
    near = bag(engine, Side.BOTTOM, 12.0, 9.0)
    flyer = bag(engine, Side.BOTTOM, 13.5, 9.0, flying=True)
    engine.tick()
    assert (lost(near), lost(flyer)) == (cards["ram_rider"].rider_damage, 0.0)
    assert paces(engine, near) == (pytest.approx(0.3), 1.0), "it hits as fast as before"
    run(engine, 1.1)
    # Whoever is not slowed yet comes first.
    assert lost(near) == lost(flyer) == cards["ram_rider"].rider_damage
    assert ram.y > 9.0
    assert cannon.hp == cannon.stats.hp


def test_a_stun_makes_the_rider_aim_again(cards, arena):
    engine, bola = quiet(cards, arena), cards["ram_rider"].rider_damage
    ram = spawn_unit(engine, cards["ram_rider"], Side.BOTTOM, 9.0, 8.0)
    victim = bag(engine, Side.BOTTOM, 12.0, 9.0)
    run(engine, 1.0)
    mechanics.stun(ram, engine.time + 0.5)      # a moment before the second throw
    run(engine, 0.8)
    assert lost(victim) == bola
    run(engine, 0.2)
    assert lost(victim) == 2 * bola


def test_the_rider_aims_at_who_comes_near_before_she_throws(cards, arena):
    engine = quiet(cards, arena)
    ram, = engine.spawn_units(cards["ram_rider"], Side.BOTTOM, 9.0, 8.0)
    victim = bag(engine, Side.BOTTOM, 12.0, 9.0)
    assert until(engine, lambda: lost(victim) > 0, 3.0) == pytest.approx(
        ram.stats.deploy_time + 0.4, abs=0.11)
    victim.hp = 0.0
    run(engine, 2.0)
    victim = bag(engine, Side.BOTTOM, 12.0, ram.y)
    assert until(engine, lambda: lost(victim) > 0, 3.0) == pytest.approx(0.4, abs=0.11)


def test_a_firecracker_showers_what_stands_behind_her_target(cards, arena):
    """The rocket bursts at the target: all five sparks go through him and those right
    beside him, and behind him they fan out over five tiles."""
    engine = quiet(cards, arena)
    spark = cards["firecracker"].damage
    target = bag(engine, Side.BOTTOM, 9.0, 11.0)
    behind, aside = bag(engine, Side.BOTTOM, 9.0, 14.0), bag(engine, Side.BOTTOM, 11.0, 14.5)
    next_to_him, before = bag(engine, Side.BOTTOM, 10.5, 11.0), bag(engine, Side.BOTTOM, 7.3, 10.9)
    too_far = bag(engine, Side.BOTTOM, 9.0, 17.2)
    strike(engine, spawn_unit(engine, cards["firecracker"], Side.BOTTOM, 9.0, 5.0))
    assert lost(target) == lost(next_to_him) == 5 * spark
    assert lost(behind) == 3 * spark
    assert lost(aside) == spark
    assert lost(before) == lost(too_far) == 0.0


@BOTH_SIDES
@pytest.mark.parametrize("name, back", [("firecracker", 1.5), ("sparky", 0.75)])
def test_a_shot_throws_its_shooter_back(cards, arena, side, name, back):
    engine = quiet(cards, arena)
    shooter = spawn_unit(engine, cards[name], side, *spot(engine, side, 9.0, 8.0))
    bag(engine, side, *spot(engine, side, 9.0, 12.5))
    strike(engine, shooter)
    assert (shooter.x, shooter.y) == pytest.approx(spot(engine, side, 9.0, 8.0 - back))


def test_a_shot_throws_nobody_into_the_water_or_off_the_board(cards, arena):
    for y, target_y in ((18.2, 22.0), (0.5, 4.5)):
        engine = quiet(cards, arena)
        shooter = spawn_unit(engine, cards["firecracker"], Side.BOTTOM, 9.0, y)
        bag(engine, Side.BOTTOM, 9.0, target_y)
        strike(engine, shooter)
        assert 0.0 <= shooter.y < 0.5 or shooter.y > arena.river_y_max


def test_the_attributes_of_a_unit_are_quick_to_read(cards, arena):
    """The engine reads them all the time. In a dictionary of its own for every unit, which
    Python makes for more than 29 of them, a match takes a tenth longer."""
    unit = spawn_unit(quiet(cards, arena), cards["knight"], Side.BOTTOM, 9.0, 9.0)
    assert not hasattr(unit, "__dict__")
