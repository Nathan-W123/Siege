"""When things happen: the first hit of a unit, and what a placed card does
before and after it stands there.

The times are those of the public card table (docs/SIM_FIDELITY.md).
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from src.simulator import mechanics
from src.simulator.combat import damage_unit
from src.simulator.constants import Side
from src.simulator.entities import Hook
from src.simulator.movement import in_the_river
from src.simulator.spell_effects import apply_clone
from src.simulator.targeting import dist, edge_dist
from tests.conftest import dummy_stats, make_engine, scaled_tables, spawn_unit
from tests.test_mechanics import kings_only


def seconds_to_a_hit(eng, victim, limit=12.0):
    """How long it takes until `victim` is hurt the next time."""
    start, hp = eng.time, victim.hp
    while victim.hp == hp:
        assert eng.time < start + limit, "never hit"
        eng.tick()
    return eng.time - start


def seconds_from_arrival_to_a_hit(eng, walker, victim, limit=12.0):
    """Counted from the beginning of the tick in which `victim` comes in reach."""
    hp, reach = victim.hp, walker.stats.range + walker.radius + victim.radius
    arrived = None
    while victim.hp == hp:
        assert eng.time < limit, "never hit"
        if dist(walker.x, walker.y, victim.x, victim.y) > reach:
            arrived = eng.time
        eng.tick()
    return eng.time - arrived


# --------------------------------------------------------------- first hit

FIRST_HITS = {"knight": 0.5, "mini_pekka": 0.5, "valkyrie": 0.1, "barbarians": 0.4, "musketeer": 0.7,
              "cannon": 1.0, "mortar": 1.0, "inferno_tower": 1.2, "sparky": 4.0}


@pytest.mark.parametrize("name,seconds", FIRST_HITS.items())
def test_a_card_placed_next_to_its_target_only_has_to_strike(cards, arena, name, seconds):
    eng = kings_only(make_engine(cards, arena))
    card = cards[name]
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 5.0 + card.range + 0.9)
    eng.spawn_units(card, Side.BOTTOM, 9.0, 5.0, 1)
    assert seconds_to_a_hit(eng, bag) == pytest.approx(card.deploy_time + seconds, abs=0.01)
    if name != "sparky":
        assert seconds_to_a_hit(eng, bag) == pytest.approx(card.hit_speed, abs=0.11)


@pytest.mark.parametrize("name", ["knight", "mini_pekka", "valkyrie", "barbarians"])
def test_a_unit_that_walked_strikes_when_it_arrives(cards, arena, name):
    eng = kings_only(make_engine(cards, arena))
    walker = spawn_unit(eng, cards[name], Side.BOTTOM, 9.0, 4.0)
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 8.45 + cards[name].range)
    assert seconds_from_arrival_to_a_hit(eng, walker, bag) == pytest.approx(
        FIRST_HITS[name], abs=0.01)


def test_another_target_takes_another_strike_but_no_loading(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    knight = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 8.0)
    first, second, third = (spawn_unit(eng, dummy_stats(), Side.TOP, x, 9.0)
                            for x in (9.0, 9.5, 10.0))
    first.hp = 1.0
    seconds_to_a_hit(eng, first)
    assert seconds_to_a_hit(eng, second) == pytest.approx(1.2, abs=0.01), "its own kill"
    knight.cooldown = 0.2
    second.hp = 0.0                     # somebody else's
    assert seconds_to_a_hit(eng, third) == pytest.approx(0.5, abs=0.11)


def test_a_charge_hits_when_it_connects(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    prince = spawn_unit(eng, cards["prince"], Side.BOTTOM, 9.0, 4.0)
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 12.0)
    assert seconds_from_arrival_to_a_hit(eng, prince, bag) <= 0.11
    assert 1_000_000.0 - bag.hp == pytest.approx(2 * cards["prince"].damage)


@pytest.mark.parametrize("name,way", [("prince", 0.2), ("bandit", 1.5)])
def test_a_charge_and_a_dash_need_no_strike(cards, arena, name, way):
    """Also when only so much `way` is left once she runs, or he is at full speed."""
    card = cards[name]
    eng = kings_only(make_engine(cards, arena))
    runner = spawn_unit(eng, card, Side.BOTTOM, 9.0, 4.0)
    run_up = card.charge_distance + card.range if name == "prince" else card.dash_from
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 4.5 + runner.radius + run_up + way)
    assert seconds_from_arrival_to_a_hit(eng, runner, bag) <= 0.11
    assert 1_000_000.0 - bag.hp >= (card.dash_damage or 2 * card.damage)


@pytest.mark.parametrize("chaser_first", [True, False])
def test_a_unit_hits_what_walks_away_from_it(cards, arena, chaser_first):
    """Its strike goes on while it keeps up, whoever of the two moves first."""
    eng = kings_only(make_engine(cards, arena))
    spawn_unit(eng, cards["knight"], Side.BOTTOM, 3.5, 27.0)
    giant = spawn_unit(eng, cards["giant"], Side.TOP, 3.5, 24.8)
    if not chaser_first:
        eng.units.reverse()
    for _ in range(100):
        eng.tick()
    assert giant.y < 18.0, "it walked on"
    assert cards["giant"].hp - giant.hp >= 6 * cards["knight"].damage


@pytest.mark.parametrize("kind,seconds", [("princess_left", 0.8), ("king", 0.5)])
def test_a_tower_strikes_what_comes_into_its_range(cards, arena, kind, seconds):
    eng = make_engine(cards, arena)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == kind)
    eng.towers = [tower, *(t for t in eng.towers if t.is_king and t is not tower)]
    tower.activated = True
    for _ in range(20):
        eng.tick()
    bag = spawn_unit(eng, dummy_stats(), Side.BOTTOM, tower.x, tower.y - 5.0)
    assert seconds_to_a_hit(eng, bag) == pytest.approx(seconds, abs=0.01)
    assert seconds_to_a_hit(eng, bag) == pytest.approx(tower.stats.hit_speed, abs=0.01)


# ---------------------------------------------------------------- the river


@pytest.mark.parametrize("name", ["cannon", "mortar"])
def test_a_waiting_building_strikes_what_walks_into_its_reach(cards, arena, name):
    """Also the Mortar, which has seen it coming for half a tile."""
    eng = kings_only(make_engine(cards, arena))
    building, = eng.spawn_units(cards[name], Side.BOTTOM, 3.5, 4.0)
    for _ in range(60):
        eng.tick()
    reach = building.stats.range
    victim = spawn_unit(eng, replace(dummy_stats(), speed=1.0), Side.TOP, 3.5, 7.0 + reach)
    for _ in range(100):
        if edge_dist(building, victim) <= reach:
            break
        eng.tick()
    assert seconds_to_a_hit(eng, victim) == pytest.approx(building.stats.strike, abs=0.11)


@pytest.mark.parametrize("name,jumps", [
    ("hog_rider", True), ("royal_hogs", True), ("royal_hogs_evo", True), ("ram_rider", True),
    ("prince", True), ("dark_prince", True), ("royal_ghost", True), ("battle_healer", True),
    ("giant", False), ("battle_ram", False)])
def test_who_jumps_the_river_needs_no_bridge(cards, arena, name, jumps):
    eng = kings_only(make_engine(cards, arena))
    unit = spawn_unit(eng, cards[name], Side.BOTTOM, 9.0, 14.0)
    crossed_at = []
    while unit.y < arena.river_y_max:
        assert eng.time < 20.0
        eng.tick()
        if arena.river_y_min < unit.y < arena.river_y_max:
            crossed_at.append(unit.x)
    on_a_bridge = [any(abs(x - b) <= arena.bridge_half_width for b in arena.bridge_xs)
                   for x in crossed_at]
    assert crossed_at and any(on_a_bridge) != jumps and all(on_a_bridge) != jumps


@pytest.mark.parametrize("side", list(Side))
def test_who_is_in_the_water_goes_straight_ashore(cards, arena, side):
    """A Tornado can drag somebody there, and a dash can end there with its target."""
    eng = kings_only(make_engine(cards, arena))
    knight = spawn_unit(eng, cards["knight"], side, 9.0, 16.0)
    while in_the_river(knight.x, knight.y, arena):
        assert eng.time < 3.0
        eng.tick()
    assert knight.x == 9.0


def test_a_flyer_stops_over_the_river_when_its_target_is_in_reach(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    dragon = spawn_unit(eng, cards["baby_dragon"], Side.BOTTOM, 9.0, 13.0)
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 16.0 + cards["baby_dragon"].range
                     + dragon.radius + 0.5)
    for _ in range(60):
        eng.tick()
    assert bag.hp < bag.stats.hp and dragon.y == pytest.approx(16.0, abs=0.2)


# -------------------------------------------------------------------- dash


def bandit_and_victim(cards, arena, gap, side=Side.BOTTOM):
    """`gap` is what lies between their bodies."""
    eng = kings_only(make_engine(cards, arena))
    away = cards["bandit"].radius + gap + dummy_stats().radius
    mine, theirs = (5.0, 5.0 + away) if side == Side.BOTTOM else (27.0, 27.0 - away)
    return (eng, spawn_unit(eng, cards["bandit"], side, 9.0, mine),
            spawn_unit(eng, dummy_stats(), side.other, 9.0, theirs))


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("gap,seconds", [(3.6, 1.1), (4.5, 1.2), (5.9, 1.4)])
def test_a_bandit_charges_for_0_8_s_and_dashes(cards, arena, gap, seconds, side):
    """For more damage. Nobody can hurt her on the way, but while she charges they can."""
    eng, bandit, victim = bandit_and_victim(cards, arena, gap, side)
    began = bandit.y
    for _ in range(8):
        eng.tick()
        damage_unit(bandit, 10.0, [])
    assert (bandit.y, bandit.hp) == (began, pytest.approx(bandit.stats.hp - 80.0))
    eng.tick()
    damage_unit(bandit, 10.0, [])
    assert bandit.y != began and bandit.hp == pytest.approx(bandit.stats.hp - 80.0)
    seconds_to_a_hit(eng, victim)
    assert eng.time == pytest.approx(seconds)
    assert victim.stats.hp - victim.hp == bandit.stats.dash_damage
    eng.tick()
    damage_unit(bandit, 10.0, [])
    assert bandit.hp == pytest.approx(bandit.stats.hp - 90.0), "only during the dash"


@pytest.mark.parametrize("first", list(Side))
def test_two_bandits_who_dash_at_each_other_both_miss(cards, arena, first):
    """Nothing hurts her for a moment after the dash either. Otherwise the one who is first
    in line would land first and be the only one who is hurt."""
    eng = kings_only(make_engine(cards, arena))
    both = [spawn_unit(eng, cards["bandit"], side, 9.0, 13.5 if side == Side.BOTTOM else 18.5)
            for side in (first, first.other)]
    for _ in range(15):
        eng.tick()
    assert dist(9.0, both[0].y, 9.0, both[1].y) < 2.0, "they have met"
    assert [b.hp for b in both] == [b.stats.hp for b in both]
    for _ in range(8):
        eng.tick()
    assert all(b.hp < b.stats.hp for b in both), "in time for the next blow"


def test_a_bandit_walks_up_to_what_is_nearer(cards, arena):
    eng, bandit, victim = bandit_and_victim(cards, arena, 3.0)
    assert seconds_to_a_hit(eng, victim) > 1.5
    assert victim.stats.hp - victim.hp == bandit.stats.damage


@pytest.mark.parametrize("what,seconds", [
    ("nothing", 0.3), ("it comes nearer", 0.3), ("another target", 0.8), ("a stun", 0.5 + 0.8),
    ("a slow", 0.5)])
def test_what_makes_a_bandit_charge_again(cards, arena, what, seconds):
    eng, bandit, victim = bandit_and_victim(cards, arena, 5.0)
    for _ in range(5):
        eng.tick()
    if what == "it comes nearer":
        victim.y -= 2.5
    elif what == "another target":
        victim.hp = 0.0
        spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, victim.y)
    elif what == "a stun":
        mechanics.stun(bandit, eng.time + 0.5)
    elif what == "a slow":              # does not, but the rest takes longer: 0.3 / 0.65
        mechanics.slow(bandit, eng.time, 2.0, 0.35, 0.35)
    began = eng.time
    while not bandit.dashing:
        assert eng.time < 5.0
        charged = eng.time
        eng.tick()
    assert charged - began == pytest.approx(seconds)


def dash_disturbed_by(eng, cards, bandit, what):
    if what == "stun":
        mechanics.stun(bandit, eng.time + 1.0)
    elif what == "slow":
        mechanics.slow(bandit, eng.time, 2.0, 0.35, 0.35)
    elif what == "push":
        mechanics.push_back(eng, bandit, bandit.x, bandit.y + 1.0, 1.8, push_all=True)
    elif what == "tornado":
        eng.spells.append(eng.cast(Side.TOP, cards["tornado"], bandit.x + 3.0, bandit.y))
    elif what == "hook":
        spawn_unit(eng, cards["fisherman"], Side.TOP, bandit.x + 8.0, bandit.y).hook = (
            Hook(bandit.id, -9.0))


@pytest.mark.parametrize("what", ["nothing", "stun", "slow", "push", "tornado", "hook"])
def test_nothing_stops_a_dash(cards, arena, what):
    eng, bandit, victim = bandit_and_victim(cards, arena, 6.0)
    while not bandit.dashing:
        assert eng.time < 2.0
        eng.tick()
    dash_disturbed_by(eng, cards, bandit, what)
    assert seconds_to_a_hit(eng, victim) == pytest.approx(0.5)
    assert bandit.x == 9.0 and victim.stats.hp - victim.hp == bandit.stats.dash_damage


@pytest.mark.parametrize("side", list(Side))
def test_a_bandit_dashes_over_the_river(cards, arena, side):
    eng = kings_only(make_engine(cards, arena))
    mine, theirs = (14.0, 19.0) if side == Side.BOTTOM else (18.0, 13.0)
    bandit = spawn_unit(eng, cards["bandit"], side, 9.0, mine)
    victim = spawn_unit(eng, dummy_stats(), side.other, 9.0, theirs)
    assert seconds_to_a_hit(eng, victim) == pytest.approx(1.2)
    assert bandit.x == 9.0


def test_a_bandit_goes_ashore_before_she_charges(cards, arena):
    """She is in the water when the target of her dash has fallen."""
    eng = kings_only(make_engine(cards, arena))
    bandit = spawn_unit(eng, cards["bandit"], Side.BOTTOM, 9.0, 16.0)
    spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 22.5)
    while bandit.dash_aim_id is None:
        assert eng.time < 3.0
        eng.tick()
    assert not in_the_river(bandit.x, bandit.y, arena)


def test_a_dash_ends_with_its_target(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    bandit = spawn_unit(eng, cards["bandit"], Side.BOTTOM, 9.0, 5.0)
    victim = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 11.0)
    for _ in range(9):
        eng.tick()
    assert bandit.dashing
    victim.hp = 0.0
    for _ in range(3):
        eng.tick()
        before = bandit.x, bandit.y
    eng.tick()
    assert not bandit.dashing
    step = dist(*before, bandit.x, bandit.y)
    pace = bandit.stats.speed * arena.walking_speed
    assert step == pytest.approx(pace * arena.dt), "at her own pace"


def test_a_dash_is_for_its_target_alone(cards, arena):
    """That one falls right before somebody else: she hits as usual, and can be hurt."""
    eng = kings_only(make_engine(cards, arena))
    bandit = spawn_unit(eng, cards["bandit"], Side.BOTTOM, 9.0, 5.0)
    target = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 11.0)
    while not bandit.dashing:
        assert eng.time < 3.0
        eng.tick()
    target.hp = 0.0
    other = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, bandit.y + 1.2)
    eng.tick()
    damage_unit(bandit, 10.0, [])
    assert bandit.hp == bandit.stats.hp - 10.0
    seconds_to_a_hit(eng, other)
    assert other.stats.hp - other.hp == bandit.stats.damage


def test_a_dash_grows_with_the_level_like_every_hit(cards):
    grown, first = scaled_tables(11)[0]["bandit"], cards["bandit"]
    assert grown.damage > first.damage
    assert grown.dash_damage / first.dash_damage == pytest.approx(
        grown.damage / first.damage, rel=0.01)


# ----------------------------------------------------------------- digging


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("name,seconds", [
    ("miner", 2.2), ("goblin_drill", 4.7), ("goblin_drill_evo", 4.7)])
def test_a_digger_needs_time_for_its_way(cards, arena, name, seconds, side):
    """From its king tower to beside the other side's princess tower."""
    card = replace(cards[name], hp=777.0)       # a card of another level
    eng = make_engine(cards, arena, deck=[card] * 8)
    eng.players[side].elixir = 10.0
    y = 25.5 if side == Side.BOTTOM else arena.height - 25.5
    eng.play_card(side, 0, 6.5, y)
    while not eng.units:
        assert eng.time < 10.0
        came_up = eng.time
        eng.tick()
    assert came_up == pytest.approx(seconds)
    unit, = eng.units
    assert (unit.x, unit.y, unit.side) == (6.5, y, side) and eng._is_deploying(unit)
    assert unit.stats is card


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("x,y", [(3.5, 16.0), (8.0, 11.0)])
def test_nobody_follows_a_jumper_into_the_water(cards, arena, side, x, y):
    """Who is on a bridge stays on it, and who is on land waits at the bank."""
    eng = kings_only(make_engine(cards, arena))
    knight = spawn_unit(eng, cards["knight"], side, x, y if side == Side.BOTTOM else 32.0 - y)
    spawn_unit(eng, dummy_stats(), side.other, 8.0, 16.0)
    for _ in range(40):
        eng.tick()
        assert not in_the_river(knight.x, knight.y, arena)
        assert y == 16.0 or knight.x == 8.0, "straight on"


@pytest.mark.parametrize("name", ["bandit", "prince", "hog_rider"])
def test_no_way_over_the_river_ends_in_the_water(cards, arena, name):
    """Also when a target at the other bank comes in reach before."""
    eng = kings_only(make_engine(cards, arena))
    unit = spawn_unit(eng, cards[name], Side.BOTTOM, 9.0, 13.5)
    target = spawn_unit(eng, cards["cannon"], Side.TOP, 9.0, 18.1, hp=1e9)
    target.cooldown = 1e9
    for _ in range(40):
        eng.tick()
    assert unit.y > arena.river_y_max


# ---------------------------------------------------------------- buildings


@pytest.mark.parametrize("name", ["cannon", "goblin_cage", "elixir_collector"])
def test_a_building_loses_its_health_evenly_over_its_lifetime(cards, arena, name):
    eng = kings_only(make_engine(cards, arena))
    building, = eng.spawn_units(cards[name], Side.BOTTOM, 9.0, 8.0)
    events = []
    for share in (0.25, 0.5, 0.75):
        while eng.time < share * cards[name].lifetime - 0.01:
            events += eng.tick()
        assert building.hp == pytest.approx((1 - share) * cards[name].hp, rel=0.02)
    assert not [e for e in events if "damage" in e["type"] or e["type"] == "death"]


def test_a_damaged_building_is_gone_before_its_time(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    cage, = eng.spawn_units(cards["goblin_cage"], Side.BOTTOM, 9.0, 8.0)
    cage.hp /= 2
    events = []
    while cage in eng.units:
        assert eng.time < 20.0
        events += eng.tick()
    assert eng.time == pytest.approx(cards["goblin_cage"].lifetime / 2, abs=0.2)
    assert [e["type"] for e in events if e["type"] in ("death", "death_spawn")] == ["death_spawn"]


# ------------------------------------------------------------------ shields


@pytest.mark.parametrize("name", ["dark_prince", "guards", "royal_recruits", "royal_recruits_evo"])
def test_a_shield_takes_the_whole_hit_that_breaks_it(cards, arena, name):
    eng = make_engine(cards, arena)
    unit = eng.spawn_units(cards[name], Side.BOTTOM, 9.0, 8.0, 1)[0]
    assert unit.shield_hp == cards[name].shield > 0
    events = []
    damage_unit(unit, unit.shield_hp - 1.0, events)
    damage_unit(unit, 5_000.0, events)
    assert (unit.shield_hp, unit.hp, events) == (0.0, cards[name].hp, [])
    damage_unit(unit, 5_000.0, events)
    assert [e["type"] for e in events] == ["death"]


def test_the_shield_of_an_ability_lets_the_rest_of_a_hit_through(cards, arena):
    eng = make_engine(cards, arena)
    unit = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 8.0)
    unit.shield_hp = 100.0
    damage_unit(unit, 130.0, [])
    assert (unit.shield_hp, unit.hp) == (0.0, unit.stats.hp - 30.0)


def test_a_clone_keeps_a_shield_of_one(cards, arena):
    eng = make_engine(cards, arena)
    eng.spawn_units(cards["dark_prince"], Side.BOTTOM, 9.0, 8.0)
    apply_clone(eng.cast(Side.BOTTOM, cards["clone"], 9.0, 8.0), eng, eng.units)
    clone = eng.units[-1]
    assert (clone.hp, clone.shield_hp) == (1.0, 1.0)
    damage_unit(clone, 5_000.0, [])
    assert (clone.hp, clone.shield_hp) == (1.0, 0.0)


# -------------------------------------------------------------------- bombs


@pytest.mark.parametrize("name", ["balloon", "giant_skeleton", "bomb_tower"])
def test_a_bomb_lies_there_for_three_seconds(cards, arena, name):
    """Long enough to walk away from it, or into it."""
    eng = kings_only(make_engine(cards, arena))
    dropped_by = spawn_unit(eng, cards[name], Side.TOP, 9.0, 9.0)
    leaves, comes, beside = (spawn_unit(eng, dummy_stats(name=n), Side.BOTTOM, x, 9.0)
                             for n, x in (("leaves", 8.0), ("comes", 2.0), ("beside", 5.0)))
    dropped_by.hp = 0.0
    died_at = eng.time
    eng.tick()
    leaves.x, comes.x = 2.0, 11.5
    while comes.hp == 1_000_000.0:
        assert eng.time < 5.0
        eng.tick()
    assert eng.time - died_at == pytest.approx(3.0 + arena.dt)
    assert [1_000_000.0 - u.hp for u in (leaves, comes, beside)] == [
        0.0, cards[name].death_damage, 0.0]


@pytest.mark.parametrize("name,away", [("inferno_tower", 5.0), ("inferno_dragon", 6.0)])
def test_a_beam_begins_at_its_weakest(cards, arena, name, away):
    """Neither its loading nor its way there count for the ramp."""
    eng = kings_only(make_engine(cards, arena))
    beam, = eng.spawn_units(cards[name], Side.BOTTOM, 9.0, 6.0)
    victim = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 6.0 + away)
    seconds_to_a_hit(eng, victim)
    assert victim.stats.hp - victim.hp == pytest.approx(beam.stats.damage)


def test_a_stunned_beam_has_to_load_again(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    inferno = spawn_unit(eng, cards["inferno_tower"], Side.BOTTOM, 9.0, 5.0)
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 9.0)
    for _ in range(20):
        eng.tick()
    mechanics.stun(inferno, eng.time + 0.5)
    assert seconds_to_a_hit(eng, bag) == pytest.approx(0.5 + 1.2, abs=0.11)
