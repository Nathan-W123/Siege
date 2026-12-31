"""Cards that bring other units: huts, Witches, Goblin Barrel, Graveyard and the
rest. What is expected here are the numbers of the public card table
(docs/SIM_FIDELITY.md, "Cards that bring other units").
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import pytest

from src.bots.archetypes import GenericChampionBot
from src.simulator import targeting
from src.simulator.cards import CONFIG_DIR, load_cards, read_cards
from src.simulator.constants import MatchResult, Side, TargetType
from src.simulator.engine import BattleEngine
from src.simulator.entities import PendingSpell
from tests.conftest import dummy_stats, force_hand, make_engine, scaled_tables, slot_of, spawn_unit

BOTH_SIDES = pytest.mark.parametrize("side", list(Side), ids=lambda s: s.name.lower())


@pytest.fixture()
def quiet(cards, arena):
    """An engine without princess towers, so that nothing shoots."""
    engine = make_engine(cards, arena)
    engine.towers = [t for t in engine.towers if t.is_king]
    return engine


def seen_from(side, y):
    """`y` as the bottom player would count it, for either side."""
    return y if side == Side.BOTTOM else 32.0 - y


def play(engine, cards, side, name, x, y):
    """Play a card at (x, y) as `side` sees the board."""
    player = engine.players[side]
    force_hand(player, cards, [name, "knight", "archers", "giant"])
    player.elixir = 10.0
    return engine.play_card(side, slot_of(player, name), x, seen_from(side, y))


def place(engine, cards, side, name, x, y):
    """Like `play`, but the card stands there at once: a drill has to dig first."""
    return engine.spawn_units(cards[name], side, x, seen_from(side, y))


def arrivals(engine, until):
    """(time, unit) for everything that appears before `until`. It is taken off
    the board again at once, so that it neither fights nor stands in the way."""
    known = {u.id for u in engine.units}
    out = []
    while engine.time < until - 1e-6:
        now = round(engine.time, 1)
        engine.tick()
        new = [u for u in engine.units if u.id not in known]
        out += [(now, u) for u in new]
        engine.units = [u for u in engine.units if u.id in known]
    return out


def run(engine, seconds):
    events = []
    for _ in range(round(seconds / engine.arena.dt)):
        events += engine.tick()
    return events


def until_gone(engine, unit, limit=30.0):
    """Ticks until `unit` is off the board. The loop's body runs before each tick."""
    while unit in engine.units:
        assert engine.time < limit, f"{unit.stats.name} is still there"
        yield
        engine.tick()


# ------------------------------------------------------------- standing cards

# When they come, in seconds after the card stands there, and how many.
WAVES = {
    "tombstone": ("skeletons", {1: 2, 5: 2, 9: 2, 13: 2, 17: 2, 21: 2, 25: 2, 29: 2, 30: 4}),
    "barbarian_hut": ("barbarians", {1: 3, 16: 3, 30: 1}),
    "goblin_cage": ("goblin_brawler", {20: 1}),
    "goblin_cage_evo": ("goblin_brawler", {20: 1}),
    "goblin_drill": ("goblins", {2: 1, 5: 1, 8: 1, 10: 2}),
    "goblin_drill_evo": ("goblins", {2: 1, 5: 1, 8: 1, 10: 2}),
}


@BOTH_SIDES
@pytest.mark.parametrize("name", WAVES)
def test_a_building_lets_its_units_out(quiet, cards, side, name):
    unit, waves = WAVES[name]
    place(quiet, cards, side, name, 9.0, 8.0)
    came = arrivals(quiet, 60.0)
    assert Counter(t for t, _ in came) == waves
    assert {(u.stats.name, u.side) for _, u in came} == {(unit, side)}
    assert {u.elixir_value for _, u in came} == {cards[unit].cost / cards[unit].count}
    assert not quiet.units, "its own time is up as well"


def test_the_hero_tombstone_does_so_besides_its_ability(quiet, cards):
    play(quiet, cards, Side.BOTTOM, "hero_tombstone", 9.0, 8.0)
    came = Counter(t for t, _ in arrivals(quiet, 60.0))
    came.subtract(WAVES["tombstone"][1])
    assert sum(came.values()) == cards["hero_tombstone"].ability_spawn_count
    assert min(came.values()) >= 0


@BOTH_SIDES
def test_units_leave_a_building_through_its_front(quiet, cards, side):
    play(quiet, cards, side, "barbarian_hut", 9.0, 8.0)
    places = [(u.x, seen_from(side, u.y)) for _, u in arrivals(quiet, 2.0)]
    assert places == [(8.0, 9.5), (9.0, 9.5), (10.0, 9.5)]


@BOTH_SIDES
def test_a_goblin_hut_stays_shut_until_a_troop_comes_near(quiet, cards, side):
    """Since May 2025. It is a building against attacks and no longer brings a wave of its
    own accord."""
    hut, = place(quiet, cards, side, "goblin_hut", 9.0, 8.0)
    spawn_unit(quiet, cards["elixir_collector"], side.other, 9.0, seen_from(side, 12.0))
    ghost = spawn_unit(quiet, dummy_stats(), side.other, 9.0, seen_from(side, 12.0))
    ghost.hidden = True
    far = spawn_unit(quiet, dummy_stats(), side.other, 9.0, seen_from(side, 15.7))
    assert not arrivals(quiet, 5.0), "for a building, one that it cannot see and one too far"
    near = seen_from(side, 15.3)            # 5.8 tiles from edge to edge
    far.y = near
    came = arrivals(quiet, 10.2)
    assert [t for t, _ in came] == [5.0, 7.4, 9.8], "the first at once"
    assert {u.stats.name for _, u in came} == {"spear_goblins"}
    first = came[0][1]
    assert first.deployed_at + first.stats.deploy_time == pytest.approx(5.0 + 0.5)
    far.y = seen_from(side, 20.0)
    assert not arrivals(quiet, 15.0)
    hut.hp = 0.0
    assert len(arrivals(quiet, 16.0)) == 1, "one more when it falls"


@BOTH_SIDES
@pytest.mark.parametrize("name, unit, waves, places", [
    ("witch", "skeletons", {2: 4, 9: 4, 16: 4}, [(9, 10), (11, 8), (9, 6), (7, 8)]),
    ("night_witch", "bats", {2: 2, 7: 2, 12: 2, 17: 2}, [(10.5, 8), (7.5, 8)]),
    ("furnace", "fire_spirits", {1: 1, 7: 1, 13: 1}, [(9, 9)]),
    ("furnace_evo", "fire_spirits", {1: 1, 7: 1, 13: 1}, [(9, 9)]),
])
def test_a_witch_calls_hers_around_her(quiet, cards, side, name, unit, waves, places):
    witch = spawn_unit(quiet, cards[name], side, 9.0, seen_from(side, 8.0))
    witch.deployed_at = quiet.time          # just placed
    came = []
    while quiet.time < 18.0:                # held in place: only the calls count here
        witch.x, witch.y = 9.0, seen_from(side, 8.0)
        came += arrivals(quiet, quiet.time + 0.1)
    assert Counter(t for t, _ in came) == waves
    assert {(u.stats.name, u.side) for _, u in came} == {(unit, side)}
    first = [(u.x, seen_from(side, u.y)) for t, u in came if t == min(waves)]
    assert first == [pytest.approx(p, abs=0.2) for p in places]


def test_waves_keep_their_pace(quiet, cards):
    """Also when a wave falls between two ticks."""
    hut = replace(cards["tombstone"], spawn_count=1, spawn_first=0.25, spawn_interval=0.25)
    spawn_unit(quiet, hut, Side.BOTTOM, 9.0, 8.0)
    assert len(arrivals(quiet, 10.0)) == 39, "the last one after 9.75 s"


def test_who_falls_calls_nobody_any_more(quiet, cards):
    witch = spawn_unit(quiet, cards["witch"], Side.BOTTOM, 9.0, 8.0)
    witch.next_wave = witch.hp = 0.0
    quiet.tick()
    assert not quiet.units


def test_a_freeze_holds_the_next_wave_back(quiet, cards):
    play(quiet, cards, Side.BOTTOM, "tombstone", 9.0, 8.0)
    assert [t for t, _ in arrivals(quiet, 3.0)] == [1.0, 1.0]
    quiet.units[0].frozen_until = 7.0
    assert {t for t, _ in arrivals(quiet, 12.0)} == {9.0}, "4 s later than without it"


def test_a_zap_costs_a_tombstone_half_a_second(quiet, cards):
    """It does not start the countdown to the next wave again."""
    place(quiet, cards, Side.BOTTOM, "tombstone", 9.0, 8.0)
    arrivals(quiet, 2.0)
    play(quiet, cards, Side.TOP, "zap", 9.0, 24.0)
    assert sorted({t for t, _ in arrivals(quiet, 10.0)}) == [5.5, 9.5]


def test_what_it_brings_fights_and_can_be_fought(quiet, cards):
    place(quiet, cards, Side.BOTTOM, "tombstone", 9.0, 8.0)
    knight = spawn_unit(quiet, cards["knight"], Side.TOP, 9.0, 11.5)
    events = run(quiet, 4.5)
    assert any(e["type"] == "death" and e["side"] == Side.BOTTOM for e in events)
    assert knight.hp < knight.stats.hp


def test_a_building_that_is_destroyed_leaves_its_last_units_at_once(quiet, cards):
    play(quiet, cards, Side.BOTTOM, "tombstone", 9.0, 8.0)
    arrivals(quiet, 3.0)
    quiet.units[0].hp = 0.0
    assert Counter(t for t, _ in arrivals(quiet, 40.0)) == {3: 4}


def test_what_a_goblin_cage_holds_waits_half_a_second(quiet, cards):
    cage = spawn_unit(quiet, cards["goblin_cage"], Side.BOTTOM, 9.0, 14.0)
    victim = spawn_unit(quiet, dummy_stats(), Side.TOP, 9.0, 14.5)
    cage.hp = 0.0
    run(quiet, 0.5)
    brawler, = quiet.units_of(Side.BOTTOM)
    assert (brawler.x, brawler.y, brawler.target_id) == (9.0, 14.0, None)
    run(quiet, 0.2)
    assert brawler.target_id == victim.id


@pytest.mark.parametrize("name, wait", [
    ("tombstone", 0.0), ("witch", 0.0), ("goblin_drill", 0.0), ("graveyard", 0.4),
    ("goblin_barrel", 0.8), ("barbarian_barrel", 1.0), ("royal_delivery", 0.25)])
def test_how_soon_they_can_act(quiet, cards, name, wait):
    put = place if cards[name].dig_speed else play
    put(quiet, cards, Side.BOTTOM, name, 9.0, 12.0)
    now, first = arrivals(quiet, 5.0)[0]
    assert first.deployed_at + first.stats.deploy_time == pytest.approx(now + wait)


# --------------------------------------------------------------------- spells


@BOTH_SIDES
@pytest.mark.parametrize("name, count", [("goblin_barrel", 3), ("goblin_barrel_evo", 4)])
def test_goblin_barrel_drops_goblins_and_does_no_damage(quiet, cards, side, name, count):
    victim = spawn_unit(quiet, dummy_stats(), side.other, 3.5, seen_from(side, 24.0))
    play(quiet, cards, side, name, 3.5, 24.0)
    came = arrivals(quiet, 5.0)
    assert Counter(t for t, _ in came) == {2.9: count}, "22.2 tiles at 7.8 a second"
    assert {(u.stats.name, u.side) for _, u in came} == {("goblins", side)}
    assert all(abs(u.x - 3.5) < 2 and abs(seen_from(side, u.y) - 24.0) < 2 for _, u in came)
    assert victim.hp == victim.stats.hp


def test_goblins_climb_out_of_their_barrel_before_they_hit(cards, arena):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    tower.activated = False
    play(engine, cards, Side.BOTTOM, "goblin_barrel", tower.x, tower.y)
    run(engine, 4.2)
    assert len(engine.units) == 3 and tower.hp == tower.stats.hp, "1.4 s after they landed"
    run(engine, 1.5)
    assert tower.hp < tower.stats.hp


def test_a_tower_alone_stops_most_of_a_goblin_barrel(cards, arena):
    """It has shot all three after a few seconds, and they have hit it a few times."""
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    play(engine, cards, Side.BOTTOM, "goblin_barrel", tower.x, tower.y)
    run(engine, 13.0)
    assert not engine.units
    assert 0 < tower.stats.hp - tower.hp < 0.35 * tower.stats.hp


@BOTH_SIDES
def test_graveyard_lets_skeletons_out_one_by_one_on_its_rim(quiet, cards, side):
    play(quiet, cards, side, "graveyard", 9.0, 23.0)
    came = arrivals(quiet, 20.0)
    assert [t for t, _ in came] == [pytest.approx(2.2 + 0.5 * k, abs=0.11) for k in range(12)]
    assert {(u.stats.name, u.side) for _, u in came} == {("skeletons", side)}
    away = [targeting.dist(u.x, seen_from(side, u.y), 9.0, 23.0) for _, u in came]
    assert min(away) >= 3.0 and max(away) <= 4.0
    assert len({(u.x, u.y) for _, u in came}) == 12


@pytest.mark.parametrize("busy, share", [(False, 0.1), (True, 0.9)])
def test_graveyard_takes_a_tower_that_shoots_at_something_else(cards, arena, busy, share):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    tower.activated = not busy
    play(engine, cards, Side.BOTTOM, "graveyard", tower.x, tower.y)
    run(engine, 12.0)
    assert 1 - tower.hp / tower.stats.hp > share


@BOTH_SIDES
@pytest.mark.parametrize("name", ["barbarian_barrel", "hero_barbarian_barrel"])
def test_a_barbarian_gets_up_where_his_barrel_stops(quiet, cards, side, name):
    play(quiet, cards, side, name, 9.0, 8.0)
    (when, barbarian), = arrivals(quiet, 5.0)
    assert barbarian.stats.name == "barbarians" and barbarian.side == side
    assert (barbarian.x, seen_from(side, barbarian.y)) == pytest.approx(
        (9.0, 8.0 + cards[name].roll_range))
    assert when == pytest.approx(0.5 + 4.5 / (200 / 60), abs=0.06), "thrown, and then rolling"


@BOTH_SIDES
def test_royal_delivery_brings_one_recruit(quiet, cards, side):
    victim = spawn_unit(quiet, dummy_stats(), side.other, 9.0, seen_from(side, 9.0))
    play(quiet, cards, side, "royal_delivery", 9.0, 8.0)
    (when, recruit), = arrivals(quiet, 5.0)
    assert (recruit.stats.name, recruit.side) == ("royal_recruits", side)
    assert when == pytest.approx(2.05, abs=0.06)
    assert victim.stats.hp - victim.hp == cards["royal_delivery"].spell_damage


def test_a_spell_built_by_hand_brings_its_units_once(quiet, cards):
    quiet.spells.append(PendingSpell(
        side=Side.BOTTOM, x=9.0, y=20.0, radius=4.0, damage=0.0,
        tower_multiplier=0.0, resolve_at=0.0, card_name="graveyard"))
    assert len(arrivals(quiet, 5.0)) == 1


# -------------------------------------------------- cards that end with a unit


@pytest.mark.parametrize("name, count", [("skeleton_barrel", 7), ("skeleton_barrel_evo", 14)])
def test_skeleton_barrel_flies_to_the_tower_and_bursts(cards, arena, name, count):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    tower.activated = False
    play(engine, cards, Side.BOTTOM, name, 3.5, 13.0)
    barrel, = engine.units
    assert barrel.stats.flying and engine.legal_deploy(Side.BOTTOM, cards[name], 3.5, 13.0)
    assert not engine.legal_deploy(Side.BOTTOM, cards[name], 3.5, 25.0), "no spell any more"
    for _ in until_gone(engine, barrel):
        before = tower.hp
    assert before - tower.hp == cards[name].damage and not engine.units, "it falls first"
    run(engine, 0.7)
    assert before - tower.hp == cards[name].damage + cards[name].death_damage
    assert Counter(u.stats.name for u in engine.units) == {"skeletons": count}
    assert all(targeting.dist(u.x, u.y, barrel.x, barrel.y) == pytest.approx(1.48)
               for u in engine.units)


def test_skeleton_barrel_that_is_shot_down_drops_them_there(quiet, cards):
    barrel = spawn_unit(quiet, cards["skeleton_barrel"], Side.BOTTOM, 9.0, 10.0)
    barrel.hp = 0.0
    came = arrivals(quiet, 1.0)
    assert [(when, u.stats.name) for when, u in came] == [(0.6, "skeletons")] * 7
    assert max(abs(u.y - 10.0) for _, u in came) < 1.5


@BOTH_SIDES
@pytest.mark.parametrize("broken", [False, True], ids=["let", "broken"])
def test_a_phoenix_hatches_from_her_egg_unless_somebody_breaks_it(quiet, cards, side, broken):
    """A smaller one, who leaves no other egg."""
    spawn_unit(quiet, cards["phoenix"], side, 9.0, 10.0).hp = 0.0
    quiet.tick()
    egg, = quiet.units
    assert (egg.stats.name, egg.side, egg.x, egg.y) == ("phoenix_egg", side, 9.0, 10.0)
    if broken:
        egg.hp = 0.0
    hatched = arrivals(quiet, 9.0)
    assert not quiet.units
    if broken:
        assert not hatched
        return
    (when, bird), = hatched
    assert (bird.stats.name, bird.side, bird.x, bird.y) == ("phoenix_hatched", side, 9.0, 10.0)
    assert when == pytest.approx(3.8, abs=0.11) and bird.flying
    assert bird.deployed_at + bird.stats.deploy_time == pytest.approx(when + 0.733)
    spawn_unit(quiet, bird.stats, side, 9.0, 10.0).hp = 0.0
    quiet.tick()
    assert not quiet.units


def test_battle_ram_breaks_with_its_first_hit(cards, arena):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    tower.activated = False
    ram = spawn_unit(engine, cards["battle_ram"], Side.BOTTOM, 3.5, 13.0)
    for _ in until_gone(engine, ram):
        before = tower.hp
    assert before - tower.hp == 2 * cards["battle_ram"].damage, "it had charged"
    barbarians = engine.units
    assert Counter(u.stats.name for u in barbarians) == {"barbarians": 2}
    after = tower.hp
    run(engine, 0.9)
    assert tower.hp == after, "they get up first"
    run(engine, 3.0)
    assert tower.hp < after


def test_battle_ram_is_equally_fast_for_both_sides(quiet, cards):
    bottom = spawn_unit(quiet, cards["battle_ram"], Side.BOTTOM, 3.5, 5.0)
    top = spawn_unit(quiet, cards["battle_ram"], Side.TOP, 14.5, 27.0)
    for _ in range(80):
        quiet.tick()
        assert (bottom.charged, bottom.y) == (top.charged, pytest.approx(32.0 - top.y))


def test_the_evolved_battle_ram_goes_on(cards, arena):
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    tower.activated = False
    ram = spawn_unit(engine, cards["battle_ram_evo"], Side.BOTTOM, 3.5, 18.0)
    charged = 2 * ram.stats.damage
    hits = [e["amount"] for e in run(engine, 10.0) if e["type"] == "tower_damage"]
    assert ram in engine.units
    # It bounces off far enough to charge again, but since December 2026 that is worth half.
    assert len(hits) >= 3 and hits == [charged] + [charged / 2] * (len(hits) - 1)


@pytest.mark.parametrize("name", ["ice_spirit", "fire_spirits", "heal_spirit", "wall_breakers"])
def test_spirits_and_wall_breakers_are_gone_with_their_hit(quiet, cards, name):
    is_wall = name == "wall_breakers"
    victim = spawn_unit(quiet, cards["cannon"] if is_wall else dummy_stats(), Side.TOP, 9.0, 13.0)
    victim.hp = 5_000.0
    victim.cooldown = 99.0
    spawn_unit(quiet, cards[name], Side.BOTTOM, 9.0, 10.0)
    run(quiet, 4.0)
    assert quiet.units == [victim]
    assert 5_000.0 - victim.hp == cards[name].damage


def test_a_shield_does_not_keep_a_spirit_alive(quiet, cards):
    spirit = spawn_unit(quiet, cards["ice_spirit"], Side.BOTTOM, 9.0, 12.0)
    spirit.shield_hp = 500.0
    spawn_unit(quiet, dummy_stats(), Side.TOP, 9.0, 13.0)
    run(quiet, 2.0)
    assert spirit not in quiet.units


def test_ice_spirit_holds_what_it_hits_for_a_moment(quiet, cards):
    near, far = (spawn_unit(quiet, cards["knight"], Side.TOP, x, 13.0) for x in (9.0, 14.0))
    beside = spawn_unit(quiet, cards["knight"], Side.TOP, 10.0, 13.0)
    spirit = spawn_unit(quiet, cards["ice_spirit"], Side.BOTTOM, 9.0, 11.5)
    for _ in until_gone(quiet, spirit):
        hit_at = quiet.time
    held = hit_at + cards["ice_spirit"].hit_stun
    assert [u.frozen_until for u in (near, beside, far)] == [
        pytest.approx(held), pytest.approx(held), 0.0]


def test_a_short_stun_does_not_end_a_long_freeze(quiet, cards):
    knight = spawn_unit(quiet, cards["knight"], Side.TOP, 9.0, 13.0)
    knight.frozen_until = 8.0
    spawn_unit(quiet, cards["ice_spirit"], Side.BOTTOM, 9.0, 11.5)
    run(quiet, 2.0)
    assert knight.hp < knight.stats.hp and knight.frozen_until == 8.0


# --------------------------------------------------------- what comes on death


@pytest.mark.parametrize("name, hp, hit, cost", [
    ("tombstone", 250, None, 3), ("furnace", 343, 84.5, 4), ("goblin_hut", 557, None, 4),
    ("barbarian_hut", 550, None, 6), ("goblin_cage", 368, None, 4),
    ("goblin_drill", 820, None, 4), ("skeleton_barrel", 208, 64, 3),
    ("goblin_brawler", 529, 159, 4), ("fire_spirits", 84, 84, 1), ("heal_spirit", 101.5, 52, 1),
    ("elixir_golem", 740, 120, 3), ("elixir_golemite", 360, 60, 1), ("elixir_blob", 170, 30, 1)])
def test_what_they_hold_and_how_hard_they_hit(name, hp, hit, cost):
    """The numbers of the table that scripts/sync_card_stats.py does not compare, with
    Supercell's changes since."""
    card = read_cards()[name]
    assert (card.hp, card.cost) == (hp, cost)
    assert hit in (None, card.damage, card.death_damage)


def test_elixir_golem_falls_apart_twice_and_pays_the_enemy_four(quiet, cards):
    enemy = quiet.players[Side.TOP]
    for player in quiet.players.values():
        player.regen_interval = 1e9
        player.elixir = 0.0
    spawn_unit(quiet, cards["elixir_golem"], Side.BOTTOM, 9.0, 10.0)
    parts, paid = [], []
    for _ in range(3):
        for u in quiet.units:
            assert u.stats.targets == TargetType.BUILDINGS_ONLY
            u.hp = 0.0
        quiet.tick()
        parts.append(dict(Counter(u.stats.name for u in quiet.units)))
        paid.append(round(enemy.elixir, 3))
    assert parts == [{"elixir_golemite": 2}, {"elixir_blob": 4}, {}]
    assert paid == [1.0, 2.0, 4.0]
    assert quiet.players[Side.BOTTOM].elixir == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("name, unit, count", [
    ("goblin_giant", "spear_goblins", 2), ("night_witch", "bats", 1),
    ("golem", "golemite", 2), ("lava_hound", "lava_pup", 6)])
def test_what_a_fallen_troop_leaves(quiet, cards, name, unit, count):
    fallen = spawn_unit(quiet, cards[name], Side.TOP, 9.0, 20.0)
    fallen.hp = 0.0
    quiet.tick()
    assert Counter(u.stats.name for u in quiet.units) == {unit: count}


def test_the_last_ones_may_come_nearer_or_later_than_the_waves(quiet, cards):
    drill = spawn_unit(quiet, cards["goblin_drill"], Side.TOP, 9.0, 20.0)
    drill.hp = 0.0
    quiet.tick()
    assert [abs(u.x - 9.0) for u in quiet.units] == [0.5, 0.5]
    assert [u.deployed_at + u.stats.deploy_time for u in quiet.units] == [pytest.approx(0.5)] * 2


@pytest.mark.parametrize("name, away", [("golem", 1.5), ("lava_hound", 2.5)])
def test_they_appear_well_away_from_where_it_fell(quiet, cards, name, away):
    """So no Zap takes all the Pups of a Lava Hound at once."""
    fallen = spawn_unit(quiet, cards[name], Side.TOP, 9.0, 20.0)
    fallen.hp = 0.0
    quiet.tick()
    assert [math.dist((u.x, u.y), (9.0, 20.0)) for u in quiet.units] == \
        [pytest.approx(away)] * cards[name].death_spawn_count


@pytest.mark.parametrize("x, y, bank", [(9.0, 15.4, 14.9), (9.0, 16.6, 17.1), (3.5, 16.0, 16.0)])
def test_nobody_is_left_in_the_river(quiet, cards, x, y, bank):
    ram = spawn_unit(quiet, cards["battle_ram"], Side.BOTTOM, x, y)
    ram.hp = 0.0
    quiet.tick()
    assert [u.y for u in quiet.units] == [pytest.approx(bank)] * 2


def test_bats_may_be_left_over_the_river(quiet, cards):
    witch = spawn_unit(quiet, cards["night_witch"], Side.TOP, 9.0, 17.5)
    witch.hp = 0.0
    quiet.tick()
    bat, = quiet.units
    assert bat.y == pytest.approx(17.0), "half a tile ahead, not 1.5 like those she calls"


@pytest.mark.parametrize("name, each", [
    ("skeleton_army", 3 / 15), ("goblin_gang", 3 / 6), ("miner", 3),    # cards themselves
    ("goblin_barrel", 3 / 3), ("goblin_barrel_evo", 3 / 4), ("graveyard", 5 / 12),
    ("barbarian_barrel", 5 / 5), ("royal_delivery", 7 / 6),     # its damage has a price too
    ("tombstone", 0), ("barbarian_hut", 0)])    # paid with the building
def test_a_brought_unit_counts_for_what_was_paid_for_it(quiet, cards, name, each):
    play(quiet, cards, Side.BOTTOM, name, 9.0, 12.0)
    standing = {u.id for u in quiet.units if u.is_building}
    assert {u.elixir_paid for u in quiet.units if u.id in standing} <= {cards[name].cost}
    run(quiet, 12.0)
    ledger = [u.elixir_paid for u in quiet.units if u.id not in standing]
    assert ledger and ledger == [pytest.approx(each)] * len(ledger)


# --------------------------------------------------------------- other effects


def test_goblin_gang_is_three_of_each(quiet, cards):
    events = play(quiet, cards, Side.TOP, "goblin_gang", 9.0, 8.0)
    front = [u for u in quiet.units if u.stats.name == "goblin_gang"]
    back = [u for u in quiet.units if u.stats.name == "spear_goblins"]
    assert (len(front), len(back)) == (3, 3)
    assert min(u.y for u in back) > min(u.y for u in front), "the throwers stand behind"
    assert sum(e["type"] == "spawn" for e in events) == 6


@BOTH_SIDES
def test_rascals_are_a_boy_with_two_girls_behind_him(quiet, cards, side):
    events = play(quiet, cards, side, "rascals", 9.0, 8.0)
    boy, *girls = quiet.units
    assert [u.stats.name for u in quiet.units] == ["rascals", "rascal_girl", "rascal_girl"]
    assert all(seen_from(side, g.y) < 8.0 < seen_from(side, boy.y) for g in girls)
    assert boy.x == 9.0 and sorted(g.x - 9.0 for g in girls) == pytest.approx([-1.5, 1.5], abs=0.01)
    assert sum(u.elixir_paid for u in quiet.units) == pytest.approx(cards["rascals"].cost)
    assert boy.elixir_value == boy.elixir_paid, "a third of the card, not all of it"
    assert sum(e["type"] == "spawn" for e in events) == 3


@BOTH_SIDES
def test_the_doctor_walks_behind_his_monster(quiet, cards, side):
    play(quiet, cards, side, "goblinstein", 9.0, 8.0)
    monster, doctor = quiet.units
    assert (monster.stats.name, doctor.stats.name) == ("goblinstein", "goblinstein_doctor")
    assert monster.stats.targets == TargetType.BUILDINGS_ONLY and monster.is_hero
    assert seen_from(side, doctor.y) < seen_from(side, monster.y) and monster.x == doctor.x
    assert not doctor.is_hero, "the ability is there once"


def test_half_of_a_cannon_cart_goes_on_standing(quiet, cards):
    """Its wheels are off at half of its health: 1809 at level 11."""
    cart = spawn_unit(quiet, cards["cannon_cart"], Side.BOTTOM, 9.0, 8.0)
    cart.hp = 0.0
    quiet.tick()
    cannon, = quiet.units
    assert cannon.is_building and (cannon.x, cannon.y) == (9.0, 8.0)
    assert int((cart.stats.hp + cannon.stats.hp) * 2.56) == 1809
    victim = spawn_unit(quiet, dummy_stats(), Side.TOP, 9.0, 13.0)
    run(quiet, 1.0)
    assert victim.hp < 1_000_000.0, "it shoots on nearly at once"
    run(quiet, 28.5)
    assert cannon in quiet.units
    run(quiet, 1.5)
    assert cannon not in quiet.units, "but no longer than 30 seconds"


def test_elixir_collector_pays_eight(quiet, cards):
    owner, enemy = quiet.players[Side.BOTTOM], quiet.players[Side.TOP]
    spawn_unit(quiet, cards["elixir_collector"], Side.BOTTOM, 9.0, 5.0).expires_at = 110.0
    quiet.units[0].deployed_at = 0.0
    for player in (owner, enemy):
        player.regen_interval = 1e9
        player.elixir = 0.0
    paid = []
    for _ in range(1150):
        before, now = owner.elixir, round(quiet.time, 1)
        quiet.tick()
        paid += [now] * round(owner.elixir - before)
    assert paid == [16.0, 31.0, 46.0, 61.0, 76.0, 91.0, 106.0, 110.0]
    assert enemy.elixir == pytest.approx(0.0, abs=1e-6)


def test_a_full_bar_cannot_take_more_elixir(quiet, cards):
    owner = quiet.players[Side.BOTTOM]
    owner.elixir, owner.regen_interval = owner.elixir_max - 0.25, 1e9
    spawn_unit(quiet, cards["elixir_collector"], Side.BOTTOM, 9.0, 5.0).hp = 0.0
    events = quiet.tick()
    assert owner.elixir == owner.elixir_max
    assert owner.leaked == pytest.approx(0.75)
    assert [e["amount"] for e in events if e["type"] == "leak"] == [pytest.approx(0.75)]


@pytest.mark.parametrize("name, unit", [
    ("tombstone", "skeletons"), ("goblin_gang", "spear_goblins"),
    ("goblin_barrel", "goblins"), ("graveyard", "skeletons")])
def test_brought_units_take_their_level_from_the_same_table(name, unit):
    cards, arena = scaled_tables(level=11)
    deck = [cards[n] for n in ("tombstone", "knight", "archers", "giant", "goblins")]
    engine = BattleEngine(deck, list(deck), arena, cards=cards)
    play(engine, cards, Side.BOTTOM, name, 9.0, 8.0)
    run(engine, 4.0)
    brought = [u for u in engine.units if u.stats.name == unit]
    assert brought and {u.hp for u in brought} == {cards[unit].hp}
    assert cards[unit].hp > load_cards()[unit].hp


def test_two_decks_full_of_such_cards_do_not_flood_the_board(cards, arena):
    decks = [[cards[n] for n in names] for names in (
        ("witch", "tombstone", "goblin_hut", "furnace", "barbarian_hut", "night_witch",
         "goblin_barrel", "graveyard"),
        ("goblin_drill", "skeleton_army", "goblin_gang", "battle_ram", "goblin_cage",
         "skeleton_barrel", "witch", "graveyard"))]
    engine = BattleEngine(*decks, arena, seed=5, cards=cards)
    bots = {side: GenericChampionBot() for side in Side}
    most = 0
    while engine.result == MatchResult.ONGOING:
        assert engine.time < 301.0
        for side, bot in bots.items():
            action = bot.decide(engine, side)
            if action is not None:
                engine.play_card(side, action.slot, action.x, action.y)
        for _ in range(5):
            engine.tick()
        most = max(most, len(engine.units))
    assert 10 < most < 80


def test_a_misspelt_unit_is_refused(tmp_path):
    text = (CONFIG_DIR / "cards.yaml").read_text()
    for wrong in ("gobblins", "fireball"):          # nothing, and no unit
        path = tmp_path / f"{wrong}.yaml"
        path.write_text(text.replace("  spawn: goblins\n", f"  spawn: {wrong}\n", 1))
        with pytest.raises(ValueError, match=f"goblin_.*spawn is '{wrong}'"):
            load_cards(path)


@pytest.mark.parametrize("field, unit", [("second_unit", "spear_goblins"),
                                         ("death_spawn", "golemite")])
def test_so_is_one_in_any_other_field(tmp_path, field, unit):
    path = tmp_path / "cards.yaml"
    path.write_text((CONFIG_DIR / "cards.yaml").read_text().replace(
        f"  {field}: {unit}\n", f"  {field}: nobody\n", 1))
    with pytest.raises(ValueError, match=f"{field} is 'nobody'"):
        load_cards(path)


def test_a_spell_needs_damage_or_units(cards):
    for without in ({"spell_damage": 0.0}, {"spawn": ""}):
        with pytest.raises(ValueError, match="spell needs"):
            replace(cards["fireball" if "spell_damage" in without else "graveyard"], **without)


@BOTH_SIDES
@pytest.mark.parametrize("name", ["graveyard", "goblin_barrel", "goblin_drill"])
def test_a_bot_brings_its_units_to_the_weakest_tower(cards, arena, side, name):
    engine = make_engine(cards, arena)
    player = engine.players[side]
    force_hand(player, cards, [name, "knight", "archers", "musketeer"])
    player.elixir = 10.0
    left, right, king = engine.towers_of(side.other)
    right.hp -= 100.0
    king.hp = 1.0
    beside = 3.0 if name == "goblin_drill" else 0.0     # nobody comes up on top of a tower
    action = GenericChampionBot().decide(engine, side)
    assert (action.slot, action.x, action.y) == (0, right.x - beside, right.y)
    assert engine.legal_deploy(side, cards[name], action.x, action.y)
    left.hp = right.hp = 0.0
    action = GenericChampionBot().decide(engine, side)
    assert (action.x, action.y) == (king.x - beside, king.y)
    assert engine.legal_deploy(side, cards[name], action.x, action.y)


@BOTH_SIDES
@pytest.mark.parametrize("name", ["tombstone", "witch", "barbarian_barrel", "royal_delivery"])
def test_a_bot_keeps_the_others_on_its_own_side(cards, arena, side, name):
    engine = make_engine(cards, arena)
    player = engine.players[side]
    force_hand(player, cards, [name, "knight", "archers", "musketeer"])
    player.elixir = 10.0
    action = GenericChampionBot().decide(engine, side)
    assert action is None or engine.legal_deploy(side, player.hand[action.slot], action.x, action.y)
