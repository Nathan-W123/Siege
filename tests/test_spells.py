"""What spells do, by the public card table of the game (docs/SIM_FIDELITY.md,
"Spells"): how often and whom they hit, whom they slow, drag and push.
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from src.agent.obs_layout import SPELL_CHANNELS, encode_spatial
from src.bots.base import spell_value
from src.simulator import mechanics, movement
from src.simulator.constants import Side
from src.simulator.targeting import dist
from tests.conftest import dummy_stats, make_engine, scaled_tables, spawn_unit

BOTH_SIDES = pytest.mark.parametrize("side", list(Side), ids=lambda s: s.name.lower())


@pytest.fixture()
def quiet(cards, arena):
    """An engine whose towers do not shoot."""
    engine = make_engine(cards, arena)
    for t in engine.towers:
        t.activated = False
    return engine


def seen_from(side, y):
    """`y` as the bottom player would count it, for either side."""
    return y if side == Side.BOTTOM else 32.0 - y


def cast(engine, name, x, y, side=Side.BOTTOM):
    """Cast a spell at (x, y) as `side` sees the board."""
    engine.spells.append(engine.cast(side, engine.cards[name], x, seen_from(side, y)))
    return engine.spells[-1]


def standing(engine, x, y, side=Side.TOP, **stats):
    """Somebody who only stands there."""
    return spawn_unit(engine, dummy_stats(**stats), side, x, y)


def run(engine, seconds):
    for _ in range(round(seconds / engine.arena.dt)):
        engine.tick()


def losses(engine, body, seconds=12.0):
    """(seconds since now, health lost) for every tick that costs `body` health."""
    start, out = engine.time, []
    while engine.time < start + seconds:
        now, health = engine.time, body.hp
        engine.tick()
        if body.hp < health:
            out.append((round(now - start, 1), pytest.approx(health - body.hp)))
    return out


def tower_of(engine, side, kind="princess_left"):
    return next(t for t in engine.towers if t.side == side and t.kind == kind)


# ------------------------------------------------------------ how often and whom

# How often a spell hurts one that stays in it, and what a tower takes of what a troop takes:
# Supercell's numbers of December 2026 for level 11. Those of Poison, Tornado and Goblin Curse
# are the whole ones of level 1 behind the 20 of 92, 23 of 84 and 10 of 35 at level 11.
HITS = {"arrows": (3, 75 / 366), "earthquake": (3, 147 / 246), "poison": (8, 8 / 36),
        "tornado": (1, 9 / 33), "lightning": (1, 265 / 1056), "freeze": (1, 37 / 148),
        "zap": (1, 48 / 192), "giant_snowball": (1, 45 / 179), "rage": (1, 45 / 179),
        "fireball": (1, 159 / 689), "rocket": (1, 342 / 1484), "log": (1, 35 / 268),
        "vines": (4, 14 / 60), "goblin_curse": (6, 4 / 14)}


@pytest.mark.parametrize("name", HITS)
def test_what_a_spell_does_in_all(quiet, cards, name):
    hits, share = HITS[name]
    tower = tower_of(quiet, Side.TOP)
    victim = standing(quiet, tower.x + 1.0, tower.y)
    cast(quiet, name, tower.x, tower.y)
    run(quiet, 12.0)
    assert victim.stats.hp - victim.hp == pytest.approx(hits * cards[name].spell_damage)
    assert tower.stats.hp - tower.hp == pytest.approx(
        hits * share * cards[name].spell_damage, rel=2e-3)


def test_arrows_come_in_three_waves(quiet, cards):
    victim = standing(quiet, 9.0, 10.0)
    spell = cast(quiet, "arrows", 9.0, 10.0)
    spell.resolve_at = 0.0
    wave = cards["arrows"].spell_damage
    assert losses(quiet, victim) == [(0.0, wave), (0.2, wave), (0.4, wave)]


def test_lightning_strikes_the_three_with_the_most_health(quiet, cards):
    tower = tower_of(quiet, Side.TOP)
    health = {"giant": 6_000.0, "knight": 5_000.0, "archer": 900.0, "goblin": 800.0}
    around = [standing(quiet, tower.x + dx, tower.y - 1.5, name=name, hp=hp)
              for dx, (name, hp) in zip((-1.5, -0.5, 0.5, 1.5), health.items())]
    around[3].shield_hp = 5_000.0      # counts as well, and makes it the second
    tower.hp = 5_500.0
    cast(quiet, "lightning", tower.x, tower.y - 1.0)
    order, stunned = [], set()
    for _ in range(20):
        now, before = quiet.time, [b.hp + getattr(b, "shield_hp", 0.0) for b in (*around, tower)]
        quiet.tick()
        after = [b.hp + getattr(b, "shield_hp", 0.0) for b in (*around, tower)]
        order += [(round(now, 1), i) for i, (a, b) in enumerate(zip(before, after)) if b < a]
        stunned |= {i for i, b in enumerate((*around, tower)) if b.frozen_until > 0}
    # 0.46 s apart: the Giant, the one with a shield, the tower.
    assert order == [(0.5, 0), (1.0, 3), (1.4, 4)]
    assert stunned == {0, 3, 4}


def test_vines_hold_the_three_with_the_most_health(quiet, cards):
    """For as long as they hurt, and nobody who comes later."""
    hit = cards["vines"].spell_damage
    three = [standing(quiet, 9.0 + dx, 10.0, name=f"bag{dx}", hp=5_000.0) for dx in (-1, 0, 1)]
    fourth = standing(quiet, 9.0, 11.0, hp=4_000.0)
    cast(quiet, "vines", 9.0, 10.0).resolve_at = 0.0
    run(quiet, 0.3)
    late = standing(quiet, 9.0, 9.0, hp=9_000.0)
    while quiet.time < 1.95:
        assert all(u.frozen_until >= quiet.time - 1e-6 for u in three), "without a gap"
        quiet.tick()
    assert [5_000.0 - u.hp for u in three] == [4 * hit] * 3
    assert [u.frozen_until for u in three] == [pytest.approx(2.0)] * 3
    assert (fourth.hp, late.hp, fourth.frozen_until, late.frozen_until) == (4_000, 9_000, 0, 0)


@pytest.mark.parametrize("name", ["earthquake", "log"])
def test_what_stays_on_the_ground_spares_flyers(quiet, name):
    flyer = standing(quiet, 9.0, 10.0, flying=True)
    walker = standing(quiet, 9.0, 11.0)
    cast(quiet, name, 9.0, 10.0)
    run(quiet, 5.0)
    assert flyer.hp == flyer.stats.hp and walker.hp < walker.stats.hp


def test_an_earthquake_shakes_buildings_hardest(quiet, cards):
    cannon = spawn_unit(quiet, cards["cannon"], Side.TOP, 9.0, 10.0, hp=10_000.0)
    cast(quiet, "earthquake", 9.0, 10.0)
    second = 3.5 * cards["earthquake"].spell_damage
    assert losses(quiet, cannon) == [(1.0, second), (2.0, second), (3.0, second)]


@pytest.mark.parametrize("many, each, tower_loses", [(0, 0, 97), (1, 335, 51), (3, 335, 51),
                                                     (4, 168, 35), (6, 168, 35)])
def test_void_does_less_the_more_it_hits(arena, many, each, tower_loses):
    """Three strikes, with the damage that Supercell gives for level 11. A tower counts too."""
    cards, arena = scaled_tables(11)
    engine = make_engine(cards, arena)
    engine.cards = cards
    tower = tower_of(engine, Side.TOP)
    tower.activated = False
    crowd = [standing(engine, tower.x + i / 2 - 1, tower.y - 1.5, hp=9_000.0) for i in range(many)]
    cast(engine, "void", tower.x, tower.y - 1.0)
    assert losses(engine, tower, 5.0) == [
        (second, pytest.approx(tower_loses, abs=1)) for second in (0.8, 1.8, 2.8)]
    assert all(9_000 - u.hp == pytest.approx(3 * each, abs=3) for u in crowd)


def test_void_hits_the_last_one_with_all_its_might(quiet, cards):
    void = cards["void"]
    frail = standing(quiet, 9.0, 11.0, hp=1.0)
    giant = standing(quiet, 10.0, 11.0, hp=9_000.0)
    cast(quiet, "void", 9.5, 11.0)
    shared = void.spell_damage * void.crowd_stages[0][1]
    assert losses(quiet, giant) == [(0.8, shared), (1.8, void.spell_damage),
                                    (2.8, void.spell_damage)]
    assert frail.hp <= 0


# ----------------------------------------------------------------------- flight


@BOTH_SIDES
@pytest.mark.parametrize("name, speed", [("fireball", 600), ("rocket", 350), ("arrows", 1100),
                                         ("giant_snowball", 800), ("goblin_barrel", 400)])
@pytest.mark.parametrize("x, y", [(3.5, 25.5), (9.0, 8.0)])
def test_a_spell_flies_from_the_king_tower(quiet, cards, arena, side, name, speed, x, y):
    """At the speed of the card table, by the measure that fits walking troops."""
    spell = cast(quiet, name, x, y, side)
    way = dist(*arena.king_pos, x, y)
    assert spell.resolve_at == pytest.approx(way / (speed / 60 * 1.17), abs=0.001)


def test_both_players_see_a_spell_on_its_way(quiet, cards, arena):
    cast(quiet, "rocket", 3.5, 25.5)
    seen = []
    while quiet.time < 5.0:
        quiet.tick()
        mine, theirs = (encode_spatial(quiet, side) for side in Side)
        seen.append((mine[SPELL_CHANNELS[0]].max() > 0, theirs[SPELL_CHANNELS[1]].max() > 0))
    way = dist(*arena.king_pos, 3.5, 25.5)
    ticks = math.ceil(way / (350 / 60 * 1.17) / arena.dt)
    assert seen == [(True, True)] * ticks + [(False, False)] * (len(seen) - ticks)


# --------------------------------------------------------------------- rolling


@BOTH_SIDES
def test_the_log_rolls_on_at_its_speed(quiet, cards, side):
    """200 tiles a minute, after half a second in the air, and everybody once."""
    at = {tiles: standing(quiet, 9.0, seen_from(side, 4.0 + tiles), side.other)
          for tiles in (0.0, 3.0, 6.0, 10.0)}
    cast(quiet, "log", 9.0, 4.0, side)
    met = {}
    while quiet.time < 5.0:
        now, health = quiet.time, {tiles: u.hp for tiles, u in at.items()}
        quiet.tick()
        met |= {(tiles, round(now, 1)): health[tiles] - u.hp
                for tiles, u in at.items() if u.hp < health[tiles]}
    # Its front is 0.6 tiles before its middle, and they are half a tile thick.
    for (tiles, now), lost in met.items():
        assert now == pytest.approx(0.5 + max(tiles - 1.1, 0.0) / (200 / 60), abs=0.11)
        assert lost == cards["log"].spell_damage
    assert [tiles for tiles, _ in met] == list(at)


def test_one_can_step_out_of_the_way_of_the_log(quiet):
    quick, late = standing(quiet, 9.0, 12.0), standing(quiet, 14.0, 7.0)
    cast(quiet, "log", 9.0, 4.0)
    run(quiet, 2.0)
    quick.x, late.x = 14.0, 9.0         # one leaves, and one comes when it is over there
    run(quiet, 3.0)
    assert (quick.hp, late.hp) == (quick.stats.hp, late.stats.hp)


# ------------------------------------------------------------------------- slow


@pytest.mark.parametrize("name, seconds, walk, hits", [
    ("poison", 9.0, 0.85, 1.0),         # a second longer than it hurts
    ("goblin_curse", 7.0, 0.85, 1.0),
    ("earthquake", 3.1, 0.5, 1.0),      # hardly longer
    ("giant_snowball", 3.0, 0.7, 0.7)])
def test_a_spell_slows_whom_it_hits(quiet, name, seconds, walk, hits):
    victim = standing(quiet, 9.0, 10.0)
    cast(quiet, name, 9.0, 10.0).resolve_at = 0.0
    while quiet.time < 10.0:
        quiet.tick()
        slowed = quiet.time < seconds - 1e-6
        assert mechanics.walk_pace(victim, quiet.time) == pytest.approx(walk if slowed else 1.0)
        assert mechanics.hit_pace(victim, quiet.time) == pytest.approx(hits if slowed else 1.0)


def test_the_end_of_one_earthquake_does_not_free_from_the_next(quiet):
    victim = standing(quiet, 9.0, 10.0)
    for start in (0.0, 1.9):
        cast(quiet, "earthquake", 9.0, 10.0).resolve_at = start
    while quiet.time < 4.8:
        quiet.tick()
        assert mechanics.walk_pace(victim, quiet.time) == 0.5


def test_a_freeze_lasts_three_and_a_half_seconds_and_no_push_ends_it(quiet):
    victim = standing(quiet, 9.0, 10.0)
    cast(quiet, "freeze", 9.0, 10.0)
    quiet.tick()
    mechanics.push_back(quiet, victim, 9.0, 9.0, 1.0)
    assert victim.y == pytest.approx(11.0)
    assert victim.frozen_until == pytest.approx(3.5)


# ------------------------------------------------------------------------- Rage


@pytest.mark.parametrize("name", ["knight", "lumberjack"])
def test_in_a_rage_one_walks_and_hits_faster_but_not_harder(quiet, cards, name):
    """A Lumberjack's wait of 0.8 s ends within a tick then, which must not cost him the rest."""
    calm, raged = (spawn_unit(quiet, cards[name], Side.BOTTOM, x, 8.0) for x in (3.5, 14.5))
    raged.raged_until = 60.0
    run(quiet, 2.0)
    assert raged.y - 8.0 == pytest.approx(1.3 * (calm.y - 8.0))

    victims = [standing(quiet, knight.x, knight.y + 1.5) for knight in (calm, raged)]
    run(quiet, 24.0)
    hits, more_hits = ((v.stats.hp - v.hp) / cards[name].damage for v in victims)
    assert more_hits == pytest.approx(1.3 * hits, abs=1.0)
    assert more_hits == round(more_hits), "each of them as hard as ever"


@BOTH_SIDES
def test_a_rage_works_on_all_of_ones_own(quiet, cards, side):
    """Buildings let their units out sooner in it, and towers shoot faster."""
    hut = quiet.spawn_units(cards["tombstone"], side, 5.5, seen_from(side, 7.0))[0]
    tower = tower_of(quiet, side)
    cast(quiet, "rage", 4.5, 7.0, side)
    waves = []
    while quiet.time < 5.0:
        if any(e["type"] == "wave" for e in quiet.tick()):
            waves.append(round(quiet.time, 1))
            assert mechanics.hit_pace(hut, quiet.time) == 1.3 or len(waves) == 1
        assert (mechanics.hit_pace(tower, quiet.time) == 1.3) == (quiet.time > 0.55)
    first, second = waves
    assert second - first == pytest.approx(cards["tombstone"].spawn_interval / 1.3, abs=0.11)


def test_a_rage_stays_for_a_second_on_who_leaves_it(quiet, cards):
    runner = standing(quiet, 9.0, 10.0, Side.BOTTOM)
    cast(quiet, "rage", 9.0, 10.0)
    run(quiet, 1.0)
    runner.y, left = 20.0, quiet.time
    while mechanics.walk_pace(runner, quiet.time) > 1.0:
        assert quiet.time < 5.0
        quiet.tick()
    assert quiet.time - left == pytest.approx(1.0, abs=0.31)


@pytest.mark.parametrize("thrown, lasts", [(True, 4.5), (False, 5.5)], ids=["card", "lumberjack"])
def test_a_lumberjacks_rage_lasts_a_second_longer(quiet, cards, thrown, lasts):
    """His did not lose what the spell lost in August 2025."""
    friend = standing(quiet, 9.0, 10.0, Side.BOTTOM)
    if thrown:
        cast(quiet, "rage", 9.0, 10.0)
    else:
        spawn_unit(quiet, cards["lumberjack"], Side.BOTTOM, 9.0, 10.0).hp = 0.0
    raged = 0.0
    while quiet.time < 9.0:
        quiet.tick()
        raged += quiet.arena.dt * (mechanics.hit_pace(friend, quiet.time) > 1.0)
    assert raged == pytest.approx(lasts, abs=0.31)


@BOTH_SIDES
@pytest.mark.parametrize("name", ["lumberjack", "lumberjack_evo"])
def test_a_lumberjack_leaves_a_rage_where_he_falls(quiet, cards, side, name):
    friend = standing(quiet, 9.0, seen_from(side, 12.0), side)
    foe = standing(quiet, 9.0, seen_from(side, 14.0), side.other)
    spawn_unit(quiet, cards[name], side, 9.0, seen_from(side, 13.0)).hp = 0.0
    run(quiet, 0.5)
    assert mechanics.hit_pace(friend, quiet.time) == 1.0, "the bottle still falls"
    run(quiet, 0.2)
    assert mechanics.hit_pace(friend, quiet.time) == 1.3
    assert mechanics.hit_pace(foe, quiet.time) == 1.0
    assert foe.stats.hp - foe.hp == pytest.approx(cards["rage"].spell_damage)
    run(quiet, 6.5)
    assert mechanics.hit_pace(friend, quiet.time) == 1.0


# ---------------------------------------------------------------------- Tornado


@BOTH_SIDES
@pytest.mark.parametrize("speed, way", [(1.0, 4.5), (0.75, 3.4), (2.0, 5.0)])
def test_a_tornado_drags_the_quick_further_than_the_slow(quiet, side, speed, way):
    """In all, and at most into its middle: "attract_percentage" 360 of the unit's speed."""
    victim = standing(quiet, 9.0, seen_from(side, 14.0), side.other, speed=speed)
    victim.frozen_until = 99.0         # it does not walk itself
    cast(quiet, "tornado", 9.0, 9.0, side)
    ways = []
    for _ in range(15):
        before = victim.y
        quiet.tick()
        ways.append(abs(victim.y - before))
    assert sum(ways) == pytest.approx(way, abs=0.05)
    assert max(ways) < 0.9, "it is dragged, not moved at once"


def test_a_tornado_leaves_buildings_and_who_is_still_being_placed(quiet, cards):
    cannon = spawn_unit(quiet, cards["cannon"], Side.TOP, 9.0, 12.0)
    placed = quiet.spawn_units(cards["knight"], Side.TOP, 7.0, 12.0)[0]
    placed.deployed_at = 1.0
    cast(quiet, "tornado", 9.0, 9.0)
    run(quiet, 1.5)
    assert (cannon.x, cannon.y, placed.x, placed.y) == (9.0, 12.0, 7.0, 12.0)


@pytest.mark.parametrize("x, flying, dry", [(9.0, False, True), (9.0, True, False), (3.5, False, False)])
def test_who_walks_is_not_dragged_into_the_water(quiet, arena, x, flying, dry):
    victim = standing(quiet, x, 17.5, speed=1.0, flying=flying)
    victim.frozen_until = 99.0
    cast(quiet, "tornado", x, 14.0)
    for _ in range(12):
        quiet.tick()
        assert not movement._in_the_water(victim, victim.x, victim.y, arena)
    assert (victim.y > 17.0) == dry


# ------------------------------------------------------------------- push-back


@BOTH_SIDES
@pytest.mark.parametrize("name, tiles", [("fireball", 1.0), ("rocket", 1.8), ("giant_snowball", 1.8),
                                         ("zap", 0.0), ("arrows", 0.0)])
def test_who_is_thrown_back_by_a_spell(quiet, cards, side, name, tiles):
    """Troops, away from its middle; no buildings, and not the heaviest of them."""
    def at(x, y, stats):
        return spawn_unit(quiet, stats, side.other, x, seen_from(side, y))

    light = at(9.0, 21.0, dummy_stats())
    beside = at(9.6, 20.8, dummy_stats(flying=True))
    heavy, building = at(8.0, 20.0, dummy_stats(steady=True)), at(10.0, 20.0, cards["cannon"])
    cast(quiet, name, 9.0, 20.0, side)
    run(quiet, 4.5)
    assert (light.x, seen_from(side, light.y)) == pytest.approx((9.0, 21.0 + tiles))
    assert (beside.x, seen_from(side, beside.y)) == pytest.approx(
        (9.6 + 0.6 * tiles, 20.8 + 0.8 * tiles))
    assert (heavy.x, building.x) == (8.0, 10.0)


@BOTH_SIDES
@pytest.mark.parametrize("tiles, seconds", [(0.7, 0.38), (1.0, 0.45), (1.8, 0.60)])
def test_who_stands_right_under_a_spell_flies_back_home(quiet, side, tiles, seconds):
    """And the further it is, the longer it takes."""
    victim = standing(quiet, 9.0, seen_from(side, 20.0), side.other)
    mechanics.push_back(quiet, victim, victim.x, victim.y, tiles)
    assert (victim.x, seen_from(side, victim.y)) == pytest.approx((9.0, 20.0 + tiles))
    assert victim.frozen_until == pytest.approx(seconds, abs=0.01)


def test_the_log_moves_even_the_heavy(quiet, cards):
    assert cards["pekka"].steady and not cards["knight"].steady
    for steady in (False, True):
        victim = standing(quiet, 9.0, 12.0, steady=steady)
        cast(quiet, "log", 9.0, 10.0)
        run(quiet, 4.0)
        assert victim.y == pytest.approx(12.7)
        victim.hp = 0.0


@pytest.mark.parametrize("x, y, from_y, ends", [
    (9.0, 17.2, 18.0, 17.1),            # not into the river
    (3.5, 17.2, 18.0, 16.2),            # but onto a bridge
    (9.0, 31.5, 31.0, 32.0)])           # nor off the board
def test_a_push_ends_at_the_water_and_at_the_edge(quiet, x, y, from_y, ends):
    victim = standing(quiet, x, y)
    mechanics.push_back(quiet, victim, x, from_y, 1.0)
    assert (victim.x, victim.y) == pytest.approx((x, ends), abs=0.011)


@pytest.mark.parametrize("loads_first", [False, True])
def test_who_is_pushed_strikes_anew_after_it(quiet, cards, loads_first):
    """Only Sparky goes on where she was."""
    stats = replace(cards["prince"], steady=False, loads_first=loads_first)
    prince = spawn_unit(quiet, stats, Side.TOP, 9.0, 10.0)
    victim = standing(quiet, 9.0, 8.9, Side.BOTTOM)
    prince.target_id, prince.charged, prince.cooldown = victim.id, True, 0.1
    mechanics.push_back(quiet, prince, 9.0, 9.0, 0.7)
    assert not prince.charged
    # 0.38 s until it has come to rest, and then the strike, or what is left of it.
    (when, lost), = losses(quiet, victim, 1.2)
    left = 0.1 if loads_first else stats.strike
    assert when == pytest.approx(0.38 + left, abs=0.11) and lost == cards["prince"].damage


def test_a_push_lets_an_inferno_start_over(quiet, cards):
    dragon = spawn_unit(quiet, cards["inferno_dragon"], Side.TOP, 9.0, 12.0)
    standing(quiet, 9.0, 10.0, Side.BOTTOM)
    run(quiet, 4.0)
    assert mechanics.ramp_multiplier(dragon) > 1.5
    mechanics.push_back(quiet, dragon, 9.0, 11.0, 1.0)
    assert mechanics.ramp_multiplier(dragon) == 1.0


# ------------------------------------------------------------------- the bots


def test_bots_count_all_that_a_spell_does(quiet, cards):
    """Not only its first wave, and of Lightning only the three that it strikes."""
    goblins = [spawn_unit(quiet, cards["goblins"], Side.TOP, 9.0 + dx, 10.0) for dx in (-1, 0, 1)]
    assert cards["arrows"].spell_damage < goblins[0].hp < 3 * cards["arrows"].spell_damage
    assert spell_value(quiet, Side.BOTTOM, cards["arrows"], 9.0, 10.0) == pytest.approx(
        3 * goblins[0].elixir_value)
    for dx in (-1, 0, 1):
        spawn_unit(quiet, cards["archers"], Side.TOP, 9.0 + dx, 11.0)
    assert spell_value(quiet, Side.BOTTOM, cards["lightning"], 9.0, 10.5) == pytest.approx(
        3 * cards["archers"].cost / cards["archers"].count)
