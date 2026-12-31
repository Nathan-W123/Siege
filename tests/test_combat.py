import math

import pytest

from src.simulator import combat
from src.simulator.constants import Side
from src.simulator.entities import PendingSpell
from tests.conftest import dummy_stats, make_engine, scaled_tables, slot_of, spawn_unit


def test_dps_matches_hit_speed_with_initial_cooldown(cards, arena):
    eng = make_engine(cards, arena)
    # Mid-arena spot chosen to be outside every tower's range.
    knight = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 13.5)
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 14.4)  # in melee reach
    seconds = 22.0
    for _ in range(int(seconds / arena.dt)):
        eng.tick()
    expected_hits = math.floor(seconds / knight.stats.hit_speed)
    assert bag.hp == pytest.approx(1_000_000.0 - expected_hits * knight.stats.damage)


def test_splash_hits_radius_not_outside(cards, arena):
    eng = make_engine(cards, arena)
    valk = spawn_unit(eng, cards["valkyrie"], Side.BOTTOM, 9.0, 10.0)
    primary = spawn_unit(eng, dummy_stats("bag1"), Side.TOP, 9.0, 11.0)
    close = spawn_unit(eng, dummy_stats("bag2"), Side.TOP, 10.0, 11.5)   # within 2.0
    far = spawn_unit(eng, dummy_stats("bag3"), Side.TOP, 9.0, 16.0)      # outside
    events = []
    combat.apply_attack(valk, primary, eng.units_of(Side.TOP), events)
    dmg = valk.stats.damage
    assert primary.hp == 1_000_000.0 - dmg
    assert close.hp == 1_000_000.0 - dmg
    assert far.hp == 1_000_000.0


def test_ground_splash_does_not_hit_air(cards, arena):
    eng = make_engine(cards, arena)
    valk = spawn_unit(eng, cards["valkyrie"], Side.BOTTOM, 9.0, 10.0)
    primary = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 11.0)
    flyer = spawn_unit(eng, cards["minions"], Side.TOP, 9.5, 11.0)
    events = []
    combat.apply_attack(valk, primary, eng.units_of(Side.TOP), events)
    assert flyer.hp == cards["minions"].hp


def test_a_princess_hits_all_within_two_tiles_of_her_target(arena):
    """Flyers too. In the table her damage is on one of five arrows, where the sync script
    does not look. There it is 140 at level 9, at which she begins, in the game 139 by now."""
    cards, _ = scaled_tables(level=9)
    eng = make_engine(cards, arena)
    princess = spawn_unit(eng, cards["princess"], Side.BOTTOM, 9.0, 10.0)
    bags = [spawn_unit(eng, dummy_stats(f"bag{x}", flying=x == 10.9), Side.TOP, x, 18.5)
            for x in (9.0, 10.9, 12.0)]
    combat.apply_attack(princess, bags[0], eng.units_of(Side.TOP), [])
    assert [1_000_000.0 - bag.hp for bag in bags] == [139, 139, 0]


def test_spell_delay_and_tower_multiplier(cards, arena):
    fb = cards["fireball"]
    eng = make_engine(cards, arena, deck=[fb] * 8)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == "princess_left")
    eng.play_card(Side.BOTTOM, 0, tower.x, tower.y)
    speed = fb.flight_speed * arena.walking_speed
    flight = math.dist(arena.king_pos, (tower.x, tower.y)) / speed
    for _ in range(int(flight / arena.dt)):
        eng.tick()
    assert tower.hp == tower.stats.hp  # not resolved yet
    eng.tick()
    eng.tick()
    assert tower.hp == pytest.approx(tower.stats.hp - fb.spell_damage * fb.tower_multiplier)


def test_spell_kills_units_full_damage(cards, arena):
    eng = make_engine(cards, arena)
    gob = spawn_unit(eng, cards["goblins"], Side.TOP, 9.0, 20.0)
    events = []
    spell = PendingSpell(side=Side.BOTTOM, x=9.0, y=20.0, radius=2.5, damage=325.0,
                         tower_multiplier=0.35, resolve_at=0.0, card_name="fireball")
    combat.resolve_spell(spell, eng.units_of(Side.TOP), eng.towers_of(Side.TOP), events)
    assert gob.hp <= 0
    deaths = [e for e in events if e["type"] == "death"]
    assert len(deaths) == 1
    assert deaths[0]["value"] == pytest.approx(cards["goblins"].cost / cards["goblins"].count)


@pytest.mark.parametrize("side", [Side.BOTTOM, Side.TOP])
def test_the_log_rolls_forward_through_its_lane(cards, arena, side):
    log = cards["log"]
    eng = make_engine(cards, arena, deck=[log] * 8)
    for tower in eng.towers:
        tower.activated = False
    forward = 1 if side == Side.BOTTOM else -1
    start = 10.0 if side == Side.BOTTOM else arena.height - 10.0

    def standing(dx, ahead, flying=False):
        return spawn_unit(eng, dummy_stats(flying=flying), side.other, 9.0 + dx, start + forward * ahead)

    hit = [standing(0.0, 0.0), standing(2.0, 5.0), standing(-2.0, 10.0)]
    missed = [standing(0.0, -2.0), standing(3.5, 5.0), standing(0.0, 11.5),
              standing(0.0, 5.0, flying=True)]
    eng.spells.append(eng.cast(side, log, 9.0, start))
    for _ in range(40):
        eng.tick()
    assert [u.hp for u in hit] == [1_000_000.0 - log.spell_damage] * 3
    assert [u.hp for u in missed] == [1_000_000.0] * 4


def test_the_log_reaches_the_princess_tower_from_the_bridge(cards, arena):
    log = cards["log"]
    eng = make_engine(cards, arena, deck=[log] * 8)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == "princess_left")
    with pytest.raises(ValueError, match="illegal deploy"):
        eng.play_card(Side.BOTTOM, 0, tower.x, tower.y)
    eng.play_card(Side.BOTTOM, 0, tower.x, 14.5)
    for _ in range(40):
        eng.tick()
    assert tower.hp == pytest.approx(tower.stats.hp - log.spell_damage * log.tower_multiplier)


def test_death_event_elixir_ledger(cards, arena):
    eng = make_engine(cards, arena)
    knight = spawn_unit(eng, cards["knight"], Side.TOP, 9.0, 20.0)
    events = []
    combat.damage_unit(knight, 10_000.0, events)
    assert events == [{"type": "death", "side": Side.TOP, "value": pytest.approx(3.0)}]


def test_building_expires_without_death_credit(cards, arena):
    eng = make_engine(cards, arena)
    cannon = spawn_unit(eng, cards["cannon"], Side.BOTTOM, 9.0, 10.0)
    cannon.expires_at = 1.0
    all_events = []
    for _ in range(15):
        all_events += eng.tick()
    assert cannon not in eng.units
    assert not any(e["type"] == "death" for e in all_events)


@pytest.mark.parametrize("first", list(Side))
@pytest.mark.parametrize("name", ["knight", "mini_pekka", "prince", "electro_wizard", "zappies",
                                  "dart_goblin", "night_witch"])
def test_whoever_was_there_first_has_no_advantage(cards, arena, name, first):
    """The same card on both sides at mirrored places: neither comes off better, although
    one of them is always first in line."""
    engine = make_engine(cards, arena)
    for side in (first, first.other):
        engine.spawn_units(cards[name], side, 9.0, 12.0 if side == Side.BOTTOM else 20.0)
    met = False
    for _ in range(250):
        engine.tick()
        left = [sum(u.hp for u in engine.units_of(side)) for side in Side]
        towers = [sum(t.hp for t in engine.towers_of(side)) for side in Side]
        met |= left[0] < cards[name].hp * cards[name].count
        assert left[0] == pytest.approx(left[1]) and towers[0] == pytest.approx(towers[1])
    assert met
