"""Unit-specific mechanics: charge, inferno ramp, stun resets, death effects,
tunnelling, and obstacle steering (#36).

These are the mechanics that change *which card a good player picks*, so each
test is written around the decision it enables rather than around the field
it sets.
"""
from __future__ import annotations

import pytest

from src.simulator import mechanics, movement, spell_effects
from src.simulator.constants import Side
from src.simulator.entities import PendingSpell
from src.simulator.targeting import dist
from tests.conftest import dummy_stats, force_hand, make_engine, slot_of, spawn_unit


def kings_only(engine):
    """Drop the princess towers.

    Tower range gates on *edge* distance (7.5 + both radii), so almost every
    mid-board tile is inside some tower's reach and stray tower fire quietly
    corrupts damage measurements. Kings start deactivated, so leaving only
    them gives a quiet arena while keeping the win-condition checks valid.
    """
    engine.towers = [t for t in engine.towers if t.is_king]
    return engine


# ------------------------------------------------------------------ charge


def test_charge_accumulates_over_distance_then_completes(cards):
    prince = _fake(cards["prince"])
    mechanics.advance_charge(prince, 2.0)
    assert not prince.charged
    mechanics.advance_charge(prince, 2.0)
    assert prince.charged


def test_non_charging_cards_never_charge(cards):
    knight = _fake(cards["knight"])
    mechanics.advance_charge(knight, 50.0)
    assert not knight.charged
    assert mechanics.attack_scale(knight) == 1.0


def test_blocked_movement_resets_a_banked_charge(cards):
    prince = _fake(cards["prince"])
    mechanics.advance_charge(prince, 3.0)
    assert prince.charge_progress == 3.0
    mechanics.break_charge(prince)
    assert prince.charge_progress == 0.0
    assert not prince.charged


def test_prince_charges_up_over_a_clear_run(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    prince = spawn_unit(eng, cards["prince"], Side.BOTTOM, 9.0, 5.0)
    spawn_unit(eng, dummy_stats(hp=50_000.0), Side.TOP, 9.0, 13.0)
    for _ in range(100):
        eng.tick()
        if prince.charged:
            break
    assert prince.charged
    assert prince.y > 5.0, "it charged by actually walking"


def test_charged_hit_lands_double_damage_and_spends_the_charge(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    prince = spawn_unit(eng, cards["prince"], Side.BOTTOM, 9.0, 6.0)
    bag = spawn_unit(eng, dummy_stats(hp=50_000.0), Side.TOP, 9.0, 7.5)
    prince.cooldown = 0.0
    prince.charged = True

    before = bag.hp
    eng.tick()
    assert before - bag.hp == pytest.approx(cards["prince"].damage * 2.0)
    assert not prince.charged, "a connected hit spends the charge"

    prince.cooldown = 0.0
    mid = bag.hp
    eng.tick()
    assert mid - bag.hp == pytest.approx(cards["prince"].damage)


def test_a_cheap_blocker_eats_the_charge(cards, arena):
    """The decision this exists for: a 1-elixir body in front of a Prince is
    a good trade *because* it absorbs the charged hit."""
    eng = kings_only(make_engine(cards, arena))
    prince = spawn_unit(eng, cards["prince"], Side.BOTTOM, 9.0, 6.0)
    blocker = spawn_unit(eng, dummy_stats(hp=50_000.0), Side.TOP, 9.0, 7.5)
    prince.charged = True
    prince.cooldown = 0.0
    eng.tick()
    assert 50_000.0 - blocker.hp == pytest.approx(cards["prince"].damage * 2.0)
    assert not prince.charged


@pytest.mark.parametrize("name, run_up", [("prince", 2.5), ("dark_prince", 3.0),
                                          ("battle_ram", 3.0), ("ram_rider", 2.5)])
def test_who_charges_runs_twice_as_fast_after_a_run_up(cards, name, run_up):
    unit = _fake(cards[name])
    mechanics.advance_charge(unit, run_up - 0.1)
    assert mechanics.charge_speed(unit) == 1.0
    mechanics.advance_charge(unit, 0.1)
    assert mechanics.charge_speed(unit) == 2.0


# -------------------------------------------------------------- inferno ramp


def test_inferno_damage_ramps_while_locked_on_one_target(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    tower = spawn_unit(eng, cards["inferno_tower"], Side.BOTTOM, 9.0, 10.0)
    bag = spawn_unit(eng, dummy_stats(hp=500_000.0), Side.TOP, 9.0, 12.0)
    tower.cooldown = 0.0

    hits = []
    previous = bag.hp
    for _ in range(60):
        eng.tick()
        if bag.hp < previous:
            hits.append(previous - bag.hp)
            previous = bag.hp
    assert len(hits) > 5
    assert hits[0] == pytest.approx(cards["inferno_tower"].damage, rel=0.2)
    assert hits[-1] > hits[0] * 4, "the beam must actually bite by the end"


def test_ramp_resets_when_the_target_changes(cards):
    inferno = _fake(cards["inferno_tower"])
    mechanics.advance_ramp(inferno, 7, dt=0.1)   # acquires the lock
    mechanics.advance_ramp(inferno, 7, dt=3.0)   # holds it
    assert mechanics.ramp_multiplier(inferno) == 3.75
    mechanics.advance_ramp(inferno, 9, dt=0.1)
    assert mechanics.ramp_multiplier(inferno) == pytest.approx(1.0)


def test_ramp_stays_at_its_last_stage(cards):
    inferno = _fake(cards["inferno_tower"])
    mechanics.advance_ramp(inferno, 1, dt=0.1)
    mechanics.advance_ramp(inferno, 1, dt=100.0)
    assert mechanics.ramp_multiplier(inferno) == 20.0


def test_cards_without_ramp_are_unaffected(cards):
    knight = _fake(cards["knight"])
    mechanics.advance_ramp(knight, 3, dt=10.0)
    assert mechanics.ramp_multiplier(knight) == 1.0


# -------------------------------------------------------------------- stun


@pytest.mark.parametrize("name", ["electro_wizard", "electro_dragon", "zappies"])
def test_electro_cards_stun_what_they_hit(cards, arena, name):
    eng = kings_only(make_engine(cards, arena))
    victim = spawn_unit(eng, cards["giant"], Side.TOP, 9.0, 12.0)
    spawn_unit(eng, cards[name], Side.BOTTOM, 9.0, 10.0)
    while victim.hp == cards["giant"].hp:
        assert eng.time < 5.0
        hit_at = eng.time
        eng.tick()
    assert victim.frozen_until == pytest.approx(hit_at + 0.5)


@pytest.mark.parametrize("name", ["sparky", "inferno_dragon", "pekka", "knight"])
@pytest.mark.parametrize("left", [0.1, 1.1])
def test_a_stun_only_pauses_an_attack_but_unloads_sparky_and_the_beam(cards, name, left):
    card = cards[name]
    unit = _fake(card)
    unit.cooldown, unit.target_id = left, 5
    unit.charged, unit.ramp_time = True, 5.0
    mechanics.on_stun(unit)
    anew = {"sparky": card.hit_speed, "inferno_dragon": card.load_time}.get(name)
    assert unit.cooldown == (anew or max(left, card.hit_speed - card.load_time))
    assert unit.target_id is None and not unit.charged and unit.ramp_time == 0.0


@pytest.mark.parametrize("name", ["pekka", "mini_pekka", "prince"])
def test_an_electro_wizard_cannot_hold_a_slow_attacker_for_good(cards, arena, name):
    eng = kings_only(make_engine(cards, arena))
    attacker = spawn_unit(eng, cards[name], Side.TOP, 9.0, 16.0)
    wizard = spawn_unit(eng, cards["electro_wizard"], Side.BOTTOM, 9.0, 8.0)
    while wizard.hp > 0:
        assert attacker.hp > 0 and eng.time < 30.0
        eng.tick()


@pytest.mark.parametrize("name,seconds", [("zap", 0.5), ("freeze", spell_effects.FREEZE_DURATION)])
def test_a_stun_silences_a_tower_and_makes_it_look_again(cards, arena, name, seconds):
    eng = make_engine(cards, arena)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == "princess_left")
    victim = spawn_unit(eng, cards["giant"], Side.BOTTOM, tower.x, tower.y - 5.0)
    for _ in range(10):
        eng.tick()
    assert tower.target_id == victim.id
    eng.spells.append(eng.cast(Side.BOTTOM, cards[name], tower.x, tower.y))
    eng.spells[-1].resolve_at = eng.time
    eng.tick()
    stunned_at, health = eng.time, victim.hp
    assert tower.target_id is None
    while victim.hp == health:
        assert eng.time < stunned_at + seconds + 2.0
        eng.tick()
    # The stun itself and then the strike at a new target.
    assert eng.time - stunned_at == pytest.approx(seconds + tower.stats.strike, abs=0.21)


# ----------------------------------------------------------------- walking


@pytest.mark.parametrize("name, tiles_per_second", [("giant", 0.88), ("knight", 1.17),
                                                    ("hog_rider", 2.34)])
def test_troops_walk_as_fast_as_on_recordings_of_real_matches(cards, arena, name,
                                                              tiles_per_second):
    eng = kings_only(make_engine(cards, arena))
    walker = spawn_unit(eng, cards[name], Side.BOTTOM, 3.5, 3.0)
    for _ in range(30):
        eng.tick()
    assert dist(3.5, 3.0, walker.x, walker.y) / 3.0 == pytest.approx(tiles_per_second, rel=0.01)


# -------------------------------------------------------------------- slow


def test_a_slow_takes_its_share_of_walking_and_hitting(cards, arena):
    def after(share):
        eng = kings_only(make_engine(cards, arena))
        walker = spawn_unit(eng, cards["knight"], Side.BOTTOM, 3.5, 8.0)
        hitter = spawn_unit(eng, cards["knight"], Side.BOTTOM, 14.5, 10.0)
        victim = spawn_unit(eng, cards["golem"], Side.TOP, 14.5, 11.5)
        for u in (walker, hitter):
            mechanics.slow(u, eng.time, 10.0, share, share)
        for _ in range(60):
            eng.tick()
        return walker.y - 8.0, cards["golem"].hp - victim.hp

    (way, damage), (short_way, less_damage) = after(0.0), after(0.5)
    assert short_way == pytest.approx(way / 2, rel=0.05)
    assert less_damage == pytest.approx(damage / 2, abs=cards["knight"].damage)


def test_the_stronger_of_two_slows_counts_until_it_ends(cards):
    knight = _fake(cards["knight"])
    mechanics.slow(knight, 0.0, 2.0, 0.35, 0.35)
    mechanics.slow(knight, 1.0, 5.0, 0.15, 0.0)
    assert mechanics.walk_pace(knight, 1.5) == pytest.approx(0.65)
    assert mechanics.walk_pace(knight, 2.0) == 1.0
    mechanics.slow(knight, 2.0, 5.0, 0.15, 0.0)
    assert mechanics.walk_pace(knight, 3.0) == pytest.approx(0.85)
    assert mechanics.hit_pace(knight, 3.0) == 1.0


def test_zap_resets_a_sparky_about_to_fire(cards, arena):
    """The play: a 2-elixir Zap costs Sparky its whole 4-second wind-up."""
    eng = kings_only(make_engine(cards, arena))
    sparky = spawn_unit(eng, cards["sparky"], Side.TOP, 9.0, 12.0)
    sparky.cooldown = 0.05
    eng.spells.append(PendingSpell(
        side=Side.BOTTOM, x=9.0, y=12.0, radius=cards["zap"].spell_radius,
        damage=cards["zap"].spell_damage,
        tower_multiplier=cards["zap"].tower_multiplier,
        resolve_at=0.0, card_name="zap"))
    eng.tick()
    assert sparky.cooldown == pytest.approx(cards["sparky"].hit_speed)
    assert sparky.frozen_until > eng.time


def test_zap_resets_a_ramped_inferno(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    inferno = spawn_unit(eng, cards["inferno_tower"], Side.TOP, 9.0, 12.0)
    inferno.ramp_target_id = 1234
    inferno.ramp_time = 3.0
    eng.spells.append(PendingSpell(
        side=Side.BOTTOM, x=9.0, y=12.0, radius=cards["zap"].spell_radius,
        damage=cards["zap"].spell_damage,
        tower_multiplier=cards["zap"].tower_multiplier,
        resolve_at=0.0, card_name="zap"))
    eng.tick()
    assert mechanics.ramp_multiplier(inferno) == pytest.approx(1.0)


def test_freeze_also_resets_wind_ups(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    sparky = spawn_unit(eng, cards["sparky"], Side.TOP, 9.0, 12.0)
    sparky.cooldown = 0.05
    eng.spells.append(PendingSpell(
        side=Side.BOTTOM, x=9.0, y=12.0, radius=3.0, damage=1.0,
        tower_multiplier=0.35, resolve_at=0.0, card_name="freeze"))
    eng.tick()
    assert sparky.cooldown == pytest.approx(cards["sparky"].hit_speed)


# ------------------------------------------------------------------- death


def test_lava_hound_spawns_pups_on_death(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    hound = spawn_unit(eng, cards["lava_hound"], Side.TOP, 9.0, 12.0)
    hound.hp = 0.0
    eng.tick()
    pups = [u for u in eng.units if u.stats.name == "lava_pup"]
    assert len(pups) == cards["lava_hound"].death_spawn_count
    assert all(p.side == Side.TOP for p in pups)


def test_golem_splits_into_golemites(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    golem = spawn_unit(eng, cards["golem"], Side.BOTTOM, 9.0, 10.0)
    golem.hp = 0.0
    eng.tick()
    assert len([u for u in eng.units if u.stats.name == "golemite"]) == 2


def test_balloon_death_damage_hits_enemies_not_the_owner(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    balloon = spawn_unit(eng, cards["balloon"], Side.TOP, 9.0, 12.0)
    victim = spawn_unit(eng, dummy_stats(hp=5_000.0), Side.BOTTOM, 9.0, 12.5)
    ally = spawn_unit(eng, dummy_stats(name="ally", hp=5_000.0), Side.TOP, 9.5, 12.5)
    balloon.hp = 0.0
    for _ in range(32):         # it lies there for three seconds
        eng.tick()
    assert 5_000.0 - victim.hp == pytest.approx(cards["balloon"].death_damage)
    assert ally.hp == 5_000.0, "a death bomb must not clip its own push"


@pytest.mark.parametrize("name", ["giant_skeleton", "phoenix", "golem"])
def test_a_tower_takes_all_of_a_blast(cards, arena, name):
    """It took twice a Giant Skeleton's until May 2026, and 30% of a Phoenix's until 2025."""
    eng = make_engine(cards, arena)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == "princess_left")
    spawn_unit(eng, cards[name], Side.BOTTOM, tower.x, tower.y - 1.0).hp = 0.0
    hits = []
    for _ in range(32):
        hits += [e["amount"] for e in eng.tick() if e["type"] == "tower_damage"]
    assert hits[0] == pytest.approx(cards[name].death_damage)


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("name,tiles,delay", [
    ("golem", 1.8, 0.0), ("golemite", 0.9, 0.0), ("giant_skeleton", 1.8, 3.0),
    ("skeleton_barrel", 1.0, 0.6), ("phoenix", 2.0, 0.0), ("balloon", 0.0, 3.0),
    ("bomb_tower", 0.0, 3.0)])
def test_a_blast_throws_troops_back(cards, arena, name, tiles, delay, side):
    """Those that are not heavy, and nobody whom it does not reach."""
    eng = kings_only(make_engine(cards, arena))
    spawn_unit(eng, cards[name], side, 9.0, 8.0).hp = 0.0
    near, heavy, far = (spawn_unit(eng, dummy_stats(steady=steady), side.other, x, 8.0)
                        for x, steady in ((10.0, False), (8.0, True), (13.0, False)))
    while near.hp == near.stats.hp:
        assert eng.time < 5.0
        eng.tick()
    assert eng.time == pytest.approx(delay + arena.dt)
    assert [u.x for u in (near, heavy, far)] == pytest.approx([10.0 + tiles, 8.0, 13.0])
    assert [u.stats.hp - u.hp for u in (near, heavy, far)] == [
        cards[name].death_damage, cards[name].death_damage, 0.0]
    assert eng._is_frozen(near) == (tiles > 0) and not eng._is_frozen(heavy)


def test_cards_without_death_effects_leave_nothing_behind(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    knight = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 10.0)
    knight.hp = 0.0
    eng.tick()
    assert eng.units == []


# -------------------------------------------------------------- tunnelling


def test_miner_deploys_anywhere(cards, arena):
    eng = make_engine(cards, arena)
    behind_enemy_tower = (14.5, 27.0)
    assert eng.legal_deploy(Side.BOTTOM, cards["miner"], *behind_enemy_tower)
    assert not eng.legal_deploy(Side.BOTTOM, cards["knight"], *behind_enemy_tower)


def test_goblin_drill_deploys_anywhere(cards, arena):
    eng = make_engine(cards, arena)
    assert eng.legal_deploy(Side.BOTTOM, cards["goblin_drill"], 9.0, 26.0)


def test_tunnelling_still_respects_the_arena_bounds(cards, arena):
    eng = make_engine(cards, arena)
    assert not eng.legal_deploy(Side.BOTTOM, cards["miner"], -1.0, 10.0)
    assert not eng.legal_deploy(Side.BOTTOM, cards["miner"], 9.0, 99.0)


# -------------------------------------------------------- persistent spells


def test_rage_zone_catches_units_that_arrive_later(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    bottom = eng.players[Side.BOTTOM]
    force_hand(bottom, cards, ["rage", "knight", "archers", "goblins"])
    bottom.elixir = 10.0

    eng.play_card(Side.BOTTOM, slot_of(bottom, "rage"), 9.0, 10.0)
    while eng.time <= cards["rage"].spell_delay:
        eng.tick()
    latecomer = spawn_unit(eng, dummy_stats(), Side.BOTTOM, 9.0, 10.0)
    assert mechanics.walk_pace(latecomer, eng.time) == 1.0
    for _ in range(int(spell_effects.tick_interval("rage") / arena.dt) + 1):
        eng.tick()
    assert mechanics.walk_pace(latecomer, eng.time) == mechanics.RAGE_PACE


def test_rage_does_not_outlast_its_duration(cards, arena):
    """Re-applying every tick must not keep pushing the expiry out."""
    eng = kings_only(make_engine(cards, arena))
    bottom = eng.players[Side.BOTTOM]
    force_hand(bottom, cards, ["rage", "knight", "archers", "goblins"])
    bottom.elixir = 10.0
    ally = spawn_unit(eng, dummy_stats(), Side.BOTTOM, 9.0, 10.0)

    eng.play_card(Side.BOTTOM, slot_of(bottom, "rage"), 9.0, 10.0)
    lasts = cards["rage"].spell_delay + spell_effects.RAGE_DURATION
    paces = {}
    while eng.time < lasts + 1.0:
        eng.tick()
        paces[round(eng.time, 1)] = mechanics.walk_pace(ally, eng.time)
    assert paces[lasts] == mechanics.RAGE_PACE and paces[lasts + 0.5] == 1.0


# ---------------------------------------------------------------- steering


def test_units_steer_around_a_blocking_body(cards, arena):
    """Without this, a unit that bumps a body re-proposes the same blocked
    step forever and stands there for the rest of the match."""
    from src.simulator import collision

    eng = kings_only(make_engine(cards, arena))
    walker = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 8.0)
    walker.target_id = 999  # not the blocker, so collision does not exempt it
    spawn_unit(eng, dummy_stats(name="wall"), Side.BOTTOM, 9.0, 9.05)

    direct = movement.next_position(walker, 9.0, 12.0, arena.dt)
    assert collision.blocked(walker, *direct, eng.units)
    steered = movement.avoid_obstacle(walker, *direct, eng.units, arena)
    assert steered != direct
    assert not collision.blocked(walker, *steered, eng.units)


def test_steering_leaves_a_clear_path_alone(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    walker = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 8.0)
    direct = movement.next_position(walker, 9.0, 12.0, arena.dt)
    assert movement.avoid_obstacle(walker, *direct, eng.units, arena) == direct


def test_steering_holds_position_when_every_way_is_blocked(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    walker = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 8.0)
    walker.target_id = 999
    for dx, dy in ((0.0, 0.95), (0.95, 0.3), (-0.95, 0.3), (0.7, -0.7), (-0.7, -0.7)):
        spawn_unit(eng, dummy_stats(name=f"wall{dx}{dy}"), Side.BOTTOM,
                   9.0 + dx, 8.0 + dy)
    direct = movement.next_position(walker, 9.0, 12.0, arena.dt)
    assert movement.avoid_obstacle(walker, *direct, eng.units, arena) is None


def test_ground_sidesteps_never_enter_the_water(cards, arena):
    walker = _fake(cards["knight"])
    assert movement._in_the_water(walker, 9.0, 16.0, arena)
    assert not movement._in_the_water(walker, 9.0, 14.0, arena)
    assert not movement._in_the_water(walker, 3.5, 16.0, arena), "on a bridge"
    assert movement._in_the_water(walker, 5.0, 16.0, arena), "beside it"


def test_flying_units_may_sidestep_over_the_river(cards, arena):
    assert not movement._in_the_water(_fake(cards["minions"]), 9.0, 16.0, arena)


# ----------------------------------------------------------------- helpers


def _fake(stats):
    from src.simulator.entities import Unit

    return Unit(id=1, stats=stats, side=Side.BOTTOM, x=0.0, y=0.0, hp=stats.hp,
                cooldown=0.0, elixir_value=float(stats.cost))
