import pytest

from src.simulator import heroes, mechanics, spell_effects, targeting
from src.simulator.constants import Side
from src.simulator.entities import Tower
from tests.conftest import dummy_stats, make_engine, spawn_unit
from tests.test_mechanics import kings_only


def test_giant_ignores_troops_walks_to_tower(cards, arena):
    eng = make_engine(cards, arena)
    giant = spawn_unit(eng, cards["giant"], Side.BOTTOM, 14.5, 14.0)
    spawn_unit(eng, cards["knight"], Side.TOP, 14.5, 14.5)  # right next to it
    eng.tick()
    target = eng._by_id[giant.target_id]
    assert isinstance(target, Tower)


def test_ground_only_never_targets_air(cards, arena):
    eng = make_engine(cards, arena)
    knight = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 10.0)
    spawn_unit(eng, cards["minions"], Side.TOP, 9.0, 10.5)  # flying, adjacent
    eng.tick()
    target = eng._by_id[knight.target_id]
    assert isinstance(target, Tower)  # skipped the minion, pushes a tower


def test_nearest_acquire(cards, arena):
    eng = make_engine(cards, arena)
    musk = spawn_unit(eng, cards["musketeer"], Side.BOTTOM, 9.0, 10.0)
    far = spawn_unit(eng, cards["knight"], Side.TOP, 9.0, 15.0)
    near = spawn_unit(eng, cards["knight"], Side.TOP, 9.0, 12.0)
    eng.tick()
    assert musk.target_id == near.id
    assert far.hp == cards["knight"].hp


def _run(eng, seconds):
    for _ in range(round(seconds / eng.arena.dt)):
        eng.tick()


def _mirrored(side, x, y, arena):
    return (x, y) if side == Side.BOTTOM else (arena.width - x, arena.height - y)


@pytest.mark.parametrize("side", list(Side))
def test_a_troop_on_its_way_to_a_tower_turns_to_an_enemy(cards, arena, side):
    eng = make_engine(cards, arena)
    walker = spawn_unit(eng, cards["knight"], side, *_mirrored(side, 14.5, 9.0, arena))
    _run(eng, 1.0)
    assert isinstance(eng._by_id[walker.target_id], Tower)
    blocker = spawn_unit(eng, cards["knight"], side.other,
                         *_mirrored(side, 12.0, 13.0, arena))
    eng.tick()
    assert walker.target_id == blocker.id and blocker.target_id == walker.id


@pytest.mark.parametrize("name", ["hog_rider", "giant", "balloon", "golem"])
def test_a_building_pulls_what_only_attacks_buildings(cards, arena, name):
    """Also one that is placed when the attack is under way."""
    eng = make_engine(cards, arena)
    attacker = spawn_unit(eng, cards[name], Side.BOTTOM, 14.5, 15.5)
    spawn_unit(eng, dummy_stats(), Side.TOP, 14.5, 17.5)
    eng.tick()
    assert isinstance(eng._by_id[attacker.target_id], Tower), "a troop does not"
    cannon = spawn_unit(eng, cards["cannon"], Side.TOP, 10.5, 20.5)
    eng.tick()
    assert attacker.target_id == cannon.id


def test_the_nearest_of_tower_and_enemy(cards, arena):
    eng = make_engine(cards, arena)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == "princess_right")
    knight = spawn_unit(eng, cards["knight"], Side.BOTTOM, tower.x, tower.y - 5.0)
    enemy = spawn_unit(eng, dummy_stats(), Side.TOP, tower.x - 5.0, tower.y - 5.0)
    eng.tick()
    assert knight.target_id == tower.id
    enemy.x = tower.x - 3.0
    eng.tick()
    assert knight.target_id == enemy.id


@pytest.mark.parametrize("name", ["hog_rider", "balloon", "baby_dragon", "knight"])
@pytest.mark.parametrize("side", list(Side))
def test_a_troop_stays_in_its_lane_when_the_tower_there_has_fallen(cards, arena, name, side):
    """So it goes since March 2026. Before, whoever flies or jumps over the river went
    for the other princess tower, which is nearer than the king from his own half."""
    for x in (3.5, 14.5):
        eng = make_engine(cards, arena)
        fallen = min((t for t in eng.towers_of(side.other) if not t.is_king),
                     key=lambda t: abs(t.x - x))
        fallen.hp = 0
        walker = spawn_unit(eng, cards[name], side, x, 6.0 if side == Side.BOTTOM else 26.0)
        far = 0.0
        while eng._king_of(side.other).hp == arena.king.hp and eng.time < 40:
            eng.tick()
            walker.hp = 1e6                     # the towers shall not stop it
            far = max(far, abs(walker.x - x))
        assert eng._king_of(side.other).hp < arena.king.hp and far < 6


def test_a_troop_that_hits_a_target_stays_with_it(cards, arena):
    eng = make_engine(cards, arena)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == "princess_right")
    musk = spawn_unit(eng, cards["musketeer"], Side.BOTTOM, tower.x, tower.y - 6.0)
    eng.tick()
    assert musk.target_id == tower.id
    spawn_unit(eng, dummy_stats(), Side.TOP, tower.x, tower.y - 5.0)
    eng.tick()
    assert musk.target_id == tower.id
    # Out of reach, it looks around again.
    musk.y -= 4.0
    eng.tick()
    assert musk.target_id != tower.id


def test_a_stunned_unit_looks_for_the_nearest_again(cards, arena):
    """How a Zap turns an X-Bow away from a tower."""
    eng = make_engine(cards, arena)
    bow = spawn_unit(eng, cards["x_bow"], Side.BOTTOM, 14.5, 14.5)
    eng.tick()
    assert isinstance(eng._by_id[bow.target_id], Tower)
    near = spawn_unit(eng, dummy_stats(), Side.TOP, 14.5, 19.0)
    eng.tick()
    assert bow.target_id != near.id
    mechanics.stun(bow, eng.time + 0.5)
    _run(eng, 0.7)
    assert bow.target_id == near.id


def test_a_hog_rider_sees_farthest_at_an_angle(cards, arena):
    """9.5 tiles, but no more than 5.5 of them ahead or to one side, from the edge of
    his body to that of the other."""
    bodies = cards["hog_rider"].radius + cards["cannon"].radius

    def sees(dx, dy):
        eng = make_engine(cards, arena)
        hog = spawn_unit(eng, cards["hog_rider"], Side.BOTTOM, 9.0, 20.0)
        cannon = spawn_unit(eng, cards["cannon"], Side.TOP, 9.0 + dx, 20.0 + dy)
        return targeting.unit_acquire(hog, [cannon], []) == cannon.id

    near, far = bodies + 5.4, bodies + 5.6
    assert sees(0.0, near) and not sees(0.0, far)
    assert sees(near, 0.0) and not sees(-far, 0.0)
    assert sees(near, near) and sees(-near, -near)


def test_retarget_on_target_death(cards, arena):
    eng = make_engine(cards, arena)
    musk = spawn_unit(eng, cards["musketeer"], Side.BOTTOM, 9.0, 10.0)
    prey = spawn_unit(eng, cards["knight"], Side.TOP, 9.0, 12.0, hp=1.0)
    other = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 13.0)
    for _ in range(15):  # enough ticks for first hit (1.1s) to land and kill
        eng.tick()
    assert prey.hp <= 0
    assert musk.target_id == other.id


def test_tower_aggro_range(cards, arena):
    eng = make_engine(cards, arena)
    tower = next(t for t in eng.towers if t.side == Side.TOP and t.kind == "princess_left")
    intruder = spawn_unit(eng, dummy_stats(), Side.BOTTOM,
                          tower.x, tower.y - tower.stats.range - 3.0)
    eng.tick()
    assert tower.target_id is None
    intruder.y = tower.y - tower.stats.range  # edge distance now within range
    eng.tick()
    assert tower.target_id == intruder.id


def test_buildings_only_pulled_by_building_in_sight(cards, arena):
    eng = make_engine(cards, arena)
    giant = spawn_unit(eng, cards["giant"], Side.BOTTOM, 9.0, 20.0)
    cannon = spawn_unit(eng, cards["cannon"], Side.TOP, 9.0, 23.0)
    eng.tick()
    assert giant.target_id == cannon.id


# ------------------------------------------------------------------- hiding


def _shooter(eng, side, x, y, reach=5.0):
    """Stands there, aims and does no harm."""
    return spawn_unit(eng, dummy_stats("shooter", range=reach, sight_range=reach,
                                       hit_speed=0.5, damage=1e-6), side, x, y)


def test_nobody_aims_at_a_royal_ghost_before_he_is_with_him(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    ghost = spawn_unit(eng, cards["royal_ghost"], Side.BOTTOM, 9.0, 5.0)
    shooter = _shooter(eng, Side.TOP, 9.0, 10.0)
    knight = spawn_unit(eng, cards["knight"], Side.TOP, 13.0, 10.0)
    eng.tick()
    while targeting.edge_dist(ghost, shooter) > ghost.stats.range:
        eng.tick()
        assert eng.time < 5.0
        assert ghost.id not in (shooter.target_id, knight.target_id)
    _run(eng, 0.2)
    assert shooter.target_id == ghost.id == knight.target_id
    shooter.hp = knight.hp = 0.0
    watcher = _shooter(eng, Side.TOP, 9.0, 20.0, reach=30.0)
    _run(eng, 1.9)
    assert watcher.target_id == ghost.id, "he is seen for 2 seconds more"
    _run(eng, 0.3)
    assert watcher.target_id != ghost.id


def test_a_tower_aims_at_a_royal_ghost_only_when_he_has_struck(cards, arena):
    eng = make_engine(cards, arena)
    ghost = eng.spawn_units(cards["royal_ghost"], Side.TOP, 14.5, 12.0)[0]
    ghost.rooted_until = 100.0
    tower = next(t for t in eng.towers_of(Side.BOTTOM) if t.kind == "princess_right")

    def aimed_at(seconds):
        for _ in range(round(seconds / arena.dt)):
            eng.tick()
            yield tower.target_id == ghost.id

    assert not any(aimed_at(4.0)), "he is out of sight from the start"
    eng.spells.append(eng.cast(Side.BOTTOM, cards["zap"], ghost.x, ghost.y))
    assert not any(aimed_at(0.5))
    assert ghost.hp == ghost.stats.hp - cards["zap"].spell_damage, "a spell finds him"
    victim = spawn_unit(eng, dummy_stats(), Side.BOTTOM, 14.5, 10.5)
    assert any(aimed_at(1.0))
    victim.hp = 0.0
    assert all(aimed_at(1.9)), "he is seen for 2 seconds more"
    assert not list(aimed_at(0.3))[-1]


def test_an_x_bow_cannot_shoot_a_tesla_that_is_down(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    tesla = spawn_unit(eng, cards["tesla"], Side.TOP, 9.0, 20.0)
    bow = spawn_unit(eng, cards["x_bow"], Side.BOTTOM, 9.0, 11.0)
    _run(eng, 1.0)
    assert bow.target_id != tesla.id
    spawn_unit(eng, dummy_stats(), Side.BOTTOM, 12.0, 20.0)
    _run(eng, 0.3)
    assert bow.target_id == tesla.id, "it is up while it has something to shoot at"


def _tesla_down(cards, arena):
    """Nobody is in its reach."""
    eng = kings_only(make_engine(cards, arena))
    tesla = spawn_unit(eng, cards["tesla"], Side.TOP, 9.0, 20.0)
    _run(eng, 0.5)
    assert tesla.hidden
    return eng, tesla


@pytest.mark.parametrize("name, reaches", [
    ("fireball", False), ("rocket", False), ("lightning", False), ("arrows", False),
    ("zap", False), ("poison", False), ("tornado", False), ("log", False),
    ("earthquake", True), ("freeze", True), ("rage", True)])
def test_few_spells_reach_a_tesla_that_is_down(cards, arena, name, reaches):
    eng, tesla = _tesla_down(cards, arena)
    spell = eng.cast(Side.BOTTOM, cards[name], 9.0, 20.0)
    assert spell_effects.victims(spell, [tesla]) == [tesla] * reaches
    eng.spells.append(spell)
    _run(eng, 5.0)
    assert (tesla.hp < tesla.stats.hp) == reaches


def test_the_end_of_an_ice_golem_slows_a_tesla_that_is_down(cards, arena):
    eng, tesla = _tesla_down(cards, arena)
    spawn_unit(eng, cards["ice_golem"], Side.BOTTOM, 9.0, 18.5).hp = 0.0
    eng.tick()
    assert mechanics.is_slowed(tesla, eng.time) and tesla.hp == tesla.stats.hp


def test_a_rage_does_not_quicken_a_tesla_that_is_down(cards, arena):
    eng, tesla = _tesla_down(cards, arena)
    knight = spawn_unit(eng, cards["knight"], Side.TOP, 9.0, 21.5)
    eng.spells.append(eng.cast(Side.TOP, cards["rage"], 9.0, 20.0))
    _run(eng, 1.0)
    assert tesla.hidden and knight.raged_until > eng.time
    assert tesla.raged_until == 0.0


def test_a_shot_flies_over_a_tesla_that_is_down(cards, arena):
    eng, tesla = _tesla_down(cards, arena)
    in_front = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 16.0)
    spawn_unit(eng, cards["magic_archer"], Side.BOTTOM, 9.0, 10.0)
    _run(eng, 3.0)
    assert in_front.hp < in_front.stats.hp
    assert tesla.hp == tesla.stats.hp


def test_a_champion_does_not_dash_to_a_tesla_that_is_down(cards, arena):
    eng, tesla = _tesla_down(cards, arena)
    knight = spawn_unit(eng, cards["golden_knight"], Side.BOTTOM, 9.0, 10.0)
    heroes.trigger_ability(knight, eng, [])
    assert knight.y > 25.0, "the king tower is what he sees"
    assert tesla.hp == tesla.stats.hp


def test_a_tesla_has_to_come_up_before_it_strikes(cards, arena):
    eng, tesla = _tesla_down(cards, arena)
    for wait in (1.2, 0.4):             # from below, and while it is still up
        enemy = spawn_unit(eng, dummy_stats(), Side.BOTTOM, 9.0, 16.0)
        began = eng.time
        while enemy.hp == enemy.stats.hp:
            eng.tick()
            assert eng.time - began < 3.0
        assert eng.time - began == pytest.approx(wait)
        enemy.hp = 0.0
        _run(eng, 0.7)
        assert not tesla.hidden


def test_a_frozen_tesla_does_not_go_down(cards, arena):
    eng = kings_only(make_engine(cards, arena))
    tesla = spawn_unit(eng, cards["tesla"], Side.TOP, 9.0, 20.0)
    spawn_unit(eng, dummy_stats(), Side.BOTTOM, 9.0, 16.0)
    _run(eng, 1.0)
    eng.spells.append(eng.cast(Side.BOTTOM, cards["freeze"], 9.0, 20.0))
    _run(eng, 3.0)
    assert not tesla.hidden, "it is stuck where a Fireball gets it"
