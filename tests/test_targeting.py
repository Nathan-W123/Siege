import pytest

from src.simulator import mechanics, targeting
from src.simulator.constants import Side
from src.simulator.entities import Tower
from tests.conftest import dummy_stats, make_engine, spawn_unit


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
    """9.5 tiles, but no more than 5.5 of them ahead or to one side."""
    def sees(dx, dy):
        eng = make_engine(cards, arena)
        hog = spawn_unit(eng, cards["hog_rider"], Side.BOTTOM, 9.0, 20.0)
        cannon = spawn_unit(eng, cards["cannon"], Side.TOP, 9.0 + dx, 20.0 + dy)
        return targeting.unit_acquire(hog, [cannon], []) == cannon.id

    assert sees(0.0, 6.4) and not sees(0.0, 6.6)
    assert sees(6.4, 0.0) and not sees(-6.6, 0.0)
    assert sees(6.4, 6.4) and sees(-6.4, -6.4)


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
