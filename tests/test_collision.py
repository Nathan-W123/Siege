"""Ground-body collision: proves funneling/shelter, not just no-overlap.

Two expectations here were relaxed by the obstacle steering added in #36
(see docs/SIM_FIDELITY.md). Bodies still cannot overlap and cannot be walked
through, but a single body no longer walls off a lane forever — units route
around it, which is what the real game does. Shelter is therefore asserted as
a measurable *delay* rather than as impassability.

Several tests manually force `target_id` to isolate collision from the
engine's own nearest-enemy targeting choice. Where a "wall" needs to sit in
the mover's path without ever becoming its target (so it isn't exempted from
collision as "the thing I'm attacking"), the wall is spawned on the *mover's
own side* — the targeting AI only ever considers enemies, so a friendly body
can never be acquired as a target, while collision still applies to it
regardless of side.
"""
import pytest

from src.simulator.constants import Side
from src.simulator.targeting import dist
from tests.conftest import dummy_stats, make_engine, spawn_unit
from tests.test_mechanics import kings_only


def test_a_body_in_the_way_diverts_rather_than_walls_off(cards, arena):
    """A unit can't walk *through* a body — but it does walk *around* one.

    This expectation changed with the obstacle steering added in #36. The
    previous model had the mover stall against the wall and stay there for
    the rest of the match, because its waypoint never changed so it
    re-proposed the same blocked step forever. Real units flow around each
    other; a single body costs a detour, not the lane. What collision still
    guarantees — and what this asserts — is that the two bodies never
    overlap and that the mover is pushed off its straight line.
    """
    eng = make_engine(cards, arena)
    mover = spawn_unit(eng, cards["knight"], Side.TOP, 9.0, 25.0)
    # Friendly to mover, so targeting AI (enemies-only) can never acquire it —
    # it can only ever affect the mover by physically blocking, not by being
    # picked as a target (which would exempt it from collision).
    wall = spawn_unit(eng, dummy_stats("wall", speed=0.0), Side.TOP, 9.0, 22.0)
    far_target = spawn_unit(eng, dummy_stats("far", speed=0.0), Side.BOTTOM, 9.0, 18.0)
    mover.target_id = far_target.id  # within lock-break range (7 <= 8.25); never re-acquires

    detoured = False
    for _ in range(150):  # 15s — plenty of time to reach far_target if unobstructed
        eng.tick()
        assert dist(mover.x, mover.y, wall.x, wall.y) >= \
            mover.radius + wall.radius - 1e-6, "never passes through the body"
        detoured = detoured or abs(mover.x - 9.0) > 0.5

    assert detoured, "steering must push it off the blocked straight line"
    assert far_target.hp < far_target.stats.hp, "and it does eventually get there"


def test_a_wall_of_bodies_blocks_the_lane_outright(cards, arena):
    """Steering around *one* body is correct; steering around five is not.

    The complement to `test_a_body_in_the_way_diverts_rather_than_walls_off`:
    if every sidestep angle is also occupied there is nowhere to flow to, and
    the lane is genuinely shut. Without this, "collision" would only ever be
    a speed bump and the funnelling players build on purpose would not exist.
    Measured behaviour: no wall reaches in ~30 ticks, one blocker ~36, three
    or more never arrive at all.
    """
    eng = make_engine(cards, arena)
    mover = spawn_unit(eng, cards["knight"], Side.TOP, 9.0, 25.0)
    for x in (7.0, 8.0, 9.0, 10.0, 11.0):
        # Friendly to the mover so they can only ever block, never be targeted.
        spawn_unit(eng, dummy_stats(f"wall_{x}", speed=0.0), Side.TOP, x, 22.0)
    far_target = spawn_unit(eng, dummy_stats("far", speed=0.0), Side.BOTTOM, 9.0, 18.0)
    mover.target_id = far_target.id

    for _ in range(200):  # 20s, far longer than an unobstructed approach needs
        eng.tick()

    assert far_target.hp == far_target.stats.hp, "wall must not be passable"
    assert mover.y > 21.0, "mover should still be stuck on the far side"


def test_a_converging_swarm_spreads_around_its_target(cards, arena):
    """Several units converging on the same point funnel around it rather
    than stacking exactly on top of each other or of the target. On their way the
    one in front may squeeze past the others."""
    eng = make_engine(cards, arena)
    # Both below the river (no bridge detour) and far enough from every tower
    # that one doesn't snipe a skeleton mid-test (towers gate on edge
    # distance, i.e. center distance minus both radii — worth remembering
    # when placing test units near arena edges).
    target = spawn_unit(eng, dummy_stats("bullseye", speed=0.0, hp=1e9), Side.TOP, 9.0, 14.5)
    movers = [
        spawn_unit(eng, cards["skeletons"], Side.BOTTOM, x, 8.5)
        for x in (7.0, 8.0, 9.0, 10.0, 11.0)
    ]
    start_dists = {m.id: dist(m.x, m.y, target.x, target.y) for m in movers}
    for m in movers:
        m.target_id = target.id

    for _ in range(200):  # 20s
        for m in movers:
            if m.hp > 0:
                m.target_id = target.id  # keep them converging on the same point
        eng.tick()
        alive = [m for m in movers if m.hp > 0]
        for i, a in enumerate(alive):
            for b in alive[i + 1:]:
                assert dist(a.x, a.y, b.x, b.y) >= 0.8 * (a.radius + b.radius) - 1e-6
            assert dist(a.x, a.y, target.x, target.y) >= a.radius + target.radius - 1e-6

    # They actually converged (funneled in) rather than stalling far from the target.
    for m in movers:
        assert dist(m.x, m.y, target.x, target.y) < start_dists[m.id] * 0.75


def test_a_tank_in_the_path_buys_time_for_what_is_behind_it(cards, arena):
    """Shelter is a *delay*, measured against the same fight without the tank.

    Also changed by #36's steering: a body no longer makes what is behind it
    permanently unreachable, which was never how the real game behaves. What
    it does — and what makes tanking worth elixir — is cost the attacker the
    time it takes to walk around.
    """

    def time_to_kill(with_tank: bool) -> int:
        eng = make_engine(cards, arena)
        # All below the river (y < 15, no bridge detour). The attacker ends up
        # within a princess tower's edge-distance range (towers are big —
        # radius 1.0 — and reach further than the raw range number suggests
        # once you subtract body radii), so it's given enough HP that a few
        # incidental tower hits can't confound the result.
        if with_tank:
            spawn_unit(eng, dummy_stats("tank", speed=0.0), Side.BOTTOM, 9.0, 11.2)
        protected = spawn_unit(eng, dummy_stats("vip", speed=0.0, hp=200.0),
                               Side.BOTTOM, 9.0, 8.0)
        attacker = spawn_unit(eng, dummy_stats(
            "attacker", hp=5000.0, damage=290.0, hit_speed=1.8, range=1.2, speed=1.25),
            Side.TOP, 9.0, 14.0)
        attacker.target_id = protected.id
        for tick in range(300):
            eng.tick()
            if protected.hp <= 0:
                return tick
        return 300

    sheltered = time_to_kill(with_tank=True)
    exposed = time_to_kill(with_tank=False)
    assert sheltered > exposed, "the tank must cost the attacker real time"


def test_flying_units_are_not_subject_to_ground_collision(cards, arena):
    eng = make_engine(cards, arena)
    flyer = spawn_unit(eng, cards["minions"], Side.TOP, 9.0, 20.0)
    # Sits directly on the straight-line path between flyer and target.
    ground_wall = spawn_unit(eng, dummy_stats("wall", speed=0.0), Side.TOP, 9.0, 15.0)
    # Within the 8.25-tile lock-break radius so the forced target isn't
    # dropped for a distant tower before the flyer gets moving.
    far_target = spawn_unit(eng, dummy_stats("far", speed=0.0, hp=1.0), Side.BOTTOM, 9.0, 13.0)
    flyer.target_id = far_target.id

    for _ in range(150):
        eng.tick()
        if far_target.hp <= 0:
            break
    assert far_target.hp <= 0  # flew straight past the ground wall unobstructed


def test_unit_can_still_close_the_final_distance_onto_its_own_target(cards, arena):
    """Collision must never block a unit from reaching what it's attacking —
    only from walking through *other* bodies."""
    eng = make_engine(cards, arena)
    knight = spawn_unit(eng, cards["knight"], Side.BOTTOM, 9.0, 13.5)
    bag = spawn_unit(eng, dummy_stats(), Side.TOP, 9.0, 14.4)
    knight.target_id = bag.id
    for _ in range(50):
        eng.tick()
    assert bag.hp < bag.stats.hp  # engaged and landed hits normally


@pytest.mark.parametrize("name", ["goblins", "barbarians", "royal_hogs", "royal_recruits",
                                  "skeleton_army"])
def test_every_unit_of_a_swarm_gets_going(cards, arena, name):
    """A few of a Skeleton Army are dropped on one spot. Units that overlap used to
    reject each other's every step and stood there for the rest of the match."""
    eng = make_engine(cards, arena)
    swarm = eng.spawn_units(cards[name], Side.BOTTOM, 3.5, 8.0)
    start = {u.id: (u.x, u.y) for u in swarm}

    for _ in range(100):  # 10s
        eng.tick()

    assert len(swarm) >= 4
    for u in swarm:
        assert dist(u.x, u.y, *start[u.id]) > 1.0


def test_two_cards_dropped_on_one_spot_part(cards, arena):
    eng = make_engine(cards, arena)
    first = spawn_unit(eng, cards["knight"], Side.BOTTOM, 3.5, 8.0)
    second = spawn_unit(eng, cards["knight"], Side.BOTTOM, 3.5, 8.0)

    apart = 0.0
    for _ in range(50):  # 5s
        eng.tick()
        gap = dist(first.x, first.y, second.x, second.y)
        assert gap >= min(apart, first.radius + second.radius) - 1e-6, "never closer again"
        apart = max(apart, gap)

    assert apart >= first.radius + second.radius - 1e-6
    assert min(first.y, second.y) > 9.0, "and both walk on"


BRIDGE = 3.5


@pytest.mark.parametrize("mine, theirs", [
    ("hog_rider", "hog_rider"), ("giant", "hog_rider"), ("golem", "giant"),
    ("royal_hogs", "royal_hogs"), ("ice_golem", "royal_hogs")])
def test_two_that_ignore_each_other_pass_on_a_bridge(cards, arena, mine, theirs):
    """Both only walk to buildings. They used to stand face to face on the bridge
    until something killed them, because a step aside there counted as a step into
    the water."""
    eng = make_engine(cards, arena)
    up = eng.spawn_units(cards[mine], Side.BOTTOM, BRIDGE, 13.0)
    down = eng.spawn_units(cards[theirs], Side.TOP, BRIDGE, 19.0)
    for u in up + down:
        u.hp = 1e9
    for _ in range(200):  # 20s
        eng.tick()
        for u in up + down:
            on_the_river = arena.river_y_min <= u.y <= arena.river_y_max
            assert (not on_the_river or u.stats.jumps_river
                    or abs(u.x - BRIDGE) <= arena.bridge_half_width + 1e-6)

    assert min(u.y for u in up) > arena.river_y_max + 2.0
    assert max(u.y for u in down) < arena.river_y_min - 2.0


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("in_the_way", ["knight", "goblins", "skeleton_army"])
@pytest.mark.parametrize("name", ["golem", "giant", "royal_giant", "battle_ram"])
def test_a_cheap_troop_on_the_bridge_does_not_stop_a_tank(cards, arena, name, in_the_way, side):
    """It never fights whoever stands in its way, so it waited there until it fell."""
    def seconds_to_cross(*defenders):
        eng = kings_only(make_engine(cards, arena))
        def own(y):
            return y if side == Side.BOTTOM else arena.height - y
        tank = eng.spawn_units(cards[name], side, BRIDGE, own(10.0))[0]
        tank.hp = 1e9
        for other in defenders:
            eng.spawn_units(cards[other], side.other, BRIDGE, own(17.0))
        while own(tank.y) < 19.0:
            assert eng.time < 20.0
            eng.tick()
        return eng.time

    assert seconds_to_cross(in_the_way) <= seconds_to_cross() + 0.5


@pytest.mark.parametrize("building", ["cannon", "bomb_tower", "tombstone"])
@pytest.mark.parametrize("name", ["goblins", "barbarians", "giant"])
def test_nobody_is_held_by_an_own_building_beside_the_bridge(cards, arena, name, building):
    for x in (2.0, 2.5, 3.0, 3.5, 4.5):
        eng = kings_only(make_engine(cards, arena))
        eng.spawn_units(cards[building], Side.BOTTOM, x, 14.0)
        walkers = eng.spawn_units(cards[name], Side.BOTTOM, x, 11.5)
        for _ in range(120):  # 12s
            eng.tick()
        assert min(u.y for u in walkers) > arena.river_y_max


@pytest.mark.parametrize("side", list(Side))
@pytest.mark.parametrize("bridge", [3.5, 14.5])
def test_a_swarm_squeezes_over_a_bridge(cards, arena, side, bridge):
    """Everybody made for the middle of the bridge and waited for the others there: a
    Skeleton Army could stand before an empty bridge for the rest of the match."""
    eng = kings_only(make_engine(cards, arena))
    swarm = []
    for name, x, back in (("skeleton_army", bridge, 4.0), ("goblin_gang", bridge - 1.5, 5.0),
                          ("barbarians", bridge + 1.0, 6.5)):
        y = arena.river_y_min - back
        swarm += eng.spawn_units(cards[name], side, x, y if side == Side.BOTTOM else 32.0 - y)

    for _ in range(160):  # 16s
        eng.tick()

    assert len(swarm) == 23
    for u in swarm:
        assert u.y > arena.river_y_max if side == Side.BOTTOM else u.y < arena.river_y_min


def test_a_unit_leaves_a_bridge_at_its_end(cards, arena):
    """A building beside the way used to draw it over the side into the water."""
    eng = make_engine(cards, arena)
    giant = spawn_unit(eng, cards["giant"], Side.BOTTOM, 14.5, 13.5)
    spawn_unit(eng, cards["cannon"], Side.TOP, 10.5, 18.5).hp = 1e9
    crossed = False
    for _ in range(100):  # 10s
        eng.tick()
        if arena.river_y_min <= giant.y <= arena.river_y_max:
            crossed = True
            assert abs(giant.x - 14.5) <= arena.bridge_half_width + 1e-6
    assert crossed and giant.y > arena.river_y_max and giant.x < 13.5, "on its way to the cannon"

