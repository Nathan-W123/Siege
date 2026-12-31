"""Ground-body collision: troops and buildings can't occupy the same space.

This is what makes tanking, funneling, and sheltering possible at all: without
it, every unit moves through every other unit's body in a straight line, so
"the Giant absorbs hits while the Musketeer shelters behind it" only ever
worked by accident of nearest-target selection, never because anything was
physically in the way.

Scope, deliberately: flying units and towers are excluded. Flying troops
don't collide with anything in the real game (different lane). Towers live
in `BattleEngine.towers`, not `.units`, and this simulator's movement model
already routes ground units to towers via bridge waypoints rather than
letting them wander near a king tower's position, so tower collision would
add complexity for a case the routing model rarely produces; it's a known,
intentional gap, not an oversight.

Approach: reject-on-overlap rather than exact segment/circle clamping. A
unit's per-tick travel distance is well under one body radius for every card
in the roster (`speed * dt` maxes out around 0.2 tiles at dt=0.1s vs. a
0.5+0.5 tile radius sum), so "don't move if the destination overlaps
someone" converges to the same standoff distance as an exact clamp within a
fraction of a tile, at a fraction of the complexity.

Units can start out overlapping: a swarm is dropped within half a tile, and two
cards may land on one spot. Between those only steps that do not lead further
apart are rejected. Rejecting every step would lock them in place for good.

Friends squeeze past each other, as they push one another aside in the game: past one
who stands and fights, and past one who has farther to go to his own target, so that
somebody can always go on. Without it a swarm got stuck for good where it had to
squeeze onto a bridge, and nobody passed a friend who stood there and shot.

One that walks only to buildings (Hog Rider, Giant, Golem) goes through enemy
troops. In the game it pushes them aside: on recordings such a troop keeps 0.84 of
its pace with one straight ahead of it. Here nobody pushes, and nobody would ever
clear the way either. It does not fight them, so one Knight on a bridge stopped a
Golem for good. For the same reason nobody is stopped by a building of his own side:
one at the bank beside a bridge left no way round it.
"""
from __future__ import annotations

from src.simulator.constants import TargetType
from src.simulator.entities import Unit


SQUEEZE = 0.64      # how near two friends come then: 0.8 of the distance they keep, squared


def _lets_past(friend: Unit, mover: Unit) -> bool:
    return (friend.stats.speed > 0 and mover.way_left > 0
            and not 0 < friend.way_left <= mover.way_left)


def blocked(mover: Unit, nx: float, ny: float, all_units: list[Unit]) -> bool:
    """True if moving `mover` to (nx, ny) would overlap another ground body.

    The mover's own current attack target is exempt — a unit must always be
    able to close the last distance onto whatever it's trying to hit.

    Hot path: this runs per moving unit per tick, so it's O(n^2) per tick over
    the unit list. Kept tight deliberately — squared distances (no sqrt), an
    axis-aligned reject before the multiply, and locals hoisted out of the
    loop. Same predicate as the obvious `dist(...) < r1 + r2` version.
    """
    if mover.flying:
        return False
    mover_radius = mover.radius
    target_id = mover.target_id
    goes_through = mover.stats.targets == TargetType.BUILDINGS_ONLY
    for other in all_units:
        if other is mover or other.hp <= 0 or other.stats.flying:
            continue
        if target_id is not None and other.id == target_id:
            continue
        reach = mover_radius + other.radius
        dx = nx - other.x
        if dx > reach or dx < -reach:
            continue
        dy = ny - other.y
        if dy > reach or dy < -reach:
            continue
        gap = dx * dx + dy * dy
        if gap < reach * reach:
            if other.side == mover.side:
                if other.is_building or (
                        gap >= SQUEEZE * reach * reach and _lets_past(other, mover)):
                    continue
            elif goes_through and not other.is_building:
                continue
            # Two that overlap already (dropped on one spot) may still part.
            ox, oy = mover.x - other.x, mover.y - other.y
            if gap <= ox * ox + oy * oy:
                return True
    return False
