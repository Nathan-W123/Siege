"""Target acquisition, lock-on, and retarget rules for units and towers."""
from __future__ import annotations

import math

from src.simulator.constants import TargetType
from src.simulator.entities import Tower, Unit


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def edge_dist(a, b) -> float:
    """Center distance minus body radii (edge-to-edge, floored at 0)."""
    return max(0.0, dist(a.x, a.y, b.x, b.y) - a.radius - b.radius)


def _in_sight(unit: Unit, other: Unit | Tower) -> float | None:
    """The edge distance to `other`, or None if the unit does not see it."""
    stats, bodies = unit.stats, unit.radius + other.radius
    aside, ahead = abs(other.x - unit.x) - bodies, abs(other.y - unit.y) - bodies
    if (aside > (stats.sight_aside or stats.sight_range)
            or ahead > (stats.sight_ahead or stats.sight_range)):
        return None
    d = edge_dist(unit, other)
    return d if d <= stats.sight_range and not _too_near(unit, other, d) else None


def _too_near(unit: Unit, other: Unit | Tower, d: float) -> bool:
    """Whether `other`, `d` tiles from edge to edge, stands in the blind ring of a Mortar.
    What counts there is its middle, not its edge."""
    return d + other.radius < unit.stats.min_range


def unit_acquire(unit: Unit, enemies: list[Unit], enemy_towers: list[Tower]) -> int | None:
    """What a unit goes for: the nearest enemy in sight that it can attack, where a
    tower counts like any other; with none in sight, the nearest tower."""
    best_id, best_d = None, float("inf")
    for e in enemies:
        d = _in_sight(unit, e)
        if d is not None and d < best_d and unit.can_target(e.flying, e.is_building):
            best_id, best_d = e.id, d
    seen = best_id is not None
    for t in enemy_towers:
        d = _in_sight(unit, t) if seen else edge_dist(unit, t)
        if d is not None and d < best_d:
            best_id, best_d = t.id, d
    return best_id


def unit_keeps_lock(unit: Unit, target: Unit | Tower | None) -> bool:
    """Whether a unit stays with its target instead of looking for the nearest one.

    One that it can hit is kept until it is dead or out of reach. On its way a unit
    turns to whatever comes nearer: that is how a cheap troop distracts an attack,
    and how a building pulls a Hog Rider off the tower."""
    if target is None or target.hp <= 0:
        return False
    d = edge_dist(unit, target)
    return d <= unit.stats.range and not _too_near(unit, target, d)


def tower_acquire(tower: Tower, enemies: list[Unit]) -> int | None:
    """Towers hit air and ground; nearest enemy within attack range."""
    best_id, best_d = None, float("inf")
    for e in enemies:
        d = edge_dist(tower, e)
        if d <= tower.stats.range and d < best_d:
            best_id, best_d = e.id, d
    return best_id


def tower_keeps_lock(tower: Tower, target: Unit | None) -> bool:
    if target is None or target.hp <= 0:
        return False
    return edge_dist(tower, target) <= tower.stats.range
