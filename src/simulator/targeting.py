"""Target acquisition, lock-on, and retarget rules for units and towers."""
from __future__ import annotations

import math

from src.simulator.constants import TargetType
from src.simulator.entities import Tower, Unit


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def edge_dist(a, b) -> float:
    """Center distance minus body radii (edge-to-edge, floored at 0)."""
    d = math.hypot(a.x - b.x, a.y - b.y) - a.radius - b.radius
    return d if d > 0.0 else 0.0


def unit_acquire(unit: Unit, enemies: list[Unit], enemy_towers: list[Tower]) -> int | None:
    """What a unit goes for: the nearest enemy in sight that it can attack, where a
    tower counts like any other; with none in sight, the princess tower of its lane,
    or the king once that has fallen. Nobody changes lanes for the other one.

    Hot path: every unit on its way asks this in every tick."""
    stats, x, y, radius = unit.stats, unit.x, unit.y, unit.radius
    sight, least = stats.sight_range, stats.min_range
    wide, deep = stats.sight_aside or sight, stats.sight_ahead or sight

    def in_sight(other: Unit | Tower) -> float | None:
        """The edge distance to `other`, or None if the unit does not see it."""
        bodies = radius + other.radius
        if abs(other.x - x) - bodies > wide or abs(other.y - y) - bodies > deep:
            return None
        d = edge_dist(unit, other)
        return d if d <= sight and least <= d + other.radius else None

    best_id, best_d = None, float("inf")
    for e in enemies:
        d = in_sight(e)
        if (d is not None and d < best_d and not e.hidden
                and unit.can_target(e.flying, e.is_building)):
            best_id, best_d = e.id, d
    seen = best_id is not None
    king = next((t.x for t in enemy_towers if t.is_king), x)
    for t in enemy_towers:
        if not t.is_king and (t.x > king) != (x > king):
            continue
        d = in_sight(t) if seen else edge_dist(unit, t)
        if d is not None and d < best_d:
            best_id, best_d = t.id, d
    return best_id


def unit_keeps_lock(unit: Unit, target: Unit | Tower | None) -> bool:
    """Whether a unit stays with its target instead of looking for the nearest one.

    One that it can hit is kept until it is dead or out of reach. On its way a unit
    turns to whatever comes nearer: that is how a cheap troop distracts an attack,
    and how a building pulls a Hog Rider off the tower."""
    if target is None or target.hp <= 0 or target.hidden:
        return False
    d = edge_dist(unit, target)
    return d <= unit.stats.range and unit.stats.min_range <= d + target.radius


def tower_acquire(tower: Tower, enemies: list[Unit]) -> int | None:
    """Towers hit air and ground; nearest enemy within attack range."""
    best_id, best_d = None, float("inf")
    for e in enemies:
        d = edge_dist(tower, e)
        if d <= tower.stats.range and d < best_d and not e.hidden:
            best_id, best_d = e.id, d
    return best_id


def tower_keeps_lock(tower: Tower, target: Unit | None) -> bool:
    if target is None or target.hp <= 0 or target.hidden:
        return False
    return edge_dist(tower, target) <= tower.stats.range
