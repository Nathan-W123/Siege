"""Unit movement: straight-line waypoints with bridge routing across the river."""
from __future__ import annotations

import math

from src.simulator.cards import ArenaConfig
from src.simulator.constants import Side
from src.simulator.entities import Unit


def _bank(y: float, arena: ArenaConfig) -> int:
    """-1 below the river, 1 above it, 0 in the band that only the bridges cross."""
    return -1 if y < arena.river_y_min else int(y > arena.river_y_max)


def in_the_river(x: float, y: float, arena: ArenaConfig) -> bool:
    """In the water, not on a bridge."""
    return (_bank(y, arena) == 0
            and all(abs(x - b) > arena.bridge_half_width + 1e-6 for b in arena.bridge_xs))


def goes_ashore(unit: Unit, target_y: float, arena: ArenaConfig) -> bool:
    """Whether it came into reach of a target on land while it was still over the
    water. No jump and no dash ends there."""
    if not arena.river_y_min <= unit.y <= arena.river_y_max:    # nearly always
        return False
    return (not unit.flying and _bank(target_y, arena) != 0
            and in_the_river(unit.x, unit.y, arena))


def waypoint_toward(unit: Unit, tx: float, ty: float, arena: ArenaConfig) -> tuple[float, float]:
    """Next point to walk toward. Ground units route via the nearest bridge, but
    for those that jump or dash over the river."""
    here, there = _bank(unit.y, arena), _bank(ty, arena)
    if here == there != 0 or unit.crosses_river:
        return tx, ty
    bx, half = min(arena.bridge_xs, key=lambda b: abs(b - unit.x)), arena.bridge_half_width
    # Over a bridge everybody keeps to the side on which he comes. If all of them made
    # for its middle, those of a swarm would stand in each other's way there for good.
    lane = min(max(unit.x, bx - half), bx + half)
    if here == 0:
        # On a bridge: leave it at its end, not over its side into the water, and
        # stay on it while somebody jumps over beside it.
        if there == 0:
            return min(max(tx, bx - half), bx + half), ty
        exit_y = arena.river_y_max + 0.1 if there > 0 else arena.river_y_min - 0.1
        if in_the_river(unit.x, unit.y, arena):
            return unit.x, exit_y
        return lane, exit_y
    if there == 0 and in_the_river(tx, ty, arena):
        # It jumps over: meet it at the bank.
        return tx, arena.river_y_min - 0.1 if here < 0 else arena.river_y_max + 0.1
    if abs(unit.x - lane) < 1e-6:
        # Walk straight through the river band along the bridge.
        return lane, arena.river_y_max + 0.1 if here < 0 else arena.river_y_min - 0.1
    # Walk along own side to the bridge entrance first (no corner-cutting into water).
    return lane, arena.river_y_min - 0.1 if here < 0 else arena.river_y_max + 0.1


def next_position(unit: Unit, wx: float, wy: float, dt: float,
                  extra_speed: float = 1.0) -> tuple[float, float]:
    """Where `unit` would end up walking toward (wx, wy) this tick, ignoring collision.

    `extra_speed` carries transient multipliers: a Prince's charge (see
    `mechanics.charge_speed`), a slow or a Rage (`mechanics.walk_pace`).
    """
    dx, dy = wx - unit.x, wy - unit.y
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return unit.x, unit.y
    move = min(unit.stats.speed * extra_speed * dt, d)
    return unit.x + dx / d * move, unit.y + dy / d * move


# Sidestep angles (radians) tried, in order, when the direct step is blocked:
# progressively more lateral. The near-perpendicular entries matter — against
# a body directly ahead, any forward-leaning step still closes the distance,
# so only a mostly-sideways one is actually clear.
_SIDESTEP_ANGLES = (0.6, -0.6, 1.2, -1.2, 1.6, -1.6)


def avoid_obstacle(unit: Unit, nx: float, ny: float, all_units: list[Unit],
                   arena: ArenaConfig) -> tuple[float, float] | None:
    """Steer around a blocking body instead of standing still against it.

    Straight-line movement plus reject-on-overlap means a unit that walks
    into the side of a tank simply stops and stays stopped: its waypoint
    never changes, so it re-proposes the same blocked step forever. Real
    units flow around each other, and the difference shows up in exactly the
    situations players engineer on purpose — funnelling a push into one lane,
    or a tank shielding the support behind it.

    A cheap fix rather than a full navmesh: try the direct step, then a few
    rotations of the step vector, and take the first that is clear. That
    recovers "walk around it" behaviour without a pathfinder. None if
    everything is blocked: the unit stays where it is.
    """
    from src.simulator import collision

    if not collision.blocked(unit, nx, ny, all_units):
        return nx, ny
    dx, dy = nx - unit.x, ny - unit.y
    step = math.hypot(dx, dy)
    if step < 1e-9:
        return nx, ny
    base = math.atan2(dy, dx)
    turn = 1 if unit.side == Side.BOTTOM else -1    # both sides seen from their own king
    for offset in _SIDESTEP_ANGLES:
        angle = base + turn * offset
        cx = min(max(unit.x + math.cos(angle) * step, 0.0), arena.width - 0.01)
        cy = min(max(unit.y + math.sin(angle) * step, 0.0), arena.height - 0.01)
        if _in_the_water(unit, cx, cy, arena):
            continue
        if not collision.blocked(unit, cx, cy, all_units):
            return cx, cy
    return None


def _in_the_water(unit: Unit, x: float, y: float, arena: ArenaConfig) -> bool:
    """Whether a sidestep would leave the banks and the bridges. On a bridge there
    is room for two: without it, two that do not fight each other, such as a Hog
    Rider and another one, would stand face to face there for good."""
    return not unit.crosses_river and in_the_river(x, y, arena)


def put(unit: Unit, x: float, y: float, arena: ArenaConfig) -> None:
    """Bring `unit` to (x, y) by force. It stays on the board, and one that walks
    stays out of the water: on the bank where it was, or on the bridge."""
    x = min(max(x, 0.0), arena.width - 0.01)
    y = min(max(y, 0.0), arena.height - 0.01)
    if _in_the_water(unit, x, y, arena):
        bank = _bank(unit.y, arena)
        if bank:
            y = arena.river_y_max + 0.1 if bank > 0 else arena.river_y_min - 0.1
        else:
            half = arena.bridge_half_width
            bridge = min(arena.bridge_xs, key=lambda b: abs(b - unit.x))
            x = min(max(x, bridge - half), bridge + half)
    unit.x, unit.y = x, y


def step_toward(unit: Unit, wx: float, wy: float, dt: float) -> None:
    unit.x, unit.y = next_position(unit, wx, wy, dt)
