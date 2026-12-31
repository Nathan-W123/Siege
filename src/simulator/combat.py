"""Damage application: unit attacks (with splash) and spell resolution.

All damage flows through these helpers so the event log stays consistent.
Events are dicts consumed by rewards/metrics:
  {"type": "tower_damage", "side": <tower side>, "amount": float}
  {"type": "tower_fall",   "side": <tower side>, "kind": str}
  {"type": "death",        "side": <unit side>,  "value": float}   # elixir paid for it
"""
from __future__ import annotations

import math
from collections.abc import Iterable

from src.simulator.cards import CardStats
from src.simulator.constants import Side, TargetType
from src.simulator.entities import PendingSpell, Tower, Unit
from src.simulator.targeting import dist, edge_dist


def damage_tower(tower: Tower, amount: float, events: list[dict]) -> None:
    amount = min(amount, tower.hp)
    if amount <= 0:
        return
    tower.hp -= amount
    events.append({"type": "tower_damage", "side": tower.side, "amount": amount})
    if tower.hp <= 0:
        events.append({"type": "tower_fall", "side": tower.side, "kind": tower.kind})


def damage_unit(unit: Unit, amount: float, events: list[dict]) -> None:
    if unit.hp <= 0 or unit.dashing:
        return
    if unit.shield_hp > 0:
        absorbed = min(amount, unit.shield_hp)
        unit.shield_hp -= absorbed
        # A shield that a card comes with takes the whole hit that breaks it.
        amount = 0.0 if unit.stats.shield else amount - absorbed
    if amount <= 0:
        return
    unit.hp -= amount
    if unit.hp <= 0:
        events.append({"type": "death", "side": unit.side, "value": unit.elixir_paid})


def deal(body: Unit | Tower, amount: float, events: list[dict], tower_share: float = 1.0) -> None:
    """Damage to a unit, or to a tower, which takes only its share of it."""
    if isinstance(body, Tower):
        damage_tower(body, amount * tower_share, events)
    else:
        damage_unit(body, amount, events)


def exposed(attacker: Unit, units: Iterable[Unit],
            towers: Iterable[Tower]) -> list[Unit | Tower]:
    """The enemies that a blast of `attacker` would hurt, wherever they stand.

    It reaches what he may aim at, and a hidden Royal Ghost. Only those that run at nothing
    but buildings (Wall Breakers) also hurt the troops beside their target, on the ground
    and in the air."""
    targets = attacker.stats.targets
    everything = targets in (TargetType.BOTH, TargetType.BUILDINGS_ONLY)
    return [b for b in (*units, *towers)
            if b.side != attacker.side and b.hp > 0 and not b.underground
            and (everything or b.flying == (targets == TargetType.AIR))]


def _beam_targets(attacker: Unit, target: Unit | Tower,
                  others: list[Unit | Tower]) -> list[Unit | Tower]:
    """Where the beams of one attack go: to the target, then to the nearest others in
    reach. Those that find nobody else hit the target as well."""
    beams = attacker.stats.targets_at_once
    in_reach = [b for b in others if b is not target and not b.hidden
                and edge_dist(attacker, b) <= attacker.stats.range]
    hit = [target, *sorted(in_reach, key=lambda b: edge_dist(attacker, b))[:beams - 1]]
    return hit + [target] * (beams - len(hit))


def way_to(attacker: Unit, target: Unit | Tower) -> tuple[float, float]:
    """The direction from one to the other, or ahead if they stand on one spot."""
    dx, dy = target.x - attacker.x, target.y - attacker.y
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return 0.0, 1.0 if attacker.side == Side.BOTTOM else -1.0
    return dx / d, dy / d


def _fan(stats: CardStats, way: tuple[float, float], side: Side) -> list[tuple[float, float]]:
    """The directions of the shots of one attack: the first one straight, the others in
    turn to its two sides. For the two players they are mirror images."""
    ways = []
    for k in range(stats.sparks or stats.shots):
        angle = math.radians((k + 1) // 2 * stats.fan * (1 if k % 2 else -1))
        c, s = math.cos(angle), math.sin(angle) * (1 if side == Side.BOTTOM else -1)
        ways.append((way[0] * c - way[1] * s, way[0] * s + way[1] * c))
    return ways


def _met(stats: CardStats, body: Unit | Tower, start: tuple[float, float],
         end: tuple[float, float]) -> float | None:
    """How far a shot from `start` to `end` has flown when it touches `body`: 0 or less if
    it does so at once, and None if it passes it by."""
    dx, dy = body.x - start[0], body.y - start[1]
    reach = stats.splash_radius + body.radius
    gap = math.hypot(dx, dy) - reach - stats.lane_start_extra
    if gap <= 0:
        return gap
    length = math.dist(start, end)
    way = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    aside = dx * way[1] - dy * way[0]
    if abs(aside) > reach:
        return None
    flown = dx * way[0] + dy * way[1] - math.sqrt(reach * reach - aside * aside)
    return flown if 0 <= flown <= length else None


def fly(stats: CardStats, x: float, y: float, way: tuple[float, float],
        shot: tuple[float, float], damage: float, enemies: list[Unit | Tower],
        events: list[dict], stops: bool = False) -> list[Unit | Tower]:
    """One shot of a unit at (x, y) with its target in the direction `way`: it starts in
    front of the unit, and ends `lane` tiles from it in the direction `shot`. It hurts
    everything in its way, or if it `stops` there only the first body that still stands.
    Returns what it hit."""
    start = x + stats.lane_start * way[0], y + stats.lane_start * way[1]
    end = x + stats.lane * shot[0], y + stats.lane * shot[1]
    met = [(d, b) for b in enemies if b.hp > 0
           and (d := _met(stats, b, start, end)) is not None]
    if stops:
        met = sorted(met, key=lambda m: m[0])[:1]
    for _, body in met:
        deal(body, damage, events, stats.tower_multiplier)
    return [body for _, body in met]


def apply_attack(
    attacker: Unit | Tower,
    target: Unit | Tower,
    units: Iterable[Unit],
    events: list[dict],
    damage_scale: float = 1.0,
    towers: Iterable[Tower] = (),
) -> list[Unit | Tower]:
    """Deal one hit; splash attackers damage everything legal around the target or in
    the way of their shot, units and towers alike. Returns everything it hit, and what
    it hit twice also twice.

    `units` and `towers` are all that might stand there; the attacker's own side among
    them is spared.

    `damage_scale` carries the per-hit multipliers that live outside the
    attacker's persistent state — charge and inferno ramp (see
    `src.simulator.mechanics`) — so those mechanics don't have to smuggle
    themselves through `damage_multiplier`, which belongs to hero buffs and
    has a different lifetime.
    """
    stats = attacker.stats
    if isinstance(attacker, Tower):
        deal(target, stats.damage, events)
        return [target]
    damage = stats.damage * damage_scale * attacker.damage_multiplier
    hit: list[Unit | Tower] = [target]
    if stats.lane > 0:
        way, enemies = way_to(attacker, target), exposed(attacker, units, towers)
        origin = target if stats.sparks else attacker
        return [b for shot in _fan(stats, way, attacker.side)
                for b in fly(stats, origin.x, origin.y, way, shot, damage, enemies, events,
                             stats.shots > 1)]
    if stats.splash_radius > 0:
        centre = attacker if stats.splash_around_self else target
        hit += [b for b in exposed(attacker, units, towers) if b is not target
                and dist(centre.x, centre.y, b.x, b.y) <= stats.splash_radius + b.radius]
    elif stats.targets_at_once > 1:
        hit = _beam_targets(attacker, target, exposed(attacker, units, towers))
    for body in hit:
        deal(body, damage, events, stats.tower_multiplier)
    return hit


def resolve_spell(
    spell: PendingSpell,
    enemy_units: list[Unit],
    enemy_towers: list[Tower],
    events: list[dict],
) -> None:
    """One hit on every enemy unit and tower the spell covers (reduced vs towers)."""
    for e in enemy_units:
        if e.hp > 0 and spell.hits(e):
            damage_unit(e, spell.damage_to(e), events)
    for t in enemy_towers:
        if t.hp > 0 and spell.hits(t):
            damage_tower(t, spell.damage_to(t), events)
