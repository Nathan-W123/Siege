"""Damage application: unit attacks (with splash) and spell resolution.

All damage flows through these helpers so the event log stays consistent.
Events are dicts consumed by rewards/metrics:
  {"type": "tower_damage", "side": <tower side>, "amount": float}
  {"type": "tower_fall",   "side": <tower side>, "kind": str}
  {"type": "death",        "side": <unit side>,  "value": float}   # elixir value
"""
from __future__ import annotations

from collections.abc import Iterable

from src.simulator.constants import TargetType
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
    if unit.hp <= 0:
        return
    if unit.shield_hp > 0:
        absorbed = min(amount, unit.shield_hp)
        unit.shield_hp -= absorbed
        amount -= absorbed
    if amount <= 0:
        return
    unit.hp -= amount
    if unit.hp <= 0:
        events.append({"type": "death", "side": unit.side, "value": unit.elixir_value})


def deal(body: Unit | Tower, amount: float, events: list[dict], tower_share: float = 1.0) -> None:
    """Damage to a unit, or to a tower, which takes only its share of it."""
    if isinstance(body, Tower):
        damage_tower(body, amount * tower_share, events)
    else:
        damage_unit(body, amount, events)


def exposed(attacker: Unit, units: Iterable[Unit],
            towers: Iterable[Tower]) -> list[Unit | Tower]:
    """The enemies that a blast of `attacker` would hurt, wherever they stand.

    It reaches what he may aim at. Only those that run at nothing but buildings (Wall
    Breakers) also hurt the troops beside their target, on the ground and in the air."""
    targets = attacker.stats.targets
    everything = targets in (TargetType.BOTH, TargetType.BUILDINGS_ONLY)
    return [b for b in (*units, *towers)
            if b.side != attacker.side and b.hp > 0
            and (everything or b.flying == (targets == TargetType.AIR))]


def _beam_targets(attacker: Unit, target: Unit | Tower,
                  others: list[Unit | Tower]) -> list[Unit | Tower]:
    """Where the beams of one attack go: to the target, then to the nearest others in
    reach. Those that find nobody else hit the target as well."""
    beams = attacker.stats.targets_at_once
    in_reach = [b for b in others if b is not target
                and edge_dist(attacker, b) <= attacker.stats.range]
    hit = [target, *sorted(in_reach, key=lambda b: edge_dist(attacker, b))[:beams - 1]]
    return hit + [target] * (beams - len(hit))


def apply_attack(
    attacker: Unit | Tower,
    target: Unit | Tower,
    units: Iterable[Unit],
    events: list[dict],
    damage_scale: float = 1.0,
    towers: Iterable[Tower] = (),
) -> list[Unit | Tower]:
    """Deal one hit; splash attackers damage everything legal around the target, units
    and towers alike. Returns everything it hit, and what it hit twice also twice.

    `units` and `towers` are all that might stand there; the attacker's own side among
    them is spared.

    `damage_scale` carries the per-hit multipliers that live outside the
    attacker's persistent state — charge and inferno ramp (see
    `src.simulator.mechanics`) — so those mechanics don't have to smuggle
    themselves through `damage_multiplier`, which belongs to Rage and hero
    buffs and has a different lifetime.
    """
    stats = attacker.stats
    if isinstance(attacker, Tower):
        deal(target, stats.damage, events)
        return [target]
    damage = stats.damage * damage_scale * attacker.damage_multiplier
    hit: list[Unit | Tower] = [target]
    if stats.splash_radius > 0:
        hit += [b for b in exposed(attacker, units, towers) if b is not target
                and dist(target.x, target.y, b.x, b.y) <= stats.splash_radius + b.radius]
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
    """Damage to every enemy unit and tower the spell covers (reduced vs towers)."""
    for e in enemy_units:
        if e.hp > 0 and spell.hits(e):
            damage_unit(e, spell.damage, events)
    for t in enemy_towers:
        if t.hp > 0 and spell.hits(t):
            damage_tower(t, spell.damage * spell.tower_multiplier, events)
