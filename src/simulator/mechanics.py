"""Unit-specific mechanics that change which card a good player picks (#36).

The simulator's generic move/target/hit loop covers most of the roster, but a
handful of cards are *defined* by a mechanic outside it, and those mechanics
are exactly the ones that drive card choice:

**Charge** (Prince, Dark Prince, Battle Ram, Ram Rider; the Royal Ghost). Moving unimpeded for a few tiles makes the unit faster and its
next hit far harder. Without it, "throw a Skeleton in front of the Prince" —
one of the cheapest positive trades in the game — is worth nothing, and the
policy has no reason to learn it.

**Ramp-up** (Inferno Tower, Inferno Dragon). Damage grows while locked on a
single target and resets on retarget or stun. Without it, Inferno is just a
mediocre single-target tower and the entire "swarm/zap the inferno" and
"never tank with a Golem into an unzapped Inferno" layer of play disappears.

**Stun resets wind-ups.** Zap on a Sparky and Lightning on an Inferno are
skill-defining plays *because* the stun resets the charge, the ramp, and the
attack wind-up. Modelled generically here rather than special-cased per card.

**Death effects** (Lava Hound pups, Golem golemites, Balloon and Giant
Skeleton death damage). A card whose value is mostly posthumous is priced
completely wrong without them.

**Tunnelling** (Miner, Goblin Drill). Deployable anywhere, which is a
placement rule rather than a combat one, but belongs in the same audit.

**Cards that bring other units** (Witch, Tombstone and the huts; Goblin Barrel
and Graveyard). Their units are the whole card. Without them a Tombstone only
stands there, and a policy learns to leave it in the hand.

Everything is config-driven from `configs/cards.yaml`; a card with none of
these fields set behaves exactly as before.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.simulator import combat
from src.simulator.constants import TIME_EPS, Side
from src.simulator.entities import PendingSpell, Tower, Unit
from src.simulator.targeting import dist

if TYPE_CHECKING:
    from src.simulator.cards import CardStats, TowerStats
    from src.simulator.engine import BattleEngine

# How far in front of a building's middle its units come out: a building is
# three tiles deep, and a unit half a tile in radius.
DOOR = 1.5


# ------------------------------------------------------------- first hit


def strike_time(stats: "CardStats | TowerStats") -> float:
    """Seconds from the moment a target is in reach to the hit on it.

    Of the time from one hit to the next, `load_time` can be done ahead. A beam
    (Inferno Tower) loads for longer than that, and on its target.
    """
    load = stats.load_time
    if load is None:
        return 0.0
    return load if load > stats.hit_speed else stats.hit_speed - load


def hold_strike(unit: "Unit", ahead: float = 0.0) -> None:
    """Nothing in reach yet, or another target than before: the strike is still
    to come. Only a charge or a dash hits the moment it connects. `ahead` is what
    this tick still takes off the cooldown."""
    if not unit.charged and not unit.dashing:
        unit.cooldown = max(unit.cooldown, strike_time(unit.stats) + ahead)


# --------------------------------------------------------------- charge


def has_charge(unit: "Unit") -> bool:
    return unit.stats.charge_distance > 0


def advance_charge(unit: "Unit", distance_moved: float) -> None:
    """Accumulate unimpeded travel toward the charge threshold."""
    if not has_charge(unit) or unit.charged:
        return
    unit.charge_progress += distance_moved
    if unit.charge_progress >= unit.stats.charge_distance - 1e-6:   # a sum of small steps
        unit.charged = True
        unit.cooldown = 0.0


def break_charge(unit: "Unit") -> None:
    """Reset the wind-up: blocked movement, a landed hit, or a stun.

    Resetting on *blocked movement* is what makes a cheap blocker work: the
    Prince that walks into a Skeleton stops accumulating and loses the charge
    it had banked.
    """
    unit.charge_progress = 0.0
    unit.charged = False
    unit.dash_target_id = None


def aim_dash(unit: "Unit", target: Unit | Tower, gap: float) -> None:
    """A Bandit dashes to a target that is neither too near nor too far, `gap`
    tiles from her. A dash ends with its target: she does not run on unhurt."""
    if unit.dash_target_id == target.id:
        return
    unit.dash_target_id = None
    if unit.stats.dash_from <= gap <= unit.stats.dash_to:
        unit.dash_target_id = target.id
        unit.cooldown = 0.0


def charge_speed(unit: "Unit") -> float:
    if unit.dashing:
        return unit.stats.dash_speed / unit.stats.speed
    return unit.stats.charge_speed_multiplier if unit.charged and has_charge(unit) else 1.0


# ----------------------------------------------------------------- ramp


def has_ramp(unit: "Unit") -> bool:
    return unit.stats.ramp_up_time > 0 and unit.stats.ramp_up_multiplier > 1.0


def advance_ramp(unit: "Unit", target_id: int | None, dt: float) -> None:
    """Grow the ramp while locked on one target; reset when it changes."""
    if not has_ramp(unit):
        return
    if target_id is None or target_id != unit.ramp_target_id:
        unit.ramp_target_id = target_id
        unit.ramp_time = 0.0
        return
    unit.ramp_time += dt


def break_ramp(unit: "Unit") -> None:
    unit.ramp_time = 0.0
    unit.ramp_target_id = None


def ramp_multiplier(unit: "Unit") -> float:
    if not has_ramp(unit):
        return 1.0
    progress = min(1.0, unit.ramp_time / unit.stats.ramp_up_time)
    return 1.0 + progress * (unit.stats.ramp_up_multiplier - 1.0)


# ---------------------------------------------------------------- attack


def attack_scale(unit: "Unit") -> float:
    """Damage multiplier from charge, dash and ramp for the hit about to land."""
    scale = ramp_multiplier(unit)
    if unit.dashing:
        scale *= unit.stats.dash_damage / unit.stats.damage
    if unit.charged and has_charge(unit):
        scale *= unit.stats.charge_damage_multiplier
    return scale


def on_attack(unit: "Unit") -> None:
    """A charge or a dash is spent by connecting; the ramp is not."""
    if unit.charged or unit.dashing:
        break_charge(unit)


# ----------------------------------------------------------------- stun


def on_stun(body: Unit | Tower) -> None:
    """Everything a stun resets.

    The attack cooldown goes back to full, which is why a 0.5s Zap costs a
    Sparky its entire 4-second wind-up rather than half a second. The target is
    let go: an X-Bow that was hitting a tower then takes whatever is nearest.
    """
    if isinstance(body, Unit):
        break_charge(body)
        break_ramp(body)
    body.cooldown = max(body.stats.hit_speed, strike_time(body.stats))
    body.target_id = None


def apply_stun(engine: "BattleEngine", bodies: list[Unit | Tower], x: float, y: float,
               radius: float, duration: float) -> None:
    """Stun every unit and tower in radius for `duration` seconds."""
    if duration <= 0:
        return
    for b in bodies:
        if b.hp > 0 and dist(x, y, b.x, b.y) <= radius + b.radius:
            stun(b, engine.time + duration)


def stun(body: Unit | Tower, until: float) -> None:
    body.frozen_until = max(body.frozen_until, until)
    on_stun(body)


# -------------------------------------------------------------------- slow


def slow(body: Unit | Tower, now: float, seconds: float, walk: float, hits: float) -> None:
    """Take a share off how fast `body` walks and hits (Ice Wizard: 0.35 of both).

    Of two slows only the stronger one works, as long as it lasts.
    """
    if now < body.slowed_until - TIME_EPS and body.slow_walk + body.slow_hits > walk + hits:
        return
    body.slow_walk, body.slow_hits = walk, hits
    body.slowed_until = now + seconds


def walk_pace(unit: Unit, now: float) -> float:
    return 1.0 - unit.slow_walk if now < unit.slowed_until - TIME_EPS else 1.0


def hit_pace(body: Unit | Tower, now: float) -> float:
    return 1.0 - body.slow_hits if now < body.slowed_until - TIME_EPS else 1.0


# ------------------------------------------------------ bringing other units


def _ahead(side: Side) -> float:
    """The direction in which the units of `side` attack."""
    return 1.0 if side == Side.BOTTOM else -1.0


def _around(count: int, radius: float, side: Side) -> list[tuple[float, float]]:
    """`count` places on a circle: the first one ahead, but a pair left and right."""
    turn = math.pi / 2 if count == 2 else 0.0
    angles = [turn + 2 * math.pi * k / count for k in range(count)]
    return [(radius * math.sin(a), _ahead(side) * radius * math.cos(a)) for a in angles]


def tick_spawner(unit: "Unit", engine: "BattleEngine", dt: float, events: list[dict]) -> None:
    """Let out the next wave of a standing card when it is due.

    Called only while the card can act, so a freeze delays the wave. A whole
    wave comes out at once; the half seconds between its units are part of
    `spawn_interval`.
    """
    stats = unit.stats
    if stats.spawn_interval <= 0:
        return
    unit.next_wave = (stats.spawn_first if unit.next_wave is None
                      else unit.next_wave - dt)
    if unit.next_wave > TIME_EPS:
        return
    unit.next_wave += stats.spawn_interval
    give_elixir(engine, unit.side, stats.spawn_elixir, events)
    if stats.spawn in engine.cards:
        count = stats.spawn_count
        if stats.spawn_radius > 0:
            places = _around(count, stats.spawn_radius, unit.side)
        elif unit.is_building:
            places = [(k - (count - 1) / 2, _ahead(unit.side) * DOOR) for k in range(count)]
        else:
            places = None
        engine.spawn_units(engine.cards[stats.spawn], unit.side, unit.x, unit.y,
                           count, places=places, ready_in=stats.spawn_ready)
        events.append({"type": "wave", "side": unit.side,
                       "card": stats.name, "spawned": stats.spawn})


def dig(engine: "BattleEngine", side: Side, card: "CardStats", x: float,
        y: float) -> PendingSpell:
    """Send a Miner or Goblin Drill on its way from the king tower to (x, y).

    Nobody can aim at it or hurt it there, so it is no unit before it comes up.
    """
    king = engine._king_of(side)
    return PendingSpell(side=side, x=x, y=y, radius=0.0, damage=0.0, tower_multiplier=0.0,
                        resolve_at=engine.time + dist(king.x, king.y, x, y) / card.dig_speed,
                        card_name=card.name)


def comes_up(spell: PendingSpell, engine: "BattleEngine", events: list[dict]) -> bool:
    """Whether `spell` is one that digs. If so, it stands on the board now."""
    card = engine.cards.get(spell.card_name)
    if card is None or not card.dig_speed:
        return False
    for u in engine.spawn_units(card, spell.side, spell.x, spell.y):
        events.append({"type": "spawn", "side": u.side, "card": card.name, "unit_id": u.id})
    return True


def spawn_from_spell(spell: "PendingSpell", engine: "BattleEngine", events: list[dict]) -> None:
    """The units a spell brings: Goblins where their barrel lands, a Barbarian
    where his stops rolling, and Skeletons one by one on the Graveyard's rim."""
    stats = engine.cards.get(spell.card_name)
    if stats is None or stats.spawn not in engine.cards:
        return
    places = None
    if stats.spawn_radius > 0:
        rim = [(engine.rng.uniform(0.0, 2 * math.pi),
                engine.rng.uniform(stats.spawn_radius, spell.radius))
               for _ in range(stats.spawn_count)]
        places = [(r * math.sin(a), r * math.cos(a)) for a, r in rim]
    engine.spawn_units(engine.cards[stats.spawn], spell.side, spell.x,
                       spell.y + _ahead(spell.side) * spell.roll_range,
                       stats.spawn_count, places=places, ready_in=stats.spawn_ready)
    events.append({"type": "wave", "side": spell.side,
                   "card": stats.name, "spawned": stats.spawn})


def give_elixir(engine: "BattleEngine", side: Side, amount: float, events: list[dict]) -> None:
    """Elixir from a card; an amount below 0 goes to the enemy."""
    if not amount:
        return
    owner = side if amount > 0 else side.other
    leak = engine.players[owner].gain(abs(amount))
    if leak > 0:
        events.append({"type": "leak", "side": owner, "amount": leak})


# ----------------------------------------------------------------- death


def wears_out(building: "Unit", now: float, dt: float) -> bool:
    """Take this tick's share of a building's health, which it loses evenly over
    its lifetime. Whether that, or its time, is up now.

    Nobody did this damage, so no event tells of it. The building still stands in
    the tick in which its time is up: hence `+ dt`.
    """
    building.hp -= building.stats.hp * dt / (building.stats.lifetime + dt)
    return building.hp <= 0 or now + TIME_EPS >= building.expires_at


def on_unit_death(unit: "Unit", engine: "BattleEngine", events: list[dict]) -> None:
    """Death spawns, death damage and death elixir, also for a building whose
    time is up.

    Death damage hits *enemies of the dying unit* — a Balloon's payload and a
    Giant Skeleton's bomb are offensive, so they must not clip the owner's own
    push. These two lie there for a while first (`death_delay`): time to walk away.
    """
    stats = unit.stats
    give_elixir(engine, unit.side, stats.death_elixir, events)
    if stats.death_spawn and stats.death_spawn in engine.cards:
        spawn = engine.cards[stats.death_spawn]
        count = stats.death_spawn_count or spawn.count
        places = (_around(count, stats.spawn_radius, unit.side)
                  if stats.spawn_radius > 0 else None)
        engine.spawn_units(spawn, unit.side, unit.x, unit.y, count,
                           places=places, ready_in=stats.spawn_ready)
        events.append({"type": "death_spawn", "side": unit.side,
                       "card": stats.name, "spawned": stats.death_spawn})

    if stats.death_damage > 0 and stats.death_damage_radius > 0:
        blast = PendingSpell(
            side=unit.side, x=unit.x, y=unit.y, radius=stats.death_damage_radius,
            damage=stats.death_damage, tower_multiplier=1.0,
            resolve_at=engine.time + stats.death_delay, card_name=stats.name)
        if stats.death_delay > 0:
            engine.spells.append(blast)
        else:
            combat.resolve_spell(blast, engine.units_of(unit.side.other),
                                 engine.towers_of(unit.side.other), events)
        events.append({"type": "death_damage", "side": unit.side,
                       "card": stats.name, "amount": stats.death_damage})
