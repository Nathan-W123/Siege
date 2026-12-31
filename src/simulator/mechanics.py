"""Unit-specific mechanics that change which card a good player picks (#36).

The simulator's generic move/target/hit loop covers most of the roster, but a
handful of cards are *defined* by a mechanic outside it, and those mechanics
are exactly the ones that drive card choice:

**Charge** (Prince, Dark Prince, Battle Ram, Ram Rider). Moving unimpeded for
a few tiles makes the unit faster and its next hit far harder. Without it,
"throw a Skeleton in front of the Prince" — one of the cheapest positive
trades in the game — is worth nothing, and the policy has no reason to learn
it.

**Hiding** (Royal Ghost, Tesla). Nobody can aim at them while they have
nothing to hit, so a Ghost reaches the bridge unhurt and an X-Bow cannot
shoot a Tesla from afar. Splash and spells still hurt the Ghost, but hardly
any of them reaches a Tesla that is down.

**Ramp-up** (Inferno Tower, Inferno Dragon, Mighty Miner). Damage grows in
stages while locked on a single target and resets on retarget or stun. Without
it, Inferno is just a mediocre single-target tower and the entire "swarm/zap
the inferno" and "never tank with a Golem into an unzapped Inferno" layer of
play disappears.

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

from src.simulator import combat, movement
from src.simulator.constants import TIME_EPS, Side
from src.simulator.entities import Blow, Hook, PendingSpell, Tower, Unit
from src.simulator.targeting import dist, edge_dist, unit_keeps_lock

if TYPE_CHECKING:
    from src.simulator.cards import CardStats
    from src.simulator.engine import BattleEngine

# Seconds that a push of one tile takes. It gets slower all the time, so that four
# times the way takes only twice as long.
PUSH_TIME = 0.45
# In a Rage everything goes at 130%: walking, hitting and calling others.
RAGE_PACE = 1.3
# How far in front of a building's middle its units come out: a building is
# three tiles deep, and a unit half a tile in radius.
DOOR = 1.5
# The Fisherman's hook, in tiles per second: thrown, dragging him to a building, and
# with a troop on it for every tile per second that this one walks, 0.5 at least.
HOOK_FLIES, HOOK_DRAGS, HOOK_PULLS = 800 / 60, 450 / 60, 8.5
HOOK_GAP = 0.2                    # that it leaves between him and the troop


# ------------------------------------------------------------- first hit


def hold_strike(unit: "Unit", ahead: float = 0.0) -> None:
    """Nothing in reach yet, or another target than before: the strike is still
    to come, and before it a Tesla has to come up. Only a charge or a dash hits the
    moment it connects. `ahead` is what this tick still takes off the cooldown."""
    if not unit.charged and (unit.dash_target_id is None or not unit.dashing):
        strike = unit.stats.strike + ahead
        if unit.hidden:
            strike += unit.stats.up_time
        if unit.cooldown < strike:
            unit.cooldown = strike


# --------------------------------------------------------------- hiding


def hide(unit: "Unit", engine: "BattleEngine") -> None:
    """A Royal Ghost and a Tesla are out of sight when they had nobody in reach for a
    while (`CardStats.hides_after`), he from the moment he is played. A Tesla that is
    frozen stays as it is."""
    if unit.is_building and engine._is_frozen(unit):
        unit.hides_at += engine.arena.dt
        return
    if unit_keeps_lock(unit, engine._by_id.get(unit.target_id)):
        unit.hides_at = engine.time + unit.stats.hides_after
    unit.hidden = engine.time > unit.hides_at + TIME_EPS


# --------------------------------------------------------------- charge


def has_charge(unit: "Unit") -> bool:
    return unit.stats.charge_distance > 0


def advance_charge(unit: "Unit", distance_moved: float) -> None:
    """Accumulate unimpeded travel toward the charge threshold."""
    if unit.stats.charge_distance <= 0 or unit.charged:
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


def aim_dash(unit: "Unit", target: Unit | Tower, engine: "BattleEngine") -> bool:
    """A Bandit dashes to a target that is neither too near nor too far. Before that she
    stands and charges for a moment: True while she does. She begins again for another
    target and after a stun, but not because it comes nearer. A dash ends with its target:
    she does not run on unhurt."""
    stats = unit.stats
    if unit.dash_target_id == target.id and unit.cooldown <= TIME_EPS:
        return False
    unit.dash_target_id = None              # it has gone, or she has struck it
    gap = edge_dist(unit, target)
    if unit.dash_aim_id != target.id or gap <= stats.range:
        unit.dash_aim_id = None
        if (not stats.dash_from <= gap <= stats.dash_to
                or movement.in_the_river(unit.x, unit.y, engine.arena)):
            return False
        unit.dash_aim_id, unit.dash_wait = target.id, stats.dash_wait
    if unit.dash_wait > TIME_EPS:
        unit.dash_wait -= engine.arena.dt * hit_pace(unit, engine.time)
        return True
    unit.dash_aim_id, unit.dash_target_id = None, target.id
    unit.cooldown = 0.0
    return False


def charge_speed(unit: "Unit") -> float:
    if unit.dash_target_id is not None:         # `aim_dash` has just seen to it
        return unit.stats.dash_speed / unit.stats.speed
    return unit.stats.charge_speed_multiplier if unit.charged and has_charge(unit) else 1.0


# ----------------------------------------------------------------- ramp


def has_ramp(unit: "Unit") -> bool:
    return bool(unit.stats.ramp_stages)


def advance_ramp(unit: "Unit", target_id: int | None, dt: float) -> None:
    """Count the time since the first hit on one target, `None` for none in reach. On
    its way and while it loads a beam does not grow."""
    if target_id is not None and target_id == unit.ramp_target_id:
        unit.ramp_time += dt
        return
    unit.ramp_time = 0.0
    unit.ramp_target_id = target_id if unit.cooldown <= TIME_EPS else None


def break_ramp(unit: "Unit") -> None:
    unit.ramp_time = 0.0
    unit.ramp_target_id = None


def ramp_multiplier(unit: "Unit") -> float:
    """The factor of the last stage that the beam has got to."""
    factor = 1.0
    for since, stage in unit.stats.ramp_stages:
        if unit.ramp_time >= since - TIME_EPS:
            factor = stage
    return factor


# ---------------------------------------------------------------- attack


def attack_scale(unit: "Unit") -> float:
    """Damage multiplier from charge, dash and ramp for the hit about to land."""
    scale = ramp_multiplier(unit)
    if unit.dashing:
        scale *= unit.stats.dash_damage / unit.stats.damage
    if unit.charged and has_charge(unit):
        scale *= unit.stats.charge_damage_multiplier
        if unit.charges_spent:
            scale *= unit.stats.charge_later
    return scale


def on_hit(unit: "Unit", target: Unit | Tower, hit: list[Unit | Tower],
           engine: "BattleEngine") -> None:
    """What a hit does besides its damage, to everything it touched and to those around."""
    stats, now = unit.stats, engine.time
    if stats.hit_stun > 0:
        for body in hit:
            stun(body, now + stats.hit_stun)
    if stats.hit_slow > 0:
        for body in hit:
            slow(body, now, stats.hit_slow, stats.slow_walk, stats.slow_hits)
    if stats.push_back > 0:
        for body in hit:
            push_back(engine, body, unit.x, unit.y, stats.push_back, stats.push_all)
    if stats.heal_hit > 0:
        # When all have struck: who is hurt in this tick is healed, whoever was first in line.
        middle = target if stats.one_shot else unit         # a spirit flies to its target
        engine.blows.append(Blow(now + engine.arena.dt, unit, middle.x, middle.y,
                                 heals=stats.heal_hit))
    if stats.lane_return > 0:
        way = combat.way_to(unit, target)
        unit.rooted_until = now + stats.lane_return
        unit.cooldown += stats.lane_return
        engine.blows.append(Blow(at=unit.rooted_until, unit=unit, x=unit.x, y=unit.y, way=way,
                                 damage=stats.damage * unit.damage_multiplier))
    if stats.recoil > 0:
        way = combat.way_to(unit, target)
        movement.put(unit, unit.x - way[0] * stats.recoil, unit.y - way[1] * stats.recoil,
                     engine.arena)


def on_attack(unit: "Unit") -> None:
    """A charge is spent by connecting; the ramp is not. Nor is a dash: nothing hurts a
    Bandit in the 0.1 s after it either, so it ends when she moves next (`aim_dash`)."""
    if unit.charged:
        break_charge(unit)
        unit.charges_spent += 1


def heal(engine: "BattleEngine", side: Side, x: float, y: float, radius: float,
         amount: float, healer: "Unit | None" = None) -> None:
    """Health for the troops of `side` around (x, y), but never more than they came with, and
    none for the healer herself. In the game it takes a second; here it comes at once."""
    for unit in engine.units_of(side):
        if (unit is not healer and not unit.is_building
                and dist(x, y, unit.x, unit.y) <= radius + unit.radius):
            unit.hp = min(unit.hp + amount, unit.max_hp)


def strike_back(attacker: Unit | Tower, hit: list[Unit | Tower], engine: "BattleEngine",
                events: list[dict]) -> None:
    """An Electro Giant pays an attack back, also his last: damage and a stun for a unit or
    tower that is near him. Not while he is stunned himself, and not to a Bandit in her
    dash. Spells, blasts and landings are no attacks and never come here."""
    for giant in {b.id: b for b in hit if isinstance(b, Unit) and b.stats.reflect_radius}.values():
        stats = giant.stats
        if (engine._is_frozen(giant) or edge_dist(giant, attacker) >= stats.reflect_radius
                or attacker.dashing):
            continue
        combat.deal(attacker, stats.reflect_tower_damage if isinstance(attacker, Tower)
                    else stats.reflect_damage, events)
        stun(attacker, engine.time + stats.reflect_stun)


# -------------------------------------------------------- between two hits


def between_hits(unit: "Unit", target: Unit | Tower | None, engine: "BattleEngine",
                 events: list[dict]) -> bool:
    """What a beam, a rider and a hook do in every tick, for the cards that have one
    (`CardStats.between_hits`). True if the unit is too busy with it to hit."""
    stats, dt = unit.stats, engine.arena.dt
    if stats.ramp_stages:
        # The time of a beam is that of its hits, so a slow holds it back too.
        burns = unit_keeps_lock(unit, target)
        advance_ramp(unit, unit.target_id if burns else None, dt * hit_pace(unit, engine.time))
    if stats.rider_damage > 0:
        _tick_rider(unit, engine, dt, events)
    return stats.hook_range > 0 and _tick_hook(unit, target, engine, dt)


def _tick_rider(unit: "Unit", engine: "BattleEngine", dt: float, events: list[dict]) -> None:
    """The Ram Rider's bola: for the nearest enemy troop, and before it for one that
    she has not slowed yet."""
    stats, now = unit.stats, engine.time
    unit.rider_cooldown -= dt * hit_pace(unit, now)
    if unit.rider_cooldown > stats.rider_strike:       # her arm is still down
        return
    near = [(is_slowed(e, now, stats.slow_walk), d, e.id, e)
            for e in engine.units if e.side != unit.side and e.hp > 0 and not e.is_building
            and not e.hidden and (d := edge_dist(unit, e)) <= stats.rider_range]
    if not near:
        unit.rider_cooldown = stats.rider_strike
    if not near or unit.rider_cooldown > TIME_EPS:
        return
    body = min(near)[-1]
    combat.deal(body, stats.rider_damage * unit.damage_multiplier, events)
    slow(body, now, stats.rider_slow, stats.slow_walk, stats.slow_hits)
    unit.rider_cooldown = stats.rider_hit_speed
    strike_back(unit, [body], engine, events)


def _tick_hook(unit: "Unit", target: Unit | Tower | None, engine: "BattleEngine",
               dt: float) -> bool:
    """Take aim, throw the hook and haul in. True for as long as this takes: he stands
    there and does not hit."""
    stats, now = unit.stats, engine.time

    def away(body: Unit | Tower) -> float:
        return dist(unit.x, unit.y, body.x, body.y) - body.radius

    if unit.hook is None:
        if target is None or not stats.hook_min_range <= away(target) <= stats.hook_range:
            return False
        unit.hook = Hook(target.id, stats.hook_load)
    hook = unit.hook
    body = engine._by_id.get(hook.target_id)
    if body is None or body.hp <= 0 or (hook.left > 0 and away(body) > stats.hook_range):
        unit.hook = None
        return False
    unit.rooted_until = now + 1.5 * dt          # so for the next tick too
    if not hook.caught:
        hook.left -= dt * hit_pace(unit, now)
        if -hook.left * HOOK_FLIES < away(body) - unit.radius:
            return True
        if body.dashing:
            unit.hook, unit.cooldown = None, stats.hit_speed
            return True
        hook.caught = True
        for other in engine.units if _walks(body) else ():
            # It follows the last hook. Between two that pull it would hang for good.
            if other is not unit and other.hook and other.hook.caught and (
                    other.hook.target_id == body.id):
                other.hook = None
    if _haul_in(unit, body, now, dt):
        for mover in (unit, body):
            if _walks(mover) and not mover.flying:
                mover.y = engine._ashore(mover.x, mover.y)
        unit.hook, unit.cooldown = None, stats.hit_speed
    return True


def _walks(body: Unit | Tower) -> bool:
    return isinstance(body, Unit) and not body.is_building


def _haul_in(unit: "Unit", body: Unit | Tower, now: float, dt: float) -> bool:
    """Pull a troop to the Fisherman, or him to a building. True when it is done."""
    if not _walks(body):
        mover, to, gap, pace = unit, body, 0.0, HOOK_DRAGS
    else:
        mover, to, gap, pace = body, unit, HOOK_GAP, HOOK_PULLS * max(body.stats.speed, 0.5)
        break_charge(body)
        body.frozen_until = max(body.frozen_until, now + 1.5 * dt)
    way = combat.way_to(mover, to)
    left = edge_dist(mover, to) - gap
    step = max(min(pace * dt, left), 0.0)
    mover.x, mover.y = mover.x + way[0] * step, mover.y + way[1] * step
    return left <= pace * dt


# ------------------------------------------------------- blows that fall later


def land(unit: "Unit", engine: "BattleEngine") -> None:
    """A card has come down on the board: what it does to those around it is on its way."""
    if unit.stats.land_radius > 0:
        engine.blows.append(Blow(engine.time + unit.stats.land_delay, unit, unit.x, unit.y))


def deal_blows(engine: "BattleEngine", events: list[dict]) -> None:
    """The blows that are due: axes on their way back, what cards do to those around them
    where they land, and the healing that came with a hit."""
    due = [b for b in engine.blows if b.at <= engine.time + TIME_EPS]
    engine.blows = [b for b in engine.blows if b.at > engine.time + TIME_EPS]
    for blow in due:
        stats = blow.unit.stats
        enemies = combat.exposed(blow.unit, engine.units, engine.towers)
        if blow.way is not None:
            combat.fly(stats, blow.x, blow.y, blow.way, blow.way, blow.damage, enemies, events)
            continue
        if blow.heals > 0:
            heal(engine, blow.unit.side, blow.x, blow.y, stats.heal_radius, blow.heals, blow.unit)
            continue
        if stats.land_heal > 0:
            heal(engine, blow.unit.side, blow.x, blow.y, stats.land_radius, stats.land_heal)
            continue
        for body in enemies:
            if dist(blow.x, blow.y, body.x, body.y) <= stats.land_radius + body.radius:
                combat.deal(body, stats.land_damage, events, stats.land_tower_multiplier)
                if stats.land_push > 0:
                    push_back(engine, body, blow.x, blow.y, stats.land_push)
                if stats.land_stun > 0:
                    stun(body, engine.time + stats.land_stun)
                if stats.land_slow > 0:
                    slow(body, engine.time, stats.land_slow, stats.slow_walk, stats.slow_hits)


# ----------------------------------------------------------------- stun


def on_stun(body: Unit | Tower) -> None:
    """What a stun does besides holding `body` for its time.

    Its attack only pauses. But the target is let go, also from a hook, and the next one
    takes the whole strike, as any new target does: an X-Bow that was hitting a tower takes
    whatever is nearest. A charge, the ramp of a beam and Sparky's load start over, which
    is why a Zap of 0.5 s costs her all of her 4 seconds.
    """
    if isinstance(body, Unit):
        break_charge(body)
        break_ramp(body)
        body.dash_aim_id = body.hook = None
        body.rider_cooldown = max(body.rider_cooldown, body.stats.rider_strike)
    body.cooldown = max(body.cooldown, body.stats.strike)
    if getattr(body.stats, "loads_first", False):
        body.cooldown = body.stats.hit_speed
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
    if body.dashing:
        return
    body.frozen_until = max(body.frozen_until, until)
    on_stun(body)


# ---------------------------------------------------------------- push-back


def push_back(engine: "BattleEngine", body: Unit | Tower, x: float, y: float,
              tiles: float, push_all: bool = False) -> None:
    """Throw a troop `tiles` back, away from (x, y).

    Buildings stay where they are, and so do the `steady` troops unless it is
    `push_all`. In the game it slides there, and can neither walk nor hit until it
    has come to rest. Here it is there at once and stands still for that time. Its
    strike, a charge and an inferno's ramp start over; only Sparky stays loaded.
    """
    if (not isinstance(body, Unit) or body.is_building or body.hp <= 0 or body.dashing
            or (body.stats.steady and not push_all)):
        return
    dx, dy = body.x - x, body.y - y
    d = math.hypot(dx, dy)
    if d < 1e-6:                        # right on top of it: back to where it came from
        dx, dy, d = 0.0, -_ahead(body.side), 1.0
    movement.put(body, body.x + dx / d * tiles, body.y + dy / d * tiles, engine.arena)
    break_charge(body)
    break_ramp(body)
    if not body.stats.loads_first:
        hold_strike(body)
    body.frozen_until = max(body.frozen_until, engine.time + PUSH_TIME * math.sqrt(tiles))


# ----------------------------------------------------------- slow and Rage


def slow(body: Unit | Tower, now: float, seconds: float, walk: float, hits: float) -> None:
    """Take a share off how fast `body` walks and hits (Ice Wizard: 0.35 of both).

    Of two slows only the stronger one works, as long as it lasts, and of two equal
    ones the longer.
    """
    if body.dashing:
        return
    if now < body.slowed_until - TIME_EPS and (
            (body.slow_walk + body.slow_hits, body.slowed_until) > (walk + hits, now + seconds)):
        return
    body.slow_walk, body.slow_hits = walk, hits
    body.slowed_until = now + seconds


def is_slowed(body: Unit | Tower, now: float, walk: float = 0.0) -> bool:
    """Whether a slow holds it back that takes at least this share of its walking."""
    return now < body.slowed_until - TIME_EPS and body.slow_walk >= walk


def walk_pace(unit: Unit, now: float) -> float:
    """How fast it walks beside its usual speed. A Rage quickens what a slow leaves."""
    pace = 1.0 - unit.slow_walk if is_slowed(unit, now) else 1.0
    return pace * RAGE_PACE if now < unit.raged_until - TIME_EPS else pace


def hit_pace(body: Unit | Tower, now: float) -> float:
    """The same for its hits, and for the units that it lets out."""
    pace = 1.0 - body.slow_hits if is_slowed(body, now) else 1.0
    return pace * RAGE_PACE if now < body.raged_until - TIME_EPS else pace


# ------------------------------------------------------ bringing other units


def _ahead(side: Side) -> float:
    """The direction in which the units of `side` attack."""
    return 1.0 if side == Side.BOTTOM else -1.0


def _around(count: int, radius: float, side: Side,
            turn: float | None = None) -> list[tuple[float, float]]:
    """`count` places on a circle: the first one ahead, or `turn` from there, but a
    pair left and right."""
    if turn is None:
        turn = math.pi / 2 if count == 2 else 0.0
    angles = [turn + 2 * math.pi * k / count for k in range(count)]
    return [(radius * math.sin(a), _ahead(side) * radius * math.cos(a)) for a in angles]


def ring(count: int, radius: float, side: Side) -> list[tuple[float, float]]:
    """Room for `count` units of this `radius`: up to seven stand around the middle,
    the seventh in it. More of them fill the ring, and a few of those share a spot
    until they walk."""
    if count == 1:
        return [(0.0, 0.0)]
    if count > 2:
        radius *= 0.577 / math.sin(math.radians(90 // count))
    if count == 7:
        return [(0.0, 0.0), *_around(6, radius, side)]
    places = _around(count, radius, side, math.pi / 4 if count == 4 else None)
    if count < 7:
        return places
    return [(dx * (3 * k % 7) / 6, dy * (3 * k % 7) / 6) for k, (dx, dy) in enumerate(places)]


def formation(card: CardStats, count: int, side: Side) -> list[tuple[float, float]]:
    """Where `count` units of `card` stand around the point where it is played: in a
    line across the board if it has a `summon_width`, otherwise in a ring."""
    if count == 1:                      # Clone copies one of whatever card
        return [(0.0, 0.0)]
    radius = card.summon_radius or card.radius
    if card.summon_width > 0:
        step = card.summon_width / (count - 1)
        return [(k * step - card.summon_width / 2, _ahead(side) * radius * (k % 2 - 0.5))
                for k in range(count)]
    return ring(count, radius, side)


def two_rows(card: CardStats, side: Side) -> tuple[list[tuple[float, float]], ...]:
    """Where a Goblin Gang and Rascals stand: both kinds in one ring, the card's own in its
    front half and its `second_unit` behind them."""
    radius = (card.summon_radius or card.radius) * 0.577
    radius /= math.sin(math.radians(90 // card.count))
    ring_of_both = _around(card.count + card.second_count, radius, side, turn=0.0)
    left, right = card.count // 2, card.count - card.count // 2
    front = [ring_of_both[k] for k in range(-left, right)]
    behind = [ring_of_both[-1 - left - k] for k in range(card.second_count)]
    return front, behind


def tick_spawner(unit: "Unit", engine: "BattleEngine", dt: float, events: list[dict]) -> None:
    """Let out the next wave of a standing card when it is due.

    Called only while the card can act, so a freeze delays the wave. A slow does
    so too, and a Rage hastens it. A whole wave comes out at once; the half
    seconds between its units are part of `spawn_interval`.
    """
    stats = unit.stats
    if stats.spawn_interval <= 0:
        return
    unit.next_wave = (stats.spawn_first if unit.next_wave is None
                      else unit.next_wave - dt * hit_pace(unit, engine.time))
    if unit.next_wave > TIME_EPS:
        return
    if stats.spawn_sight > 0 and not _troop_near(unit, engine):
        unit.next_wave = None           # so the next one comes as soon as somebody does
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
    if stats.spawn_once:
        unit.hp = 0.0


def _troop_near(unit: "Unit", engine: "BattleEngine") -> bool:
    """Whether a hut sees an enemy troop. A hidden Royal Ghost it does not."""
    return any(not (e.is_building or e.hidden) and edge_dist(unit, e) <= unit.stats.spawn_sight
               for e in engine.units_of(unit.side.other))


def dig(engine: "BattleEngine", side: Side, card: "CardStats", x: float,
        y: float) -> PendingSpell:
    """Send a Miner or Goblin Drill on its way from the king tower to (x, y).

    Nobody can aim at it or hurt it there, so it is no unit before it comes up.
    """
    king = engine._king_of(side)
    return PendingSpell(side=side, x=x, y=y, radius=0.0, damage=0.0, tower_multiplier=0.0,
                        resolve_at=engine.time + dist(king.x, king.y, x, y) / card.dig_speed,
                        card_name=card.name, digs=card)


def comes_up(spell: PendingSpell, engine: "BattleEngine", events: list[dict]) -> bool:
    """Whether `spell` is a card that digs. If so, it stands on the board now."""
    if spell.digs is None:
        return False
    card = spell.digs
    for u in engine.spawn_units(card, spell.side, spell.x, spell.y, paid=card.cost / card.count):
        land(u, engine)
        events.append({"type": "spawn", "side": u.side, "card": card.name, "unit_id": u.id})
    return True


def spawn_from_spell(spell: "PendingSpell", engine: "BattleEngine", events: list[dict],
                     times: int) -> None:
    """The units a spell brings: Goblins where their barrel lands, a Barbarian
    where his stops rolling, and Skeletons one by one on the Graveyard's rim. It
    brings them so many `times` in all."""
    stats = engine.cards.get(spell.card_name)
    if stats is None or stats.spawn not in engine.cards:
        return
    unit = engine.cards[stats.spawn]
    # The price of a spell that does damage as well is not only that of its unit.
    paid = unit.cost / unit.count if stats.spell_damage else stats.cost / stats.spawn_count / times
    places = None
    if stats.spawn_radius > 0:
        rim = [(engine.rng.uniform(0.0, 2 * math.pi),
                engine.rng.uniform(stats.spawn_radius, spell.radius))
               for _ in range(stats.spawn_count)]
        places = [(r * math.sin(a), r * math.cos(a)) for a, r in rim]
    engine.spawn_units(unit, spell.side, spell.x,
                       spell.y + _ahead(spell.side) * spell.roll_range,
                       stats.spawn_count, places=places, ready_in=stats.spawn_ready, paid=paid)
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
    """What a fallen unit leaves, a last spell and death elixir, also for a building
    whose time is up. A bomb lies there for a while first (`death_delay`): time to
    walk away from it."""
    stats = unit.stats
    give_elixir(engine, unit.side, stats.death_elixir, events)
    if stats.death_spawn or stats.death_damage > 0:
        remains = PendingSpell(
            side=unit.side, x=unit.x, y=unit.y, radius=stats.death_damage_radius,
            damage=stats.death_damage, tower_multiplier=stats.death_tower_share,
            resolve_at=engine.time + stats.death_delay, card_name=stats.name, left_by=stats)
        if stats.death_delay > 0:
            engine.spells.append(remains)
        else:
            burst(remains, engine, events)

    if stats.death_spell:
        spell = engine.cast(unit.side, engine.cards[stats.death_spell], unit.x, unit.y)
        if stats.death_rage > 0:
            spell.zone_until = spell.resolve_at + stats.death_rage
        engine.spells.append(spell)

    if stats.death_slow > 0:            # this reaches a Tesla that is down, too
        for body in engine.units_of(unit.side.other) + engine.towers_of(unit.side.other):
            if dist(unit.x, unit.y, body.x, body.y) <= stats.death_damage_radius + body.radius:
                slow(body, engine.time, stats.death_slow, stats.slow_walk, stats.slow_hits)


def burst(remains: PendingSpell, engine: "BattleEngine", events: list[dict]) -> None:
    """The units that come out of a fallen one, and its blast.

    Death damage hits *enemies of the dying unit* — a Balloon's payload and a
    Giant Skeleton's bomb are offensive, so they must not clip the owner's own
    push.
    """
    stats, side, x, y = remains.left_by, remains.side, remains.x, remains.y
    if stats.death_spawn in engine.cards:
        spawn = engine.cards[stats.death_spawn]
        count = stats.death_spawn_count or spawn.count
        radius, ready = stats.death_spawn_radius, stats.death_spawn_ready
        radius = stats.spawn_radius if radius is None else radius
        engine.spawn_units(spawn, side, x, y, count,
                           places=_around(count, radius, side) if radius > 0 else None,
                           ready_in=stats.spawn_ready if ready is None else ready)
        events.append({"type": "death_spawn", "side": side,
                       "card": stats.name, "spawned": stats.death_spawn})

    if stats.death_damage > 0 and stats.death_damage_radius > 0:
        combat.resolve_spell(remains, engine.units_of(side.other),
                             engine.towers_of(side.other), events)
        for body in engine.units_of(side.other) if stats.death_push > 0 else ():
            if remains.hits(body):
                push_back(engine, body, x, y, stats.death_push)
        events.append({"type": "death_damage", "side": side,
                       "card": stats.name, "amount": stats.death_damage})
