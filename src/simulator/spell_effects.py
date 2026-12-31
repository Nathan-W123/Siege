"""What spells do beyond damage in a circle, and how often they do it.

``combat.resolve_spell`` deals one hit to everything a spell covers. That is all
there is to a Fireball. This module holds the rest: Freeze's stun, Rage's haste,
Tornado's pull, Clone's copies, Lightning's choice of three. `resolve` is what
``BattleEngine.tick()`` calls for a spell that is due.

Spells that work for a while come due several times; ``PERSISTENT_TICKS`` is the
single table of how often, how far apart, and which of those times also do damage.
What a hit of a spell does besides its damage (stun, slow) stands with the card in
``configs/cards.yaml``.

Remaining simplifications, noted because they trade fidelity for scope:
  - Who walks into a Poison, an Earthquake or a Rage notices it at the spell's next
    application, up to half a second later, and all in it are hurt at the same moments.
  - Clone excludes heroes/champions, to sidestep duplicating hero-ability
    charge state, and gives copies no special post-clone deploy-delay
    exemption — they get the same ~1s inert window as any freshly spawned
    unit, a minor simplification.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from src.simulator import combat, mechanics, movement
from src.simulator.targeting import dist

if TYPE_CHECKING:
    from src.simulator.engine import BattleEngine
    from src.simulator.entities import PendingSpell, Tower, Unit

FREEZE_DURATION = 4.0
RAGE_DURATION = 6.0
RAGE_SPEED_MULTIPLIER = 1.35
RAGE_DAMAGE_MULTIPLIER = 1.35
# Tornado drags every troop with 4.32 times the speed at which it walks itself:
# "attract_percentage" 360 of its speed in 1/1000 tile, every 0.05 s.
TORNADO_PULL = 4.32
TORNADO_DURATION = 1.05
CLONE_HP = 1.0

SPECIAL_EFFECTS = frozenset({"freeze", "rage", "tornado", "poison", "clone"})


class Ticks(NamedTuple):
    count: int                  # how often it is applied
    apart: float                # seconds between two of them
    hits: tuple[int, ...] = ()  # which of them, counted from 0, also do its damage


# By card name. What is not in here is applied once.
#   arrows     three waves. The time between them is from the release notes of the
#              game ("3 waves, 0.4 sec total").
#   lightning  three strikes, each on another victim.
#   poison, earthquake  slow from the first moment on, and hurt after every full
#              second.
#   tornado    drags all the time and hurts every half second. Units are dragged
#              *through* the zone rather than teleported: that is what makes a
#              tornado-into-king-tower activation a real play.
#   rage       re-applies so units entering the zone later are caught too,
#              instead of only whoever happened to be standing there at cast.
#   graveyard  lets one Skeleton out each time (`mechanics.spawn_from_spell`):
#              the public card table has them 0.5 s apart, from 2.2 s
#              (`spell_delay`) until the spell ends after 9.5 s.
PERSISTENT_TICKS: dict[str, Ticks] = {
    "arrows": Ticks(3, 0.2, (0, 1, 2)),
    "lightning": Ticks(3, 0.46, (0, 1, 2)),
    "poison": Ticks(17, 0.5, tuple(range(2, 17, 2))),
    "earthquake": Ticks(7, 0.5, (2, 4, 6)),
    "tornado": Ticks(11, 0.1, (5, 10)),
    "rage": Ticks(12, RAGE_DURATION / 12),
    "graveyard": Ticks(15, 0.5),
}


def total_ticks(card_name: str) -> int:
    """Applications a freshly-cast `card_name` gets (0 = single-shot)."""
    return PERSISTENT_TICKS[card_name].count if card_name in PERSISTENT_TICKS else 0


def tick_interval(card_name: str) -> float:
    return PERSISTENT_TICKS[card_name].apart if card_name in PERSISTENT_TICKS else 0.0


def damages_this_tick(spell: "PendingSpell") -> bool:
    """Whether this application also deals its area damage."""
    ticks = PERSISTENT_TICKS.get(spell.card_name)
    return (ticks is None or spell.ticks_left == 0
            or ticks.count - spell.ticks_left in ticks.hits)


def damage_in_all(spell: "PendingSpell", body: "Unit | Tower") -> float:
    """What the whole spell does to `body` if it stays in it."""
    ticks = PERSISTENT_TICKS.get(spell.card_name)
    once = ticks is None or spell.card_name == "lightning"
    return spell.damage_to(body) * (1 if once else len(ticks.hits))


def victims(spell: "PendingSpell", bodies: list["Unit | Tower"]) -> list["Unit | Tower"]:
    """Those of `bodies` that a spell hits which is cast now. Lightning strikes the
    three with the most health; towers count like any other."""
    hit = [b for b in bodies if b.hp > 0 and spell.hits(b)]
    if spell.card_name == "lightning":
        hit = sorted(hit, key=_health, reverse=True)[:spell.ticks_left]
    return hit


def _health(body: "Unit | Tower") -> float:
    return body.hp + getattr(body, "shield_hp", 0.0)


def resolve(spell: "PendingSpell", engine: "BattleEngine", events: list[dict]) -> None:
    """One application of a spell that is due."""
    name, enemy = spell.card_name, spell.side.other
    if name == "clone":
        apply_clone(spell, engine, engine.units_of(spell.side))
        return
    if name == "rage":
        # Self-buff: targets the caster's own units, deals no damage.
        apply_rage(spell, engine, engine.units_of(spell.side))
        reschedule(spell, engine)
        return
    units, towers = engine.units_of(enemy), engine.towers_of(enemy)
    if name == "tornado":
        apply_tornado(spell, engine, units)
    if damages_this_tick(spell):
        if name == "lightning":
            # Of those that it has not struck yet, the one with the most health.
            left = [b for b in units + towers if b.id not in spell.struck]
            struck = victims(spell, left)[:1]
            spell.struck += tuple(b.id for b in struck)
            units, towers = struck, []
        hit = combat.resolve_spell(spell, units, towers, events)
    else:
        hit = [b for b in units + towers if spell.hits(b)]
    if name == "freeze":
        apply_freeze(spell, engine, units + towers)
    affect(hit, spell, engine)
    mechanics.spawn_from_spell(spell, engine, events)
    reschedule(spell, engine)


def affect(hit: list["Unit | Tower"], spell: "PendingSpell", engine: "BattleEngine") -> None:
    """What a spell does to those it hits besides its damage."""
    card = engine.cards.get(spell.card_name)
    if card is None:
        return
    for b in hit:
        if card.stun_duration > 0:
            # Resets charge, inferno ramp and the attack wind-up (mechanics.on_stun).
            mechanics.stun(b, engine.time + card.stun_duration)
        if card.slow_time > 0:
            mechanics.slow(b, engine.time, card.slow_time, card.slow_walk, card.slow_hits)


def reschedule(spell: "PendingSpell", engine: "BattleEngine") -> None:
    """Queue the next application of a persistent spell, if any remain."""
    if spell.ticks_left <= 1:
        return
    spell.ticks_left -= 1
    spell.resolve_at += tick_interval(spell.card_name)
    engine.spells.append(spell)


def apply_freeze(spell: "PendingSpell", engine: "BattleEngine",
                 enemies: list["Unit | Tower"]) -> None:
    """Freeze is just a very long stun: no targeting, movement, or attacks, and
    charge, inferno ramp and attack wind-up start again (`mechanics.on_stun`)."""
    mechanics.apply_stun(engine, enemies, spell.x, spell.y, spell.radius, FREEZE_DURATION)


def apply_rage(spell: "PendingSpell", engine: "BattleEngine", friendly_units: list["Unit"]) -> None:
    """Buff allied units in the zone: faster movement and harder hits.

    The buff expires when the *zone* does, not `RAGE_DURATION` after whenever
    this particular tick happened — otherwise each re-application would push
    the expiry out and a 6-second rage would last twelve.
    """
    until = spell.zone_until or (engine.time + RAGE_DURATION)
    for u in friendly_units:
        if u.hp > 0 and dist(spell.x, spell.y, u.x, u.y) <= spell.radius + u.radius:
            u.speed_multiplier = RAGE_SPEED_MULTIPLIER
            u.damage_multiplier = RAGE_DAMAGE_MULTIPLIER
            u.buff_until = until


def apply_tornado(spell: "PendingSpell", engine: "BattleEngine", enemy_units: list["Unit"]) -> None:
    """Drag enemy troops (not buildings) toward the middle, where they stay.

    How far depends on how fast they walk themselves: a Knight comes 4.5 tiles
    closer in all, a Giant 3.4, and a Hog Rider lands in the middle from anywhere.
    One that walks is not dragged into the water, and one that is still being
    placed not at all.
    """
    seconds = TORNADO_DURATION / total_ticks("tornado")
    for u in enemy_units:
        if u.is_building or not u.stats.speed or engine._is_deploying(u):
            continue
        d = dist(spell.x, spell.y, u.x, u.y)
        if d <= spell.radius + u.radius and d > 1e-6:
            share = min(u.stats.speed * TORNADO_PULL * seconds / d, 1.0)
            movement.put(u, u.x + (spell.x - u.x) * share, u.y + (spell.y - u.y) * share,
                         engine.arena)


def apply_clone(spell: "PendingSpell", engine: "BattleEngine", friendly_units: list["Unit"]) -> None:
    """Spawn a 1-HP copy of every allied troop (not building, not hero) in radius."""
    for u in list(friendly_units):
        if u.hp <= 0 or u.is_building or u.is_hero:
            continue
        if dist(spell.x, spell.y, u.x, u.y) <= spell.radius + u.radius:
            engine.spawn_units(u.stats, u.side, u.x, u.y, count=1, hp_override=CLONE_HP)
