"""What spells do beyond damage in a circle, and how often they do it.

``combat.resolve_spell`` deals one hit to everything a spell covers. That is all
there is to a Fireball. This module holds the rest: Freeze's stun, Rage's haste,
Tornado's pull, Clone's copies, Lightning's choice of three. `resolve` is what
``BattleEngine.tick()`` calls for a spell that is due.

Spells that work for a while come due several times; ``PERSISTENT_TICKS`` is the
single table of how often, how far apart, and which of those times also do damage.
What a hit of a spell does besides its damage (stun, slow, push-back) stands with the
card in ``configs/cards.yaml``.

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
from src.simulator.constants import TIME_EPS
from src.simulator.entities import Tower, Unit
from src.simulator.targeting import dist

if TYPE_CHECKING:
    from src.simulator.cards import CardStats
    from src.simulator.engine import BattleEngine
    from src.simulator.entities import PendingSpell

FREEZE_DURATION = 3.5
RAGE_DURATION = 4.5
RAGE_LINGERS = 1.0          # seconds that it stays on one who leaves the zone
QUAKE_LINGERS = 0.1         # seconds by which the slow of an Earthquake outlasts it
# Tornado drags every troop with 4.32 times the speed at which it walks itself:
# "attract_percentage" 360 of its speed in 1/1000 tile, every 0.05 s.
TORNADO_PULL = 4.32
TORNADO_DURATION = 1.05
# Tiles a second at which The Log and the Barbarian Barrel roll.
ROLL_SPEED = 200 / 60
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
#   vines      hold the three with the most health for two seconds. They did 405 in
#              five hits when they held for 2.5 s: one every half second.
#   void       three strikes, a second apart. The more are in it, the less each of
#              them takes (`crowd_stages`); towers count like any other.
#   poison, earthquake, goblin_curse  slow from the first moment on, and hurt after
#              every full second.
#   tornado    drags all the time and hurts once, after half a second. (It was every
#              half second until April 2025. The damage a second that card pages show
#              now is one hit in 0.55 s, and the next would come after its end.) Units
#              are dragged *through* the zone rather than teleported: that is what makes
#              a tornado-into-king-tower activation a real play.
#   rage       re-applies so units entering the zone later are caught too,
#              instead of only whoever happened to be standing there at cast.
#              Its damage to enemies falls once, when the bottle breaks.
#   graveyard  lets one Skeleton out each time (`mechanics.spawn_from_spell`):
#              the public card table has them 0.5 s apart, from 2.2 s
#              (`spell_delay`) on.
PERSISTENT_TICKS: dict[str, Ticks] = {
    "arrows": Ticks(3, 0.2, (0, 1, 2)),
    "lightning": Ticks(3, 0.46, (0, 1, 2)),
    "vines": Ticks(4, 0.5, (0, 1, 2, 3)),
    "void": Ticks(3, 1.0, (0, 1, 2)),
    "poison": Ticks(17, 0.5, tuple(range(2, 17, 2))),
    "earthquake": Ticks(7, 0.5, (2, 4, 6)),
    "goblin_curse": Ticks(13, 0.5, tuple(range(2, 13, 2))),
    "tornado": Ticks(11, 0.1, (5,)),
    "rage": Ticks(15, 0.3, (0,)),
    "graveyard": Ticks(12, 0.5),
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
    """Those of `bodies` that a spell hits which is cast now. Lightning and Vines take the
    three with the most health; towers count like any other."""
    hit = [b for b in bodies if b.hp > 0 and spell.hits(b)]
    if spell.card_name in ("lightning", "vines"):
        hit = sorted(hit, key=_health, reverse=True)[:3]
    spell.crowd = len(hit)
    return hit


def _health(body: "Unit | Tower") -> float:
    return body.hp + getattr(body, "shield_hp", 0.0)


def resolve(spell: "PendingSpell", engine: "BattleEngine", events: list[dict]) -> None:
    """One application of a spell that is due, or the end of what a fallen unit left."""
    if spell.left_by is not None:
        mechanics.burst(spell, engine, events)
        return
    name, own, enemy = spell.card_name, spell.side, spell.side.other
    if name == "clone":
        apply_clone(spell, engine, engine.units_of(own))
        return
    if name == "rage":
        apply_rage(spell, engine, engine.units_of(own) + engine.towers_of(own))
    elif name == "tornado":
        apply_tornado(spell, engine, engine.units_of(enemy))
    step = min(ROLL_SPEED * engine.arena.dt, spell.roll_range)
    hit = _reached(spell, engine.units_of(enemy) + engine.towers_of(enemy), step)
    spell.crowd = len(hit)
    if damages_this_tick(spell):
        combat.resolve_spell(spell, [b for b in hit if isinstance(b, Unit)],
                             [b for b in hit if isinstance(b, Tower)], events)
    if name == "freeze":
        apply_freeze(spell, engine, hit)
    affect(hit, spell, engine)
    if step > 0:
        spell.y += mechanics._ahead(own) * step
        spell.roll_range -= step
        if spell.roll_range > 1e-6:
            spell.resolve_at += engine.arena.dt
            engine.spells.append(spell)
            return
    mechanics.spawn_from_spell(spell, engine, events, max(total_ticks(spell.card_name), 1))
    reschedule(spell, engine)


def _reached(spell: "PendingSpell", enemies: list["Unit | Tower"],
             step: float) -> list["Unit | Tower"]:
    """Whom this application hits. One that rolls takes everybody once, when it comes
    to him, and Lightning at each strike the one with the most health that is left. Vines
    keep hold of those that they caught at first."""
    if spell.card_name == "vines":
        if spell.ticks_left == total_ticks("vines"):
            spell.struck = tuple(b.id for b in victims(spell, enemies))
        return [b for b in enemies if b.id in spell.struck]
    if spell.card_name != "lightning" and not step:
        return [b for b in enemies if spell.hits(b)]
    hit = [b for b in enemies if b.id not in spell.struck and spell.hits(b, step)]
    if spell.card_name == "lightning" and hit:
        hit = [max(hit, key=_health)]
    spell.struck += tuple(b.id for b in hit)
    return hit


def affect(hit: list["Unit | Tower"], spell: "PendingSpell", engine: "BattleEngine") -> None:
    """What a spell does to those it hits besides its damage."""
    card = engine.cards.get(spell.card_name)
    if card is None:
        return
    for b in hit:
        if card.stun_duration > 0:
            mechanics.stun(b, engine.time + card.stun_duration)
        if card.hit_slow > 0:
            mechanics.slow(b, engine.time, _slow_time(spell, card), card.slow_walk, card.slow_hits)
        if card.push_back > 0:
            mechanics.push_back(engine, b, spell.x, spell.y, card.push_back, card.push_all)


def _slow_time(spell: "PendingSpell", card: "CardStats") -> float:
    """Seconds that its slow stays. That of an Earthquake ends with it, that of a
    Poison does not."""
    if spell.card_name != "earthquake":
        return card.hit_slow
    left = max(spell.ticks_left - 1, 0) * tick_interval("earthquake")
    return min(card.hit_slow, left + QUAKE_LINGERS)


def reschedule(spell: "PendingSpell", engine: "BattleEngine") -> None:
    """Queue the next application of a persistent spell, if any remain. The Rage of a
    Lumberjack has more of them than the spell: it goes on until `zone_until`."""
    next_at = spell.resolve_at + tick_interval(spell.card_name)
    if spell.ticks_left <= 1 and next_at >= spell.zone_until - TIME_EPS:
        return
    spell.ticks_left = max(spell.ticks_left - 1, 1)
    spell.resolve_at = next_at
    engine.spells.append(spell)


def apply_freeze(spell: "PendingSpell", engine: "BattleEngine",
                 enemies: list["Unit | Tower"]) -> None:
    """Freeze is just a very long stun (`mechanics.on_stun`): no targeting, movement or
    attacks."""
    mechanics.apply_stun(engine, enemies, spell.x, spell.y, spell.radius, FREEZE_DURATION)


def apply_rage(spell: "PendingSpell", engine: "BattleEngine",
               friends: list["Unit | Tower"]) -> None:
    """Quicken own troops, buildings and towers in the zone (`mechanics.RAGE_PACE`).

    Who leaves it keeps that for a while, but hardly longer than the zone lasts. An own
    Tesla that is down gets nothing: only the damage goes under the ground.
    """
    zone_ends = spell.zone_until or engine.time + RAGE_DURATION
    until = min(engine.time + RAGE_LINGERS, zone_ends + tick_interval("rage"))
    for b in friends:
        if spell.hits(b) and not b.underground:
            b.raged_until = max(b.raged_until, until)


def apply_tornado(spell: "PendingSpell", engine: "BattleEngine", enemy_units: list["Unit"]) -> None:
    """Drag enemy troops (not buildings) toward the middle, where they stay.

    How far depends on how fast they walk themselves: a Knight comes 4.5 tiles
    closer in all, a Giant 3.4, and a Hog Rider lands in the middle from anywhere.
    One that walks is not dragged into the water, and one that is still being
    placed or dashes not at all.
    """
    seconds = TORNADO_DURATION / total_ticks("tornado")
    for u in enemy_units:
        if u.is_building or not u.stats.speed or engine._is_deploying(u) or u.dashing:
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
