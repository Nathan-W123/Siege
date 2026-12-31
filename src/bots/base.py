"""Shared bot utilities and the Bot protocol."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.simulator import spell_effects
from src.simulator.cards import CardStats
from src.simulator.constants import CardType, Side
from src.simulator.engine import BattleEngine
from src.simulator.entities import Tower, Unit


@dataclass(frozen=True)
class Action:
    slot: int
    x: float
    y: float


class Bot(Protocol):
    name: str

    def decide(self, engine: BattleEngine, side: Side) -> Action | None:
        ...


def hand_slot(player, card_name: str) -> int | None:
    for i, c in enumerate(player.hand):
        if c.name == card_name:
            return i
    return None


def affordable_slots(player) -> list[int]:
    return [i for i, c in enumerate(player.hand) if player.can_afford(i)]


def card_in_hand(player, name: str) -> bool:
    return any(c.name == name for c in player.hand)


def enemy_units(engine: BattleEngine, side: Side) -> list[Unit]:
    return engine.units_of(side.other)


def friendly_units(engine: BattleEngine, side: Side) -> list[Unit]:
    return engine.units_of(side)


def alive_princesses(engine: BattleEngine, side: Side) -> list[Tower]:
    return [t for t in engine.towers_of(side) if not t.is_king and t.hp > 0]


def threat_units(engine: BattleEngine, side: Side) -> list[Unit]:
    """Enemy units that have crossed the river toward our towers."""
    a = engine.arena
    river_mid = (a.river_y_min + a.river_y_max) / 2
    threats = []
    for u in enemy_units(engine, side):
        if u.is_building:
            continue
        if side == Side.BOTTOM and u.y < river_mid:
            threats.append(u)
        elif side == Side.TOP and u.y >= river_mid:
            threats.append(u)
    return threats


def spell_value(engine: BattleEngine, side: Side, card: CardStats, x: float, y: float) -> float:
    """Elixir-value estimate for a spell at (x, y).

    Only credits value the spell actually converts: full value for units it
    kills, half for units it takes below half HP, tower chip only when the
    spell meaningfully damages a tower.
    """
    if card.type != CardType.SPELL:
        return 0.0
    score = 0.0
    cast = engine.cast(side, card, x, y)
    for b in spell_effects.victims(cast, enemy_units(engine, side)
                                   + engine.towers_of(side.other)):
        damage = spell_effects.damage_in_all(cast, b)
        if isinstance(b, Tower):
            if damage >= b.hp:
                score += 10.0  # finisher
            elif damage >= 80.0:
                score += 1.0
        elif damage >= b.hp:
            score += b.elixir_value
        elif damage >= 0.5 * b.hp:
            score += 0.5 * b.elixir_value
    return score


def spell_tap(engine: BattleEngine, side: Side, card: CardStats,
              x: float, y: float) -> tuple[float, float]:
    """Where to put a spell that is to hit (x, y).

    Right there, except for The Log and its like: they land on our own ground,
    and one that rolls starts a little in front of its target, so that it also
    takes what stands around it.
    """
    if not card.own_ground:
        return x, y
    a = engine.arena
    lead = 2.0 if card.roll_range else 0.0
    if side == Side.BOTTOM:
        return x, max(min(y - lead, a.river_y_min - 1.0), 0.5)
    return x, min(max(y + lead, a.river_y_max + 1.0), a.height - 0.5)


def best_spell_action(
    engine: BattleEngine,
    side: Side,
    min_value: float = 1.5,
) -> Action | None:
    player = engine.players[side]
    best: Action | None = None
    best_score = min_value
    for slot in affordable_slots(player):
        card = player.hand[slot]
        if card.type != CardType.SPELL:
            continue
        # A spell must beat its own cost, not just the caller's floor.
        threshold = max(best_score, card.cost + 0.5)
        for target in (*(threat_units(engine, side) or enemy_units(engine, side)),
                       *alive_princesses(engine, side.other)):
            x, y = spell_tap(engine, side, card, target.x, target.y)
            score = spell_value(engine, side, card, x, y)
            if score > threshold and engine.legal_deploy(side, card, x, y):
                best_score = threshold = score
                best = Action(slot, x, y)
    return best


def should_wait_for_elixir(player, engine: BattleEngine, side: Side, threats: list[Unit]) -> bool:
    """Champion discipline: don't leak elixir, but defend under pressure."""
    if threats:
        return False
    if player.elixir >= player.elixir_max - 0.5:
        return False
    if player.elixir >= 8.0 and engine.double_elixir:
        return False
    # No pressure: bank toward a real push instead of drip-feeding cards.
    return player.elixir < 7.0
