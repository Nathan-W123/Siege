"""A teacher that tries out what it could do.

For every card that it can pay for and a handful of useful places it plays a copy of the match
on for some seconds, with a scripted bot for both sides, and takes what leaves it best off. It
needs no trained policy, and it wins nearly every match against the bot that it plays on with.
One decision takes about a tenth of a second.

`learn.py` takes its examples from it. There it sees the exact board and the enemy's elixir.
Live play tries the policy's move out with it (`look_ahead` in configs/live_play.yaml), on what
the screen shows and with a guess for that elixir. The enemy's cards are always shuffled first,
so that no decision rests on a hand nobody can know. `search.py` is its counterpart for the
simulator only: that one tries out what a policy finds likeliest, and lets policies play on.
"""
from __future__ import annotations

import math
import time

import numpy as np

from src.agent import masking
from src.bots.base import Action, spell_tap
from src.bots.registry import get_bot
from src.simulator.cards import CardStats
from src.simulator.constants import HAND_SIZE, PLACE_COLS, PLACE_ROWS, CardType, MatchResult, Side
from src.simulator.engine import BattleEngine

# What an elixir on the board or in the bank is worth, in healths of a princess tower.
ELIXIR = 0.03
DECISION_TICKS = 5
WAIT = (0, 0)       # doing nothing, as the policy names it: (card choice, cell)

Choice = tuple[int, int]


def worth(engine: BattleEngine, side: Side) -> float:
    """How well off `side` is: who won, towers, crowns, what stands on the board, elixir."""
    total = 0.0
    if engine.result not in (MatchResult.ONGOING, MatchResult.DRAW):
        # More than all the rest, which counts too: also where every move loses, one is best.
        total = 10.0 if engine.result == MatchResult.win_for(side) else -10.0
    for tower in engine.towers:
        if tower.hp > 0:
            health = tower.hp / tower.stats.hp * (1.6 if tower.is_king else 1.0) + 0.5
            total += health if tower.side == side else -health
    for unit in engine.units:
        if unit.hp <= 0:
            continue
        elixir = ELIXIR * unit.elixir_value * min(unit.hp / unit.stats.hp, 1.0)
        total += elixir if unit.side == side else -elixir
    return total + ELIXIR * (engine.players[side].elixir - engine.players[side.other].elixir)


def places(engine: BattleEngine, side: Side, card: CardStats) -> list[tuple[float, float]]:
    """Where somebody who knows the game would think of putting `card`."""
    height = engine.arena.height

    def own(x: float, y: float) -> tuple[float, float]:
        return x, masking.frame_y(side, y, height)

    foes = sorted(engine.units_of(side.other),
                  key=lambda u: -u.elixir_value * u.hp / u.stats.hp)
    towers = engine.towers_of(side.other)
    princesses = [t for t in towers if not t.is_king]
    if card.own_ground:         # The Log and its like: so that it rolls over them
        return [spell_tap(engine, side, card, b.x, b.y) for b in (*foes[:4], *princesses)]
    if card.type == CardType.SPELL or card.deploy_anywhere:
        spots = []
        for unit in foes[:4]:
            near = [f for f in foes if abs(f.x - unit.x) < 2.5 and abs(f.y - unit.y) < 2.5]
            spots.append((np.mean([f.x for f in near]), np.mean([f.y for f in near])))
            if card.type == CardType.SPELL and not unit.is_building:    # if it walks on
                wait = engine.cast(side, card, unit.x, unit.y).resolve_at - engine.time
                way = unit.stats.speed * engine.arena.walking_speed * wait
                spots.append((unit.x, unit.y + (way if unit.side == Side.BOTTOM else -way)))
        # Who digs comes up beside a tower: the game takes nobody on top of it.
        beside = 3.0 if card.deploy_anywhere else 0.0
        middle = engine.arena.width / 2
        spots += [(t.x + math.copysign(beside, middle - t.x), t.y) for t in princesses or towers]
        if card.type == CardType.SPELL and card.spell_damage <= 5 and not card.spawn:
            # Rage, Clone and the like are for one's own.
            friends = sorted(engine.units_of(side), key=lambda u: -u.elixir_value)
            spots += [(u.x, u.y) for u in friends[:3]]
        return spots
    pocket = [own(x, 19.0) for lane, x in (("left", 3.5), ("right", 14.5))
              if engine.pocket_unlocked(side, lane)]
    if card.type == CardType.BUILDING:
        return pocket + [own(x, y) for x, y in (
            (9, 10.5), (6.5, 10.5), (11.5, 10.5), (4, 9.5), (14, 9.5), (3.5, 13.5), (14.5, 13.5),
            (9, 6))]
    spots = pocket + [own(x, y) for x in (3.5, 14.5) for y in (3.0, 9.0, 13.8)]
    spots += [own(9, 8.5), own(7, 2), own(11, 2)]
    for unit in foes[:3]:
        y = masking.frame_y(side, unit.y, height)
        if y < 19:              # on top of who attacks, and a little behind
            spots += [own(unit.x, min(max(y - back, 0.7), 14.3)) for back in (0.0, 3.0)]
    return spots


def cell_at(engine: BattleEngine, side: Side, card: CardStats, x: float, y: float) -> int:
    """The policy's name for the place `x`, `y` of `card`.

    The cells at the river reach into it, so that their middle is no place for a troop. For
    a card that may not go there the next row counts."""
    height = engine.arena.height
    col = min(max(int(x // 2), 0), PLACE_COLS - 1)
    row = min(max(int(masking.frame_y(side, y, height) // 2), 0), PLACE_ROWS - 1)
    for near in (row, row - 1, row + 1):
        if engine.legal_deploy(side, card, *masking.cell_to_xy(side, col, near, height)):
            return masking.cell_index(col, near)
    return masking.cell_index(col, row)


def action_of(engine: BattleEngine, side: Side, choice: Choice) -> Action | None:
    """What the policy means by `choice`."""
    card, cell = choice
    if card == 0:
        return None
    row, col = divmod(cell, PLACE_COLS)
    return Action(card - 1, *masking.cell_to_xy(side, col, row, engine.arena.height))


def play(engine: BattleEngine, side: Side, action: Action | None) -> None:
    """Play `action` if the rules allow it."""
    if action is None:
        return
    player = engine.players[side]
    if (player.can_afford(action.slot)
            and engine.legal_deploy(side, player.hand[action.slot], action.x, action.y)):
        engine.play_card(side, action.slot, action.x, action.y)


class Lookahead:
    """`horizon`: seconds that every option is played on. With 6 it chose clearly worse moves,
    judged by how well they had come out after 15; with 15 no better. `most`: options per decision.
    `pause`: seconds that waiting means. Were it only until the next decision, waiting would
    look good before every good move, for the bot would make it a moment later. `guesses`:
    orders of the enemy's cards that all options are tried against; their average counts.
    `seconds`: no further guess is begun that would take a decision longer than this."""
    name = "lookahead"

    def __init__(self, horizon: float = 12.0, most: int = 16,
                 rng: np.random.Generator | None = None, plays_on: str = "generic",
                 pause: float = 1.0, guesses: int = 1, seconds: float = math.inf):
        self.horizon, self.most, self.pause = horizon, most, pause
        self.guesses, self.seconds = guesses, seconds
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.bot = get_bot(plays_on)

    def options(self, engine: BattleEngine, side: Side, place: np.ndarray,
                also: tuple[Choice, ...] = ()) -> list[Choice]:
        """What to try: waiting, what the bot would do, `also`, and as many of the useful
        places as `most` leaves room for. `place`: the policy's mask of legal places."""
        player = engine.players[side]

        def legal(slot: int, x: float, y: float) -> list[Choice]:
            cell = cell_at(engine, side, player.hand[slot], x, y)
            return [(slot + 1, cell)] if place[slot, cell] else []

        hint = self.bot.decide(engine, side)
        first = [WAIT, *also, *(legal(hint.slot, hint.x, hint.y) if hint else [])]
        first = list(dict.fromkeys(first))
        more = [choice for slot in range(HAND_SIZE) if player.can_afford(slot)
                for spot in places(engine, side, player.hand[slot])
                for choice in legal(slot, *spot)]
        more = [c for c in dict.fromkeys(more) if c not in first]
        room = max(self.most - len(first), 0)
        if len(more) > room:
            more = [more[i] for i in self.rng.permutation(len(more))[:room]]
        return first + more

    def scores(self, engine: BattleEngine, side: Side, place: np.ndarray | None = None,
               also: tuple[Choice, ...] = ()) -> dict[Choice, float]:
        """How well off every option leaves `side`."""
        if place is None:
            place = masking.build_action_masks(engine, side)["place"]
        options = self.options(engine, side, place, also)
        if len(options) == 1:
            return {WAIT: 0.0}
        began, total = time.perf_counter(), dict.fromkeys(options, 0.0)
        for tried in range(1, self.guesses + 1):
            start = engine.copy()
            enemy = start.players[side.other]
            cards = [*enemy.hand, *enemy._queue]
            cards = [cards[i] for i in self.rng.permutation(len(cards))]
            enemy.hand[:], enemy._queue[:] = cards[:HAND_SIZE], cards[HAND_SIZE:]
            for choice in options:
                total[choice] += self._try(start.copy(), side, action_of(engine, side, choice))
            if (time.perf_counter() - began) * (tried + 1) / tried > self.seconds:
                break
        return {choice: value / tried for choice, value in total.items()}

    def _try(self, engine: BattleEngine, side: Side, action: Action | None) -> float:
        play(engine, side, action)
        dt = engine.arena.dt
        for tick in range(round(self.horizon / dt)):
            if engine.result != MatchResult.ONGOING:
                break
            if tick % DECISION_TICKS == DECISION_TICKS - 1:
                for player in (side, side.other):
                    if player == side and action is None and (tick + 1) * dt < self.pause:
                        continue
                    play(engine, player, self.bot.decide(engine, player))
            engine.tick()
        return worth(engine, side)

    def decide(self, engine: BattleEngine, side: Side) -> Action | None:
        if not any(engine.players[side].can_afford(slot) for slot in range(HAND_SIZE)):
            return None
        scores = self.scores(engine, side)
        return action_of(engine, side, max(scores, key=scores.get))
