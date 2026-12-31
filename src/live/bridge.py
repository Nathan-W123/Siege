"""Drive a trained policy from live perception.

The problem this solves
-----------------------
`PolicyBot.decide()` and `masking.build_action_masks()` both take a
`BattleEngine`. Live play has perception — detections, an elixir reading, a
hand cycle — and no engine. That mismatch is the only structural reason the
trained policy could not drive live play; everything else was already in
place.

The approach: **reconstruct a shadow engine** from what was observed, then
reuse the existing code paths verbatim. The alternative — building the
observation dict and action masks directly from perception — means
reimplementing deploy legality, elixir affordability and the placement grid
on the live side, where they would drift out of agreement with the simulator
the policy was trained against. Reusing `build_action_masks` means the
policy sees exactly the action space it learned.

What is real and what is not
----------------------------
The shadow engine is faithful about what perception can see and *silent*
about what it cannot:

- **Real:** own hand and elixir, tower health and whether each still stands,
  enemy and friendly unit positions.
- **Approximated:** unit HP (from health-bar fill; full bars are
  indistinguishable from occluded ones), and unit identity (the likeliest
  card).
- **Absent:** attack cooldowns, targeting locks, deploy timers, charge and
  ramp state, and spells. Most of these are in no observation tier, so leaving
  them at defaults costs nothing. The list of units says who is still being
  placed or frozen, and the grid shows spells: a policy for live play is trained
  without both (`hide_timers`, `hide_spells` in configs/training_human.yaml).

The one thing that would be dishonest is inventing opponent elixir. The shadow
engine holds a number for it like any engine, but no `human`-tier policy is
given it, and `check_tier` rejects a `full`-tier one, which would read it. Where
moves are tried out before one is played (`Lookahead`), the enemy is taken to
have `ENEMY_ELIXIR`, whatever he really has.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src.agent import masking, obs_layout
from src.agent.lookahead import Choice, Lookahead
from src.agent.network import PolicyNetwork, masks_to_tensors, obs_to_tensors
from src.live.learned.ground import stands_still
from src.simulator.cards import ArenaConfig, CardStats
from src.simulator.constants import (
    BUILDING_HALF,
    HAND_SIZE,
    KING_HALF,
    PLACE_COLS,
    PLACE_ROWS,
    CardType,
    Side,
)
from src.simulator.engine import BattleEngine
from src.simulator.entities import Unit

# Perceived units carry no deploy timer, so they are back-dated far enough
# that the engine treats them as fully active. A live detection is by
# definition a unit already on the arena.
_LONG_AGO = -1000.0

# What the enemy is taken to have while moves are tried out. Nobody can see it.
ENEMY_ELIXIR = 5.0

# One bar on the screen, two units in the simulator: at half its health a Cannon Cart
# loses its wheels, and the rest of it stands there as a cannon.
_SECOND_HALF = {"cannon_cart": "broken_cannon"}


@dataclass
class PerceivedUnit:
    """One unit the vision pipeline reported."""

    card: str            # "" when nothing says which card it is
    tile_x: float
    tile_y: float
    hostile: bool
    hp_fraction: float = 1.0
    hp_confident: bool = False


@dataclass
class LiveObservation:
    """Everything perception managed to establish about the current frame."""

    hand: list[str]
    next_card: str
    own_elixir: float
    match_time: float = 0.0
    units: list[PerceivedUnit] = field(default_factory=list)
    # (hostile, "king" | "princess_left" | "princess_right") -> (standing,
    # health fraction). A tower that is not listed stands at full health.
    towers: dict[tuple[bool, str], tuple[bool, float]] = field(default_factory=dict)
    # Which slots hold a card that can be tapped. A slot whose card was just
    # played, or that could not be read, still needs *a* name above, but the
    # policy must not pick it.
    playable: tuple[bool, ...] = (True,) * HAND_SIZE
    # (card, tile) the game would not take a moment ago.
    refused: list[tuple[str, tuple[float, float]]] = field(default_factory=list)
    # Only read by a `full`-tier policy, which is rejected for live play.
    opponent_elixir: float = 0.0


class ShadowEngine:
    """Builds a `BattleEngine` that mirrors what was perceived.

    A fresh engine per frame rather than one mutated in place: the live
    bridge has no reliable way to track unit identity across frames, so
    carrying stale units forward would accumulate ghosts. Rebuilding is also
    cheap next to the policy forward pass.
    """

    def __init__(self, cards: dict[str, CardStats], arena: ArenaConfig,
                 deck: list[str], fallback_card: str = "knight"):
        missing = [c for c in deck if c not in cards]
        if missing:
            raise ValueError(f"deck cards not in the card table: {missing}")
        if len(deck) < HAND_SIZE + 1:
            raise ValueError(f"deck needs at least {HAND_SIZE + 1} cards, got {len(deck)}")
        self.cards = cards
        self.arena = arena
        self.deck = list(deck)
        # Stand-in for a detection the classifier could not name. Something
        # from the deck would be a worse lie — it would imply knowledge of
        # the opponent's cards that was never observed.
        self.fallback_card = fallback_card if fallback_card in cards else self.deck[0]

    def build(self, observation: LiveObservation) -> BattleEngine:
        deck_cards = [self.cards[c] for c in self.deck]
        engine = BattleEngine(deck_cards, list(deck_cards), self.arena,
                              seed=0, cards=self.cards)
        engine.time = float(observation.match_time)

        self._apply_hand(engine, observation)
        self._apply_towers(engine, observation)
        for unit in observation.units:
            self._spawn(engine, unit)
        return engine

    # ---------------------------------------------------------------- parts

    def _apply_hand(self, engine: BattleEngine, observation: LiveObservation) -> None:
        """Pin the hand and the elixir to what was read off the screen."""
        me = engine.players[Side.BOTTOM]
        hand = [c for c in observation.hand if c in self.cards][:HAND_SIZE]
        while len(hand) < HAND_SIZE:
            hand.append(self.deck[len(hand)])
        me.hand = [self.cards[c] for c in hand]
        rest = [c for c in self.deck if c not in hand]
        nxt = observation.next_card if observation.next_card in self.cards else None
        if nxt and nxt in rest:
            rest = [nxt] + [c for c in rest if c != nxt]
        me._queue = [self.cards[c] for c in rest] or [self.cards[self.deck[0]]]
        me.elixir = max(0.0, min(float(observation.own_elixir), engine.arena.elixir_max))
        engine.players[Side.TOP].elixir = max(
            0.0, min(float(observation.opponent_elixir), engine.arena.elixir_max))

    def _apply_towers(self, engine: BattleEngine, observation: LiveObservation) -> None:
        for tower in engine.towers:
            standing, health = observation.towers.get(
                (tower.side == Side.TOP, tower.kind), (True, 1.0))
            king = engine._king_of(tower.side)
            if standing:
                tower.hp = tower.stats.hp * min(max(health, 0.01), 1.0)
                if tower is king and health < 1.0:
                    king.activated = True
            else:
                tower.hp = 0.0
                # A fallen princess activates that side's king, and it opens
                # the pocket the placement mask depends on.
                king.activated = True

    def _spawn(self, engine: BattleEngine, perceived: PerceivedUnit) -> None:
        card, health = perceived.card, max(0.0, min(perceived.hp_fraction, 1.0))
        if card in _SECOND_HALF:
            card, health = ((card, 2 * health - 1) if health > 0.5
                            else (_SECOND_HALF[card], 2 * health))
        stats = self.cards.get(card) or self.cards[self.fallback_card]
        side = Side.TOP if perceived.hostile else Side.BOTTOM
        hp = max(1.0, stats.hp * health)
        unit = Unit(
            id=engine._new_id(), stats=stats, side=side,
            x=min(max(perceived.tile_x, 0.0), engine.arena.width - 0.01),
            y=min(max(perceived.tile_y, 0.0), engine.arena.height - 0.01),
            hp=hp, cooldown=stats.hit_speed,
            # Whoever lost some of its own health has lost its shield before.
            shield_hp=stats.shield if perceived.hp_fraction >= 1.0 else 0.0,
            elixir_value=stats.cost / (stats.count + stats.second_count),
            deployed_at=_LONG_AGO,
        )
        engine.units.append(unit)
        engine._by_id[unit.id] = unit


@dataclass(frozen=True)
class LiveAction:
    """A decision, in the terms the tapping layer needs."""

    slot: int            # 0-3, index into the visible card slots
    card: str
    tile: tuple[float, float]


def check_tier(net: PolicyNetwork) -> None:
    """Refuse a policy that reads what a player cannot see, or one that needs
    what the bridge does not give it."""
    tier = obs_layout.resolve_tier(net.config.tier)
    if tier == obs_layout.TIER_FULL:
        raise ValueError(
            "this checkpoint is `full` tier — it reads the opponent's exact "
            "elixir, which no player can see, so it is simulator-only. Train "
            "or distil a `human`-tier policy for live play "
            "(configs/training_human.yaml).")
    if getattr(net.config, "use_recurrence", False):
        raise ValueError(
            "this checkpoint was trained with a memory (`use_recurrence`), and "
            "live play does not carry one from decision to decision. Train "
            "without it (configs/training_human.yaml).")


# The middle of every placement cell in our own frame, in the order of the mask.
_CELL_X, _CELL_Y = (np.array(v) for v in zip(*(
    masking.cell_to_xy(Side.BOTTOM, col, row, 0.0)
    for row in range(PLACE_ROWS) for col in range(PLACE_COLS))))


def _near(x: float, y: float, reach: float) -> np.ndarray:
    """The cells whose middle is less than `reach` from (x, y) either way."""
    return (np.abs(_CELL_X - x) < reach) & (np.abs(_CELL_Y - y) < reach)


_REMEMBER = 3.0     # for how many seconds a building counts that is not seen


def restrict_to_the_game(place: np.ndarray, engine: BattleEngine, observation: LiveObservation,
                         standing: list[tuple[float, float, float]]) -> None:
    """Take out what the simulator allows and the game does not: a troop or a
    building on top of something that stands there, and tiles it just refused.

    `standing` lists (x, y, half its width) of towers and buildings."""
    for slot, card in enumerate(engine.players[Side.BOTTOM].hand):
        needs_room = card.type != CardType.SPELL
        if needs_room:
            for cell in np.flatnonzero(place[slot]):
                if not _free_tiles(card, _CELL_X[cell], _CELL_Y[cell], engine, standing):
                    place[slot][cell] = False
        for name, (x, y) in observation.refused:
            # What was in the way of one troop or building is in the way of all.
            if name == card.name or (
                    needs_room and engine.cards[name].type != CardType.SPELL):
                place[slot] &= ~_near(x, y, 3.0)


def _free_tiles(card: CardStats, x: float, y: float, engine: BattleEngine,
                standing: list[tuple[float, float, float]]) -> list[tuple[float, float]]:
    """Those of the four tiles around (x, y) that take a troop or building."""
    own, arena = BUILDING_HALF if card.type == CardType.BUILDING else 0.5, engine.arena
    corners = {own - 0.5, 0.5 - own}        # from its middle to the outermost tiles it covers
    return [(tx, ty) for ty in (y - 0.5, y + 0.5) for tx in (x - 0.5, x + 0.5)
            if own <= tx <= arena.width - own and own <= ty <= arena.height - own
            and all(engine.legal_deploy(Side.BOTTOM, card, tx + dx, ty + dy)
                    for dx in corners for dy in corners)
            and all(abs(tx - bx) >= half + own or abs(ty - by) >= half + own
                    for bx, by, half in standing)]


def _free_tile(card: CardStats, x: float, y: float, engine: BattleEngine,
               standing: list[tuple[float, float, float]]) -> tuple[float, float]:
    """Where to put a troop or building in the cell around (x, y).

    The cell's middle is the corner of four tiles, and the game may take any of
    them for a tap there. A troop that can stand on all four goes there; else a
    tile that is free is tapped. So is one for a building: where it stands must
    be known, and its square has to fit into the arena."""
    free = _free_tiles(card, x, y, engine, standing)
    if not free or len(free) == 4 and card.type == CardType.TROOP:
        return x, y
    return free[0]


def _tile_of(x: float, y: float) -> tuple[float, float]:
    """The middle of the tile that (x, y) is on."""
    return math.floor(x) + 0.5, math.floor(y) + 0.5


class PolicyDriver:
    """Turns a live observation into a card + placement using a checkpoint.

    With a `lookahead` the policy's move is one of several that are played on in
    the simulator, and the one that comes out best is taken."""

    def __init__(
        self,
        net: PolicyNetwork,
        card_names: list[str],
        cards: dict[str, CardStats],
        arena: ArenaConfig,
        deck: list[str],
        deterministic: bool = True,
        lookahead: Lookahead | None = None,
    ):
        check_tier(net)
        self.net = net
        self.card_to_id = {n: i for i, n in enumerate(card_names)}
        self.shadow = ShadowEngine(cards, arena, deck)
        self.deterministic = deterministic
        self.lookahead = lookahead
        self.last_engine: BattleEngine | None = None
        # The tiles buildings stood on lately, each with the match time.
        self._buildings: dict[tuple[float, float], float] = {}

    def decide(self, observation: LiveObservation) -> LiveAction | None:
        """None means "play nothing this frame" — a real choice, not a failure."""
        import torch

        engine = self.shadow.build(observation)
        self.last_engine = engine
        device = next(self.net.parameters()).device

        obs = obs_layout.encode_obs(
            engine, Side.BOTTOM, self.card_to_id, self.net.config.tier,
            with_units=getattr(self.net.config, "use_set_encoder", False))
        m = masking.build_action_masks(engine, Side.BOTTOM)
        standing = self._standing(engine)
        restrict_to_the_game(m["place"], engine, observation, standing)
        usable = m["card"] & np.asarray(observation.playable, dtype=bool)
        masks = {"card": _with_noop(usable, m["place"]), "place": m["place"]}

        with torch.no_grad():
            actions, _, _ = self.net.act(obs_to_tensors(obs, device),
                                         masks_to_tensors(masks, device),
                                         deterministic=self.deterministic)
        choice, cell = int(actions[0, 0]), int(actions[0, 1])
        if self.lookahead is not None:
            choice, cell = self._best(engine, m["place"] & usable[:, None], (choice, cell))
        if choice == 0:
            return None
        slot = choice - 1
        row, col = divmod(cell, PLACE_COLS)
        tile = masking.cell_to_xy(Side.BOTTOM, col, row, engine.arena.height)
        card = engine.players[Side.BOTTOM].hand[slot]
        if card.type != CardType.SPELL:
            tile = _free_tile(card, *tile, engine, standing)
        return LiveAction(slot=slot, card=card.name, tile=tile)

    def _best(self, engine: BattleEngine, place: np.ndarray, choice: Choice) -> Choice:
        """The move that comes out best: the policy's, waiting or one of the usual ones."""
        board = engine.copy()
        board.players[Side.TOP].elixir = ENEMY_ELIXIR
        # Our clock may run ahead of the game's. While the match goes on, it has time left.
        over = board.regulation + board.arena.overtime
        board.time = min(board.time, over - self.lookahead.horizon)
        scores = self.lookahead.scores(board, Side.BOTTOM, place,
                                       also=(choice,) if choice[0] else ())
        return max(scores, key=scores.get)

    def played(self, action: LiveAction) -> None:
        """The taps for `action` went out: a building stands there from now on,
        although it is not seen yet."""
        if stands_still(self.shadow.cards[action.card]):
            self._buildings[_tile_of(*action.tile)] = self.last_engine.time

    def _standing(self, engine: BattleEngine) -> list[tuple[float, float, float]]:
        """(x, y, half its width) of every tower and building.

        A building counts for a while after it was last seen, or played: it can
        be missed in one capture, and a card on top of it would be refused."""
        self._buildings.update({
            _tile_of(u.x, u.y): engine.time for u in engine.units if stands_still(u.stats)})
        self._buildings = {tile: seen for tile, seen in self._buildings.items()
                           if 0.0 <= engine.time - seen <= _REMEMBER}
        return ([(t.x, t.y, KING_HALF if t.is_king else BUILDING_HALF)
                 for t in engine.towers if t.hp > 0]
                + [(x, y, BUILDING_HALF) for x, y in self._buildings])


def _with_noop(card_mask, place_mask):
    """Prepend the no-op choice, matching what the env feeds the policy."""
    return np.concatenate(([True], card_mask & place_mask.any(axis=1)))
