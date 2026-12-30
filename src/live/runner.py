"""Conservative live-match loop for a known eight-card deck."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from src.live.config import LiveConfig, Rect
from src.live.device import LiveDevice
from src.live.vision import mean_luma, mean_saturation, read_elixir

if TYPE_CHECKING:
    from src.live.hand import HandReader, HandReading


def scaled_point(config: LiveConfig, point: tuple[int, int], image_size: tuple[int, int]) -> tuple[int, int]:
    scale_x = image_size[0] / config.reference_size[0]
    scale_y = image_size[1] / config.reference_size[1]
    return (round(point[0] * scale_x), round(point[1] * scale_y))


def scaled_rect(config: LiveConfig, rect: Rect, image_size: tuple[int, int]) -> Rect:
    x, y = scaled_point(config, (rect.x, rect.y), image_size)
    width, height = scaled_point(config, (rect.width, rect.height), image_size)
    return type(rect)(x, y, max(1, width), max(1, height))


def own_elixir(config: LiveConfig, image) -> float | None:
    """What the elixir bar shows; None when it is not on screen or not configured."""
    if config.elixir_bar is None:
        return None
    return read_elixir(image, scaled_rect(config, config.elixir_bar, image.size))


def match_on_screen(config: LiveConfig, image, already: bool) -> bool:
    """Whether the capture shows a running match.

    When one was `already` running, an elixir bar that can be read is enough. A
    full bar is so pale that it can miss the colour threshold, and taking that
    for the end of the match would mean waiting at full elixir forever. It is
    not enough to start a match: taps on another screen could press anything.
    """
    indicator = scaled_rect(config, config.match_indicator, image.size)
    return (mean_saturation(image, indicator) >= config.match_min_saturation
            or already and own_elixir(config, image) is not None)


@dataclass
class HandCycle:
    """The hand worked out from the deck order, for when it is not read.

    It is right only while the match deals the cards in exactly the configured
    order and every tap lands, so it is a guess. Policy play reads the hand
    from the screen instead (`SeenHand`).
    """

    hand: list[str]
    next_cards: list[str]

    @classmethod
    def from_config(cls, config: LiveConfig) -> "HandCycle":
        """`known_deck` mode lists `opening_hand` + `draw_order`; `policy` mode
        lists `deck`, first four in hand and the rest queued."""
        if config.opening_hand and config.decision_mode != "policy":
            return cls(list(config.opening_hand), list(config.draw_order))
        deck = config.eight_cards()
        return cls(deck[:4], deck[4:])

    def play(self, slot: int) -> str:
        card = self.hand[slot]
        self.hand[slot] = self.next_cards.pop(0)
        self.next_cards.append(card)
        return card


@dataclass
class SeenHand:
    """The hand as last read from the screen.

    One frame can miss a card (it is sliding in, lifted or covered), so a slot
    keeps the card last read there. A slot nobody could read stays unknown: it
    is never tapped, which costs a moment, while a guessed card costs the play.
    """

    deck: list[str]
    slots: list[str | None] = field(default_factory=lambda: [None] * 4)
    next_card: str | None = None

    def update(self, reading: HandReading) -> None:
        for slot, card in enumerate(reading.cards):
            if card is None:
                continue
            # A card is in one place only, so an older sighting is out of date.
            self.slots = [None if c == card else c for c in self.slots]
            self.slots[slot] = card or None       # "" is a slot seen empty
        if reading.next_card:
            self.next_card = reading.next_card
        if self.next_card in self.slots:
            self.next_card = None

    def forget(self, slot: int) -> None:
        """The card in this slot was just tapped; look again before using it."""
        self.slots[slot] = None

    def for_policy(self) -> tuple[list[str], str, tuple[bool, ...]]:
        """(four hand cards, next card, which slots are really known).

        The policy needs a name everywhere. Unknown slots get cards that are
        not visible elsewhere, the next card first, since that is what arrives.
        """
        spare = [c for c in self.deck if c not in self.slots and c != self.next_card]
        if self.next_card:
            spare.insert(0, self.next_card)
        hand = [c if c else spare.pop(0) for c in self.slots]
        upcoming = self.next_card if self.next_card and self.next_card not in hand else spare[0]
        return hand, upcoming, tuple(c is not None for c in self.slots)


class LiveMatchRunner:
    """Watch an existing match and deploy configured preset-deck cards.

    The runner does not start matchmaking. It only taps after the calibrated
    match indicator is visible, and only when launched with ``armed=True``.
    """

    def __init__(self, config: LiveConfig, device: LiveDevice, armed: bool = False,
                 log: Callable[[str], None] = print, driver=None,
                 arena_reader=None, hand_reader: HandReader | None = None):
        self.config = config
        self.device = device
        self.armed = armed
        self.log = log
        self.hand = HandCycle.from_config(config)
        self.seen_hand = SeenHand(config.eight_cards())
        # An `ArenaReader` (src/live/learned/reader.py). Without one, units are
        # looked for by the colour of their health bars, which finds few.
        self.arena_reader = arena_reader
        # Without a hand reader the hand is guessed from the deck order.
        self.hand_reader = hand_reader
        # Since when the match indicator has been dark; None while it is lit.
        self._dark_since: float | None = float("-inf")
        self._last_action_at = 0.0
        self._last_logged_choice: tuple[int, str] | None = None
        # None when `homography_anchors` isn't calibrated; the runner then
        # keeps its legacy fixed-target behaviour.
        self.homography = config.homography()
        # A `PolicyDriver` (src/live/bridge.py) when running a checkpoint.
        self.driver = driver
        self._match_started_at = 0.0
        self._degraded = False
        self._readable_at = 0.0

    # --------------------------------------------------------- perception

    def perceive(self, image) -> "object | None":
        """Assemble a `LiveObservation` from one frame, or None if the frame
        cannot be read well enough to act on.

        Returning None is deliberate: a fabricated observation is worse than
        no decision. If own elixir cannot be read, every affordability mask
        downstream is invented, and the policy would confidently play cards
        that are not available.
        """
        from src.live.bridge import LiveObservation

        config = self.config
        if config.elixir_bar is None or self.homography is None:
            return None
        # First, so that the fallback knows the hand when the rest is unreadable.
        hand, next_card, playable = self._read_hand(image)
        elixir = own_elixir(config, image)
        if elixir is None:
            return None

        now = time.monotonic()
        homography = self.homography.scaled_to(config.reference_size, image.size)
        try:
            units, towers = self._read_arena(image, homography, now)
        except ValueError:
            # A degenerate projection is recoverable — act on hand and elixir
            # alone this frame rather than dropping the whole decision.
            units, towers = [], {}
        return LiveObservation(
            hand=hand, next_card=next_card, playable=playable,
            own_elixir=elixir,
            match_time=max(0.0, now - self._match_started_at),
            units=units, towers=towers,
        )

    def _read_arena(self, image, homography, now: float):
        """(units, tower states) on the board right now."""
        if self.arena_reader is not None:
            reading = self.arena_reader.read(image, homography, now)
            return reading.units, reading.towers

        from src.live.bridge import PerceivedUnit
        from src.live.vision import TEAM_HOSTILE, detect_units
        from src.simulator.cards import load_arena

        return [PerceivedUnit(card="", tile_x=d.tile_x, tile_y=d.tile_y,
                              hostile=d.team == TEAM_HOSTILE,
                              hp_fraction=d.hp_fraction, hp_confident=d.hp_confident)
                for d in detect_units(image, homography, arena=load_arena())], {}

    def _read_hand(self, image) -> tuple[list[str], str, tuple[bool, ...]]:
        if self.hand_reader is None:
            cycle = self.hand
            return (list(cycle.hand), cycle.next_cards[0] if cycle.next_cards else "",
                    (True,) * len(cycle.hand))
        slots = [scaled_point(self.config, p, image.size) for p in self.config.card_slots]
        self.seen_hand.update(self.hand_reader.read(image, slots))
        return self.seen_hand.for_policy()

    def tile_to_pixel(self, tile: tuple[float, float],
                      image_size: tuple[int, int]) -> tuple[int, int] | None:
        """Arena tile -> tap point on this capture, or None if uncalibrated.

        This is the piece that lets a *policy* drive live play instead of the
        heuristic below: the policy picks a placement cell, and this turns it
        into a tap. The arena has its own scale and position on the screen, so
        it goes through the calibrated homography rather than `scaled_point`,
        which is only correct for the HUD.
        """
        if self.homography is None:
            return None
        matrix = self.homography.scaled_to(self.config.reference_size, image_size)
        px, py = matrix.tile_to_pixel(*tile)
        return round(px), round(py)

    def run_forever(self, max_consecutive_errors: int = 10) -> None:
        """Poll until interrupted, surviving transient capture failures.

        A watcher runs unattended for a whole match, so a single recoverable
        hiccup — the window momentarily minimized (empty client area), a
        blocked screen grab, a dropped touch injection — must not end the
        session. Persistent failure still stops rather than spinning forever,
        because that means the setup is genuinely broken (game closed, window
        title changed) and retrying can't fix it.
        """
        consecutive_errors = 0
        while True:
            began = time.monotonic()
            try:
                self.step()
            except KeyboardInterrupt:
                self.log("Interrupted; stopping.")
                raise
            except (RuntimeError, OSError, ValueError) as error:
                consecutive_errors += 1
                self.log(
                    f"Recoverable error ({consecutive_errors}/{max_consecutive_errors}): {error}"
                )
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"Giving up after {max_consecutive_errors} consecutive errors; "
                        f"last was: {error}"
                    ) from error
            else:
                consecutive_errors = 0
            # The policy learned to decide every half second, so the time that
            # reading the screen takes must not come on top.
            took = time.monotonic() - began
            time.sleep(max(0.0, self.config.poll_seconds - took))

    def _in_match(self, image, now: float) -> bool:
        """Is a match on screen? Starts a new one after a long enough gap.

        The indicator can go dark for a moment in the middle of a match (a
        banner, a covered window). Only when it stayed dark for longer than
        `match_end_seconds` is the next sighting another match; anything shorter
        must not reset the hand and the clock.
        """
        ended = (self._dark_since is not None
                 and now - self._dark_since > self.config.match_end_seconds)
        if not match_on_screen(self.config, image, already=not ended):
            if self._dark_since is None:
                self._dark_since = now
            return False
        if ended:
            self.hand = HandCycle.from_config(self.config)
            self.seen_hand = SeenHand(self.config.eight_cards())
            if self.arena_reader is not None:
                self.arena_reader.reset()
            self._last_logged_choice = None
            self._match_started_at = now
            self._degraded = False
            self._readable_at = now
            self.log("Match detected; starting fresh.")
        self._dark_since = None
        return True

    def step(self) -> None:
        image = self.device.screenshot()
        now = time.monotonic()
        if not self._in_match(image, now):
            return
        acting = now - self._last_action_at >= self.config.action_cooldown_seconds
        # The policy path looks at every frame, also between two actions: units
        # and towers are followed from frame to frame.
        if self.driver is not None and self._step_policy(image, acting):
            return
        if not acting:
            return

        ready_slots = [
            slot for slot, region in enumerate(self.config.card_ready_regions)
            if mean_luma(image, scaled_rect(self.config, region, image.size)) >= self.config.card_ready_min_luma
        ]
        choice = self._choose_action(ready_slots)
        if choice is None:
            return
        slot, card = choice
        if not self.armed and choice == self._last_logged_choice:
            return
        if self.config.decision_mode in ("dynamic_slots", "policy"):
            target = self.config.dynamic_target
        else:
            target = self.config.placements.get(card)
            if target is None:
                return
        card_slot = scaled_point(self.config, self.config.card_slots[slot], image.size)
        target = scaled_point(self.config, target, image.size)
        self.log(f"{'Playing' if self.armed else 'Would play'} {card} from slot {slot + 1} at {target}.")
        if self.armed:
            self.device.tap(*card_slot)
            time.sleep(self.config.tap_delay_seconds)
            self.device.tap(*target)
            if self.config.decision_mode != "dynamic_slots":
                self._played(slot)
        else:
            self._last_logged_choice = choice
        self._last_action_at = time.monotonic()

    def _step_policy(self, image, acting: bool = True) -> bool:
        """One policy-driven decision. Returns False to fall through to the
        heuristic.

        Degrading rather than failing is the whole reason the heuristic is
        kept: if vision drops out mid-match — window occluded, an arena skin
        the reader does not handle — tapping a safe card at a safe spot is
        a far better failure mode than feeding the policy a fabricated board
        and letting it act on it. A short drop-out is only waited out.
        """
        observation = self.perceive(image)
        now = time.monotonic()
        if observation is None:
            if now - self._readable_at < self.config.blind_patience_seconds:
                return True
            if not self._degraded:
                self._degraded = True
                self.log("Perception unavailable; falling back to the heuristic.")
            return False
        self._readable_at = now
        if self._degraded:
            self._degraded = False
            self.log("Perception recovered; policy driving again.")
        if not acting:
            return True

        action = self.driver.decide(observation)
        if action is None:
            return True   # the policy chose to hold; that is a real decision

        target = self.tile_to_pixel(action.tile, image.size)
        if target is None:
            return False
        card_slot = scaled_point(self.config, self.config.card_slots[action.slot], image.size)
        self.log(f"{'Playing' if self.armed else 'Would play'} {action.card} "
                 f"from slot {action.slot + 1} at tile "
                 f"({action.tile[0]:.1f}, {action.tile[1]:.1f}) -> {target}.")
        if self.armed:
            self.device.tap(*card_slot)
            time.sleep(self.config.tap_delay_seconds)
            self.device.tap(*target)
            # Only when the tap actually went out: on a dry run the card stays
            # where it is.
            self._played(action.slot)
        self._last_action_at = time.monotonic()
        return True

    def _played(self, slot: int) -> None:
        self.hand.play(slot)
        self.seen_hand.forget(slot)

    def _may_be_spell(self, slot: int) -> bool:
        """Whether this slot could hold a spell. A blind fallback must not
        throw one at an empty patch of our own half."""
        if self.driver is None:
            return False
        from src.simulator.constants import CardType

        cards = self.driver.shadow.cards
        if self.hand_reader is None:
            name = self.hand.hand[slot]
        else:
            name = self.seen_hand.slots[slot]
        return name not in cards or cards[name].type == CardType.SPELL

    def _choose_action(self, ready_slots: list[int]) -> tuple[int, str] | None:
        if self.config.decision_mode in ("dynamic_slots", "policy"):
            for slot in self.config.slot_priority:
                if slot in ready_slots and not self._may_be_spell(slot):
                    return slot, f"visible slot {slot + 1}"
            return None
        for card in self.config.priority:
            for slot in ready_slots:
                if self.hand.hand[slot] == card and card in self.config.placements:
                    return slot, card
        return None
