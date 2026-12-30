"""The policy-driven match loop: which frames count, what is known of the hand,
and what happens when the screen cannot be read."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.live.bridge import LiveAction, PerceivedUnit
from src.live.runner import LiveMatchRunner, SeenHand
from tests.test_live_bridge import DECK, _policy_config

SIZE = (556, 1028)
ELIXIR = (slice(960, 980), slice(100, 450))
INDICATOR = (slice(995, 1020), slice(160, 510))
CARDS = [(slice(851, 908), slice(x, x + 55)) for x in (140, 250, 358, 464)]


def _screen(in_match=True, elixir=1.0, readable=True, ready=()):
    frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    frame[:] = (96, 128, 84)
    if in_match:
        frame[INDICATOR] = (220, 40, 200)
    else:
        frame[INDICATOR] = (128, 128, 128)
    if readable and in_match:
        frame[ELIXIR] = (30, 30, 35)
        frame[960:980, 100:100 + round(350 * elixir)] = (220, 40, 200)
    else:
        frame[ELIXIR] = (240, 240, 240)
    for i, area in enumerate(CARDS):
        frame[area] = (230, 230, 230) if i in ready else (20, 20, 20)
    return Image.fromarray(frame)


class _Game:
    """A device whose screen is set by the test."""

    def __init__(self):
        self.image = _screen()
        self.taps = []

    def screenshot(self):
        return self.image

    def tap(self, x, y):
        self.taps.append((x, y))


class _Driver:
    """Always wants slot 2; remembers what it was shown."""

    def __init__(self, cards, act=True):
        self.shadow = SimpleNamespace(cards=cards)
        self.seen, self.act = [], act

    def decide(self, observation):
        self.seen.append(observation)
        if not self.act:
            return None
        return LiveAction(1, observation.hand[1], (9.0, 9.0))


class _Clock:
    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr("src.live.runner.time.monotonic", lambda: self.now)
        monkeypatch.setattr("src.live.runner.time.sleep", lambda s: None)


@pytest.fixture()
def clock(monkeypatch):
    return _Clock(monkeypatch)


@pytest.fixture()
def play(tmp_path, arena, cards):
    """(game, driver, log, runner) for policy mode."""
    def make(armed=True, act=True, **kwargs):
        game, driver, log = _Game(), _Driver(cards, act), []
        runner = LiveMatchRunner(_policy_config(tmp_path, arena), game, armed=armed,
                                 log=log.append, driver=driver, **kwargs)
        return game, driver, log, runner
    return make


def _reading(*cards, upcoming=None):
    return SimpleNamespace(cards=cards, next_card=upcoming)


# ---------------------------------------------------------------- the hand


def test_the_hand_is_what_the_screen_shows():
    hand = SeenHand(DECK)
    hand.update(_reading("giant", "cannon", "knight", "fireball", upcoming="minions"))
    assert hand.for_policy() == (["giant", "cannon", "knight", "fireball"], "minions", (True,) * 4)


def test_a_card_missed_in_one_frame_is_remembered():
    hand = SeenHand(DECK)
    hand.update(_reading("giant", "cannon", "knight", "fireball", upcoming="minions"))
    hand.update(_reading("giant", None, "knight", "fireball"))
    assert hand.for_policy()[0][1] == "cannon" and hand.for_policy()[2] == (True,) * 4


def test_an_empty_slot_shows_the_card_that_is_coming_but_cannot_be_played():
    hand = SeenHand(DECK)
    hand.update(_reading("giant", "cannon", "knight", "fireball", upcoming="minions"))
    hand.update(_reading("giant", "", "knight", "fireball", upcoming="minions"))
    cards, upcoming, playable = hand.for_policy()
    assert cards == ["giant", "minions", "knight", "fireball"]
    assert playable == (True, False, True, True)
    assert upcoming in DECK and upcoming not in cards


def test_a_card_is_never_in_two_places():
    """Slot 1 could not be read after its card went; the card then turns up in
    slot 3, so what slot 1 remembered is out of date."""
    hand = SeenHand(DECK)
    hand.update(_reading("giant", "cannon", "knight", "fireball", upcoming="minions"))
    hand.update(_reading(None, "cannon", "knight", "giant", upcoming="archers"))
    cards, upcoming, playable = hand.for_policy()
    assert cards[3] == "giant" and playable == (False, True, True, True)
    assert len(set(cards) | {upcoming}) == 5


def test_nothing_read_yet_means_nothing_to_play():
    cards, upcoming, playable = SeenHand(DECK).for_policy()
    assert len(set(cards) | {upcoming}) == 5 and playable == (False,) * 4


def test_the_policy_sees_the_hand_that_was_read(play, clock):
    reader = SimpleNamespace(read=lambda image, slots: _reading(
        "giant", "cannon", None, "fireball", upcoming="minions"))
    _, driver, _, runner = play(act=False, hand_reader=reader)
    runner.step()
    seen = driver.seen[0]
    assert (seen.hand[0], seen.hand[1], seen.hand[3]) == ("giant", "cannon", "fireball")
    assert seen.playable == (True, True, False, True)


def test_a_played_slot_is_looked_at_again_before_it_is_used(play, clock):
    readings = [_reading("giant", "cannon", "knight", "fireball", upcoming="minions"),
                _reading("giant", None, "knight", "fireball", upcoming="minions")]
    reader = SimpleNamespace(read=lambda image, slots: readings[min(len(driver.seen), 1)])
    game, driver, _, runner = play(hand_reader=reader)
    runner.step()
    assert len(game.taps) == 2
    clock.now += 2.0
    runner.step()
    assert driver.seen[1].playable == (True, False, True, True)


# ------------------------------------------------------------ which match


def test_a_short_gap_is_the_same_match(play, clock):
    """A banner can hide the indicator; the clock must go on."""
    game, driver, log, runner = play(act=False)
    runner.step()
    clock.now += 60.0
    runner.step()
    game.image = _screen(in_match=False)
    clock.now += 2.0
    runner.step()
    game.image = _screen()
    clock.now += 2.0
    runner.step()
    assert [round(o.match_time) for o in driver.seen] == [0, 60, 64]
    assert log.count("Match detected; starting fresh.") == 1


def test_waiting_with_a_pale_full_bar_does_not_end_the_match(play, clock):
    """At ten elixir the bar can be too pale for the indicator's threshold."""
    game, driver, log, runner = play(act=False)
    runner.step()
    pale = np.asarray(_screen()).copy()
    pale[INDICATOR] = (200, 150, 195)
    game.image = Image.fromarray(pale)
    for _ in range(4):
        clock.now += 5.0
        runner.step()
    assert [round(o.match_time) for o in driver.seen] == [0, 5, 10, 15, 20]


def test_a_readable_bar_alone_does_not_start_a_match(play, clock):
    """Outside a match a tap could press anything, so the indicator decides."""
    game, driver, _, runner = play()
    screen = np.asarray(_screen()).copy()
    screen[INDICATOR] = (128, 128, 128)
    game.image = Image.fromarray(screen)
    for _ in range(3):
        clock.now += 5.0
        runner.step()
    assert not driver.seen and not game.taps


def test_a_long_gap_is_a_new_match(play, clock):
    resets = []
    reader = SimpleNamespace(reset=lambda: resets.append(1), read=lambda image, homography, now:
                             SimpleNamespace(units=[], towers={}))
    game, driver, _, runner = play(act=False, arena_reader=reader)
    runner.step()
    game.image = _screen(in_match=False)
    for _ in range(2):
        clock.now += 10.0
        runner.step()
    game.image = _screen()
    clock.now += 1.0
    runner.step()
    assert [o.match_time for o in driver.seen] == [0.0, 0.0]
    assert len(resets) == 2


# ---------------------------------------------------------------- the arena


def test_units_and_towers_reach_the_policy(play, clock):
    unit = PerceivedUnit("giant", 3.5, 20.0, hostile=True, hp_fraction=0.5)
    towers = {(True, "princess_left"): (False, 0.0)}
    reader = SimpleNamespace(reset=lambda: None, read=lambda image, homography, now:
                             SimpleNamespace(units=[unit], towers=towers))
    _, driver, _, runner = play(act=False, arena_reader=reader)
    runner.step()
    assert driver.seen[0].units == [unit] and driver.seen[0].towers == towers


def test_the_arena_is_followed_between_two_actions(play, clock):
    """Units are tracked from frame to frame, so frames inside the cooldown
    must be read as well, only not acted on."""
    reads = []
    reader = SimpleNamespace(reset=lambda: None, read=lambda image, homography, now: (
        reads.append(now), SimpleNamespace(units=[], towers={}))[1])
    game, driver, _, runner = play(arena_reader=reader)
    for _ in range(3):
        runner.step()
        clock.now += 0.4
    assert len(reads) == 3 and len(driver.seen) == 1 and len(game.taps) == 2


# ------------------------------------------------------- an unreadable screen


def test_a_moment_of_blindness_is_waited_out(play, clock):
    game, _, log, runner = play(act=False)
    runner.step()
    game.image = _screen(readable=False, ready=(0, 1, 2, 3))
    clock.now += 1.5
    runner.step()
    assert game.taps == [] and not any("falling back" in m for m in log)


def test_a_blind_policy_falls_back_to_a_safe_card_at_the_safe_spot(play, clock):
    game, _, log, runner = play(act=False)
    runner.step()
    game.image = _screen(readable=False, ready=(2, 3))
    clock.now += 10.0
    runner.step()
    assert any("falling back" in m for m in log)
    assert game.taps == [(386, 917), (278, 550)]
    game.image = _screen()
    clock.now += 2.0
    runner.step()
    assert any("recovered" in m for m in log)


def test_the_fallback_does_not_play_a_slot_it_just_used(play, clock):
    """Its card is gone; what came in its place has to be read first."""
    seen = [_reading("giant", "cannon", "knight", "fireball", upcoming="minions")]
    reader = SimpleNamespace(read=lambda image, slots: seen[-1])
    game, _, _, runner = play(act=False, hand_reader=reader)
    runner.step()
    game.image = _screen(readable=False, ready=(0, 1, 2, 3))
    seen.append(_reading(None, None, None, None))
    for _ in range(4):
        clock.now += 10.0
        runner.step()
    picks = [t for t in game.taps if t[1] == 917]
    assert picks == [(167, 917), (278, 917), (386, 917)]


def test_the_fallback_never_throws_a_spell(play, clock):
    reader = SimpleNamespace(read=lambda image, slots: _reading(
        "fireball", "cannon", "knight", "giant", upcoming="minions"))
    game, _, _, runner = play(act=False, hand_reader=reader)
    runner.step()
    game.image = _screen(readable=False, ready=(0, 3))
    clock.now += 10.0
    runner.step()
    assert game.taps[0] == (492, 917), "slot 1 is lit too, but holds the fireball"
