"""The commands that set live play up: --diagnose, --calibrate, --enroll-hand."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.live import __main__ as cli
from src.live.bridge import PerceivedUnit
from src.live.config import Rect, load_live_config
from src.live.homography import ANCHOR_NAMES
from tests.test_live_bridge import DECK, _policy_config
from tests.test_live_policy_loop import ELIXIR, INDICATOR, SIZE

SLOTS = [(167, 917), (278, 917), (386, 917), (492, 917)]
CARD = (100, 124)       # what a card measures when the slots are 108 px apart


def _card_art(seed: int) -> Image.Image:
    """Blotches nobody would mistake for another card's."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 255, (9, 7, 3)).astype(np.uint8)
    return Image.fromarray(blocks).resize(CARD, Image.Resampling.BICUBIC)


ART = {card: _card_art(i) for i, card in enumerate(DECK)}


def _screen(hand, in_match=True) -> Image.Image:
    image = Image.new("RGB", SIZE, (90, 90, 90))
    for (x, y), card in zip(SLOTS, hand):
        image.paste(ART[card], (x - CARD[0] // 2, y - CARD[1] // 2))
    frame = np.asarray(image).copy()
    frame[INDICATOR] = (220, 40, 200) if in_match else (128, 128, 128)
    if in_match:
        frame[ELIXIR] = (30, 30, 35)
        frame[960:980, 100:275] = (220, 40, 200)
    return Image.fromarray(frame)


class _Recording:
    """Shows one screen after the other, one a second. Who still waits a minute after
    the last one presses Ctrl+C."""

    def __init__(self, screens, monkeypatch):
        self.screens, self.shown = screens, 0
        monkeypatch.setattr(cli.time, "monotonic", lambda: float(self.shown))
        monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    def screenshot(self):
        self.shown += 1
        if self.shown > len(self.screens) + 60:
            raise KeyboardInterrupt
        return self.screens[min(self.shown, len(self.screens)) - 1]


def _match(hands, seconds_each=3):
    """A lobby, one match with these hands, and the lobby again."""
    lobby = [_screen(hands[0], in_match=False)] * 4
    return lobby + [_screen(h) for h in hands for _ in range(seconds_each)] + lobby * 3


@pytest.fixture()
def config(tmp_path, arena):
    (tmp_path / "unitnet.pt").touch()
    return _policy_config(tmp_path, arena, hand_pictures=str(tmp_path / "hand"),
                          unit_weights=str(tmp_path / "unitnet.pt"))


# ------------------------------------------------------------------ enrolling


def test_enrolling_asks_for_every_card_and_reads_them_back(config, monkeypatch, tmp_path):
    from src.live.hand import HandReader

    device = _Recording(_match([DECK[:4], DECK[4:]]), monkeypatch)
    asked = []

    def ask(question):
        """Answers with a number for the first card and with names after that."""
        asked.append(question)
        return "1" if len(asked) == 1 else DECK[len(asked) - 1]

    cli.enroll_hand(config, device, ask)
    assert len(asked) == 8
    assert Image.open(tmp_path / "hand" / "_all.png").width > 6 * CARD[0]
    reader = HandReader.load(tmp_path / "hand", DECK)
    shuffled = [DECK[5], DECK[0], DECK[7], DECK[2]]
    assert list(reader.read(_screen(shuffled), SLOTS).cards) == shuffled


def test_enrolling_stops_when_the_match_is_over(config, monkeypatch):
    device = _Recording(_match([DECK[:4]]), monkeypatch)
    strips, slots = cli._watch_hand(config, device)
    assert len(strips) == 3 and device.shown < len(device.screens)
    # the strip holds the four cards and the small one on their left
    assert strips[0].width > 4.5 * 108 - 1 and all(0 < x < strips[0].width for x, _ in slots)


def test_a_card_that_never_came_is_named(config, monkeypatch):
    device = _Recording(_match([DECK[:4]]), monkeypatch)
    names = iter(DECK)
    with pytest.raises(SystemExit, match=DECK[7]):
        cli.enroll_hand(config, device, lambda q: next(names))


def test_a_second_match_adds_what_the_first_one_did_not_show(config, monkeypatch):
    first = _Recording(_match([DECK[:4]]), monkeypatch)
    with pytest.raises(SystemExit, match="minions"):
        cli.enroll_hand(config, first, lambda q, names=iter(DECK[:4]): next(names))
    second = _Recording(_match([DECK[4:]]), monkeypatch)
    cli.enroll_hand(config, second, lambda q, names=iter(DECK[4:]): next(names))


def test_a_capture_that_fails_does_not_end_enrolling(config, monkeypatch, capsys):
    """However many do, as long as the game comes back in between."""
    device = _Recording(_match([DECK[:4], DECK[4:]], seconds_each=16), monkeypatch)
    show = device.screenshot

    def sometimes():
        image = show()
        if device.shown % 4:
            raise RuntimeError("The game window's client area is empty.")
        return image

    device.screenshot = sometimes
    cli.enroll_hand(config, device, lambda q, names=iter(DECK): next(names))
    assert capsys.readouterr().out.count("client area is empty") > 30


def test_enrolling_can_be_started_before_the_game(config, monkeypatch):
    device = _Recording([None] * 30 + _match([DECK[:4], DECK[4:]]), monkeypatch)
    show = device.screenshot

    def not_open_yet():
        image = show()
        if image is None:
            raise RuntimeError("No visible window titled 'Clash Royale'.")
        return image

    device.screenshot = not_open_yet
    cli.enroll_hand(config, device, lambda q, names=iter(DECK): next(names))


def test_enrolling_finds_the_elixir_bar_by_itself(config, monkeypatch):
    """The one in the config may still be from another window."""
    device = _Recording(_match([DECK[:4], DECK[4:]]), monkeypatch)
    cli.enroll_hand(replace(config, elixir_bar=Rect(2000, 10, 300, 20)), device,
                    lambda q, names=iter(DECK): next(names))


def test_enrolling_goes_on_with_what_it_has_when_the_game_was_closed(config, monkeypatch):
    device = _Recording(_match([DECK[:4], DECK[4:]]), monkeypatch)
    show = device.screenshot

    def closed():
        if device.shown == 4 + 2 * 3:       # the lobby and both hands
            raise RuntimeError("No visible window titled 'Clash Royale'.")
        return show()

    device.screenshot = closed
    cli.enroll_hand(config, device, lambda q, names=iter(DECK): next(names))


def test_a_name_outside_the_deck_is_asked_again(config, monkeypatch, capsys):
    device = _Recording(_match([DECK[:4], DECK[4:]]), monkeypatch)
    answers = iter(["nonsense", "9", *DECK])
    cli.enroll_hand(config, device, lambda q: next(answers))
    assert capsys.readouterr().out.count("not in your deck") == 2


def test_enrolling_needs_the_deck(config, monkeypatch, tmp_path, arena):
    empty = _policy_config(tmp_path, arena)
    object.__setattr__(empty, "deck", ())
    with pytest.raises(SystemExit, match="deck"):
        cli.enroll_hand(empty, _Recording([_screen(DECK[:4])], monkeypatch))


# ---------------------------------------------------------------- calibrating


@pytest.fixture()
def finds_the_arena(config, monkeypatch):
    from src.live.learned.calibrate import Calibration

    monkeypatch.setattr("src.live.learned.unitnet.load_unitnet", lambda path: None)
    monkeypatch.setattr("src.live.learned.calibrate.find_arena", lambda net, images: Calibration(
        config.homography().scaled_to(config.reference_size, images[0].size), 4, True))


def test_calibrating_prints_anchors_the_config_accepts(config, finds_the_arena, monkeypatch,
                                                       capsys, arena, tmp_path):
    import yaml

    big = _screen(DECK[:4]).resize((SIZE[0] * 2, SIZE[1] * 2))
    cli.calibrate(config, _Recording([big], monkeypatch))
    printed = capsys.readouterr().out
    assert "No elixir" not in printed
    block = yaml.safe_load(printed[printed.index("  homography_anchors:"):printed.index("Then check")])
    x, y, width, height = block["elixir_bar"]
    assert SLOTS[0][0] - 40 < x < SLOTS[0][0] and SLOTS[3][0] < x + width < SIZE[0]
    assert SLOTS[0][1] + CARD[1] // 2 < y and y + height < SIZE[1]
    anchors = block["homography_anchors"]
    assert set(anchors) == set(ANCHOR_NAMES)
    again = _policy_config(tmp_path, arena, homography_anchors=anchors).homography()
    for tile in ((1, 1), (17, 31), (9, 16)):
        assert again.tile_to_pixel(*tile) == pytest.approx(
            config.homography().tile_to_pixel(*tile), abs=1.5)


def test_calibrating_says_so_when_the_elixir_bar_is_not_there(config, finds_the_arena,
                                                              monkeypatch, capsys):
    cli.calibrate(config, _Recording([_screen(DECK[:4], in_match=False)], monkeypatch))
    assert "No elixir can be read there" in capsys.readouterr().out


def test_calibrating_needs_the_detector(config, monkeypatch, tmp_path):
    (tmp_path / "unitnet.pt").unlink()
    with pytest.raises(SystemExit, match="docs/VISION.md"):
        cli.calibrate(config, _Recording([_screen(DECK[:4])], monkeypatch))


def test_calibrating_says_so_when_there_is_no_arena(config, monkeypatch):
    monkeypatch.setattr("src.live.learned.unitnet.load_unitnet", lambda path: None)
    monkeypatch.setattr("src.live.learned.calibrate.find_arena", lambda net, images: None)
    with pytest.raises(SystemExit, match="towers still stand"):
        cli.calibrate(config, _Recording([_screen(DECK[:4])], monkeypatch))


def test_what_is_still_missing_may_be_missing_while_setting_up(tmp_path, arena):
    import yaml

    _policy_config(tmp_path, arena)
    path = tmp_path / "live.yaml"
    body = yaml.safe_load(path.read_text())
    del body["live"]["homography_anchors"], body["live"]["checkpoint"]
    path.write_text(yaml.safe_dump(body))
    with pytest.raises(ValueError, match="--calibrate"):
        load_live_config(path)
    assert load_live_config(path, setting_up=True).homography() is None


@pytest.mark.parametrize("entry, value", [
    ("elixir_bar", [2000, 10, 300, 20]),
    ("homography_anchors", {name: [2000, 10] for name in ANCHOR_NAMES}),
])
def test_what_calibrating_replaces_may_belong_to_another_window(tmp_path, arena, entry, value):
    import yaml

    _policy_config(tmp_path, arena)
    path = tmp_path / "live.yaml"
    body = yaml.safe_load(path.read_text())
    body["live"][entry] = value
    path.write_text(yaml.safe_dump(body))
    with pytest.raises(ValueError, match=entry):
        load_live_config(path)
    load_live_config(path, setting_up=True)


# ----------------------------------------------------------------- diagnosing


def test_diagnosing_prints_everything_that_is_read(config, monkeypatch, capsys, tmp_path):
    from src.live.learned.reader import ArenaReading
    from src.live.learned.towers import TowerReading

    reading = ArenaReading(
        units=[PerceivedUnit("knight", 9.0, 20.0, True, 0.5), PerceivedUnit("", 3.0, 8.0, False)],
        towers={}, frame=Image.new("RGB", (568, 896)),
        tower_bars={(True, "king"): TowerReading(True, 0.9),
                    (False, "princess_left"): TowerReading(False, None),
                    (False, "princess_right"): TowerReading(True, None)})
    monkeypatch.setattr(cli, "_arena_reader", lambda *a: SimpleNamespace(read=lambda *a: reading))
    monkeypatch.setattr(cli, "_hand_reader", lambda *a: SimpleNamespace(
        read=lambda image, slots: SimpleNamespace(cards=("knight", "", None, "giant"), next_card=None)))
    cli.diagnose(config, _Recording([_screen(DECK[:4])], monkeypatch), tmp_path / "shot.png")
    out = capsys.readouterr().out
    assert "IN MATCH" in out and "elixir: 5" in out
    assert "hand: knight, (empty), ?, giant; next: ?" in out
    assert "health 50%" in out and "unknown" in out and "health 90%" in out
    assert "no bar seen" in out and "bar cannot be read" in out
    assert (tmp_path / "shot_arena.png").exists()


def test_diagnosing_works_before_anything_is_set_up(config, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)         # no weights, no pictures of cards here
    cli.diagnose(config, _Recording([_screen(DECK[:4])], monkeypatch), tmp_path / "shot.png")
    out = capsys.readouterr().out
    assert "No arena models" in out and "hand cannot be read" in out


def test_diagnosing_goes_on_when_the_anchors_give_no_arena(config, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    three = replace(config, homography_anchors=config.homography_anchors[:3])
    cli.diagnose(three, _Recording([_screen(DECK[:4])], monkeypatch), tmp_path / "shot.png")
    assert "--calibrate for new homography_anchors" in capsys.readouterr().out


def test_diagnosing_says_when_no_elixir_can_be_read(config, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    cli.diagnose(config, _Recording([_screen(DECK[:4], in_match=False)], monkeypatch),
                 tmp_path / "shot.png")
    assert "elixir: cannot be read" in capsys.readouterr().out


# ------------------------------------------------------------------- starting


def test_the_policy_does_not_start_on_a_guessed_hand(config, monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(cli, "WindowsDesktopDevice", lambda *a: object())
    monkeypatch.setattr(cli, "_build_driver", lambda *a: SimpleNamespace(
        shadow=SimpleNamespace(cards={}), net=None))
    monkeypatch.setattr(cli.viz, "attach_live_driver", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_arena_reader", lambda *a: None)
    monkeypatch.setattr(cli.LiveMatchRunner, "run_forever", lambda self: started.append(self))
    argv = ["live", "--config", str(tmp_path / "live.yaml")]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="--enroll-hand"):
        cli.main()
    monkeypatch.setattr("sys.argv", [*argv, "--guess-hand"])
    cli.main()
    assert len(started) == 1 and started[0].hand_reader is None


def _start(monkeypatch, *flags):
    """What `python -m src.live` with these flags would run."""
    started = []
    monkeypatch.setattr(cli, "WindowsDesktopDevice", lambda *a: object())
    monkeypatch.setattr(cli.LiveMatchRunner, "run_forever", lambda self: started.append(self))
    monkeypatch.setattr("sys.argv", ["live", *flags])
    cli.main()
    return started[0]


def test_a_missing_config_says_what_to_copy(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="live_play.example.yaml"):
        _start(monkeypatch, "--config", str(tmp_path / "live.yaml"))


def test_the_example_config_starts_as_it_comes(monkeypatch):
    """`dynamic_slots` needs no policy, no weights and no pictures."""
    runner = _start(monkeypatch, "--config", "configs/live_play.example.yaml")
    assert runner.driver is None and runner.hand_reader is None


def test_a_policy_on_the_command_line_is_played(config, monkeypatch, tmp_path, arena, cards):
    from src.agent.network import make_network
    from src.agent.selfplay import save_checkpoint
    from tests.test_live_bridge import SMALL

    save_checkpoint(make_network(len(cards), SMALL), list(cards), tmp_path / "mine.pt")
    with pytest.raises(ValueError, match="checkpoint"):
        _policy_config(tmp_path, arena, checkpoint=None)        # leaves the file behind
    monkeypatch.setattr(cli, "_arena_reader", lambda *a: None)
    flags = ["--config", str(tmp_path / "live.yaml"), "--guess-hand", "--checkpoint"]
    assert _start(monkeypatch, *flags, str(tmp_path / "mine.pt")).driver is not None
    with pytest.raises(SystemExit, match="no trained policy at"):
        _start(monkeypatch, *flags, str(tmp_path / "nothing.pt"))
