"""Everything at once: `python -m src.live --armed` from start-up to taps.

The networks are untrained, so what they report is nonsense. The point is that
all parts fit together: weights, pictures, a checkpoint and a config on disk go
in, and every tap lands on a card and then on a tile of the arena.
"""
from __future__ import annotations

import pytest
import torch

from src.agent.network import make_network
from src.agent.selfplay import save_checkpoint
from src.live import __main__ as cli
from src.live.config import load_live_config
from src.live.hand import save_named
from src.live.learned.cardnet import CardNet, save_cardnet
from src.live.learned.unitnet import UnitNet, save_unitnet
from tests.test_live_bridge import DECK, SMALL, _policy_config
from tests.test_live_setup import ART, SLOTS, _match

CLASSES = ["knight", "giant", "balloon", "cannon", "skeletons", "drop"]
NEVER_HOLDS = [-100.0, 0.0, 0.0, 0.0, 0.0]      # bias of the policy's choice: hold, slot 1 to 4


class _Game:
    """Plays back a list of screens and notes the taps."""

    def __init__(self, screens, clock):
        self.screens, self.clock, self.taps = list(screens), clock, []

    def screenshot(self):
        self.clock.now += 0.5
        if not self.screens:
            raise KeyboardInterrupt
        return self.screens.pop(0)

    def tap(self, x, y):
        self.taps.append((x, y))


class _Clock:
    now = 1000.0


@pytest.fixture()
def installed(tmp_path, arena, cards, monkeypatch):
    """A complete installation in `tmp_path`, and a function that runs it."""
    torch.manual_seed(1)
    units = UnitNet(16)
    torch.nn.init.normal_(units.heat.weight, std=80.0)      # makes up a few units per screen
    torch.nn.init.constant_(units.heat.bias, -2.0)
    save_unitnet(units, tmp_path / "unitnet.pt")
    save_cardnet(CardNet(CLASSES), tmp_path / "cardnet.pt")
    save_named([ART[c] for c in DECK], DECK, tmp_path / "hand")
    policy = make_network(len(cards), SMALL)
    policy.card_head.bias.data[:] = torch.tensor(NEVER_HOLDS)
    save_checkpoint(policy, list(cards), tmp_path / "policy.pt")
    _policy_config(tmp_path, arena, checkpoint=str(tmp_path / "policy.pt"),
                   unit_weights=str(tmp_path / "unitnet.pt"),
                   card_weights=str(tmp_path / "cardnet.pt"),
                   hand_pictures=str(tmp_path / "hand"))

    def run(screens, *flags):
        clock = _Clock()
        clock.now = 1000.0
        game = _Game(screens, clock)
        monkeypatch.setattr(cli, "WindowsDesktopDevice", lambda *a: game)
        monkeypatch.setattr("src.live.runner.time.monotonic", lambda: clock.now)
        monkeypatch.setattr("src.live.runner.time.sleep", lambda s: None)
        monkeypatch.setattr("sys.argv", ["live", "--config", str(tmp_path / "live.yaml"), *flags])
        with pytest.raises(KeyboardInterrupt):
            cli.main()
        return game

    run.config = load_live_config(tmp_path / "live.yaml")
    return run


def test_a_match_is_read_and_played(installed, capsys):
    game = installed(_match([DECK[:4], DECK[2:6]], seconds_each=6), "--armed")
    out = capsys.readouterr().out
    assert "Match detected" in out and "Playing " in out
    assert "falling back" not in out and "Recoverable error" not in out
    cards, tiles = game.taps[::2], game.taps[1::2]
    assert cards and set(cards) <= set(SLOTS) and len(cards) == len(tiles)
    homography = installed.config.homography()
    for x, y in tiles:
        tx, ty = homography.pixel_to_tile(x, y)
        assert 0 <= tx <= 18 and 0 <= ty <= 32


def test_a_card_is_only_played_while_it_is_in_the_hand(installed, capsys):
    installed(_match([DECK[:4], DECK[2:6]], seconds_each=6), "--armed")
    out = capsys.readouterr().out
    played = [line.split()[1] for line in out.splitlines() if line.startswith("Playing ")]
    assert played and set(played) <= set(DECK[:6]), out


def test_without_armed_nothing_is_tapped(installed, capsys):
    game = installed(_match([DECK[:4]], seconds_each=6))
    assert game.taps == [] and "Would play " in capsys.readouterr().out
