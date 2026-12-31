"""Scale card and tower stats to chosen Clash Royale levels.

`load_cards()` and `configs/arena.yaml` have everything at one level. A level here is
the one that the game shows: a Common begins at 1, a Rare at 3, an Epic at 6, a
Legendary at 9 and a Champion at 11, so two cards of the same level belong together.

Why this exists
---------------
If all cards and towers move by the same factor, the level does not matter at all:
breakpoints are ratios, and multiplying both sides changes nothing. **Mixed levels**
do matter. A deck with a level-13 Hog Rider and a level-11 Musketeer does not behave
like an all-level-11 deck: every spell-kills-troop threshold in it shifts, and a policy
trained at uniform levels has learned thresholds that the player does not own.

Tower level is separate because the player's King level is separate in the
real game, and the tower-to-troop HP ratio is what decides how many hits a
win condition needs to connect.

How it scales
-------------
By one ladder for everything, `cards.GROWTH`. Every amount of the game is a whole number
at level 1, also for a card that begins later, and at any other level it is this number
times the ladder, without the fraction. `load_cards()` has these whole numbers, so a card
has the very numbers of the game at every level. Towers follow the ladder within 0.5%
from level 9 on. Below that the real ones are stronger beside the troops than here (a
level-1 princess tower by 17%).

It is a factor on what the files say, so a hand-tuned card stays as it is tuned.

Only amounts of health and damage scale. Hit speed, range, sight range,
speed and spawn count are level-invariant in the real game.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping

from src.simulator.cards import GROWTH, ArenaConfig, CardStats, TowerStats, at_level, times

MIN_LEVEL = 1
MAX_LEVEL = len(GROWTH)


@dataclass(frozen=True)
class CardLevels:
    """Which level each card is played at, and the player's tower level."""

    default: int = 1
    tower: int = 1
    overrides: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for label, value in [("default", self.default), ("tower", self.tower)]:
            _check(value, label)
        for name, value in self.overrides.items():
            _check(value, f"overrides[{name!r}]")

    def level_of(self, card_name: str) -> int:
        """Level for one card. Evolutions inherit their base card's level,
        which is how the real game works — you upgrade the card, and the
        evolution rides along."""
        if card_name in self.overrides:
            return int(self.overrides[card_name])
        if card_name.endswith("_evo"):
            base = card_name[: -len("_evo")]
            if base in self.overrides:
                return int(self.overrides[base])
        return int(self.default)

    @property
    def is_uniform_level_one(self) -> bool:
        """True when this is a no-op — the state `load_cards()` is already in."""
        return (self.default == 1 and self.tower == 1
                and all(int(v) == 1 for v in self.overrides.values()))

    def to_dict(self) -> dict:
        return {"default": self.default, "tower": self.tower,
                "overrides": {k: int(v) for k, v in sorted(self.overrides.items())}}

    @classmethod
    def from_dict(cls, raw: dict | None) -> "CardLevels":
        raw = raw or {}
        return cls(default=int(raw.get("default", 1)),
                   tower=int(raw.get("tower", raw.get("default", 1))),
                   overrides={str(k): int(v) for k, v in (raw.get("overrides") or {}).items()})


def _check(value: int, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"card level {label} must be an integer, got {value!r}")
    if not MIN_LEVEL <= value <= MAX_LEVEL:
        raise ValueError(
            f"card level {label}={value} is outside {MIN_LEVEL}-{MAX_LEVEL}")


def scale_cards(cards: Mapping[str, CardStats], levels: CardLevels) -> dict[str, CardStats]:
    """Return `cards` with all health and damage scaled to `levels`."""
    unknown = sorted(set(levels.overrides) - set(cards))
    if unknown:
        raise ValueError(f"card levels are given for {', '.join(unknown)}, but there is no "
                         "such card in configs/cards.yaml")
    if levels.is_uniform_level_one:
        return dict(cards)
    return {name: at_level(card, levels.level_of(name)) for name, card in cards.items()}


def scale_arena(arena: ArenaConfig, levels: CardLevels) -> ArenaConfig:
    """Return `arena` with both towers scaled to `levels.tower`."""
    if levels.tower == 1:
        return arena
    by = GROWTH[levels.tower - 1]

    def grown(tower: TowerStats) -> TowerStats:
        return replace(tower, hp=times(tower.hp, by), damage=times(tower.damage, by))

    return replace(arena, princess=grown(arena.princess), king=grown(arena.king))


def load_card_levels(raw: dict | None = None, path: Path | str | None = None) -> CardLevels:
    """Build from a training config's `card_levels:` block, or from a file."""
    if raw is not None:
        return CardLevels.from_dict(raw)
    if path is None:
        return CardLevels()
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return CardLevels.from_dict(data.get("card_levels", data))


def describe(levels: CardLevels) -> str:
    """One-line summary for training logs and checkpoint provenance."""
    if levels.is_uniform_level_one:
        return "card levels: all level 1"
    extra = (f", overrides: " + " ".join(f"{k}={v}" for k, v in sorted(levels.overrides.items()))
             if levels.overrides else "")
    return f"card levels: default {levels.default}, towers {levels.tower}{extra}"
