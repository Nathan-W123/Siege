"""Which spot of the floor a unit stands on, given the box around its picture.

A picture is drawn upwards from the spot its unit occupies, and flying units
hover well above theirs. Neither the middle nor the bottom edge of the box is
therefore the spot. How far off it is was measured on match footage: a card
that is being placed shows a small stopwatch exactly on the chosen tile, and a
health bar keeps the same height above the spot while its unit walks around.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from src.live.learned.frame import frame_to_tile, tile_to_frame
from src.simulator.cards import CardStats
from src.simulator.constants import CardType

BOARD_W, BOARD_H = 18.0, 32.0

# On the ground the spot is this share of the box's height above its bottom edge.
# The one troop this misses by more than half a tile is a cart, wide and deep.
TROOP_SHARE = 0.25
SHARE = {"sparky": 0.4}
BUILDING_SHARE = 0.33

# No standing building is lower than this many pixels. A lower box holds only
# the stopwatch of a new building or the hatch of a tesla under ground, and the
# spot is near the middle of both.
LOW_BUILDING, LOW_SHARE = 54.0, 0.55

# In the air the spot is this many pixels below the middle of the box, known to
# about 5 pixels (0.2 tile). The middle is used because wings and ropes move the
# bottom edge. Most flyers share one height; those listed fly lower or higher.
FLYER_LIFT = 70.0
LIFT = {"minions": 30.0, "minion_horde": 30.0, "bats": 30.0, "mega_minion": 30.0,
        "phoenix": 40.0, "phoenix_hatched": 40.0, "skeleton_dragons": 50.0,
        "lava_pup": 50.0, "inferno_dragon": 80.0}

# The balloon is measured from the top edge of its box instead, because the box
# often leaves out the basket.
BALLOON_DROP = 143.0

# A building fills whole tiles. Three tiles wide it is centred on a tile, two
# tiles wide on a corner between tiles.
TWO_WIDE = frozenset({"tesla", "goblin_drill"})

# Buildings in the card table that walk around in the game by now.
WALKING = frozenset({"furnace"})


def ground_point(box: tuple[float, float, float, float], card: str,
                 cards: Mapping[str, CardStats]) -> tuple[float, float]:
    """Floor point in standard-frame pixels.

    `box` is (x0, y0, x1, y1) in the same pixels. A unit whose card is not
    known ("") is taken for a ground troop, as most units are.
    """
    return tile_to_frame(*_spot(box, card, cards))


def tile_of(box: tuple[float, float, float, float], card: str,
            cards: Mapping[str, CardStats]) -> tuple[float, float]:
    """The same in tiles, kept inside the board."""
    x, y = _spot(box, card, cards)
    return min(max(x, 0.0), BOARD_W - 0.01), min(max(y, 0.0), BOARD_H - 0.01)


def _spot(box: tuple[float, float, float, float], card: str,
          cards: Mapping[str, CardStats]) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    x, height = (x0 + x1) / 2.0, y1 - y0
    stats = cards.get(card)
    plain = plain_name(card)
    if stats is not None and stats.flying:
        if plain == "balloon":
            return frame_to_tile(x, y0 + BALLOON_DROP)
        return frame_to_tile(x, (y0 + y1) / 2.0 + LIFT.get(plain, FLYER_LIFT))
    if stats is not None and stands_still(stats):
        share = LOW_SHARE if height < LOW_BUILDING else BUILDING_SHARE
        return _on_grid(*frame_to_tile(x, y1 - share * height), plain in TWO_WIDE)
    return frame_to_tile(x, y1 - SHARE.get(plain, TROOP_SHARE) * height)


def plain_name(card: str) -> str:
    """The card that a hero or an evolution is a form of."""
    return card.removeprefix("hero_").removesuffix("_evo")


def stands_still(stats: CardStats) -> bool:
    return stats.type is CardType.BUILDING and plain_name(stats.name) not in WALKING


def _on_grid(x: float, y: float, on_corner: bool) -> tuple[float, float]:
    """The nearest place where a building can stand."""
    if on_corner:
        return float(round(x)), float(round(y))
    return math.floor(x) + 0.5, math.floor(y) + 0.5
