"""Where on the board a unit stands, worked out from the box around its picture."""
from __future__ import annotations

import pytest

from src.live.learned.frame import frame_to_tile, tile_to_frame
from src.live.learned.ground import (LIFT, SHARE, STANDING, TWO_WIDE, WALKING,
                                     ground_point, tile_of)


def _box(tile, height, below, width=50.0):
    """A box whose bottom edge is `below` pixels under a spot of the floor."""
    x, y = tile_to_frame(*tile)
    return x - width / 2, y + below - height, x + width / 2, y + below


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


# ----------------------------------------------------------- ground troops


@pytest.mark.parametrize("height", [40.0, 100.0])
def test_a_troop_stands_a_little_above_the_bottom_of_its_box(cards, height):
    box = _box((3.5, 10.5), height, below=height / 4)
    assert tile_of(box, "knight", cards) == pytest.approx((3.5, 10.5))


def test_pixels_and_tiles_are_the_same_spot(cards):
    for card in ("knight", "baby_dragon", "cannon", "tesla", ""):
        box = _box((6.2, 20.9), 60, below=15)
        assert frame_to_tile(*ground_point(box, card, cards)) == pytest.approx(
            tile_of(box, card, cards))


def test_a_wide_cart_stands_higher_in_its_picture_than_a_walking_troop(cards):
    box = _box((9.0, 12.3), 90, below=20)
    assert tile_of(box, "sparky", cards)[1] > tile_of(box, "knight", cards)[1] + 0.3


@pytest.mark.parametrize("card", ["", "not_a_card"])
def test_an_unknown_card_is_taken_for_a_ground_troop(cards, card):
    box = _box((9.0, 12.3), 70, below=10)
    assert tile_of(box, card, cards) == tile_of(box, "knight", cards)


# ----------------------------------------------------------- flying units


def test_flying_units_stand_below_their_picture(cards):
    box = _box((9.0, 16.0), 60, below=0)
    drop = {card: ground_point(box, card, cards)[1] - _center(box)[1]
            for card in ("minions", "baby_dragon", "balloon", "knight")}
    assert drop["knight"] < drop["minions"] < drop["baby_dragon"] < drop["balloon"]
    assert ground_point(box, "baby_dragon", cards)[1] > box[3]
    assert ground_point(box, "baby_dragon", cards)[0] == pytest.approx(_center(box)[0])


def test_beating_wings_do_not_move_a_flying_unit(cards):
    small, large = (100, 200, 150, 250), (90, 190, 160, 260)
    assert ground_point(small, "bats", cards) == pytest.approx(ground_point(large, "bats", cards))


def test_evolutions_and_heroes_fly_as_high_as_the_card(cards):
    box = _box((9.0, 16.0), 60, below=0)
    for card, base in (("bats_evo", "bats"), ("hero_balloon", "balloon"),
                       ("hero_mega_minion", "mega_minion"),
                       ("inferno_dragon_evo", "inferno_dragon")):
        assert ground_point(box, card, cards) == ground_point(box, base, cards)


# -------------------------------------------------------------- buildings


@pytest.mark.parametrize("card, tile", [
    ("cannon", (8.5, 11.5)), ("hero_tombstone", (3.5, 20.5)),        # three tiles wide
    ("tesla", (9.0, 10.0)), ("tesla_evo", (9.0, 10.0)), ("goblin_drill", (4.0, 26.0))])
def test_a_building_stays_put_while_its_box_trembles(cards, card, tile):
    for dx, dy in ((0, 0), (7, 0), (-7, 6), (0, -6)):
        x0, y0, x1, y1 = _box(tile, 75, below=25)
        box = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        assert tile_of(box, card, cards) == pytest.approx(tile)


def test_the_furnace_walks_and_is_not_held_to_the_grid(cards):
    box = _box((5.2, 9.1), 80, below=20)
    for card in ("furnace", "furnace_evo"):
        assert tile_of(box, card, cards) == pytest.approx((5.2, 9.1))


# ------------------------------------------------------------- every card


def test_every_card_gets_a_spot_on_the_board(cards):
    boxes = [(-40, -60, 30, 0), (540, 860, 620, 940), (250, 420, 300, 480)]
    for card in cards:
        for box in boxes:
            x, y = tile_of(box, card, cards)
            assert 0.0 <= x < 18.0 and 0.0 <= y < 32.0


def test_the_exceptions_name_real_cards(cards):
    assert set(LIFT) | set(SHARE) | TWO_WIDE | STANDING | WALKING <= set(cards)
    assert all(cards[card].flying for card in LIFT)
    assert not any(cards[card].flying for card in SHARE)
