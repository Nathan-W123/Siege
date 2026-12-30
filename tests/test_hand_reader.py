"""Reading the player's own hand and elixir bar. All pictures are drawn here: card
art and footage cannot be shipped, so these are only stand-ins that behave the same
way (cards turn grey under a wedge, lift, slide in; the bar flashes)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.live.config import Rect
from src.live.hand import EMPTY, HandReader, collect, save_named
from src.live.vision import read_elixir

DECK = ["knight", "archers", "giant", "minions", "cannon", "arrows", "fireball", "musketeer"]
D = 108                         # pixels between two slots
SLOTS = [(167 + D * k, 110) for k in range(4)]
NEXT = (167 - 1.155 * D, 110 + 0.66 * D)
CARD = (99, 123)                # 0.92 D x 1.14 D
PANEL, EMPTY_SLOT = (17, 90, 168), (9, 66, 138)


def _art(seed: int) -> Image.Image:
    """A card nobody would mistake for another: blotches, a frame and its cost."""
    blocks = np.random.default_rng(seed).integers(0, 255, (9, 7, 3)).astype(np.uint8)
    card = Image.fromarray(blocks).resize(CARD, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, CARD[0] - 1, CARD[1] - 1), outline=(240, 200, 60), width=4)
    draw.ellipse((36, 95, 63, 122), fill=(200, 30, 205))
    return card


ART = {card: _art(i) for i, card in enumerate(DECK)}


def _grey(card: Image.Image, turn: float = 0.4) -> Image.Image:
    """Not affordable yet: grey, and pale except for a wedge that has made part of its round."""
    light = np.asarray(card.convert("L"), np.float32)
    wedge = Image.new("L", CARD, 0)
    ImageDraw.Draw(wedge).pieslice((-100, -88, 200, 212), -90, -90 + 360 * turn, fill=1)
    light = np.where(np.asarray(wedge), light * 0.9, 180 + light * 0.2)
    return Image.fromarray(np.repeat(light[:, :, None], 3, axis=2).astype(np.uint8))


def _hand(cards, next_card: Image.Image | None = None, text: bool = False) -> Image.Image:
    """The lower end of a capture. `cards`: a picture for each slot, None for an empty one."""
    image = Image.new("RGB", (556, 260), PANEL)
    draw = ImageDraw.Draw(image)
    for (x, y), card in zip(SLOTS, cards):
        draw.rectangle((x - 48, y - 58, x + 48, y + 58), fill=EMPTY_SLOT)
        if card is not None:
            image.paste(card, (x - card.width // 2, y - card.height // 2))
    if next_card is not None:
        small = next_card.resize((45, 55), Image.Resampling.LANCZOS)
        image.paste(small, (round(NEXT[0] - 22), round(NEXT[1] - 27)))
        if text:
            for x in range(8, 75, 14):          # "1sec", in letters as big as in the game
                draw.rectangle((x, round(NEXT[1] + 3), x + 8, round(NEXT[1] + 22)),
                               fill="white", outline="black", width=2)
    return image


def _lifted(cards, slot: int) -> Image.Image:
    """The hand with one card selected: higher up, a little larger, with a glow."""
    image = _hand([None if i == slot else card for i, card in enumerate(cards)])
    x, y = SLOTS[slot]
    ImageDraw.Draw(image).rectangle((x - 58, y - 82, x + 58, y + 58), fill=(250, 250, 255))
    image.paste(cards[slot].resize((104, 129)), (x - 52, y - 77))
    return image


@pytest.fixture(scope="module")
def reader() -> HandReader:
    return HandReader({card: [picture] for card, picture in ART.items()})


FOUR = [ART[card] for card in DECK[:4]]


# ------------------------------------------------------------------- reading


def test_the_four_cards_and_the_next_one(reader):
    reading = reader.read(_hand([ART[c] for c in DECK[2:6]], ART["arrows"].copy()), SLOTS)
    # arrows cannot be both in the hand and next: the clearer picture counts
    assert reading.cards == tuple(DECK[2:6]) and reading.next_card is None
    assert reader.read(_hand(FOUR, ART["musketeer"]), SLOTS).next_card == "musketeer"


@pytest.mark.parametrize("turn", [0.05, 0.4, 0.9])
def test_grey_cards_under_the_wedge(reader, turn):
    hand = _hand([_grey(card, turn) for card in FOUR], _grey(ART["cannon"], turn))
    reading = reader.read(hand, SLOTS)
    assert reading.cards == tuple(DECK[:4]) and reading.next_card == "cannon"


@pytest.mark.parametrize("slot", range(4))
def test_a_lifted_card(reader, slot):
    assert reader.read(_lifted(FOUR, slot), SLOTS).cards == tuple(DECK[:4])


def test_slots_calibrated_a_few_pixels_off(reader):
    rng = np.random.default_rng(0)
    hand = _hand(FOUR, ART["cannon"])
    for _ in range(5):
        off = rng.uniform(-0.08 * D, 0.08 * D, (4, 2))
        slots = [(x + dx, y + dy) for (x, y), (dx, dy) in zip(SLOTS, off)]
        reading = reader.read(hand, slots)
        assert reading.cards == tuple(DECK[:4]) and reading.next_card == "cannon"


def test_a_capture_of_another_size(reader):
    hand = _hand(FOUR, ART["fireball"])
    large = hand.resize((hand.width * 2, hand.height * 2), Image.Resampling.BICUBIC)
    reading = reader.read(large, [(2 * x, 2 * y) for x, y in SLOTS])
    assert reading.cards == tuple(DECK[:4]) and reading.next_card == "fireball"


def test_text_over_the_next_card(reader):
    assert reader.read(_hand(FOUR, ART["cannon"], text=True), SLOTS).next_card == "cannon"


def test_an_empty_slot_is_not_an_unreadable_one(reader):
    hand = _hand([None, *FOUR[1:3], None])
    draw = ImageDraw.Draw(hand)
    x, y = SLOTS[1]                             # something lies over the second slot
    draw.rectangle((x - 60, y - 70, x + 60, y + 70), fill=(230, 230, 235))
    draw.rectangle((x - 40, y - 30, x + 40, y + 5), fill=(20, 20, 20))
    reading = reader.read(hand, SLOTS)
    assert reading.cards == (EMPTY, None, "giant", EMPTY)
    assert reading.next_card is None


@pytest.mark.parametrize("colour", [(9, 66, 138), (0, 0, 0), (96, 128, 84)])
def test_a_plain_screen_shows_no_empty_slots(reader, colour):
    reading = reader.read(Image.new("RGB", (556, 260), colour), SLOTS)
    assert reading.cards == (None,) * 4 and reading.next_card is None


def test_an_unknown_card_gets_no_name(reader):
    hand = _hand([_art(100), *FOUR[1:]], _art(101))
    assert reader.read(hand, SLOTS).cards == (None, *DECK[1:4])
    assert reader.read(hand, SLOTS).next_card is None


def test_two_cards_that_look_alike_get_no_name():
    twins = HandReader({**{c: [p] for c, p in ART.items()}, "archers": [ART["knight"]]})
    assert twins.read(_hand(FOUR), SLOTS).cards == (None, None, "giant", "minions")


def test_any_of_several_pictures_names_the_card():
    evolved = _art(50)
    both = HandReader({**{c: [p] for c, p in ART.items()}, "knight": [ART["knight"], evolved]})
    for picture in (ART["knight"], evolved):
        assert both.read(_hand([picture, *FOUR[1:]]), SLOTS).cards[0] == "knight"


# ----------------------------------------------------------------- enrolling


def test_collecting_finds_every_card_once_and_in_colour(reader):
    grey = [_grey(card) for card in FOUR]
    frames = [_hand([*grey[:3], None]), _lifted(FOUR, 1), _hand(FOUR), _hand(FOUR),
              _hand([ART["cannon"], *FOUR[1:]]), _hand([ART["cannon"], *grey[1:]])]
    pictures = collect(frames, SLOTS)
    names = [reader.read(_hand([p, None, None, None]), SLOTS).cards[0] for p in pictures]
    assert names == [*DECK[:4], "cannon"]       # in order of appearance
    assert all(np.ptp(np.asarray(p, np.float32), axis=2).mean() > 50 for p in pictures)


def test_a_card_that_was_never_affordable_is_kept_in_grey():
    assert len(collect([_hand([_grey(FOUR[0]), None, None, None])] * 2, SLOTS)) == 1


def test_in_a_long_recording_what_shows_only_once_is_left_out():
    odd = _hand([_art(70), *FOUR[1:]])
    assert len(collect([_hand(FOUR)] * 12 + [odd] + [_hand(FOUR)] * 12, SLOTS)) == 4


def test_saved_pictures_are_read_back(tmp_path):
    hands = [_hand([ART[c] for c in DECK[:4]]), _hand([ART[c] for c in DECK[4:]])]
    save_named(collect(hands, SLOTS), DECK, tmp_path / "hand")
    reader = HandReader.load(tmp_path / "hand", DECK)
    shuffled = [DECK[i] for i in (5, 0, 7, 2)]
    assert list(reader.read(_hand([ART[c] for c in shuffled]), SLOTS).cards) == shuffled


def test_saving_numbers_the_pictures_and_skips_those_without_a_name(tmp_path):
    written = save_named([_art(i) for i in range(4)], ["knight", "", "knight", "giant"], tmp_path)
    assert [p.name for p in written] == ["knight.png", "knight-2.png", "giant.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in written)


def test_saving_again_replaces_only_the_same_art(tmp_path):
    save_named([_art(0), _art(1), _art(2)], ["knight", "giant", "cannon"], tmp_path)
    _art(0).save(tmp_path / "_all.png")
    # the first was misnamed; the evolution of the second is new
    save_named([_grey(_art(0)), _art(3)], ["archers", "giant"], tmp_path)
    names = ["_all.png", "archers.png", "cannon.png", "giant-2.png", "giant.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == names


def test_every_card_without_a_picture_is_named(tmp_path):
    save_named([_art(0)], ["knight"], tmp_path)
    with pytest.raises(ValueError, match="archers, giant"):
        HandReader.load(tmp_path, DECK[:3])


# --------------------------------------------------------------------- elixir

BAR = Rect(140, 20, 400, 20)
PINK, PALE_PINK = (200, 35, 205), (250, 130, 253)
TROUGH, GROWING, GAINED = (7, 50, 118), (52, 78, 152), (118, 135, 224)


def _bar(elixir: float, cost: int = 0, magenta: float | None = None,
         trough=TROUGH) -> Image.Image:
    """The bar as the game draws it. `magenta`: where it ends while an elixir just
    gained still flashes; otherwise it ends on the whole number."""
    image = Image.new("RGB", (556, 60), PANEL)
    draw = ImageDraw.Draw(image)

    def part(start: float, end: float, colour, top: int = 0, bottom: int = 20) -> None:
        if end > start:
            left, right = (BAR.x + round(v * 40) for v in (start, end))
            draw.rectangle((left, BAR.y + top, right - 1, BAR.y + bottom - 1), fill=colour)

    solid = math.floor(elixir) if magenta is None else magenta
    part(0, 10, trough)
    part(solid, elixir, GROWING if magenta is None else GAINED)
    part(0, solid, PINK)
    part(0, solid, PALE_PINK, bottom=7)
    if cost:                                    # white frame: what the selected card costs
        draw.rectangle((BAR.x, BAR.y, BAR.x + cost * 40, BAR.y + 19), outline="white", width=2)
    part(0.1, 1.4, (234, 120, 244), top=15)     # "Max: 10"
    part(0.25, 0.6, "white", top=-8, bottom=14)     # the number
    return image


@pytest.mark.parametrize("elixir", [0.8, 1.0, 1.3, 2.9, 3.0, 5.5, 7.0, 9.6, 10.0])
def test_elixir_is_the_number_shown_and_a_part_of_the_next(elixir):
    assert read_elixir(_bar(elixir), BAR) == pytest.approx(elixir, abs=0.05)


@pytest.mark.parametrize("cost", [1, 4, 9])
def test_the_cost_of_the_selected_card_does_not_count(cost):
    assert read_elixir(_bar(3.4, cost), BAR) == pytest.approx(3.4, abs=0.1)


def test_an_elixir_just_gained_counts_at_once():
    assert read_elixir(_bar(4.0, magenta=3.1), BAR) == pytest.approx(4.0)


@pytest.mark.parametrize("off", [(-8, 0), (8, 0), (0, -6), (0, 6), (5, 4), (-5, -4)])
def test_the_number_holds_when_the_bar_is_calibrated_a_little_off(off):
    moved = Rect(BAR.x + off[0], BAR.y + off[1], BAR.width, BAR.height)
    for elixir in (1.0, 4.0, 6.9, 10.0):
        assert math.floor(read_elixir(_bar(elixir), moved)) == math.floor(elixir)


def test_a_dark_grey_trough_is_empty_too():
    assert read_elixir(_bar(2.5, trough=(30, 30, 35)), BAR) == pytest.approx(2.5, abs=0.05)


@pytest.mark.parametrize("black, white", [(40, 240), (0, 120)])
def test_a_washed_out_or_dimmed_picture(black, white):
    for elixir in (1.3, 5.5, 9.6):
        look = black + np.asarray(_bar(elixir), np.float32) / 255 * (white - black)
        assert read_elixir(look.astype(np.uint8), BAR) == pytest.approx(elixir, abs=0.05)


def test_what_is_not_an_elixir_bar_gives_none():
    noise = np.random.default_rng(0).integers(0, 255, (60, 556, 3)).astype(np.uint8)
    pink_floor, white = (222, 165, 190), (240, 240, 240)
    plain = [Image.new("RGB", (556, 60), c) for c in (TROUGH, PANEL, GAINED, pink_floor, white)]
    sky = Image.new("RGB", (556, 60), TROUGH)
    sky.paste(GROWING, (0, 0, 340, 60))         # lighter blue, but nothing magenta
    for image in (Image.fromarray(noise), sky, *plain):
        assert read_elixir(image, BAR) is None
    cards = _hand([*FOUR[:3], None])            # the lower edge of the cards, with their cost
    assert read_elixir(cards, Rect(110, 150, 400, 20)) is None
    assert read_elixir(cards, Rect(140, 400, 400, 20)) is None      # outside the capture
