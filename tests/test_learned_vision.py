"""The learned arena reader: standard view, detector output, naming."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.live.homography import Homography
from src.live.learned.cardnet import (CROP, CardNamer, CardNet, cut, load_cardnet,
                                      save_cardnet)
from src.live.learned.draw import annotate
from src.live.learned.frame import (FRAME_H, FRAME_W, frame_to_tile, rectify,
                                    tile_to_frame)
from src.live.learned.names import card_for_class, is_unit
from src.live.learned.reader import ArenaReader, ArenaReading
from src.live.learned.unitnet import (KIND_BAR, KIND_TOWER_BAR, KIND_UNIT, NET_H,
                                      NET_W, STRIDE, Found, UnitNet, decode,
                                      load_unitnet, save_unitnet, suppress, to_input)
from src.simulator.cards import load_cards
from src.simulator.constants import TargetType
from src.simulator.levels import CardLevels, scale_cards

GRID_H, GRID_W = NET_H // STRIDE, NET_W // STRIDE


# ------------------------------------------------------------ standard view


def test_the_board_fills_the_standard_view():
    left, bottom = tile_to_frame(0, 0)
    right, top = tile_to_frame(18, 32)
    assert 0 <= left < right <= FRAME_W + 1 and 0 <= top < bottom <= FRAME_H
    assert frame_to_tile(*tile_to_frame(3.5, 25.5)) == pytest.approx((3.5, 25.5))


def test_a_capture_in_perspective_becomes_the_flat_view():
    """The far end of the board is drawn narrower. After warping, a mark on a
    tile must land where the flat grid says that tile is."""
    corners = {(0, 0): (40, 900), (18, 0): (516, 900), (0, 32): (90, 100), (18, 32): (466, 100)}
    homography = Homography.solve([(px, tile) for tile, px in corners.items()])
    capture = Image.new("RGB", (556, 1028), (90, 140, 90))
    draw = ImageDraw.Draw(capture)
    marks = [(3.5, 6.5), (14.5, 25.5), (9.0, 16.0)]
    for tile in marks:
        x, y = homography.tile_to_pixel(*tile)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 0, 0))
    flat = np.asarray(rectify(capture, homography)).astype(int)
    assert flat.shape == (FRAME_H, FRAME_W, 3)
    red = (flat[:, :, 0] > 200) & (flat[:, :, 1] < 80)
    for tile in marks:
        x, y = tile_to_frame(*tile)
        ys, xs = np.nonzero(red[int(y) - 15:int(y) + 15, int(x) - 15:int(x) + 15])
        assert len(xs), f"no mark near tile {tile}"
        assert abs(xs.mean() - 15) < 2 and abs(ys.mean() - 15) < 2


def test_the_picture_for_checking_shows_where_the_river_must_be(arena):
    """By the grid alone, a calibration that is a whole row off looks right."""
    floor = Image.new("RGB", (FRAME_W, FRAME_H), (90, 140, 90))
    picture = np.asarray(annotate(ArenaReading(units=[], towers={}, frame=floor)))

    def bright(row):
        x, y = map(round, tile_to_frame(4.5, row))
        return (picture[y - 1:y + 2, x, :2] > 200).all(axis=1).any()

    assert [row for row in range(1, 32) if bright(row)] == [arena.river_y_min, arena.river_y_max]


# ----------------------------------------------------------------- detector


def _maps(things):
    """Network output holding `things`: (kind, column, row, score, box, side)."""
    out = {"heat": torch.full((1, 3, GRID_H, GRID_W), -9.0),
           "unit_box": torch.zeros(1, 4, GRID_H, GRID_W),
           "bar_box": torch.zeros(1, 4, GRID_H, GRID_W),
           "unit_side": torch.zeros(1, GRID_H, GRID_W),
           "bar_side": torch.zeros(1, GRID_H, GRID_W)}
    for kind, col, row, score, box, side in things:
        name = "unit" if kind == KIND_UNIT else "bar"
        out["heat"][0, kind, row, col] = torch.logit(torch.tensor(score))
        out[f"{name}_box"][0, :, row, col] = torch.tensor(box, dtype=torch.float32)
        out[f"{name}_side"][0, row, col] = side
    return out


def test_decode_reads_place_size_kind_and_side():
    found = decode(_maps([(KIND_UNIT, 30, 40, 0.9, [10, 12, 14, 16], 5.0),
                          (KIND_BAR, 50, 20, 0.8, [8, 2, 8, 2], -5.0),
                          (KIND_TOWER_BAR, 10, 80, 0.2, [8, 2, 8, 2], -5.0)]), threshold=0.3)
    unit, bar = sorted(found, key=lambda f: f.kind)
    # Patch centre (30.5, 40.5) * 4 px at half size, doubled for the full view.
    assert (unit.x0, unit.y0, unit.x1, unit.y1) == pytest.approx((224, 300, 272, 356))
    assert unit.score == pytest.approx(0.9, abs=1e-3) and unit.hostile > 0.9
    assert bar.kind == KIND_BAR and bar.hostile < 0.1


def test_thresholds_can_differ_per_kind():
    maps = _maps([(KIND_UNIT, 30, 40, 0.25, [10, 10, 10, 10], 0.0),
                  (KIND_BAR, 50, 20, 0.25, [8, 2, 8, 2], 0.0)])
    assert [f.kind for f in decode(maps, threshold=(0.5, 0.2, 0.5))] == [KIND_BAR]


def test_boxes_never_leave_the_picture():
    for f in decode(_maps([(KIND_UNIT, 0, 0, 0.9, [30, 30, 30, 30], 0.0)])):
        assert 0 <= f.x0 < f.x1 <= FRAME_W and 0 <= f.y0 < f.y1 <= FRAME_H


def test_suppress_keeps_the_better_of_two_equal_boxes_but_not_across_kinds():
    a = Found(KIND_UNIT, 0.9, 100, 100, 140, 150, 1.0)
    b = Found(KIND_UNIT, 0.6, 102, 101, 141, 152, 1.0)
    c = Found(KIND_BAR, 0.5, 102, 101, 141, 152, 1.0)
    d = Found(KIND_UNIT, 0.4, 150, 100, 190, 150, 1.0)
    assert suppress([b, d, a, c]) == [a, c, d]


def test_detector_accepts_full_and_half_size_frames_alike():
    frame = Image.fromarray(np.random.default_rng(0).integers(
        0, 255, (FRAME_H, FRAME_W, 3), dtype=np.uint8))
    half = frame.resize((FRAME_W // 2, FRAME_H // 2), Image.Resampling.BOX)
    x = to_input(frame)
    assert x.shape == (1, 3, NET_H, NET_W)
    assert torch.equal(x, to_input(half))


def test_weights_survive_a_round_trip(tmp_path):
    torch.manual_seed(0)
    net = UnitNet(width=16).eval()
    save_unitnet(net, tmp_path / "unit.pt", note="test")
    again = load_unitnet(tmp_path / "unit.pt")
    x = torch.zeros(1, 3, NET_H, NET_W)
    with torch.no_grad():
        assert torch.equal(net(x)["heat"], again(x)["heat"])
        assert net(x)["heat"].shape == (1, 3, GRID_H, GRID_W)


# ------------------------------------------------------------------- naming


@pytest.mark.parametrize("footage, card", [
    ("knight", "knight"), ("archer", "archers"), ("royal-hog", "royal_hogs"),
    ("skeleton", "skeletons"), ("hog-rider", "hog_rider"),
    ("knight-evolution", "knight_evo"),
    ("skeleton-barrel", "skeleton_barrel"), ("goblin-brawler", "goblin_brawler"),
    ("rascal-boy", "rascals"), ("rascal-girl", "rascal_girl"),
    ("elixir-golem-mid", "elixir_golemite"), ("elixir-golem-small", "elixir_blob"),
    ("phoenix-big", "phoenix"), ("phoenix-egg", "phoenix_egg"), ("phoenix-small", "phoenix_hatched"),
    ("barbarian-launcher", "barbarian_hut"),    # not simulated: closest health
])
def test_footage_names_become_project_cards(cards, footage, card):
    assert card_for_class(footage, cards) == card


def test_spells_effects_and_interface_are_not_units(cards):
    for name in ("fireball", "the-log", "clock", "tower-bar", "drop"):
        assert not is_unit(name)
        assert card_for_class(name, cards) is None


def test_an_unheard_of_unit_is_a_unit_without_a_card(cards):
    assert card_for_class("moon-walrus", cards) == ""


@pytest.mark.parametrize("footage, health, near, flies, only_buildings", [
    ("berserker", 896, True, False, False), ("electro-spirit", 215, False, False, False),
    ("goblin-demolisher", 1300, False, False, False), ("minion-giant", 1817, None, True, True),
    ("rune-giant", 2816, True, False, True), ("spirit-empress", 1121, None, True, False)])
def test_what_the_simulator_lacks_is_played_as_a_card_much_like_it(
        footage, health, near, flies, only_buildings):
    """`look_ahead` lets a unit fight like the card it counts as. Health is that of level 11."""
    cards = scale_cards(load_cards(), CardLevels(default=11))
    played_as = cards[card_for_class(footage, cards)]
    assert played_as.hp == pytest.approx(health, rel=0.12)
    assert played_as.flying == flies
    assert (played_as.targets == TargetType.BUILDINGS_ONLY) == only_buildings
    assert near is None or (played_as.range < 2) == near


def test_cut_adds_a_margin_and_keeps_proportions():
    frame = Image.new("RGB", (FRAME_W, FRAME_H), (0, 200, 0))
    ImageDraw.Draw(frame).rectangle((200, 300, 239, 379), fill=(200, 0, 0))
    crop = cut(frame, (200, 300, 240, 380))
    assert crop.shape == (CROP, CROP, 3)
    middle = crop[CROP // 2, CROP // 2]
    assert middle[0] > 150, "the unit is in the middle"
    assert not crop[CROP // 2, 0].any(), "a tall box has black at its sides"
    row = crop[CROP // 2].astype(int)
    assert (row[:, 0] > 150).sum() / (row.sum(1) > 0).sum() == pytest.approx(1 / 1.3, abs=0.06)


def test_cut_survives_a_box_outside_the_frame():
    frame = Image.new("RGB", (FRAME_W, FRAME_H), (9, 9, 9))
    assert not cut(frame, (-50, -50, -20, -20)).any()
    assert cut(frame, (560, 880, 600, 940)).any()


class _Fixed(CardNet):
    """A CardNet that always answers with the given probabilities."""

    def __init__(self, probabilities: dict[str, float], side: float = 0.0):
        super().__init__(list(probabilities))
        self.p = torch.tensor(list(probabilities.values()))
        self.side = side

    def forward(self, x):
        return self.p.log().expand(len(x), -1), torch.full((len(x),), self.side)


def test_forms_of_one_card_are_added_up(cards):
    """0.35 goblin + 0.2 baby goblin beats 0.4 minion."""
    net = _Fixed({"baby-goblin": 0.2, "goblin": 0.35, "minion": 0.4, "fireball": 0.05}, side=3.0)
    namer = CardNamer(net, cards)
    named, = namer(Image.new("RGB", (FRAME_W, FRAME_H)), [(10, 10, 50, 60)])
    assert namer.cards[named.by_card.argmax()] == "goblins"
    assert named.by_card.max() == pytest.approx(0.55, abs=1e-3)
    assert named.unit == pytest.approx(0.95, abs=1e-3)
    assert named.hostile > 0.9
    assert namer(Image.new("RGB", (FRAME_W, FRAME_H)), []) == []


class _Sees(UnitNet):
    """A UnitNet that always finds the given things (see `_maps`)."""

    def __init__(self, things):
        super().__init__(16)
        self.things = things

    def forward(self, x):
        return _maps(self.things)


def test_an_unsure_unit_still_gets_the_likeliest_name(cards):
    names = _Fixed({"goblin": 0.2, "minion": 0.21, "knight": 0.2, "giant": 0.2, "witch": 0.19})
    sees = _Sees([(KIND_UNIT, 30, 40, 0.9, [10, 12, 14, 16], 5.0)])
    reader = ArenaReader(sees, CardNamer(names, cards), cards)
    unit, = reader.read_frame(Image.new("RGB", (FRAME_W, FRAME_H)), 0.0).units
    assert unit.card == "minions"


def test_an_ability_button_at_the_bottom_edge_is_no_unit(cards):
    button = (KIND_UNIT, 60, 107, 0.9, [16, 18, 16, 18], -5.0)
    corner = (KIND_UNIT, 60, 98, 0.9, [8, 12, 8, 12], -5.0)
    for thing, units in ((button, 0), (corner, 1)):
        reader = ArenaReader(_Sees([thing]), CardNamer(_Fixed({"cannon": 1.0}), cards), cards)
        seen = reader.read_frame(Image.new("RGB", (FRAME_W, FRAME_H)), 0.0)
        assert (len(seen.units), len(seen.names)) == (units, units)


@pytest.mark.parametrize("side, deck, card", [
    (-5.0, ["hero_goblins", "witch"], "goblins"),       # ours: a card of our deck is likelier
    (-5.0, ["knight", "witch"], "minions"),             # ours, but brought along by another card
    (-5.0, [], "minions"),                              # our deck is not known
    (5.0, ["goblins", "witch"], "minions"),             # theirs: our deck says nothing
])
def test_our_own_deck_settles_which_card_a_unit_of_ours_is(cards, side, deck, card):
    names = _Fixed({"goblin": 0.35, "minion": 0.55, "giant": 0.1}, side=side)
    sees = _Sees([(KIND_UNIT, 30, 40, 0.9, [10, 12, 14, 16], side)])
    reader = ArenaReader(sees, CardNamer(names, cards), cards, deck)
    unit, = reader.read_frame(Image.new("RGB", (FRAME_W, FRAME_H)), 0.0).units
    assert (unit.card, unit.hostile) == (card, side > 0)


@pytest.mark.parametrize("looks, bar, hostile", [
    (0.6, None, True),      # no bar to be seen: what it looks like
    (0.6, -1.0, False),     # it looks like theirs, but its bar is ours
    (-0.6, 1.0, True),
    (4.0, -0.2, True),      # a bar that is hard to make out settles nothing
])
def test_the_colour_of_its_bar_tells_whose_a_unit_is(cards, looks, bar, hostile):
    things = [(KIND_UNIT, 30, 40, 0.9, [10, 12, 14, 16], looks)]
    if bar is not None:         # a bar as units carry it, right above this one
        things.append((KIND_BAR, 30, 36, 0.9, [12, 3, 12, 3], bar))
    reader = ArenaReader(_Sees(things), CardNamer(_Fixed({"giant": 1.0}, side=looks), cards), cards)
    unit, = reader.read_frame(Image.new("RGB", (FRAME_W, FRAME_H)), 0.0).units
    assert unit.hostile == hostile


def test_cardnet_weights_survive_a_round_trip(tmp_path):
    torch.manual_seed(0)
    net = CardNet(["knight", "fireball"]).eval()
    save_cardnet(net, tmp_path / "card.pt")
    again = load_cardnet(tmp_path / "card.pt")
    x = torch.randn(2, 3, CROP, CROP)
    with torch.no_grad():
        assert again.classes == ["knight", "fireball"]
        assert torch.equal(net(x)[0], again(x)[0])
