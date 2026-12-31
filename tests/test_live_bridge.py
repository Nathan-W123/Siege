"""The live bridge: perception -> shadow engine -> policy -> tap.

Tested against simulator-built states rather than live frames, which is the
point of the shadow-engine design — if the policy sees the same observation
it would see in-sim, the bridge is correct regardless of where the pixels
came from.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.agent import masking, obs_layout
from src.agent.lookahead import Lookahead
from src.agent.network import make_network
from src.live.bridge import (
    LiveObservation,
    PerceivedUnit,
    PolicyDriver,
    ShadowEngine,
    check_tier,
    _free_tile,
    restrict_to_the_game,
)
from src.simulator.constants import HAND_SIZE, PLACE_COLS, Side

DECK = ["knight", "archers", "goblins", "giant",
        "musketeer", "minions", "fireball", "cannon"]
SMALL = {"tier": "human", "conv_channels": (4,), "cnn_out": 16, "fusion_mlp": 32}


@pytest.fixture()
def shadow(cards, arena):
    return ShadowEngine(cards, arena, DECK)


def _obs(**kwargs):
    base = dict(hand=DECK[:4], next_card=DECK[4], own_elixir=10.0)
    base.update(kwargs)
    return LiveObservation(**base)


# ------------------------------------------------------------ shadow engine


def test_hand_and_elixir_come_from_perception(shadow):
    engine = shadow.build(_obs(hand=["giant", "fireball", "knight", "minions"],
                               next_card="cannon", own_elixir=6.5))
    me = engine.players[Side.BOTTOM]
    assert [c.name for c in me.hand] == ["giant", "fireball", "knight", "minions"]
    assert me.next_card.name == "cannon"
    assert me.elixir == pytest.approx(6.5)


def test_elixir_is_clamped_to_the_cap(shadow, arena):
    assert shadow.build(_obs(own_elixir=99.0)).players[Side.BOTTOM].elixir == arena.elixir_max
    assert shadow.build(_obs(own_elixir=-3.0)).players[Side.BOTTOM].elixir == 0.0


def test_detected_units_land_on_the_right_side_and_tile(shadow):
    engine = shadow.build(_obs(units=[
        PerceivedUnit(card="hog_rider", tile_x=4.0, tile_y=22.0, hostile=True),
        PerceivedUnit(card="musketeer", tile_x=9.0, tile_y=8.0, hostile=False),
    ]))
    hostile = [u for u in engine.units if u.side == Side.TOP]
    friendly = [u for u in engine.units if u.side == Side.BOTTOM]
    assert [u.stats.name for u in hostile] == ["hog_rider"]
    assert (hostile[0].x, hostile[0].y) == (4.0, 22.0)
    assert [u.stats.name for u in friendly] == ["musketeer"]


def test_perceived_units_are_immediately_active(shadow):
    """A detection is by definition already on the arena, so it must not sit
    in a deploy lock the policy would read as 'not a threat yet'."""
    engine = shadow.build(_obs(units=[
        PerceivedUnit(card="knight", tile_x=9.0, tile_y=20.0, hostile=True)]))
    assert not engine._is_inactive(engine.units[0])


def test_hp_fraction_becomes_unit_hp(shadow, cards):
    engine = shadow.build(_obs(units=[
        PerceivedUnit(card="giant", tile_x=9.0, tile_y=20.0, hostile=True,
                      hp_fraction=0.5, hp_confident=True)]))
    assert engine.units[0].hp == pytest.approx(cards["giant"].hp * 0.5)


@pytest.mark.parametrize("name", ["giant", "archers", "rascals"])
def test_a_unit_is_worth_as_much_as_in_a_match(shadow, cards, name):
    engine = shadow.build(_obs(units=[
        PerceivedUnit(card=name, tile_x=9.0, tile_y=20.0, hostile=True)]))
    played = engine.spawn_units(cards[name], Side.TOP, 9.0, 20.0)
    assert engine.units[0].elixir_value == played[0].elixir_value


@pytest.mark.parametrize("health,shield", [(1.0, True), (0.9, False)])
def test_only_a_unit_at_full_health_still_has_its_shield(shadow, cards, health, shield):
    engine = shadow.build(_obs(units=[
        PerceivedUnit(card="dark_prince", tile_x=9.0, tile_y=20.0, hostile=True,
                      hp_fraction=health, hp_confident=True)]))
    assert engine.units[0].shield_hp == (cards["dark_prince"].shield if shield else 0.0)


@pytest.mark.parametrize("bar,name,left", [
    (1.0, "cannon_cart", 1.0), (0.75, "cannon_cart", 0.5), (0.4, "broken_cannon", 0.8)])
def test_a_cannon_cart_loses_its_wheels_at_half_its_bar(shadow, cards, bar, name, left):
    """The game shows one bar for what are two units here, one after the other."""
    engine = shadow.build(_obs(units=[
        PerceivedUnit(card="cannon_cart", tile_x=9.0, tile_y=20.0, hostile=True,
                      hp_fraction=bar, hp_confident=True)]))
    assert engine.units[0].stats.name == name
    assert engine.units[0].hp == pytest.approx(cards[name].hp * left)


def test_unidentified_detections_still_appear(shadow):
    """An abstaining classifier must not make a unit vanish — position and
    team alone recover most of the observation."""
    engine = shadow.build(_obs(units=[
        PerceivedUnit(card="", tile_x=9.0, tile_y=20.0, hostile=True)]))
    assert len(engine.units) == 1
    assert engine.units[0].side == Side.TOP


def test_fallen_towers_are_reflected_and_activate_the_king(shadow):
    engine = shadow.build(_obs(towers={(True, "princess_left"): (False, 0.0)}))
    dead = [t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left"]
    assert dead[0].hp == 0.0
    assert engine._king_of(Side.TOP).activated
    assert engine.pocket_unlocked(Side.BOTTOM, "left")


def test_a_fallen_tower_opens_the_placement_mask(shadow, cards):
    """The masks must react to observed tower state, or the policy can never
    use the pocket it just earned."""
    closed = masking.build_action_masks(shadow.build(_obs()), Side.BOTTOM)
    opened = masking.build_action_masks(
        shadow.build(_obs(towers={(True, "princess_left"): (False, 0.0)})), Side.BOTTOM)
    assert opened["place"].sum() > closed["place"].sum()


def test_tower_health_is_carried_over(shadow):
    engine = shadow.build(_obs(towers={(True, "princess_right"): (True, 0.25),
                                       (False, "king"): (True, 0.9)}))
    by_place = {(t.side == Side.TOP, t.kind): t for t in engine.towers}
    hurt = by_place[True, "princess_right"]
    assert hurt.hp == pytest.approx(0.25 * hurt.stats.hp)
    assert by_place[True, "princess_left"].hp == by_place[True, "princess_left"].stats.hp
    assert by_place[False, "king"].activated, "a king that was hit is awake"
    assert not by_place[True, "king"].activated


def test_rejects_a_deck_with_unknown_cards(cards, arena):
    with pytest.raises(ValueError, match="not in the card table"):
        ShadowEngine(cards, arena, ["knight", "not_a_card", "goblins", "giant", "minions"])


def test_rejects_a_deck_too_small_to_cycle(cards, arena):
    with pytest.raises(ValueError, match="at least 5"):
        ShadowEngine(cards, arena, ["knight", "archers"])


def test_each_frame_rebuilds_rather_than_accumulating(shadow):
    """No reliable cross-frame identity, so carrying units forward would
    accumulate ghosts."""
    first = shadow.build(_obs(units=[
        PerceivedUnit(card="knight", tile_x=9.0, tile_y=20.0, hostile=True)]))
    second = shadow.build(_obs(units=[]))
    assert len(first.units) == 1
    assert second.units == []


# -------------------------------------------------- observation equivalence


def test_shadow_observation_matches_a_real_engine(cards, arena):
    """The load-bearing claim: a policy fed from perception sees the same
    thing it would see in the simulator for an equivalent board."""
    from tests.conftest import spawn_unit

    shadow = ShadowEngine(cards, arena, DECK)
    live = shadow.build(_obs(hand=DECK[:4], next_card=DECK[4], own_elixir=7.0,
                             units=[PerceivedUnit(card="hog_rider", tile_x=4.0,
                                                  tile_y=22.0, hostile=True)]))

    reference = shadow.build(_obs(hand=DECK[:4], next_card=DECK[4], own_elixir=7.0))
    spawn_unit(reference, cards["hog_rider"], Side.TOP, 4.0, 22.0)

    ids = {n: i for i, n in enumerate(cards)}
    a = obs_layout.encode_obs(live, Side.BOTTOM, ids, obs_layout.TIER_HUMAN)
    b = obs_layout.encode_obs(reference, Side.BOTTOM, ids, obs_layout.TIER_HUMAN)
    for key in ("spatial", "cards", "vector"):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-6)


def test_human_tier_observation_hides_opponent_elixir(shadow):
    """Even though the shadow engine has a slot for it, the human tier must
    not surface it."""
    lo = shadow.build(_obs(opponent_elixir=1.0))
    hi = shadow.build(_obs(opponent_elixir=9.0))
    ids = {"knight": 0}
    a = obs_layout.encode_obs(lo, Side.BOTTOM, ids, obs_layout.TIER_HUMAN)
    b = obs_layout.encode_obs(hi, Side.BOTTOM, ids, obs_layout.TIER_HUMAN)
    np.testing.assert_array_equal(a["vector"], b["vector"])


# ---------------------------------------------------------------- the driver


def test_full_tier_checkpoints_are_refused():
    with pytest.raises(ValueError, match="simulator-only"):
        check_tier(make_network(8, dict(SMALL, tier="full")))


def test_policies_with_a_memory_are_refused():
    """Nothing carries it from one decision to the next here."""
    net = make_network(8, dict(SMALL, tier="restricted", use_recurrence=True))
    with pytest.raises(ValueError, match="use_recurrence"):
        check_tier(net)


def test_human_and_restricted_tiers_are_accepted():
    check_tier(make_network(8, dict(SMALL, tier="human")))
    check_tier(make_network(8, dict(SMALL, tier="restricted")))


def test_driver_returns_a_legal_slot_and_tile(cards, arena):
    torch.manual_seed(0)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK)
    action = driver.decide(_obs(own_elixir=10.0))
    if action is not None:
        assert 0 <= action.slot < HAND_SIZE
        assert action.card == DECK[action.slot]
        engine = driver.last_engine
        assert engine.legal_deploy(Side.BOTTOM, cards[action.card], *action.tile)


def test_driver_cannot_play_what_it_cannot_afford(cards, arena):
    """Affordability masking is why reading the elixir bar matters."""
    torch.manual_seed(1)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK)
    for _ in range(15):
        assert driver.decide(_obs(own_elixir=0.0)) is None


def test_driver_never_picks_a_slot_that_cannot_be_tapped(cards, arena):
    torch.manual_seed(2)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK, deterministic=False)
    picked = {a.slot for a in (driver.decide(_obs(playable=(False, True, False, True)))
                               for _ in range(25)) if a is not None}
    assert picked == {1, 3}


CANNON = PerceivedUnit(card="cannon", tile_x=9.5, tile_y=10.5, hostile=False)


def _drops(cards, arena, observation, slot):
    """Where an untrained policy that never holds puts the card in `slot`."""
    torch.manual_seed(4)
    net = make_network(len(cards), SMALL)
    net.card_head.bias.data[0] = -100.0
    driver = PolicyDriver(net, list(cards), cards, arena, DECK, deterministic=False)
    observation.playable = tuple(i == slot for i in range(HAND_SIZE))
    return [driver.decide(observation).tile for _ in range(150)]


def test_troops_are_not_put_on_top_of_a_building(cards, arena):
    """The simulator allows it, the game does not."""
    standing = [(9.5, 10.5, 1.5), (3.5, 6.5, 1.5), (14.5, 6.5, 1.5), (9.0, 2.5, 2.0)]
    for x, y in _drops(cards, arena, _obs(units=[CANNON]), slot=0):
        assert all(abs(x - bx) > half or abs(y - by) > half for bx, by, half in standing), (x, y)


def test_a_building_keeps_clear_of_other_buildings(cards, arena):
    hand = ["cannon", "archers", "goblins", "giant"]
    for x, y in _drops(cards, arena, _obs(hand=hand, units=[CANNON]), slot=0):
        assert abs(x - 9.5) >= 3.0 or abs(y - 10.5) >= 3.0, (x, y)


def test_a_building_fits_into_the_arena_and_the_tiles(cards, arena):
    """It covers three by three tiles, around the middle of one."""
    drops = _drops(cards, arena, _obs(hand=["cannon", "archers", "goblins", "giant"]), slot=0)
    assert all(1.5 <= x <= 16.5 and 1.5 <= y <= 13.5 for x, y in drops)
    assert all(x % 1 == y % 1 == 0.5 for x, y in drops)
    assert min(x for x, _ in drops) == 1.5 and max(x for x, _ in drops) == 16.5


def _always_plays(cards, arena, slot, observation):
    torch.manual_seed(5)
    net = make_network(len(cards), SMALL)
    net.card_head.bias.data[0] = -100.0
    observation.playable = tuple(i == slot for i in range(HAND_SIZE))
    return PolicyDriver(net, list(cards), cards, arena, DECK)


def _allowed(driver, observation, at):
    """Whether the driver would let a troop go near `at` now."""
    engine = driver.shadow.build(observation)
    place = masking.build_action_masks(engine, Side.BOTTOM)["place"]
    restrict_to_the_game(place, engine, observation, driver._standing(engine))
    return bool(place[0][masking.cell_index(int(at[0] // 2), int(at[1] // 2))])


def test_a_building_beyond_the_river_fits_into_the_half_that_is_open(cards, arena):
    """At x = 9 a troop stands right of the middle. A building would reach across it."""
    fallen = {(True, "princess_right"): (False, 0.0)}
    for card, at_the_middle in (("knight", True), ("cannon", False)):
        observation = _obs(hand=[card, "archers", "goblins", "giant"], towers=fallen)
        driver = _always_plays(cards, arena, 0, observation)
        assert _allowed(driver, observation, (9.0, 19.0)) == at_the_middle
        assert _allowed(driver, observation, (11.0, 19.0))
        assert not _allowed(driver, observation, (7.0, 19.0))


def test_a_building_that_is_missed_for_a_moment_still_stands(cards, arena):
    driver = _always_plays(cards, arena, 0, _obs())
    assert _allowed(driver, _obs(match_time=8.0), (9.5, 10.5))
    assert not _allowed(driver, _obs(match_time=10.0, units=[CANNON]), (9.5, 10.5))
    assert not _allowed(driver, _obs(match_time=12.5), (9.5, 10.5)), "missed, not gone"
    assert _allowed(driver, _obs(match_time=13.5), (9.5, 10.5)), "gone"


def test_what_stood_in_the_last_match_is_forgotten(cards, arena):
    driver = _always_plays(cards, arena, 0, _obs())
    assert not _allowed(driver, _obs(match_time=200.0, units=[CANNON]), (9.5, 10.5))
    assert _allowed(driver, _obs(match_time=1.0), (9.5, 10.5))


def test_a_building_just_played_is_in_the_way_before_it_is_seen(cards, arena):
    observation = _obs(hand=["cannon", "archers", "goblins", "giant"], match_time=20.0)
    driver = _always_plays(cards, arena, 0, observation)
    action = driver.decide(observation)
    after = _obs(hand=["knight", "archers", "goblins", "giant"], match_time=21.5)
    assert _allowed(driver, after, action.tile), "on a dry run nothing was placed"
    driver.played(action)
    assert not _allowed(driver, after, action.tile)


def test_a_furnace_walks_and_blocks_nothing(cards, arena):
    furnace = PerceivedUnit(card="furnace", tile_x=9.5, tile_y=10.5, hostile=False)
    driver = _always_plays(cards, arena, 0, _obs())
    assert _allowed(driver, _obs(match_time=10.0, units=[furnace]), (9.5, 10.5))


@pytest.mark.parametrize("fallen", [
    (), ("princess_left",), ("princess_right",), ("princess_left", "princess_right")])
@pytest.mark.parametrize("card", ["knight", "cannon", "miner"])
def test_a_tap_in_an_open_cell_is_one_the_game_takes(cards, arena, card, fallen):
    """Also at the edge of the ground that a fallen tower opens, and between buildings."""
    observation = _obs(hand=[card, "archers", "goblins", "giant"], units=[
        CANNON, PerceivedUnit(card="tesla", tile_x=6.5, tile_y=12.5, hostile=False)],
        towers={(True, kind): (False, 0.0) for kind in fallen})
    driver = PolicyDriver(make_network(len(cards), SMALL), list(cards), cards, arena, DECK)
    engine = driver.shadow.build(observation)
    standing = driver._standing(engine)
    own = 1.5 if card == "cannon" else 0.5

    def taken(x, y):
        return engine.legal_deploy(Side.BOTTOM, cards[card], x, y) and all(
            abs(x - bx) >= half + own or abs(y - by) >= half + own for bx, by, half in standing)

    place = masking.build_action_masks(engine, Side.BOTTOM)["place"]
    restrict_to_the_game(place, engine, observation, standing)
    open_cells = np.flatnonzero(place[0])
    assert len(open_cells) > 20
    for cell in open_cells:
        row, col = divmod(int(cell), PLACE_COLS)
        x, y = _free_tile(cards[card], *masking.cell_to_xy(Side.BOTTOM, col, row, arena.height),
                          engine, standing)
        # On the corner of four tiles the game may take any of them.
        steps = (0.0,) if x % 1 else (-0.5, 0.5)
        assert all(taken(x + dx, y + dy) for dx in steps for dy in steps), (x, y)


def test_spells_may_land_on_buildings(cards, arena):
    everywhere = _obs(hand=["fireball", "archers", "goblins", "giant"], units=[CANNON])
    driver = PolicyDriver(make_network(len(cards), SMALL), list(cards), cards, arena, DECK)
    engine = driver.shadow.build(everywhere)
    place = masking.build_action_masks(engine, Side.BOTTOM)["place"]
    restrict_to_the_game(place, engine, everywhere, driver._standing(engine))
    assert place[0].all() and not place[1].all()


def test_a_refused_tile_is_not_tried_again(cards, arena):
    """What was in the way of one troop is in the way of every troop and building."""
    def near(name, refused):
        hand = [name, "archers", "goblins", "giant"]
        drops = _drops(cards, arena, _obs(hand=hand, refused=[(refused, (9.0, 5.0))]), slot=0)
        return any(abs(x - 9.0) < 2.5 and abs(y - 5.0) < 2.5 for x, y in drops)

    assert not near("knight", refused="knight")
    assert not near("musketeer", refused="knight")
    assert not near("cannon", refused="knight")
    assert near("fireball", refused="knight"), "a spell needs no room"
    assert near("knight", refused="fireball") and not near("fireball", refused="fireball")


def test_driver_respects_the_hand_it_was_given(cards, arena):
    torch.manual_seed(2)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK)
    hand = ["giant", "fireball", "knight", "minions"]
    for _ in range(10):
        action = driver.decide(_obs(hand=hand, own_elixir=10.0))
        if action is not None:
            assert action.card == hand[action.slot]


def test_a_fresh_clone_has_a_policy_that_can_play_live():
    """The example config as it comes, with nothing changed but the mode."""
    from src.live.__main__ import _build_driver
    from src.live.config import load_live_config

    config = replace(load_live_config(Path("configs/live_play.example.yaml")),
                     decision_mode="policy")
    driver = _build_driver(config, lambda line: None)
    deck = config.eight_cards()
    action = driver.decide(_obs(hand=deck[:4], next_card=deck[4], own_elixir=10.0))
    assert driver.lookahead is not None
    assert _build_driver(replace(config, look_ahead=False), lambda line: None).lookahead is None
    assert action is not None and action.card == deck[action.slot]
    assert driver.last_engine.legal_deploy(
        Side.BOTTOM, driver.last_engine.cards[action.card], *action.tile)


def test_a_move_that_comes_out_better_replaces_the_policys(cards, arena):
    """The policy here always waits, also while a Hog Rider comes over the bridge."""
    torch.manual_seed(6)
    net = make_network(len(cards), SMALL)
    net.card_head.bias.data[0] = 100.0
    seen = _obs(hand=["cannon", "knight", "goblins", "giant"], own_elixir=6.0, units=[
        PerceivedUnit(card="hog_rider", tile_x=3.5, tile_y=17.5, hostile=True)])
    assert PolicyDriver(net, list(cards), cards, arena, DECK).decide(seen) is None
    driver = PolicyDriver(net, list(cards), cards, arena, DECK, lookahead=Lookahead())
    assert driver.decide(seen) is not None
    seen.playable = (False,) * HAND_SIZE
    assert driver.decide(seen) is None


def test_it_plays_on_when_its_own_clock_says_that_the_match_is_over(cards, arena):
    """The clock starts when the match is first seen, which can be too early."""
    torch.manual_seed(6)
    net = make_network(len(cards), SMALL)
    net.card_head.bias.data[0] = 100.0
    driver = PolicyDriver(net, list(cards), cards, arena, DECK, lookahead=Lookahead())
    seen = _obs(hand=["cannon", "knight", "goblins", "giant"], own_elixir=6.0, units=[
        PerceivedUnit(card="hog_rider", tile_x=3.5, tile_y=17.5, hostile=True)])
    for seen.match_time in (299.0, 330.0):
        assert driver.decide(seen) is not None
        assert driver.last_engine.time == seen.match_time, "buildings are remembered by it"


def test_only_moves_that_the_game_takes_are_tried_out(cards, arena):
    seen = _obs(hand=["knight", "archers", "cannon", "fireball"], units=[CANNON],
                playable=(True, False, True, False), refused=[("goblins", (3.0, 9.0))])
    own = _always_plays(cards, arena, 0, _obs()).decide(seen)
    driver = _always_plays(cards, arena, 0, _obs())
    driver.lookahead, tried = Lookahead(most=100), []
    enemy = set()
    driver.lookahead._try = lambda engine, side, action: (
        enemy.add(engine.players[side.other].elixir) or tried.append(action) or 0.0)
    assert driver.decide(seen) is None, "nothing came out better than waiting"
    assert {a.slot for a in tried if a} == {0, 2}
    assert enemy == {5.0}, "a guess: nobody sees it"
    assert all(_allowed(driver, seen, (a.x, a.y)) for a in tried if a)
    assert tried[1].slot == own.slot, "the policy's own move is among them"


def test_driver_is_deterministic_by_default(cards, arena):
    torch.manual_seed(3)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK)
    first = driver.decide(_obs(own_elixir=8.0))
    for _ in range(5):
        assert driver.decide(_obs(own_elixir=8.0)) == first


# ------------------------------------------------- runner integration


class _FakeDevice:
    def __init__(self, image):
        self.image = image
        self.taps = []

    def screenshot(self):
        return self.image

    def tap(self, x, y):
        self.taps.append((x, y))


def _policy_config(tmp_path, arena, **overrides):
    import yaml

    from src.live.config import load_live_config
    from src.live.homography import ANCHOR_NAMES, anchor_tiles
    from tests.live_frames import perspective_camera

    project = perspective_camera(arena, (556, 1028))
    tiles = anchor_tiles(arena)
    body = {
        "transport": "desktop",
        "reference_size": [556, 1028],
        "dynamic_target": [278, 550],
        "match_indicator": [160, 995, 350, 25],
        "card_slots": [[167, 917], [278, 917], [386, 917], [492, 917]],
        "card_ready_regions": [[140, 851, 55, 57], [250, 851, 55, 57],
                               [358, 851, 55, 57], [464, 851, 55, 57]],
        "decision_mode": "policy",
        "elixir_bar": [100, 960, 350, 20],
        "checkpoint": "dummy.pt",
        "deck": DECK,
        "homography_anchors": {n: [round(v) for v in project(*tiles[n])]
                               for n in ANCHOR_NAMES},
    }
    body.update(overrides)
    path = tmp_path / "live.yaml"
    path.write_text(yaml.safe_dump({"live": body}))
    return load_live_config(path)


def test_policy_mode_requires_its_calibration(tmp_path, arena):
    for missing, pattern in (("homography_anchors", "homography_anchors"),
                             ("elixir_bar", "elixir_bar"),
                             ("checkpoint", "checkpoint")):
        with pytest.raises(ValueError, match=pattern):
            _policy_config(tmp_path, arena, **{missing: None})


def test_policy_mode_rejects_a_deck_that_is_not_eight_cards(tmp_path, arena):
    with pytest.raises(ValueError, match="exactly the eight cards"):
        _policy_config(tmp_path, arena, deck=DECK[:6])


def test_runner_does_nothing_when_perception_fails(tmp_path, arena, cards):
    """A made-up observation is worse than no decision."""
    from PIL import Image

    from src.live.runner import LiveMatchRunner

    config = _policy_config(tmp_path, arena)
    torch.manual_seed(0)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK)

    # Bright and featureless: neither magenta fill nor dark trough, so the
    # elixir bar cannot be located at all.
    blank = Image.new("RGB", (556, 1028), (240, 240, 240))
    device = _FakeDevice(blank)
    runner = LiveMatchRunner(config, device, armed=True, log=lambda _: None, driver=driver)
    runner._step_policy(blank, acting=True, now=1000.0)
    assert driver.last_engine is None and device.taps == []


def test_runner_taps_slot_then_tile_when_armed(tmp_path, arena, cards):
    from PIL import Image

    from src.live.runner import LiveMatchRunner

    config = _policy_config(tmp_path, arena)
    torch.manual_seed(0)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK)

    # A frame with a full elixir bar so the policy can afford something.
    frame = np.zeros((1028, 556, 3), np.uint8)
    frame[:, :] = (96, 128, 84)
    frame[960:980, 100:450] = (220, 40, 200)   # magenta elixir bar, full
    image = Image.fromarray(frame)

    device = _FakeDevice(image)
    runner = LiveMatchRunner(config, device, armed=True, log=lambda _: None,
                             driver=driver)
    runner._step_policy(image, acting=True, now=1000.0)
    assert driver.last_engine is not None
    if device.taps:
        assert len(device.taps) == 2, "one tap to pick the card, one to place it"


def test_dry_run_does_not_advance_the_hand_cycle(tmp_path, arena, cards):
    """Advancing the deterministic cycle on an unarmed run would leave the
    simulated hand permanently out of step with the real game."""
    from PIL import Image

    from src.live.runner import LiveMatchRunner

    config = _policy_config(tmp_path, arena)
    torch.manual_seed(0)
    net = make_network(len(cards), SMALL)
    driver = PolicyDriver(net, list(cards), cards, arena, DECK)

    frame = np.zeros((1028, 556, 3), np.uint8)
    frame[:, :] = (96, 128, 84)
    frame[960:980, 100:450] = (220, 40, 200)
    image = Image.fromarray(frame)

    runner = LiveMatchRunner(config, _FakeDevice(image), armed=False,
                             log=lambda _: None, driver=driver)
    before = list(runner.hand.hand)
    runner._step_policy(image, acting=True, now=1000.0)
    assert runner.hand.hand == before
