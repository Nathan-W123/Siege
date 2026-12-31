import numpy as np
import pytest

from src.simulator.constants import HAND_SIZE, PLACE_COLS, CardType, Side
from src.simulator.env import CRBattleEnv
from tests.conftest import force_hand, make_engine, slot_of


def make_env(cards, arena, **kwargs):
    deck = [cards[n] for n in ["knight", "archers", "goblins", "giant",
                               "musketeer", "minions", "fireball", "cannon"]]
    return CRBattleEnv(cards, arena, deck, list(deck), seed=3, **kwargs)


def rows_of(mask):
    return {c // PLACE_COLS for c in np.flatnonzero(mask)}


def test_noop_always_legal_and_broke_player_fully_masked(cards, arena):
    env = make_env(cards, arena)
    env.reset(seed=0)
    env.engine.players[Side.BOTTOM].elixir = 0.5
    masks = env.build_masks(Side.BOTTOM)
    assert masks["card"][0]
    assert not masks["card"][1:].any()
    assert not masks["place"].any()


def test_troop_mask_own_half_no_river(cards, arena):
    env = make_env(cards, arena)
    env.reset(seed=0)
    force_hand(env.engine.players[Side.BOTTOM], cards,
               ["knight", "cannon", "fireball", "giant"])
    env.engine.players[Side.BOTTOM].elixir = 10.0
    masks = env.build_masks(Side.BOTTOM)
    troop_slot = 0
    rows = rows_of(masks["place"][troop_slot])
    # Own half: cell centers y=1..13 are rows 0..6; row 7 (y=15) is river.
    assert rows == set(range(7))


def test_spell_mask_full_grid(cards, arena):
    env = make_env(cards, arena)
    env.reset(seed=0)
    force_hand(env.engine.players[Side.BOTTOM], cards,
               ["knight", "cannon", "fireball", "giant"])
    env.engine.players[Side.BOTTOM].elixir = 10.0
    masks = env.build_masks(Side.BOTTOM)
    assert masks["place"][2].all()


def beyond_the_river(mask):
    """(row, column) of the cells in the enemy's half."""
    return {divmod(int(c), PLACE_COLS) for c in np.flatnonzero(mask) if c // PLACE_COLS > 7}


@pytest.mark.parametrize("fallen", [["princess_left"], ["princess_left", "princess_right"]])
def test_troops_and_buildings_go_beyond_the_river_where_a_tower_has_fallen(cards, arena, fallen):
    env = make_env(cards, arena)
    env.reset(seed=0)
    for t in env.engine.towers:
        if t.side == Side.TOP and t.kind in fallen:
            t.hp = 0.0
    force_hand(env.engine.players[Side.BOTTOM], cards,
               ["knight", "cannon", "fireball", "royal_recruits"])
    env.engine.players[Side.BOTTOM].elixir = 10.0
    place = env.build_masks(Side.BOTTOM)["place"]
    # The four tiles behind the river, y = 17 to 21: of the cells' middles only y = 19, row 9.
    # The column in the middle, x = 9, belongs to the right half.
    pocket = {(9, col) for col in (range(4) if len(fallen) == 1 else range(PLACE_COLS))}
    for slot in (0, 1):
        assert rows_of(place[slot]) == {*range(7), 9}
        assert beyond_the_river(place[slot]) == pocket
    # Their row is as wide as the arena, so they need both halves.
    assert beyond_the_river(place[3]) == (set() if len(fallen) == 1 else pocket)
    assert rows_of(place[3]) >= set(range(7))


@pytest.mark.parametrize("side", list(Side))
def test_nobody_is_put_on_top_of_a_standing_tower(cards, arena, side):
    engine = make_engine(cards, arena)
    for own in (True, False):
        for tower in engine.towers_of(side if own else side.other):
            who = "knight" if own else "miner"
            half, over = (2.0 if tower.is_king else 1.5), (1 if tower.y < 16 else -1)
            x, y = tower.x, tower.y
            assert not engine.legal_deploy(side, cards[who], x, y)
            assert not engine.legal_deploy(side, cards[who], x + half - 0.1, y)
            assert engine.legal_deploy(side, cards[who], x + half, y), "beside it"
            assert engine.legal_deploy(side, cards[who], x, y + over * half), "in front of it"
            # A building is as wide itself.
            what = "cannon" if own else "goblin_drill"
            assert not engine.legal_deploy(side, cards[what], x + half + 0.9, y)
            assert engine.legal_deploy(side, cards[what], x + half + 1.0, y)
            assert engine.legal_deploy(side, cards["fireball"], x, y)
            if not tower.is_king:
                tower.hp = 0.0
                assert engine.legal_deploy(side, cards[who], x, y), "gone"


def test_perspective_flip_mask_for_top(cards, arena):
    env = make_env(cards, arena)
    env.reset(seed=0)
    force_hand(env.engine.players[Side.TOP], cards,
               ["knight", "cannon", "fireball", "giant"])
    env.engine.players[Side.TOP].elixir = 10.0
    masks = env.build_masks(Side.TOP)
    # In TOP's own frame the own half is also rows 0..6.
    assert rows_of(masks["place"][0]) == set(range(7))


def test_single_lane_masks_left_half(cards, arena):
    env = make_env(cards, arena, lanes="right")
    env.reset(seed=0)
    env.engine.players[Side.BOTTOM].elixir = 10.0
    masks = env.build_masks(Side.BOTTOM)
    hand = env.engine.players[Side.BOTTOM].hand
    for slot in range(HAND_SIZE):
        cols = {c % PLACE_COLS for c in np.flatnonzero(masks["place"][slot])}
        assert all(col >= 4 for col in cols), f"{hand[slot].name} allowed in left half"


def test_unmasked_actions_never_illegal(cards, arena):
    """Property sweep: sampling only unmasked actions never trips the
    illegal-action fallback across a full episode."""
    env = make_env(cards, arena)
    _, info = env.reset(seed=1)
    rng = np.random.default_rng(1)
    masks = info["masks"]
    for _ in range(300):
        legal_choices = np.flatnonzero(masks["card"])
        choice = int(rng.choice(legal_choices))
        cell = 0
        if choice > 0:
            cell = int(rng.choice(np.flatnonzero(masks["place"][choice - 1])))
        _, _, terminated, _, info = env.step((choice, cell))
        if terminated:
            break
        masks = info["masks"]
    assert env._illegal == 0


@pytest.mark.parametrize("hand", [["miner", "knight", "goblin_drill", "cannon"],
                                  ["knight", "miner", "cannon", "goblin_drill"]])
def test_only_cards_that_tunnel_may_go_anywhere(cards, arena, hand):
    env = make_env(cards, arena)
    env.reset(seed=0)
    force_hand(env.engine.players[Side.BOTTOM], cards, hand)
    env.engine.players[Side.BOTTOM].elixir = 10.0
    place = env.build_masks(Side.BOTTOM)["place"]
    for slot, name in enumerate(hand):
        tunnels = name in ("miner", "goblin_drill")
        assert rows_of(place[slot]) == set(range(16 if tunnels else 7)), name


@pytest.mark.parametrize("side", [Side.BOTTOM, Side.TOP])
def test_the_log_lands_only_where_a_troop_could(cards, arena, side):
    env = make_env(cards, arena)
    env.reset(seed=0)
    hand = ["fireball", "log", "knight", "royal_delivery"]
    force_hand(env.engine.players[side], cards, hand)
    env.engine.players[side].elixir = 10.0
    place = env.build_masks(side)["place"]
    assert place[0].all()
    assert (place[1] >= place[2]).all() and rows_of(place[1]) == set(range(7))
    more = {divmod(int(c), PLACE_COLS) for c in np.flatnonzero(place[1] & ~place[2])}
    assert more == {(0, 4), (1, 4), (3, 1), (3, 7)}, "only on our own towers no troop could"
    assert (place[3] == place[1]).all()

    fallen = next(t for t in env.engine.towers if t.side == side.other and t.kind == "princess_right")
    fallen.hp = 0.0
    place = env.build_masks(side)["place"]
    assert rows_of(place[1]) == {*range(7), 9}
    assert beyond_the_river(place[1]) == beyond_the_river(place[2])
