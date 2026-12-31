"""The copy of a match, and the teacher that tries moves out on copies."""
from __future__ import annotations

import copy
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent.lookahead import WAIT, Lookahead, action_of, cell_at, places, play, worth
from src.agent.masking import build_action_masks
from src.bots.registry import get_bot
from src.simulator.constants import MatchResult, Side
from src.simulator.engine import BattleEngine
from tests.conftest import make_engine

# What has the most to carry over: hooks, axes, landings, beams, digging, zones, waves, bombs;
# then hiding, dashes, eggs, healing, striking back. Two decks for each kind of match.
BUSY = [["fisherman", "executioner", "mega_knight", "witch", "graveyard", "goblin_drill",
         "inferno_dragon", "poison"],
        ["ram_rider", "electro_wizard", "balloon", "miner", "tornado", "goblin_barrel", "rage",
         "giant_skeleton"],
        ["tesla", "bandit", "phoenix", "battle_healer", "electro_giant", "heal_spirit",
         "bomb_tower", "skeleton_barrel"],
        ["royal_ghost", "tesla", "bandit", "phoenix", "battle_healer", "golem", "earthquake",
         "poison"]]


def state(engine) -> tuple:
    def of(thing) -> dict:
        return {f.name: repr(getattr(thing, f.name)) for f in fields(thing)
                if f.name not in ("stats", "unit")}
    return (engine.time, engine.result, engine._next_id, sorted(engine._by_id),
            [(u.stats.name, of(u)) for u in engine.units], [of(t) for t in engine.towers],
            [of(s) for s in engine.spells], [(b.unit.id, of(b)) for b in engine.blows],
            [(p.elixir, [c.name for c in p.hand + p._queue]) for p in engine.players.values()],
            repr(engine.rng.bit_generator.state))


def play_on(engine, seconds: float) -> None:
    bots = {Side.BOTTOM: get_bot("generic"), Side.TOP: get_bot("rusher")}
    for tick in range(round(seconds / engine.arena.dt)):
        if engine.result != MatchResult.ONGOING:
            return
        if tick % 5 == 0:
            for side, bot in bots.items():
                play(engine, side, bot.decide(engine, side))
        engine.tick()


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("both, shows", [(BUSY[:2], "spells"), (BUSY[2:], "hidden")],
                         ids=["hooks", "dashes"])
def test_a_copy_goes_on_like_the_match_and_leaves_no_trace_in_it(cards, arena, both, shows, seed):
    decks = [[cards[name] for name in names] for names in both]
    engine = BattleEngine(*decks, arena, seed=seed, cards=cards)
    seen = {"blows": 0, "hooks": 0, "spells": 0, "hidden": 0}
    while engine.result == MatchResult.ONGOING and engine.time < 150:
        play_on(engine, 16.7)
        seen["blows"] += bool(engine.blows)
        seen["hooks"] += any(u.hook for u in engine.units)
        seen["spells"] += bool(engine.spells)
        seen["hidden"] += any(u.hidden for u in engine.units)
        before, fast, slow = state(engine), engine.copy(), copy.deepcopy(engine)
        assert state(fast) == before
        play_on(fast, 8)
        play_on(slow, 8)
        assert state(fast) == state(slow)
        assert state(engine) == before
    assert seen[shows]


def test_worth_counts_towers_units_and_elixir_for_the_side_that_has_them(cards, arena):
    engine = make_engine(cards, arena)
    assert worth(engine, Side.BOTTOM) == pytest.approx(0.0)
    engine.spawn_units(cards["giant"], Side.BOTTOM, 9.0, 8.0)
    ahead = worth(engine, Side.BOTTOM)
    assert ahead == pytest.approx(5 * 0.03) == pytest.approx(-worth(engine, Side.TOP))
    engine.players[Side.BOTTOM].elixir -= 5         # paid for it: nothing won, nothing lost
    assert worth(engine, Side.BOTTOM) == pytest.approx(0.0)
    engine.towers_of(Side.TOP)[0].hp /= 2
    half = worth(engine, Side.BOTTOM)
    engine.towers_of(Side.TOP)[0].hp = 0            # the fall itself counts too
    assert half == pytest.approx(0.5) and worth(engine, Side.BOTTOM) == pytest.approx(1.5)
    engine.result = MatchResult.TOP_WIN
    assert worth(engine, Side.BOTTOM) < -5


@pytest.mark.parametrize("side", list(Side))
def test_it_does_not_spend_the_elixir_of_a_spell_that_takes_a_tower(cards, arena, side):
    engine = make_engine(cards, arena, [cards[n] for n in (
        "fireball", "knight", "archers", "giant", "musketeer", "minions", "cannon", "goblins")])
    engine.players[side].hand[:] = [cards[n] for n in ("fireball", "knight", "archers", "giant")]
    tower = next(t for t in engine.towers_of(side.other) if t.kind == "princess_left")
    tower.hp = 40.0
    scores = Lookahead(horizon=6.0, most=40).scores(engine, side)   # in 12 s it can do both
    finish = (1, cell_at(engine, side, engine.players[side].hand[0], tower.x, tower.y))
    # Waiting is as good: a moment later it can still do it.
    assert scores[finish] == pytest.approx(max(scores.values()), abs=0.1)
    others = [value for choice, value in scores.items() if choice[0] > 1]
    assert others and max(others) < scores[finish] - 0.4


def test_it_answers_a_hog_rider_that_nobody_else_would_stop(cards, arena):
    engine = make_engine(cards, arena, [cards[n] for n in (
        "cannon", "knight", "goblins", "giant", "musketeer", "minions", "fireball", "archers")])
    engine.players[Side.BOTTOM].hand[:] = [cards[n] for n in (
        "cannon", "knight", "goblins", "giant")]
    engine.spawn_units(cards["hog_rider"], Side.TOP, 3.5, 17.5, ready_in=0.0)
    teacher = Lookahead(horizon=10.0, most=30)
    teacher.bot = SimpleNamespace(decide=lambda engine, side: None)     # nobody plays on
    scores = teacher.scores(engine, Side.BOTTOM)
    best = max(scores, key=scores.get)
    assert best != WAIT and scores[best] > scores[WAIT] + 0.2


def test_where_every_move_loses_it_still_picks_the_best(cards, arena):
    """Down a tower with seconds to go: the bridge must not fall silent."""
    engine = make_engine(cards, arena, [cards[n] for n in (
        "cannon", "knight", "goblins", "giant", "musketeer", "minions", "fireball", "archers")])
    engine.players[Side.BOTTOM].hand[:] = [cards[n] for n in (
        "cannon", "knight", "goblins", "giant")]
    engine.towers_of(Side.BOTTOM)[1].hp = 0.0
    engine.time = engine.regulation - 8.0
    engine.spawn_units(cards["hog_rider"], Side.TOP, 14.5, 17.5, ready_in=0.0)
    teacher = Lookahead(most=30)
    teacher.bot = SimpleNamespace(decide=lambda engine, side: None)
    scores = teacher.scores(engine, Side.BOTTOM)
    assert max(scores.values()) < -5
    assert max(scores, key=scores.get) != WAIT


def test_what_it_tries_is_legal_and_changes_nothing(cards, arena):
    decks = [[cards[name] for name in names] for names in BUSY[:2]]
    engine = BattleEngine(*decks, arena, seed=4, cards=cards)
    play_on(engine, 40)
    engine.players[Side.TOP].elixir = 10.0
    before = state(engine)
    place = build_action_masks(engine, Side.TOP)["place"]
    also = ((1, int(np.flatnonzero(place[0])[0])),)
    scores = Lookahead(most=12).scores(engine, Side.TOP, place, also)
    assert state(engine) == before
    assert len(scores) <= 12 and {WAIT, *also} <= set(scores)
    for choice in scores:
        action = action_of(engine, Side.TOP, choice)
        if action is not None:
            assert place[action.slot, choice[1]]
            card = engine.players[Side.TOP].hand[action.slot]
            assert cell_at(engine, Side.TOP, card, action.x, action.y) == choice[1]


def test_the_places_of_both_sides_are_mirror_images(cards, arena):
    for name in ("knight", "cannon", "fireball", "log", "miner", "rage"):
        spots = {}
        for side in Side:
            engine = make_engine(cards, arena)
            foe = engine.spawn_units(cards["giant"], side.other, 5.0,
                                     12.0 if side == Side.BOTTOM else 20.0)[0]
            engine.spawn_units(cards["knight"], side, 12.0,
                               10.0 if side == Side.BOTTOM else 22.0)
            assert foe.hp > 0
            spots[side] = places(engine, side, cards[name])
        turned = [(x, arena.height - y) for x, y in spots[Side.TOP]]
        assert np.allclose(spots[Side.BOTTOM], turned), name


@pytest.mark.parametrize("side", list(Side))
def test_it_tries_the_last_tiles_before_the_river(cards, arena, side):
    """Their cell reaches into the river, where no card may go. The Log rolls furthest from
    there, and a troop meets who comes over the bridge."""
    def own(y):
        return y if side == Side.BOTTOM else arena.height - y

    engine = make_engine(cards, arena)
    engine.players[side].elixir = 10.0
    engine.players[side].hand[:] = [cards[n] for n in ("log", "knight", "cannon", "zap")]
    engine.spawn_units(cards["goblins"], side.other, 3.5, own(17.6))
    place = build_action_masks(engine, side)["place"]
    edge = {(slot, x) for slot, cell in Lookahead(most=99).options(engine, side, place)
            for action in [action_of(engine, side, (slot, cell))]
            if action is not None and own(action.y) == 13.0
            for x in [action.x]}
    assert {(1, 3.0), (1, 15.0), (2, 3.0)} <= edge      # the Goblins, a tower, the Goblins


def test_it_tries_a_miner_beside_the_towers(cards, arena):
    """The game takes nobody on top of a tower."""
    engine = make_engine(cards, arena)
    towers = engine.towers_of(Side.TOP)
    spots = places(engine, Side.BOTTOM, cards["miner"])
    for tower in (t for t in towers if not t.is_king):
        assert min(abs(x - tower.x) for x, y in spots if y == tower.y) == 3.0
    assert (towers[1].x, towers[1].y) in places(engine, Side.BOTTOM, cards["fireball"])


@pytest.mark.parametrize("name", ["knight", "cannon"])
def test_it_tries_the_half_of_a_fallen_tower(cards, arena, name):
    engine = make_engine(cards, arena)
    assert max(y for _, y in places(engine, Side.BOTTOM, cards[name])) < 15
    next(t for t in engine.towers_of(Side.TOP) if t.kind == "princess_left").hp = 0.0
    assert (3.5, 19.0) in places(engine, Side.BOTTOM, cards[name])


def test_it_does_not_know_the_enemys_hand(cards, arena):
    """Its decision must not change with an order of cards that nobody can see."""
    engine = make_engine(cards, arena)
    engine.players[Side.BOTTOM].elixir = engine.players[Side.TOP].elixir = 10.0
    other = engine.copy()
    enemy = other.players[Side.TOP]
    enemy.hand[:], enemy._queue[:] = enemy._queue[:4], enemy.hand + enemy._queue[4:]

    def average(match):
        runs = [Lookahead(rng=np.random.default_rng(i), most=2).scores(match, Side.BOTTOM)[WAIT]
                for i in range(40)]
        return np.mean(runs), np.std(runs) / len(runs) ** 0.5

    (a, da), (b, db) = average(engine), average(other)
    assert abs(a - b) < 4 * (da + db)
    assert da > 0


def test_all_options_are_tried_against_the_same_guesses_and_the_average_counts(cards, arena):
    engine = make_engine(cards, arena)
    engine.players[Side.BOTTOM].elixir = 10.0
    teacher, hands = Lookahead(most=5, guesses=3), []

    def count(copied, side, action):
        hands.append(tuple(card.name for card in copied.players[Side.TOP].hand))
        return float(len(hands))

    teacher._try = count
    scores = teacher.scores(engine, Side.BOTTOM)
    assert len(scores) == 5 and len(hands) == 15
    guessed = [set(hands[i:i + 5]) for i in (0, 5, 10)]
    assert all(len(hand) == 1 for hand in guessed) and len(set(hands)) == 3
    assert list(scores.values()) == [6.0, 7.0, 8.0, 9.0, 10.0]

    hands.clear()
    teacher.seconds = 0.0           # time is up at once: one guess, and no more
    assert list(teacher.scores(engine, Side.BOTTOM).values()) == [1.0, 2.0, 3.0, 4.0, 5.0]
