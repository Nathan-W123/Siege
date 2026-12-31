import numpy as np
import pytest

from src.bots.archetypes import RusherBot
from src.bots.base import affordable_slots, best_spell_action
from src.bots.champion import ChampionBot, RandomBot
from src.bots.counters import generic_counter
from src.bots.registry import get_bot
from src.decks.catalog import DeckCatalog
from src.simulator.constants import Side
from tests.conftest import force_hand, make_engine, spawn_unit


def test_champion_bot_returns_legal_action(cards, arena):
    engine = make_engine(cards, arena)
    bot = RusherBot()
    player = engine.players[Side.BOTTOM]
    # Give enough elixir to play
    player.elixir = 10.0
    action = bot.decide(engine, Side.BOTTOM)
    if action is not None:
        card = player.hand[action.slot]
        assert engine.legal_deploy(Side.BOTTOM, card, action.x, action.y)


def test_champion_for_deck_name(cards):
    cat = DeckCatalog(cards=cards)
    bot = ChampionBot.for_deck_name(cat, "rusher")
    assert bot.archetype == "rusher"


def test_registry_uc_tier(cards):
    cat = DeckCatalog(cards=cards)
    bot = get_bot("control", catalog=cat, skill_tier="ultimate_champion")
    assert bot.name == "champion_control"


def test_random_bot_sometimes_waits(cards, arena, rng):
    engine = make_engine(cards, arena)
    bot = RandomBot(rng)
    player = engine.players[Side.BOTTOM]
    player.elixir = 10.0
    waits = sum(1 for _ in range(50) if bot.decide(engine, Side.BOTTOM) is None)
    assert waits > 10


def test_what_has_to_dig_first_is_no_answer_to_an_attack(cards, arena):
    eng = make_engine(cards, arena)
    player = eng.players[Side.TOP]
    force_hand(player, cards, ["goblin_drill", "miner", "skeletons", "fireball"])
    player.elixir = 10.0
    threat = spawn_unit(eng, cards["musketeer"], Side.BOTTOM, 9.0, 19.0)
    assert generic_counter(threat, player) == 2


def test_affordable_slots_respects_elixir(cards, arena, rng):
    engine = make_engine(cards, arena)
    player = engine.players[Side.BOTTOM]
    player.elixir = 2.0
    slots = affordable_slots(player)
    assert all(player.hand[s].cost <= 2 for s in slots)


@pytest.mark.parametrize("side", [Side.BOTTOM, Side.TOP])
def test_bots_send_the_log_from_their_own_ground(cards, arena, side):
    """Goblins just over the river: The Log cannot be dropped on them, but it can roll there."""
    engine = make_engine(cards, arena, deck=[cards["log"]] * 8)
    engine.players[side].elixir = 10.0
    y = 18.5 if side == Side.BOTTOM else arena.height - 18.5
    for x in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
        spawn_unit(engine, cards["goblins"], side.other, x, y)
    action = best_spell_action(engine, side, min_value=1.0)
    assert action is not None
    engine.play_card(side, action.slot, action.x, action.y)
    for _ in range(20):
        engine.tick()
    assert not engine.units_of(side.other)


def test_the_fallback_defender_counts_every_shot_of_an_attack(cards, arena):
    """The table has the damage of one pellet, and a Hunter fires ten."""
    engine = make_engine(cards, arena)
    player = engine.players[Side.BOTTOM]
    force_hand(player, cards, ["musketeer", "hunter", "zap", "fireball"])
    player.elixir = 10.0
    assert generic_counter(spawn_unit(engine, cards["prince"], Side.TOP, 9.0, 12.0), player) == 1
