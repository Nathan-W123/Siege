"""Card-level scaling.

The feature exists so simulated breakpoints match the ones the player
actually owns, so the tests are written around breakpoints and mixed levels
rather than around individual numbers.
"""
from __future__ import annotations

import json

import pytest

from src.simulator.cards import (
    CONFIG_DIR,
    FIRST_LEVEL,
    GROWTH,
    load_arena,
    load_cards,
    read_cards,
    times,
)
from src.simulator.constants import Side
from src.simulator.levels import (
    CardLevels,
    describe,
    load_card_levels,
    scale_arena,
    scale_cards,
)
from tests.conftest import make_engine, scaled_tables, spawn_unit


@pytest.fixture(scope="module")
def table():
    """The game's own numbers: every card from its first level on."""
    return json.loads((CONFIG_DIR / "reference_card_stats.json").read_text())["cards"]


# ------------------------------------------------------------------ config


def test_level_one_is_a_no_op(cards, arena):
    levels = CardLevels()
    assert levels.is_uniform_level_one
    scaled = scale_cards(cards, levels)
    assert all(scaled[n].hp == cards[n].hp for n in cards)
    assert scale_arena(arena, levels) is arena


def test_evolutions_inherit_their_base_card_level():
    levels = CardLevels(default=9, overrides={"hog_rider": 13})
    assert levels.level_of("hog_rider") == 13
    assert levels.level_of("hog_rider_evo") == 13
    assert levels.level_of("knight_evo") == 9


def test_explicit_evolution_override_wins():
    levels = CardLevels(default=9, overrides={"knight": 11, "knight_evo": 14})
    assert levels.level_of("knight_evo") == 14


def test_levels_outside_the_real_range_are_rejected():
    with pytest.raises(ValueError, match="outside 1-16"):
        CardLevels(default=17)
    with pytest.raises(ValueError, match="outside 1-16"):
        CardLevels(default=0)
    with pytest.raises(ValueError, match="outside 1-16"):
        CardLevels(default=11, overrides={"knight": 99})


def test_non_integer_levels_are_rejected():
    with pytest.raises(ValueError, match="must be an integer"):
        CardLevels(default=11.5)


def test_a_level_for_a_name_that_is_no_card_is_refused(cards):
    """`hogrider` would otherwise be played at the default level without a word."""
    with pytest.raises(ValueError, match="hogrider"):
        scale_cards(cards, CardLevels(default=11, overrides={"hogrider": 13, "knight": 12}))


def test_round_trips_through_a_dict():
    levels = CardLevels(default=11, tower=12, overrides={"hog_rider": 13})
    assert CardLevels.from_dict(levels.to_dict()) == levels


def test_tower_defaults_to_the_card_level():
    assert CardLevels.from_dict({"default": 11}).tower == 11


def test_loads_the_shipped_config():
    levels = load_card_levels(path="configs/card_levels.yaml")
    assert 1 <= levels.default <= 16
    assert 1 <= levels.tower <= 16


# --------------------------------------------------- one level for all cards


def test_all_cards_follow_one_ladder_from_their_first_level_on(table):
    """What lets one list of factors stand for all the lists of the game's table."""
    checked = 0
    for name, row in table.items():
        first = FIRST_LEVEL[row["rarity"]]
        for amounts in (v for k, v in row.items() if k.endswith("_per_level")):
            for level in range(first, len(GROWTH) + 1):
                expected = times(amounts[0], GROWTH[level - first])
                assert amounts[level - first] == expected, f"{name}, level {level}"
                checked += 1
    assert checked > 1_000


@pytest.mark.parametrize("level", [11, 14])
def test_cards_of_one_level_have_the_numbers_of_the_game(table, level):
    """A Rare begins at level 3, an Epic at 6, a Legendary at 9: read side by side, their
    first numbers made them 1.2, 1.6 and 2.1 times as strong as a Common. What Supercell
    changed since the table was made is for test_balance_changes.py, and that it rounds
    otherwise by now for the test below."""
    raw, (cards, _), checked = read_cards(), scaled_tables(level), 0
    for name, row in table.items():
        for field in ("hp", "damage", "spell_damage"):
            amounts = row.get(f"{field}_per_level")
            if name in raw and amounts and getattr(raw[name], field) == amounts[0]:
                theirs = amounts[level - FIRST_LEVEL[row["rarity"]]]
                ours = getattr(cards[name], field)
                assert ours == pytest.approx(theirs, rel=0.005, abs=2), (name, field)
                checked += 1
    assert checked > 100


@pytest.mark.parametrize("name, field, at_11, at_14, at_16", [
    ("musketeer", "hp", 721, 955, 1153), ("hog_rider", "hp", 1697, 2247, 2711),
    ("electro_wizard", "damage", 117, 155, 188), ("bandit", "hp", 906, 1200, 1447),
    ("lava_hound", "hp", 3581, 4742, 5721), ("fireball", "spell_damage", 688, 911, 1100),
    ("log", "spell_damage", 268, 355, 429), ("archer_queen", "hp", 1000, 1325, 1599)])
def test_one_whole_number_gives_a_card_all_its_levels(name, field, at_11, at_14, at_16):
    """The numbers of December 2026 on deckai.app/wiki/cards. With the fraction that a
    card's own first level leaves at level 1, or with a ladder that begins there, some of
    them come out otherwise."""
    shown = [getattr(scaled_tables(level)[0][name], field) for level in (11, 14, 16)]
    assert shown == [at_11, at_14, at_16]


def test_at_level_1_all_amounts_are_whole(cards):
    """They come from those of level 11: 282 for the 721 of a Musketeer."""
    raw = read_cards()
    assert (cards["knight"].hp, cards["knight"].damage) == (690, 79)
    for name, by in (("musketeer", 2.12), ("golem", 1.6), ("miner", 1.21), ("monk", 1.0)):
        assert cards[name].hp == round(raw[name].hp * by / 2.56)
    assert cards["golem"].death_damage == round(raw["golem"].death_damage * 1.6 / 2.56)


def test_breakpoints_across_rarities(cards):
    """The Log takes 37% of a Barbarian and of a Musketeer. With each card at its own first
    level it would take 79% and 65%."""
    log = cards["log"].spell_damage
    assert log / cards["barbarians"].hp == pytest.approx(0.37, abs=0.01)
    assert log / cards["musketeer"].hp == pytest.approx(0.37, abs=0.01)
    assert cards["fireball"].spell_damage < cards["musketeer"].hp
    assert cards["zap"].spell_damage < cards["goblins"].hp < log


def test_a_skeleton_is_the_same_whichever_card_brings_it(cards):
    """The Skeleton Army is an Epic card, but its Skeletons are the Common ones."""
    army, skeleton = cards["skeleton_army"], cards["skeletons"]
    assert (army.hp, army.damage) == (skeleton.hp, skeleton.damage)


def test_an_unknown_rarity_is_refused(tmp_path):
    text = (CONFIG_DIR / "cards.yaml").read_text()
    (tmp_path / "cards.yaml").write_text(text.replace("rarity: epic\n", "rarity: epoch\n", 1))
    with pytest.raises(ValueError, match="epoch"):
        load_cards(tmp_path / "cards.yaml")


# ------------------------------------------------------------------ towers


@pytest.mark.parametrize("level, princess, king, damage", [
    (11, 3052, 4824, 109), (14, 4032, 6408, 144)])
def test_towers_have_the_health_of_the_game(level, princess, king, damage):
    """Towers grow more slowly than cards up to level 9, so those of level 1 are too strong
    beside cards of the levels that are played."""
    _, arena = scaled_tables(level)
    assert arena.princess.hp == pytest.approx(princess, rel=0.005)
    assert arena.king.hp == pytest.approx(king, rel=0.005)
    assert arena.princess.damage == pytest.approx(damage, rel=0.01)
    assert arena.king.damage == pytest.approx(damage, rel=0.01)


# ----------------------------------------------------------------- scaling


def test_scaling_is_proportional_so_hand_tuning_survives(cards):
    """Scaling multiplies what is there rather than substituting the game's
    number, so a deliberate config deviation is preserved instead of being
    silently reverted by a level change."""
    from dataclasses import replace

    tweaked = dict(cards)
    tweaked["knight"] = replace(cards["knight"], hp=1380.0)  # 2x the real value
    scaled = scale_cards(tweaked, CardLevels(default=11))
    assert scaled["knight"].hp == pytest.approx(1766 * 2, rel=0.001)


def test_only_level_dependent_fields_move(cards):
    scaled = scale_cards(cards, CardLevels(default=13))
    for name in ("knight", "musketeer", "hog_rider"):
        a, b = cards[name], scaled[name]
        assert b.hp > a.hp and b.damage > a.damage
        assert (b.hit_speed, b.range, b.sight_range, b.speed, b.count) == \
               (a.hit_speed, a.range, a.sight_range, a.speed, a.count)


def test_spell_damage_scales(cards):
    scaled = scale_cards(cards, CardLevels(default=11))
    assert scaled["fireball"].spell_damage == 688
    assert scaled["fireball"].spell_radius == cards["fireball"].spell_radius


def test_death_damage_scales_with_the_attack(cards):
    """Balloon's payload is damage it deals; leaving it at level 1 would make
    the card quietly weaker at every level above 1."""
    scaled = scale_cards(cards, CardLevels(default=11))
    assert scaled["balloon"].death_damage > cards["balloon"].death_damage


def test_an_ability_scales_where_it_is_an_amount(cards):
    """The dash of a Golden Knight is damage and the shield of a Giant health, the rage of
    an Archer Queen a factor."""
    scaled = scale_cards(cards, CardLevels(default=11))
    knight, queen = cards["golden_knight"], cards["archer_queen"]
    assert scaled["golden_knight"].ability_damage == int(knight.ability_damage * 2.56)
    assert scaled["hero_giant"].ability_damage > 2.5 * cards["hero_giant"].ability_damage
    assert scaled["archer_queen"].ability_damage == queen.ability_damage


def test_a_shield_scales_like_health(cards):
    scaled = scale_cards(cards, CardLevels(default=11))
    grown = {n: scaled["dark_prince"].__dict__[n] / cards["dark_prince"].__dict__[n]
             for n in ("hp", "shield")}
    assert grown["shield"] == pytest.approx(grown["hp"], rel=0.01) and grown["hp"] > 1.0


def test_towers_scale_on_their_own_level(arena):
    scaled = scale_arena(arena, CardLevels(default=1, tower=11))
    assert scaled.princess.hp == pytest.approx(3052, abs=0.5)
    assert scaled.princess.range == arena.princess.range


def test_tower_level_is_independent_of_card_level(arena):
    cards_only = scale_arena(arena, CardLevels(default=13, tower=1))
    assert cards_only.princess.hp == arena.princess.hp


# ------------------------------------------------------------- breakpoints


def test_uniform_levels_preserve_breakpoints(cards):
    """At a uniform level the same spells kill the same troops, whatever the level."""
    def kills(table):
        return {(s, t): table[s].spell_damage >= table[t].hp
                for s in ("fireball", "arrows", "zap", "rocket")
                for t in ("musketeer", "wizard", "minions", "skeletons", "barbarians")}

    base = kills(cards)
    for level in (7, 11, 14):
        assert kills(scale_cards(cards, CardLevels(default=level))) == base


def test_mixed_levels_do_move_breakpoints(cards):
    """...and the reason this feature exists: they do *not* survive a deck
    with uneven levels."""
    even = scale_cards(cards, CardLevels(default=11))
    uneven = scale_cards(cards, CardLevels(default=11, overrides={"musketeer": 14}))
    assert even["fireball"].spell_damage == uneven["fireball"].spell_damage
    assert uneven["musketeer"].hp > even["musketeer"].hp


# ------------------------------------------------------------- integration


def test_engine_uses_the_scaled_table_for_death_spawns(cards, arena):
    """A level-13 Lava Hound must not leave level-1 pups behind."""
    from src.simulator.engine import BattleEngine

    scaled = scale_cards(cards, CardLevels(default=13))
    deck = [scaled[n] for n in ("knight", "archers", "goblins", "giant",
                                "musketeer", "minions", "fireball", "cannon")]
    engine = BattleEngine(deck, list(deck), arena, cards=scaled)
    hound = spawn_unit(engine, scaled["lava_hound"], Side.TOP, 9.0, 20.0)
    hound.hp = 0.0
    engine.tick()
    pups = [u for u in engine.units if u.stats.name == "lava_pup"]
    assert pups
    assert pups[0].hp == scaled["lava_pup"].hp
    assert pups[0].hp > cards["lava_pup"].hp


def test_engine_defaults_to_the_unscaled_table(cards, arena):
    engine = make_engine(cards, arena)
    assert engine.cards["knight"].hp == load_cards()["knight"].hp


def test_env_threads_its_card_table_into_the_engine(cards, arena, decks):
    from src.simulator.env import CRBattleEnv

    scaled = scale_cards(cards, CardLevels(default=12))
    deck = [scaled[n] for n in decks["training_mirror"]]
    env = CRBattleEnv(scaled, scale_arena(arena, CardLevels(default=12, tower=12)),
                      deck, list(deck), seed=0)
    env.reset(seed=0)
    assert env.engine.cards["knight"].hp == scaled["knight"].hp
    assert env.engine.arena.princess.hp > arena.princess.hp


# ------------------------------------------------------------- provenance


def test_checkpoint_records_and_returns_levels(tmp_path):
    from src.agent.network import make_network
    from src.agent.selfplay import checkpoint_card_levels, save_checkpoint

    levels = CardLevels(default=11, tower=12, overrides={"hog_rider": 13})
    net = make_network(8, {"conv_channels": (4,), "cnn_out": 8, "fusion_mlp": 16})
    path = tmp_path / "policy.pt"
    save_checkpoint(net, [f"c{i}" for i in range(8)], path, card_levels=levels)
    assert checkpoint_card_levels(path) == levels


def test_checkpoints_predating_the_feature_read_as_level_one(tmp_path):
    from src.agent.network import make_network
    from src.agent.selfplay import checkpoint_card_levels, save_checkpoint

    net = make_network(8, {"conv_channels": (4,), "cnn_out": 8, "fusion_mlp": 16})
    path = tmp_path / "old.pt"
    save_checkpoint(net, [f"c{i}" for i in range(8)], path)
    assert checkpoint_card_levels(path).is_uniform_level_one


def test_describe_is_readable():
    assert "level 1" in describe(CardLevels())
    text = describe(CardLevels(default=11, tower=12, overrides={"hog_rider": 13}))
    assert "11" in text and "12" in text and "hog_rider=13" in text
