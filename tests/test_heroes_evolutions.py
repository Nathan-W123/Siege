from dataclasses import replace

import pytest

from scripts.sync_card_stats import balance_changes, load_reference
from src.decks.catalog import DeckCatalog
from src.simulator.cards import load_cards
from src.simulator.constants import Side
from src.simulator.heroes import trigger_ability
from tests.conftest import make_engine, scaled_tables, spawn_unit


def test_load_cards_includes_heroes_and_evolutions():
    cards = load_cards()
    assert "golden_knight" in cards
    assert cards["golden_knight"].is_hero
    assert "knight_evo" in cards
    assert cards["knight_evo"].is_evolution
    assert cards["knight_evo"].evolution_of == "knight"
    assert cards["goblin_barrel_evo"].spawn_count == cards["goblin_barrel"].spawn_count + 1


@pytest.mark.parametrize("name", ["golden_knight", "skeleton_king", "archer_queen",
                                  "mighty_miner", "monk"])
def test_champions_have_the_numbers_of_the_table(name):
    """They begin at level 11, so that is the level at which the table has them. Since the
    game has whole numbers of level 1, 1800 health came out as 1799."""
    table = load_reference()["cards"][name]
    champion = scaled_tables(level=11)[0][name]
    for field in ("hp", "damage", "hit_speed", "range", "sight_range", "speed", "splash_radius"):
        off = 2 if field in ("hp", "damage") else 1e-9
        assert getattr(champion, field) == pytest.approx(table[field], abs=off), field
    assert champion.deploy_time == 1.0


def test_dash_and_bomb_have_the_damage_of_the_table():
    """Two more of its numbers that the reference does not hold: the Golden Knight's
    `dash_damage` and the `MightyMinerBomb`, whose 334 are 332 by now."""
    champions = scaled_tables(level=11)[0]
    miner = champions["mighty_miner"]
    assert champions["golden_knight"].ability_damage == 368
    assert (miner.ability_damage, miner.ability_radius) == (332, 3.0)


def test_a_hero_troop_is_its_card_with_an_ability(cards):
    heroes = [c for n, c in cards.items() if n.startswith("hero_")]
    assert len(heroes) == 12
    for hero in heroes:
        card = cards[hero.name.removeprefix("hero_")]
        ability = {f: getattr(hero, f) for f in vars(hero) if f.startswith("ability")}
        assert hero == replace(card, name=hero.name, is_hero=True, **ability)


def test_an_evolution_has_the_numbers_of_its_card(cards):
    """They were not renewed with the cards: an evolved Royal Giant had 1.7 times the health
    of a Royal Giant, evolved Wall Breakers less than Wall Breakers. What Knight, Barbarians
    and Mortar really had on top of their card at first is gone from the game. What is
    different today stands in configs/balance_changes.yaml."""
    own = {(name, field) for name, fields in balance_changes()["cards"].items()
           for field in fields if name.endswith("_evo")}
    evolutions = [c for c in cards.values() if c.is_evolution]
    assert len(evolutions) == 40
    for evo in evolutions:
        card = cards[evo.evolution_of]
        for field in ("hp", "damage", "spell_damage", "hit_speed", "range", "speed", "count",
                      "splash_radius"):
            same = getattr(evo, field) == getattr(card, field)
            assert same == ((evo.name, field) not in own), (evo.name, field)


@pytest.mark.parametrize("special, fits", [
    (["knight_evo"], True),
    (["golden_knight"], True),
    (["knight_evo", "golden_knight"], True),
    (["knight_evo", "mortar_evo"], True),
    (["golden_knight", "hero_wizard"], True),
    (["knight_evo", "mortar_evo", "golden_knight"], True),
    (["knight_evo", "golden_knight", "skeleton_king"], True),
    (["knight_evo", "mortar_evo", "tesla_evo"], False),
    (["golden_knight", "skeleton_king", "hero_wizard"], False),
    (["knight_evo", "mortar_evo", "golden_knight", "skeleton_king"], False),
])
def test_a_deck_has_one_slot_for_an_evolution_one_for_a_hero_and_one_for_either(cards, special, fits):
    """The game's deck slots since March 2026: Evo, Hero and Wild."""
    cat = DeckCatalog(cards=cards)
    plain = ["archers", "goblins", "giant", "musketeer", "minions", "fireball", "cannon"]
    deck = special + plain[:8 - len(special)]
    if fits:
        assert [c.name for c in cat.validate_names(deck)] == deck
    else:
        with pytest.raises(ValueError, match="one more of either"):
            cat.validate_names(deck)


def test_deck_validation_no_base_and_evo(cards):
    cat = DeckCatalog(cards=cards)
    with pytest.raises(ValueError, match="cannot include both"):
        cat.validate_names(
            ["knight", "knight_evo", "archers", "goblins", "giant",
             "musketeer", "fireball", "cannon"]
        )


def test_named_decks_with_heroes_resolve(cards):
    cat = DeckCatalog(cards=cards)
    for deck_name in ("rusher", "control", "siege", "beatdown"):
        deck = cat.resolve(deck_name)
        assert len(deck) == 8
        assert sum(1 for c in deck if c.is_hero) == 1
        assert sum(1 for c in deck if c.is_evolution) == 1


def test_hero_ability_dash_deals_damage(cards, arena):
    engine = make_engine(cards, arena)
    gk = cards["golden_knight"]
    hero = spawn_unit(engine, gk, Side.BOTTOM, 9.0, 10.0)
    enemy = spawn_unit(engine, cards["knight"], Side.TOP, 9.0, 12.0)
    hp_before = enemy.hp
    trigger_ability(hero, engine, events := [])
    assert any(e["type"] == "hero_ability" for e in events)
    assert enemy.hp < hp_before or hero.x != 10.0


def test_a_dash_does_all_its_damage_to_a_tower(cards, arena):
    """Neither the card table nor a page takes anything off."""
    engine = make_engine(cards, arena)
    tower = next(t for t in engine.towers if t.side == Side.TOP and t.kind == "princess_left")
    knight = spawn_unit(engine, cards["golden_knight"], Side.BOTTOM, tower.x, tower.y - 4.0)
    trigger_ability(knight, engine, [])
    assert tower.stats.hp - tower.hp == cards["golden_knight"].ability_damage


@pytest.mark.parametrize("name, uses", [("golden_knight", 1), ("hero_giant", 1),
                                        ("boss_bandit", 2)])
def test_how_often_an_ability_can_be_used(cards, arena, name, uses):
    """Once since August 2026, all but Boss Bandit's."""
    engine = make_engine(cards, arena)
    engine.towers = [t for t in engine.towers if t.is_king]
    card = replace(cards[name], speed=0.0, damage=1.0)      # so that the match goes on
    spawn_unit(engine, card, Side.BOTTOM, 9.0, 8.0, hp=100_000.0)
    used = 0
    for _ in range(round(3.5 * card.ability_charge / arena.dt)):
        used += sum(e["type"] == "hero_ability" for e in engine.tick())
    assert used == uses


def test_hero_spawn_ability(cards, arena):
    engine = make_engine(cards, arena)
    sk = cards["skeleton_king"]
    hero = spawn_unit(engine, sk, Side.BOTTOM, 9.0, 10.0)
    before = len(engine.units)
    trigger_ability(hero, engine, events := [])
    assert len(engine.units) > before
    assert any(e["type"] == "hero_ability" for e in events)


def test_hero_damage_buff(cards, arena):
    engine = make_engine(cards, arena)
    aq = cards["archer_queen"]
    hero = spawn_unit(engine, aq, Side.BOTTOM, 9.0, 10.0)
    trigger_ability(hero, engine, [])
    assert hero.damage_multiplier > 1.0
    assert hero.buff_until > engine.time


def test_hero_charges_in_tick(cards, arena):
    engine = make_engine(cards, arena)
    gk = cards["golden_knight"]
    hero = spawn_unit(engine, gk, Side.BOTTOM, 9.0, 10.0, hp=100_000.0)   # outlives the towers
    charge_time = gk.ability_charge
    ticks = int(charge_time / arena.dt) + 1
    events = []
    for _ in range(ticks):
        events.extend(engine.tick())
    assert any(e["type"] == "hero_ability" for e in events)


def test_deploy_evolution_uses_evo_stats(cards, arena):
    engine = make_engine(
        cards,
        arena,
        deck=[cards["battle_ram_evo"]] * 8,
    )
    player = engine.players[Side.BOTTOM]
    player.elixir = 10.0
    slot = next(i for i, c in enumerate(player.hand) if c.name == "battle_ram_evo")
    engine.play_card(Side.BOTTOM, slot, 9.0, 8.0)
    unit = next(u for u in engine.units if u.stats.name == "battle_ram_evo")
    assert cards["battle_ram"].one_shot and not unit.stats.one_shot
