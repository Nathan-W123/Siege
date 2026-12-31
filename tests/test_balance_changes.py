"""`configs/balance_changes.yaml`: what Supercell changed since the public card table.

The table is years older than the game. These tests hold that every change is in the
simulator, that it began where the table stands, and that it comes out at level 11 as
Supercell writes it.
"""
from __future__ import annotations

import json
from dataclasses import fields

import pytest

from scripts.sync_card_stats import EFFECT_SPELLS, FIELD_EXCLUSIONS, REFERENCE, balance_changes
from src.simulator import mechanics, spell_effects
from src.simulator.cards import CardStats, at_level, load_cards, read_cards

CHANGES = balance_changes()
ENTRIES = [(card, field, change) for card, changed in CHANGES["cards"].items()
           for field, change in changed.items()]
HITS = spell_effects.PERSISTENT_TICKS
RULES = {
    "rage_duration": spell_effects.RAGE_DURATION,
    "rage_lingers": spell_effects.RAGE_LINGERS,
    "rage_pace": mechanics.RAGE_PACE,
    "freeze_duration": spell_effects.FREEZE_DURATION,
    "tornado_hits": len(HITS["tornado"].hits),
    "graveyard_skeletons": HITS["graveyard"].count,
}


def _as_loaded(value):
    """A number of the file as `CardStats` holds it."""
    return tuple(tuple(v) for v in value) if isinstance(value, list) else value


def test_every_change_is_what_the_simulator_loads():
    cards = read_cards()
    # What a card lost is gone from the file, so it has what a card without it has.
    without = {f.name: f.default for f in fields(CardStats)}
    wrong = {f"{card}.{field}": (getattr(cards[card], field, None), change["today"])
             for card, field, change in ENTRIES
             if getattr(cards[card], field, None)
             != (without.get(field) if change["today"] is None else _as_loaded(change["today"]))}
    assert not wrong, "loaded, today"
    assert {name: change["today"] for name, change in CHANGES["rules"].items()} == RULES


def test_every_change_begins_with_the_number_of_the_table():
    """If the table is renewed, what it has learnt by itself has to go from the file."""
    table = json.loads(REFERENCE.read_text(encoding="utf-8"))["cards"]
    known = [(card, field, change) for card, field, change in ENTRIES
             if field in table.get(card, {}) and "table" in change and card not in EFFECT_SPELLS
             and field not in FIELD_EXCLUSIONS.get(card, ())]
    wrong = {f"{card}.{field}": (table[card][field], change["table"])
             for card, field, change in known if table[card][field] != change["table"]}
    assert not wrong, "in the table, in the file"
    assert len(known) > 100


@pytest.mark.parametrize("level", [1, 11])
def test_it_comes_out_as_supercell_writes_it(level):
    cards = {name: at_level(card, level) for name, card in load_cards().items()}
    written = {(card, field): change[f"level_{level}"] for card, field, change in ENTRIES
               if f"level_{level}" in change}
    assert len(written) > (80 if level == 11 else 1)
    assert {key: getattr(cards[key[0]], key[1]) for key in written} == written


def test_every_change_says_where_it_is_from():
    months = {m for _, _, change in ENTRIES for m in change["changed"]}
    months |= {m for change in CHANGES["rules"].values() for m in change["changed"]}
    assert months and months <= set(CHANGES["pages"])
