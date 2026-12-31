"""What the class names in the public match footage mean to this project."""
from __future__ import annotations

# Spells, projectiles and effects: visible on the arena, but not something with
# a position and health that the policy tracks.
EFFECTS = frozenset("""
arrows axe barbarian-barrel barbarian-barrel-hero bomb bowl clone dirt
earthquake fireball freeze giant-snowball giant-snowball-evolution goblin-ball
goblin-barrel goblin-barrel-evolution goblin-curse graveyard lightning
party-rocket poison rage rocket royal-delivery skeleton-king-skill
tesla-evolution-shock the-log tornado vines void zap zap-evolution
""".split())

# Interface pictures and towers, which are read separately, and "drop": the
# footage's own word for a box with nothing useful in it.
NOT_UNITS = frozenset("""
bar bar-level clock dagger-duchess-tower dagger-duchess-tower-bar drop elixir
emote evolution-symbol ice-spirit-evolution-symbol king-tower king-tower-bar
mirror queen-tower cannoneer-tower royal-chef selected skeleton-king-bar text
tower-bar background
""".split())

BUILDINGS = frozenset("""
barbarian-hut barbarian-launcher bomb-tower cannon cannon-evolution
elixir-collector goblin-cage goblin-cage-evolution goblin-drill
goblin-drill-evolution goblin-hut inferno-tower mortar mortar-evolution
party-hut rocket-silo tesla tesla-evolution tombstone tombstone-hero x-bow
""".split())

# Units the footage names one by one and the project names by the card.
_CARD_OF_ONE = {
    "archer": "archers", "barbarian": "barbarians", "bat": "bats",
    "elite-barbarian": "elite_barbarians", "elixir-golem-big": "elixir_golem",
    "elixir-golem-mid": "elixir_golemite", "elixir-golem-small": "elixir_blob",
    "fire-spirit": "fire_spirits",
    "goblin": "goblins", "guard": "guards", "minion": "minions",
    "phoenix-big": "phoenix", "phoenix-small": "phoenix_hatched",
    "rascal-boy": "rascals", "rascal-girl": "rascal_girl", "royal-hog": "royal_hogs",
    "royal-recruit": "royal_recruits", "skeleton": "skeletons",
    "skeleton-dragon": "skeleton_dragons", "spear-goblin": "spear_goblins",
    "wall-breaker": "wall_breakers", "zappy": "zappies",
}

# Units the simulator does not have. Each counts as the card that moves and
# attacks most like it and has about its health: the policy sees which card a unit
# is, and `look_ahead` lets it fight on like that card.
_STAND_IN = {
    "baby-goblin": "goblins", "barbarian-launcher": "barbarian_hut",
    "berserker": "bandit", "electro-spirit": "ice_spirit",
    "goblin-demolisher": "executioner", "hog": "royal_hogs",
    "minion-giant": "balloon", "party-hut": "goblin_hut",
    "raging-prince": "prince", "rocket-silo": "bomb_tower",
    "royal-guardian": "knight", "rune-giant": "goblin_giant",
    "spirit-empress": "baby_dragon",
}


def is_unit(name: str) -> bool:
    return (name not in EFFECTS and name not in NOT_UNITS
            and not name.startswith("padding"))


def card_for_class(name: str, cards) -> str | None:
    """The project's card for a footage class; None when it is not a unit.

    `cards` is the loaded card table. Evolutions and heroes use their own entry
    when the table has one and the plain card otherwise. "" means the class is
    a unit this project knows nothing about.
    """
    if not is_unit(name):
        return None
    base, form = name, ""
    for ending in ("-evolution", "-hero"):
        if name.endswith(ending):
            base, form = name[:-len(ending)], ending
    if base in _STAND_IN:
        return _STAND_IN[base] if _STAND_IN[base] in cards else ""
    card = _CARD_OF_ONE.get(base, base.replace("-", "_"))
    choices = {"-evolution": [f"{card}_evo"], "-hero": [f"hero_{card}"]}.get(form, [])
    for choice in (*choices, card):
        if choice in cards and cards[choice].hp:
            return choice
    return ""
