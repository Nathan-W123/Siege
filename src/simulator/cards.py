"""Card stat definitions loaded from configs/cards.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path

import yaml

from src.simulator.constants import DEFAULT_DEPLOY_TIME, CardType, TargetType

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

# Alternate deck/catalog names → canonical card key in cards.yaml.
CARD_ALIASES: dict[str, str] = {
    "the_log": "log",
}

# Fields that name another card's unit.
UNIT_FIELDS = ("spawn", "second_unit", "death_spawn", "ability_spawn")

# Fields that hold an amount of health or damage: they grow with a card's level.
HEALTH_FIELDS = ("hp", "shield", "heal_hit", "land_heal")
DAMAGE_FIELDS = ("damage", "spell_damage", "death_damage", "dash_damage", "land_damage",
                 "rider_damage", "reflect_damage", "reflect_tower_damage")

# The level at which the cards of a rarity begin. The files give every card with the
# numbers of its own first level; `load_cards` takes all of them down to level 1.
FIRST_LEVEL = {"common": 1, "rare": 3, "epic": 6, "legendary": 9, "champion": 11}
# Health and damage at level 1, 2, 3, ... as multiples of level 1. All cards follow this
# one ladder. Since its update of 31 March 2025 the game has one whole number for each of
# them, that of level 1 even if the card begins later; at any other level it is times this,
# without the fraction.
GROWTH = (1.0, 1.1, 1.21, 1.33, 1.46, 1.6, 1.76, 1.93, 2.12, 2.33, 2.56, 2.81, 3.09, 3.39, 3.72,
          4.09)


def _strike(stats: CardStats | TowerStats) -> float:
    """Seconds from the moment a target is in reach to the hit on it.

    Of the time from one hit to the next, `load_time` can be done ahead. A beam
    (Inferno Tower) loads for longer than that, and on its target.
    """
    load = stats.load_time
    if load is None:
        return 0.0
    return load if load > stats.hit_speed else stats.hit_speed - load


@dataclass(frozen=True)
class CardStats:
    name: str
    type: CardType
    cost: int
    # Whose first level the numbers in the file belong to: that of the unit itself,
    # which can be more common than its card (the Skeletons of a Skeleton Army).
    rarity: str = "common"
    # Troop / building fields (0 for spells)
    hp: float = 0.0
    damage: float = 0.0
    hit_speed: float = 1.0
    radius: float = 0.5           # of its body
    range: float = 0.5            # from the edge of its body to that of its target
    sight_range: float = 5.5      # the same
    speed: float = 0.0            # tiles/sec; buildings don't move
    targets: TargetType = TargetType.GROUND
    flying: bool = False
    count: int = 1                # units spawned per deploy (swarms)
    summon_radius: float = 0.0    # how far apart they stand (0 = as their size needs)
    summon_width: float = 0.0     # tiles from the first to the last if in a line
    splash_radius: float = 0.0    # 0 = single target; with a `lane`: half its width
    lifetime: float = 0.0         # seconds until its time, and its health, are up; 0 = no limit
    # Seconds after placement before this card can target, move, or attack.
    # ~1s covers most of the roster; siege buildings (mortar, x_bow) and a few
    # slow-winding troops take materially longer, which is a real tempo cost
    # the agent should have to plan around. Override per card in cards.yaml.
    deploy_time: float = DEFAULT_DEPLOY_TIME
    # The part of `hit_speed` that is done before there is a target in reach, on
    # the way or while the card is placed (`strike`, below). None = not
    # known. `loads_first`: Sparky, who is placed without it.
    load_time: float | None = None
    loads_first: bool = False
    # Some cards see far, but not straight on or to the side: the limit in tiles
    # up and down the board, and across it. 0 = no limit but `sight_range`.
    sight_ahead: float = 0.0
    sight_aside: float = 0.0
    # How a hit lands. Without these it is one blow at one target.
    #   tower_multiplier  the share of its damage that a crown tower takes: of a
    #                 spell, but also of the Miner's hits.
    #   targets_at_once  Electro Wizard: one attack is this many beams, for his target
    #                 and the nearest others in reach. With nobody else there,
    #                 all of them hit the one.
    #   splash_around_self  Valkyrie: the circle is around her, not around her target.
    #   lane          Bowler, Magic Archer: the shot flies this far from the thrower and
    #                 hurts all that it touches. It starts `lane_start` in front of him,
    #                 and there it reaches `lane_start_extra` farther to all sides.
    #   lane_return   Executioner: seconds until the axe is back. It hurts them once
    #                 more on its way, and he stands and waits for it.
    #   shots, fan    Hunter: this many shots in one attack, `fan` degrees apart. Each
    #                 of several ends at the first body that it meets.
    #   sparks        Firecracker: her rocket does nothing by itself. It bursts at her
    #                 target into this many sparks, `fan` degrees apart, and each
    #                 flies on down a `lane` of its own.
    #   recoil        Firecracker, Sparky: tiles that each shot throws the card back.
    #   min_range     Mortar: it does not see what stands nearer than this.
    tower_multiplier: float = 1.0
    targets_at_once: int = 1
    splash_around_self: bool = False
    lane: float = 0.0
    lane_start: float = 0.0
    lane_start_extra: float = 0.0
    lane_return: float = 0.0
    shots: int = 1
    fan: float = 0.0
    sparks: int = 0
    recoil: float = 0.0
    min_range: float = 0.0
    # What a card does to the enemies around where it is played, `land_delay` seconds
    # after that: long before it can act itself. It reaches whom the card may attack.
    # `land_push` is in tiles, like `push_back` below. `land_heal` is for the own troops
    # there instead.
    land_damage: float = 0.0
    land_radius: float = 0.0
    land_delay: float = 0.0
    land_stun: float = 0.0
    land_slow: float = 0.0
    land_push: float = 0.0
    land_heal: float = 0.0
    land_tower_multiplier: float = 1.0
    # Unit-specific mechanics (#36). Zero/empty disables each one, so cards
    # that don't have the mechanic need no entry in cards.yaml.
    #   charge_*      Prince/Battle Ram/Dark Prince/Ram Rider: move
    #                 `charge_distance` tiles unimpeded, then hit harder and move
    #                 faster until the charge is spent or broken. `charge_later`: the
    #                 share of that damage which the evolved Battle Ram does when it
    #                 has bounced off and comes again.
    #   hides_after   Royal Ghost, Tesla: nobody can aim at it any more when it has
    #                 had no target in reach for this many seconds, and at a troop
    #                 not from the moment it is played either. A building is
    #                 under the ground then, where only a spell that `reaches_hidden`
    #                 hits it, and needs `up_time` seconds before its strike begins.
    #   dash_*        Bandit: a target `dash_from` to `dash_to` tiles away is
    #                 reached at `dash_speed`, unhurt and over the river, and
    #                 takes `dash_damage`. Before that she stands for `dash_wait`
    #                 seconds, and is hurt like anybody.
    #   ramp_stages   Inferno Tower/Dragon, Mighty Miner: (seconds on one target,
    #                 times the first damage) for every later stage of the beam.
    #                 It starts again on retarget or stun.
    #   death_*       Lava Hound pups, Golem golemites, Balloon/Giant
    #                 Skeleton death damage. A building also leaves them
    #                 when its time is up (Tombstone, Goblin Cage). Both come
    #                 `death_delay` seconds later: a bomb lies there, a Skeleton
    #                 Barrel falls. A tower takes `death_tower_share` of the
    #                 damage, and a troop flies `death_push` tiles back.
    #   shield        Dark Prince, Guards and Royal Recruits: health in front
    #                 of their own. The hit that breaks it goes no further.
    #   deploy_anywhere  Miner/Goblin Drill tunnel past placement rules.
    #   dig_speed     Tiles per second they dig, from their king tower.
    #   jumps_river   Hog Rider, Royal Hogs, Ram Rider and both Princes need
    #                 no bridge, nor do Royal Ghost and Battle Healer, who hover.
    #   one_shot      Spirits, Wall Breakers, Battle Ram: gone with their
    #                 first hit.
    #   hit_stun      Ice Spirit: seconds that the units it hits stand still.
    #   slow_*        Ice Wizard, Poison, Snowball: the shares of walking and hitting
    #                 that their slow takes. `hit_slow`, `land_slow` and `death_slow`
    #                 are the seconds it lasts after a hit, a landing or an end.
    #   push_back     Fireball, Rocket, Snowball, The Log, Bowler: tiles that a hit
    #                 throws troops back. Not those that are `steady` (Giant,
    #                 P.E.K.K.A, Golem), but `push_all`, The Log, moves them too.
    #   death_spell   Lumberjack: the spell that is cast where he falls. A Rage that
    #                 he leaves stays for `death_rage` seconds, longer than the card's.
    charge_distance: float = 0.0
    charge_damage_multiplier: float = 2.0
    charge_later: float = 1.0
    charge_speed_multiplier: float = 2.0
    hides_after: float = 0.0
    up_time: float = 0.0
    dash_from: float = 0.0
    dash_to: float = 0.0
    dash_wait: float = 0.0
    dash_speed: float = 0.0
    dash_damage: float = 0.0
    ramp_stages: tuple[tuple[float, float], ...] = ()
    death_spawn: str = ""
    death_spawn_count: int = 0
    death_damage: float = 0.0
    death_damage_radius: float = 0.0
    death_tower_share: float = 1.0
    death_push: float = 0.0
    death_delay: float = 0.0
    shield: float = 0.0
    deploy_anywhere: bool = False
    dig_speed: float = 0.0
    jumps_river: bool = False
    one_shot: bool = False
    hit_stun: float = 0.0
    #   hook_*        Fisherman: a target `hook_min_range` to `hook_range` tiles away
    #                 gets his hook, for which he stands still for `hook_load`
    #                 seconds. It pulls a troop to him, and him to a building.
    #   rider_*       Ram Rider: on her ram she throws at troops of her own accord,
    #                 and who is hit walks slower for `rider_slow` seconds. Her times
    #                 are those of any attack (`hit_speed`, `load_time`).
    #   reflect_*     Electro Giant: a unit that hits him from less than
    #                 `reflect_radius` tiles away takes `reflect_damage`, a tower
    #                 `reflect_tower_damage`, and either is stunned for
    #                 `reflect_stun` seconds.
    #   heal_*        Battle Healer, Heal Spirit: each hit gives `heal_hit` health to
    #                 all other own troops within `heal_radius` tiles, of her or of
    #                 where the spirit lands.
    slow_walk: float = 0.0
    slow_hits: float = 0.0
    hit_slow: float = 0.0
    death_slow: float = 0.0
    hook_range: float = 0.0
    hook_min_range: float = 0.0
    hook_load: float = 0.0
    rider_damage: float = 0.0
    rider_range: float = 0.0
    rider_hit_speed: float = 0.0
    rider_load_time: float = 0.0
    rider_slow: float = 0.0
    reflect_damage: float = 0.0
    reflect_tower_damage: float = 0.0
    reflect_radius: float = 0.0
    reflect_stun: float = 0.0
    heal_hit: float = 0.0
    heal_radius: float = 0.0
    push_back: float = 0.0
    push_all: bool = False
    steady: bool = False
    death_spell: str = ""
    death_rage: float = 0.0
    # Cards that bring other units. Names are keys of cards.yaml.
    #   spawn         the unit. A troop or building lets `spawn_count` of them
    #                 out every `spawn_interval` seconds, for the first time
    #                 `spawn_first` seconds after it can act itself (Witch,
    #                 Tombstone). A spell brings them where it lands.
    #   spawn_radius  how far around it they appear. 0: in front of a building,
    #                 else on the spot.
    #   spawn_ready   seconds until what it brings can act.
    #   spawn_sight   Goblin Hut: a wave that is due waits inside until an enemy
    #                 troop is so near, in tiles as for `range`.
    #   spawn_once    Phoenix's egg: its first wave is all there is in it, and it
    #                 is gone with it.
    #   death_spawn_* the same two for what it leaves when it dies; None = as
    #                 for what it brings.
    #   spawn_elixir  Elixir Collector: elixir for its owner instead of units.
    #   death_elixir  elixir its end gives its owner; below 0 it goes to the
    #                 enemy (Elixir Golem).
    #   second_unit   Goblin Gang, Rascals, Goblinstein: what comes along with the
    #                 card's own units, and stands behind them.
    spawn: str = ""
    spawn_count: int = 1
    spawn_interval: float = 0.0
    spawn_first: float = 0.0
    spawn_radius: float = 0.0
    spawn_ready: float = 0.0
    spawn_sight: float = 0.0
    spawn_once: bool = False
    death_spawn_radius: float | None = None
    death_spawn_ready: float | None = None
    spawn_elixir: float = 0.0
    death_elixir: float = 0.0
    second_unit: str = ""
    second_count: int = 0
    # Spell fields
    spell_damage: float = 0.0
    spell_radius: float = 0.0     # a rolling spell: half the width of its lane
    #   own_ground   The Log, Barbarian Barrel, Royal Delivery: may only land
    #                where a troop may be placed.
    #   roll_range   The Log, Barbarian Barrel: tiles they roll forward from
    #                there. They hit what they meet in their lane, never flyers.
    #   flight_speed Fireball, Rocket, Arrows, Goblin Barrel: how fast it gets from
    #                the king tower to where it lands, measured like `speed`.
    own_ground: bool = False
    roll_range: float = 0.0
    flight_speed: float = 0.0
    spell_delay: float = 0.0
    stun_duration: float = 0.0    # zap/lightning: brief stun that resets wind-ups
    #   spell_damage       of every single hit: a wave of Arrows, a second of
    #                      Poison (spell_effects.PERSISTENT_TICKS).
    #   building_multiplier  Earthquake: its damage to buildings, as
    #                      tower_multiplier is to towers.
    #   ground_only        Earthquake: does nothing to flyers.
    #   reaches_hidden     Earthquake, Freeze, Rage: also hits a Tesla that is down.
    #   crowd_stages       Void: (so many hit at once, the share of its damage that each
    #                      of them takes from there on, tower_multiplier from there on).
    building_multiplier: float = 1.0
    ground_only: bool = False
    reaches_hidden: bool = False
    crowd_stages: tuple[tuple[int, float, float], ...] = ()
    # Not a card, only what others leave behind (Golemite): in nobody's deck.
    no_card: bool = False
    # Hero / evolution metadata
    is_hero: bool = False
    is_evolution: bool = False
    evolution_of: str = ""
    ability: str = ""             # dash | spawn | damage_buff | shield | taunt | split_on_death
    ability_charge: float = 0.0   # seconds on arena to reach full charge
    ability_uses: int = 1         # how often in all: once since August 2026
    ability_damage: float = 0.0 # burst damage (dash) or multiplier (buff)
    ability_radius: float = 0.0
    ability_duration: float = 0.0
    ability_spawn: str = ""       # base card name for spawn ability
    ability_spawn_count: int = 0

    # Worked out from `hit_speed` and `load_time` (`_strike`), not a number of cards.yaml.
    strike: float = field(init=False, repr=False, compare=False, default=0.0)

    @cached_property
    def rider_strike(self) -> float:
        """Seconds from the moment that a rider sees somebody to her throw."""
        return self.rider_hit_speed - self.rider_load_time

    @cached_property
    def between_hits(self) -> bool:
        """Whether a beam, a rider or a hook needs a look at this card in every tick."""
        return bool(self.ramp_stages or self.rider_damage or self.hook_range)

    def __post_init__(self) -> None:
        object.__setattr__(self, "strike", _strike(self))
        if self.cost < 1:
            raise ValueError(f"{self.name}: cost must be >= 1")
        if self.rarity not in FIRST_LEVEL:
            raise ValueError(f"{self.name}: rarity {self.rarity!r} is none of "
                             f"{', '.join(FIRST_LEVEL)}")
        if self.is_hero and (not self.ability or self.ability_charge <= 0):
            raise ValueError(f"{self.name}: hero needs ability and ability_charge")
        if self.type == CardType.SPELL:
            if self.spell_radius <= 0 or (self.spell_damage <= 0 and not self.spawn):
                raise ValueError(f"{self.name}: spell needs spell_radius, and "
                                 "spell_damage or a unit to spawn")
        else:
            if self.hp <= 0 or self.damage <= 0:
                raise ValueError(f"{self.name}: troop/building needs hp and damage")
            if self.type == CardType.BUILDING and self.lifetime <= 0:
                raise ValueError(f"{self.name}: building needs lifetime")
            if self.sight_range < self.range:
                raise ValueError(f"{self.name}: sight_range must cover attack range")


def scaled(card: CardStats, by: float, nearest: bool = False) -> CardStats:
    """`card` with all its health and damage times `by`."""
    amounts = HEALTH_FIELDS + DAMAGE_FIELDS
    if card.ability in ("dash", "shield"):      # for the other abilities it is a factor
        amounts += ("ability_damage",)
    return replace(card, **{
        f: times(getattr(card, f), by, nearest) for f in amounts if getattr(card, f)})


def at_level(card: CardStats, level: int) -> CardStats:
    """`card`, as `load_cards` has it, at `level`."""
    return scaled(card, GROWTH[level - 1])


def times(amount: float, by: float, nearest: bool = False) -> float:
    """A whole number: without the fraction, or the `nearest`, which is 1 at least. The
    millionth is for products like 1.1 * 50 that come out a hair too small."""
    if nearest:
        return max(1.0, float(int(amount * by + 0.5)))
    return float(int(amount * by + 1e-6))


def _parse_card(name: str, spec: dict, cards: dict[str, CardStats]) -> CardStats:
    spec = dict(spec)
    if "type" in spec:
        spec["type"] = CardType(spec["type"])
    if "targets" in spec:
        spec["targets"] = TargetType(spec["targets"])
    for stages in ("ramp_stages", "crowd_stages"):
        if stages in spec:
            spec[stages] = tuple(tuple(stage) for stage in spec[stages])
    # A hero troop is a card with an ability: what it does not say is as on that card.
    base = spec.pop("base", None)
    return replace(cards[base], name=name, **spec) if base else CardStats(name=name, **spec)


def _load_yaml_cards(path: Path, cards: dict[str, CardStats]) -> dict[str, CardStats]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    return {name: _parse_card(name, spec, cards) for name, spec in raw.items()}


def read_cards(base_path: Path = CONFIG_DIR / "cards.yaml") -> dict[str, CardStats]:
    """All cards as the files have them: each with the numbers of its own first level."""
    cards = _load_yaml_cards(base_path, {})
    cards.update(_load_yaml_cards(CONFIG_DIR / "heroes.yaml", cards))

    evo_path = CONFIG_DIR / "evolutions.yaml"
    if evo_path.exists():
        overrides = yaml.safe_load(evo_path.read_text()) or {}
        for base_name, delta in overrides.items():
            if base_name not in cards:
                continue
            base = cards[base_name]
            evo_name = f"{base_name}_evo"
            cards[evo_name] = replace(
                base,
                name=evo_name,
                is_evolution=True,
                evolution_of=base_name,
                **(delta or {}),
            )

    for alias, canonical in CARD_ALIASES.items():
        if canonical in cards and alias not in cards:
            cards[alias] = replace(cards[canonical], name=alias)

    # A misspelt name would only mean that the card quietly brings nothing.
    for card in cards.values():
        for field in UNIT_FIELDS:
            unit = getattr(card, field)
            if unit and (unit not in cards or not cards[unit].hp):
                raise ValueError(f"{card.name}: {field} is {unit!r}, which is not a unit")
        if card.death_spell and card.death_spell not in cards:
            raise ValueError(f"{card.name}: there is no death_spell {card.death_spell!r}")

    return cards


@lru_cache(maxsize=8)
def _load_cards_cached(base_path: Path) -> dict[str, CardStats]:
    """Parse-once backing store for `load_cards`.

    `BattleEngine.__init__` calls `load_cards()`, so this ran on every engine
    construction — i.e. every episode reset, times every parallel env. Parsing
    ~1500 lines of YAML per reset was a large share of training wall-clock for
    data that never changes within a run.
    """
    # By way of level 11: from there the numbers of level 1 were made.
    return {name: scaled(card, GROWTH[11 - FIRST_LEVEL[card.rarity]] / GROWTH[10], nearest=True)
            for name, card in read_cards(base_path).items()}


def load_cards(path: Path | None = None) -> dict[str, CardStats]:
    """Load base cards, heroes, and build evolution variants, all at one level: a Common
    has its first numbers, and what starts at a higher level is scaled down to it.

    Returns a fresh dict each call (CardStats itself is frozen, so the values
    are safe to share) — callers that mutate the mapping must not corrupt the
    cache behind it.
    """
    return dict(_load_cards_cached(path or CONFIG_DIR / "cards.yaml"))


def load_decks(path: Path | None = None) -> dict[str, list[str]]:
    path = path or CONFIG_DIR / "decks.yaml"
    raw = yaml.safe_load(path.read_text())
    raw.pop("pools", None)
    decks = {name: list(cards) for name, cards in raw.items()}
    decks.update(load_ladder_decks())
    return decks


def load_ladder_decks(path: Path | None = None) -> dict[str, list[str]]:
    """Load curated top-ladder decks from configs/ladder_decks.yaml."""
    path = path or CONFIG_DIR / "ladder_decks.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    return {spec["name"]: list(spec["cards"]) for spec in raw.get("decks", [])}


def ladder_deck_names(path: Path | None = None) -> list[str]:
    return list(load_ladder_decks(path).keys())


@dataclass(frozen=True)
class TowerStats:
    hp: float
    damage: float
    hit_speed: float
    range: float
    radius: float = 1.0
    load_time: float | None = None  # as in CardStats
    strike: float = field(init=False, repr=False, compare=False, default=0.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "strike", _strike(self))


@dataclass(frozen=True)
class ArenaConfig:
    width: float
    height: float
    river_y_min: float
    river_y_max: float
    bridge_xs: tuple[float, ...]
    bridge_half_width: float
    princess: TowerStats
    king: TowerStats
    princess_left_pos: tuple[float, float]
    princess_right_pos: tuple[float, float]
    king_pos: tuple[float, float]
    walking_speed: float
    elixir_start: float
    elixir_max: float
    elixir_regen_interval: float
    double_time: float
    triple_overtime: float
    dt: float
    regulation: float
    overtime: float
    tiebreaker: str


@lru_cache(maxsize=8)
def load_arena(path: Path | None = None) -> ArenaConfig:
    """Cached: ArenaConfig is frozen, and this is re-read per engine build."""
    path = path or CONFIG_DIR / "arena.yaml"
    raw = yaml.safe_load(path.read_text())
    a, t, e, c = raw["arena"], raw["towers"], raw["elixir"], raw["clock"]
    return ArenaConfig(
        width=float(a["width"]),
        height=float(a["height"]),
        river_y_min=float(a["river_y_min"]),
        river_y_max=float(a["river_y_max"]),
        bridge_xs=tuple(float(x) for x in a["bridge_xs"]),
        bridge_half_width=float(a["bridge_half_width"]),
        princess=TowerStats(**{k: float(v) for k, v in t["princess"].items()}),
        king=TowerStats(**{k: float(v) for k, v in t["king"].items()}),
        princess_left_pos=tuple(t["positions"]["princess_left"]),
        princess_right_pos=tuple(t["positions"]["princess_right"]),
        king_pos=tuple(t["positions"]["king"]),
        walking_speed=float(raw["walking"]["tiles_per_second"]),
        elixir_start=float(e["start"]),
        elixir_max=float(e["max"]),
        elixir_regen_interval=float(e["regen_interval"]),
        double_time=float(e["double_time"]),
        triple_overtime=float(e["triple_overtime"]),
        dt=float(c["dt"]),
        regulation=float(c["regulation"]),
        overtime=float(c["overtime"]),
        tiebreaker=str(c["tiebreaker"]),
    )
