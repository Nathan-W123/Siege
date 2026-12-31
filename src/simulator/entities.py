"""Runtime entities: units (troops + buildings), towers, pending spells."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

from src.simulator.cards import CardStats, TowerStats
from src.simulator.constants import CardType, Side, TargetType

ROLL_DEPTH = 0.6    # half of what The Log covers from front to back


@dataclass
class Hook:
    """A Fisherman's hook, from the moment at which he takes aim."""
    target_id: int
    left: float                   # seconds until he throws it; below 0: since he did
    caught: bool = False          # it has hold of its target


@dataclass(slots=True)      # of more than 29 attributes Python makes a slower dictionary
class Unit:
    id: int
    stats: CardStats
    side: Side
    x: float
    y: float
    hp: float
    cooldown: float               # seconds until next attack allowed
    elixir_value: float           # what a card of these costs for each of them
    elixir_paid: float = 0.0      # what its owner paid for it: 0 if it came along
    target_id: int | None = None
    way_left: float = 0.0         # tiles until its target is in reach
    expires_at: float = 0.0       # sim time at which its time is up; 0 = never
    radius: float = field(init=False)   # of its body
    max_hp: float = field(init=False)   # nobody heals it beyond this
    ability_charge: float = 0.0   # 0–1 progress toward next hero ability
    ability_used: int = 0         # how often it has used it
    damage_multiplier: float = 1.0
    buff_until: float = 0.0       # sim time when the damage buff expires
    shield_hp: float = 0.0        # health in front of its own: the card's shield, or an ability's
    shield_until: float = 0.0     # sim time when shield expires
    frozen_until: float = 0.0     # sim time when a freeze/stun effect expires
    slow_walk: float = 0.0        # share of its walking speed that a slow takes
    slow_hits: float = 0.0        # the same for how fast it hits
    slowed_until: float = 0.0     # sim time when the slow ends
    raged_until: float = 0.0      # sim time when a Rage lets go of it
    deployed_at: float = 0.0      # sim time this unit was spawned
    # Charge/ramp state (#36). Both are "wind-ups" that a stun resets, which
    # is the mechanic behind zapping a Sparky or an Inferno Tower.
    charge_progress: float = 0.0  # tiles moved unimpeded toward a target
    charged: bool = False         # charge complete; next hit is the charged one
    charges_spent: int = 0        # how many of them have hit
    dash_target_id: int | None = None  # whom it dashes to
    dash_aim_id: int | None = None     # whom it will dash to ...
    dash_wait: float = 0.0             # ... after so many seconds
    ramp_time: float = 0.0        # seconds locked onto `ramp_target_id`
    ramp_target_id: int | None = None
    rooted_until: float = 0.0     # sim time until which its own attack keeps it in place
    hook: Hook | None = None      # Fisherman
    rider_cooldown: float = 0.0   # Ram Rider
    next_wave: float | None = None  # spawners: seconds to the next wave; None = not begun
    hides_at: float = 0.0         # Royal Ghost, Tesla: sim time after which it is hidden
    hidden: bool = False          # nobody can aim at it; whether splash hurts it: `underground`

    def __post_init__(self) -> None:
        self.radius = self.stats.radius
        self.max_hp = self.stats.hp

    @property
    def is_building(self) -> bool:
        return self.stats.type == CardType.BUILDING

    @property
    def underground(self) -> bool:
        """A Tesla that is down: splash and most spells pass it by. A hidden Royal Ghost
        they hurt like anybody else."""
        return self.hidden and self.is_building

    @property
    def is_hero(self) -> bool:
        return self.stats.is_hero

    @property
    def flying(self) -> bool:
        return self.stats.flying

    @property
    def dashing(self) -> bool:
        """On its way to the target it dashes to. Nothing hurts, stops or moves it meanwhile."""
        return self.dash_target_id is not None and self.dash_target_id == self.target_id

    @property
    def crosses_river(self) -> bool:
        """Whether it needs no bridge."""
        return (self.stats.flying or self.stats.jumps_river
                or (self.dash_target_id is not None and self.dashing))

    def can_target(self, flying: bool, is_structure: bool) -> bool:
        t = self.stats.targets
        if t == TargetType.BUILDINGS_ONLY:
            return is_structure
        if flying:
            return t in (TargetType.AIR, TargetType.BOTH)
        return t in (TargetType.GROUND, TargetType.BOTH)


@dataclass
class Tower:
    id: int
    kind: str                     # 'princess_left' | 'princess_right' | 'king'
    side: Side
    x: float
    y: float
    hp: float
    stats: TowerStats
    cooldown: float = 0.0
    target_id: int | None = None
    activated: bool = False       # king starts False until triggered; always set explicitly at construction
    frozen_until: float = 0.0     # stuns, freezes, slows and Rage work on towers as on units
    slow_walk: float = 0.0
    slow_hits: float = 0.0
    slowed_until: float = 0.0
    raged_until: float = 0.0
    radius: float = field(init=False)
    flying: ClassVar[bool] = False
    hidden: ClassVar[bool] = False
    underground: ClassVar[bool] = False
    dashing: ClassVar[bool] = False

    def __post_init__(self) -> None:
        self.radius = self.stats.radius

    @property
    def is_king(self) -> bool:
        return self.kind == "king"


@dataclass
class Blow:
    """A hit that falls later than what causes it: a Mega Knight is still in the air,
    and an Executioner's axe still has to come back."""
    at: float                     # sim time
    unit: Unit                    # whose hit it is
    x: float                      # where it falls, or from where it was thrown
    y: float
    way: tuple[float, float] | None = None   # the lane's direction; None = a landing
    damage: float = 0.0           # of the axe
    heals: float = 0.0            # no blow, but so much health for its own side


@dataclass
class PendingSpell:
    side: Side                    # caster
    x: float
    y: float
    radius: float
    damage: float
    tower_multiplier: float
    resolve_at: float             # sim time
    card_name: str
    ticks_left: int = 0           # remaining applications (0 = one-shot spell)
    zone_until: float = 0.0       # rage: sim time the buff zone ends (0 = unset)
    roll_range: float = 0.0       # tiles it still rolls forward (0 = hits a circle)
    building_multiplier: float = 1.0
    ground_only: bool = False
    reaches_hidden: bool = False  # also hits a Tesla that is down
    struck: tuple[int, ...] = ()  # ids of those that it will not hit again, or that Vines hold
    crowd_stages: tuple[tuple[int, float, float], ...] = ()     # as in CardStats
    crowd: int = 1                # how many it hits at once
    digs: CardStats | None = None  # no spell, but this card on its way underground
    left_by: CardStats | None = None  # no spell, but what this unit left when it fell

    def damage_to(self, body: "Unit | Tower") -> float:
        """What one hit of it does to `body`."""
        damage, of_tower = self.damage, self.tower_multiplier
        for least, share, tower_share in self.crowd_stages:
            if self.crowd >= least:
                damage, of_tower = self.damage * share, tower_share
        if isinstance(body, Tower):
            return damage * of_tower
        return damage * self.building_multiplier if body.is_building else damage

    def hits(self, body: "Unit | Tower", stretch: float | None = None) -> bool:
        """Whether `body` stands in what the spell covers. For one that rolls that is
        all the way before it, or only the next `stretch` tiles."""
        reach = self.radius + body.radius
        dx, dy = body.x - self.x, body.y - self.y
        if (self.ground_only and body.flying) or (body.underground and not self.reaches_hidden):
            return False
        if self.roll_range <= 0:
            return math.hypot(dx, dy) <= reach
        ahead = dy if self.side == Side.BOTTOM else -dy
        depth = ROLL_DEPTH + body.radius
        way = self.roll_range if stretch is None else stretch
        return not body.flying and abs(dx) <= reach and -depth <= ahead <= way + depth
