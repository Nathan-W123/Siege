"""Runtime entities: units (troops + buildings), towers, pending spells."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from src.simulator.cards import CardStats, TowerStats
from src.simulator.constants import CardType, Side, TargetType

UNIT_RADIUS = 0.5
TOWER_RADIUS = 1.0


@dataclass
class Hook:
    """A Fisherman's hook, from the moment at which he takes aim."""
    target_id: int
    left: float                   # seconds until he throws it; below 0: since he did
    caught: bool = False          # it has hold of its target


@dataclass
class Unit:
    id: int
    stats: CardStats
    side: Side
    x: float
    y: float
    hp: float
    cooldown: float               # seconds until next attack allowed
    elixir_value: float           # card cost / spawn count, for trade ledger
    target_id: int | None = None
    expires_at: float = 0.0       # sim time at which its time is up; 0 = never
    radius: float = UNIT_RADIUS
    ability_charge: float = 0.0   # 0–1 progress toward next hero ability
    damage_multiplier: float = 1.0
    buff_until: float = 0.0       # sim time when damage/speed buff expires
    shield_hp: float = 0.0        # health in front of its own: the card's shield, or an ability's
    shield_until: float = 0.0     # sim time when shield expires
    speed_multiplier: float = 1.0
    frozen_until: float = 0.0     # sim time when a freeze/stun effect expires
    slow_walk: float = 0.0        # share of its walking speed that a slow takes
    slow_hits: float = 0.0        # the same for how fast it hits
    slowed_until: float = 0.0     # sim time when the slow ends
    deployed_at: float = 0.0      # sim time this unit was spawned
    # Charge/ramp state (#36). Both are "wind-ups" that a stun resets, which
    # is the mechanic behind zapping a Sparky or an Inferno Tower.
    charge_progress: float = 0.0  # tiles moved unimpeded toward a target
    charged: bool = False         # charge complete; next hit is the charged one
    dash_target_id: int | None = None  # whom it dashes to
    ramp_time: float = 0.0        # seconds locked onto `ramp_target_id`
    ramp_target_id: int | None = None
    rooted_until: float = 0.0     # sim time until which its own attack keeps it in place
    hook: Hook | None = None      # Fisherman
    rider_cooldown: float = 0.0   # Ram Rider
    next_wave: float | None = None  # spawners: seconds to the next wave; None = not begun

    @property
    def is_building(self) -> bool:
        return self.stats.type == CardType.BUILDING

    @property
    def is_hero(self) -> bool:
        return self.stats.is_hero

    @property
    def flying(self) -> bool:
        return self.stats.flying

    @property
    def dashing(self) -> bool:
        """On its way to the target it dashes to. Nothing hurts it meanwhile."""
        return self.dash_target_id is not None and self.dash_target_id == self.target_id

    @property
    def crosses_river(self) -> bool:
        """Whether it needs no bridge."""
        return self.stats.flying or self.stats.jumps_river or self.dashing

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
    frozen_until: float = 0.0     # stuns, freezes and slows work on towers as on units
    slow_walk: float = 0.0
    slow_hits: float = 0.0
    slowed_until: float = 0.0
    radius: float = TOWER_RADIUS
    flying: ClassVar[bool] = False

    @property
    def is_king(self) -> bool:
        return self.kind == "king"


@dataclass
class Blow:
    """A hit that falls later than what causes it: a Mega Knight is still in the air,
    and an Executioner's axe still has to come back."""
    at: float                     # sim time
    unit: Unit                    # whose hit it is
    x: float                      # where it falls, or where its lane starts
    y: float
    way: tuple[float, float] | None = None   # the lane's direction; None = a landing
    damage: float = 0.0           # of the axe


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
    roll_range: float = 0.0       # tiles it rolls forward (0 = hits a circle)

    def hits(self, body: "Unit | Tower") -> bool:
        """Whether `body` stands in what the spell covers."""
        reach = self.radius + body.radius
        dx, dy = body.x - self.x, body.y - self.y
        if self.roll_range <= 0:
            return math.hypot(dx, dy) <= reach
        ahead = dy if self.side == Side.BOTTOM else -dy
        return (not body.flying and abs(dx) <= reach
                and -body.radius <= ahead <= self.roll_range + body.radius)
