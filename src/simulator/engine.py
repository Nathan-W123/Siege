"""BattleEngine: the deterministic core simulation.

Reward-agnostic: `tick()` returns an event list; callers (env, metrics)
interpret it. Symmetric API — both sides deploy through the same methods —
so a different driver (PettingZoo shim, future real-client adapter) can wrap
it without changes.
"""
from __future__ import annotations

import copy

import numpy as np

from src.simulator import (
    combat,
    heroes,
    mechanics,
    movement,
    spell_effects,
    targeting,
)
from src.simulator.cards import ArenaConfig, CardStats, load_cards
from src.simulator.constants import (
    BUILDING_HALF,
    KING_HALF,
    POCKET_DEPTH,
    TIME_EPS,
    CardType,
    MatchResult,
    Side,
)
from src.simulator.entities import Blow, PendingSpell, Tower, Unit
from src.simulator.player import PlayerState


class BattleEngine:
    def __init__(
        self,
        deck_bottom: list[CardStats],
        deck_top: list[CardStats],
        arena: ArenaConfig,
        seed: int | np.random.Generator = 0,
        lanes: str = "both",              # "both" | "right" (curriculum stage 0)
        regulation: float | None = None,  # override match length (stage 0)
        cards: dict[str, CardStats] | None = None,
    ):
        self.arena = arena
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        self.lanes = lanes
        self.regulation = regulation if regulation is not None else arena.regulation

        self.players = {
            side: PlayerState(deck, self.rng, arena.elixir_start, arena.elixir_max,
                              arena.elixir_regen_interval)
            for side, deck in ((Side.BOTTOM, deck_bottom), (Side.TOP, deck_top))
        }
        self.time = 0.0
        self.result = MatchResult.ONGOING
        self.units: list[Unit] = []
        self.spells: list[PendingSpell] = []
        self.blows: list[Blow] = []
        self.towers: list[Tower] = []
        self._next_id = 1
        self._by_id: dict[int, Unit | Tower] = {}
        # The table used for *derived* spawns and lookups: death-spawns,
        # hero summons, spell stun durations. It must be the same table the
        # decks came from, or a level-scaled run would spawn level-1 Lava
        # Pups behind a level-13 Lava Hound.
        self.cards = cards if cards is not None else load_cards()
        self._build_towers()

    # ------------------------------------------------------------- setup

    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _build_towers(self) -> None:
        a = self.arena
        specs = [("princess_right", a.princess_right_pos, a.princess)]
        if self.lanes == "both":
            specs.insert(0, ("princess_left", a.princess_left_pos, a.princess))
        specs.append(("king", a.king_pos, a.king))
        for side in (Side.BOTTOM, Side.TOP):
            for kind, (x, y), stats in specs:
                if side == Side.TOP:
                    x, y = self.mirror(x, y)
                t = Tower(id=self._new_id(), kind=kind, side=side, x=x, y=y,
                          hp=stats.hp, stats=stats, activated=(kind != "king"))
                self.towers.append(t)
                self._by_id[t.id] = t

    def copy(self) -> "BattleEngine":
        """The same match once more, to be played on without a trace in this one. As good as
        `copy.deepcopy`, but many times faster: cards and arena are shared, for they never
        change."""
        new = copy.copy(self)
        new.rng = copy.deepcopy(self.rng)
        new.players = {side: copy.copy(player) for side, player in self.players.items()}
        for player in new.players.values():
            player.hand, player._queue = list(player.hand), list(player._queue)
        new.towers = [copy.copy(t) for t in self.towers]
        new.units = [copy.copy(u) for u in self.units]
        new.spells = [copy.copy(s) for s in self.spells]
        new.blows = [copy.copy(b) for b in self.blows]
        for unit in new.units:
            unit.hook = copy.copy(unit.hook)
        twins = {id(old): unit for old, unit in zip(self.units, new.units)}
        for blow in new.blows:      # whose hit it is may have died since
            blow.unit = twins.get(id(blow.unit)) or copy.copy(blow.unit)
        new._by_id = {body.id: body for body in (*new.towers, *new.units)}
        return new

    def mirror(self, x: float, y: float) -> tuple[float, float]:
        # y-only: lanes stay aligned (both sides' left princess share an x).
        return x, self.arena.height - y

    # ------------------------------------------------------------- queries

    @property
    def overtime(self) -> bool:
        return self.time >= self.regulation and self.result == MatchResult.ONGOING

    @property
    def elixir_rate(self) -> int:
        """1, 2 or 3 times the elixir of the first minutes."""
        if self.time >= self.regulation + self.arena.triple_overtime:
            return 3
        return 2 if self.double_elixir else 1

    @property
    def double_elixir(self) -> bool:
        return self.time >= self.arena.double_time or self.time >= self.regulation

    def towers_of(self, side: Side, alive: bool = True) -> list[Tower]:
        return [t for t in self.towers if t.side == side and (t.hp > 0 or not alive)]

    def units_of(self, side: Side) -> list[Unit]:
        return [u for u in self.units if u.side == side and u.hp > 0]

    def crowns(self, side: Side) -> int:
        """Enemy towers this side has destroyed."""
        return sum(1 for t in self.towers if t.side == side.other and t.hp <= 0)

    def pocket_unlocked(self, side: Side, lane: str) -> bool:
        """A lane's enemy pocket opens when that enemy princess tower falls."""
        kind = f"princess_{lane}"
        return any(t.side == side.other and t.kind == kind and t.hp <= 0 for t in self.towers)

    def _on_a_tower(self, card: CardStats, x: float, y: float) -> bool:
        """Whether `card` would stand on a tower at (x, y)."""
        # A building's own square has to lie beside it, as far as the tiles allow.
        more = BUILDING_HALF - 0.5 if card.type == CardType.BUILDING else 0.0
        for tower in self.towers:
            reach = (KING_HALF if tower.is_king else BUILDING_HALF) + more
            if tower.hp > 0 and abs(x - tower.x) < reach and abs(y - tower.y) < reach:
                return True
        return False

    def legal_deploy(self, side: Side, card: CardStats, x: float, y: float) -> bool:
        a = self.arena
        if not (0 <= x < a.width and 0 <= y < a.height):
            return False
        if self.lanes == "right" and x < a.width / 2:
            return False  # single-lane curriculum: left half closed entirely
        if card.type == CardType.SPELL and not card.own_ground:
            return True
        if card.type != CardType.SPELL and self._on_a_tower(card, x, y):
            return False
        if card.deploy_anywhere:
            # Miner/Goblin Drill tunnel: all the rest of the board is legal, which
            # is the entire reason those cards exist.
            return True
        # Perspective: own half for BOTTOM is below the river, for TOP above.
        # Closed band so the geometry is exactly mirror-symmetric (15 <-> 17).
        if a.river_y_min <= y <= a.river_y_max:
            return False
        own_half = y < a.river_y_min if side == Side.BOTTOM else y > a.river_y_max
        if own_half:
            return True
        # Enemy territory: only in an unlocked pocket.
        lane = "left" if x < a.width / 2 else "right"
        if self.lanes == "right" and lane == "left":
            return False
        # Royal Recruits stand in a row right across the board and need both.
        needed = ("left", "right") if card.summon_width > a.width / 2 else (lane,)
        if not all(self.pocket_unlocked(side, open_lane) for open_lane in needed):
            return False
        behind_river = y - a.river_y_max if side == Side.BOTTOM else a.river_y_min - y
        return behind_river < POCKET_DEPTH

    # ------------------------------------------------------------- actions

    def play_card(self, side: Side, slot: int, x: float, y: float) -> list[dict]:
        """Deploy the card in hand slot at (x, y). Raises on illegal action."""
        player = self.players[side]
        card = player.hand[slot]
        if not self.legal_deploy(side, card, x, y):
            raise ValueError(f"illegal deploy: {card.name} at ({x:.1f},{y:.1f}) for {side.name}")
        card = player.play(slot)  # validates elixir
        events: list[dict] = [{"type": "deploy", "side": side, "card": card.name,
                               "cost": card.cost, "x": x, "y": y}]
        if card.type == CardType.SPELL:
            self.spells.append(self.cast(side, card, x, y))
            return events
        if card.dig_speed:
            self.spells.append(mechanics.dig(self, side, card, x, y))
            return events
        paid = card.cost / (card.count + card.second_count)
        front, behind = mechanics.two_rows(card, side) if card.second_unit else (None, None)
        spawned = self.spawn_units(card, side, x, y, card.count, places=front, paid=paid)
        mechanics.land(spawned[0], self)
        if card.second_unit:
            spawned += self.spawn_units(self.cards[card.second_unit], side, x, y,
                                        card.second_count, places=behind, paid=paid)
        for u in spawned:
            events.append({"type": "spawn", "side": side, "card": card.name, "unit_id": u.id})
        return events

    def cast(self, side: Side, card: CardStats, x: float, y: float) -> PendingSpell:
        """The spell `card` becomes when it is played at (x, y) now."""
        lands = self.time + card.spell_delay
        if card.flight_speed > 0:
            king_x, king_y = self.arena.king_pos
            if side == Side.TOP:
                king_x, king_y = self.mirror(king_x, king_y)
            lands += (targeting.dist(king_x, king_y, x, y)
                      / (card.flight_speed * self.arena.walking_speed))
        zone_until = lands + spell_effects.RAGE_DURATION if card.name == "rage" else 0.0
        return PendingSpell(
            side=side, x=x, y=y, radius=card.spell_radius, damage=card.spell_damage,
            tower_multiplier=card.tower_multiplier,
            resolve_at=lands, card_name=card.name,
            ticks_left=spell_effects.total_ticks(card.name), zone_until=zone_until,
            roll_range=card.roll_range, building_multiplier=card.building_multiplier,
            ground_only=card.ground_only, reaches_hidden=card.reaches_hidden,
            crowd_stages=card.crowd_stages)

    def spawn_units(
        self,
        card: CardStats,
        side: Side,
        x: float,
        y: float,
        count: int | None = None,
        hp_override: float | None = None,
        places: list[tuple[float, float]] | None = None,
        ready_in: float | None = None,
        paid: float = 0.0,
    ) -> list[Unit]:
        """Spawn troops/buildings at (x, y). Used by deploy, hero abilities,
        cards that bring other units, and Clone (`hp_override` gives Clone's
        fragile 1-HP copies).

        `places` are the steps from (x, y) at which they appear, and
        `ready_in` is the time until they can act, if it is not the card's own
        `deploy_time`. `paid` is the elixir that each of them cost its owner."""
        count = count if count is not None else card.count
        ready = self.time + (card.deploy_time if ready_in is None else ready_in)
        if places is None and ready_in is not None:
            places = mechanics.ring(count, card.radius, side)
        elif places is None:
            places = mechanics.formation(card, count, side)
            # A line across the board is moved until all of it fits on.
            half = card.summon_width / 2 if count > 1 else 0.0
            x = min(max(x, half), self.arena.width - half)
        spawned: list[Unit] = []
        for dx, dy in places:
            ux = min(max(x + dx, 0.0), self.arena.width - 0.01)
            uy = min(max(y + dy, 0.0), self.arena.height - 0.01)
            if not card.flying:
                uy = self._ashore(ux, uy, played_at=y if ready_in is None else None)
            u = Unit(
                id=self._new_id(),
                stats=card,
                side=side,
                x=ux,
                y=uy,
                hp=hp_override if hp_override is not None else card.hp,
                shield_hp=card.shield if hp_override is None else min(card.shield, hp_override),
                cooldown=(card.hit_speed if card.loads_first or card.load_time is None
                          else card.strike),
                elixir_value=card.cost / (card.count + card.second_count),
                elixir_paid=paid,
                expires_at=self.time + card.lifetime if card.lifetime else 0.0,
                deployed_at=ready - card.deploy_time,
                # A Royal Ghost comes out of sight, a Tesla goes under the ground.
                hides_at=(ready + card.hides_after if card.type == CardType.BUILDING
                          else self.time - self.arena.dt),
                rider_cooldown=card.rider_strike,
            )
            if hp_override is not None:
                u.max_hp = hp_override
            self.units.append(u)
            self._by_id[u.id] = u
            spawned.append(u)
        return spawned

    def _ashore(self, x: float, y: float, played_at: float | None = None) -> float:
        """`y`, or the nearer bank if (x, y) is in the water. A card that is played on
        a bank keeps all its units there."""
        a = self.arena
        if played_at is not None and played_at < a.river_y_min:
            return min(y, max(played_at, a.river_y_min - 0.1))
        if played_at is not None and played_at > a.river_y_max:
            return max(y, min(played_at, a.river_y_max + 0.1))
        if (not a.river_y_min <= y <= a.river_y_max
                or any(abs(x - bridge) <= a.bridge_half_width for bridge in a.bridge_xs)):
            return y
        middle = (a.river_y_min + a.river_y_max) / 2
        return a.river_y_min - 0.1 if y < middle else a.river_y_max + 0.1

    # ------------------------------------------------------------- tick

    def tick(self) -> list[dict]:
        """Advance one dt. Returns this tick's events."""
        if self.result != MatchResult.ONGOING:
            return []
        events: list[dict] = []
        dt = self.arena.dt

        # 1. Elixir
        rate = self.elixir_rate
        for side, p in self.players.items():
            leak = p.regen(dt, rate)
            if leak > 0:
                events.append({"type": "leak", "side": side, "amount": leak})

        # 2. Spells due
        due = [s for s in self.spells if s.resolve_at <= self.time + TIME_EPS]
        self.spells = [s for s in self.spells if s.resolve_at > self.time + TIME_EPS]
        for s in due:
            if not mechanics.comes_up(s, self, events):
                spell_effects.resolve(s, self, events)

        if self.blows:
            mechanics.deal_blows(self, events)

        # 3. Who hides now, and tower attacks
        for u in self.units:
            if u.stats.hides_after:
                mechanics.hide(u, self)
        for t in self.towers:
            if t.hp <= 0 or not t.activated or self._is_frozen(t):
                continue
            tgt = self._by_id.get(t.target_id) if t.target_id else None
            if not targeting.tower_keeps_lock(t, tgt):
                t.target_id = targeting.tower_acquire(t, self.units_of(t.side.other))
                tgt = self._by_id.get(t.target_id) if t.target_id else None
                if tgt is not None:
                    t.cooldown = max(t.cooldown, t.stats.strike)
            # In a Rage a wait ends within a tick, and what the tick had left comes off the
            # next one. Without that a Lumberjack hits 14% faster in it instead of 30%.
            t.cooldown = (t.cooldown - dt * mechanics.hit_pace(t, self.time)
                          if t.cooldown > TIME_EPS else 0.0)
            if tgt is not None and t.cooldown <= TIME_EPS:
                hit = combat.apply_attack(t, tgt, self.units, events)
                mechanics.strike_back(t, hit, self, events)
                t.cooldown = t.stats.hit_speed + min(t.cooldown, 0.0)

        # 4. Unit targeting
        foes = {side: (self.units_of(side.other), self.towers_of(side.other)) for side in Side}
        for u in self.units:
            if u.hp <= 0 or self._is_inactive(u):
                continue
            tgt = self._by_id.get(u.target_id) if u.target_id else None
            if not targeting.unit_keeps_lock(u, tgt):
                nearest = targeting.unit_acquire(u, *foes[u.side])
                if nearest != u.target_id or not u.stats.speed:
                    u.target_id = nearest
                    mechanics.hold_strike(u)

        # 5. Movement
        short = []
        for u in self.units:
            if u.hp <= 0 or u.is_building or self._is_inactive(u):
                continue
            tgt = self._by_id.get(u.target_id) if u.target_id else None
            if tgt is None:
                continue
            reach = u.stats.range + u.radius + tgt.radius
            away = u.way_left = targeting.dist(u.x, u.y, tgt.x, tgt.y) - reach
            stands = u.stats.dash_to and mechanics.aim_dash(u, tgt, self)
            if ((away > 0 or movement.goes_ashore(u, tgt.y, self.arena))
                    and u.rooted_until <= self.time + TIME_EPS and not stands):
                wx, wy = movement.waypoint_toward(u, tgt.x, tgt.y, self.arena)
                nx, ny = movement.next_position(
                    u, wx, wy, dt, extra_speed=(self.arena.walking_speed
                                                * mechanics.charge_speed(u)
                                                * mechanics.walk_pace(u, self.time)))
                step = movement.avoid_obstacle(u, nx, ny, self.units, self.arena)
                if step is None:
                    # Body-blocked: a banked charge is lost, which is what
                    # makes a cheap blocker a real answer to a Prince.
                    mechanics.break_charge(u)
                else:
                    moved = targeting.dist(u.x, u.y, *step)
                    u.x, u.y = step
                    mechanics.advance_charge(u, moved)
                    away = targeting.dist(u.x, u.y, tgt.x, tgt.y) - reach
            if away > 0:
                short.append((u, tgt, reach))
        for u, tgt, reach in short:     # its target may have come the rest of the way
            if targeting.dist(u.x, u.y, tgt.x, tgt.y) > reach:
                mechanics.hold_strike(u, dt)

        # 6. Unit attacks, all at once: who falls or is stunned now still strikes now
        ready = []
        for u in self.units:
            if u.hp <= 0 or self._is_inactive(u):
                continue
            u.cooldown = (u.cooldown - dt * mechanics.hit_pace(u, self.time)
                          if u.cooldown > TIME_EPS else 0.0)
            tgt = self._by_id.get(u.target_id) if u.target_id else None
            if u.stats.between_hits and mechanics.between_hits(u, tgt, self, events):
                continue
            if tgt is None or u.cooldown > TIME_EPS:
                continue
            reach = u.stats.range + u.radius + tgt.radius
            if targeting.dist(u.x, u.y, tgt.x, tgt.y) <= reach:
                ready.append((u, tgt))
        for u, tgt in ready:
            if tgt.hp <= 0:             # somebody else was quicker
                continue
            hit = combat.apply_attack(u, tgt, self.units, events,
                                      damage_scale=mechanics.attack_scale(u),
                                      towers=self.towers)
            mechanics.strike_back(u, hit, self, events)
            mechanics.on_attack(u)
            u.cooldown = u.stats.hit_speed + min(u.cooldown, 0.0)
            mechanics.on_hit(u, tgt, hit, self)
            if u.stats.one_shot:
                combat.damage_unit(u, u.hp + u.shield_hp, events)

        # 6b. Hero abilities
        heroes.tick_hero_abilities(self, dt, events)

        # 6c. Waves of Witches, huts and other cards that bring units
        for u in list(self.units):
            if u.hp > 0 and not self._is_inactive(u):
                mechanics.tick_spawner(u, self, dt, events)

        # 7. Cleanup: deaths, time that is up, king activation
        gone = [u for u in self.units
                if u.hp <= 0 or (u.expires_at and mechanics.wears_out(u, self.time, dt))]
        for u in gone:
            if u.hp <= 0:
                heroes.on_unit_death(u, self, events)
            mechanics.on_unit_death(u, self, events)
            self._by_id.pop(u.id, None)
        self.units = [u for u in self.units if u not in gone]
        for ev in events:
            if ev["type"] == "tower_fall" and ev["kind"] != "king":
                self._king_of(ev["side"]).activated = True
        for t in self.towers:
            if t.is_king and t.hp < t.stats.hp:
                t.activated = True

        # 8. Clock + win check
        self.time += dt
        self._check_result(events)
        return events

    def _king_of(self, side: Side) -> Tower:
        return next(t for t in self.towers if t.side == side and t.is_king)

    def _is_frozen(self, u: Unit | Tower) -> bool:
        return bool(u.frozen_until) and self.time < u.frozen_until - TIME_EPS

    def _is_deploying(self, u: Unit) -> bool:
        return self.time < u.deployed_at + u.stats.deploy_time - TIME_EPS

    def _is_inactive(self, u: Unit) -> bool:
        """Frozen or still being placed (as above; every unit is asked in every tick)."""
        now = self.time + TIME_EPS
        return now < u.deployed_at + u.stats.deploy_time or now < u.frozen_until

    def _check_result(self, events: list[dict]) -> None:
        bottom_king_dead = self._king_of(Side.BOTTOM).hp <= 0
        top_king_dead = self._king_of(Side.TOP).hp <= 0
        if bottom_king_dead and top_king_dead:
            self.result = MatchResult.DRAW
            return
        if top_king_dead:
            self.result = MatchResult.BOTTOM_WIN
            return
        if bottom_king_dead:
            self.result = MatchResult.TOP_WIN
            return

        in_overtime = self.time >= self.regulation
        if in_overtime and any(e["type"] == "tower_fall" for e in events):
            # Sudden death: a tower fell this tick. Simultaneous falls on both
            # sides cancel out; compare totals.
            cb, ct = self.crowns(Side.BOTTOM), self.crowns(Side.TOP)
            if cb != ct:
                self.result = MatchResult.BOTTOM_WIN if cb > ct else MatchResult.TOP_WIN
            return

        if abs(self.time - self.regulation) < self.arena.dt / 2:
            # Regulation just ended: more crowns wins, tie goes to overtime.
            cb, ct = self.crowns(Side.BOTTOM), self.crowns(Side.TOP)
            if cb != ct:
                self.result = MatchResult.BOTTOM_WIN if cb > ct else MatchResult.TOP_WIN
            return

        if self.time >= self.regulation + self.arena.overtime:
            self._tiebreak()

    def _tiebreak(self) -> None:
        cb, ct = self.crowns(Side.BOTTOM), self.crowns(Side.TOP)
        if cb != ct:
            self.result = MatchResult.BOTTOM_WIN if cb > ct else MatchResult.TOP_WIN
            return
        if self.arena.tiebreaker == "lowest_tower_hp":
            def key(side: Side) -> tuple[float, float]:
                alive = self.towers_of(side)
                return (min(t.hp for t in alive), sum(t.hp for t in alive))
            kb, kt = key(Side.BOTTOM), key(Side.TOP)
            if kb != kt:
                self.result = MatchResult.BOTTOM_WIN if kb > kt else MatchResult.TOP_WIN
                return
        self.result = MatchResult.DRAW
