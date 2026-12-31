# Simulator dynamics fidelity audit (#36)

Once the policy can *see* the board (#31/#34), the binding constraint on
real-match strength stops being perception and becomes whether the simulated
dynamics match real Clash Royale. A policy that is superhuman against a
simulator with the wrong physics is superhuman at the wrong game.

## The filter used here

Not "is this different from the real game" — almost everything is, somewhere
in the fourth decimal place. The question asked of every candidate was:

> **Does this change which card a good player would choose?**

Charge mechanics do: a Skeleton in front of a Prince is a good trade only
because it eats the charged hit. Inferno ramp-up does: it is the reason you
do not tank with a Golem into an unzapped Inferno. A 3% stat difference does
not.

## The correction of 31 December 2026

A comparison with the game's card table and with recordings of real matches found
more than fifty differences. The ones that change play are corrected:

| | It was | It is now |
|---|---|---|
| [Levels](#one-level-for-all-cards-and-towers) | Rares 1.21, Epics 1.6, Legendaries 2.12 times too strong | all cards and towers at one level |
| [Balance](#balance-changes-since-the-table) | the numbers of September 2023 | those of December 2026 |
| [Targets](#troops-turn-to-what-they-meet) | who had set off for a tower ignored every enemy | goes for the nearest target in sight |
| [Spawners](#cards-that-bring-other-units) | huts, Witches, Goblin Barrel, Graveyard brought nobody | bring their units |
| [Spells](#spells) | one hit on all in a circle, a fixed time after the play | fly, roll, come in waves, push, slow |
| [Hits](#what-one-hit-reaches-and-does) | one blow at one target or a circle | lanes, fans, beams, hooks; a Miner does a fifth to towers |
| [Timing](#first-hits-charges-dashes-jumps) | first hit at once or a whole `hit_speed` late | after the part of the attack that is left |
| [Bodies and ranges](#ranges-and-bodies) | half a tile for everybody, estimated ranges | the table's |
| [Walking](#how-fast-troops-walk) | one tile per second for a medium troop | 1.17 |
| [Match](#elixir-and-overtime) | one minute of overtime at double elixir | two minutes, the second at triple |

**Win rates from before and after it cannot be compared**, neither with each other nor
with those from before 30 December. A checkpoint that was trained before it, like
`checkpoints/full_pool_60m.pt`, knows another game: train it on, then measure it again.
`scripts/rebenchmark.py` writes a new baseline.

What is [still simpler than the real game](#still-simpler-than-the-real-game) is listed
near the end.

*Where the numbers come from.* Unless a section says otherwise: the public card table of the
game in RoyaleAPI's [`cr-api-data`](https://github.com/RoyaleAPI/cr-api-data)
with everything that [Supercell has changed since](#balance-changes-since-the-table), up to its
page of December 2026 (`scripts/sync_card_stats.py` compares the files with both). Rules that a
table cannot hold were checked on 41 recordings of real matches (2021 to 2024, 6,939 labelled
pictures half a second apart), or taken from Supercell's release notes and from the descriptions
of [crforge](https://github.com/voonhous/crforge), an open simulator that is checked against
recorded matches; no code was taken from it.

---

## Cards

### One level for all cards and towers

`configs/cards.yaml` holds the first entry that every card has in the game's table. These
entries belong to different levels: a Common begins at level 1, a Rare at 3, an Epic at 6, a
Legendary at 9 and a Champion at 11. Side by side they made a Rare 1.21 times too strong, an
Epic 1.6 times and a Legendary 2.12 times. `load_cards()` now takes all of them down to level 1
by the `rarity` that every card and every unit carries; a Common keeps its numbers.

| At `--card-levels` 11 | Before | Now | In the game |
|---|---|---|---|
| The Log takes of a Barbarian | 92% | 37% | 37% |
| Shots of a princess tower that fell a Miner | 20 | 12 | 12 |
| Blows of a Knight that fell a P.E.K.K.A | 30 | 20 | 20 |
| Princess tower, health / damage | 3584 / 128 | 3052 / 109 | 3052 / 109 |
| King tower, health / damage | 6144 / 128 | 4824 / 109 | 4824 / 109 |

The level file scales cards and towers by one ladder (`GROWTH` in `src/simulator/cards.py`), up
to level 16. The game has one whole number for every amount, that of level 1 even if the card
begins later. At any other level it is this number times the ladder, without the fraction: the
282 health of a Musketeer are 721 at level 11 and 1,153 at level 16. `load_cards()` has the same
whole numbers. This rule is newer than the table, whose cards had a ladder each from their own
first level. It came with the
[update of 31 March 2025](https://supercell.com/en/games/clashroyale/blog/release-notes/april-update/),
which says no more than "stats scale more consistently across rarities"; but on
[deckai.app](https://deckai.app/wiki/cards/), which shows all levels of all cards, 448 of 456
columns follow it to the last digit, all but towers and damage per second. A number that Supercell
wrote before that day can be up to 3 off now.

Towers grow more slowly than cards up to level 9 and like them from there on. So
`configs/arena.yaml` has the towers of level 11 divided by what a Common gains up to there
(2.56): they are right within 0.5% from level 9 on, and weaker than the real ones below that
(a level-1 princess tower has 1192 health instead of 1400).

**Champions** had estimates that fitted no level and have the numbers of level 11 now. **Hero
troops** are their card with an ability (`base` in `configs/heroes.yaml`). **Evolutions** have
the numbers of their card; an entry in `configs/evolutions.yaml` holds only what a source
gives as different.

**Single numbers** that were far off: six Lava Pups of 179 / 75 instead of three of 130 / 45,
Golemites 650 / 31 instead of 600 / 40, a Princess of 216 / 140 at 9 tiles instead of 108 / 70
at 4.5.

*Sources besides the table:* towers from
[gamesguideinfo.com](https://www.gamesguideinfo.com/clash-royale/overview/xp-upgrade-requirements-and-benefits)
(princess) and [simplegameguide.com](https://simplegameguide.com/clash-royale-how-to-upgrade-king-tower/)
(king); evolutions from Supercell's
[balance changes](https://supercell.com/en/games/clashroyale/blog/release-notes/october-balance-changes-2/)
too.

### Balance changes since the table

The table knows Supercell's changes of August 2023 and none of October 2023: its Tesla hits every
1.1 s already, its Bomb Tower still every 1.6 s. Numbers have changed in almost every month since.
`configs/balance_changes.yaml` holds what is different today, after the changes of 16 December
2026: 289 numbers of 114 cards and six of rules, each with its months and their pages. The largest,
at level 11:

| Card | What | Table | Today | Last changed |
|---|---|---|---|---|
| Furnace | what it is | a building for 28 s | a troop: 727 health, 179 damage every 1.7 s | December 2026 |
| Goblin Hut | what it brings | 3 Spear Goblins every 11 s | one every 2.4 s, but only while an enemy troop is near | December 2026 |
| Rascals | the Boy's damage | 133 | 217 | November 2025 |
| Battle Healer | damage, every | 148, 1.5 s | 268, 2 s | August 2026 |
| Golemite | damage | 49 | 84 | August 2025 |
| X-Bow | damage, every | 41, 0.3 s | 61, 0.4 s | October 2026 |
| Electro Giant | what he gives back to a tower | 128 | 38 | May 2026 |
| Giant Skeleton | his bomb, the same on a tower | 534, 1068 | 688, 688 | May 2026 |
| Minions | reach, a hit every | 1.6 tiles, 1 s | 2.5 tiles, 1.2 s | February 2026 |
| Wall Breakers | damage | 392 | 302 | October 2026 |
| Fireball, Arrows, The Log | damage to a tower | 207, 111, 58 | 159, 75, 35 | September 2026 |
| Rage | faster by, for | 35%, 6 s | 30%, 4.5 s | October 2025 |
| Elixir Collector | one elixir every | 9 s | 15 s | October 2026 |
| Graveyard | Skeletons | 15 | 12 | June 2026 |

A change counts when its "before" is the number of the table or of the month before. For February,
April, September and December 2024 there is no page in any language, and that of March 2024 is left
only in Chinese. November 2026 has none because its changes came on 19 October. What Supercell's
pages do not name is from deckai.app, marked `deckai` in the file, like the damage of the Furnace,
the Ronin and Goblinstein's Monster, and it confirms the numbers for which a page has only a
percentage. Where both have a number they agree, but for the changes of December, which deckai.app
did not have yet. Four steps are on no page that we could read, only the numbers after them: X-Bow
41 to 43 damage and Dart Goblin 135 to 133 (perhaps with the whole numbers of March 2025), Electro
Giant 128 to 50 on towers, and the Three Musketeers of November 2025.

Pages name the first hit only when it changes. Where only `hit_speed` did, `load_time` has moved
with it, and the first hit comes when it came before.

### Ranges and bodies

Every body was half a tile in radius, a tower one tile, and the ranges of hand-to-hand
fighters were estimates, because nobody knew from where to where the table measures. On
recordings, 173 stops of 121 troops, a troop comes to rest where the *edge* of its body is
`range` away from the edge of its target, within 0.1 tiles, if the bodies are the table's
(0.4 to 1.0 tiles) and the king tower's is 1.4. So `range`, `sight_range` and `radius` are the
table's for all cards now, and `scripts/sync_card_stats.py` keeps them so.

*Why it matters:* who hits first. A Knight reaches 1.2 tiles, not 0.8, and a P.E.K.K.A is in
reach of a tower earlier than a Skeleton.

---

## Troops

### Troops turn to what they meet

A troop with no enemy in sight took the nearest tower as its target, at any distance, and
kept it until the tower fell. From then on it walked past every enemy, also one that
touched it: in 10 matches between scripted bots 45% of the troops on their way to a tower
had an enemy in sight that they could fight. Two Knights that met in one lane stood in front
of each other and did nothing, and a Cannon pulled nobody who had set off already.

Now a troop goes for the nearest target in sight, where a tower counts like any other, and
looks again on every step until it can hit. What it can hit it keeps until that is dead or
out of reach (`targeting.unit_acquire`, `unit_keeps_lock`). The recordings say the same:

| What happened | How often |
|---|---|
| An enemy within 5 tiles, the tower more than 6 away: the troop turns or fights | 97% of 304 (94 to 98) |
| The same, and the troop had the tower in sight before the enemy came | 14 of 14 |
| Another enemy comes nearer than the one it walks to: it changes | 14 of 14 |
| The tower is nearer than the enemy: it goes to the tower | 20 of 23 |
| It walks to an enemy that stands more than 6 tiles away | 0 of 53 pictures |
| A Hog Rider or Giant goes to the building when that is nearer than the tower | 67 of 69 |
| The same, and the tower is nearer: it goes to the tower | 6 of 8 |

A card is a target from the moment it is placed. The recordings do not show whether a troop
stays with a target that it can hit when another comes nearer; here it does.

With nobody in sight a troop walks to the princess tower of its lane, and to the king once that
has fallen. Nobody changes lanes any more: so it is
[since March 2026](https://supercell.com/en/games/clashroyale/blog/release-notes/march-update-2026/).
Until 31 December 2026 whoever flies or jumps over the river went for the other princess tower
here, because from his own half it is nearer than the king.

Hog Rider, Balloon, Giant and other hunters of buildings see 7 to 9.5 tiles, most others 5.5.
Their table rows also cut the circle straight ahead and to the sides (`sight_ahead`,
`sight_aside`); no recording shows that part clearly.

*Why it matters:* distracting an attack with a cheap troop and pulling a Hog Rider with a
building are everyday defences, and neither worked once the attack was on its way.

### How fast troops walk

The table gives a medium troop a speed of 60 and names no unit. The simulator took that for
one tile per second. On 324 walks by 242 troops in 16 recorded matches the net way is 1.17
times that: slow troops 1.20 times their number (1.18 to 1.22), medium 1.17 (1.15 to 1.17),
fast 1.18 (1.15 to 1.22), very fast 1.12 (1.08 to 1.15). `walking.tiles_per_second` in
`configs/arena.yaml` holds it, one number for all.

*Why it matters:* everything that has to arrive in time does so a sixth earlier, an attack as
well as the answer to it.

### Pathing — bodies, bridges, the river

- Straight-line movement plus reject-on-overlap meant that a unit that walked into the side
  of a tank stopped for good. `movement.avoid_obstacle` tries a few rotations of the step and
  takes the first clear one.
- Units that overlap from the start may part (`collision.blocked`). A swarm is dropped close
  together, and until 30 December 2026 Goblins, Barbarians, Royal Hogs and Skeleton Army stood
  where they had been played until something killed them.
- Everybody made for the middle of a bridge and waited there for the others. Now each keeps to
  the side on which he comes, and friends squeeze past one who stands and fights or has farther
  to go (`collision.SQUEEZE`). In 24 matches between bots with the bodies of the table, a troop
  stood still for 5 s or longer 4 times instead of 33.
- A troop that goes only for buildings walks on through enemy troops, and nobody is stopped by a
  building of his own side. A Golem never fights who stands in his way, so one Knight on the
  bridge held him there until he fell: he took 39 of a tower's 1,192 health instead of 608, a
  Giant none instead of 397. On recordings such troops keep 0.84 of their pace (median of 46
  pictures) with an enemy straight ahead.
- Hog Rider, Royal Hogs, Ram Rider and both Princes jump the river (`jumps_river`), and Royal Ghost
  and Battle Healer hover over it. They used to walk to the nearest bridge, five tiles aside for a
  Hog Rider played in the middle.

*Why it matters:* funnelling a push into one lane and sheltering support behind a tank are
deliberate plays whose payoff depends on units flowing around each other.

### First hits, charges, dashes, jumps

**The first hit.** A unit that had walked hit the moment it arrived, and one placed next to its
target waited a whole `hit_speed`. In the game a part of the attack (`load_time`) is done on the
way or while the card is placed, and only the rest begins with a target in reach: a Mini
P.E.K.K.A hits after 0.5 s in both cases. Another target takes this rest again. Sparky is placed
without her load, and a beam loads on its target
([RoyaleAPI, "Secret Stats"](https://royaleapi.com/blog/secret-stats)). Towers follow the same
rule.

**At the same moment.** Units struck one after the other, so of two that met, the one first in
line could kill or stun the other before it struck back. Now all who can strike in a tick do. Of
390 fights between the same cards at mirrored places 377 end exactly equal; before it was 320.

**Charge — Prince, Dark Prince, Battle Ram, Ram Rider.** Moving `charge_distance` tiles
unimpeded makes the unit twice as fast and its next hit twice as hard. Connecting spends the
charge; being body-blocked, pushed or stunned resets it. Without it the "cheap block" layer of
defence is worth nothing, and a Prince is just an expensive troop.

**Dash — Bandit.** She had a run-up like a Prince. Now she dashes at a target that is 3.5 to 6
tiles away, over the river as well. Nothing stops or moves her meanwhile, and nothing hurts her
until 0.1 s after. Before that she stands and charges for 0.8 s (`dash_wait`), and that is when
she can be hit. A stun or another target starts it again.

**Hiding — Royal Ghost, Tesla.** Nobody can aim at a Royal Ghost from the moment he is played
until he has somebody in reach, and again 2 s after the last one; circles and spells still hit
him. He used to have a charge, which he does not have in the game. A Tesla goes under the ground
after 0.8 s. There only Earthquake, Freeze and the damage of Rage reach it (`reaches_hidden`), and
the slow of an Ice Golem's end. It needs 0.8 s to come up (`up_time`) before the 0.4 s of its
strike begin, and a frozen one stays where it is.

**Digging — Miner, Goblin Drill.** `deploy_anywhere` lets them past the placement rules. They
used to stand there at once; now they dig from their king tower, 2.2 s for a Miner and 4.7 s for
a Drill to the enemy's princess tower, and nobody can hurt them on their way.

**Shields — Dark Prince, Guards, Royal Recruits.** 150, 160 and 94 health in front of their own.
The hit that breaks a shield goes no further, so a Dark Prince lives through a Lightning.

**Buildings** lose their health evenly over their lifetime: half of it is left after half the
time.

### What one hit reaches and does

An attack was one blow at one target, or a circle around it, and the circle took either the
troops or the tower. Now a hit follows a few fields of `CardStats` that several cards share.
Amounts are those of the card's first level.

| Card | Before | Now |
|---|---|---|
| Miner | full damage to towers | a fifth (`tower_multiplier`) |
| All with a splash | troops or the tower | all in the circle that the card can attack, counted to its edge |
| Wall Breakers | spared the troops beside the building | hit them, flyers too |
| Electro Wizard | one beam | two, for his target and the nearest other, or both on one (`targets_at_once`) |
| Inferno Tower | in a straight line to 6 times the damage after 3 s | 20, from 2 s after its first hit 75, from 4 s 400 (`ramp_stages`) |
| Inferno Dragon | the same | 30, 100, 350 |
| Mighty Miner | always the same | 43, from 2 s 200, from 4 s 400 |
| Ice Wizard | slowed nobody | 30% off walking and hitting for 2.5 s (`hit_slow`) |
| Hunter | one pellet of ten | ten, 7 degrees apart; each ends at the body that it touches first (`shots`, `fan`) |
| Bowler | circle of 1.8 around the target | a lane that ends 7 tiles from him and is 1 wide to each side (`lane`) |
| Magic Archer | one target | a lane that ends 11 tiles from him and is 0.25 wide to each side |
| Executioner | circle around the target every 0.9 s | a lane out and, 1.5 s later, back; 2.4 s between throws (`lane_return`) |
| Valkyrie | circle around her target | around herself |
| Mortar | shot at everything | not at what is nearer than 3.5 tiles (`min_range`) |
| Fisherman | only his slap | a hook for targets on the ground 3.5 to 7 tiles away: it pulls a troop to him and him to a building (`hook_*`) |
| Ram Rider | only the ram | her bola: 86 every second to a troop within 5.5 tiles, the first after 0.4 s, and 70% off its walk for 2 s (`rider_*`) |
| Firecracker | 90 in a circle of 1.5 | five sparks of 25 that fly on from her target (`sparks`); each shot throws her a tile back |
| Sparky | stood still | thrown 0.75 tiles back |
| Electro Giant | only hit buildings | also strikes back at every unit and tower that hits him from less than 2 tiles away: 120, to towers 24, and a stun of 0.5 s (`reflect_*`). Spells, blasts and landings are no attacks |
| Battle Healer | healed nobody | each hit gives 48 to all other own troops within 3 tiles (`heal_*`) |
| Heal Spirit | healed nobody | gives 189 to all own troops within 2.5 tiles of whom it hits |

Nobody is healed beyond the health that he came with (a Clone's copy never), and no building is.

Five cards also do something where they are played, long before they can act (`land_*`):

| Card | To enemies within | Damage | Besides |
|---|---|---|---|
| Electro Wizard | 3.0 tiles | 159, none to towers | stun of 0.5 s |
| Ice Wizard | 3.0 tiles | 69, none to towers | his slow for 1 s |
| Mega Knight | 2.2 tiles, on the ground, 0.3 s later | 355, towers too | 1 tile back |
| Goblin Drill | 2.0 tiles, on the ground | 52, a quarter of it to towers | 1 tile back |
| Battle Healer | 2.5 tiles, own troops instead | | gives them 95 |

The range of a shot counts from its thrower, though it starts a little in front of him
(`lane_start`), and in the first moment it reaches farther to all sides (`lane_start_extra`). So
all five sparks hit whoever stands within 1.5 tiles of the Firecracker's target. How many of the
Hunter's pellets hit a troop follows from their angles: ten up to 2.4 tiles, seven up to 2.9,
five up to 3.8 and three from there to 5 tiles, which is as far as he shoots.

*Why it matters:* a Miner brought a tower down five times too fast, and an Inferno Tower needed
12 s for a Golem instead of 6.5. Placing decides what these cards are worth: a Magic Archer in
line with troop and tower, a Mortar that lets a Knight stand beside it, an Electro Wizard put
on top of a Skeleton Army.

### Stuns

A stun or freeze pauses an attack. Its victim then looks for the nearest target again, which
costs what any new target costs. Only a charge, the beam of the Infernos and Sparky start over:
a Zap of half a second costs her all of her 4 seconds
([Supercell, March 2017](https://supercell.com/en/games/clashroyale/blog/release-notes/balance-changes-coming-2/)).
The simulator set every attack back to its full `hit_speed`, so an Electro Wizard, who stuns every
1.8 s, beat a P.E.K.K.A, a Mini P.E.K.K.A or a Prince without being hit once. Now he loses to them.

Zap, Lightning, Freeze and Ice Spirit stun, and so do the hits of Electro Wizard, Electro Dragon
and Zappies (`hit_stun`). Towers can be stunned like units.

### What is left when a card falls

Golem and Lava Hound leave Golemites and Pups, a Phoenix her egg, a Lumberjack a Rage. Death
damage hits only enemies of the fallen unit, on the ground and in the air:

| Card | Damage within | Throws troops back | Besides |
|---|---|---|---|
| Golem | 140, 2 tiles | 1.8 tiles | |
| Golemite | 62, 2 tiles | 0.9 | |
| Ice Golem | 40, 2 tiles | | his slow for 2.5 s |
| Phoenix | 135, 2.5 tiles | 2.0 | |
| Skeleton Barrel | 64, 2 tiles | 1.0 | it falls for 0.6 s, then come blast and Skeletons |
| Giant Skeleton | 430, 3 tiles | 1.8 | a bomb: after 3 s (`death_delay`) |
| Balloon | 150, 3 tiles | | a bomb: after 3 s |
| Bomb Tower | 105, 3 tiles | | a bomb: after 3 s, also when its time is up |

One can walk away from a bomb, and nobody can stop it.

*Why it matters:* a card whose value is mostly posthumous is priced completely wrong without it.

---

## Spells

Every spell was one hit on everything in its circle, a fixed time after it was played.
Damage is given for the first level of the card, that of Goblin Curse and Vines for level 1.

| Card | It was | It is |
|---|---|---|
| Arrows | one hit of 48 | three waves of 48, 0.2 s apart |
| Lightning | hit all in its circle | three strikes 0.46 s apart, each at the one with the most health left; towers count |
| Earthquake | one hit of 120 on all | 39 a second for 3 s, 3.5 times that on buildings, 60% on towers; ground units walk at half speed until it ends |
| Poison | 40 a second, 35% on towers | 57 a second for 8 s, 22% on towers; who is in it walks 15% slower, and still for a second after it |
| Goblin Curse | one hit of 60 | 14 a second for 6 s, 29% on towers; slows like Poison |
| Vines | one hit of 120 on all in the circle | take the three with the most health, towers and buildings too, hold them for 2 s and hurt them every half second: 30, on towers 23% |
| Tornado | 40 once, everybody dragged up to 8.8 tiles | 53 once, 27% on towers; a Knight is dragged 4.5 tiles, a Giant 3.4; not a building, nor who is still being placed |
| Freeze | no damage, 4 s | 93, and 3.5 s |
| Giant Snowball | one hit | also slows walking and hitting by 30% for 3 s |
| Rage | own troops walk 35% faster and hit 35% harder within 5 tiles | walking, hitting and calling others at 130% within 3 tiles for 4.5 s (a Lumberjack's 5.5 s), for buildings and towers too; stays for up to a second on who leaves; 112 damage once |
| Clone | 3.5 tiles | 3 tiles |
| Void | a troop that walks, for 3 elixir | 5 elixir, three strikes a second apart within 2.5 tiles: 435 on one who is there alone, 209 on each of two to four, 105 on each of more; towers count and take 61, 32 or 22 |

**On the way.** Thrown spells fly from the king tower: Arrows 21 tiles a second, Snowball 16,
Fireball 12, Goblin Barrel 7.8, Rocket 6.8. A Rocket needs 3.5 s to the enemy's princess
tower; it used to need 1 s. Both players see it at its target until it lands. The table's
speeds are those of walking troops times 1.17, as measured on recordings: 43 Fireballs flew at
12.0 tiles a second (11.7 to 12.2) and four Goblin Barrels at 7.9.

**Rolling.** The Log, Barbarian Barrel and Royal Delivery may only land where a troop may
(`own_ground`). The first two then roll forward at 3.3 tiles a second, 3 s for The Log, and hit
each enemy on the ground once, when they get to him. Who steps aside is not hit. On recordings
The Log does roll at that pace (71 rolls, 3.3 to 3.4 tiles a second), not 1.17 times as fast.

**Push-back.** Rocket and Snowball throw troops 1.8 tiles away from their middle, Fireball and
the Bowler 1, The Log 0.7; so do some deaths (`death_push`) and landings (`land_push`), see
above. It ends a charge, an inferno's ramp and a strike under way (only
Sparky stays loaded), and the troop stands still for 0.4 to 0.6 s. Nobody lands in the water or
off the board. The heaviest (Giant, P.E.K.K.A, Golem, Prince and 11 others) do not move, but
for The Log.

**Where one may play.** The ground behind a fallen princess tower is open for four tiles behind
the river (`constants.POCKET_DEPTH`), as on recordings, not up to the tower's own row. Buildings
may go there too, and Royal Recruits only when both princess towers have fallen: so say the
Clash Royale Wiki's pages on the Goblin Cage and on Royal Recruits. Before, no building could
cross the river, and Royal Recruits could once one tower was down. Nobody is put on top of a
standing tower: a Miner or a Goblin Drill comes up beside it. It used to come up in its middle.

**Formations.** Swarms fell in a random clump half a tile wide. They stand in a ring as
wide as their card says, Royal Hogs and Royal Recruits in a line of 3.5 and 14 tiles:
Hogs that are played in the middle split over both lanes.

*Why it matters:* 56 of the 70 ladder decks hold a card that pushes, 53 one that flies, and
44 The Log. Lightning wiped out whole pushes, Arrows let Minions and Goblins live, and a
Rocket at the enemy's tower came down three seconds too early, on troops that would have
been gone.

*Sources besides the table:* the three waves are in Supercell's
[release notes](https://supercell.com/en/games/clashroyale/blog/release-notes/november-update/).
Void is that of its rework
([Supercell, August 2026](https://supercell.com/en/games/clashroyale/blog/news/final-august-balance-changes-826/))
with the changes of October and December; that it strikes three times within 2.5 tiles is older
([March 2025](https://theriagames.com/clash-royale/guides/void-unleashed-challenge)). Tornado hurts
once since April 2025. That its first hit is the one that is left follows from the damage a second
that deckai.app shows: one hit in 0.55 s, and the next would come after its end. Vines did
[405 in five hits](https://www.lootbar.com/blog/en/best-vines-decks-in-clash-royale.html) while they
held for 2.5 s, so four are left of them.
Earthquake's `building_damage_percent` 350 means 3.5 times: players' damage tables give 381 on a
building against 109 on a troop. Tornado's pull, Lightning's order, the time a push takes, whom
The Log moves and the shape of the rings are crforge's.

---

## Cards that bring other units

The spawner buildings only stood there, Graveyard and Goblin Barrel did a little
damage where they landed, and the Elixir Collector gave nothing. Now they do what
they are played for:

| Card | What it brings |
|---|---|
| Tombstone | 2 Skeletons every 4 s for 30 s, 4 at its end |
| Furnace, now a troop | 1 Fire Spirit every 6 s |
| Goblin Hut | 1 Spear Goblin every 2.4 s while an enemy troop is within 6 tiles, for 30 s; 1 at its end |
| Barbarian Hut | 3 Barbarians every 15 s for 30 s, 1 at its end |
| Goblin Cage | a Goblin Brawler at its end, after 20 s at the latest |
| Goblin Drill, now a building | 1 Goblin every 3 s for 10 s, 2 at its end |
| Witch | 4 Skeletons every 7 s |
| Night Witch | 2 Bats every 5 s, 1 when she falls |
| Graveyard | 12 Skeletons one by one, 3 to 4 tiles from its middle |
| Goblin Barrel | 3 Goblins where it lands |
| Skeleton Barrel, now a flying troop | 7 Skeletons and 64 damage where it falls, 0.6 s later |
| Barbarian Barrel, Royal Delivery | 1 Barbarian, 1 Royal Recruit |
| Battle Ram, Goblin Giant | 2 Barbarians, 2 Spear Goblins when they fall |
| Cannon Cart | a cannon with the other half of its health, which stands there for 30 s |
| Goblin Gang | 3 Spear Goblins behind its 3 Goblins |
| Rascals, Goblinstein | 2 Girls behind the Boy, the Doctor behind his Monster |
| Elixir Golem | 2 halves, then 4 small ones; the enemy gets 1, 1 and 2 elixir for them |
| Phoenix | an egg with 262 health where she falls. After 3.8 s she hatches from it, as strong as before, and acts 0.73 s later (`spawn_once`). If the egg is broken before, nothing comes |
| Elixir Collector | 8 elixir in 110 s |

A building leaves its last units also when its time is up, not only when it is
destroyed. A freeze or stun delays its next wave, and a Rage hurries it.

Spirits, Wall Breakers and the Battle Ram are gone with their first hit; they used
to stay and hit again. The Ice Spirit stops what it hits for 1.1 s. The evolved Battle Ram
bounces off and rams again, since December 2026 with half of its first damage; how far it bounces
no source says.

*Why it matters:* 51 of the 70 ladder decks hold a card that this changes (23 of them only
the Ice Spirit), and 10 hold Graveyard, Tombstone, Furnace or Goblin Hut. A policy could
only learn to keep those four in the hand and to ignore the enemy's. 45 cards are in no ladder
deck at all, among them Goblin Barrel, Battle Ram and Goblin Drill: the pool `classics` in
`configs/decks.yaml` has 16 decks around them for opponents to play.

The table has the pause between two waves and half a second between the units of one; here a
whole wave comes out when its first unit is due.

Implementation: the `spawn_*`, `death_*`, `second_*`, `one_shot` and `hit_stun` fields in
`src/simulator/cards.py`; `tick_spawner`, `spawn_from_spell` and `on_unit_death` in
`src/simulator/mechanics.py`.

---

## Elixir and overtime

Overtime lasts two minutes, the first at double and the second at triple elixir
([Supercell](https://support.clashroyale.com/hc/en-us/articles/49484936933403-Elixir)). It
used to end after one, and the tiebreak decided more than half of the bot matches a minute too
early. The networks see it without a new input: the value that was 1 at double elixir is the
rate minus 1 now.

The reward for a trade counts what a unit cost its owner: nothing for the Skeletons of a
Tombstone, one elixir for each Goblin of a barrel. It used to count them on top of the card.

---

## Still simpler than the real game

**Not in the simulator**

- **Eight cards:** Barbarian King, Berserker, Electro Spirit, Goblin Demolisher, Minion Giant,
  Mirror, Rune Giant and Spirit Empress. Nor the evolutions of Archer Queen, Electro Giant, Elite
  Barbarians, Giant, Mirror and Princess, nor the heroes Berserker, Bowler, Dark Prince, Electro
  Wizard, Ice Wizard and Valkyrie. A deck with one of them is refused. When the opponent plays one,
  live play counts it as the card most like it (`src/live/learned/names.py`): the Berserker as a
  Bandit, the Electro Spirit as an Ice Spirit, the Goblin Demolisher as an Executioner, the Minion
  Giant as a Balloon, the Rune Giant as a Goblin Giant, the Spirit Empress as a Baby Dragon, and an
  evolution or hero as its plain card. The Barbarian King came in December 2026, after the pictures
  that the reader learned from, so it may take him for anyone.
- **Tower troops.** Both side towers are always Tower Princesses: no Cannoneer, no Dagger Duchess,
  no Royal Chef.
- **What Supercell has rebuilt since the table** is here only in part. The Furnace walks and shoots,
  but no page says when its first shot comes or how wide it is. The Goblin Hut stays shut until an
  enemy troop is near; that near means 6 tiles is only from a search result (Fandom and RoyaleAPI
  refuse to be read by programs), and that the first Spear Goblin then comes at once is assumed. The
  Three Musketeers have their new numbers, but not their second weapon.
- Abilities work once, Boss Bandit's twice, as in the game since August 2026, but go off by
  themselves after a time and cost no elixir. What they do is mostly an estimate: the Little Prince
  calls a Knight instead of his Guardienne, the Goblinstein four Goblins instead of his lightning,
  and the Hero Tombstone two Skeletons instead of the Tomb Queen.
- Vines bring no flyer down. Mother Witch and Goblin Curse turn nobody into a pig or a goblin. The
  Goblin Machine fires no rocket, and the Ronin parries nothing. The Skeleton King collects no
  souls. The Suspicious Bush hides nobody. The Mega Knight does not jump. The Monk's third blow is
  like his others: in the game it does 420 instead of 140 and throws whom it hits 1.8 tiles back,
  heavy ones too. The Electro Dragon has a circle instead of a chain. The Little Prince does not
  shoot faster the longer he shoots.
- An evolution differs from its card only in numbers: no Knight's shield, no Hunter's net, no
  Skeletons that multiply.
- Which copy of a card is the evolved one (every third or so) is not counted: a deck holds
  either the card or its evolution.

**Coarser than the game**

- Shots of units and towers hit at once; only thrown spells and the Executioner's axe take time.
  A boulder rolls 2.8 tiles a second in the game, and one can step aside.
- A pushed or hooked troop is moved in one step and then stands still, instead of sliding. For
  that time it counts as frozen, also in what the networks see.
- Units do not push each other aside by their mass. Whoever goes only for buildings walks through
  enemy troops, a Hog Rider as well as a Golem, so that a body in the way no longer ends a ram's
  charge. The last of a big swarm may wait behind the others at a tower.
- Who walks into a Poison, an Earthquake or a Rage notices it up to half a second later. A unit
  has one slow at a time, the strongest.
- The Goblin Giant's throwers fight only after his fall. The units of a card come at once, in the
  game 0.1 to 0.2 s apart.
- The simulator lets a card be placed on top of a building. Live play does not, as the real game
  refuses the tap.
- A unit that a card brings has the level that its own name has in the level file
  (`configs/card_levels.yaml`), not the level of the card that brings it. A level given for a card
  counts for its evolution, not for its hero.
- At level 1, where training runs, 4% of all pairs of cards and towers need one hit fewer than at
  level 11, almost always where it takes five or more. Level 1 has no fractions to lose.
- Units turn at once, and Clone's copies wait for the normal second before they act. Healing
  comes at once, in the game over a second. A Phoenix's egg can be aimed at from the first moment,
  in the game only after 0.3 s.

**Numbers without a source.** Goblin Machine, Suspicious Bush, Goblin Curse, Vines, Ronin, Little
Prince, Boss Bandit and Goblinstein are not in the table. What Supercell's pages and deckai.app name
of them is in, the rest is estimated: when most of them hit first, how wide they are, and all of the
Suspicious Bush. (In the game it has 81 health, nobody sees it, and at a building Goblins with 256
damage jump out of it.) Little Prince's health is from
[an article of November 2023](https://mobilematters.gg/clash-royale/clash-royale-little-prince)
and still the same on deckai.app. Royal Delivery and Barbarian Barrel have no share for towers
anywhere and keep 35%. The Rascal Girls stand behind the Boy, but how far no page says.

**The bots** became better on the same day. They had never played Balloon, Golem, Lava Hound, Ram
Rider, Royal Giant or Royal Hogs, and had thrown their cheapest spell at empty ground to get at the
next card. With equal decks the new ones win 53 of 70 matches against the old. They still aim a
spell at where somebody stands when they play it; those that walk may be gone when it lands.

---

## Keeping the numbers right

`scripts/sync_card_stats.py` compares `configs/cards.yaml` and `heroes.yaml` with a distilled copy
of the table (`configs/reference_card_stats.json`, renewed with `--refresh`) on which it lays
Supercell's changes since (`configs/balance_changes.yaml`), and can rewrite them with `--apply`. It
leaves alone what it cannot compare: spells with an effect of their own, and cards whose row
describes something else than ours (huts, Furnace, Skeleton Barrel). The tests hold these numbers.

**When Supercell changes numbers again:** put each into `balance_changes.yaml`, with the month and
its page, and into the card file. `tests/test_balance_changes.py` says what the simulator does not
load yet, and what does not come out at level 11 as the page has it.

Three rules that cost time once:

- **The splash of a ranged unit is on its projectile**, not on the unit, and counts only if the
  projectile's `aoe_to_ground` or `aoe_to_air` is set. Otherwise it is the size of the shot.
- **A zero is a mapping failure, not data.** Rows that only deliver something have no damage of
  their own. The script refuses to write a zero into health, damage, hit speed or count.
- **A missing `crown_tower_damage_percent` is not "no reduction".** It is unknown.

Earlier changes of the rules: 31 July 2026 (211 numbers taken from the table), 30 December 2026
(swarms get going). Win rates from before each of them are not comparable either.

## What to do next

1. **Real-match error analysis.** Once live play runs a `human`-tier policy end to end, log where
   the simulator expected something else than what happened. That should decide the next round of
   this list.
2. **Supercell's changes of every new month**, and the abilities, as far as numbers for them can be
   read somewhere: 17 of the 70 ladder decks hold a hero or champion.
3. **Flight time of shots**, as far as matches show that it matters.

Tests: `tests/test_levels.py`, `test_sync_card_stats.py`, `test_balance_changes.py`,
`test_heroes_evolutions.py` (numbers),
`test_targeting.py`, `test_collision.py`, `test_timing.py`, `test_mechanics.py`, `test_hits.py`
(troops), `test_spells.py`, `test_spell_effects.py`, `test_formation.py` (spells),
`test_spawners.py`, `test_win_conditions.py`.
