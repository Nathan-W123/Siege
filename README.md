# CR Bot

A reinforcement learning agent that learns to play Clash Royale entirely inside a custom battle simulator. This is an educational RL project — not a real-game bot.

**Current phase:** simulator, scripted opponents, eval reporting, and training infrastructure. The PPO agent is next.

---

## What it does

| Component | Status | Description |
|-----------|--------|-------------|
| Battle simulator | ✅ | Config-driven engine (`src/simulator/`) |
| UC-tier scripted bots | ✅ | Rusher, control, siege, beatdown heuristics |
| Deck pools & generation | ✅ | Ladder meta pool, adaptive builder, focused rotation |
| **Training reports** | ✅ | W/L, win rate, matchups, card usage, TensorBoard |
| Heroes & evolutions | ✅ | Config-driven; abilities + deck rules |
| PPO agent | ✅ | Masked factored policy + league self-play (`src/agent/`) |
| Observation tiers | ✅ | `full` / `human` / `restricted` (`src/agent/obs_layout.py`) |
| Domain randomization | ✅ | Detection errors in training, for either side's units (`src/agent/obs_noise.py`) |
| Teacher→student distillation | ✅ | Privileged teacher, live-legal student (`src/agent/distill.py`) |
| Learning by example | ✅ | From a teacher that tries every move out on a copy of the match (`src/agent/learn.py`) |
| Opponent tracker | ✅ | Derives opponent elixir + cycle from observed play (`src/agent/opponent_tracker.py`) |
| Screen reading | ✅ | Units, cards, sides, health, towers and the hand from captures (`docs/VISION.md`) |
| Inference-time search | ✅ | Sim-only rollout search (`src/agent/search.py`) |
| Population-based training | ✅ | Hyperparameter search on the frozen benchmark (`src/agent/pbt.py`) |
| 3D network viewer | ✅ | Live WebGL view of the policy while it trains or plays (`src/viz/`) |
| Card levels | ✅ | Train with the level differences between your own cards (`configs/card_levels.yaml`) |
| **Policy-driven live play** | ✅ | A trained checkpoint drives the bridge (`src/live/bridge.py`) |

---

## Quick start

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) or pip

### Install

In the Command Prompt (`cmd`), in the folder of the repository:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -e . pytest
```

### Live Windows desktop bridge

`src.live` watches a Clash Royale match that is already running on this Windows
desktop and plays in it. It does not start matchmaking, and it sees only screen
pixels, not simulator state. Keep the game window visible and unobscured.
[`docs/LIVE_WORKFLOW.md`](docs/LIVE_WORKFLOW.md) goes through the setup step by step.

Copy [`configs/live_play.example.yaml`](configs/live_play.example.yaml) to
`configs/live_play.yaml` and set `decision_mode` there:

| Mode | What it plays |
|---|---|
| `policy` | a trained checkpoint reads the screen and chooses card and tile ("Playing your own deck live" below) |
| `dynamic_slots` | the first slot in `slot_priority` whose card looks bright, always at `dynamic_target`. It does not know which card that is, so choose a place that is safe for all of them. The example starts with this mode, which needs no trained weights |
| `known_deck` | a preset deck at preset places, if the match deals the cards exactly in the configured order |

The example uses `desktop_capture: window`: it finds the visible window whose title
contains `window_title` and scales all coordinates to its size, so you can move and
resize the window. If your title does not include `Clash Royale`, change `window_title`
to a distinctive part of it.

This only logs what it would play:

```bat
python -m src.live
```

Once that makes sense, let it click:

```bat
python -m src.live --armed
```

To use the prior Android bridge instead, set `transport: adb` and supply an
`adb_path` (and optionally `device_serial`) in the same configuration.

### Run tests

```bash
pytest tests/ -q
```

### Run benchmark + print report

Pits a bot against the **frozen benchmark suite** (rusher, control, siege, beatdown) and prints a full report:

```bash
python -m src.eval --agent-bot control --agent-deck control --matches 20
```

Example output:

```
=== Training Report: benchmark_control ===
Matches: 80  |  W 42  L 35  D 3
Win rate: 54.5%  |  W/L ratio: 1.20
Avg crowns: 1.12 for  0.98 against
Avg match: 145.3s  |  Elixir spent: 38.2  leaked: 1.40
Card usage entropy: 2.01 nats

--- vs Opponent Deck ---
  beatdown          12W    8L  WR  60.0%  W/L 1.50
  control           10W   10L  WR  50.0%  W/L 1.00
  ...
```

Export JSON or log to TensorBoard:

```bash
python -m src.eval --agent-bot rusher --agent-deck rusher --matches 50 --json runs/report.json --tensorboard runs/tb --step 100000
tensorboard --logdir runs/tb
```

---

## Start training

Activate the venv, then launch PPO from the first curriculum stage (`one_lane`):

```bash
.venv\Scripts\activate
python -m src.agent.train --run my_run --stage one_lane --seed 0
```

Useful flags:

| Flag | Default | Purpose |
|------|---------|---------|
| `--run` | `run1` | Run name; logs go to `runs/<run>/`, checkpoints to `checkpoints/<run>/` |
| `--stage` | first stage | Curriculum stage (`one_lane`, `full_arena`, `full_pool`, …) |
| `--auto` | off | Run all curriculum stages in sequence |
| `--steps` | `ppo.total_steps` (3M) | Per-stage environment-step budget |
| `--n-envs` | `8` | Parallel envs (see `configs/training.yaml`) |
| `--bc-init` | — | Warm-start from a BC checkpoint (`python -m src.agent.bc`) |
| `--resume` | — | Continue from a saved `.pt` checkpoint |

Quick smoke run (~30s):

```bash
python -m src.agent.train --run smoke --stage one_lane --steps 4096 --n-envs 2 --seed 0
```

Monitor training:

```bash
tensorboard --logdir runs/my_run/tb
```

Outputs:

- `runs/<run>/train_log.csv` — per-rollout metrics (win rate, entropy, losses)
- `runs/<run>/eval_log.csv` — periodic eval vs scripted bots
- `runs/<run>/tb/` — TensorBoard scalars
- `runs/<run>/latest.pt` and `final.pt` — policy checkpoints
- `checkpoints/<run>/pool/` — league snapshots for self-play stages

Optional BC bootstrap before PPO:

```bash
python -m src.agent.bc --matches 150 --out checkpoints/bc_init.pt
python -m src.agent.train --run my_run --stage one_lane --bc-init checkpoints/bc_init.pt
```

### Learning by example

PPO has to come upon every good move by chance and hears only at the end of a match whether it
was one. This command teaches a policy what to do in each situation:

```bash
python -m src.agent.learn --config configs/training_human.yaml --minutes 240 --out checkpoints/mine.pt
```

It first learns from a scripted bot. Then the teacher takes over (`src/agent/lookahead.py`): it
plays some 16 moves on for twelve seconds, each on its own copy of the match, and grades how they
came out. The policy learns to see at a glance what the teacher finds by trying. In live play it
gets the same help: its move is tried out against others before one is played
(`look_ahead` in `configs/live_play.yaml`).

| Option | Default | |
|---|---|---|
| `--minutes` | 120 | how long to learn; Ctrl+C ends it earlier and saves |
| `--resume` | | goes on with a policy and leaves the lessons from the bot out |
| `--deck` | | a deck from `configs/decks.yaml` that one side always has |
| `--workers` | all cores but one | processes that play the matches; no GPU needed |

Once a minute it saves the policy and prints how often it would have played the teacher's card in
matches that it does not learn from. Then see how it plays against the scripted bots:
`python -m src.eval --checkpoint checkpoints/mine.pt`.

---

## Observation tiers

What the policy is allowed to read is a scope decision, not a tuning knob —
see CLAUDE.md, "On-Screen Visual Perception". Pick one with a training
config; the tier is stored in the checkpoint.

| Tier | Spatial grid | Own hand/elixir | Opponent elixir | Config | Live-legal? |
|------|--------------|-----------------|-----------------|--------|-------------|
| `full` | real | yes | **yes** | `configs/training.yaml` | No — simulator/critic only |
| `human` | real | yes | no | `configs/training_human.yaml` | **Yes — the live-play target** |
| `restricted` | zero-filled | yes | no | `configs/training_restricted.yaml` | Yes (fallback: no vision) |

```bash
python -m src.agent.train --run human1 --config configs/training_human.yaml --stage full_pool
```

The scalar widths are *not* ordered by tier (`restricted` is 18 wide,
`full` is 17): restricted drops opponent elixir but adds four per-tower alive
flags. Always go through `obs_layout.scalar_dim_for`. The old
`use_spatial: true|false` key still works as a tier alias so existing
checkpoints keep loading.

### Domain randomization

`human`/`full` training observations can be degraded to resemble real
detections — positional jitter (applied in tile space, before grid binning),
missed detections, false positives, identity confusion, occlusion, and
capture lag. Own hand, own elixir and all towers are read reliably and are
never perturbed. Configure under `obs_noise:` (see
`configs/training_human.yaml`). Applied during training only, so benchmark
numbers stay comparable.

Live play finds both sides' units with the same detector, so that config also
sets `own_units: true` (the same errors on our own units), `p_side_flip` (a unit
reported for the wrong side), `hide_spells: true` and `hide_timers: true` (the
detector reports neither spells nor who is still being placed or frozen).
`python -m src.training.vision.evaluate` measures the rates from `jitter_tiles`
to `p_side_flip` for whatever detector you have. The others are guesses.

### Teacher → student distillation

Train a strong `full`-tier teacher, then distil it into a `human`-tier
student on states the **student** visits, with the KL weight annealing to
zero:

```bash
python -m src.agent.distill --teacher checkpoints/full_pool_60m.pt --run human_distill --stage full_pool --config configs/training_human.yaml
```

`--from-teacher` starts the student as a copy of the teacher without the inputs
that only the teacher may see, so it plays well from the first step and only
has to get used to the missing input and to detection errors. The teacher is
always asked about the undistorted arena.

### Set-based unit encoder

`network.use_set_encoder: true` swaps the CNN-over-grid for a
permutation-invariant deep-sets encoder over the entity list, keeping exact
positions and per-unit identity that the 2x2-tile grid throws away.
`configs/training_human.yaml` uses it: with the same examples it got closer to the
teacher than the grid did, and it takes a fifth of the computing time. Compare
two networks on the frozen benchmark, not on self-play win rate.

### Inference-time search (simulator only)

`src.agent.search.SearchBot` wraps a policy with rollout search over its
top-k masked actions. Too slow for the 0.5s live cadence; use it for a
stronger sim agent and as a distillation teacher.

### Population-based training

`src.agent.pbt` searches PPO hyperparameters and reward weights. Fitness
comes from the frozen benchmark only — `PBTPopulation.record` rejects any
other source, because self-play win rate trends to 50% by construction.
Needs many concurrent runs to be worthwhile.

---

## Training reports

Reports track what the agent (or stand-in bot) learns over time.

### Metrics collected per match

- **Win / loss / draw** and **win rate**
- **W/L ratio** (wins ÷ losses)
- **Crowns** scored vs conceded
- **Match duration** and **elixir** spent / leaked
- **Card usage** counts and **entropy** (strategy diversity)
- Breakdowns by **opponent deck**, **opponent bot**, and **agent deck**
- **Matchup matrix** (your deck × their deck)
- **Weak matchups** flagged when WR < 50% over 3+ games

### Using the reporter in code

```python
from src.bots.registry import get_bot
from src.decks.catalog import DeckCatalog
from src.training.session import run_episodes, run_focused_training

catalog = DeckCatalog()
bot = get_bot("rusher", catalog=catalog, deck_name="rusher")

# Random ladder-meta opponents
reporter = run_episodes(bot, n_episodes=100, stage="full_pool", seed=0)

# Focused rotation: beat each ladder deck in sequence, adaptive agent deck
focused = run_focused_training(bot, max_episodes=500, stage="focused_ladder", seed=0)
print(focused.summary())
focused.export_json("runs/focused_training.json")
```

When the RL agent lands, call `TrainingReporter.record()` or `record_report()` after each episode — same API.

### What to watch during training

| Signal | Good sign | Bad sign |
|--------|-----------|----------|
| Win rate vs benchmark bots | Trending up | Flat or falling |
| Self-play win rate | ~50% (expected) | Don't use as sole metric |
| Card entropy | Stable or rising | Collapsing → mode collapse |
| Per-deck WR | Balanced across archetypes | One deck at 90%, others at 30% |

---

## Deck system

### Ladder meta opponents (`configs/ladder_decks.yaml`)

70 curated Ultimate Champion decks sourced from RoyaleAPI TopRanked (7d) and Season 81 leaderboard data (March–April 2026). Each deck has a name, archetype tag, and 8 cards. The `ladder_top50` pool is auto-built from this file and is the default opponent pool in `configs/training.yaml`.

### Focused rotation curriculum

`run_focused_training()` plays matches against **one fixed ladder deck at a time**. The agent advances to the next deck after:

- **X wins** vs the current deck (`focused_rotation.wins_per_deck`), or
- **min matches** with per-deck win rate above `min_win_rate_per_deck`

After cycling through all ladder decks, training stops when overall win rate reaches **`target_win_rate` (Y)**; otherwise the cycle restarts.

Config (`configs/training.yaml`):

```yaml
focused_rotation:
  wins_per_deck: 5
  target_win_rate: 0.65
  min_matches_per_deck: 10
  min_win_rate_per_deck: 0.55
```

### Adaptive agent deck builder

During focused training the agent does **not** use a fixed deck. `AdaptiveDeckBuilder` tracks per-card performance (win rate when played, crowns, elixir efficiency) and rebuilds an 8-card deck by picking the best card in each role category (`configs/card_categories.yaml`):

- win condition → spell → building → cycle → support → swarm → air → heavy
- Max 1 hero and 1 evolution per deck

Rebuild triggers (`adaptive_deck` in `training.yaml`):

- Every `rebuild_every_matches` games, or
- When win rate plateaus over `plateau_window` matches

Card scores are exported in JSON reports under `card_scores`.

---

```
configs/
  cards.yaml          # Card stats (balance lives here)
  balance_changes.yaml # What Supercell changed since the public card table
  ladder_decks.yaml   # Top UC ladder meta decks (~70)
  card_categories.yaml # Roles for adaptive deck builder
  decks.yaml          # Named decks + pools
  deck_templates.yaml # Procedural deck generation
  arena.yaml          # Arena geometry & clock
  curriculum.yaml     # Training stages (incl. focused_ladder)
  training.yaml       # PPO hyperparams, focused rotation, adaptive deck
  eval.yaml           # Frozen benchmark opponents

src/
  simulator/          # Battle engine
  bots/               # Scripted UC-tier opponents
  decks/              # Catalog, sampling, adaptive builder, deck search
  training/           # Opponent sampling, focused curriculum, sessions
  agent/              # Policy network, learning by example, PPO, BC, league, Gym env adapter
  eval/               # Reports, benchmarks, TensorBoard

tests/                # Unit + integration tests
```

---

## Training pipeline

1. **Imitation bootstrap (optional)** — `python -m src.agent.bc` from scripted bot rollouts
2. **Learning by example** — `python -m src.agent.learn`; quickest way to a policy that plays sensibly
3. **PPO self-play** — `python -m src.agent.train`; league of past checkpoints in self-play stages
4. **Eval discipline** — always benchmark against frozen bots in `configs/eval.yaml`

Opponents train at **Ultimate Champion** tier: elixir discipline, counter-play, spell value, archetype offense.

Curriculum stages (`configs/curriculum.yaml`):

1. `one_lane` — single lane, small deck, UC scripted bots
2. `full_arena` — full map, mirror deck, self-play mix
3. `full_pool` — both sides sample from ladder meta pool
4. `focused_ladder` — focused rotation vs one ladder deck at a time + adaptive agent deck

---

## Heroes & evolutions

The simulator supports CR-style **heroes** and **evolutions** via config:

| Feature | Config | Rules |
|---------|--------|-------|
| **Heroes** | `configs/heroes.yaml` | Heroes and champions; ability charges on arena and fires by itself at full charge, once per hero (Boss Bandit: twice) |
| **Evolutions** | `configs/evolutions.yaml` | Loaded as `{base}_evo` cards with stat overrides |

**Hero abilities** (simplified): `dash` (leap + burst damage), `spawn` (summon troops), `damage_buff` (temporary attack boost).

**Evolution examples:** `knight_evo`, `musketeer_evo`, `skeletons_evo`, `zap_evo`, etc.

Deck validation enforces the game's slots: one evolution, one hero or champion, and one more of either, and never a card together with its evolution. Archetype decks (`rusher`, `control`, etc.) already include a hero and evolution each.

---

## Configuration

Key files — edit YAML, not code, for balance and training tweaks:

- **`configs/cards.yaml`** — HP, damage, cost, range
- **`configs/heroes.yaml`** — hero troops and abilities
- **`configs/evolutions.yaml`** — evolution stat overrides
- **`configs/decks.yaml`** — deck lists and pools
- **`configs/ladder_decks.yaml`** — UC meta opponent decks
- **`configs/card_categories.yaml`** — adaptive builder role mapping
- **`configs/training.yaml`** — PPO settings, `focused_rotation`, `adaptive_deck`
- **`configs/eval.yaml`** — benchmark roster (never delete opponents)

---

## Playing your own deck live

[`docs/LIVE_WORKFLOW.md`](docs/LIVE_WORKFLOW.md) is the whole path on Windows, from a
fresh clone to the first armed match. It has not run against the real game yet, only on
recorded matches and made-up screens. In short:

1. Set `my_deck` in `configs/decks.yaml` to your eight cards. `checkpoints/human_live.pt`
   plays as it is, and gets better at your deck by training on:

   ```bat
   python -m src.agent.learn --deck my_deck --resume checkpoints/human_live.pt --out checkpoints/my_deck.pt
   ```

2. Set `decision_mode: policy` and `deck` in `configs/live_play.yaml`. With a match open,
   find the arena, take pictures of your cards, and check what is read:

   ```bat
   python -m src.live --calibrate
   python -m src.live --enroll-hand
   python -m src.live --diagnose
   ```

3. Watch it decide without tapping, then arm it. To play what you trained yourself, add
   `--checkpoint checkpoints/my_deck.pt`.

   ```bat
   python -m src.live
   python -m src.live --armed
   ```

The bridge reconstructs a *shadow engine* from perception
(`src/live/bridge.py`) and reuses the simulator's own observation encoder and
action masking, so the policy sees exactly the action space it trained on
rather than a re-implementation that could drift. A `full`-tier checkpoint is
refused — it reads opponent elixir, which no player can see. The hand is read
off the screen, card by card. A card that matches no picture is worked out from the
order in which the cards go round, and not played when that is impossible. While the
elixir cannot be read, nothing is played: it may be another screen, where a tap could
press anything.

### Card levels

Training runs at level 1 unless the command has
`--card-levels configs/card_levels.yaml`. That is fine as long as all your cards and your
King Tower have about the same level, because only the differences between levels change
who wins: one level is about 10% more health and damage, wherever it starts. If yours
differ, enter them in that file counted from your lowest (it says how) and add the option.
Levels are stored in the checkpoint; live play and `--resume` read them from there. The
numbers come from the real per-level tables, not from a flat 10%.

---

## Arena perception

Reading the rendered arena is in scope: a human sees troops by looking at the
display, so a vision system that reads them replicates ordinary perception.
Memory reading and packet inspection remain out of scope — see "Live-play
scope" below and CLAUDE.md.

- **`src/live/learned/`** — two small networks and what surrounds them. One
  finds units, health bars and tower bars in the arena, the other names each
  unit, says whose it is, and throws out what is no unit. What it reads, how
  well, and how to train it: [`docs/VISION.md`](docs/VISION.md).
- **`src/live/hand.py`** — the four cards in hand and the next one, compared
  with pictures of your own eight cards.
- **`src/live/homography.py`** — pixel↔tile mapping, in both directions:
  pixel→tile for perception, tile→pixel so a trained policy can deploy anywhere
  instead of at one fixed configured point. `python -m src.live --calibrate`
  finds the anchors. Degenerate or inconsistent anchors are rejected at config
  load, not mid-session.
- **`src/live/vision.py`** — the elixir bar and the match indicator, and, for
  running without the networks, units found by the tint of their health bars.
  On recorded matches that finds about a third of the units and makes up many
  more than there are.
- **`src/live/identify.py`** — card identity by template matching, from before the
  networks. Live play does not use it.
- **`src/agent/opponent_tracker.py`** — opponent elixir and hand, *derived*
  from observed play (start value + known regen + observed card costs, and
  the deterministic 8-card cycle) rather than read. It consumes only what
  perception reported and never touches engine state, so it is wrong exactly
  when perception was wrong — the same failure mode a human has. Live play does
  not use it yet, because the `human` tier has no input for it.

The networks' weights and annotated frames are not bundled; `docs/VISION.md`
says why and how to get them. `tests/live_frames.py` documents the format of
frame fixtures and generates a synthetic one; drop real annotated captures into
`tests/fixtures/live/` and the test suite picks them up automatically.

---

## 3D network viewer

`src/viz/` serves a WebGL view of the policy network — the real one, derived
from the module tree, so it changes when `use_set_encoder`, `use_recurrence`
or `critic_tier` change. A terminal pane underneath carries the same output
the process prints.

```bash
python -m src.viz --mode training
python -m src.viz --checkpoint checkpoints/full_pool_60m.pt
```

The first shows a new network while it learns, the second a trained one while it plays.

Then open <http://localhost:8770>. Drag to orbit, right-drag or shift-drag to
pan, wheel to zoom, `WASD`/`QE` to fly, `R` to reframe, `F` to toggle labels.

To watch a **real** run rather than the self-contained sources above, attach
the viewer to the process doing the work:

```bash
python -m src.agent.train --run r1 --stage full_pool --viz-port 8770
python -m src.live --config configs/live_play.yaml --checkpoint ckpt.pt --viz-port 8770
```

Two signals drive the picture, and they mean different things:

| Signal | Shows | Drives |
|--------|-------|--------|
| **activation** | what fired on the last forward pass | travelling pulses along edges, node flare |
| **reveal** | how far each unit's weights have moved *since the viewer attached* | node size and opacity |

**The network does not grow while training** — the architecture is fixed at
construction. What grows is how much of it has demonstrably *changed*:
`reveal` is monotonic, so an untrained net starts as a faint skeleton and
fills in, and a unit whose weights never move stays dark. Because movement is
measured from attach, a loaded checkpoint starts at zero; `maturity`
(weight-norm dispersion) is sent alongside so a trained network still renders
as one.

Two deliberate simplifications, both stated in the UI: layers wider than 48
units are drawn with 48 evenly spaced **real** units, and edges are the 3
strongest incoming weights per drawn node — a 256x256 layer pair is 65k lines
and renders as a grey slab.

The server binds to loopback and is off unless asked for; with no viewer
attached the telemetry calls in the training loop are no-ops. Add `?snapshot`
to the URL to hold the last frame and drop the stream, which is what makes
the page capturable by screenshot tools.

---

## Simulator fidelity

`docs/SIM_FIDELITY.md` is the audit of where the simulation diverges from
real Clash Royale, what was fixed (charge mechanics, inferno ramp-up, stun
resetting wind-ups, death spawns/damage, tunnelling, obstacle steering,
continuous tornado pull, persistent rage zones), and what was deliberately
left alone and why.

### Card stats

`configs/cards.yaml` holds every card with the numbers of **the first level it has in
the game**: a Common at level 1, a Rare at 3, an Epic at 6, a Legendary at 9, a Champion
at 11. The loader takes all of them, like the towers of `configs/arena.yaml`, to one
common level: level 1, unless the command names other levels (see "Card levels").

Keep it honest with:

| Command | |
|---|---|
| `python -m scripts.sync_card_stats` | shows card by card what differs from the real table |
| `python -m scripts.sync_card_stats --apply` | rewrites the fields that can be compared |
| `python -m scripts.sync_card_stats --refresh` | downloads the table again |

The reference (`configs/reference_card_stats.json`) is a vendored
distillation of [RoyaleAPI's `cr-api-data`](https://github.com/RoyaleAPI/cr-api-data)
mirror of Supercell's card table, made in autumn 2023. What Supercell has
changed since stands in `configs/balance_changes.yaml`, with the page of each
change, and is laid over it. `--apply` rewrites health, damage, hit speed,
speed, count, ranges, body and splash of units, and damage, radius and tower
share of spells. What does not describe the same thing in both tables it leaves
alone ("Keeping the numbers right" in [`docs/SIM_FIDELITY.md`](docs/SIM_FIDELITY.md)).

**Any `--apply` is a balance change.** Re-establish the baseline afterwards,
because every earlier win rate was measured against different physics:

```bash
python -m scripts.rebenchmark --matches 40
```

---

## Live-play scope

The optional live bridge uses screen capture and calibrated clicks only. It
does not start matchmaking, read game memory, or access network traffic.

---

## License

Personal / educational project.
