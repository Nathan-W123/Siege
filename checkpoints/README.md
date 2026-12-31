# Trained checkpoints

| File | Observation tier | Use |
|---|---|---|
| `human_live.pt` | `human`: only what a player can see | live play loads this one |
| `full_pool_60m.pt` | `full`: also the opponent's exact elixir | simulator only, live play refuses it |

Both learned the decks of `configs/ladder_decks.yaml` with every card at level 1.

## `human_live.pt`

It started as a copy of `full_pool_60m.pt` with the opponent's elixir cut out. Then it
trained on in the simulator with the screen reader's typical errors mixed into what it
sees: missed and made-up units, wrong cards and sides, shifted positions.

Measured in the simulator, every card at level 1. "The reader's errors" are the mistakes
that were measured on recorded matches (`docs/VISION.md`), as often and as lasting as
there. A draw counts as half a win; in brackets the 95% range.

| Player | Wins against the 4 scripted bots, 100 matches |
|---|---|
| `human_live.pt`, seeing everything exactly | 69% (59–77) |
| `human_live.pt`, with the reader's errors | 67% (57–75) |
| `human_live.pt`, with the errors of the old colour-based reader | 22% (15–31) |
| `full_pool_60m.pt`, seeing everything exactly | 73% (64–81) |
| the first card it can pay for, always in the middle, as `dynamic_slots` plays | 12% (7–19) |
| the same, always at the left bridge | 32% (24–42) |
| the same, always at the right bridge | 72% (63–80) |

Someone who only ever plays at the right bridge does as well against these bots, so this
table says little about strength. Direct matches with the same deck on both sides say
more. `human_live.pt`, with the reader's errors, won:

| Against | Wins |
|---|---|
| `full_pool_60m.pt`, seeing everything exactly | 52% of 60 (40–64) |
| always in the middle | 97% of 20 |
| always at the left bridge | 75% of 20 |
| always at the right bridge | 100% of 20 |

[`docs/LIVE_WORKFLOW.md`](../docs/LIVE_WORKFLOW.md) says how to play with it and how to
train it on with your own deck.

## `full_pool_60m.pt`

The weights of `my_run` after about 60M steps on the `full_pool` stage.

Its benchmark, 50 matches against each of 4 opponents with the `training_mirror` deck,
on two earlier versions of the simulator:

| Opponent | 13 July 2026 | 31 July 2026 | Change |
|----------|-----:|-----:|-----:|
| Control  | 100% | 96% | -4% |
| Siege    | 100% | 92% | -8% |
| Rusher   |  72% | 56% | -16% |
| Beatdown |  80% | 54% | -26% |
| **Overall** | **88%** | **74%** | **-14%** |

The policy is the same in both columns; the simulator got harder and more realistic.
In between, the engine gained body collision with obstacle steering, per-card deploy
times, real freeze/rage/tornado/poison/clone effects, and unit mechanics (charge,
ramp-up, death spawns, stun).

**Neither column is a current figure.** In December 2026 the simulator changed again:
cards may now be placed only where the real game allows it (`docs/SIM_FIDELITY.md`). Two
win rates can be compared only when both were measured with the same version, so measure
again before you compare.

Raw reports: `artifacts/benchmark_report.json` (13 July),
`artifacts/benchmark_full_pool_60m_newphysics.json` (31 July).

## Measure or train on

```bat
python -m src.eval --checkpoint checkpoints/full_pool_60m.pt --matches 50
python -m src.agent.train --run continue --stage full_pool --resume checkpoints/full_pool_60m.pt --seed 0 --global-step-start 60000000
```

`--global-step-start` matters when you resume: the reward and entropy schedules follow
the global step, so without it both restart from step 0 on a network that is already
deep into training.

## Regression gate (`checkpoints/best/`)

```bat
python -m src.eval.regression --candidate checkpoints/full_pool_60m.pt --matches 50
```

The first run copies its candidate to `checkpoints/best/model.pt` and its win rates to
`scores.json` next to it. Every later candidate must come within 5 points of them against
every opponent; then it becomes the new best. If not, the command exits with 1, so it can
guard a training pipeline.

The folder is not in the repository, so set the bar with a policy you trust first. Set it
again (delete the folder) whenever the simulator changes.
