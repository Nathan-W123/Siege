"""Teach a policy by example.

Self-play (`train.py`) has to come upon every good move by chance, and learns only at the end
of a match whether it was one. Here somebody says for each situation what he would do:

1. *First lessons*: a scripted bot. That costs next to nothing, and it plays sensibly.
2. *The teacher*: `Lookahead`, which tries some 16 moves out on a copy of the match. It plays
   much better than that bot but needs a tenth of a second for each decision, so the policy
   learns to see at a glance what it finds by trying.

The policy soon plays most of the matches itself, against itself, the bots and the teacher, and
so learns what to do in the situations that it gets itself into. It sees the board with the
errors of the screen reader (`obs_noise:` in the config); the teacher sees it as it is.

    python -m src.agent.learn --config configs/training_human.yaml --minutes 120 --out checkpoints/mine.pt

`--resume FILE` goes on with a policy and leaves the first lessons out; `--deck NAME` teaches
one deck of configs/decks.yaml against all others. Ctrl+C ends it early and saves.
"""
from __future__ import annotations

import argparse
import copy
import os
import queue as queues
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from src.agent import masking, obs_layout
from src.agent.lookahead import (
    DECISION_TICKS,
    WAIT,
    Choice,
    Lookahead,
    action_of,
    cell_at,
    play,
)
from src.agent.network import (
    N_CELLS,
    PolicyNetwork,
    make_network,
    masks_to_tensors,
    obs_to_tensors,
)
from src.agent.obs_noise import ObservationNoise, ObsNoiseConfig
from src.agent.selfplay import (
    checkpoint_card_levels,
    default_card_names,
    load_checkpoint,
    save_checkpoint,
)
from src.bots.registry import get_bot
from src.decks.catalog import DeckCatalog
from src.simulator.cards import load_arena, load_cards
from src.simulator.constants import HAND_SIZE, PLACE_COLS, MatchResult, Side
from src.simulator.engine import BattleEngine
from src.simulator.levels import CardLevels, describe, load_card_levels, scale_arena, scale_cards
from src.training.config import load_training_config

BOTS = ("generic", "rusher", "control", "siege", "beatdown")
MOST = 24                   # options that an example has room for
WAITS_KEPT = 0.2            # of the situations in which the bot waits
LABEL_SHARE = 0.3           # of its decisions that the policy asks the teacher about
# Options that differ by this much (in healths of a princess tower) differ in how likely they
# should be by a factor of e. Where all come out alike there is little to learn.
CLOSE = 0.03
PLAIN = 0.1
DISCOUNT = 0.997            # per decision, for the value of a situation
FIRST_LR = 1e-3             # learning rate of the first lessons
RETRY = 2.0                 # seconds until the last save is tried again
# Where the scalars of all tiers but `full` say whether our left and right princess tower
# stand, and theirs.
LANES = ((-4, -3), (-2, -1))


@dataclass(frozen=True)
class Lesson:
    """What to do in one situation: options, how good each is, and what they weigh."""
    options: list[Choice]
    scores: list[float]
    card_weight: float
    place_weight: float


class BotTeacher:
    """Says what a scripted bot would do. It waits in most situations; those are thinned
    out, and the others weigh less in turn."""

    def __init__(self, rng: np.random.Generator):
        self.bot, self.rng = get_bot("generic"), rng

    def lesson(self, engine, side, also=()) -> Lesson | None:
        want = self.bot.decide(engine, side)
        if want is None:
            return Lesson([WAIT], [0.0], 1.0, 0.0) if self.rng.random() < WAITS_KEPT else None
        card = engine.players[side].hand[want.slot]
        choice = (want.slot + 1, cell_at(engine, side, card, want.x, want.y))
        return Lesson([choice], [0.0], WAITS_KEPT, 1.0)


class LookaheadTeacher:
    """Says how well every option that it tried came out."""

    def __init__(self, rng: np.random.Generator):
        self.lookahead = Lookahead(rng=rng)

    def lesson(self, engine, side, also=()) -> Lesson:
        scores = self.lookahead.scores(engine, side, also=also)
        values = list(scores.values())
        gain = min(max(values) - float(np.mean(values)), 1.0)
        weight = float(np.clip(gain / PLAIN, 0.15, 1.0))
        return Lesson(list(scores), values, weight, weight)


class Seat:
    """One side of a match: who plays it, and the examples that come out of it.

    `kind`: "policy", "bot" or "teacher". The teacher is asked in `share` of the decisions
    of the others."""

    def __init__(self, kind, side, net, card_to_id, noise, teacher, share, rng):
        self.kind, self.side, self.net, self.card_to_id = kind, side, net, card_to_id
        self.noise, self.teacher, self.share, self.rng = noise, teacher, share, rng
        self.bot = get_bot(str(rng.choice(BOTS))) if kind == "bot" else None
        self.examples: list[dict] = []

    def look(self, engine) -> tuple[dict, dict]:
        """What the policy sees and may do."""
        views = obs_layout.unit_views(engine, self.side)
        if self.noise is not None:
            views = self.noise.perturb(views, engine, self.side)
        obs = obs_layout.encode_obs(engine, self.side, self.card_to_id, self.net.config.tier,
                                    views=views, with_units=self.net.config.use_set_encoder)
        if self.noise is not None and self.noise.config.hide_spells:
            obs["spatial"][list(obs_layout.SPELL_CHANNELS)] = 0.0
        masks = masking.build_action_masks(engine, self.side)
        card = np.concatenate(([True], masks["card"] & masks["place"].any(axis=1)))
        return obs, {"card": card, "place": masks["place"]}

    def move(self, engine, step: int) -> None:
        """Decide, and ask the teacher what he would have done."""
        player = engine.players[self.side]
        if not any(player.can_afford(slot) for slot in range(HAND_SIZE)):
            return
        if self.kind == "teacher":
            if step % 2 == 0:
                lesson = self.teacher.lesson(engine, self.side)
                self.note(lesson, *self.look(engine), step)
                best = lesson.options[int(np.argmax(lesson.scores))]
                play(engine, self.side, action_of(engine, self.side, best))
            return
        seen, also = None, ()
        if self.kind == "bot":
            action = self.bot.decide(engine, self.side)
        else:
            seen, cpu = self.look(engine), torch.device("cpu")
            row = self.net.act(obs_to_tensors(seen[0], cpu), masks_to_tensors(seen[1], cpu))[0][0]
            also = ((int(row[0]), int(row[1])),) if row[0] else ()
            action = action_of(engine, self.side, also[0]) if also else None
        if self.rng.random() < self.share:
            lesson = self.teacher.lesson(engine, self.side, also)
            if lesson is not None:
                self.note(lesson, *(seen or self.look(engine)), step)
        play(engine, self.side, action)

    def note(self, lesson: Lesson, obs: dict, masks: dict, step: int) -> None:
        if all(card == 0 or masks["place"][card - 1, cell] for card, cell in lesson.options):
            self.examples.append(pack(self.net, obs, masks, lesson, step))


def board_key(net: PolicyNetwork) -> str:
    return "units" if net.config.use_set_encoder else "spatial"


def pack(net, obs, masks, lesson: Lesson, step: int) -> dict:
    """One example, as small as it gets: there are hundreds of thousands."""
    n = min(len(lesson.options), MOST)
    options = np.full((MOST, 2), -1, np.int16)
    options[:n] = lesson.options[:n]
    share = np.zeros(MOST, np.float32)
    scores = np.asarray(lesson.scores[:n], np.float64)
    odds = np.exp((scores - scores.max()) / CLOSE)
    share[:n] = odds / odds.sum()
    key = board_key(net)
    return {"board": obs[key].astype(np.float16), "cards": obs["cards"].astype(np.int16),
            "vector": obs["vector"].astype(np.float32), "card_mask": masks["card"],
            "place_mask": np.packbits(masks["place"]), "options": options, "share": share,
            "weight": np.array([lesson.card_weight, lesson.place_weight], np.float32),
            "step": step}


@dataclass(frozen=True)
class Course:
    """What the processes that play the matches need to know."""
    card_names: list[str]
    levels: CardLevels
    noise: ObsNoiseConfig
    pools: dict[str, float]     # deck pools, and how often a deck comes from each
    deck: str | None
    first_until: float          # seconds of first lessons


def draw_deck(catalog: DeckCatalog, pools: dict[str, float], rng) -> list:
    """A deck of one of the pools, every third one with some cards exchanged: nobody's deck
    has to be one of the list."""
    odds = np.array(list(pools.values())) / sum(pools.values())
    names = catalog.pool(str(rng.choice(list(pools), p=odds)))
    deck = list(catalog.resolve(str(rng.choice(names))))
    if rng.random() < 1 / 3:
        plain = [n for n in catalog.playable
                 if not (catalog.cards[n].is_hero or catalog.cards[n].is_evolution)]
        for i in rng.choice(len(deck), int(rng.integers(1, 5)), replace=False):
            held = {card.name for card in deck}
            deck[i] = catalog.cards[str(rng.choice([n for n in plain if n not in held]))]
    return deck


def play_match(net, course: Course, catalog, arena, rng, first: float) -> list[dict]:
    """The examples of one match. `first`: how much of the first lessons is over; from 1 on
    the teacher that tries things out gives them."""
    card_to_id = {name: i for i, name in enumerate(course.card_names)}
    if first < 1:       # the policy joins in when it has seen a little
        kinds = ["policy" if first > 0.4 and rng.random() < 0.6 else "bot" for _ in Side]
    else:
        pairs = (("policy", "policy"), ("policy", "bot"), ("policy", "teacher"))
        kinds = list(pairs[rng.choice(len(pairs), p=(0.5, 0.3, 0.2))])
    decks = [draw_deck(catalog, course.pools, rng) for _ in Side]
    if course.deck:
        decks[0] = catalog.resolve(course.deck)
    sides = [Side.BOTTOM, Side.TOP] if rng.random() < 0.5 else [Side.TOP, Side.BOTTOM]
    teacher, share = (BotTeacher, 1.0) if first < 1 else (LookaheadTeacher, LABEL_SHARE)
    seats = {}
    for kind, side in zip(kinds, sides):
        noise = ObservationNoise(course.noise, rng=rng) if course.noise.enabled else None
        seats[side] = Seat(kind, side, net, card_to_id, noise, teacher(rng), share, rng)
    held = dict(zip(sides, decks))
    engine = BattleEngine(held[Side.BOTTOM], held[Side.TOP], arena,
                          seed=int(rng.integers(2**31)), cards=catalog.cards)
    step = 0
    while engine.result == MatchResult.ONGOING:
        for side in Side:
            seats[side].move(engine, step)
        for _ in range(DECISION_TICKS):
            if engine.result == MatchResult.ONGOING:
                engine.tick()
        step += 1
    examples = []
    for side, seat in seats.items():
        end = (0.0 if engine.result == MatchResult.DRAW
               else 1.0 if engine.result == MatchResult.win_for(side) else -1.0)
        for example in seat.examples:
            example["value"] = np.float32(end * DISCOUNT ** (step - example.pop("step")))
            examples.append(example)
    return examples


def teach(net: PolicyNetwork, course: Course, out, seed: int, started: float) -> None:
    """Play matches for ever and hand the examples over. Runs in a process of its own; `net`
    is the policy as it was a minute ago, in shared memory."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    catalog = DeckCatalog(cards=scale_cards(load_cards(), course.levels))
    arena = scale_arena(load_arena(), course.levels)
    while True:
        over = time.time() - started
        first = over / course.first_until if course.first_until else 1.0
        examples = play_match(net, course, catalog, arena, rng, first)
        if examples:
            out.put({key: np.stack([e[key] for e in examples]) for key in examples[0]})


class Examples:
    """The newest `size` examples, as one array per field."""

    def __init__(self, size: int):
        self.size, self.fields, self.count, self.added = size, {}, 0, 0

    def add(self, new: dict[str, np.ndarray]) -> None:
        n = len(new["value"])
        if not self.fields:
            self.fields = {key: np.zeros((self.size, *value.shape[1:]), value.dtype)
                           for key, value in new.items()}
        where = (self.added + np.arange(n)) % self.size
        for key, value in new.items():
            self.fields[key][where] = value
        self.added += n
        self.count = min(self.count + n, self.size)

    def batch(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        got = {key: value[rows] for key, value in self.fields.items()}
        place = np.unpackbits(got.pop("place_mask"), axis=1)[:, :HAND_SIZE * N_CELLS]
        out = {key: torch.as_tensor(value) for key, value in got.items()}
        out["place_mask"] = torch.as_tensor(place.reshape(-1, HAND_SIZE, N_CELLS).astype(bool))
        out["board"], out["cards"] = out["board"].float(), out["cards"].long()
        out["options"] = out["options"].long()
        return out


def mirrored(batch: dict[str, torch.Tensor], which: torch.Tensor,
             net: PolicyNetwork) -> dict[str, torch.Tensor]:
    """`batch` with left and right exchanged in the rows of `which`: just as true."""
    out, m = dict(batch), which
    if net.config.use_set_encoder:
        board = batch["board"].clone()
        there = m[:, None] & (board[..., 1] > 0)
        board[..., 2] = torch.where(there, 1 - board[..., 2], board[..., 2])
        out["board"] = board
    else:
        out["board"] = torch.where(m[:, None, None, None], batch["board"].flip(3), batch["board"])
    if net.config.tier != obs_layout.TIER_FULL:
        vector = batch["vector"]
        swapped = vector.clone()
        for left, right in LANES:
            swapped[:, left], swapped[:, right] = vector[:, right], vector[:, left]
        out["vector"] = torch.where(m[:, None], swapped, vector)
    options = batch["options"]
    cell = options[..., 1]
    turned = torch.where(options[..., 0] > 0,
                         cell - cell % PLACE_COLS + PLACE_COLS - 1 - cell % PLACE_COLS, cell)
    out["options"] = torch.stack([options[..., 0],
                                  torch.where(m[:, None], turned, cell)], dim=2)
    place = batch["place_mask"]
    grid = place.view(len(place), HAND_SIZE, -1, PLACE_COLS).flip(3).reshape(place.shape)
    out["place_mask"] = torch.where(m[:, None, None], grid, place)
    return out


def losses(net: PolicyNetwork, batch: dict[str, torch.Tensor], sample: bool = True):
    """(card, place, value, same card): how far the policy is from what it was told."""
    obs = {"cards": batch["cards"], "vector": batch["vector"], board_key(net): batch["board"]}
    card, cell = batch["options"][..., 0], batch["options"][..., 1]
    share, weight = batch["share"], batch["weight"]
    want = torch.zeros(len(card), HAND_SIZE + 1).scatter_add_(1, card.clamp(min=0), share)
    feat = net.trunk(obs)
    log_card = F.log_softmax(net.card_logits(feat, batch["card_mask"]), dim=1)
    card_loss = -(want * log_card.masked_fill(want <= 0, 0)).sum(1)

    # The place is asked for one of the good cards, the likelier the better it is.
    plays = want.clone()
    plays[:, 0] = 0
    some = plays.sum(1)
    pick = (torch.multinomial(plays + 1e-9, 1).squeeze(1) if sample else plays.argmax(1))
    log_place = F.log_softmax(
        net.place_logits(feat, obs["cards"], pick, batch["place_mask"]), dim=1)
    of_pick = share * (card == pick[:, None])
    of_pick = of_pick / of_pick.sum(1, keepdim=True).clamp(min=1e-9)
    of_pick = torch.where(some[:, None] > 0.02, of_pick, torch.zeros_like(of_pick))
    told = log_place.gather(1, cell.clamp(min=0)).masked_fill(of_pick <= 0, 0)
    place_loss = -(of_pick * told).sum(1) * some

    value_loss = F.mse_loss(net.value_of(obs, feat), batch["value"])
    same = (log_card.argmax(1) == want.argmax(1)).float().mean()
    return ((card_loss * weight[:, 0]).mean(), (place_loss * weight[:, 1]).mean(),
            value_loss, same)


@torch.no_grad()
def examine(net: PolicyNetwork, held: Examples) -> str:
    """How well it does on matches that it does not learn from."""
    if held.count < 100:
        return "no matches held out yet"
    rows = np.array_split(np.arange(held.count), max(held.count // 512, 1))
    seen = np.mean([[float(x) for x in losses(net, held.batch(r), sample=False)]
                    for r in rows], axis=0)
    return (f"held out: card {seen[0]:.3f} place {seen[1]:.3f} value {seen[2]:.3f}, "
            f"same card {seen[3]:.0%}")


def learn(net: PolicyNetwork, course: Course, out: Path, minutes: float, workers: int,
          lr: float = 3e-4, batch_size: int = 512, reuse: float = 20.0, keep: int = 300_000,
          seed: int = 0, report_every: float = 60.0) -> None:
    """Learn for `minutes` from what `workers` processes play, and keep `out` up to date.

    `reuse`: how often a situation is learned from. On 32,000 of them the choices in matches
    held out got better up to about 20 times, and hardly after that."""
    pupil = copy.deepcopy(net).eval().share_memory()
    context = mp.get_context("spawn")
    inbox, started = context.Queue(maxsize=32), time.time()
    processes = [context.Process(target=teach, daemon=True,
                                 args=(pupil, course, inbox, seed * 1000 + i, started))
                 for i in range(workers)]
    for process in processes:
        process.start()

    def save() -> bool:
        try:
            save_checkpoint(net, course.card_names, out, course.levels)
        except OSError as error:        # on Windows also while another program has it open
            print(f"[learn] could not write {out}: {error}", flush=True)
            return False
        return True

    first = course.first_until > 0
    optimizer = torch.optim.Adam(net.parameters(), lr=FIRST_LR if first else lr, eps=1e-5)
    rng, examples, held = np.random.default_rng(seed), Examples(keep), Examples(8192)
    matches = steps = 0
    used, recent, reported = 0.0, [], started
    try:
        while time.time() < started + 60 * minutes:
            try:
                while True:
                    new = inbox.get_nowait()
                    matches += 1
                    (held if matches % 12 == 0 else examples).add(new)
            except queues.Empty:
                pass
            if not any(process.is_alive() for process in processes):
                raise RuntimeError("the processes that play the matches have stopped")
            if first and time.time() - started > course.first_until:
                # From here on only the better teacher counts.
                first, used = False, 0.0
                examples, held = Examples(keep), Examples(8192)
                optimizer.param_groups[0]["lr"] = lr
                print("[learn] the first lessons are over", flush=True)
            if time.time() - reported > report_every:
                reported = time.time()
                pupil.load_state_dict(net.state_dict())
                save()
                loss = np.mean(recent, axis=0).round(3).tolist() if recent else None
                print(f"[learn] {(reported - started) / 60:.0f} min, {matches} matches, "
                      f"{examples.added} situations, {steps} steps, loss {loss}; "
                      f"{examine(net, held)}", flush=True)
                recent = []
            if examples.count < batch_size or used > reuse * examples.added:
                time.sleep(0.2)
                continue
            # Half of every batch is from the newer half of what there is.
            newest = examples.added - 1 - rng.integers(max(examples.count // 2, 1),
                                                       size=batch_size // 2)
            rows = np.concatenate((newest % examples.size,
                                   rng.integers(examples.count, size=batch_size // 2)))
            batch = mirrored(examples.batch(np.sort(rows)),
                             torch.as_tensor(rng.random(len(rows)) < 0.5), net)
            card, place, value, _ = losses(net, batch)
            optimizer.zero_grad()
            (card + place + 0.5 * value).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            used += batch_size
            steps += 1
            recent.append([float(x.detach()) for x in (card, place, value)])
    except KeyboardInterrupt:
        print("[learn] stopped")
    finally:
        for process in processes:
            process.terminate()
        for _ in range(30):
            if save():
                break
            time.sleep(RETRY)
        else:
            raise OSError(f"{out} could not be written; what it has is older")
        print(f"[learn] saved {out} after {steps} steps, {matches} matches; "
              f"{examine(net, held)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="checkpoint to write, once a minute")
    parser.add_argument("--config", default="configs/training_human.yaml",
                        help="for its network, obs_noise and deck pools")
    parser.add_argument("--minutes", type=float, default=120.0)
    parser.add_argument("--first", type=float, default=None,
                        help="minutes of first lessons (default: a fifth of --minutes, "
                             "none with --resume)")
    parser.add_argument("--resume", default=None, help="checkpoint to go on with")
    parser.add_argument("--deck", default=None,
                        help="deck of configs/decks.yaml that one side always has")
    parser.add_argument("--card-levels", default=None, help="e.g. configs/card_levels.yaml")
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1),
                        help="processes that play matches (default: all cores but one)")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="learning rate once the first lessons are over")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    config = load_training_config(Path(args.config)).raw
    if args.resume:
        net, names = load_checkpoint(Path(args.resume))
    else:
        names = default_card_names()
        net = make_network(len(names), config.get("network"))
    if args.card_levels:
        levels = load_card_levels(path=args.card_levels)
    else:
        levels = checkpoint_card_levels(Path(args.resume)) if args.resume else CardLevels()
    first = args.first if args.first is not None else 0 if args.resume else args.minutes / 5
    pools = config.get("learn", {}).get("deck_pools") or {"ladder_top50": 1.0}
    course = Course(names, levels, ObsNoiseConfig.from_dict(config.get("obs_noise")),
                    pools, args.deck, 60.0 * first)
    if args.deck:
        DeckCatalog().resolve(args.deck)        # an unknown name should fail here
    print(f"[learn] {describe(levels)}; {net.config.tier} tier, "
          f"{sum(p.numel() for p in net.parameters())} weights, {args.workers} workers")
    learn(net, course, Path(args.out), args.minutes, args.workers, lr=args.lr, seed=args.seed)


if __name__ == "__main__":
    main()
