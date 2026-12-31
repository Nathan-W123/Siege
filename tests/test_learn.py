"""Teaching a policy by example."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from src.agent import learn, obs_layout
from src.agent.lookahead import WAIT, Lookahead, action_of, cell_at
from src.agent.masking import build_action_masks
from src.agent.network import make_network
from src.agent.obs_noise import ObsNoiseConfig
from src.agent.selfplay import load_checkpoint
from src.decks.catalog import DeckCatalog
from src.simulator.constants import HAND_SIZE, PLACE_COLS, MatchResult, Side
from src.simulator.engine import BattleEngine
from src.simulator.levels import CardLevels
from tests.conftest import make_engine

SMALL = {"tier": "human", "fusion_mlp": 32, "hand_mlp": 16, "conv_channels": (4,), "cnn_out": 16}
NETS = {"units": {**SMALL, "use_set_encoder": True}, "grid": SMALL}


@pytest.fixture(params=sorted(NETS))
def net(request, cards):
    torch.manual_seed(0)
    return make_network(len(cards), NETS[request.param]).eval()


def course(cards, **changes) -> learn.Course:
    settings = {"card_names": list(cards), "levels": CardLevels(), "noise": ObsNoiseConfig(),
                "pools": {"ladder_top50": 1.0}, "deck": None, "first_until": 0.0} | changes
    return learn.Course(**settings)


def seat(kind, side, net, cards, teacher=None, seed=0):
    rng = np.random.default_rng(seed)
    ids = {name: i for i, name in enumerate(cards)}
    return learn.Seat(kind, side, net, ids, None, teacher or learn.BotTeacher(rng), 1.0, rng)


def turned(engine: BattleEngine, arena) -> BattleEngine:
    """The match with left and right exchanged."""
    other = engine.copy()
    for unit in other.units:
        unit.x = arena.width - unit.x
    kinds = {"princess_left": "princess_right", "princess_right": "princess_left"}
    health = {(t.side, t.kind): t.hp for t in engine.towers}
    for tower in other.towers:
        tower.hp = health[tower.side, kinds.get(tower.kind, tower.kind)]
    return other


@pytest.mark.parametrize("side", list(Side))
def test_a_mirrored_example_is_what_the_mirrored_match_gives(cards, arena, net, side):
    engine = make_engine(cards, arena)
    engine.time = 50.0
    engine.players[side].elixir = 7.0
    engine.players[side].hand[:] = [cards[n] for n in ("knight", "fireball", "cannon", "archers")]
    for name, of, x, y in (("giant", side, 4.3, 11.0), ("musketeer", side.other, 15.2, 20.6),
                           ("cannon", side.other, 7.0, 22.0), ("minions", side, 12.4, 14.2)):
        engine.spawn_units(cards[name], of, x, y, ready_in=0.0)
    engine.towers_of(side)[1].hp *= 0.4
    engine.towers_of(side.other)[1].hp = 0.0        # so the pocket is open on one side only
    examples = []
    for match, x in ((engine, 3.0), (turned(engine, arena), arena.width - 3.0)):
        obs, masks = seat("policy", side, net, cards).look(match)
        cell = cell_at(match, side, cards["knight"], x, 9.0)
        lesson = learn.Lesson([WAIT, (1, cell)], [0.0, 0.02], 1.0, 1.0)
        example = learn.pack(net, obs, masks, lesson, 0)
        del example["step"]
        examples.append(example | {"value": np.float32(0.5)})
    store = learn.Examples(4)
    store.add({key: np.stack([e[key] for e in examples]) for key in examples[0]})
    batch = store.batch(np.arange(2))
    got = learn.mirrored(batch, torch.tensor([True, False]), net)
    for key, value in got.items():
        if key == "place_mask":     # x = 9, the middle of the middle column, counts as right
            value = value.view(2, HAND_SIZE, -1, PLACE_COLS).clone()
            assert value[1, 0, 9:].any() and not value[1, 0, 9:].all()
            value[..., PLACE_COLS // 2] = False
        if key == "board" and net.config.use_set_encoder:       # in whatever order
            value = torch.stack([row[np.lexsort(row.numpy().T.round(2))] for row in value])
        assert torch.allclose(value[0].float(), value[1].float(), atol=2e-3), key
        assert not torch.equal(batch[key][0], batch[key][1]) or key in (
            "cards", "card_mask", "share", "weight", "value"), key
    back = learn.mirrored(got, torch.tensor([True, False]), net)
    for key, value in back.items():
        assert torch.allclose(value.float(), batch[key].float(), atol=2e-3), key


def test_a_match_gives_examples_that_name_legal_moves(cards, arena, net):
    catalog, rng = DeckCatalog(), np.random.default_rng(5)
    for first in (0.0, 0.9):
        examples = learn.play_match(net, course(cards, noise=ObsNoiseConfig(enabled=True)),
                                    catalog, arena, rng, first)
        assert len(examples) > 50
        plays = 0
        for example in examples:
            place = np.unpackbits(example["place_mask"])[:HAND_SIZE * learn.N_CELLS]
            place = place.reshape(HAND_SIZE, -1)
            assert example["share"].sum() == pytest.approx(1.0)
            for (card, cell), share in zip(example["options"], example["share"]):
                if share > 0 and card > 0:
                    assert example["card_mask"][card] and place[card - 1, cell]
                    plays += 1
            assert -1 <= example["value"] <= 1
        assert plays > 10


def test_the_two_sides_of_a_match_are_told_opposite_ends(cards, arena, net, monkeypatch):
    ends = {}
    pack = learn.pack

    def spy(net, obs, masks, lesson, step):
        example = pack(net, obs, masks, lesson, step)
        example["mine"] = obs["vector"][14:16].copy()       # own and enemy princess towers
        return example

    monkeypatch.setattr(learn, "pack", spy)
    examples = learn.play_match(net, course(cards), DeckCatalog(), arena,
                                np.random.default_rng(2), 0.0)
    values = np.array([e["value"] for e in examples])
    assert values.min() < 0 < values.max()
    ahead = np.array([e["mine"][0] - e["mine"][1] for e in examples])
    last = np.abs(values) > 0.9
    ends = {np.sign(v) for v, a in zip(values[last], ahead[last]) if a > 0}
    assert ends in ({1.0}, set())       # whoever has more towers at the end has won


def test_the_teacher_that_tries_things_out_grades_its_options(cards, arena, net):
    engine = make_engine(cards, arena)
    engine.players[Side.BOTTOM].elixir = 10.0
    teacher = learn.LookaheadTeacher(np.random.default_rng(0))
    teacher.lookahead.horizon, teacher.lookahead.most = 1.0, 6
    who = seat("policy", Side.BOTTOM, net, cards, teacher)
    who.move(engine, 3)
    (example,) = who.examples
    assert 2 <= (example["share"] > 0).sum() <= 6 and example["step"] == 3
    assert example["share"].sum() == pytest.approx(1.0)
    assert 0.15 <= example["weight"][0] <= 1.0


def test_the_teacher_plays_what_it_finds_best(cards, arena, net):
    engine = make_engine(cards, arena)
    engine.players[Side.TOP].elixir = 10.0
    place = build_action_masks(engine, Side.TOP)["place"]
    best = (2, int(np.flatnonzero(place[1])[7]))

    class Sure:
        def lesson(self, engine, side, also=()):
            return learn.Lesson([WAIT, best], [0.0, 1.0], 1.0, 1.0)

    who = seat("teacher", Side.TOP, net, cards, Sure())
    who.move(engine, 1)                     # it decides once a second
    assert engine.players[Side.TOP].elixir == 10.0
    want = action_of(engine, Side.TOP, best)
    card = engine.players[Side.TOP].hand[want.slot]
    who.move(engine, 2)
    assert engine.players[Side.TOP].elixir == 10.0 - card.cost
    assert who.examples[0]["share"].argmax() == 1


def test_it_learns_what_it_is_told(cards, arena, net):
    """Whatever stands on the board, play the second card at one place: soon it does."""
    net = copy.deepcopy(net).train()
    engine = make_engine(cards, arena)
    engine.players[Side.BOTTOM].elixir = 10.0
    obs, masks = seat("policy", Side.BOTTOM, net, cards).look(engine)
    told = (2, int(np.flatnonzero(masks["place"][1])[20]))
    example = learn.pack(net, obs, masks, learn.Lesson([told], [0.0], 1.0, 1.0), 0)
    store = learn.Examples(8)
    store.add({k: np.stack([v] * 8) for k, v in (example | {"value": np.float32(1.0)}).items()})
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    torch.manual_seed(0)
    for _ in range(60):
        card, place, value, _ = learn.losses(net, store.batch(np.arange(8)))
        optimizer.zero_grad()
        (card + place + value).backward()
        optimizer.step()
    who = seat("policy", Side.BOTTOM, net.eval(), cards)
    before = engine.players[Side.BOTTOM].hand[1]
    seen = [tuple(int(v) for v in net.act(
        learn.obs_to_tensors(obs, torch.device("cpu")),
        learn.masks_to_tensors(masks, torch.device("cpu")), deterministic=True)[0][0][:2])]
    assert seen == [told] and before.name == engine.players[who.side].hand[told[0] - 1].name
    assert float(value.detach()) < 0.05


def test_only_the_good_options_count_for_the_place(cards, arena, net):
    engine = make_engine(cards, arena)
    engine.players[Side.BOTTOM].elixir = 10.0
    obs, masks = seat("policy", Side.BOTTOM, net, cards).look(engine)
    cells = np.flatnonzero(masks["place"][0])
    lessons = [learn.Lesson([WAIT], [0.0], 1.0, 1.0),
               learn.Lesson([(1, int(cells[0])), (1, int(cells[9]))], [0.0, -5.0], 1.0, 1.0),
               learn.Lesson([(1, int(cells[0]))], [0.0], 1.0, 1.0)]
    seen = []
    for lesson in lessons:
        example = learn.pack(net, obs, masks, lesson, 0) | {"value": np.float32(0.0)}
        store = learn.Examples(1)
        store.add({k: np.stack([v]) for k, v in example.items()})
        with torch.no_grad():
            seen.append(float(learn.losses(net, store.batch(np.arange(1)), sample=False)[1]))
    assert seen[0] == 0.0                   # waiting has no place
    assert seen[1] == pytest.approx(seen[2], abs=1e-3) and seen[2] > 1


def test_the_newest_examples_replace_the_oldest():
    store = learn.Examples(5)
    for start in (0, 3, 6):
        store.add({"value": np.arange(start, start + 3, dtype=np.float32),
                   "place_mask": np.zeros((3, 72), np.uint8)})
    assert store.count == 5 and store.added == 9
    assert sorted(store.fields["value"]) == [4, 5, 6, 7, 8]


def test_a_deck_of_ones_own_is_always_there(cards, arena, net, monkeypatch):
    catalog, held = DeckCatalog(), []
    monkeypatch.setattr(learn, "BattleEngine", lambda bottom, top, *a, **k: held.append(
        ([c.name for c in bottom], [c.name for c in top])) or _over(cards, arena))
    mine = [c.name for c in catalog.resolve("log_bait")]
    rng = np.random.default_rng(0)
    for _ in range(12):
        learn.play_match(net, course(cards, deck="log_bait"), catalog, arena, rng, 1.0)
    assert all(mine in decks for decks in held)
    assert len({tuple(d) for decks in held for d in decks}) > 6


def _over(cards, arena):
    engine = make_engine(cards, arena)
    engine.result = MatchResult.DRAW
    return engine


def test_the_teacher_that_tries_things_out_teaches_whole_matches(cards, arena, net, monkeypatch):
    monkeypatch.setattr(learn, "LABEL_SHARE", 0.03)
    monkeypatch.setattr(learn, "Lookahead", lambda rng: Lookahead(1.0, 5, rng))
    rng, seen = np.random.default_rng(1), 0
    for _ in range(2):
        examples = learn.play_match(net, course(cards), DeckCatalog(), arena, rng, 1.0)
        seen += sum((e["share"] > 0).sum() > 1 for e in examples)
    assert seen > 5


def test_it_teaches_in_processes_of_its_own_until_somebody_stops_it(
        tmp_path, cards, monkeypatch, capsys):
    torch.manual_seed(0)
    net = make_network(len(cards), NETS["units"])
    before, save, stopped = copy.deepcopy(net.state_dict()), learn.save_checkpoint, []

    def changed(weights) -> bool:
        return any(not torch.equal(before[k], v) for k, v in weights.items())

    def save_and_stop(net, *rest):
        save(net, *rest)
        if changed(net.state_dict()) and not stopped:
            stopped.append(True)
            raise KeyboardInterrupt         # Ctrl+C

    monkeypatch.setattr(learn, "save_checkpoint", save_and_stop)
    out = tmp_path / "taught.pt"
    learn.learn(net, course(cards, first_until=180.0), out, minutes=2.0, workers=1,
                batch_size=32, report_every=2.0)
    assert stopped and "stopped" in capsys.readouterr().out
    taught, names = load_checkpoint(out)
    assert names == list(cards) and changed(taught.state_dict())
    assert taught.config.use_set_encoder and taught.config.tier == obs_layout.TIER_HUMAN


def test_a_file_that_cannot_be_written_for_a_while_does_not_end_the_training(
        tmp_path, cards, monkeypatch, capsys):
    """On Windows nobody writes to a file that a virus scanner or a sync program has open."""
    torch.manual_seed(0)
    save, tries = learn.save_checkpoint, []

    def locked_at_times(*args):
        tries.append(len(tries))
        if len(tries) in (1, 2, 4):
            raise PermissionError(13, "in use")
        save(*args)
        if len(tries) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(learn, "save_checkpoint", locked_at_times)
    monkeypatch.setattr(learn, "RETRY", 0.01)
    out = tmp_path / "taught.pt"
    learn.learn(make_network(len(cards), NETS["units"]), course(cards, first_until=180.0), out,
                minutes=2.0, workers=1, batch_size=32, report_every=0.5)
    said = capsys.readouterr().out
    assert len(tries) == 5 and "in use" in said and "saved" in said     # the last save, again
    assert load_checkpoint(out)[1] == list(cards)
