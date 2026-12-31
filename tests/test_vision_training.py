"""The code that turns labelled footage into training targets, and the scoring."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.live.learned.unitnet import (HALF_H, HALF_W, KIND_BAR, KIND_TOWER_BAR, KIND_UNIT,
                                      Found, decode)
from src.training.vision import find_junk, prepare_cards, score, train_cards
from src.training.vision.find_junk import is_false_alarm
from src.training.vision.packed import augment, build_targets
from src.training.vision.prepare import (KIND_BACKGROUND, KIND_IGNORE, SIDE_OURS, SIDE_THEIRS,
                                         SIDE_UNKNOWN, _bundle_frame, bundle_items, pack,
                                         track_side)
from src.training.vision.prepare_cards import frames_2026, pack_frames
from src.training.vision.score import match
from src.training.vision.train_cards import Crops, Sampler

BOXES = np.array([[40, 60, 80, 110], [44, 50, 76, 56], [100, 60, 146, 70]], np.float32)
KINDS = np.array([KIND_UNIT, KIND_BAR, KIND_TOWER_BAR])
SIDES = np.array([1, 0, 1])


def _as_output(targets) -> dict:
    """What a network that has learned these targets perfectly would say."""
    heat = torch.from_numpy(targets["heat"]).clamp(1e-4, 1 - 1e-4)
    box, side = torch.from_numpy(targets["box"]), torch.from_numpy(targets["side"])
    return dict(heat=torch.logit(heat)[None], unit_box=box[:1], bar_box=box[1:],
                unit_side=(side[:1] - 0.5) * 12, bar_side=(side[1:] - 0.5) * 12)


def test_a_perfect_network_gives_the_labels_back():
    found = decode(_as_output(build_targets(BOXES, KINDS, SIDES, True)), threshold=0.5)
    assert sorted(f.kind for f in found) == [KIND_UNIT, KIND_BAR, KIND_TOWER_BAR]
    for f in found:
        i = int(np.flatnonzero(KINDS == f.kind)[0])
        assert (f.x0, f.y0, f.x1, f.y1) == pytest.approx(tuple(2 * BOXES[i]), abs=0.5)
        assert (f.hostile > 0.5) == (SIDES[i] == 1)


def test_what_was_not_labelled_is_not_held_against_the_network():
    """In footage where units may lack a label, only marked background counts
    as proof that nothing is there."""
    boxes = np.array([[40, 60, 80, 110], [160, 200, 200, 240], [40, 300, 80, 340]], np.float32)
    kinds = np.array([KIND_UNIT, KIND_BACKGROUND, KIND_IGNORE])
    t = build_targets(boxes, kinds, np.array([SIDE_UNKNOWN] * 3), complete=False)
    assert t["doubt"][100, 60] == 1.0 and t["doubt"][55, 45] == 0.0
    assert t["care"][KIND_UNIT, 80, 15] == 0.0        # an unsure label: no opinion at all
    assert (t["care"][[KIND_BAR, KIND_TOWER_BAR]] == 0).all()
    assert t["side_weight"].sum() == 0.0              # nobody knows whose unit it is
    assert build_targets(boxes, kinds, np.array([1, 0, 0]), complete=True)["doubt"].sum() == 0.0


def test_a_crowded_patch_keeps_the_small_unit():
    big, small = [40, 60, 160, 180], [92, 112, 108, 128]
    t = build_targets(np.array([big, small], np.float32), np.array([KIND_UNIT] * 2),
                      np.array([1, 0]), True)
    gy, gx = 120 // 4, 100 // 4
    assert t["side"][0, gy, gx] == 0.0 and t["box"][0, 0, gy, gx] == pytest.approx(10.0)


@pytest.mark.parametrize("seed", range(6))
def test_boxes_follow_their_unit_through_augmentation(seed):
    picture = np.zeros((HALF_H, HALF_W, 3), np.uint8)
    picture[200:240, 60:90] = 255
    boxes = np.array([[120, 400, 180, 480]], np.float32)       # the same in full-size pixels
    image, moved = augment(Image.fromarray(picture), boxes, np.random.default_rng(seed))
    ys, xs = np.nonzero(np.asarray(image).max(2) > 90)
    assert (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) == pytest.approx(tuple(moved[0]), abs=2.5)
    assert boxes[0, 0] == 120                                   # the packed labels stay as they are


# ------------------------------------------------------------------- labels


def _walk(*rows):
    return [dict(xyxy=[100, y - 20, 140, y + 20]) for y in rows]


@pytest.mark.parametrize("rows, name, side", [
    ((700, 640, 560, 480), "knight", SIDE_OURS),          # up the screen, to their towers
    ((200, 260, 330, 420), "knight", SIDE_THEIRS),
    ((500, 505, 498), "knight", SIDE_UNKNOWN),            # stood still
    ((700, 500, 640), "knight", SIDE_UNKNOWN),            # pushed about
    ((600, 600), "cannon", SIDE_OURS),                    # buildings go in one's own half
    ((300, 300), "cannon", SIDE_THEIRS),
    ((300, 300), "goblin-drill", SIDE_UNKNOWN),           # except this one
])
def test_whose_unit_it_is_shows_in_where_it_walks(rows, name, side):
    assert track_side(_walk(*rows), name) == side


@pytest.fixture
def bundle(tmp_path):
    """A recording with one picture of the arena, as the 2026 set stores it."""
    def write(tracks, named):
        folder = tmp_path / "some_video"
        (folder / "ctx").mkdir(parents=True)
        (folder / "tracks.json").write_text(json.dumps({"tracks": tracks}))
        (folder / "trusted.json").write_text(json.dumps(named))
        Image.new("RGB", (HALF_W, HALF_H)).save(folder / "ctx" / "1.jpg")
        (_, _, _, payload), = bundle_items(tmp_path)
        return _bundle_frame(payload)[1]
    return write


def _track(number, *boxes, frames=("m/1.jpg",), best=0, guess="knight"):
    return dict(id=number, guess=guess, conf=0.9, best=best,
                boxes=[dict(path=p, xyxy=list(b)) for p, b in zip(frames, boxes)])


def test_a_verdict_no_unit_counts_while_the_box_stays_where_it_was(bundle):
    """Once it moves, the machine may have gone on from an elixir drop to a real unit."""
    outlined, here, there = (10, 10, 50, 50), (100, 100, 140, 140), (200, 200, 240, 240)
    still, judged = (301, 200, 341, 240), (300, 200, 340, 240)
    other = ("m/1.jpg", "m/0.jpg")                          # only the first one is kept
    rows = bundle([_track(1, outlined),
                   _track(2, here),
                   _track(3, there, here, frames=other, best=1),
                   _track(4, still, judged, frames=other, best=1),
                   _track(5, (300, 300, 500, 500))],
                  {"2": "drop", "3": "drop", "4": "drop", "5": "poison"})
    kinds = {tuple(r[2:6]): r[0] for r in rows}
    assert kinds[here] == kinds[still] == KIND_BACKGROUND
    assert there not in kinds
    assert kinds[300, 300, 500, 500] == KIND_IGNORE          # units can stand in a spell


def test_a_unit_that_was_tracked_twice_is_labelled_once(bundle):
    rows = bundle([_track(1, (10, 10, 50, 50)),
                   _track(2, (12, 11, 52, 49)),               # outlined in yellow, like track 1
                   _track(3, (100, 100, 140, 140)),
                   _track(4, (102, 100, 142, 140)),
                   _track(5, (120, 130, 160, 170))],
                  {"4": "giant"})
    assert sorted(r[6] for r in rows if r[0] == KIND_UNIT) == ["giant", "~knight"]
    assert [r[6] for r in rows if r[0] == KIND_IGNORE] == ["outlined"]


def test_a_name_is_only_a_guess_where_the_box_has_another_size(bundle):
    """A person named the picture in the other frame. Since then the machine may have
    gone on with the unit next to it."""
    judged, other = (100, 100, 140, 150), dict(frames=("m/1.jpg", "m/0.jpg"), best=1)
    walked, taller, narrower = (200, 300, 244, 346), (300, 300, 340, 400), (400, 300, 428, 350)
    unnamed = (200, 500, 280, 600)
    rows = bundle([_track(1, (10, 10, 50, 50)),
                   _track(2, walked, judged, **other),
                   _track(3, taller, judged, **other),
                   _track(4, narrower, judged, **other),
                   _track(5, unnamed, judged, **other)],
                  {"2": "giant", "3": "giant", "4": "giant"})
    assert {tuple(r[2:6]): r[6] for r in rows if r[0] == KIND_UNIT} == {
        walked: "giant", taller: "~giant", narrower: "~giant", unnamed: "~knight"}


# ------------------------------------------------------------ crops of units


def test_footage_that_is_all_in_one_part_is_enough(bundle, tmp_path):
    """`prepare` writes no files for the other part then."""
    bundle([_track(1, (10, 10, 50, 50)), _track(2, (100, 100, 140, 140))], {"2": "giant"})
    pack(bundle_items(tmp_path), _bundle_frame, tmp_path / "units", "y2026", False, jobs=1)
    (_, video, _, rows), = frames_2026(tmp_path / "units")
    assert video == "some_video" and [name for name, _, _ in rows] == ["giant"]
    with pytest.raises(FileNotFoundError, match="elsewhere"):
        frames_2026(tmp_path / "elsewhere")


def test_named_units_are_cut_out_of_the_2026_frames(tmp_path, monkeypatch):
    """Of three red and two blue units only two red ones are kept (the limit
    per recording), and the blue one that a person named."""
    monkeypatch.setattr(prepare_cards, "PER_RECORDING", 2)
    red, blue = (200, 30, 30), (30, 30, 200)
    frame = Image.new("RGB", (HALF_W, HALF_H), (90, 90, 90))
    rows = [("knight", SIDE_OURS, red, 40), ("knight", SIDE_OURS, red, 200),
            ("knight", SIDE_OURS, red, 360), ("wizard", SIDE_THEIRS, blue, 500),
            ("~wizard", SIDE_THEIRS, blue, 660)]
    for _, _, colour, y in rows:
        frame.paste(colour, (50, y // 2, 70, y // 2 + 20))
    for split in ("train", "val"):
        blob = io.BytesIO()
        frame.save(blob, "PNG")
        (tmp_path / f"y2026_{split}.bin").write_bytes(b"other" + blob.getvalue())
        np.savez(tmp_path / f"y2026_{split}.npz", complete=False, frames=["1.jpg"],
                 offsets=[5, 5 + len(blob.getvalue())], starts=[0, len(rows)],
                 boxes=np.float32([(100, y, 140, y + 40) for *_, y in rows]),
                 kinds=[KIND_UNIT] * len(rows), sides=[r[1] for r in rows],
                 names=[r[0] for r in rows], videos=["match"])
    pack_frames("frames", frames_2026(tmp_path), tmp_path, jobs=1)
    crops = Crops(tmp_path / "frames_train")
    assert sorted(crops.labels) == ["knight", "knight", "wizard"]
    for name, side, picture in zip(crops.labels, crops.sides, crops.pictures):
        assert side == (SIDE_OURS if name == "knight" else SIDE_THEIRS)
        middle = picture[40:72, 40:72].reshape(-1, 3).mean(0)
        assert np.abs(middle - (red if name == "knight" else blue)).max() < 6


def test_a_unit_is_as_rare_as_its_own_source_has_it():
    """Skeletons are few in the first source and countless in the second. That
    must not keep the first one's skeletons from being shown."""
    def crops(**counts):
        labels = np.repeat(list(counts), list(counts.values()))
        return SimpleNamespace(labels=labels, videos=np.array([f"v{i}" for i in range(len(labels))]))

    few, many = crops(goblin=100, skeleton=4, merge=50), crops(skeleton=5000)
    sampler = Sampler([few, many], ["goblin", "skeleton"], [0.5, 0.5], seed=0)
    share = np.diff(sampler.cdf[0], prepend=0.0)
    shown = {name: share[few.labels == name].sum() for name in ("goblin", "skeleton", "merge")}
    assert shown["goblin"] == pytest.approx(10 / 12)        # square roots of 100 and 4
    assert shown["skeleton"] == pytest.approx(2 / 12)
    assert shown["merge"] == 0                              # the network has no such class


@pytest.fixture
def shares(tmp_path, monkeypatch):
    """How much of a batch `train_cards` takes from each source, given which of them
    there are and what is on the command line. It stops before it trains."""
    class Ready(Exception):
        pass

    def sampler(sets, classes, shares, seed):
        raise Ready({str(s.videos[0]): share for s, share in zip(sets, shares)})

    def of(sources, *flags):
        for source in sources:
            prepare_cards._save(tmp_path, f"{source}_train", [np.zeros((112, 112, 3), np.uint8)],
                                ["knight"], [SIDE_OURS], [source])
        monkeypatch.setattr(train_cards, "Sampler", sampler)
        monkeypatch.setattr("sys.argv", ["train_cards", "--data", str(tmp_path), "--out",
                                         str(tmp_path / "net.pt"), *flags])
        with pytest.raises(Ready) as ready:
            train_cards.main()
        return pytest.approx(ready.value.args[0])

    return of


def test_the_2021_crops_get_what_the_other_sources_leave(shares):
    every = ("y2026", "frames", "katacr", "junk")
    assert shares(every) == {"y2026": 0.45, "frames": 0.2, "katacr": 0.35}
    assert shares(every, "--share-junk", "0.1") == {
        "y2026": 0.45, "frames": 0.2, "katacr": 0.25, "junk": 0.1}


def test_shares_that_leave_nothing_for_the_2021_crops_are_refused(shares):
    flags = ("--share-2026", "0.7", "--share-junk", "0.1")      # and 0.2 for the 2026 frames
    without = shares(("y2026", "frames", "junk"), *flags)
    assert without == {"y2026": 0.7, "frames": 0.2, "junk": 0.1}
    with pytest.raises(SystemExit, match="add up to 1.00"):
        shares(("katacr",), *flags)


# ------------------------------------------------------------------ scoring


def test_precision_is_given_only_where_every_unit_is_labelled(monkeypatch, capsys):
    class Footage:
        starts, kinds = np.array([0, 2]), np.array([KIND_UNIT, KIND_IGNORE])

        def __init__(self, complete):
            self.complete = complete

        def __len__(self):
            return 1

        def image(self, i):
            return Image.new("RGB", (HALF_W, HALF_H))

        def labels(self, i):
            return (np.array([[80, 80, 120, 120], [280, 280, 320, 320]], np.float32), self.kinds,
                    np.array([SIDE_THEIRS, SIDE_UNKNOWN]), None)

    monkeypatch.setattr(score, "decode", lambda out, threshold: [
        _found(100, 100), _found(300, 300), _found(500, 700)])
    net = torch.nn.Conv2d(3, 1, 1)
    net.forward = lambda x: {}
    result = score.score_sets(net, {"all": Footage(True), "some": Footage(False)}, 1)
    every, some = result["all"]["at"]["0.5"], result["some"]["at"]["0.5"]
    assert every["recall"] == some["recall"] == 1.0
    assert every["precision"] == 0.5 and "precision" not in some    # one lies in an ignored place
    score.print_scores(result)
    assert capsys.readouterr().out.count(" P 0.500") == len(score.THRESHOLDS)


def _found(x, y, score=0.9, size=40, hostile=1.0):
    half = size / 2
    return Found(KIND_UNIT, score, x - half, y - half, x + half, y + half, hostile)


def test_two_reports_of_one_unit_count_once():
    pairs = match([_found(100, 100, 0.5), _found(104, 100, 0.9), _found(300, 300)],
                  np.array([[80, 80, 120, 120], [400, 400, 440, 440]]))
    assert pairs == [(1, 0)]


def test_only_a_box_away_from_every_unit_is_a_false_alarm():
    units = np.array([[100, 100, 140, 150]], np.float32)
    assert is_false_alarm(_found(300, 300), units)
    assert not is_false_alarm(_found(125, 130), units)
    assert not is_false_alarm(_found(120, 110, size=16), units)     # a part of the unit
    assert not is_false_alarm(_found(120, 125, size=160), units)    # or far too large
    assert is_false_alarm(_found(20, 20), np.zeros((0, 4), np.float32))


@pytest.mark.parametrize("labelled_every, collected", [
    (9, 4),             # units come by now and then: four frames that show the statue
    (3, 0),             # it is no statue but a building that stood there all match
])
def test_scenery_is_what_is_left_of_a_match_without_its_units(monkeypatch, labelled_every, collected):
    statue, unit, covered = (200, 180, 60), (60, 60, 220), (255, 255, 255)
    frames = []
    for i in range(find_junk.VIEWS):
        frame = np.full((HALF_H, HALF_W, 3), 90, np.uint8)
        frame[100:120, 50:70] = statue
        frame[150 + 5 * i:170 + 5 * i, 150:170] = unit          # walks past
        if i % 3 == 0:
            frame[90:130, 40:80] = covered
        frames.append(Image.fromarray(frame))

    def looks_for_colour(shown):
        """A box around everything that is not floor, as a detector would give."""
        busy = np.abs(np.asarray(shown).astype(int) - 90).sum(2) > 60
        ys, xs = np.nonzero(busy)
        return [Found(KIND_UNIT, 0.5, 2.0 * xs.min(), 2.0 * ys.min(),
                      2.0 * xs.max() + 2, 2.0 * ys.max() + 2, 0.5)] if len(ys) else []

    def labels(i):
        n = int(i % labelled_every == 0)
        return np.full((n, 4), (100, 200, 140, 240), np.float32), np.full(n, KIND_UNIT), None, None

    monkeypatch.setattr(find_junk, "_frames",
                        SimpleNamespace(image=lambda i: frames[i], labels=labels))
    monkeypatch.setattr(find_junk, "_net", lambda x: x)
    monkeypatch.setattr(find_junk, "to_input", lambda picture: picture)
    monkeypatch.setattr(find_junk, "decode", lambda out, threshold: looks_for_colour(out))
    crops = find_junk._search_empty_arena((range(len(frames)), 0.1))
    assert len(crops) == collected
    for crop in crops:
        middle = crop[40:72, 40:72].reshape(-1, 3).mean(0)
        assert np.abs(middle - statue).max() < 6


def _unit(card, x, y, hostile=True):
    return SimpleNamespace(card=card, tile_x=x, tile_y=y, hostile=hostile)


def test_the_tally_counts_misses_inventions_and_mix_ups():
    from src.training.vision.evaluate import Tally, pair, total

    truth = [("knight", True, 5.0, 20.0), ("giant", False, 9.0, 8.0), ("archers", True, 15.0, 25.0)]
    seen = [_unit("knight", 5.5, 20.0), _unit("golem", 9.0, 8.0, hostile=True), _unit("", 2.0, 2.0)]
    assert sorted((i, j) for i, j, _ in pair(seen, truth)) == [(0, 0), (1, 1)]
    tally = Tally()
    tally.add(seen, truth)
    r = total([tally, tally]).report()
    assert r["frames"] == 2 and r["units"] == 6
    assert r["found"] == pytest.approx(2 / 3, abs=1e-3) == r["true_reports"]
    assert r["made_up_per_frame"] == 1.0 and r["side_right"] == 0.5 and r["card_right"] == 0.5
    assert r["card_named"] == 1.0 and r["tile_error_median"] == 0.25


def test_each_labelled_unit_is_matched_by_the_closest_report():
    from src.training.vision.evaluate import pair

    truth = [("knight", True, 5.0, 20.0)]
    assert pair([_unit("", 6.0, 20.0), _unit("", 5.1, 20.0)], truth)[0][:2] == (1, 0)
    assert pair([_unit("", 6.6, 20.0)], truth) == []


def test_the_counted_mistakes_become_training_noise():
    from src.agent.obs_noise import ObsNoiseConfig
    from src.training.vision.evaluate import Tally, as_noise

    tally = Tally()
    truth = [("knight", True, 5.0, 20.0), ("giant", True, 12.0, 8.0)]
    tally.add([_unit("knight", 5.0, 20.0), _unit("golem", 12.0, 8.0)], truth)
    tally.add([_unit("knight", 5.0, 20.0, hostile=False), _unit("knight", 1.0, 1.0)], truth)
    noise = as_noise(tally)
    assert noise["p_miss"] == 0.25 and noise["p_side_flip"] == pytest.approx(1 / 3, abs=1e-3)
    assert noise["p_identity_confusion"] == pytest.approx(1 / 3, abs=1e-3)
    p = noise["p_false_positive"]
    assert p + p ** 2 + p ** 3 == pytest.approx(0.5, abs=0.01)
    assert ObsNoiseConfig.from_dict(noise).enabled
