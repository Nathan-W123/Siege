"""The code that turns labelled footage into training targets, and the scoring."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.live.learned.unitnet import (HALF_H, HALF_W, KIND_BAR, KIND_TOWER_BAR, KIND_UNIT,
                                      Found, decode)
from src.training.vision import find_junk
from src.training.vision.find_junk import is_false_alarm
from src.training.vision.packed import augment, build_targets
from src.training.vision.prepare import (KIND_BACKGROUND, KIND_IGNORE, SIDE_OURS, SIDE_THEIRS,
                                         SIDE_UNKNOWN, track_side)
from src.training.vision.score import match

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


# ------------------------------------------------------------------ scoring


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
