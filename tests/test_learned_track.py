"""Following units from frame to frame."""
from __future__ import annotations

import numpy as np

from src.live.learned.track import Sighting, UnitTracker

KNIGHT, GIANT = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def _seen(x, y, score=0.9, side=2.0, cards=KNIGHT, health=None):
    return Sighting((x - 20, y - 25, x + 20, y + 25), score, side, cards, health)


def _centers(tracks):
    return sorted(t.last.center for t in tracks)


def test_a_clear_sighting_is_reported_at_once():
    assert _centers(UnitTracker().update([_seen(100, 200)], 0.0)) == [(100, 200)]


def test_a_faint_sighting_counts_only_where_a_unit_is_known():
    tracker = UnitTracker(sure=0.35)
    assert tracker.update([_seen(100, 200, score=0.2)], 0.0) == []
    tracker.update([_seen(100, 200)], 0.5)
    tracks = tracker.update([_seen(104, 215, score=0.2), _seen(400, 600, score=0.2)], 1.0)
    assert _centers(tracks) == [(104, 215)]


def test_a_unit_out_of_sight_is_not_reported_but_known_when_it_is_back():
    tracker = UnitTracker(memory_seconds=1.0)
    tracker.update([_seen(100, 200, cards=GIANT)], 0.0)
    tracker.update([_seen(100, 210, cards=GIANT)], 0.5)
    assert tracker.update([], 1.0) == []
    back, = tracker.update([_seen(100, 230)], 1.5)
    assert back.cards.argmax() == 1 and back.sightings == 3


def test_a_unit_gone_for_too_long_is_a_new_one():
    tracker = UnitTracker(memory_seconds=0.8)
    tracker.update([_seen(100, 200, cards=GIANT)], 0.0)
    again, = tracker.update([_seen(100, 200)], 1.0)
    assert again.cards.argmax() == 0 and again.sightings == 1


def test_card_and_side_are_what_the_sightings_agree_on():
    tracker = UnitTracker()
    tracker.update([_seen(100, 200, side=-3.0, cards=GIANT)], 0.0)
    for i in range(1, 4):
        tracks = tracker.update([_seen(100, 200 + 10 * i, side=2.0)], 0.5 * i)
    track, = tracks
    assert track.hostile and track.cards.argmax() == 0
    assert 0.75 < track.cards[0] / track.cards.sum() < 0.95, "the first look still counts a bit"


def test_what_walks_out_of_a_broken_building_gets_its_own_name():
    """A brawler appears where its cage stood, so its sightings continue the cage's."""
    tracker = UnitTracker()
    for i in range(40):
        tracker.update([_seen(100, 200, cards=GIANT, side=2.0)], 0.5 * i)
    for i in range(3):
        track, = tracker.update([_seen(100, 200 + 10 * i, side=-2.0)], 20.0 + 0.5 * i)
    assert track.cards.argmax() == 0 and not track.hostile


def test_what_walks_out_of_a_broken_building_does_not_take_over_its_health():
    tracker = UnitTracker()
    cage, = tracker.update([_seen(100, 200, cards=GIANT, health=0.1)], 0.0)
    assert cage.health == 0.1
    out, = tracker.update([_seen(100, 200)], 0.5)
    assert out.health == 1.0 and not out.health_read
    hurt, = tracker.update([_seen(100, 200, health=0.6)], 1.0)
    unsure = np.array([0.5, 0.5])
    same, = tracker.update([_seen(100, 200, cards=unsure)], 1.5)
    assert same.health == 0.6, "a doubtful look at its name does not heal it"


def test_one_faint_look_at_another_card_does_not_heal_a_unit():
    tracker = UnitTracker()
    tracker.update([_seen(100, 200, cards=GIANT, health=0.4)], 0.0)
    same, = tracker.update([_seen(100, 200, score=0.2, cards=KNIGHT)], 0.5)
    assert same.cards.argmax() == 1 and same.health == 0.4 and same.health_read


def test_one_clear_look_outweighs_several_doubtful_ones():
    tracker = UnitTracker()
    for i in range(3):
        tracker.update([_seen(100, 200, side=0.4)], 0.5 * i)
    track, = tracker.update([_seen(100, 200, side=-5.0)], 1.5)
    assert track.sightings == 4 and not track.hostile


def test_two_units_passing_each_other_keep_their_identity():
    """They swap places over two seconds; each must keep its own card."""
    tracker = UnitTracker()
    for i in range(6):
        tracks = tracker.update([_seen(100, 200 + 25 * i, side=3.0, cards=KNIGHT),
                                 _seen(112, 325 - 25 * i, side=-3.0, cards=GIANT)], 0.5 * i)
    down, up = sorted(tracks, key=lambda t: t.hostile, reverse=True)
    assert down.cards.argmax() == 0 and down.last.center == (100, 325) and down.sightings == 6
    assert up.cards.argmax() == 1 and up.last.center == (112, 200) and up.sightings == 6


def _box(x0, y0, x1, y1, score=0.9, side=2.0):
    return Sighting((x0, y0, x1, y1), score, side, KNIGHT, None)


def test_a_second_box_on_one_unit_is_not_a_second_unit():
    """A box on its sword only, and one that begins at its belt."""
    whole, sword, legs = _box(100, 200, 160, 280), _box(135, 230, 165, 250, 0.6), _box(98, 245, 158, 290, 0.5)
    for seen in ([whole, sword, legs], [legs, sword, whole]):
        track, = UnitTracker().update(seen, 0.0)
        assert track.last is whole


def test_units_in_a_fight_or_in_a_row_are_all_kept():
    """Those of two sides may stand in each other; those of one side overlap less."""
    ours, theirs = _box(100, 200, 160, 280, side=-2.0), _box(105, 205, 150, 270, 0.6)
    behind = _box(108, 230, 153, 295, 0.6, side=-2.0)
    assert len(UnitTracker().update([ours, theirs], 0.0)) == 2
    assert len(UnitTracker().update([behind, _box(100, 180, 160, 256, side=-2.0)], 0.0)) == 2


def test_health_stays_as_last_read():
    tracker = UnitTracker()
    assert tracker.update([_seen(100, 200)], 0.0)[0].health == 1.0
    assert tracker.update([_seen(100, 205, health=0.4)], 0.5)[0].health == 0.4
    track = tracker.update([_seen(100, 210)], 1.0)[0]
    assert track.health == 0.4 and track.health_read


def test_far_apart_sightings_are_different_units():
    tracker = UnitTracker()
    tracker.update([_seen(100, 200)], 0.0)
    track, = tracker.update([_seen(300, 200)], 0.5)
    assert track.sightings == 1


def test_reset_forgets_everything():
    tracker = UnitTracker()
    tracker.update([_seen(100, 200)], 0.0)
    tracker.reset()
    assert tracker.update([], 0.1) == [] and tracker.tracks == []
