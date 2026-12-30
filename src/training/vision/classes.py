"""Which footage is held out for testing, and which labels are tower bars."""
from __future__ import annotations

import hashlib

TOWER_BARS = frozenset({"tower-bar", "king-tower-bar", "dagger-duchess-tower-bar"})

# Recordings of the 2021-24 set that are never trained on.
KATACR_HELD_OUT = (
    "OYASSU_20230305_episodes", "WTY_20240306", "WTY_20240404",
    "WTY_20240412", "lan77_20240406_episodes",
)


def video_is_held_out(video_id: str) -> bool:
    """One 2026 video in eight, picked by hash so nobody chooses the exam."""
    return int(hashlib.sha1(video_id.encode()).hexdigest(), 16) % 8 == 0
