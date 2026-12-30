"""The standard arena picture every learned model works on.

All training footage is cut to the same 568x896 view of the arena, so a live
capture is warped to that view before any network sees it. In it the board is
an evenly spaced grid with no perspective: the floor seams of 102 different
arenas line up with the constants below to about 2 pixels (0.1 tile).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.live.homography import Homography

FRAME_W, FRAME_H = 568, 896

# tile (x, y) -> frame pixel (X0 + TILE_W * x, Y0 - TILE_H * y). Tile y grows
# upwards, from our king's side to theirs.
TILE_W, TILE_H = 31.17, 25.67
X0, Y0 = 7.33, 877.6

TILE_TO_FRAME = np.array([[TILE_W, 0.0, X0],
                          [0.0, -TILE_H, Y0],
                          [0.0, 0.0, 1.0]])


def tile_to_frame(tx: float, ty: float) -> tuple[float, float]:
    return X0 + TILE_W * tx, Y0 - TILE_H * ty


def frame_to_tile(px: float, py: float) -> tuple[float, float]:
    return (px - X0) / TILE_W, (Y0 - py) / TILE_H


def rectify(image: Image.Image, homography: Homography) -> Image.Image:
    """Warp a capture to the standard view.

    `homography` maps capture pixels to tiles and must already be scaled to
    this capture's size (`Homography.scaled_to`).
    """
    frame_to_capture = homography.inverse_matrix @ np.linalg.inv(TILE_TO_FRAME)
    m = frame_to_capture / frame_to_capture[2, 2]
    # PIL samples at pixel centres, the calibration talks about pixel corners.
    # The difference is half a pixel and is left alone.
    return image.convert("RGB").transform(
        (FRAME_W, FRAME_H), Image.Transform.PERSPECTIVE,
        data=tuple(float(v) for v in m.flatten()[:8]),
        resample=Image.Resampling.BILINEAR)
