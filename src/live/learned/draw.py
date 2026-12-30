"""Draws what the arena reader saw, for checking a calibration by eye."""
from __future__ import annotations

from PIL import Image, ImageDraw

from src.live.learned.frame import tile_to_frame
from src.live.learned.reader import ArenaReading
from src.live.learned.unitnet import KIND_UNIT

OURS, THEIRS, GRID = (70, 150, 255), (255, 80, 70), (255, 255, 255)
BANKS, BANK = (15, 17), (255, 230, 0)       # the river lies between these rows


def annotate(reading: ArenaReading) -> Image.Image:
    """The standard view with the tile grid, every box, and every unit's tile. The
    river's banks stand out: a grid that is a whole row off fits the floor as well."""
    picture = reading.frame.convert("RGB")
    lines = Image.new("RGB", picture.size, (0, 0, 0))
    draw = ImageDraw.Draw(lines)
    for x in range(19):
        draw.line([tile_to_frame(x, 0), tile_to_frame(x, 32)], fill=GRID)
    for y in range(33):
        draw.line([tile_to_frame(0, y), tile_to_frame(18, y)], fill=GRID)
    mask = lines.convert("L").point(lambda v: 60 if v else 0)
    picture.paste(lines, (0, 0), mask)

    draw = ImageDraw.Draw(picture)
    for y in BANKS:
        draw.line([tile_to_frame(0, y), tile_to_frame(18, y)], fill=BANK, width=2)
    for f in reading.found:
        color = THEIRS if f.hostile > 0.5 else OURS
        draw.rectangle((f.x0, f.y0, f.x1, f.y1), outline=color,
                       width=2 if f.kind == KIND_UNIT else 1)
    for unit in reading.units:
        color = THEIRS if unit.hostile else OURS
        x, y = tile_to_frame(unit.tile_x, unit.tile_y)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=(0, 0, 0))
        draw.text((x + 6, y - 6), f"{unit.card or '?'} {unit.hp_fraction:.0%}",
                  fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return picture
