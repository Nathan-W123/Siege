"""Reads the player's own hand from the screen.

The deck is known, so a slot is a choice between eight cards. Each slot is
compared with pictures of those cards taken earlier from the same screen
(`collect`, `save_named`), because card art cannot be shipped with the code.

What is compared is brightness with the local light and contrast taken out. It
stays the same when a card turns grey because it is not affordable, and under
the pale wedge that sweeps round a grey card. When no card fits well, or two
fit about equally, the answer is None: a wrong card costs a play, no answer
costs a moment.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image

EMPTY = ""      # the slot is visibly empty: its card was just played

# The hand always has the same proportions. In units of the distance between
# neighbouring slot centres, measured on the hands of 50 recorded players.
CARD_WIDTH = 0.92
CARD_HEIGHT = 1.14
NEXT_CENTER = (-1.155, 0.66)    # from the leftmost slot
NEXT_SIZE = 0.446               # of the size of a card in a slot

# Cards are compared at this many pixels per slot distance, over the columns and
# rows below, counted from the card's centre. That leaves out the frame, which
# is six-sided on some cards, and the cost drop.
PIXELS = 40
COLUMNS = 14
ROWS_ABOVE = 18

# Light and contrast are evened out within this many pixels. Contrast of only a
# few grey levels is noise and is not blown up.
LOCAL = 4
NOISE = 4.0

# A card is drawn a little larger while it is selected, and the slot distance
# may be calibrated a few percent off.
SIZES = (0.94, 1.0, 1.06)

# A name needs this much correlation, and this much more than any other card.
# On real hands the right card nearly always scores above 0.7 and wrong ones
# below 0.6.
GOOD_FIT = 0.62
CLEAR_LEAD = 0.08
# While enrolling there is no other card to lead over, so two pictures need more to
# count as the same art. The most similar cards seen, rage and lightning, reach 0.64.
SAME_ART = 0.7

# `collect`, in grey levels: a slot with less contrast than this is empty or
# dimmed, and a card whose strongest and weakest colour differ by more than this
# on average is in colour, not grey.
MIN_CONTRAST = 12.0
COLOURFUL = 14.0
# How many copies of a card are kept, and from how many frames on a picture has
# to be seen more than once.
COPIES = 15
MANY_FRAMES = 20


@dataclass(frozen=True)
class _Place:
    """A kind of place a card lies in: how many rows below its centre are
    compared there, and how many pixels away from the expected spot it is
    looked for."""

    rows_below: int
    sideways: int
    up: int
    down: int


# A selected card is lifted, and the stored picture may show it lifted.
SLOT = _Place(rows_below=11, sideways=7, up=11, down=9)
# "1sec" is written across the lower half of the next card.
NEXT = _Place(rows_below=2, sideways=10, up=10, down=10)


@dataclass(frozen=True)
class HandReading:
    """What one capture showed of the hand."""

    # Four slots, left to right: deck card name, EMPTY, or None when it cannot be told.
    cards: tuple[str | None, ...]
    # The small "Next:" picture; None when it cannot be told.
    next_card: str | None


class HandReader:
    """Finds the cards of one deck in the hand area of a capture."""

    def __init__(self, pictures: Mapping[str, Sequence[Image.Image]]):
        """`pictures`: card name -> one or more whole-card pictures, as `collect` cuts them."""
        self._cards: list[str] = []
        slot_art, next_art = [], []
        for card, copies in pictures.items():
            for picture in copies:
                picture = picture.convert("RGB")
                center, distance = _placed(picture)
                for size in SIZES:
                    self._cards.append(card)
                    slot_art.append(_art(picture, center, distance * size, SLOT))
                    next_art.append(_art(picture, center, distance * size, NEXT))
        self._slot_art, self._next_art = np.stack(slot_art), np.stack(next_art)

    @classmethod
    def load(cls, folder: Path, deck: Sequence[str]) -> "HandReader":
        """Reads <card>.png, <card>-2.png, ... for every card of the deck. A broken file
        counts as missing."""
        pictures = {card: _saved(Path(folder), card) for card in deck}
        missing = [card for card in deck if not pictures[card]]
        if missing:
            raise ValueError(f"no readable picture in {folder} of: {', '.join(missing)}")
        return cls(pictures)

    def read(self, image: Image.Image,
             card_slots: Sequence[tuple[float, float]]) -> HandReading:
        """`card_slots`: the four slot centres in this capture's own pixels."""
        image = image.convert("RGB")
        distance = _slot_distance(card_slots)
        answers = [(EMPTY, 1.0) if _is_empty(image, slot, distance)
                   else self._name(_views(image, slot, distance, SLOT), self._slot_art)
                   for slot in card_slots]
        spot = (card_slots[0][0] + NEXT_CENTER[0] * distance,
                sum(y for _, y in card_slots) / len(card_slots) + NEXT_CENTER[1] * distance)
        answers.append(self._name(_views(image, spot, distance * NEXT_SIZE, NEXT), self._next_art))
        *cards, next_card = _once_each(answers)
        return HandReading(tuple(cards), next_card)

    def _name(self, views: np.ndarray, art: np.ndarray) -> tuple[str | None, float]:
        """(card, how well it fits); no card when none fits well or two are close."""
        fits: dict[str, float] = {}
        for card, fit in zip(self._cards, (views @ art.T).max(axis=0)):
            fits[card] = max(fits.get(card, -1.0), float(fit))
        best = max(fits, key=fits.__getitem__)
        second = max((fit for card, fit in fits.items() if card != best), default=-1.0)
        if fits[best] < GOOD_FIT or fits[best] - second < CLEAR_LEAD:
            return None, 0.0
        return best, fits[best]


def _once_each(answers: list[tuple[str | None, float]]) -> list[str | None]:
    """A card is in one place only: if it was read in two, only the better fit stands."""
    best: dict[str, float] = {}
    for card, fit in answers:
        if card:
            best[card] = max(best.get(card, 0.0), fit)
    return [None if card and fit < best[card] else card for card, fit in answers]


# ----------------------------------------------------------------- enrolling

@dataclass
class _Seen:
    """One distinct card picture while collecting, with its copies so far."""

    in_colour: bool = False
    frames: set[int] = field(default_factory=set)
    pictures: list[Image.Image] = field(default_factory=list)
    art: list[np.ndarray] = field(default_factory=list)

    def add(self, frame: int, picture: Image.Image, art: np.ndarray, in_colour: bool) -> None:
        self.frames.add(frame)
        if in_colour and not self.in_colour:     # the grey copies have had their use
            self.in_colour, self.pictures, self.art = True, [], []
        if in_colour == self.in_colour and len(self.pictures) < COPIES:
            self.pictures.append(picture)
            self.art.append(art)

    def best(self) -> Image.Image:
        """The copy most like all the others, so not one that is lifted or half covered."""
        art = np.stack(self.art)
        return self.pictures[int((art @ art.T).sum(axis=1).argmax())]


def collect(frames: Iterable[Image.Image],
            card_slots: Sequence[tuple[float, float]]) -> list[Image.Image]:
    """The distinct card pictures seen in the four slots, in order of appearance.

    Give it captures of a running match until every card of the deck has been in
    the hand. A card can appear twice, because its evolution has other art. The
    best copy of each picture is returned, in colour if it was ever affordable.
    Something else that lay over the slots for a while can be among them.
    """
    distance = _slot_distance(card_slots)
    found: list[_Seen] = []
    count = 0
    for count, frame in enumerate(frames, start=1):
        image = frame.convert("RGB")
        for slot in card_slots:
            picture = _card_picture(image, slot, distance)
            contrast, colourfulness = _looks(picture)
            if contrast < MIN_CONTRAST:
                continue
            views = _views(image, slot, distance, SLOT)
            fits = [float((views @ np.stack(seen.art).T).max()) for seen in found]
            if fits and max(fits) >= SAME_ART:
                seen = found[int(np.argmax(fits))]
            else:
                seen = _Seen()
                found.append(seen)
            seen.add(count, picture, _art(image, slot, distance, SLOT), colourfulness > COLOURFUL)
    if count >= MANY_FRAMES:        # once in many frames: a card on its way to a slot
        found = [seen for seen in found if len(seen.frames) > 1]
    return [seen.best() for seen in found]


def save_named(pictures: Sequence[Image.Image], names: Sequence[str], folder: Path) -> list[Path]:
    """Writes <card>.png, <card>-2.png, ... and returns the paths.

    A picture with an empty name is left out. Pictures saved earlier stay, except
    where a new one shows the same art: then only the new one and its name count.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    named = [(picture.convert("RGB"), card)
             for picture, card in zip(pictures, names, strict=True) if card]
    for file in folder.glob("[!_]*.png"):
        old = _open(file)
        if old and any(_same_art(old, picture) for picture, _ in named):
            file.unlink()
    written = []
    for picture, card in named:
        path, number = folder / f"{card}.png", 1
        while path.exists():
            number += 1
            path = folder / f"{card}-{number}.png"
        picture.save(path)
        written.append(path)
    return written


def _saved(folder: Path, card: str) -> list[Image.Image]:
    files = [folder / f"{card}.png", *sorted(folder.glob(f"{card}-[0-9]*.png"))]
    return [picture for picture in map(_open, files) if picture]


def _open(file: Path) -> Image.Image | None:
    """None when there is no picture to be had: no such file, or one that was cut short."""
    try:
        with Image.open(file) as picture:
            return picture.convert("RGB")
    except (OSError, SyntaxError):      # Pillow raises the second for some broken files
        return None


def _card_picture(image: Image.Image, slot: tuple[float, float], distance: float) -> Image.Image:
    left = round(slot[0] - CARD_WIDTH / 2 * distance)
    top = round(slot[1] - CARD_HEIGHT / 2 * distance)
    return image.crop((left, top, left + round(CARD_WIDTH * distance),
                       top + round(CARD_HEIGHT * distance)))


def _placed(picture: Image.Image) -> tuple[tuple[float, float], float]:
    """Where the card's centre is in a `_card_picture`, and the slot distance that goes with it."""
    return (picture.width / 2, picture.height / 2), picture.width / CARD_WIDTH


def _same_art(one: Image.Image, other: Image.Image) -> bool:
    views, art = _views(one, *_placed(one), SLOT), _art(other, *_placed(other), SLOT)
    return float((views @ art).max()) >= SAME_ART


def _looks(picture: Image.Image) -> tuple[float, float]:
    """(contrast, colourfulness) of a card's art. The frame and the cost are left out."""
    width, height = picture.size
    art = np.asarray(picture.crop((width // 8, height // 8, width * 7 // 8, height * 3 // 4)),
                     dtype=np.float32)
    return float(art.mean(axis=2).std()), float((art.max(axis=2) - art.min(axis=2)).mean())


# ------------------------------------------------------------------- looking

def _slot_distance(card_slots: Sequence[tuple[float, float]]) -> float:
    return (card_slots[-1][0] - card_slots[0][0]) / (len(card_slots) - 1)


def _is_empty(image: Image.Image, slot: tuple[float, float], distance: float) -> bool:
    """Whether the slot shows its bare panel: plain dark blue, with the brighter
    blue between the slots, or a neighbour's glow, beside it."""
    half = round(0.6 * PIXELS)
    pixels = _cut(image, slot, distance / PIXELS, (2 * half + 1, 2 * COLUMNS + 1))
    inside = pixels[:, half - COLUMNS:half + COLUMNS + 1]
    red, green, blue = colour = np.median(inside, axis=(0, 1))
    if not (blue > 1.4 * green and green > 1.5 * red):
        return False
    if (np.abs(inside - colour).max(axis=2) < 25).mean() < 0.8:
        return False
    return pixels.mean(axis=(0, 2)).max() > 1.2 * colour.mean()


def _art(image: Image.Image, center: tuple[float, float], distance: float,
         place: _Place) -> np.ndarray:
    """The compared part of the card exactly at `center`."""
    return _views(image, center, distance, _Place(place.rows_below, 0, 0, 0))[0]


def _views(image: Image.Image, center: tuple[float, float], distance: float,
           place: _Place) -> np.ndarray:
    """The compared part of a card near `center`, one row for every position it may have.

    `distance` is the slot distance that goes with the size of this card. Rows
    have length one, so the product of two is their correlation.
    """
    above, below = ROWS_ABOVE + place.up, place.rows_below + place.down
    size = (2 * (COLUMNS + place.sideways + LOCAL) + 1, above + below + 2 * LOCAL + 1)
    step = distance / PIXELS
    middle = (center[0], center[1] + (below - above) / 2 * step)
    detail = _detail(_cut(image, middle, step, size) @ (0.299, 0.587, 0.114))
    part = (ROWS_ABOVE + place.rows_below + 1, 2 * COLUMNS + 1)
    rows = np.lib.stride_tricks.sliding_window_view(detail, part).reshape(-1, part[0] * part[1])
    rows = rows - rows.mean(axis=1, keepdims=True)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-3)


def _detail(brightness: np.ndarray) -> np.ndarray:
    """Brightness with the local light and contrast taken out; LOCAL pixels less on every side."""
    mean = _local_mean(brightness)
    variance = np.maximum(_local_mean(brightness ** 2) - mean ** 2, 0.0)
    return (brightness[LOCAL:-LOCAL, LOCAL:-LOCAL] - mean) / np.sqrt(variance + NOISE ** 2)


def _local_mean(values: np.ndarray) -> np.ndarray:
    size = 2 * LOCAL + 1
    total = np.pad(values, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    return (total[size:, size:] - total[:-size, size:] - total[size:, :-size]
            + total[:-size, :-size]) / size ** 2


def _cut(image: Image.Image, center: tuple[float, float], step: float,
         size: tuple[int, int]) -> np.ndarray:
    """`size` (width, height) pixels around `center`, each `step` of the image's
    pixels wide. Past the image's edge its last pixels are repeated."""
    width, height = size[0] * step, size[1] * step
    x, y = center[0] - width / 2, center[1] - height / 2
    left, top = floor(x) - 1, floor(y) - 1
    right, bottom = ceil(x + width) + 1, ceil(y + height) + 1
    inside = (max(left, 0), max(top, 0), min(right, image.width), min(bottom, image.height))
    if inside[0] >= inside[2] or inside[1] >= inside[3]:
        return np.zeros((size[1], size[0], 3))
    around = np.pad(np.asarray(image.crop(inside)), (
        (inside[1] - top, bottom - inside[3]), (inside[0] - left, right - inside[2]), (0, 0)),
        mode="edge")
    box = (x - left, y - top, x - left + width, y - top + height)
    resized = Image.fromarray(around).resize(size, Image.Resampling.BILINEAR, box=box)
    return np.asarray(resized, dtype=np.float64)
