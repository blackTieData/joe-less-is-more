"""Signs of a game on the screen, for channels without a permanent logo: its score display and ice.

The score display is a solid box that stays in its place while everything around it moves. A ticker with
other games' scores is one, too. The difference is that the game's own goes away with the
game, so a `Board` counts only after it has been gone during a commercial break. It also goes
away during replays: seeing it means the game is on, not seeing it means nothing.

Hockey is played on ice, which fills the lower half of most pictures, below the crowd. It is back
before the score display is, which waits for a sponsor's banner to go. Close-ups have none, so not
seeing it means nothing, either.

Pictures are gray and half as large as those for logos; for ice they are tiny ones in color.
"""

from __future__ import annotations

from collections import deque

import numpy as np

SAME = 12  # a pixel this close to its usual value has not changed
OFTEN = 0.6  # share of the pictures of a game that show the display
EDGE = 25.0  # contrast of the lines, letters and rims that give it away
CELL = 10  # pixels; edges in neighboring cells belong together
LEAST = (12, 50)  # smallest display, lines and columns
MOST = (160, 800)  # largest; a bar across the screen is a ticker
EDGES = 250  # fewer pixels on edges than this are no display
VISIBLE, HIDDEN = 0.7, 0.5  # share of its pixels that look as usual
GONE = 8  # looks in a row without it, during a break, before it is trusted

TINY = (54, 96)  # lines and columns of the pictures for ice
ICE_LEVEL, ICE_COLOR = 150, 45  # at least this bright, and at most this far from gray
ICE_ROWS, CROWD_ROWS = slice(20, 45), slice(0, 8)
ICE, NO_ICE = 0.5, 0.3  # share of ice in these rows: at least, at most
BLANK = 245  # brighter than ice: the white background of a commercial
SHADE, TINT = 10, 6  # how far the color of ice may be from this game's usual one; blue less red
ICY = 3  # looks in a row
OF_LATE, COMMON = 60, 20  # it counts when this many of the latest looks at the game were icy


def shrink(picture: np.ndarray) -> np.ndarray:
    h, w = picture.shape[0] // 2, picture.shape[1] // 2
    return picture[: 2 * h, : 2 * w].reshape(h, 2, w, 2).mean((1, 3)).astype(np.uint8)


def _groups(cells: np.ndarray) -> list[np.ndarray]:
    """Cells that touch or nearly touch each other, as arrays of (row, column)."""
    left, groups = set(zip(*map(np.ndarray.tolist, np.nonzero(cells)))), []
    while left:
        group, edge = [], [left.pop()]
        while edge:
            y, x = edge.pop()
            group.append((y, x))
            near = {(y + dy, x + dx) for dy in range(-2, 3) for dx in range(-2, 3)} & left
            left -= near
            edge += near
        groups.append(np.array(group))
    return groups


def find(seen: list[np.ndarray]) -> list[dict]:
    """The displays that are in most of these pictures, taken over a minute or more of game."""
    from .screen import contrast

    stack = np.stack(seen)
    usual = np.median(stack, axis=0).astype(np.float32)
    there = np.zeros(usual.shape, dtype=np.int32)
    for picture in stack:
        there += np.abs(picture - usual) <= SAME
    steady = there >= OFTEN * len(stack)
    edges = steady & (np.abs(contrast(usual)) > EDGE)
    h, w = (n // CELL * CELL for n in edges.shape)
    cells = edges[:h, :w].reshape(h // CELL, CELL, w // CELL, CELL).sum((1, 3))
    boards = []
    for group in _groups(cells >= 4):
        (top, left), (bottom, right) = group.min(0) * CELL, (group.max(0) + 1) * CELL
        ys, xs = np.nonzero(edges[top:bottom, left:right])
        top, bottom, left, right = top + ys.min(), top + ys.max() + 1, left + xs.min(), left + xs.max() + 1
        size = bottom - top, right - left
        if len(ys) < EDGES or not all(a <= n <= b for a, n, b in zip(LEAST, size, MOST)):
            continue
        area = slice(top, bottom), slice(left, right)
        if steady[area].mean() < 0.6:  # solid, apart from the clock and such
            continue
        boards.append({"usual": usual[area], "steady": steady[area], "top": int(top), "left": int(left)})
    return sorted(boards, key=lambda b: -b["steady"].size)[:3]


class Board:
    """One display that was found; `visible` is True, or None as long as it says nothing."""

    def __init__(self, usual: np.ndarray, steady: np.ndarray, top: int, left: int):
        self._usual, self._steady = usual, steady
        self.area = top, left, *usual.shape  # lines and columns
        self._last: deque[bool] = deque(maxlen=2)
        self._gone = 0
        self.trusted = False
        self.seen = False  # in the latest picture
        self.score = 0.0

    def look(self, part: np.ndarray, sounds_like_game: bool) -> None:
        """Look at its `area` of a picture."""
        fits = part.shape == self._usual.shape
        same = np.abs(part.astype(np.float32) - self._usual) <= 2 * SAME if fits else np.zeros(self._usual.shape)
        # Dark and light parts count the same: a black or a white picture is not a display.
        light = self._usual > (self._usual[self._steady].max() + self._usual[self._steady].min()) / 2
        self.score = min(float(same[self._steady & side].mean()) for side in (light, ~light) if (self._steady & side).any())
        self.seen = self.score >= VISIBLE
        self._last.append(self.seen or (None if self.score >= HIDDEN else False))
        self._gone = self._gone + 1 if self.score < HIDDEN and not sounds_like_game else 0
        self.trusted |= self._gone >= GONE

    @property
    def visible(self) -> bool | None:
        return True if self.trusted and len(self._last) == 2 and all(self._last) else None


def tiny(picture: np.ndarray) -> np.ndarray:
    """A picture for `Ice` from a gray one."""
    h, w = (n // t for n, t in zip(picture.shape, TINY))
    gray = picture[: h * TINY[0], : w * TINY[1]].reshape(TINY[0], h, TINY[1], w).mean((1, 3))
    return np.repeat(gray[:, :, None], 3, axis=2)


def ice_color(picture: np.ndarray, usual: np.ndarray | None = None) -> np.ndarray | None:
    """The color of the ice if a tiny picture (lines, columns, RGB) shows a hockey game, or None.

    Ice right up to the top, without the crowd, counts only in the `usual` color of this game's."""
    least, most = picture.min(2).astype(int), picture.max(2).astype(int)
    ice = (least > ICE_LEVEL) & (most - least < ICE_COLOR)
    if ice[ICE_ROWS].mean() < ICE or (least[ice] > BLANK).mean() > 0.5:
        return None
    color = np.median(picture[ice], axis=0).astype(float)
    if ice[CROWD_ROWS].mean() > NO_ICE:
        if usual is None or np.abs(color - usual).max() > SHADE:
            return None
        if abs((color[2] - color[0]) - (usual[2] - usual[0])) > TINT:
            return None
    return color


class Ice:
    """`visible` is True, or None when there is no ice or this is not hockey."""

    def __init__(self):
        self._game: deque[np.ndarray | None] = deque(maxlen=OF_LATE)  # its colors
        self._row = 0

    def look(self, picture: np.ndarray, sounds_like_game: bool) -> None:
        colors = [color for color in self._game if color is not None]
        self.trusted = len(colors) >= COMMON
        color = ice_color(picture, np.median(colors, axis=0) if self.trusted else None)
        self._row = 0 if color is None else self._row + 1
        if sounds_like_game:
            self._game.append(color)

    trusted = False

    @property
    def visible(self) -> bool | None:
        return True if self.trusted and self._row >= ICY else None
