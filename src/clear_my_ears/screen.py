"""Tell the game from commercials by the channel's logo on the screen.

Channels lay a faint logo over a corner of their own broadcast, not over commercials.
Score displays are no good for this: they are gone during replays, and a ticker shows those of
other games all through the breaks. `learn` finds the logo in pictures taken during a
game; `Screen` then looks once a second whether it is there. Needs Linux with X11.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Iterable

import av
import numpy as np

SCALE = 1080  # pictures are looked at as if the screen had this many lines
CORNER = (200, 420)  # lines and columns of the corners in which a logo is looked for
AROUND = 9  # contrast is measured against the pixels this near
STRONG = 40.0  # contrast above this counts no more: it is the picture, not the logo
LOGO = (70, 220)  # largest logo
MARGIN = 6
ALWAYS = 0.9  # share of the pictures of a game that show the logo

MATCH = 0.35  # the game is nearly always above 0.5
NO_MATCH = 0.25  # commercials stay below 0.2; in between, the picture behind the logo is in the way
SURE = 2  # looks in a row before the answer changes
CHECK_S = 1.0
LEARN_S = 90
LOGOS = Path("~/.config/clear-my-ears/logos").expanduser()  # one file per channel
STALE_S = 5.0  # an answer older than this is none
LOST_S = 1800.0  # logo not seen for this long: another channel, or not full screen


def contrast(picture: np.ndarray) -> np.ndarray:
    """How much each pixel stands out from those around it."""
    n = 2 * AROUND + 1
    sums = np.pad(picture.astype(np.float64), AROUND, "edge").cumsum(0).cumsum(1)
    sums = np.pad(sums, ((1, 0), (1, 0)))
    mean = (sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]) / n**2
    return np.clip(picture - mean, -STRONG, STRONG)


def learn(pictures: Iterable[np.ndarray]) -> dict:
    """Find the logo in gray pictures (SCALE lines high) taken over a minute or more of game."""
    height, width = CORNER
    corners: dict[tuple[bool, bool], list] = {(low, right): [] for low in (False, True) for right in (False, True)}
    full = 0
    for picture in pictures:
        full = picture.shape[1]
        for (low, right), seen in corners.items():
            part = picture[-height:] if low else picture[:height]
            seen.append(contrast(part[:, -width:] if right else part[:, :width]))
    if len(corners[False, False]) < 10:
        raise ValueError("too few pictures")
    found = [
        (*logo, low, right) for (low, right), seen in corners.items() if (logo := _steadiest(np.stack(seen))) is not None
    ]
    if not found:
        raise ValueError("no channel logo found in the corners of the screen")
    _, logo, top, left, low, right = max(found, key=lambda f: f[0])
    return {
        "logo": logo,
        "top": top + (SCALE - height if low else 0),
        "left": left + (full - width if right else 0),
        "width": full,
    }


def _steadiest(stack: np.ndarray) -> tuple[float, np.ndarray, int, int] | None:
    """The logo in pictures of one corner: (share of pictures with it, itself, top, left)."""
    usual = np.median(stack, axis=0)
    # A logo has the same contrast nearly always; the picture behind it changes.
    steady = (np.abs(usual) > 8) & (np.median(np.abs(stack - usual), axis=0) < np.abs(usual) / 2)
    # Tickers and score displays are bars: they have edges much longer than a logo.
    if steady.sum(axis=1).max() > LOGO[1]:
        return None
    sums = np.pad(steady.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = LOGO
    count = sums[h:, w:] - sums[:-h, w:] - sums[h:, :-w] + sums[:-h, :-w]
    y, x = np.unravel_index(count.argmax(), count.shape)
    if count[y, x] < 150:
        return None
    ys, xs = np.nonzero(steady[y : y + h, x : x + w])
    # Leave out stray pixels at the edges.
    top, bottom = np.percentile(ys, (1, 99)).astype(int) + y
    left, right = np.percentile(xs, (1, 99)).astype(int) + x
    top, left = max(top - MARGIN, 0), max(left - MARGIN, 0)
    area = (slice(top, bottom + MARGIN), slice(left, right + MARGIN))
    logo = usual[area]
    # It has to be there all the time: a score display goes away during replays.
    there = float(np.mean([match(logo, c[area]) >= MATCH for c in stack]))
    return (there, logo, int(top), int(left)) if there >= ALWAYS else None


def match(logo: np.ndarray, picture: np.ndarray) -> float:
    """0 = not there, 1 = there. The picture has to be the logo's own part of the screen,
    with `AROUND` pixels more on every side where the screen has them."""
    seen = picture - picture.mean()
    logo = logo - logo.mean()
    # The logo is see-through: over a white picture it is the darker one, hence abs.
    return abs(float((seen * logo).sum() / np.sqrt((seen**2).sum() * (logo**2).sum() + 1e-6)))


class Grabber:
    """Takes pictures of (a part of) the X11 screen."""

    def __init__(self, every_s: float = CHECK_S):
        os.environ.setdefault("DISPLAY", ":0")  # when started over ssh
        os.environ.setdefault("XAUTHORITY", os.path.expanduser("~/.Xauthority"))
        self._rate = f"{1000 / every_s:.0f}/1000"
        with self._open() as screen:
            self.width, self.height = screen.streams.video[0].width, screen.streams.video[0].height

    def _open(self, at: str = "", **options):
        # Without the last two it first collects several pictures, at one per second.
        options = {"framerate": self._rate, "draw_mouse": "0", "probesize": "32", "analyzeduration": "0", **options}
        return av.open(os.environ["DISPLAY"] + at, format="x11grab", options=options)

    def pictures(self, top: int = 0, left: int = 0, height: int = SCALE, width: int | None = None):
        """Gray pictures, one per interval. Sizes are in lines of a SCALE-line screen."""
        zoom = self.height / SCALE
        width = width or round(self.width / zoom)
        x, y, w, h = (round(v * zoom) for v in (left, top, width, height))
        w, h = min(w, self.width - x), min(h, self.height - y)
        with self._open(f"+{x},{y}", video_size=f"{w}x{h}") as part:
            for frame in part.decode(video=0):
                yield frame.reformat(width, height, "gray", interpolation="AREA").to_ndarray().astype(np.float32)


class Screen:
    """Watches for known logos in the background. `game()` is True, False or None (cannot tell)."""

    def __init__(self, files: Iterable[str | os.PathLike], pictures: Iterable[np.ndarray] | None = None):
        self._logos = []
        for file in files:
            with np.load(file) as known:
                self._logos.append((known["logo"], int(known["top"]), int(known["left"]), int(known["width"])))
        if not self._logos:
            raise ValueError("no channel logo learned yet")
        self._last: deque[bool | None] = deque(maxlen=SURE)
        self._answer: bool | None = None
        self._looked = self._seen = float("-inf")
        self.score = 0.0
        self._pictures = pictures
        threading.Thread(target=self._watch, daemon=True).start()

    def _part(self) -> tuple[int, int, int, int]:
        """The part of the screen with all logos, and some more around it to measure contrast."""
        top = max(min(t for _, t, _, _ in self._logos) - AROUND, 0)
        left = max(min(x for _, _, x, _ in self._logos) - AROUND, 0)
        bottom = min(max(t + len(logo) for logo, t, _, _ in self._logos) + AROUND, SCALE)
        right = min(max(x + logo.shape[1] + AROUND for logo, _, x, _ in self._logos), self._logos[0][3])
        return top, left, bottom - top, right - left

    def _watch(self) -> None:
        part = self._part()
        told = None
        while True:
            try:
                for picture in self._pictures or Grabber().pictures(*part):
                    seen = contrast(picture)
                    scores = []
                    for logo, top, left, _ in self._logos:
                        y, x = top - part[0], left - part[1]
                        scores.append(match(logo, seen[y : y + logo.shape[0], x : x + logo.shape[1]]))
                    self.look(max(scores))
            except Exception as e:  # whatever is wrong with the screen, the sound goes on
                if str(e) != told:
                    told = str(e)
                    print(f"cannot look at the screen, going by the sound: {e}", file=sys.stderr)
            if self._pictures is not None:
                return
            time.sleep(5)

    def look(self, score: float) -> None:
        now = time.monotonic()
        self.score, self._looked = score, now
        self._last.append(True if score >= MATCH else False if score < NO_MATCH else None)
        if self._last[-1]:
            self._seen = now
        if len(self._last) == SURE and len(set(self._last)) == 1 and self._last[-1] is not None:
            self._answer = self._last[-1]

    def game(self) -> bool | None:
        now = time.monotonic()
        if now - self._looked > STALE_S or now - self._seen > LOST_S:
            return None
        return self._answer
