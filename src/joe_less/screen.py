"""Tell the game from commercials by the channel's logo on the screen.

Channels lay a faint logo over a corner of their own broadcast, not over commercials.
`Screen` looks once a second whether a known logo is there. When none is, it learns the one
of this channel while the game goes on by the sound. Some channels have none; then it learns
the game's score display and looks for ice (see `scoreboard`). These say less: they are gone
during replays, too.
Needs Linux with X11.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

import av
import numpy as np

from . import scoreboard

SCALE = 1080  # pictures are looked at as if the screen had this many lines
CORNER = (200, 420)  # lines and columns of the corners in which a logo is looked for
AROUND = 9  # contrast is measured against the pixels this near
STRONG = 40.0  # contrast above this counts no more: it is the picture, not the logo
LOGO = (70, 220)  # largest logo
MARGIN = 6
ALWAYS = 0.9  # share of the pictures of a game that show the logo
ALIVE = 6.0  # how much the picture around a logo changes; tickers and score displays are solid

MATCH = 0.35  # the game is nearly always above 0.5
NO_MATCH = 0.25  # commercials stay below 0.2; in between, the picture behind the logo is in the way
SURE = 2  # looks in a row before the answer changes
CHECK_S = 1.0
LEARN_S = 90
LEARN_AGAIN_S = 900  # when there was nothing to learn, wait longer each time, up to this
LOGOS = Path("~/.config/joe-less/logos").expanduser()  # one file per channel
STALE_S = 5.0  # an answer older than this is none
SEARCH_S = 240.0  # logo not seen for longer than a commercial break: perhaps another channel
LOST_S = 1800.0  # not seen for longer than halftime: it cannot tell


def contrast(picture: np.ndarray) -> np.ndarray:
    """How much each pixel stands out from those around it."""
    n = 2 * AROUND + 1
    sums = np.pad(picture.astype(np.float64), AROUND, "edge").cumsum(0).cumsum(1)
    sums = np.pad(sums, ((1, 0), (1, 0)))
    mean = (sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]) / n**2
    return np.clip(picture - mean, -STRONG, STRONG)


def corners(picture: np.ndarray) -> np.ndarray:
    """The four corners of a picture: top left, top right, bottom left, bottom right."""
    h, w = CORNER
    rows = picture[:h], picture[-h:]
    return np.stack([part for row in rows for part in (row[:, :w], row[:, -w:])]).astype(np.uint8)


def learn(pictures: Iterable[np.ndarray]) -> dict:
    """Find the logo in gray pictures (SCALE lines high) taken over a minute or more of game."""
    seen, width = [], 0
    for picture in pictures:
        seen.append(corners(picture))
        width = picture.shape[1]
    return find(seen, width)


def find(seen: list[np.ndarray], width: int) -> dict:
    """Find the logo in the `corners` of pictures that are `width` wide."""
    if len(seen) < 10:
        raise ValueError("too few pictures")
    found = []
    for corner in range(4):
        logo = _steadiest(np.stack([c[corner] for c in seen]).astype(np.float32))
        if logo is not None:
            found.append((*logo, corner))
    if not found:
        raise ValueError("no channel logo found in the corners of the screen")
    _, logo, top, left, corner = max(found, key=lambda f: f[0])
    return {
        "logo": logo,
        "top": top + (SCALE - CORNER[0] if corner >= 2 else 0),
        "left": left + (width - CORNER[1] if corner % 2 else 0),
        "width": width,
    }


def save(name: str, known: dict) -> Path:
    LOGOS.mkdir(parents=True, exist_ok=True)
    np.savez(LOGOS / f"{name}.npz", **known)
    return LOGOS / f"{name}.npz"


def _leave_ctrl_c_alone() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _apart(work: Callable, *args):
    """Do the work in a process of its own: it takes a second or so, in which the sound must go on."""
    with ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), _leave_ctrl_c_alone) as apart:
        return apart.submit(work, *args).result()


def _steadiest(raw: np.ndarray) -> tuple[float, np.ndarray, int, int] | None:
    """The logo in pictures of one corner: (share of pictures with it, itself, top, left)."""
    stack = np.stack([contrast(picture) for picture in raw])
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
    # The game goes on behind and around it. Not so in a ticker, which has a logo of its own.
    around = raw[(slice(None), *area)]
    if np.median(np.abs(around - np.median(around, axis=0)), axis=0)[~steady[area]].mean() < ALIVE:
        return None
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


class Picture:
    """The whole screen at one moment, from a frame or a gray picture of SCALE lines.

    Converting a large screen is far more work than looking at it, so only those parts are
    converted that are asked for."""

    def __init__(self, source: av.VideoFrame | np.ndarray):
        self._gray = source if isinstance(source, np.ndarray) else None
        if self._gray is None:
            frame = source if source.format.name in ("bgr0", "bgra") else source.reformat(format="bgra")
            plane = frame.planes[0]
            lines = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[: frame.height]
            self._pixels = lines[:, : 4 * frame.width].reshape(frame.height, frame.width, 4)
        height, width = (self._pixels if self._gray is None else self._gray).shape[:2]
        self._zoom = height / SCALE
        self.width = round(width / self._zoom)

    def part(self, top: int, left: int, height: int, width: int, half: bool = False) -> np.ndarray:
        """A part of it in gray; sizes are in lines of a SCALE-line screen. `half`: half as large."""
        if self._gray is not None:
            part = self._gray[top : top + height, left : left + width]
            return scoreboard.shrink(part) if half else part
        y0, y1, x0, x1 = (round(v * self._zoom) for v in (top, top + height, left, left + width))
        part = av.VideoFrame.from_ndarray(np.ascontiguousarray(self._pixels[y0:y1, x0:x1]), format="bgra")
        size = (width // 2, height // 2) if half else (width, height)
        return part.reformat(*size, "gray", interpolation="AREA").to_ndarray()

    def corners(self) -> np.ndarray:
        """As `corners` of the picture."""
        h, w = CORNER
        return np.stack([self.part(y, x, h, w) for y in (0, SCALE - h) for x in (0, self.width - w)]).astype(np.uint8)

    def tiny(self) -> np.ndarray:
        """For `scoreboard.Ice`: small and in color, from 16 pixels for each of its own."""
        if self._gray is not None:
            return scoreboard.tiny(self._gray)
        h, w = scoreboard.TINY
        rows, columns = (((np.arange(4 * n) + 0.5) * size / (4 * n)).astype(int) for n, size in zip((h, w), self._pixels.shape))
        return self._pixels[np.ix_(rows, columns)][:, :, 2::-1].reshape(h, 4, w, 4, 3).mean((1, 3))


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

    def looks(self) -> Iterable[Picture]:
        """The whole screen, once per interval."""
        with self._open("+0,0", video_size=f"{self.width}x{self.height}") as whole:
            for frame in whole.decode(video=0):
                yield Picture(frame)


class Screen:
    """Watches for channel logos in the background. `game()` is True, False or None (cannot tell).

    `files` are the logos known so far. As long as none of them is seen, it looks for a new one,
    and goes by the score display and by ice if the channel has no logo.
    """

    def __init__(self, files: Iterable[str | os.PathLike], pictures: Iterable[np.ndarray] | None = None):
        self._logos: list[tuple] = []
        for file in files:
            with np.load(file) as known:
                self._add(known)
        self._last: deque[bool | None] = deque(maxlen=SURE)
        self._answer: bool | None = None
        self._looked = self._seen = float("-inf")
        self._sounds_like_game = False
        self._boards: list[scoreboard.Board] = []
        self._ice = scoreboard.Ice()
        self._boards_looked = self._board_seen = float("-inf")
        self.score = 0.0
        self._pictures = None if pictures is None else iter(pictures)  # instead of the screen's
        threading.Thread(target=self._watch, daemon=True).start()

    def _add(self, known) -> None:
        self._logos.append((known["logo"], int(known["top"]), int(known["left"]), int(known["width"])))

    def _part(self) -> tuple[int, int, int, int]:
        """The part of the screen with all logos, and some more around it to measure contrast."""
        top = max(min(t for _, t, _, _ in self._logos) - AROUND, 0)
        left = max(min(x for _, _, x, _ in self._logos) - AROUND, 0)
        bottom = min(max(t + len(logo) for logo, t, _, _ in self._logos) + AROUND, SCALE)
        right = max(min(x + logo.shape[1] + AROUND, width) for logo, _, x, width in self._logos)
        return top, left, bottom - top, right - left

    def _best(self, picture: np.ndarray, top: int = 0, left: int = 0) -> float:
        """How well the best of the logos matches a picture that starts at this line and column."""
        best = 0.0
        for logo, y, x, _ in self._logos:
            y, x = y - top, x - left
            y0, x0 = max(y - AROUND, 0), max(x - AROUND, 0)
            around = contrast(picture[y0 : y + logo.shape[0] + AROUND, x0 : x + logo.shape[1] + AROUND])
            seen = around[y - y0 :, x - x0 :][: logo.shape[0], : logo.shape[1]]
            if seen.shape == logo.shape:
                best = max(best, match(logo, seen))
        return best

    def _watch(self) -> None:
        told = None
        while True:
            try:
                if time.monotonic() - self._seen > SEARCH_S:
                    self._search()
                else:
                    self._follow()
                continue
            except Exception as e:  # whatever is wrong with the screen, the sound goes on
                if self._pictures is not None:
                    return
                if str(e) != told:
                    told = str(e)
                    print(f"cannot look at the screen, going by the sound: {e}", file=sys.stderr)
            time.sleep(10)

    def _follow(self) -> None:
        """Look at the known logos' part of the screen, until none has been there for long."""
        part = self._part()
        top, left = part[:2] if self._pictures is None else (0, 0)
        for picture in self._pictures or Grabber().pictures(*part):
            self.look(self._best(picture, top, left))
            if time.monotonic() - self._seen > SEARCH_S:
                return
        raise OSError("no more pictures")

    def _search(self) -> None:
        """Look at the whole screen until a known logo shows up or a new one is learned."""
        enough = int(LEARN_S / CHECK_S)
        in_corners: deque[np.ndarray] = deque(maxlen=enough)
        small: deque[np.ndarray] = deque(maxlen=enough)
        wait, told = enough, False
        part = self._part() if self._logos else None
        for picture in Grabber().looks() if self._pictures is None else map(Picture, self._pictures):
            if part:
                self.look(self._best(picture.part(*part).astype(np.float32), *part[:2]))
                if self._answer:
                    print("channel logo recognized, going by the screen", file=sys.stderr)
                    return
            self._look_for_game(picture)
            # Commercials have no logo, or one of their own.
            if not self._sounds_like_game or time.monotonic() - self._board_seen < SEARCH_S:
                continue
            if not told:
                print("no known channel logo yet: learning it, going by the sound meanwhile", file=sys.stderr)
                told = True
            wait -= 1
            if wait < in_corners.maxlen:
                in_corners.append(picture.corners())
                small.append(picture.part(0, 0, SCALE, picture.width, half=True))
            if wait > 0:
                continue
            try:
                known = _apart(find, list(in_corners), picture.width)
            except ValueError:
                # Not the channel whose logo was seen before, so that one is not missing.
                self._seen = float("-inf")
                found = _apart(scoreboard.find, list(small))
                if found:
                    self._boards = [scoreboard.Board(**board) for board in found]
                    self._board_seen = time.monotonic()
                    print("no channel logo, but a scoreboard: will go by it after the next break", file=sys.stderr)
                enough = min(2 * enough, int(LEARN_AGAIN_S / CHECK_S))
                wait = enough
                continue
            file = save(time.strftime("logo-%Y%m%d-%H%M%S"), known)
            self._add(known)
            self._boards = []
            self._seen = time.monotonic()
            print(f"channel logo learned, going by the screen ({file})", file=sys.stderr)
            return
        raise OSError("no more pictures")

    def _look_for_game(self, picture: Picture) -> None:
        now = time.monotonic()
        trusted = self._ice.trusted
        self._ice.look(picture.tiny(), self._sounds_like_game)
        if self._ice.trusted and not trusted:
            print("this looks like hockey: seeing the ice means that the game is on", file=sys.stderr)
        for board in self._boards:
            trusted = board.trusted
            board.look(picture.part(*(2 * n for n in board.area), half=True), self._sounds_like_game)
            if board.seen:
                self._board_seen = now
            if board.trusted and not trusted:
                print("the scoreboard went away with the game: going by it from now on", file=sys.stderr)
        self._boards_looked = now

    def look(self, score: float) -> None:
        now = time.monotonic()
        self.score, self._looked = score, now
        self._last.append(True if score >= MATCH else False if score < NO_MATCH else None)
        if self._last[-1]:
            self._seen = now
        if len(self._last) == SURE and len(set(self._last)) == 1 and self._last[-1] is not None:
            self._answer = self._last[-1]

    def game(self, sounds_like_game: bool = False) -> bool | None:
        self._sounds_like_game = sounds_like_game
        now = time.monotonic()
        if now - self._boards_looked <= STALE_S and any(sign.visible for sign in (self._ice, *self._boards)):
            return True
        if now - self._looked > STALE_S or now - self._seen > LOST_S:
            return None
        return self._answer
