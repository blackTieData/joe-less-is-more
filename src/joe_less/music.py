"""The sound that replaces commercials: a file, a stream, or a list of songs."""

from __future__ import annotations

import os
import queue
import random
import re
import sys
import threading
import time
from collections import deque

import av
import numpy as np

from .dfn import SR

SONGS = (".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wav", ".wma", ".aif", ".aiff")
LISTS = (".m3u", ".m3u8")
PIECE = SR // 10
MEASURE_S = 600  # of a long file, this much is enough to know how loud it is


def songs(source: str) -> list[str]:
    """The files or addresses that `source` stands for: a folder, a playlist, or itself."""
    if "://" in source:
        return [source]
    if os.path.isdir(source):
        found = []
        for folder, inside, files in os.walk(source):
            inside[:] = sorted(d for d in inside if d[0] not in ".@")  # "@eaDir" is Synology's own
            found += [os.path.join(folder, f) for f in sorted(files) if f[0] != "." and f.lower().endswith(SONGS)]
        return found
    if source.lower().endswith(LISTS) and os.path.isfile(source):
        with open(source, encoding="utf-8-sig", errors="replace") as lines:
            entries = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
        here = os.path.dirname(os.path.abspath(source))
        entries = [e if "://" in e else os.path.join(here, e.replace("\\", "/")) for e in entries]
        return [e for e in entries if "://" in e or os.path.isfile(e)]
    return [source] if os.path.isfile(source) else []


def name(path: str) -> tuple[str, str]:
    """Title and artist from a song's tags, or else from its file name."""
    if "://" in path:
        return "", ""
    try:
        with av.open(path) as src:
            tags = {**(src.streams.audio[0].metadata if src.streams.audio else {}), **src.metadata}
        tags = {k.lower(): v.strip() for k, v in tags.items()}
    except Exception:  # it will be reported when its turn comes
        tags = {}
    if tags.get("title"):
        return tags["title"], tags.get("artist") or tags.get("album_artist", "")
    stem = os.path.splitext(os.path.basename(path))[0].replace("_", " ").strip()
    stem = re.sub(r"^(\d{1,3}(\.| -)\s*|0\d\s+)(?=\S)", "", stem)  # track number
    artist, dash, title = stem.partition(" - ")
    return (title.strip(), artist.strip()) if dash else (stem, "")


def pieces(path: str):
    """The sound of a file or stream, in stereo pieces of 0.1 s."""
    with av.open(path, timeout=10) as src:
        if not src.streams.audio:
            return
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=SR, frame_size=PIECE)
        for frame in src.decode(audio=0):
            for piece in resampler.resample(frame):
                yield piece.to_ndarray().T
        for piece in resampler.resample(None):
            yield piece.to_ndarray().T


def _power_db(power: float) -> float:
    return 10 * float(np.log10(power + 1e-12))


class Song:
    """One turn of a song in the list."""

    def __init__(self, path: str):
        self.path = path
        self.title, self.artist = name(path)
        self.next: Song | None = None
        self._level: float | None = None
        self._measuring = None
        if "://" not in path:
            self._measuring = threading.Thread(target=self._measure, daemon=True)
            self._measuring.start()

    def _measure(self) -> None:
        total = heard = 0.0
        try:
            for i, piece in enumerate(pieces(self.path)):
                power = float(np.mean(piece**2))
                if power > 1e-8:  # pauses do not make a song quieter
                    total, heard = total + power, heard + 1
                if i * PIECE > MEASURE_S * SR:
                    break
                time.sleep(0.001)  # the live sound goes first
        except Exception:  # it will be reported when its turn comes
            pass
        if heard:
            self._level = _power_db(total / heard)

    def level_db(self, wait: bool) -> float | None:
        """Its average loudness, or None if that is not known (yet)."""
        if wait and self._measuring:
            self._measuring.join()
        return self._level

    def __str__(self) -> str:
        return f"{self.title} - {self.artist}" if self.artist else self.title


class Filler:
    """Sound from songs or a stream, decoded ahead of time by its own thread.

    The list repeats. It rests between breaks and carries on where it stopped. When it
    fails or cannot keep up there is silence, never a wait, unless `wait` is set for work
    that is not live.
    """

    AHEAD = 50  # pieces kept ready

    def __init__(self, source: str, wait: bool = False, shuffle: bool = False):
        source = os.path.expanduser(source) if "://" not in source else source
        self._source, self._shuffle = source, shuffle
        self._songs = songs(source)
        if not self._songs:
            what = "no songs in" if os.path.exists(source) else "no such file or folder to play during commercials:"
            raise SystemExit(f"{what} {source}")
        self._order: deque[str] = deque()
        self._latest: str | None = None  # taken from it
        self._coming: Song | None = None
        self._last: Song | None = None
        self.song: Song | None = None  # what is being heard
        self._skipped: Song | None = None
        self._level: float | None = None
        self._patience = 5.0 if wait else 0.0
        self._starved = False
        self._ready: queue.Queue = queue.Queue(self.AHEAD)
        self._left = np.zeros((0, 2), dtype=np.float32)
        self._heard = self._sum = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    @property
    def level_db(self) -> float:
        """How loud the song is on average, or else what was decoded in the last half minute."""
        if self._level is not None:
            return self._level
        return _power_db(self._sum / self._heard) if self._heard else 0.0

    def _path(self) -> str:
        if not self._order:
            self._songs = songs(self._source) or self._songs  # there may be new ones in the folder
            order = list(self._songs)
            if self._shuffle:
                random.shuffle(order)
                if order[0] == self._latest:  # not the same one twice in a row
                    order.append(order.pop(0))
            self._order.extend(order)
        self._latest = self._order.popleft()
        return self._latest

    def _turn(self) -> Song:
        song, self._coming = self._coming, None
        if song is None:
            path = self._path()
            song = self._last if self._last and self._last.path == path else Song(path)
        if len(self._songs) > 1:
            song.next = self._coming = Song(self._path())
        self._last = song
        return song

    def _run(self) -> None:
        told, failed = set(), 0
        while True:
            song = self._turn()
            try:
                if not self._decode(song):
                    raise ValueError("no sound in it")
                failed = 0
            except Exception as e:  # whatever is wrong with the source, the game goes on
                if (song.path, str(e)) not in told:
                    told.add((song.path, str(e)))
                    print(f"cannot play {song.path} during commercials, will keep trying: {e}", file=sys.stderr)
                failed += 1
                if failed >= len(self._songs):
                    failed = 0
                    time.sleep(5)

    def _decode(self, song: Song) -> bool:
        got = False
        for piece in pieces(song.path):
            if song is self._skipped:
                return True
            keep = 1 - 0.1 / 30
            power = float(np.mean(piece**2))
            if power > 1e-8:
                self._sum, self._heard = self._sum * keep + power, self._heard * keep + 1
            self._ready.put((piece, song))
            got = True
        return got

    def skip(self) -> None:
        """Go on with the next song."""
        if len(self._songs) < 2:
            return
        waiting = self._ready.queue
        song = self.song if self.song not in (None, self._skipped) else waiting[0][1] if waiting else None
        if song is None:
            return
        self._skipped = song
        self._left = self._left[:0]
        while waiting and waiting[0][1] is song:  # also lets the decoder go on
            self._ready.get_nowait()

    def read(self, n: int) -> np.ndarray:
        """The next `n` stereo samples."""
        while len(self._left) < n:
            try:
                wait = self._patience and not self._starved
                piece, song = self._ready.get(timeout=self._patience) if wait else self._ready.get_nowait()
                self._starved = False
                if song is self._skipped:
                    continue
                if song is not self.song:
                    self.song, self._level = song, song.level_db(self._patience > 0)
            except queue.Empty:
                self._starved = True
                piece = np.zeros((n - len(self._left), 2), dtype=np.float32)
            self._left = np.concatenate((self._left, piece))
        out, self._left = self._left[:n], self._left[n:]
        return out
