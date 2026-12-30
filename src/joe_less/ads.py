"""Notice commercial breaks by the crowd going missing.

A stadium is never silent: between the announcer's words, and between the notes of the
arena's music, the crowd is always there as an even, noise-like floor. Commercials are
made in a studio. Between their words there is next to nothing, and their music is made
of notes, which stand out from the frequencies around them.

`Detector` measures that floor over the last two seconds, remembers what this game's
crowd sounds like, and calls a break when the floor has been missing for a while. It
needs no network, no list of known commercials and no second model.

`AdBreaks` acts on it: it sits after the commentary engine and replaces the sound during
a break with silence or with another source (`Filler`), at the game's volume.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from typing import Callable, Sequence

import av
import numpy as np

from .dfn import SR

TICK = 2400  # samples between looks (50 ms)
TICKS_PER_S = SR // TICK
FFT = 4096
WINDOW = 2 * TICKS_PER_S  # looks the floor is measured over
BANDS = 8
LOW_HZ, HIGH_HZ = 400, 6000

DROP_DB = 10.0  # a floor this far below the game's usual one is not the crowd
# Relative to how loud the broadcast is, because the player's volume can be set to anything:
SILENT_DB = -50.0  # no crowd is this quiet
GAP_DB = -40.0  # peaks below this: the sound has cut out
QUIETEST_DB = -80.0  # but a broadcast quieter than this is taken for silence

# Two readings of "is that the crowd?". The easy one decides when it has gone, so that a
# roar, which is louder and brighter than usual, does not start a break. The strict one
# decides when it is back, so that dense music in a commercial does not end one.
# Roughness: peaks of the floor above its valleys; music has high ones, noise does not.
# Shape: how far the balance between low and high bands is from this game's usual one.
EASY = {"rough": 9.0, "shape": 9.0}
STRICT = {"rough": 7.0, "shape": 4.0}
# To come back early in a break, the floor averaged over a few seconds also has to have this
# game's shape in all bands together: commercials with a crowd or street noise come close.
# Breaks on television seldom are shorter than `YOUNG_S`; after that this is not asked.
YOUNG_S = 150.0
MATCH_DB = 2.0
MATCH_OVER_S = 1.5
PROFILE_S = 120.0  # memory of the game's average floor, which this is compared with
# That average also shows when the crowd is gone although what is left sounds like one: the
# air in a studio does. In a game the floor hardly ever is this far below its average.
AWAY_DB = 9.0
AWAY_KNOWN_S = 30.0  # crowd needed before the average is trusted for this

ENTER_S = 3.0  # crowd missing this long: a break has started
ENTER_AFTER_GAP_S = 1.5  # the same, when the sound has just cut out completely
ENTER_CLEAR_S = 1.0  # the same, when the floor has dropped away in nearly every band
ENTER_AWAY_S = 1.0  # the same, when the averaged floor is far below this game's
ENTER_AGAIN_S = 3.0  # crowd missing, strictly read, soon after a break: it was not over
DOUBT_S = 30.0  # what "soon" means
ENTER_STRICT_S = 8.0  # the same, strictly read: dense music can pass the easy reading
LEAVE_S = 2.0  # crowd back this long, strictly read: the game is on again
LEAVE_AGAIN_S = 8.0  # the same, once this break has seemed to be over when it was not
FOOLED_S = 90.0  # a break this soon after the last one means that one was not over
LEAVE_ANY_S = 15.0  # any crowd-like noise this long: the game is on, and this is how it sounds now
LEAVE_ANY_KNOWN_S = 45.0  # the same once the game is well known; longer than one commercial
KNOWN_S = 120.0  # crowd heard this long in all: the game is well known
ARM_S = 10.0  # crowd needed before the first break, or before the next one after a correction
MAX_BREAK_S = 360.0  # give the sound back after this long, unless the crowd is clearly away:
MAX_AWAY_S = 1500.0  # then only after this long, which is enough for halftime
RESUME_S = 600.0  # a log written to this recently is from the same game
RESUME_ROWS = 1800 * TICKS_PER_S  # how much of it to go through

# The floor needs part of its window to follow a change, so changes began a bit earlier.
ENTER_LAG = WINDOW // 5
LEAVE_LAG = WINDOW

FADE_S = 0.3  # crossfade between the game and what replaces it
LOOKAHEAD_S = 5.0  # enough to place both ends of a break where they really were


class Detector:
    """Push mono 48 kHz sound, get the moments a commercial break starts and ends.

    `log` names a file that gets one row of `LOG_COLUMNS` float32 numbers per look: seconds
    since midnight UTC, loudness, peak, valleys and peaks of the floor in each band, the three crowd
    readings, and whether it is a break. It is for finding out why a break was missed. After
    a restart during a game, it also gives back what was known about that game's crowd.
    """

    LOG_COLUMNS = 3 + 2 * BANDS + 4

    def __init__(self, log: str | None = None):
        self._loud: float | None = None  # how loud the broadcast is; quiet moments hardly lower it
        self.in_break = False
        self.crowd = 0.0  # share of the frequency bands in which the crowd is heard, 0 to 1
        self.crowd_strict = 0.0
        self.crowd_any = 0.0  # the same without comparing it to this game's usual crowd
        edges = np.geomspace(LOW_HZ, HIGH_HZ, BANDS + 1) * FFT / SR
        edges = np.round(edges).astype(int)
        self._bins = slice(edges[0], edges[-1])
        self._bands = [slice(a - edges[0], b - edges[0]) for a, b in zip(edges, edges[1:])]
        self._window = np.hanning(FFT).astype(np.float32)
        self._scale = 1 / np.sum(self._window**2)
        self._recent = np.zeros(FFT, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._looks = np.full((WINDOW, edges[-1] - edges[0]), -120, dtype=np.float32)
        self._usual: np.ndarray | None = None  # this game's crowd level in each band
        self._tick = 0
        # Looks in a row with and without the crowd, in both readings.
        self._present = self._missing = self._strict = self._strict_missing = self._any = 0
        self._matching = 0  # looks in a row in which the averaged floor has this game's shape
        self._clear = 0  # looks in a row with the floor dropped away
        self._known = 0  # looks with the crowd outside breaks, ever
        self._average: np.ndarray | None = None  # the floor over the last few seconds
        self._profile: np.ndarray | None = None  # this game's average floor
        self._returned = -(10**9)  # when the last break ended by itself
        self._heard = 0  # looks with the crowd since the last break or correction
        self._last_gap = -WINDOW
        self._started = 0
        self._fooled = False  # this break seemed to be over before
        self._first = 0  # start of the break, counting one that seemed to be over as the same
        self._wait_for_missing = False  # a break the user started: the crowd has to go before it can return
        self._away = 0  # looks in a row with the averaged floor far below the game's
        self._last_away = -(10**9)
        self._resumed = 0  # looks taken over from the log
        if log:
            self._resume(log)
        self._log = open(log, "ab") if log else None

    def _resume(self, log: str) -> None:
        size = 4 * self.LOG_COLUMNS
        try:
            about = os.stat(log)
            if time.time() - about.st_mtime > RESUME_S:
                return
            rows = about.st_size // size
            skip = max(rows - RESUME_ROWS, 0)
            past = np.fromfile(log, dtype=np.float32, count=(rows - skip) * self.LOG_COLUMNS, offset=skip * size)
        except OSError:
            return  # no log yet, or not a file
        for row in past.reshape(-1, self.LOG_COLUMNS).astype(float):
            self._tick += 1
            self._judge(row[3 : 3 + BANDS], row[3 + BANDS : 3 + 2 * BANDS], row[1], row[2])
            self._decide()
        self._resumed = self._tick

    def push(self, mono: np.ndarray) -> list[tuple[int, bool]]:
        """Take new samples; return changes as (sample at which it began, now in a break)."""
        self._pending = np.concatenate((self._pending, mono))
        changes = []
        while len(self._pending) >= TICK:
            new, self._pending = self._pending[:TICK], self._pending[TICK:]
            self._recent = np.concatenate((self._recent[TICK:], new))
            self._tick += 1
            began = self._decide() if self._listen(new) else None
            if self._log:
                self._write_log(new)
            if began is not None:
                changes.append((max(began - self._resumed, 0) * TICK, self.in_break))
        return changes

    def correct(self) -> None:
        """The user says the current state is wrong: switch, and do not switch straight back."""
        self.in_break = not self.in_break
        self._started = self._first = self._tick
        self._present = self._missing = self._strict = self._strict_missing = self._any = self._heard = 0
        self._clear = self._away = 0
        self._wait_for_missing = self.in_break
        if not self.in_break and self._tick - self._last_away < TICKS_PER_S:
            self._forget()

    def follow(self, in_break: bool) -> None:
        """Take over what is known from elsewhere."""
        self.in_break = in_break
        self._started = self._first = self._tick
        self._present = self._missing = self._strict = self._strict_missing = self._any = self._matching = 0
        self._clear = self._away = 0
        self._wait_for_missing = self._fooled = False
        self._returned = -(10**9)

    def _forget(self) -> None:
        """This is the game although the crowd is far from what it was: learn it again."""
        self._usual = self._profile = None
        self._known = self._away = 0

    def _write_log(self, new: np.ndarray) -> None:
        row = [time.time() % 86400, _power_db(float(np.mean(new**2))), _power_db(float(np.max(np.abs(new))) ** 2)]
        row += [*self._floor, *self._peak, self.crowd, self.crowd_strict, self.crowd_any, self.in_break]
        self._log.write(np.array(row, dtype=np.float32).tobytes())
        if self._tick % TICKS_PER_S == 0:
            self._log.flush()

    def _listen(self, new: np.ndarray) -> bool:
        """Measure the floor; false while there is too little sound to go on from the log."""
        power = np.abs(np.fft.rfft(self._recent * self._window)[self._bins]) ** 2 * self._scale
        self._looks[self._tick % WINDOW] = 10 * np.log10(power + 1e-12)
        if self._resumed and self._tick - self._resumed < WINDOW:
            return False
        # The floor is what remains in the quieter moments of each frequency.
        k = WINDOW // 5
        floor = np.partition(self._looks, k, axis=0)[k]
        valley, peak = np.array([np.percentile(floor[b], (20, 90)) for b in self._bands]).T
        self._judge(valley, peak, _power_db(float(np.mean(new**2))), _power_db(float(np.max(np.abs(new))) ** 2))
        return True

    def _judge(self, valley: np.ndarray, peak: np.ndarray, now: float, loudest: float) -> None:
        """Compare one look's floor (its valleys and peaks per band) with the crowd's."""
        if self._loud is None:
            self._loud = now
        self._loud = max(self._loud + (now - self._loud) * (0.05 if now > self._loud else 0.0005), QUIETEST_DB)
        if loudest < self._loud + GAP_DB:
            self._last_gap = self._tick

        audible, shape = valley > self._loud + SILENT_DB, np.zeros(BANDS)
        audible &= self._tick >= WINDOW  # nothing to go by before the window has filled
        self._floor, self._peak = valley, peak
        self.crowd_any = float(np.mean(audible & (peak - valley < STRICT["rough"])))
        if self._usual is not None:
            change = valley - self._usual
            audible &= change > -DROP_DB
            shape = np.abs(change - np.median(change))
            self._clear = self._clear + 1 if np.mean(change < -DROP_DB) > 0.8 else 0
        self.crowd, self.crowd_strict = (
            float(np.mean(audible & (peak - valley < limit["rough"]) & (shape < limit["shape"])))
            for limit in (EASY, STRICT)
        )

        blend = 1 / (MATCH_OVER_S * TICKS_PER_S)
        self._average = valley if self._average is None else self._average + (valley - self._average) * blend
        if self._profile is not None:
            change = self._average - self._profile
            if np.mean(np.abs(change - np.median(change))) > MATCH_DB:
                self._matching = 0
            else:
                self._matching += 1
            if self._known >= AWAY_KNOWN_S * TICKS_PER_S and np.median(change) < -AWAY_DB:
                self._away += 1
                self._last_away = self._tick
            else:
                self._away = 0

        if self.crowd > 0.5 and not self.in_break and not self._away:
            self._known += 1
            if self._usual is None:
                self._usual = self._profile = valley
            else:
                memory = min(self._known, PROFILE_S * TICKS_PER_S)
                self._profile = self._profile + (valley - self._profile) / memory
                # Follow a crowd that calms down faster than one that gets loud.
                speed = np.where(valley < self._usual, 1 / 5, 1 / 60) / TICKS_PER_S
                self._usual = self._usual + (valley - self._usual) * speed

    def _decide(self) -> int | None:
        """Update the state; on a change, return the look at which it began."""
        if self.crowd > 0.5:
            self._present, self._missing = self._present + 1, 0
            self._heard += 1
        else:
            self._present, self._missing = 0, self._missing + 1
            self._wait_for_missing = False
        if self.crowd_strict > 0.5:
            self._strict, self._strict_missing = self._strict + 1, 0
        else:
            self._strict, self._strict_missing = 0, self._strict_missing + 1

        # Nothing heard while the crowd was clearly away counts toward its return.
        self._any = self._any + 1 if self.crowd_any > 0.5 and not self._away else 0

        if not self.in_break:
            cut = self._tick - self._last_gap <= self._missing + WINDOW // 2
            enough = ENTER_AFTER_GAP_S if cut else ENTER_S
            doubtful = self._tick - self._returned < DOUBT_S * TICKS_PER_S
            strict_enough = ENTER_AGAIN_S if doubtful else ENTER_STRICT_S
            gone = max(
                self._missing if self._missing >= enough * TICKS_PER_S else 0,
                self._clear if self._clear >= ENTER_CLEAR_S * TICKS_PER_S else 0,
                self._away if self._away >= ENTER_AWAY_S * TICKS_PER_S else 0,
                self._strict_missing if self._strict_missing >= strict_enough * TICKS_PER_S else 0,
            )
            if self._heard < ARM_S * TICKS_PER_S or not gone:
                return None
            self.in_break, self._started = True, self._tick
            self._fooled = self._tick - self._returned < FOOLED_S * TICKS_PER_S
            if not self._fooled:
                self._first = self._tick
            return self._tick - gone - ENTER_LAG
        away_lately = self._tick - self._last_away < 60 * TICKS_PER_S
        too_long = self._tick - self._started > (MAX_AWAY_S if away_lately else MAX_BREAK_S) * TICKS_PER_S
        young = self._tick - self._first < YOUNG_S * TICKS_PER_S
        back = min(self._strict, self._matching) if young else self._strict
        back = min(back, self._tick - self._last_away)
        back = back if back >= (LEAVE_AGAIN_S if self._fooled else LEAVE_S) * TICKS_PER_S else 0
        any_enough = LEAVE_ANY_KNOWN_S if self._known >= KNOWN_S * TICKS_PER_S else LEAVE_ANY_S
        if self._any >= any_enough * TICKS_PER_S:
            back, self._usual, self._profile = self._any, self._floor, self._average
        if too_long or (back and not self._wait_for_missing):
            self.in_break = False
            if back:
                self._returned = self._tick  # may be called off at once
            else:
                self._heard = 0  # wait for the crowd before the next one
                if away_lately:
                    self._forget()
            return self._tick - (back + LEAVE_LAG if back else 0)
        return None


def _power_db(power: float) -> float:
    return 10 * np.log10(power + 1e-12)


class Filler:
    """Sound from a file or stream, decoded ahead of time by its own thread.

    Files repeat. The source rests between breaks and carries on where it stopped. When it
    fails or cannot keep up there is silence, never a wait, unless `wait` is set for work
    that is not live.
    """

    AHEAD = 50  # pieces of 0.1 s kept ready
    PIECE = SR // 10

    def __init__(self, source: str, wait: bool = False):
        if "://" not in source and not os.path.isfile(source):
            raise SystemExit(f"no such file to play during commercials: {source}")
        self._source = source
        self._patience = 5.0 if wait else 0.0
        self._starved = False
        self._ready: queue.Queue = queue.Queue(self.AHEAD)
        self._left = np.zeros((0, 2), dtype=np.float32)
        self._heard = self._sum = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    @property
    def level_db(self) -> float:
        """Average loudness of what has been decoded in the last half minute or so."""
        return _power_db(self._sum / self._heard) if self._heard else 0.0

    def _run(self) -> None:
        told = None
        while True:
            try:
                if not self._decode():
                    raise ValueError("no sound in it")
                told = None
            except Exception as e:  # whatever is wrong with the source, the game goes on
                if str(e) != told:
                    told = str(e)
                    print(f"cannot play {self._source} during commercials, will keep trying: {e}", file=sys.stderr)
                time.sleep(5)

    def _decode(self) -> bool:
        got = False
        with av.open(self._source, timeout=10) as src:
            if not src.streams.audio:
                return False
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=SR, frame_size=self.PIECE)
            for frame in src.decode(audio=0):
                for piece in resampler.resample(frame):
                    self._put(piece.to_ndarray().T)
                    got = True
            for piece in resampler.resample(None):
                self._put(piece.to_ndarray().T)
                got = True
        return got

    def _put(self, piece: np.ndarray) -> None:
        keep = 1 - 0.1 / 30
        power = float(np.mean(piece**2))
        if power > 1e-8:  # pauses do not make a source quieter
            self._sum, self._heard = self._sum * keep + power, self._heard * keep + 1
        self._ready.put(piece)

    def read(self, n: int) -> np.ndarray:
        """The next `n` stereo samples."""
        while len(self._left) < n:
            try:
                wait = self._patience and not self._starved
                piece = self._ready.get(timeout=self._patience) if wait else self._ready.get_nowait()
                self._starved = False
            except queue.Empty:
                self._starved = True
                piece = np.zeros((n - len(self._left), 2), dtype=np.float32)
            self._left = np.concatenate((self._left, piece))
        out, self._left = self._left[:n], self._left[n:]
        return out


class AdBreaks:
    """Replaces the sound during commercial breaks.

    `lookahead_s` holds the sound back so that a break, noticed a few seconds late, is
    still replaced from its start to its end. Without it (live sound) nothing is delayed
    and the change is made when the break is noticed. `screen` tells whether the game is on
    the screen, or None, given whether it sounds like the game; it is believed over the
    sound. `delay` is how many samples the sound to change trails the sound listened to.
    """

    def __init__(
        self,
        channels: int,
        channel_names: Sequence[str] | None = None,
        source: str = "mute",
        volume_db: float = 0.0,
        corrected: Callable[[], bool] = lambda: False,
        log: str | None = None,
        screen: Callable[[bool], bool | None] | None = None,
        lookahead_s: float = 0.0,
        delay: int = 0,
    ):
        names = [n.upper() for n in channel_names or ()]
        self._pair = (names.index("FL"), names.index("FR")) if {"FL", "FR"} <= set(names) else (0, 1)
        self._ears = [i for i in range(channels) if not names or names[i] != "LFE"]
        self._detector = Detector(log)
        self._filler = None if source == "mute" else Filler(source, wait=lookahead_s > 0)
        self._volume_db = volume_db
        self._corrected = corrected
        self._screen = screen or (lambda sounds_like_game: None)
        self._break_on_screen = False
        self._not_believed: bool | None = None  # what the screen said when the user corrected it
        self._delay = delay
        self.latency = int(lookahead_s * SR)  # samples the sound is held back
        self._held: np.ndarray | None = None
        self._given = 0  # samples returned so far
        self._changes: list[tuple[int, bool]] = []  # still ahead of what has been returned
        self._replacing = self._detector.in_break  # true if it took over from a log during a break
        self._game = 0.0 if self._replacing else 1.0  # how much of the game's own sound is heard right now
        self._sum = self._heard = 0.0  # loudness of the game as the listener gets it

    def process(self, heard: np.ndarray, sound: np.ndarray) -> np.ndarray:
        """Listen to `heard` (the original, float) and return `sound` (float or int32) with
        breaks replaced. Without lookahead the result has the shape of `sound`."""
        before = self._detector.in_break
        changes = self._detector.push(np.asarray(heard)[:, self._ears].mean(axis=1, dtype=np.float32))
        # A break that was called by the screen does not mean that it sounds like one.
        by_sound = not self._detector.in_break or self._break_on_screen
        game = self._screen(by_sound and self._detector.crowd > 0.5)
        if game != self._not_believed:
            self._not_believed = None
        corrected = self._corrected()
        if corrected:
            self._detector.correct()
            self._not_believed = game
            self._changes = [(0, self._detector.in_break)]  # right away
            self._tell(self._detector.in_break)
        self._break_on_screen = game is False and self._not_believed is None
        if corrected:
            pass
        elif game is not None and self._not_believed is None:
            if self._detector.in_break == game:
                self._detector.follow(not game)
            if before == game:
                self._changes = [(0, not game)]
                self._tell(not game)
        else:
            for at, state in changes:
                self._changes.append((at + self._delay, state))
                self._tell(state)

        if not self.latency:
            return self._give(sound)
        self._held = sound if self._held is None else np.concatenate((self._held, sound))
        ready = max(len(self._held) - self.latency, 0)
        out, self._held = self._held[:ready], self._held[ready:]
        return self._give(out)

    def flush(self) -> np.ndarray | None:
        """What is still held back, at the end."""
        out, self._held = self._held, None
        return None if out is None else self._give(out)

    @staticmethod
    def _tell(in_break: bool) -> None:
        print("commercial break" if in_break else "back to the game", file=sys.stderr)

    def _give(self, sound: np.ndarray) -> np.ndarray:
        parts, start = [], 0
        while self._changes and self._changes[0][0] < self._given + len(sound):
            at, state = self._changes.pop(0)
            cut = max(at - self._given, start)
            parts.append(self._mix(sound[start:cut]))
            start, self._replacing = cut, state
        parts.append(self._mix(sound[start:]))
        self._given += len(sound)
        parts = [p for p in parts if len(p)]
        return np.concatenate(parts) if len(parts) > 1 else parts[0] if parts else sound

    def _mix(self, sound: np.ndarray) -> np.ndarray:
        n = len(sound)
        scale = 2.0**31 if sound.dtype == np.int32 else 1.0
        if not self._replacing and self._game == 1.0:
            # Only while the crowd is clearly there: a commercial's first seconds are loud.
            if n and self._detector.crowd_strict > 0.5:
                keep = np.exp(-n / SR / 60)
                self._sum = self._sum * keep + float(np.mean((sound / scale) ** 2)) * (1 - keep)
                self._heard = self._heard * keep + 1 - keep
            return sound
        step = np.arange(1, n + 1) / (FADE_S * SR)
        game = np.clip(self._game - step if self._replacing else self._game + step, 0, 1)
        if n:
            self._game = float(game[-1])
        out = sound * game[:, None]
        if self._filler and n:
            out += self._replacement(n, sound.shape[1]) * (1 - game[:, None]) * scale
        if scale == 1.0:
            return out.astype(sound.dtype)
        return np.clip(out, -scale, scale - 1).astype(np.int32)

    def _replacement(self, n: int, channels: int) -> np.ndarray:
        gain_db = self._volume_db
        if self._heard and self._filler.level_db:
            gain_db += min(_power_db(self._sum / self._heard) - self._filler.level_db, 12.0)
        stereo = self._filler.read(n) * 10 ** (gain_db / 20)
        if channels == 1:
            return stereo.mean(axis=1, keepdims=True)
        out = np.zeros((n, channels))
        out[:, self._pair] = stereo
        return np.clip(out, -1, 1)


def find(src, audio_index: int = 0, **open_options) -> list[tuple[float, float]]:
    """Start and end in seconds of every break in a recording."""
    detector, breaks, seen = Detector(), [], 0
    with av.open(src, **open_options) as inp:
        if not inp.streams.audio:
            raise ValueError("input has no audio stream")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SR)
        for frame in inp.decode(audio=audio_index):
            for piece in resampler.resample(frame):
                seen += piece.samples
                for at, state in detector.push(piece.to_ndarray()[0]):
                    if state:
                        breaks.append((at / SR, None))
                    else:
                        breaks[-1] = (breaks[-1][0], max(at / SR, breaks[-1][0]))
    return [(a, seen / SR if b is None else b) for a, b in breaks]
