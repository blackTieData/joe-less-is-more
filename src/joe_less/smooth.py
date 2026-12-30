"""Even out what is left after the announcer is subtracted.

The speech estimate changes a lot from one 10 ms frame to the next. Subtracting it
as it is ducks the crowd under every syllable and lets it snap back between them,
and lets the odd consonant through on its own. Both are heard as small thumps. Over a loud
crowd the estimate is also hesitant: it catches only part of many words, and the rest
is heard as commentary flicking in and out.

`press` pushes hesitant estimates further. `Smoother` then does two things. Subtracting
takes some of the crowd along, just where and when there was voice, and the outline of the
words is heard in the holes this leaves. So each frequency gets back, as noise, as much
crowd as was taken from it. And while the announcer is talking, short bursts above the
usual level are held down in every band, including those where the estimate missed the
voice. Neither uses future frames, so they add no delay, and while no speech is being
removed they change nothing.
"""

from __future__ import annotations

import numpy as np

HOP_S = 0.01
SHARE = 0.4  # with less than this share taken for speech, a frequency shows the crowd's level
KNOWN = 20  # frames in which a frequency has to have shown it
USUAL = 50  # frames (0.5 s) whose median is a band's usual level


def _per_hop(seconds: float) -> float:
    """Smoothing factor for a time constant."""
    return float(np.exp(-HOP_S / seconds))


def press(mix: np.ndarray, speech: np.ndarray, exponent: float = 0.65) -> np.ndarray:
    """Raise the share of each frequency bin that is taken to be speech.

    A share of 1 stays 1, 0.25 becomes 0.4 and close to 0 stays close to 0, so clear
    speech and plain crowd are left alone and only doubtful sound is removed harder.
    A lower `exponent` removes more, of the crowd as well.
    """
    share = np.clip(np.abs(speech) / (np.abs(mix) + 1e-9), 1e-3, 1)
    return speech * share ** (exponent - 1)


class Smoother:
    def __init__(
        self,
        band_start: np.ndarray,
        band_size: np.ndarray,
        release_s: float = 0.15,  # how long the smoothing lingers after speech stops
        fill_db: float = 0.0,  # level of the crowd that is put back, relative to what was taken
        burst_db: float = 3.0,  # bursts are softened from this level above their surroundings
        burst_slope: float = 0.1,  # dB let through per dB above that (1 = no softening)
        talk_release_s: float = 0.15,  # how long all bands stay guarded after a word
    ):
        self._start = band_start
        self._size = band_size
        self._band_of_bin = np.repeat(np.arange(len(band_size)), band_size.astype(int))
        self._release = _per_hop(release_s)
        self._fill = 10 ** (fill_db / 10)
        self._burst = 10 ** (burst_db / 10)
        self._burst_exponent = (1 - burst_slope) / 2  # power ratio to amplitude gain
        self._learn = 1 - _per_hop(0.7)
        self._talk_release = _per_hop(talk_release_s)
        self._rng = np.random.default_rng(0)
        bands = len(band_size)
        self._active = np.zeros(bands)  # 0 = no speech being removed here, 1 = fully
        bins = len(self._band_of_bin)
        self._crowd = np.zeros(bins)  # its power at each frequency, seen past the speech
        self._weight = np.zeros(bins)  # of what went into `_crowd`
        self._heard = np.zeros(bins)  # frames that went into `_crowd`
        self._recent = np.zeros((USUAL, bands))  # power of what is left, latest frames, as a ring
        self._frames = 0
        self._talk = 0.0  # 0 = announcer silent, 1 = talking

    def _power(self, spec: np.ndarray) -> np.ndarray:
        return np.add.reduceat(spec.real.astype(float) ** 2 + spec.imag.astype(float) ** 2, self._start) / self._size

    def __call__(self, mix: np.ndarray, speech: np.ndarray) -> np.ndarray:
        """Return the spectrum to subtract from `mix` in place of `speech`."""
        rest = mix - speech
        p_mix, p_rest = self._power(mix), self._power(rest)
        removed_db = 10 * np.log10((p_mix + 1e-12) / (p_rest + 1e-12))
        active = np.maximum(np.clip((removed_db - 1) / 5, 0, 1), self._active * self._release)
        active[active < 0.05] = 0
        self._active = active
        # Speech in a few bands at once means the announcer is talking.
        talk = float(np.clip((np.count_nonzero(removed_db > 3) - 1) / 3, 0, 1))
        self._talk = max(talk, self._talk * self._talk_release)
        if self._talk < 0.05:
            self._talk = 0.0
        guarded = np.maximum(active, self._talk)

        # A median ignores the bursts themselves, yet follows a roar within a quarter second.
        self._recent[self._frames % USUAL] = p_rest
        self._frames += 1

        # Learn the crowd's level from every frequency that has next to no speech in it right
        # now. There are always some, between the words and between the tones of the voice, so
        # this works while the announcer never stops. Missed words must not pass for crowd,
        # hence the limit while the announcer is talking.
        share = np.clip(np.abs(speech) / (np.abs(mix) + 1e-9), 0, 1)
        power = rest.real.astype(float) ** 2 + rest.imag.astype(float) ** 2
        known = self._heard >= KNOWN
        limit = self._burst * np.median(self._recent[: self._frames], axis=0)
        calm = np.where(guarded > 0, np.minimum(1, limit / (p_rest + 1e-20)), 1)[self._band_of_bin]
        learn = np.where(share < SHARE, self._learn, 0.0)
        self._crowd += learn * (power * calm - self._crowd)
        self._weight += learn * (1 - self._weight)
        self._heard += share < SHARE

        idle = guarded == 0
        if idle.all():
            return speech
        crowd = np.convolve(self._crowd / (self._weight + 1e-9), np.ones(5) / 5, "same")
        crowd_band = np.add.reduceat(crowd, self._start) / self._size

        ceiling = np.maximum(limit, self._burst * crowd_band)
        gain = np.ones_like(p_rest)
        over = known[self._start] & (p_rest > ceiling)
        gain[over] = (ceiling[over] / p_rest[over]) ** (self._burst_exponent * guarded[over])

        # Of the crowd, (1 - share)^2 is left. Never put back more than was taken in all: the
        # crowd may have become quieter since its level was learned.
        fill = np.where(known, self._fill * crowd * (1 - (1 - share) ** 2), 0)
        taken = np.maximum(p_mix - p_rest, 0)
        fill *= np.minimum(1, taken / (np.add.reduceat(fill, self._start) / self._size + 1e-20))[self._band_of_bin]

        noise = self._rng.standard_normal((2, len(mix)))
        shaped = rest * gain[self._band_of_bin] + (noise[0] + 1j * noise[1]) * np.sqrt(fill / 2)
        return np.where(idle[self._band_of_bin], speech, mix - shaped)
