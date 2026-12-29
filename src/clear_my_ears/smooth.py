"""Even out what is left after the announcer is subtracted.

The speech estimate changes a lot from one 10 ms frame to the next. Subtracting it
as it is ducks the crowd under every syllable and lets it snap back between them,
and lets the odd consonant through on its own. Both are heard as small thumps. Over a loud
crowd the estimate is also hesitant: it catches only part of many words, and the rest
is heard as commentary flicking in and out.

`press` pushes hesitant estimates further. `Smoother` then works per frequency band:
where speech is being removed or was a moment ago, gaps are filled with noise at the
level the crowd had just before; and while the announcer is talking, short bursts above
the usual level are held down in every band, including those where the estimate missed
the voice. Neither uses future frames, so they add no delay, and while no speech is
being removed they change nothing.
"""

from __future__ import annotations

import numpy as np

HOP_S = 0.01
SETTLE = 3  # frames without speech before a band is used to learn the crowd's level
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
        fill_db: float = 0.0,  # gaps are filled up to this level relative to the crowd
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
        self._up, self._down = _per_hop(0.7), _per_hop(0.2)
        self._gap_mem = _per_hop(0.02)
        self._talk_release = _per_hop(talk_release_s)
        self._rng = np.random.default_rng(0)
        bands = len(band_size)
        self._active = np.zeros(bands)  # 0 = no speech being removed here, 1 = fully
        self._crowd = np.zeros(bands)  # power while no speech is being removed
        self._heard = np.zeros(bands)  # frames that went into `_crowd`
        self._since = np.zeros(bands)  # frames since speech was last removed
        self._gap = np.zeros(bands)  # power of what is left, very short average
        self._recent = np.zeros((USUAL, bands))  # the same for the latest frames, as a ring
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
        idle = guarded == 0
        calm = p_rest
        if not idle.all():
            limit = self._burst * np.median(self._recent[: self._frames], axis=0)
            calm = np.where(idle, p_rest, np.minimum(p_rest, limit))

        # Learn the crowd's level between words. It follows a drop faster than a rise,
        # so a cut to a quiet studio does not keep the stadium's level for long. Missed
        # words must not pass for crowd, hence `calm`.
        self._since = np.where(removed_db < 1, self._since + 1, 0)
        learn = self._since > SETTLE
        memory = np.where(calm > self._crowd, self._up, self._down)
        memory = np.minimum(memory, self._heard / (self._heard + 1))
        self._crowd = np.where(learn, self._crowd * memory + calm * (1 - memory), self._crowd)
        self._heard += learn
        known = self._heard >= 20

        self._gap = self._gap * self._gap_mem + p_rest * (1 - self._gap_mem)
        if idle.all():
            return speech

        ceiling = np.maximum(limit, self._burst * self._crowd)
        gain = np.ones_like(p_rest)
        over = known & (p_rest > ceiling)
        gain[over] = (ceiling[over] / p_rest[over]) ** (self._burst_exponent * guarded[over])
        missing = np.minimum(self._crowd * self._fill, p_mix) - np.minimum(self._gap, p_rest)
        fill = np.sqrt(np.where(known, np.maximum(missing, 0) * active, 0) / 2)

        shaped = rest * gain[self._band_of_bin]
        noise = self._rng.standard_normal((2, len(mix)))
        shaped = shaped + (noise[0] + 1j * noise[1]) * fill[self._band_of_bin]
        return np.where(idle[self._band_of_bin], speech, mix - shaped)
