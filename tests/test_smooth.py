import numpy as np
import pytest

from joe_less import dfn
from joe_less.smooth import Smoother, press

WIDTHS = dfn.erb_widths()
STARTS = np.concatenate(([0], np.cumsum(WIDTHS)[:-1]))


@pytest.fixture
def smoother():
    return Smoother(STARTS, WIDTHS.astype(np.float32))


def crowd_frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, dfn.BINS)) + 1j * rng.standard_normal((n, dfn.BINS))) * 0.01


def db(frames):
    return 10 * np.log10(np.mean(np.abs(frames) ** 2))


def test_changes_nothing_when_no_speech_is_removed(smoother):
    silence = np.zeros(dfn.BINS, dtype=np.complex64)
    frames = crowd_frames(100)
    frames[50] *= 20  # a loud hit
    for frame in frames:
        np.testing.assert_array_equal(smoother(frame, silence), silence)


def test_fills_the_gap_left_by_a_word_and_then_lets_go(smoother):
    crowd = crowd_frames(200)
    voice = crowd_frames(200, seed=1) * 10
    voice[:100] = voice[130:] = 0
    mix = crowd + voice
    # The worst case: the estimate takes the crowd away together with the voice.
    estimate = np.where(voice != 0, mix, 0)
    left = np.array([m - smoother(m, e) for m, e in zip(mix, estimate)])
    assert abs(db(left[100:130]) - db(crowd)) < 1
    np.testing.assert_array_equal(left[180:], mix[180:])


def test_softens_a_burst_between_words(smoother):
    crowd = crowd_frames(130)
    voice = crowd_frames(130, seed=1) * 10
    voice[:100] = 0
    voice[115] = 0
    crowd[115] *= 6  # a consonant the model missed: 16 dB above the crowd
    left = np.array([c + v - smoother(c + v, v) for c, v in zip(crowd, voice)])
    assert 2 < db(left[115]) - db(crowd[:100]) < 11


def test_press_only_moves_doubtful_estimates():
    mix = np.full(4, 1 + 1j)
    np.testing.assert_allclose(np.abs(press(mix, mix * [1, 0.25, 1e-6, 0]) / mix), [1, 0.25**0.65, 0, 0], atol=1e-4)


def talking(n, missed):
    """Crowd plus a voice from frame 100; the estimate has all of it except in the `missed` cells."""
    crowd = crowd_frames(n)
    voice = crowd_frames(n, seed=1) * 10
    voice[:100] = 0
    estimate = voice.copy()
    estimate[missed] = 0
    return crowd, voice, estimate


def test_holds_down_words_the_estimate_misses_in_some_bands(smoother):
    # Four frames in every twenty, the lower bands are missed altogether.
    missed = np.zeros((300, dfn.BINS), dtype=bool)
    missed[:, :100] = ((np.arange(300) >= 120) & (np.arange(300) % 20 < 4))[:, None]
    crowd, voice, estimate = talking(300, missed)
    left = np.array([c + v - smoother(c + v, e) for c, v, e in zip(crowd, voice, estimate)])
    assert db((crowd + voice)[missed]) - db(crowd) > 18  # what plain subtraction lets through
    assert db(left[missed]) - db(crowd) < 7


def test_a_roar_during_commentary_is_kept(smoother):
    crowd, voice, estimate = talking(400, np.zeros((400, dfn.BINS), dtype=bool))
    crowd[200:] *= 4  # 12 dB up while the announcer keeps talking
    left = np.array([c + v - smoother(c + v, e) for c, v, e in zip(crowd, voice, estimate)])
    assert abs(db(left[230:]) - db(crowd[230:])) < 2


def test_background_is_steadier_than_with_plain_subtraction(speech, crowd):
    mix = speech + crowd

    def cleaned(smooth):
        return mix[: -dfn.DELAY] - dfn.SpeechEstimator(smooth=smooth).process(mix)[dfn.DELAY :]

    def unevenness(out):
        voiced = np.abs(np.lib.stride_tricks.sliding_window_view(speech[: len(out)], 480)[::480]).max(1) > 0.02
        spec = np.abs(np.fft.rfft(out[: len(out) // 480 * 480].reshape(-1, 480) * np.hanning(480))) ** 2
        level = 10 * np.log10(np.stack([b.mean(1) for b in np.array_split(spec[:, 4:80], 6, axis=1)], 1) + 1e-12)
        return np.abs(np.diff(level, axis=0))[voiced[1:]].mean()

    # The crowd is uneven by itself; what counts is how much the removal adds to that.
    natural = unevenness(crowd[: -dfn.DELAY])
    assert unevenness(cleaned(True)) - natural < (unevenness(cleaned(False)) - natural) / 2


def test_no_hole_in_the_shape_of_the_voice_is_left(smoother):
    # Tones of a voice that come and go, without a pause in between. The estimate takes the
    # crowd at those frequencies along.
    crowd = crowd_frames(600)
    there = np.zeros((600, dfn.BINS), dtype=bool)
    for i in range(30, 600):
        there[i, (i // 8 % 6) + 4 : 300 : 6] = True
    mix = crowd + np.where(there, crowd_frames(600, seed=1) * 10, 0)
    left = np.array([m - smoother(m, e) for m, e in zip(mix, np.where(there, mix, 0))])[200:]
    there = there[200:]
    outside = ~there & (np.arange(dfn.BINS) < 300)
    assert abs(db(left[there]) - db(left[outside])) < 0.7


def test_a_crowd_that_got_quieter_is_not_filled_louder(smoother):
    crowd, voice, estimate = talking(300, np.zeros((300, dfn.BINS), dtype=bool))
    crowd[100:] *= 0.1  # 20 dB down, and from then on the voice is everywhere
    voice[100:] *= 0.02
    mix = crowd + voice
    left = np.array([m - smoother(m, e) for m, e in zip(mix, estimate * 0.02)])
    assert db(left[150:]) < db(mix[150:]) + 0.5
