import wave

import os
import numpy as np
import pytest

from clear_my_ears import ads, cli, live, media
from clear_my_ears.engine import Engine

SR = 48000


def crowd(seconds, seed=0, level=0.02):
    """Pink-ish noise that swells slowly."""
    n = int(seconds * SR)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[1:] /= np.sqrt(np.arange(1, len(spec)))
    x = np.fft.irfft(spec, n=n)
    x *= 1 + 0.4 * np.sin(2 * np.pi * 0.1 * np.arange(n) / SR)
    return (x * level / np.sqrt(np.mean(x**2))).astype(np.float32)


def jingle(seconds, level=0.1):
    """Chords, a new one every half second."""
    t = np.arange(int(seconds * SR)) / SR
    root = 220 * 2 ** (np.array([0, 5, 7, 3])[(t * 2).astype(int) % 4] / 12)
    phase = 2 * np.pi * np.cumsum(root) / SR
    return (level * sum(np.sin(phase * k * r) / k for r in (1, 1.25, 1.5) for k in range(1, 12)) / 3).astype(np.float32)


@pytest.fixture(scope="module")
def broadcast(speech):
    """40 s of game, 30 s of commercials (a jingle, then a voice on its own), 25 s of game."""
    talk = np.tile(speech, 10)
    game = crowd(95)
    game += talk[: len(game)] * 0.5
    game[40 * SR : 55 * SR] = jingle(15)
    game[55 * SR : 70 * SR] = talk[: 15 * SR]
    game[int(54.8 * SR) : 55 * SR] = 0
    return game


def detect(detector, x, step=480):
    return [c for i in range(0, len(x), step) for c in detector.push(x[i : i + step])]


def run_live(breaks, x, step=480):
    x = np.repeat(x[:, None], breaks.channels, 1) if x.ndim == 1 else x
    return np.concatenate([breaks.process(x[i : i + step], x[i : i + step]) for i in range(0, len(x), step)])


def make(channels=2, **kw):
    breaks = ads.AdBreaks(channels, **kw)
    breaks.channels = channels
    return breaks


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=float))))


def write_wav(path, x, channels=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


def test_finds_the_break_and_nothing_else(broadcast):
    (start, on), (end, off) = detect(ads.Detector(), broadcast)
    assert on is True and off is False
    assert start / SR == pytest.approx(40, abs=1.5)
    assert end / SR == pytest.approx(70, abs=1.5)


@pytest.mark.parametrize("volume_db", [-30, 12])
def test_the_volume_of_the_player_does_not_matter(broadcast, volume_db):
    changes = detect(ads.Detector(), broadcast * 10 ** (volume_db / 20))
    assert [(round(at / SR), state) for at, state in changes] == [
        (round(at / SR), state) for at, state in detect(ads.Detector(), broadcast)
    ]


def test_log_has_a_row_per_look(broadcast, tmp_path):
    detector = ads.Detector(str(tmp_path / "log"))
    detect(detector, broadcast[: 60 * SR])
    rows = np.fromfile(tmp_path / "log", np.float32).reshape(-1, ads.Detector.LOG_COLUMNS)
    assert len(rows) == 60 * ads.TICKS_PER_S
    assert not rows[30 * ads.TICKS_PER_S, -1] and rows[-1, -1]


def test_block_size_does_not_matter(broadcast):
    assert detect(ads.Detector(), broadcast, 1111) == detect(ads.Detector(), broadcast)


def test_a_roar_is_not_a_break():
    x = crowd(60)
    x[30 * SR : 36 * SR] *= 5
    assert detect(ads.Detector(), x) == []


def test_no_break_is_called_before_a_game_was_heard():
    assert detect(ads.Detector(), np.concatenate((jingle(30), np.zeros(5 * SR, np.float32)))) == []


def test_sound_returns_when_a_break_never_ends(monkeypatch):
    monkeypatch.setattr(ads, "MAX_BREAK_S", 20)
    changes = detect(ads.Detector(), np.concatenate((crowd(20), np.zeros(60 * SR, np.float32))))
    assert [state for _, state in changes] == [True, False]  # and it does not start over


def test_a_quiet_studio_is_not_the_game():
    changes = detect(ads.Detector(), np.concatenate((crowd(60), crowd(60, 1) * 0.1, crowd(20, 2))))
    assert [state for _, state in changes] == [True, False]
    assert changes[0][0] / SR == pytest.approx(60, abs=3)
    assert changes[1][0] / SR == pytest.approx(120, abs=3)


def test_a_break_that_fooled_it_once_has_to_end_clearly():
    # Six seconds of crowd in a commercial end the break the first time, but not again.
    parts = [crowd(60), jingle(20), crowd(6, 1), jingle(20), crowd(6, 2), jingle(20), crowd(20, 3)]
    changes = detect(ads.Detector(), np.concatenate(parts))
    assert [state for _, state in changes] == [True, False, True, False]
    assert changes[-1][0] / SR == pytest.approx(132, abs=3)


def test_a_restart_remembers_the_game(tmp_path):
    log = str(tmp_path / "log")
    detect(ads.Detector(log), np.concatenate((crowd(60), crowd(10, 1) * 0.1)))
    again = ads.Detector(log)
    assert again.in_break
    assert detect(again, crowd(20, 2) * 0.1) == []  # still the studio
    (at, state), = detect(again, crowd(10, 3))
    assert state is False and 18 < at / SR < 25  # counted from the restart

    os.utime(log, (0, 0))  # long ago: another game
    assert not ads.Detector(log).in_break


def test_corrections_hold():
    detector = ads.Detector()
    detect(detector, crowd(20))
    detector.correct()  # "this is a commercial", although it sounds like the game
    assert detect(detector, crowd(20, 1)) == [] and detector.in_break
    detect(detector, jingle(5))
    assert [s for _, s in detect(detector, crowd(10, 2))] == [False]

    detect(detector, crowd(20, 3))
    detect(detector, jingle(8))
    assert detector.in_break
    detector.correct()  # "this is the game", although it sounds like a commercial
    assert detect(detector, jingle(20)) == [] and not detector.in_break


def test_live_mutes_the_break_and_leaves_the_game_exact(broadcast):
    x = np.repeat((broadcast[:, None] * 2.0**31 * 0.5).astype(np.int32), 2, 1)
    engine, blocks, written = Engine(2), iter(np.split(x, range(480, len(x), 480))), []
    live.pump(lambda n: next(blocks, None), written.append, engine, lambda: False, lambda: True, make())
    assert all(b.shape == (480, 2) and b.dtype == np.int32 for b in written)
    out = np.concatenate(written)
    np.testing.assert_array_equal(out[: 40 * SR], x[: 40 * SR])
    assert not out[46 * SR : 70 * SR].any()
    np.testing.assert_array_equal(out[76 * SR :], x[76 * SR :])
    # No jump where the sound fades out and in.
    assert np.abs(np.diff(out[:, 0] / 2.0**31)).max() <= np.abs(np.diff(x[:, 0] / 2.0**31)).max() * 1.05


def test_other_sound_plays_at_the_volume_of_the_game(broadcast, tmp_path):
    tone = 0.9 * np.sin(2 * np.pi * 440 * np.arange(3 * SR) / SR)  # shorter than the break: repeats
    source = write_wav(tmp_path / "tone.wav", tone)
    out = run_live(make(source=source, lookahead_s=1.0), broadcast)
    part = out[50 * SR : 65 * SR]
    assert 20 * np.log10(rms(part) / rms(broadcast[20 * SR : 40 * SR])) == pytest.approx(0, abs=2)
    spec = np.abs(np.fft.rfft(part[:, 0]))
    assert np.argmax(spec) * SR / len(part) == pytest.approx(440, abs=1)
    quiet = run_live(make(source=source, lookahead_s=1.0, volume_db=-12), broadcast)[50 * SR : 65 * SR]
    assert 20 * np.log10(rms(quiet) / rms(part)) == pytest.approx(-12, abs=0.5)


def test_other_sound_goes_to_the_front_pair_only(tmp_path):
    source = write_wav(tmp_path / "tone.wav", 0.5 * np.sin(np.arange(SR) * 0.05))
    breaks = make(6, channel_names=["FL", "FR", "FC", "LFE", "BL", "BR"], source=source, lookahead_s=0.1)
    x = np.repeat(np.concatenate((crowd(20), jingle(15)))[:, None], 6, 1)
    end = run_live(breaks, x)[-5 * SR :]
    assert rms(end[:, :2]) > 0.005 and not end[:, 2:].any()


def test_a_broken_source_is_silent_and_never_waits(tmp_path, capsys):
    (tmp_path / "bad.mp3").write_bytes(b"not sound" * 100)
    filler = ads.Filler(str(tmp_path / "bad.mp3"))
    assert not filler.read(48000).any()
    with pytest.raises(SystemExit, match="no such file"):
        ads.Filler(str(tmp_path / "missing.mp3"))


def test_stream_replaces_the_whole_break_and_keeps_the_timing(broadcast, tmp_path):
    src, out = write_wav(tmp_path / "in.wav", broadcast), tmp_path / "out.mka"
    media.run(src, str(out), audio_codec="flac", is_enabled=lambda: False, ads={})
    import av

    with av.open(str(out)) as c:
        result = np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)])
    result = result / (np.iinfo(result.dtype).max + 1.0) if result.dtype.kind == "i" else result
    assert abs(len(result) - len(broadcast)) <= 480
    np.testing.assert_allclose(result[: 38 * SR], broadcast[: 38 * SR], atol=2e-4)
    np.testing.assert_allclose(result[72 * SR : 94 * SR], broadcast[72 * SR : 94 * SR], atol=2e-4)
    assert not result[int(41.5 * SR) : int(68.5 * SR)].any()


def test_find_ads_lists_the_breaks_of_a_recording(broadcast, tmp_path, capsys):
    assert cli.main(["find-ads", write_wav(tmp_path / "in.wav", broadcast)]) == 0
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1 and "1 commercial breaks" in captured.err


def test_the_correction_signal_counts_once():
    import os
    import signal

    button = cli.Button()
    assert button() is False
    os.kill(os.getpid(), signal.SIGUSR2)
    assert button() is True and button() is False
