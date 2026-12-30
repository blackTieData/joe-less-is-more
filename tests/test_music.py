import json
import sys
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from joe_less import ads, card, cli, music

SR = music.SR


def tone(path, hz, seconds=1.0, level=0.3):
    x = level * np.sin(2 * np.pi * hz * np.arange(int(seconds * SR)) / SR)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((x * 32767).astype(np.int16).tobytes())
    return path


def pitch(x):
    return round(np.argmax(np.abs(np.fft.rfft(x[:, 0]))) * SR / len(x), -1)


@pytest.fixture
def folder(tmp_path):
    for i in range(3):
        tone(tmp_path / f"0{i + 1} Artist - Song {i + 1}.wav", 400 + 200 * i)
    return tmp_path


def test_a_folder_is_a_list_of_its_songs(folder):
    (folder / "cover.jpg").write_bytes(b"")
    (folder / "._01.mp3").write_bytes(b"")
    for name in ("@eaDir", "More"):
        (folder / name).mkdir()
        tone(folder / name / "x.wav", 440)
    assert [p[len(str(folder)) + 1 :] for p in music.songs(str(folder))] == [
        "01 Artist - Song 1.wav", "02 Artist - Song 2.wav", "03 Artist - Song 3.wav", "More/x.wav",
    ]  # fmt: skip


def test_a_playlist_names_its_songs(folder):
    (folder / "list.m3u8").write_text(
        "\ufeff#EXTM3U\n#EXTINF:1,x\n03 Artist - Song 3.wav\ngone.mp3\n" + str(folder / "01 Artist - Song 1.wav") + "\n"
    )
    assert [p[-5] for p in music.songs(str(folder / "list.m3u8"))] == ["3", "1"]
    assert music.songs("https://example.com/live.m3u8") == ["https://example.com/live.m3u8"]


@pytest.mark.parametrize(
    "file, expected",
    [
        ("Some_Song.mp3", ("Some Song", "")),
        ("03 - Band - A Song.mp3", ("A Song", "Band")),
        ("07. A Song.mp3", ("A Song", "")),
        ("99 Problems.mp3", ("99 Problems", "")),
        ("50 Cent - In Da Club.mp3", ("In Da Club", "50 Cent")),
        ("1979.mp3", ("1979", "")),
    ],
)
def test_names_without_tags_come_from_the_file(file, expected):
    assert music.name("/nowhere/" + file) == expected


def test_names_come_from_the_tags(tmp_path):
    import av

    path = str(tmp_path / "x.flac")
    with av.open(path, "w") as out:
        out.metadata.update({"title": "Real Title", "artist": "Real Artist"})
        s = out.add_stream("flac", rate=SR)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 4096), np.int16), format="s16", layout="mono")
        frame.sample_rate = SR
        for f in (frame, None):
            out.mux(s.encode(f))
    assert music.name(path) == ("Real Title", "Real Artist")


def test_plays_all_songs_in_order_and_repeats(folder):
    filler = music.Filler(str(folder), wait=True)
    heard = []
    for _ in range(4):
        heard.append((pitch(filler.read(SR)), str(filler.song), filler.song.next.title))
    assert heard == [
        (400, "Song 1 - Artist", "Song 2"),
        (600, "Song 2 - Artist", "Song 3"),
        (800, "Song 3 - Artist", "Song 1"),
        (400, "Song 1 - Artist", "Song 2"),
    ]


def test_shuffle_plays_each_song_once_a_round(folder):
    filler = music.Filler(str(folder), wait=True, shuffle=True)
    heard = [pitch(filler.read(SR)) for _ in range(12)]
    for i in range(0, 12, 3):
        assert sorted(heard[i : i + 3]) == [400, 600, 800]
    assert all(a != b for a, b in zip(heard, heard[1:]))


def test_shuffle_never_plays_a_song_twice_in_a_row(folder, monkeypatch):
    monkeypatch.setattr(music.threading.Thread, "start", lambda self: None)  # only the order counts here
    filler = music.Filler(str(folder), shuffle=True)
    order = [filler._turn().path for _ in range(600)]
    assert all(a != b for a, b in zip(order, order[1:]))


def test_skip_goes_to_the_next_song(folder):
    for i in range(3):
        tone(folder / f"0{i + 1} Artist - Song {i + 1}.wav", 400 + 200 * i, seconds=20)  # longer than is kept ready
    filler = music.Filler(str(folder), wait=True)
    assert pitch(filler.read(SR)) == 400
    filler.skip()
    assert pitch(filler.read(SR)) == 600
    filler.skip()
    filler.skip()  # at once: the next one has not been heard yet, but is skipped too
    assert pitch(filler.read(SR)) in (800, 400)


def test_a_broken_song_is_passed_over(folder, capsys):
    (folder / "02 Artist - Song 2.wav").write_bytes(b"not sound" * 100)
    filler = music.Filler(str(folder), wait=True)
    assert [pitch(filler.read(SR)) for _ in range(4)] == [400, 800, 400, 800]
    assert capsys.readouterr().err.count("cannot play") == 1


def test_loud_and_quiet_songs_play_equally_loud(tmp_path):
    tone(tmp_path / "a.wav", 400, level=0.8)
    tone(tmp_path / "b.wav", 600, level=0.05)
    filler = music.Filler(str(tmp_path), wait=True)
    loud = []
    for _ in range(4):
        x = filler.read(SR)
        loud.append(10 * np.log10(np.mean(x**2)) - filler.level_db)
    assert np.allclose(loud, 0, atol=0.2)


def test_a_new_song_in_the_folder_is_noticed(folder):
    filler = music.Filler(str(folder), wait=True)
    tone(folder / "04 Artist - Song 4.wav", 1000)
    assert 1000 in [pitch(filler.read(SR)) for _ in range(8)]


def test_an_empty_folder_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="no songs in"):
        music.Filler(str(tmp_path))


def test_the_card_follows_the_music(folder, monkeypatch):
    shown, on, press = [], [True], [False]

    def skip():
        was, press[0] = press[0], False
        return was

    breaks = ads.AdBreaks(
        2, source=str(folder), screen=lambda _: on[0], skip=skip, card=lambda s: shown.append(s and str(s))
    )
    time.sleep(0.5)
    x = np.zeros((480, 2), np.float32) + 0.01

    def run(seconds):
        for _ in range(int(seconds * 100)):
            out = breaks.process(x, x)
            if breaks._replacing:
                time.sleep(0.0005)
        return out

    run(1)
    assert shown == []
    on[0] = False
    run(0.5)
    assert shown == ["Song 1 - Artist"]
    press[0] = True
    run(0.5)
    assert shown[-1] == "Song 2 - Artist"
    on[0] = True
    run(0.1)
    assert shown[-1] is None and breaks._game < 1  # the card goes first, the music fades out
    np.testing.assert_array_equal(run(2), x)


def test_the_card_gets_a_line_per_change(tmp_path):
    out = tmp_path / "lines"
    code = f"import sys; open({str(out)!r}, 'w').write(sys.stdin.read())"
    shown = card.Card([sys.executable, "-c", code])
    song = SimpleNamespace(title="Ä", artist="B", next=SimpleNamespace(title="C", artist=""))
    shown(song)
    shown(None)
    shown(SimpleNamespace(title="", artist="", next=None))  # a stream has no name to show
    shown._to.close()
    for _ in range(100):
        if out.exists() and out.read_text().count("\n") == 3:
            break
        time.sleep(0.05)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines == [{"now": ["Ä", "B"], "next": ["C", ""]}, None, None]


def test_a_missing_or_ended_card_program_does_not_matter(capsys):
    card.Card(["/no/such/program"])(None)
    assert "no song card" in capsys.readouterr().err
    shown = card.Card([sys.executable, "-c", ""])
    time.sleep(0.3)
    shown(None), shown(None)


def test_the_card_stays_out_of_the_corners():
    from joe_less import screen

    for width, height in ((3840, 2160), (1920, 1080), (1920, 1200), (2560, 1080), (1440, 1080)):
        unit, widest = card.place(width, height)
        assert (width - widest) / 2 >= screen.CORNER[1] * unit


def test_only_songs_get_a_card(folder, monkeypatch):
    made = []
    monkeypatch.setattr(card, "Card", lambda: made.append(1))
    args = SimpleNamespace(ads_volume=0, ads_log=None, shuffle=True, card=True)
    for source, cards in (("mute", 0), ("https://example.com/radio.mp3", 0), (str(folder), 1)):
        assert cli._ads(SimpleNamespace(ads=source, **vars(args)))["shuffle"]
        assert len(made) == cards
