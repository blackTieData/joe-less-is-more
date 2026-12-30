import time

import numpy as np
import pytest

from joe_less import ads, screen

SR = 48000
rng = np.random.default_rng(0)
LOGO = np.kron(rng.integers(0, 2, (5, 12)), np.ones((6, 7))) * 60  # 30 x 84


def scene(seed):
    """A picture of blurry blocks, different every time."""
    r = np.random.default_rng(seed)
    picture = np.kron(r.uniform(20, 180, (27, 48)), np.ones((40, 40))).astype(np.float32)
    return np.roll(picture, r.integers(0, 1000, 2), (0, 1))


def with_logo(picture, top=40, left=60):
    picture = picture.copy()
    part = picture[top : top + 30, left : left + 84]
    part += (200 - part) * (LOGO / 100)
    return picture


def with_ticker(picture, seed):
    picture = picture.copy()
    picture[970:] = 15
    picture[985:1010, 90:200] = np.kron(np.tile([1, 0], 11), np.ones((25, 5))) * 230  # its own logo
    picture[985:1060, 300:1100] = np.random.default_rng(seed).integers(0, 2, (75, 800)) * 200  # other games
    return picture


def score(known, picture):
    h, w = known["logo"].shape
    area = (slice(known["top"], known["top"] + h), slice(known["left"], known["left"] + w))
    return screen.match(known["logo"], screen.contrast(picture)[area])


@pytest.mark.parametrize("top, left", [(40, 60), (40, 1750), (900, 60), (980, 1750)])
def test_learns_a_logo_in_any_corner(top, left):
    known = screen.learn(with_logo(scene(i), top, left) for i in range(20))
    assert abs(known["top"] - top) < 25 and abs(known["left"] - left) < 25
    assert min(score(known, with_logo(scene(i), top, left)) for i in range(50, 70)) > screen.MATCH
    assert max(score(known, scene(i)) for i in range(50, 70)) < screen.MATCH
    assert score(known, with_logo(np.full((1080, 1920), 255, np.float32), top, left)) > screen.MATCH  # over white


def test_the_ticker_is_not_the_logo():
    known = screen.learn(with_ticker(with_logo(scene(i)), i) for i in range(20))
    assert known["top"] < 100
    assert max(score(known, with_ticker(scene(i), i)) for i in range(50, 70)) < screen.MATCH
    with pytest.raises(ValueError):
        screen.learn(with_ticker(scene(i), i) for i in range(20))


def test_a_score_display_that_goes_away_during_replays_is_not_the_logo():
    with pytest.raises(ValueError):
        screen.learn(with_logo(scene(i), 960, 60) if i % 4 else scene(i) for i in range(20))


def with_real_ticker(picture, i):
    """Like ESPN's: a solid bar in which only the other games' names change."""
    picture = picture.copy()
    picture[973:] = 18
    letters = lambda seed, w: np.kron(np.random.default_rng(seed).integers(0, 2, (3, w // 8)), np.ones((8, 8))) * 220  # noqa: E731
    picture[985:1009, 100:228] = letters(1, 128)  # its logo
    picture[990:1014, 266:362] = letters(2, 96)  # "WEEK 17"
    picture[985:1009, 386:642] = letters(100 + i // 6, 256)  # another game
    picture[985:1009, 1340:1580] = letters(3, 240)
    return picture


def test_the_logo_in_a_ticker_is_not_the_channels():
    with pytest.raises(ValueError):
        screen.learn(with_real_ticker(scene(i), i) for i in range(30))
    known = screen.learn(with_real_ticker(with_logo(scene(i)), i) for i in range(30))
    assert known["top"] < 100
    assert max(score(known, with_real_ticker(scene(i), i)) for i in range(50, 70)) < screen.MATCH


def test_a_solid_score_display_is_not_the_logo():
    def shown(i):
        picture = scene(i)
        picture[960:1040, 60:300] = 20
        return with_logo(picture, 985, 120)

    with pytest.raises(ValueError):
        screen.learn(shown(i) for i in range(30))


@pytest.fixture
def logos(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "LOGOS", tmp_path / "logos")
    monkeypatch.setattr(screen, "LEARN_S", 20)
    return tmp_path / "logos"


def answers(files, pictures, sounds=True):
    """What a `Screen` says after each picture."""
    known = screen.Screen(files, pictures=[])
    time.sleep(0.05)  # its own thread has nothing to do
    known.game(sounds)
    said = []

    def shown():
        for picture in pictures:
            yield picture(known) if callable(picture) else picture
            said.append(known.game(known._sounds_like_game))

    known._pictures = shown()
    known._watch()
    return said, known


other = lambda i: with_logo(scene(i), 40, 1750)  # noqa: E731


def test_knows_several_channels_and_needs_two_looks(logos):
    a = screen.save("a", screen.learn(with_logo(scene(i)) for i in range(20)))
    b = screen.save("b", screen.learn(other(i) for i in range(20)))
    pictures = [scene(1), scene(2), other(3), other(4), scene(5), other(6), scene(7), scene(8), with_logo(scene(9))]
    # Without ever having seen a logo it cannot tell.
    assert answers([a, b], pictures, sounds=False)[0] == [None, None, False, True, True, True, True, False, False]


def test_an_unclear_look_changes_nothing(logos):
    known = screen.Screen([], pictures=[])
    said = []
    for score in (0.9, 0.9, 0.3, 0.1, 0.3, 0.1, 0.1, 0.9, 0.9):
        known.look(score)
        said.append(known.game())
    assert said == [None, True, True, True, True, True, False, False, True]


def test_learns_an_unknown_channel_by_itself_during_the_game_only(logos):
    def commercial(i):
        return lambda known: (known.game(False), other(i))[1]  # with a logo of its own

    def game(i):
        return lambda known: (known.game(True), with_logo(scene(i)))[1]

    pictures = [commercial(i) for i in range(15)] + [game(i) for i in range(25)] + [scene(i) for i in range(50, 53)]
    said, known = answers([], pictures)
    assert said[:34] == [None] * 34  # goes by the sound meanwhile
    assert said[36:41] == [True] * 5 and said[-1] is False
    (file,) = logos.glob("*.npz")
    with np.load(file) as saved:
        assert saved["left"] < 100

    # The next time it is recognized, and nothing is learned.
    said, _ = answers([file], [with_logo(scene(i)) for i in range(60, 90)])
    assert said[1:] == [True] * 29 and len(list(logos.glob("*.npz"))) == 1


def test_keeps_trying_when_there_is_no_logo(logos):
    said, _ = answers([], [scene(i) for i in range(20)] + [with_logo(scene(i)) for i in range(20, 60)])
    assert said[19] is None and said[-1] is True


def test_learns_another_channel_after_a_change(logos, monkeypatch):
    monkeypatch.setattr(screen, "SEARCH_S", 0.3)
    a = screen.save("a", screen.learn(with_logo(scene(i)) for i in range(20)))

    def later(i):
        time.sleep(0.03)
        return other(i)

    pictures = [with_logo(scene(i)) for i in range(5)] + [lambda known, i=i: later(i) for i in range(5, 60)]
    said, _ = answers([a], pictures)
    assert said[4] is True and False in said and said[-1] is True
    assert len(list(logos.glob("*.npz"))) == 2


def test_the_screen_is_believed_over_the_sound_until_corrected():
    says, pressed = [None], [False]
    breaks = ads.AdBreaks(2, screen=lambda sounds_like_game: says[0], corrected=lambda: pressed.pop() if pressed else False)
    x = np.random.default_rng(1).standard_normal((SR // 10, 2)).astype(np.float32) * 0.05

    def heard(seconds=1.0):
        for _ in range(int(seconds * 10)):
            out = breaks.process(x, x)
        return bool(out.any())

    assert heard()
    says[0] = False  # commercials, although it sounds like a crowd
    assert not heard() and not heard(20)
    says[0] = True
    assert heard()
    pressed.append(True)  # the user disagrees
    assert not heard() and not heard()
    says[0] = False
    heard()
    says[0] = True  # a new game after the break: believed again
    assert heard()
    says[0] = None
    assert heard(5)
