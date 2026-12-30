import time

import numpy as np
import pytest

from clear_my_ears import ads, screen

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


def watch(tmp_path, pictures):
    np.savez(tmp_path / "a.npz", **screen.learn(with_logo(scene(i)) for i in range(20)))
    np.savez(tmp_path / "b.npz", **screen.learn(with_logo(scene(i), 40, 1750) for i in range(20)))
    seen = screen.Screen(sorted(tmp_path.glob("*.npz")), pictures=[])
    top, left, height, width = seen._part()
    for picture in pictures:
        part = screen.contrast(picture[top : top + height, left : left + width])
        seen.look(max(
            screen.match(logo, part[t - top : t - top + logo.shape[0], x - left : x - left + logo.shape[1]])
            for logo, t, x, _ in seen._logos
        ))  # fmt: skip
        yield seen.game()


def test_knows_several_channels_and_needs_two_looks(tmp_path):
    other = lambda i: with_logo(scene(i), 40, 1750)  # noqa: E731
    pictures = [scene(1), scene(2), other(3), other(4), scene(5), other(6), scene(7), scene(8), with_logo(scene(9))]
    # Without ever having seen a logo it cannot tell.
    assert list(watch(tmp_path, pictures)) == [None, None, False, True, True, True, True, False, False]


def test_an_unclear_look_changes_nothing(tmp_path):
    np.savez(tmp_path / "a.npz", **screen.learn(with_logo(scene(i)) for i in range(20)))
    known = screen.Screen([tmp_path / "a.npz"], pictures=[])
    answers = []
    for score in (0.9, 0.9, 0.3, 0.1, 0.3, 0.1, 0.1, 0.9, 0.9):
        known.look(score)
        answers.append(known.game())
    assert answers == [None, True, True, True, True, True, False, False, True]


def test_watches_in_the_background(tmp_path):
    np.savez(tmp_path / "a.npz", **screen.learn(with_logo(scene(i)) for i in range(20)))
    known = screen.Screen([tmp_path / "a.npz"], pictures=[with_logo(scene(i))[31:93, 40:170] for i in range(3)])
    top, left, height, width = known._part()
    known = screen.Screen(
        [tmp_path / "a.npz"],
        pictures=[with_logo(scene(i))[top : top + height, left : left + width] for i in range(3)],
    )
    for _ in range(100):
        if known.game():
            break
        time.sleep(0.02)
    assert known.game() is True


def test_the_screen_is_believed_over_the_sound_until_corrected():
    says, pressed = [None], [False]
    breaks = ads.AdBreaks(2, screen=lambda: says[0], corrected=lambda: pressed.pop() if pressed else False)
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
