import time

import av
import numpy as np
import pytest

from joe_less import ads, scoreboard, screen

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
    said, _ = answers([], [scene(i) for i in range(20)] + [with_logo(scene(i)) for i in range(20, 75)])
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


def with_score(picture, i, top=60, left=60):
    """Like a hockey broadcast's: a solid box, in which the clock changes."""
    letters = lambda seed, w: np.kron(np.random.default_rng(seed).integers(0, 2, (4, w // 10)), np.ones((10, 10))) * 235  # noqa: E731
    picture = picture.copy()
    picture[top : top + 105, left : left + 500] = 15
    picture[top + 60 : top + 105, left : left + 500] = 240
    for x, seed in ((20, 1), (150, 2), (270, 3), (400, 4)):
        picture[top + 10 : top + 50, left + x : left + x + 80] = letters(seed, 80)
    picture[top + 62 : top + 102, left + 150 : left + 250] = 240 - letters(1000 + i, 100)
    return picture


def boards(pictures):
    return scoreboard.find([scoreboard.shrink(p) for p in pictures])


def of(board, small):
    top, left, h, w = board.area
    return small[top : top + h, left : left + w]


@pytest.mark.parametrize("top, left", [(60, 60), (60, 1360), (940, 700)])
def test_finds_the_scoreboard_wherever_it_is(top, left):
    pictures = [with_score(scene(i), i, top, left) if i % 4 else scene(i) for i in range(40)]  # replays now and then
    (found,) = boards(pictures)
    assert abs(found["top"] * 2 - top) < 12 and abs(found["left"] * 2 - left) < 12
    board = scoreboard.Board(**found)
    for i in range(100, 120):
        board.look(of(board, scoreboard.shrink(with_score(scene(i), i, top, left))), True)
        assert board.score > 0.8
        board.look(of(board, scoreboard.shrink(scene(i))), True)
        assert board.score < 0.5
    for level in (0, 128, 255):
        board.look(of(board, np.full((540, 960), level, np.uint8)), True)
        assert board.score < 0.5


def test_there_is_no_scoreboard_in_a_plain_game_or_a_ticker_across_the_screen():
    assert boards(scene(i) for i in range(40)) == []
    assert all(b["usual"].shape[1] < 400 for b in boards(with_real_ticker(scene(i), i) for i in range(40)))


def test_a_scoreboard_counts_after_it_was_gone_in_a_break():
    board = scoreboard.Board(**boards(with_score(scene(i), i) for i in range(40))[0])
    small = lambda picture: of(board, scoreboard.shrink(picture))  # noqa: E731
    shown = lambda i: small(with_score(scene(i), i))  # noqa: E731
    board.look(shown(50), True), board.look(shown(51), True)
    assert board.visible is None  # could be a ticker
    for i in range(20):
        board.look(small(scene(i)), True)  # a replay proves nothing
    for i in range(20):
        board.look(shown(i), False)  # still there in the break, as a ticker would be
    assert not board.trusted
    for i in range(scoreboard.GONE):
        board.look(small(scene(i)), False)
    assert board.trusted and board.visible is None
    board.look(shown(60), False)
    assert board.visible is None
    board.look(shown(61), False)
    assert board.visible is True


def test_goes_by_the_scoreboard_on_a_channel_without_a_logo(logos):
    def step(sounds, picture):
        return lambda known: (known.game(sounds), picture)[1]

    pictures = [step(True, with_score(scene(i), i)) for i in range(25)]
    pictures += [step(False, scene(i)) for i in range(30, 45)]  # commercials
    pictures += [step(False, with_score(scene(i), i)) for i in range(50, 56)]  # back, not yet by the sound
    pictures += [step(True, scene(i)) for i in range(60, 64)]  # a replay
    said, known = answers([], pictures)
    assert said[:40] == [None] * 40
    assert said[42:45] == [True] * 3
    assert said[-1] is None
    assert not list(logos.glob("*.npz")) if logos.exists() else True


def test_the_logo_of_the_last_channel_is_not_missed_forever(logos, monkeypatch):
    monkeypatch.setattr(screen, "SEARCH_S", 0.2)
    a = screen.save("a", screen.learn(with_logo(scene(i)) for i in range(20)))

    def later(i):
        time.sleep(0.02)
        return scene(i)

    pictures = [with_logo(scene(i)) for i in range(5)] + [lambda known, i=i: later(i) for i in range(5, 60)]
    said, _ = answers([a], pictures)
    assert said[4] is True and False in said and said[-1] is None


def test_what_is_not_there_is_looked_for_less_and_less(logos, monkeypatch):
    tries = []
    monkeypatch.setattr(screen, "_apart", lambda work, *args: tries.append(work) or work(*args))
    monkeypatch.setattr(scoreboard, "find", lambda seen: [])
    answers([], [scene(i % 40) for i in range(200)])
    assert tries.count(screen.find) == 3  # after 20, 60 and 140 pictures


def rink(i, top=60, level=225):
    """The wide view of a hockey game: a dark crowd above bright ice with some players on it."""
    picture = scene(i) * 0.4
    picture[top + 340 :] = level
    r = np.random.default_rng(i)
    for y, x in zip(r.integers(450, 950, 10), r.integers(0, 1800, 10)):
        picture[y : y + 90, x : x + 40] = 30
    return picture


def test_ice_is_not_any_white_picture():
    look = lambda picture: scoreboard.ice_color(scoreboard.tiny(picture)) is not None  # noqa: E731
    assert all(look(rink(i)) for i in range(20))
    assert not any(look(scene(i)) for i in range(20))
    assert not look(np.full((1080, 1920), 225.0))  # white all over
    assert not look(rink(1, level=255))  # a product on a white table
    ice = np.repeat(scoreboard.tiny(rink(1))[:, :, :1], 3, axis=2)
    assert scoreboard.ice_color(ice) is not None
    for color in ((90, 160, 70), (230, 200, 150), (150, 190, 240)):  # grass, a wooden floor, the sky
        picture = ice.copy()
        picture[ice[:, :, 0] > 200] = color
        assert scoreboard.ice_color(picture) is None


def test_ice_ends_a_break_only_when_the_game_was_on_ice(logos):
    def step(sounds, picture):
        return lambda known: (known.game(sounds), picture)[1]

    back = [step(False, scene(i)) for i in range(10)] + [step(False, rink(i)) for i in range(60, 66)]
    said, _ = answers([], [step(True, rink(i)) for i in range(30)] + back)
    assert said[30:40] == [None] * 10 and said[42:46] == [True] * 4
    said, _ = answers([], [step(True, scene(i)) for i in range(30)] + back)
    assert said == [None] * len(said)


def test_ice_up_to_the_top_counts_in_the_color_of_this_game():
    ice = scoreboard.Ice()
    blue = np.array([-2, 0, 8])
    for i in range(30):
        ice.look(scoreboard.tiny(rink(i)) + blue, True)
    assert ice.trusted
    for color, there in (((221, 223, 230), True), ((225, 225, 225), None), ((242, 242, 250), None), ((255, 255, 255), None)):
        for _ in range(4):
            ice.look(np.full((54, 96, 3), color), False)
        assert ice.visible is there, color


@pytest.mark.parametrize("height, width", [(2160, 3840), (1080, 1920), (768, 1366)])
def test_parts_of_a_screen_are_those_of_the_whole(height, width):
    rgb = np.random.default_rng(0).integers(0, 255, (27, 48, 3), dtype=np.uint8)
    rgb = np.kron(rgb, np.ones((height // 27 + 1, width // 48 + 1, 1), np.uint8))[:height, :width]
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24").reformat(format="bgr0")
    picture = screen.Picture(frame)
    whole = frame.reformat(picture.width, 1080, "gray", interpolation="AREA").to_ndarray().astype(np.float32)
    close = lambda a, b: a.shape == b.shape and np.mean(np.abs(a.astype(float) - b) < 6) > 0.9  # noqa: E731
    assert close(picture.corners(), screen.corners(whole))
    assert close(picture.part(100, 200, 300, 400), whole[100:400, 200:600])
    assert close(picture.part(100, 200, 300, 400, half=True), scoreboard.shrink(whole)[50:200, 100:300])
    tiny = frame.reformat(96, 54, "rgb24", interpolation="AREA").to_ndarray()
    assert picture.tiny().shape == tiny.shape and np.mean(np.abs(picture.tiny() - tiny) < 25) > 0.9
