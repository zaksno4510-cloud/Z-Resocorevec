"""雑音のくせ（横しま・網目・むら）を引く。引いてよいのは雑音だけで、本物の変化は引かない。引いた時は必ず言う"""
import cv2
import numpy as np
import pytest

from test_compare import P
from zreso.compare import Rules, compare
from zreso.report import say_changes

SHAPE = (320, 360)
y, x = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(np.float32)


def thing(*marks):
    """縁のある物をいくつか置いた絵。marks：(よこ, たて, 直径, 差)"""
    v = 20000 + 3 * x
    for a, b, r, h in ((70, 80, 30, 25000), (250, 70, 24, 27000), (300, 240, 34, 17000), (90, 250, 26, 23500)):
        cv2.circle(v, (a, b), r, float(h), -1, cv2.LINE_AA)
    for a, b, d, h in marks:
        m = np.zeros(SHAPE, np.float32)
        cv2.circle(m, (a, b), d // 2, 1., -1, cv2.LINE_AA)
        v = v + h * m
    return cv2.GaussianBlur(v, (0, 0), .9)


def shot(v, seed, habit=None, white=90.):
    r = np.random.default_rng(seed)
    n = white * r.normal(0, 1, SHAPE)
    if habit == "横しま":
        n += 120 * np.repeat(r.normal(0, 1, (SHAPE[0], 1)), SHAPE[1], 1)
    elif habit == "たてしま":
        n += 120 * np.repeat(r.normal(0, 1, (1, SHAPE[1])), SHAPE[0], 0)
    elif habit == "くり返し":
        n += 120 * (np.sin(2 * np.pi * (.8 * x + .6 * y) / 6.4 + r.uniform(0, 7)) + np.sin(2 * np.pi * (.8 * y - .6 * x) / 6.4 + r.uniform(0, 7)))
    return np.uint16(np.rint(v + n))


def near(c, a, b, away=6):
    X, Y, w, h = c["box"]
    return X - away <= a <= X + w + away and Y - away <= b <= Y + h + away


@pytest.mark.parametrize("habit", ("横しま", "たてしま", "くり返し"))
def test_habit_is_removed_and_told(habit):
    """くせに埋もれた弱い傷（全部の雑音の 1.5 倍）が見え、ほかは知らせない。引いた事を言う"""
    got = compare(P(shot(thing(), 1, habit)), P(shot(thing((180, 170, 12, 225.)), 2, habit)))
    assert len(got["changes"]) == 1 and near(got["changes"][0], 180, 170)
    assert habit in got["habit"]["kind"] and got["habit"]["share"] > .4
    assert "くせ" in say_changes(got)


@pytest.mark.parametrize("much", (600., 6000.))
def test_strong_find_leaves_no_shadow(much):
    """強い傷の左右に、引きすぎの影を作らない。大きさも強さも、しまの無い絵と同じように言う"""
    got, plain = (compare(P(shot(thing(), 1, h)), P(shot(thing((180, 170, 20, much)), 2, h)))["changes"] for h in ("横しま", None))
    assert len(got) == len(plain) == 1
    (v, e), (w, _) = (q[0]["size"]["diameter"] for q in (got, plain))
    assert abs(v - w) < max(3 * e, .3) and .6 < got[0]["strength"] / plain[0]["strength"] < 1.5


@pytest.mark.parametrize("seed", range(3))
def test_plain_noise_has_no_habit(seed):
    for s in (0, .7, 1.6, 2.2):
        r = np.random.default_rng(seed)
        a, b = (thing() + (lambda n: 120 * n / n.std())(cv2.GaussianBlur(r.normal(0, 1, SHAPE), (0, 0), s) if s else r.normal(0, 1, SHAPE)) for _ in range(2))
        got = compare(P(np.uint16(a)), P(np.uint16(b)))
        assert "habit" not in got and not got["changes"]


def test_one_new_scratch_is_not_a_habit():
    """横に長い傷が一本できたのは、くせではない"""
    v = thing()
    v[160:162, 20:340] += 700
    got = compare(P(shot(thing(), 1)), P(shot(v, 2)))
    assert "habit" not in got and any(c["box"][2] > 250 for c in got["changes"])


def test_same_scratch_is_seen_among_stripes():
    """横しまの中でも、絵の端まで届かない長い傷は残る"""
    v = thing()
    v[160:163, 130:230] += 900
    got = compare(P(shot(thing(), 1, "横しま")), P(shot(v, 2, "横しま")))
    assert any(near(c, 180, 161) and c["box"][2] > 50 for c in got["changes"])


def test_limit_is_honest_with_a_habit():
    """「この絵で見つけられる一番弱い差」と言った強さの傷を、9 割がた見つける"""
    a = P(shot(thing(), 1, "横しま"))
    weak = compare(a, P(shot(thing(), 2, "横しま")))["limit"]
    d, h = weak[1]["diameter_px"], weak[1]["least_difference"]
    at = [(180, 40), (180, 100), (180, 160), (180, 220), (180, 280)]
    found = 0
    for seed in (2, 3):
        got = compare(a, P(shot(thing(*((*p, int(d), 1.15 * h) for p in at)), seed, "横しま")))["changes"]      # 1.15：素材のぼけで薄まる分
        found += sum(any(near(c, *p) for c in got) for p in at)
    assert found >= 8


def test_change_of_the_whole_value_is_kept():
    """値に意味がある絵で、全体の値が上がったのは、くせとして引かない"""
    got = compare(P(shot(thing(), 1, "横しま")), P(shot(thing() + 900, 2, "横しま")), Rules(light="keep"))
    assert got["verdict"] != "違いは見つからない"


@pytest.mark.parametrize("habit", (None, "横しま"))
def test_uneven_light_does_not_bend(habit):
    """照明が場所でゆるく変わっただけ・しまの雑音だけの絵を、「なだらかにずれた」と読み違えない（前は、縁の無い所を何 px も曲げた）"""
    got = compare(P(shot(thing(), 1, habit)), P(shot(thing() * (.95 + .06 * x / SHAPE[1]), 2, habit)))
    assert got["place"].get("bend_px", 0) < .5 and not got["changes"]


def test_bent_cloth_is_a_bend_not_a_habit():
    """目のある布が、なだらかにずれた時。くり返しに見えても、ずれとして直して、量を言う"""
    v = lambda x, y: thing() + 1500 * np.sin(2 * np.pi * x / 11.3) * np.sin(2 * np.pi * y / 9.1)                    # noqa: E731
    bump = 1.8 * np.exp(-((x - 180) ** 2 + (y - 160) ** 2) / 2 / 70 ** 2)
    got = compare(P(shot(v(x, y), 1)), P(shot(v(x + bump, y), 2)))
    assert got["place"].get("bend_px", 0) > 1.2
