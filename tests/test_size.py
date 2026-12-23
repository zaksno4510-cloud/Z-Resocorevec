"""大きさ・幅・長さ・動き：答えの分かっている絵で、言った誤差の中に本当の値が入るか"""
import cv2
import numpy as np
import pytest

from test_compare import P
from zreso.compare import compare
from zreso.report import say_changes
from zreso.size import tell

BLUR = 1.1


def paint(*marks, seed=0, shape=(240, 260), sd=60., ground=0.):
    """8 倍で描いて縮め、ぼかし、雑音を足す。marks：(輪郭, 濃さ)。左と下に、変わらない帯（ぼけと位置の手がかり）"""
    y, x = np.mgrid[:shape[0], :shape[1]]
    v = 20000 + ground * np.sin(x / 30) * np.cos(y / 25)
    v[:, 20:32] += 5000
    v[212:222] += 4000
    for p, h in marks:
        big = np.zeros((shape[0] * 8, shape[1] * 8), np.uint8)
        cv2.fillPoly(big, [np.int32(np.round((np.float64(p) + .5) * 8 - .5)).reshape(-1, 1, 2)], 255)
        v += h * (cv2.resize(big, shape[::-1], interpolation=cv2.INTER_AREA) / 255.)
    v = cv2.GaussianBlur(v, (0, 0), BLUR) + np.random.default_rng(seed).normal(0, sd, shape)
    return np.uint16(np.rint(v))


def disc(x, y, d, q=1.):
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return np.stack([x + d / 2 * q * np.cos(t), y + d / 2 / q * np.sin(t)], 1)


def crack(x, y, width, long, turn=.4):
    s = np.linspace(-long / 2, long / 2, 100)
    a = turn + .3 * np.sin(s / 20)
    p = np.cumsum(np.stack([np.cos(a), np.sin(a)], 1), 0) * (s[1] - s[0])
    p += np.float64([x, y]) - p.mean(0)
    n = np.stack([-np.sin(a), np.cos(a)], 1) * width / 2
    return np.concatenate([p + n, (p - n)[::-1]])


def only(old, new, **k):
    got = compare(P(old, **k), P(new, **k))
    assert got["changes"], got["verdict"]
    return max(got["changes"], key=lambda c: c["px"])


def within(true, said, most):
    """本当の値が誤差の 3 倍の中にあり、その誤差も広過ぎない"""
    v, e = said
    assert np.linalg.norm(np.subtract(v, true)) < 3 * e and e < most, (true, said)


@pytest.mark.parametrize("d", (8, 14, 30))
@pytest.mark.parametrize("h", (1500, -900))
def test_area(d, h):
    c = only(paint(seed=1), paint((disc(140.3, 120.6, d, 1.15), h), seed=2))
    within(np.pi * d * d / 4, c["size"]["area"], .12 * d * d)
    within(d, c["size"]["diameter"], .08 * d)


def test_too_small_says_only_the_most():
    c = only(paint(seed=1), paint((disc(140.3, 120.6, 2.4), 2500), seed=2))
    assert "area" not in c["size"] and np.pi * 1.2 ** 2 < c["size"]["most"] < 40


@pytest.mark.parametrize("width", (3.2, 5.))
def test_crack(width):
    c = only(paint(seed=3), paint((crack(140, 120, width, 90), 1200), seed=4))
    within(width, c["size"]["width"], .4)
    within(90, c["size"]["length"], 1.5)


def test_hairline_says_only_the_most():
    """ぼけより細い線の幅は「これ以下」。細さを言い当てたふりをしない。長さは言える"""
    c = only(paint(seed=3), paint((crack(140, 120, .8, 90), 2500), seed=4))
    assert "width" not in c["size"] and .8 < c["size"]["width_most"] < 4
    within(90, c["size"]["length"], 1.5)


def test_weak_crack_is_followed_to_the_end():
    """雑音に近い弱い線でも、道が途中でそれない（端まで見えているのに短く言わない）"""
    for seed in range(4):
        c = only(paint(seed=30 + seed), paint((crack(140, 120, 1.6, 110), 420), seed=40 + seed))
        assert abs(c["size"]["length"][0] - 110) < 8, c["size"]


@pytest.mark.parametrize("step", ((5.3, -2.4), (-14.6, 9.2), (31.5, 40.2)))
def test_move(step):
    c = only(paint((disc(130, 110, 18), 1500), seed=5, ground=300), paint((disc(130 + step[0], 110 + step[1], 18), 1500), seed=6, ground=300))
    within(step, c["size"]["move"], .6)


def test_two_ends_of_one_big_thing_are_not_two_things():
    """少しだけ動いた大きな物は、両端の三日月だけが違って見える。その間隔を、動いた量と言わない"""
    for seed, step in enumerate(((-1.8, 5.3), (4.5, 2.), (5.5, -1.))):
        got = compare(P(paint((disc(130, 110, 26), 480), seed=50 + seed)), P(paint((disc(130 + step[0], 110 + step[1], 26), 480), seed=60 + seed)))
        said = [c["size"]["move"][0] for c in got["changes"] if "move" in c["size"]]
        assert said and all(np.hypot(*np.subtract(v, step)) < 1.5 for v in said), (step, said)


@pytest.mark.parametrize("d", (27., 20.))
def test_growth(d):
    """地がゆるく起伏していても、前と今の面積の差が出る"""
    c = only(paint((disc(140, 120, 24), 1500), seed=7, ground=400), paint((disc(140, 120, d), 1500), seed=8, ground=400))
    assert c["kind"] in ("形が変わった", "変わった")
    within(np.pi / 4 * (d * d - 24 * 24), c["size"]["area_change"], 25)
    assert np.hypot(*c["size"]["move"][0]) < .5


def test_mm_and_words():
    old, new = paint(seed=1), paint((disc(140.3, 120.6, 14), 1500), seed=2)
    got = compare(P(old, spacing=(.2, .2)), P(new, spacing=(.2, .2)))
    s = got["changes"][0]["size"]
    assert np.isclose(s["area_mm2"][0], s["area"][0] * .04, atol=1e-3) and np.isclose(s["diameter_mm"][0], s["diameter"][0] * .2, atol=1e-3)
    assert "mm²" in say_changes(got) and "直径" in say_changes(got)
    s = compare(P(old, spacing=(.2, .3)), P(new, spacing=(.2, .3)))["changes"][0]["size"]
    assert "area_mm2" in s and "diameter_mm" not in s                     # 縦横の間隔が違うと、直径の mm は一つに決まらない
    assert "mm" not in say_changes(compare(P(old), P(new)))


def test_colour():
    way = np.float64([1, .5, -.4])
    old = np.dstack([paint(seed=s) for s in (1, 2, 3)])
    new = np.dstack([paint((disc(140, 120, 16), 1200 * q), seed=s) for s, q in zip((4, 5, 6), way)])
    within(np.pi * 64, only(old, new)["size"]["area"], 25)


def test_words_do_not_claim_what_is_inside_the_error():
    said = dict(tell({"move": [[.1, .1], .2], "area_change": [3., 4.]}))
    assert "誤差の中" in said["動いた量"] and "誤差の中" in said["面積の変化"] and tell(None) == []


def test_failing_to_measure_never_loses_the_find(monkeypatch):
    """測る所で何が起きても、見つけた違いは残り、理由が付く"""
    import zreso.size as Z

    def broken(*_):
        raise ValueError("試し")
    monkeypatch.setattr(Z, "line", broken)
    c = only(paint(seed=1), paint((disc(140, 120, 14), 1500), seed=2))
    assert c["kind"] == "増えた" and "試し" in c["size"]["why"]


def test_covered_by_another():
    """番号の画素が、ほかの違いに全部上書きされた物"""
    from zreso.size import Sizes
    v = paint(seed=1).astype(float)[..., None]
    s = Sizes(v, v, v * 0, np.full_like(v, 60.), np.ones(v.shape[:2], bool), np.zeros(v.shape[:2], np.int32), None)
    rows = [{"no": 1, "kind": "増えた", "difference": 5., "strength": 9.}]
    s.put(rows)
    assert "重なって" in rows[0]["size"]["why"]


@pytest.mark.parametrize("period", [5.3, 6.4, 7.7])
def test_repeating_noise_does_not_break(period):
    """網目の干渉のように、くり返す雑音。前は、足し合わせた雑音の分散が負になって落ちた"""
    y, x = np.mgrid[:240, :260]
    a, b = (np.uint16(paint(*m, seed=s, sd=50.) + 90. * (np.sin(2 * np.pi * (x * .9 + y * .4) / period + t) + np.sin(2 * np.pi * (y * .9 - x * .4) / period + t)))
            for m, s, t in (((), 1, 0.), (((crack(130, 120, 3, 60), 1500.),), 2, 1.9)))
    got = compare(P(a), P(b))
    hit = [c for c in got["changes"] if c["box"][0] < 130 < c["box"][0] + c["box"][2] and c["box"][1] < 120 < c["box"][1] + c["box"][3]]
    assert hit
    v = hit[0]["size"]
    assert "why" in v or all(np.isfinite(np.ravel(v[k])).all() for k in v)
    if "length" in v:
        assert abs(v["length"][0] - 60) < max(3 * v["length"][1], 3.)


def test_broken_ruler_keeps_the_find(monkeypatch):
    """測る部品がどう転んでも、見つけた違いは消えない"""
    import zreso.size as Z

    def broken(*_):
        raise IndexError("わざと")
    monkeypatch.setattr(Z, "line", broken)
    got = compare(P(paint(seed=1)), P(paint((disc(130, 120, 14), 1500.), seed=2)))
    assert len(got["changes"]) == 1 and "わざと" in got["changes"][0]["size"]["why"]
