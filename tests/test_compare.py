import cv2
import numpy as np
import pytest

from make import balls
from zreso.cli import rules
from zreso.compare import Rules, compare
from zreso.read import Picture

RNG = np.random.default_rng


def noisy(v, sd=6, seed=1):
    return np.clip(np.rint(v + RNG(seed).normal(0, sd, v.shape)), 0, 65535).astype(np.uint16)


def scene():
    y, x = np.mgrid[:300, :360].astype(float)
    return balls((300, 360), [((80, 90), 40, 1500), ((200, 250), 55, 700), ((90, 260), 25, 1900)], 1000) + 120 * np.sin(x / 40) * np.cos(y / 50)


def P(a, **k):
    a = np.asarray(a)
    limits = (int(np.iinfo(a.dtype).min), int(np.iinfo(a.dtype).max)) if a.dtype.kind in "iu" else None
    return Picture(a, limits=limits, colours="灰" if a.ndim == 2 else {3: "色", 4: "色と透け"}[a.shape[2]], **k)


def test_same():
    a = noisy(scene())
    assert compare(P(a), P(a.copy()))["verdict"] == "同じ"


def test_only_noise_differs():
    for seed in range(5):
        got = compare(P(noisy(scene(), seed=10 + seed)), P(noisy(scene(), seed=20 + seed)))
        assert got["verdict"] == "違いは見つからない" and got["limit"]


def test_weak_and_small():
    v = scene()
    v[150:156, 100:106] += 22                                # 雑音 6 の、3.7 倍
    got = compare(P(noisy(scene())), P(noisy(v, seed=2)))
    assert [c["kind"] for c in got["changes"]] == ["増えた"]
    c = got["changes"][0]
    assert np.allclose(c["at"], (102.5, 152.5), atol=1.5) and 16 < c["difference"] < 28


@pytest.mark.parametrize("scale", (.01, 1, 40))
def test_unit_does_not_matter(scale):
    """値の単位を変えても、見つかる所は同じ"""
    v = scene()
    v[150:158, 100:108] += 30
    a, b = (scene() + RNG(1).normal(0, 6, v.shape)) * scale, (v + RNG(2).normal(0, 6, v.shape)) * scale
    got = compare(P(a.astype(np.float32)), P(b.astype(np.float32)))
    assert len(got["changes"]) == 1 and abs(got["changes"][0]["difference"] / scale - 30) < 5


def test_gone_and_moved():
    A, B = scene(), scene()
    A[30:40, 150:165] += 300
    A[150:160, 60:75] += 200
    B[150:160, 90:105] += 200
    got = compare(P(noisy(A)), P(noisy(B, seed=2)))
    kinds = sorted(c["kind"] for c in got["changes"])
    assert kinds == sorted(["消えた", "動いた（元の所）", "動いた（来た所）"])
    assert np.allclose(next(c for c in got["changes"] if "to" in c)["move"], (30, 0), atol=1)


def test_shift_turn_light_together():
    v = scene()
    v[150:158, 100:108] += 60
    M = cv2.getRotationMatrix2D((180, 150), 1.2, 1.01)
    M[:, 2] += (4.3, -6.7)
    b = cv2.warpAffine(v, M, (360, 300), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) * .8 + 150
    got = compare(P(noisy(scene())), P(noisy(b, seed=2)))
    want = M @ (103.5, 153.5, 1)
    assert got["place"]["how"] == "重ねた" and abs(got["light"][0]["times"] - .8) < .02
    assert len(got["changes"]) == 1 and np.allclose(got["changes"][0]["at"], want, atol=1.5)


def test_whole_light_is_told_not_hidden():
    got = compare(P(noisy(scene())), P(noisy(scene() + 300, seed=2)))
    assert not got["changes"] and abs(got["light"][0]["plus"] - 300) < 5                      # 合わせたが、必ず書く
    kept = compare(P(noisy(scene())), P(noisy(scene() + 300, seed=2)), rules("values"))
    assert kept["verdict"] != "違いは見つからない"


def test_turned_upside_down():
    v = np.rot90(scene(), 2).copy()
    v[50:58, 100:108] += 80
    got = compare(P(noisy(scene())), P(noisy(v, seed=2)))
    assert got["verdict"] == "違う所がある" and len(got["changes"]) == 1 and any("回っていた" in n for n in got["notes"])


def test_other_things_cannot_be_compared():
    y, x = np.mgrid[:300, :360].astype(float)
    other = 1000 + 500 * np.sin(x / 9) + 400 * np.cos((x + y) / 17)
    got = compare(P(noisy(scene())), P(noisy(other, seed=2)))
    assert got["verdict"] == "比べられない" and got["why"] and not got["changes"]


def test_what_was_not_seen_is_told():
    a, b = noisy(scene()), scene()
    b[150:158, 100:108] += 200
    b = noisy(b, seed=2)
    leave = np.zeros(b.shape, bool)
    leave[130:180, 80:130] = True
    got = compare(P(a), P(b), leave=leave)
    assert not got["changes"] and got["seen"] < .98
    a[:60, :60], b[:60, :60] = 65535, 65535                  # 両方振り切れ
    assert compare(P(a), P(b), leave=leave)["clipped"] > .02
    f = b.astype(np.float32)
    f[130:180, 80:130] = np.nan
    miss = np.isnan(f)
    assert compare(P(a), P(f, missing=miss))["seen"] < .98


def test_kinds_that_do_not_mix():
    a = noisy(scene())
    assert compare(P(a), P(np.dstack([a, a + 1, a])))["verdict"] == "比べられない"
    assert "単位" in compare(P(a, unit="HU"), P(a + 1, unit="℃"))["why"]


def test_colour_only_change():
    a = np.stack([scene() / 10] * 3, -1) + (0, 20, 40)
    b = a.copy()
    b[150:160, 100:110] += (12, -12, 0)                      # 明るさはほとんど同じ、色だけ違う
    r = [np.clip(np.rint(v + RNG(s).normal(0, 2, v.shape)), 0, 255).astype(np.uint8) for s, v in ((1, a), (2, b))]
    got = compare(P(r[0]), P(r[1]))
    assert len(got["changes"]) == 1 and got["changes"][0]["difference"][0] > 6 > -6 > got["changes"][0]["difference"][1]


def test_cel_counts_like_the_first_software():
    """元の twopics と同じ用途：差 40 から、小さ過ぎる所は数えない、同じ絵は同じ"""
    a = np.full((200, 300, 3), 240, np.uint8)
    a[40:140, 40:140] = (200, 60, 60)
    for d, n in ((38, 0), (45, 1)):
        b = a.copy()
        b[60:80, 200:230] -= np.uint8(d)
        assert len(compare(P(a), P(b), rules("cel"))["changes"]) == n, d
    b = a.copy()
    b[100, 200] = 0                                          # 1 画素の点
    assert not compare(P(a), P(b), rules("cel"))["changes"]


def test_hidden_colour_under_glass():
    a = np.zeros((100, 100, 4), np.uint8)
    a[20:80, 20:80] = (200, 100, 50, 255)
    b = a.copy()
    b[:20, :, :3] = 90                                       # 透けた所の下の色は、見えない
    assert not compare(P(a), P(b), Rules(least=5))["changes"]


def test_blank_pictures():
    z = np.full((100, 100), 7, np.uint8)
    b = z.copy()
    b[40:50, 40:50] = 90
    assert compare(P(z), P(z.copy()))["verdict"] == "同じ"
    got = compare(P(z), P(b))
    assert len(got["changes"]) == 1 and got["changes"][0]["box"] == [40, 40, 10, 10]
    one = np.full((5, 5), 7, np.uint8)
    assert compare(P(one), P(one + 1))["verdict"] == "比べられない"
