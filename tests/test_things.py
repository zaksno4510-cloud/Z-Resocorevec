import numpy as np
import pytest

from make import balls
from zreso import things as T
from zreso.ledger import LedgerError, follow, things_in
from zreso.read import Picture
from zreso.volume import Volume

RNG = np.random.default_rng


def flat(shape, items, sd=4., seed=1, **k):
    return Picture((balls(shape, items) + RNG(seed).normal(0, sd, shape)).astype(np.float32), **k)


def solid(shape, items, sd=6., seed=1, **k):
    return Volume((balls(shape, items) + RNG(seed).normal(0, sd, shape)).astype(np.float32), **k)


def say(book, n, t=-1):
    return next(e for e in book["things"] if e["no"] == n)["events"][t]["say"]


def test_space_number_is_only_arithmetic():
    at = RNG(0).integers(0, (7, 11, 13), (50, 3))
    assert np.array_equal(T.place_of(T.space_id(at, (7, 11, 13)), (7, 11, 13)), at)


@pytest.mark.parametrize("make,shape", ((flat, (160, 200)), (solid, (48, 60, 64))))
def test_size_and_place(make, shape):
    mid, r = tuple(n / 2 + .3 for n in shape), 12.4
    got = things_in(make(shape, [(mid, r, 170)]))
    row = next(x for x in got["rows"] if not x["edge"])
    assert len(got["rows"]) == 2 and abs(row["diameter"] - 2 * r) < 3 * row["diameter_error"] + .05
    assert np.allclose(row["at"], mid, atol=.1) and abs(row["value"] - 170) < 1 and max(row["urchin"]["shares"]) < 1.04


def test_real_size():
    row = things_in(flat((160, 200), [((80, 100), 10, 170)], spacing=(.5, .5)))["rows"][1]
    assert abs(row["diameter_mm"] - 10) < .1 and abs(row["mm2"][0] - np.pi * 25) < 1
    v = things_in(solid((30, 60, 64), [((15, 30, 32), 9, 170)], spacing=(2., 1., 1.)))["rows"][1]
    assert abs(v["mm3"][0] / (4 / 3 * np.pi * 9 ** 3 * 2) - 1) < .02


def test_touching_things_of_near_values():
    v = np.full((120, 160), 100.)
    v[30:90, 30:80], v[30:90, 80:130] = 150, 165             # くっついていて、差は雑音の 3.75 倍
    lab = things_in(Picture((v + RNG(1).normal(0, 4, v.shape)).astype(np.float32)), apart=3.)["labels"]
    assert len(np.unique(lab)) == 3 and np.mean(lab[32:88, 32:78] == lab[60, 50]) > .99 and np.mean(lab[32:88, 82:128] == lab[60, 100]) > .99


def test_same_values_touching_are_one():
    """同じ値でくっついた物は、値だけでは分けられない。分けたふりをしない"""
    v = np.full((120, 160), 100.)
    v[30:90, 30:130] = 150
    assert things_in(Picture((v + RNG(1).normal(0, 4, v.shape)).astype(np.float32)))["labels"].max() == 2


OLD = [((60, 70), 20, 170), ((150, 200), 14, 60), ((60, 220), 16, 140), ((180, 80), 12, 200)]


def test_ledger_tells_each_kind_apart():
    z = (240, 300)
    mid = [((60, 70), 20.8, 170), ((150, 212), 14, 60), ((60, 220), 16, 140), ((180, 80), 12, 215), ((120, 120), 9, 180)]
    moved = [((y + 3.4, x - 2.2), r, v) for (y, x), r, v in mid]
    second = flat(z, moved, seed=2)
    second.stored = second.stored * 1.2 + 15                 # 露出も違う
    book = follow([flat(z, OLD), second, flat(z, mid[:2] + mid[3:], seed=3)], ["前", "中", "今"])
    assert abs(book["times"][1]["light"]["times"] - 1 / 1.2) < .01
    assert [say(book, n, 0) for n in range(1, 7)] == [["変わったとは言えない"], ["大きくなった"], ["変わったとは言えない"], ["動いた"], ["値が上がった"], ["新しく現れた"]]
    assert abs(book["things"][1]["events"][0]["from_before"]["size"][0] - 8.16) < 1.1        # 直径 4 % ＝ 面積 8.16 %
    assert [e["state"] for e in book["things"]] == ["ある", "ある", "消えた", "ある", "ある", "ある"]
    assert say(book, 2) == ["変わったとは言えない"] and book["things"][1]["events"][1]["say_from_first"] == ["大きくなった"]


def test_nothing_changed_says_nothing():
    z = (240, 300)
    said = [say(follow([flat(z, OLD, seed=2 * s), flat(z, OLD, seed=2 * s + 1)], ["前", "今"]), n) for s in range(4) for n in range(1, 6)]
    assert said == [["変わったとは言えない"]] * 20


def test_comes_back_with_the_same_number():
    z = (240, 300)
    book = follow([flat(z, OLD), flat(z, OLD[:3], seed=2), flat(z, OLD, seed=3)], list("abc"))
    assert len(book["things"]) == 5 and [e["say"][0] for e in book["things"][4]["events"]] == ["消えた", "また現れた"]


def test_solid_ledger():
    z = (48, 72, 72)
    a = [((20, 24, 24), 9, 170), ((26, 50, 50), 7, 60)]
    b = [((20, 24, 24), 9.27, 170), ((26, 50, 50), 7, 60), ((36, 20, 54), 5, 150)]
    book = follow([solid(z, a), solid(z, [((p[0] + 1.3, p[1] - 2.4, p[2] + 3.1), r, v) for p, r, v in b], seed=2)], ["前", "今"])
    assert [say(book, n) for n in range(1, 5)] == [["変わったとは言えない"], ["大きくなった"], ["変わったとは言えない"], ["新しく現れた"]]
    assert np.allclose(book["times"][1]["place"]["shift"], (-1.3, 2.4, -3.1), atol=.12)


def test_enlarged_picture_is_not_growth():
    """写りが 5 % 大きいだけ（実寸不明）なら、物が大きくなったとは言わない"""
    z = (240, 300)
    c = np.float64([119.5, 149.5])
    big = [(tuple((np.float64(p) - c) * 1.05 + c), r * 1.05, v) for p, r, v in OLD]
    book = follow([flat(z, OLD), flat(z, big, seed=2)], ["前", "今"])
    assert abs(book["times"][1]["place"]["size"] - 1 / 1.05) < .002
    assert all(say(book, n) == ["変わったとは言えない"] for n in range(1, 6))


def test_refusals():
    p = flat((60, 60), [])
    with pytest.raises(LedgerError):
        follow([p])
    with pytest.raises(LedgerError):
        follow([p, solid((20, 20, 20), [])])
