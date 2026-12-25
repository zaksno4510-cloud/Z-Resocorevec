"""いくつもの見方（モード）を一つの入口から：選び方、どの見方で見えたか、動かせない時の言い方"""
import cv2
import numpy as np
import pytest

from zreso import look as LO, palette as PL
from zreso.compare import CompareError
from zreso.read import Picture


def scene(seed, dark=False, tint=False):
    r = np.random.default_rng(seed)
    y, x = np.mgrid[:240, :320].astype(np.float32)
    v = np.stack([120 + 12 * np.sin(x / 45), 110 + 12 * np.cos(y / 35), 100 + 0 * x], -1)
    v[60:120, 210:270] += 45
    v[150:200, 40:90] -= 35
    if dark:
        v[(x - 130) ** 2 + (y - 90) ** 2 <= 36] -= 45
    if tint:
        v[(x - 160) ** 2 + (y - 190) ** 2 <= 100] += (35, 0, -35)
    return Picture(np.float32(cv2.GaussianBlur(v, (0, 0), 1) + r.normal(0, 3, v.shape)), name=str(seed))


def at(got, x, y):
    return next((f for f in got["found"] if np.hypot(f["at"][0] - x, f["at"][1] - y) < 12), None)


def test_auto_picks_what_the_given_pictures_allow():
    a, b = scene(1), scene(2)
    assert LO.choose("auto", b, [a]) == ["before", "line"]
    assert LO.choose("auto", b, [a, a]) == ["before", "past", "line"]
    assert LO.choose("auto", b) == ["peers", "plain", "base"] and LO.choose("auto", Picture(b.stored[..., 0])) == ["peers", "plain"]
    assert set(LO.choose("all", b, [a])) == {"before", "line", "peers", "plain", "mirror", "base"}


def test_what_cannot_run_says_what_it_needs():
    grey = Picture(scene(1).stored[..., 0])
    for mode in ("goods", "before", "base", "nothing"):
        with pytest.raises(CompareError):
            LO.choose(mode, grey)


def test_each_find_tells_which_ways_saw_it():
    got = LO.look(scene(2, dark=True, tint=True), [scene(1)], mode="before,base")
    dark, tint = at(got, 130, 90), at(got, 160, 190)
    assert got["verdict"] == "違う所がある" and "before" in dark["seen_by"] and tint is not None
    assert set(got["modes"]) == {"before", "base"} and all("sure" in m for m in got["modes"].values())
    assert [f["no"] for f in got["found"]] == list(range(1, len(got["found"]) + 1))


def test_one_way_failing_does_not_stop_the_others(monkeypatch):
    def broken(*a, **k):
        raise CompareError("重ならない")
    monkeypatch.setattr(PL, "together", broken)
    got = LO.look(scene(2, dark=True), [scene(1)], mode="before,line")
    assert "why_not" in got["modes"]["line"] and at(got, 130, 90) and got["notes"]


def test_parts_are_a_way_of_their_own():
    """良品の台帳があれば、「無い・ある」も一つの見方として数える"""
    from test_parts import _board

    from zreso.normal import build
    book = build([Picture(_board(s)) for s in range(8)])
    now = Picture(_board(101, pins=(60, 120)))
    assert LO.choose("auto", now, normal=book) == ["goods", "tint", "part"]
    got = LO.look(now, normal=book)
    lost = at(got, 90, 60)
    assert lost["sure"] and "part" in lost["seen_by"] and "goods" in lost["seen_by"]
