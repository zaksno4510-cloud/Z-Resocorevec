"""続けて撮った絵を重ねる：一枚では雑音に埋もれる傷が、四枚で見える"""
import cv2
import numpy as np
import pytest

from zreso.compare import CompareError, compare
from zreso.read import Picture
from zreso.say import to
from zreso.shots import pile


def shot(seed, flaw=0., move=(0, 0)):
    r = np.random.default_rng(seed)
    y, x = np.mgrid[:240, :320].astype(np.float32)
    v = 100 + 15 * np.sin(x / 40) * np.cos(y / 30)
    v[60:120, 200:260] += 40
    v[150:200, 40:90] -= 30
    v += flaw * ((x - 130) ** 2 + (y - 90) ** 2 <= 9)
    v = cv2.warpAffine(cv2.GaussianBlur(v, (0, 0), 1), np.float32([[1, 0, move[0]], [0, 1, move[1]]]), (320, 240), borderMode=cv2.BORDER_REPLICATE)
    return Picture(np.float32(v + r.normal(0, 4, v.shape)), name=str(seed))


def test_four_shots_halve_the_noise_and_stay_in_place():
    one = shot(1)
    many = pile([one, shot(2, move=(1.4, -.6)), shot(3, move=(-2, 1)), shot(4)])
    clean = pile([shot(k) for k in range(100, 132)]).stored
    rest = lambda p: (p.stored - clean)[10:-10, 10:-10].std()                                   # noqa: E731
    assert many.stored.shape == one.stored.shape and rest(many) < .62 * rest(one)


def test_a_weak_flaw_shows_with_four_shots():
    old = pile([shot(k) for k in range(50, 58)])
    at = lambda g: any(np.hypot(c["at"][0] - 130, c["at"][1] - 90) < 5 for c in g["changes"])                # noqa: E731
    one = sum(at(compare(old, shot(s * 10, 4.4))) for s in range(1, 6))
    four = sum(at(compare(old, pile([shot(s * 10 + k, 4.4, (k * .5, -k * .3)) for k in range(4)]))) for s in range(1, 6))
    assert four >= 4 and four > one, (one, four)


def test_different_sizes_are_refused():
    a = shot(1)
    with pytest.raises(CompareError):
        pile([a, Picture(a.stored[:100])])


def passing(p, at=(250, 180), value=20):
    v = p.stored.copy()
    cv2.circle(v, at, 9, value, -1, cv2.LINE_AA)
    return Picture(v, name=p.name)


@pytest.fixture(scope="module")
def plain():
    return pile([shot(k, move=(k * .4, -k * .3)) for k in range(4)])


@pytest.mark.parametrize("where", [0, 2])
def test_a_thing_in_one_shot_only_is_left_out_but_told(where, plain):
    shots = [shot(k, move=(k * .4, -k * .3)) for k in range(4)]
    got = pile([passing(p) if k == where else p for k, p in enumerate(shots)])
    here = np.hypot(*(np.mgrid[:240, :320] - np.array([180, 250])[:, None, None])) < 14
    assert np.abs(got.stored - plain.stored)[here].max() < 12 and not plain.notes                          # 入れたままなら 25 ほど暗く残る
    assert len(got.notes) == 1 and any(f"({x}, " in to("ja", got.notes[0]) for x in (249, 250, 251))


def test_two_shots_that_disagree_are_averaged_and_told():
    for got in (pile([shot(1), passing(shot(2))]), pile([shot(1), passing(shot(2)), passing(shot(3)), shot(4)])):
        assert len(got.notes) == 1 and got.stored[180, 250] < shot(1).stored[180, 250] - 15


def test_a_flaw_in_every_shot_is_never_left_out():
    assert not pile([passing(shot(k, move=(k * .4, 0)), (250 + round(k * .4), 180)) for k in range(4)]).notes
