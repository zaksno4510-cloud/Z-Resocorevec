"""群の色分け：すき間なし・離れた同じ物は同じ色・前と今で同じ割り当て・小さい濃さの違いは島になる"""
import cv2
import numpy as np

from zreso import groups as G


def board(extra=False):
    v = np.full((160, 220, 3), (30, 80, 160), np.float32)
    v[30:60, 20:50] = v[90:120, 150:190] = (200, 200, 190)             # 離れた、同じ質の二つ
    v[100:130, 30:80] = (180, 120, 40)
    if extra:
        v[40:52, 120:134] = (180, 40, 30)
    return cv2.GaussianBlur(v, (0, 0), .8) + np.random.default_rng(int(extra)).normal(0, 2, v.shape).astype(np.float32)


def test_every_pixel_belongs_to_a_group_at_every_level():
    got = G.split(board())
    assert all((m > 0).all() for m in got["levels"])
    for small, big in zip(got["levels"], got["levels"][1:]):           # 細かい群は、必ず一つの大きい群の中
        first = np.zeros(small.max() + 1, int)
        first[small.ravel()] = big.ravel()
        assert (first[small] == big).all()


def test_apart_but_same_kind_shares_a_colour_and_before_matches_now():
    was, now = G.view([board(), board(True)])
    at = lambda p, x, y: tuple(p[y, x])                                                        # noqa: E731
    assert at(was, 35, 45) == at(was, 170, 105) == at(now, 35, 45) == at(now, 170, 105)
    assert len({at(was, 35, 45), at(was, 5, 5), at(was, 55, 115)}) == 3
    assert at(was, 5, 5) == at(now, 5, 5) and at(now, 127, 46) != at(was, 127, 46)              # 増えた物だけ、色が変わる


def test_a_small_denser_spot_is_an_island():
    y, x = np.mgrid[:200, :260].astype(np.float32)
    v = 1000 + 2 * x + 60 * np.sin(y / 12) + 60 * np.exp(-((x - 130) ** 2 + (y - 100) ** 2) / 50) + np.random.default_rng(1).normal(0, 5, x.shape)
    p = G.view([np.float32(v)])[0]
    plain = G.view([np.float32(v - 60 * np.exp(-((x - 130) ** 2 + (y - 100) ** 2) / 50))])[0]
    assert tuple(p[100, 130]) != tuple(plain[100, 130]) and p.shape == (200, 260, 3)
