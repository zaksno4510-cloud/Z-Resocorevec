"""言葉で言う：元の位置からずれている／元の絵に無い筋が入っている／あった筋が無い"""
import numpy as np
import cv2

from zreso import trait as T


def _wall(plate=0., crack=False, joint=True):
    v = np.full((160, 200), 150, np.float32)
    if joint:
        v[:, 40:43] = 95
    v[60:100, 90:150] = 200
    if plate:
        v = cv2.warpAffine(v, np.float32([[1, 0, plate], [0, 1, 0]]), (200, 160), borderMode=cv2.BORDER_REPLICATE)
    if crack:
        cv2.polylines(v, [np.int32([(60, 120), (85, 128), (110, 124), (140, 140)])], False, 90, 2)
    return cv2.GaussianBlur(v, (0, 0), .7)


def _said(a, b):
    n, lab = cv2.connectedComponents(np.uint8(np.abs(b - a) > 15), connectivity=8)
    out = []
    for k in range(1, n):
        m = lab == k
        got = T.of(m, a, b, np.median((b - a)[m], keepdims=True))
        out.append(got and got["what"])
    return out


def test_a_new_line_is_a_streak():
    assert _said(_wall(), _wall(crack=True)) == ["streak"]


def test_a_moved_plate_is_a_shift_not_a_streak():
    a, b = _wall(joint=False), _wall(joint=False, plate=2.)
    assert _said(a, b) == ["shift", "shift"]


def test_a_line_that_went_away():
    assert _said(_wall(), _wall(joint=False)) == ["line_gone"]


def test_a_round_spot_is_none_of_them():
    b = _wall()
    cv2.circle(b, (170, 30), 8, 60, -1)
    assert _said(_wall(), b) == [None]


def test_length_and_width():
    y, x = np.mgrid[:60, :120].astype(float)
    way = np.float64([90, 20]) / np.hypot(90, 20)
    along, off = (x - 10) * way[0] + (y - 20) * way[1], np.abs((x - 10) * way[1] - (y - 20) * way[0])
    far, wide = T.slim((off <= 1.5) & (along >= 0) & (along <= 92))              # 長さ 92、幅 3 の、斜めの線
    assert abs(far - 92) < 5 and abs(wide - 3) < .3
