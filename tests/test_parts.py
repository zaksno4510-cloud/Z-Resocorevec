"""部品ごとの答え：あるべき物が無い・無いはずの物がある。良品には、何も言わない"""
import numpy as np
import cv2

from zreso import parts

SIZE = 130, 180


def _board(seed, pins=(60, 90, 120), turn=None, blob=False):
    """台の上に、同じ形の棒が等間隔に並ぶ絵。turn は、真ん中の棒の傾き"""
    v = np.full((*SIZE, 3), 60, np.float32)
    for x in pins:
        bar = np.zeros(SIZE, np.float32)
        cv2.rectangle(bar, (x - 3, 35), (x + 3, 85), 1, -1)
        if turn and x == 90:
            bar = cv2.warpAffine(bar, cv2.getRotationMatrix2D((x, 85), -turn, 1), SIZE[::-1])
        v += bar[..., None] * 130
    if blob:
        cv2.circle(v, (150, 105), 8, (200, 200, 200), -1)
    return cv2.GaussianBlur(v, (0, 0), .8) + np.random.default_rng(seed).normal(0, 2, v.shape).astype(np.float32)


GOODS = np.stack([_board(s) for s in range(8)])
USE = np.ones(SIZE, bool)


def _sure(now):
    return [r for r in parts.tell(now, GOODS, USE) if r["sure"] and r["rank"] > 2]


def test_a_good_one_has_nothing():
    assert not _sure(_board(100))


def test_a_missing_part_is_told_as_missing():
    got = _sure(_board(101, pins=(60, 120)))
    assert got[0]["what"] == "missing" and abs(np.nonzero(got[0]["where"])[1].mean() - 90) < 2


def test_a_thing_that_should_not_be_there():
    got = _sure(_board(102, blob=True))
    assert got[0]["what"] == "unexpected" and abs(np.nonzero(got[0]["where"])[1].mean() - 150) < 3


def test_a_leaning_part_is_missing_there_and_present_here():
    """傾いた棒：元の所に「無い」、行った先に「ある」。隣の同じ棒には、何も言わない"""
    got = _sure(_board(103, turn=30))
    side = {r["what"]: np.nonzero(r["where"])[1].mean() for r in got}
    assert set(side) == {"missing", "unexpected"} and side["missing"] < side["unexpected"] < 115
