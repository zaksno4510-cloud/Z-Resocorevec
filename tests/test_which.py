"""大きな物が少しだけ動いた時の元と先・消えた物を明るさのせいにしない事"""
import cv2
import numpy as np
import pytest

from zreso import places
from zreso.compare import compare
from zreso.read import Picture


def plate(at, back=155):
    v = np.full((240, 340), back, np.uint8)
    for q in ((90, 200), (280, 45), (250, 195)):              # 動かない穴（位置の手がかり）
        cv2.circle(v, q, 12, 40, -1)
    if at:
        x, y = at
        cv2.rectangle(v, (x - 30, y - 42), (x + 30, y + 42), 80, -1)
    return np.float32(v)


@pytest.mark.parametrize("at", ((160, 120), (40, 46), (300, 100)))
@pytest.mark.parametrize("step", ((9, -4), (-9, 4), (0, 10), (-9, 0)))
def test_a_small_shift_of_a_big_part_points_the_right_way(step, at):
    """画像の隅では、まわりより、部品の中身の方が広く写る"""
    A, B = plate(at), plate((at[0] + step[0], at[1] + step[1]))
    D, numbers, rows = B - A, np.zeros(A.shape, np.int32), []
    for no, m in ((1, D > 0), (2, D < 0)):                    # 明るくなった所＝暗い部品が居なくなった所
        numbers[m] = no
        ys, xs = np.nonzero(m)
        rows.append({"no": no, "kind": "変わった", "at": [xs.mean(), ys.mean()], "box": [xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1], "px": int(m.sum()), "difference": float(D[m].mean()), "size": {"area": [float(m.sum()), 1]}})
    old, new = places.moved(rows, A[..., None], B[..., None], numbers)
    assert (old["kind"], new["kind"]) == ("動いた（元の所）", "動いた（来た所）")
    assert np.dot(old["move"], step) > 0


def test_a_part_that_is_gone_is_not_blamed_on_the_light():
    see = lambda v, seed: Picture(cv2.GaussianBlur(v, (0, 0), .9) + np.random.default_rng(seed).normal(0, 2, v.shape).astype(np.float32))          # noqa: E731
    top = compare(see(plate((160, 120)), 1), see(plate(None), 2))["changes"][0]
    assert top["cause"]["light"] < .5 and top["trust"] == "red"
