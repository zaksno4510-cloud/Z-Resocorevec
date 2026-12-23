"""斜めから撮った分（パース）・撮った遠さ・細かさの違い"""
import cv2
import numpy as np
import pytest

from zreso import align as AL, focus as FO, normal as N, tilt as TL
from zreso.compare import Rules, compare
from zreso.read import Picture

BIG, SIDE = 900, 420
EDGE = (BIG - SIDE) // 2


def P(v):
    return Picture(stored=v, limits=(0, 255))


def scene(seed=0, spot=None):
    """部品の並んだ板。spot：真ん中の絵の、その場所に付けた傷"""
    r = np.random.default_rng(seed)
    v = np.full((BIG, BIG), 120, np.uint8)
    for _ in range(330):
        x, y = (int(q) for q in r.integers(0, BIG, 2))
        a, b = int(r.integers(6, 30)), int(r.integers(5, 16))
        tone = int(r.integers(35, 225))
        if r.random() < .4:
            cv2.circle(v, (x, y), b, tone, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(v, (x - a, y - b), (x + a, y + b), tone, -1)
    v = cv2.GaussianBlur(v.astype(np.float32), (0, 0), .8)
    if spot:
        q = v.copy()
        cv2.circle(q, (spot[0] + EDGE, spot[1] + EDGE), 6, 250., -1, cv2.LINE_AA)
        v = np.where(v > 150, np.minimum(q, 20) * (q != v) + v * (q == v), q)          # 明るい所では黒い点
    return v


def view(tilt=0., way=30., turn=0., far=1., shift=(0., 0.)):
    """今の絵の画素 → 前の絵の画素"""
    f, c, way = 1.2 * SIDE, (SIDE - 1) / 2, np.radians(way)
    R = cv2.Rodrigues(np.float64([np.cos(way), np.sin(way), 0]) * np.radians(tilt))[0] @ cv2.Rodrigues(np.float64([0, 0, np.radians(turn)]))[0]
    K = np.float64([[f, 0, c], [0, f, c], [0, 0, 1]])
    H = np.float64([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]]) @ K @ np.column_stack([R[:, 0], R[:, 1], [0, 0, f * far]]) @ np.float64([[1, 0, -c], [0, 1, -c], [0, 0, 1]])
    return H / H[2, 2]


def shoot(v, H, seed, noise=2.):
    """場面 v を、H の向きから撮った絵"""
    M = H @ np.float64([[1, 0, -EDGE], [0, 1, -EDGE], [0, 0, 1]])
    s = 1 / np.sqrt(abs(np.linalg.det(H[:2, :2])))
    soft = cv2.GaussianBlur(v, (0, 0), .6 * np.sqrt(s * s - 1)) if s > 1.02 else v
    out = cv2.warpPerspective(soft, M, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.uint8(np.clip(out + np.random.default_rng(seed).normal(0, noise, out.shape), 0, 255))


def off(laid, H):
    """重ねた場所の間違い px（前の絵の中に写っている所だけ）"""
    u, v = AL.where(laid, SIDE, SIDE)
    y, x = np.mgrid[:SIDE, :SIDE].astype(np.float64)
    k = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    a, b = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / k, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / k
    inside = (a > 0) & (b > 0) & (a < SIDE - 1) & (b < SIDE - 1)
    return float(np.hypot(u - a, v - b)[inside].max())


def lay(a, b):
    a, b = np.float32(a)[..., None], np.float32(b)[..., None]
    no = np.zeros((SIDE, SIDE), bool)
    return TL.tilt(a, b, no, no, AL.align(a, b, no, no))


@pytest.mark.parametrize("tilt,turn,far", [(4., 1., 1.), (12., -2., 1.03), (0., 2., .7), (6., -1., 1.45), (3., 180., 1.)])
def test_tilt_and_distance_are_found(tilt, turn, far):
    v, H = scene(1), view(tilt, 40., turn, far, (4., -3.))
    laid = lay(shoot(v, H, 1), shoot(v, np.eye(3), 2))
    assert laid.how == "重ねた" and off(laid, H) < .3
    if tilt:
        assert laid.M.shape == (3, 3) and abs(laid.lean["tilt_deg"] - tilt) < 1.


def test_flat_pair_is_not_called_tilted():
    v, H = scene(2), view(0., turn=1.2, shift=(5., 2.))
    laid = lay(shoot(v, H, 1), shoot(v, np.eye(3), 2))
    assert laid.lean is None or laid.lean["tilt_deg"] < .3
    assert off(laid, H) < .15


def test_only_the_new_spot_is_told_after_a_tilt():
    H = view(8., 70., 1., 1.02, (3., 3.))
    a, b = shoot(scene(3), H, 1), shoot(scene(3, spot=(200, 220)), np.eye(3), 2)
    got = compare(P(a), P(b))
    near = [c for c in got["changes"] if abs(c["at"][0] - 200) < 8 and abs(c["at"][1] - 220) < 8]
    assert near and len(got["changes"]) - len(near) <= 1
    assert abs(got["place"]["tilt_deg"] - 8) < 1
    flat = compare(P(a), P(b), Rules(tilt=False))
    assert flat["verdict"] == "比べられない" or len(flat["changes"]) > 5          # 直さなければ、縁が全部違いになる


def test_different_pictures_are_not_forced_together():
    a, b = shoot(scene(4), np.eye(3), 1), shoot(scene(5), np.eye(3), 2)
    assert lay(a, b).lean is None


@pytest.mark.parametrize("side", (0, 1))
def test_the_finer_picture_is_softened(side):
    v = scene(6)
    pair = [np.float32(shoot(v if k != side else cv2.GaussianBlur(v, (0, 0), 1.), np.eye(3), k + 1)) for k in (0, 1)]
    got = FO.differ(*pair, np.ones((SIDE, SIDE), bool))
    assert got[side] == 0 and .5 < got[1 - side] < 1.3


def test_same_sharpness_is_left_alone():
    v = scene(7)
    a, b = (np.float32(shoot(v, np.eye(3), k)) for k in (1, 2))
    assert FO.differ(a, b, np.ones((SIDE, SIDE), bool)) == (0., 0.)


def test_soften_does_not_drag_in_the_unseen():
    v = np.full((60, 60, 1), 10., np.float32)
    miss = np.zeros((60, 60), bool)
    miss[20:40, 20:40] = True
    v[miss] = 1000
    assert np.abs(FO.soften(v, miss, 1.5)[~miss] - 10).max() < .01


def test_normals_are_gathered_from_tilted_shots():
    v = scene(8)
    p = N.build([P(shoot(v, np.eye(3) if k == 0 else view(3. * k, 50. * k, k - 2., 1 + .02 * k), k)) for k in range(5)])
    assert float(np.median(p.spread)) < 4
    got = compare(p, P(shoot(scene(8, spot=(150, 260)), view(5., 200., 1.), 9)))
    assert got["verdict"] == "違う所がある" and len(got["changes"]) <= 2
