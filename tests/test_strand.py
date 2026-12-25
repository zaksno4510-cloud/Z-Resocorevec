"""細長くつながる物の計測：答えの分かっている線で、長さ・太さ・枝分かれ・曲がり方・距離"""
import cv2
import numpy as np
import pytest

from zreso import palette as PL
from zreso import strand as T
from zreso.read import Picture


def draw(lines, h=400, w=500):
    v = np.zeros((h * 4, w * 4), np.uint8)
    for pts, wide in lines:
        cv2.polylines(v, [np.int32(np.round(np.float64(pts) * 4))], False, 255, round(wide * 4))
    r = np.random.default_rng(0)
    return cv2.GaussianBlur(cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), .8) + r.normal(0, .04, (h, w)).astype(np.float32)


@pytest.mark.parametrize("wide", (4, 8, 12))
@pytest.mark.parametrize("swing", (0, 40))
def test_length_width_and_bend(wide, swing):
    t = np.linspace(0, 1, 200)
    p = np.column_stack([50 + 380 * t, 200 + swing * np.sin(t * 4 * np.pi)])
    true = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    v = draw([(p, wide)])
    got, _ = T.measure(cv2.GaussianBlur(v, (0, 0), 1) > .4, v)
    q = got[0]
    assert len(got) == 1 and q["forks"] == 0 and abs(q["length"] / true - 1) < .02 and abs(q["width"] - wide) < .5
    assert abs(q["parts"][0]["bend"] - true / 380) < .02


def test_branches_are_measured_one_by_one():
    v = draw([([(60, 200), (250, 200)], 8), ([(250, 200), (430, 90)], 5), ([(250, 200), (430, 310)], 5)])
    got, numbers = T.measure(cv2.GaussianBlur(v, (0, 0), 1) > .4, v)
    q = got[0]
    assert len(got) == 1 and q["forks"] == 1 and len(q["parts"]) == 3
    long, wide = sorted(p["length"] for p in q["parts"]), sorted(p["width"][0] for p in q["parts"])
    assert np.allclose(long, [190, 211, 211], atol=6) and abs(wide[2] - 8) < .6 and abs(wide[0] - 5) < .6
    near = T.beside(numbers, [np.array([[200, 150]]), np.array([[230, 150]])])
    assert near[0] == {"line": 1, "away": 0.} and abs(near[1]["away"] - 25.5) < 1.5


def test_nothing_there():
    got, numbers = T.measure(np.zeros((50, 60), bool), np.zeros((50, 60), np.float32))
    assert got == [] and not numbers.any() and T.beside(numbers, [np.array([[1, 1]])]) == [{}]


def eye(narrow=1., cut=False, seed=0):
    """だいだい色の地に、暗い線が五本。真ん中の線は、途中の 80 px だけ太さが narrow 倍。cut なら、別の一本が途中で消える"""
    v = np.zeros((400 * 4, 500 * 4), np.uint8)
    t = np.linspace(0, 1, 300)
    for k, y in enumerate((60, 130, 200, 270, 340)):
        p = np.column_stack([20 + 460 * t, y + 12 * np.sin(t * 7 + k)])
        wide = np.full(300, 8. + k % 3)
        if k == 2:
            wide[np.abs(p[:, 0] - 250) < 40] *= narrow
        for a, b, w in zip(p[:-1], p[1:], wide):
            if not (cut and k == 4 and 200 < a[0] < 330):
                cv2.line(v, tuple(int(q * 4) for q in a), tuple(int(q * 4) for q in b), 255, round(w * 4))
    on = cv2.GaussianBlur(cv2.resize(v, (500, 400), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), .8)
    spots = np.random.default_rng(3).normal(0, 6, (400, 500, 1)).astype(np.float32)                         # 位置合わせの手がかりになる、動かない模様
    r = np.random.default_rng(seed)
    a = np.float32([190, 110, 70]) * (1 - .45 * on[..., None]) + cv2.GaussianBlur(spots, (0, 0), 3)[..., None] * 3 + r.normal(0, 1.5, (400, 500, 3))
    return a.astype(np.float32)


def shot(a, turn=0., size=1.):
    m = cv2.getRotationMatrix2D((250, 200), turn, size)
    return Picture(np.uint8(np.clip(cv2.warpAffine(a, m, (500, 400), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), 0, 255)), colours="色", name="画像")


def test_a_width_change_is_found_at_its_place_and_nothing_else():
    got = PL.together(shot(eye()), shot(eye(narrow=.7, seed=1), 5., 1.03))["ages"]
    q = got["narrower"]
    assert len(q) == 1 and not got["wider"] and not got["gone"] and not got["new"], got
    assert abs(q[0]["at"][0] - 250) < 45 and abs(q[0]["at"][1] - 200) < 25 and abs(q[0]["ratio"] - .7) < .06


def test_nothing_changed():
    got = PL.together(shot(eye()), shot(eye(seed=1), -6., .97))["ages"]
    assert got["place"]["how"] == "重ねた" and got["windows"] > 100 and not any(got[k] for k in ("narrower", "wider", "gone", "new"))


def test_a_line_that_disappears():
    got = PL.together(shot(eye()), shot(eye(cut=True, seed=1), 3.))["ages"]
    assert len(got["gone"]) == 1 and not got["new"] and abs(got["gone"][0]["length"] - 130) < 45
    back = PL.together(shot(eye(cut=True)), shot(eye(seed=1), 3.))["ages"]
    assert len(back["new"]) == 1 and not back["gone"]


def test_a_round_rim_does_not_hide_a_wrong_turn():
    """丸い黒いふちは、回しても同じに見える。重ねる手がかりは、中の線と模様"""
    y, x = np.mgrid[:400, :500]
    rim = np.hypot(x - 250, y - 200) > 190
    a, b = shot(eye()), shot(eye(seed=1), 5.)
    for p in (a, b):
        p.stored[rim] = 2
    got = PL.together(a, b)["ages"]
    assert abs(abs(got["place"]["turn"]) - 5) < .1 and not got["new"] and not got["gone"]


def test_another_place_is_not_compared():
    got = PL.together(shot(eye()), Picture(shot(eye(seed=1)).stored[::-1, ::-1].transpose(1, 0, 2)[:400, :380].copy(), colours="色", name="別"))["ages"]
    assert not any(got[k] for k in ("narrower", "wider", "gone", "new", "maybe")) and "重ねられなかった" in got["notes"][0]
