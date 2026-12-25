"""近くで見る：縮めて比べ、怪しい所だけを元の大きさで見直す"""
import cv2
import numpy as np
import pytest

from zreso import normal as N
from zreso import report as R
from zreso.cli import main
from zreso.compare import compare
from zreso.read import Picture, shrink


def _board(seed, spill=False, dust=False, broken=False):
    """青い板・銀の丸（はんだ）・まっすぐな金の棒（端子）。撮るたびに、少しずれて、ざらつく"""
    r = np.random.default_rng(seed)
    v = np.full((420, 520, 3), (30, 90, 140), np.float32)
    for x in range(60, 520, 80):
        cv2.line(v, (x, 0), (x, 120), (60, 130, 180), 5)
        cv2.circle(v, (x, 170), 18, (200, 200, 205), -1)
        cv2.rectangle(v, (x - 9, 260), (x + 9, 419), (190, 170, 110), -1)
    v = np.ascontiguousarray(np.uint8(v))
    cv2.putText(v, "R12 C7", (90, 235), cv2.FONT_HERSHEY_SIMPLEX, 1, (235, 235, 235), 2)
    v = v.astype(np.float32)
    if spill:                                                 # はんだが、つながったまま外へ広がる
        cv2.ellipse(v, (300 + 22, 170), (22, 11), 0, 0, 360, (200, 200, 205), -1)
    if dust:                                                  # 何ともつながらない、小さい白い点
        cv2.circle(v, (180, 200), 5, (245, 245, 245), -1)
    if broken:                                                # 端子の表面が、でこぼこになる
        spots = cv2.GaussianBlur(np.random.default_rng(9).normal(0, 1, (80, 18)).astype(np.float32), (0, 0), 2)
        v[300:380, 371:389] += (spots / spots.std() * 45)[..., None]
    M = np.float32([[1, 0, r.normal(0, 1.5)], [0, 1, r.normal(0, 1.5)]])
    v = cv2.warpAffine(cv2.GaussianBlur(v, (0, 0), .8), M, (520, 420), borderMode=cv2.BORDER_REPLICATE)
    return Picture(np.uint8(np.clip(v * r.uniform(.98, 1.02) + r.normal(0, 3, v.shape), 0, 255)), colours="色", name=str(seed))


@pytest.fixture(scope="module")
def goods():
    return N.build([shrink(_board(k), .5) for k in range(8)])


def _close(got, x, y, far=14):
    """元の大きさの (x, y) のそばにある答え"""
    return [c for c in got["changes"] + got["maybe"] if np.hypot(c["at"][0] - x, c["at"][1] - y) < 2 * far and "close" in c]


def test_the_ledger_keeps_the_full_size_goods(goods, tmp_path):
    N.save(goods, tmp_path / "g.npz")
    back = N.load(tmp_path / "g.npz")
    assert back.fine.shape == (8, 420, 520, 3) and back.ratio == .5 and np.array_equal(back.fine_most, goods.fine_most)


def test_a_good_one_is_left_alone(goods):
    got = compare(goods, _board(50))
    assert not got["changes"] and got["shrunk"] == .5


def test_spreading_and_dust_are_told_apart(goods):
    got = compare(goods, _board(51, spill=True, dust=True))
    spill, dust = _close(got, 330, 170), _close(got, 180, 200)
    assert spill and spill[0]["close"]["joined"] > .1 and spill[0]["close"]["what"] == "spread"
    assert dust and dust[0]["close"]["joined"] < .1 and dust[0]["close"]["what"] != "spread"          # 浮いた点は、つながった広がりと取り違えない
    assert any(k == "近くで見ると" for k, _ in R.tell_goods(spill[0]))


def test_the_answer_is_said_in_the_pixels_of_the_picture_that_was_given(goods):
    now = _board(51, spill=True, dust=True)
    got, small = compare(goods, now), compare(goods, shrink(now, .5))
    assert got["size"] == [520, 420] and small["size"] == [260, 210]                                  # 縮めた絵を渡せば、その画素で言う
    for a, b in zip(got["changes"], small["changes"]):
        assert np.allclose(a["at"], 2 * np.float64(b["at"]) + .5, atol=.06) and a["px"] == 4 * b["px"] and a["strength"] == b["strength"]
        for key, k in (("diameter", 2), ("length", 2), ("width", 2), ("area", 4)):
            assert key not in b["size"] or np.allclose(a["size"][key], k * np.float64(b["size"][key]), atol=2e-3 * k)
    for key in ("see", "marks", "numbers", "why", "diff", "ref", "picked"):
        assert got["_"][key].shape[:2] == (420, 520), key
    dust = _close(got, 180, 200)[0]
    x, y, w, h = dust["box"]
    assert x <= 180 <= x + w and y <= 200 <= y + h and got["_"]["marks"][200, 180] == dust["no"]


def test_every_way_out_works_with_a_shrunk_ledger(goods, tmp_path, capsys):
    N.save(goods, tmp_path / "g.npz")
    cv2.imwrite(str(tmp_path / "now.png"), _board(51, spill=True, dust=True).stored[..., ::-1])
    for k, more in enumerate(([], ["--more", str(tmp_path / "now.png")])):
        out = tmp_path / str(k)
        assert main(["compare", str(tmp_path / "g.npz"), str(tmp_path / "now.png"), *more, "--out", str(out)]) == 1
        assert len(list(out.iterdir())) >= 4 and all(min(cv2.imread(str(p)).shape[:2]) >= 400 for p in out.glob("*.png"))


def test_a_broken_surface_is_seen(goods):
    got = compare(goods, _board(52, broken=True))
    near = [c for c in _close(got, 380, 340, 40)]
    assert near and max(c["close"]["buzz"] for c in near) > 1.2
