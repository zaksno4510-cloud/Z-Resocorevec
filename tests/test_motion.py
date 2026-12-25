"""動きの地図：動いた量・±・分からない所・動かない所の指定"""
import cv2
import numpy as np
import pytest

from zreso.cli import main
from zreso.compare import CompareError
from zreso.motion import measure
from zreso.read import Picture

Y, X = np.mgrid[:256, :256].astype(np.float32)


def rough(seed=0):
    """手がかりの多い面"""
    r = np.random.default_rng(seed)
    return 1000 + 300 * cv2.GaussianBlur(np.float32(r.normal(0, 1, (256, 256))), (0, 0), 2.5) * 9


def pics(dx, dy, scene=None, seed=1, noise=12.):
    """今の画素 → 前の場所が (dx, dy) だけずれた組。物は反対へ動く"""
    s, r = rough() if scene is None else scene, np.random.default_rng(seed)
    now = cv2.remap(s, np.float32(X + dx), np.float32(Y + dy), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return [Picture(np.float32(v + r.normal(0, noise, v.shape))) for v in (s, now)]


def off(got, dx, dy):
    x, y = (np.clip(np.round(got[k]).astype(int), 0, 255) for k in "xy")
    want = -np.stack([np.broadcast_to(np.float32(q), X.shape)[y, x] for q in (dx, dy)], -1)
    return got["move"] - want


def test_nothing_moved():
    got = measure(*pics(0, 0))
    assert not got["parts"] and got["known"].mean() > .9 and np.abs(off(got, 0, 0)[got["known"]]).max() < .1


def test_block_that_slid_keeps_a_sharp_edge():
    dx = np.where(X > 170, -1.5, 0)
    got = measure(*pics(dx, 0))
    far = got["known"] & (np.abs(got["x"] - 170) > 20)
    z = off(got, dx, 0)[far] / got["error"][far]
    assert len(got["parts"]) == 1 and abs(got["parts"][0]["move"][0] - 1.5) < .1 and got["parts"][0]["box"][0] > 145
    assert (np.abs(z) < 2).mean() > .85 and np.abs(off(got, dx, 0)[far]).max() < .3
    assert got["moved"][far & (got["x"] > 170)].all() and not got["moved"][far & (got["x"] < 170)].any()


def test_swelling_is_told_as_stretch():
    q = np.hypot(X - 128, Y - 128) + 1e-6
    k = -.03 * np.where(q < 45, 1., (45 / q) ** 2)
    got = measure(*pics(k * (X - 128), k * (Y - 128)))
    mid = got["known"] & (np.hypot(got["x"] - 128, got["y"] - 128) < 20)
    assert abs(np.nanmedian(got["stretch"][mid]) - .06) < .015 and any("stretch" in p and p["stretch"][0] > 0 for p in got["parts"])


def test_plain_places_are_unknown_not_zero():
    s = np.where(X < 128, rough(), 1000).astype(np.float32)
    got = measure(*pics(0, 0, s))
    right = got["x"] > 150
    assert not got["known"][right].any() and got["known"][got["x"] < 110].mean() > .8 and got["seen"] < .6


def test_still_place_decides_what_moved():
    """絵の大半がいっしょに動いた時：動かない所を言えば、残りが動いたと分かる"""
    dx = np.where(X > 80, -2., 0)
    still = np.zeros(X.shape, bool)
    still[:, :60] = True
    p = pics(dx, 0)
    got = measure(*p, still=still)
    part = got["parts"][0]
    assert abs(part["move"][0] - 2) < .15 and part["box"][0] > 60


def test_nothing_to_hold_on_to():
    r = np.random.default_rng(0)
    with pytest.raises(CompareError):
        measure(*(Picture(np.float32(r.normal(100, 5, (128, 128)))) for _ in range(2)))


def test_from_the_command(tmp_path, capsys):
    for n, p in zip("ab", pics(np.where(X > 170, -1.5, 0), 0)):
        cv2.imencode(".png", np.uint16(p.stored))[1].tofile(tmp_path / f"{n}.png")
    a, b = (str(tmp_path / f"{n}.png") for n in "ab")
    assert main(["motion", a, b, "-o", str(tmp_path / "out"), "--spacing", ".1"]) == 1
    said = capsys.readouterr().out
    assert "右へ 1.5" in said and "mm" in said and {p.name for p in (tmp_path / "out").iterdir()} == {"動きの結果データ.json", "動きの地図.png"}
    assert main(["motion", a, b, "--still", "1,2"]) == 2
