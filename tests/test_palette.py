"""色の見本帳：良品に無い色と、一枚だけの絵の、下地に乗った色"""
import cv2
import numpy as np
import pytest

from zreso import palette as P


def metal(r, shine):
    """光り方が一枚ずつ変わる、銀色の板"""
    y, x = np.mgrid[:120, :160]
    glow = 35 * shine * np.exp(-((x - 80) ** 2 + (y - 60) ** 2) / 1800)
    return np.clip(np.float32([150, 150, 155]) + glow[..., None] + r.normal(0, 2, (120, 160, 3)), 0, 255).astype(np.float32)


def sheets(seed=0):
    r = np.random.default_rng(seed)
    return r, np.stack([metal(r, s) for s in r.uniform(-1, 1, 10)])


def test_a_colour_no_good_one_has_is_seen_under_changing_shine():
    r, goods = sheets()
    now, use = metal(r, .4), np.ones((120, 160), bool)
    assert not P.find(P.look(now, goods, use))               # 光り方が違うだけの良品は、言わない
    now[50:66, 70:90] = now[50:66, 70:90] * .5 + np.float32([140, 70, 30]) * .5
    got = P.find(P.look(now, goods, use))
    assert got and got[0]["where"][58, 80] and got[0]["times"] > P.LINE
    assert P.name(np.median(now[got[0]["where"]], 0)) in ("赤茶色", "茶色", "だいだい色")


def test_one_picture_is_split_into_base_and_what_is_on_it():
    r = np.random.default_rng(1)
    y, x = np.mgrid[:200, :260]
    skin = np.float32([215, 165, 145]) * (1 - .25 * x / 260)[..., None] + r.normal(0, 3, (200, 260, 3))       # 片側が暗い照明
    clean = P.alone(np.clip(skin, 0, 255))
    assert clean["share"] < .01
    at = (x - 150) ** 2 + (y - 90) ** 2 < 25 ** 2
    skin[at] *= np.float32([.55, .42, .4])
    got = P.alone(np.clip(skin, 0, 255))
    on = got["times"] > P.ALONE
    assert on[at].mean() > .9 and on[~at].mean() < .05 and len(got["spots"]) == 1


def test_grey_pictures_are_refused():
    with pytest.raises(ValueError):
        P.alone(np.zeros((50, 50), np.float32))


@pytest.mark.parametrize("rgb,said", [((20, 20, 20), "黒"), ((150, 150, 155), "明るい灰色"), ((150, 75, 40), "赤茶色"), ((30, 90, 170), "青"), ((40, 130, 60), "緑"), ((230, 230, 228), "白")])
def test_names(rgb, said):
    assert P.name(rgb) == said


def test_command(tmp_path, capsys):
    from zreso.cli import main
    r = np.random.default_rng(2)
    a = np.float32([160, 170, 220]) + r.normal(0, 3, (150, 200, 3))
    a[60:90, 80:120] = (60, 80, 130)
    cv2.imwrite(str(tmp_path / "a.png"), np.clip(a, 0, 255).astype(np.uint8))
    assert main(["--lang", "ja", "colour", str(tmp_path / "a.png"), "-o", str(tmp_path / "o")]) == 1
    assert "の上に" in capsys.readouterr().out and (tmp_path / "o" / "色の結果データ.json").exists()
    assert main(["--lang", "en", "colour", str(tmp_path / "a.png"), "-o", str(tmp_path / "e")]) == 1
    out = capsys.readouterr().out
    assert " on " in out and not any("\u3040" <= c <= "\u30ff" for c in out)


def test_a_black_dot_inside_is_shown_and_a_black_rim_is_left_out():
    r = np.random.default_rng(3)
    a = np.clip(np.float32([215, 165, 145]) + r.normal(0, 3, (160, 200, 3)), 0, 255)
    a[:, :15], a[70:85, 90:110] = 5, 5
    got = P.alone(a)
    assert got["seen"][77, 100] and got["times"][77, 100] > P.ALONE and not got["seen"][77, 5]


def test_small_dots_on_a_base_that_changes_from_place_to_place():
    r = np.random.default_rng(4)
    y, x = np.mgrid[:300, :400]
    wave = 1 + .3 * np.sin(x / 60.) * np.cos(y / 50.)
    a = np.float32([180, 90, 50]) * wave[..., None] + r.normal(0, 2, (300, 400, 3))
    assert P.near(np.clip(a, 0, 255))["share"] < .12
    dots = [(60, 80), (150, 200), (240, 330)]
    for cy, cx in dots:
        a[(y - cy) ** 2 + (x - cx) ** 2 < 16] *= .6
    got = P.near(np.clip(a, 0, 255))
    assert all(got["times"][cy, cx] > 2 * P.CLOSE for cy, cx in dots)


@pytest.mark.parametrize("radius", (9, 14))
def test_a_line_gets_its_own_layer_and_a_bulge_on_it_is_not_lost(radius):
    r = np.random.default_rng(5)
    a = np.float32([190, 110, 70]) + np.float32(r.normal(0, 2, (300, 400, 3)))
    wire = np.zeros((300, 400), np.uint8)
    cv2.line(wire, (20, 60), (380, 220), 1, 4)
    plain = wire > 0
    cv2.circle(wire, (200, 140), radius, 1, -1)
    y, x = np.mgrid[:300, :400]
    inside = np.hypot(x - 200, y - 140) < radius
    a[wire > 0] *= .6
    a[230:240, 90:100] *= .6
    v = np.clip(a, 0, 255)
    kind = P.layers(v, P.alone(v), P.near(v))
    assert (kind[plain & ~inside] == 1).mean() > .8 and (kind[inside] == 5).mean() > .8 and kind[235, 95] == 3
    assert (kind[wire > 0] > 0).mean() > .95                 # どの層かが違っても、消える所は無い
