"""間隔：縁から縁まで、画素より細かく、± つきで"""
import json

import cv2
import numpy as np
import pytest

from zreso import gap as G
from zreso.cli import main
from zreso.compare import CompareError
from zreso.read import Picture

FINE = 5
Y, X = ((np.mgrid[:180 * FINE, :240 * FINE] + .5) / FINE - .5).astype(np.float32)


def picture(things, seed=1, sd=5., blur=1., spacing=None):
    """things：[(真ん中, 半径, 濃さ)]。縁の位置が分かっている円"""
    v = np.full(X.shape, 1000, np.float32)
    for (x, y), r, tone in things:
        v += tone * np.clip((r - np.hypot(X - x, Y - y)) * FINE + .5, 0, 1)
    return finish(v, seed, sd, blur, spacing)


def finish(v, seed=1, sd=5., blur=1., spacing=None):
    v = cv2.GaussianBlur(cv2.resize(v, None, fx=1 / FINE, fy=1 / FINE, interpolation=cv2.INTER_AREA), (0, 0), blur)
    return Picture(np.float32(v + np.random.default_rng(seed).normal(0, sd, v.shape)), spacing=spacing)


def pair(gap, x=60., y=60., r=(24, 20), tones=(110, 90)):
    return [((x, y), r[0], tones[0]), ((x + r[0] + r[1] + gap, y), r[1], tones[1])]


OTHER = pair(9.3, 70, 138, (22, 25), (-100, 120))


@pytest.mark.parametrize("gap", (1.6, 3.4, 8.7, 15.2))
def test_one_picture(gap):
    got = G.measure(picture(pair(gap) + OTHER))["gaps"]
    near = min(got, key=lambda g: abs(g["was"]["from"][1] - 60) + abs(g["was"]["gap"][0] - gap))
    assert abs(near["was"]["gap"][0] - gap) < max(3 * near["was"]["gap"][1], .05) and near["was"]["gap"][1] < .35
    assert near["now"] is None and near["change"] is None


@pytest.mark.parametrize("move, word", ((0., "同じ"), (1.2, "広がった"), (-1.2, "狭くなった")))
def test_change_between_two_pictures(move, word):
    """明るさが違っても、間隔の変化だけを言う。となりの、変わっていない間隔は「同じ」"""
    a, b = picture(pair(6.) + OTHER, 1), picture(pair(6. + move) + OTHER, 2)
    got = G.measure(a, Picture(np.float32(1.1 * b.stored)))["gaps"]
    one, two = (min(got, key=lambda g: abs(g["now"]["from"][1] - y)) for y in (60, 138))
    assert one["history"] == word and two["history"] == "同じ"
    assert abs(one["change"][0] - move) < 3 * one["change"][1] < .8
    assert abs(one["share"][1][0] - (6 + move) / 44) < .02


def test_magnified_shot_is_not_a_change():
    """全部が 2 % 大きく写っただけなら、間隔も物も一緒に大きくなる。変わったとは言わない"""
    k = 1.02
    big = [((120 + k * (x - 120), 90 + k * (y - 90)), k * r, t) for (x, y), r, t in pair(14.) + OTHER]
    got = G.measure(picture(pair(14.) + OTHER, 1), picture(big, 2))["gaps"]
    assert len(got) >= 2 and all(g["history"] == "同じ" for g in got)


def test_touching_things_have_no_gap():
    """重なった二つの間に、すき間があるとは言わない。離れた別の物との間隔は、測れる"""
    got = [g["was"] for g in G.measure(picture(pair(-6.) + OTHER))["gaps"] if g["was"]]
    assert got and not any(abs(g["from"][1] - 60) < 15 and abs(g["to"][1] - 60) < 15 for g in got)


def bones(gap, seed):
    """絵の端まで続く、二つの面の間（関節のすき間のような形）"""
    v = np.full(X.shape, 1000, np.float32)
    v += 120 * np.clip((90 - gap / 2 - Y) * FINE + .5, 0, 1)
    v += 100 * np.clip((Y - 90 - gap / 2 - .0008 * (X - 120) ** 2) * FINE + .5, 0, 1)
    for x, y in ((40, 30), (200, 40), (60, 150), (190, 160), (120, 20)):
        v[np.hypot(X - x, Y - y) < 6] -= 60
    return finish(v, seed)


def test_line_across_edges_that_never_close():
    line = [(121, 74, 119, 107)]
    got = G.measure(bones(5., 1), bones(3.8, 2), lines=line)["gaps"][0]
    assert abs(got["was"]["gap"][0] - 5) < 3 * got["was"]["gap"][1] < .8 and got["history"] == "狭くなった"
    assert abs(got["change"][0] + 1.2) < 3 * got["change"][1]
    for bad in ((120, 80, 121, 81), (1, 80, 1, 110)):
        with pytest.raises(CompareError):
            G.measure(bones(5., 1), lines=[bad])
    assert G.measure(finish(np.full(X.shape, 1000, np.float32)), lines=line)["gaps"][0]["was"] is None          # 縁が無い所は、測れないと言う


def test_from_the_command(tmp_path, capsys):
    for k, p in (("a", picture(pair(6.) + OTHER, 1)), ("b", picture(pair(7.5) + OTHER, 2))):
        cv2.imencode(".png", np.uint16(np.rint(10 * p.stored)))[1].tofile(tmp_path / f"{k}.png")
    a, b = str(tmp_path / "a.png"), str(tmp_path / "b.png")
    assert main(["gap", a, b, "--spacing", "0.2", "-o", str(tmp_path / "out")]) == 1
    said = capsys.readouterr().out
    assert "広がった" in said and "mm" in said
    got = json.loads((tmp_path / "out" / "間隔の結果データ.json").read_text(encoding="utf-8"))
    assert got["gaps"][0]["was"]["mm"][0] == pytest.approx(.2 * got["gaps"][0]["was"]["gap"][0], abs=1e-3) and (tmp_path / "out" / "間隔の図.png").exists()
    assert {q for g in got["gaps"] for q in g["things"]} <= {"1", "2", "3", "4"}
    assert main(["gap", a]) == 0 and "→" not in capsys.readouterr().out
    assert main(["gap", a, "--line", "1,2,3"]) == 2


def test_plates_with_a_printed_rim():
    """白い縁取りのある、平行な縁の板：縁取りを間の物と数えず、三つのすき間を全部測る（となりのすき間は、作りの上で同じ長さ）"""
    from zreso import sample
    from zreso.read import Picture
    got = [p["was"]["gap"] for p in G.measure(Picture(sample.picture()))["gaps"]]
    near = [g for g, _ in got if abs(g - 49.7) < 1]
    assert len(near) == 3 and max(near) - min(near) < .3


def test_one_gone_part_does_not_break_the_other_pairs():
    """四つのうち一つが消え、一つが動いた：残りの組は、隣とずれずに比べられる"""
    from zreso import sample
    got = G.measure(Picture(sample.picture()), Picture(sample.picture(True)))["gaps"]
    both = {g["history"] for g in got if g["now"] and abs(g["was"]["gap"][0] - 49.7) < 1}
    wide = [g["change"][0] for g in got if g["history"] == "広がった"]
    assert both == {"同じ", "広がった"} and len(wide) == 1 and 8 < wide[0] < 10
