"""階層の番号：物の動き・太り・回りを数で言い、差し引いてから、その上の変化を見る"""
import json

import cv2
import numpy as np
import pytest

from zreso import tree as E
from zreso.cli import main
from zreso.compare import CompareError
from zreso.read import Picture

Y, X = np.mgrid[:320, :400].astype(np.float32)
SPOTS = ((-12, 6, 5, 60), (9, -11, 4, -55))                  # 物の上の所：(右, 下, 半径, 濃さ)


def picture(things, seed=0, gain=1.):
    v = 1000 + 15 * np.sin(X / 45) * np.cos(Y / 60)
    for at, tone, scale, turn, spots in things:
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        u, w = X - at[0], Y - at[1]
        u, w = (c * u + s * w) / scale, (-s * u + c * w) / scale
        t = np.arctan2(w, u)
        body = np.full(X.shape, float(tone)) + 12 * np.sin(u / 9 + 1) * np.cos(w / 8)
        for a, b, r, h in spots:
            body += h * np.clip((r - np.hypot(u - a, w - b)) * scale + .5, 0, 1)
        v = v + body * np.clip((34 * (1 + .14 * np.cos(2 * t) + .06 * np.cos(3 * t + 1)) - np.hypot(u, w)) * scale + .5, 0, 1)
    n = np.random.default_rng(seed).normal(0, 1, v.shape)
    return Picture(np.float32(gain * v + 6 * n), name=f"{seed}")


REST = [((90, 230), -120, 1, 0, SPOTS), ((300, 90), 100, 1, 0, SPOTS), ((300, 235), -90, 1, 0, SPOTS)]


def look(old, now, **k):
    got = E.tree(picture([old, *REST], 1), picture([now, *REST], 2, **k))
    return got, next(n for n in got["nodes"] if n["level"] == "物" and n["now"] and np.hypot(*np.subtract(n["now"]["at"], now[0])) < 12)


def under(got, node):
    return [n for n in got["nodes"] if n["id"].startswith(node["id"] + "-") and n["history"] not in (["同じ"], ["中が変わった"])]


def test_still_scene_says_nothing():
    got, _ = look(((95, 90), 110, 1, 0, SPOTS), ((95, 90), 110, 1, 0, SPOTS), gain=1.1)
    assert all(n["history"][0] in ("同じ", E.NOT_LAID, E.UNCLEAR) for n in got["nodes"][1:])


def test_each_way_of_change_is_its_own_number():
    got, n = look(((95, 90), 110, 1, 0, SPOTS), ((99, 87), 110, 1.08, 9, SPOTS))
    o = n["own"]
    assert n["history"] == ["動いた・太った・回った"] and not under(got, n)
    assert abs(o["scale"][0] - 8) < 3 * o["scale"][1] < 3 and abs(o["turn"][0] - 9) < 3 * o["turn"][1] < 6
    c = np.subtract(n["was"]["at"], (95, 90))                                          # 動きは、前の絵での物の真ん中で
    a = np.radians(9)
    want = np.array([4, -3]) + 1.08 * np.array([np.cos(a) * c[0] - np.sin(a) * c[1], np.sin(a) * c[0] + np.cos(a) * c[1]]) - c
    assert all(abs(o["move"][k][0] - want[k]) < 3 * o["move"][k][1] + .05 for k in (0, 1))


@pytest.mark.parametrize("spots, word", (((*SPOTS, (8, 12, 4, 60)), "新しい所"), (SPOTS[1:], "消えた"), (((-12, 6, 5, 110), SPOTS[1]), "濃くなった"), (((-12, 6, 8, 60), SPOTS[1]), "広がった")))
def test_change_on_a_moved_and_grown_thing(spots, word):
    """物が動いて太っても、その上の変化だけを、どの物のどこかと一緒に言う"""
    got, n = look(((95, 90), 110, 1, 0, SPOTS), ((100, 88), 110, 1.07, 0, spots))
    kids = under(got, n)
    assert "太った" in n["history"][0] and len(kids) == 1 and word in kids[0]["history"][0]
    assert all(not under(got, q) for q in got["nodes"][1:] if q["level"] == "物" and q is not n)
    a, b = (8, 12) if word == "新しい所" else (-12, 6)
    assert abs((kids[0]["share"]["way"] - np.degrees(np.arctan2(b, a)) + 180) % 360 - 180) < 12 and abs(kids[0]["share"]["out"] - np.hypot(a, b) / 32) < .12


def test_change_inside_a_part():
    """物 → 所 → 中：太った物の、大きい所の、中の一部だけ"""
    big = (-8, 4, 10, 60)
    got, n = look(((95, 90), 110, 1, 0, (big,)), ((95, 90), 110, 1.07, 0, (big, (-6, 5, 3, 60))))
    deep = [q for q in got["nodes"] if q["level"] == "中"]
    assert len(deep) == 1 and deep[0]["history"] == ["濃くなった"] and deep[0]["parent"].startswith(n["id"] + "-")
    assert deep[0]["id"] in next(q for q in got["nodes"] if q["id"] == deep[0]["parent"])["children"]


def test_gone_and_new_things_and_a_small_edge():
    a, b = picture([((95, 90), 110, 1, 0, SPOTS), *REST], 1), picture(REST, 2)
    assert [n["history"] for n in E.tree(a, b)["nodes"][1:] if n["was"] and np.hypot(*np.subtract(n["was"]["at"], (95, 90))) < 6] == [["消えた"]]
    assert [n["history"] for n in E.tree(b, a)["nodes"][1:] if n["now"] and np.hypot(*np.subtract(n["now"]["at"], (95, 90))) < 6] == [["新しい"]]
    cut = [((8, 90), 110, 1, 0, SPOTS), *REST]               # 端にかかる物の上は見ない
    assert any(n["history"] == [E.NOT_LAID] for n in E.tree(picture(cut, 1), picture(cut, 2))["nodes"][1:])


def test_usual_range():
    """正常の絵で、いつも 3 % ほど太ったり痩せたりする物は、5 % でも「いつもの範囲」。10 % 太ればちがう"""
    def at(scale, seed):
        return picture([((95, 90), 110, scale, 0, SPOTS), *REST], seed)
    calm = [at(s, 10 + k) for k, s in enumerate((.97, 1.03, 1., 1.035, .965))]
    pick = lambda got: next(n for n in got["nodes"] if n["level"] == "物" and n["was"] and np.hypot(*np.subtract(n["was"]["at"], (95, 90))) < 6)      # noqa: E731
    n = pick(E.tree(at(1, 1), at(1.05, 2), normals=calm))
    assert "太った" in n["history"][0] and "太った" in n["within"] and n["usual"]["scale"][0] < -3 and 5 < n["usual"]["scale"][1] < 14
    n = pick(E.tree(at(1, 1), at(1.16, 2), normals=calm))
    assert "太った" in n["history"][0] and "太った" not in n["within"]
    with pytest.raises(CompareError):
        E.tree(at(1, 1), at(1, 2), normals=calm[:2])


def test_from_the_command(tmp_path, capsys):
    for k, p in (("a", picture([((95, 90), 110, 1, 0, SPOTS), *REST], 1)), ("b", picture([((95, 90), 110, 1.08, 0, SPOTS[1:]), *REST], 2))):
        cv2.imencode(".png", np.uint16(np.rint(10 * p.stored)))[1].tofile(tmp_path / f"{k}.png")
    assert main(["tree", str(tmp_path / "a.png"), str(tmp_path / "b.png"), "-o", str(tmp_path / "out")]) == 1
    said = capsys.readouterr().out
    assert "太った" in said and "消えた" in said and "人が決める" in said
    got = json.loads((tmp_path / "out" / "構造の結果データ.json").read_text(encoding="utf-8"))
    keys = {"id", "level", "parent", "was", "now", "share", "own", "usual", "history", "sure", "children"}
    assert all(keys <= set(n) for n in got["nodes"]) and (tmp_path / "out" / "構造の図.png").exists()      # どの階も同じ形
    assert main(["tree", str(tmp_path / "a.png"), str(tmp_path / "a.png")]) == 0
    (tmp_path / "cut").mkdir()
    assert main(["tree", str(tmp_path / "cut"), str(tmp_path / "cut")]) == 2 and "平面の画像だけ" in capsys.readouterr().err


def test_pairs_hold_when_one_of_a_row_is_gone():
    """横に並んだ四つの三つ目が消えた：残りは、ずれて組にならない"""
    from zreso.tree import _pair
    row = lambda *xs: [{"sign": 1, "r": {"at": [x, 50.], "diameter": 40., "size": 1200.}} for x in xs]      # noqa: E731
    assert _pair(row(0, 60, 120, 180), row(0, 60, 180)) == {0: 0, 1: 1, 2: 3}
    assert _pair(row(0, 110, 220, 330, 440), row(10, 120, 450)) == {0: 0, 1: 1, 2: 4}
