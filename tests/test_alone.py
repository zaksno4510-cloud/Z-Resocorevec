"""一枚だけの検査：並んだ仲間どうし・なめらかな面・どちらでもない絵"""
import json

import cv2
import numpy as np
import pytest

from zreso import alone, api, look as LO, peers, plain
from zreso.cli import main
from zreso.compare import CompareError
from zreso.read import Picture
from zreso.report import heading, sort_of


def discs(seed=0, gone=None, small=None, dot=None, shift=None, nx=6, ny=4):
    """同じ形の丸い物が縦横に並んだ絵。gone 無い物・small 小さい物・dot 点の付いた物・shift ずれた物（番号）"""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[:260, :380].astype(np.float32)
    v = 60 + .05 * x + r.normal(0, 2, x.shape)
    at = [(45 + 58 * (k % nx) + r.normal(0, .3), 42 + 58 * (k // nx) + r.normal(0, .3)) for k in range(nx * ny)]
    for k, (cx, cy) in enumerate(at):
        if k == gone:
            continue
        cx = cx + 7 * (k == shift)
        d = np.hypot(x - cx, y - cy)
        rad = 17 * (.72 if k == small else 1)
        v = v + (110 * (1 + .02 * r.normal()) + 25 * np.cos(d / rad * 3) * (d < rad)) / (1 + np.exp(np.minimum((d - rad) / .5, 60)))
        if k == dot:
            v[np.hypot(x - cx - 6, y - cy + 4) < 2.6] -= 55
    return Picture(np.uint8(np.clip(np.rint(v), 0, 255)), limits=(0, 255), name="並び"), at


def face(seed=0, line=False, stain=0., dust=False):
    """ゆるい照明のむらと、ざらつきのある面"""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[:240, :320].astype(np.float32)
    v = 130 + 30 * np.sin(x / 190) + 20 * np.cos(y / 150) + r.normal(0, 2, x.shape) + 5 * cv2.GaussianBlur(r.normal(0, 1, x.shape), (0, 0), 1.5)
    if line:
        cv2.line(v, (90, 70), (150, 120), float(v[95, 120] - 22), 1, cv2.LINE_AA)
    v -= stain * np.exp(-(((x - 220) ** 2 + (y - 160) ** 2) / 2 / 9 ** 2) ** 2)
    if dust:
        v[40:44, 250:254] += 40
    return Picture(np.uint8(np.clip(np.rint(v), 0, 255)), limits=(0, 255), name="面")


def near(rows, at, far=9):
    return [r for r in rows if np.hypot(r["at"][0] - at[0], r["at"][1] - at[1]) < far]


@pytest.mark.parametrize("what, kind", [("gone", "並びの中で、ここだけ無い"), ("small", "ここだけ小さい"), ("shift", "並びから外れている")])
def test_one_of_many_differs_as_a_whole(what, kind):
    p, at = discs(1, **{what: 8})
    got = alone.compare(p)
    top = got["changes"][0]
    assert got["by"] == "peers" and got["peers"]["order"] == "縦横" and top["kind"] == kind and near([top], at[8], 12) and len(got["changes"]) == 1
    assert sort_of(top, True, got["threshold"]) == ("clear" if what == "gone" else "place")
    if what == "small":
        assert abs(top["size_times"] - .72) < .03 and got["_"]["ref"][int(at[8][1]), int(at[8][0]) + 15].mean() > 120         # 手本には、ふつうの大きさの物を見せる


def test_a_dot_on_one_of_many():
    p, at = discs(2, dot=10)
    got = alone.compare(p)
    assert len(got["changes"]) == 1 and near(got["changes"], (at[10][0] + 6, at[10][1] - 4), 3) and got["changes"][0]["peer"] and got["changes"][0]["views"]["peers"]
    assert got["_"]["marks"][int(at[10][1]) - 4, int(at[10][0]) + 6] == got["changes"][0]["no"] == 1 and "仲間" in heading(got["changes"][0])
    assert .1 < got["seen"] < .6                              # 仲間の外は、見ていないと書く


def test_all_the_same_things_say_nothing_certain():
    got = alone.compare(discs(3)[0])
    assert got["verdict"] == "違いは見つからない" and got["peers"]["many"] == 24


def test_a_few_alike_things_do_not_answer_for_the_whole_picture():
    """並んだ穴が六つあるだけの面の、離れた筋。穴どうしだけを見て「違いなし」とは言わない"""
    p = face(2, line=True)
    v = p.values.copy()
    for x in (30, 160, 290):
        for y in (25, 215):
            cv2.circle(v, (x, y), 7, 40, -1, cv2.LINE_AA)
    got = alone.compare(Picture(np.uint8(v), limits=(0, 255), name="穴のある面"))
    assert got["verdict"] == "違う所がある" and near(got["changes"] + got["maybe"], (120, 95), 12), (got["by"], got["seen"])


def test_a_line_and_a_stain_on_a_plain_face():
    got = alone.compare(face(1, line=True))
    assert got["by"] == "plain" and near(got["changes"], (120, 95), 8) and got["changes"][0]["views"]["plain"] and "まわり" in heading(got["changes"][0])
    weak = alone.compare(face(2, stain=6.))
    assert near(weak["changes"] + weak["maybe"], (220, 160), 14)
    calm = alone.compare(face(3))
    assert calm["verdict"] == "違いは見つからない" and len(calm["maybe"]) <= 3


def test_pieces_of_one_crack_are_not_many_alike_places():
    v = np.float32(face(4).stored)
    for a, b in (((60, 60), (84, 76)), ((88, 79), (112, 95)), ((116, 98), (140, 114)), ((144, 117), (168, 133)), ((172, 136), (196, 152)), ((200, 155), (224, 171))):
        cv2.line(v, a, b, float(v[a[1], a[0]] - 25), 1)
    got = alone.compare(Picture(np.uint8(np.clip(v, 0, 255)), limits=(0, 255)))
    assert got["changes"] and all(r["plain"]["alike"] < plain.FELLOWS for r in near(got["changes"], (142, 116), 95))


def test_neither_a_row_nor_a_face_is_refused_not_passed():
    r = np.random.default_rng(5)
    v = np.full((240, 320), 40.)
    for _ in range(40):                                       # 大きさも濃さもばらばらの四角
        x, y, w, h = r.integers(0, 280), r.integers(0, 210), r.integers(8, 90), r.integers(6, 60)
        v[y:y + h, x:x + w] = r.uniform(20, 230) + r.normal(0, r.uniform(1, 12), v[y:y + h, x:x + w].shape)
    p = Picture(np.uint8(np.clip(v + r.normal(0, 1, v.shape), 0, 255)), limits=(0, 255))
    got = alone.compare(p)
    assert got["verdict"] == "比べられない" and got["why"] and got["notes"] and not got["changes"]
    assert api.inspect(p, alone="auto")["status"] == "cannot_compare"
    with pytest.raises(CompareError):
        alone.compare(p, by="nothing")
    with pytest.raises(CompareError):
        peers.compare(face(1))


def test_a_large_picture_answers_in_its_own_pixels():
    p = face(1, line=True)
    big = Picture(cv2.resize(p.stored, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), limits=(0, 255))
    got = alone.compare(big, large=320)
    assert got["size"] == [640, 480] and got["shrunk"] == .5 and near(got["changes"], (240, 190), 16) and got["_"]["marks"].shape == (480, 640)


def test_a_place_left_out_is_not_seen():
    p = face(1, line=True, dust=True)
    leave = np.zeros(p.stored.shape, bool)
    leave[50:140, 70:170] = True
    got = alone.compare(p, leave=leave)
    assert not near(got["changes"] + got["maybe"], (120, 95), 40) and near(got["changes"], (251, 41), 4) and got["seen"] < .9


def test_look_uses_the_one_picture_ways_when_nothing_else_is_given():
    p, at = discs(2, dot=10)
    got = LO.look(p)
    assert "sure" in got["modes"]["peers"] and "plain" not in got["modes"] and got["found"][0]["seen_by"].keys() == {"peers"}
    got = LO.look(face(1, line=True))
    assert "why_not" in got["modes"]["peers"] and near(got["found"], (120, 95), 8) and got["verdict"] == "違う所がある"


def test_from_the_command_line_in_two_languages(tmp_path):
    p, at = discs(1, small=8)
    cv2.imwrite(str(tmp_path / "now.png"), p.stored)
    assert main(["--lang", "ja", "alone", str(tmp_path / "now.png"), "-o", str(tmp_path / "ja")]) == 1
    assert main(["--lang", "en", "alone", str(tmp_path / "now.png"), "-o", str(tmp_path / "en")]) == 1
    a, b = (json.loads(next((tmp_path / k).glob("*.json")).read_text(encoding="utf-8")) for k in ("ja", "en"))
    assert a["changes"][0]["kind_id"] == b["changes"][0]["kind_id"] == "smaller_than_peers" and a["changes"][0]["at"] == b["changes"][0]["at"] and a["peers"]["order_id"] == "grid"
    assert len(list((tmp_path / "ja").glob("*.png"))) == 3 and len(list((tmp_path / "ja").glob("*.html"))) == 1
