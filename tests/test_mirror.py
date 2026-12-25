"""左右の比較・別の人たちの台帳・正常の範囲に無い丸い影"""
import json

import cv2
import numpy as np
import pytest

from zreso import mirror, normal, shapes, sheet as H
from zreso.cli import main
from zreso.compare import CompareError, compare
from zreso.read import Picture


def body(seed, spot=None, turn=0., heart=60.):
    """左右がそろった体に似せた絵。人ごとに、肺の形・心臓の濃さ・立ち位置が少し違う。心臓は、正常でも右だけにある"""
    r = np.random.default_rng(seed)
    q, p = np.mgrid[:240, :260].astype(np.float32)
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = 130 + c * (p - 130) + s * (q - 120), 120 - s * (p - 130) + c * (q - 120)       # 傾けて撮った分
    u, v = (x - 130 - r.normal(0, 1.5)) / 100, (y - 120 - r.normal(0, 1.5)) / 100
    u, v = u + .02 * np.sin(2 * v + r.uniform(0, 6)), v + .02 * np.sin(2 * u + r.uniform(0, 6))
    out = 900 - 150 * u * u + 40 * v
    wide, tall = .36 * r.normal(1, .03), .75 * r.normal(1, .03)
    for side in (-1, 1):
        out = out - 420 / (1 + np.exp(np.minimum((((u - side * .5) / wide) ** 2 + (v / tall) ** 2 - 1) * 9, 60)))
        for k in range(5):                                    # あばら
            out = out + 45 * np.exp(-((v - (-.6 + .3 * k + .12 * np.abs(u))) / .045) ** 2) * (np.sign(u) == side)
    out = out + 260 * np.exp(-(u / .09) ** 4)
    out = out + heart * r.normal(1, .06) * np.exp(-(((u - .22) / .2) ** 2 + ((v - .3) / .28) ** 2) ** 2)
    if spot:
        cx, cy, wide, high = spot
        out = out + high * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 2 / wide ** 2)
    return Picture((out + r.normal(0, 5, out.shape)).astype(np.float32), name=f"人{seed}")


def near(rows, x, y, far=9):
    return [c for c in rows if np.hypot(c["at"][0] - x, c["at"][1] - y) < far]


@pytest.fixture(scope="module")
def people():
    return normal.build([body(s) for s in range(6)], people=True)


def test_a_thing_on_one_side_is_told_as_a_pair():
    got = mirror.compare(body(50, (85, 90, 5, 60), turn=2., heart=0.))
    rows = [c for c in got["changes"] if near([c], 85, 90, 12) or near([c["mirror"]], 85, 90, 12)]
    assert got["verdict"] == "左右で違う所がある" and len(rows) == 1 and rows[0]["kind"] == "左右で違う" and len(got["changes"]) <= 2
    both = sorted([rows[0]["at"], rows[0]["mirror"]["at"]])
    assert abs(both[0][0] + both[1][0] - 260) < 14 and {rows[0]["side"]} <= {"画像の左", "画像の右"}                       # 向かい側は、軸をはさんで反対の同じ所
    # 傾けて撮った分だけ、軸も傾く。人そのものにも傾きがあるので、傾けない絵との差で見る（2 度は、絵の上から下までで 8.3 px）
    (x0, _), (x1, _) = got["axis"]
    (u0, _), (u1, _) = mirror._line(mirror._axis(body(50, (85, 90, 5, 60), heart=0.)), 240, 260)
    assert abs((x0 - x1) - (u0 - u1) - 8.3) < 1.5 and abs((x0 + x1) / 2 - 130) < 5


def test_not_a_thing_with_two_sides():
    v = np.random.default_rng(0).normal(0, 1, (200, 220))
    with pytest.raises(CompareError):
        mirror.compare(Picture((cv2.GaussianBlur(v, (0, 0), 6) * 2000 + 500).astype(np.float32)))


def test_usual_difference_of_the_sides_is_not_told(people):
    """心臓は、正常でも片側にある。正常な人たちの左右差を知っていれば、違いに数えない"""
    assert people.gaps is not None and len(people.gaps) >= 5
    p = body(61, (85, 90, 5, 80))
    heart = lambda got: [c for c in got["changes"] if near([c], 152, 150, 25) or near([c["mirror"]], 152, 150, 25)]              # noqa: E731
    assert heart(mirror.compare(p))
    got = mirror.compare(p, normals=people)
    assert not heart(got) and got["people"] == len(people.gaps)
    assert [c for c in got["changes"] + got["maybe"] if near([c], 85, 90, 12) or near([c["mirror"]], 85, 90, 12)]


def test_round_shadow_beyond_every_normal_one(people):
    assert people.loose
    got = compare(people, body(70, (85, 105, 5, 90)))
    rows = near(got["changes"], 85, 105)
    assert rows and got["shapes"]["people"] == 6
    clean = [compare(people, body(s)) for s in (71, 72, 73)]
    assert sum(c["kind"] == "丸い影" for g in clean for c in g["changes"]) <= 1


def test_shape_that_every_normal_one_has_nearby_is_not_told():
    r = np.random.default_rng(3)
    y, x = np.mgrid[:200, :220]
    spot = lambda cx, cy, s, h: h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 2 / s ** 2)        # noqa: E731
    one = lambda more=0.: (r.normal(0, 3, x.shape) + spot(60 + r.uniform(-5, 5), 70 + r.uniform(-5, 5), 5, 50) + more).astype(np.float32)          # noqa: E731
    goods, off = np.stack([one() for _ in range(8)]), np.zeros(x.shape, bool)
    got, told = shapes.beyond(one(spot(150, 120, 5, 50)), goods, off)
    assert told["people"] == 8 and [c for c in got if c["strength"] >= 1][0]["at"] == pytest.approx([150, 120], abs=2)
    assert not [c for c in got if c["strength"] >= 1 and np.hypot(c["at"][0] - 60, c["at"][1] - 70) < 15]       # どの正常な絵にも、その近くにある
    c = got[0]
    assert c["side"] == "高い" and c["times_people"] > 2 and abs(c["diameter_px"] / (2.83 * 5) - 1) < .12
    assert shapes.beyond(goods[0], goods[1:4], off) is None                                 # 3 枚では、範囲を作らない


def test_long_line_is_not_a_round_shadow():
    y, x = np.mgrid[:120, :140]
    line, spot = np.zeros((120, 140), np.float32), np.float32(50 * np.exp(-((x - 70) ** 2 + (y - 60) ** 2) / 2 / 4 ** 2))
    line[60:63] = 50
    assert shapes.respond(line, 4.)[0].max() < .02 * shapes.respond(spot, 4.)[0].max()


def test_height_at_a_rate():
    v = np.arange(1., 11.)
    assert shapes._at_rate(v, .4, 5) == 9 and shapes._at_rate(v, .5, 5) == 8.5 and shapes._at_rate([], .4, 5) == 0


def test_from_the_command(tmp_path, capsys):
    for s in range(4):
        cv2.imencode(".tif", body(s).stored)[1].tofile(tmp_path / f"n{s}.tif")
    cv2.imencode(".tif", body(80, (85, 90, 5, 90)).stored)[1].tofile(tmp_path / "今.tif")
    book = str(tmp_path / "正常.npz")
    assert main(["normal", "--people", *(str(tmp_path / f"n{s}.tif") for s in range(4)), "-o", book]) == 0
    assert "4 人を覚えました（左右差は 4 人分）" in capsys.readouterr().out
    assert main(["mirror", str(tmp_path / "今.tif"), "--normals", book, "-o", str(tmp_path / "左右")]) == 1
    said = capsys.readouterr().out
    assert "左右の軸" in said and "向かい側" in said and (tmp_path / "左右/変化した所.png").exists() and "左右を返した画像" in (tmp_path / "左右/結果を見る.html").read_text(encoding="utf-8")
    page = json.loads((tmp_path / "左右/左右の結果データ.json").read_text(encoding="utf-8"))      # シートの番号は、調べる絵そのものに貼る
    c = page["changes"][0]
    row, col = (int(c["at"][k] // page["sheet"]["cell_px"][k]) for k in (1, 0))
    assert c["cells"] and (tmp_path / "左右/位置番号の図.png").exists() and f"{H.letters(row)}-{col + 1}" in c["cells"]
    assert main(["compare", book, str(tmp_path / "今.tif"), "-o", str(tmp_path / "人")]) in (0, 1) and (tmp_path / "人/結果を見る.html").exists()
    assert main(["mirror", str(tmp_path / "今.tif"), "--normals", str(tmp_path / "無い.npz")]) == 2
