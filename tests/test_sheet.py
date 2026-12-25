"""シートの番号：番号の読み書き、物に貼り付いている事、表の中身"""
import json

import cv2
import numpy as np
import pytest

from zreso import sheet as H
from zreso.cli import main
from zreso.compare import compare
from zreso.read import Picture

Y, X = np.mgrid[:300, :400].astype(np.float32)


def scene():
    r = np.random.default_rng(5)
    v = 1000 + 2500 * cv2.GaussianBlur(np.float32(r.normal(0, 1, (300, 400))), (0, 0), 3.)
    for _ in range(12):
        cv2.circle(v, tuple(int(q) for q in r.integers(20, 280, 2)), int(r.integers(5, 14)), float(r.uniform(400, 1700)), -1, cv2.LINE_AA)
    return v


def shot(spot=None, turn=0., move=(0, 0), seed=0):
    """spot は、物の上の場所（貼った絵の座標）"""
    v = scene()
    if spot:
        v = v + 400 * np.clip(5.5 - np.hypot(X - spot[0], Y - spot[1]), 0, 1).astype(np.float32)
    M = cv2.getRotationMatrix2D((200, 150), turn, 1.)
    M[:, 2] += move
    v = cv2.warpAffine(v, M, (400, 300), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Picture(np.float32(v + np.random.default_rng(seed).normal(0, 10, v.shape)), name=f"{seed}")


def test_numbers_read_both_ways():
    s = H.make((300, 1400), cell=10)
    assert (s.rows, s.cols) == (30, 140) and s.name(1) == "A-1" and s.name(s.rows * s.cols) == "AD-140"
    for no in (1, 140, 141, 3641, 4200):
        assert s.number(s.name(no)) == no
    assert H.letters(25) == "Z" and H.letters(26) == "AA" and H.letters(702) == "AAA"
    for bad in ("A-0", "A-141", "AE-1", "7", "C7", "あ-1"):
        with pytest.raises(ValueError):
            s.number(bad)
    with pytest.raises(ValueError):
        s.name(0)


def test_cells_cover_every_pixel_once():
    s = H.make((300, 400), cell=32)
    cells = H.put(s, None, (300, 400))
    assert cells.min() == 1 and len(np.unique(cells)) == s.rows * s.cols == 130
    for no in (1, 13, 40, 130):
        x, y, w, h = s.box(no)
        assert (cells == no).sum() == w * h and cells[int(y), int(x)] == no
    fine = H.make((300, 400), (.5, .25), 10)                  # 10 mm のマス：たて 20 px、よこ 40 px
    assert fine.cell == (20., 40.) and fine.mm == 10 and H.make((512, 512)).cell == (25., 25.)


@pytest.mark.parametrize("turn, move", ((0, (0, 0)), (1.5, (6, -4)), (-2., (-9, 7))))
def test_same_number_is_the_same_place_on_the_thing(turn, move):
    """撮り方がずれても、傷の番号は変わらない"""
    spot = (207, 111)
    now = shot(spot, turn, move, 1)
    got = compare(shot(), now)
    s = H.add(got, shot(), now, 25)
    hit = min(got["changes"], key=lambda c: -c["strength"])
    assert hit["cells"] == [s.name(int(111 // 25) * s.cols + 207 // 25 + 1)] == ["E-9"]
    x, y = (int(round(v)) for v in hit["at"])
    assert s.name(got["_"]["cells"][y, x]) == "E-9"


def test_table_holds_pixels_values_and_groups():
    now, old = shot((200, 110), seed=1), shot()               # 傷は、E-8 と E-9 の境の上
    lab = np.zeros((300, 400), np.int32)
    lab[100:125, 175:225] = 7
    got = compare(old, now)
    H.add(got, old, now, 25, lab)
    rows = {r["cell"]: r for r in got["cells"]}
    assert len(rows) == 12 * 16 and sum(r["px"] for r in rows.values()) == 300 * 400
    a, b = rows["E-8"], rows["E-9"]
    assert set(got["changes"][0]["cells"]) == {"E-8", "E-9"} and abs(a["changes"][0]["of_it"] + b["changes"][0]["of_it"] - 1) < .01
    assert a["things"] == [{"no": 7, "px": 625, "of_cell": 1., "of_it": .5}] and rows["A-1"]["things"] == [] == rows["A-1"]["changes"]
    d, e = b["difference"]
    want = 400 * np.clip(5.5 - np.hypot(X - 200, Y - 110), 0, 1)[100:125, 200:225].mean()
    assert abs(d - want) < 4 * e and e < 3 and abs(b["now"] - now.stored[100:125, 200:225].mean()) < .1
    quiet = np.array([r["difference"] for r in rows.values() if not r["changes"]])
    assert (np.abs(quiet[:, 0]) < 2 * quiet[:, 1]).mean() > .9


def test_from_the_command(tmp_path, capsys):
    for n, p in (("a", shot()), ("b", shot((207, 111), 1., (3, 2), 1))):
        cv2.imencode(".png", np.uint16(np.clip(p.stored, 0, 65535)))[1].tofile(tmp_path / f"{n}.png")
    a, b = (str(tmp_path / f"{n}.png") for n in "ab")
    assert main(["compare", a, b, "--cell", "25", "--things", "-o", str(tmp_path / "out")]) == 1
    assert "位置番号：E-9" in capsys.readouterr().out and (tmp_path / "out" / "位置番号の図.png").exists()
    told = json.loads((tmp_path / "out" / "結果データ.json").read_text(encoding="utf-8"))
    assert told["sheet"]["cols"] == 16 and "things" in told["cells"][0] and told["changes"][0]["cells"] == ["E-9"]
    assert "E-9" in (tmp_path / "out" / "結果を見る.html").read_text(encoding="utf-8")
    assert main(["compare", a, b, "--cell", "1"]) == 2 and main(["compare", a, b, "--cell", "5000"]) == 2
