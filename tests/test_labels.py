"""部品の名前：見つけた所に名前が付く・ずれても付いて動く・見えない部品を黙らせない"""
import json

import numpy as np
import pytest

from test_sheet import scene, shot
from zreso import api, names as NA
from zreso.base import CompareError
from zreso.cli import main
from zreso.read import Picture
from zreso.report import title

PARTS = [("R1", 110, 70, 40, 40), ("正常", 230, 170, 60, 50), ("C9", 0, 0, 30, 20)]


def _ask(test, **k):
    return api.inspect(test, before=Picture(np.float32(scene()), name="ref"), names=PARTS, **k)


@pytest.mark.parametrize("turn, move", [(0, (0, 0)), (3, (6, -4))])
def test_the_name_stays_on_the_thing(turn, move):
    got = _ask(shot((130, 90), turn, move, 3))
    top = got["findings"][0]
    assert top["names"][0]["name"] == "R1" and top["names"][0]["of_it"] > .9
    part = {p["name"]: p for p in got["parts"]}
    assert part["R1"]["changes"] and not part["正常"]["changes"]            # 人が付けた名前は、英語の答えでも訳さない
    assert part["R1"]["seen"] > .95 and part["正常"]["seen"] > .95


def test_a_spot_between_parts_says_the_nearest():
    top = _ask(shot((190, 90), seed=4))["findings"][0]
    assert top["names"] == [] and top["near"]["name"] == "R1" and abs(top["near"]["px"] - 35) < 3


def test_an_unseen_part_is_not_silent():
    hide = np.zeros((300, 400), bool)
    hide[:25, :40] = True
    got = _ask(shot((130, 90), seed=5), ignore=hide)
    part = {p["name"]: p for p in got["parts"]}
    assert part["C9"]["seen"] == 0 and any("C9" in n for n in got["notes"])


def test_names_are_read_or_refused(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes("名前,x,y,幅,高さ\r\n抵抗1,1,2,3,4\r\n\r\nR2,5,6,7.5,8\r\n".encode("cp932"))
    assert NA.read(f) == [("抵抗1", 1, 2, 3, 4), ("R2", 5, 6, 7.5, 8)]
    f.write_text("\ufeffR1,1,2,3,4\nR2,1,2,x,4\n", encoding="utf-8")
    with pytest.raises(CompareError, match="2 行目"):
        NA.read(f)
    for bad in ([], [("R1", 0, 0, 5, 5), ("R1", 9, 9, 5, 5)], [("R1", 0, 0, 0, 5)], [("", 0, 0, 5, 5)], [("R1", 0, 0, 5)], [("R1", 0, 0, float("nan"), 5)]):
        with pytest.raises(CompareError):
            NA.check(bad)


def test_the_command_writes_names(tmp_path, capsys):
    a, b = Picture(np.float32(scene())), shot((130, 90), 0, (3, 2), 6)
    np.save(tmp_path / "a.npy", a.stored)
    np.save(tmp_path / "b.npy", b.stored)
    (tmp_path / "n.csv").write_text("".join(",".join(map(str, p)) + "\n" for p in PARTS), encoding="utf-8")
    assert main(["--lang", "ja", "compare", str(tmp_path / "a.npy"), str(tmp_path / "b.npy"), "--names", str(tmp_path / "n.csv"), "-o", str(tmp_path / "o")]) == 1
    assert "部品：R1" in capsys.readouterr().out
    got = json.loads(next((tmp_path / "o").glob("*.json")).read_text(encoding="utf-8"))
    assert [p["name"] for p in got["parts"]] == [p[0] for p in PARTS] and got["changes"][0]["names"][0]["name"] == "R1"


def test_the_short_title_in_the_list():
    gone, new = {"no": 1, "kind": "消えた"}, {"no": 2, "kind": "増えた", "names": [{"name": "R3", "of_it": .9}]}
    assert title(gone) == "あった物が無い" and title(new) == "R3：無かった物がある"
    assert title(gone, True, [gone, new]) == "R3：位置のずれ" and title(gone, False, [gone, new]) == "R3：位置か形が違う"
    assert title({"kind": "増えた", "names": [{"name": "R3", "of_it": .1}]}) == "無かった物がある"          # 端が触れただけの部品の名前は、見出しにしない
