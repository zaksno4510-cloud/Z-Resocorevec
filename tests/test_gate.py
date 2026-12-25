"""外側の薄い層：測った答えに、使う人の基準を当てる"""
import json

import cv2
import numpy as np
import pytest

from zreso import gate as J
from zreso.cli import main
from zreso.compare import CompareError

LONG = {"no": 1, "size": {"length_mm": [8.8, .2], "width_mm": [.48, .01]}}
EDGE = {"no": 2, "size": {"length_mm": [2.95, .1]}}
SHORT = {"no": 3, "size": {"diameter_mm": [1.2, .02]}}
BLANK = {"no": 4, "px": 3}
RULE = {"name": "3 mm まで", "most": {"length_mm": 3}}


def _said(changes=(), maybe=(), **more):
    return J.judge({"verdict": "違う所がある", "changes": list(changes), "maybe": list(maybe), "seen": 1., **more}, RULE)


def test_over_inside_and_the_person():
    assert _said([SHORT])["verdict"] == J.INSIDE
    assert _said([LONG, SHORT])["verdict"] == J.OVER and [q["no"] for q in _said([LONG, SHORT])["over"]] == [1]
    assert _said([EDGE])["verdict"] == J.ASK                  # ± を入れると、線をまたぐ
    assert _said([BLANK])["verdict"] == J.ASK                 # 確かにあるのに、大きさが測れない
    assert _said([], [LONG])["verdict"] == J.ASK and _said([], [BLANK])["verdict"] == J.INSIDE


def test_what_was_not_seen_is_never_a_pass():
    assert _said(seen=.8)["verdict"] == J.ASK and _said(clipped=.3)["verdict"] == J.ASK and _said(more=True)["verdict"] == J.ASK
    assert J.judge({"verdict": "比べられない", "why": "", "changes": []}, RULE)["verdict"] == J.ASK
    assert J.judge({"verdict": "Cannot compare", "verdict_id": "cannot_compare", "changes": []}, RULE)["verdict"] == J.ASK


def test_wrong_rules_are_refused():
    for rule in ({}, {"most": {"lenght": 3}}, {"most": {"length": -1}}, {"count": 0, "colour": "red"}, {"count": 0, "seen": 2}):
        with pytest.raises(CompareError):
            J.check(rule)
    with pytest.raises(CompareError):
        J.judge([LONG], RULE)


def test_a_rule_in_pixels_means_the_pixels_of_the_given_picture():
    """縮めた台帳で比べた答えも、渡された絵の画素で言う。だから、px の基準がそのまま使える"""
    rows = [{"no": 1, "size": {"length": [12., .5]}}]
    assert J.judge({"verdict": "違う所がある", "changes": rows, "seen": 1., "shrunk": .4}, {"most": {"length": 9}})["verdict"] == J.OVER


@pytest.mark.parametrize("lang", ("ja", "en"))
def test_from_the_command_line_in_any_language(tmp_path, capsys, lang):
    r = np.random.default_rng(3)
    v = np.full((160, 200), 120.)
    cv2.rectangle(v, (30, 40), (90, 120), 180, -1)
    w = v.copy()
    cv2.line(w, (110, 30), (180, 60), 40, 2)
    for name, q in (("a", v), ("b", w)):
        cv2.imwrite(str(tmp_path / f"{name}.png"), np.uint8(q + r.normal(0, 2, q.shape)))
    assert main(["--lang", lang, "compare", str(tmp_path / "a.png"), str(tmp_path / "b.png"), "--spacing", ".1", "-o", str(tmp_path / "out")]) == 1
    answer = next(p for p in (tmp_path / "out").glob("*.json"))
    for limit, code in ((3, 1), (30, 0)):
        rule = tmp_path / "rule.json"
        rule.write_text(json.dumps({"most": {"length_mm": limit}}), encoding="utf-8")
        assert main(["--lang", lang, "judge", str(answer), str(rule)]) == code
    assert capsys.readouterr().out
