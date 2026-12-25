"""種類の分け方：人が見る順番のための物。どの種類に入れても、数は減らさない。"""
from __future__ import annotations

import json
import re

import numpy as np

from zreso import cause as CA, normal, report as R, view as V
from zreso.compare import compare
from zreso.read import Picture


def _c(no, strength=20., kind="増えた", **views):
    return {"no": no, "kind": kind, "strength": strength, "views": {"noise": True, "goods": True, "rarity": True, "taking": True, **views}}


def test_sorts():
    got = {"threshold": 10., "maybe": [_c(9, 5.), _c(10, 30., goods=False)], "changes": [_c(1), _c(2, kind="形が変わった"), _c(3, taking=False), _c(4, 11., rarity=False), _c(5, 14., rarity=False), {"no": 6, "kind": "増えた", "strength": 12.}]}
    assert R.sorts(got) == {"clear": [1, 5, 6], "place": [2], "split": [3, 4, 10], "faint": [9]}


def test_page_keeps_everything(tmp_path):
    r = np.random.default_rng(3)
    a = np.float32(r.normal(100, 2, (160, 200)))
    b = np.float32(r.normal(100, 2, (160, 200)))
    b[60:70, 80:92] += 25
    a, b = Picture(a), Picture(b)
    got = compare(a, b)
    V.save(got, a, b, tmp_path / "x.html")
    data = json.loads(re.search(r"const ALL = (\{.*\});", (tmp_path / "x.html").read_text(encoding="utf-8")).group(1))["say"]["ja"]
    assert len(data["rows"]) == len(got["changes"]) + len(got["maybe"]) and data["rows"][0]["sort"] == "clear"
    assert set(data["sorts"]) == set(R.SORTS) and data["calm_all"] >= len(data["calm"])


def test_calm_places():
    why = np.zeros((40, 50), np.uint8)
    picked = np.zeros((40, 50), np.float32)
    why[5:10, 5:15], why[20:23, 30:33], why[30, 1], why[35:, :] = 1, 6, 1, CA.UNSEEN        # 広い・狭い・小さ過ぎ・比べていない
    rows, n = V._calm(why, picked)
    assert n == 2 and [q["px"] for q in rows] == [50, 9] and [q["why"] for q in rows] == [1, 6] and rows[1]["box"] == [30, 20, 3, 3]
    why[25, 40], picked[25, 40], picked[21, 31] = CA.LEFT, .8, 2.                           # 一度取り出した差は、小さくても残し、強い順に
    rows, n = V._calm(why, picked)
    assert n == 3 and [q["ratio"] for q in rows] == [2., .8, 0.] and rows[1]["why"] == CA.LEFT


def test_what_was_taken_out_is_never_dropped_in_silence():
    """一度取り出した差は、数えなくなっても、必ず色・灰・斜線のどれかで残る"""
    r = np.random.default_rng(4)
    y, x = np.mgrid[:160, :200]
    base = 100. + 50 * (np.hypot(x - 60, y - 80) < 30)
    shot = lambda more: Picture(np.float32(base + more + r.normal(0, 2, base.shape)))        # noqa: E731
    spots = sum(a * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 4) for a, u, v in ((40, 150, 40), (9, 120, 120), (7, 40, 30), (6, 170, 110)))
    goods = [shot(rare * np.exp(-((x - 150) ** 2 + (y - 100) ** 2) / 9)) for rare in (25, -25, 20, 0, 15, -20)]
    for ref, test in ((shot(0), shot(spots)), (normal.build(goods), shot(spots + 14 * np.exp(-((x - 150) ** 2 + (y - 100) ** 2) / 9)))):
        got = compare(ref, test)["_"]
        assert (got["picked"] > 0).any() and not ((got["picked"] > 0) & (got["marks"] == 0) & (got["why"] == 0)).any()


def test_a_picture_wide_change_does_not_hide_a_small_one():
    """画像の全体に広がった弱い変化が、その中の小さく強い変化を塗りつぶさない"""
    from types import SimpleNamespace
    from zreso import places as PC, size as Z0, trait as TR
    a, wide, dot = np.zeros((80, 100, 1), np.float32), np.ones((80, 100), bool), np.zeros((80, 100), bool)
    dot[30:36, 40:46] = True
    b, numbers = a + .2 + 30 * dot[..., None], np.zeros((80, 100), np.int32)
    rows = [{"where": dot, "strength": 20., "diff": np.float32([30.]), "at": (33, 43)}, {"where": wide, "strength": 6., "diff": np.float32([.2]), "at": (5, 5)}]
    out = PC.places(rows, a, a, b, b - a, np.ones_like(a), wide, SimpleNamespace(spacing=None), numbers)
    assert (numbers[dot] == out[0]["no"]).all() and (numbers[~dot] == out[1]["no"]).all()
    assert TR.of(wide, a, b, [.2]) is None
    sizes = object.__new__(Z0.Sizes)
    sizes.numbers = np.where(dot, 1, 2)
    assert "area" not in sizes._one({"no": 2, "px": wide.sum(), "difference": [.2]})
