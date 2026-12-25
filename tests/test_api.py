"""組み込みの呼び出し口：JSON に書ける・言葉を替えても項目と数が同じ・比べられない時に黙らない"""
import json

import numpy as np
import pytest

from zreso import api
from test_square import _scene, _seen

OLD, NOW = _seen(_scene(), 1).stored, _seen(_scene(True), 2).stored


def test_arrays_in_plain_answer_out():
    a, b = (api.inspect(NOW, before=OLD, spacing_mm=.1, lang=k) for k in ("ja", "en"))
    for got in (a, b):
        json.dumps(got, allow_nan=False)
        assert got["schema"] == api.SCHEMA and got["status"] == "different"
    top = a["findings"][0]
    assert top["certain"] and top["kind_id"] == "added" and np.hypot(top["at"][0] - 150, top["at"][1] - 110) < 3 and "diameter_mm" in top["size"]
    numbers = lambda got: [(r["no"], r["at"], r["px"], r["strength"], r["size"], r["kind_id"], r["certain"]) for r in got["findings"]]          # noqa: E731
    assert numbers(a) == numbers(b) and set(a) == set(b)


def test_judge_and_masks():
    got = api.inspect(NOW, before=OLD, spacing_mm=.1, masks=True)
    assert got["masks"]["findings"].shape == NOW.shape and got["masks"]["findings"].max() >= 1 and got["masks"]["compared"].dtype == bool
    assert api.judge(got, {"most": {"length_mm": .5}})["result"] == "over_limits" and api.judge(got, {"most": {"length_mm": 9}})["result"] == "within_limits"
    same = api.inspect(OLD, before=OLD)
    assert same["status"] == "no_difference" and api.judge(same, {"count": 0})["result"] == "within_limits"


def test_what_cannot_be_compared_is_never_silent():
    got = api.inspect(NOW, before=np.dstack([OLD] * 3))
    assert got["status"] == "cannot_compare" and not got["findings"] and api.judge(got, {"count": 0})["result"] == "needs_a_person"
    for bad in (dict(), dict(before=OLD, normal=api.picture(OLD)), dict(before=OLD, no_such_rule=1), dict(before=np.zeros((5, 5, 7)))):
        with pytest.raises(api.Error):
            api.inspect(NOW, **bad)


def test_book_of_goods(tmp_path):
    book = api.learn([_seen(_scene(), 10 + k).stored for k in range(4)])
    api.save(book, tmp_path / "book.npz")
    assert any(np.hypot(r["at"][0] - 150, r["at"][1] - 110) < 4 for r in api.inspect(NOW, normal=api.load(tmp_path / "book.npz"))["findings"])
