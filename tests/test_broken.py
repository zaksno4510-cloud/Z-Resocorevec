"""壊れた絵・極端な絵・間違った頼み方。長い英語の記録でなく、短い文で知らせ、番号 3（思いがけない失敗）にはならない"""
import json

import cv2
import numpy as np
import pytest

from zreso import cli
from zreso.cli import main


def _scene(h=120, w=150, seed=1, spot=False):
    """なだらかな地に、丸い物が八つ。spot：小さい四角を足す"""
    y, x = np.mgrid[:h, :w]
    q, v = np.random.default_rng(99), np.full((h, w), 110.)
    for _ in range(8):
        cx, cy, r, high = q.uniform(0, w), q.uniform(0, h), q.uniform(4, 14), q.choice([-1, 1]) * q.uniform(20, 60)
        v += high / (1 + np.exp((np.hypot(x - cx, y - cy) - r) * 1.5))
    if spot:
        v[50:60, 60:70] += 60
    return v + np.random.default_rng(seed).normal(0, 3, v.shape)


@pytest.fixture(scope="module")
def at(tmp_path_factory):
    home = tmp_path_factory.mktemp("broken")
    flat, whole = (lambda v: np.uint8(np.clip(np.rint(v), 0, 255))), _scene()
    for name, v in {"a": flat(whole), "c": flat(_scene(seed=2, spot=True)), "s1": flat(_scene(1, 1)), "s1b": flat(_scene(1, 1, 2)), "s17": flat(_scene(17, 17)), "thin": flat(_scene(8, 500)), "thinb": flat(_scene(8, 500, 2)),
                    "black": np.zeros((120, 150), np.uint8), "white": np.full((120, 150), 255, np.uint8), "grey": np.full((120, 150), 100, np.uint8), "dot": np.uint8(np.pad(np.full((4, 4), 255), ((58, 58), (73, 73))))}.items():
        assert cv2.imwrite(str(home / f"{name}.png"), v)
    for name, v in {"huge": whole * 1e30, "marked": np.where(whole > 140, -3.4e38, whole).astype(np.float32), "tiny": whole * 1e-30, "small": whole * 1e-9, "smallb": _scene(seed=2, spot=True) * 1e-9, "none": np.full((120, 150), np.nan), "four": np.zeros((2, 2, 2, 2)), "empty": np.zeros((0, 5)), "complex": whole + 1j}.items():
        np.save(home / f"{name}.npy", v)
    np.save(home / "object.npy", np.array([{1: 2}], object), allow_pickle=True)
    png = (home / "a.png").read_bytes()
    for name, raw in {"cut.png": png[:900], "zero.png": b"", "text.png": b"hello", "bad.npy": b"\x93NUMPY" + b"0" * 30, "cut.npy": (home / "huge.npy").read_bytes()[:500], "bad.tif": b"II*\0\xff\xff\xff\x7f",
                      "loop.tif": b"II*\0\x08\0\0\0\0\0\x08\0\0\0", "bad.dcm": b"\0" * 128 + b"DICM" + bytes(range(60)), "bad.npz": b"PK\x03\x04" + b"0" * 60}.items():
        (home / name).write_bytes(raw)
    return home


def _run(capsys, *args) -> tuple:
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.mark.parametrize("name", ["cut.png", "zero.png", "text.png", "bad.npy", "cut.npy", "object.npy", "four.npy", "empty.npy", "complex.npy", "bad.tif", "loop.tif", "bad.dcm", "nothing.png", "bad.npz"])
def test_a_file_that_cannot_be_read_is_told_in_one_line(at, capfd, name):
    code, _, err = _run(capfd, "compare", at / name, at / "a.png")
    assert code == 2 and err.startswith("できません：") and len(err.strip().split("\n")) == 1 and "Error" not in err


@pytest.mark.parametrize("args, code, said", [
    (("compare", "s1.png", "s1b.png"), 2, "画像が小さ過ぎます"), (("tree", "s1.png", "s1b.png"), 2, "画像が小さ過ぎます"), (("mirror", "s1.png"), 2, "画像が小さ過ぎます"), (("gap", "s1.png"), 2, "画像が小さ過ぎます"), (("compare", "s17.png", "s17.png"), 2, "画像が小さ過ぎます"),
    (("compare", "thin.png", "thinb.png"), None, ""), (("compare", "none.npy", "a.png"), 2, "値のある画素がありません"),
    (("compare", "black.png", "white.png"), 0, "全体の値が 0 から 255 に変わっている"), (("compare", "black.png", "dot.png"), 1, "増えた"), (("tree", "dot.png", "dot.png"), 0, "変わっていない物 1 個"),
    (("compare", "huge.npy", "huge.npy"), 2, "値が大き過ぎるか"), (("compare", "a.png", "marked.npy"), 2, "NaN にしてください"), (("tree", "tiny.npy", "tiny.npy"), 2, "値が大き過ぎるか"), (("compare", "small.npy", "smallb.npy"), 1, "増えた"), (("compare", "a.png", "grey.png"), 1, "消えた"),
    (("things", "none.npy"), None, ""), (("things", "black.png"), None, ""), (("past", "a.png", "grey.png", "c.png"), None, ""), (("motion", "dot.png", "black.png"), None, "")])
def test_an_extreme_picture_gets_an_answer_or_a_reason(at, capsys, args, code, said):
    got, out, err = _run(capsys, *(at / a if "." in a else a for a in args))
    assert got in (0, 1, 2) and (code is None or got == code) and said in out + err and (out + err).strip()


def test_a_small_difference_is_not_rounded_away(at, capsys, tmp_path):
    """値の単位がとても大きい絵（濃度など）"""
    assert _run(capsys, "compare", at / "small.npy", at / "smallb.npy", "-o", tmp_path)[0] == 1
    top = json.loads((tmp_path / "結果データ.json").read_text(encoding="utf-8"))["changes"][0]
    assert abs(top["difference"] - 60e-9) < 3e-9 and top["now"] > top["was"] > 0 and "area" in top["size"]


def test_a_judge_that_is_given_something_else(at, capsys):
    for name, raw in (("list.json", b"[]"), ("not.json", b"x"), ("sjis.json", "{\"答え\":1}".encode("cp932"))):
        (at / name).write_bytes(raw)
    (at / "rule.json").write_text("{\"count\": 0}", encoding="utf-8")
    for answer, rule in (("list.json", "rule.json"), ("not.json", "rule.json"), ("sjis.json", "rule.json"), ("a.png", "rule.json"), ("rule.json", "not.json"), ("rule.json", "sjis.json"), ("rule.json", "list.json")):
        code, _, err = _run(capsys, "judge", at / answer, at / rule)
        assert code == 2 and len(err.strip().split("\n")) == 1, (answer, rule, err)


def test_a_failure_nobody_thought_of_has_its_own_number(at, capsys, monkeypatch):
    def fail(error):
        def go(_):
            raise error
        return go
    monkeypatch.delenv("ZRESO_TRACE", raising=False)
    for error, code, said in ((KeyError("x"), 3, "思いがけない失敗"), (MemoryError(), 2, "記憶に入りません"), (OSError("場所がいっぱいです"), 2, "場所がいっぱいです"), (PermissionError(13, "no", "x.png"), 2, "x.png")):
        monkeypatch.setitem(cli.RUN, "compare", fail(error))
        got, _, err = _run(capsys, "compare", at / "a.png", at / "a.png")
        assert got == code and said in err and len(err.strip().split("\n")) == 1 and "None" not in err
    monkeypatch.setenv("ZRESO_TRACE", "1")
    monkeypatch.setitem(cli.RUN, "compare", fail(KeyError("x")))
    assert "Traceback" in _run(capsys, "compare", at / "a.png", at / "a.png")[2]
