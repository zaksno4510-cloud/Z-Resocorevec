"""撮った向きの違う前の絵を、先に今の絵の見え方へ置き直す：人が選んだ四つの点・頼まれた時だけの自動"""
import cv2
import numpy as np
import pytest

from zreso import motion as M, square as Q, tree as E
from zreso.cli import main
from zreso.compare import CompareError, compare
from zreso.normal import build
from zreso.read import Picture, shrink

OLD = [(20, 20), (280, 25), (275, 205), (25, 200)]
NOW = [(45, 30), (262, 48), (290, 200), (12, 190)]


def _scene(spot=False, moved=0):
    r = np.random.default_rng(5)
    v = np.full((230, 300), 130, np.float32)
    for k in range(22):
        x, y = r.integers(20, 270), r.integers(20, 200)
        cv2.rectangle(v, (int(x), int(y)), (int(x + r.integers(8, 26)), int(y + r.integers(8, 22))), float(r.integers(40, 230)), -1)
    if spot:
        cv2.circle(v, (150, 110), 6, 250, -1)
    return v


def _seen(v, seed, H=None):
    if H is not None:
        v = cv2.warpPerspective(v, H, (300, 230), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Picture(np.uint8(np.clip(cv2.GaussianBlur(v, (0, 0), .8) + np.random.default_rng(seed).normal(0, 2, v.shape), 0, 255)), name=str(seed))


H = cv2.getPerspectiveTransform(np.float32(OLD), np.float32(NOW))


def test_four_points_lay_a_steep_picture():
    """強い斜め。点を 1 px ほど選び間違えても、残りは自動の合わせが詰める"""
    ref, test = _seen(_scene(), 1), _seen(_scene(True), 2, H)
    off = np.random.default_rng(1).normal(0, .7, (4, 2))
    at = cv2.perspectiveTransform(np.float32([[(150, 110)]]), H)[0, 0]
    old, laid = Q.start(ref, test, OLD, np.float32(NOW) + off)
    for got in (compare(Q.by_points(ref, test, OLD, np.float32(NOW) + off), test), compare(old, test, laid=laid)):
        assert len(got["changes"]) == 1 and np.hypot(*(got["changes"][0]["at"] - at)) < 3
        assert any("四つの点" in n for n in got["notes"])


def test_four_points_with_a_book_of_goods():
    """良品の台帳は置き直さず、重ね方だけを渡す。縮めた台帳でも、点も答えも、渡された絵の画素で言う"""
    goods = [_seen(_scene(), 10 + k) for k in range(5)]
    test, near = _seen(_scene(True), 2, H), np.float32(NOW) + np.random.default_rng(2).normal(0, .7, (4, 2))
    at = cv2.perspectiveTransform(np.float32([[(150, 110)]]), H)[0, 0]
    for book in (build(goods), build([shrink(p, .7) for p in goods])):
        ref, laid = Q.start(book, test, OLD, near)
        got = compare(ref, test, laid=laid)
        top, *more = got["changes"]                           # 縮めた台帳では、強い斜めの縁の直し残りが一つ「はっきりしない」に出る。自動で合わせた時も同じ
        assert np.hypot(*(top["at"] - at)) < 3 and top["trust"] == "red" and len(more) <= 1 and not any(r["views"]["taking"] for r in more)
        assert any("四つの点" in n for n in got["notes"])
    with pytest.raises(CompareError):
        Q.by_points(build(goods), test, OLD, NOW)


def test_bad_points_are_refused():
    ref, test = _seen(_scene(), 1), _seen(_scene(), 2, H)
    for old, now in ((OLD[:3], NOW[:3]), ([(10, 10), (20, 10), (20, 20), (10, 20)], NOW), ([(10, 10), (100, 11), (200, 12), (290, 13)], NOW), (OLD, [NOW[1], NOW[0], NOW[2], NOW[3]]), ([(-20, 5), *OLD[1:]], NOW)):
        with pytest.raises(CompareError):
            Q.by_points(ref, test, old, now)


def test_straighten_is_told_and_only_when_needed():
    ref, same = _seen(_scene(), 1), _seen(_scene(), 2)
    assert Q.by_itself(ref, same) is ref
    slight = cv2.getPerspectiveTransform(np.float32([(0, 0), (299, 0), (299, 229), (0, 229)]), np.float32([(4, 3), (295, 0), (299, 229), (0, 225)]))
    test = _seen(_scene(), 3, slight)
    flat = Q.by_itself(ref, test)
    assert flat is not ref and any("撮った向き" in n for n in flat.notes)
    before, after = (max((p["most"]["px"] for p in M.measure(r, test)["parts"]), default=0.) for r in (ref, flat))
    assert after < .5 < before
    moved = lambda r: sum("動いた" in n["history"] for n in E.tree(r, test)["nodes"][1:])                        # noqa: E731
    assert moved(flat) <= moved(ref)


def test_points_from_the_command_line(tmp_path, capsys):
    for name, p in (("a", _seen(_scene(), 1)), ("b", _seen(_scene(True), 2, H))):
        cv2.imwrite(str(tmp_path / f"{name}.png"), p.stored)
    files = [str(tmp_path / "a.png"), str(tmp_path / "b.png")]
    assert main(["compare", *files, "--points", *(f"{x},{y}" for x, y in OLD + NOW)]) == 1
    assert main(["compare", *files, "--points", *["あ"] * 8]) == 2
    assert capsys.readouterr().out


def test_blown_out_places_are_not_called_moved():
    """露出の違う二枚。白く飛んだ所が広くても、階層も動きも、違いを作らない"""
    v = _scene()
    v[60:160, 180:290] = 400
    a, b = (np.uint8(np.clip(cv2.GaussianBlur(v, (0, 0), .8) * k + np.random.default_rng(s).normal(0, 1.5, v.shape), 0, 255)) for s, k in ((1, 1.), (2, .85)))
    a, b = Picture(a, limits=(0, 255)), Picture(b, limits=(0, 255))
    assert not M.measure(a, b)["parts"]
    assert not any(h in ("動いた", "消えた", "新しい", "明るくなった", "暗くなった") for n in E.tree(a, b)["nodes"][1:] for h in n["history"])
