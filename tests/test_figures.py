"""まわりが白くて縦に長い人の形：制作デスクで本物の絵から見つかった外れを、合成の絵で残した試験"""
import cv2
import numpy as np
import pytest

from figures import corner_error, figure, motion
from zreso import things as T
from zreso.align import FITS, align, fits
from zreso.compare import compare
from zreso.ledger import follow, things_in
from zreso.read import Picture

SIZE = (900, 420)


def put(im):
    return Picture(im.astype(np.float32).mean(-1))


@pytest.mark.parametrize("seed,turn,scale,shift,jpeg,lean", (
    (0, 1.5, 1., (0, 0), True, 14), (0, 3, .9, (0, 0), True, 14), (1, 3, .9, (0, 0), False, 0), (3, -4, .88, (10, 5), True, 0), (2, 8, 1.12, (0, 0), False, 14)))
def test_tall_figure_on_white(seed, turn, scale, shift, jpeg, lean):
    """前の版は、0.9 倍＋3 度で 68〜80 px 外し、それでも「重ねた」と言った"""
    M, n = motion(SIZE, turn, scale, shift), np.zeros(SIZE, bool)
    b = figure(seed, SIZE, M, lean=lean)
    if jpeg:
        b = cv2.imdecode(cv2.imencode(".jpg", b, [1, 60])[1], 1)
    laid = align(figure(seed, SIZE).astype(np.float32), b.astype(np.float32), n, n)
    assert laid.how == "重ねた" and corner_error(laid, M, SIZE) < .3


@pytest.mark.parametrize("seed", range(4))
def test_one_grown_thing_is_not_a_zoom(seed):
    """一つが太り一つが動いただけの時、絵全体が大きくなったとは言わない"""
    def draw(items, s):
        v = np.full((240, 300), 100, np.float32)
        for (x, y), r, c in items:
            cv2.circle(v, (round(x * 16), round(y * 16)), round(r * 16), c, -1, cv2.LINE_8, 4)
        return cv2.GaussianBlur(v, (0, 0), .7) + np.random.default_rng(s).normal(0, 4, v.shape).astype(np.float32)
    a = draw([((70, 60), 20, 170), ((200, 150), 14, 60), ((220, 60), 16, 140), ((80, 180), 12, 200)], seed)
    b = draw([((67.8, 63.4), 20.8, 170), ((209.8, 153.4), 14, 60), ((217.8, 63.4), 16, 140), ((77.8, 183.4), 12, 200)], seed + 50)
    n = np.zeros(a.shape, bool)
    laid = align(a, b, n, n)
    assert laid.told["size"] == pytest.approx(1, abs=5e-4) and np.abs(laid.M[:, 2] - (2.2, -3.4)).max() < .3


@pytest.mark.parametrize("seed,M", ((0, motion(SIZE, 0, 1, (1.4, -.8))), (1, motion(SIZE, 1.5))))
def test_moved_figure_has_no_changes(seed, M):
    """ずらした・回しただけの絵で、物の出入りも、大きさ・値の変化も言わない"""
    book = follow([put(figure(seed, SIZE)), put(figure(seed, SIZE, M))], ["前", "今"])
    said = {s for e in book["things"] for ev in e["events"] for s in ev["say"]}
    assert said <= {"変わったとは言えない", "境の分かれ方だけの違い（物の出入りに数えない）"}


def test_line_beside_does_not_break_the_size():
    """明るい細い線のとなりの暗い線。前の版は大きさがマイナスになって落ちた"""
    v, lab = np.full((120, 160), 200, np.float32), np.ones((120, 160), int)
    for k, (x, c) in enumerate(((60, 240), (63, 20), (57, 20))):
        v[20:100, x:x + 3], lab[20:100, x:x + 3] = c, k + 2
    row = T.measure(v, lab, 2, 0.)
    assert row["size"] == 240 and any("画素の数" in q for q in row["notes"])


def test_outlined_disc_is_not_counted_double():
    v = np.full((160, 160), 255, np.uint8)
    cv2.circle(v, (80, 80), 22, 190, -1, cv2.LINE_AA)
    cv2.circle(v, (80, 80), 22, 30, 3, cv2.LINE_AA)
    row = min((r for r in things_in(Picture(v.astype(np.float32)))["rows"] if not r["edge"]), key=lambda r: abs(r["value"] - 190))
    assert abs(row["size"] - row["px"]) < .1 * row["px"]


def test_new_dot_is_still_new_and_filled_legs_are_joined():
    """境の違いを数えないからといって、本物の出入りを隠さない"""
    a = np.full((400, 300, 3), 255, np.uint8)
    for x in (90, 165):
        cv2.rectangle(a, (x, 60), (x + 50, 340), (90, 120, 200), -1)
    b = a.copy()
    cv2.rectangle(b, (130, 120), (180, 300), (90, 120, 200), -1)
    cv2.circle(b, (40, 200), 4, (40, 40, 40), -1, cv2.LINE_AA)
    b = cv2.warpAffine(b, np.float32([[1, 0, 1.4], [0, 1, -.8]]), (300, 400), borderValue=(255,) * 3)
    book = follow([put(a), put(b)], ["前", "今"])
    assert sorted(e["state"] for e in book["things"]) == ["ある", "ある", "ある", "くっついた"]
    assert [ev["say"] for e in book["things"] for ev in e["events"]].count(["新しく現れた"]) == 1


@pytest.mark.parametrize("seed,turn,scale,far", ((0, 0, .7, False), (1, 0, .6, True), (2, 0, .5, False), (3, 30, .7, False), (0, 0, .5, True)))
def test_much_smaller_figure(seed, turn, scale, far):
    """前の版は、目印が合っているのに範囲の外だと捨て、50〜400 px 外して「重ねた」か「動かさない」と言った"""
    size = (700, 330)
    M, n = motion(size, turn, scale), np.zeros(size, bool)
    a, b = (figure(seed, size, m, strokes=40).astype(np.float32) for m in (None, M))
    laid = align(a, b, n, n, far)
    assert laid.how == "重ねた" and corner_error(laid, M, size) < 1 and fits(a, b, n, n, laid) > .95


def test_another_figure_is_doubted(monkeypatch):
    """別の人物どうしは、全体の似かたが高くても、形の合う所が少ない。その時は、同じ物の画像かを確かめるように言う"""
    size, n = (700, 330), np.zeros((700, 330), bool)
    a, b = (figure(s, size, strokes=40).astype(np.float32) for s in (1002, 1502))
    laid = align(a, b, n, n)
    assert laid.agree > .6 and fits(a, b, n, n, laid) < FITS
    r = np.random.default_rng(3)
    v = cv2.GaussianBlur(r.normal(0, 1, (160, 200)), (0, 0), 6).astype(np.float32) * 600 + 100
    x, y = (Picture(v + r.normal(0, 2, v.shape).astype(np.float32)) for _ in range(2))
    calm = compare(x, y)
    assert calm["place"]["fits"] > .95 and not any("同じ物の画像か" in q for q in calm["notes"])
    monkeypatch.setattr("zreso.align.FITS", 1.1)
    assert "同じ物の画像か" in compare(x, y)["notes"][0]
