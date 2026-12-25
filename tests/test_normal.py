import cv2
import numpy as np
import pytest

from make import balls
from zreso.cli import main
from zreso.compare import CompareError, compare
from zreso.normal import build, load, save
from zreso.read import Picture

BASE = [((60, 60), 22, 1500), ((150, 170), 30, 700), ((60, 190), 15, 1800)]


def shot(seed, more=(), wobble=1.2, sd=12.):
    """同じ物の撮り直し：小さなずれと露出の違い、それに真ん中の円だけの揺れ"""
    r = np.random.default_rng(seed)
    dy, dx = r.normal(0, .8, 2)
    a = float(r.normal(0, wobble))
    items = [((y + dy + (a if k == 1 else 0), x + dx), q, v) for k, ((y, x), q, v) in enumerate(BASE)] + [((y + dy, x + dx), q, v) for (y, x), q, v in more]
    v = balls((210, 250), items, 1000)
    return Picture((v * r.uniform(.96, 1.04) + r.normal(0, sd, v.shape)).astype(np.float32), name=f"{seed}")


@pytest.fixture(scope="module")
def ten():
    return build([shot(s) for s in range(10)])


def test_usual_wobble_is_not_a_change(ten):
    """傷の無い絵 20 枚で測ると、余計は 2 か所（1 枚 .1）。どれも「原因がはっきりしない」で、言い切らない。4 枚なら 1 か所まで"""
    told = [c for s in (100, 101, 102, 103) for c in compare(ten, shot(s))["changes"]]
    assert len(told) <= 1 and all(c["trust"] != "red" for c in told)


def test_weaker_things_are_found_than_with_one_picture(ten):
    small = [((110, 60), 4, 1015)]
    one = shot(0)
    a, b = (sum(any(np.hypot(c["at"][0] - 60, c["at"][1] - 110) < 6 for c in compare(ref, shot(s, small))["changes"]) for s in range(200, 208)) for ref in (one, ten))
    assert b > a and b >= 5, (a, b)
    assert ten.spread[60, 200, 0] < 1.5 * ten.spread[30, 120, 0] < ten.spread[121, 170, 0]       # 揺れる円の縁だけ、揺れが大きい


def test_bad_one_among_the_normals_is_told():
    n = build([shot(s, [((110, 60), 6, 1400)] if s == 3 else ()) for s in range(6)])
    assert any("4 枚目" in x for x in n.notes) and abs(float(n.stored[110, 60]) - 1000) < 60


def test_save_and_load_and_refusals(tmp_path, ten):
    save(ten, tmp_path / "正常.npz")
    n = load(tmp_path / "正常.npz")
    assert n.count == 10 and np.array_equal(n.stored, ten.stored) and np.array_equal(n.spread, ten.spread)
    with pytest.raises(CompareError):
        build([shot(1)])
    with pytest.raises(CompareError):
        build([shot(1), Picture(np.zeros((9, 9), np.float32))])


def test_from_the_command(tmp_path, capsys):
    for s in range(5):
        cv2.imencode(".tif", shot(s).stored)[1].tofile(tmp_path / f"n{s}.tif")
    cv2.imencode(".tif", shot(50, [((110, 60), 6, 1200)]).stored)[1].tofile(tmp_path / "今.tif")
    assert main(["normal", *(str(tmp_path / f"n{s}.tif") for s in range(5)), "-o", str(tmp_path / "正常.npz")]) == 0
    assert main(["compare", str(tmp_path / "正常.npz"), str(tmp_path / "今.tif"), "-o", str(tmp_path / "答え")]) == 1
    page = (tmp_path / "答え/結果を見る.html").read_text(encoding="utf-8")
    assert "/*DATA*/null" not in page and "正常 5 枚を覚えました" in capsys.readouterr().out


def test_what_good_ones_also_do_is_not_told():
    """良品どうしでも毎回違う所（光り方）は、良品の範囲。そこより大きい違いと、毎回同じ所の違いは、言う"""
    r = np.random.default_rng(5)
    base = np.full((260, 260), 100., np.float32)
    for x, y, w, h in ((20, 20, 60, 40), (120, 30, 80, 30), (40, 150, 50, 70), (150, 140, 70, 60)):
        cv2.rectangle(base, (x, y), (x + w, y + h), 150., -1)
    base = cv2.GaussianBlur(base, (0, 0), 1.)

    def lit(seed, glint, flaw=0.):
        q = np.random.default_rng(seed)
        v = base + q.normal(0, 2, base.shape)
        v += glint * np.exp(-((np.indices(base.shape) - np.reshape((180, 185), (2, 1, 1))) ** 2).sum(0) / 40)
        v[70:78, 60:90] += flaw
        return Picture(np.uint8(np.clip(v, 0, 255)), limits=(0, 255))
    good = build([lit(k, g) for k, g in enumerate((-22, 14, 25, -9, 20, -25, 3, 17))])
    assert good.goods.shape == (8, 260, 260, 1)
    here = lambda got, x, y: [c for c in got["changes"] if abs(c["at"][0] - x) < 12 and abs(c["at"][1] - y) < 12]              # noqa: E731
    same = compare(good, lit(20, 28.))
    assert not here(same, 185, 180)
    more = compare(good, lit(21, 95.))
    assert here(more, 185, 180) and here(more, 185, 180)[0]["times_goods"] > 2
    flaw = compare(good, lit(22, 20., 15.))
    assert here(flaw, 75, 74) and not here(flaw, 185, 180)


def _table():
    y, x = np.mgrid[:160, :200].astype(np.float32)
    return x, y, (np.abs(x - 100) < 55) & (np.abs(y - 80) < 35)


def on_a_table(seed, scratch=False):
    """布の上に置いた板。布は、撮るたびに織り目も糸くずも違う"""
    x, y, board = _table()
    r = np.random.default_rng([9, seed])
    cloth = 60 + cv2.GaussianBlur(r.normal(0, 1, x.shape).astype(np.float32), (0, 0), 1.2) * 25
    for _ in range(4):                                        # 糸くず
        a, b = r.uniform(12, 188), r.uniform(6, 26) if r.random() < .5 else r.uniform(134, 154)
        cloth += 60 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 8)
    v = np.where(board, 120 + 40 * np.sin(x / 5) * np.sin(y / 7) + 25 * (((x // 12) + (y // 10)) % 2), cloth) + r.normal(0, 2, x.shape)
    return v + 45 * np.exp(-((x - 110) ** 2 / 200 + (y - 72) ** 2 / 3)) if scratch else v


def test_only_the_thing_not_the_cloth_under_it():
    """thing を選ぶと、物の上だけを比べ、見ていない割合を答えに書く"""
    board = _table()[2]
    shoot = lambda seed, scratch=False: Picture(np.float32(on_a_table(seed, scratch)), name=str(seed))              # noqa: E731
    goods = [shoot(s) for s in range(6)]
    book = build(goods, thing=True)
    seen = ~book.missing
    assert seen[board].all() and .24 < seen.mean() < .6 and any("物の外" in n for n in book.notes)
    got = compare(book, shoot(50, True))
    assert any(abs(c["at"][0] - 110) < 12 and abs(c["at"][1] - 72) < 5 for c in got["changes"]) and got["seen"] < .6
    out = lambda g: sum(not board[int(c["at"][1]), int(c["at"][0])] for c in g["changes"])              # noqa: E731
    assert out(got) <= 1 < out(compare(build(goods), shoot(50, True)))
