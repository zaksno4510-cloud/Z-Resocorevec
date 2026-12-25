"""珍しさ：良品から引いた線。見方：どの見方で違うと言えたか、撮り方だけでどこまで説明できるか"""
import cv2
import numpy as np
import pytest

from zreso import cause as CA, rarity as RA
from zreso.compare import compare
from zreso.normal import build
from zreso.read import Picture

HIGH, WIDE = 170, 220
MARKS = ((50, 60, .9, 1.), (170, 130, 1.2, 1.35))            # 肌のざらつきより細かい点（右, 下, 広がり px, 深さの割合）


DEEP = 13.


def part(seed, marks=(), deep=0.):
    """同じ設計の板。肌のざらつき（粒 1.5 px）は、一枚ずつ違う"""
    r = np.random.default_rng(seed)
    v = np.full((HIGH, WIDE), 100, np.float32)
    v[84:98], v[:, 100:112] = 130, 75
    cv2.circle(v, (170, 40), 20, 150, -1)
    v = cv2.GaussianBlur(v, (0, 0), 1.)
    skin = cv2.GaussianBlur(np.float32(r.normal(0, 1, v.shape)), (0, 0), 1.5)
    v += 3 * skin / skin.std() + r.normal(0, 1, v.shape)
    y, x = np.mgrid[:HIGH, :WIDE]
    for a, b, s, q in marks:
        v -= deep * q * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 2 / s ** 2)
    return np.float32(v)


@pytest.fixture(scope="module")
def goods():
    return [part(k) for k in range(8)]


def _parts(goods, now):
    G, use = np.stack(goods)[..., None], np.ones((HIGH, WIDE), bool)
    mean, n = G.mean(0), len(goods)
    return now[..., None] - mean, np.full_like(mean, 3.), (G - mean) * n / (n - 1), mean, use


def test_the_told_rate_is_honest(goods):
    """「良品 1 枚に何回出る」と言った珍しさは、本当にそのくらい"""
    tops = [[q["rate"] for q in RA.find(*_parts(goods, part(100 + k)), .05, 1.)] for k in range(20)]
    assert sum(r <= .05 for t in tops for r in t) <= 3 and 4 <= sum(map(len, tops)) <= 30


def test_a_small_mark_in_rough_skin_is_found(goods):
    """肌のざらつき（ばらつき 3）に埋もれた、小さい点。ざらつきの粗さを打ち消せば、確かに言える"""
    hit = np.zeros(len(MARKS), int)
    for k in range(6):
        got = RA.find(*_parts(goods, part(200 + k, MARKS, DEEP)), .05, 1.)
        for j, (a, b, s, _) in enumerate(MARKS):
            near = [q for q in got if np.hypot(q["at"][1] - a, q["at"][0] - b) < 6 and q["times"] >= 1]
            hit[j] += bool(near)
            assert all(q["where"][q["at"]] and q["where"].sum() < 40 * s * s for q in near)
    assert hit.min() >= 5, hit


def test_few_goods_say_nothing(goods):
    assert RA.find(*_parts(goods[:3], part(300, MARKS, 9.)), .05, 1.) == []


def test_compare_tells_the_rarity_and_the_views(goods):
    """台帳と比べた答えに、珍しさと、見方ごとの答えが付く。傷の無い絵には、確かな所が無い"""
    as_picture = lambda v: Picture(np.uint8(np.clip(np.rint(v), 0, 255)))                          # noqa: E731
    book = build([as_picture(v) for v in goods[:6]])
    got, none = compare(book, as_picture(part(400, MARKS, 2 * DEEP))), compare(book, as_picture(part(401)))
    for a, b, *_ in MARKS:
        c = min(got["changes"], key=lambda c: np.hypot(c["at"][0] - a, c["at"][1] - b))
        assert np.hypot(c["at"][0] - a, c["at"][1] - b) < 5 and c["rarity"] < .05 and c["views"]["rarity"] and c["trust"] == "red" and set(c["cause"]) == {"light", "move", "blur", "all"}
    assert not none["changes"] and all(c["trust"] == "yellow" for c in none["maybe"])


def test_causes_know_what_a_change_looks_like():
    """縁が動いただけ・そこだけ明るいだけの違いは、そう言う。新しい点は、どれでも説明できない"""
    v = np.zeros((120, 160), np.float32)
    v[:, 80:] = 60
    v = cv2.GaussianBlur(v, (0, 0), 1.2)
    slip, spot = v.copy(), v.copy()
    slip[40:70] = cv2.warpAffine(v, np.float32([[1, 0, .4], [0, 1, 0]]), (160, 120), borderMode=cv2.BORDER_REPLICATE)[40:70]
    spot += 20 * np.exp(-((np.arange(160) - 40) ** 2 + (np.arange(120)[:, None] - 60) ** 2) / 8)
    use, sig = np.ones(v.shape, bool), np.ones((*v.shape, 1), np.float32)
    ask = lambda now: CA.Causes((now - v)[..., None], sig, v[..., None], use).of(np.abs(now - v) > 2)                     # noqa: E731
    a, b = ask(slip), ask(spot)
    assert a["move"] > .9 and a["light"] < .5 and b["all"] < .5


def test_colours_say_how_the_views_agree():
    assert CA.trust({"noise": True, "goods": True, "rarity": None}, True) == "red"
    assert CA.trust({"noise": True, "taking": False}, True) == "purple"
    assert CA.trust({"noise": False, "goods": True, "rarity": True}, True) == "purple"
    assert CA.trust({"noise": True}, False) == "yellow"


def test_a_hidden_place_does_not_stop_the_answer():
    """候補の場所が、ほかの違いの下に丸ごと隠れても、落ちずに答える（基板の絵で、実際に落ちた）"""
    z = np.zeros((20, 30, 1), np.float32)
    got = CA.Causes(z, z + 1, z, np.ones((20, 30), bool))
    assert got.of(np.zeros((20, 30), bool)) == {}


def test_a_strong_mark_makes_no_ripples():
    """置くたびに少しずれる模様では、ばらつきを打ち消す窓が、強い傷のまわりに波紋を作る。それを別の違いと数えない。離れた所の小さい点は残る"""
    y, x = np.mgrid[:HIGH, :WIDE]
    base = cv2.GaussianBlur(np.float32(np.random.default_rng(1).normal(0, 1, (HIGH, WIDE))), (0, 0), 4.)

    def shot(seed):
        r = np.random.default_rng(seed)
        M = np.float32([[1, 0, r.normal(0, .15)], [0, 1, r.normal(0, .15)]])
        return cv2.warpAffine(60 * base / base.std(), M, (WIDE, HIGH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) + np.float32(r.normal(0, .3, base.shape))
    known, spot = np.hypot(x - 60, y - 120) < 10, lambda q: np.hypot(q["at"][1] - 180, q["at"][0] - 40)
    now = shot(50) - 120 * known - 4.4 * np.float32(np.hypot(x - 180, y - 40) < 2)
    loud = lambda k: [q for q in RA.find(*_parts([shot(s) for s in range(8)], now), .05, 1., known=k) if q["times"] >= 1]       # noqa: E731
    far = lambda many: sum(np.hypot(q["at"][1] - 60, q["at"][0] - 120) > 18 and spot(q) > 8 for q in many)                      # noqa: E731
    before, after = loud(None), loud(known)
    assert far(before) >= 4 and far(after) == 0, (far(before), far(after))
    assert any(known[q["at"]] for q in after) and any(spot(q) < 5 for q in after)
