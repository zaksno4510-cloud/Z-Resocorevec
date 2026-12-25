"""言葉で言う：元の位置からずれている／元の絵に無い筋が入っている／あった筋が無い"""
import numpy as np
import cv2

from zreso import trait as T
from zreso.compare import Rules, compare
from zreso.read import Picture


def _wall(plate=0., crack=False, joint=True):
    v = np.full((160, 200), 150, np.float32)
    if joint:
        v[:, 40:43] = 95
    v[60:100, 90:150] = 200
    if plate:
        v = cv2.warpAffine(v, np.float32([[1, 0, plate], [0, 1, 0]]), (200, 160), borderMode=cv2.BORDER_REPLICATE)
    if crack:
        cv2.polylines(v, [np.int32([(60, 120), (85, 128), (110, 124), (140, 140)])], False, 90, 2)
    return cv2.GaussianBlur(v, (0, 0), .7)


def _said(a, b):
    n, lab = cv2.connectedComponents(np.uint8(np.abs(b - a) > 15), connectivity=8)
    out = []
    for k in range(1, n):
        m = lab == k
        got = T.of(m, a, b, np.median((b - a)[m], keepdims=True))
        out.append(got and got["what"])
    return out


def test_a_new_line_is_a_streak():
    assert _said(_wall(), _wall(crack=True)) == ["streak"]


def test_a_moved_plate_is_a_shift_not_a_streak():
    a, b = _wall(joint=False), _wall(joint=False, plate=2.)
    assert _said(a, b) == ["shift", "shift"]


def test_a_line_that_went_away():
    assert _said(_wall(), _wall(joint=False)) == ["line_gone"]


def test_a_round_spot_is_none_of_them():
    b = _wall()
    cv2.circle(b, (170, 30), 8, 60, -1)
    assert _said(_wall(), b) == [None]


def test_roughness_is_not_a_border():
    """ざらついた地の上の弱い細長い差：境目が無いのに「ずれた」とは言わない"""
    r = np.random.default_rng(4)
    a = np.float32(150 + r.normal(0, 6, (120, 160)))
    b = np.float32(150 + r.normal(0, 6, (120, 160)))
    b[40:80, 70:75] += 8
    m = np.zeros(a.shape, bool)
    m[40:80, 70:75] = True
    got = T.of(m, a, b, np.float32([8]))
    assert got is None or got["what"] != "shift"


def test_length_and_width():
    y, x = np.mgrid[:60, :120].astype(float)
    way = np.float64([90, 20]) / np.hypot(90, 20)
    along, off = (x - 10) * way[0] + (y - 20) * way[1], np.abs((x - 10) * way[1] - (y - 20) * way[0])
    far, wide = T.slim((off <= 1.5) & (along >= 0) & (along <= 92))              # 長さ 92、幅 3 の、斜めの線
    assert abs(far - 92) < 5 and abs(wide - 3) < .3


def test_the_words_reach_the_answer_and_the_screen_order():
    """二枚の比較の答えに載る。ずれは「位置・形状の変化」、筋は「明確な変化」に並ぶ"""
    from zreso import report as R
    r = np.random.default_rng(3)
    see = lambda v: Picture(np.float32(v + r.normal(0, 2, v.shape)))                                      # noqa: E731
    got = compare(see(_wall()), see(_wall(crack=True)), Rules())
    assert [c["trait"]["what"] for c in got["changes"]] == ["streak"] and R.sorts(got)["clear"] == [1]
    assert R.heading(got["changes"][0], short=True) == "新しい筋"
    v, plate = _wall(), np.s_[56:104, 86:156]
    v[plate] = _wall(plate=2.)[plate]                         # 板だけがずれた。壁と目地は動いていない
    got = compare(see(_wall()), see(v), Rules())
    assert got["changes"] and {c["trait"]["what"] for c in got["changes"]} == {"shift"} and len(R.sorts(got)["place"]) == len(got["changes"])


def _one_plate(move):
    r = np.random.default_rng(int(move * 10))
    see = lambda v: Picture(np.float32(v + r.normal(0, 2, v.shape)))                                      # noqa: E731
    v, plate = _wall(), np.s_[56:104, 86:156]
    v[plate] = _wall(plate=move)[plate]
    return compare(see(_wall()), see(v), Rules())["changes"]


def test_a_small_shift_of_one_plate_is_not_smoothed_away():
    """なだらかなずれを直す段が、板だけのずれまで直して「違いは無い」と言わない。動いた量も言う"""
    for move in (1., 1.5):
        got = [c for c in _one_plate(move) if (c.get("trait") or {}).get("what") == "shift"]
        assert len(got) == 1 and abs(got[0]["move"][0] - move) < .15 and abs(got[0]["move"][1]) < .15


def test_a_gone_part_with_letters_is_not_a_gone_line():
    """文字の所だけが抜けた、広い板。穴の縁まで長さに足して「筋」と言わない"""
    m = np.zeros((160, 200), np.uint8)
    m[30:120, 60:124] = 1
    cv2.putText(m, "R4", (70, 84), cv2.FONT_HERSHEY_SIMPLEX, 1., 0, 3)
    far, wide = T.slim(m > 0)
    assert far < T.SLIM * wide
    ring = np.zeros((160, 200), np.uint8)
    cv2.circle(ring, (100, 80), 50, 1, 3)                     # 輪になったひびは、筋のまま
    far, wide = T.slim(ring > 0)
    assert far > 100 and far > T.SLIM * wide
