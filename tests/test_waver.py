"""縁のゆれ・2 値の絵・振り切れ（本物の基板写真で見つかった事）"""
import cv2
import numpy as np
import pytest

from zreso.compare import Rules, compare
from zreso.read import Picture


def P(v):
    return Picture(stored=v, limits=(0, np.iinfo(v.dtype).max))


def board(seed=0, n=512, wave=0., grow=None, spot=None, cut=None, lo=0, hi=255):
    """くっきりした帯と四角。wave：縁を場所ごとに ±wave px ゆらす。grow：その番号の四角だけ 2 px 太らせる"""
    r = np.random.default_rng(100)
    shapes = [(int(x), int(y), int(w), int(h)) for x, y, w, h in zip(r.integers(10, n - 90, 26), r.integers(10, n - 90, 26), r.integers(18, 80, 26), r.integers(18, 80, 26))]
    big = np.zeros((n * 4, n * 4), np.uint8)
    for k, (x, y, w, h) in enumerate(shapes):
        g = 2 if k == grow else 0
        big[(y - g) * 4:(y + h + g) * 4, (x - g) * 4:(x + w + g) * 4] = 1
    if wave:
        q = np.random.default_rng(seed)
        way = [cv2.GaussianBlur(q.normal(0, 1, (n * 4,) * 2).astype(np.float32), (0, 0), 24) for _ in range(2)]
        yy, xx = np.mgrid[:n * 4, :n * 4].astype(np.float32)
        big = cv2.remap(big, xx + 4 * wave * way[0] / way[0].std(), yy + 4 * wave * way[1] / way[1].std(), cv2.INTER_NEAREST)
    v = big[2::4, 2::4].astype(bool)
    if spot:
        v = v ^ (cv2.circle(np.zeros((n, n), np.uint8), spot, 5, 1, -1) > 0)
    if cut:
        x, y = cut
        v[y - 4:y + 5, x - 30:x + 31] = False
    return np.where(v, hi, lo).astype(np.uint8)


def near(got, x, y, r=8):
    return [c for c in got["changes"] if c["box"][0] - r <= x <= c["box"][0] + c["box"][2] + r and c["box"][1] - r <= y <= c["box"][1] + c["box"][3] + r]


def test_white_to_black_is_the_biggest_change():
    a = board()
    b = board(spot=(250, 250))
    got = compare(P(a), P(b))
    assert got["verdict"] == "違う所がある" and len(got["changes"]) == 1 and near(got, 250, 250)
    assert any("2 値" in n for n in got["notes"])


def test_burnt_out_part_that_turned_black_is_not_hidden():
    r = np.random.default_rng(0)
    base = np.full((300, 300), 120.) + 40 * (np.indices((300, 300)).sum(0) // 40 % 2)
    a, b = (np.clip(base + r.normal(0, 3, base.shape), 1, 254).astype(np.uint8) for _ in range(2))
    for v in (a, b):
        v[60:160, 60:160] = 255                              # 二枚とも白く飛んだ所
    b[100:112, 100:112] = 0                                  # その中が真っ黒になった
    got = compare(P(a), P(b))
    assert near(got, 105, 105) and not [c for c in got["changes"] if c not in near(got, 105, 105)]
    assert .08 < got["clipped"] < .12                         # 二枚とも白いままの所は、今も「分からない」


def test_same_two_tone_picture_has_the_same_light():
    a = np.zeros((300, 300), np.uint8)
    a[40:90, 40:200] = 255                                   # 白は少しだけ。背景だけに合わせて「倍 0」を選んではいけない
    b = a.copy()
    b[200:210, 200:210] = 255
    got = compare(P(a), P(b))
    assert abs(got["light"][0]["times"] - 1) < .01 and len(got["changes"]) == 1


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lo, hi", [(0, 255), (40, 200)])
def test_edges_that_shake_everywhere_are_told_not_counted(seed, lo, hi):
    a, b = board(wave=0., lo=lo, hi=hi), board(seed, wave=.8, spot=(250, 250), lo=lo, hi=hi)
    got = compare(P(a), P(b), Rules(bend=False))
    assert got["waver"]["share"] > .3 and got["waver"]["places"] > 5
    assert near(got, 250, 250) and len(got["changes"]) <= 3
    assert any("ゆれている" in n for n in got["notes"]) and got["_"]["usual"].sum() > 50      # 消さずに、灰色で見せる


def test_one_thing_that_grew_is_still_a_change():
    a, b = board(), board(grow=3)
    got = compare(P(a), P(b))
    assert not got.get("waver") and got["changes"]


def test_broken_line_is_seen_among_shaking_edges():
    a, b = board(), board(5, wave=.8)
    for v in (a, b):
        v[300:306, 20:490] = 255                              # 幅 6 px の線
        v[290:300, 20:490] = v[306:316, 20:490] = 0
    b[300:306, 240:252] = 0                                   # 12 px 切れた
    got = compare(P(a), P(b), Rules(bend=False))
    assert near(got, 246, 303)


def test_white_paper_in_flat_art_is_compared():
    from zreso.cli import rules
    a = np.full((300, 300, 3), 255, np.uint8)
    a[80:200, 60:140] = (200, 60, 90)
    a[100:180, 180:260] = (40, 90, 160)
    b = a.copy()
    b[20:30, 20:30] = (30, 30, 30)
    got = compare(Picture(stored=a, limits=(0, 255), colours="色"), Picture(stored=b, limits=(0, 255), colours="色"), rules("cel"))
    assert len(got["changes"]) == 1 and near(got, 25, 25) and not got.get("clipped")


@pytest.mark.parametrize("seed", [1, 2])
def test_weak_spot_beside_a_strong_edge_is_not_taken_for_shaking(seed):
    """強い縁のそばの弱い点の値は、縁の暗い側と明るい側の間に入る。「説明できる」だけで外してはいけない"""
    r = np.random.default_rng(seed)
    a, b = (board(s, wave=w, lo=40, hi=200).astype(float) for s, w in ((0, 0.), (seed, .8)))
    for v in (a, b):
        v[230:270, 100:400], v[248:252, 100:400] = 40, 200     # 縁がゆれていない、幅 4 px の帯。どの画素も、縁から 2 px 以内
    b[248:252, 200:212] -= 22                                 # 帯の上の、弱い点（雑音の 10 倍。段差の 14 %）
    a, b = (np.clip(v + r.normal(0, 1.5, v.shape), 0, 255).round().astype(np.uint8) for v in (a, b))
    got = compare(P(a), P(b), Rules(bend=False))
    assert got["waver"] and near(got, 206, 250, 2)


@pytest.mark.parametrize("paper, ink", [(255, 0), (230, 40), (30, 220)])
def test_light_is_right_when_the_ground_is_silent_and_wide(paper, ink):
    """地が絵の 9 割で雑音が無く、線の値だけが圧縮で少しゆれている絵（本物の基板で、線の全部を「消えた」と言った）"""
    r, pics = np.random.default_rng(0), []
    for k in range(2):
        v = np.full((400, 400), paper, float)
        for x in range(40, 400, 80):
            v[:, x:x + 7] = np.abs(ink - np.abs(r.normal(0, 3, (400, 7)))) if ink > 100 else ink + np.abs(r.normal(0, 3, (400, 7)))
        pics.append(v.round().astype(np.uint8))
    pics[1][200:212, 120:127] = paper                         # 一本の線が 12 px 切れた
    got = compare(P(pics[0]), P(pics[1]))
    assert abs(got["light"][0]["times"] - 1) < .05, got["light"]
    assert near(got, 123, 206) and max(c["px"] for c in got["changes"]) < 200
    assert paper != 255 or len(got["changes"]) == 1
