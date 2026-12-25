"""読み違え：ほかの原因で出た差を、自分の受け持ちの原因だと読まない（ぼけ ← 照明のむら、ずれ ← ぼけ、ずれ ← 切り落とした濃さ、なだらかなずれ ← 強い変化）"""
import cv2
import numpy as np
import pytest
from scipy import ndimage

from zreso import align as AL, focus as FO
from zreso.compare import Rules, compare
from zreso.normal import build, load, save
from zreso.read import Picture

HIGH, WIDE = 300, 380


def board(seed, blur=.8):
    """部品の並んだ板。両側の濃さの違う縁と、細い線がある"""
    r = np.random.default_rng(seed)
    v = np.full((HIGH + 80, WIDE + 80), 110, np.uint8)
    for k in range(70):
        x, y, a, b, tone = *(int(q) for q in r.uniform(0, (WIDE + 80, HIGH + 80))), int(r.uniform(6, 34)), int(r.uniform(4, 16)), float(r.uniform(30, 225))
        if k % 3:
            cv2.rectangle(v, (x, y), (x + a, y + b), tone, -1)
        else:
            cv2.line(v, (x, y), (x + 3 * a, y + int(r.integers(-20, 20))), tone, int(r.integers(1, 3)), cv2.LINE_AA)
    return cv2.GaussianBlur(np.float32(v), (0, 0), blur)


def moved(v, shift=(0., 0.)):
    M = np.float64([[1, 0, 40 - shift[0]], [0, 1, 40 - shift[1]]])
    return cv2.warpAffine(v, M, (WIDE, HIGH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)


def uneven(seed, much):
    r = np.random.default_rng(seed)
    q = cv2.GaussianBlur(np.pad(np.float32(r.normal(0, 1, (HIGH, WIDE))), 200, mode="reflect"), (0, 0), 60)[200:-200, 200:-200]
    return 1 + much * q / np.abs(q).max()


def noisy(v, seed, sigma=2.):
    return np.float32(v + np.random.default_rng(1000 + seed).normal(0, sigma, v.shape))


@pytest.mark.parametrize("seed", range(4))
def test_uneven_light_is_not_read_as_blur(seed):
    """照明が場所で 1 割違うだけ。細かさは同じなので、ぼかさない"""
    v = moved(board(seed))
    assert FO.differ(noisy(v, seed, .6), noisy(v * uneven(seed, .1), seed + 50), np.ones(v.shape, bool)) == (0., 0.)


@pytest.mark.parametrize("seed, blur, side", ((1, .8, 0), (2, .8, 1), (3, 1.4, 0), (4, 1.4, 1)))
def test_blur_is_read_under_uneven_light(seed, blur, side):
    """本当に細かさが違えば、照明のむらがあっても、量と、どちらの絵かを当てる"""
    v = moved(board(seed))
    soft = cv2.GaussianBlur(v, (0, 0), blur)
    A, b = (v, soft) if side == 0 else (soft, v)
    got = FO.differ(noisy(A, seed), noisy(b * uneven(seed, .08), seed + 50), np.ones(v.shape, bool))
    assert got[1 - side] == 0 and abs(got[side] - blur) < .2 * blur, got


@pytest.mark.parametrize("seed", range(3))
def test_blur_is_not_read_as_a_shift(seed):
    """前の絵だけが少しぼけている。両側の色の違う線は、ぼけると動いて見えるが、なだらかなずれは作らない"""
    v, by = board(10 + seed, .5), (1.4, -.7)
    got = compare(Picture(np.uint8(np.clip(np.rint(noisy(cv2.GaussianBlur(moved(v), (0, 0), .8), seed)), 0, 255))),
                  Picture(np.uint8(np.clip(np.rint(noisy(moved(v, by), seed + 50)), 0, 255))))
    x, y = AL.where(got["_"]["laid"], HIGH, WIDE)
    q, p = np.meshgrid(np.arange(WIDE), np.arange(HIGH))
    miss = np.hypot(x - (q - by[0]), y - (p - by[1]))[20:-20, 20:-20]
    assert "bend_px" not in got["place"] and miss.max() < .05, miss.max()
    assert not got["changes"] and got["focus"]["now_px"] > .5


def test_deep_marks_are_a_clue_for_the_place():
    """ざらついた弱い模様の面では、わずかな深いくぼみが、いちばんの手がかり。極端な濃さとして切り落とさない"""
    miss = []
    for seed in range(4):
        r, by = np.random.default_rng(seed), (.37, -.61)
        v = 120 + 14 * cv2.GaussianBlur(np.float32(r.normal(0, 1, (HIGH + 80, WIDE + 80))), (0, 0), 1.5)
        for x, y in r.uniform(0, (WIDE + 80, HIGH + 80), (60, 2)):
            cv2.circle(v, (int(x), int(y)), 2, 25., -1)
        v = cv2.GaussianBlur(v, (0, 0), .8)
        a, b = (Picture(np.uint8(np.clip(np.rint(noisy(q, seed + k, 5.)), 0, 255))) for k, q in ((0, moved(v)), (50, moved(v, by))))
        laid = AL.align(*(np.float32(p.stored)[..., None] for p in (a, b)), *(np.zeros((HIGH, WIDE), bool),) * 2)
        x, y = AL.where(laid, HIGH, WIDE)
        q, p = np.meshgrid(np.arange(WIDE), np.arange(HIGH))
        miss.append(float(np.median(np.hypot(x - (q - by[0]), y - (p - by[1])))))
    assert np.mean(miss) < .035, miss


def test_goods_know_their_usual_sharpness(tmp_path):
    """良品の平均と一枚ずつの絵の、いつもの細かさの違いは、台帳が覚える。本当にぼけた絵だけを、ぼけていると言う"""
    r, v = np.random.default_rng(5), board(20, .6)

    def shot(k, blur=0.):
        q = moved(v, r.normal(0, 2, 2))
        return Picture(np.uint8(np.clip(np.rint(noisy(cv2.GaussianBlur(q, (0, 0), blur) if blur else q, k)), 0, 255)))

    goods = build([shot(k) for k in range(7)])
    save(goods, tmp_path / "良品.npz")
    assert load(tmp_path / "良品.npz").sharp == goods.sharp and abs(goods.sharp) < .3
    same, soft = compare(goods, shot(100)), compare(goods, shot(101, 1.1))
    assert "focus" not in same and abs(soft["focus"]["was_px"] - 1.1) < .15 and not same["changes"] and not soft["changes"]


def test_a_clipped_edge_is_not_read_as_blur():
    """白く飛んだ所の縁は、露出が違うと、頭の切れる高さが変わる。ぼけと読まない"""
    v = np.full((HIGH, WIDE), .5, np.float32)
    for x, y, a in ((60, 60, 40), (190, 80, 60), (300, 190, 50), (110, 210, 50)):
        cv2.circle(v, (x, y), a // 2, 1.6, -1)
    v[140:150], v[:, 240:252] = .38, .42
    v = cv2.GaussianBlur(v, (0, 0), 1.2)
    a, b = (Picture(np.uint16(np.clip(np.rint(noisy(q * g * 40000, k, 60.)), 0, 65535)), limits=(0, 65535)) for k, g, q in ((1, 1., v), (2, 1.18, np.roll(v, (1, 2), (0, 1)))))
    got = compare(a, b)
    assert "focus" not in got and not got["changes"], got.get("focus")


@pytest.mark.parametrize("seed", (4, 5, 9))
def test_a_strong_change_is_not_read_as_a_bend(seed):
    """強い変化が、物の縁の片側に乗った時。そこだけ「なだらかにずれた」と読んで半分だけ直すと、残りの半分と、直し過ぎたまわりが、余計な知らせになる"""
    r = np.random.default_rng(seed)
    H, W, noise = 240, 320, .2
    y, x = np.mgrid[:H, :W].astype(np.float32)
    v = 60 + 12 * np.exp(-((x - W * .6) ** 2 + (y - H * .4) ** 2) / 2 / 90 ** 2)
    for _ in range(5):
        a, b, p, q = int(r.integers(20, W - 70)), int(r.integers(20, H - 70)), int(r.integers(24, 50)), int(r.integers(24, 50))
        v[b:b + q, a:a + p] -= float(r.uniform(25, 45))
    v = cv2.GaussianBlur(v, (0, 0), 1.1)
    at = a + p / 2, b + 1.
    now = v - 38 * noise * np.float32((x - at[0]) ** 2 + (y - at[1]) ** 2 <= 8 ** 2)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), float(r.uniform(-.6, .6)), 1.)
    M[:, 2] += r.uniform(-4, 4, 2)
    # cv2 の 3 次補間は、読む場所が最大 .048 px ずれる。素材にそのずれが入ると、本当に曲がった絵になるので、ずれの無い読み方で作る
    back = cv2.invertAffineTransform(M)
    was = ndimage.map_coordinates(v.astype(float), [back[1, 0] * x + back[1, 1] * y + back[1, 2], back[0, 0] * x + back[0, 1] * y + back[0, 2]], order=5, mode="nearest")
    got = compare(*(Picture(np.float32(q + r.normal(0, noise, q.shape))) for q in (was, now)))
    assert not got["place"].get("bend_px")
    assert len(got["changes"]) == 1 and np.hypot(got["changes"][0]["at"][0] - at[0], got["changes"][0]["at"][1] - at[1]) < 2


def test_an_upside_down_board_is_still_compared():
    """逆さに置いた基板：光った所が二枚で違っても、逆さのまま合わせて、傷を言う（本物の基板で「比べられない」になった）"""
    r = np.random.default_rng(5)
    v = np.full((260, 340), 70., np.float32)
    for _ in range(40):
        x, y, w, h = r.integers(20, 290), r.integers(20, 220), r.integers(8, 36), r.integers(8, 30)
        v[y:y + h, x:x + w] = r.uniform(40, 170)
    now = v.copy()
    for k in range(12):                                      # 光る所は、撮るたびに違う
        cv2.circle(v if k % 2 else now, (int(r.integers(30, 310)), int(r.integers(30, 230))), 4, 250, -1)
    cv2.circle(now, (170, 130), 7, 235, -1)
    M = cv2.getRotationMatrix2D((169.5, 129.5), 178, 1.)
    turned = cv2.warpAffine(cv2.GaussianBlur(now, (0, 0), .8), M, (340, 260), borderValue=70)
    was = cv2.GaussianBlur(v, (0, 0), .8)
    got = compare(*(Picture(np.uint8(np.clip(np.rint(q + r.normal(0, 2, q.shape)), 0, 255))) for q in (was, turned)))
    x, y = M @ (170, 130, 1)
    assert got["place"]["how"] == "重ねた" and abs(abs(got["place"]["turn"]) - 178) < .5
    assert any(np.hypot(c["at"][0] - x, c["at"][1] - y) < 6 for c in got["changes"])
