import cv2
import numpy as np
import pytest

from make import balls
from zreso.base import CompareError
from zreso.cli import rules
from zreso.compare import Rules, compare
from zreso.light import match
from zreso.read import Picture

RNG = np.random.default_rng


def noisy(v, sd=6, seed=1):
    return np.clip(np.rint(v + RNG(seed).normal(0, sd, v.shape)), 0, 65535).astype(np.uint16)


def scene():
    y, x = np.mgrid[:300, :360].astype(float)
    return balls((300, 360), [((80, 90), 40, 1500), ((200, 250), 55, 700), ((90, 260), 25, 1900)], 1000) + 120 * np.sin(x / 40) * np.cos(y / 50)


def P(a, **k):
    a = np.asarray(a)
    limits = (int(np.iinfo(a.dtype).min), int(np.iinfo(a.dtype).max)) if a.dtype.kind in "iu" else None
    return Picture(a, limits=limits, colours="灰" if a.ndim == 2 else {3: "色", 4: "色と透け"}[a.shape[2]], **k)


def test_same():
    a = noisy(scene())
    assert compare(P(a), P(a.copy()))["verdict"] == "同じ"


def test_only_noise_differs():
    for seed in range(5):
        got = compare(P(noisy(scene(), seed=10 + seed)), P(noisy(scene(), seed=20 + seed)))
        assert got["verdict"] == "違いは見つからない" and got["limit"]


def test_weak_and_small():
    v = scene()
    v[150:156, 100:106] += 22                                # 雑音 6 の、3.7 倍
    got = compare(P(noisy(scene())), P(noisy(v, seed=2)))
    assert [c["kind"] for c in got["changes"]] == ["増えた"]
    c = got["changes"][0]
    assert np.allclose(c["at"], (102.5, 152.5), atol=1.5) and 16 < c["difference"] < 28


@pytest.mark.parametrize("scale", (.01, 1, 40))
def test_unit_does_not_matter(scale):
    """値の単位を変えても、見つかる所は同じ"""
    v = scene()
    v[150:158, 100:108] += 30
    a, b = (scene() + RNG(1).normal(0, 6, v.shape)) * scale, (v + RNG(2).normal(0, 6, v.shape)) * scale
    got = compare(P(a.astype(np.float32)), P(b.astype(np.float32)))
    assert len(got["changes"]) == 1 and abs(got["changes"][0]["difference"] / scale - 30) < 5


def test_gone_and_moved():
    A, B = scene(), scene()
    A[30:40, 150:165] += 300
    A[150:160, 60:75] += 200
    B[150:160, 90:105] += 200
    got = compare(P(noisy(A)), P(noisy(B, seed=2)))
    kinds = sorted(c["kind"] for c in got["changes"])
    assert kinds == sorted(["消えた", "動いた（元の所）", "動いた（来た所）"])
    assert np.allclose(next(c for c in got["changes"] if "to" in c)["move"], (30, 0), atol=1)


def test_shift_turn_light_together():
    v = scene()
    v[150:158, 100:108] += 60
    M = cv2.getRotationMatrix2D((180, 150), 1.2, 1.01)
    M[:, 2] += (4.3, -6.7)
    b = cv2.warpAffine(v, M, (360, 300), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) * .8 + 150
    got = compare(P(noisy(scene())), P(noisy(b, seed=2)))
    want = M @ (103.5, 153.5, 1)
    assert got["place"]["how"] == "重ねた" and abs(got["light"][0]["times"] - .8) < .02
    assert len(got["changes"]) == 1 and np.allclose(got["changes"][0]["at"], want, atol=1.5)


def test_whole_light_is_told_not_hidden():
    got = compare(P(noisy(scene())), P(noisy(scene() + 300, seed=2)))
    assert not got["changes"] and abs(got["light"][0]["plus"] - 300) < 5                      # 合わせたが、必ず書く
    kept = compare(P(noisy(scene())), P(noisy(scene() + 300, seed=2)), rules("values"))
    assert kept["verdict"] != "違いは見つからない"


def test_turned_upside_down():
    v = np.rot90(scene(), 2).copy()
    v[50:58, 100:108] += 80
    got = compare(P(noisy(scene())), P(noisy(v, seed=2)))
    assert got["verdict"] == "違う所がある" and len(got["changes"]) == 1 and any("回っていた" in n for n in got["notes"])


def test_other_things_cannot_be_compared():
    y, x = np.mgrid[:300, :360].astype(float)
    other = 1000 + 500 * np.sin(x / 9) + 400 * np.cos((x + y) / 17)
    got = compare(P(noisy(scene())), P(noisy(other, seed=2)))
    assert got["verdict"] == "比べられない" and got["why"] and not got["changes"]


def test_what_was_not_seen_is_told():
    a, b = noisy(scene()), scene()
    b[150:158, 100:108] += 200
    b = noisy(b, seed=2)
    leave = np.zeros(b.shape, bool)
    leave[130:180, 80:130] = True
    got = compare(P(a), P(b), leave=leave)
    assert not got["changes"] and got["seen"] < .98
    a[:60, :60], b[:60, :60] = 65535, 65535                  # 両方振り切れ
    assert compare(P(a), P(b), leave=leave)["clipped"] > .02
    f = b.astype(np.float32)
    f[130:180, 80:130] = np.nan
    miss = np.isnan(f)
    assert compare(P(a), P(f, missing=miss))["seen"] < .98


def test_kinds_that_do_not_mix():
    a = noisy(scene())
    assert compare(P(a), P(np.dstack([a, a + 1, a])))["verdict"] == "比べられない"
    assert "単位" in compare(P(a, unit="HU"), P(a + 1, unit="℃"))["why"]


def test_colour_only_change():
    a = np.stack([scene() / 10] * 3, -1) + (0, 20, 40)
    b = a.copy()
    b[150:160, 100:110] += (12, -12, 0)                      # 明るさはほとんど同じ、色だけ違う
    r = [np.clip(np.rint(v + RNG(s).normal(0, 2, v.shape)), 0, 255).astype(np.uint8) for s, v in ((1, a), (2, b))]
    got = compare(P(r[0]), P(r[1]))
    assert len(got["changes"]) == 1 and got["changes"][0]["difference"][0] > 6 > -6 > got["changes"][0]["difference"][1]


def test_cel_counts_like_the_first_software():
    """元の twopics と同じ用途：差 40 から、小さ過ぎる所は数えない、同じ絵は同じ"""
    a = np.full((200, 300, 3), 240, np.uint8)
    a[40:140, 40:140] = (200, 60, 60)
    for d, n in ((38, 0), (45, 1)):
        b = a.copy()
        b[60:80, 200:230] -= np.uint8(d)
        assert len(compare(P(a), P(b), rules("cel"))["changes"]) == n, d
    b = a.copy()
    b[100, 200] = 0                                          # 1 画素の点
    assert not compare(P(a), P(b), rules("cel"))["changes"]


def test_hidden_colour_under_glass():
    a = np.zeros((100, 100, 4), np.uint8)
    a[20:80, 20:80] = (200, 100, 50, 255)
    b = a.copy()
    b[:20, :, :3] = 90                                       # 透けた所の下の色は、見えない
    assert not compare(P(a), P(b), Rules(least=5))["changes"]


def test_blank_pictures():
    z = np.full((100, 100), 7, np.uint8)
    b = z.copy()
    b[40:50, 40:50] = 90
    assert compare(P(z), P(z.copy()))["verdict"] == "同じ"
    got = compare(P(z), P(b))
    assert len(got["changes"]) == 1 and got["changes"][0]["box"] == [40, 40, 10, 10]
    one = np.full((5, 5), 7, np.uint8)
    with pytest.raises(CompareError, match="画像が小さ過ぎます"):
        compare(P(one), P(one + 1))


def test_bright_places_have_their_own_noise():
    """光の粒の数では、明るい所ほどざらつく。少ししかない明るい点を、違いと間違えない"""
    y, x = np.mgrid[:300, :360].astype(float)
    r = RNG(0)
    v = 60 + sum(r.uniform(500, 1500) * np.exp(-((x - r.uniform(0, 360)) ** 2 + (y - r.uniform(0, 300)) ** 2) / 2 / r.uniform(2, 5) ** 2) for _ in range(30))
    for s in range(6):
        assert not compare(P(RNG(2 * s).poisson(v).astype(np.uint16)), P(RNG(2 * s + 1).poisson(v).astype(np.uint16)))["changes"], s


def test_strong_change_does_not_hide_itself():
    """傷の明るさの所には、ほかに画素が無い。傷が自分の画素で「雑音の大きい段」を作って隠れない"""
    base = balls((300, 360), [((150, 180), 120, 1070), ((230, 180), 20, 1720)], 24)
    for value in (1200, 1300, 1400, 1500):
        v = balls((300, 360), [((150, 180), 120, 1070), ((230, 180), 20, 1720), ((120, 150), 9, value)], 24)
        got = compare(P(noisy(base, 12)), P(noisy(v, 12, 2)))
        hit = [c for c in got["changes"] if np.hypot(c["at"][0] - 150, c["at"][1] - 120) < 3]
        assert len(hit) == 1 and hit[0]["strength"] > 3 * got["threshold"], value
        # 雑音だけでも 1 枚に 0.05 回までは超える決まりなので、しきい値ぎりぎりの偶然は許す（100 枚で数えて 5 回）
        assert all(c["strength"] < 1.1 * got["threshold"] for c in got["changes"] if c not in hit), value


def test_weak_one_is_shown_as_maybe_and_coloured():
    from zreso.draw import colour_picture
    from zreso.report import say_changes
    v = scene()
    v[150:156, 100:106] += 10                                # 言い切れない弱さ
    v[40:50, 300:310] -= 200
    a, b = P(noisy(scene())), P(noisy(v, seed=2))
    got = compare(a, b, rules("watch"))
    assert len(got["changes"]) == 1 and any(abs(m["at"][0] - 102.5) < 4 and abs(m["at"][1] - 152.5) < 4 for m in got["maybe"])
    kind = colour_picture(got, b).astype(int)                # ふだんは種類の色：はっきりした変化は、増えても消えても赤
    assert kind[45, 305, 2] > kind[45, 305, 0]
    pic = colour_picture(got, b, by="group").astype(int)     # 変わり方の色
    assert pic[45, 305, 2] > pic[45, 305, 0] + 60 and "候補" in say_changes(got)               # 新しく出た所は赤（暗い物でも）
    up = compare(b, a, rules("general"))
    assert colour_picture(up, a, by="group").astype(int)[45, 305, 0] > colour_picture(up, a, by="group").astype(int)[45, 305, 2] + 60      # 逆の順なら、消えた所の青
    assert not compare(a, b, rules("cel"))["maybe"]


def test_threshold_is_what_it_says():
    """雑音だけの絵で、候補まで入れて 1 枚 5.05 個の約束が、だいたい守られる（36 枚で測ると 5.6 個）。8 枚の合計は 40 ± 6.4 なので、その 2.5 倍まで"""
    n = [len(g["changes"]) + len(g["maybe"]) for g in (compare(P(noisy(scene(), seed=100 + s)), P(noisy(scene(), seed=200 + s)), rules("watch")) for s in range(8))]
    assert 24 <= sum(n) <= 56, n


def test_said_strength_is_the_ratio():
    from zreso.report import say_changes
    v = scene()
    v[150:156, 100:106] += 22
    got = compare(P(noisy(scene())), P(noisy(v, seed=2)))
    assert f"{got['changes'][0]['strength'] / got['threshold']:.1f} 倍" in say_changes(got)


def kinds(A, B, sd=6):
    return sorted(c["kind"] for c in compare(P(noisy(A, sd)), P(noisy(B, sd, 2)))["changes"])


def test_names_of_changes():
    base = [((80, 90), 25, 1500), ((200, 250), 40, 700)]
    v = lambda more: balls((300, 360), more, 1000) + 100 * np.sin(np.mgrid[:300, :360][1] / 50)                     # noqa: E731
    a = v(base)
    assert kinds(a, v([((80, 90), 28, 1500), base[1]])) == ["形が変わった"]                    # 太った
    assert kinds(a, v([((80, 90), 25, 1650), base[1]])) == ["変わった"]                        # 同じ場所で濃くなった
    assert kinds(a, v([((80, 110), 25, 1500), base[1]])) == ["動いた（元の所）", "動いた（来た所）"]      # 重なったまま動いた
    assert kinds(a, v([base[0], base[1], ((60, 300), 9, 900)])) == ["増えた"]


def test_far_apart_is_gone_and_new_not_moved():
    """消えた物を、遠くに現れた似た物へ「動いた」とつながない"""
    A, B = [((200, 250), 40, 700), ((50, 50), 10, 1400)], [((200, 250), 40, 700), ((260, 330), 10, 1400)]
    assert kinds(balls((300, 360), A, 1000), balls((300, 360), B, 1000)) == ["増えた", "消えた"]


@pytest.mark.parametrize("texture", (False, True))
@pytest.mark.parametrize("gain", (.8, 1., 1.2))
def test_light_is_not_shrunk_by_noise(gain, texture):
    """雑音の多い絵でも、露出の違いを小さく見積もらない（前は、同じ露出の絵を 0.95 倍と言っていた）"""
    y, x = np.mgrid[:300, :360].astype(float)
    v = 130 + 22 * np.sin(x / 1.8) * np.sin(y / 1.5) if texture else 1000 + 300 * np.sin(x / 60) * np.cos(y / 50)
    n = [cv2.GaussianBlur(RNG(s).normal(0, 1, v.shape), (0, 0), 1.2) * (12 if texture else 250) for s in (1, 2)]
    got = compare(P((v + n[0]).astype(np.float32)), P((v * gain + n[1] * gain).astype(np.float32)))
    assert abs(got["light"][0]["times"] / gain - 1) < .025


def test_light_is_not_pulled_by_gone_and_new_things():
    """物の少ない絵で、消えた物と現れた物が、明るさ合わせを引っぱらない（前は 0.64 倍と言った）"""
    A, B = [((200, 250), 40, 700), ((50, 50), 10, 1400)], [((200, 250), 40, 700), ((260, 330), 10, 1400)]
    got = compare(P(noisy(balls((300, 360), A, 1000))), P(noisy(balls((300, 360), B, 1000), 6, 2)))
    assert abs(got["light"][0]["times"] - 1) < .02 and len(got["changes"]) == 2


def test_broken_thin_crack_is_one():
    v = scene()
    for a, b in ((100, 112), (117, 130), (135, 150)):
        v[150:152, a:b] -= 60
    assert len(compare(P(noisy(scene())), P(noisy(v, seed=2)))["changes"]) == 1


from zreso.report import say_changes as say  # noqa: E402


def many_things(seed=0, extra=()):
    r = RNG(seed)
    return [((y + r.uniform(-9, 9), x + r.uniform(-9, 9)), r.uniform(9, 20), r.uniform(700, 1400)) for y in range(40, 400, 64) for x in range(40, 400, 64) if (y, x) != (232, 232)] + list(extra)


def test_breathing_is_eased_but_not_hidden():
    """広い範囲がなだらかに動いただけなら、違いと数えない。直した事は、答えと図に残す。新しい物は見つける"""
    v = balls((400, 400), many_things(), 1000).astype(np.float32)
    w = balls((400, 400), many_things(0, [((232, 232), 6, 1080)]), 1000).astype(np.float32)
    y, x = np.mgrid[:400, :400].astype(np.float32)
    bump = 2.5 * np.exp(-((x - 260) ** 2 + (y - 240) ** 2) / 2 / 70 ** 2)
    breathe = lambda q: cv2.remap(q, x + bump, y - .5 * bump, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)     # noqa: E731
    a = P(noisy(v, 12))
    calm = compare(a, P(noisy(breathe(v), 12, 2)))
    assert not calm["changes"] and calm["place"]["bend_px"] > 1.5 and calm["eased"] and "なだらかなずれ" in say(calm)
    bare = compare(a, P(noisy(breathe(v), 12, 2)), Rules(bend=False, waver=False))["changes"]
    # 前は 15 か所のうち 9 か所が「差の無い 1 画素」だった。数でなく、本当に動いた縁を、その濃さで言っているかを見る
    assert len(bare) > 5 and min(c["px"] for c in bare) > 5 and sum(abs(c["difference"]) > 100 for c in bare) > 5
    rough = compare(a, P(noisy(breathe(v), 12, 2)), Rules(bend=False))                      # ずれを直さない時は「縁が全体でゆれている」と言い、動いた所を灰色で見せる
    assert rough["waver"]["places"] > 5 and rough["_"]["usual"].sum() > 100 and any("ゆれている" in n for n in rough["notes"])
    got = compare(a, P(noisy(breathe(w), 12, 2)))
    assert [c["kind"] for c in got["changes"]] == ["増えた"]


@pytest.mark.parametrize("grow,move", ((3, 0), (0, 3), (0, 5)))
def test_one_thing_that_moved_or_grew_is_never_silent(grow, move):
    """まわりが動かず一つだけが動いた・太ったのを、ずれとして黙って消さない"""
    a = balls((400, 400), many_things(0, [((232, 232), 18, 1300)]), 1000)
    b = balls((400, 400), many_things(0, [((232, 232 + move), 18 + grow, 1300)]), 1000)
    got = compare(P(noisy(a, 12)), P(noisy(b, 12, 2)))
    shown = [c["box"] for c in got["changes"]] + [e["box"] for e in got["eased"]]
    assert any(x - 25 <= 232 <= x + w + 25 and y - 25 <= 232 <= y + h + 25 for x, y, w, h in shown)


def test_nothing_is_bent_when_nothing_bends():
    v = balls((400, 400), many_things(), 1000)
    got = compare(P(noisy(v, 12)), P(noisy(v, 12, 2)))
    assert "bend_px" not in got["place"] and got["place"]["how"] == "そのまま" and not got["eased"]


@pytest.mark.parametrize("seed", range(3))
def test_long_weak_line_is_traced(seed):
    """一か所ずつは雑音に近い線でも、長く続いていれば見つける。一本は一つと数える"""
    a, b = np.full((300, 360), 1000.), np.full((300, 360), 1000.)
    p = np.stack([np.linspace(60, 300, 25), 150 + 25 * np.sin(np.linspace(0, 5, 25))], 1)
    line = np.zeros(a.shape, np.float32)
    cv2.polylines(line, [np.int32(p * 16)], False, 1., 2, cv2.LINE_AA, 4)
    b -= 1.8 * 6 * line
    got = compare(P(noisy(a, seed=seed)), P(noisy(b, seed=seed + 40)))["changes"]
    assert len(got) == 1 and got[0]["kind"] == "増えた" and got[0]["box"][2] > 220             # 前の版は、7 つに切れる事があった


@pytest.mark.parametrize("wider", (1.5, 3., -2.))
def test_ring_is_not_swallowed(wider):
    """物が一回り太る・やせると、差は輪になる。真ん中の 1 画素だけを言って、輪を消さない"""
    y, x = np.mgrid[:240, :260]
    r = np.hypot(x - 140, y - 120)
    thing = lambda d: 1000 + 200 * (x > 40) * (x < 60) + 150 * (y > 200) * (y < 215) + 160 * np.clip(d / 2 - r + .5, 0, 1)                   # noqa: E731
    got = compare(P(noisy(thing(24), seed=1)), P(noisy(thing(24 + wider), seed=2)))
    ring = np.abs(r - 12 - wider / 4) < abs(wider) / 4
    assert got["changes"] and (got["_"]["numbers"][ring] > 0).mean() > .7, [(c["kind"], c["px"]) for c in got["changes"]]


def test_strong_spot_is_not_lost_in_a_wide_faint_change():
    """薄く広い差の隣の、はっきりした小さな傷は、別の物として言う（本物の基板で、傷が 148×146 の薄い枠に飲み込まれた）"""
    a, b = scene(), scene()
    b[60:130, 60:130] += 30
    b[140:148, 90:98] += 1500                                 # 薄い所から 10 px
    got = compare(P(noisy(a)), P(noisy(b, seed=2)))
    spot = [c for c in got["changes"] if abs(c["at"][0] - 93.5) < 3 and abs(c["at"][1] - 143.5) < 3]
    assert len(spot) == 1 and max(spot[0]["box"][2:]) < 16 and len(got["changes"]) > 1


def test_thin_lines_are_seen_alike_at_any_angle():
    """細長い窓の向きのすき間（8 方向の時は 11 度ずれた線が、同じ強さでも 1/8 しか見つからなかった）"""
    from zreso.windows import KERNELS, LONG, ROUND, WAYS
    y, x = np.mgrid[-40:41, -40:41].astype(np.float32)
    for n, (thin, long) in enumerate(LONG):
        kernels = KERNELS[len(ROUND) + n * WAYS:len(ROUND) + (n + 1) * WAYS]
        got = []
        for turn in np.arange(0, 180, 2.8125):
            c, s = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
            line = np.exp(-((c * x + s * y) / long) ** 2 / 2 - ((-s * x + c * y) / thin) ** 2 / 2)
            line /= np.sqrt((line ** 2).sum())
            got.append(max(float((line[40 - k.shape[0] // 2:41 + k.shape[0] // 2, 40 - k.shape[1] // 2:41 + k.shape[1] // 2] * k).sum()) for k in kernels))
        assert min(got) > .88, (long, min(got))


def _plate(count, gain=1., gone=False, new=False, seed=0):
    """広くのっぺりした地に、物が少しだけある二枚"""
    y, x = np.mgrid[:300, :300].astype(float)
    spots = [(60, 60), (240, 60), (60, 240), (240, 240)]
    put = lambda v, p, h: v + h * np.clip(8.5 - np.hypot(x - p[0], y - p[1]), 0, 1)                              # noqa: E731
    r = np.random.default_rng(seed)
    noise = lambda: (lambda v: v / v.std() * 5)(cv2.GaussianBlur(r.normal(0, 1, (300, 300)), (0, 0), .7))        # noqa: E731
    a = b = np.full((300, 300), 500.)
    for k, h in enumerate((200, -160, 120, 90)[:count]):
        a = put(a, spots[k], h)
        b = b if gone and k == 0 else put(b, spots[k], h)
    b = put(b, (150, 150), 120) if new else b
    return Picture(np.float32(a + noise())), Picture(np.float32((b - 500) * gain + 500 + noise()))


@pytest.mark.parametrize("count", (1, 2, 4))
def test_few_things_on_a_wide_flat_ground(count):
    """背景が広いと「倍 0」が勝ち、変わっていない物を全部知らせ、消えた物は飲み込んでいた"""
    got = compare(*_plate(count))
    assert not got["changes"] and abs(got["light"][0]["times"] - 1) < .05
    got = compare(*_plate(count, gone=True))
    assert len(got["changes"]) == 1 and np.hypot(*np.subtract(got["changes"][0]["at"], (60, 60))) < 2
    got = compare(*_plate(count, new=True))
    assert len(got["changes"]) == 1 and np.hypot(*np.subtract(got["changes"][0]["at"], (150, 150))) < 2


def test_light_from_few_things_is_told_as_unsure():
    got = compare(*_plate(4, .8))
    assert not got["changes"] and abs(got["light"][0]["times"] - .8) < .04 and not any("分けられない" in n for n in got["notes"])
    got = compare(*_plate(1, .7))                              # 照明か、その物が薄くなったのか：黙って合わせない
    assert got["changes"] or any("分けられない" in n for n in got["notes"])


def test_holes_are_told_and_not_called_same():
    """値の無い所（NaN・無限大）：そこだけを外して比べ、見た割合に出す"""
    a, b = _plate(4, new=True)
    v = b.stored.copy()
    v[260:, 90:210], v[5, 5] = np.nan, np.inf
    got = compare(a, Picture(v))
    assert [c["at"] for c in got["changes"]] == [pytest.approx([150, 150], abs=1)] and .93 < got["seen"] < .96
    hidden = b.stored.copy()
    hidden[130:170, 130:170] = np.nan                          # 新しい物が、欠けの中：違いとは言えないが、「全部見た」とも言わない
    got = compare(a, Picture(hidden))
    assert not got["changes"] and got["seen"] < .99
    assert compare(a, Picture(np.full((300, 300), np.nan, np.float32)))["verdict"] == "比べられない"


@pytest.mark.parametrize("slant, most", ((0., 5.), (.12, 18.)))
def test_big_part_gone_at_the_end_is_not_taken_for_light(slant, most):
    """端にある大きな部品が無くなると、そこだけに合う「照明の傾き」を作って、違いを消していた。本物の照明の傾きは、そのまま合わせる"""
    r, h, w = np.random.default_rng(8), 170, 420
    was = np.full((h, w), 90., np.float32)
    now = was.copy()
    for _ in range(110):                                      # 部品：同じ設計でも、一つずつ濃さが少し違う
        x, y, a, b, t = r.integers(0, w - 40), r.integers(0, h - 20), r.integers(6, 50), r.integers(6, 30), r.uniform(40, 220)
        was[y:y + b, x:x + a], now[y:y + b, x:x + a] = t, t + 9 * r.standard_t(3)
    was, now = (cv2.GaussianBlur(v, (0, 0), .9) for v in (was, now))
    now += cv2.GaussianBlur(np.float32(r.normal(0, 1, (h, w))), (0, 0), 3) * 54
    part = np.zeros((h, w), np.float32)
    part[60:125, 330:416] = 1
    far = np.maximum(part, cv2.GaussianBlur(part, (0, 0), 9))
    was, now = was * (1 - far) + 30 * far, now * (1 - far) + 100 * far            # 黒い部品が無くなり、下の地が見えた
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    lit = lambda v: v * (1 + slant * (.6 * x + .8 * y)) + slant * 80 * (.8 * x - .6 * y) + 3                   # noqa: E731
    fit, _ = match(np.float32(was + r.normal(0, .8, was.shape)), np.float32(lit(now) + r.normal(0, 2.5, now.shape)), np.ones((h, w), bool), 12, 1.)
    wrong = np.abs(fit - lit(was))
    assert np.median(wrong[part > 0]) < most and np.percentile(wrong[part == 0], 95) < 10
