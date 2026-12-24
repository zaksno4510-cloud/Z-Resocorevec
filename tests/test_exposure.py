"""線の量（露出）が違う絵、照明のゆるいむらがある絵：白く飛んだ空気と物の境目は、露出が違うだけで場所が動いて見える"""
import cv2
import numpy as np
import pytest

from zreso import align as AL
from zreso.compare import Rules, compare
from zreso.normal import build, load, save
from zreso.read import Picture

HIGH, WIDE, FINE = 260, 340, 4


def _put(points, turn, shift):
    a, c = np.radians(turn), np.float64([WIDE / 2, HIGH / 2])
    return (np.float64(points) - c) @ np.float64([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c + shift


def shot(seed, turn=0., shift=(0., 0.), gain=1., uneven=.04, thin=0., spots=()):
    """板に穴とリブのある部品の、透かした絵。空気は白く飛ぶ。thin：右の広い範囲が、なだらかに薄くなった（明るくなった）割合"""
    r = np.random.default_rng(seed)
    a, c = np.radians(turn), (WIDE / 2, HIGH / 2)
    q, p = np.meshgrid((np.arange(WIDE * FINE, dtype=np.float32) + .5) / FINE - .5 - c[0] - shift[0], (np.arange(HIGH * FINE, dtype=np.float32) + .5) / FINE - .5 - c[1] - shift[1])
    x, y = np.cos(a) * q + np.sin(a) * p + c[0], -np.sin(a) * q + np.cos(a) * p + c[1]           # その画素に写っている、物の側の場所
    plate = (x > 40) & (x < 300) & (y > 35) & (y < 225)
    v = np.where(plate, np.float32(.58), np.float32(1.7))
    v[plate & ((np.abs(x - 117) < 7) | (np.abs(x - 217) < 7))] = .4
    v[plate & (np.abs(y - 125) < 5)] = .46
    for u, w in ((75, 75), (260, 80), (160, 180), (75, 185)):
        v[np.hypot(x - u, y - w) < 14] = 1.7
    for u, w, d, times in spots:
        v[np.hypot(x - u, y - w) < d / 2] = .58 * times
    v = cv2.GaussianBlur(cv2.resize(v, (WIDE, HIGH), interpolation=cv2.INTER_AREA), (0, 0), 1.1)
    far = cv2.GaussianBlur(np.pad(np.float32(r.normal(0, 1, (HIGH, WIDE))), 150, mode="reflect"), (0, 0), 70)[150:-150, 150:-150]
    x = np.linspace(-1, 1, WIDE)
    v = v * gain * (1 + uneven * far / np.abs(far).max()) * (1 + thin / (1 + np.exp(-(x - .2) * 6)))
    v = v + r.normal(0, .004, v.shape) * np.sqrt(v)
    return Picture(np.uint16(np.clip(np.rint(v * 65535), 0, 65535)), limits=(0, 65535), spacing=(.1, .1), name=str(seed))


def _miss(laid, turn, shift) -> float:
    """重ねた場所の間違い（px）の、いちばん大きい所"""
    p = np.float64([(x, y) for x in (50, 170, 290) for y in (45, 130, 215)])
    now = _put(p, turn, shift)                                # 前の絵の p は、今の絵ではここ
    u, v = AL.where(laid, HIGH, WIDE)
    got = np.float64([[cv2.remap(np.float32(q), np.float32([[x]]), np.float32([[y]]), cv2.INTER_LINEAR)[0, 0] for q in (u, v)] for x, y in now])
    return float(np.hypot(*(got - p).T).max())


@pytest.mark.parametrize("seed, turn, shift, gain", ((1, .4, (2.3, -1.6), .88), (2, -.6, (-1.2, 2.7), 1.12), (3, .2, (.4, .5), .8)))
def test_place_does_not_follow_the_exposure(seed, turn, shift, gain):
    """線の量が 1〜2 割違い、ゆるいむらも ±4 % ある二枚：場所の間違いは .1 px ほどまで。斜めは作らない。

    二枚だけでは、むらを完全には分けられない。16 組で測ると、余計が 2 か所（1 組 .12）、あるはずのない ゆるやかなずれが 2 組（.18 と .26 px）、場所の間違いは最大 .10 px"""
    got = compare(shot(50 + seed), shot(seed, turn, shift, gain))
    assert _miss(got["_"]["laid"], turn, shift) < .12
    assert got["place"].get("bend_px", 0) < .3 and "tilt_deg" not in got["place"] and len(got["changes"]) <= 1


@pytest.fixture(scope="module")
def goods():
    r = np.random.default_rng(8)
    return build([shot(100 + k, r.normal(0, .4), tuple(r.normal(0, 1.5, 2)), r.uniform(.9, 1.1)) for k in range(8)])


def test_goods_of_other_exposures_make_a_sharp_book(goods, tmp_path):
    """良品の台帳：露出もむらも一枚ずつ違っても、縁がぼけず、良品どうしの範囲が狭いまま。弱い傷が見え、傷の無い絵には何も言わない"""
    assert not any("ほかと違う所" in n for n in goods.notes) and goods.uneven.shape == (7,) and goods.uneven.max() < 12
    for k, gain in ((200, .9), (201, 1.1)):
        got = compare(goods, shot(k, .3, (1., -2.), gain))
        assert not got["changes"], k
    got = compare(goods, shot(202, -.3, (-1.5, .7), .93, spots=((180, 80, 8, 1.03), (62, 150, 7, .965))))
    at = [_put([q], -.3, (-1.5, .7))[0] for q in ((180, 80), (62, 150))]
    assert len(got["changes"]) == 2 and all(any(np.hypot(*np.subtract(c["at"], p)) < 4 for c in got["changes"]) for p in at)
    save(goods, tmp_path / "良品.npz")
    assert np.allclose(load(tmp_path / "良品.npz").uneven, goods.uneven)


def test_wide_thinning_is_not_hidden_as_light(goods):
    """広い範囲がなだらかに薄くなった物は、照明のむらと見分けられない。差から引いても、量と場所を言葉で知らせる"""
    plain, thin = (compare(goods, shot(300, .1, (.5, .5), 1., thin=q)) for q in (0., .25))
    told = lambda got: any("広くゆるい濃さの違い" in n for n in got["notes"])                       # noqa: E731
    assert told(thin) and not told(plain) and thin["light"][0]["uneven"] > 2 * plain["light"][0]["uneven"]


def test_only_when_the_ends_mean_something():
    """塗った色そのものの絵（cel）では、いちばん明るい色も、ただの色"""
    from zreso.ends import vague
    a, b = shot(1), shot(2)
    assert vague(a, b, Rules()) is not None and vague(a, b, Rules(clip=False)) is None and vague(a, b, Rules(loose=True)) is None
