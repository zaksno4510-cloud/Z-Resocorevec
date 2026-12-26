"""影を浮かせる：淡くて広い影だけが持ち上がり、前からある物・見ていない所・検出の答えは変わらない"""
import json
import re

import cv2
import numpy as np

from zreso import lift as L, view as V
from zreso.alone import compare as alone
from zreso.compare import compare
from zreso.read import read

Y, X = np.mgrid[:300, :360].astype(np.float32)
SHADE = 1 / (1 + np.exp((np.hypot(X - 220, Y - 140) / 22 - 1) * 6))              # 直径 44 px の、縁のなだらかな影
BARS = 60 * (np.sin(Y / 9) > .6)                                                  # 前からある、くっきりした筋


def noisy(seed, size=8.):
    return np.random.default_rng(seed).normal(0, size, (300, 360)).astype(np.float32)


def spot(v, x=220, y=140, r=9):
    return float(v[y - r:y + r, x - r:x + r].mean())


def save(folder, name, v, k=1):
    v = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    cv2.imencode(".png", cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else v)[1].tofile(str(folder / name))
    return read(folder / name)


def pages(got, a, b, folder):
    V.save(got, a, b, folder / "p.html")
    return json.loads(re.search(r"const ALL = (\{.*?\});  ", (folder / "p.html").read_text(encoding="utf-8"), re.S)[1].replace("<\\/", "</"))["slices"][0]


def test_a_faint_shadow_is_raised_and_the_rest_is_left_alone():
    see = np.ones((300, 360), bool)
    now = 100 + BARS + noisy(1) + 5 * SHADE                                       # 影は、一画素の雑音の 0.6 倍
    d = (now - (100 + BARS + noisy(2)))[..., None]
    best, times = L.every(d, see)
    out = L.raised(now, best, times, 200.)
    assert spot(times) > L.FIRST and spot(out - now) > 3 and 2 < spot(best[..., 0]) < 8
    far = np.hypot(X - 220, Y - 140) > 50
    assert (times[far] > L.FIRST).mean() < .02 and np.abs(out - now)[far].mean() < .5
    assert L.tint(best, times)[140, 220].tolist()[:3] == list(L.UP) and L.tint(-best, times)[140, 220].tolist()[:3] == list(L.DOWN) and L.tint(best, times, True)[140, 220].tolist()[:3] == list(L.DOWN)
    strong = 100 * SHADE[..., None]                                               # もう見えている影は、ほとんどそのまま（5 % 未満）
    assert abs(spot(L.raised(now, *L.every(d + strong, see), 200.) - now)) < 5.


def test_places_not_seen_stay_untouched_and_goods_that_vary_there_hold_it_back():
    see = np.ones((300, 360), bool)
    see[:, 190:250] = False
    d = (noisy(1) - noisy(2) + 5 * SHADE)[..., None]
    assert L.every(d, see)[1][:, 190:250].max() == 0
    own = np.stack([noisy(9 + k) + (-1) ** k * 6 * SHADE for k in range(6)])[..., None]          # 良品どうしでも、同じ所が同じくらい違う
    whole = np.ones_like(see)
    assert spot(L.every(d, whole, own)[1]) < L.FIRST < spot(L.every(d, whole, own * 0 + np.stack([noisy(9 + k) for k in range(6)])[..., None])[1])


def test_the_page_shows_it_only_where_it_was_tried(tmp_path):
    a, b = save(tmp_path, "a.png", 90 + BARS + noisy(1, 4)), save(tmp_path, "b.png", 110 + BARS + noisy(2, 4) + 4 * SHADE)
    got = compare(a, b)
    held = [np.array(got["_"][k]) for k in ("marks", "diff")]
    one = pages(got, a, b, tmp_path)
    assert {"lift", "lift_c", "even"} <= set(one) and all(np.array_equal(p, got["_"][k]) for p, k in zip(held, ("marks", "diff")))
    even = V._even(got["_"]["ref"], got["_"]["see"], got["light"])                # 交互に見る時は、露出の違い（20 段）だけが消え、影は残る
    gap = b.values.reshape(300, 360) - even.reshape(300, 360)
    assert abs(float(np.median(gap[60:240, 30:150]))) < 1.5 and spot(gap) > 2.5
    assert "lift" not in pages(alone(b), b, b, tmp_path)


def test_a_large_picture_shows_the_shadow_as_well_as_a_small_one():
    big = lambda v: cv2.resize(v, None, fx=5, fy=5, interpolation=cv2.INTER_LINEAR)          # noqa: E731
    rng, shade = np.random.default_rng(3), big(np.float32(5 * SHADE))
    d = (rng.normal(0, 8, shade.shape) + shade).astype(np.float32)[..., None]
    see = np.ones(shade.shape, bool)
    see[:, :200] = False
    v = np.float32(100 + d[..., 0])
    for x in ({"see": see, "diff": d}, {"see": see, "diff": d, "small": {"see": see[::2, ::2], "diff": d[::2, ::2]}}):          # そのまま比べた時と、縮めて比べた時
        up, tint, many = L.layer(x, v, 0., 255.)
        assert up.shape == v.shape and tint.shape == (*v.shape, 4) and spot(up - v, 1100, 700, 40) > 3 and tint[700, 1100, 3] > 0 and 1 <= many < 12 and np.array_equal(up[:, :200], v[:, :200])
    assert L.layer({"see": see}, v, 0., 255.) is None
