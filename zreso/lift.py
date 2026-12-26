"""影を浮かせる：前の画像（か良品）と比べた残りを、影の大きさにならし、その分だけを元の画像に足して見せる。

広くて淡い影は、一画素ずつの差がノイズに埋もれて見えない。影の大きさでならすと、ノイズは消えて影だけが残る。比べた残りを使うので、あばら・血管・部品など、前からある物は強まらない
（一枚の絵の中だけで強めると、それらも同じだけ強まり、影は目立つようにならなかった。docs/記録/20261226_影を浮かせる.md）。
見せ方だけの部品で、検出の答えは変えない。描き足しでもない：足すのは、写っていた差を大きくした分だけ。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.special import ndtri

from .work import median

SCALES = 2.5, 4., 6.5, 10., 16.          # px：影の大きさ（ガウスの σ）
SIDE = 640                               # px：影を探す時の、絵の長い辺。大きな写真は、差をここまで縮めてから探す（影の広さは、絵の広さに対して決まるので）
WIDE = 40.                               # px：これより広い違いは、照明のむらと分けられないので引く
ONCE = 1.                                # 線の置き方：ノイズだけの時に、一枚・大きさ一つにつき、ここを越える所が何か所か
OWN = 2.                                 # 良品どうしのばらつき（標準偏差）の、何倍までを「ふつう」とみるか
FULL = .25                               # 淡い影を、見せる明るさの幅のどれだけまで持ち上げるか。もう見えている影は、そのまま
FIRST, SURE = 1.3, 1.9                   # 色の付き始めと、一番濃い所（線の何倍か）
UP, DOWN, HUE = (90, 160, 255), (190, 215, 60), (40, 235, 170)          # 青緑赤の順。明るくなった影・暗くなった影・色だけが変わった影


def _soft(v: np.ndarray, s: float) -> np.ndarray:
    """広いぼかしは、縮めた絵でする"""
    k, (h, w) = max(1, int(s / 3)), v.shape
    if k < 2 or min(h, w) < 4 * k:
        return cv2.GaussianBlur(v, (0, 0), s)
    small = cv2.resize(v, (w // k, h // k), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s / k), (w, h), interpolation=cv2.INTER_CUBIC)


def around(v: np.ndarray, n: int) -> np.ndarray:
    """場所ごとの、ふつうの大きさ：n px の区画の真ん中の値を、まわり 3×3 区画でもう一度、真ん中の値に。目立つ物に引っ張られない"""
    h, w = v.shape
    rows, cols = max(h // n, 1), max(w // n, 1)
    part = np.float32([[np.median(q) for q in np.array_split(r, cols, 1)] for r in np.array_split(v, rows)])
    part = np.lib.stride_tricks.sliding_window_view(np.pad(part, 1, mode="edge"), (3, 3))
    return cv2.resize(np.median(part, (2, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def find(d: np.ndarray, see: np.ndarray, own: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """d：比べた残り（h, w）　own：良品一枚ずつの残り（枚, h, w）。(影の濃さ, 「偶然では一枚に一か所」の線の何倍か)"""
    see = cv2.erode(np.pad(np.uint8(see), 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0                       # 重なりの端は、ずれの直し残りが出る
    none = np.zeros(d.shape, np.float32)
    if see.sum() < 2500:
        return none, none
    m, d = np.float32(see), np.where(see, d, 0).astype(np.float32)
    grain = 1.4826 * around(np.abs(d - _soft(d, 1.5)) * m, 16)                                                 # その場所の、一画素の雑音
    grain = np.maximum(_soft(grain, 8.), .3 * float(median(grain[see]))) + 1e-9 * max(1., float(np.abs(d).max()))
    trust = m / (grain / float(median(grain[see]))) ** 2                                                       # ならす時は、雑音の少ない所を重く
    seen = {s: np.maximum(_soft(trust, s), 1e-3) for s in (*SCALES, WIDE)}
    mean = lambda v, s: _soft(v * trust, s) / seen[s]                                                          # noqa: E731
    shade = lambda v: (lambda wide: [(mean(v, s) - wide) * m for s in SCALES])(mean(v, WIDE))                  # noqa: E731
    usual = None if own is None or len(own) < 3 else [np.sqrt(np.mean(np.square(q), 0)) for q in zip(*(shade(np.where(see, g, 0).astype(np.float32)) for g in own))]
    best, times = none.copy(), none.copy()
    for k, (s, b) in enumerate(zip(SCALES, shade(d))):
        line = -ndtri(min(.4, ONCE / 2 / (float(see.sum()) / (2 * np.pi * s * s))))
        u = np.abs(b) / grain
        limit = grain * line * 1.4826 * np.maximum(float(median(u[see])), .9 * around(u, max(32, int(8 * s))))
        if usual is not None:
            limit = np.hypot(limit, OWN * usual[k])
        q = np.abs(b) / (limit + 1e-12) * np.clip(2 * _soft(m, 1.5 * s) - 1, 0, 1)                             # 端では、ならせる画素が少ない
        best, times = np.where(q > times, b, best), np.maximum(times, q)
    return best.astype(np.float32), times.astype(np.float32)


def every(d: np.ndarray, see: np.ndarray, own: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """色ごとに find。d：(h, w, 色)　own：(枚, h, w, 色)。(色ごとの影の濃さ, いちばんはっきり見えた色での、線の何倍か)"""
    got = [find(d[..., c], see, None if own is None else own[..., c]) for c in range(d.shape[2])]
    times = np.max([z for _, z in got], 0)
    return np.dstack([b for b, _ in got]), times


def raised(v: np.ndarray, best: np.ndarray, times: np.ndarray, span: float) -> np.ndarray:
    """影を持ち上げた値。淡い影ほど大きく。色の割合は変えない。span：見せる明るさの幅"""
    size, most = np.abs(best).max(-1, keepdims=True), FULL * span
    more = np.maximum(most * (1 - np.exp(-3 * size / most)) / np.maximum(size, 1e-12) - 1, 0) * np.clip((times - .85 * FIRST) / (.15 * FIRST), 0, 1)[..., None]
    return (v.reshape(best.shape) + best * more).astype(np.float32).reshape(v.shape)


def tint(best: np.ndarray, times: np.ndarray, inverted: bool = False) -> np.ndarray:
    """影に付ける色（青緑赤と、濃さ）"""
    light = best @ np.float32((.299, .587, .114)) if best.shape[2] == 3 else best.mean(-1)
    hue = np.abs(light) < .35 * np.abs(best).max(-1)                                                            # 明るさはほとんど同じで、色だけが変わった
    deep = np.clip((times - FIRST) / (SURE - FIRST), 0, 1) * .75 + .25 * (times > FIRST)
    return np.dstack([np.where(hue[..., None], np.uint8(HUE), np.where(((light > 0) != inverted)[..., None], np.uint8(UP), np.uint8(DOWN))), np.uint8(255 * deep)])


def _shrunk(d: np.ndarray, see: np.ndarray, own: np.ndarray | None) -> tuple:
    k = max(see.shape) / SIDE
    if k <= 1:
        return d, see, own
    size = max(1, round(see.shape[1] / k)), max(1, round(see.shape[0] / k))
    small = lambda v: cv2.resize(np.float32(v), size, interpolation=cv2.INTER_AREA)                             # noqa: E731
    share = small(see)
    part = lambda v: (small(np.where(see[..., None], v, 0)).reshape(*share.shape, -1) / np.maximum(share, 1e-3)[..., None])          # noqa: E731
    return part(d), share > .5, None if own is None else np.stack([part(g) for g in own])


def layer(x: dict, values: np.ndarray, lo: float, hi: float, inverted: bool = False) -> tuple[np.ndarray, np.ndarray, int] | None:
    """見る画面のための、(影を持ち上げた値, 影の色, 色の付いた所の数)。x：比べた答えの "_"。小さい絵で見つけて、元の大きさに広げる"""
    small, see = x.get("small", x), x["see"]
    if "diff" not in small or small["diff"].ndim != 3 or values.size != see.size * small["diff"].shape[2]:
        return None
    best, times = every(*_shrunk(small["diff"], small["see"], small.get("own")))
    many = count(times)
    if times.shape != see.shape:
        wide = lambda v: cv2.resize(v, see.shape[::-1], interpolation=cv2.INTER_LINEAR)                         # noqa: E731
        best, times = wide(best).reshape(*see.shape, -1) * see[..., None], wide(times) * see
    return raised(values, best, times, hi - lo), tint(best, times, inverted), many


def count(times: np.ndarray, least: int = 12) -> int:
    """色の付いた所の数"""
    return int((cv2.connectedComponentsWithStats(np.uint8(times > FIRST))[2][1:, cv2.CC_STAT_AREA] >= least).sum())
