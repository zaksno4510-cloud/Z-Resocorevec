"""ぼけ合わせ：二枚の絵の、写っている細かさの違い（撮った遠さ・ピントの違い）を測り、細かい方を粗い方にそろえる。

遠くから撮った絵には、細かい模様が写っていない。そのまま比べると、近くから撮った絵の縁や細い線が、全部「違い」に見える。
粗い絵を細かくする事はできない（写っていない物は、作り出さない）ので、細かい方を同じだけぼかして比べる。ぼかした量は、答えに書く。
"""
from __future__ import annotations

import cv2
import numpy as np

STEPS = .35, .5, .65, .8, 1., 1.25, 1.5, 1.8, 2.2       # px：ぼかし方の候補
EDGE = 300                # 縁の画素がこれより少なければ、言わない
GAIN = .3                 # 縁の合わなさが、これだけの割合より減らなければ、そろえない


def soften(v: np.ndarray, miss: np.ndarray, sigma: float) -> np.ndarray:
    """見えない所を混ぜずに、ぼかす"""
    if not miss.any():
        return cv2.GaussianBlur(v, (0, 0), sigma).reshape(v.shape)
    see = cv2.GaussianBlur((~miss).astype(np.float32), (0, 0), sigma)
    q = cv2.GaussianBlur(np.where(miss[..., None] if v.ndim == 3 else miss, 0, v).astype(np.float32), (0, 0), sigma).reshape(v.shape)
    out = q / np.maximum(see[..., None] if v.ndim == 3 else see, 1e-3)
    return np.where(miss[..., None] if v.ndim == 3 else miss, v, out).astype(np.float32)


def differ(A: np.ndarray, b: np.ndarray, use: np.ndarray) -> tuple[float, float]:
    """(前の絵をぼかす px, 今の絵をぼかす px)。どちらかは必ず 0。位置と、置き場所は合わせてから渡す"""
    A, b = (np.where(use, v if v.ndim == 2 else v.mean(-1), 0).astype(np.float32) for v in (A, b))
    inner = cv2.erode(use.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if inner.sum() < 4 * EDGE:
        return 0., 0.
    slope = np.minimum(*(np.hypot(*(cv2.Sobel(cv2.GaussianBlur(v, (0, 0), 1.), cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1)))) for v in (A, b)))        # 二枚とも縁の所だけ（変わった物の縁は使わない）
    quiet = np.median(slope[inner])
    line = max(8 * quiet, .1 * float(np.percentile(slope[inner], 99.8)))
    edge = (cv2.dilate((slope > line).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inner
    flat = (cv2.dilate((slope > .5 * line).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0) & inner
    if edge.sum() < EDGE or flat.sum() < EDGE:
        return 0., 0.
    v = cv2.GaussianBlur(A, (0, 0), 1.)[edge]
    w = cv2.GaussianBlur(b, (0, 0), 1.)[edge]
    times = np.median(np.abs(w - np.median(w))) / max(np.median(np.abs(v - np.median(v))), 1e-9)       # 明るさの倍。細かさに左右されないよう、ならした絵で

    def left(p, q):
        """縁の合わなさ。ぼかすと雑音も減るので、平らな所の残りを引いて、縁の形の違いだけにする"""
        e = q - times * p
        e = e - np.median(e[edge])
        m, n = np.sort(e[edge] ** 2), np.sort((e[flat] - np.median(e[flat])) ** 2)
        return float(m[:int(.95 * len(m))].mean() - n[:int(.95 * len(n))].mean())
    plain, best = left(A, b), (0., 0.)
    if plain <= 0:
        return best
    top = plain * (1 - GAIN)
    for side in (0, 1):
        cost = [left(cv2.GaussianBlur(A, (0, 0), s), b) if side == 0 else left(A, cv2.GaussianBlur(b, (0, 0), s)) for s in STEPS]
        k = int(np.argmin(cost))
        if cost[k] < top:
            s = STEPS[k]
            if 0 < k < len(STEPS) - 1:                        # となりの二つから、谷の底を
                x, y = np.float64(STEPS[k - 1:k + 2]) ** 2, cost[k - 1:k + 2]
                c = np.polyfit(x, y, 2)
                if c[0] > 0:
                    s = float(np.sqrt(np.clip(-c[1] / 2 / c[0], x[0], x[2])))
            top, best = cost[k], ((s, 0.) if side == 0 else (0., s))
    return best
