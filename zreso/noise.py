"""雑音の物差し：差のばらつきを明るさごとに測り、急な縁には重ね残りの分を足す。"""
from __future__ import annotations


import cv2
import numpy as np
from scipy import ndimage
from .work import median


ENDS = 8                                 # いちばん暗い段と明るい段を、さらに分ける数
PLAIN = 5.                               # 雑音の何倍までを、雑音を測るのに使うか
BINS = 24                                # 雑音を測る、明るさの段


def mad(v: np.ndarray) -> float:
    return 1.4826 * float(median(np.abs(v - median(v)))) if v.size else 0.


def _curve(e, v, g, floor, ends):
    """(明るさの段, その段の雑音)"""
    edges = np.quantile(v, np.linspace(0, 1, BINS + 1))
    if ends:                                                  # 画素の数で等分すると、少ししかない明るい所が一段にまとまり、雑音を小さく見てしまう。両端の段は、明るさでも分ける
        edges = np.concatenate([edges, np.linspace(edges[-2], edges[-1], ENDS + 1), np.linspace(edges[0], edges[1], ENDS + 1)])
    edges = np.unique(edges)
    mids, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (v >= lo) & (v <= hi)
        b &= g <= np.quantile(g[b], .5) if b.sum() > 200 else True
        if b.sum() >= 80:
            mids.append(float(median(v[b])))
            sig.append(max(mad(e[b]), floor))
    sig = np.float64(sig)
    if len(sig) > 4:                                          # 一段だけ飛び出た値は、傷か縁のせい
        sig = np.maximum(ndimage.median_filter(sig, 3, mode="nearest"), floor)
    return np.float64(mids), sig


def _read_curve(level, mids, sig):
    out = np.interp(level, mids, sig)
    if len(sig) > 4 and mids[-1] > mids[len(mids) // 2]:      # 測れた段より明るい所は、明るいほど雑音も増える絵なら、その増え方で延ばす（光の粒の数では、分散が明るさに比例）
        q, k = sig ** 2, len(sig) // 2
        slope = max(0., (q[-1] - q[k]) / (mids[-1] - mids[k]))
        out = np.where(level > mids[-1], np.sqrt(q[-1] + slope * np.maximum(level - mids[-1], 0)), out)
    return out.astype(np.float32)


def measure(r: np.ndarray, level: np.ndarray, steep: np.ndarray, use: np.ndarray, floor: float) -> tuple[np.ndarray, float]:
    """(平らな所での雑音の大きさ（画素ごと）, 縁の急さ 1 あたりの重ね残り)"""
    at = np.flatnonzero(use)
    at = at[:: max(1, len(at) // 150000)]
    e, v, g = r.ravel()[at], level.ravel()[at], steep.ravel()[at]
    mids, sig = _curve(e, v, g, floor, False)
    if not len(mids):
        return np.full(r.shape, max(mad(e), floor), np.float32), 0.
    # 二回目：はっきり違う所を除いて、細かい段で。除かないと、強い傷が自分の画素で「雑音の大きい段」を作り、自分を隠す
    calm = np.abs(e) < PLAIN * _read_curve(v, mids, sig)
    fine = _curve(e[calm], v[calm], g[calm], floor, True) if calm.sum() > 1000 else (mids, sig)
    mids, sig = fine if len(fine[0]) else (mids, sig)
    sigma = _read_curve(level, mids, sig)
    # 急な所での余り。2 割の外れまで入れて測る（重ね残りは、縁に沿ってまだらに出る）
    s, k = sigma.ravel()[at], 0.
    hard = g > np.quantile(g, .9)
    hard &= g > 3 * s
    if hard.sum() > 50:
        over = np.quantile(np.maximum(e[hard] ** 2 - (1.5 * s[hard]) ** 2, 0) / g[hard] ** 2, .9)
        k = float(np.sqrt(over)) / 1.28
    return sigma, k


def over(f, soft, m, most) -> float:
    """重ね残りが、この窓でどれだけ残るか。縁の近くの実際の値から測る（同じ向きに出るとは限らない）。"""
    near = (soft > np.quantile(soft, .8)) & (soft > .05)
    if near.sum() < 100:
        return most if near.any() else 0.
    f2 = (f[near] ** 2).mean(-1)
    return min(most, float(np.sqrt(np.quantile(np.maximum(f2 - (1.5 * m) ** 2, 0) / soft[near] ** 2, .99))) / 2.33)


def steep(v: np.ndarray) -> np.ndarray:
    n = np.ones((3, 3), np.uint8)
    s = cv2.GaussianBlur(v, (0, 0), .7)
    return cv2.morphologyEx(s, cv2.MORPH_GRADIENT, n)


def slopes(v) -> list:
    """右へ・下への傾き（1 px あたりの値の変わり方）"""
    return [cv2.GaussianBlur(cv2.Sobel(np.float32(v), cv2.CV_32F, *o, ksize=3, scale=1 / 8), (0, 0), .7) for o in ((1, 0), (0, 1))]


def worn(v) -> np.ndarray:
    """画素の間を読んで重ねると、細い線や角に、1 画素ごとに明暗の入れ替わるさざ波が出る。場所ごとの、その大きさの上限（半画素ずらして戻して測る）"""
    v, out = np.atleast_3d(v), 0.
    for x, y in ((.5, 0), (0, .5)):
        w = v
        for s in (1, -1):
            w = cv2.warpAffine(w, np.float32([[1, 0, s * x], [0, 1, s * y]]), v.shape[1::-1], flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE).reshape(v.shape)
        out = out + (v - w) ** 2
    return 2 * cv2.dilate(np.sqrt(out), np.ones((5, 5), np.uint8)).reshape(v.shape)      # 2：比べる両方の絵に出る分
