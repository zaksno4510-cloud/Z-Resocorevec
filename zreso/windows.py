"""探す窓：丸い窓 5 段と、細長い窓 16 方向 2 長さ。雑音だけの絵で偶然に越える高さも、ここで決める。"""
from __future__ import annotations


import cv2
import numpy as np
from scipy import stats


ROUND = (.7, 1.4, 2.8, 5.6, 11.2)        # px：丸い窓の広さ（標準偏差）
LONG = ((1., 5.), (1., 10.))             # px：細長い窓の（太さ, 長さ）
WAYS = 16


def _kernels() -> list[np.ndarray]:
    out = []
    for s in ROUND:
        r = int(np.ceil(3 * s))
        g = np.exp(-np.arange(-r, r + 1) ** 2 / 2 / s ** 2)
        out.append(np.outer(g, g))
    for thin, long in LONG:
        r = int(np.ceil(2.5 * long))
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        for k in range(WAYS):
            c, s = np.cos(np.pi * k / WAYS), np.sin(np.pi * k / WAYS)
            out.append(np.exp(-((c * x + s * y) / long) ** 2 / 2 - ((-s * x + c * y) / thin) ** 2 / 2))
    return [np.float32(k / np.sqrt((k ** 2).sum())) for k in out]           # 独立な雑音なら、窓を通しても 1 のまま


KERNELS = _kernels()


def threshold(times: float, pixels: int, colours: int) -> float:
    """雑音だけの絵で、偶然に超える回数が、1 枚あたり times 回になる高さ。
    窓の広さの分だけ独立な見方は減る。なめらかにつながった絵では、山の数は高さの 2 乗に比例して増える（÷9 は、雑音だけの絵 640 枚で確かめた値）"""
    looks = pixels * sum(1 / (k > k.max() * .5).sum() for k in KERNELS)
    k = 5.
    for _ in range(20):
        k = float(np.sqrt(stats.chi2.isf(min(times / looks / max(1., k * k / 9), .01), colours)))
    return k


def apply(v: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(v, cv2.CV_32F, k, borderType=cv2.BORDER_CONSTANT)


def heavy(times: float, pixels: int) -> float:
    """雑音だけの絵で、線のつながりの重さが偶然に超える回数が、1 枚あたり times 回になる重さ（雑音のつながり方 3 通り、180 枚で確かめた値。重い方に合わせた。向きを 8 から 16 に増やすと、偶然も 6 ほど重くなる）"""
    return 62 + np.log(max(1., pixels / 512 ** 2 / times)) / .08
