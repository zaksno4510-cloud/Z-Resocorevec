"""物差しにする、古典の検出（AI なし）。新しい部品は、まずこれに勝つ事。

元の階調のまま読む → 位置を合わせる → 差を、その場の雑音で割る → 大きさを変えてなます → 雑音の K 倍を超えた所。
決まった数（0〜255 の 40 など）でなく雑音を物差しにするので、分野ごとに値を直さずに使える。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

K = 5.5                          # 雑音の何倍から知らせるか
SCALES = (1.0, 2.0, 4.0)         # px：なます広さ
EDGE = 8                         # px：位置合わせの後、信用しない外わく


def _read(path):
    a = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)      # imread は Windows で日本語のフォルダを開けない
    if a is None:
        raise ValueError(f"{path} を読めません")
    a = (a if a.ndim == 2 else cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)).astype(np.float32)
    return np.where(np.isnan(a), np.nanmedian(a), a) if np.isnan(a).any() else a


def _align(ref, test):
    lo, hi = np.percentile(ref, (.5, 99.5))
    g = [cv2.GaussianBlur(np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1), (0, 0), 1.5) for v in (test, ref)]
    M = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(g[0], g[1], M, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7), None, 5)
    except cv2.error:
        return ref
    if np.abs(M - np.eye(2, 3)).max() < .02:
        return ref
    return cv2.warpAffine(ref, M, ref.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def detect(ref_path, test_path):
    ref, test = _read(ref_path), _read(test_path)
    laid = _align(ref, test)
    d = test - laid
    d -= cv2.medianBlur(cv2.resize(d, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), 5).mean()
    steep = cv2.morphologyEx(cv2.GaussianBlur(laid, (0, 0), 1), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    found = np.zeros(d.shape, bool)
    best = np.zeros(d.shape, np.float32)
    for s in SCALES:
        f = cv2.GaussianBlur(d, (0, 0), s)
        sigma = 1.4826 * float(np.median(np.abs(f - np.median(f)))) + 1e-6
        z = np.abs(f) / np.hypot(sigma, .06 * steep)          # 急な縁では、合わせ残りの分だけ厳しく
        found |= z > K
        best = np.maximum(best, z)
    found[:EDGE] = found[-EDGE:] = found[:, :EDGE] = found[:, -EDGE:] = False
    lab, n = ndimage.label(cv2.dilate(found.astype(np.uint8), np.ones((5, 5), np.uint8)))
    out = []
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        if (found[s] & (lab[s] == i)).sum() >= 4:
            out.append({"box": [s[1].start + 2, s[0].start + 2, s[1].stop - s[1].start - 4, s[0].stop - s[0].start - 4], "score": float(best[s].max())})
    return out
