"""変わった所を、言葉で言う：元の位置からずれている（折れ・曲がり・外れ）／元の絵に無い筋が入っている（傷・ひび）／あった筋が無い。

部品がずれた時も、その縁に細長い差が出る。見分けるのは、元の絵のその線の所に、もともと境目があったか：
  境目があった所の差   その境目が、ずれた
  何も無かった所の差   新しい筋
傷かどうか、直すべきかどうかは言わない。それを決めるのは人
"""
from __future__ import annotations

import cv2
import numpy as np
from .base import BROAD
from .kit import disc
from .work import median

SLIM = 4.                 # 長さが、幅の何倍あれば「筋」と呼ぶか
SHORT = 8.                # px：これより短い物は、筋とも縁とも言わない
STEP = .2                 # 境目があったと数える段（1 px あたり。差の大きさを 1 として）。くっきりした境目なら .4 ほど
BODY = .6                 # 外の形の中が、これだけ塗られていれば、穴のあいた一つの物。それより少なければ、輪や網（ひびのつながり）
RIDGE = .45               # 両側から、差の大きさの何倍飛び出していれば、筋か
CROWD = .5                # まわりも、これだけの割合が「境目」なら、ざらつきを境目と読んでいる。ずれとは言えない
MOST, FEW = .6, .35       # 線の何割が元の境目に乗っていれば「ずれ」か、何割より少なければ「新しい筋」か


def slim(m) -> tuple[float, float]:
    """(長さ, 幅) px。曲がっていても、枝分かれしていてもよい：縁の半周＝長さ＋幅、広さ＝長さ×幅、の二つから解く"""
    y, x = np.nonzero(m)
    part = np.pad(np.uint8(m[y.min():y.max() + 1, x.min():x.max() + 1]), 1)
    whole = cv2.drawContours(np.zeros_like(part), cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    if part.sum() > BODY * whole.sum():                       # 文字の所だけが抜けた部品など。穴の縁を長さに足すと、広い板まで筋に見える
        part = whole
    half = sum(cv2.arcLength(cv2.approxPolyDP(c, 1., True), True) for c in cv2.findContours(part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]) / 2 + 2     # +2：縁は、端の画素のまん中を通る
    far = half / 2 + np.sqrt(max(half ** 2 / 4 - float(part.sum()), 0.))
    return float(far), int(part.sum()) / max(float(far), 1.)


def _look(m, A, B, d, wide) -> tuple[float, float, float, float]:
    """(線の何割が元の絵の境目に乗っているか, まわりではその割合がいくつか, 元の絵のそこが筋か, 今の絵のそこが筋か)。筋：両側のどちらよりも飛び出した高さ（差の大きさを 1 として）"""
    y, x = np.nonzero(m)
    out = int(np.ceil(2 * wide)) + 8
    big = np.s_[max(0, y.min() - out):y.max() + out + 1, max(0, x.min() - out):x.max() + out + 1]
    on, way = m[big], np.float32(d).reshape(-1) / (float(np.sum(np.square(d))) + 1e-30)
    a, b = (cv2.GaussianBlur(np.float32(v[big]).reshape(*on.shape, -1), (0, 0), .8).reshape(*on.shape, -1) @ way for v in (A, B))
    g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=1 / 8))
    k = disc(np.ceil(wide) + 2)
    edge = cv2.dilate(g, np.ones((3, 3), np.uint8)) >= STEP
    ring = cv2.dilate(np.uint8(on), np.ones((2 * out + 1,) * 2, np.uint8)) > cv2.dilate(np.uint8(on), np.ones((7, 7), np.uint8))
    return (float(edge[on].mean()), float(edge[ring].mean()) if ring.any() else 0., float(median(cv2.morphologyEx(a, cv2.MORPH_BLACKHAT, k)[on])),
            float(median(cv2.morphologyEx(b, cv2.MORPH_TOPHAT, k)[on])))


def of(m, A, B, d, loose: bool = False) -> dict | None:
    """A, B：元の絵と今の絵、d：その場所の差。what：streak（元の絵に無い筋）・shift（元の境目がずれた）・line_gone（あった筋が無い）。どれとも言えなければ None"""
    if m.sum() > BROAD * m.size:
        return None
    far, wide = slim(m)
    if far < SHORT or far < SLIM * wide:
        return None
    border, around, was, now = _look(m, A, B, d, wide)
    if was >= RIDGE and now < RIDGE:
        what = "line_gone"
    elif now >= RIDGE and was < RIDGE and border < MOST or border <= FEW:
        what = "streak"
    elif border >= MOST and around < CROWD and not loose:                        # 別の物どうしでは、境目の場所が違うのは当たり前
        what = "shift"
    else:
        return None
    return {"what": what, "length_px": round(far, 1), "width_px": round(wide, 1), "on_border": round(border, 2)}
