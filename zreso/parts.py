"""部品の様子を、良品の同じ場所と比べる。一画素ずつの差では弱くしか出ない「部品が無い・曲がった・倒れた・崩れた」を、まとまりとして見る。

  眺め   小さな区画ごとに、良品のどれかに同じ眺めがあるか（1〜2 画素のずれは許す）
  段差   画素の段差の、強さ・細かさ・向きのそろい方。崩れた所・はんだの盛り上がり・こすれは、段差の向きがばらばらになる
  姿勢   無くなった部品の形を回し、ずらして、新しく現れた物に重ねる。近くの部品がもともと居る所には、来た事にできない

どちらの見方も、良品を一枚ずつ抜いて残りと比べた時の、その場所の一番大きい値で割る。1 を超えたら、良品どうしでは無かった違い。
"""
from __future__ import annotations

import cv2
import numpy as np

from .work import each

FEW = 5                                   # 良品がこれより少なければ、見ない
VIEW = 8                                  # 半分の細かさの画素：区画の幅（元の絵で 17 px）
LIGHT = .35                               # 明るさの違いは軽く、色あいの違いは重く見る（照り返しで動くのは、ほとんど明るさ）
TURN = np.float32([[LIGHT] * 3, [1.2247, 0, -1.2247], [-.7071, 1.4142, -.7071]]) / np.sqrt(3)
WIDE = 3., 6.                             # px：段差の性質をまとめる広さ
PRIOR = 4.                                # 場所ごとのばらつきに混ぜる、絵の全体のばらつき（良品の枚数として）
RIM = 4                                   # px：物の外との境から、これだけ内側を見る
GONE = 20.                                # 無くなった・現れたと言う色の遠さ
LEAST = 25                                # px：姿勢を測る、無くなった所の広さ
REACH, SWING = 30, 80                     # px・度：姿勢を探す広さ
MET = .7                                  # 重なりがこれより低ければ、「見当たらない」


def _soft(v, s):
    return cv2.GaussianBlur(np.float32(v), (0, 0), s)


def _box(v, n):
    return cv2.boxFilter(np.float32(v), -1, (n, n), borderType=cv2.BORDER_CONSTANT)


def _views(now, goods, see):
    """区画ごとの、一番似た良品との遠さ。良品の番では、自分を除いた残りと比べる：(今の絵, [良品…])"""
    h, w = see.shape
    half = lambda v: cv2.resize(np.float32(v), ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)       # noqa: E731
    put = lambda v: half(np.float32(_soft(np.where(see[..., None], v, 0), .8) @ (TURN.T if v.shape[-1] == 3 else np.eye(v.shape[-1], dtype=np.float32))))           # noqa: E731
    on = half(see)
    n = np.maximum(_box(on, VIEW + 1), .15)
    all_ = [*map(put, goods), put(now)]                       # 最後が、今の絵

    def beside(i):
        """i 番と、それより前の全部との遠さ"""
        out = np.full((i, *on.shape), np.inf, np.float32)
        for j in range(i):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    d = all_[i] - np.roll(all_[j], (dy, dx), (0, 1))
                    np.minimum(out[j], _box(np.einsum("ijk,ijk->ij", d, d) * on, VIEW + 1) / n, out=out[j])
        return out
    best = np.full((len(all_), *on.shape), np.inf, np.float32)
    for i, far in enumerate(each(beside, range(len(all_)))):
        for j, d in enumerate(far):
            np.minimum(best[i], d, out=best[i])
            if i < len(goods):                                # 今の絵は、良品どうしの物差しに入れない
                np.minimum(best[j], d, out=best[j])
    grow = lambda v: cv2.resize(np.sqrt(np.maximum(v, 0)), (w, h), interpolation=cv2.INTER_LINEAR)                # noqa: E731
    return grow(best[-1]), [grow(v) for v in best[:-1]]


def _steps(v, see, wide):
    """段差の性質 5 つ。どれも対数か割合なので、明るさが少し違っても同じ値になる"""
    v = np.float32(v)
    g = np.dstack([v.mean(-1), v[..., 0] - v[..., 1], v[..., 2] - v[..., 1]]) if v.shape[-1] == 3 else v
    n = np.maximum(_soft(see, wide), .05)
    even = lambda q: _soft(q * see, wide) / n                                                             # noqa: E731
    deep = lambda q: q if q.ndim == 3 else q[..., None]                                                   # noqa: E731
    s = [deep(g), *(deep(_soft(g, k)) for k in (.7, 1.4, 2.8))]
    fine, middle, broad = (even(((a - b) ** 2).sum(-1)) for a, b in zip(s, s[1:]))
    gx, gy = (deep(cv2.Sobel(s[1], cv2.CV_32F, *o, scale=1 / 8)) for o in ((1, 0), (0, 1)))
    xx, yy, xy = (even((p * q).sum(-1)) for p, q in ((gx, gx), (gy, gy), (gx, gy)))
    steep = xx + yy
    one_way = np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (steep + 4.)                                        # 1 向きがそろっている（まっすぐな縁）〜 0 ばらばら
    return np.stack([np.log(fine + 1), np.log(middle + 1), np.log(steep + 1), np.log(steep + 1) * (1 - one_way), np.log((fine + middle + 1) / (broad + 2))]).astype(np.float32)


def _rough(now, goods, see, core):
    """段差の性質が、良品の同じ場所からどれだけ離れているか：(今の絵, [良品…])"""
    see = np.float32(see)
    F = np.stack(each(lambda v: np.concatenate([_steps(np.where(see[..., None] > 0, v, 0), see, w) for w in WIDE]), [now, *goods]))
    x, F, k = F[0], F[1:], len(goods)
    mid = F.mean(0)
    apart = (F - mid) ** 2
    blur = lambda q: np.stack([_soft(v, 2.) for v in q])                                                  # noqa: E731
    total = blur(apart.sum(0))
    usual = np.median(total[:, core], 1)[:, None, None] / (k - 1)
    far = lambda f, m, v, n: np.sqrt(((f - m) ** 2 / ((v + PRIOR * usual) / (n + PRIOR) * (1 + 1 / n))).mean(0))       # noqa: E731
    return far(x, mid, total, k - 1), [far(F[i], (k * mid - F[i]) / (k - 1), np.maximum(total - blur(apart[i]) * k / (k - 1), 0), k - 1) for i in range(k)]


def _against(now, goods, core):
    """良品の一枚抜きで、その場所のまわりに出た一番大きい値の、何倍か"""
    top = cv2.dilate(np.max(goods, 0) * core, np.ones((9, 9), np.uint8))
    return now * core / np.maximum(top, np.median(top[core]))


def look(now: np.ndarray, goods: np.ndarray, use: np.ndarray) -> dict | None:
    """now 今の絵（高さ, 幅, 色）・goods 良品（枚, 高さ, 幅, 色。同じ場所と明るさに置いた物）・use 比べた所
    → times 良品どうしの違いの何倍か（眺めと段差の平均）・view・rough"""
    core = cv2.erode(np.uint8(use), np.ones((2 * RIM + 1,) * 2, np.uint8)) > 0
    if len(goods) < FEW or core.sum() < 400:
        return None
    view, rough = (_against(*got, core) for got in (_views(now, goods, use), _rough(now, goods, use, core)))
    return {"times": (view + rough) / 2, "view": view, "rough": rough}
