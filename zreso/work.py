"""手分け：同じ計算を、いくつかの物に別々に行う所を、CPU の数だけ並べて進める。答えの順番も中身も、一つずつ行った時と同じ。

並べる数は ZRESO_THREADS（無ければ OMP_NUM_THREADS、それも無ければ CPU の数。多くて 8）。1 なら並べない。
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_inside = threading.local()


def threads() -> int:
    for name in ("ZRESO_THREADS", "OMP_NUM_THREADS"):
        try:
            return max(1, int(os.environ[name]))
        except (KeyError, ValueError):
            pass
    return min(8, os.cpu_count() or 1)


ROOM = 8e6                               # 画素：絵ごとの重い計算（位置合わせなど）を並べる時、合わせてここまで。大きい絵を何枚も同時に扱うと、記憶が足りなくなる


def each(f, items, pixels: float = 0) -> list:
    """[f(x) for x in items] と同じ答え。手分けの中で、さらに手分けはしない。pixels：一つが絵を一枚まるごと扱う時の、その画素の数（大きい絵ほど、同時に進める数を減らす）"""
    items = list(items)
    n = min(threads(), len(items), max(1, int(ROOM / pixels)) if pixels else len(items))
    if n < 2 or getattr(_inside, "on", False):
        return [f(x) for x in items]

    def one(x):
        _inside.on = True
        return f(x)
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(one, items))


def median(v):
    """np.median(v) と同じ値（向きの指定なし）。並べ替えを一か所だけで済ませるので、数倍速い"""
    v = np.asarray(v)
    n = v.size
    if not n or v.dtype not in (np.float32, np.float64):
        return np.median(v)
    k = n // 2
    q = np.partition(v, k, axis=None)
    top = q[k:].max()
    if top != top:                                            # 数でない値が混ざっていれば、np.median と同じく、それを返す
        return top
    return q[k] if n % 2 else np.mean(np.array([q[:k].max(), q[k]]))


CUT = 4096                               # 画素：最小二乗の材料を、一度に作る数（CPU の手元の記憶に収まる大きさ）


def gather(terms, wt, e=None):
    """重みつき最小二乗の材料：(JᵀWJ, JᵀWe)。e を渡さなければ JᵀWJ だけ。J をまるごと持つと、画素の数 × 決める数だけの場所が要り、読み書きの待ちで何倍も遅くなるので、少しずつ作って足す。
    terms：画素の範囲 → J の列（決める数だけの並び）　wt：画素ごとの重み（0 以上）　e：残り"""
    S = right = 0.
    for at in range(0, len(wt), CUT):
        s = np.s_[at:at + CUT]
        root, w = np.sqrt(wt[s]), np.stack(terms(s))
        w *= root
        S = S + w @ w.T
        if e is not None:
            right = right + w @ (root * e[s])
    return S if e is None else (S, right)


def pulls(terms, we, area, parts: int):
    """区画ごとの JᵀWe（区画, 決める数）。we：重み × 残り　area：画素ごとの区画の番号"""
    out = 0.
    for at in range(0, len(we), CUT):
        s = np.s_[at:at + CUT]
        out = out + np.stack([np.bincount(area[s], q * we[s], parts) for q in terms(s)], 1)
    return out
