"""物の並び：縦横・一列・円に規則正しく並んだ物の、あるはずの場所を出す。そこに無い物・そこから外れた物が分かる。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEW = 4                      # これより少ない物では、並びの決まりが分からない
CIRCLE = 6                   # 円と言うには、これだけ要る
NEXT = .25                   # となりへの歩みの、この割合までのずれなら、同じ並びの上
FULL = .75                   # 並びの場所の、この割合より多くが埋まっていれば、規則正しい並びとみなす


@dataclass
class Order:
    how: str                 # 縦横・一列・円
    want: np.ndarray         # (数, 2) 一つずつの、あるはずの場所 [右, 下]
    gone: list               # 並びの中で、物の無い場所 [(右, 下)]
    usual: float             # px：ふだんのずれ
    pitch: float             # px：となりとの間隔


def find(at, shape, r=0.) -> Order | None:
    """真ん中の場所 at の並び。規則正しくなければ None。shape は絵の (高さ, 幅)、r は物の半径（絵の端で切れる場所は、無いと言わない）"""
    at = np.float64(at)
    if len(at) < FEW:
        return None
    inside = lambda q: r < q[0] < shape[1] - r and r < q[1] < shape[0] - r                                             # noqa: E731
    got = _grid(at) or _circle(at)
    if got:
        got.gone = [tuple(float(c) for c in q) for q in got.gone if inside(q)]
    return got


def _votes(at) -> tuple:
    """物どうしの向きと距離のうち、何度も出てくる物：(歩み, 別の向きの歩み か None, 間隔)"""
    d = (at[None] - at[:, None])[np.triu_indices(len(at), 1)]
    d = np.where(((d[:, 0] < -1e-9) | (np.abs(d[:, 0]) <= 1e-9) & (d[:, 1] < 0))[:, None], -d, d)
    far = np.hypot(*(at[None] - at[:, None]).transpose(2, 0, 1)) + np.eye(len(at)) * 1e9
    pitch = float(np.median(far.min(1)))
    near = lambda v: np.minimum(np.hypot(*(d - v).T), np.hypot(*(d + v).T)) < .15 * pitch                              # noqa: E731
    count, long = np.array([near(v).sum() for v in d]), np.hypot(*d.T)
    most = lambda k: k[np.lexsort((long[k], -count[k]))[0]]                                                            # noqa: E731
    mean = lambda k: np.mean([q if q @ d[k] > 0 else -q for q in d[near(d[k])]], 0)                                    # noqa: E731
    a = mean(most(np.flatnonzero(long < 1.6 * pitch)))
    side = np.flatnonzero((np.abs(d[:, 0] * a[1] - d[:, 1] * a[0]) > .42 * long * np.hypot(*a)) & (count >= max(2, .6 * len(at) ** .5)))                  # a と 25 度より開いた向き
    return a, mean(most(side)) if len(side) else None, pitch


def _grid(at) -> Order | None:
    """縦横・一列：真ん中の物から、となりへ歩いて番号を付け、番号 → 場所の、ゆるく曲がった面を当てはめる"""
    n = len(at)
    a, b, pitch = _votes(at)
    no = {int(np.argmin(np.hypot(*(at - at.mean(0)).T))): (0, 0)}
    steps = [(m, 0, a * m) for m in (1, -1, 2, -2)] + ([(0, m, b * m) for m in (1, -1, 2, -2)] if b is not None else [])
    todo = list(no)
    while todo:
        k = todo.pop(0)
        for i, j, v in steps:
            far = np.hypot(*(at - at[k] - v).T)
            q = int(far.argmin())
            if q not in no and far[q] < NEXT * np.hypot(*v) / max(abs(i), abs(j)):
                no[q] = (no[k][0] + i, no[k][1] + j)
                todo.append(q)
    have = set(no.values())
    if len(no) < max(FEW, .8 * n) or len(have) < len(no):
        return None
    who, cell = np.array(list(no)), np.float64(list(no.values()))
    two = b is not None and bool(np.ptp(cell[:, 1]) > 0)

    def T(x, y):
        return np.stack([np.ones_like(x), x] + [y] * two + [x * x] * (len(no) >= 8) + [x * y, y * y] * (two and len(no) >= 12), 1)
    co, off = _robust(T(*cell.T), at[who])
    usual = float(np.median(off)) / 1.1774 * np.sqrt(len(no) / max(1, len(no) - co.shape[0] / 2)) + .1
    if usual > .1 * pitch:
        return None
    lo, hi = cell.min(0).astype(int), cell.max(0).astype(int)
    cells = [(i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)]
    full = len(have) / len(cells)

    def between(i, j) -> bool:
        """同じ列の両どなり（二つ先まで）に、物があるか"""
        return any(any((i + s * p, j + s * q) in have for s in (1, 2)) and any((i - s * p, j - s * q) in have for s in (1, 2)) for p, q in ((1, 0), (0, 1)))
    gone = [c for c in cells if c not in have and (between(*c) or full >= .9)]
    if full < FULL and len(gone) > max(1, .1 * n):
        return None
    want = at.copy()
    want[who] = T(*cell.T) @ co
    return Order("縦横" if two else "一列", want, list(T(*np.float64(gone).T) @ co) if gone else [], usual, pitch)


def _circle(at) -> Order | None:
    """円：円を当てはめ、何等分した並びかを、数から上へ試す"""
    n, m = len(at), at.mean(0)
    if n < CIRCLE:
        return None
    q, W = at - m, np.ones(n)
    for _ in range(20):
        T = np.hstack([2 * q, np.ones((n, 1))])
        x, y, c = np.linalg.solve((T * W[:, None]).T @ T + 1e-9 * np.eye(3), (T * W[:, None]).T @ (q ** 2).sum(1))
        R = float(np.sqrt(max(c + x * x + y * y, 1e-9)))
        off = np.abs(np.hypot(*(q - [x, y]).T) - R)
        W = _weigh(off)
    way = np.arctan2(*(q - [x, y]).T[::-1])
    for N in range(n, n + max(2, n // 4) + 1):
        z, pitch = np.exp(1j * N * way), 2 * np.pi * R / N
        start = np.angle(np.median(z.real) + 1j * np.median(z.imag)) / N
        slot = np.rint((way - start) * N / (2 * np.pi)).astype(int)
        lean = np.abs(way - start - slot * 2 * np.pi / N) * R
        if max(np.median(lean), np.median(off)) < .06 * pitch and len(set(slot % N)) == n:
            put = lambda s: m + [x, y] + R * np.stack([np.cos(start + s * 2 * np.pi / N), np.sin(start + s * 2 * np.pi / N)], -1)          # noqa: B023, E731
            want = put(slot)
            return Order("円", want, [put(s) for s in range(N) if s not in set(slot % N)], float(np.median(np.hypot(*(at - want).T))) / 1.1774 + .1, float(pitch))
    return None


def _weigh(off) -> np.ndarray:
    """外れた物ほど軽くする重み"""
    return 1 / (1 + (off / (2.5 * (np.median(off) + 1e-3))) ** 2) ** 2


def _robust(T, y) -> tuple:
    """外れた物に引かれない当てはめ：(係数, 一つずつの外れ px)"""
    W = np.ones(len(T))
    for _ in range(20):
        co = np.linalg.solve((T * W[:, None]).T @ T + 1e-9 * np.eye(T.shape[1]), (T * W[:, None]).T @ y)
        off = np.hypot(*(y - T @ co).T)
        W = _weigh(off)
    return co, off
