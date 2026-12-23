"""正常（良品）の範囲から外れた形：どの正常な絵の、その近くのどこよりも、丸い影や線が強い所。

差で比べる方法（compare）は、物の場所がぴったり合う時に強い。人と人・一つずつ違う鋳物のように、骨や模様の場所が違う物では、差がその違いに埋もれてしまう。ここでは、
  形の強さ   丸い影への反応（線には反応しない）と、線への反応を、大きさごとに出す。二つの向きの曲がり方の、小さい方と、大きい方の余り
  範囲       正常な絵の一枚ずつについて、近く（大きいほど広く）で一番強い反応を取り、全員の中の一番上を「正常の上限」とする
  はみ出し   調べる絵の反応が、その上限を越えた分 ÷ その場所の雑音
  基準       正常な絵を一枚ずつ抜いて、残りの絵の範囲からどれだけはみ出すかを測る。正常な絵でも 1 枚に SURE か所ははみ出す高さを「確か」、MAYBE か所の高さを「候補」にする
場所を合わせるのは、おおよそでよい。値は 1 色。大きさは px の標準偏差で、丸い影の直径はその 2.8 倍ほど。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

SMALL, STEP, LARGE = 2.5, 1.55, 25       # px：一番小さい大きさ、次の大きさへの倍、一番大きい物は絵の長い辺の 1/25
ROAM = 6., 2.                            # px：「近く」の広さ ＝ 6 ＋ 2 × 大きさ（3+2s・6+1.5s・6+2.5s でも、ほぼ同じ成績）
EACH = .4                                # 大きさごとの物差し：正常な絵でも、1 枚にこの回数ははみ出す高さを 1 とする
SURE, MAYBE = .5, 2.                     # 1 枚あたりの、偶然のはみ出し
FEW = 4                                  # 正常な絵がこれより少なければ、範囲は作らない
ROUND = 2.83                             # 丸い影の直径 ÷ 反応が一番強い大きさ


def sizes(shape) -> list:
    out = [SMALL]
    while out[-1] * STEP <= max(shape[:2]) / LARGE:
        out.append(out[-1] * STEP)
    return out


def respond(v: np.ndarray, s: float, kind: str) -> np.ndarray:
    """形の強さ（2, 高さ, 幅）：まわりより値が高い物・低い物。大きさ s（px）にそろえてあるので、大きさの違う物どうしでも比べられる"""
    q = cv2.GaussianBlur(v, (0, 0), s)
    one, two, way = np.float32([1]), np.float32([1, -2, 1]), np.float32([-.5, 0, .5])
    xx, yy, xy = (cv2.sepFilter2D(q, -1, a, b) for a, b in ((two, one), (one, two), (way, way)))
    mid, half = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    if kind == "丸":                                          # どちらの向きにも曲がっている所だけ
        up, down = -(mid + half), mid - half
    else:                                                     # 一つの向きにだけ曲がっている所
        up, down = half - mid - np.abs(mid + half), mid + half - np.abs(mid - half)
    return s * s * np.maximum(np.stack([up, down]), 0)


def _small(v, f):
    return v if f == 1 else cv2.resize(v, (v.shape[1] // f, v.shape[0] // f), interpolation=cv2.INTER_AREA)


def _peaks(m, near) -> np.ndarray:
    """山の（右, 下, 高さ）"""
    n = 2 * int(round(near)) + 1
    y, x = np.nonzero((m == cv2.dilate(m, np.ones((n, n), np.uint8))) & (m > 0))
    return np.column_stack([x, y, m[y, x]])


def _merge(lists) -> np.ndarray:
    """大きさの違う山（右, 下, 高さ, 大きさの番号, 向き, 種類, 半径）のうち、同じ物を指す物は、一番高い一つだけ残す。はっきりした物のすぐまわりにできる、弱い裾も落とす"""
    if not lists:
        return np.zeros((0, 7))
    p = np.concatenate(lists)
    p, keep = p[np.argsort(-p[:, 2])], []
    for q in p:
        if all((q[0] - k[0]) ** 2 + (q[1] - k[1]) ** 2 > max(8., q[6], k[6] if q[2] > .5 * k[2] else 2.2 * k[6]) ** 2 for k in keep):
            keep.append(q)
    return np.array(keep) if keep else np.zeros((0, 7))


def _at_rate(values, rate, n) -> float:
    """n 枚の正常な絵から出たはみ出し values（大きい順）で、1 枚あたり rate 回になる高さ"""
    v, k = np.sort(np.asarray(values, float))[::-1], rate * n
    if len(v) <= k:                                           # はみ出しが、その回数も無い：残りの山は 0 とみなす
        return float(np.interp(k, [len(v) - 1, len(v)], [v[-1], 0.])) if len(v) and k < len(v) else 0.
    i = int(k)
    return float(v[max(i - 1, 0)] * (1 - (k - i)) + v[i] * (k - i)) if i else float(v[0] * (1 + .5 * (1 - k)))


def beyond(v: np.ndarray, goods: np.ndarray, off: np.ndarray, kinds=("丸",), sure: float = SURE, maybe: float = MAYBE) -> tuple[list, dict] | None:
    """v：調べる絵（高さ, 幅）　goods：正常な絵たち（枚, 高さ, 幅。v の場所と明るさに重ねた物）　off：比べない所。
    戻り値（はみ出した所を強い順に, 使った決まり）。正常な絵が少なすぎる時は None。strength は「確か」の線の何倍か"""
    n = len(goods)
    if n < FEW:
        return None
    if off.all():
        return [], {"people": n, "per_picture": sure, "maybe_per_picture": maybe, "sizes_px": []}
    v, goods = v.astype(np.float32), goods.astype(np.float32)
    if off.any():                                             # 見えない所は、一番近い見える所の値で埋める。段のままだと、その縁が形に見える
        near = tuple(ndimage.distance_transform_edt(off, return_distances=False, return_indices=True))
        v, goods = v[near], goods[(slice(None), *near)]
    fine = v - cv2.GaussianBlur(v, (0, 0), 1.)
    rough = np.sqrt(cv2.GaussianBlur(fine * fine, (0, 0), 12.))
    rough = np.maximum(rough, max(.2 * float(np.median(rough[~off])), 1e-6 * (float(np.abs(v).max()) + 1)))
    every, mine, ours, units = sizes(v.shape), [], [[] for _ in range(n)], []
    for i, s in enumerate(every):
        f = max(1, int(s / 3))
        see = cv2.erode(np.uint8(~off), np.ones((2 * int(np.ceil(1.5 * s)) + 1,) * 2, np.uint8), borderValue=0) > 0
        see, noise = _small(see.astype(np.float32), f) > .99, _small(rough, f) / s
        roam = int(round((ROAM[0] + ROAM[1] * s) / f))
        wide = np.ones((2 * roam + 1,) * 2, np.uint8)
        near, w = max(8, 1.4 * s) / f, max(3., 1.4 * s)
        a, G = _small(v, f), [_small(g, f) for g in goods]
        for t, kind in enumerate(kinds):
            B, each, tops = respond(a, s / f, kind), [respond(g, s / f, kind) for g in G], []
            for side in (0, 1):
                D = np.stack([cv2.dilate(e[side], wide) for e in each])
                best, who = D.max(0), D.argmax(0)
                D[who, *np.indices(who.shape)] = 0
                tops.append((best, D.max(0), who))
            found = lambda R, top: [np.column_stack([(p[:, :2] + .5) * f - .5, p[:, 2], np.full((len(p), 4), [i, side, t, w])]) for side in (0, 1)      # noqa: E731
                                    for p in [_peaks(np.where(see, (R[side] - top[side]) / noise, 0), near)]]
            loose = [found(e, [np.where(who == r, second, best) for best, second, who in tops]) for r, e in enumerate(each)]
            unit = max(_at_rate(np.concatenate([p[:, 2] for q in loose for p in q]), EACH, n), 1.)
            units.append(unit)
            for q, into in ((found(B, [top[0] for top in tops]), mine), *zip(loose, ours)):
                for p in q:
                    p[:, 2] /= unit
                    into.append(p)
    pooled = np.concatenate([_merge(q)[:, 2] for q in ours])
    line, low = (max(_at_rate(pooled, r, n), .3) for r in (sure, maybe))
    out = []
    for x, y, high, i, side, t, _ in _merge(mine):
        if high < min(low, line):
            break
        out.append(_describe(v, goods, off, x, y, high / line, int(side), kinds[int(t)], every[int(i)]))
    told = {"people": n, "per_picture": sure, "maybe_per_picture": maybe, "sizes_px": [round(s, 1) for s in every], "_line": line, "_units": units}
    return out, told


def _describe(v, goods, off, x, y, strength, side, kind, s) -> dict:
    """その場所の、形の大きさ・広さ・まわりとの差・正常な絵の上限との比"""
    h, w = v.shape
    r = int(np.ceil(9 * s)) + 4
    cx, cy = min(int(round(x)), w - 1), min(int(round(y)), h - 1)
    part = np.s_[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
    a, here = v[part], (cy - part[0].start, cx - part[1].start)
    mid = np.s_[max(0, here[0] - 2):here[0] + 3, max(0, here[1] - 2):here[1] + 3]
    steps = np.arange(-3, 4) / 2                              # 大きさを細かく変えて、反応が一番強い所を、放物線で出す
    maps = [respond(a, s * STEP ** q, kind)[side] for q in steps]
    tall = np.float64([m[mid].max() for m in maps])
    k = int(tall.argmax())
    bend = tall[k - 1] + tall[k + 1] - 2 * tall[k] if 0 < k < len(tall) - 1 else 0.
    best = s * STEP ** (steps[k] + (.25 * (tall[k - 1] - tall[k + 1]) / bend if bend < 0 else 0.))
    m = maps[k]
    spot = np.unravel_index(int(m[mid].argmax()), m[mid].shape)
    spot = spot[0] + mid[0].start, spot[1] + mid[1].start
    lab, _ = ndimage.label(m > .5 * m[spot])
    on = lab == lab[spot]
    far = ndimage.distance_transform_edt(~on)
    grown = far <= .55 * best                                                              # 反応の山の半分は、丸い影そのものより少し狭い
    ring = (far > 1.6 * best + 1) & (far <= 2.8 * best + 3) & ~off[part]
    now = float(np.median(a[on]))
    was = float(np.median(a[ring])) if ring.any() else now
    roam = int(round(ROAM[0] + ROAM[1] * s))
    pad = roam + int(4 * s)
    wide = np.s_[max(0, cy - pad):cy + pad + 1, max(0, cx - pad):cx + pad + 1]
    near = tuple(slice(max(0, c - roam) - q.start, c + roam + 1 - q.start) for c, q in zip((cy, cx), wide))
    most = max(float(respond(g[wide], s, kind)[side][near].max()) for g in goods)
    where = np.zeros(v.shape, bool)
    where[part] = grown
    where &= ~off
    where[cy, cx] = True
    ys, xs = np.nonzero(where)
    return {"shape": kind, "side": "高い" if side == 0 else "低い", "at": [round(float(x), 1), round(float(y), 1)], "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1], "px": int(where.sum()),
            "strength": round(float(strength), 2), "difference": round(now - was, 4), "was": round(was, 4), "now": round(now, 4), "diameter_px": round(ROUND * float(best), 1),
            "times_people": round(float(tall[3]) / most, 2) if most > 0 else None, "where": where}
