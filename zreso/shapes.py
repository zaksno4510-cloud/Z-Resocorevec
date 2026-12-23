"""正常（良品）の範囲から外れた形：どの正常な絵の、その近くのどこよりも、丸い影や線が強い所。

差で比べる方法（compare）は、物の場所がぴったり合う時に強い。人と人・一つずつ違う溶接のように、骨や模様の場所が違う物では、差がその違いに埋もれてしまう。ここでは、
  丸の強さ   どちらの向きにも曲がっている所への反応（線には反応しない）を、大きさごとに出す
  線の強さ   細長い窓を 16 の向きに当てた反応を、太さごと・向きごとに出す
  範囲       正常な絵の一枚ずつについて、近く（大きいほど広く）で一番強い反応を取り、全員の中の一番上を「正常の上限」とする。線は、向きごとに上限を持つ。
             溶接の縁のような強い線があっても、それを横切る割れや、隣の弱い割れが隠れない
  はみ出し   調べる絵の反応が、その上限を越えた分 ÷ その場所の雑音
  基準       正常な絵を一枚ずつ抜いて、残りの絵の範囲からどれだけはみ出すかを測る。正常な絵でも 1 枚に SURE か所ははみ出す高さを「確か」、MAYBE か所の高さを「候補」にする
場所を合わせるのは、おおよそでよい。値は 1 色。大きさは px の標準偏差で、丸い影の直径はその 2.8 倍ほど。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import fft, ndimage

SMALL, STEP, LARGE = 2.5, 1.55, 25       # px：一番小さい大きさ、次の大きさへの倍、一番大きい物は絵の長い辺の 1/25
ROAM = 6., 2.                            # px：「近く」の広さ ＝ 6 ＋ 2 × 大きさ（3+2s・6+1.5s・6+2.5s でも、ほぼ同じ成績）
SPARE = .1                               # 正常の上限の、この割合までの超え方は、範囲の中とみなす。元からある強い形（骨・リブの縁）は、絵の細かさや明るさ合わせの、わずかな違いでも数 % 変わる
EACH = .4                                # 大きさごとの物差し：正常な絵でも、1 枚にこの回数ははみ出す高さを 1 とする
SURE, MAYBE = .5, 2.                     # 1 枚あたりの、偶然のはみ出し
FEW = 4                                  # 正常な絵がこれより少なければ、範囲は作らない
ROUND = 2.83                             # 丸い影の直径 ÷ 反応が一番強い大きさ
THIN = 1.3, 2., 3.2                      # px：線の太さ（標準偏差）。ぼけと合わせて、幅 1〜8 px ほどの線
LONG = 4.                                # 線の窓の長さは、太さの何倍か（標準偏差で）
WAYS = 16                                # 線の向き
FAINT = .6                               # 線の候補の、下の限り
HALF = .5                                # 線の広がり：はみ出しが、この高さより上でつながっている所
SLIM = 2.5                               # 長さが幅のこの倍より短い物は、線と言わない


def sizes(shape) -> list:
    out = [SMALL]
    while out[-1] * STEP <= max(shape[:2]) / LARGE:
        out.append(out[-1] * STEP)
    return out


def respond(v: np.ndarray, s: float) -> np.ndarray:
    """丸の強さ（2, 高さ, 幅）：まわりより値が高い物・低い物。どちらの向きにも曲がっている所だけ。大きさ s（px）にそろえてあるので、大きさの違う物どうしでも比べられる"""
    q = cv2.GaussianBlur(v, (0, 0), s)
    one, two, way = np.float32([1]), np.float32([1, -2, 1]), np.float32([-.5, 0, .5])
    xx, yy, xy = (cv2.sepFilter2D(q, -1, a, b) for a, b in ((two, one), (one, two), (way, way)))
    mid, half = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    return s * s * np.maximum(np.stack([-(mid + half), mid - half]), 0)


def _rod(s, k, h, w) -> np.ndarray:
    """太さ s・長さ LONG × s、向き k の、明るい線に反応する窓（周波数の形）。合計は 0。1 画素ごとの雑音が 1 なら、答えの揺れも 1"""
    r = int(np.ceil(3 * LONG * s)) + 1
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    a = np.pi * k / WAYS
    t, n = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
    base = np.exp(-(t / (LONG * s)) ** 2 / 2 - (n / s) ** 2 / 2)
    g = base * (1 - (n / s) ** 2)
    g -= base * g.sum() / base.sum()
    big = np.zeros((h, w), np.float32)
    big[:2 * r + 1, :2 * r + 1] = g / np.sqrt((g ** 2).sum())
    return fft.rfft2(np.roll(big, (-r, -r), (0, 1)))


def _nearby(shape, along=None):
    """「近く」で一番強い値を取る関数（絵, 広さ px）→ 絵。along：帯のような物（溶接）の、帯の向き（右, 下）。帯にそった向きの場所には意味が無いので、端から端までを「近く」とみなす"""
    if along is None:
        return lambda q, r: cv2.dilate(q, np.ones((2 * r + 1,) * 2, np.uint8))
    h, w = shape
    x, y = (float(c) for c in along)
    if abs(x) >= abs(y):                                      # 帯にそった、列の番号
        line = np.arange(h)[:, None] - np.rint((np.arange(w) - w / 2) * y / x).astype(int)
    else:
        line = np.arange(w)[None] - np.rint((np.arange(h) - h / 2) * x / y).astype(int)[:, None]
    line -= line.min()
    order = np.argsort(line.ravel(), kind="stable")
    first = np.searchsorted(line.ravel()[order], np.arange(line.max() + 1))
    return lambda q, r: ndimage.maximum_filter1d(np.maximum.reduceat(q.ravel()[order], first), 2 * int(np.ceil(r / max(abs(x), abs(y)))) + 1, mode="nearest")[line]


def _tops(each) -> tuple:
    """正常な絵一枚ずつの、近くの最大（枚, 高さ, 幅）→ 全員の中の一番上から作る上限・自分が一番上だった時の上限（二番目から作る）・一番上は何枚目か"""
    best, second, who = np.full(each[0].shape, -np.inf, np.float32), np.full(each[0].shape, -np.inf, np.float32), np.zeros(each[0].shape, np.int16)
    for k, q in enumerate(each):
        up = q > best
        second = np.where(up, best, np.maximum(second, q))
        best = np.where(up, q, best)
        who[up] = k
    return (1 + SPARE) * best, (1 + SPARE) * second, who


def _lines(v, goods, off, noise, along) -> list:
    """線の、正常の上限からのはみ出し（雑音の何倍か）。太さごとに（調べる絵の (2, 高さ, 幅)、正常な絵を一枚ずつ抜いた時の (枚, 2, 高さ, 幅)、一番はみ出した向きの、正常の上限 (2, 高さ, 幅)）"""
    (h, w), n, near = v.shape, len(goods), _nearby(v.shape, along)
    pad = int(np.ceil(3 * LONG * THIN[-1])) + 1
    H, W = (fft.next_fast_len(q + 2 * pad, real=True) for q in (h, w))
    spectra = [fft.rfft2(np.pad(g, ((pad, H - h - pad), (pad, W - w - pad)), mode="symmetric")) for g in (v, *goods)]
    out = []
    for s in THIN:
        see = cv2.erode(np.uint8(~off), np.ones((2 * int(np.ceil(1.5 * s + .5 * LONG * s)) + 1,) * 2, np.uint8), borderValue=0) > 0
        roam = int(round(ROAM[0] + ROAM[1] * s))
        rods = [_rod(s, k, H, W) for k in range(WAYS)]
        run = lambda k: [fft.irfft2(q * rods[k % WAYS], (H, W))[pad:pad + h, pad:pad + w].astype(np.float32) for q in spectra]                        # noqa: E731
        wide = lambda R: [[near(e * sign, roam) for sign in (1, -1)] for e in R[1:]]                                                                    # noqa: E731
        mine, ours, most = np.zeros((2, h, w), np.float32), np.zeros((n, 2, h, w), np.float32), np.zeros((2, h, w), np.float32)
        now = run(0)
        belt = [wide(run(-1)), wide(now)]
        for k in range(WAYS):
            after = run(k + 1)
            belt.append(wide(after))
            for side, sign in enumerate((1, -1)):
                best, second, who = _tops([np.maximum(np.maximum(belt[0][r][side], belt[1][r][side]), belt[2][r][side]) for r in range(n)])      # 隣の向きまで見た上限
                over = (sign * now[0] - best) / noise
                up = over > mine[side]
                mine[side][up], most[side][up] = over[up], best[up]
                for r in range(n):
                    np.maximum(ours[r, side], (sign * now[r + 1] - np.where(who == r, second, best)) / noise, out=ours[r, side])
            now = after
            belt.pop(0)
        out.append((mine * see, ours * see, most))
    return out


def _strings(E, least) -> list:
    """least を超える、つながったはみ出しを、一本ずつ：（高さ, 向き, 広がりの場所（下, 右の切り出し）, 広がりの形, 一番強い所（右, 下））。E：（2, 高さ, 幅）、物差しで割った物"""
    out = []
    for side in (0, 1):
        lab, n = ndimage.label(E[side] > HALF, np.ones((3, 3)))
        if not n:
            continue
        tops = ndimage.maximum(E[side], lab, np.arange(1, n + 1))
        for k, (top, box) in enumerate(zip(tops, ndimage.find_objects(lab)), 1):
            if top > least:
                on = lab[box] == k
                y, x = np.unravel_index(int(np.where(on, E[side][box], 0).argmax()), on.shape)
                out.append((float(top), side, box, on, (x + box[1].start, y + box[0].start)))
    return sorted(out, key=lambda q: -q[0])


def _small(v, f):
    return v if f == 1 else cv2.resize(v, (v.shape[1] // f, v.shape[0] // f), interpolation=cv2.INTER_AREA)


def _peaks(m, near) -> np.ndarray:
    """山の（右, 下, 高さ）"""
    n = 2 * int(round(near)) + 1
    y, x = np.nonzero((m == cv2.dilate(m, np.ones((n, n), np.uint8))) & (m > 0))
    return np.column_stack([x, y, m[y, x]])


def _merge(lists) -> np.ndarray:
    """大きさの違う山（右, 下, 高さ, 大きさの番号, 向き, 半径）のうち、同じ物を指す物は、一番高い一つだけ残す。はっきりした物のすぐまわりにできる、弱い裾も落とす"""
    if not lists:
        return np.zeros((0, 6))
    p = np.concatenate(lists)
    p, keep = p[np.argsort(-p[:, 2])], []
    for q in p:
        if all((q[0] - k[0]) ** 2 + (q[1] - k[1]) ** 2 > max(8., q[5], k[5] if q[2] > .5 * k[2] else 2.2 * k[5]) ** 2 for k in keep):
            keep.append(q)
    return np.array(keep) if keep else np.zeros((0, 6))


def _at_rate(values, rate, n) -> float:
    """n 枚の正常な絵から出たはみ出し values（大きい順）で、1 枚あたり rate 回になる高さ"""
    v, k = np.sort(np.asarray(values, float))[::-1], rate * n
    if len(v) <= k:                                           # はみ出しが、その回数も無い：残りの山は 0 とみなす
        return float(np.interp(k, [len(v) - 1, len(v)], [v[-1], 0.])) if len(v) and k < len(v) else 0.
    i = int(k)
    return float(v[max(i - 1, 0)] * (1 - (k - i)) + v[i] * (k - i)) if i else float(v[0] * (1 + .5 * (1 - k)))


def beyond(v: np.ndarray, goods: np.ndarray, off: np.ndarray, kinds=("丸",), sure: float = SURE, maybe: float = MAYBE, twin: np.ndarray | None = None, twins: np.ndarray | None = None,
           along=None) -> tuple[list, dict] | None:
    """v：調べる絵（高さ, 幅）　goods：正常な絵たち（枚, 高さ, 幅。v の場所と明るさに重ねた物）　off：比べない所。
    along：帯のような物（溶接）の、帯の向き（右, 下）。帯にそった向きには、場所の意味が無いとみなす。
    戻り値（はみ出した所を強い順に, 使った決まり）。正常な絵が少なすぎる時は None。strength は「確か」の線の何倍か"""
    n = len(goods)
    if n < FEW:
        return None
    told = {"people": n, "shapes": list(kinds), "per_picture": sure, "maybe_per_picture": maybe}
    if off.all():
        return [], told
    v, goods = v.astype(np.float32), goods.astype(np.float32)
    if off.any():                                             # 見えない所は、一番近い見える所の値で埋める。段のままだと、その縁が形に見える
        near = tuple(ndimage.distance_transform_edt(off, return_distances=False, return_indices=True))
        v, goods = v[near], goods[(slice(None), *near)]
        twin, twins = None if twin is None else twin[near], None if twins is None else twins[(slice(None), *near)]
    fine = v - cv2.GaussianBlur(v, (0, 0), 1.)
    rough = np.sqrt(cv2.GaussianBlur(fine * fine, (0, 0), 12.))
    rough = np.maximum(rough, max(.2 * float(np.median(rough[~off])), 1e-6 * (float(np.abs(v).max()) + 1)))
    share, out = 1 / len(kinds), []                           # 偶然の数は、見る形の種類で分け合う
    for kind in kinds:
        rows, more = (_find_round(v, goods, off, rough, sure * share, maybe * share, twin, twins, along) if kind == "丸" else _find_lines(v, goods, off, rough, sure * share, maybe * share, along))
        out += rows
        told.update(more)
    return _once(out), told


def _once(rows) -> list:
    """同じ物を、丸としても線としても見つけた時は、一つにする。細長い物は線と言い、ほかは強い方"""
    keep = []
    for q in sorted(rows, key=lambda q: (q["shape"] != "線", -q["strength"])):
        x, y, w, h = q["box"]
        part = np.s_[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3]
        grown = cv2.dilate(q["where"][part].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if not any((grown & k["where"][part]).any() for k in keep):
            keep.append(q)
    return sorted(keep, key=lambda q: -q["strength"])


def _find_round(v, goods, off, rough, sure, maybe, twin, twins, along) -> tuple[list, dict]:
    every, mine, ours, units, n = sizes(v.shape), [], [[] for _ in goods], [], len(goods)
    for i, s in enumerate(every):
        f = max(1, int(s / 3))
        see = cv2.erode(np.uint8(~off), np.ones((2 * int(np.ceil(1.5 * s)) + 1,) * 2, np.uint8), borderValue=0) > 0
        see, noise = _small(see.astype(np.float32), f) > .99, _small(rough, f) / s
        roam, most = int(round((ROAM[0] + ROAM[1] * s) / f)), _nearby(see.shape, along)
        near, w = max(8, 1.4 * s) / f, max(3., 1.4 * s)
        G = [respond(_small(g, f), s / f) for g in goods]
        tops = [_tops([most(e[side], roam) for e in G]) for side in (0, 1)]
        own = [[(1 + SPARE) * most(q, roam) for q in respond(_small(g, f), s / f)] for g in (twin, *twins)] if twin is not None else None
        top = lambda side, m, r: m if own is None else np.maximum(m, own[r][side])                                             # noqa: E731
        found = lambda R, tops: [np.column_stack([(p[:, :2] + .5) * f - .5, p[:, 2], np.full((len(p), 3), [i, side, w])]) for side in (0, 1)      # noqa: E731
                                 for p in [_peaks(np.where(see, (R[side] - tops[side]) / noise, 0), near)]]
        loose = [found(e, [top(side, np.where(who == r, second, best), r + 1) for side, (best, second, who) in enumerate(tops)]) for r, e in enumerate(G)]
        unit = max(_at_rate(np.concatenate([p[:, 2] for q in loose for p in q]), EACH, n), 1.)
        units.append(unit)
        for q, into in ((found(respond(_small(v, f), s / f), [top(side, t[0], 0) for side, t in enumerate(tops)]), mine), *zip(loose, ours)):
            for p in q:
                p[:, 2] /= unit
                into.append(p)
    pooled = np.concatenate([_merge(q)[:, 2] for q in ours])
    line, low = (max(_at_rate(pooled, r, n), .3) for r in (sure, maybe))
    out = []
    for x, y, high, i, side, _ in _merge(mine):
        if high < min(low, line):
            break
        out.append(_describe(v, goods, off, x, y, high / line, int(side), every[int(i)]))
    return out, {"sizes_px": [round(s, 1) for s in every], "_line": line, "_units": units}


def _find_lines(v, goods, off, rough, sure, maybe, along) -> tuple[list, dict]:
    n, maps = len(goods), _lines(v, goods, off, rough, along)
    units = [max(_at_rate([q[0] for g in ours for q in _strings(g, 1.)], EACH, n), 1.) for _, ours, _ in maps]
    pooled = [q[0] for r in range(n) for q in _strings(np.max([ours[r] / u for (_, ours, _), u in zip(maps, units)], 0), FAINT)]
    line, low = (max(_at_rate(pooled, r, n), FAINT) for r in (sure, maybe))
    each = np.stack([mine / u for (mine, _, _), u in zip(maps, units)])
    out = []
    for high, side, box, on, (x, y) in _strings(each.max(0), FAINT):
        if high < min(low, line):
            break
        i = int(each[:, side, y, x].argmax())
        top = float(maps[i][2][side, y, x])
        where = np.zeros(v.shape, bool)
        where[box] = on
        where &= ~off
        part = np.s_[max(0, box[0].start - 12):box[0].stop + 12, max(0, box[1].start - 12):box[1].stop + 12]
        far = ndimage.distance_transform_edt(~where[part])
        ring, core = (far > 3) & (far <= 9) & ~off[part], where[part] & (each[i][side][part] > .6 * high)
        now = float(np.median(v[part][core])) if core.any() else float(v[y, x])
        was = float(np.median(v[part][ring])) if ring.any() else now
        thick = 2 * float(ndimage.distance_transform_edt(np.pad(where[part], 1)).max())
        ys, xs = np.nonzero(where)
        out.append({"shape": "線" if len(ys) > SLIM * thick * thick else "かたまり", "side": "高い" if side == 0 else "低い", "at": [x, y], "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1],
                    "px": len(ys), "strength": round(high / line, 2), "difference": round(now - was, 4), "was": round(was, 4), "now": round(now, 4),
                    "times_people": round(1 + high * units[i] * float(rough[y, x]) / top, 2) if top > 0 else None, "where": where})
    return out, {"widths_px": list(THIN), "_line_l": line, "_units_l": units}


def _describe(v, goods, off, x, y, strength, side, s) -> dict:
    """その場所の、形の大きさ・広さ・まわりとの差・正常な絵の上限との比"""
    h, w = v.shape
    r = int(np.ceil(9 * s)) + 4
    cx, cy = min(int(round(x)), w - 1), min(int(round(y)), h - 1)
    part = np.s_[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
    a, here = v[part], (cy - part[0].start, cx - part[1].start)
    mid = np.s_[max(0, here[0] - 2):here[0] + 3, max(0, here[1] - 2):here[1] + 3]
    steps = np.arange(-3, 4) / 2                              # 大きさを細かく変えて、反応が一番強い所を、放物線で出す
    maps = [respond(a, s * STEP ** q)[side] for q in steps]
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
    most = max(float(respond(g[wide], s)[side][near].max()) for g in goods)
    where = np.zeros(v.shape, bool)
    where[part] = grown
    where &= ~off
    where[cy, cx] = True
    ys, xs = np.nonzero(where)
    return {"shape": "丸", "side": "高い" if side == 0 else "低い", "at": [round(float(x), 1), round(float(y), 1)], "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1], "px": int(where.sum()),
            "strength": round(float(strength), 2), "difference": round(now - was, 4), "was": round(was, 4), "now": round(now, 4), "diameter_px": round(ROUND * float(best), 1),
            "times_people": round(float(tall[3]) / most, 2) if most > 0 else None, "where": where}
