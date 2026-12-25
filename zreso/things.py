"""物に番号を付けて測る。平面でも立体でも同じ計算。

番号は二つに分ける：
  場所の番号  画素（立体ならボクセル）の座標そのもの。計算で出るので、保存しない（space_id・place_of）
  物の番号    似た値でつながった群の番号。物が動けば、同じ番号が別の場所に移る

測る事は、互いに頼らない別々の数にする：大きさ・位置・濃さ・形（ウニ：真ん中から放射状に見た、縁までの割合）。
どれが変わったかを分けて言うため。誤差も一つずつ付ける。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .base import digits
from .work import median

SURE = 3.0                   # 誤差の何倍違えば、変わったと言うか
NEAR = 2                     # 画素：境の、この幅の中の違いは、物の出入りに数えない
LEAST = 12                   # 画素：これより小さい群は、となりに入れる


class ThingsError(ValueError):
    pass


def space_id(at, shape) -> np.ndarray:
    """座標 → 場所の番号"""
    return np.ravel_multi_index(tuple(np.asarray(at).T), shape)


def place_of(number, shape) -> np.ndarray:
    """場所の番号 → 座標"""
    return np.stack(np.unravel_index(number, shape), -1)


def _pairs(n: int):
    """となりどうしの切り出し（軸ごと）"""
    for k in range(n):
        yield (tuple(slice(None, -1) if j == k else slice(None) for j in range(n)), tuple(slice(1, None) if j == k else slice(None) for j in range(n)))


def noise_of(v: np.ndarray, see: np.ndarray | None = None) -> float:
    """雑音の標準偏差。二つ隣までの曲がり方だけを見るので、ゆるい明るさの傾きは入らない。"""
    out = []
    for k in range(v.ndim):
        a = np.moveaxis(v, k, 0)
        d = a[:-2] - 2 * a[1:-1] + a[2:]
        if see is not None:
            s = np.moveaxis(see, k, 0)
            d = d[s[:-2] & s[1:-1] & s[2:]]
        out.append(1.4826 * float(median(np.abs(d))) / np.sqrt(6) if d.size else 0.)
    return min(out)


def calm(v: np.ndarray, sigma: float, turns: int = 12) -> np.ndarray:
    """雑音だけをならす。値の近いとなりとだけ混ざるので、境はぼけない。"""
    out = v.astype(np.float32)
    first = 2.5 * sigma
    for t in range(turns):
        near = max(first * .85 ** t, 1. * sigma)                                   # ならすほど雑音は減るので、混ぜる相手を選ぶ
        add, wt = out.copy(), np.ones(out.shape, np.float32)
        for a, b in _pairs(out.ndim):
            d = out[b] - out[a]
            w = np.exp(-(d / near) ** 2)
            add[a] += w * out[b]
            wt[a] += w
            add[b] += w * out[a]
            wt[b] += w
        out = add / wt
    return out


def split(v: np.ndarray, miss: np.ndarray | None = None, sigma: float | None = None, apart: float = 5.) -> np.ndarray:
    """物の番号（1 から。0 は読めなかった所）。apart：濃さの違いが、雑音の何倍から別の群か。"""
    v = np.asarray(v, np.float32)
    see = np.ones(v.shape, bool) if miss is None else ~miss
    sigma = noise_of(v, see) if sigma is None else sigma
    span = float(np.ptp(v[see])) if see.any() else 0.
    if span == 0:
        return see.astype(np.int32)
    sigma = max(sigma, 1e-4 * span)
    c = calm(np.where(see, v, median(v[see])), sigma)
    # 芯：まわりとの差が小さい所。境のぼけを通って、別の物へつながらないように、境は後で分ける
    size = 3
    rough = ndimage.maximum_filter(c, size) - ndimage.minimum_filter(c, size)
    flat = see & (rough < 1.8 * sigma)
    lab, n = ndimage.label(flat)
    if n == 0:
        lab, n = ndimage.label(see)
        return lab.astype(np.int32)
    px = np.bincount(lab.ravel(), minlength=n + 1)
    small = px < LEAST
    small[0] = False
    lab[small[lab]] = 0
    # 残りは、いちばん値の近いとなりへ、外から一画素ずつ
    left = see & (lab == 0)
    own = c.copy()
    for _ in range(4 * max(v.shape)):
        if not left.any():
            break
        best, to, val = np.full(v.shape, np.inf, np.float32), lab.copy(), own.copy()
        for a, b in _pairs(v.ndim):
            for p, q in ((a, b), (b, a)):
                d = np.abs(c[p] - own[q])
                ok = left[p] & (lab[q] > 0) & (d < best[p])
                best[p][ok], to[p][ok], val[p][ok] = d[ok], lab[q][ok], own[q][ok]
        got = np.isfinite(best) & left
        if not got.any():
            break
        lab, own, left = to, np.where(got, val, own), left & ~got
    if left.any():                                            # 芯の無い、細かい所ばかりの島
        more, _ = ndimage.label(left)
        lab = np.where(left, more + lab.max(), lab)
    lab = np.unique(lab, return_inverse=True)[1].reshape(v.shape) + int(see.all() and lab.min() > 0)
    # 境で値の段が無い群どうしは、一つの群
    n = int(lab.max()) + 1
    I, J = [], []
    for a, b in _pairs(v.ndim):
        ok = (lab[a] != lab[b]) & (lab[a] > 0) & (lab[b] > 0)
        I.append(np.minimum(lab[a][ok], lab[b][ok]))
        J.append(np.maximum(lab[a][ok], lab[b][ok]))
    I, J = np.concatenate(I), np.concatenate(J)
    if len(I):
        core = np.where(flat, lab, 0)
        have = np.bincount(core.ravel(), minlength=n) > 0
        core = np.where(have[lab], core, lab)                 # 芯の無い群は、全体で
        have = np.flatnonzero(np.bincount(core.ravel(), minlength=n))
        mid = np.zeros(n)
        mid[have] = ndimage.median(c, core, have)
        keys, count = np.unique(I.astype(np.int64) * n + J, return_counts=True)
        p, q = keys // n, keys % n
        same = np.abs(mid[p] - mid[q]) < apart * sigma * .5
        g = connected_components(coo_matrix((np.ones(int(same.sum())), (p[same], q[same])), shape=(n, n)), directed=False)[1]
        lab = np.where(lab > 0, g[lab] + 1, 0)
    count = np.bincount(lab.ravel())
    count[0] = 0
    rank = np.zeros(len(count), np.int32)
    order = [k for k in np.argsort(-count, kind="stable") if count[k]]
    rank[order] = np.arange(1, len(order) + 1)
    return rank[lab]


def ways(n: int, dim: int) -> np.ndarray:
    """放射状の向き。平面は等しい角度で、立体は球の上にむらなく（フィボナッチの並べ方）。"""
    if dim == 2:
        t = 2 * np.pi * np.arange(n) / n
        return np.stack([np.sin(t), np.cos(t)], 1)
    if dim != 3:
        raise ThingsError("平面か立体だけです")
    k = np.arange(n) + .5
    z, t = 1 - 2 * k / n, np.pi * (1 + 5 ** .5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([z, r * np.sin(t), r * np.cos(t)], 1)


def measure(v: np.ndarray, lab: np.ndarray, no: int, sigma: float, spacing=None, rays: int | None = None) -> dict | None:
    """一つの物を測る。境の画素は「中と外が何割ずつか」で数えるので、画素より細かい大きさの違いが出る。"""
    dim = v.ndim
    gap = np.ones(dim) if spacing is None else np.asarray(spacing, float)
    where = ndimage.find_objects(np.asarray(lab == no, np.int8))[0]
    box = tuple(slice(max(0, s.start - 6), s.stop + 6) for s in where)
    m, x, other = lab[box] == no, v[box].astype(np.float64), lab[box]
    edge = any(s.start == 0 or s.stop == n for s, n in zip(where, v.shape))
    full = np.ones((3,) * dim, bool)
    core, wide, far = ndimage.binary_erosion(m, full), ndimage.binary_dilation(m, full, 2), ndimage.binary_dilation(m, full, 5)
    ring = far & ~wide & (other > 0)
    tiny = core.sum() < 8
    inside = x[m][x[m] >= np.quantile(x[m], .5)].mean() if tiny else x[core].mean()
    row = {"no": int(no), "px": int(m.sum()), "edge": edge, "notes": []}
    if ring.sum() < 8 or edge:
        size, err, frac = float(m.sum()), float(np.sqrt((m & ~core).sum()) + 1), m.astype(float)
        row["notes"].append("画像の端にかかっている。大きさは見えている分だけ" if edge else "まわりが見えない")
        out = np.nan
    else:
        out = float(median(x[ring]))
        near = np.abs(x[ring] - out) < 5 * sigma + .1 * abs(inside - out)
        even = float(near.mean())
        contrast = inside - out
        if tiny and sigma > 0:
            row["notes"].append("小さくて、中の値が確かでない")
        if even < .7 or abs(contrast) <= 2 * sigma:
            size, err, frac = float(m.sum()), float(np.sqrt((m & ~core).sum()) + .1 * (m & ~core).sum()), m.astype(float)
            row["notes"].append("まわりが一様でないので、画素の数で測った")
        else:
            out = float(x[ring][near].mean())
            contrast = inside - out
            frac = np.where(core, 1., np.where(wide, (x - out) / contrast, 0.))
            blurred = wide & ~core
            size = float(frac.sum())
            ni, no_ = max(int(core.sum()), 1), max(int((ring).sum() * even), 1)
            err = float(sigma / abs(contrast) * np.sqrt(blurred.sum() + blurred.sum() ** 2 * (1 / ni + 1 / no_)) + .001 * size)
            # 中の値と外の値の間に入らない画素が縁にあれば、そこは「中と外の混ざり」でなく別の物（輪郭線など）。割合で数えると、何倍にも、マイナスにもなる
            apart = np.abs(frac[blurred] - .5) > .75 + 4 * sigma / abs(contrast)
            if size <= 0 or apart.mean() > .05:
                size, err, frac = float(m.sum()), float(np.sqrt((m & ~core).sum()) + .1 * (m & ~core).sum()), m.astype(float)
                row["notes"].append("縁に、中とも外とも違う値（線など）があるので、画素の数で測った")
    if size != m.sum():                                       # 割合で数えた大きさと画素の数が大きく違うほど、となりの物の混ざりが疑わしい（線の切れ端など）
        err = float(np.hypot(err, max(0., .2 * (abs(size - m.sum()) - .5 * np.sqrt((wide & ~core).sum())))))
    at = np.indices(m.shape).reshape(dim, -1)
    w = np.clip(frac, 0, 1).ravel()
    mid = (at * w).sum(1) / w.sum()
    # 値の誤差：雑音の分と、「どこまでを中と数えるか」で変わる分。雑音の無い絵では、後の方だけが残る
    deep = ndimage.binary_erosion(core, full)
    lean = abs(float(x[deep].mean()) - inside) if deep.sum() >= 8 else .25 * float(x[core].std()) if not tiny else .5 * float(x[m].std())
    value_error = float(np.hypot(sigma / np.sqrt(max(core.sum(), 1)), lean)) + (0. if np.isnan(out) else .001 * abs(inside - out))
    row.update(size=round(size, 3), size_error=round(err, 3), at=[round(float(c + s.start), 3) for c, s in zip(mid, box)],
               value=digits(inside), value_error=digits(value_error, 5), around=None if np.isnan(out) else digits(out))
    if spacing is not None:
        unit = float(np.prod(gap))
        row["mm2" if dim == 2 else "mm3"] = [round(size * unit, 4), round(err * unit, 4)]
    across = lambda q: 2 * (q / np.pi) ** .5 if dim == 2 else 2 * (3 * q / 4 / np.pi) ** (1 / 3)                      # noqa: E731
    d = across(size)
    if spacing is not None:
        row["diameter_mm"] = round(across(size * float(np.prod(gap))), 4)
    row["diameter"], row["diameter_error"] = round(d, 4), round(err / size * d / dim, 4)       # 同じ大きさの円・球の直径
    row["urchin"] = _urchin(frac, mid, ways(rays or (72 if dim == 2 else 200), dim), gap)
    return row


def _urchin(frac, mid, u, gap) -> dict:
    """真ん中から見た、縁（中と外が半々の所）までの長さと、その平均に対する割合。割合は、拡大しても変わらない。"""
    u = u / np.linalg.norm(u * gap, axis=1, keepdims=True) * float(gap.min())                 # 間隔の違う立体でも、実寸で同じ向き
    far = float(np.linalg.norm(frac.shape)) / float(np.abs(u).max(1).min() or 1)
    t = np.arange(0, far, .25)
    p = mid[:, None, None] + u.T[:, :, None] * t[None, None]
    r = ndimage.map_coordinates(frac, p.reshape(len(mid), -1), order=1, mode="constant").reshape(len(u), -1)
    on = r >= .5
    last = np.where(on.any(1), on.shape[1] - 1 - on[:, ::-1].argmax(1), 0).clip(0, len(t) - 2)
    a, b = r[np.arange(len(u)), last], r[np.arange(len(u)), last + 1]
    long = (t[last] + .25 * np.clip((a - .5) / np.maximum(a - b, 1e-9), 0, 1)) * float(gap.min())
    mean = float(long.mean())
    return {"mean": round(mean, 4), "shares": [round(float(x), 4) for x in long / max(mean, 1e-9)]}


def _by_the_edge(n: int, lab: np.ndarray, own: np.ndarray, other: np.ndarray, room: float) -> bool:
    """その物の画素のほとんどが、もう一方の絵の NEAR 画素の中にある値で説明できるか（境の切れ方・輪郭線の切れ端の違い）"""
    where = ndimage.find_objects(np.asarray(lab == n, np.int8))
    if not where:
        return False
    box = tuple(slice(max(0, s.start - NEAR), s.stop + NEAR) for s in where[0])
    m, x, y = lab[box] == n, own[box], other[box]
    low, high = ndimage.minimum_filter(y, 2 * NEAR + 1), ndimage.maximum_filter(y, 2 * NEAR + 1)
    return float(((x >= low - room) & (x <= high + room))[m].mean()) > .8


def match(A: np.ndarray, B: np.ndarray, rows_a: list, rows_b: list, values: tuple | None = None) -> dict:
    """前の番号と今の番号の対応。{今の番号: 前の番号}、分かれた・くっついた・消えた・新しい。

    A・B は、位置と明るさを合わせた後の番号の絵（合わせるのは ledger.follow がする。合わせずに渡すと、ずれた分だけ「新しい」「消えた」が増える）。
    values に、同じ場所に置いた (前の値の絵, 今の値の絵) を渡すと、境の 2 画素の中だけの違いを edge_new・edge_gone に分ける。"""
    ia, ib = [r["no"] for r in rows_a], [r["no"] for r in rows_b]
    na, nb = np.bincount(A.ravel(), minlength=max(ia, default=0) + 1), np.bincount(B.ravel(), minlength=max(ib, default=0) + 1)
    both = np.zeros((len(ia), len(ib)))
    pa, pb = {n: k for k, n in enumerate(ia)}, {n: k for k, n in enumerate(ib)}
    keys, count = np.unique(np.stack([A.ravel(), B.ravel()]), axis=1, return_counts=True)
    for (p, q), c in zip(keys.T, count):
        if int(p) in pa and int(q) in pb:
            both[pa[int(p)], pb[int(q)]] = c
    cost = np.zeros_like(both)
    for i, r in enumerate(rows_a):
        for j, s in enumerate(rows_b):
            lap = both[i, j] / max(1, min(na[r["no"]], nb[s["no"]]))
            reach = .5 * (r["diameter"] + s["diameter"])
            way = float(np.linalg.norm(np.subtract(r["at"], s["at"]))) / max(reach, 1)
            grown = abs(np.log(max(r["size"], .5) / max(s["size"], .5)))
            tone = abs(r["value"] - s["value"]) / (abs(r["value"] - (r["around"] if r["around"] is not None else 0)) + 1e-9)
            cost[i, j] = (1 - lap) + .5 * way + .5 * grown + .5 * min(tone, 2) if lap > 0 or way < 2 else 99
    pairs = {}
    if cost.size:
        for i, j in zip(*optimize.linear_sum_assignment(np.minimum(cost, 2.5))):          # 組にできない相手は、どれも同じ重さ（tree の _pair と同じ）
            if cost[i, j] < 2.5:
                pairs[ib[j]] = ia[i]
    taken = set(pairs.values())
    parted = {b: ia[int(both[:, pb[b]].argmax())] for b in ib if b not in pairs and both.size and both[:, pb[b]].max() > .6 * nb[b] and rows_a[int(both[:, pb[b]].argmax())]["around"] is not None
              and abs(rows_a[int(both[:, pb[b]].argmax())]["value"] - rows_b[pb[b]]["value"]) < .3 * abs(rows_a[int(both[:, pb[b]].argmax())]["value"] - rows_a[int(both[:, pb[b]].argmax())]["around"])}
    joined = {a: ib[int(both[pa[a]].argmax())] for a in ia if a not in taken and both.size and both[pa[a]].max() > .6 * na[a] and rows_b[int(both[pa[a]].argmax())]["around"] is not None
              and abs(rows_b[int(both[pa[a]].argmax())]["value"] - rows_a[pa[a]]["value"]) < .3 * abs(rows_b[int(both[pa[a]].argmax())]["value"] - rows_b[int(both[pa[a]].argmax())]["around"])}
    out = {"pairs": pairs, "parted": parted, "joined": joined, "gone": [a for a in ia if a not in taken and a not in joined], "new": [b for b in ib if b not in pairs and b not in parted], "edge_gone": [], "edge_new": []}
    if values is not None:
        va, vb = values
        for new, edge, lab, own, other, rows in (("gone", "edge_gone", A, va, vb, rows_a), ("new", "edge_new", B, vb, va, rows_b)):
            for r in rows:
                if r["no"] in out[new] and _by_the_edge(r["no"], lab, own, other, .1 * abs(r["value"] - (r["around"] if r["around"] is not None else r["value"])) + 3 * r["value_error"]):
                    out[new].remove(r["no"])
                    out[edge].append(r["no"])
    return out


def changed(old: dict, new: dict, place_error: float = 0.) -> dict:
    """同じ番号の物の、前から今への変わり方。大きさ・位置・濃さ・形を別々に、誤差と一緒に。"""
    e = float(np.hypot(old["size_error"] / old["size"], new["size_error"] / new["size"]))
    grown = new["size"] / old["size"] - 1
    move = np.subtract(new["at"], old["at"])
    way = float(np.linalg.norm(move))
    way_error = float(np.hypot(place_error, np.hypot(old["diameter_error"], new["diameter_error"]))) + .02
    tone = new["value"] - old["value"]
    tone_error = float(np.hypot(old["value_error"], new["value_error"])) + 1e-9
    a, b = np.float64(old["urchin"]["shares"]), np.float64(new["urchin"]["shares"])
    say = []
    if old["edge"] or new["edge"]:                            # 端で切れた物の大きさと位置は、撮った範囲しだい
        grown, e, way, way_error, move = np.nan, np.nan, np.nan, np.nan, move * np.nan
    if abs(grown) > SURE * e:
        say.append("大きくなった" if grown > 0 else "小さくなった")
    if way > SURE * way_error:
        say.append("動いた")
    if abs(tone) > SURE * tone_error:
        say.append("値が上がった" if tone > 0 else "値が下がった")
    told = lambda x: None if np.isnan(x) else round(float(x), 3)                                                     # noqa: E731
    return {"say": say or ["変わったとは言えない"], "size": [told(100 * grown), told(100 * e)], "move": [told(m) for m in move], "move_length": [told(way), told(way_error)],
            "value": [round(tone, 4), round(tone_error, 4)], "shape": round(float(np.sqrt(np.mean((a - b) ** 2))), 4) if len(a) == len(b) else None}
