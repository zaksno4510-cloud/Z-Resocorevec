"""斜めから撮った分（パース）の直し：二枚の絵から、撮った向きの違いを計算し、前の絵を今の絵の向きに直す。

  探す      まず、目印（角や線の端のまわりの模様）どうしを結んで、大まかな向きを出す。目印の無い絵では、ずれ・回り・大きさの答えから始める
  詰める    小さい絵から順に、明るさの違いも同時に当てはめながら、8 つの数を画素より細かく詰める。変わった所の重みは下げる
  決める    雑音で説明できないほど良くなり、良くなった所が一か所だけでない時に限って使う。使った時は、何度傾いていたかを必ず書く

平らな面（板・壁・基板・紙）を撮った絵のための直し。奥行きのある物は、向きが変わると見える面そのものが変わるので、これでは合わない。
"""
from __future__ import annotations

import cv2
import numpy as np

from . import align as AL
from .work import each, gather, median, pulls

SIZES = .5, .58, .66, .76, .87, 1., 1.15, 1.32, 1.52, 1.75        # 前の絵の遠さ ÷ 今の絵の遠さの、総当たりの刻み（2 割の違いまでは、細かく詰める側が追いつく）
TURNS = -18., -12., -6., 0., 6., 12., 18.       # 度
STEEP = .45              # 奥行きの違いで、絵の端がこれより多く縮む・伸びる向きは探さない（平らな面でも、もう細かい所が写っていない）
TELL = .3                # px：いちばん大きく動く隅が、これより小さい傾きは、言わない
LAST = 40                # 最後に詰める回数の上限
TAKE = 40                # 目印が、これだけ同じ向きを言えば、始め方に使う
STILL = .2               # px：一つ手前の細かさで、元の答えとの違いがこれより小さければ、もう合っている（いちばん細かい段は、時間の 4 分の 3 を使う）


def _full(M) -> np.ndarray:
    return np.vstack([M, [0, 0, 1]]).astype(np.float64) if len(M) == 2 else np.float64(M)


def _spots(H, h, w):
    """今の絵の画素ごとの、前の絵での場所（右, 下）"""
    x, y = np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)[:, None]
    row = lambda q: q[0] * x + (q[1] * y + q[2])                                             # noqa: E731
    k = row(H[2])
    return np.float32(row(H[0]) / k), np.float32(row(H[1]) / k)


def _corners(H, h, w) -> np.ndarray:
    q = H @ np.float64([[0, w - 1, 0, w - 1], [0, 0, h - 1, h - 1], [1, 1, 1, 1]])
    return (q[:2] / q[2]).T


def _marks(a, b):
    """目印どうしを結んだ、今 → 前 の 3×3。無ければ None"""
    orb = cv2.ORB_create(3000, fastThreshold=8)
    (ka, da), (kb, db) = (orb.detectAndCompute(np.uint8(np.clip(g, 0, 1) * 255), None) for g in (a, b))
    if da is None or db is None or min(len(ka), len(kb)) < TAKE:
        return None
    pair = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2) if len(m) == 2 and m[0].distance < .8 * m[1].distance]
    if len(pair) < TAKE:
        return None
    P, Q = np.float32([kb[m.queryIdx].pt for m in pair]), np.float32([ka[m.trainIdx].pt for m in pair])
    H, ok = cv2.findHomography(P, Q, cv2.RANSAC, 3., maxIters=5000, confidence=.999)
    return H / H[2, 2] if H is not None and int(ok.sum()) >= TAKE and np.isfinite(H).all() else None


def _fair(H, a, b) -> bool:
    """人が撮れる向きか（裏返し・極端な傾き・極端な大きさは、間違い）"""
    h, w = b
    k = H[2] @ np.float64([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]])
    if (k <= 0).any() or k.max() / k.min() > (1 + STEEP) / (1 - STEEP):
        return False
    q = _corners(H, h, w)
    s = np.linalg.svd(np.column_stack([(q[1] + q[3] - q[0] - q[2]) / 2 / w, (q[2] + q[3] - q[0] - q[1]) / 2 / h]))[1] / min(a[1] / w, a[0] / h)
    return s.min() > .4 and s.max() < 2.5 and s.max() / s.min() < 1.6


def _light(W, T, w, x, y):
    """T ≒ (倍 ＋ 横の傾き・x ＋ 縦の傾き・y) × W ＋ 足し。撮る向きが変わると照明の当たり方も傾くので、絵の傾きと取り違えないよう、同時に当てはめる。戻り値は (W に合わせた値, 倍)"""
    S, right = gather(lambda s: (W[s], W[s] * x[s], W[s] * y[s], np.ones(len(W[s]))), w, T)
    k = np.linalg.solve(S + 1e-9 * w.sum() * np.eye(4), right)
    times = k[0] + k[1] * x + k[2] * y
    return times * W + k[3], times


def _refine(ref, test, ok_ref, ok_test, H, turns, first=0, fair=False):
    """8 つの数を詰める。戻り値 (H, 残り, 形の似かた, 8 つの数の共分散) か None"""
    h, w = test.shape
    c, r = np.float64([(w - 1) / 2, (h - 1) / 2]), max(h, w) / 2
    N = np.float64([[1 / r, 0, -c[0] / r], [0, 1 / r, -c[1] / r], [0, 0, 1]])               # 真ん中が 0、端が 1 の座標で解く
    y, x = np.mgrid[:h, :w]
    x, y = np.float32((x - c[0]) / r), np.float32((y - c[1]) / r)
    gx, gy = (cv2.Sobel(ref, cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1)))
    steep = cv2.GaussianBlur(gx * gx + gy * gy, (0, 0), 2.)
    dull = [AL._duller(g) for g in (ref, test)] if fair else None
    fine = None
    for turn in range(first, first + turns):
        slack = max(AL.SLACK, .6 ** turn)
        u, v = _spots(H, h, w)
        see = (cv2.remap(ok_ref, u, v, cv2.INTER_LINEAR, borderValue=0) > .99) & ok_test
        if see.sum() < max(200, .15 * see.size):
            return None
        at = np.flatnonzero(see)
        seen = lambda q: q.ravel().take(at).astype(np.float64)                             # noqa: E731, B023
        put = lambda q, way=cv2.INTER_LINEAR: seen(cv2.remap(q, u, v, way, borderMode=cv2.BORDER_REPLICATE))          # noqa: E731, B023
        if slack == AL.SLACK and fine is None:
            fine = AL.Fine(ref)
        W, X, Y = seen(fine(u, v)) if fine else put(ref, cv2.INTER_CUBIC), put(gx), put(gy)
        T, xs, ys, us, vs = (seen(q) for q in (test, x, y, u, v))
        fit, k = _light(W, T, np.ones_like(T), xs, ys)
        e = T - fit
        few = e[::max(1, len(e) // 20000)]
        mid = median(few)
        s = max(1.4826 * median(np.abs(few - mid)), AL.LEAST)
        e = e - mid
        wt = 1 / (1 + e * e / (9 * s * s + (3 * slack * k) ** 2 * (X * X + Y * Y))) ** 2
        rough = .5 * AL.FLAT * s * s                          # 雑音が作る傾きの 2 乗（前の絵の分だけ。たて・よこの合計）
        real = np.clip(1 - rough / np.maximum(put(steep), 1e-12), 1e-3, 1)       # のっぺりした所の傾きは、ほとんどが雑音が作った物。その分だけ、手がかりを割り引く
        wt *= real
        fit, k = _light(W, T, wt, xs, ys)
        e, W0 = T - fit, W
        if fair:                                              # 照明のゆるいむらを引いて詰める
            even, loose = AL._Even(see, W), (3 * slack * k) ** 2 * (X * X + Y * Y)
            for _ in range(2):
                even.weigh(wt, s)
                e = e - even(e)
                few = e[::max(1, len(e) // 20000)]
                s = max(1.4826 * median(np.abs(few - median(few))), AL.LEAST)
                wt = 1 / (1 + e * e / (9 * s * s + loose)) ** 2 * real
            even.weigh(wt, s)
            X, Y, W = X - even(X), Y - even(Y), W - even(W)
            e = e - even(e)
        # u = (P0·z) / (1 + g x + h y)。z = (x, y, 1)。今の H のまわりで、8 つの数の小さな動きへの傾き
        G = H @ np.linalg.inv(N)
        G = G / G[2, 2]
        d = G[2, 0] * xs + G[2, 1] * ys + 1
        A, B = k * X / d, k * Y / d
        # 細かさの違いも、いっしょに解く（ぼけの分を、ずれと読まない）。二枚の平均で。片方だけだと、その絵の雑音の分だけ、かたよる
        blur = median(k) * put(dull[0]) + seen(dull[1]) if fair else None

        def terms(s):
            p, q, a, b, i = xs[s], ys[s], A[s], B[s], W[s]
            far = a * us[s] + b * vs[s]
            return a * p, a * q, a, b * p, b * q, b, -far * p, -far * q, i, i * p, i * q, np.ones(len(p)), *((blur[s],) if fair else ())
        S, right = gather(terms, wt, e)
        many, size = len(S), np.sqrt(np.diag(S)) + 1e-12
        S, right = S / size / size[:, None], right / size
        q = gather(lambda s: (xs[s], ys[s], np.ones(len(xs[s])), -us[s] * xs[s], -us[s] * ys[s], -vs[s] * xs[s], -vs[s] * ys[s]), wt * rough / 2 * (k / d) ** 2)
        N0 = np.zeros((many, many))                           # 雑音の傾きの分だけ、手がかりが多く見えている。引かないと一歩が小さくなり、形の少ない絵では着く前に止まる
        for on, of in (([0, 1, 2, 6, 7], [0, 1, 2, 3, 4]), ([3, 4, 5, 6, 7], [0, 1, 2, 5, 6])):
            N0[np.ix_(on, on)] += q[np.ix_(of, of)]
        N0 = N0 / size / size[:, None]
        try:
            most = float(np.linalg.eigvals(np.linalg.solve(S + 1e-9 * np.eye(many), N0)).real.max())
            inv = np.linalg.inv(S - min(1., .9 / max(most, 1e-9)) * N0 + 1e-9 * np.eye(many))
        except np.linalg.LinAlgError:
            return None
        step = inv @ right / size
        G = G + np.float64([[step[0], step[1], step[2]], [step[3], step[4], step[5]], [step[6], step[7], 0]])
        was, H = _corners(H, h, w), G @ N
        H = H / H[2, 2]
        if not np.isfinite(H).all() or not _fair(H, ref.shape, test.shape):
            return None
        if slack == AL.SLACK and np.abs(_corners(H, h, w) - was).max() < .003:
            break
    area = np.minimum(((ys * r + c[1]) * AL.PARTS / h).astype(int), AL.PARTS - 1) * AL.PARTS + np.minimum(((xs * r + c[0]) * AL.PARTS / w).astype(int), AL.PARTS - 1)
    pull = pulls(terms, wt * e, area, AL.PARTS ** 2) / size                                      # 区画ごとの言い分の食い違い
    cov = [(q / size / size[:, None])[:8, :8] for q in (inv @ S @ inv * float((wt * e * e).sum() / wt.sum()) * 16, inv @ (pull.T @ pull) @ inv)]
    cw, ct = W0 - W0.mean(), T - T.mean()
    return H, e, float((cw * ct).sum() / (np.sqrt((cw ** 2).sum() * (ct ** 2).sum()) + 1e-12)), cov


def degrees(H, shape, ref_shape) -> float:
    """何度、傾けて撮ったか。レンズは、絵の長い辺の 1.2 倍の焦点距離とみなすので、目安"""
    h, w = shape
    f = 1.2 * max(h, w)
    K = np.float64([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    L = np.float64([[f, 0, (ref_shape[1] - 1) / 2], [0, f, (ref_shape[0] - 1) / 2], [0, 0, 1]])
    E = np.linalg.inv(L) @ H @ K
    E = E / np.linalg.norm(E[:, 0] + 0) if np.isfinite(E).all() else np.eye(3)
    n = np.cross(E[:, 0], E[:, 1])
    return float(np.degrees(np.arccos(np.clip(abs(n[2]) / (np.linalg.norm(n) + 1e-12), 0, 1))))


def _far(a, b, oa, ob, most: int) -> list:
    """撮った遠さ（大きさ）と回りを総当たりし、似ている置き方を、よく説明できる順に。小さい絵（長い辺 128 px ほど）で使う。

    見えている所だけで似かたを計算する（遠さが違うと、重なるのは一部だけになる）。山の高さは、似かたと重なった広さから出す、説明できた量"""
    (h, w), (h0, w0) = b.shape, a.shape
    n = 2 ** int(np.ceil(np.log2(max(h, w) * 2)))
    def even(v, m):                                          # 照明のむらを引く
        q = cv2.GaussianBlur(m, (0, 0), 10) + 1e-6
        return np.where(m > .5, v - cv2.GaussianBlur(v * m, (0, 0), 10) / q, 0).astype(np.float32)
    fa, fb = even(a, np.float32(oa > .99)), even(b, np.float32(ob))
    F = lambda v: np.fft.rfft2(v, (n, n))                                                  # noqa: E731
    Tm, T, T2 = F(np.float32(ob)), F(fb), F(fb * fb)

    def one(z):
        """その遠さで、回りを全部試した：[(説明できた量, 置き方)]"""
        out = []
        for t in TURNS:
            q = np.radians(t)
            k = z * min(w0 / w, h0 / h)
            A = np.float64([[k * np.cos(q), -k * np.sin(q)], [k * np.sin(q), k * np.cos(q)]])
            M = np.column_stack([A, np.float64([(w0 - 1) / 2, (h0 - 1) / 2]) - A @ [(w - 1) / 2, (h - 1) / 2]])
            soft = cv2.GaussianBlur(fa, (0, 0), .5 * np.sqrt(k * k - 1)) if k > 1.1 else fa
            m = np.float32(cv2.warpAffine(np.float32(oa > .99), M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > .99)
            W = cv2.warpAffine(soft, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) * m
            Wm, V, V2 = np.conj(F(m)), np.conj(F(W)), np.conj(F(W * W))
            many, sw, st, sww, stt, swt = (np.fft.irfft2(p, (n, n)) for p in (Wm * Tm, V * Tm, Wm * T, V2 * Tm, Wm * T2, V * T))
            ok = many > .15 * h * w
            c = np.where(ok, (swt - sw * st / np.maximum(many, 1)) / np.sqrt(np.maximum((sww - sw ** 2 / np.maximum(many, 1)) * (stt - st ** 2 / np.maximum(many, 1)), 1e-9)), 0)
            gain = np.where(c > 0, -np.log(1 - np.minimum(c, .9999) ** 2) * many, 0)
            for _ in range(2):
                y, x = (int(v) for v in np.unravel_index(int(gain.argmax()), gain.shape))
                top = float(gain[y, x])
                dy, dx = (v - n if v > n // 2 else v for v in (y, x))
                out.append((top, _full(M) @ np.float64([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]])))
                gain[np.ix_(np.arange(y - 5, y + 6) % n, np.arange(x - 5, x + 6) % n)] = 0
        return out
    out = [q for some in each(one, SIZES) for q in some]
    keep = []
    for _, H in sorted(out, key=lambda q: -q[0]):
        if all(np.hypot(*(_corners(H, h, w) - _corners(K, h, w)).T).max() > 6 for K in keep):
            keep.append(H)
        if len(keep) == most:
            break
    return keep


def _told(ra, tb, oa, ob, H, s) -> np.ndarray:
    """その置き方で、今の絵の画素ごとに、どれだけ説明できたか（2 × 対数尤度の差。見えない所は 0）。

    ありふれた明るさ（白い地など）が合っても少ししか、珍しい明るさが合えば多く数え、食い違えば引く。白に白が重なっただけの置き方を選ばないため"""
    h, w = tb.shape
    u, v = _spots(H, h, w)
    see = (cv2.remap(oa, u, v, cv2.INTER_LINEAR, borderValue=0) > .99) & ob
    out = np.zeros(tb.shape, np.float32)
    if see.sum() < max(100, .05 * see.size):
        return out
    k = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
    W = cv2.remap(cv2.GaussianBlur(ra, (0, 0), .5 * np.sqrt(k * k - 1)) if k > 1.1 else ra, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[see].astype(np.float64)
    y, x = np.nonzero(see)
    x, y, T = 2 * x / w - 1, 2 * y / h - 1, tb[see].astype(np.float64)
    wt = np.ones(len(x))
    for _ in range(4):
        fit, times = _light(W, T, wt, x, y)
        e = T - fit
        wt = 1 / (1 + ((e - median(e)) / (3 * s)) ** 2) ** 2
    if median(times) <= .1:                                # 白黒が逆・まったく合わない
        return out
    bins = 128
    p0 = np.histogram(tb[ob], bins, (0, 1))[0].astype(np.float64)
    p0 = cv2.GaussianBlur(p0[None], (0, 0), max(s * bins, .5), borderType=cv2.BORDER_REFLECT)[0]
    p0 = p0 / p0.sum() * bins + 1e-3                          # 今の絵で、その明るさがどれだけありふれているか
    usual = p0[np.clip((T * bins).astype(int), 0, bins - 1)]
    out[see] = 2 * np.log(.9 * np.exp(-.5 * (e / s) ** 2) / (s * np.sqrt(2 * np.pi)) / usual + .1)
    return out


def tilt(ref, test, miss_ref, miss_test, laid: AL.Laid) -> AL.Laid:
    """撮った向きと遠さを足した Laid（M が 3×3）。足しても良くならなければ、もらった laid をそのまま返す"""
    a, b = AL.one_tone(ref, miss_ref), AL.one_tone(test, miss_test)
    h, w = b.shape
    flat, off = _full(laid.M), [m | v for m, v in zip((miss_ref, miss_test), laid.vague or (False, False))]
    mark = _marks(a, b)
    ways = [flat] + ([mark] if mark is not None and _fair(mark, a.shape, b.shape) else [])
    sizes = [max(h, w)]
    while sizes[-1] > 1.5 * AL.COARSE:
        sizes.append(sizes[-1] / 2)
    for size in sizes[::-1]:
        s = min(1., size / max(h, w))
        small = lambda g: AL._shrink(g, (max(16, round(g.shape[1] * s)), max(16, round(g.shape[0] * s)))) if s < 1 else g                    # noqa: E731
        ra, tb = (cv2.GaussianBlur(small(g), (0, 0), 1.) for g in (a, b))
        oa, ob = small((~off[0]).astype(np.float32)), small((~off[1]).astype(np.float32)) > .99
        to = lambda g, p: np.float64([[p.shape[1] / g.shape[1], 0, .5 * p.shape[1] / g.shape[1] - .5], [0, p.shape[0] / g.shape[0], .5 * p.shape[0] / g.shape[0] - .5], [0, 0, 1]])      # noqa: E731
        U, V = to(a, ra), to(b, tb)                           # 元の絵の画素 → 小さい絵の画素（画素の真ん中どうし）
        starts = [U @ H @ np.linalg.inv(V) for H in ways]
        if size == sizes[-1]:
            starts += _far(ra, tb, oa, ob, 6)
        got = [g for g in each(lambda H: _refine(ra, tb, oa, ob, H, 15), starts, tb.size) if g]               # noqa: B023
        if not got:
            return laid
        sd = max(min(1.4826 * float(median(np.abs(g[1]))) for g in got), AL.LEAST)
        good = [float(_told(ra, tb, oa, ob, g[0], max(sd, AL.FINE)).sum()) for g in got]
        order = sorted(range(len(got)), key=lambda k: -good[k])
        keep = [k for i, k in enumerate(order[:2 if size != sizes[0] else 1]) if i == 0 or good[k] > .5 * good[order[0]]]
        got = [got[k] for k in keep]
        ways = [np.linalg.inv(U) @ g[0] @ V for g in got]
        ways = [H / H[2, 2] for H in ways]
        if len(sizes) > 1 and size == sizes[1] and laid.how != "確かめられない" and np.hypot(*(_corners(ways[0], h, w) - _corners(flat, h, w)).T).max() < STILL:
            return laid
    fine = [cv2.GaussianBlur(small(AL.one_tone(v, m, cut=False)), (0, 0), 1.) for v, m in ((ref, miss_ref), (test, miss_test))]
    g = _refine(*fine, oa, ob, got[0][0], LAST, 8, True) or got[0]              # 良い方だけを、最後まで詰める（形の少ない絵では、なかなか止まらない）
    if a.shape == b.shape and AL.torn(*fine, oa, ob, g[0], flat):
        return laid
    return _choose(ra, tb, oa, ob, a, laid, flat, g[0], g, sd, (h, w))


def _not_flat(H, h, w) -> float:
    """ずれ・回り・大きさだけでは表せない分（四隅で、px）。これが小さければ、斜めではなく、回っただけ"""
    q = _corners(H, h, w) @ np.array([1, 1j])
    p = np.array([0, w - 1, 0, w - 1]) + 1j * np.array([0, 0, h - 1, h - 1])
    p, q = p - p.mean(), q - q.mean()
    return float(np.abs(q - (p.conj() @ q) / (np.abs(p) ** 2).sum() * p).max())


def _choose(ra, tb, oa, ob, a, laid, flat, H, g, sd, shape):
    h, w = shape
    s, lost = max(sd, AL.LEAST), laid.how == "確かめられない"
    better = _told(ra, tb, oa, ob, H, s) - _told(ra, tb, oa, ob, flat, s)
    n = AL.PARTS
    cells = cv2.resize(better, (n, n), interpolation=cv2.INTER_AREA) * better.size / n ** 2 / 16
    gain = float(cells.sum())
    one = float(cv2.filter2D(cells, -1, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT).max())
    move = float(np.hypot(*(_corners(H, h, w) - _corners(flat, h, w)).T).max())
    # 8 つの数の誤差から、重なっている所の端の誤差
    c0, r = np.float64([(w - 1) / 2, (h - 1) / 2]), max(h, w) / 2
    base = (H @ np.float64([*c0, 1]))[2]
    worst = 0.
    for px, py in ((px, py) for px in np.linspace(0, w - 1, 9) for py in np.linspace(0, h - 1, 9)):
        p = H @ np.float64([px, py, 1])
        d, (u, v) = p[2] / base, p[:2] / p[2]
        if not (0 <= u < ra.shape[1] and 0 <= v < ra.shape[0]):
            continue
        x, y = (px - c0[0]) / r, (py - c0[1]) / r
        J = np.float64([[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]) / d
        worst = max(worst, max(np.sqrt(max(np.trace(J @ q @ J.T), 0)) for q in g[3]))
    worst = float(worst)
    if move < max(TELL, AL.SURE * worst) or lost and worst > 3 * AL.LOST or g[2] < AL.LIKE or (not lost and (gain < 24 or gain - one < .2 * gain)):
        return laid
    return AL.Laid(H, "重ねた", worst, g[2], slack=laid.slack, lean=lean(H, shape, a.shape, move, worst), vague=laid.vague)


def lean(H, shape, ref_shape, move=None, worst=0.) -> dict:
    """斜めの分まで含む重ね方の、絵の真ん中でのずれ・回り・大きさと、傾き。shape・ref_shape：今の絵と前の絵の (高さ, 幅)。move：傾きを直して、いちばん動いた隅の px"""
    h, w = shape
    c = np.float64([(w - 1) / 2, (h - 1) / 2, 1])
    q = H @ c
    J = (H[:2, :2] - np.outer(q[:2] / q[2], H[2, :2])) / q[2]
    bent = _not_flat(H, h, w)
    return {"shift": [round(float(v), 3) for v in q[:2] / q[2] - c[:2] * (np.float64(ref_shape[::-1]) - 1) / (np.float64([w, h]) - 1)],
            "size": round(float(np.sqrt(abs(np.linalg.det(J)))), 5), "turn": round(float(np.degrees(np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1]))), 4),
            **({"tilt_deg": round(degrees(H, shape, ref_shape), 1), "tilt_px": round(bent if move is None else move, 2)} if bent > max(TELL, AL.SURE * worst) else {})}
