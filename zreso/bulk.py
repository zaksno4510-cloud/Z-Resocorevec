"""立体の、増えた・消えた・大きくなった所の体積（mm³）を、画素より細かく、誤差と一緒に測る。考え方は平面（size）と同じ。

  差で測る   今 − 前 の差の立体では、変わらない血管や壁は消えている。くっついた物でも、変わった物だけが残る
  形         差に「今の玉 − 前の玉」（だ円の玉をぼかした形。濃さは同じ）を当てはめる。濃さは、今の立体（消えた物は前の立体）の、物の中とまわりの差から
  前の玉     呼吸で押される前の場所と形で描く。前を今の形に合わせた後で測ると、肺の伸び縮みまで、物の体積が変わったように見える
  大きい物   玉でない形もそのまま数えるため、体積＝差の合計 ÷ 中身の濃さ
  誤差は 1 標準偏差。雑音の量・隣どうしの雑音のつながり・ぼけの強さのあいまいさ・当てはめの残りから出す。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve
from scipy.special import erf

from .size import _solve
from .say import phrase


def _mad(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


LAG = (2, 4, 4)          # 画素：雑音のつながりを見る広さ（奥, たて, よこ）
MANY = 40                # 測るのは、強い順にここまで
SMALL = 3.2              # 半径がぼけのこの倍より小さければ、玉を当てはめる
MODEL = .015             # 当てはめる形そのもののあいまいさ（濃さに対する割合）
CLEAR = .4               # 誤差が答えのこの割合を超えたら、体積は「これ以下」とだけ言う
EGG = .25                # 軸ごとの太さの違い（対数、1 標準偏差）
EDGE = 1., 2.            # 画素：縁の鈍りを測る、ならしの強さ
POINTS = 6000            # 玉の当てはめに使う画素の上限


def ball(x, r):
    """半径 r の玉（濃さ 1）を、標準偏差 1 でぼかした時の、中心から x の所の値"""
    x = np.maximum(x, 1e-6)
    return .5 * (erf((r - x) / np.sqrt(2)) + erf((r + x) / np.sqrt(2))) - (np.exp(-(x - r) ** 2 / 2) - np.exp(-(x + r) ** 2 / 2)) / (np.sqrt(2 * np.pi) * x)


def draw(P, mid, axes, blur):
    """だ円の玉。P：場所（3, …。mm）、mid・axes・blur：中心・半径・ぼけ（3。mm）"""
    U = [(q - m) / b for q, m, b in zip(P, mid, blur)]
    x2 = sum(u * u for u in U) + 1e-12
    way = -.5 * np.log(sum((u * b / a) ** 2 for u, a, b in zip(U, axes, blur)) / x2)       # その向きの半径（対数）
    mean = float(np.mean(np.log(np.float64(axes) / blur)))                                 # 中心に近いほど、どの向きの縁もいっしょに効くので、平均の半径に寄せる
    t = x2 / (x2 + np.exp(mean))
    return ball(np.sqrt(x2), np.exp((1 - t) * mean + t * way))


def blur3(v, use, sigma, gap) -> tuple[np.ndarray, float]:
    """(ぼけの標準偏差 mm（奥, たて, よこ）, そのあいまいさ（割合）)。

    はっきりした縁を 2 通りの強さでならし、縁の鈍り方の比から、縁に直角な向きのぼけを出す。いろいろな向きの縁の答えを、奥とよこに分けて解く。
    断面ごとに測ると、断面をまたいで傾いた縁の分だけ、大きく出てしまう"""
    gap, side = np.float64(gap), np.float64([1, 1, 1]) / gap
    slabs = [slice(0, len(v))] if v.size < 3e7 else [slice(int(k), int(k) + 14) for k in np.linspace(0, len(v) - 14, 6)]
    got = []
    for cut in slabs:
        q, ok = v[cut].astype(np.float32), ndimage.binary_erosion(use[cut], np.ones((3, 7, 7), bool))
        grads = []
        for t in EDGE:
            w = ndimage.gaussian_filter(q, t)
            grads.append([ndimage.correlate1d(w, [-.5, 0, .5], axis=k) * float(side[k]) for k in range(3)])
        G = [np.sqrt(sum(d * d for d in g)) for g in grads]
        way = np.argmax([np.abs(d) for d in grads[0]], axis=0)                             # 縁の向き：一番近い軸の前後より高い所を、山とみなす
        top = np.zeros(q.shape, bool)
        for k in range(3):
            top |= (way == k) & (G[0] >= ndimage.maximum_filter1d(G[0], 3, axis=k))
        top &= ok & (G[0] > 8 * sigma * .2 * float(side.max()))
        top[:2] = top[-2:] = False
        at = np.flatnonzero(top)
        if len(at) > 20000:                                                                # はっきりした方から半分、その中からばらばらに
            g = G[0].ravel()[at]
            at = at[g >= np.quantile(g, .5)]
            at = np.random.default_rng(0).choice(at, min(len(at), 20000), replace=False)
        if not len(at):
            continue
        n = np.stack([d.ravel()[at] for d in grads[0]]) / G[0].ravel()[at]
        spot = np.stack(np.unravel_index(at, q.shape)).astype(np.float64)
        step = .75 / np.sqrt(((n * side[:, None]) ** 2).sum(0))                            # 画素で .75 ずつ、縁に直角に前後を見て、山の本当の高さを出す
        high, bend = [], []
        for g in G:
            l, c, r = (np.log(np.maximum(ndimage.map_coordinates(g, spot + m * step * n * side[:, None], order=1), 1e-9)) for m in (-1, 0, 1))
            curve = np.minimum(l + r - 2 * c, -1e-3)
            high.append(c - (r - l) ** 2 / (8 * curve))
            bend.append(np.abs(r - l) / -curve / 2)                                         # 山からのずれ（step の何倍か）
        good = (bend[0] < 1) & (bend[1] < 2.5)
        got.append(np.stack([*(n ** 2), high[0] - high[1]])[:, good])
    if not got or sum(q.shape[1] for q in got) < 60:
        return np.float64([max(1., .5 * gap[1] / gap[0]) * gap[0], gap[1], gap[2]]), .35
    *n2, tall = np.concatenate(got, 1)
    n2 = np.stack(n2)
    r2 = np.exp(2 * tall)
    one = (n2 * gap[:, None] ** 2).sum(0)                                                  # 縁に直角な向きの、1 画素の長さの 2 乗
    s2 = one * (EDGE[1] ** 2 - r2 * EDGE[0] ** 2) / np.maximum(r2 - 1, 1e-3) - (n2 ** 2 * gap[:, None] ** 2).sum(0) / 3        # 1/3：傾きの出し方（前後の画素の差）の分
    keep = (s2 > .04 * one) & (s2 < 9 * one)
    deep, flat, s2 = n2[0][keep], 1 - n2[0][keep], s2[keep]
    if (flat > .8).sum() < 30:
        return np.float64([max(1., .5 * gap[1] / gap[0]) * gap[0], gap[1], gap[2]]), .35
    X, k = np.column_stack([deep, flat]), None
    both = (deep > .5).sum() >= 30
    weight = 1 / one[keep]
    weight = weight * np.where(deep > .5, 1 / max(1, (deep > .5).sum()), 1 / max(1, (deep <= .5).sum()))
    if not both:
        X[:, 0] = 0
    w = weight.copy()
    for _ in range(40):                                                                    # 真ん中の値で決めるのと同じ、外れに強い解き方
        k = np.linalg.lstsq((X * w[:, None]).T @ X, (X * w[:, None]).T @ s2, rcond=None)[0]
        w = weight / np.maximum(np.abs(s2 - X @ k), .02 * float(np.median(s2)))
    wide = float(np.sqrt(max(k[1], .04 * gap[1] ** 2)))
    if not both:                                                                           # 奥を向いた縁が無い時：断面の厚みの分か、よこと同じ mm の、大きい方
        return np.float64([max(.3 * gap[0], wide), wide, wide]), .15
    return np.float64([np.sqrt(max(k[0], .04 * gap[0] ** 2)), wide, wide]), .08


def link3(z, clean) -> np.ndarray:
    """雑音のつながり：ずらした時の似かた。真ん中が 1"""
    ok = clean & (np.abs(z) < 5)
    q, m = np.where(ok, z, 0).astype(np.float32), ok.astype(np.float32)
    out = np.zeros([2 * k + 1 for k in LAG])
    cut = lambda d, n: (slice(max(0, -d), n - max(0, d)), slice(max(0, d), n - max(0, -d)))         # noqa: E731
    for d in np.ndindex(*out.shape):
        d = np.subtract(d, LAG)
        if tuple(d) > (0, 0, 0) or d[1] ** 2 + d[2] ** 2 > (LAG[1] + .5) ** 2:
            continue
        s = [cut(int(k), n) for k, n in zip(d, z.shape)]
        a, b = tuple(p[0] for p in s), tuple(p[1] for p in s)
        n = float((m[a] * m[b]).sum())
        c = float((q[a] * q[b]).sum()) / max(1., n)
        if abs(c) > 4 / np.sqrt(max(1., n)):                                              # 偶然の分は、つながりと呼ばない
            out[tuple(np.add(d, LAG))] = out[tuple(np.subtract(LAG, d))] = c
    return out / max(out[LAG], 1e-12)


def _through(w, link):
    """Σ w w' つながり（w：雑音 1 に直した重み（…, 奥, たて, よこ））"""
    return np.einsum("izyx,jzyx->ij", w, fftconvolve(w, link[None], "same", axes=(1, 2, 3)))


def _near(m, far, gap):
    """m から far（mm）までの所"""
    return ndimage.distance_transform_edt(~m, sampling=gap) <= far


def fit(D, P, Q, now, old, first, high, use, sd, link, vague=.12) -> dict | None:
    """差 D（箱の中）の、use の所に、今の玉 − 前の玉 を当てはめる。P・Q：箱の画素の、今の立体・前の立体での場所（mm）。now・old：ぼけ（mm）。どちらかの玉が無い時は None。
    first：(今の中心, 今の半径, 前の中心, 前の半径)、high：(濃さ, そのあいまいさ)、sd：雑音"""
    c1, r1, c0, r0 = first
    both = now is not None and old is not None
    lead, lead_at, lead_blur, sign = (c1, P, now, 1.) if now is not None else (c0, Q, old, -1.)
    size = np.log(r1 if now is not None else r0)
    start = [high[0], size, 0., 0., 1., 0., *lead] + ([*c0, np.log(r0 / r1)] if both else [])
    prior = {0: high, 1: (size, 1.), 2: (0., EGG), 3: (0., EGG), 4: (1., vague), **{6 + k: (float(lead[k]), 2.5 * np.exp(size) + 2.) for k in range(3)}}
    if both:
        prior.update({12: (-.1, .8), **{9 + k: (float(c0[k]), max(1.5, .5 * r1)) for k in range(3)}})
    at = np.flatnonzero(use)
    if len(at) < 60:
        return None
    few = len(at) > POINTS
    if few:
        at = np.random.default_rng(0).choice(at, POINTS, replace=False)
    lead_at, Q, D, noise = (v.reshape(-1, use.size)[:, at] for v in (lead_at, Q, D, np.hypot(sd, MODEL * high[0])))
    D, noise = D[0], noise[0]

    def model(p):
        egg = np.exp([2 * p[2] / 3, -p[2] / 3 + p[3] / 2, -p[2] / 3 - p[3] / 2])
        r, q = np.exp(np.clip(p[1], -3, 6)), max(p[4], .2)
        v = sign * draw(lead_at, p[6:9], r * egg, lead_blur * q)
        if both:
            v = v - draw(Q, p[9:12], r * np.exp(np.clip(p[12], -4, 3)) * egg, old * q)
        return p[0] * v + p[5]
    p, J, e = _solve(model, start, D, prior, noise, 25)
    n = D.size
    left = float((e[:n] ** 2).mean())
    if p[0] * high[0] <= 0:
        return None
    back = np.linalg.pinv(J.T @ J)
    if few:                                                                                # まばらに選んだ画素どうしは、雑音がつながっていない
        own = J[:n].T @ J[:n]
    else:
        wide = np.zeros((J.shape[1], use.size))
        wide[:, at] = J[:n].T
        own = _through(wide.reshape(-1, *use.shape), link)
    C = back @ (own + J[n:].T @ J[n:]) @ back * max(1., left)
    V = 4 / 3 * np.pi * np.exp(3 * p[1])
    one = np.zeros(len(p))
    one[1] = 3 * V
    err = lambda g: float(np.sqrt(max(0., g @ C @ g)))                                     # noqa: E731
    out = {"p": p, "left": left, "cost": float(e @ e), "high": float(p[0]), "body": [V, err(one)], "lead": p[6:9]}
    if both:
        W, two = V * np.exp(3 * p[12]), np.zeros(len(p))
        two[1] = two[12] = 3 * W
        out.update({"was": [W, err(two)], "change": [V - W, err(one - two)], "mate": p[9:12]})
    return out


class Bulks:
    """solid.compare の答えの一つずつに "volume" を足す"""

    def __init__(self, ref, test, off_ref, off_test, R, sig, use, marks, gr, gt, there):
        """ref・test：元のままの二つの立体（明るさは合わせておく）。R：重ねた後の差、sig：その雑音。there：今の場所（mm）→ 前の場所（mm）"""
        z, clean = np.where(use, R / sig, 0), use & (marks == 0)
        self.test, self.R, self.sig, self.use, self.marks, self.gap, self.there = test, R, sig * max(.3, _mad(z[clean][:: max(1, int(clean.sum()) // 500000)])), use, marks, np.float64(gt), there
        level = float(np.median(self.sig[use][:: max(1, int(use.sum()) // 200000)]))
        self.link = link3(np.where(use, R / self.sig, 0), clean)
        (self.now, v1), (self.old, v0) = (blur3(v, ~off, level * .7, np.float64(g)) for v, off, g in ((test, off_test, gt), (ref, off_ref, gr)))
        self.vague = max(v0, v1)

    def put(self, rows) -> None:
        for n, c in enumerate(sorted(rows, key=lambda c: -c["strength"])):
            if n >= MANY:
                c["volume"] = {"why": "違う所が多いので、強い順に測り、ここは測っていない"}
                continue
            try:
                got = self._one(c)
                if not np.isfinite(np.float64([q for v in got.values() if isinstance(v, list) for q in v] or [0.])).all():
                    got = {"why": "雑音のくせが強く、誤差を言えないので、体積も言わない"}
            except Exception as e:                                                        # 測る部品がどう転んでも、見つけた違いは必ず残す。理由は答えに書く
                got = {"why": phrase("測れなかった（{0}：{1}）", type(e).__name__, e)}
            c["volume"] = got

    def _box(self, mid, far):
        lo = np.maximum(0, np.floor((mid - far) / self.gap)).astype(int)
        hi = np.minimum(self.R.shape, np.ceil((mid + far) / self.gap).astype(int) + 1)
        box = tuple(slice(int(a), int(max(b, a + 1))) for a, b in zip(lo, hi))
        P = np.stack(np.meshgrid(*(np.arange(s.start, s.stop) * g for s, g in zip(box, self.gap)), indexing="ij"))
        return box, P, self.there(P.reshape(3, -1)).reshape(P.shape)

    def _one(self, c) -> dict:
        x, y, z, w, h, d = c["box"]
        g, b = self.gap, float(max(self.now.max(), self.old.max()))
        lo, hi = np.float64([z, y, x]) * g, np.float64([z + d - 1, y + h - 1, x + w - 1]) * g
        room, P, Q = self._box((lo + hi) / 2, (hi - lo) / 2 * 1.4 + 3.5 * b + 5 * g)
        m = self.marks[room] == c["no"]
        others = (self.marks[room] > 0) & ~m
        others &= ~_near(m, 1.5 * b, g)                                                    # すぐ隣の印は、同じ物の続きかもしれないので、数えに入れる
        D, use, sd = self.R[room].astype(np.float64) * 1., self.use[room], self.sig[room]
        B = self.test[room].astype(np.float64)
        A = B - D
        skip = ~use | ndimage.binary_dilation(others)
        calm = ~skip & ~_near(m, 2.2 * b, g)
        if calm.sum() < 30:
            return {"why": "まわりが見えない"}
        if (skip & _near(m, b, g)).sum() > .2 * m.sum():
            return {"why": "見えない所か、ほかの違いにかかっている"}
        put = lambda q: np.float64([(v * q).sum() / q.sum() for v in P])                       # noqa: E731
        solid = float(m.sum() * np.prod(g))
        # 出発点：違う所を囲む形が今の玉、そこから違う所を引いた残りが前の玉
        hull = self._hull(P[:, m].T, g)
        r_hull, r_solid = (float(np.cbrt(v * 3 / 4 / np.pi)) for v in (max(hull, solid), solid))
        mid = put(m)
        far = np.sqrt(((P - mid[:, None, None, None]) ** 2).sum(0))
        here = ~skip & ((far < r_hull + 2.2 * b + g.max()) | _near(m, 2.2 * b, g))
        tries = []
        for way, first in self._starts(c["kind"], mid, r_hull, r_solid, hull, solid, m, A, B, skip, b):
            c1, r1, c0, r0 = first
            now, old = (self.now if way != "消えた" else None), (self.old if way != "増えた" else None)
            c0 = self.there(np.float64(c0)[:, None])[:, 0]
            level = self._high(way, A, B, P, Q, first, c0, m, skip, sd, b)
            if level is None:
                continue
            for turn in range(2):
                got = fit(D, P, Q, now, old, (c1, r1, c0, r0), level, here, sd, self.link, max(.12, self.vague))
                if got is None:
                    break
                c1, r1 = (got["lead"], float(np.cbrt(got["body"][0] * 3 / 4 / np.pi))) if now is not None else (c1, r1)
                if way == "消えた":
                    c0, r0 = got["lead"], float(np.cbrt(got["body"][0] * 3 / 4 / np.pi))
                elif way == "変わった":
                    c0, r0 = got["mate"], float(np.cbrt(got["was"][0] * 3 / 4 / np.pi))
                new = self._high(way, A, B, P, Q, (c1, r1, c1, r0), c0, m, skip, sd, b)
                if new is None or abs(new[0] - level[0]) < .02 * abs(level[0]):
                    break
                level = new
            if got is None or abs(got["high"] - level[0]) > max(4 * level[1], .5 * abs(level[0])):
                continue                                                                  # 当てはめの濃さが、立体に写っている濃さと合わない。明暗か、物を取り違えている
            tries.append((got["cost"] + max(0., (abs(got["high"] - level[0]) / level[1]) ** 2 - 4), way, got))
        if not tries:
            return {"why": "玉の形に合わない"}
        lone = min((t for t in tries if t[1] != "変わった"), key=lambda t: t[0], default=None)
        pair = min((t for t in tries if t[1] == "変わった"), key=lambda t: t[0], default=None)
        # 前にも今にもある、と言うのは、前の立体にも今の立体にも、そこに物が見えている時だけ
        radius = lambda v: float(np.cbrt(v * 3 / 4 / np.pi))                                  # noqa: E731

        def seen(v, X, at, r, high):
            """v の、at を中心とする半径 r の所が、まわりより、濃さ high の何割だけ飛び出ているか"""
            x = np.sqrt(((X - at[:, None, None, None]) ** 2).sum(0))
            core, ring = ~skip & (x < max(.35 * r, .6 * float(g.max()))), ~skip & (x > r + 1.5 * b) & (x < r + 3 * b)
            return (float(np.median(v[core])) - float(np.median(v[ring]))) / high if core.any() and ring.sum() > 10 else 0.
        two = False
        if pair is not None:
            q = pair[2]
            two = seen(B, P, q["lead"], radius(q["body"][0]), q["high"]) > .35 and seen(A, Q, q["mate"], radius(q["was"][0]), q["high"]) > .35
            two = two and min(q["was"][0] - 2 * q["was"][1], q["body"][0] - 2 * q["body"][1]) > 0
            if two and lone is not None and lone[0] - pair[0] < 15:
                two = seen(*((A, P) if lone[1] == "増えた" else (B, Q)), lone[2]["lead"], radius(lone[2]["body"][0]), lone[2]["high"]) > .35
        if not two and lone is None:
            return {"why": "玉の形に合わない"}
        _, way, got = pair if two else lone
        return self._say(way, got, D, P, Q, m, skip, sd, b)

    def _say(self, way, got, D, P, Q, m, skip, sd, b) -> dict:
        extra = max(1., float(np.sqrt(got["left"])))
        V, e = got["body"]
        r = float(np.cbrt(V * 3 / 4 / np.pi))
        soft = lambda v, q: float(np.hypot(q, .02 * v))                                        # noqa: E731
        out = {"high": round(got["high"], 1), "left": round(got["left"], 2)}
        whole = None
        if r > SMALL * b:                                                                  # 大きい物は、玉でない形もそのまま数える
            whole = self._sum(D, P, Q, got, way, m, skip, sd, b)
        if way == "変わった":
            W, f = got["was"]
            change, slack = got["change"]
            if whole:
                change, slack = whole[0], float(np.hypot(whole[1], .02 * W))
            out.update({"now": [W + change if whole else V, soft(V, e)], "was": [W, soft(W, f)], "change": [change, max(slack, .015 * W)], "moved": round(float(np.sqrt(((self.there(got["lead"][:, None])[:, 0] - got["mate"]) ** 2).sum())), 2)})
            if e > CLEAR * V:
                out = {k: v for k, v in out.items() if k not in ("now", "was")} | {"why": "小さいか薄いので、丸ごとの体積は言えない"}
            return out
        v, s = (abs(whole[0]), whole[1]) if whole else (V, soft(V, e))
        if s > CLEAR * v:
            return {"why": "ぼけと同じくらい小さいか薄いので、大きさと濃さを分けられない", "most": round(v + 2 * s, 1)}
        none = [0., 0.]
        out.update({"now": [v, s], "was": none, "change": [v, s]} if way == "増えた" else {"now": none, "was": [v, s], "change": [-v, s]})
        return out

    @staticmethod
    def _hull(points, gap) -> float:
        """点を囲む凸の形の体積（mm³）"""
        from scipy.spatial import ConvexHull, QhullError
        if len(points) < 5:
            return 0.
        try:
            corner = np.concatenate([points + np.float64(s) * gap / 2 for s in np.ndindex(2, 2, 2)] + [points - gap / 2])
            return float(ConvexHull(corner[ConvexHull(corner).vertices]).volume)
        except QhullError:
            return 0.

    def _starts(self, kind, mid, r_hull, r_solid, hull, solid, m, A, B, skip, b):
        """当てはめの出発点を、いくつか"""
        rest = float(np.cbrt(max(hull - solid, .02 * hull + 1.) * 3 / 4 / np.pi))
        yield ("消えた" if kind == "消えた" else "増えた"), (mid, r_solid, mid, r_solid)
        # 前にも今にもある物：大きくなった・小さくなったの両方から始める。逆の方は、立体に写っている濃さと合わないので落ちる
        inner = max(rest, .5 * r_hull)
        yield "変わった", (mid, r_hull, mid, inner)
        yield "変わった", (mid, inner, mid, r_hull)
        # 殻の一部しか見えていない時：物の中心は、違う所の真ん中より内側にある
        for v, bigger in ((A, True), (B, False)):
            body = self._core(v, m, float(np.median((A if bigger else B)[m])), np.median((B - A)[m]) * (1 if bigger else -1), skip, b)
            if body is not None:
                at, size = body
                r, s = (float(np.cbrt(q * 3 / 4 / np.pi)) for q in (size, size + solid))
                yield "変わった", ((at, s, at, r) if bigger else (at, r, at, s))

    def _core(self, v, m, ground, high, skip, b):
        """違う所のすぐ内側にある、小さい方の立体での物。箱の外へ続くなら None"""
        lab, n = ndimage.label(((v - ground) * np.sign(high) > .6 * abs(high)) & ~skip)
        hit = np.bincount(lab[_near(m, b, self.gap)], minlength=n + 1)
        hit[0] = 0
        if not hit.any():
            return None
        body = lab == int(hit.argmax())
        if any(np.take(body, k, a).any() for a in range(3) for k in (0, -1)) or body.sum() < 4:
            return None
        at = np.stack(np.nonzero(body)).mean(1)
        return at * self.gap, float(body.sum() * np.prod(self.gap))

    def _high(self, way, A, B, P, Q, first, c0, m, skip, sd, b):
        """中身の濃さ：物の中（今の玉の中。消えた物は前の玉の中）と、物が来る前の同じ所（か、去った後の同じ所）の差"""
        c1, r1, _, r0 = first
        far1, far0 = (np.sqrt(((X - np.float64(k)[:, None, None, None]) ** 2).sum(0)) for X, k in ((P, c1), (Q, c0)))
        if way == "消えた" or (way != "増えた" and r1 < r0):
            v, other, in_, r, fall = A, B, far0, r0, draw(Q, c0, (r0,) * 3, self.old)         # fall：ぼけで薄まった分
        else:
            v, other, in_, r, fall = B, A, far1, r1, draw(P, c1, (r1,) * 3, self.now)
        core = ~skip & (in_ < max(.75 * r, .6 * float(self.gap.max())))
        bare = m & ~skip if way != "変わった" else ~skip & (in_ < r + .3 * b) & ((far0 if r1 >= r0 else far1) > min(r0, r1) + 1.2 * b)
        if core.sum() < 1:
            return None
        if bare.sum() < 3:
            bare = m & ~skip
        ground = float(np.median(other[bare]))
        share = np.maximum(fall[core], .2)
        top = float(np.median(v[core]))
        ring = ~skip & (in_ > r + 1.5 * b) & (in_ < r + 2.5 * b + 2 * float(self.gap[1]))
        if ring.sum() > 10:
            for _ in range(3):                                                            # 地：物のすぐ外の、壁や血管でない所。前の物の裾が混ざった値から始めて、寄せていく
                near = np.abs(v[ring] - ground) < np.abs(v[ring] - top)
                if near.mean() < .25:
                    return None                                                           # まわりも同じ濃さ。物ではなく、まわりそのもの（明暗を取り違えない）
                ground = float(np.median(v[ring][near]))
        high = float(np.median((v[core] - ground) / share))
        s = float(np.median(sd)) * .7
        near = float(np.sqrt((s / max(share.mean(), .2)) ** 2 * (1 / max(1., core.sum() / 4) + 1 / max(1., max(bare.sum(), ring.sum()) / 4))))
        spread = 1.4826 * float(np.median(np.abs((v[core] - ground) / share - high)))
        return high, float(np.hypot(near, max(.05 * abs(high), .5 * max(0., spread ** 2 - s ** 2) ** .5)))

    def _sum(self, D, P, Q, got, way, m, skip, sd, b):
        """差の合計 ÷ 中身の濃さ。戻り値 (増えた体積, 誤差)"""
        g, one = self.gap, float(np.prod(self.gap))
        lead_at = Q if way == "消えた" else P
        r = float(np.cbrt(got["body"][0] * 3 / 4 / np.pi))
        far = np.sqrt(((lead_at - got["lead"][:, None, None, None]) ** 2).sum(0))
        near = (_near(m, 1.8 * b, g) | (far < r + 1.8 * b)) & ~skip
        ring = ~skip & ~near & (far < r + 1.8 * b + 8 * g[1:].mean())
        if ring.sum() < 60:
            return None
        ground, high = float(D[ring].mean()), got["high"]
        total = float((D[near] - ground).sum())
        w = near - ring * (near.sum() / ring.sum())
        e = float(np.sqrt(max(0., _through((w * sd)[None], self.link)[0, 0]))) * one / abs(high)
        v = total * one / high
        p = got["p"]
        swell = 1.
        if way != "増えた":                                                                # 差の合計は、前の物を今の形に合わせた後の体積で数えている
            at = got["lead"] if way == "変わった" else P[:, np.unravel_index(int(far.argmin()), far.shape)[0], np.unravel_index(int(far.argmin()), far.shape)[1], np.unravel_index(int(far.argmin()), far.shape)[2]]
            step = 2. * np.eye(3)
            swell = abs(float(np.linalg.det((self.there(at[:, None] + step) - self.there(at[:, None] - step)) / 4.)))
            before = got["was"][0] if way == "変わった" else abs(v) * swell
            v -= before * (1 - 1 / swell)
        sure = .04 if way != "変わった" else .05                                              # 中身の濃さのあいまいさ
        return v, float(np.sqrt(e ** 2 + (sure * v) ** 2))
