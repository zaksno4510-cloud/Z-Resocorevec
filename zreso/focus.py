"""ぼけ合わせ：二枚の絵の、写っている細かさの違い（撮った遠さ・ピントの違い）を測り、細かい方を粗い方にそろえる。

遠くから撮った絵には、細かい模様が写っていない。そのまま比べると、近くから撮った絵の縁や細い線が、全部「違い」に見える。
粗い絵を細かくする事はできない（写っていない物は、作り出さない）ので、細かい方を同じだけぼかして比べる。ぼかした量は、答えに書く。

縁が合わない理由は、ぼけだけではない。照明のむらでも、位置の残りでも、縁に差が出る。ぼけだけで説明しようとすると、その分まで「ぼけ」と読む。
だから、三つを一度に解き、ほかの二つで説明できない分だけを、ぼけのせいにする。
"""
from __future__ import annotations

import cv2
import numpy as np

EDGE = 300                # 縁の画素がこれより少なければ、言わない
LEAST = .4                # px：これより小さいぼけは、そろえない（置き直すだけでも、このくらいは変わる）
SURE = 3.                 # 読みの ± の何倍を超えたら、ぼけていると言うか
MOST = 2.5                # px：これより大きいぼけは、ぼけの違いとみなさない
MANY = 8000               # 縁の画素を、いくつまで使うか（平らな所は、その半分）
ASIDE = 4., 5.            # px：物差しにする縁の形を、縁に沿ってどれだけ離れた所から取るか
NODES = 4                 # 照明のむらを表す網：絵の長い辺を、いくつに分けるか
SWAY = .1                 # 網のとなりどうしの、ありそうな曲がり（明るさの幅に対して）
STEP = .5                 # px²：ぼけの向きの差を測る、ぼかしの足し分
SOFT = 4.                 # px²：明るさの倍を量る物差しの、なまし方
STARTS = 0., 2., -2.      # px²：出発点
BLOCK = 8                 # 読みの ± を測る時、絵の長い辺をいくつの組に分けるか


def blur(v: np.ndarray, t: float) -> np.ndarray:
    """広がりが、ちょうど t px² だけ増える、ぼかし"""
    if t < 1e-3:
        return v
    if t >= .5:
        return cv2.GaussianBlur(v, (0, 0), float(np.sqrt(t)))
    far = (3 * t * t - t) / 24                                # 画素の場所で値を拾った普通のガウスは、t が .3 より小さいと、ほとんど何もしない。広がり（2 次と 4 次）が合うように、5 つの重みを決める
    near = t / 2 - 4 * far
    w = np.float64([far, near, 1 - 2 * (near + far), near, far])
    return cv2.sepFilter2D(v, -1, w, w, borderType=cv2.BORDER_REFLECT_101)


def soften(v: np.ndarray, miss: np.ndarray, sigma: float) -> np.ndarray:
    """見えない所を混ぜずに、ぼかす"""
    if not miss.any():
        return blur(v, sigma ** 2).reshape(v.shape)
    see = blur((~miss).astype(np.float32), sigma ** 2)
    q = blur(np.where(miss[..., None] if v.ndim == 3 else miss, 0, v).astype(np.float32), sigma ** 2).reshape(v.shape)
    out = q / np.maximum(see[..., None] if v.ndim == 3 else see, 1e-3)
    return np.where(miss[..., None] if v.ndim == 3 else miss, v, out).astype(np.float32)


def bumps(n: int, far: float) -> np.ndarray:
    """なだらかな山を並べた基底（場所, 節）。3 次の B スプライン"""
    k = int(np.ceil((n - 1) / far)) + 3
    q = np.abs(np.arange(n) / far - (np.arange(k)[:, None] - 1))
    return np.where(q < 1, 2 / 3 - q * q + q ** 3 / 2, np.where(q < 2, (2 - q) ** 3 / 6, 0)).T


class _Reader:
    """前の絵 A と今の絵 b の差を、照明（場所でゆるく変わる倍と足し）・位置の残り（平行・回り・大きさ・ゆがみ）・ぼけに、一度に分ける"""

    def __init__(self, A, b, at, edge):
        h, w = A.shape
        self.A, self.b, self.at, self.edge, far = A, b, at, edge, max(h, w) / NODES
        y, x = at // w, at % w
        X, Y = bumps(w, far), bumps(h, far)
        self.net = (Y[y][:, :, None] * X[x][:, None, :]).reshape(len(at), -1)
        self.u, self.v, self.one = 2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1, np.ones(len(at))
        ny, nx = Y.shape[1], X.shape[1]
        step = lambda k, n: np.diff(np.eye(k), n, axis=0)                                                 # noqa: E731
        D = np.concatenate([np.kron(np.eye(ny), step(nx, 2)), np.kron(step(ny, 2), np.eye(nx)), np.sqrt(2) * np.kron(step(ny, 1), step(nx, 1))])
        self.stiff = D.T @ D + .03 * np.eye(nx * ny)
        self.size = [float(np.std(v.ravel()[at])) + 1e-9 for v in (A, b)]
        # 縁の走る向き（二枚の、濃さの坂の向きから）。縁の形の物差しは、縁に沿って少し離れた所から取る。
        # 同じ画素から取ると、その画素の雑音が、物差しと差の両方に入って、必ず「ぼけ」の側へ組む
        xx = yy = xy = 0
        for v, s in zip((A, b), self.size):
            q = cv2.GaussianBlur(v / s, (0, 0), 1.2)
            gx, gy = (cv2.Sobel(q, cv2.CV_32F, *o) for o in ((1, 0), (0, 1)))
            xx, yy, xy = xx + gx * gx, yy + gy * gy, xy + gx * gy
        xx, yy, xy = (cv2.GaussianBlur(q, (0, 0), 1.5).ravel()[at] for q in (xx, yy, xy))
        turn = .5 * np.arctan2(2 * xy, xx - yy)               # 坂の向き。縁は、それと直角に走る
        self.aside = [(np.float32(x - k * np.sin(turn)), np.float32(y + k * np.cos(turn))) for d in ASIDE for k in (d, -d)]
        k = max(h, w) / BLOCK
        self.block = (y // k).astype(int) * (int(w // k) + 1) + (x // k).astype(int)
        # 出発点：縁の残りがいちばん小さい所から（細かい方の絵の形が分からないと、一歩目の向きを間違える）
        self.start = min(((left, t, w, s) for t in STARTS for _, w, s, left, _ in [self.turn(t)]), key=lambda q: q[0])[1:]

    def _pick(self, v):
        return v.ravel()[self.at].astype(np.float64)

    def _aside(self, v):
        return np.mean([cv2.remap(v, x[None], y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for x, y in self.aside], 0).astype(np.float64)

    def turn(self, t, w=None, s=0.):
        """今の見積もり t（px²。＋は前の絵を、－は今の絵をぼかす量）からの、(直し, 重み, 差のばらつき, 縁の残り, 読みの ±)"""
        u, v, one, n = self.u, self.v, self.one, self.net.shape[1]
        p, q = blur(self.A, t), blur(self.b, -t)
        P, Q = self._pick(p), self._pick(q)
        mid, wide, far = float(np.median(P)), float(np.std(P)) + 1e-9, float(np.ptp(np.quantile(Q, (.02, .98)))) + 1e-9
        P = (P - mid) / wide
        more = [(blur(c, abs(t) + STEP) - blur(c, abs(t))) / STEP for c in (self.A, self.b)]
        gx, gy = (self._pick(cv2.Sobel(p, cv2.CV_32F, *o, scale=1 / 8)) for o in ((1, 0), (0, 1)))
        A = np.column_stack([self._pick(more[t < 0]), P, P * u, P * v, one, u, v, u * v, u * u, v * v, gx, gx * u, gx * v, gy, gy * u, gy * v, self.net * P[:, None], self.net])
        # 物差しの側：ぼけは縁に沿って離れた所の形で、明るさの倍はうんとなました絵で量る（どちらも、その画素の雑音と組まない）
        soft = (self._pick(blur(p, SOFT)) - mid) / wide
        Z = np.column_stack([self._aside(sum(m / k for m, k in zip(more, self.size))) * self.edge, soft, soft * u, soft * v, A[:, 4:16], self.net * soft[:, None], self.net])
        hold, k = np.zeros((A.shape[1],) * 2), 16
        for _ in range(12):
            U = Z * (one if w is None else w)[:, None]
            G = U.T @ A
            if w is None:
                hold[k:, k:] = 1e6 * len(one) * np.eye(2 * n)
            else:
                hold[k:k + n, k:k + n], hold[k + n:, k + n:] = (s / SWAY) ** 2 * 10 / wide ** 2 * self.stiff, (s / (SWAY * far)) ** 2 * self.stiff
            c = np.linalg.solve(G + hold, U.T @ Q)
            e = Q - A @ c
            was, w, s = w, self._trust(e), max(1.4826 * float(np.median(np.abs(e))), 1e-4 * far)
            if was is not None and np.abs(w - was).max() < .02:
                break
        m, n = (np.sort(e[k] ** 2)[:int(.95 * k.sum())].mean() for k in (self.edge, ~self.edge))
        times = float(c[1]) / wide if t >= 0 else 1.
        way = np.linalg.solve((G + hold).T, np.eye(len(c))[0])                                      # 直しの一つ目（ぼけ）だけを取り出す向き
        parts = np.bincount(self.block, (U @ way) * e)                                             # 近くの画素の差は、いっしょに動く。まとまりごとに数える
        return float(c[0]) / times, w, s, float(m - n), float(np.sqrt((parts ** 2).sum()) / abs(times))

    def _trust(self, e):
        w = np.empty(len(e))
        for k in (self.edge, ~self.edge):
            s = 4.7 * max(1.4826 * float(np.median(np.abs(e[k]))), 1e-12)
            w[k] = np.where(np.abs(e[k]) < s, (1 - (e[k] / s) ** 2) ** 2, 0)
        return w

    def read(self):
        """(細かさの違い px², その ±)"""
        t, w, s = self.start
        for _ in range(8):
            d, w, s, _, wide = self.turn(t, w, s)
            t = float(np.clip(t + np.clip(d, -1.5, 1.5), -MOST ** 2, MOST ** 2))
            if abs(d) < .02:
                break
        return t, wide


def read(A: np.ndarray, b: np.ndarray, use: np.ndarray) -> tuple[float, float] | None:
    """(前の絵 A と今の絵 b の、細かさの違い px²。＋は前の絵の方が細かい、その ±)。位置と、置き場所は合わせてから渡す。手がかりが足りなければ None"""
    A, b = (np.where(use, v if v.ndim == 2 else v.mean(-1), 0).astype(np.float32) for v in (A, b))
    inner = cv2.erode(use.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    if inner.sum() < 4 * EDGE:
        return None
    slope = np.minimum(*(np.hypot(*(cv2.Sobel(cv2.GaussianBlur(v, (0, 0), 1.), cv2.CV_32F, *o, scale=1 / 8) for o in ((1, 0), (0, 1)))) for v in (A, b)))        # 二枚とも縁の所だけ（変わった物の縁は使わない）
    quiet = np.median(slope[inner])
    line = max(8 * quiet, .1 * float(np.percentile(slope[inner], 99.8)))
    edge = (cv2.dilate((slope > line).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inner
    flat = (cv2.dilate((slope > .5 * line).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0) & inner
    if edge.sum() < EDGE or flat.sum() < EDGE:
        return None
    some = [q[:: max(1, len(q) // n)] for q, n in ((np.flatnonzero(edge), MANY), (np.flatnonzero(flat), MANY // 2))]
    return _Reader(A, b, np.concatenate(some), np.arange(sum(map(len, some))) < len(some[0])).read()


def differ(A: np.ndarray, b: np.ndarray, use: np.ndarray, usual: float = 0., tell: dict | None = None) -> tuple[float, float]:
    """(前の絵をぼかす px, 今の絵をぼかす px)。どちらかは必ず 0。usual：良品どうしでも、いつも出る違い px²（平均の絵は、一枚ずつの絵より少しぼける）。
    読みが、その ± の SURE 倍を超えない時は、分からないので、そろえない"""
    got = read(A, b, use)
    if tell is not None:
        tell["read"] = got
    if got is None:
        return 0., 0.
    t, wide = got[0] - usual, got[1]
    s = float(np.sqrt(abs(t)))
    return (0., 0.) if s < LEAST or abs(t) < SURE * wide else (s, 0.) if t > 0 else (0., s)
