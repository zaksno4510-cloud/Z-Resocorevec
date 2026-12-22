"""位置合わせ：基準の絵を、調べる絵の場所へ重ねる（ずれ・回り・大きさ）。

一つ目  おおまか：周波数の強さだけを見て（位置に関係しない）回りと大きさを、位相だけを見てずれを出す。
二つ目  こまかく：小さい絵から順に、明るさの違いも同時に当てはめながら、画素より細かく詰める。外れた所（変わった所）の重みは下げる。
三つ目  自信：答えの誤差を、当てはめの残りから出す。手がかりの無い絵では、動かさずに「確かめられない」と言う。

どちらも昔からある考え方（フーリエ・メリン、ルーカス・カナデ）。式から書いた物で、他のコードは使っていない。
調べる絵は書き換えない。動かすのは基準の方だけ。病変や傷の大きさの変化を消さないよう、部分ごとの引き伸ばしはしない。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SURE = 4.0               # 誤差の何倍動いて、はじめて「ずれている」と言うか
LOST = 1.0               # px：四隅の誤差がこれを超えたら、位置は確かめられない
SLACK = .1               # px
COARSE = 128             # px：いちばん小さい段
PEAKS = 4                # 回りと大きさの候補の数
NEAR = 20.               # 度：ふつうに探す回りの幅
LIKE = .35               # 重ねても形の似かたがこれより低ければ、合ったとは言わない


@dataclass
class Laid:
    M: np.ndarray            # 調べる絵の場所 → 基準の絵の場所（2×3）
    how: str                 # そのまま・重ねた・大きさだけ合わせた・確かめられない
    error: float             # px：四隅の、位置の誤差（1 標準偏差）
    agree: float             # -1〜1：重ねた後の、形の似かた

    @property
    def told(self) -> dict:
        a, b = self.M[0, 0], self.M[1, 0]
        return {"how": self.how, "shift": [round(float(v), 3) for v in self.M[:, 2]], "size": round(float(np.hypot(a, b)), 5), "turn": round(float(np.degrees(np.arctan2(b, a))), 4),
                "error_px": None if not np.isfinite(self.error) else round(float(self.error), 3), "agree": round(self.agree, 3)}


def one_tone(v: np.ndarray, miss: np.ndarray) -> np.ndarray:
    """位置合わせのための、1 色の絵。見えている値の幅を 0〜1 に。極端な点は切る。"""
    g = v if v.ndim == 2 else v.mean(-1)
    g = np.where(miss, np.nan, g).astype(np.float64)
    if miss.all():
        return np.zeros(g.shape, np.float32)
    lo, hi = np.nanpercentile(g, (.5, 99.5))
    g = np.clip((g - lo) / max(hi - lo, 1e-12), 0, 1)
    return np.where(miss, np.nanmedian(g), g).astype(np.float32)


def _shrink(g, size):
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA)


def _shift(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """(a が b よりどれだけ右・下にあるか, 山の高さ)"""
    A, B = np.fft.rfft2(a), np.fft.rfft2(b)
    c = A * np.conj(B)
    r = np.fft.irfft2(c / np.maximum(np.abs(c), 1e-9 * np.abs(c).max() + 1e-30), a.shape)
    r = cv2.GaussianBlur(np.fft.fftshift(r).astype(np.float32), (0, 0), 1.)
    y, x = np.unravel_index(int(r.argmax()), r.shape)
    return np.float64([x - a.shape[1] // 2, y - a.shape[0] // 2]), float(r[y, x] / (r.std() + 1e-12))


def _hills(a: np.ndarray, b: np.ndarray, most: int) -> list:
    """似かたの山を、高い順に。くり返しの多い絵では、一番の山が正しいとは限らない。"""
    A, B = np.fft.rfft2(a), np.fft.rfft2(b)
    c = A * np.conj(B)
    c /= np.sqrt(np.abs(c)) + 1e-12                          # 位相だけだと雑音に弱く、そのままだと太い筋に負ける。間を取る
    r = cv2.GaussianBlur(np.fft.fftshift(np.fft.irfft2(c, a.shape)).astype(np.float32), (0, 0), 1.5)
    out = []
    for _ in range(most):
        y, x = (int(v) for v in np.unravel_index(int(r.argmax()), r.shape))
        out.append((x - a.shape[1] // 2, y - a.shape[0] // 2))
        r[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = -np.inf
    return out


def _window(g):
    w = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)
    return (g - (g * w).sum() / w.sum()) * w


def _turn_size(a: np.ndarray, b: np.ndarray) -> list[tuple[float, float]]:
    """回り（度）と大きさの候補。同じ大きさの正方形の絵どうし。"""
    n = a.shape[0]
    y, x = np.mgrid[:n, :n] / n - .5
    high = (1 - np.cos(np.pi * x) * np.cos(np.pi * y)) * (2 - np.cos(np.pi * x) * np.cos(np.pi * y))
    rows, cols, least = 360, 256, 3.
    log = (n / 2 / least) ** (np.arange(cols) / cols) * least
    th = np.pi * np.arange(rows) / rows
    mx, my = (np.float32(n / 2 + np.outer(f(th), log)) for f in (np.cos, np.sin))
    P = []
    for g in (a, b):
        s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(_window(g)))) * high).astype(np.float32)
        p = cv2.remap(s, mx, my, cv2.INTER_LINEAR)
        P.append((p - p.mean()) * np.hanning(cols).astype(np.float32))
    out = []
    for dx, dy in _hills(P[0], P[1], PEAKS):
        turn, size = 180. * dy / rows, (n / 2 / least) ** (dx / cols)
        out += [(turn, size), (turn + 180, size)]
    return out


def _light(W: np.ndarray, T: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """T ≒ 倍 × W + 足し、の重みつきの当てはめ"""
    s = w.sum() + 1e-12
    mw, mt = (w * W).sum() / s, (w * T).sum() / s
    k = (w * (W - mw) * (T - mt)).sum() / ((w * (W - mw) ** 2).sum() + 1e-12)
    return float(k), float(mt - k * mw)


def _refine(ref, test, ok_ref, ok_test, p, turns=30, only_shift=False):
    """p = (a, b, tx, ty)：真ん中を原点に、x' = a x − b y + tx、y' = b x + a y + ty。戻り値 (p, 共分散, 似かた, 残りを測る関数)"""
    h, w = test.shape
    c, d = np.float64([(w - 1) / 2, (h - 1) / 2]), np.float64([(ref.shape[1] - 1) / 2, (ref.shape[0] - 1) / 2])
    y, x = (v.astype(np.float32) for v in np.mgrid[:h, :w])
    x, y = x - np.float32(c[0]), y - np.float32(c[1])
    gx, gy = cv2.Sobel(ref, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(ref, cv2.CV_32F, 0, 1, scale=1 / 8)
    far, cov, agree = float(np.hypot(w, h) / 2), None, -1.
    for turn in range(turns):
        slack = max(SLACK, .6 ** turn)                                                  # px：縁のずれを、どこまで「まだ合っていないだけ」とみなすか
        u, v = p[0] * x - p[1] * y + p[2] + d[0], p[1] * x + p[0] * y + p[3] + d[1]
        u, v = u.astype(np.float32), v.astype(np.float32)
        see = (cv2.remap(ok_ref, u, v, cv2.INTER_LINEAR, borderValue=0) > .99) & ok_test
        if see.sum() < max(200, .15 * see.size):
            return p, None, -1., np.zeros(0)
        W, X, Y = (cv2.remap(g, u, v, cv2.INTER_CUBIC if g is ref else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[see].astype(np.float64) for g in (ref, gx, gy))
        T, xs, ys = test[see].astype(np.float64), x[see].astype(np.float64), y[see].astype(np.float64)
        k, b = _light(W, T, np.ones_like(T))
        e = T - k * W - b
        few = e[::max(1, len(e) // 20000)]
        s = 1.4826 * np.median(np.abs(few - np.median(few))) + 1e-6
        wt = 1 / (1 + e * e / (9 * s * s + (3 * slack * k) ** 2 * (X * X + Y * Y))) ** 2       # 変わった所には、引っぱられない
        k, b = _light(W, T, wt)
        e = T - k * W - b
        J = np.stack([k * (X * xs + Y * ys), k * (-X * ys + Y * xs), k * X, k * Y, W, np.ones_like(W)], 1)
        A = (J * wt[:, None]).T @ J
        try:
            inv = np.linalg.inv(A + 1e-9 * np.trace(A) / 6 * np.eye(6) * np.float64([1, 1, 1, 1, 0, 0]))
        except np.linalg.LinAlgError:
            return p, None, -1., np.zeros(0)
        if only_shift:
            inv[:2], inv[:, :2] = 0, 0
            inv[2:, 2:] = np.linalg.inv(A[2:, 2:] + 1e-12 * np.trace(A) * np.eye(4))
        step = inv @ (J.T @ (wt * e))
        p = p + step[:4]
        cov = inv[:4, :4] * float((wt * e * e).sum() / wt.sum())
        cw, ct = W - W.mean(), T - T.mean()
        agree = float((cw * ct).sum() / (np.sqrt((cw ** 2).sum() * (ct ** 2).sum()) + 1e-12))
        if slack == SLACK and np.abs(step[:2]).max() * far < .002 and np.abs(step[2:4]).max() < .002:
            break
    return p, cov, agree, e


def _unlike(e: np.ndarray, s: float) -> float:
    """重ねても合わない分。大きく違う所は、どれだけ違っても同じ数え方（変わった物に、全体が引っぱられない）。"""
    q = (e / s) ** 2
    return float((q / (1 + q / 9)).mean()) if len(e) else np.inf


def _matrix(p, test_shape, ref_shape):
    A = np.float64([[p[0], -p[1]], [p[1], p[0]]])
    c, d = (np.float64([(s[1] - 1) / 2, (s[0] - 1) / 2]) for s in (test_shape, ref_shape))
    return np.column_stack([A, d + p[2:4] - A @ c])


def align(ref: np.ndarray, test: np.ndarray, miss_ref: np.ndarray, miss_test: np.ndarray, far: bool = False) -> Laid:
    """ふつうは、20 度・2 割の違いまでを探す。丸い物ばかりの絵は逆さでも似てしまうので、大きく回すのは far=True の時だけ。"""
    a, b = one_tone(ref, miss_ref), one_tone(test, miss_test)
    k = min(a.shape[1] / b.shape[1], a.shape[0] / b.shape[0])
    same = a.shape == b.shape
    still = np.float64([k if not same else 1., 0, 0, 0])
    levels, size = [], max(b.shape)
    while size > COARSE * 1.5:
        levels.append(size)
        size = size / 2
    levels.append(size)
    levels = levels[::-1]

    def at(level):
        s = level / max(b.shape)
        small = lambda g: _shrink(g, (max(16, round(g.shape[1] * s)), max(16, round(g.shape[0] * s)))) if s < 1 else g                 # noqa: E731
        soft = lambda g: cv2.GaussianBlur(small(g), (0, 0), 1.)                                                                        # noqa: E731
        clear = lambda m: small((~m).astype(np.float32))                                                                               # noqa: E731
        return soft(a), soft(b), clear(miss_ref), clear(miss_test) > .99, s

    ra, tb, oa, ob, s = at(levels[0])
    tries = [still]
    n = 2 ** int(np.ceil(np.log2(max(*ra.shape, *tb.shape))))

    def square(g):
        out = np.full((n, n), g.mean(), np.float32)
        y, x = (n - g.shape[0]) // 2, (n - g.shape[1]) // 2
        out[y:y + g.shape[0], x:x + g.shape[1]] = g
        return out

    def slid(p):                                                             # 回りと大きさを当てた後の、ずれ
        M = _matrix(p, tb.shape, ra.shape)
        moved = cv2.warpAffine(ra, M, tb.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=float(ra.mean()))
        (dx, dy), _ = _shift(_window(square(moved)), _window(square(tb)))
        t = np.float64([[p[0], -p[1]], [p[1], p[0]]]) @ np.float64([dx, dy])
        return np.float64([p[0], p[1], *t])
    tries.append(slid(still))
    for turn, size in _turn_size(square(ra), square(tb)):
        for sign in (1, -1):
            t, z = (sign * turn + 180) % 360 - 180, size ** sign
            if (abs(t) < NEAR and .8 < z < 1.25) or (far and .4 < z < 2.5):
                q = np.radians(t)
                tries.append(slid(np.float64([z * np.cos(q), z * np.sin(q), 0, 0])))
    best = max((_refine(ra, tb, oa, ob, p, 25) for p in tries), key=lambda r: r[2])
    ways = [best[0]]
    if same and not far:
        ways.append(max((_refine(ra, tb, oa, ob, p, 25, True) for p in tries[:2]), key=lambda r: r[2])[0])        # ずれだけの答え
    for level in levels[1:]:
        ra, tb, oa, ob, s2 = at(level)
        ways = [p * np.float64([1, 1, s2 / s, s2 / s]) for p in ways]
        s = s2
        done = [_refine(ra, tb, oa, ob, p, 12, k == 1) for k, p in enumerate(ways)]
        ways = [d[0] for d in done]
    if len(levels) == 1:
        done = [_refine(ra, tb, oa, ob, p, 12, k == 1) for k, p in enumerate(ways)]
    if len(ways) == 2 and all(d[1] is not None for d in done):
        done.append(_refine(ra, tb, oa, ob, done[1][0], 12))                              # ずれだけの答えから、回りと大きさも動かす
        sd = min(1.4826 * float(np.median(np.abs(d[3]))) for d in done) + 1e-9
        cost = [_unlike(d[3], sd) for d in done]
        full = 0 if cost[0] < cost[2] else 2
        # 回りと大きさを足すのは、雑音で説明できないほど良くなる時だけ（16：なました画素のつながりの分）
        pick = full if (cost[1] - cost[full]) * len(done[1][3]) / 16 > 12 else 1
        p, cov, agree, _ = done[pick]
    else:
        p, cov, agree, _ = done[0]
    if cov is None:
        return Laid(_matrix(still, b.shape, a.shape), "確かめられない", np.inf, agree)
    h, w = b.shape
    corner = np.float64([[x, -y, 1, 0] for x in (-w / 2, w / 2) for y in (-h / 2, h / 2)] + [[y, x, 0, 1] for x in (-w / 2, w / 2) for y in (-h / 2, h / 2)])
    # 隣どうしの画素の雑音はつながっているので、独立な数だけの時より誤差は大きい（なました広さの分、約 4 倍）
    error = 4 * float(np.sqrt(np.einsum("ij,jk,ik->i", corner, cov, corner).max()))
    moved = float(np.abs(corner @ (p - still)).max())
    far_turn = abs(np.degrees(np.arctan2(p[1], p[0]))) > NEAR
    if error > LOST or agree < (2 * LIKE if far_turn else LIKE):
        return Laid(_matrix(still, b.shape, a.shape), "確かめられない", error, agree)
    if same and moved < max(SURE * error, .03):
        return Laid(np.eye(2, 3), "そのまま", error, agree)
    return Laid(_matrix(p, b.shape, a.shape), "重ねた", error, agree)


def lay(v: np.ndarray, miss: np.ndarray, laid: Laid, size: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(調べる絵の場所に置いた基準の値, 見えない所)。「そのまま」なら 1 画素も変えない。"""
    h, w = size
    if laid.M.shape == (2, 3) and np.array_equal(laid.M, np.eye(2, 3)) and v.shape[:2] == (h, w):
        return v, miss
    k = float(np.hypot(laid.M[0, 0], laid.M[1, 0]))
    hole = miss.astype(np.float32)
    fill = np.where(miss[..., None] if v.ndim == 3 else miss, np.nanmedian(v) if not miss.all() else 0, v)
    if k > 1.3:                                              # 小さくなる時は、飛ばす画素が無いように先になます
        fill = cv2.GaussianBlur(fill, (0, 0), .5 * np.sqrt(k * k - 1))
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    out = cv2.warpAffine(fill, laid.M, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    gone = cv2.warpAffine(cv2.dilate(hole, np.ones((3, 3), np.uint8)), laid.M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=1.) > .01
    return out, gone
