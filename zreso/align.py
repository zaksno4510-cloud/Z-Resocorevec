"""位置合わせ：基準の絵を、調べる絵の場所へ重ねる（ずれ・回り・大きさ）。

一つ目  おおまか：周波数の強さだけを見て（位置に関係しない）回りと大きさを、位相だけを見てずれを出す。
二つ目  こまかく：小さい絵から順に、明るさの違いも同時に当てはめながら、画素より細かく詰める。外れた所（変わった所）の重みは下げる。
三つ目  自信：答えの誤差を、当てはめの残りから出す。手がかりの無い絵では、動かさずに「確かめられない」と言う。

どちらも昔からある考え方（フーリエ・メリン、ルーカス・カナデ）。式から書いた物で、他のコードは使っていない。
四つ目  ゆるやかなずれ（bend）：呼吸や置き方で、広い範囲がなだらかに 1〜数 px 動いた分だけを直す。直した量は必ず答えに書く。

調べる絵は書き換えない。動かすのは基準の方だけ。病変や傷の大きさの変化を消さないよう、狭い範囲だけの引き伸ばしはしない
（となりの節 32 px との伸び縮みは 3 % ほどが「ありそう」、6 % を超えると急に重くなる、という重みで解く。一つだけが大きく動いた・太った物は、違いとして残る）。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import sparse

KNOT = 32                # px：ゆるやかなずれを表す、節の間
STRETCH = 1 / 32         # となりの節との、ありそうな伸び縮み（1 標準偏差）
LIMIT = .06              # これを超える伸び縮みは「なだらか」と言わない
FINE = .02               # 値の幅の 2 %：節の間をまっすぐつなぐ粗い表し方なので、雑音がこれより小さくても、これより細かくは信じない
BENT = .15               # px：これより小さい「ゆるやかなずれ」は、無いとみなす
BLURS = 4., 2., 1.       # px：なだらかなずれを合わせる時の、絵のぼかし方の順
LOOSE = (16.,) * 4 + (8.,) * 4 + (4.,) * 4 + (2., 2., 1.)            # 別の物どうし（人と人・右と左）を合わせる時の順。形が何十 px も違うので、うんとぼかした絵から始める
FREE = 2.5               # その時の、ありそうな伸び縮みと上限を、何倍まで許すか
PLAIN = .5               # px：手がかりの少ない絵では、ずれがこれより大きい時だけ信じる
FLAT = .33               # 1 px ならした雑音が作る傾きの 2 乗の、雑音の 2 乗に対する割合（二枚の差の雑音で数えて、二つの向きの合計）
STRONG = .2                # 節ひとつの受け持ちの広さで均した、雑音の 2 乗の何倍残れば、強い変化とみなすか（弱い残りは、変化でも、ずれの直し残りでもありうる）
LEFT, TOP = .9, 25.        # ずれを直しても、そこの違いがこの割合より多く残れば、ずれでなく変化かもしれない（傷の縁では .92〜1.0、まだ直している途中の文字では .67〜.87）。TOP：一つの画素を、雑音の 2 乗の何倍まで重く見るか
SURE = 4.0               # 誤差の何倍動いて、はじめて「ずれている」と言うか
LOST = 1.0               # px：四隅の誤差がこれを超えたら、位置は確かめられない
LOST_LOOSE = 5.          # px：別の物どうしの時の、その上限。形が同じでない分だけ誤差は大きく出るが、この後で、なだらかに直す
STRIP = .08              # 別の物どうしで、模様の変わり方が弱い向きの強さが、強い向きのこれより小さければ「帯」。実測：溶接の帯 .01〜.03、胸 .2〜.25、鋳物 .7 以上
LEAST = .004             # 値の幅の 0.4 %：雑音の無い絵でも、描き直し・縮小・圧縮で、これくらいは合わない
SEEN = .9                # 重なりがこれより減る答えを選ぶ前に、動かさなくても一か所を除いて合うかを確かめる
PARTS = 8                # 誤差を出す時に、絵を 8×8 の区画に分ける
SLACK = .1               # px
LIVELY = 10.             # W の変化（2 乗）が、雑音（2 乗）のこの倍より小さい所では、場所ごとの倍を信じない
SHADE = 16               # 絵の長い辺のこの分の 1 より広い濃淡の違いは、照明のむらかもしれないので、ずれの手がかりにしない
COARSE = 128             # px：いちばん小さい段
PEAKS = 4                # 回りと大きさの候補の数
NEAR = 20.               # 度：ふつうに探す回りの幅
MARKS = 1500             # 目印の数
AGREED = 12              # 同じ動きだと言う目印が、これより少なければ使わない
TORN = .15               # 動かさない方がよく合う分が、絵の値の動き全体のこれより多ければ、はっきりしている
LIKE = .35               # 重ねても形の似かたがこれより低ければ、合ったとは言わない


@dataclass
class Laid:
    M: np.ndarray            # 調べる絵の場所 → 基準の絵の場所（2×3。斜めの分を直した時は 3×3）
    how: str                 # そのまま・重ねた・大きさだけ合わせた・確かめられない・動かさない（位置が一つに決まらない）
    error: float             # px：四隅の、位置の誤差（1 標準偏差）
    agree: float             # -1〜1：重ねた後の、形の似かた
    bend: np.ndarray | None = None      # ゆるやかなずれ：調べる絵の画素ごとの (右へ, 下へ) px。無ければ None
    slack: np.ndarray | None = None     # 画素ごとの、ずれの直し残りとみなす上限 px（何枚かをまとめた時だけ、外から渡す）
    lean: dict | None = None            # 斜めの分を直した時の、絵の真ん中でのずれ・回り・大きさと、傾き
    vague: tuple | None = None          # (基準, 調べる絵) の、振り切れた所とその縁。露出で動いて見えるので、位置の手がかりにしなかった所。除くと手がかりが足りない絵では None
    strip: tuple | None = None          # 帯のような絵（溶接など）の、帯の向き（右, 下）。帯にそった向きのずれは決まらないので、動かしていない

    @property
    def told(self) -> dict:
        a, b = self.M[0, 0], self.M[1, 0]
        far = {} if self.bend is None else {"bend_px": round(float(np.hypot(self.bend[..., 0], self.bend[..., 1]).max()), 2)}
        if self.lean is not None:
            return {**far, "how": self.how, **self.lean, "error_px": round(float(self.error), 3), "agree": round(self.agree, 3)}
        return {**far, "how": self.how, "shift": [round(float(v), 3) for v in self.M[:, 2]], "size": round(float(np.hypot(a, b)), 5), "turn": round(float(np.degrees(np.arctan2(b, a))), 4),
                "error_px": None if not np.isfinite(self.error) else round(float(self.error), 3), "agree": round(self.agree, 3)}


def one_tone(v: np.ndarray, miss: np.ndarray, like: tuple | None = None, cut: bool = True) -> np.ndarray:
    """位置合わせのための、1 色の絵。見えている値の幅を 0〜1 に。cut：極端な点は切る（大まかに探す時だけ。最後の詰めで切ると、深いくぼみや傷
    という一番の手がかりを捨て、切り口の高さの違いが、縁のずれに化ける）。like：(絵, 見えない所)。明るさを合わせてあるもう一枚と、同じ物差しで"""
    g = v if v.ndim == 2 else v.mean(-1)
    g = np.where(miss, np.nan, g).astype(np.float64)
    if miss.all():
        return np.zeros(g.shape, np.float32)
    lo, hi = np.nanpercentile(g, (.5, 99.5))
    if like is not None and not like[1].all():
        q = like[0] if like[0].ndim == 2 else like[0].mean(-1)
        lo2, hi2 = np.percentile(q[~like[1]], (.5, 99.5))
        lo, hi = min(lo, lo2), max(hi, hi2)
    g = (g - lo) / max(hi - lo, 1e-12)
    g = np.clip(g, 0, 1) if cut else g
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


def _marks(a: np.ndarray, b: np.ndarray):
    """目印（角や線の端のまわりの模様）どうしを結んで出した、調べる絵 → 基準 の 2×3。決め手が足りなければ None。

    全体の似かたを見る方法は、まわりが白くて細長い絵（人物の全身など）で、大きさと回りが同時に変わると外す。目印は、物のある所だけを見る。
    目印を探すのと、外れを除くのは OpenCV（Apache-2.0）の ORB と RANSAC を呼ぶ"""
    orb = cv2.ORB_create(MARKS, fastThreshold=8)
    sharp = [np.uint8(np.clip(g, 0, 1) * 255) for g in (a, b)]
    (ka, da), (kb, db) = (orb.detectAndCompute(g, None) for g in sharp)
    if da is None or db is None or min(len(ka), len(kb)) < AGREED:
        return None
    pair = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, da)
    if len(pair) < AGREED:
        return None
    P, Q = np.float32([kb[m.queryIdx].pt for m in pair]), np.float32([ka[m.trainIdx].pt for m in pair])
    M, ok = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=3., maxIters=5000, confidence=.999)
    if M is None or int(ok.sum()) < AGREED or not np.isfinite(M).all():
        return None
    return M


def _light(W: np.ndarray, T: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """T ≒ 倍 × W + 足し、の重みつきの当てはめ"""
    s = w.sum() + 1e-12
    mw, mt = (w * W).sum() / s, (w * T).sum() / s
    k = (w * (W - mw) * (T - mt)).sum() / ((w * (W - mw) ** 2).sum() + 1e-12)
    return float(k), float(mt - k * mw)


def _across(g: np.ndarray, miss: np.ndarray) -> np.ndarray | None:
    """帯のように、模様が一方向にしか変わらない絵なら、その向き（右, 下）。帯にそった向きには手がかりが無く、無理に合わせると、波模様や明るさのむらに引かれて何百 px も動く"""
    k = max(1., max(g.shape) / 640)
    size = max(16, round(g.shape[1] / k)), max(16, round(g.shape[0] / k))
    q = cv2.GaussianBlur(_shrink(g, size), (0, 0), 8.)
    see = _shrink((~miss).astype(np.float32), size) > .99
    see = cv2.erode(np.pad(see.astype(np.uint8), 1), np.ones((33, 33), np.uint8), borderValue=0)[1:-1, 1:-1] > 0
    if see.sum() < 400:
        return None
    x, y = (cv2.Sobel(q, cv2.CV_32F, *o, scale=1 / 8)[see].astype(np.float64) for o in ((1, 0), (0, 1)))
    w, U = np.linalg.eigh(np.float64([[x @ x, x @ y], [x @ y, y @ y]]))
    return U[:, 1] if w[0] < STRIP * w[1] else None


class _Even:
    """照明のゆるいむら：絵の長い辺の 1/SHADE より広い所で見た、倍と足しの違い。近くの画素（重みつき）で q ≒ 倍 × W ＋ 足し を当てはめて引く。

    二枚の照明のむらが違うと、縁の所の差が「ずれ」に化ける（むら 4 % で .1〜.5 px）。二枚を別々になますのではなく、差（と、差への効き方）から
    引くので、変わった所（重みがほぼ 0）のまわりには、何も起きない。W の変化が雑音ほどしか無い所では、倍は動かさない"""

    def __init__(self, see, W):
        self.see, self.W, far = see, W, max(see.shape) / SHADE
        self.cell = max(1., far / 4)
        self.size = tuple(max(2, int(round(n / self.cell))) for n in see.shape[::-1])
        self.soft = far / self.cell

    def weigh(self, wt, s):
        """wt：信じる重み　s：雑音"""
        self.wt, W = wt, self.W
        self.n = self._wide(wt) + 1e-6
        self.mid = self._wide(wt * W) / self.n
        self.much = np.maximum(self._wide(wt * W * W) / self.n - self.mid ** 2, 0) + LIVELY * s * s

    def _wide(self, q):
        full = np.zeros(self.see.shape, np.float32)
        full[self.see] = q
        return cv2.GaussianBlur(cv2.resize(full, self.size, interpolation=cv2.INTER_AREA), (0, 0), self.soft, borderType=cv2.BORDER_CONSTANT)

    def __call__(self, q):
        """q（見えている所の値）のうち、まわりの倍と足しで言える分"""
        mean = self._wide(q * self.wt) / self.n
        times = (self._wide(q * self.wt * self.W) / self.n - mean * self.mid) / self.much
        full = lambda v: cv2.resize(v, self.see.shape[::-1], interpolation=cv2.INTER_LINEAR)[self.see]                       # noqa: E731
        return full(mean - times * self.mid) + full(times) * self.W


SHIFT = np.eye(4)[:, 2:]      # ずれだけを動かす


def _duller(g):
    """少しぼかした時の、値の動き（ぼかす量 1 px² あたり）。二枚の細かさが違うと、曲がった縁や、両側の色の違う線は、ずれて見える。"""
    return 2 * (cv2.GaussianBlur(g, (0, 0), .5 ** .5) - g)


def _light_along(W, T, w, t) -> tuple[np.ndarray, np.ndarray]:
    """倍と足しが、帯にそって（t：−1〜1）なだらかに変わる時の当てはめ"""
    L = np.stack([W, W * t, W * t * t, np.ones_like(t), t, t * t], 1)
    q = np.linalg.solve((L * w[:, None]).T @ L + 1e-9 * np.eye(6) * w.sum(), (L * w[:, None]).T @ T)
    return q[0] + q[1] * t + q[2] * t * t, q[3] + q[4] * t + q[5] * t * t


def _refine(ref, test, ok_ref, ok_test, p, turns=30, only=None, along=None, fair=False):
    """p = (a, b, tx, ty)：真ん中を原点に、x' = a x − b y + tx、y' = b x + a y + ty。only（4, 数）：動かしてよい向き。along（右, 下）：この向きに、明るさのむらがあってよい。fair：照明のゆるいむらを引いて詰める（最後の詰めだけ。始めから引くと、大きく外れた所から着けなくなる）。
    戻り値 (p, 共分散, 似かた, 残りを測る関数)"""
    h, w = test.shape
    c, d = np.float64([(w - 1) / 2, (h - 1) / 2]), np.float64([(ref.shape[1] - 1) / 2, (ref.shape[0] - 1) / 2])
    y, x = (v.astype(np.float32) for v in np.mgrid[:h, :w])
    x, y = x - np.float32(c[0]), y - np.float32(c[1])
    gx, gy = cv2.Sobel(ref, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(ref, cv2.CV_32F, 0, 1, scale=1 / 8)
    dull = [_duller(g) for g in (ref, test)] if fair else None
    if along is not None:
        t = x * along[0] + y * along[1]
        t = t / np.abs(t).max()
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
        ts = None if along is None else t[see].astype(np.float64)
        light = (lambda w: _light(W, T, w)) if along is None else (lambda w: _light_along(W, T, w, ts))
        k, b = light(np.ones_like(T))
        e = T - k * W - b
        few = e[::max(1, len(e) // 20000)]
        mid = np.median(few)                                                            # 大半の画素が合う明るさを基準に。引かないと、一色のまわりが丸ごと「変わった所」に数えられ、間違った明るさで固まる
        s = max(1.4826 * np.median(np.abs(few - mid)), LEAST)
        e = e - mid
        wt = 1 / (1 + e * e / (9 * s * s + (3 * slack * k) ** 2 * (X * X + Y * Y))) ** 2       # 変わった所には、引っぱられない
        k, b = light(wt)
        e = T - k * W - b
        W0 = W
        if fair and along is None:
            even = _Even(see, W)
            for _ in range(2):
                even.weigh(wt, s)
                e = e - even(e)
                few = e[::max(1, len(e) // 20000)]
                s = max(1.4826 * np.median(np.abs(few - np.median(few))), LEAST)
                wt = 1 / (1 + e * e / (9 * s * s + (3 * slack * k) ** 2 * (X * X + Y * Y))) ** 2
            even.weigh(wt, s)
            X, Y, W = X - even(X), Y - even(Y), W - even(W)
            e = e - even(e)
        J = [k * (X * xs + Y * ys), k * (-X * ys + Y * xs), k * X, k * Y, *((W, np.ones_like(W)) if along is None else (W, W * ts, W * ts * ts, np.ones_like(W), ts, ts * ts))]
        if fair:                                                                        # 細かさの違いも、いっしょに解く（ぼけの分を、ずれと読まない）
            J.append(k * cv2.remap(dull[0], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[see].astype(np.float64) + dull[1][see])      # 二枚の平均で。片方だけだと、その絵の雑音の分だけ、かたよる
        J = np.stack(J, 1)
        A = (J * wt[:, None]).T @ J
        try:
            if only is None:
                inv = np.linalg.inv(A + 1e-9 * np.trace(A) / 6 * np.diag(np.float64([1, 1, 1, 1, 0, 0, 1][:len(A)])))
            else:
                n, m = only.shape[1], len(A) - 4
                free = np.zeros((4 + m, n + m))
                free[:4, :n], free[4:, n:] = only, np.eye(m)
                inv = free @ np.linalg.inv(free.T @ A @ free + 1e-12 * np.trace(A) * np.eye(n + m)) @ free.T
        except np.linalg.LinAlgError:
            return p, None, -1., np.zeros(0)
        step = inv @ (J.T @ (wt * e))
        p = p + step[:4]
        cov = inv[:4, :4] * float((wt * e * e).sum() / wt.sum()) * 16                   # 16：隣どうしの画素の雑音はつながっているので、独立な数だけの時より誤差は大きい（なました広さの分）
        if slack == SLACK:
            # 区画ごとの言い分の食い違い。線の太さや明るさのむらのように、雑音でない合わなさがある時は、こちらが大きい
            area = ((ys + c[1]) * PARTS / h).astype(int) * PARTS + ((xs + c[0]) * PARTS / w).astype(int)
            pull = np.stack([np.bincount(area, J[:, j] * wt * e, PARTS ** 2) for j in range(J.shape[1])], 1)
            cov = cov, (inv @ (pull.T @ pull) @ inv)[:4, :4]
        else:
            cov = cov, 0 * cov
        like = W0 if along is None else k * W + b
        cw, ct = like - like.mean(), T - T.mean()
        agree = float((cw * ct).sum() / (np.sqrt((cw ** 2).sum() * (ct ** 2).sum()) + 1e-12))
        if slack == SLACK and np.abs(step[:2]).max() * far < .002 and np.abs(step[2:4]).max() < .002:
            break
    return p, cov, agree, e


def _unlike(e: np.ndarray, s: float) -> float:
    """重ねても合わない分。大きく違う所は、どれだけ違っても同じ数え方（変わった物に、全体が引っぱられない）。"""
    q = (e / s) ** 2
    return float((q / (1 + q / 9)).mean()) if len(e) else np.inf


def _seen(p, tb, oa, ob) -> float:
    """その位置で、二枚が重なって見える割合"""
    return float(((cv2.warpAffine(oa, _matrix(p, tb.shape, oa.shape), tb.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0.) > .99) & ob).mean())


def _one_place(ra, tb, oa, ob, slid, full, s) -> bool:
    """回りと大きさを足して良くなった分が、一か所（たて・よこ 3/8 の中）だけから来ているか。full が無ければ、slid で合わない所が一か所だけか。

    物が一つ太った・動いただけの時、絵全体の拡大や回りで合わせると、その物は少し合うが、ほかの物はずれる。全体が本当に回ったのなら、離れた所でも良くなる。
    ほかに手がかりの無い絵（物が一つだけ）では、見分けられないので False"""
    maps, clue = [], None
    for p in (slid[0], *([full[0]] if full else [])):
        M = _matrix(p, tb.shape, ra.shape)
        W = cv2.warpAffine(ra, M, tb.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        see = (cv2.warpAffine(oa, M, tb.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0.) > .99) & ob
        k, b = _light(W[see], tb[see], np.ones(int(see.sum())))
        for _ in range(3):
            e = tb - k * W - b
            e = e - np.median(e[see])
            k, b = _light(W[see], tb[see], (1 / (1 + (e / (3 * s)) ** 2) ** 2)[see])
        q = ((tb - k * W - b) / s) ** 2
        maps.append(np.where(see, q / (1 + q / 9), np.nan))
    gx, gy = cv2.Sobel(tb, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(tb, cv2.CV_32F, 0, 1, scale=1 / 8)
    clue = np.maximum(gx * gx + gy * gy - s * s, 0)
    sums = lambda v: cv2.filter2D(cv2.resize(np.nan_to_num(v).astype(np.float32), (PARTS, PARTS), interpolation=cv2.INTER_AREA), -1, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT)      # noqa: E731
    small = lambda v: float(cv2.resize(np.nan_to_num(v).astype(np.float32), (PARTS, PARTS), interpolation=cv2.INTER_AREA).sum())                                                   # noqa: E731
    better = maps[0] - maps[1] if full else np.maximum(maps[0] - 3, 0)      # 一つだけの時は、はっきり合わない画素だけを数える（雑音は、どこにでも少しずつある）
    gain, best = small(better), sums(better)
    at = np.unravel_index(int(best.argmax()), best.shape)
    if small(clue) - sums(clue)[at] < .2 * small(clue):
        return False
    return gain - best[at] < .2 * gain


def _corner(h, w) -> np.ndarray:
    """四つの数 → 四隅の動き"""
    return np.float64([[x, -y, 1, 0] for x in (-w / 2, w / 2) for y in (-h / 2, h / 2)] + [[y, x, 0, 1] for x in (-w / 2, w / 2) for y in (-h / 2, h / 2)])


def _told(ra, tb, oa, ob, M, wide) -> np.ndarray:
    """M（今 → 前）で重ねた時、今の絵の形を、窓ごとにどれだけ説明できたか（説明できた値の動きの 2 乗。明るさの倍は窓ごとに自由。白黒が逆の一致は数えない）"""
    size, turn = tb.shape[::-1], cv2.warpAffine if len(M) == 2 else cv2.warpPerspective
    W = turn(ra, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    see = np.float32((turn(np.float32(oa), M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0.) > .99) & (np.asarray(ob) > .99))
    mean = lambda v: cv2.GaussianBlur(v * see, (0, 0), wide)                                               # noqa: E731
    n = np.maximum(mean(np.ones_like(see)), 1e-3)
    w, t = mean(W) / n, mean(tb) / n
    ww, wt = mean(W * W) / n - w * w, mean(W * tb) / n - w * t
    return np.where(n > .3, np.maximum(wt, 0) ** 2 / np.maximum(ww, 1e-9), 0) * see


def torn(ra, tb, oa, ob, M, still) -> bool:
    """動かさない（still）方が、動かす（M）より、はっきりよく合う所があるか。

    広い一色の地に小さい物が少しだけの絵では、雑音どうしや、別の物どうしを合わせた答えが「似ている」と出る。絵が本当に動いたのなら、動かさない方が合う所は、ほとんど残らない"""
    wide = max(tb.shape) / (4 * PARTS)
    better = _told(ra, tb, oa, ob, M, wide) - _told(ra, tb, oa, ob, still, wide)
    lose, gain = -float(better[better < 0].sum()), float(better[better > 0].sum())
    return lose > TORN * float(np.var(tb[np.asarray(ob) > .99])) * tb.size and lose > .5 * gain


def _worst(cov, h, w) -> float:
    """四隅の誤差（px）"""
    c = _corner(h, w)
    return max(float(np.sqrt(np.einsum("ij,jk,ik->i", c, q, c).max())) for q in cov)


def _matrix(p, test_shape, ref_shape):
    A = np.float64([[p[0], -p[1]], [p[1], p[0]]])
    c, d = (np.float64([(s[1] - 1) / 2, (s[0] - 1) / 2]) for s in (test_shape, ref_shape))
    return np.column_stack([A, d + p[2:4] - A @ c])


def align(ref: np.ndarray, test: np.ndarray, miss_ref: np.ndarray, miss_test: np.ndarray, far: bool = False, loose: bool = False, vague: tuple | None = None) -> Laid:
    """vague は、二枚それぞれの、振り切れた所とその縁。最後の詰めでは、そこを見ない（露出が違うと、縁が動いて見える）。loose は、別の物どうし（人と人・右と左）の時。ふつうは、20 度・2 割の違いまでを探す。丸い物ばかりの絵は逆さでも似てしまうので、大きく回すのは far=True の時だけ。"""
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
    mark = _marks(a, b)
    if mark is not None:
        q = np.float64([mark[0, 0], mark[1, 0]])
        t, z = abs(np.degrees(np.arctan2(q[1], q[0]))), float(np.hypot(*q)) / still[0]
        c, d = (np.float64([(v.shape[1] - 1) / 2, (v.shape[0] - 1) / 2]) for v in (b, a))
        mark = np.concatenate([q, mark[:, :2] @ c + mark[:, 2] - d]) if (t < NEAR and .8 < z < 1.25) or (far and .4 < z < 2.5) else None
    for turn, size in _turn_size(square(ra), square(tb)):
        for sign in (1, -1):
            t, z = (sign * turn + 180) % 360 - 180, size ** sign
            if (abs(t) < NEAR and .8 < z < 1.25) or (far and .4 < z < 2.5):
                q = np.radians(t)
                tries.append(slid(np.float64([z * np.cos(q), z * np.sin(q), 0, 0])))
    across = _across(b, miss_test) if loose and same else None
    strip = None if across is None else (float(across[1]), float(-across[0]))
    if strip:                                                                             # 帯：横切る向きのずれと回りだけ。幅の違いは、この後のなだらかな直しで
        rigid, along = np.zeros((4, 2)), np.float64(strip)
        rigid[1, 0], rigid[2:, 1] = 1, across
        tries[1][:2], tries[1][2:] = still[:2], across * (across @ tries[1][2:])
        ways, free = [max((_refine(ra, tb, oa, ob, p, 25, rigid, along) for p in tries[:2]), key=lambda r: r[2])[0]], 1
    else:
        ways, free = [max((_refine(ra, tb, oa, ob, p, 25) for p in tries), key=lambda r: r[2])[0]], 1       # 回りと大きさも動かす答え
        if mark is not None:
            ways.append(_refine(ra, tb, oa, ob, mark * np.float64([1, 1, s, s]), 25)[0])
        free = len(ways)
        if same and not far:
            ways.append(max((_refine(ra, tb, oa, ob, p, 25, SHIFT) for p in tries[:2]), key=lambda r: r[2])[0])        # ずれだけの答え

    def apart(p, q):                                                                      # 四隅で、どれだけ違うか（px）
        return float(np.hypot(*(p - q)[:2]) * np.hypot(*tb.shape) / 2 + np.hypot(*(p - q)[2:]))
    done = []
    for level in levels[1:] or levels:
        ra, tb, oa, ob, s2 = at(level)
        ways = [p * np.float64([1, 1, s2 / s, s2 / s]) for p in ways]
        s = s2
        if free == 2 and apart(ways[0], ways[1]) < 1:                                     # 二つの始め方が同じ答えに着いたら、一つでよい
            ways, free = ways[1:], 1
        done = [_refine(ra, tb, oa, ob, p, 12, rigid if strip else SHIFT if k == free else None, along if strip else None) for k, p in enumerate(ways)]
        ways = [d[0] for d in done]
        if level != levels[-1] and len(ways) > 1 and all(d[1] is not None for d in done):     # 次の段は 4 倍の手間。はっきり負けている始め方は、ここで落とす
            lose = [_unlike(d[3], FINE) for d in done]
            top = int(np.argmin(lose))
            keep = [k for k in range(len(ways)) if k == top or lose[k] < 2 * lose[top] + .2 or apart(ways[k], ways[top]) < 2]
            free = sum(k < free for k in keep)
            ways = [ways[k] for k in keep]
    good = [d for d in done if d[1] is not None]
    if len(good) == len(done) and len(done) > free:
        done.append(_refine(ra, tb, oa, ob, done[free][0], 12))                           # ずれだけの答えから、回りと大きさも動かす
        good = [d for d in done if d[1] is not None]
    if good:
        sd = min(1.4826 * float(np.median(np.abs(d[3]))) for d in good) + 1e-9
        costs = lambda sd: [_unlike(d[3], sd) if d[1] is not None else np.inf for d in done]                                            # noqa: E731
        # 離れた答えどうしを選ぶ時は、値の幅の 2 % までの差を数えない。まわりが一色の絵では、物が丸ごと外れていても残りの雑音が 0 に見え、
        # 正しい答えに残るわずかな明るさの差の方が、大きな外れに数えられてしまう
        rough, fine = costs(max(sd, FINE)), costs(max(sd, LEAST))
        pick = int(np.argmin(rough))
        near = [k for k, d in enumerate(done) if d[1] is not None and apart(d[0], done[pick][0]) < 1]                                   # 同じ答えに着いた物どうし
        pick = min((k for k in near if k != free or len(done) == free), key=fine.__getitem__, default=pick)
        # 回りと大きさを足すのは、雑音で説明できないほど良くなる時だけ（16：なました画素のつながりの分）
        if len(done) > free and done[free][1] is not None and (free in near or apart(done[-1][0], done[pick][0]) < 1):
            if (fine[free] - fine[pick]) * len(done[free][3]) / 16 <= 12 or _one_place(ra, tb, oa, ob, done[free], done[pick], max(sd, LEAST)):
                pick = free
        # 同じ形がくり返す絵・線が一方向だけの絵では、大きくずらすと、変わった所が画面の外に出て、残りがぴったり合う。
        # 動かさなくても合わない所が一か所だけなら、動かさない。変わった所を、黙って画面の外へ追い出さないため
        if same and not strip and _seen(done[pick][0], tb, oa, ob) < SEEN:
            stay = _refine(ra, tb, oa, ob, still, 1, SHIFT)
            if stay[1] is not None and _one_place(ra, tb, oa, ob, (still,), None, max(sd, FINE)):
                return Laid(np.eye(2, 3), "動かさない", 0., stay[2])
        p, cov, agree, _ = done[pick]
        rough = agree                                                                     # 極端な点を切った絵での似かた。切らずに詰めた後は、光った所の違いの分だけ、同じ答えでも低く出る
        if not loose:                                                                     # ここからは、極端な点も切らずに見る（切り口が、縁のずれに化ける）。変わった点には、重みで引っぱられない
            ra, tb = (cv2.GaussianBlur(_shrink(q, g.shape[::-1]) if g.shape != q.shape else q, (0, 0), 1.) for g, q in ((ra, one_tone(ref, miss_ref, cut=False)), (tb, one_tone(test, miss_test, cut=False))))
        if not strip:                                                                     # 最後の詰め：照明のむらを引き、振り切れた所とその縁を見ない
            only = SHIFT if pick == free < len(ways) else None
        for blind in ([vague] if vague is not None else []) + ([] if strip else [None]):
            clear = [_shrink((~m).astype(np.float32), g.shape[::-1]) if m.shape != g.shape else (~m).astype(np.float32) for m, g in zip(blind, (ra, tb))] if blind is not None else (oa, ob * 1.)
            again = _refine(ra, tb, np.minimum(oa, clear[0]), ob & (clear[1] > .99), p, 15, rigid if strip else only, along if strip else None, not strip)
            vague = blind
            if again[1] is not None and _worst(again[1], *b.shape) < _worst(cov, *b.shape) + SLACK / 2:
                p, cov, agree, _ = again
                break
        else:
            vague = None
        if same and not strip and not loose and np.abs(_corner(*b.shape) @ (p - still)).max() > .5:
            flat = np.eye(2, 3)
            if torn(ra, tb, oa, ob, _matrix(p, tb.shape, ra.shape), flat):
                return Laid(flat, "そのまま", _worst(cov, *b.shape), agree, vague=vague)
    else:
        p, cov, agree, _ = done[0]
        rough = agree
    if cov is None:
        return Laid(_matrix(still, b.shape, a.shape), "確かめられない", np.inf, agree)
    error = _worst(cov, *b.shape)
    moved = float(np.abs(_corner(*b.shape) @ (p - still)).max())
    far_turn = abs(np.degrees(np.arctan2(p[1], p[0]))) > NEAR
    if error > (LOST_LOOSE if loose else LOST) or (max(agree, rough) < 2 * LIKE if far_turn else agree < LIKE):
        return Laid(_matrix(still, b.shape, a.shape), "確かめられない", error, agree)
    if same and moved < max(SURE * error, .03):
        return Laid(np.eye(2, 3), "そのまま", error, agree, vague=vague, strip=strip)
    return Laid(_matrix(p, b.shape, a.shape), "重ねた", error, agree, vague=vague, strip=strip)


def lay(v: np.ndarray, miss: np.ndarray, laid: Laid, size: tuple, how: int = cv2.INTER_LANCZOS4) -> tuple[np.ndarray, np.ndarray]:
    """(調べる絵の場所に置いた基準の値, 見えない所)。「そのまま」なら 1 画素も変えない。
    how：画素の間の値の作り方。8 画素から作ると、4 画素（3 次）の半分以下の誤差で済み、置き直すだけで絵がくっきりする事も無い。はい・いいえの地図には、さざ波の出ない 3 次を使う"""
    h, w = size
    if laid.bend is None and laid.M.shape == (2, 3) and np.array_equal(laid.M, np.eye(2, 3)) and v.shape[:2] == (h, w):
        return v, miss
    k = float(np.hypot(laid.M[0, 0], laid.M[1, 0])) if laid.lean is None else laid.lean["size"]
    hole = miss.astype(np.float32)
    fill = np.where(miss[..., None] if v.ndim == 3 else miss, np.nanmedian(v) if not miss.all() else 0, v)
    if k > 1.3:                                              # 小さくなる時は、飛ばす画素が無いように先になます
        fill = cv2.GaussianBlur(fill, (0, 0), .5 * np.sqrt(k * k - 1))
    if laid.bend is not None or laid.lean is not None:
        u, v2 = where(laid, h, w)
        return (cv2.remap(fill, u, v2, how, borderMode=cv2.BORDER_REPLICATE),
                cv2.remap(cv2.dilate(hole, np.ones((3, 3), np.uint8)), u, v2, cv2.INTER_LINEAR, borderValue=1.) > .01)
    out = cv2.warpAffine(fill, laid.M, (w, h), flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    gone = cv2.warpAffine(cv2.dilate(hole, np.ones((3, 3), np.uint8)), laid.M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=1.) > .01
    return out, gone


def back(laid: Laid) -> Laid:
    """逆の重ね方：基準の絵の場所 → 調べる絵の場所（なだらかなずれは入れない）"""
    M = np.linalg.inv(laid.M if laid.M.shape == (3, 3) else np.vstack([laid.M, [0, 0, 1]]))
    M = M / M[2, 2]
    return replace(laid, M=M if laid.lean else M[:2], bend=None, slack=None, lean={**laid.lean, "size": 1 / laid.lean["size"]} if laid.lean else None)


def where(laid: Laid, h: int, w: int):
    """今の絵の画素ごとの、前の絵での場所（右, 下）"""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    if laid.bend is not None:
        x, y = x + laid.bend[..., 0], y + laid.bend[..., 1]
    M = laid.M.astype(np.float32)
    if laid.lean is not None:
        k = M[2, 0] * x + M[2, 1] * y + M[2, 2]
        return (M[0, 0] * x + M[0, 1] * y + M[0, 2]) / k, (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / k
    return M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]


def _slid_here(new, old, y, x, r, floor, far=4) -> bool:
    """(y, x) のまわり ±r を、±far px まで動かし、少しぼかす（細かさの違い）だけで、そこの違いの 2/3 より多くが消えるか。ゆるい明暗は見ない。
    floor：雑音だけの所の、一画素あたりの違い（2 乗）。どこにでも残るので、引いてから比べる"""
    h, w = new.shape
    y0, y1, x0, x1 = max(y - r, far), min(y + r, h - far), max(x - r, far), min(x + r, w - far)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return False
    n, mid = 4, far * 4
    cut = (slice(y0 - far, y1 + far), slice(x0 - far, x1 + far))
    a, b = (v[cut] - cv2.GaussianBlur(v[cut], (0, 0), 4.) for v in (np.float32(old), np.float32(new)))
    v, u = np.mgrid[:a.shape[0] * n, :a.shape[1] * n].astype(np.float32) / n
    fines = lambda s: cv2.remap(cv2.GaussianBlur(a, (0, 0), s) if s else a, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)            # noqa: E731    1/4 px ごと
    inside = lambda q: q[far:q.shape[0] - far, far:q.shape[1] - far]                                          # noqa: E731
    left = lambda T, fine, i, j: float(((T - fine[i::n, j::n][:T.shape[0], :T.shape[1]]) ** 2).sum())         # noqa: E731
    T, fine = inside(b), fines(0)
    at, first = (mid, mid), left(T, fine, mid, mid)
    for step in (n, 2, 1):                                    # 粗く全部、それから近くを細かく
        span = range(-far, far + 1) if step == n else range(-2, 3)
        at = min(((i, j) for i in (at[0] + step * k for k in span) for j in (at[1] + step * k for k in span) if 0 <= i <= 2 * mid and 0 <= j <= 2 * mid), key=lambda q: left(T, fine, *q))
    best = min([left(T, fine, *at)] + [f for s in (.4, .7, 1.) for f in (left(T, fines(s), *at), left(inside(cv2.GaussianBlur(b, (0, 0), s)), fine, *at))])
    least = floor * T.size
    return best - least < (first - least) / 3 or first < 1.3 * least


def _gentle(H, r, d, stiff, knot, free=1.) -> np.ndarray:
    """½ sᵀHs − rᵀs ＋（d＋s の伸び縮みの重さ）が一番小さくなる一歩 s。重さは 2 乗、LIMIT を超えると 20 乗で効く。必ず下る分だけ進む。"""
    n, limit = len(d), LIMIT * free
    ease = 1 / (STRETCH * free * knot) ** 2
    far = lambda q: np.hypot(*(stiff @ q).T) / knot / limit                              # noqa: E731
    cost = lambda s: .5 * s @ H @ s - r @ s + .5 * ease * (limit * knot) ** 2 * float((far(d + s.reshape(2, n).T) ** 2 + far(d + s.reshape(2, n).T) ** 20 / 10).sum())      # noqa: E731
    s = np.zeros(2 * n)
    now = cost(s)
    for _ in range(25):
        q = d + s.reshape(2, n).T
        S = ease * (stiff.T @ stiff.multiply((1 + np.minimum(far(q), 4) ** 18)[:, None])).toarray()
        S = np.block([[S, np.zeros((n, n))], [np.zeros((n, n)), S]])
        way = np.linalg.solve(H + S + 1e-3 * np.eye(2 * n), r - H @ s - S @ q.T.ravel())
        t = 1.
        while t > 1e-3 and cost(s + t * way) > now:
            t /= 2
        if t <= 1e-3:
            break
        s, was = s + t * way, now
        now = cost(s)
        if np.abs(t * way).max() < .005 or was - now < 1e-4 * (abs(now) + 1):
            break
    return s.reshape(2, n).T


def bend(ref: np.ndarray, test: np.ndarray, miss_ref: np.ndarray, miss_test: np.ndarray, laid: Laid, loose: bool = False) -> Laid:
    """全体を重ねた後に残る、ゆるやかなずれを足した Laid。雑音で説明できる分しか合わなければ、何も足さない。明るさは、合わせてから渡す。

    倍は 1 と決めておく。ここで当てはめ直すと、地が広く物の少ない絵では、雑音に引かれて回すたびに 0 へ縮み、何も無い所を何 px も曲げる。

    節ごとのずれ d を、(差 − 明るさの傾き・d)² ÷ 雑音² と、となりの節との差² ÷ ありそうな伸び縮み² の和が一番小さくなるように解く。
    手がかりの無い所は、まわりに引かれて なだらかにつながる。変わった所は重みを下げるので、傷には引っぱられない。

    loose は、別の物どうし（人と人・右と左）の時。形のなだらかな違いそのものを大きく直す。同じ物の前と後には使わない（大きさの変化まで直してしまう）"""
    steps, free = (LOOSE, FREE) if loose else (BLURS, 1.)
    if laid.how == "確かめられない":
        return laid
    a, b = one_tone(ref, miss_ref, (test, miss_test), loose), one_tone(test, miss_test, (ref, miss_ref), loose)
    h, w = b.shape
    softs = {q: cv2.GaussianBlur(b, (0, 0), q) for q in dict.fromkeys(steps)}
    dull = {q: _duller(v) for q, v in softs.items()}
    skip = max(1, round(max(h, w) / 600))                                               # 大きい絵は、画素をとばして解く
    xs, ys = (np.arange(skip // 2, n, skip, dtype=np.float32) for n in (w, h))
    knot = KNOT * skip
    nx, ny = (max(2, int(np.ceil((n - 1) / knot)) + 1) for n in (w, h))
    X, Y = (sparse.csr_matrix(np.maximum(0, 1 - np.abs(v[:, None] / knot - np.arange(n)))) for v, n in ((xs, nx), (ys, ny)))
    P = sparse.kron(Y, X, format="csr")                                                 # 画素 ← 節（四つの節の間を、まっすぐつなぐ）
    n = nx * ny
    line = lambda k: sparse.diags([-1., 1.], [0, 1], shape=(k - 1, k))                    # noqa: E731
    stiff = sparse.vstack([sparse.kron(sparse.eye(ny), line(nx)), sparse.kron(line(ny), sparse.eye(nx))])
    d, kept = np.zeros((n, 2)), []
    def blind(how, blur):
        """手がかりにしない所：振り切れた所とその縁（ぼかすと、その分だけ外へにじむ）"""
        if laid.vague is None:
            return miss_test
        grow = np.ones((2 * int(round(2 * blur)) + 1,) * 2, np.uint8)
        was, new = (cv2.dilate(np.uint8(m), grow) for m in laid.vague)
        return miss_test | (new > 0) | (cv2.remap(was, *where(how, h, w), cv2.INTER_NEAREST, borderValue=0) > 0)
    grid = np.meshgrid(np.arange(w, dtype=np.float32) / knot, np.arange(h, dtype=np.float32) / knot)
    spread = lambda d: np.dstack([cv2.remap(np.float32(q.reshape(ny, nx)), *grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for q in d.T])      # noqa: E731    節のずれ → 画素ごとのずれ
    now = replace(laid, bend=np.zeros((h, w, 2), np.float32))
    pick = np.ix_(ys.astype(int), xs.astype(int))
    trust, looked = np.ones(P.shape[0]), 0

    def changed(now, d) -> np.ndarray:
        """ずれを直しても、そこの違いがほとんど減らず、そこだけをどう動かしても説明の付かない節。ずれたのでなく、そこの物が変わった
        （強い傷の縁の片側だけを、ずれで説明してしまう事がある）。減ったかどうかだけで決めると、まだ直している途中の強い縁まで、変化に見える"""
        far, on, s, both = [], np.zeros(P.shape[0], bool), None, []
        for how in (laid, now):
            A, gone = lay(a, miss_ref, how, (h, w))
            both.append(cv2.GaussianBlur(A, (0, 0), 1.))
            e = (softs[1.] - both[-1])[pick].ravel()
            ok = ~(gone | blind(how, 1.))[pick].ravel()
            e = e - np.median(e[ok])
            s = s or 1.4826 * np.median(np.abs(e[ok])) + 1e-6                             # 雑音の物差しは、同じ物を使う
            far.append(np.maximum(np.minimum((e / max(s, FINE)) ** 2, TOP) - 1, 0) * ok)
            on = on | ~ok
        many = np.maximum(P.T @ (~on).astype(float), 1.)
        was, still = (P.T @ (q * ~on) / many for q in far)
        mid = np.median(still)                                                           # 絵のどこにでも残る分（粒・雑音の裾）。これを引かないと、正しく直したずれまで「減っていない」に見える
        rare = still - mid > np.maximum(3 * 1.4826 * np.median(np.abs(still - mid)), STRONG)
        out = (np.hypot(*d.T) > BENT / 2) & rare & (still - mid > LEFT * (was - mid))
        if out.any():
            q = softs[1.] - both[0]
            q = (q - cv2.GaussianBlur(q, (0, 0), 4.))[pick].ravel()[~on]
            floor = float((1.4826 * np.median(np.abs(q - np.median(q)))) ** 2)
        for k in np.flatnonzero(out):
            out[k] = not _slid_here(softs[1.], both[0], int(k // nx * knot), int(k % nx * knot), int(knot), floor)
        return out
    for turn in range(-len(steps) + 1, 12):                                              # 初めの何回かは、ぼかした絵で大まかに（細い字や線は、ずれが太さを超えると、合わせ所を見失う）
        blur = steps[min(turn + len(steps) - 1, len(steps) - 1)]
        near = max(1., blur / 2) if loose else 1.                                         # px：まだこれくらいずれている、と見ておく
        soft, alone = softs[blur], 4 * np.pi * (blur ** 2 + .27)                          # alone：つながった雑音の、何画素で独立な 1 個か
        A, gone = lay(a, miss_ref, now, (h, w))
        A = cv2.GaussianBlur(A, (0, 0), blur)
        ok = ~(gone | blind(now, blur))[pick].ravel()
        T, W = soft[pick].ravel()[ok].astype(np.float64), A[pick].ravel()[ok].astype(np.float64)
        gx, gy = (cv2.Sobel(A, cv2.CV_32F, *o, scale=1 / 8)[pick].ravel()[ok].astype(np.float64) for o in ((1, 0), (0, 1)))
        if laid.strip:                                                                    # 帯：そった向きの手がかりは無い。横切る向きの動きだけを見る
            x, y = laid.strip
            g = y * gx - x * gy
            gx, gy = y * g, -x * g
        c = float(np.mean(T - W))
        for _ in range(3):
            e = T - W - c
            mid = np.median(e)
            s = 1.4826 * np.median(np.abs(e - mid)) + 1e-6
            e = e - mid
            wt = 1 / (1 + e * e / (9 * s * s + 9 * (gx * gx + gy * gy) * (near * max(.1, .5 ** max(turn, 0))) ** 2)) ** 2
            c = float((wt * (T - W)).sum() / (wt.sum() + 1e-12))
        e = T - W - c
        Q = P[ok]
        wt = wt / (max(s, FINE) ** 2 * alone / min(alone, skip * skip))                                   # なました画素の雑音はつながっているので、独立な数だけ数える
        steep = cv2.GaussianBlur(sum(cv2.Sobel(A, cv2.CV_32F, *o, scale=1 / 8) ** 2 for o in ((1, 0), (0, 1))), (0, 0), 2.)[pick].ravel()[ok]
        clue = np.clip(1 - 2 * FLAT / blur ** 2 * s ** 2 / np.maximum(steep, 1e-12), 0, 1)      # のっぺりした所の傾きは雑音が作った物。手がかりに数えない
        wt = wt * trust[ok] * clue
        G = [gx, gy]
        H = np.block([[(Q.T @ Q.multiply((wt * G[i] * G[j])[:, None]).tocsr()).toarray() for j in (0, 1)] for i in (0, 1)])
        r = np.concatenate([Q.T @ (wt * g * e) for g in G])
        if not loose:                                                                     # 細かさの違い（全体で一つ）で言える分は、ずれの手がかりに数えない
            q = (_duller(A) + dull[blur])[pick].ravel()[ok].astype(np.float64)
            f = np.concatenate([Q.T @ (wt * g * q) for g in G])
            much = float((wt * q * q).sum()) + 1e-12
            H, r = H - np.outer(f, f) / much, r - f * float((wt * q * e).sum()) / much
        step = _gentle(H, r, d, stiff, knot, free)
        d = d + step
        now.bend = spread(d)                                                              # 全体のずれを直した絵の座標で解いているので、画素のずれも調べる絵の座標のまま
        if loose and (turn in (0, 4) or turn < 0 and steps[turn + len(steps)] != blur):
            kept.append(d)
        if np.abs(step).max() < .02 or turn in (4, 8):
            # 伸び縮みが上限に当たった所は、なだらかなずれではない。そこの手がかりは使わず、まわりのずれからつなぐ（本物の変化を、途中まで直して崩さない）
            tight = np.hypot(*(stiff @ d).T) / knot > LIMIT * free
            wrong = abs(stiff).T @ tight.astype(float) > 0
            if not loose:
                wrong |= changed(now, d)
            if looked < 2 and (trust[(P @ wrong.astype(float)) > 0] > 0).any():
                looked += 1
                trust[(P @ wrong.astype(float)) > 0] = 0
            elif np.abs(step).max() < .02 and turn >= 0:
                break
    def left(how):
        A, gone = lay(a, miss_ref, how, (h, w))
        ok = ~(gone | blind(how, 1.))[pick].ravel()
        T, W = soft[pick].ravel()[ok], cv2.GaussianBlur(A, (0, 0), 1.)[pick].ravel()[ok]
        e = T - W
        for _ in range(3):
            e = e - np.median(e)
            s = 1.4826 * np.median(np.abs(e)) + 1e-6
            u = 1 / (1 + e * e / (9 * s * s)) ** 2
            e = e - (u * e).sum() / u.sum()
        return e, s
    first, s0 = left(laid)
    tried = [(_unlike(left(replace(laid, bend=spread(q)))[0], s0), k, q) for k, q in enumerate((d, *kept))]
    after, _, d = min(tried)                                                              # 別の物どうしでは、細かい段で行き過ぎる事がある（溶接の半分ほど）。いちばん良く合った段を採る
    now.bend = spread(d)
    better = (_unlike(first, s0) - after) * len(first) * min(16, skip * skip) / 16
    K = 1 / (STRETCH * free * knot) ** 2 * (stiff.T @ stiff).toarray()
    K = np.block([[K, np.zeros((n, n))], [np.zeros((n, n)), K]])
    free = float(np.trace(np.linalg.solve(H + K + 1e-3 * np.eye(2 * n), H)))              # 手がかりが実際に決めた節の数。雑音に合わせただけでも、合い方はこの数くらい良くなる
    most = np.hypot(*d.T).max()
    if most < BENT or better < 2 * n * .5 + 12 and not (free > 1 and better > free + np.sqrt(2 * free) and most > PLAIN):
        return laid
    now.how = "重ねた"
    return now
