"""明るさ合わせ：基準の絵を、調べる絵の明るさへ。倍・足し・ゆるい傾き・照明のむら。変わった所には引っぱられない。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import noise as NO
from .base import digits
from .kit import curl, knots, tukey
from .work import median

FADE = .05                               # 倍がこれより小さい答えは採らない。前の絵の物が何も写っていない事になり、「合わせた」とは言えない
EVEN = 1.                                # px：明るさを合わせる時の、ならし
TILES = 12                               # 明るさを合わせる時、見える所の一辺を、いくつの升目に分けて見るか
NARROW = .15                             # 見える所のこれだけの広さだけが支える「照明の傾き」は、照明でなく、そこの物が変わったとみなす
SPOILT = .1                              # その狭い所に合わせたせいで、残りの所の合い方が、これだけ（雑音の 2 乗を 1 として）悪くなっていれば、狭い所を外して合わせ直す


def _terms(shape, order: int) -> np.ndarray:
    y, x = np.meshgrid(np.linspace(-1, 1, shape[0], dtype=np.float32), np.linspace(-1, 1, shape[1], dtype=np.float32), indexing="ij")
    return np.stack([x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)])


class _Fit:
    """基準を、調べる絵の明るさへ合わせる道具。見える画素（多くて数万）の上で、T ≒ 倍（場所で少し変わってよい）× R ＋ 足し（ゆるい傾きまで）を解く。
    一つの答えは (九つの数：倍 3・足し 6, 画素ごとの重み, 残り)"""

    def __init__(self, ref, test, see, count, floor):
        self.count, self.shape = count, ref.shape
        self.mul, self.add = _terms(ref.shape, 1), _terms(ref.shape, 2)
        at = np.flatnonzero(see)
        self.at = at = at[:: max(1, len(at) // 40000)]
        n = np.maximum(cv2.GaussianBlur(see.astype(np.float32), (0, 0), EVEN), 1e-3)
        self.R, self.T = R, T = tuple((cv2.GaussianBlur(np.where(see, v, 0).astype(np.float32), (0, 0), EVEN) / n).ravel()[at].astype(np.float64) for v in (ref, test))
        self.mid, self.wide = mid, wide = float(median(R)), float(R.std()) or 1.
        self.X = np.concatenate([self.mul.reshape(3, -1)[:, at] * (R - mid) / wide, self.add.reshape(6, -1)[:, at]]).T
        self.keep = 1e-6 * len(T) * np.eye(9)
        # 初めの見当：倍 1 の時と、真ん中の値の比の時
        self.guess = [1., float(median(T)) / mid if mid else 1.]
        self.first = [e - median(e) for e in (T - k * R for k in self.guess)]
        # 「合っている」とみなす幅の下限。0 に近いと、背景に雑音の無い絵で、物の側の小さなばらつき（圧縮・丸め）が全部「合わない」になり、
        # 背景だけに合う答え（倍 0）を選ぶ。背景が静かな時は、物の側の画素のばらつきからも決める
        self.tiny = tiny = max(1e-4 * wide, .28 * floor)                      # .28：EVEN でならした後に残る、丸めの分
        things = np.abs(R - mid) > wide
        if min(NO.mad(e) for e in self.first) <= tiny and things.sum() > 50:
            self.tiny = max(tiny, min(.1 * wide, 1.4826 * min(float(median(np.abs(e[things]))) for e in self.first)))
        # 場所で変わる明るさを確かめる時の、升目
        side, across = max(8, int(np.sqrt(see.sum()) / TILES)), ref.shape[1]
        self.tile = np.unique(at // across // side * across + at % across // side, return_inverse=True)[1]
        self.px = np.bincount(self.tile)

    def weigh(self, e):
        return tukey(e, max(NO.mad(e), self.tiny))

    def settle(self, w):
        """倍も足しも合わせる"""
        X, T, b = self.X, self.T, None
        for _ in range(15):
            A = X * w[:, None]
            new = np.linalg.solve(A.T @ X + self.keep, A.T @ T)
            e = T - X @ new
            w = self.weigh(e)
            if b is not None and np.abs(new - b).max() < 1e-6 * (np.abs(new).max() + 1e-12):
                break
            b = new
        return new, w, e

    def shift(self, w, times):
        """倍を times と決めておき、足す方だけを合わせる"""
        t, P = self.T - times * (self.R - self.mid), self.X[:, 3:]
        for _ in range(15):
            A = P * w[:, None]
            q = np.linalg.solve(A.T @ P + self.keep[3:, 3:], A.T @ t)
            e = t - P @ q
            w = self.weigh(e)
        return np.concatenate([[times * self.wide, 0, 0], q]), w, e

    def refit(self, w, use, tiles: bool):
        """倍・足し・場所の傾きのうち、use の分だけを合わせる。tiles：升目の真ん中の値が大きく外れた所は、升目ごと外す（広く一様に変わった所は、画素で見ると裾に紛れる）"""
        P, T, b = self.X[:, use], self.T, None
        for _ in range(30):
            A = P * w[:, None]
            q = np.linalg.solve(A.T @ P + self.keep[:len(use), :len(use)], A.T @ T)
            e = T - P @ q
            w = self.weigh(e)
            if tiles:
                w = w * self.weigh(ndimage.median(e, self.tile, np.arange(len(self.px))))[self.tile]
            if b is not None and np.abs(q - b).max() < 1e-4 * (np.abs(q).max() + 1e-12):
                break
            b = q
        return np.bincount(use, q, 9), w, e

    def ground(self, v):
        """地（ゆるい曲がり）を引いた残り：物の側だけが飛び出して見える"""
        e, P = v - median(v), self.X[:, 3:]
        for _ in range(8):
            A = P * self.weigh(e)[:, None]
            e = v - P @ np.linalg.solve(A.T @ P + self.keep[3:, 3:], A.T @ v)
        return e

    def vote(self) -> bool:
        """もう一つの見当：地から飛び出た物の側だけを見て、倍を多数決（強さで重みを付けた中央値）で読む。物が少ないと、地の画素の数に負けて、本当の倍に着けない。
        戻り値：手がかりの物が 1〜2 個しか無いか"""
        up, now = self.ground(self.R), self.ground(self.T)
        stand = np.abs(up) > 6 * max(NO.mad(up), self.tiny)
        if stand.sum() <= 10:
            return False
        share, heavy = now[stand] / up[stand], np.abs(up[stand])
        order = np.argsort(share)
        k = float(share[order][np.searchsorted(np.cumsum(heavy[order]), .5 * heavy.sum())])
        if k > FADE:
            e = now - k * up
            self.first.append(e - median(e))
            self.guess.append(k)
        if stand.mean() >= .05:
            return False
        spot = np.zeros(self.shape, bool)
        spot.ravel()[self.at[stand]] = True
        return ndimage.label(ndimage.binary_dilation(spot, np.ones((3, 3), bool), 3))[1] < 3

    def even(self, a):
        """倍を小さくすると、基準の雑音まで小さくなり、背景がよく合って見える。その分を割り戻した残り。戻さないと、背景が広く物の少ない絵で、
        「倍 0」が必ず勝つ：変わっていない物を全部知らせ、消えた物は「倍が 0 になった」で飲み込む"""
        return a[2] / np.sqrt(1 + (a[0][0] / self.wide) ** 2 / self.count)

    def cost(self, a):
        return np.minimum((self.even(a) / self.s) ** 2, 9)

    def rest(self, a, b) -> float:
        """a が b より良くなった所のうち、いちばん良くなった NARROW の広さを除いた残りで、まだ a の方がどれだけ良いか（雑音だけの時の合い方を 1 として、画素あたり）"""
        more, n = np.bincount(self.tile, self.cost(b) - self.cost(a)), len(self.at)
        order = np.argsort(-more / self.px)
        return more[order][np.cumsum(self.px[order]) > NARROW * n].sum() / n

    def choose(self) -> tuple:
        """(選んだ答え, 倍も一緒に合わせたか)。消えた物・現れた物に引っぱられた所から始めると、間違った明るさのまま落ち着く。出発点をいくつか試し、一番多くの画素が合う物を採る"""
        least = FADE * self.wide
        starts = [np.ones(len(self.T)), *(self.weigh(e) for e in self.first[:2])]
        free = [a for a in map(self.settle, starts) if a[0][0] > least]
        ways = free + [self.shift(self.weigh(e), k) for k, e in zip(self.guess, self.first) if k > FADE]
        self.s = max(min(NO.mad(self.even(a)) for a in ways), self.tiny)
        best = min(range(len(ways)), key=lambda n: float(self.cost(ways[n]).sum()))
        # 場所で変わる明るさは、広い範囲が支える時だけ使う。大きな部品が一つ無くなると、そこだけに合う「照明の傾き」を作って、違いを消してしまう
        over, every = ways[best], np.arange(9)
        new, w, _ = over
        q = self.T - new[0] * self.X[:, 0]                        # 倍はそのままで、場所の傾きだけを消した答え
        level = float(median(q[w > 0])) if (w > 0).any() else float(median(q))
        same = np.array([new[0], 0, 0, level, 0, 0, 0, 0, 0]), self.weigh(q - level), q - level
        flat = min((a for a in (same, self.refit(w, every[[0, 3]], False)) if a[0][0] > least), key=lambda a: float(self.cost(a).sum()))
        slant = self.refit(flat[1], every, True)
        if slant[0][0] <= least:
            slant = flat
        if self.rest(over, flat) <= 0:                            # 傾きが、狭い所のためだけにある
            over = slant if self.rest(slant, flat) > 0 else flat
        elif self.rest(over, slant) < -SPOILT:                    # 傾きは本物だが、狭い所に引っぱられて、ほかの所の合い方を悪くしている
            over = slant
        return over, best < len(free) or over is not ways[best] and over is not same

    def unshrink(self, new, w) -> None:
        """雑音の乗った値どうしで線を引くと、倍がいつも小さく出て、暗い所・明るい所に偽の差が残る。基準の側の雑音の分を差し引く（new を書き換える）"""
        X, T, R, g = self.X, self.T, self.R, float(new[0]) / self.wide
        e, mean = T - X @ new, (w * R).sum() / w.sum()
        spread, noise = (w * (R - mean) ** 2).sum() / w.sum(), (w * e * e).sum() / w.sum()
        share = 1 - noise / (g * g + self.count) / max(spread, 1e-30) if g > 0 else 1.
        if .3 < share < 1:
            new[:3] /= share
            k = np.flatnonzero(new[3:]) + 3
            Q = X[:, k] * w[:, None]
            new[k] = np.linalg.solve(Q.T @ X[:, k] + 1e-6 * len(T) * np.eye(len(k)), Q.T @ (T - X[:, :3] @ new[:3]))


def match(ref: np.ndarray, test: np.ndarray, see: np.ndarray, count: int = 1, floor: float = 0., net: bool = False) -> tuple[np.ndarray, dict]:
    """基準を、調べる絵の明るさへ。倍（場所で少し変わってよい）と足し（ゆるい傾きまで）。変わった所には引っぱられない。floor：意味のある、いちばん小さい差"""
    fit = _Fit(ref, test, see, count, floor)
    few = fit.vote()
    (new, w, _), shrunk = fit.choose()
    if shrunk:                                                # 倍を先に決めた答えは、縮んでいない
        fit.unshrink(new, w)
    gain, plus = np.tensordot(new[:3], fit.mul, 1) / fit.wide, np.tensordot(new[3:], fit.add, 1)
    if net:
        now = gain.ravel()[fit.at] * (fit.R - fit.mid) + plus.ravel()[fit.at]
        more = _net(ref.shape, fit.at, now, fit.R - fit.mid, fit.T, w, fit.tiny)
        if median((gain + more[0])[see]) > FADE:              # 何も写っていない絵に合わせると、網が倍を 0 まで下げて、無くなった物を全部消してしまう
            gain, plus = gain + more[0], plus + more[1]
    out = (gain * (ref - fit.mid) + plus).astype(np.float32)
    g = float(median(gain[see]))
    told = {"times": round(g, 4), "plus": digits(median((out - ref)[see])), **_uneven(out, g * (ref - fit.mid) + float(median(plus[see])), see)}
    if few and abs(g - 1) > .1:                               # 物が 1〜2 個だけの時、「照明が変わった」と「その物が変わった」は、この絵だけでは分けられない
        told["unsure"] = True
    return out, told


def _uneven(out, same, see) -> dict:
    """場所で違う分（照明のむらとみなして引いた、広くゆるい濃さの違い）：値の何 % か（いちばん大きい所）と、その場所"""
    e = np.where(see, np.abs(out - same), 0)
    most = float(np.quantile(e[see], .99))
    y, x = np.unravel_index(int(np.where(e <= most, e, 0).argmax()), e.shape)
    lo, mid, hi = np.quantile(out[see], (.05, .5, .95))
    return {"uneven": round(100 * most / max(abs(float(mid)), float(hi - lo), 1e-30), 1), "uneven_at": [int(x), int(y)]}


NODES = 4                                # 照明のむらを表す網：絵の長い辺を、いくつに分けるか


def _net(shape, at, now, R, T, w, tiny):
    """決まった式で合わせた後に残る、照明のむら（倍と足し）を、なだらかな網で。戻り値（倍, 足し）に足す分

    合っている所（重み w）から始めて、少しずつ外へ広げる。むらの差はなだらかにつながるので、いつか届く。物が変わった所は、縁で差が跳ぶので、届かない"""
    h, W0 = shape
    far = max(h, W0) / NODES
    X, Y = (knots(np.arange(n), far, n) for n in (W0, h))
    pick = slice(None, None, max(1, len(at) // 8000))
    y, x = at[pick] // W0, at[pick] % W0
    B = (Y[y][:, :, None] * X[x][:, None, :]).reshape(len(y), -1)
    ny, nx = Y.shape[1], X.shape[1]
    n, r, t, u = nx * ny, R[pick], (T - now)[pick], w[pick]
    size = float(np.std(r)) + 1e-12
    A = np.concatenate([B * (r / size)[:, None], B], 1)
    D = curl(ny, nx)
    P = D.T @ D + PULL * np.eye(n)
    P = np.block([[10 * P, np.zeros((n, n))], [np.zeros((n, n)), P]])
    u = u if (u > 0).sum() > 100 else np.ones(len(t))
    s = max(NO.mad(t[u > 0]), tiny)
    level = float(np.ptp(np.quantile(now, (.02, .98))))
    if not level > tiny:                                      # 基準の絵が、のっぺりしている。むらと、物の違いを分ける手がかりが無い
        return 0., 0.
    hold = (s / (NET * level)) ** 2 * P * 4
    q, many = np.zeros(2 * n), -1
    for turn in range(60):
        U = A * u[:, None]
        q = np.linalg.solve(U.T @ A + hold, U.T @ t)
        e = t - A @ q
        e = e - median(e[u > 0])
        s = max(min(s, NO.mad(e[u > 0]) * 1.1), tiny)
        u, was = tukey(e, s), many
        many = int((u > 0).sum())
        if many < 100 or abs(many - was) < 4 and turn > 5:
            break
    whole = lambda c: Y @ c.reshape(ny, nx) @ X.T                                                    # noqa: E731
    return whole(q[:n]) / size, whole(q[n:])


PULL = .03                               # 手がかりの無い所で、決まった式の答えへ戻る強さ
NET = .1                                 # 網のとなりどうしの、ありそうな曲がり（値の幅に対して）


def change(d: np.ndarray, light: dict | None) -> np.ndarray:
    """基準の値が d だけ違ったら、明るさを合わせた後では、いくつの違いになるか"""
    return d * (light["times"] if light else 1.)
