"""明るさ合わせ：基準の絵を、調べる絵の明るさへ。倍・足し・ゆるい傾き・照明のむら。変わった所には引っぱられない。"""
from __future__ import annotations


import cv2
import numpy as np
from scipy import ndimage

from . import noise as NO

FADE = .05                               # 倍がこれより小さい答えは採らない。前の絵の物が何も写っていない事になり、「合わせた」とは言えない
EVEN = 1.                                # px：明るさを合わせる時の、ならし
TILES = 12                               # 明るさを合わせる時、見える所の一辺を、いくつの升目に分けて見るか
NARROW = .15                             # 見える所のこれだけの広さだけが支える「照明の傾き」は、照明でなく、そこの物が変わったとみなす
SPOILT = .1                              # その狭い所に合わせたせいで、残りの所の合い方が、これだけ（雑音の 2 乗を 1 として）悪くなっていれば、狭い所を外して合わせ直す


def _terms(shape, order: int) -> np.ndarray:
    y, x = np.meshgrid(np.linspace(-1, 1, shape[0], dtype=np.float32), np.linspace(-1, 1, shape[1], dtype=np.float32), indexing="ij")
    return np.stack([x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)])


def match(ref: np.ndarray, test: np.ndarray, see: np.ndarray, count: int = 1, floor: float = 0., net: bool = False) -> tuple[np.ndarray, dict]:
    """基準を、調べる絵の明るさへ。倍（場所で少し変わってよい）と足し（ゆるい傾きまで）。変わった所には引っぱられない。floor：意味のある、いちばん小さい差"""
    mul, add = _terms(ref.shape, 1), _terms(ref.shape, 2)
    at = np.flatnonzero(see)
    at = at[:: max(1, len(at) // 40000)]
    n = np.maximum(cv2.GaussianBlur(see.astype(np.float32), (0, 0), EVEN), 1e-3)
    R, T = ((cv2.GaussianBlur(np.where(see, v, 0).astype(np.float32), (0, 0), EVEN) / n).ravel()[at].astype(np.float64) for v in (ref, test))
    mid, wide = float(np.median(R)), float(R.std()) or 1.
    X = np.concatenate([mul.reshape(3, -1)[:, at] * (R - mid) / wide, add.reshape(6, -1)[:, at]]).T
    keep = 1e-6 * len(T) * np.eye(9)
    tukey = lambda e, s: np.where(np.abs(e) < 4.7 * s, (1 - (e / (4.7 * s)) ** 2) ** 2, 0)                        # noqa: E731
    # 「合っている」とみなす幅の下限。0 に近いと、背景に雑音の無い絵で、物の側の小さなばらつき（圧縮・丸め）が全部「合わない」になり、
    # 背景だけに合う答え（倍 0）を選ぶ。背景が静かな時は、物の側の画素のばらつきからも決める
    ways = (1., float(np.median(T)) / mid if mid else 1.)
    tiny = max(1e-4 * wide, .28 * floor)                      # .28：EVEN でならした後に残る、丸めの分
    things = np.abs(R - mid) > wide
    first = [T - k * R for k in ways]
    first = [e - np.median(e) for e in first]
    if min(NO.mad(e) for e in first) <= tiny and things.sum() > 50:
        tiny = max(tiny, min(.1 * wide, 1.4826 * min(float(np.median(np.abs(e[things]))) for e in first)))

    def settle(w, fix=None):
        """fix：倍を決めておき、足す方だけを合わせる"""
        b = None
        if fix is not None:
            t, P = T - fix * (R - mid), X[:, 3:]
            for _ in range(15):
                A = P * w[:, None]
                q = np.linalg.solve(A.T @ P + keep[3:, 3:], A.T @ t)
                e = t - P @ q
                w = tukey(e, max(NO.mad(e), tiny))
            return np.concatenate([[fix * wide, 0, 0], q]), w, e
        for _ in range(15):
            A = X * w[:, None]
            new = np.linalg.solve(A.T @ X + keep, A.T @ T)
            e = T - X @ new
            w = tukey(e, max(NO.mad(e), tiny))
            if b is not None and np.abs(new - b).max() < 1e-6 * (np.abs(new).max() + 1e-12):
                break
            b = new
        return new, w, e
    # 消えた物・現れた物に引っぱられた所から始めると、間違った明るさのまま落ち着く。出発点をいくつか試し、一番多くの画素が合う物を採る
    starts = [np.ones(len(T)), *(tukey(e, max(NO.mad(e), tiny)) for e in first)]
    tried = list(ways)
    # もう一つの出発点：地（ゆるい曲がり）から飛び出た物の側だけを見て、倍を多数決（強さで重みを付けた中央値）で読む。物が少ないと、地の画素の数に負けて、本当の倍に着けない
    def ground(v):
        e, q = v - np.median(v), 0.
        for _ in range(8):
            A = X[:, 3:] * tukey(e, max(NO.mad(e), tiny))[:, None]
            q = X[:, 3:] @ np.linalg.solve(A.T @ X[:, 3:] + keep[3:, 3:], A.T @ v)
            e = v - q
        return e
    up, now = ground(R), ground(T)
    stand = np.abs(up) > 6 * max(NO.mad(up), tiny)
    few = False
    if stand.sum() > 10:
        share, heavy = now[stand] / up[stand], np.abs(up[stand])
        order = np.argsort(share)
        k = float(share[order][np.searchsorted(np.cumsum(heavy[order]), .5 * heavy.sum())])
        if k > FADE:
            e = now - k * up
            first.append(e - np.median(e))
            tried.append(k)
        if stand.mean() < .05:
            spot = np.zeros(ref.shape, bool)
            spot.ravel()[at[stand]] = True
            few = ndimage.label(ndimage.binary_dilation(spot, np.ones((3, 3), bool), 3))[1] < 3
    # 倍を小さくすると、基準の雑音まで小さくなり、背景がよく合って見える。その分を割り戻して比べる。戻さないと、背景が広く物の少ない絵で、
    # 「倍 0」が必ず勝つ：変わっていない物を全部知らせ、消えた物は「倍が 0 になった」で飲み込む
    even = lambda a: a[2] / np.sqrt(1 + (a[0][0] / wide) ** 2 / count)                                           # noqa: E731
    ways = [settle(w) for w in starts]
    free = [a for a in ways if a[0][0] > FADE * wide]
    ways = free + [settle(tukey(e, max(NO.mad(e), tiny)), k) for k, e in zip(tried, first) if k > FADE]
    s = max(min(NO.mad(even(a)) for a in ways), tiny)
    cost = lambda a: np.minimum((even(a) / s) ** 2, 9)                                                            # noqa: E731
    best = min(range(len(ways)), key=lambda n: float(cost(ways[n]).sum()))
    (new, w, e), shrunk = ways[best], best < len(free)        # shrunk：倍も一緒に合わせた答え。雑音の分だけ、倍が縮んでいる
    # 場所で変わる明るさは、広い範囲が支える時だけ使う。大きな部品が一つ無くなると、そこだけに合う「照明の傾き」を作って、違いを消してしまう
    side = max(8, int(np.sqrt(see.sum()) / TILES))
    tile = np.unique(at // ref.shape[1] // side * ref.shape[1] + at % ref.shape[1] // side, return_inverse=True)[1]
    px, every = np.bincount(tile), np.arange(9)

    def rest(a, b):
        """a が b より良くなった所のうち、いちばん良くなった NARROW の広さを除いた残りで、まだ a の方がどれだけ良いか（雑音だけの時の合い方を 1 として、画素あたり）"""
        more = np.bincount(tile, cost(b) - cost(a))
        order = np.argsort(-more / px)
        return more[order][np.cumsum(px[order]) > NARROW * len(at)].sum() / len(at)

    def refit(w, use, tiles):
        """倍・足し・場所の傾きのうち、use の分だけを合わせる。tiles：升目の真ん中の値が大きく外れた所は、升目ごと外す（広く一様に変わった所は、画素で見ると裾に紛れる）"""
        P, b = X[:, use], None
        for _ in range(30):
            A = P * w[:, None]
            q = np.linalg.solve(A.T @ P + keep[:len(use), :len(use)], A.T @ T)
            e = T - P @ q
            w = tukey(e, max(NO.mad(e), tiny))
            if tiles:
                m = ndimage.median(e, tile, np.arange(len(px)))
                w = w * tukey(m, max(NO.mad(m), tiny))[tile]
            if b is not None and np.abs(q - b).max() < 1e-4 * (np.abs(q).max() + 1e-12):
                break
            b = q
        return np.bincount(use, q, 9), w, e
    q = T - new[0] * X[:, 0]                                  # 倍はそのままで、場所の傾きだけを消した答え
    level = float(np.median(q[w > 0])) if (w > 0).any() else float(np.median(q))
    same = np.array([new[0], 0, 0, level, 0, 0, 0, 0, 0]), tukey(q - level, max(NO.mad(q - level), tiny)), q - level
    flat = min((a for a in (same, refit(w, every[[0, 3]], False)) if a[0][0] > FADE * wide), key=lambda a: float(cost(a).sum()))
    slant, over = refit(flat[1], every, True), ways[best]
    if slant[0][0] <= FADE * wide:
        slant = flat
    if rest(over, flat) <= 0:                                 # 傾きが、狭い所のためだけにある
        over = slant if rest(slant, flat) > 0 else flat
    elif rest(over, slant) < -SPOILT:                         # 傾きは本物だが、狭い所に引っぱられて、ほかの所の合い方を悪くしている
        over = slant
    if over is not ways[best]:
        (new, w, e), shrunk = over, over is not same or shrunk
    # 雑音の乗った値どうしで線を引くと、倍がいつも小さく出て、暗い所・明るい所に偽の差が残る。基準の側の雑音の分を差し引く
    e = T - X @ new
    mean = (w * R).sum() / w.sum()
    spread, noise = (w * (R - mean) ** 2).sum() / w.sum(), (w * e * e).sum() / w.sum()
    g = float(new[0]) / wide
    share = 1 - noise / (g * g + count) / max(spread, 1e-30) if g > 0 else 1.
    if .3 < share < 1 and shrunk:                             # 倍を先に決めた答えは、縮んでいない
        new[:3] /= share
        k = np.flatnonzero(new[3:]) + 3
        Q = X[:, k] * w[:, None]
        new[k] = np.linalg.solve(Q.T @ X[:, k] + 1e-6 * len(T) * np.eye(len(k)), Q.T @ (T - X[:, :3] @ new[:3]))
    gain, plus = np.tensordot(new[:3], mul, 1) / wide, np.tensordot(new[3:], add, 1)
    now = gain.ravel()[at] * (R - mid) + plus.ravel()[at]
    if net:
        more = _net(ref.shape, at, now, R - mid, T, w, tiny, tukey)
        gain, plus = gain + more[0], plus + more[1]
    out = (gain * (ref - mid) + plus).astype(np.float32)
    g = float(np.median(gain[see]))
    told = {"times": round(g, 4), "plus": round(float(np.median((out - ref)[see])), 4), **_uneven(out, g * (ref - mid) + float(np.median(plus[see])), see)}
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


def _bumps(n, far):
    """なだらかな山を並べた基底（場所, 節）。3 次の B スプライン"""
    k = int(np.ceil((n - 1) / far)) + 3
    t = np.arange(n) / far - (np.arange(k)[:, None] - 1)
    q = np.abs(t)
    return np.where(q < 1, 2 / 3 - q * q + q ** 3 / 2, np.where(q < 2, (2 - q) ** 3 / 6, 0)).T


def _net(shape, at, now, R, T, w, tiny, tukey):
    """決まった式で合わせた後に残る、照明のむら（倍と足し）を、なだらかな網で。戻り値（倍, 足し）に足す分

    合っている所（重み w）から始めて、少しずつ外へ広げる。むらの差はなだらかにつながるので、いつか届く。物が変わった所は、縁で差が跳ぶので、届かない"""
    h, W0 = shape
    far = max(h, W0) / NODES
    X, Y = _bumps(W0, far), _bumps(h, far)
    pick = slice(None, None, max(1, len(at) // 8000))
    y, x = at[pick] // W0, at[pick] % W0
    B = (Y[y][:, :, None] * X[x][:, None, :]).reshape(len(y), -1)
    ny, nx = Y.shape[1], X.shape[1]
    n, r, t, u = nx * ny, R[pick], (T - now)[pick], w[pick]
    size = float(np.std(r)) + 1e-12
    A = np.concatenate([B * (r / size)[:, None], B], 1)
    second = lambda k: np.diff(np.eye(k), 2, axis=0)                                                                 # noqa: E731
    first = lambda k: np.diff(np.eye(k), 1, axis=0)                                                                  # noqa: E731
    D = np.concatenate([np.kron(np.eye(ny), second(nx)), np.kron(second(ny), np.eye(nx)), np.sqrt(2) * np.kron(first(ny), first(nx))])
    P = D.T @ D + PULL * np.eye(n)
    P = np.block([[10 * P, np.zeros((n, n))], [np.zeros((n, n)), P]])
    u = u if (u > 0).sum() > 100 else np.ones(len(t))
    s = max(NO.mad(t[u > 0]), tiny)
    level = float(np.ptp(np.quantile(now, (.02, .98))))
    hold = (s / (NET * level)) ** 2 * P * 4
    q, many = np.zeros(2 * n), -1
    for turn in range(60):
        U = A * u[:, None]
        q = np.linalg.solve(U.T @ A + hold, U.T @ t)
        e = t - A @ q
        e = e - np.median(e[u > 0])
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
