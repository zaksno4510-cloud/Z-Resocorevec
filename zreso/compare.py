"""基準の絵と調べる絵の、違う所を見つけて測る。物差しは、決まった数でなく、その絵の雑音。

  合わせる   基準の方だけを動かす（align）。全体の明るさの違いも当てはめ、合わせた分を必ず答えに書く（変化を黙って消さないため）
  雑音      差のばらつきを、明るさごとに測る（明るい所ほどざらつく絵もある）。急な縁には、重ね残りの分を足す
  見つける   丸い窓 5 段と、細長い窓 16 方向 2 長さで、弱く広い差も細い差も集める。いちばん確かな所から一つずつ取り出し、
            その分を差し引いてから次を探す（強い傷のすそを、別の傷と数えないため）
  しきい値   「傷の無い絵 1 枚あたり、偶然の知らせを何回まで許すか」から決める。値の単位にも分野にも関係しない
  言う事    違う所のほかに、比べていない所・振り切れて見えない所・この絵で見つけられる一番弱い差
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import ndimage, stats

from . import align as AL, cause as CA, focus as FO, habit as HB, palette as PL, rarity as RA, shapes as SH, size as Z0, tilt as TL, waver as WV
from .read import Picture
from .say import phrase

ROUND = (.7, 1.4, 2.8, 5.6, 11.2)        # px：丸い窓の広さ（標準偏差）
LONG = ((1., 5.), (1., 10.))             # px：細長い窓の（太さ, 長さ）
WAYS = 16
NEARBY = 4.                              # 大きさの何倍までの近さなら、同じ物が動いたとみなすか
JOIN = 10.                               # px：切れ端どうしのすき間が、長さの半分（ただしここまで）なら、一つの物
ALIKE = 4.                              # 差の大きさがこの倍より違う物は、近くても別の物
TRACE = 3.                               # 線をたどる時、雑音の何倍までを「続いている」とみなすか
LINES = .01                              # 傷の無い絵 1 枚あたり、偶然の線を何回まで許すか
ENDS = 8                                 # いちばん暗い段と明るい段を、さらに分ける数
FADE = .05                               # 倍がこれより小さい答えは採らない。前の絵の物が何も写っていない事になり、「合わせた」とは言えない
EVEN = 1.                                # px：明るさを合わせる時の、ならし
TILES = 12                               # 明るさを合わせる時、見える所の一辺を、いくつの升目に分けて見るか
NARROW = .15                             # 見える所のこれだけの広さだけが支える「照明の傾き」は、照明でなく、そこの物が変わったとみなす
SPOILT = .1                              # その狭い所に合わせたせいで、残りの所の合い方が、これだけ（雑音の 2 乗を 1 として）悪くなっていれば、狭い所を外して合わせ直す
PLAIN = 5.                               # 雑音の何倍までを、雑音を測るのに使うか
BINS = 24                                # 雑音を測る、明るさの段
ENOUGH = 60000                           # 画素：ばらつきを測るのに使う数
MOST = 300                               # 一つずつ取り出す数の上限
MANY = .05                               # 見える所のこれだけ以上が違えば、位置の間違いも疑う
TWO = .8                                # 画素のこれだけ以上が白か黒の端にある絵は、2 値の絵とみなす
FAINT = .1                              # 2 値の絵で、白と黒の差の何割より小さい差を、雑音とみなすか
LEFT = (.05, .15)                        # 直したずれのうち、直し残りとみなす分（px, 直した量に対する割合）
SLIP = .76                               # 縁の違いの、これだけ以上が、その範囲のずれとさざ波で説明できれば、直し残り
LITTLE = .7                              # 重なりがこれより少ない時も
WIDE = .35                               # 見える所のこれだけ以上が違えば、同じ物の前後とは言わない
TELL = (3., 8., 20.)                     # px：見つけられる弱さを言う、丸い傷の直径
# 良品どうしの違いの、いちばん大きい物の何倍までを「良品の範囲」、何倍からを「確か」と言うか（その間は候補）。良品が少ないほど、いちばん大きい物も小さく出るので、倍を上げる。
# 8 枚での 1.25 と 2 は、本物の基板写真（VisA、調整用の 32 枚）で決めた。ほかの枚数は、ふつうの散らばりなら同じ割合で偶然に越える倍（16 枚から先は、本物のすその重さを見て下げない）
UNEVEN = 1.5                             # 広くゆるい濃さの違いが、良品どうしの一番大きい物の何倍なら、書いて知らせるか
GOODS = (2, 3, 4, 5, 6, 8, 12, 16), (3.16, 2.13, 1.73, 1.54, 1.4, 1.25, 1.08, 1.), (8.55, 4.37, 3.22, 2.65, 2.33, 2., 1.66, 1.5)
WANDER, FAR = 2, 8       # px：良品どうしで、部品の置き場所が動く分と、別の物どうし（人と人）で動く分
APART = 4.               # px：別の物どうし（人と人・右と左）で、なだらかなずれを直した後にも残る、縁の場所の違い
ROUND_ONE = "丸い影"      # 正常な人たちの範囲から外れた、丸い影（差ではなく、形の強さで見つけた物）の名前
OUTSIDE = "範囲の外"      # 別の物どうし（別の人たち・一本ずつ違う溶接）の台帳と比べた時の名前。前の絵ではないので、「増えた」「消えた」とは言えない


class CompareError(ValueError):
    pass


WEAK, ABOVE, SPECK, SOFT = .1, 3., 4, (1., 2.5)      # 弱い差：差が大きい方から何割か・雑音の何倍より上か・何 px 以上か
SHARED = .7                  # 良品のその所の違いが、傷らしい所の違いのこの割合より大きければ「似た違いがある」と数える

@dataclass
class Rules:
    """分野の決まり。書いていない所は、どの分野でも使える値。"""
    name: str = "general"
    false_per_picture: float = .05       # 傷の無い絵 1 枚あたり、偶然の知らせをここまで許す
    maybe_per_picture: float = 1.        # 「候補」（弱くて言い切れない所）を、偶然だけなら 1 枚あたり何個まで見せるか。0 なら見せない
    least: float | None = None           # これより小さい差は、違いと数えない（値の単位で）
    light: str = "fit"                   # fit：全体の明るさの違いを合わせる　keep：合わせない（値そのものに意味がある時）
    least_px: int = 1                    # これより小さい所は数えない
    bend: bool = True                    # 呼吸や置き方による、広い範囲のなだらかなずれを直す（直した量は答えに書く）
    tilt: bool = True                    # 斜めから撮った分（パース）を直す。平らな面の絵で効く（何度傾いていたかは答えに書く）
    loose: bool = False                  # 別の物どうし（人と人・右と左）を比べる。形のなだらかな違いそのものを、大きく直してから比べる
    focus: bool = True                   # 二枚の細かさ（ぼけ方）が違う時、細かい方を粗い方にそろえる
    waver: bool = True                   # 縁が絵の全体で 1〜2 px ゆれている時、その範囲の動きを、違いでなく「ふだんの揺れ」（灰）とみなす
    clip: bool = True                    # いちばん上・下の値は「振り切れて分からない」とみなす。塗った色そのものの絵では False
    turned: bool = True                  # そのままで比べられない時は、大きく回した位置も試す
    through: bool = False                # 透かして見た絵（X 線など）。丸い穴や塊は縁ほど薄く写るので、大きさを球とみて測る
    evidence: tuple = ()                 # 本物の絵で確かめた記録


def _kernels() -> list[np.ndarray]:
    out = []
    for s in ROUND:
        r = int(np.ceil(3 * s))
        g = np.exp(-np.arange(-r, r + 1) ** 2 / 2 / s ** 2)
        out.append(np.outer(g, g))
    for thin, long in LONG:
        r = int(np.ceil(2.5 * long))
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        for k in range(WAYS):
            c, s = np.cos(np.pi * k / WAYS), np.sin(np.pi * k / WAYS)
            out.append(np.exp(-((c * x + s * y) / long) ** 2 / 2 - ((-s * x + c * y) / thin) ** 2 / 2))
    return [np.float32(k / np.sqrt((k ** 2).sum())) for k in out]           # 独立な雑音なら、窓を通しても 1 のまま


KERNELS = _kernels()


def _threshold(times: float, pixels: int, colours: int) -> float:
    """雑音だけの絵で、偶然に超える回数が、1 枚あたり times 回になる高さ。
    窓の広さの分だけ独立な見方は減る。なめらかにつながった絵では、山の数は高さの 2 乗に比例して増える（÷9 は、雑音だけの絵 640 枚で確かめた値）"""
    looks = pixels * sum(1 / (k > k.max() * .5).sum() for k in KERNELS)
    k = 5.
    for _ in range(20):
        k = float(np.sqrt(stats.chi2.isf(min(times / looks / max(1., k * k / 9), .01), colours)))
    return k


def _filter(v: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(v, cv2.CV_32F, k, borderType=cv2.BORDER_CONSTANT)


def _mad(v: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.


def _terms(shape, order: int) -> np.ndarray:
    y, x = np.meshgrid(np.linspace(-1, 1, shape[0], dtype=np.float32), np.linspace(-1, 1, shape[1], dtype=np.float32), indexing="ij")
    return np.stack([x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)])


def _match_light(ref: np.ndarray, test: np.ndarray, see: np.ndarray, count: int = 1, floor: float = 0., net: bool = False) -> tuple[np.ndarray, dict]:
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
    if min(_mad(e) for e in first) <= tiny and things.sum() > 50:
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
                w = tukey(e, max(_mad(e), tiny))
            return np.concatenate([[fix * wide, 0, 0], q]), w, e
        for _ in range(15):
            A = X * w[:, None]
            new = np.linalg.solve(A.T @ X + keep, A.T @ T)
            e = T - X @ new
            w = tukey(e, max(_mad(e), tiny))
            if b is not None and np.abs(new - b).max() < 1e-6 * (np.abs(new).max() + 1e-12):
                break
            b = new
        return new, w, e
    # 消えた物・現れた物に引っぱられた所から始めると、間違った明るさのまま落ち着く。出発点をいくつか試し、一番多くの画素が合う物を採る
    starts = [np.ones(len(T)), *(tukey(e, max(_mad(e), tiny)) for e in first)]
    tried = list(ways)
    # もう一つの出発点：地（ゆるい曲がり）から飛び出た物の側だけを見て、倍を多数決（強さで重みを付けた中央値）で読む。物が少ないと、地の画素の数に負けて、本当の倍に着けない
    def ground(v):
        e, q = v - np.median(v), 0.
        for _ in range(8):
            A = X[:, 3:] * tukey(e, max(_mad(e), tiny))[:, None]
            q = X[:, 3:] @ np.linalg.solve(A.T @ X[:, 3:] + keep[3:, 3:], A.T @ v)
            e = v - q
        return e
    up, now = ground(R), ground(T)
    stand = np.abs(up) > 6 * max(_mad(up), tiny)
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
    ways = free + [settle(tukey(e, max(_mad(e), tiny)), k) for k, e in zip(tried, first) if k > FADE]
    s = max(min(_mad(even(a)) for a in ways), tiny)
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
            w = tukey(e, max(_mad(e), tiny))
            if tiles:
                m = ndimage.median(e, tile, np.arange(len(px)))
                w = w * tukey(m, max(_mad(m), tiny))[tile]
            if b is not None and np.abs(q - b).max() < 1e-4 * (np.abs(q).max() + 1e-12):
                break
            b = q
        return np.bincount(use, q, 9), w, e
    q = T - new[0] * X[:, 0]                                  # 倍はそのままで、場所の傾きだけを消した答え
    level = float(np.median(q[w > 0])) if (w > 0).any() else float(np.median(q))
    same = np.array([new[0], 0, 0, level, 0, 0, 0, 0, 0]), tukey(q - level, max(_mad(q - level), tiny)), q - level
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
    s = max(_mad(t[u > 0]), tiny)
    level = float(np.ptp(np.quantile(now, (.02, .98))))
    hold = (s / (NET * level)) ** 2 * P * 4
    q, many = np.zeros(2 * n), -1
    for turn in range(60):
        U = A * u[:, None]
        q = np.linalg.solve(U.T @ A + hold, U.T @ t)
        e = t - A @ q
        e = e - np.median(e[u > 0])
        s = max(min(s, _mad(e[u > 0]) * 1.1), tiny)
        u, was = tukey(e, s), many
        many = int((u > 0).sum())
        if many < 100 or abs(many - was) < 4 and turn > 5:
            break
    whole = lambda c: Y @ c.reshape(ny, nx) @ X.T                                                    # noqa: E731
    return whole(q[:n]) / size, whole(q[n:])


PULL = .03                               # 手がかりの無い所で、決まった式の答えへ戻る強さ
ODD = 1.5                                # 良品どうしの一番大きい違いの何倍を越えたら、くせとして引かないか
CLEAR = 5.5                              # その時の、雑音に対する強さの下限
DOUBT = .6                               # 重ねた後の形の似かたが、これより低ければ、向きを疑って、全部の向きから探し直す
NET = .1                                 # 網のとなりどうしの、ありそうな曲がり（値の幅に対して）


def _curve(e, v, g, floor, ends):
    """(明るさの段, その段の雑音)"""
    edges = np.quantile(v, np.linspace(0, 1, BINS + 1))
    if ends:                                                  # 画素の数で等分すると、少ししかない明るい所が一段にまとまり、雑音を小さく見てしまう。両端の段は、明るさでも分ける
        edges = np.concatenate([edges, np.linspace(edges[-2], edges[-1], ENDS + 1), np.linspace(edges[0], edges[1], ENDS + 1)])
    edges = np.unique(edges)
    mids, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (v >= lo) & (v <= hi)
        b &= g <= np.quantile(g[b], .5) if b.sum() > 200 else True
        if b.sum() >= 80:
            mids.append(float(np.median(v[b])))
            sig.append(max(_mad(e[b]), floor))
    sig = np.float64(sig)
    if len(sig) > 4:                                          # 一段だけ飛び出た値は、傷か縁のせい
        sig = np.maximum(ndimage.median_filter(sig, 3, mode="nearest"), floor)
    return np.float64(mids), sig


def _read_curve(level, mids, sig):
    out = np.interp(level, mids, sig)
    if len(sig) > 4 and mids[-1] > mids[len(mids) // 2]:      # 測れた段より明るい所は、明るいほど雑音も増える絵なら、その増え方で延ばす（光の粒の数では、分散が明るさに比例）
        q, k = sig ** 2, len(sig) // 2
        slope = max(0., (q[-1] - q[k]) / (mids[-1] - mids[k]))
        out = np.where(level > mids[-1], np.sqrt(q[-1] + slope * np.maximum(level - mids[-1], 0)), out)
    return out.astype(np.float32)


def _noise(r: np.ndarray, level: np.ndarray, steep: np.ndarray, use: np.ndarray, floor: float) -> tuple[np.ndarray, float]:
    """(平らな所での雑音の大きさ（画素ごと）, 縁の急さ 1 あたりの重ね残り)"""
    at = np.flatnonzero(use)
    at = at[:: max(1, len(at) // 150000)]
    e, v, g = r.ravel()[at], level.ravel()[at], steep.ravel()[at]
    mids, sig = _curve(e, v, g, floor, False)
    if not len(mids):
        return np.full(r.shape, max(_mad(e), floor), np.float32), 0.
    # 二回目：はっきり違う所を除いて、細かい段で。除かないと、強い傷が自分の画素で「雑音の大きい段」を作り、自分を隠す
    calm = np.abs(e) < PLAIN * _read_curve(v, mids, sig)
    fine = _curve(e[calm], v[calm], g[calm], floor, True) if calm.sum() > 1000 else (mids, sig)
    mids, sig = fine if len(fine[0]) else (mids, sig)
    sigma = _read_curve(level, mids, sig)
    # 急な所での余り。2 割の外れまで入れて測る（重ね残りは、縁に沿ってまだらに出る）
    s, k = sigma.ravel()[at], 0.
    hard = g > np.quantile(g, .9)
    hard &= g > 3 * s
    if hard.sum() > 50:
        over = np.quantile(np.maximum(e[hard] ** 2 - (1.5 * s[hard]) ** 2, 0) / g[hard] ** 2, .9)
        k = float(np.sqrt(over)) / 1.28
    return sigma, k


def _change(d: np.ndarray, light: dict | None) -> np.ndarray:
    """基準の値が d だけ違ったら、明るさを合わせた後では、いくつの違いになるか"""
    return d * (light["times"] if light else 1.)


def _over(f, soft, m, most) -> float:
    """重ね残りが、この窓でどれだけ残るか。縁の近くの実際の値から測る（同じ向きに出るとは限らない）。"""
    near = (soft > np.quantile(soft, .8)) & (soft > .05)
    if near.sum() < 100:
        return most if near.any() else 0.
    f2 = (f[near] ** 2).mean(-1)
    return min(most, float(np.sqrt(np.quantile(np.maximum(f2 - (1.5 * m) ** 2, 0) / soft[near] ** 2, .99))) / 2.33)


def _steep(v: np.ndarray) -> np.ndarray:
    n = np.ones((3, 3), np.uint8)
    s = cv2.GaussianBlur(v, (0, 0), .7)
    return cv2.morphologyEx(s, cv2.MORPH_GRADIENT, n)


def _prepare(p: Picture) -> tuple[np.ndarray, np.ndarray]:
    v = p.values.astype(np.float32)
    if p.colours == "色と透け":                                # 透けた所の下に隠れた色は、見えないので比べない
        top = p.limits[1] if p.limits else 1.
        v = np.dstack([v[..., :-1] * v[..., -1:] / top, v[..., -1]])
    v = v[..., None] if v.ndim == 2 else v
    miss = ~np.isfinite(v).all(-1)
    return v, miss




def compare(ref: Picture, test: Picture, rules: Rules | None = None, leave: np.ndarray | None = None, laid: AL.Laid | None = None, goods: np.ndarray | None = None) -> dict:
    """基準の絵 ref と、調べる絵 test の、違う所。leave は比べない範囲（調べる絵と同じ大きさの真偽）。laid は、もう分かっている重ね方（あれば、位置を探さない）。
    goods は、良品どうし（正常どうし）の違い（枚, 高さ, 幅, 色）で、調べる絵の場所と明るさに直した物。台帳（normal）が基準の時は、台帳が持っている"""
    rules = rules or Rules()
    if ref.loose and not rules.loose:
        rules = replace(rules, loose=True, tilt=False)        # 人ごとに形の違う台帳
    got = _compare(ref, test, rules, leave, False, laid, goods)
    if rules.turned and laid is None and not rules.loose and got.get("place", {}).get("agree", 1.) < DOUBT and not got.get("place_matters"):
        got = _turned(ref, test, rules, leave, goods, got)
    whole = 1. if ref.missing is None else 1 - float(ref.missing.mean())          # 台を見ない台帳などで、初めから見えない分は、重なりの少なさに数えない
    if rules.turned and (got.get("place_matters") or got.get("differs", 0) > MANY or got.get("seen", 1) < LITTLE * whole):
        # 違う所が多過ぎる時・重なりが少ない時は、位置の間違いを疑う。大きく回した答えの方が、はっきりよく合えばそちら
        again = _compare(ref, test, rules, leave, True, None, goods)
        a, b = (g.get("place", {}).get("agree", -1.) for g in (got, again))
        if again["verdict"] != "比べられない" and 1 - b < .5 * (1 - a):
            got = again
    turn = got.get("place", {}).get("turn", 0.)
    if abs(turn) > AL.NEAR:
        got["notes"].append(phrase("絵が大きく回っていた（{0:g} 度）ので、回して合わせた", turn))
    got.pop("place_matters", None)
    return got


def _turned(ref, test, rules, leave, goods, got) -> dict:
    """形の似かたが弱いまま重なっている時：逆さ・横向きなど、全部の向きから探し直す。似た部品が並ぶ物は、逆さでも半端に合ってしまう。
    はっきりよく合う向きがあった時だけ、そちらで比べ直す"""
    (a, ma), (b, mb) = _prepare(ref), _prepare(test)
    laid = AL.align(a, b, ma, mb if leave is None else mb | np.asarray(leave, bool), True, False, vague(ref, test, rules))
    if laid.how != "重ねた" or 1 - laid.agree >= .5 * (1 - got["place"]["agree"]):
        return got
    again = _compare(ref, test, rules, leave, True, None, goods)
    return got if again["verdict"] == "比べられない" else again


def _ends(ref: Picture, test: Picture, laid, ma, shape) -> tuple[np.ndarray, np.ndarray]:
    """振り切れた所（上の端 1、下の端 -1）：基準の物を、調べる絵の場所に置いた物（画素の間は、あいだの値）と、調べる絵の物"""
    a, b = (np.atleast_3d(p.ends) for p in (ref, test))
    if a.shape[2] != b.shape[2] or not a.any():
        return np.zeros((*shape, b.shape[2]), np.float32), b
    return np.atleast_3d(AL.lay(a.astype(np.float32), np.zeros(ma.shape, bool), laid, shape, cv2.INTER_CUBIC)[0]), b


def _solid(m) -> np.ndarray:
    """まとまって振り切れた所（まわり 7 × 7 px の 7 割より多くが振り切れた所と、その縁）。値が端に近い所で、雑音がたまたま端に付いただけの画素は、数えない"""
    core = cv2.blur(m.astype(np.float32), (7, 7)) > .7
    return m & (cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).reshape(m.shape)


def vague(ref: Picture, test: Picture, rules: Rules) -> tuple | None:
    """それぞれの絵の、まとまって振り切れた所とその縁。露出が違うと、縁の見える場所が動く（線の量が 1 割違う鋳物の絵で .2〜.4 px）ので、位置の手がかりにしない。別の物どうし（loose）は、形の違いの方がずっと大きいので、そのまま"""
    if rules.loose or not rules.clip:
        return None
    out = [cv2.dilate(np.uint8(_solid(np.abs(np.atleast_3d(p.ends)) > .02).any(-1)), np.ones((7, 7), np.uint8)) > 0 for p in (ref, test)]
    return tuple(out) if any(m.any() for m in out) else None


def blown(ref: Picture, test: Picture, laid, ma, shape) -> np.ndarray:
    """二枚とも同じ端に、まとまって振り切れていて、本当の値がどちらも分からない所（高さ, 幅, 色）。明るさ合わせに入れると、倍が何割も狂う（振り切れた空気は、線の量が変わっても同じ値のまま）"""
    a, b = _ends(ref, test, laid, ma, shape)
    return _solid(((a > .5) & (b > 0)) | ((a < -.5) & (b < 0)))


def _bounded(r, a, b) -> np.ndarray:
    """差 r のうち、振り切れだけで説明できる分を 0 に。振り切れた値は「それ以上」「それ以下」としか分からない：
    基準が上に振り切れていれば、今の方が明るいのは当たり前。暗い時だけが違い。今が上に振り切れていれば、明るい時だけが違い。
    まとまって振り切れた所と、その縁だけ。雑音がところどころ端に付いただけの所で片方の向きを消すと、残った向きへ平均がかたより、違いに見える"""
    near = cv2.dilate(_solid((np.abs(a) > .5) | (b != 0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    r = np.where(near & ((a > .02) | (b < 0)), np.minimum(r, 0), r)
    return np.where(near & ((a < -.02) | (b > 0)), np.maximum(r, 0), r)


def _for_bend(a, b, ma, mb, laid, ref, test, rules):
    """なだらかなずれを見るための b。照明のむらと、雑音のくせを引いた絵。どちらも、縁の無い所を何 px も曲げて見せるため"""
    A, gone = AL.lay(a, ma, laid, mb.shape)
    use = ~(gone | mb)
    if use.sum() < 400:
        return b
    A, out, lost, whole = A.reshape(b.shape), b.copy(), blown(ref, test, laid, ma, mb.shape), use
    for c in range(b.shape[2]):
        use = whole & ~lost[..., c] if (whole & ~lost[..., c]).sum() >= 400 else whole
        A0, b0 = np.where(gone, np.median(A[..., c][use]), A[..., c]), np.where(mb, 0, b[..., c])
        fit, light = _match_light(A0, b0, use, ref.count, _least(ref, test, A0), net=not rules.loose and a.shape[2] == 1) if rules.light == "fit" else (A0, None)
        r = np.where(use, b0 - fit, 0)
        sigma, _ = _noise(r, cv2.GaussianBlur((fit + np.where(use, b0, fit)) / 2, (0, 0), 1.), _steep(fit), use, _least(ref, test, fit))
        habit = HB.find(r / sigma, use, 5.5, fit / sigma)
        r = r - habit.lines * sigma if habit else r
        if light and light["times"] > .05:
            out[..., c] = np.where(use, A0 + r / light["times"], b[..., c])
        elif habit:
            out[..., c] = np.where(use, fit + r, b[..., c])
        if use is not whole:                                  # どちらも振り切れた所には、ずれの手がかりが無い。違いは無い事にする
            out[..., c] = np.where(whole & ~use, A0, out[..., c])
    return out


def _least(ref, test, fit) -> float:
    """雑音は、丸めの分より小さくは言わない"""
    return max(.29 * max(abs(ref.step), abs(test.step)) * np.sqrt(2), 1e-7 * float(np.abs(fit).max() + 1e-30))


def _compare(ref, test, rules, leave, far, laid=None, goods=None) -> dict:
    """場所は全部、調べる絵の画素で言う（左上の画素のまん中が 0, 0）。"_" の中は、図を描くための配列。"""
    a, ma = _prepare(ref)
    b, mb = _prepare(test)
    base = {"size": [b.shape[1], b.shape[0]], "unit": test.unit, "spacing_mm": test.spacing, "rules": rules.name, "notes": [*(phrase("基準：{0}", n) for n in ref.notes), *test.notes]}
    cannot = lambda why, **more: {"verdict": "比べられない", "why": why, **base, "changes": [], **more, "_": {}}          # noqa: E731
    if a.shape[2] != b.shape[2]:
        if 1 in (a.shape[2], b.shape[2]):
            return cannot("片方は灰、片方は色の絵です")
        return cannot("透けのある絵と、無い絵です")
    if ref.unit != test.unit and ref.unit and test.unit:
        return cannot(phrase("値の単位が違います（{0} と {1}）", ref.unit, test.unit))
    if ref.stored.shape == test.stored.shape and ref.stored.dtype == test.stored.dtype and (ref.slope, ref.intercept) == (test.slope, test.intercept) \
            and np.array_equal(ref.stored, test.stored, equal_nan=ref.stored.dtype.kind == "f"):
        return {"verdict": "同じ", **base, "changes": [], "seen": round(float((~mb).mean()), 4), "_": {}}
    if ma.all() or mb.all():
        return cannot("値のある画素がありません")
    leave = np.zeros(mb.shape, bool) if leave is None else np.asarray(leave, bool)
    if leave.shape != mb.shape:
        raise CompareError("比べない範囲の大きさが、調べる絵と違います")

    given = laid is not None
    laid = laid or AL.align(a, b, ma, mb | leave, far, rules.loose, vague(ref, test, rules))
    if laid.how == "動かさない":
        base["notes"].append("同じ形がくり返す絵で、位置が一つに決まらない。動かさなくても一か所を除いて合うので、動かさずに比べた")
    if rules.tilt and not given and laid.how != "動かさない":
        laid = TL.tilt(a, b, ma, mb | leave, laid)
    if rules.bend:
        stiff, laid = laid, AL.bend(a, _for_bend(a, b, ma, mb | leave, laid, ref, test, rules), ma, mb | leave, laid, rules.loose)
    A, gone = AL.lay(a, ma, laid, mb.shape)
    A = A if A.ndim == 3 else A[..., None]
    see, keen = ~(gone | mb | leave), None                    # keen：ぼけをそろえる前の二枚
    if rules.focus and see.sum() >= 400 and not (rules.loose and ref.count <= 1) and (laid.M.shape != (2, 3) or laid.bend is not None or not np.array_equal(laid.M, np.eye(2, 3))):
        clear = see                                           # 振り切れた縁は、頭が平らに切れて、ぼけた縁や、くっきりした縁に見える
        if rules.clip:
            lost = _solid((np.abs(_ends(ref, test, laid, ma, mb.shape)[0]) > .02) | (np.atleast_3d(test.ends) != 0)).any(-1)
            clear = see & (cv2.dilate(lost.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
        s0, s1 = FO.differ(A, b, clear, ref.sharp)
        s1 = 0. if rules.loose and ref.count > 1 else s1      # 別の物どうしの平均は、形の違いの分だけ必ずぼやける。今の絵が細かいのは、撮り方の違いではない
        if max(s0, s1) > 0:
            keen, A, b = (A, b), (FO.soften(A, gone, s0) if s0 else A), (FO.soften(b, mb, s1) if s1 else b)
            base["focus"] = {"was_px": round(s0, 2), "now_px": round(s1, 2)}
    base["place"], base["seen"] = laid.told, round(float(see.mean()), 4)
    if see.sum() < 400:
        return cannot("重なる所が、ほとんどありません", place_matters=True)
    blind, coarse, ends = np.zeros(mb.shape, bool), 0., None
    if rules.clip:
        if all((e != 0).all(-1).mean() > TWO and min((e > 0).mean(), (e < 0).mean()) > .01 for e in (np.atleast_3d(p.ends) for p in (ref, test))):
            base["notes"].append("白と黒だけの絵（2 値）。振り切れではなく、そういう値の絵として比べた。濃さの弱い違いは、絵になる前に消えていて分からない")
            coarse = FAINT * float(np.ptp(b[see]))            # 縁のまわりの、圧縮やぼけによるちらつきを、違いと言わない
        else:                                                 # 分からないのは、二枚とも同じ端に振り切れた所だけ。白が黒に変わった所は、一番大きい変化
            ends = _ends(ref, test, laid, ma, mb.shape)
            same = ((ends[0] > .5) & (ends[1] > 0)) | ((ends[0] < -.5) & (ends[1] < 0))
            blind = same.all(-1) & see
            base["clipped"] = round(float((same.any(-1) & see)[see].mean()), 4)
    use = see & ~blind
    if use.sum() < 400:
        return cannot("ほとんどの所が、振り切れています")
    if laid.how == "確かめられない":
        flat = [max(_mad(cv2.GaussianBlur(v[..., 0], (0, 0), 4)[m]) / (_mad((v[..., 0] - cv2.GaussianBlur(v[..., 0], (0, 0), 1))[m]) + 1e-9), 0) for v, m in ((np.nan_to_num(a), ~ma), (np.nan_to_num(b), use))]
        if max(flat) > 1. or a.shape != b.shape:
            return cannot("同じ形が見つからず、位置を合わせられません", place_matters=True)
        base["notes"].append("位置を確かめる手がかりが無い絵。ずれていないものとして比べた")

    C = a.shape[2]
    shaky = None
    if ref.spread is not None:                                # 正常の台帳が基準の時：場所ごとの、余分な揺れ
        from .normal import unrest
        shaky = np.dstack([unrest(a[..., c], ref.spread[..., c], ~ma) for c in range(C)])
        shaky = AL.lay(shaky, ma, laid, mb.shape)[0].reshape(*mb.shape, C)
        base["normals"] = ref.count
    b0 = np.where(mb[..., None], 0, b)
    own = None                                                # 良品どうしの違い（この絵の場所に置いた物）。これを大きく越えた所は、くせとして引かない。色の写真だけ（白黒の鋳物では、弱い傷の候補が減った）
    if ref.goods is not None and not rules.loose and C > 1:
        own = np.stack([AL.lay(g, ma, laid, mb.shape)[0].reshape(b0.shape) for g in ref.goods])
    R, light, sig, tilt, habits, lines, shade = np.zeros_like(b0), [], np.zeros_like(b0), np.zeros_like(b0), [], np.zeros_like(b0), np.zeros_like(b0)
    for c in range(C):
        A0 = np.where(gone, np.median(A[..., c][see]), A[..., c])
        fit, told = _match_light(A0, b0[..., c], use, ref.count, max(_least(ref, test, A0), coarse), net=ref.goods is not None and not ref.loose and C == 1) if rules.light == "fit" else (A0, None)
        light.append(told)
        if told and told["uneven"] >= 1:                      # 場所によるむらを直した分。一つの倍と足しだけで合わせた時との違い
            shade[..., c] = fit - told["times"] * A0
            shade[..., c] -= np.median(shade[..., c][use])
        r = raw = np.where(use, b0[..., c] - fit, 0)
        firm = use
        if ends is not None:                                  # 雑音は、振り切れの分を 0 に直す前の差で測る。まとまって振り切れた所には、ゆれが写らないので使わない
            lift, now = (e[..., c] for e in ends)
            r = _bounded(raw, lift, now).astype(np.float32)
            q = use & ~_solid((np.abs(lift) > .5) | (now != 0))
            firm = q if q.sum() >= 400 else use
        level, steep = cv2.GaussianBlur((fit + np.where(use, b0[..., c], fit)) / 2, (0, 0), 1.), _steep(fit)      # 明るさは二枚の平均で。片方だけで見ると、その絵の雑音に引かれる
        floor = max(_least(ref, test, fit), coarse)
        sigma, k = _noise(raw, level, steep, firm, floor)
        # 別の物どうし（人と人・右と左）では、形の違いそのものが、くり返しやむらに見える。引くと、本当の違いまで減る
        habit = None if rules.loose else HB.find(r / sigma, use, _threshold(rules.false_per_picture, int(use.sum()), C), odd=None if own is None else _odd(r / sigma, own[..., c] / sigma, use))
        if habit:                                             # くせを引き、残りの雑音で物差しを作り直す
            lines[..., c] = np.where(use, habit.lines * sigma, 0)
            r, raw, was = np.where(use, r - lines[..., c], 0), np.where(use, raw - lines[..., c], 0), sigma
            sigma, k = _noise(raw, level, steep, firm, floor)
            habits.append((habit, float(np.median((was / sigma)[use]))))
        R[..., c], sig[..., c], tilt[..., c] = r, sigma, k * steep if shaky is None else np.maximum(k * steep, np.maximum(shaky[..., c], 0))
    noise = sig.copy()                                        # 絵の雑音だけの物差し（良品のばらつきを足す前）
    base["light"] = light if rules.light == "fit" else None
    if ref.uneven is not None and base["light"] and (most := max(light, key=lambda t: t["uneven"]))["uneven"] > UNEVEN * max(1., float(ref.uneven.max())):
        base["notes"].append(phrase("広くゆるい濃さの違いが、良品どうしの違い（{0:.1f} % まで）より大きい：{1:g} %、({2}, {3}) あたり。照明のむらとみなして引いたが、広い範囲の厚み・濃さの違いかもしれない", float(ref.uneven.max()), most['uneven'], most['uneven_at'][0], most['uneven_at'][1]))
    if any(t and t.get("unsure") for t in light):
        base["notes"].append("明るさを合わせる手がかりの物が 1〜2 個しか無い。照明が変わったのか、その物の濃さが変わったのかは、この絵だけでは分けられない（照明が同じと分かっている時は、分野の決まりの light を keep に）")
    if habits:
        h = max((v.told for v, _ in habits), key=lambda v: v["share"])
        base["habit"] = h
        base["notes"].append(phrase("雑音にくせ（{0}）があり、引いてから比べた。差のばらつきの {1:.0%} がくせ。絵の全体に同じように出る変化は、くせに見えて引かれる事がある", h['kind'], h['share']))
    Z = np.where(use[..., None], R / sig, 0).astype(np.float32)
    waver, shook = WV.find(b0 - R, b0, sig, use, coarse > 0) if rules.waver else None, np.zeros(use.shape, bool)
    if waver:                                                 # 縁がゆれただけの所は、取り出す前に外す。後から外すと、数百か所のゆれが、傷より先に上限を使い切る
        still = waver.pop("where")
        shook = still & (np.abs(Z) > WV.MOVED).any(-1)
        Z[still] = 0
        base["waver"] = {**waver, "places": int(ndimage.label(shook, np.ones((3, 3)))[1])}
        base["notes"].append(phrase("物の縁が、絵の全体で {0:g} px ほどゆれている（縁のある所の {1:.0%}）。縁がこの範囲で動いただけの {2} か所は、違いと数えず灰色で見せた", waver['px'], waver['share'], base['waver']['places']))
    turn = np.eye(C, dtype=np.float32)
    if C > 1:                                                 # 色どうしの雑音のつながりを外す
        q = Z[use][:: max(1, int(use.sum()) // 50000)]
        q = q[(np.abs(q) < 4).all(1)]
        if len(q) > 100:
            w, U = np.linalg.eigh(np.cov(q.T) + 1e-3 * np.eye(C))
            turn = np.float32(U @ np.diag(w ** -.5) @ U.T)
            Z = Z @ turn
    rough = np.where(use, np.sqrt(((tilt / sig) ** 2).mean(-1)), 0).astype(np.float32)

    K, weak = (_threshold(a, int(use.sum()), C) for a in (rules.false_per_picture, rules.false_per_picture + rules.maybe_per_picture))
    F = [np.dstack([_filter(Z[..., c], k) for c in range(C)]) if C > 1 else _filter(Z[..., 0], k)[..., None] for k in KERNELS]
    soft = [cv2.GaussianBlur(rough, (0, 0), s) for s in (*ROUND, 2., 3.)]
    soft = [soft[n] if n < len(ROUND) else soft[len(ROUND) + (n - len(ROUND)) // WAYS] for n in range(len(KERNELS))]
    # くせを引く時に隠した所（強い傷）は、くせを埋めただけで、雑音は静かになっていない。そこの物差しには、引かない時の雑音を使う
    raw = [max(v.noise(k) * t for v, t in habits) for k in KERNELS] if habits else None
    hidden = np.max([v.hidden for v, _ in habits], 0).astype(np.float32) if habits else None
    bare = [np.clip(_filter(hidden, k * k), 0, 1) for k in KERNELS] if habits else None
    calm = use & ~still if waver else use                      # 縁のゆれを外した所は 0 が並ぶので、雑音を測るのに使わない
    clean = calm.copy()                                       # まだ何も取り出していない所。雑音は、ここだけで測り直す

    def yardsticks():
        """(窓ごとの雑音, 画素ごとの物差し)。強い傷のすそが雑音に混ざると弱い傷が隠れるので、取り出すたびに測り直す"""
        unit, down = [], []
        at = np.flatnonzero(clean)
        at = at[np.random.default_rng(0).integers(0, len(at), ENOUGH)] if len(at) > ENOUGH else at      # 数万画素あれば足りる。等間隔だと、布や格子の目と重なる
        for n, k in enumerate(KERNELS):
            inside = F[n].reshape(-1, C)[at]
            m = max(_mad(inside), .3)
            m *= float(np.clip(np.quantile(np.abs(inside), .99) / m / 2.576, 1, 1.4))       # 雑音のすそが重い絵では、その分きびしく
            unit.append(m)
            here = np.sqrt(m * m + bare[n] * max(0., raw[n] ** 2 - m * m)) if habits else m
            down.append(np.hypot(here, _over(inside, soft[n].ravel()[at], m, float(k.sum())) * soft[n]))
        return unit, down

    unit, down = yardsticks()
    least = max(float(rules.least or 0), coarse) or None      # 2 値の絵では、白と黒の差のごく一部しかない差に、意味は無い

    def score(n, box=np.s_[:, :]):
        return np.sqrt((F[n][box] ** 2).sum(-1)) / down[n][box]

    best = np.max([score(n) for n in range(len(KERNELS))], 0)
    best[~calm] = 0
    hot = float((np.maximum(score(0), score(1)) > K)[use].mean())          # 広い窓は、強い傷のまわりまで広がって見えるので、細かい窓で数える
    base["differs"] = round(hot, 4)
    # ただの雑音よりは違うが、縁の重ね残りや、ふだんの揺れの範囲に入る所。数えないが、消さずに見せる
    usual = shook | use & (np.max([np.sqrt((F[n] ** 2).sum(-1)) / unit[n] for n in range(3)], 0) > K)
    why = np.where(shook, CA.SHOOK, np.where(usual, CA.EDGE, 0)).astype(np.uint8)            # 灰色の理由
    h, w = use.shape
    # ゆるやかなずれを直す前なら、違いに見えた所。直して消えた分も、黙って消さずに「ずれ」として見せる
    eased, first = np.zeros((h, w), bool), b0 - R             # first：明るさだけを合わせ、ずれは直す前の基準。変わり方の名前は、これと見比べて決める

    def without(more, ok):
        """差が more だけ違っていたら（その直しをしなかったら）、違いに見えた所"""
        plain = np.where(ok[..., None], R + more, 0) / sig
        plain = (plain @ turn if C > 1 else plain).astype(np.float32)
        q = [np.dstack([_filter(plain[..., c], KERNELS[n]) for c in range(C)]) for n in range(3)]
        return ok & (np.max([np.sqrt((v ** 2).sum(-1)) / unit[n] for n, v in enumerate(q)], 0) > K)

    lit = lambda v: np.dstack([_change(v[..., c], light[c]) for c in range(C)])                                       # noqa: E731
    if (shade != 0).any():
        why[without(shade, use) & (why == 0)] = CA.SHADE
    if habits:                                                # くせとして引いた分も、引いた事を場所で見せる
        why[without(lines, use) & (why == 0)] = CA.HABIT
    if keen is not None:
        why[without(lit(A - keen[0]) - np.where(mb[..., None], 0, b - keen[1]), use) & (why == 0)] = CA.BLUR
    before, off = AL.lay(a, ma, stiff if rules.bend else laid, mb.shape)                          # なだらかなずれ・ぼけ・明るさを直す前の基準（見る人が、直しの前と後を見比べるため）
    before = before.reshape(A.shape)
    if laid.bend is not None:
        ok = use & ~off
        more = np.where(ok[..., None], lit((A if keen is None else keen[0]) - before), 0)
        first = first - more
        eased = without(more, ok)
        why[eased & (why == 0)] = CA.BEND
    maybe: list = []
    taken, numbers, rows, small = np.zeros((h, w), bool), np.zeros((h, w), np.int32), [], 0
    picked = np.zeros((h, w), np.float32)                      # 一度でも取り出した所の強さ（線の何倍か）。後の決まりで外れても、黙って消さない
    reach = max(k.shape[0] for k in KERNELS) // 2
    if hot > WIDE:
        return {**cannot(phrase("見える所の {0:.0%} が違います。別の物か、位置が合っていません", hot), place_matters=True), "_": {"ref": A, "see": see}}
    whole = Z.copy() if C == 1 else None                       # 線をたどるのは、取り出す前の差で
    fresh = True
    line = K                                                  # 先に「確か」を全部取り出し、その後で「候補」の高さまで下げる
    while len(rows) + len(maybe) + small < MOST:
        y, x = (int(v) for v in np.unravel_index(int(best.argmax()), best.shape))
        top = float(best[y, x])
        if top <= line:
            if fresh and line == K and weak < K:
                line = weak
                continue
            if fresh:
                break
            clean = calm & ~taken
            if clean.sum() < 400:
                break
            unit, down = yardsticks()
            best = np.max([score(n) for n in range(len(KERNELS))], 0)
            best[~calm | taken] = 0
            fresh = True
            continue
        fresh = False
        here = [float(score(n, np.s_[y:y + 1, x:x + 1])[0, 0]) for n in range(len(KERNELS))]
        n = int(np.argmax(here))
        peak = F[n][y, x] / KERNELS[n].sum()                  # 窓の重みで割って、差の大きさ（雑音の何倍か）に直す
        # 物が一回り太る・やせると差は輪になり、広い窓の山は「何も変わっていない真ん中」に立つ。
        # 窓の中に、細かい窓でも確かで、倍より濃い所があるなら、そちらが本当の山
        for j in range(n if n < len(ROUND) else 0):
            r = int(np.ceil(2 * ROUND[n]))
            near = np.s_[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            v = np.where((score(j, near) > line) & use[near] & ~taken[near], F[j][near] @ peak, 0) / KERNELS[j].sum()
            if v.max() > 2 * float(peak @ peak):
                dy, dx = np.unravel_index(int(v.argmax()), v.shape)
                y, x, n = near[0].start + int(dy), near[1].start + int(dx), j
                peak = F[n][y, x] / KERNELS[n].sum()
                break
        # 広がり：山の半分より強く、つながっている所。窓のぼけを減らすため、細かい窓で足りる強さなら細かい窓で見る
        fine = next((j for j in range(len(ROUND)) if np.linalg.norm(peak) / 2 * KERNELS[j].sum() > 2.5 * unit[j]), None)
        fine = n if fine is None or (n < len(ROUND) and fine > n) else fine
        shape = (F[fine] @ peak) / KERNELS[fine].sum()
        if fine < n and shape[y, x] <= .5 * float(peak @ peak):
            # 小さな差が散らばっていたり、細長い窓の端に強い点がかかったりすると、山は「何も無い所」に立つ。窓の中で一番濃い所へ移す
            r = KERNELS[n].shape[0] // 2
            near = np.s_[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            v = np.where(use[near] & ~taken[near], shape[near], -np.inf)
            if v.max() > .5 * float(peak @ peak):
                dy, dx = np.unravel_index(int(v.argmax()), v.shape)
                y, x = near[0].start + int(dy), near[1].start + int(dx)
                peak = F[fine][y, x] / KERNELS[fine].sum()    # 広がりも、そこの濃さで決める。薄く広い山のまま決めると、強い所が、まわりの薄い所と一つにまとめられる
                shape = (F[fine] @ peak) / KERNELS[fine].sum()
        lab, _ = ndimage.label((shape > .5 * float(peak @ peak)) & use, np.ones((3, 3)))
        spread = ROUND[n] if n < len(ROUND) else 1.
        where = lab == lab[y, x] if lab[y, x] else np.zeros((h, w), bool)
        where[y, x] = True
        ys, xs = np.nonzero(where)
        away = np.maximum(1, int(np.ceil(1.5 * spread)))
        y0, y1, x0, x1 = max(0, ys.min() - away), min(h, ys.max() + away + 1), max(0, xs.min() - away), min(w, xs.max() + away + 1)
        area = cv2.dilate(where[y0:y1, x0:x1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * away + 1,) * 2)) > 0
        strong = shape[y0:y1, x0:x1] / float(peak @ peak)      # まわりを片付ける時、強い差を黙って消さない。同じ向きなら、この傷に入れる。逆向きなら、残して別に取り出す
        where[y0:y1, x0:x1] |= area & (strong > .5) & use[y0:y1, x0:x1]
        area &= (strong > -.5) | where[y0:y1, x0:x1]
        diff = np.median(R[where], 0) if where.sum() > 4 else R[where].mean(0)
        loud = float(np.abs(diff).max())
        picked[where] = np.maximum(picked[where], top / K)
        if (least is None or loud >= least) and where.sum() >= rules.least_px:
            (rows if line == K else maybe).append({"where": where, "strength": round(top, 2), "diff": diff, "at": (y, x)})
        else:
            small += 1
        # この傷の分を、全部の窓から差し引く
        Y0, Y1, X0, X1 = max(0, y0 - reach), min(h, y1 + reach), max(0, x0 - reach), min(w, x1 + reach)
        cut = np.zeros((Y1 - Y0, X1 - X0, C), np.float32)
        cut[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = Z[y0:y1, x0:x1] * area[..., None]
        Z[y0:y1, x0:x1] *= ~area[..., None]
        box = np.s_[Y0:Y1, X0:X1]
        now = np.zeros((Y1 - Y0, X1 - X0), np.float32)
        for j, k in enumerate(KERNELS):
            for c in range(C):
                F[j][Y0:Y1, X0:X1, c] -= _filter(cut[..., c], k)
            now = np.maximum(now, score(j, box))
        taken[y0:y1, x0:x1] |= area
        now[taken[box] | ~calm[box]] = 0                       # 取り出した所は、二度数えない
        best[box] = now
    more = float(best.max()) > line
    picked = np.where(best > line, np.maximum(picked, best / K), picked)                                 # 多過ぎて止めた時の、残り
    if whole is not None and min(h, w) >= 32:
        found = _trace(whole[..., 0], R, use, soft, unit, down, rows, K, _heavy(LINES, int(use.sum())))
        for r in found:                                       # 線として見つかった所に重なる候補は、二度言わない
            maybe = [m for m in maybe if not (m["where"] & cv2.dilate(r["where"].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)).any()]
        rows += found
    above = np.any([r["where"] for r in rows], 0) if rows else np.zeros((h, w), bool)             # 雑音の線を超えた所
    slack = laid.slack                                        # 何枚もまとめた絵だけ。二枚だけの時にも使うと、線画の線に乗った傷まで消えた（80 個中 3 個）
    if slack is None and rules.loose:                         # 別の物どうしは、なだらかなずれを直しても、縁の場所が少しずつ違う
        slack = np.full((h, w), APART, np.float32)
    if slack is not None:                                     # まとめると雑音が減り、縁に重ねた時の直し残りが目立つ。その範囲で説明できる物は、違いと言わず灰色で見せる
        worn = _worn(np.float32(b0 - R / 2)) / sig
        slope = [g.reshape(R.shape) / sig for g in _slopes(b0 - R / 2)]
        left = [r for r in rows + maybe if _slip(r["where"], R / sig, slope, slack, worn, use)]
        for r in left:
            usual |= r["where"]
            why[r["where"]] = CA.SLIP
        rows, maybe = ([r for r in q if not any(r is s for s in left)] for q in (rows, maybe))
        if left:
            base["slips"] = len(left)
    if ref.goods is not None:                                 # 良品どうしでも、これくらいは違う、という範囲の中なら、違いと数えず灰色で見せる
        lay = lambda g: np.dstack([_change(v, light[c]) for c, v in enumerate(np.moveaxis(AL.lay(g, ma, laid, mb.shape)[0].reshape(h, w, C), -1, 0))])          # noqa: E731
        goods = np.stack([lay(g) for g in ref.goods])
    if goods is not None:
        inside, sure = (float(np.interp(len(goods), GOODS[0], v)) for v in GOODS[1:])
        for r in rows + maybe:
            r["beyond"] = _beyond(r["where"], R, goods, FAR if rules.loose else WANDER, laid.strip)
            r["rank"] = min(r["strength"] / K, r["beyond"] / sure)                       # 雑音に対しても、良品の違いに対しても、はっきりしている順
        left, alike = [r for r in rows + maybe if r["beyond"] < inside], np.zeros((h, w), np.uint16)
        for r in left:
            usual |= r["where"]
            why[r["where"]], alike[r["where"]] = CA.GOODS, _alike(r["where"], R, goods, FAR if rules.loose else WANDER)
        rows, maybe = [r for r in rows if r["beyond"] >= sure], [r for r in rows if inside <= r["beyond"] < sure] + [r for r in maybe if r["beyond"] >= inside]
        base["within_goods"] = len(left)
        if left:
            base["notes"].append(phrase("良品 {0} 枚の中でも、同じ所が同じくらい違う {1} か所は、違いと数えず灰色で見せた", len(goods), len(left)))
    shapes = _shapes(ref, goods, b0 - R, b0, use, laid, rules, base) if ref.goods is not None and C == 1 else []
    if not ref.loose or laid.strip:                           # 同じ設計の物・帯：平均の良品との差で、形も大きさも測れる。差で見つけた物と、同じ列に並べる
        rows, maybe, shapes = *_mix(rows, maybe, shapes, R, K, bool(laid.strip)), []
    if ref.goods is not None and not ref.loose:               # 同じ設計の良品：良品から引いた線で、残りをもう一度見る
        rows, maybe = _rare(rows, maybe, RA.find(R, sig, goods, b0 - R, use, rules.false_per_picture, rules.maybe_per_picture), R, goods, K)
    if ref.goods is not None and C == 3 and not rules.loose and len(goods) >= PL.FEW:                      # 差の大きさでなく、色そのもので見る：良品のどの一枚にも無い色が乗った所
        rows, maybe = _tinted(rows, maybe, b0, b0 - R - lines, goods, use, R + lines, K)
    usual_down = [float(np.median(d[use])) if np.ndim(d) else float(d) for d in down]         # ふつうの所の物差し（縁の上・隠した所は、これより大きい）
    base["limit"] = _limits(sig, use, usual_down, K, test, [v for v, _ in habits])
    out = _places(rows, A, first, b0, R, sig, see, test, numbers, ref.loose)
    sizes = Z0.Sizes(first - lines, b0 - lines, R, sig, use, numbers, test.spacing, laid.error if laid and np.isfinite(laid.error) else 0., rules.through, ref.loose)
    sizes.put(out)
    for r in out:                                             # 前にも今にも同じ所に物があるなら、新しい物・消えた物ではなく、形が変わった
        if r["kind"] in ("増えた", "消えた") and "move" in r.get("size", {}):
            r["kind"] = "形が変わった"
    if not ref.loose:
        _moved(out, A, b0, numbers)
    sizes.put([r for r in out if "move" in r])
    for r in out:
        if "to" in r or "came_from" in r:
            r["move"] = [round(v, 1) for v in r["size"]["move"][0]] if "move" in r.get("size", {}) else r["move"]
    if shapes and out:                                        # 差でも見つかった物は、二度言わない。そのまわりに出る影も
        away = ndimage.distance_transform_edt(numbers == 0)
        shapes = [s for s in shapes if away[s["where"]].min() > .5 * s["diameter_px"]]
    for s in shapes:
        if s["strength"] >= 1:
            out.append(_shape_row(s, len(out) + 1, K, test.spacing))
            numbers[s["where"]] = len(out)
    faint = [s for s in shapes if s["strength"] < 1]
    maybe = [r for r in maybe if not any((r["where"] & s["where"]).any() for s in shapes)]
    busy = np.zeros((h, w), np.uint8)
    for r in rows + maybe:
        busy[r["where"]] = 1
    # 色の図・見る画面のため：違う所ひとつずつの番号（1〜：確か、そのあと：候補）
    marks, guess, own = numbers.copy(), [], {}                 # own：候補の、本当の場所（色は、先の番号に隠れる事がある）
    for r in sorted(maybe, key=lambda r: -r.get("rank", r["strength"])):
        no = len(out) + len(guess) + 1
        marks[r["where"] & (marks == 0)], own[no] = no, r["where"]
        ys, xs = np.nonzero(r["where"])
        guess.append({"no": no, "kind": OUTSIDE if ref.loose else _kind(r["where"], first, b0, see, busy), "at": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)], "box": _box(r["where"]), "px": len(ys),
                      "strength": r["strength"], **({"times_goods": round(r["beyond"], 1)} if "beyond" in r else {}), **({"times_near": round(r["near"], 1)} if r.get("near") else {}), **({"rarity": float(phrase("{0:.2g}", r['rate']))} if "rate" in r else {}), **({k: r[k] for k in ("form", "tint") if k in r}), "difference": round(float(r["diff"][0]), 4) if C == 1 else [round(float(v), 4) for v in r["diff"]],
                      **_levels(r["where"], A, b0), **({"mm2": round(len(ys) * test.spacing[0] * test.spacing[1], 4)} if test.spacing else {})})
    for s in faint:
        guess.append(_shape_row(s, len(out) + len(guess) + 1, K, test.spacing))
        marks[s["where"] & (marks == 0)], own[guess[-1]["no"]] = guess[-1]["no"], s["where"]
    causes, firm = CA.Causes(R, sig, b0 - R, use), None if goods is None else float(np.interp(len(goods), GOODS[0], GOODS[2]))
    rare = ref.goods is not None and not ref.loose and len(goods) >= RA.FEW
    for r in out + guess:                                     # どの見方で、違うと言えたか（True・False。None は、その見方では測れない）
        on = own.get(r["no"], marks == r["no"])
        r["cause"] = causes.of(on)
        r["views"] = {"noise": bool((above & on).any()) or "tint" in r, "goods": None if firm is None or "times_goods" not in r else r["times_goods"] >= round(firm, 1),
                      "rarity": None if not rare or "rarity" not in r and _brink(r["box"], use) else r.get("rarity", 9.) <= rules.false_per_picture,
                      "form": True if "form" in r or "shape" in r else None, "tint": True if "tint" in r else None, "taking": r["cause"]["all"] < CA.HALF if r["cause"] else None}
        r["trust"] = CA.trust(r["views"], r["no"] <= len(out))
    why[(picked > 0) & (marks == 0) & (why == 0)] = CA.LEFT
    if ref.count > 1 or not rules.loose:
        why[_faint(R / sig if ref.loose or rules.loose else R, R / noise, use) & (marks == 0) & np.isin(why, (0, CA.SHADE, CA.BLUR, CA.BEND))] = CA.FAINT          # 「直したら合った」と言う理由は、直した後もこれだけ残っているなら当たらない
    eased_at = _eased(eased & (marks == 0), laid.bend)
    return {"eased": eased_at, "verdict": "違う所がある" if out else "違いは見つからない", **base, "changes": out, "maybe": guess, "small": small, "more": more, "threshold": round(K, 2),
            "_": {"picked": np.float32(picked), "alike": None if goods is None else (alike, len(goods)), "ref": A, "see": see, "blind": blind, "numbers": numbers, "leave": leave, "marks": marks, "usual": usual & (marks == 0), "eased": eased & (marks == 0), "bend": laid.bend, "diff": R, "laid": laid, "base": ma.shape, "dull": _dull(sig, use, usual_down, down, K, goods, firm), "why": np.where(marks > 0, 0, np.where(blind, CA.BLOWN, np.where(~see, CA.UNSEEN, why))).astype(np.uint8), "before": before}}


def _faint(R, z, use) -> np.ndarray:
    """印も理由も付かないまま黙って落ちる差を無くすための、最後の見方：見える所の中で、差が大きい方から WEAK の割合に入り、雑音より大きい所。
    傷とは言わない。R：順を付ける差（別の物・別の人との比較では、その場所の、ふだんの違いの何倍か）・z：雑音の何倍か。値は絵ごとに決まるので、明るさや階調が違う絵でも、付く広さが変わり過ぎない"""
    out = np.zeros(use.shape, bool)
    if not use.any():
        return out
    for s in SOFT:                                            # 小さい物と、少し広い物
        wide = lambda v: np.dstack([cv2.GaussianBlur(np.where(use, v[..., c], 0).astype(np.float32), (0, 0), s) for c in range(R.shape[-1])])      # noqa: B023, E731
        size, clear = np.sqrt((wide(R) ** 2).mean(-1)), np.abs(wide(z)).max(-1) * 2 * np.sqrt(np.pi) * s > ABOVE
        lab, n = ndimage.label(use & clear & (size > np.quantile(size[use], 1 - WEAK)), np.ones((3, 3)))
        out |= np.isin(lab, np.flatnonzero(np.bincount(lab.ravel(), minlength=n + 1) >= SPECK * s * s)) & (lab > 0)
    return out


def _odd(z, goods, use) -> np.ndarray:
    """広く見て、良品どうしの違いの一番大きい所を、はっきり越えた所。くせ（しま・むら）は良品にも同じだけ出るので、越えた分は、くせではなく変化。
    z・goods：どちらも、雑音の何倍か"""
    out, far = np.zeros(use.shape, bool), np.ones((2 * WANDER + 1,) * 2, np.uint8)
    for s in HB.SIZES[1:]:
        wide = lambda v: np.abs(HB._blob(np.where(use, v, 0).astype(np.float32), s))                                 # noqa: E731
        most = cv2.dilate(np.max([wide(g) for g in goods], 0), far)
        out |= wide(z) > np.maximum(ODD * most, CLEAR)
    return out & use


def _dull(sig, use, unit, down, K, goods, firm) -> np.ndarray:
    """見えにくさ：その場所で見つかる一番弱い傷（丸くて直径 8 px ほど）が、ふつうの所の何倍の強さか。雑音の多い所・縁の上・良品どうしでも違う所で大きい"""
    n = 2
    s = np.sqrt((sig ** 2).mean(-1))
    out = s / max(float(np.median(s[use])), 1e-30) * down[n] / unit[n]
    if goods is not None:
        far = np.ones((2 * WANDER + 1,) * 2, np.uint8)
        for g in goods:
            g = np.where(use[..., None], g / sig, 0).astype(np.float32)
            q = np.sqrt(sum(_filter(g[..., c], KERNELS[n]) ** 2 for c in range(g.shape[-1])))
            out = np.maximum(out, s / max(float(np.median(s[use])), 1e-30) * firm * cv2.dilate(q, far) / (K * unit[n]))
    return np.where(use, np.maximum(out, 1), 0).astype(np.float32)


def _brink(box, use) -> bool:
    """見えない所のすぐそばで、珍しさを測れない所か"""
    x, y, w, h = box
    far = RA.BRINK
    return not use[max(0, y - far):y + h + far, max(0, x - far):x + w + far].all()


def _shapes(ref, goods, fit, now, use, laid, rules, base) -> list:
    """正常（良品）の範囲から外れた形。人と人では丸い影だけ、同じ設計の物と帯では線も"""
    n = len(goods)
    people = ref.loose and not laid.strip
    rate = {} if ref.loose or laid.strip else {"sure": rules.false_per_picture, "maybe": rules.maybe_per_picture}          # 一つずつ違う物では、偶然の数をここまで減らすと何も見えない。shapes の決まりのまま
    got = SH.beyond(now[..., 0], fit[..., 0] + goods[..., 0] * ((n - 1) / n), ~use, ("丸",) if people else ("丸", "線"), along=laid.strip, **rate)      # goods は、平均に自分が入っている分だけ大きくしてある。元の濃さに戻す
    if got is None:
        base["notes"].append(phrase("{0}の絵が {1} 枚しか無いので、丸い影{2}が、正常の範囲から外れているかは見ていない（{3} 枚から。8 枚以上がおすすめ）", '正常な人' if people else '良品', n, '' if people else 'や細い線', SH.FEW))
        return []
    base["shapes"] = {k: v for k, v in got[1].items() if not k.startswith("_")}
    return got[0]


def _mix(rows, maybe, shapes, R, K, strip) -> tuple[list, list]:
    """形の強さで見つけた物を、差で見つけた物（確か, 候補）の列に混ぜる。同じ所にある物は、一つにする。
    strip：帯。帯にそった場所には意味が無いので、差だけで見つけた物は、縁のうねりを長くつないだだけの事がある。形でも確かな時だけ「確か」と言う"""
    grow = lambda s: cv2.dilate(s["where"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0                            # noqa: E731
    if strip:
        backed = np.any([grow(s) for s in shapes if s["strength"] >= 1], 0) if any(s["strength"] >= 1 for s in shapes) else np.zeros(R.shape[:2], bool)
        rows, maybe = [r for r in rows if (backed & r["where"]).any()], maybe + [r for r in rows if not (backed & r["where"]).any()]
    for s in shapes:
        near, form = grow(s), {"kind": s["shape"], "side": s["side"]}
        same = [r for r in rows if (near & r["where"]).any()]
        for r in same:                                        # 差でも形でも見つかった：形の名前（一番強い物）だけを足す
            r.setdefault("form", form)
        if same:
            continue
        same = [r for r in maybe if (near & r["where"]).any()]
        if s["strength"] < 1 and same:
            continue
        where = _tight(s, R[..., 0])
        x, y = (int(round(v)) for v in s["at"])
        row = {"where": where, "strength": round(s["strength"] * K, 2), "rank": s["strength"], "diff": np.median(R[where], 0) if where.sum() > 4 else R[where].mean(0), "at": (y, x), "near": s["times_people"], "form": form}
        if s["strength"] >= 1:
            maybe = [r for r in maybe if not any(r is q for q in same)]
            rows = rows + [row]
        else:
            maybe = maybe + [row]
    return rows, maybe


def _rare(rows, maybe, found, R, goods, K) -> tuple[list, list]:
    """良品から引いた線で見つけた物（珍しい順）を、差で見つけた物（確か, 候補）の列に混ぜる。同じ所にある物は、一つにする"""
    for s in found:
        near, sure = cv2.dilate(s["where"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0, s["times"] >= 1
        same, weak = ([r for r in q if (near & r["where"]).any()] for q in (rows, maybe))
        for r in same + weak:
            r["rate"] = min(r.get("rate", np.inf), s["rate"])
        if same or weak and not sure:
            continue
        where = np.any([s["where"], *(r["where"] for r in weak)], 0)
        row = {"where": where, "strength": round(max(s["times"] * K, *(r["strength"] for r in weak), 0.), 2), "rank": s["times"], "rate": s["rate"], "at": s["at"],
               "diff": np.median(R[where], 0) if where.sum() > 4 else R[where].mean(0), "beyond": _beyond(where, R, goods)}
        if sure:
            rows, maybe = rows + [row], [r for r in maybe if not any(r is q for q in weak)]
        else:
            maybe = maybe + [row]
    return rows, maybe


def _tinted(rows, maybe, now, fit, goods, use, whole, K) -> tuple[list, list]:
    """良品のどの一枚にも無い色が乗った所（palette）を、見つけた物の列に足す。もう見つけた物に触れる所は、その事だけを書き足す。
    whole：くせを引く前の差。広く乗った色は、絵の「むら」として引かれている事がある"""
    base, sheets = np.median(fit + goods, 0), PL.look(now, fit + goods, use)
    for s in PL.find(sheets):
        near = cv2.dilate(s["where"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        same = [r for r in rows + maybe if (near & r["where"]).any()]
        for r in same:
            r.setdefault("tint", _tint(s["times"], base, now, r["where"]))
        if not same:
            rows = rows + [{"where": s["where"], "strength": round(s["times"] / PL.LINE * K, 2), "rank": s["times"] / PL.LINE, "at": s["at"], "diff": np.median(whole[s["where"]], 0),
                            "beyond": _beyond(s["where"], whole, goods), "tint": {**_tint(s["times"], base, now, s["where"]), "alone": True}}]           # alone：色の見方だけで見えた
    return rows, maybe


def _tint(times, base, now, on) -> dict:
    was, over = np.median(base[on], 0), np.median(now[on], 0)
    return {"times_goods": round(times, 1), **dict(zip(("base", "over"), PL.pair(was, over)))}


def _tight(s, R) -> np.ndarray:
    """形の強さの窓は、物より広い。良品の平均との差で、物そのものの広がりにしぼる"""
    w, h = s["box"][2:]
    part = np.s_[max(0, s["box"][1] - 6):s["box"][1] + h + 6, max(0, s["box"][0] - 6):s["box"][0] + w + 6]
    on, sign = s["where"][part], 1 if s["side"] == "高い" else -1
    around = cv2.dilate(on.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    d = sign * cv2.GaussianBlur(R[part], (0, 0), .8)
    d = d - np.median(d[~around]) if (~around).sum() > 20 else d
    q = around & (d > .5 * np.quantile(d[on], .75))
    lab, _ = ndimage.label(q, np.ones((3, 3)))
    hit = np.unique(lab[on & q])
    q &= np.isin(lab, hit[hit > 0])
    out = np.zeros(R.shape, bool)
    out[part] = q if .15 * on.sum() < q.sum() < 2 * on.sum() else on
    return out


def _shape_row(s, no, K, spacing) -> dict:
    size = {"kind": s["shape"], "side": s["side"], "diameter_px": s["diameter_px"], "times_people": s["times_people"]}
    mm = {}
    if spacing:
        size["diameter_mm"] = round(s["diameter_px"] * float(np.sqrt(spacing[0] * spacing[1])), 2)
        mm = {"mm2": round(s["px"] * spacing[0] * spacing[1], 4)}
    return {"no": no, "kind": ROUND_ONE, "at": s["at"], "box": s["box"], "px": s["px"], "strength": round(s["strength"] * K, 2), "difference": s["difference"], "was": s["was"], "now": s["now"], **mm, "shape": size}


def _slopes(v) -> list:
    """右へ・下への傾き（1 px あたりの値の変わり方）"""
    return [cv2.GaussianBlur(cv2.Sobel(np.float32(v), cv2.CV_32F, *o, ksize=3, scale=1 / 8), (0, 0), .7) for o in ((1, 0), (0, 1))]


def _worn(v) -> np.ndarray:
    """画素の間を読んで重ねると、細い線や角に、1 画素ごとに明暗の入れ替わるさざ波が出る。場所ごとの、その大きさの上限（半画素ずらして戻して測る）"""
    v, out = np.atleast_3d(v), 0.
    for x, y in ((.5, 0), (0, .5)):
        w = v
        for s in (1, -1):
            w = cv2.warpAffine(w, np.float32([[1, 0, s * x], [0, 1, s * y]]), v.shape[1::-1], flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE).reshape(v.shape)
        out = out + (v - w) ** 2
    return 2 * cv2.dilate(np.sqrt(out), np.ones((5, 5), np.uint8)).reshape(v.shape)      # 2：比べる両方の絵に出る分


def _slip(m, Z, slope, slack, worn, use) -> bool:
    """この違いは、縁が slack px までずれた分と、重ねる時のさざ波（worn まで）だけで説明できるか。まわりごと切り出して見る

    物が太った・やせた時は、両側の縁が反対へ動くので、一つのずれでは説明できず、違いとして残る。さざ波は、ならすと消える。本当の変化は、ならしても残る"""
    x, y, w, h = _box(m)
    s = np.s_[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6]
    at = (cv2.dilate(m[s].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & use[s]
    e, G = Z[s][at].ravel(), np.stack([g[s][at].ravel() for g in slope], 1)
    H = G.T @ G + 1e-6 * np.eye(2) * max(float((G ** 2).sum()), 1e-9)
    d = np.linalg.solve(H, G.T @ e)
    far = float(np.quantile(slack[s][at], .9))
    if np.hypot(*d) > far:
        d = d * far / np.hypot(*d)
    rest = Z[s] - sum(g[s] * q for g, q in zip(slope, d))
    wave = rest - cv2.GaussianBlur(rest, (0, 0), 1.).reshape(rest.shape)
    calm = rest - np.clip(wave, -worn[s], worn[s])
    # 長い線の上に小さな傷が乗っていると、全体では線の分に埋もれる。いちばん残った所のまわりだけでも、同じ事を確かめる
    top = cv2.GaussianBlur(calm, (0, 0), 1.4).reshape(rest.shape)
    y, x = np.unravel_index(int(np.where(m[s], np.linalg.norm(top, axis=-1), 0).argmax()), at.shape)
    Y, X = np.mgrid[:at.shape[0], :at.shape[1]]
    for near in (at, at & (np.hypot(Y - y, X - x) <= 6)):
        n = near.sum() * rest.shape[-1]
        was = max(float((Z[s][near] ** 2).sum()) - n, 1e-9)
        now = min(float((rest[near] ** 2).sum()) - n, float((calm[near] ** 2).sum()) - .1 * n)
        if now > (1 - SLIP) * was:
            return False
    return True


def _beyond(m, R, goods, roam=WANDER, strip=None) -> float:
    """違う所 m の差が、良品どうしの違いの範囲から、どれだけ外れているか。1 なら、いちばん大きく外れた良品と同じ。良品の部品の置き場所も少しずれるので、まわり roam px の中で見る。
    strip：帯の向き（右, 下）。帯にそった向きには場所の意味が無いので、端から端までの中で見る"""
    ys, xs = np.nonzero(m)
    d = np.median(R[ys, xs], 0) if len(ys) > 4 else R[ys, xs].mean(0)
    way = np.float32(d / (np.linalg.norm(d) + 1e-30))
    if len(ys) > 2000:
        ys, xs = (v[:: len(ys) // 2000 + 1] for v in (ys, xs))
    here = float((R[ys, xs] @ way).mean())
    y0, y1, x0, x1 = max(0, ys.min() - roam), ys.max() + roam + 1, max(0, xs.min() - roam), xs.max() + roam + 1
    part = goods[:, y0:y1, x0:x1] @ way
    ys, xs, tall, wide = ys - y0, xs - x0, part.shape[1] - 1, part.shape[2] - 1
    at = lambda dy, dx: part[:, np.clip(ys + dy, 0, tall), np.clip(xs + dx, 0, wide)].mean(1)                              # noqa: E731
    mid = float(at(0, 0).mean())                              # 良品でも、いつも同じだけ違う所（正常な左右の差など）は、その分を引いて見る
    steps = np.linspace(-roam, roam, min(2 * roam, 8) + 1).astype(int)
    most = max(float(np.abs(at(dy, dx) - mid).max()) for dy in steps for dx in steps)
    if strip:
        ys, xs, part = ys + y0, xs + x0, goods @ way
        tall, wide = part.shape[1] - 1, part.shape[2] - 1
        size = abs(np.ptp(xs) * strip[0]) + abs(np.ptp(ys) * strip[1])
        for t in np.arange(-max(tall, wide), max(tall, wide) + 1, max(4., size / 3)):
            dy, dx = int(round(t * strip[1])), int(round(t * strip[0]))
            if ys.min() + dy >= 0 and ys.max() + dy <= tall and xs.min() + dx >= 0 and xs.max() + dx <= wide:
                most = max(most, *(float(np.abs(at(dy + int(round(q * strip[0])), dx - int(round(q * strip[1]))) - mid).max()) for q in (-WANDER, 0, WANDER)))
    return abs(here - mid) / (most + 1e-30)


def _alike(m, R, goods, roam=WANDER) -> int:
    """良品のうち何枚に、同じ所（±roam px）で、同じ向きの、同じくらい（SHARED 倍以上）の違いがあるか"""
    ys, xs = np.nonzero(m)
    d = np.median(R[ys, xs], 0) if len(ys) > 4 else R[ys, xs].mean(0)
    way = np.float32(d / (np.linalg.norm(d) + 1e-30))
    k = len(ys) // 2000 + 1
    ys, xs = ys[::k], xs[::k]
    here, h, w = float((R[ys, xs] @ way).mean()), *R.shape[:2]
    steps = np.unique(np.linspace(-roam, roam, 5).astype(int))
    most = np.max([(goods[:, np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] @ way).mean(1) for dy in steps for dx in steps], 0)
    return int((most >= SHARED * here).sum())


def _box(m) -> list:
    y, x = np.nonzero(m)
    return [int(x.min()), int(y.min()), int(np.ptp(x)) + 1, int(np.ptp(y)) + 1]


def _limits(sig, use, unit, K, test, habits=()) -> list:
    """この絵で 9 割見つかるはずの、一番弱い差（値の単位で）。丸い傷・真ん中の雑音の所で。"""
    s = float(np.median(np.sqrt((sig[use] ** 2).mean(-1))))
    out = []
    for d in TELL:
        r = int(np.ceil(d)) + 1
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        disc = np.clip(d / 2 + .5 - np.hypot(x, y), 0, 1).astype(np.float32)
        gain = 0.
        for k, u in zip(KERNELS, unit):
            big = max(k.shape[0], disc.shape[0])
            pad = lambda v: np.pad(v, (big - v.shape[0]) // 2)                       # noqa: E731
            gain = max(gain, (min(h.seen(k, disc) for h in habits) if habits else float((pad(k) * pad(disc)).sum())) / u)
        row = {"diameter_px": d, "least_difference": float(phrase("{0:.3g}", (K + 1.28) / gain * s))}
        if test.spacing:
            row["diameter_mm"] = round(d * float(np.mean(test.spacing)), 3)
        out.append(row)
    return out


def _kind(m, A, B, see, busy) -> str:
    """変わり方の名前。まわりの値と見比べて決める（物が何かは、見ていない）。"""
    x, y, w, h = _box(m)
    big = np.s_[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6]
    inside = m[big].astype(np.uint8)
    ring = (cv2.dilate(inside, np.ones((11, 11), np.uint8)) > 0) & ~(cv2.dilate(inside, np.ones((5, 5), np.uint8)) > 0) & see[big] & (busy[big] == 0)
    if ring.sum() < 8:
        return "変わった"
    d = np.median(B[m], 0) - np.median(A[m], 0)
    s = float(d @ d) + 1e-30
    a, b = ((cv2.GaussianBlur(v[big], (0, 0), .8).reshape(*inside.shape, -1) @ d) / s for v in (A, B))      # 差の大きさを 1 とした目盛り
    on = inside > 0
    old, new = float(np.median(a[on])), float(np.median(b[on]))
    if new - old > .5:                                        # まわりの片側が前の値、反対側が今の値なら、境が動いた（物が太った・やせた・ずれた）
        like_old, like_new = (float((np.abs(b[ring] - v) < .3).mean()) for v in (old, new))
        if min(like_old, like_new) > .35:
            return "形が変わった"
    was, now = old - float(np.median(a[ring])), new - float(np.median(b[ring]))
    return "増えた" if abs(was) < .35 and now > .65 else "消えた" if abs(now) < .35 and was < -.65 else "変わった"


def _heavy(times: float, pixels: int) -> float:
    """雑音だけの絵で、線のつながりの重さが偶然に超える回数が、1 枚あたり times 回になる重さ（雑音のつながり方 3 通り、180 枚で確かめた値。重い方に合わせた。向きを 8 から 16 に増やすと、偶然も 6 ほど重くなる）"""
    return 62 + np.log(max(1., pixels / 512 ** 2 / times)) / .08


def _trace(z, R, use, soft, unit, down, rows, K, heavy) -> list:
    """線をたどる：短い線の窓 16 方向のどれかで「続いている」と見える所をつなぐ。

    * もう見つけた切れ端が同じ線の上にあれば、一つにまとめる（rows の "line" に同じ番号を書く）
    * 一か所ずつは弱くて言えなくても、長く続いていれば、線として見つける。戻り値は、その新しい線"""
    first = len(ROUND)
    F = np.stack([_filter(z, KERNELS[first + k]) / down[first + k] for k in range(WAYS)])
    fine = _filter(z, KERNELS[0])
    out, no = [], 0
    for sign in (1, -1):
        L = np.where(use, (F * sign).max(0), 0)
        lab, n = ndimage.label(L > TRACE, np.ones((3, 3)))
        if not n:
            continue
        mass = ndimage.sum(L - TRACE, lab, np.arange(1, n + 1))
        spots = ndimage.find_objects(lab)
        mine: dict = {}
        for r in rows:
            if np.sign(r["diff"][0]) == sign and not _round(r["where"]):
                ids = np.unique(lab[r["where"]])
                for k in ids[ids > 0]:
                    mine.setdefault(int(k), []).append(r)
        touched: dict = {}                                    # 触れている違いの、差の大きさ
        for r in rows:
            for q in np.unique(lab[r["where"]]):
                touched[int(q)] = max(touched.get(int(q), 0.), float(np.abs(r["diff"]).max()))
        for k in range(1, n + 1):
            group = mine.get(k, [])
            if not group and mass[k - 1] < heavy:
                continue
            s = spots[k - 1]
            m = lab[s] == k
            f = fine[s] * sign
            seen = np.any([r["where"][s] for r in group], 0) & m if group else m
            level = .5 * float(np.median(f[seen])) if group else .5 * float(np.quantile(f[m], .85))
            ridge = m & (f > max(level, 1.5 * unit[0]))        # 線の窓は太くぼけるので、幅は細かい窓で決める
            if not group and (ridge.sum() < 8 or _round(m)):
                continue
            if not group and k in touched:                     # もう言った物のすそなら、二度言わない。弱い物が触れているだけなら、強い線を捨てない
                if touched[k] >= .5 * float(np.abs(np.median(R[s][ridge], 0)).max()):
                    continue
                ridge = ridge & ~np.any([r["where"][s] for r in rows], 0)
                if ridge.sum() < 8:
                    continue
            where = np.zeros(z.shape, bool)
            where[s] = ridge
            no += 1
            if group:
                for r in group:
                    r["line"] = r.get("line", (sign, no))
                for r in rows:                                 # 切れ端の間を埋める。ほかの違いの場所は取らない
                    where &= ~r["where"]
                group[0]["where"] = group[0]["where"] | where
            else:
                y, x = np.unravel_index(int(np.where(where, L, 0).argmax()), z.shape)
                out.append({"where": where, "strength": round(float(K * mass[k - 1] / heavy), 2), "diff": np.median(R[where], 0), "at": (y, x), "line": (sign, no)})
    return out


def _round(m) -> bool:
    """丸い・かたまりの物か（線の切れ端でない）"""
    y, x = np.nonzero(m)
    if len(y) < 12:
        return False
    a, b = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(np.stack([y, x]))), 0) + 1 / 12)
    return b < 2 * a


def _joined(rows) -> list:
    """同じ向きの差で、強さも近く、すき間が小さい物は一つとみなす（薄いひびは、途切れて見つかる）。戻り値は、まとまりの番号

    強さが大きく違う物はつながない。つなぐと、はっきりした傷が、まわりの薄く広い差の中に紛れる"""
    edge, long = [], []
    for r in rows:
        x, y, w, h = _box(r["where"])                         # 囲みは一度だけ出す（違いが多い本物の絵では、組ごとに出し直すと、ここが一番重くなる）
        long.append(max(w, h))
        m = np.pad(r["where"][y:y + h, x:x + w], 1)
        y, x = (v + o - 1 for v, o in zip(np.nonzero(m & ~ndimage.binary_erosion(m)), (y, x)))
        step = max(1, len(y) // 200)
        edge.append(np.stack([y, x], 1)[::step])
    own, loud = list(range(len(rows))), [float(np.linalg.norm(r["diff"])) for r in rows]

    def top(k):
        while own[k] != k:
            k = own[k]
        return k
    for i in range(len(rows)):
        for j in range(i):
            gap = max(2., min(JOIN, .5 * max(long[i], long[j])))
            if rows[i].get("line", 0) and rows[i].get("line", 0) == rows[j].get("line", 1):
                own[top(i)] = top(j)
                continue
            if float(rows[i]["diff"] @ rows[j]["diff"]) > 0 and max(loud[i], loud[j]) < ALIKE * min(loud[i], loud[j]) and np.abs(edge[i].mean(0) - edge[j].mean(0)).max() < 600 \
                    and np.sqrt(((edge[i][:, None] - edge[j][None]) ** 2).sum(-1).min()) <= gap:
                own[top(i)] = top(j)
    return [top(k) for k in range(len(rows))]


def _levels(m, A, B) -> dict:
    """その場所の、過去の値（今の位置に重ねただけで、明るさは合わせていない）と今の値"""
    one = lambda v: [round(float(q), 4) for q in np.median(v[m], 0)]                       # noqa: E731
    was, now = one(A), one(B)
    return {"was": was[0] if len(was) == 1 else was, "now": now[0] if len(now) == 1 else now}


def _eased(mask, bend) -> list:
    """ずれを直したら合った所のまとまり（大きい順）。move は、そこが動いた量（px、今の絵で右・下へ）"""
    if bend is None or not mask.any():
        return []
    lab, n = ndimage.label(cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)))
    lab[~mask] = 0
    out = []
    for k in np.argsort(-np.bincount(lab.ravel(), minlength=n + 1)[1:]) + 1:
        m = lab == k
        if m.sum() < 5:
            break
        out.append({"box": _box(m), "px": int(m.sum()), "move": [round(-float(v), 2) for v in np.median(bend[m], 0)]})
        if len(out) >= 100:
            break
    return out


def _places(rows, A, first, B, R, sig, see, test, numbers, loose=False) -> list:
    """取り出した所を、くっついた物どうしまとめ、種類と大きさを付ける。loose：別の物どうしの台帳と比べた時"""
    h, w = see.shape
    lay = np.zeros((h, w), np.uint8)
    for r in rows:
        lay[r["where"]] = 1
    group: dict = {}
    for k, r in zip(_joined(rows), rows):
        group.setdefault(k, []).append(r)
    out = []
    for g in sorted(group.values(), key=lambda g: -max(r.get("rank", r["strength"]) for r in g)):
        m = np.any([r["where"] for r in g], 0)
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        no = len(out) + 1
        numbers[m] = no
        lead = max(g, key=lambda r: r.get("rank", r["strength"]))
        d = lead["diff"]
        kind = OUTSIDE if loose else _kind(m, first, B, see, lay)
        cy, cx = float(ys.mean()), float(xs.mean())
        row = {"no": no, "kind": kind, "at": [round(cx, 1), round(cy, 1)], "box": [x0, y0, x1 - x0, y1 - y0], "px": int(m.sum()), "strength": lead["strength"],
               "difference": round(float(d[0]), 4) if len(d) == 1 else [round(float(v), 4) for v in d]}
        if any("beyond" in r for r in g):
            row["times_goods"] = round(max(r["beyond"] for r in g if "beyond" in r), 1)
        if any(r.get("near") for r in g):
            row["times_near"] = round(max(r.get("near") or 0 for r in g), 1)
        if any("rate" in r for r in g):
            row["rarity"] = float(phrase("{0:.2g}", min(r['rate'] for r in g if 'rate' in r)))
        if any("form" in r for r in g):
            row["form"] = max((r for r in g if "form" in r), key=lambda r: r.get("rank", r["strength"]))["form"]
        if any("tint" in r for r in g):
            row["tint"] = {**max((r["tint"] for r in g if "tint" in r), key=lambda q: q["times_goods"]), "alone": all(r.get("tint", {}).get("alone", False) for r in g)}
        row.update(_levels(m, A, B))
        if test.spacing:
            row["mm2"] = round(int(m.sum()) * test.spacing[0] * test.spacing[1], 4)
        out.append(row)
    return out


def _moved(rows, A, B, numbers) -> list:
    """逆向きの差が、同じ広さ・同じ強さで、すぐ近くに一組だけあれば、動いた。遠い物どうしはつながない（消えた物を「動いた」と言う方が危ない）。"""
    def wide(r):                                              # 画素より細かく測れていれば、そちらで比べる
        q = r.get("size", {})
        return q["area"][0] if "area" in q else q["width"][0] * q["length"][0] if "width" in q and "length" in q else r["px"]
    def lump(p, q):                                           # 面積で比べられる時や、隣り合う三日月どうしの時は、囲みの形までは求めない
        near = np.hypot(*np.subtract(p["at"], q["at"])) < 1.2 * max(*p["box"][2:], *q["box"][2:])
        return all("area" in r.get("size", {}) for r in (p, q)) or near and all({"area", "length"} & set(r.get("size", {})) for r in (p, q))
    size = lambda r: np.float64([wide(r), *np.atleast_1d(r["difference"])])                  # noqa: E731
    may = [r for r in rows if r["kind"] in ("消えた", "増えた", "形が変わった") or {"area", "width"} & set(r.get("size", {}))]
    fits: dict = {}
    for i, p in enumerate(may):
        for q in may[:i]:
            u, v = size(p), size(q)
            if max(u[0], v[0]) < 1.4 * min(u[0], v[0]) and np.linalg.norm(u[1:] + v[1:]) < .25 * np.linalg.norm(v[1:]) \
                    and (lump(p, q) or all(abs(x - y) <= max(2, .25 * max(x, y)) for x, y in zip(p["box"][2:], q["box"][2:]))) \
                    and np.hypot(*np.subtract(p["at"], q["at"])) < NEARBY * max(*p["box"][2:], *q["box"][2:]):
                fits.setdefault(p["no"], []).append(q)
                fits.setdefault(q["no"], []).append(p)
    for p in may:
        if len(fits.get(p["no"], [])) != 1 or len(fits[fits[p["no"]][0]["no"]]) != 1 or fits[p["no"]][0]["no"] < p["no"]:
            continue
        q = fits[p["no"]][0]
        both = np.isin(numbers, (p["no"], q["no"])).astype(np.uint8)
        around = (cv2.dilate(both, np.ones((15, 15), np.uint8)) > 0) & (cv2.dilate(both, np.ones((7, 7), np.uint8)) == 0) & (numbers == 0)
        if around.sum() < 8:
            continue
        ground = np.median(B[around], 0)                      # 今の絵で、まわりと同じになった方が、元の所
        left = [float(np.linalg.norm(np.median(B[numbers == r["no"]], 0) - ground)) for r in (p, q)]
        old, new = (p, q) if left[0] < left[1] else (q, p)
        step = [round(new["at"][k] - old["at"][k], 1) for k in (0, 1)]
        old.update(kind="動いた（元の所）", to=new["no"], move=step)
        new.update(kind="動いた（来た所）", came_from=old["no"], move=step)
    return rows
