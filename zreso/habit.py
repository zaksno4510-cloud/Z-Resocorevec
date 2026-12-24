"""雑音のくせ（横しま・網目の干渉・ゆるいむら）を、差から引く。

ふつうの雑音は「ぼけた白い雑音」で、強さは細かい目ほどなだらかに下がる。そこから飛び出た分が、くせ。
  1 差を小さい升目に切り、周波数ごとの強さの、升目の真ん中の値（中央値）を取る。傷は少しの升目にしか無いので、くせに数えられない
  2 ふつうの雑音の形を下から当てはめ、飛び出た周波数だけを、飛び出た割合だけ引く（雑音の強さで割ってから探すのと同じで、理屈の上でいちばん弱い傷まで見える引き方）
  3 傷の所は隠して、まわりのくせの続きから埋める。隠さないと、傷まで引いてしまい、横に影が出る
くせが小さい絵では、何もしない。引いた時は、必ず答えに書く（変わった所を、黙って消さないため）。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import fft, ndimage
from .say import phrase

WIDE = 256                               # px：窓の効き方を計算する升目
TILE = 64                                # px：升目。これより長い周期のむらは、位置と明るさの合わせに任せる
FEW = 24                                 # 升目がこれより少ない絵では、くせを決めない
FAR = 1.5                                # ふつうの雑音の何倍を超えたら、くせと言うか
WORTH = 1.06                             # 引くと、どれかの大きさの傷がこの倍より見えやすくなる時だけ、引く
SIZES = (.7, 1.4, 2.8, 5.6)              # px：傷を隠す時に見る、丸い窓の広さ
LEAST = .001                             # 雑音の山の何倍より弱い周波数を、無い物とみなすか
SLIP = .5                                # px：重ねる前に、まだ残っていてよいずれ
HIDE = .4                                # 隠す所がこれより多い絵では、くせと違いを分けられない


def _strength(z, use):
    """周波数ごとの強さ（TILE × TILE）。ふつうの白い雑音なら、どこも分散と同じ"""
    w = np.outer(*(np.hanning(TILE + 1)[:-1],) * 2)
    w /= np.sqrt((w ** 2).sum())
    q = np.where(use, z, 0).astype(np.float32)
    P = [np.abs(fft.fft2(q[y:y + TILE, x:x + TILE] * w)) ** 2 for y in range(0, z.shape[0] - TILE + 1, TILE // 2) for x in range(0, z.shape[1] - TILE + 1, TILE // 2)
         if use[y:y + TILE, x:x + TILE].mean() > .9]
    if len(P) < FEW:
        return None
    P = np.median(P, 0) / np.log(2)
    # しまは、周波数の上では線になる。升目の数だけでは線の強さがばらつくので、線に沿った中央値でならす（点の飛び出しは広がらない）
    along = [np.median([np.roll(P, (k * dy, k * dx), (0, 1)) for k in range(-4, 5)], 0) for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1))]
    return np.max([P, *along], 0)


def _usual(P):
    """ふつうの雑音の形：a × ぼけ s px の落ち方 ＋ 丸めの分。飛び出た所に引っぱられないよう、下から 3 割の線で合わせる。
    山の LEAST より弱い周波数は、あっても無くても傷の見え方に関係しないので、そこより下は同じとみなす"""
    f = np.hypot(np.fft.fftfreq(TILE)[:, None], np.fft.fftfreq(TILE))
    ring = np.minimum((f * TILE).astype(int), TILE // 2)
    n = np.arange(1, TILE // 2 + 1)
    p = np.array([np.median(P[ring == k]) for k in n])                                   # 輪ごとの中央値：線や点の飛び出しは、ここで落ちる
    r, p, best = np.array([f[ring == k].mean() for k in n]), p + LEAST * p.max(), (np.inf,)
    for s in np.linspace(0, 3, 61):
        for c in (LEAST, .003, .01, .03):
            e = np.log(p) - np.log(np.exp(-(2 * np.pi * s * r) ** 2) + c)
            a = np.quantile(e, .3)
            loss = np.where(e > a, .3, .7) @ np.abs(e - a)
            if loss < best[0]:
                best = loss, s, c, a
    _, s, c, a = best
    return lambda f: np.exp(a) * (np.exp(-(2 * np.pi * s * f) ** 2) + c)


def _gain(P, keep):
    """引くと、丸い傷が何倍見えやすくなるか（いちばん得をする大きさで）"""
    f2 = np.fft.fftfreq(TILE)[:, None] ** 2 + np.fft.fftfreq(TILE) ** 2
    out = []
    for s in SIZES:
        K = np.exp(-(2 * np.pi * s) ** 2 * f2 / 2)
        seen = lambda k: (K * K * k).sum() / np.sqrt((K * K * k * k * P).sum())           # noqa: E731
        out.append(seen(keep) / seen(np.ones_like(P)))
    return max(out)


def _name(P, usual) -> str:
    more = np.maximum(P - usual, 0) * (P > FAR * usual)
    y, x = np.meshgrid(*(np.fft.fftfreq(TILE),) * 2, indexing="ij")
    f, thin = np.hypot(y, x), 1.6 / TILE
    low = (np.abs(x) < thin) & (np.abs(y) < thin)                                         # 真ん中（どの向きにもゆるい分）は、しまの証拠にならない
    for along, name in ((x, "横しま"), (y, "たてしま")):
        share = more[(np.abs(along) < thin) & ~low].sum()
        if share > .7 * more[~low].sum() and share > .1 * more.sum():
            return name
    k = np.unravel_index(int(np.argmax(more)), more.shape)
    if f[k] < 3.1 / TILE:
        return "ゆるいむら"
    if np.median(more[np.abs(f - f[k]) < 1 / TILE]) > .2 * more[k]:                       # くり返しなら、強さは周波数の点に集まる。輪に沿って広がっていれば、そろわない粒
        return "ざらつき（粒のそろわない模様）"
    return phrase("約 {0:.1f} px ごとのくり返し", 1 / f[k])


def _blob(v, s):
    n = int(np.ceil(3 * s))
    g = np.exp(-np.arange(-n, n + 1) ** 2 / 2 / s ** 2)
    return cv2.sepFilter2D(v, cv2.CV_32F, *(np.float32(g / np.sqrt((g ** 2).sum())),) * 2, borderType=cv2.BORDER_CONSTANT)


class Habit:
    """見つけたくせ。lines：引く分（絵と同じ大きさ）　hidden：傷らしいので隠し、まわりから埋めた所　told：答えに書く事"""

    def __init__(self, lines, hidden, told, part, usual):
        self.lines, self.hidden, self.told, self._part, self._usual = lines, hidden, told, part, usual
        at = np.fft.fftfreq(WIDE)
        self._keep = 1 - _finer(1 - part, at, at)
        self._f = np.hypot(at[:, None], at)

    def _spectrum(self, k):
        q = np.zeros((WIDE, WIDE), np.float32)
        q[:k.shape[0], :k.shape[1]] = k
        return fft.fft2(np.roll(q, (-(k.shape[0] // 2), -(k.shape[1] // 2)), (0, 1)))

    def noise(self, k) -> float:
        """くせを引いていない所（隠した所）で、窓 k を通した「ふつうの雑音」の大きさ"""
        return float(np.sqrt((np.abs(self._spectrum(k)) ** 2 * self._usual(self._f)).mean()))

    def seen(self, k, v) -> float:
        """弱くて隠されない傷 v が、くせといっしょに少し引かれた後、窓 k の真ん中に残る量"""
        return float((self._spectrum(k).conj() * self._spectrum(v) * self._keep).real.mean())


def _finer(v, fy, fx):
    """TILE × TILE の周波数の表を、細かい周波数で読む"""
    v = np.pad(np.fft.fftshift(v), ((0, 1), (0, 1)), mode="wrap").astype(np.float32)
    return cv2.remap(v, *(np.float32(q * TILE + TILE // 2) for q in np.meshgrid(fx, fy)), cv2.INTER_LINEAR)


def find(z: np.ndarray, use: np.ndarray, line: float, scene: np.ndarray | None = None, odd: np.ndarray | None = None) -> Habit | None:
    """差 z（雑音の何倍か）の中の、くせ。line：これを超える所は傷とみなして隠す高さ。くせが無ければ None。
    scene：絵そのもの（z と同じ目盛り）。渡すと、絵の模様が SLIP px ずれただけで出る分は、くせに数えない（まだ細かく重ねていない時に使う）
    odd：くせでないと、もう分かっている所。そこからは、くせを読まず、引くのも、まわりから続く分だけ"""
    middle = float(np.median(z[use]))
    z = np.where(use, z - middle, 0).astype(np.float32)                                    # 全体の値の違いは、くせではない
    if not np.median(np.abs(z[use])) > 1e-6:                                               # 雑音の無い絵（塗り絵・2 値）に、くせは無い
        return None
    P = _strength(z, use)
    if P is None:
        return None
    model, f = _usual(P), np.hypot(np.fft.fftfreq(TILE)[:, None], np.fft.fftfreq(TILE))
    usual = model(f)
    if scene is not None:
        P = np.maximum(P - (2 * np.pi * SLIP * f) ** 2 * _strength(np.where(use, scene - np.median(scene[use]), 0), use), usual)
    part = np.where(P > FAR * usual, usual / P, 1.)                                       # 残す割合
    gain = _gain(P, part)
    if gain < WORTH:
        return None
    h, w = z.shape
    H, W = (fft.next_fast_len(n + TILE, real=True) for n in (h, w))                       # 絵の外も「隠れた所」として、くせの続きで埋める
    take = _finer(1 - part, np.fft.fftfreq(H), np.abs(np.fft.fftfreq(W)[:W // 2 + 1]))
    big, known = np.zeros((H, W), np.float32), np.zeros((H, W), bool)
    big[:h, :w] = z

    pull = lambda v: fft.irfft2(fft.rfft2(v) * take, (H, W))                              # noqa: E731

    def habit(clear):
        """見えている所からくせを出し、隠れた所は「埋めた値から出したくせが、埋めた値と同じになる」ように解く（共役勾配法）"""
        known[:h, :w] = clear
        r = np.where(known, 0, pull(np.where(known, big, 0)))
        x, p, q = np.zeros_like(r), r, float((r * r).sum())
        stop = 1e-4 * q
        for _ in range(25):
            if q <= stop:
                break
            Ap = np.where(known, 0, p - pull(p))
            a = q / float((p * Ap).sum())
            x, r = x + a * p, r - a * Ap
            q, old = float((r * r).sum()), q
            p = r + q / old * p
        return pull(np.where(known, big, x))[:h, :w]

    def hidden(rest):
        """傷らしい所を、傷ぎりぎりに隠す。細かい窓から順に見て、もう隠した所は抜いてから広い窓を掛ける（強い傷のすそまで隠すと、そこのくせを埋められない）"""
        keep = use.copy() if odd is None else use & ~odd
        for s in SIZES:
            f = np.abs(_blob(np.where(keep, rest, 0).astype(np.float32), s))
            q = f[keep]
            m = max(1.4826 * float(np.median(q)), 1e-6)
            m *= float(np.clip(np.quantile(q, .99) / m / 2.576, 1, 1.4))
            keep &= cv2.dilate((f > line * m).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
        hide = cv2.morphologyEx(np.pad((use & ~keep).astype(np.uint8), 4), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[4:-4, 4:-4] > 0
        return use & ~ndimage.binary_fill_holes(hide)                                     # 傷の一部だけが残ると、その行の左右に影が出る
    clear = hidden(z)                                                                # 強い傷は、最初から隠す
    for _ in range(8):
        if clear.sum() < (1 - HIDE) * use.sum():
            return None
        got = habit(clear)
        new = hidden(z - got)
        if (new == clear).all():
            break
        clear = new
    out = np.where(use, got, 0).astype(np.float32)
    share = 1 - float((z - out)[clear].var() / z[clear].var())
    return Habit(out, use & ~clear, {"kind": _name(P, usual), "share": round(share, 3), "gain": round(float(gain), 2)}, part, model)
