"""珍しさ：良品を一枚ずつ抜いて、残りの良品と比べ、「この強さの違いは、良品 1 枚に何回出るか」で、違いの確かさを決める。

鋳物の肌や、置くたびに少し違う部品の縁は、どの良品にもある。雑音の何倍かだけで線を引くと、そこが余計な知らせになるか、線を上げて、弱い傷を見落とす。
良品どうしの違いにも、細かさ（ざらつきの粒の大きさ）と、出やすい場所がある。粒より大きな形は、ざらつきを打ち消して見れば、ずっと弱くても見える。
そこで、大きさと向きの違う窓ごとに、良品のざらつきを打ち消し、場所ごとの良品のばらつきで割り、線は、良品から抜いた一枚で起きた事だけから決める。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import fft, ndimage, sparse
from scipy.sparse import linalg

from .work import each, median, threads

BLOBS = .8, 1.2, 1.8, 2.7, 4., 6.         # px：丸い窓の広さ
STROKES = (5., .9), (9., 1.6)             # px：細長い窓の（長さ, 幅）
WAYS = 8                                  # 細長い窓の向きの数
KINDS = (0, 0, 1, 1, 1, 1) + (2,) * (WAYS * len(STROKES))          # 小さい丸・大きい丸・細長い物。線は、この三つで別々に引く（ざらつきの出方が違う）
POOL = 1.5                                # px：良品のばらつきを、まわりのどれだけと一緒に見るか
PRIOR = 4.                                # 場所ごとのばらつきに混ぜる、絵の全体のばらつき（良品の枚数として）
LOW = 3.                                  # これより弱い山は、数えない
FEW = 4                                   # 良品がこれより少なければ、線を引けない
APART = 9                                 # px：これより近い山は、一つと数える
PAD = 24
FLOOR = .001                              # これより珍しいとは言わない（少ない良品から延ばした線なので、その先の数に意味は無い）
TIGHT, SKIRT, TAIL = 3, 8, 3.              # px：見つけた所のまわりを、必ずこれだけ・差が続いていればさらにこれだけ埋める。続いていると言う高さ（雑音の何倍か）
BRINK = 4                                 # px：見えない所（振り切れた所など）のそばは、見ない。露出が違うと境目が動くので、良品のばらつきでは測れない


def _bank(h: int, w: int):
    fy, fx = np.meshgrid(fft.fftfreq(h), fft.rfftfreq(w), indexing="ij")
    f2, k = fx * fx + fy * fy, -2 * np.pi ** 2
    out = [np.exp(k * s * s * f2) for s in BLOBS]
    for a in np.arange(WAYS) * np.pi / WAYS:
        u, v = fx * np.cos(a) + fy * np.sin(a), -fx * np.sin(a) + fy * np.cos(a)
        out += [np.exp(k * ((long * u) ** 2 + (wide * v) ** 2)) for long, wide in STROKES]
    return [np.float32(q) for q in out], f2


def _whole(X, fit, sig, use) -> np.ndarray:
    """絵の全体で一つの値になる、撮り方の残り（ずれ・ぼけ・明るさの倍と足し）を、一枚ずつ引く。引かないと、縁がみな「ばらつく所」になる"""
    c = X.shape[-1]
    slope = lambda v, *o: cv2.Scharr(v, cv2.CV_32F, *o) / 32                                             # noqa: E731
    soft = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)                                                   # noqa: E731
    ways = (lambda v: slope(v, 1, 0), lambda v: slope(v, 0, 1), lambda v: soft(v, 1.5) - soft(v, .7), lambda v: v / (float(np.abs(v[use]).mean()) + 1e-9), np.ones_like)
    fit = np.where(use[..., None], fit, np.median(fit[use], 0)).astype(np.float32)
    T = np.stack([np.dstack([f(fit[..., j]) for j in range(c)]) / sig for f in ways]) * use[None, ..., None]
    r, busy, calm = np.random.default_rng(0), np.flatnonzero((np.abs(T[:3]).max((0, 3)) > 3) & use), np.flatnonzero(use)
    at = np.unique(np.concatenate([q[r.integers(0, len(q), n)] if len(q) > n else q for q, n in ((busy, 30000), (calm, 10000))]))
    A = T.reshape(len(ways), -1, c)[:, at].reshape(len(ways), -1).T
    out = np.empty_like(X)
    for i, v in enumerate(X):
        y, w = v.reshape(-1, c)[at].ravel(), 1.
        for _ in range(12):
            B = A * np.reshape(w, (-1, 1))
            q = np.linalg.solve(B.T @ A + 1e-3 * np.eye(len(ways)), B.T @ y)
            e = y - A @ q
            w = np.clip(1 - (e / (4.685 * 1.4826 * median(np.abs(e)) + 1e-9)) ** 2, 0, None) ** 2
        out[i] = v - np.tensordot(np.float32(q), T, 1)
    return out


def _peaks(t, low=LOW, most=200):
    ys, xs = np.nonzero((t >= low) & (t == ndimage.maximum_filter(t, APART)))
    o = np.argsort(-t[ys, xs])[:most]
    return t[ys, xs][o], ys[o], xs[o]


class _Line:
    """良品の一枚抜きで出た山から、「この高さ以上の山は、1 枚にいくつ出るか」。高い所は、すそをべき乗でのばす（枚数が少なく、本当に高い山はまだ出ていないため）"""

    def __init__(self, tops: np.ndarray, sheets: int):
        self.q, self.n = np.sort(tops)[::-1], sheets
        if len(self.q) >= 8:
            k = max(6, min(len(self.q) // 4, 40))
            self.k, self.t0 = k, float(self.q[k - 1])
            self.power = 1 / max(float(np.log(self.q[:k] / self.t0).mean()) * k / (k - 1), 1e-3)

    def height(self, rate: float) -> float:
        """1 枚に rate 回しか出ない高さ"""
        if len(self.q) < 8:
            return max(LOW, float(self.q[0])) if len(self.q) else LOW
        return self.t0 * (self.k / self.n / rate) ** (1 / self.power) if rate < self.k / self.n else float(self.q[min(len(self.q) - 1, int(rate * self.n))])

    def __call__(self, t: float) -> float:
        if len(self.q) < 8:
            return float((self.q >= t).sum() + .5) / self.n
        return self.k / self.n * (t / self.t0) ** -self.power if t > self.t0 else float((self.q >= t).sum()) / self.n


def _skirt(known, x) -> np.ndarray:
    """見つけた所と、そのすそ（差がまだ続いている所）"""
    grow = lambda m, r: cv2.dilate(np.uint8(m), np.ones((2 * r + 1,) * 2, np.uint8)) > 0                 # noqa: E731
    out, high = grow(known, TIGHT), np.abs(cv2.GaussianBlur(x, (0, 0), .8)).reshape(x.shape).max(-1) > TAIL
    for _ in range(SKIRT):
        out |= grow(out, 1) & high
    return out


def _filled(x, hide) -> np.ndarray:
    """hide の中を、まわりから、なだらかに（どの画素も、となり四つの平均になるように）埋める。0 で埋めると、その縁が新しい段差に見える"""
    m = np.pad(hide, 1)
    ys, xs = np.nonzero(m)
    no = np.full(m.shape, -1)
    no[ys, xs] = np.arange(len(ys))
    inside = np.pad(np.ones(hide.shape, bool), 1)
    v, near = np.pad(x, ((1, 1), (1, 1), (0, 0))).astype(np.float64), np.zeros(len(ys))
    right, rows, cols = np.zeros((len(ys), x.shape[-1])), [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        q = (ys + dy, xs + dx)
        near += inside[q]
        k = no[q]
        right += np.where((inside[q] & (k < 0))[:, None], v[q], 0)
        rows.append(np.flatnonzero(k >= 0))
        cols.append(k[k >= 0])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = sparse.csr_matrix((np.full(len(rows), -1.), (rows, cols)), (len(ys),) * 2) + sparse.diags(near + 1e-6)          # 1e-6：まわりが全部見えない時も、解ける
    out = x.copy()
    first = cv2.blur(np.where(hide[..., None], 0, x).astype(np.float32), (41, 41)).reshape(x.shape) / np.maximum(cv2.blur(np.float32(~hide), (41, 41)), 1e-3)[..., None]
    for c in range(x.shape[-1]):
        out[ys - 1, xs - 1, c] = linalg.cg(A, right[:, c], first[ys - 1, xs - 1, c], rtol=1e-4, maxiter=300)[0]
    return out


def find(R: np.ndarray, sig: np.ndarray, goods: np.ndarray, fit: np.ndarray, use: np.ndarray, sure: float = .05, maybe: float = 1., known: np.ndarray | None = None) -> list[dict]:
    """良品 1 枚に maybe 回も出ない、違いの山（珍しい順）：
    [{"rate": 良品 1 枚に何回出るか, "times": sure 回しか出ない高さの何倍か, "where": 広がり, "at": (y, x), "kind": 0 小さい丸・1 大きい丸・2 細長い}]

    R 差（高さ, 幅, 色）・sig 雑音・goods 良品どうしの違い（枚, 高さ, 幅, 色）・fit 基準の絵・use 比べた所。どれも、調べる絵の場所と明るさで。
    known もう見つけた所。ざらつきを打ち消す窓は、強い傷のまわりに波紋を作る。known の外の山は、known を埋めた絵で探し、波紋を「別の違い」と数えない"""
    n, (h, w, c) = len(goods), R.shape
    inside = cv2.erode(use.astype(np.uint8), np.ones((2 * BRINK + 1,) * 2, np.uint8), borderValue=1) > 0
    if n < FEW or inside.sum() < 400:
        return []
    sig = np.maximum(sig, 1e-9)
    X = np.clip(np.concatenate([(R / sig)[None], goods / sig[None]]), -300, 300).astype(np.float32) * inside[None, ..., None]          # 0 番が、調べる絵
    X = _whole(X, fit, sig, inside)
    hide = _skirt(known, X[0]) if known is not None and (known & inside).any() else None
    if hide is not None:
        X = np.concatenate([X, _filled(X[0], hide)[None]])                           # 最後が、もう見つけた所を埋めた絵
    H, W = (fft.next_fast_len(q + PAD, real=True) for q in (h, w))
    bank, f2 = _bank(H, W)
    Q = fft.rfft2(X, s=(H, W), axes=(1, 2))
    # 良品のざらつきの細かさ（周波数ごとの強さ）。向きのある違い（縁）は、場所ごとの割り算の方で見る
    P = (np.abs(Q[1:n + 1]) ** 2).mean((0, 3))
    ring = np.minimum((np.sqrt(f2) * 2 * min(H, W)).astype(int), 2 * min(H, W))
    count = np.bincount(ring.ravel())
    level = np.interp(np.arange(len(count)), np.flatnonzero(count), np.bincount(ring.ravel(), P.ravel())[count > 0] / count[count > 0])
    P = np.maximum(ndimage.gaussian_filter1d(level, 2.)[ring], 1e-6 * float(level.max()))
    through = lambda q, j: fft.irfft2(q * np.complex64(bank[j] / P)[..., None], s=(H, W), axes=(-3, -2))[..., :h, :w, :].astype(np.float32)               # noqa: E731
    a, b = (n - 1) ** 2 / (n * (n - 2)), (n - 1) ** 3 / (n * (n - 2)) ** 2                         # 一枚を除いた平均からの違いに直す倍と、除いた一枚の混ざり分
    top, best = np.zeros((max(KINDS) + 1, len(X), h, w), np.float32), np.zeros((max(KINDS) + 1, 2, h, w), np.int8)

    def seen_by(j):
        """窓 j で見た強さ（枚, 高さ, 幅）"""
        f = through(Q, j)
        f /= float(np.sqrt((f[1:n + 1] ** 2).mean())) + 1e-30
        far = max(POOL, .7 * (BLOBS[j] if j < len(BLOBS) else STROKES[(j - len(BLOBS)) % len(STROKES)][1]))
        q = f[1:n + 1] ** 2
        soft = np.stack([cv2.GaussianBlur(v, (0, 0), far).reshape(h, w, c) for v in q])
        total, whole = soft.sum(0), q.sum(0)
        usual = np.median(np.maximum(total, .6 * whole)[inside], 0) / n
        out = np.empty((len(f), h, w), np.float32)
        for i in range(len(f)):
            s2 = np.maximum(total, .6 * whole)
            if 0 < i <= n:                                    # 良品の番の時は、その一枚を除いた残りで測る。残りの違いも、その一枚の混ざっていない平均から測り直した値に（式で直せる）。直さないと、自分の山が自分の物差しを太らせる
                s2 = np.maximum(np.maximum(a * a * (total - soft[i - 1]) - b * soft[i - 1], .6 * (a * a * (whole - q[i - 1]) - b * q[i - 1])), 0)
            out[i] = np.sqrt((f[i] ** 2 / ((s2 + PRIOR * usual) / ((n - 1 if 0 < i <= n else n) + PRIOR))).mean(-1)) * inside
        return out
    for some in range(0, len(KINDS), step := max(1, 2 * threads())):                               # 一度に持つ量を抑えるため、少しずつ
        for j, t in zip(range(some, some + step), each(seen_by, range(some, min(some + step, len(KINDS))))):
            kind = KINDS[j]
            for k, i in enumerate((0, n + 1)[:len(t) - n]):     # 今の絵と、見つけた所を埋めた今の絵
                best[kind][k][t[i] > top[kind, i]] = j
            np.maximum(top[kind], t, out=top[kind])
    out = []
    for kind, t in enumerate(top):
        calm = [float(median(v[inside])) for v in t]
        line = _Line(np.concatenate([_peaks(v)[0] for v in t[1:n + 1]]), n)
        firm = line.height(sure / len(top))
        for k, i in enumerate((0, n + 1)[:len(t) - n]):
            t[i] /= max(1., calm[i] / (float(median(calm[1:n + 1])) + 1e-9))                       # 調べる絵の雑音が良品より大きい時は、その分だけ線を上げる
            out += [{"rate": max(line(float(v)) * len(top), FLOOR), "times": float(v) / firm, "at": (int(y), int(x)), "kind": kind, "window": int(best[kind][k][y, x]), "from": i}
                    for v, y, x in zip(*_peaks(t[i])) if hide is None or hide[y, x] == (i == 0)]
    out = sorted((q for q in out if q["rate"] <= max(sure, maybe)), key=lambda q: (q["rate"], -q["times"]))
    seen: list[dict] = []
    for q in out:                                             # 三つの種類で同じ所に立った山は、一番珍しい一つに
        if any(max(abs(q["at"][0] - p["at"][0]), abs(q["at"][1] - p["at"][1])) <= APART for p in seen):
            continue
        v = through(Q[q["from"]], q["window"])                        # 広がり：その窓で見て、山の半分より強く、つながっている所
        v = v @ v[q["at"]]
        lab, _ = ndimage.label((v > .5 * v[q["at"]]) & inside, np.ones((3, 3)))
        q["where"] = lab == lab[q["at"]]
        seen.append(q)
    return seen


def crest(top) -> tuple[float, float]:
    """一枚の中の、升目ごと・物ごとの一番強い所 top の並びに、極値の分布を当てはめる：(真ん中, 広がり)。

    少しの傷には引かれない。裾の重い並び（気泡のある面・つやのある物など）は、強い方の並びで広がりを決める"""
    lo, mid, hi = np.quantile(top, (.1, .5, .8)) if len(top) else (0., 1., 2.)
    far = max((mid - lo) / 1.2005, (hi - mid) / 1.1334, .02 * abs(mid), 1e-3)
    return float(mid - .3665 * far), float(far)


def often(x, mid, far, many):
    """その並びの中だけで、x より強い所が、1 枚に何回出るか"""
    return many * np.exp(-np.maximum(x - mid, -far) / far)
